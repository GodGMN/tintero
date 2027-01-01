#include "hadamard.cuh"

#include <utility>

namespace qwen4 {

HadamardGpu::HadamardGpu(const HadamardPlan& plan) {
    const std::vector<uint32_t> words = plan.sign_words();
    if (!words.empty()) {
        bytes_ = words.size() * sizeof(uint32_t);
        cudaError_t status = cudaMalloc(&words_, bytes_);
        if (status == cudaSuccess) status = cudaMemcpy(words_, words.data(), bytes_, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            cudaFree(words_);
            throw std::runtime_error(std::string("prism.hadamard: sign table upload failed: ") +
                                     cudaGetErrorString(status));
        }
    }
    for (const auto& [name, transform] : plan.transforms()) {
        HadamardInput input;
        static_cast<HadamardTransform&>(input) = transform;
        if (transform.signs != HadamardSigns::None) input.sign_words = words_ + transform.sign_offset / 32;
        inputs_.emplace(name, input);
    }
}

HadamardGpu::~HadamardGpu() { cudaFree(words_); }

HadamardGpu::HadamardGpu(HadamardGpu&& other) noexcept
    : inputs_(std::move(other.inputs_)), words_(std::exchange(other.words_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)) {}

HadamardGpu& HadamardGpu::operator=(HadamardGpu&& other) noexcept {
    if (this != &other) {
        cudaFree(words_);
        inputs_ = std::move(other.inputs_);
        words_ = std::exchange(other.words_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

namespace {

void check_in_place(const HadamardInput& t, const void* src, const void* dst) {
    if (t.permuted() && src == dst)
        throw std::invalid_argument("prism.hadamard: a permuted input cannot be transformed in place");
}

} // namespace

void hadamard_apply(const HadamardInput& t, const float* src, float* dst, int rows, cudaStream_t stream) {
    check_in_place(t, src, dst);
    hadamard_launch(t, HadamardLoadF32{src, t.width}, HadamardStoreF32{dst, t.width}, rows, stream);
}

void hadamard_apply(const HadamardInput& t, const __half* src, __half* dst, int rows, cudaStream_t stream) {
    check_in_place(t, src, dst);
    hadamard_launch(t, HadamardLoadF16{src, t.width}, HadamardStoreF16{dst, t.width}, rows, stream);
}

void hadamard_swiglu(const HadamardInput& t, const float* gate, const float* up, float* dst, int rows,
                     cudaStream_t stream) {
    check_in_place(t, gate, dst);
    check_in_place(t, up, dst);
    hadamard_launch(t, HadamardLoadSwiglu{gate, up, t.width}, HadamardStoreF32{dst, t.width}, rows, stream);
}

void hadamard_rmsnorm(const HadamardInput& t, const float* x, const float* gamma, float eps, float* dst,
                      float* plain, int rows, cudaStream_t stream) {
    if (t.permuted()) throw std::invalid_argument("prism.hadamard: RMSNorm does not feed a permuted input");
    if (t.width > 32 * hadamard_block)
        throw std::invalid_argument("prism.hadamard: RMSNorm width " + std::to_string(t.width) + " exceeds 32768");
    if (dst == plain) throw std::invalid_argument("prism.hadamard: RMSNorm outputs overlap");
    if (rows <= 0) return;
    hadamard_rmsnorm_kernel<<<rows, t.width / hadamard_block * 32, 0, stream>>>(
        t, x, gamma, eps, HadamardStoreF32{dst, t.width}, plain);
}

void hadamard_apply_q8_256(const HadamardInput& t, const float* src, int8_t* q_out, float* d_out,
                           int rows, cudaStream_t stream) {
    if (rows <= 0) return;
    const int units = rows * (t.width / hadamard_block);
    hadamard_q8_256_kernel<<<(units + hadamard_warps - 1) / hadamard_warps, hadamard_warps * 32, 0, stream>>>(
        t, HadamardLoadF32{src, t.width}, q_out, d_out, rows);
}

void hadamard_swiglu_q8_256(const HadamardInput& t, const float* gate, const float* up,
                            int8_t* q_out, float* d_out, int rows, cudaStream_t stream) {
    if (rows <= 0) return;
    const int units = rows * (t.width / hadamard_block);
    hadamard_q8_256_kernel<<<(units + hadamard_warps - 1) / hadamard_warps, hadamard_warps * 32, 0, stream>>>(
        t, HadamardLoadSwiglu{gate, up, t.width}, q_out, d_out, rows);
}

void hadamard_rmsnorm_q8_256(const HadamardInput& t, float* x, const float* res_add,
                             const float* gamma, float eps, float* plain, float* dst_f32,
                             int8_t* q_out, float* d_out, int rows, cudaStream_t stream) {
    if (t.permuted()) throw std::invalid_argument("prism.hadamard: RMSNorm does not feed a permuted input");
    if (t.width > 32 * hadamard_block)
        throw std::invalid_argument("prism.hadamard: RMSNorm width " + std::to_string(t.width) + " exceeds 32768");
    if (dst_f32 && dst_f32 == plain) throw std::invalid_argument("prism.hadamard: RMSNorm outputs overlap");
    if (rows <= 0) return;
    hadamard_rmsnorm_q8_256_kernel<<<rows, t.width / hadamard_block * 32, 0, stream>>>(
        t, x, res_add, gamma, eps, plain, dst_f32, q_out, d_out);
}

void hadamard_gdn_rmsnorm_gate_q8_256(const HadamardInput& t, const float* ssm_in,
                                      const float* z_base, size_t z_stride, const float* ssm_norm,
                                      float eps, bool silu_gate, int8_t* q_out, float* d_out,
                                      int rows, cudaStream_t stream) {
    if (rows <= 0) return;
    if (t.permuted() && t.perm_hd != 128)
        throw std::invalid_argument("prism.hadamard: GDN fused norm requires head_dim 128");
    const int units = rows * (t.width / hadamard_block);
    hadamard_gdn_rmsnorm_gate_q8_256_kernel<<<(units + hadamard_warps - 1) / hadamard_warps, hadamard_warps * 32, 0, stream>>>(
        t, ssm_in, z_base, z_stride, ssm_norm, eps, silu_gate, q_out, d_out, rows);
}

} // namespace qwen4
