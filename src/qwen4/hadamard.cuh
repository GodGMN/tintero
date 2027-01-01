#pragma once

// GPU side of prism.hadamard (see hadamard.hpp for the transform T).
//
// A warp owns one block of 1,024 features: lane l holds v[k] = feature k·32 + l. The five
// rotation stages with strides 32..512 run in registers and the five with strides 1..16 exchange
// lanes, so a block needs neither shared memory nor a barrier. 1/sqrt(1024) = 1/32 is exact.
//
// Three ways to use it, from most to least fused:
//   hadamard_warp_transform   inside a kernel of the engine whose warps hold the block
//   hadamard_launch           T over a buffer, with the producer of each value fused into the
//                             load and the consumer into the store
//   hadamard_apply, hadamard_swiglu, hadamard_rmsnorm   the common cases, compiled in hadamard.cu

#include "hadamard.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qwen4 {

struct HadamardInput : HadamardTransform {
    const uint32_t* sign_words = nullptr; // device, 32 words per block of this width
};

// The sign table of a plan on the current device.
class HadamardGpu {
public:
    HadamardGpu() = default;
    explicit HadamardGpu(const HadamardPlan& plan);
    ~HadamardGpu();
    HadamardGpu(HadamardGpu&& other) noexcept;
    HadamardGpu& operator=(HadamardGpu&& other) noexcept;

    bool empty() const { return inputs_.empty(); }
    // The transform of the input of `weight`, or nullptr if the weight is stored unrotated.
    const HadamardInput* find(const std::string& weight) const {
        const auto it = inputs_.find(weight);
        return it == inputs_.end() ? nullptr : &it->second;
    }
    bool rotated(const std::string& weight) const { return find(weight) != nullptr; }
    size_t device_bytes() const { return bytes_; }

private:
    std::unordered_map<std::string, HadamardInput> inputs_;
    uint32_t* words_ = nullptr;
    size_t bytes_ = 0;
};

// T over `rows` vectors of t.width features, FP32 or FP16. src == dst is allowed unless t.permuted().
void hadamard_apply(const HadamardInput& t, const float* src, float* dst, int rows, cudaStream_t stream);
void hadamard_apply(const HadamardInput& t, const __half* src, __half* dst, int rows, cudaStream_t stream);
// dst = T(silu(gate) * up), the input of ffn_down. dst may be gate or up.
void hadamard_swiglu(const HadamardInput& t, const float* gate, const float* up, float* dst, int rows,
                     cudaStream_t stream);
// n = x * rsqrt(mean(x^2) + eps) * gamma, dst = T(n). A non-null `plain` also receives n, for the
// unrotated weights that read the same normalized activation. dst or plain may be x.
void hadamard_rmsnorm(const HadamardInput& t, const float* x, const float* gamma, float eps, float* dst,
                      float* plain, int rows, cudaStream_t stream);

// Fused Hadamard + Q8_256 quantization (4 blocks of 256 elements per 1024-feature warp).
// Writes int8 activations `q_out[rows, width]` and float scales `d_out[rows, width/256]`.
void hadamard_apply_q8_256(const HadamardInput& t, const float* src, int8_t* q_out, float* d_out,
                           int rows, cudaStream_t stream);
void hadamard_swiglu_q8_256(const HadamardInput& t, const float* gate, const float* up,
                            int8_t* q_out, float* d_out, int rows, cudaStream_t stream);
// Fused optional residual update (`x += res_add`), RMSNorm, optional plain FP32 output, optional
// rotated FP32 output, and Q8_256 quantization of T(n).
void hadamard_rmsnorm_q8_256(const HadamardInput& t, float* x, const float* res_add,
                             const float* gamma, float eps, float* plain, float* dst_f32,
                             int8_t* q_out, float* d_out, int rows, cudaStream_t stream);
// Fused GDN per-head (dim=128) RMSNorm + gate + optional head permutation + Hadamard + Q8_256.
void hadamard_gdn_rmsnorm_gate_q8_256(const HadamardInput& t, const float* ssm_in,
                                      const float* z_base, size_t z_stride, const float* ssm_norm,
                                      float eps, bool silu_gate, int8_t* q_out, float* d_out,
                                      int rows, cudaStream_t stream);

// H on the block held by the calling warp.
__device__ __forceinline__ void hadamard_warp_fwht(float (&v)[32]) {
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 32; i += 2 * step) {
            #pragma unroll
            for (int j = i; j < i + step; ++j) {
                const float a = v[j], b = v[j + step];
                v[j] = a + b;
                v[j + step] = a - b;
            }
        }
    }
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const bool upper = lane & step;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float other = __shfl_xor_sync(0xffffffffu, v[k], step);
            v[k] = upper ? other - v[k] : v[k] + other;
        }
    }
    #pragma unroll
    for (int k = 0; k < 32; ++k) v[k] *= 1.0f / 32.0f;
}

// D on the block held by the calling warp. `words` are the 32 sign words of that block.
__device__ __forceinline__ void hadamard_warp_signs(float (&v)[32], const uint32_t* __restrict__ words) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int k = 0; k < 32; ++k) v[k] = __uint_as_float(__float_as_uint(v[k]) ^ ((words[k] >> lane) << 31));
}

// Signs and rotation of block `block` of the input, in the order of the sign mode. The caller
// has already loaded v through t.source().
__device__ __forceinline__ void hadamard_warp_transform(const HadamardInput& t, int block, float (&v)[32]) {
    const uint32_t* words = t.sign_words + block * 32;
    if (t.signs == HadamardSigns::Before) hadamard_warp_signs(v, words);
    hadamard_warp_fwht(v);
    if (t.signs == HadamardSigns::After) hadamard_warp_signs(v, words);
}

struct HadamardLoadF32 {
    const float* x;
    int stride;
    __device__ float operator()(int row, int col) const { return x[size_t(row) * stride + col]; }
};

struct HadamardLoadF16 {
    const __half* x;
    int stride;
    __device__ float operator()(int row, int col) const { return __half2float(x[size_t(row) * stride + col]); }
};

struct HadamardLoadSwiglu {
    const float* gate;
    const float* up;
    int stride;
    __device__ float operator()(int row, int col) const {
        const size_t i = size_t(row) * stride + col;
        const float g = gate[i];
        return g / (1.0f + expf(-g)) * up[i];
    }
};

struct HadamardStoreF32 {
    float* y;
    int stride;
    __device__ void operator()(int row, int col, float value) const { y[size_t(row) * stride + col] = value; }
};

struct HadamardStoreF16 {
    __half* y;
    int stride;
    __device__ void operator()(int row, int col, float value) const {
        y[size_t(row) * stride + col] = __float2half_rn(value);
    }
};

constexpr int hadamard_warps = 8; // blocks of the input per thread block in hadamard_kernel

// load(row, col) returns input feature `col` of vector `row`, store(row, col, value) takes the
// transformed feature. Every load of a block happens before its first store.
template<class Load, class Store>
static __global__ void hadamard_kernel(HadamardInput t, Load load, Store store, int rows) {
    const int blocks = t.width / hadamard_block;
    const int unit = blockIdx.x * hadamard_warps + threadIdx.x / 32;
    const int row = unit / blocks, block = unit % blocks;
    if (row >= rows) return;
    const int first = block * hadamard_block + (threadIdx.x & 31);
    float v[32];
    if (t.permuted()) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) v[k] = load(row, t.source(first + k * 32));
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) v[k] = load(row, first + k * 32);
    }
    hadamard_warp_transform(t, block, v);
    #pragma unroll
    for (int k = 0; k < 32; ++k) store(row, first + k * 32, v[k]);
}

template<class Load, class Store>
void hadamard_launch(const HadamardInput& t, Load load, Store store, int rows, cudaStream_t stream) {
    if (rows <= 0) return;
    const int units = rows * (t.width / hadamard_block);
    hadamard_kernel<<<(units + hadamard_warps - 1) / hadamard_warps, hadamard_warps * 32, 0, stream>>>(
        t, load, store, rows);
}

// One thread block per vector, one warp per block of the input: t.width <= 32,768.
template<class Store>
static __global__ void hadamard_rmsnorm_kernel(HadamardInput t, const float* __restrict__ x,
                                               const float* __restrict__ gamma, float eps, Store store,
                                               float* plain) {
    const int row = blockIdx.x, block = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int first = block * hadamard_block + lane;
    const size_t base = size_t(row) * t.width;
    float v[32], sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        v[k] = x[base + first + k * 32];
        sq = fmaf(v[k], v[k], sq);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    __shared__ float partial[32];
    if (lane == 0) partial[block] = sq;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < t.width / hadamard_block; ++i) total += partial[i];
    const float scale = rsqrtf(total / float(t.width) + eps);
    #pragma unroll
    for (int k = 0; k < 32; ++k) v[k] = v[k] * scale * gamma[first + k * 32];
    if (plain) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) plain[base + first + k * 32] = v[k];
    }
    hadamard_warp_transform(t, block, v);
    #pragma unroll
    for (int k = 0; k < 32; ++k) store(row, first + k * 32, v[k]);
}

// Quantize a warp's 1024-feature Hadamard block `v[32]` directly into 4 Q8_256 blocks.
__device__ __forceinline__ void hadamard_warp_store_q8_256(const float (&v)[32], int row, int block,
                                                           int width, int8_t* __restrict__ q_out,
                                                           float* __restrict__ d_out) {
    const int lane = threadIdx.x & 31;
    const size_t q_row = size_t(row) * width + size_t(block) * hadamard_block;
    const size_t d_row = size_t(row) * (width >> 8) + size_t(block) * 4;
    #pragma unroll
    for (int qb = 0; qb < 4; ++qb) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[qb * 8 + j]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) d_out[d_row + qb] = d;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_out[q_row + (qb * 8 + j) * 32 + lane] = static_cast<int8_t>(__float2int_rn(v[qb * 8 + j] * id));
        }
    }
}

template<class Load>
static __global__ void hadamard_q8_256_kernel(HadamardInput t, Load load, int8_t* __restrict__ q_out,
                                              float* __restrict__ d_out, int rows) {
    const int blocks = t.width / hadamard_block;
    const int unit = blockIdx.x * hadamard_warps + threadIdx.x / 32;
    const int row = unit / blocks, block = unit % blocks;
    if (row >= rows) return;
    const int first = block * hadamard_block + (threadIdx.x & 31);
    float v[32];
    if (t.permuted()) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) v[k] = load(row, t.source(first + k * 32));
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) v[k] = load(row, first + k * 32);
    }
    hadamard_warp_transform(t, block, v);
    hadamard_warp_store_q8_256(v, row, block, t.width, q_out, d_out);
}

static __global__ void hadamard_rmsnorm_q8_256_kernel(HadamardInput t, float* __restrict__ x,
                                                      const float* __restrict__ res_add,
                                                      const float* __restrict__ gamma, float eps,
                                                      float* __restrict__ plain,
                                                      float* __restrict__ dst_f32,
                                                      int8_t* __restrict__ q_out,
                                                      float* __restrict__ d_out) {
    const int row = blockIdx.x, block = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int first = block * hadamard_block + lane;
    const size_t base = size_t(row) * t.width;
    float v[32], sq = 0.0f;
    if (res_add) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const size_t idx = base + first + k * 32;
            const float val = x[idx] + res_add[idx];
            x[idx] = val;
            v[k] = val;
            sq = fmaf(val, val, sq);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float val = x[base + first + k * 32];
            v[k] = val;
            sq = fmaf(val, val, sq);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    __shared__ float partial[32];
    if (lane == 0) partial[block] = sq;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < t.width / hadamard_block; ++i) total += partial[i];
    const float scale = rsqrtf(total / float(t.width) + eps);
    #pragma unroll
    for (int k = 0; k < 32; ++k) v[k] = v[k] * scale * gamma[first + k * 32];
    if (plain) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) plain[base + first + k * 32] = v[k];
    }
    hadamard_warp_transform(t, block, v);
    if (dst_f32) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) dst_f32[base + first + k * 32] = v[k];
    }
    hadamard_warp_store_q8_256(v, row, block, t.width, q_out, d_out);
}

// Fused GDN per-head (head_dim=128) RMSNorm + gate + head permutation + Hadamard + Q8_256.
// Each warp owns 1024 features = 8 consecutive output heads (4 elements per lane per head).
static __global__ void hadamard_gdn_rmsnorm_gate_q8_256_kernel(
    HadamardInput t, const float* __restrict__ ssm_in,
    const float* __restrict__ z_base, size_t z_stride,
    const float* __restrict__ ssm_norm, float eps, bool silu_gate,
    int8_t* __restrict__ q_out, float* __restrict__ d_out, int rows) {
    const int blocks = t.width / hadamard_block;
    const int unit = blockIdx.x * hadamard_warps + threadIdx.x / 32;
    const int row = unit / blocks, block = unit % blocks;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;

    float g_norm[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) g_norm[j] = ssm_norm[j * 32 + lane];

    const float* in_row = ssm_in + size_t(row) * t.width;
    const float* z_row = z_base + size_t(row) * z_stride;

    float v[32];
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        const int dst_head = block * 8 + hh;
        const int src_col0 = t.source(dst_head * 128);
        const float* oh = in_row + src_col0;
        const float* zh = z_row + src_col0;
        float h_val[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = oh[j * 32 + lane];
            h_val[j] = x;
            sq = fmaf(x, x, sq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float zv = zh[j * 32 + lane];
            const float g = silu_gate ? (zv / (1.0f + expf(-zv))) : (1.0f / (1.0f + expf(-zv)));
            v[hh * 4 + j] = h_val[j] * inv * g_norm[j] * g;
        }
    }
    hadamard_warp_transform(t, block, v);
    hadamard_warp_store_q8_256(v, row, block, t.width, q_out, d_out);
}

} // namespace qwen4
