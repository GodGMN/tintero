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
// has already loaded v through hadamard_source().
__device__ __forceinline__ void hadamard_warp_transform(const HadamardInput& t, int block, float (&v)[32]) {
    const uint32_t* words = t.sign_words + block * 32;
    if (t.signs == HadamardSigns::Before) hadamard_warp_signs(v, words);
    hadamard_warp_fwht(v);
    if (t.signs == HadamardSigns::After) hadamard_warp_signs(v, words);
}

// HadamardTransform::source for device code.
__device__ __forceinline__ int hadamard_source(const HadamardInput& t, int col) {
    const int d = col % t.perm_hd, head = col / t.perm_hd;
    return d + t.perm_hd * (head / t.perm_rep + t.perm_nk * (head % t.perm_rep));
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
    if (t.perm_rep > 1) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) v[k] = load(row, hadamard_source(t, first + k * 32));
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

} // namespace qwen4
