#pragma once

#ifdef STRATA_USE_HIP
#include "device_arch.cuh"
#include "iq_lowbit.cuh"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace qwen4 {

// Keep the FP32 rounding of the old activation store before narrowing.
// Otherwise gfx1201 can combine the multiply and cast into v_fma_mixlo_f16.
__device__ __forceinline__ __half activation_to_fp16(float value) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(value));
#endif
    return __float2half_rn(value);
}

// A 16x16 WMMA operand occupies 32 consecutive vectors of eight halves.
// The second half-wave supplies columns 8..15 of the same sixteen rows.
__device__ __forceinline__ int packed_fp16_offset(int i) {
    const int row = i / 512, col = i % 512;
    return ((row / 16) * 32 + col / 16) * 256 + (col % 16 / 8) * 128 + (row % 16) * 8;
}

// Assign four lanes to each contiguous Q8_0 block. The ordinary layout
// feeds hipBLAS. Only the 512-wide shared projection uses packed tiles.
template<bool Packed>
static __global__ void q8_to_fp16_kernel(const uint8_t* __restrict__ w, __half* __restrict__ out, int count) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= count) return;
    const uint8_t* block = w + size_t(i / 32) * 34;
    __half scale;
    int8_t q[8];
    __builtin_memcpy(&scale, block, sizeof(scale));
    __builtin_memcpy(q, block + 2 + i % 32, sizeof(q));
    __half v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __float2half_rn(__half2float(scale) * float(q[j]));
    __builtin_memcpy(out + (Packed ? packed_fp16_offset(i) : i), v, sizeof(v));
}

// A wave expands one 256-weight IQ4_XS block. Four lanes share a scale,
// with the first two reading low nibbles and the last two high nibbles.
static __global__ void iq4_xs_to_fp16_kernel(const uint8_t* __restrict__ w, __half* __restrict__ out, int count) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= count) return;
    const uint8_t* block = w + size_t(i / 256) * 136;
    const int group = (i / 32) % 8;
    const int high = block[2] | (int(block[3]) << 8);
    const int low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
    const int scale = (low | (((high >> (2 * group)) & 3) << 4)) - 32;
    __half d;
    uint8_t q[8];
    __builtin_memcpy(&d, block, sizeof(d));
    __builtin_memcpy(q, block + 8 + group * 16 + i % 16, sizeof(q));
    const float factor = __half2float(d) * float(scale);
    const int shift = 4 * ((i / 16) % 2);
    __half v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = __float2half_rn(factor * float(iq_lowbit::kIQ4NLValues[(q[j] >> shift) & 15]));
    __builtin_memcpy(out + i, v, sizeof(v));
}

static __global__ void pack_fp16_kernel(const float* __restrict__ x, __half* __restrict__ out) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    __half v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __float2half_rn(x[i + j]);
    __builtin_memcpy(out + packed_fp16_offset(i), v, sizeof(v));
}

// One wave takes 64 output rows by 16 tokens, with K=512. Match the
// MT128x16x32 FP16 BLAS tile's starting column for each group of tokens.
static __global__ void __launch_bounds__(32) shared_down_fp16_kernel(
        const __half* __restrict__ w, const __half* __restrict__ x, float* __restrict__ out) {
#if QWEN4_DEVICE_RDNA4_WMMA
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int lane = threadIdx.x;
    const int row = blockIdx.x * 64, token = blockIdx.y * 16;
    const int start = (blockIdx.y % 4) * 8;
    Float8 sums[4] = {};
    #pragma unroll 4
    for (int j = 0; j < 32; ++j) {
        const int offset = ((start + j) % 32) * 256 + lane * 8;
        Half8 b;
        __builtin_memcpy(&b, x + token * 512 + offset, sizeof(b));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            Half8 a;
            __builtin_memcpy(&a, w + (row + 16 * r) * 512 + offset, sizeof(a));
            sums[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sums[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int dst = (token + lane % 16) * 2048 + row + r * 16 + (lane / 16) * 8;
        __builtin_memcpy(out + dst, &sums[r], sizeof(Float8));
    }
#endif
}

inline void launch_shared_down_fp16(const uint8_t* w, const float* x, float* out, int tokens,
                                    __half* weights, __half* inputs, hipStream_t stream) {
    q8_to_fp16_kernel<true><<<1024, 128, 0, stream>>>(w, weights, 2048 * 512);
    pack_fp16_kernel<<<tokens / 2, 128, 0, stream>>>(x, inputs);
    shared_down_fp16_kernel<<<dim3(32, tokens / 16), 32, 0, stream>>>(weights, inputs, out);
}

} // namespace qwen4
#endif
