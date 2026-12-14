#pragma once

#ifdef STRATA_USE_HIP
#include "prefill_fp16.cuh"

namespace qwen4 {

// One Wave32 handles four consecutive tokens of one 128-channel head.
// Only the first tile reads the ring. Later tiles reuse the previous
// three input rows, so the state update still runs after all readers.
static __global__ void conv4_norm_kernel(const float* __restrict__ input, size_t stride,
                                         float* __restrict__ output, const float* __restrict__ state,
                                         const float* __restrict__ weights, int channels, int pos, int M,
                                         int qk_channels, float eps) {
    constexpr int Tokens = 4;
    const int first = blockIdx.y * Tokens;
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 128;
    if (base >= channels) return;
    const int lane = threadIdx.x % 32;
    float v[Tokens][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = base + lane + j * 32;
        float4 w;
        __builtin_memcpy(&w, weights + c * 4, sizeof(w));
        float x[Tokens + 3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            x[i] = first ? input[size_t(first + i - 3) * stride + c]
                         : state[((pos + i + 1) & 3) * channels + c];
        }
        #pragma unroll
        for (int i = 0; i < Tokens; ++i)
            x[i + 3] = first + i < M ? input[size_t(first + i) * stride + c] : 0.0f;
        #pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            float y = fmaf(x[i], w.x, 0.0f);
            y = fmaf(x[i + 1], w.y, y);
            y = fmaf(x[i + 2], w.z, y);
            y = fmaf(x[i + 3], w.w, y);
            v[i][j] = y * (1.0f / (1.0f + expf(-y)));
        }
    }
    #pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        if (first + i >= M) return;
        if (base < qk_channels) {
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sq = fmaf(v[i][j], v[i][j], sq);
            #pragma unroll
            for (int d = 16; d; d >>= 1) sq += __shfl_xor(sq, d);
            const float scale = rsqrtf(sq + eps);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] *= scale;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) output[size_t(first + i) * channels + base + lane + j * 32] = v[i][j];
    }
}

// One lane per column of (I + A)^-1. Earlier entries in the column
// stay in registers. The structural zeros above the diagonal let every
// lane visit k in the same order and broadcast A[i][k] from LDS.
__device__ __forceinline__ void wy_solve_32(const float a[32][33], __half t[32][40], int lane) {
    float column[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float sum = lane == i ? 1.0f : 0.0f;
        #pragma unroll
        for (int k = 0; k < i; ++k)
            sum = fmaf(-a[i][k], column[k], sum);
        column[i] = sum;
        // The original LDS store rounded the final FMA to FP32 first.
        t[i][lane] = activation_to_fp16(sum);
    }
}

} // namespace qwen4
#endif
