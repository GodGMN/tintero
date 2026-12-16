#pragma once

#ifdef STRATA_USE_HIP
#include <hip/hip_runtime.h>

namespace qwen4 {

// Match the FP32 FMA order observed with hipBLAS MT64x64x16 on the R9700.
// Each 64-token group starts at a different K coordinate and wraps once.
// Changing the reduction order can change top-k expert selection.
__device__ __forceinline__ int router_k_start(int token) {
    return (token & ~63) % 2048;
}

// One wave computes 32 tokens x 32 experts. Transpose 16 columns of both
// operands in padded LDS so each lane can reuse 8 inputs and 4 weights.
template<bool Prefetch>
static __global__ void __launch_bounds__(32) router_fp32_kernel(
        const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int count) {
    __shared__ float sw[16][36], sx[16][36];
    const int row = blockIdx.x * 32, token = blockIdx.y * 32;
    const int lane = threadIdx.x;
    const int r0 = (lane % 8) * 4, t0 = (lane / 8) * 8;
    const int col = (lane % 4) * 4;
    float acc[8][4] = {};
    float4 aw[4], ax[4];
    auto load = [&](int k) {
        const int offset = (router_k_start(token) + k) % 2048 + col;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + 8 * i;
            aw[i] = *reinterpret_cast<const float4*>(w + (row + r) * 2048 + offset);
            ax[i] = *reinterpret_cast<const float4*>(x + min(token + r, count - 1) * 2048 + offset);
        }
    };

    // Stage one tile in LDS and issue the next loads before the FMAs.
    // Keep the 16-column accumulation order while limiting live operands.
    if constexpr (Prefetch) load(0);
    #pragma unroll 1
    for (int k = 0; k < 2048; k += 16) {
        if constexpr (!Prefetch) load(k);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + 8 * i;
            sw[col][r] = aw[i].x;
            sw[col + 1][r] = aw[i].y;
            sw[col + 2][r] = aw[i].z;
            sw[col + 3][r] = aw[i].w;
            sx[col][r] = ax[i].x;
            sx[col + 1][r] = ax[i].y;
            sx[col + 2][r] = ax[i].z;
            sx[col + 3][r] = ax[i].w;
        }
        if constexpr (Prefetch) {
            if (k + 16 < 2048) load(k + 16);
        }
        __syncthreads();
        constexpr int Unroll = Prefetch ? 8 : 16;
        #pragma unroll Unroll
        for (int j = 0; j < 16; ++j) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[t][r] = fmaf(sw[j][r0 + r], sx[j][t0 + t], acc[t][r]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int dst = token + t0 + t;
        if (dst < count) {
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                out[dst * 256 + row + r0 + r] = acc[t][r];
        }
    }
}

// One shared-expert gate per token. Avoid the mostly empty output tile of
// an N=1 GEMM while retaining a single FP32 accumulator per dot product.
static __global__ void shared_gate_fp32_kernel(
        const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int count) {
    const int token = blockIdx.x * 64 + threadIdx.x;
    if (token >= count) return;
    const auto* weights = reinterpret_cast<const float4*>(w);
    const auto* src = reinterpret_cast<const float4*>(x + token * 2048);
    const int start = router_k_start(blockIdx.x * 64) / 4;
    float sum = 0;
    #pragma unroll 1
    for (int i = 0; i < 512; i += 16) {
        const int k = (start + i) % 512;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float4 a = weights[k + j], b = src[k + j];
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
            sum = fmaf(a.z, b.z, sum);
            sum = fmaf(a.w, b.w, sum);
        }
    }
    out[token] = sum;
}

inline void launch_router_fp32(const float* w, const float* x, float* out, int rows, int count, hipStream_t stream) {
    if (rows == 1)
        shared_gate_fp32_kernel<<<(count + 63) / 64, 64, 0, stream>>>(w, x, out, count);
    else {
        // 512 tokens fill 128 Wave32 blocks. On the R9700 a short
        // trailing group after a full one can lose the prefetch gain.
        const bool prefetch = count <= 512 || count % 512 == 0;
        const auto kernel = prefetch ? router_fp32_kernel<true> : router_fp32_kernel<false>;
        kernel<<<dim3(8, (count + 31) / 32), 32, 0, stream>>>(w, x, out, count);
    }
}

} // namespace qwen4
#endif
