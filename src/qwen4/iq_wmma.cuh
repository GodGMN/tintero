#pragma once

#include "device_arch.cuh"

#if QWEN4_DEVICE_RDNA4_WMMA
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace qwen4 {

// Stage 64 INT8 values per row. Pad by one 8-byte WMMA operand
// so adjacent rows start on different LDS banks across the half-wave.
constexpr int kIqWmmaStride = 72;
constexpr int kIqWmmaTokens = 64;

// Four threads stage one token. IQ products use only the Q8_1 scale,
// so keep one contiguous row of FP16 scales per K32 group in LDS.
__device__ __forceinline__ void stage_iq_wmma_activation(
    int8_t (*x)[kIqWmmaStride], __half* scales, const int8_t* q, const __half2* ds, int k) {
    const int token = threadIdx.x >> 2;
    const int part = threadIdx.x & 3;
    // Odd rows are only 8-byte aligned. Avoid a uint4 alignment assumption.
    uint4 v = make_uint4(0, 0, 0, 0);
    if (q) __builtin_memcpy(&v, q + k + part * 16, sizeof(v));
    __builtin_memcpy(&x[token][part * 16], &v, sizeof(v));
    if (part < 2)
        scales[part * kIqWmmaTokens + token] = ds ? __low2half(ds[(k >> 5) + part]) : __float2half(0.0f);
}

// A wave covers 32 output rows and 16 or 32 tokens. Put activations on the left so
// the 16 lanes of a half-wave write consecutive output rows for each token.
// Both halves read the same 16 input rows, each taking eight of the 16 K bytes.
template <int TokenTiles>
struct IqWmmaTile {
    static_assert(TokenTiles == 1 || TokenTiles == 2);
    float acc[2][TokenTiles][8];

    __device__ static int row(int r) { return r * 16 + (threadIdx.x & 15); }
    __device__ static int token(int t, int i) { return t * 16 + (threadIdx.x & 16) / 2 + i; }

    template <bool Split, int Stride>
    __device__ __forceinline__ void add(const int8_t (*weights)[Stride], const float (*scales)[4],
                                        const int8_t (*x)[Stride], const __half* ds) {
        using Bytes = int __attribute__((ext_vector_type(2)));
        using Sums = int __attribute__((ext_vector_type(8)));
        const int lane = threadIdx.x & 15;
        const int half_k = (threadIdx.x & 16) / 2;
        // Gate/up uses one token tile and can issue both K32 groups
        // together. Down already keeps two token tiles live.
        constexpr int groups_per_step = TokenTiles == 1 ? 2 : 1;
        #pragma unroll groups_per_step
        for (int sub = 0; sub < 2; ++sub) {
            const int k = sub * 32 + half_k;
            #pragma unroll
            for (int t = 0; t < TokenTiles; ++t) {
                Bytes a0, a1;
                __builtin_memcpy(&a0, &x[16 * t + lane][k], sizeof(a0));
                __builtin_memcpy(&a1, &x[16 * t + lane][k + 16], sizeof(a1));
                __half scale[8];
                __builtin_memcpy(scale, ds + sub * kIqWmmaTokens + token(t, 0), sizeof(scale));
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    // Split scales need two independent WMMA results per
                    // row tile. Keep the scheduler from hoisting the next
                    // pair while the previous pair is still live.
                    if constexpr (TokenTiles == 1 && Split) __builtin_amdgcn_sched_barrier(0);
                    Bytes b0, b1;
                    __builtin_memcpy(&b0, &weights[row(r)][k], sizeof(b0));
                    __builtin_memcpy(&b1, &weights[row(r)][k + 16], sizeof(b1));
                    const Sums lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a0, true, b0, Sums{}, false);
                    const Sums hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a1, true, b1, Split ? Sums{} : lo, false);
                    // Match the emulated tile's scale and FMA order, including
                    // mixed gate/up pairs where just one projection splits K.
                    const float d = scales[row(r)][2 * sub];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float dx = __half2float(scale[i]);
                        float& v = acc[r][t][i];
                        if constexpr (Split) {
                            const float d_hi = scales[row(r)][2 * sub + 1];
                            v = fmaf(dx, fmaf(d, float(lo[i]), d_hi * float(hi[i])), v);
                        } else {
                            v = fmaf(d * dx, float(hi[i]), v);
                        }
                    }
                }
            }
        }
    }
};

}  // namespace qwen4
#endif
