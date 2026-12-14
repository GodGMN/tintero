#pragma once

#include "device_arch.cuh"

#if QWEN4_DEVICE_RDNA4_WMMA
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <type_traits>

namespace qwen4 {

// Gate/up stages 64 K bytes per row. Pad by one 8-byte WMMA operand
// so adjacent rows start on different LDS banks across the half-wave.
constexpr int kIqGateStride = 72;
constexpr int kIqGateTokens = 64;

// A wave covers 32 output rows and 16 or 32 tokens. Put activations on the left so
// the 16 lanes of a half-wave write consecutive output rows for each token.
// Both halves read the same 16 input rows, each taking eight of the 16 K bytes.
template <int TokenTiles>
struct IqWmmaTile {
    static_assert(TokenTiles == 1 || TokenTiles == 2);
    // Gate/up keeps only the Q8_1 scale, contiguous across tokens per K32.
    // Down retains the original pair of (scale, sum) records per token.
    using ScaleRow = std::conditional_t<TokenTiles == 1, __half, __half2[2]>;
    float acc[2][TokenTiles][8];

    __device__ static int row(int r) { return r * 16 + (threadIdx.x & 15); }
    __device__ static int token(int t, int i) { return t * 16 + (threadIdx.x & 16) / 2 + i; }

    template <bool Split, int Stride>
    __device__ __forceinline__ void add(const int8_t (*weights)[Stride], const float (*scales)[4],
                                        const int8_t (*x)[Stride], const ScaleRow* ds) {
        using Bytes = int __attribute__((ext_vector_type(2)));
        using Sums = int __attribute__((ext_vector_type(8)));
        const int lane = threadIdx.x & 15;
        const int half_k = (threadIdx.x & 16) / 2;
        // Keep one K32 group live at a time. Unrolling both spills the
        // split-scale gate/up accumulators to scratch on gfx1201.
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int k = sub * 32 + half_k;
            #pragma unroll
            for (int t = 0; t < TokenTiles; ++t) {
                Bytes a0, a1;
                __builtin_memcpy(&a0, &x[16 * t + lane][k], sizeof(a0));
                __builtin_memcpy(&a1, &x[16 * t + lane][k + 16], sizeof(a1));
                __half scale[8];
                if constexpr (TokenTiles == 1)
                    __builtin_memcpy(scale, ds + sub * kIqGateTokens + token(t, 0), sizeof(scale));
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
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
                        float dx;
                        if constexpr (TokenTiles == 1) dx = __half2float(scale[i]);
                        else dx = __low2float(ds[token(t, i)][sub]);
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
