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
__device__ __forceinline__ uint4 load_iq_wmma_values(const int8_t* q, int k) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (q) __builtin_memcpy(&v, q + k + (threadIdx.x & 3) * 16, sizeof(v));
    return v;
}

// Gate/up writes values immediately, before fetching the scales.
// Odd rows are only 8-byte aligned, so use memcpy for the LDS stores.
__device__ __forceinline__ void stage_iq_wmma_activation(
    int8_t (*x)[kIqWmmaStride], __half* scales, const int8_t* q, const __half2* ds, int k) {
    const int token = threadIdx.x >> 2;
    const int part = threadIdx.x & 3;
    const uint4 v = load_iq_wmma_values(q, k);
    __builtin_memcpy(&x[token][part * 16], &v, sizeof(v));
    if (part < 2)
        scales[part * kIqWmmaTokens + token] = ds ? __low2half(ds[(k >> 5) + part]) : __float2half(0.0f);
}

// Down can overlap both global reads with the expert weight decode.
struct IqWmmaActivation {
    uint4 values;
    __half scale;

    __device__ __forceinline__ void load(const int8_t* q, const __half2* ds, int k) {
        const int part = threadIdx.x & 3;
        values = load_iq_wmma_values(q, k);
        scale = __float2half(0.0f);
        if (q && part < 2) scale = __low2half(ds[(k >> 5) + part]);
    }

    __device__ __forceinline__ void store(int8_t (*x)[kIqWmmaStride], __half* scales) const {
        const int token = threadIdx.x >> 2, part = threadIdx.x & 3;
        __builtin_memcpy(&x[token][part * 16], &values, sizeof(values));
        if (part < 2) scales[part * kIqWmmaTokens + token] = scale;
    }
};

// A half-wave owns one 32-row block of a token, two rows per lane.
// Round through FP16 exactly as the separate SwiGLU store and Q8 pass do.
// Only the IQ down projection can use this output. It ignores the Q8 sum.
__device__ __forceinline__ void store_iq_mid_q8(int8_t* q, __half2* ds, float lo, float hi) {
    const int lane = threadIdx.x & 15;
    const float x = __half2float(__float2half_rn(lo));
    const float y = __half2float(__float2half_rn(hi));
    float amax = fmaxf(fabsf(x), fabsf(y));
    #pragma unroll
    for (int d = 8; d; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 16));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    q[lane] = static_cast<int8_t>(__float2int_rn(x * inv));
    q[lane + 16] = static_cast<int8_t>(__float2int_rn(y * inv));
    if (lane == 0) *ds = __floats2half2_rn(amax * (1.0f / 127.0f), 0.0f);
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

    template <bool Split, bool Compact = false, int Stride>
    __device__ __forceinline__ void add(const int8_t (*weights)[Stride], const float (*scales)[4],
                                        const int8_t (*x)[Stride], const __half* ds, int valid_tokens = 32) {
        using Bytes = int __attribute__((ext_vector_type(2)));
        using Sums = int __attribute__((ext_vector_type(8)));
        const int lane = threadIdx.x & 15;
        const int half_k = (threadIdx.x & 16) / 2;
        // Split-scale down already has two token tiles and two integer
        // products live per row. Keep its K32 groups separate.
        constexpr int groups_per_step = Compact || (TokenTiles == 2 && Split) ? 1 : 2;
        #pragma unroll groups_per_step
        for (int sub = 0; sub < 2; ++sub) {
            const int k = sub * 32 + half_k;
            #pragma unroll
            for (int t = 0; t < TokenTiles; ++t) {
                // Each wave takes the same branch. The output store already
                // excludes the missing columns in the last expert tile.
                if (t && valid_tokens <= 16) break;
                Bytes a0, a1;
                __builtin_memcpy(&a0, &x[16 * t + lane][k], sizeof(a0));
                __builtin_memcpy(&a1, &x[16 * t + lane][k + 16], sizeof(a1));
                __half scale[8];
                __builtin_memcpy(scale, ds + sub * kIqWmmaTokens + token(t, 0), sizeof(scale));
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    // Limit live WMMA results when processing two token
                    // tiles or two independent scales per row.
                    if constexpr (!Compact && (TokenTiles == 2 || Split)) __builtin_amdgcn_sched_barrier(0);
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
