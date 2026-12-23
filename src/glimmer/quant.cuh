#pragma once

#include "model.hpp"
#include "../q4k.cuh"
#include "../qwen4/iq_lowbit.cuh"
#include "../ik2/ik2_iq_tables.h"

#include <cuda_fp16.h>

namespace glimmer {

static __device__ const uint32_t d_glimmer_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};

__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
#if defined(STRATA_USE_HIP)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
    return qwen4::iq_lowbit::half_bits_to_float(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

// Decode one 32-weight group `ib32` (0..7) of a 256-weight super-block at `blk` into
// 8 packed int8x4 words `w[0..7]` plus scales `db0` (for w[0..3]), `db1` (for w[4..7])
// and optional offset `dm` (subtracts `dm * sum_y` for Q4_K / Q5_K).
template <uint32_t Type>
__device__ __forceinline__ void decode32_i8(const uint8_t* __restrict__ blk, int ib32,
                                            int32_t w[8], float& db0, float& db1, float& dm) {
    using namespace qwen4::iq_lowbit;
    dm = 0.0f;
    if constexpr (Type == kTypeQ4_0) {
        const uint8_t* qblk = blk + ib32 * 18;
        db0 = db1 = load_f16_unaligned(qblk);
        const uint8_t* qs = qblk + 2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b0 = qs[k * 4 + 0];
            const uint32_t b1 = qs[k * 4 + 1];
            const uint32_t b2 = qs[k * 4 + 2];
            const uint32_t b3 = qs[k * 4 + 3];
            const uint32_t lo = uint32_t(uint8_t(int8_t(int(b0 & 15u) - 8)))
                              | (uint32_t(uint8_t(int8_t(int(b1 & 15u) - 8))) << 8)
                              | (uint32_t(uint8_t(int8_t(int(b2 & 15u) - 8))) << 16)
                              | (uint32_t(uint8_t(int8_t(int(b3 & 15u) - 8))) << 24);
            const uint32_t hi = uint32_t(uint8_t(int8_t(int(b0 >> 4) - 8)))
                              | (uint32_t(uint8_t(int8_t(int(b1 >> 4) - 8))) << 8)
                              | (uint32_t(uint8_t(int8_t(int(b2 >> 4) - 8))) << 16)
                              | (uint32_t(uint8_t(int8_t(int(b3 >> 4) - 8))) << 24);
            w[k + 0] = int32_t(lo);
            w[k + 4] = int32_t(hi);
        }
    } else if constexpr (Type == kTypeQ4K) {
        const float d = load_f16_unaligned(blk);
        const float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* s = blk + 4;
        const int sc = ib32 < 4 ? (s[ib32] & 63) : ((s[ib32 + 4] & 15) | ((s[ib32 - 4] >> 6) << 4));
        const int m  = ib32 < 4 ? (s[ib32 + 4] & 63) : ((s[ib32 + 4] >> 4) | ((s[ib32] >> 6) << 4));
        db0 = db1 = d * float(sc);
        dm = dmin * float(m);
        const uint8_t* qs = blk + 16 + (ib32 >> 1) * 32;
        const int shift = (ib32 & 1) * 4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t b0 = (qs[k * 4 + 0] >> shift) & 15u;
            const uint32_t b1 = (qs[k * 4 + 1] >> shift) & 15u;
            const uint32_t b2 = (qs[k * 4 + 2] >> shift) & 15u;
            const uint32_t b3 = (qs[k * 4 + 3] >> shift) & 15u;
            w[k] = int32_t(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    } else if constexpr (Type == kTypeQ5K) {
        const float d = load_f16_unaligned(blk);
        const float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* s = blk + 4;
        const int sc = ib32 < 4 ? (s[ib32] & 63) : ((s[ib32 + 4] & 15) | ((s[ib32 - 4] >> 6) << 4));
        const int m  = ib32 < 4 ? (s[ib32 + 4] & 63) : ((s[ib32 + 4] >> 4) | ((s[ib32] >> 6) << 4));
        db0 = db1 = d * float(sc);
        dm = dmin * float(m);
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + (ib32 >> 1) * 32;
        const int shift = (ib32 & 1) * 4;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t b0 = ((qs[k * 4 + 0] >> shift) & 15u) | (((qh[k * 4 + 0] >> ib32) & 1u) << 4);
            const uint32_t b1 = ((qs[k * 4 + 1] >> shift) & 15u) | (((qh[k * 4 + 1] >> ib32) & 1u) << 4);
            const uint32_t b2 = ((qs[k * 4 + 2] >> shift) & 15u) | (((qh[k * 4 + 2] >> ib32) & 1u) << 4);
            const uint32_t b3 = ((qs[k * 4 + 3] >> shift) & 15u) | (((qh[k * 4 + 3] >> ib32) & 1u) << 4);
            w[k] = int32_t(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    } else if constexpr (Type == kTypeQ6K) {
        const int n = ib32 >> 2;
        const int qd = ib32 & 3;
        const uint8_t* ql = blk + n * 64 + ((qd & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + n * 8);
        const float d = load_f16_unaligned(blk + 208);
        db0 = d * float(sc[2 * qd + 0]);
        db1 = d * float(sc[2 * qd + 1]);
        const int lo_shift = (qd >= 2) ? 4 : 0;
        const int hi_shift = 2 * qd;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t packed = 0;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int l = k * 4 + r;
                const int q = int((ql[l] >> lo_shift) & 15u) | (int((qh[l] >> hi_shift) & 3u) << 4);
                packed |= uint32_t(uint8_t(int8_t(q - 32))) << (8 * r);
            }
            w[k] = int32_t(packed);
        }
    } else if constexpr (Type == kTypeIQ3S) {
        const float d = load_f16_unaligned(blk);
        const uint32_t sc = (blk[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15u;
        db0 = db1 = d * float(1u + 2u * sc);
        const uint32_t qh = blk[66 + ib32];
        const uint8_t* qs = blk + 2 + 8 * ib32;
        const uint8_t* sg = blk + 74 + 4 * ib32;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx0 = uint32_t(qs[2 * l + 0]) | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t idx1 = uint32_t(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u);
            const uint32_t s8 = sg[l];
            w[2 * l + 0] = sign_u8x4_i8<false>(__ldg(d_iq3s_grid + idx0), s8);
            w[2 * l + 1] = sign_u8x4_i8<false>(__ldg(d_iq3s_grid + idx1), s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ2XS) {
        const float d = load_f16_unaligned(blk);
        const uint32_t scb = blk[66 + ib32];
        db0 = d * (0.5f + float(scb & 15u)) * 0.25f;
        db1 = d * (0.5f + float(scb >> 4)) * 0.25f;
        const uint8_t* qp = blk + 2 + 8 * ib32;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = uint32_t(qp[2 * l]) | (uint32_t(qp[2 * l + 1]) << 8);
            const uint32_t s8 = signs8(q >> 9);
            const uint64_t g = __ldg(d_iq2xs_grid + (q & 511u));
            w[2 * l + 0] = sign_u8x4_i8<false>(uint32_t(g), s8);
            w[2 * l + 1] = sign_u8x4_i8<false>(uint32_t(g >> 32), s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ2S) {
        const float d = load_f16_unaligned(blk);
        const uint32_t scb = blk[74 + ib32];
        db0 = d * (0.5f + float(scb & 15u)) * 0.25f;
        db1 = d * (0.5f + float(scb >> 4)) * 0.25f;
        const uint32_t qh = blk[66 + ib32];
        const uint8_t* qs = blk + 2 + 4 * ib32;
        const uint8_t* sg = blk + 34 + 4 * ib32;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t s8 = sg[l];
            const uint64_t g = __ldg(d_iq2s_grid + idx);
            w[2 * l + 0] = sign_u8x4_i8<false>(uint32_t(g), s8);
            w[2 * l + 1] = sign_u8x4_i8<false>(uint32_t(g >> 32), s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ2XXS) {
        const float d = load_f16_unaligned(blk);
        const uint8_t* q = blk + 2 + 8 * ib32;
        const uint32_t aux = uint32_t(q[4]) | (uint32_t(q[5]) << 8) |
                             (uint32_t(q[6]) << 16) | (uint32_t(q[7]) << 24);
        db0 = db1 = d * (0.5f + float(aux >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s8 = signs8((aux >> (7 * l)) & 127u);
            const uint64_t g = __ldg(d_iq2xxs_grid + q[l]);
            w[2 * l + 0] = sign_u8x4_i8<false>(uint32_t(g), s8);
            w[2 * l + 1] = sign_u8x4_i8<false>(uint32_t(g >> 32), s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ3XXS) {
        const float d = load_f16_unaligned(blk);
        const uint8_t* qs = blk + 2 + 8 * ib32;
        const uint8_t* auxp = blk + 66 + 4 * ib32;
        const uint32_t aux = uint32_t(auxp[0]) | (uint32_t(auxp[1]) << 8) |
                             (uint32_t(auxp[2]) << 16) | (uint32_t(auxp[3]) << 24);
        db0 = db1 = d * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s8 = signs8((aux >> (7 * l)) & 127u);
            const uint32_t g0 = __ldg(d_glimmer_iq3xxs_grid + qs[2 * l + 0]);
            const uint32_t g1 = __ldg(d_glimmer_iq3xxs_grid + qs[2 * l + 1]);
            w[2 * l + 0] = sign_u8x4_i8<false>(g0, s8);
            w[2 * l + 1] = sign_u8x4_i8<false>(g1, s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ4XS) {
        const float d = load_f16_unaligned(blk);
        const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
        const int ls = ((blk[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | int(((sh >> (2 * ib32)) & 3u) << 4);
        db0 = db1 = d * float(ls - 32);
        const uint8_t* qs = blk + 8 + 16 * ib32;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = uint32_t(qs[k * 4 + 0]) | (uint32_t(qs[k * 4 + 1]) << 8) |
                                (uint32_t(qs[k * 4 + 2]) << 16) | (uint32_t(qs[k * 4 + 3]) << 24);
            w[k + 0] = pack_iq4nl_4(q4 & 0x0F0F0F0Fu);
            w[k + 4] = pack_iq4nl_4((q4 >> 4) & 0x0F0F0F0Fu);
        }
    }
}

// Quantize [n, cols] FP32 activations (with optional fused SwiGLU) to Q8_1 (32-element groups).
__global__ void quantize_q8_1_swiglu_kernel(const float* __restrict__ src, const float* __restrict__ up,
                                            int8_t* __restrict__ q, half2* __restrict__ ds, int groups) {
    const int g = blockIdx.x * blockDim.y + threadIdx.y;
    if (g >= groups) return;
    const int lane = threadIdx.x;
    const int idx = g * 32 + lane;
    float v = src[idx];
    if (up) {
        const float s = v / (1.0f + expf(-v));
        v = s * up[idx];
    }
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int qi = __float2int_rn(v * inv);
    q[idx] = static_cast<int8_t>(qi);
    int sum = qi;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
    if (lane == 0) ds[g] = __floats2half2_rn(scale, scale * float(sum));
}

// Generic embedding lookup for any supported 256-weight quantized type.
// Grid: dim3(width / 256, n), Block: 32 (one warp decodes all 8 groups of 32 weights).
template <uint32_t Type>
__global__ void embed_quant_kernel(const uint8_t* __restrict__ weights, const int* __restrict__ ids,
                                   float* __restrict__ out) {
    constexpr size_t bbytes = quant_block_bytes(Type);
    const int tok = blockIdx.y;
    const int blk_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t row_bytes = size_t(width / 256) * bbytes;
    const uint8_t* blk = weights + size_t(ids[tok]) * row_bytes + size_t(blk_idx) * bbytes;
    // 8 lanes each decode one ib32 group; write 32 floats per group.
    if (lane < 8) {
        int32_t w[8];
        float db0, db1, dm;
        decode32_i8<Type>(blk, lane, w, db0, db1, dm);
        float* dst = out + tok * width + blk_idx * 256 + lane * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float db = (k < 4) ? db0 : db1;
            const uint32_t u = static_cast<uint32_t>(w[k]);
            dst[k * 4 + 0] = float(int8_t(u & 0xFFu)) * db - dm;
            dst[k * 4 + 1] = float(int8_t((u >> 8) & 0xFFu)) * db - dm;
            dst[k * 4 + 2] = float(int8_t((u >> 16) & 0xFFu)) * db - dm;
            dst[k * 4 + 3] = float(int8_t((u >> 24) & 0xFFu)) * db - dm;
        }
    }
}

// Multi-column weight-reuse GEMV for decode (N=1) and DFlash-2 verification (N=2..8).
// Each warp processes `RowsPerBlock` output rows, decoding each 32-weight group ONCE
// and dotting against all `N` Q8_1 input vectors using int4 loads + dp4a.
template <uint32_t Type, int N, int RowsPerBlock>
__global__ void gemv_quant_q8_1_kernel(const uint8_t* __restrict__ weights,
                                       const int8_t* __restrict__ yq, const half2* __restrict__ yds,
                                       float* __restrict__ out, int cols, int rows, int n_active) {
    constexpr size_t bbytes = quant_block_bytes(Type);
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * RowsPerBlock;
    if (row0 >= rows) return;
    const int lane = threadIdx.x;
    const int n_blocks = cols / 256;
    const size_t row_stride = size_t(n_blocks) * bbytes;
    const int y_groups = cols / 32;

    float acc[N][RowsPerBlock];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int r = 0; r < RowsPerBlock; ++r) acc[j][r] = 0.0f;

    // 32 lanes walk the cols/32 groups: each lane handles ib32 = lane & 7 of super-block (lane >> 3) + 4*iter.
    for (int g = lane; g < y_groups; g += 32) {
        const int b = g >> 3;
        const int ib32 = g & 7;
#pragma unroll
        for (int r = 0; r < RowsPerBlock; ++r) {
            const int row = row0 + r;
            if (row >= rows) continue;
            int32_t w[8];
            float db0, db1, dm;
            decode32_i8<Type>(weights + size_t(row) * row_stride + size_t(b) * bbytes, ib32, w, db0, db1, dm);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int jj = (j < n_active) ? j : 0;
                const int yg = jj * y_groups + g;
                const int4* yp = reinterpret_cast<const int4*>(yq + size_t(yg) * 32);
                const int4 u0 = yp[0];
                const int4 u1 = yp[1];
                int32_t s0 = 0, s1 = 0;
                s0 = dp4a_i8(w[0], u0.x, s0);
                s0 = dp4a_i8(w[1], u0.y, s0);
                s0 = dp4a_i8(w[2], u0.z, s0);
                s0 = dp4a_i8(w[3], u0.w, s0);
                s1 = dp4a_i8(w[4], u1.x, s1);
                s1 = dp4a_i8(w[5], u1.y, s1);
                s1 = dp4a_i8(w[6], u1.z, s1);
                s1 = dp4a_i8(w[7], u1.w, s1);
                const float2 ds = __half22float2(yds[yg]);
                if constexpr (Type == kTypeQ4K || Type == kTypeQ5K) {
                    acc[j][r] += ds.x * db0 * float(s0 + s1) - dm * ds.y;
                } else if constexpr (Type == kTypeIQ2XS || Type == kTypeIQ2S || Type == kTypeQ6K) {
                    acc[j][r] += ds.x * (db0 * float(s0) + db1 * float(s1));
                } else {
                    acc[j][r] += ds.x * db0 * float(s0 + s1);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < N; ++j) {
        if (j >= n_active) continue;
#pragma unroll
        for (int r = 0; r < RowsPerBlock; ++r) {
            const int row = row0 + r;
            if (row >= rows) continue;
            float sum = acc[j][r];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
            if (lane == 0) out[size_t(j) * rows + row] = sum;
        }
    }
}

// LDS-tiled dp4a prefill GEMM for mixed-quant weights (no Wave32 MMA emulation, 0 spills on RDNA 2).
// Block: 256 threads (8 warps), Tile: 128 rows x 64 tokens, K step: 64 (2 Q8_1 groups per barrier).
// Each thread computes a 4x8 micro-tile (32 accumulators) using int4 (ds_read_b128) LDS loads
// with bank-conflict-free [3] padding (10.7 dp4a instructions per ds_read_b128).
template <uint32_t Type>
__launch_bounds__(256)
__global__ void gemm_quant_q8_1_prefill_kernel(const uint8_t* __restrict__ weights,
                                               const int8_t* __restrict__ yq, const half2* __restrict__ yds,
                                               float* __restrict__ out, int cols, int rows, int n) {
    constexpr size_t bbytes = quant_block_bytes(Type);
    const int row0 = blockIdx.x * 128;
    const int col0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_blocks = cols / 256;
    const size_t row_stride = size_t(n_blocks) * bbytes;
    const int y_groups = cols / 32;

    // [3] int4 padding gives 48-byte (12-bank) row stride -> 0 bank conflicts on int4 reads.
    __shared__ int4   s_w[2][128][3];
    __shared__ float  s_db0[2][128];
    __shared__ float  s_db1[2][128];
    __shared__ float  s_dm[2][128];
    __shared__ int4   s_y[2][64][3];
    __shared__ float2 s_ds[2][64];

    // 8 warps cover 128x64 as 4x2 warps of 32x32.
    // Within each 32-lane warp (32 rows x 32 cols):
    //   r_lane = lane & 7  -> 4 rows: m_warp + r_lane + 8*{0,1,2,3}
    //   c_lane = lane >> 3 -> 8 cols: n_warp + c_lane + 4*{0..7}
    const int m_warp = (warp >> 1) * 32;
    const int n_warp = (warp & 1) * 32;
    const int r_base = m_warp + (lane & 7);
    const int c_base = n_warp + (lane >> 3);

    const int load_r = tid >> 1;   // 0..127
    const int load_sub = tid & 1;  // 0..1

    float acc[4][8] = {};

    for (int g0 = 0; g0 < y_groups; g0 += 2) {
        const int g = g0 + load_sub;
        const int b = g >> 3;
        const int ib32 = g & 7;

        const int row = row0 + load_r;
        if (row < rows) {
            int32_t w[8];
            float db0, db1, dm;
            decode32_i8<Type>(weights + size_t(row) * row_stride + size_t(b) * bbytes, ib32, w, db0, db1, dm);
            s_w[load_sub][load_r][0] = make_int4(w[0], w[1], w[2], w[3]);
            s_w[load_sub][load_r][1] = make_int4(w[4], w[5], w[6], w[7]);
            s_db0[load_sub][load_r] = db0;
            s_db1[load_sub][load_r] = db1;
            s_dm[load_sub][load_r] = dm;
        }

        if (tid < 128) {
            const int tc = tid >> 1;   // 0..63
            const int sub = tid & 1;   // 0..1
            const int col = col0 + tc;
            if (col < n) {
                const int yg = col * y_groups + (g0 + sub);
                const int4* yp = reinterpret_cast<const int4*>(yq + size_t(yg) * 32);
                s_y[sub][tc][0] = yp[0];
                s_y[sub][tc][1] = yp[1];
                s_ds[sub][tc] = __half22float2(yds[yg]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int4 w0[4], w1[4];
            float db0[4], db1[4], dm[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r = r_base + ri * 8;
                w0[ri] = s_w[sub][r][0];
                w1[ri] = s_w[sub][r][1];
                db0[ri] = s_db0[sub][r];
                db1[ri] = s_db1[sub][r];
                dm[ri]  = s_dm[sub][r];
            }
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c = c_base + ci * 4;
                const int4 y0 = s_y[sub][c][0];
                const int4 y1 = s_y[sub][c][1];
                const float2 ds = s_ds[sub][c];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int32_t s0 = 0, s1 = 0;
                    s0 = dp4a_i8(w0[ri].x, y0.x, s0);
                    s0 = dp4a_i8(w0[ri].y, y0.y, s0);
                    s0 = dp4a_i8(w0[ri].z, y0.z, s0);
                    s0 = dp4a_i8(w0[ri].w, y0.w, s0);
                    s1 = dp4a_i8(w1[ri].x, y1.x, s1);
                    s1 = dp4a_i8(w1[ri].y, y1.y, s1);
                    s1 = dp4a_i8(w1[ri].z, y1.z, s1);
                    s1 = dp4a_i8(w1[ri].w, y1.w, s1);
                    if constexpr (Type == kTypeQ4K || Type == kTypeQ5K) {
                        acc[ri][ci] += ds.x * db0[ri] * float(s0 + s1) - dm[ri] * ds.y;
                    } else if constexpr (Type == kTypeIQ2XS || Type == kTypeIQ2S || Type == kTypeQ6K) {
                        acc[ri][ci] += ds.x * (db0[ri] * float(s0) + db1[ri] * float(s1));
                    } else {
                        acc[ri][ci] += ds.x * db0[ri] * float(s0 + s1);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        const int col = col0 + c_base + ci * 4;
        if (col >= n) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row0 + r_base + ri * 8;
            if (row < rows) out[size_t(col) * rows + row] = acc[ri][ci];
        }
    }
}

// LDS-tiled dp4a GEMM for DFlash-2 tree verification / draft (n = 9..16): 64 rows x 16 tokens, 128 threads, K step 64.
// All 128 threads decode 64 rows x 2 groups in parallel (2 adjacent lanes share one super-block in L1).
template <uint32_t Type>
__launch_bounds__(128)
__global__ void gemm_quant_q8_1_tile16_kernel(const uint8_t* __restrict__ weights,
                                              const int8_t* __restrict__ yq, const half2* __restrict__ yds,
                                              float* __restrict__ out, int cols, int rows, int n) {
    constexpr size_t bbytes = quant_block_bytes(Type);
    const int row0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_blocks = cols / 256;
    const size_t row_stride = size_t(n_blocks) * bbytes;
    const int y_groups = cols / 32;

    __shared__ int32_t s_w[2][64][8];
    __shared__ float   s_db0[2][64];
    __shared__ float   s_db1[2][64];
    __shared__ float   s_dm[2][64];
    __shared__ int32_t s_y[2][16][8];
    __shared__ float2  s_ds[2][16];

    const int r_base = warp * 16 + (lane & 7);
    const int c_base = lane >> 3;

    const int load_r = tid >> 1;   // 0..63
    const int load_sub = tid & 1;  // 0..1

    float acc[2][4] = {};

    for (int g0 = 0; g0 < y_groups; g0 += 2) {
        const int g = g0 + load_sub;
        const int b = g >> 3;
        const int ib32 = g & 7;

        const int row = row0 + load_r;
        if (row < rows) {
            int32_t w[8];
            float db0, db1, dm;
            decode32_i8<Type>(weights + size_t(row) * row_stride + size_t(b) * bbytes, ib32, w, db0, db1, dm);
#pragma unroll
            for (int k = 0; k < 8; ++k) s_w[load_sub][load_r][k] = w[k];
            s_db0[load_sub][load_r] = db0;
            s_db1[load_sub][load_r] = db1;
            s_dm[load_sub][load_r] = dm;
        }
        if (tid < 32) {
            const int tc = tid >> 1;
            const int sub = tid & 1;
            if (tc < n) {
                const int yg = tc * y_groups + (g0 + sub);
                const int4* yp = reinterpret_cast<const int4*>(yq + size_t(yg) * 32);
                const int4 u0 = yp[0];
                const int4 u1 = yp[1];
                s_y[sub][tc][0] = u0.x; s_y[sub][tc][1] = u0.y; s_y[sub][tc][2] = u0.z; s_y[sub][tc][3] = u0.w;
                s_y[sub][tc][4] = u1.x; s_y[sub][tc][5] = u1.y; s_y[sub][tc][6] = u1.z; s_y[sub][tc][7] = u1.w;
                s_ds[sub][tc] = __half22float2(yds[yg]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = r_base + ri * 8;
                const int32_t w0 = s_w[sub][r][0], w1 = s_w[sub][r][1], w2 = s_w[sub][r][2], w3 = s_w[sub][r][3];
                const int32_t w4 = s_w[sub][r][4], w5 = s_w[sub][r][5], w6 = s_w[sub][r][6], w7 = s_w[sub][r][7];
                const float db0 = s_db0[sub][r];
                const float db1 = s_db1[sub][r];
                const float dm  = s_dm[sub][r];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int c = c_base + ci * 4;
                    int32_t s0 = 0, s1 = 0;
                    s0 = dp4a_i8(w0, s_y[sub][c][0], s0);
                    s0 = dp4a_i8(w1, s_y[sub][c][1], s0);
                    s0 = dp4a_i8(w2, s_y[sub][c][2], s0);
                    s0 = dp4a_i8(w3, s_y[sub][c][3], s0);
                    s1 = dp4a_i8(w4, s_y[sub][c][4], s1);
                    s1 = dp4a_i8(w5, s_y[sub][c][5], s1);
                    s1 = dp4a_i8(w6, s_y[sub][c][6], s1);
                    s1 = dp4a_i8(w7, s_y[sub][c][7], s1);
                    const float2 ds = s_ds[sub][c];
                    if constexpr (Type == kTypeQ4K || Type == kTypeQ5K) {
                        acc[ri][ci] += ds.x * db0 * float(s0 + s1) - dm * ds.y;
                    } else if constexpr (Type == kTypeIQ2XS || Type == kTypeIQ2S || Type == kTypeQ6K) {
                        acc[ri][ci] += ds.x * (db0 * float(s0) + db1 * float(s1));
                    } else {
                        acc[ri][ci] += ds.x * db0 * float(s0 + s1);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const int col = c_base + ci * 4;
        if (col >= n) continue;
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int row = row0 + r_base + ri * 8;
            if (row < rows) out[size_t(col) * rows + row] = acc[ri][ci];
        }
    }
}

template <uint32_t Type>
inline void launch_quant_matmul_typed(const uint8_t* weights, const int8_t* yq, const half2* yds,
                                      float* out, int cols, int rows, int n, cudaStream_t stream) {
    if (n == 1) {
        constexpr int rpb = (Type == kTypeIQ2XXS || Type == kTypeIQ2XS || Type == kTypeIQ2S || Type == kTypeIQ3XXS) ? 2 : 1;
        constexpr int warps = 4;
        const int blocks = (rows + warps * rpb - 1) / (warps * rpb);
        gemv_quant_q8_1_kernel<Type, 1, rpb><<<blocks, dim3(32, warps), 0, stream>>>(
            weights, yq, yds, out, cols, rows, 1);
    } else if (n <= 4) {
        constexpr int rpb = 2;
        constexpr int warps = 4;
        const int blocks = (rows + warps * rpb - 1) / (warps * rpb);
        gemv_quant_q8_1_kernel<Type, 4, rpb><<<blocks, dim3(32, warps), 0, stream>>>(
            weights, yq, yds, out, cols, rows, n);
    } else if (n <= 6) {
        constexpr int rpb = 2;
        constexpr int warps = 4;
        const int blocks = (rows + warps * rpb - 1) / (warps * rpb);
        gemv_quant_q8_1_kernel<Type, 6, rpb><<<blocks, dim3(32, warps), 0, stream>>>(
            weights, yq, yds, out, cols, rows, n);
    } else if (n <= 8) {
        constexpr int rpb = 2;
        constexpr int warps = 4;
        const int blocks = (rows + warps * rpb - 1) / (warps * rpb);
        gemv_quant_q8_1_kernel<Type, 8, rpb><<<blocks, dim3(32, warps), 0, stream>>>(
            weights, yq, yds, out, cols, rows, n);
    } else if (n <= 16) {
        const int blocks = (rows + 63) / 64;
        gemm_quant_q8_1_tile16_kernel<Type><<<blocks, 128, 0, stream>>>(
            weights, yq, yds, out, cols, rows, n);
    } else {
        const dim3 grid((rows + 127) / 128, (n + 63) / 64);
        gemm_quant_q8_1_prefill_kernel<Type><<<grid, 256, 0, stream>>>(
            weights, yq, yds, out, cols, rows, n);
    }
}

inline void launch_quant_matmul(uint32_t type, const uint8_t* weights, const int8_t* yq, const half2* yds,
                                float* out, int cols, int rows, int n, cudaStream_t stream) {
    switch (type) {
        case kTypeQ4_0:   launch_quant_matmul_typed<kTypeQ4_0>  (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeQ4K:    launch_quant_matmul_typed<kTypeQ4K>   (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeQ5K:    launch_quant_matmul_typed<kTypeQ5K>   (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeQ6K:    launch_quant_matmul_typed<kTypeQ6K>   (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeIQ2XXS: launch_quant_matmul_typed<kTypeIQ2XXS>(weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeIQ2XS:  launch_quant_matmul_typed<kTypeIQ2XS> (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeIQ3XXS: launch_quant_matmul_typed<kTypeIQ3XXS>(weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeIQ3S:   launch_quant_matmul_typed<kTypeIQ3S>  (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeIQ2S:   launch_quant_matmul_typed<kTypeIQ2S>  (weights, yq, yds, out, cols, rows, n, stream); break;
        case kTypeIQ4XS:  launch_quant_matmul_typed<kTypeIQ4XS> (weights, yq, yds, out, cols, rows, n, stream); break;
        default: break;
    }
}

inline void launch_embed_quant(uint32_t type, const uint8_t* weights, const int* ids,
                               float* out, int n, cudaStream_t stream) {
    const dim3 grid(width / 256, n);
    switch (type) {
        case kTypeQ4_0:   embed_quant_kernel<kTypeQ4_0>  <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeQ4K:    embed_quant_kernel<kTypeQ4K>   <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeQ5K:    embed_quant_kernel<kTypeQ5K>   <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeQ6K:    embed_quant_kernel<kTypeQ6K>   <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ2XXS: embed_quant_kernel<kTypeIQ2XXS><<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ2XS:  embed_quant_kernel<kTypeIQ2XS> <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ3XXS: embed_quant_kernel<kTypeIQ3XXS><<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ3S:   embed_quant_kernel<kTypeIQ3S>  <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ2S:   embed_quant_kernel<kTypeIQ2S>  <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ4XS:  embed_quant_kernel<kTypeIQ4XS> <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        default: break;
    }
}

} // namespace glimmer
