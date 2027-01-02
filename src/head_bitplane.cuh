#pragma once

// Exact 2-stage bit-plane LM head for CUDA sm_80+ (Q8_0, Q6_K, Q4_K, Q5_K).
//
// Architecture:
//   - Load-time repack converts each 16-row tile into a coalesced 4-bit nibble plane
//     `hi_tiled` (~50% bandwidth) + `d_tiled` (+ `m_tiled` for Q4_K/Q5_K) + 8-group
//     FP16 rounded-up Cauchy-Schwarz residual L2 norms `rho_sb` + per-row `w_norm`
//     (bounds FP32 activation quantization error).
//   - For Q8_0 in split-plane mode, `w = 16*hi4 + (w & 15)` partitions the weights
//     losslessly into `hi_tiled` + `lo_tiled` + `d_tiled`, replacing the planar Q8_0
//     matrix with only ~4.4 MiB net VRAM overhead (for 201k x 2304) and zero transient
//     load spike.
//   - Stage 1: INT8 Tensor Core (`mma.sync.aligned.m16n8k32`, sm_80+) streams only
//     `hi_tiled` across T=1..16 tokens simultaneously, computing guaranteed per-tile
//     upper bounds `tile_hi[t][tile]` and tracking top-1 approximate row `d_seed_best[t]`.
//   - Seed pass: 1 warp/token evaluates exact FP32 dot product of `d_seed_best[t]` and
//     raises `d_max_lo[t]` to tighten pruning by ~2x.
//   - Stage 2: scans `tile_hi[t][tile] >= d_max_lo[t]` and evaluates the exact FP32 dot
//     product ONLY on surviving 16-row tiles, reducing argmax via order-preserving
//     64-bit `atomicMax` (lowest row index wins ties).
//   - 100% CUDA Graph capturable (zero host syncs, zero dynamic allocations during decode).

#include "head_bitplane_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#ifndef STRATA_USE_HIP
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace tintero::bitplane {

#ifdef STRATA_USE_HIP

struct HeadBitplane {
    static constexpr int kMaxT = tintero::bitplane::kMaxT;
    static constexpr int kMaxTopK = 20;
    static bool supported() { return false; }
    bool ready() const { return false; }
    bool topk_ready() const { return false; }
    bool prepare_topk() { return false; }
    bool owns_q8_planes() const { return false; }
    size_t total_bytes() const { return 0; }
    size_t net_extra_bytes() const { return 0; }
    int quant_type() const { return 0; }
    int vocab_rows() const { return 0; }
    int matrix_rows() const { return 0; }
    void free() {}
};

#else

namespace detail {

enum SrcKind : int {
    kSrcQ8Split = 0,
    kSrcQ8Planar = 1,
    kSrcQ8Raw = 2,
    kSrcQ6K = 3,
    kSrcQ4K = 4,
    kSrcQ5K = 5,
};

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float u32_ordered_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return (static_cast<unsigned long long>(float_to_u32_ordered(val)) << 32) |
           static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(row));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up_dev(float v) {
    if (!(v > 0.0f)) return 0u;
    if (!isfinite(v) || v > 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7C00u) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4_dev(uint16_t p) {
    const uint32_t v = static_cast<uint32_t>(p & 0x000Fu) |
                       (static_cast<uint32_t>(p & 0x00F0u) << 4) |
                       (static_cast<uint32_t>(p & 0x0F00u) << 8) |
                       (static_cast<uint32_t>(p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ uint32_t combine_hi4_lo4_x4_dev(uint16_t hi16, uint16_t lo16) {
    const uint32_t hi = static_cast<uint32_t>(hi16 & 0x000Fu) |
                        (static_cast<uint32_t>(hi16 & 0x00F0u) << 4) |
                        (static_cast<uint32_t>(hi16 & 0x0F00u) << 8) |
                        (static_cast<uint32_t>(hi16 & 0xF000u) << 12);
    const uint32_t lo = static_cast<uint32_t>(lo16 & 0x000Fu) |
                        (static_cast<uint32_t>(lo16 & 0x00F0u) << 4) |
                        (static_cast<uint32_t>(lo16 & 0x0F00u) << 8) |
                        (static_cast<uint32_t>(lo16 & 0xF000u) << 12);
    return (hi << 4) | lo;
}

__device__ __forceinline__ uint16_t pack_q8_hi4_dev(const int8_t* qs, int k0) {
    const uint16_t h0 = static_cast<uint16_t>((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = static_cast<uint16_t>((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = static_cast<uint16_t>((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = static_cast<uint16_t>((qs[k0 + 3] >> 4) & 0xF);
    return static_cast<uint16_t>(h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__device__ __forceinline__ uint16_t pack_q8_lo4_dev(const int8_t* qs, int k0) {
    const uint16_t l0 = static_cast<uint16_t>(qs[k0 + 0] & 0xF);
    const uint16_t l1 = static_cast<uint16_t>(qs[k0 + 1] & 0xF);
    const uint16_t l2 = static_cast<uint16_t>(qs[k0 + 2] & 0xF);
    const uint16_t l3 = static_cast<uint16_t>(qs[k0 + 3] & 0xF);
    return static_cast<uint16_t>(l0 | (l1 << 4) | (l2 << 8) | (l3 << 12));
}

__device__ __forceinline__ float load_half_u8_dev(const uint8_t* p) {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ---- Load-time repack kernels ----

// Streamed Q8_0 raw GGUF blocks -> hi_tiled [+ lo_tiled when WRITE_LO] + d_tiled + rho_sb + w_norm.
// Processes `chunk_tiles` tiles starting at `tile_offset`; `src_chunk` starts at row `tile_offset * 16`.
template <bool WRITE_LO>
static __global__ void repack_q8_0_raw_chunk_kernel(const uint8_t* __restrict__ src_chunk,
                                             uint2* __restrict__ hi_tiled,
                                             uint2* __restrict__ lo_tiled,
                                             uint16_t* __restrict__ d_tiled,
                                             uint16_t* __restrict__ rho_sb,
                                             uint16_t* __restrict__ w_norm,
                                             int n_in, int n_out,
                                             int tile_offset, int chunk_tiles) {
    const int local_tile = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (local_tile >= chunk_tiles) return;
    const int tile = tile_offset + local_tile;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int lr0 = local_tile * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src_chunk + static_cast<size_t>(v0 ? lr0 : 0) * static_cast<size_t>(nb) * 34u;
    const uint8_t* src1 = src_chunk + static_cast<size_t>(v1 ? lr1 : 0) * static_cast<size_t>(nb) * 34u;

    double w_sq0 = 0.0, w_sq1 = 0.0;
    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            uint16_t l00 = 0, l01 = 0, l10 = 0, l11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + static_cast<size_t>(b) * 34u;
                const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4_dev(qs, tig * 4);
                p01 = pack_q8_hi4_dev(qs, 16 + tig * 4);
                if constexpr (WRITE_LO) {
                    l00 = pack_q8_lo4_dev(qs, tig * 4);
                    l01 = pack_q8_lo4_dev(qs, 16 + tig * 4);
                }
                if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + g] = d_bits;
                const double d = static_cast<double>(__half2float(__ushort_as_half(d_bits)));
                int lsq = 0, hsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = static_cast<int>(qs[tig * 4 + j]);
                    const int q1 = static_cast<int>(qs[16 + tig * 4 + j]);
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    const int h0 = 16 * (q0 >> 4) + 8;
                    const int h1 = 16 * (q1 >> 4) + 8;
                    lsq += c0 * c0 + c1 * c1;
                    hsq += h0 * h0 + h1 * h1;
                }
                err_sq0 += d * d * static_cast<double>(lsq);
                w_sq0 += d * d * static_cast<double>(hsq);
            } else if (tig == 0) {
                d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + static_cast<size_t>(b) * 34u;
                const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4_dev(qs, tig * 4);
                p11 = pack_q8_hi4_dev(qs, 16 + tig * 4);
                if constexpr (WRITE_LO) {
                    l10 = pack_q8_lo4_dev(qs, tig * 4);
                    l11 = pack_q8_lo4_dev(qs, 16 + tig * 4);
                }
                if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + 8 + g] = d_bits;
                const double d = static_cast<double>(__half2float(__ushort_as_half(d_bits)));
                int lsq = 0, hsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = static_cast<int>(qs[tig * 4 + j]);
                    const int q1 = static_cast<int>(qs[16 + tig * 4 + j]);
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    const int h0 = 16 * (q0 >> 4) + 8;
                    const int h1 = 16 * (q1 >> 4) + 8;
                    lsq += c0 * c0 + c1 * c1;
                    hsq += h0 * h0 + h1 * h1;
                }
                err_sq1 += d * d * static_cast<double>(lsq);
                w_sq1 += d * d * static_cast<double>(hsq);
            } else if (tig == 0) {
                d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + 8 + g] = 0;
            }
            const size_t cell = (static_cast<size_t>(tile) * nb + b) * 32u + lane;
            hi_tiled[cell] = make_uint2(static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p10) << 16),
                                        static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p11) << 16));
            if constexpr (WRITE_LO) {
                lo_tiled[cell] = make_uint2(static_cast<uint32_t>(l00) | (static_cast<uint32_t>(l10) << 16),
                                            static_cast<uint32_t>(l01) | (static_cast<uint32_t>(l11) << 16));
            }
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[static_cast<size_t>(r0) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq0)) * kBoundSafety);
            if (v1) rho_sb[static_cast<size_t>(r1) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq1)) * kBoundSafety);
        }
    }
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 1);
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 2);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 1);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 2);
    if (tig == 0) {
        if (v0) w_norm[static_cast<size_t>(r0)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq0)) * kBoundSafety);
        if (v1) w_norm[static_cast<size_t>(r1)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq1)) * kBoundSafety);
    }
}

// Attached planar Q8_0 (ik2 Mat::q8 + Mat::q8d) -> hi_tiled + d_tiled + rho_sb + w_norm.
static __global__ void repack_q8_0_planar_kernel(const int8_t* __restrict__ q8,
                                          const uint16_t* __restrict__ q8d,
                                          uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled,
                                          uint16_t* __restrict__ rho_sb,
                                          uint16_t* __restrict__ w_norm,
                                          int n_in, int n_out) {
    const int tile = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int8_t* q0_base = q8 + static_cast<size_t>(v0 ? r0 : 0) * static_cast<size_t>(n_in);
    const int8_t* q1_base = q8 + static_cast<size_t>(v1 ? r1 : 0) * static_cast<size_t>(n_in);
    const uint16_t* d0_base = q8d + static_cast<size_t>(v0 ? r0 : 0) * static_cast<size_t>(nb);
    const uint16_t* d1_base = q8d + static_cast<size_t>(v1 ? r1 : 0) * static_cast<size_t>(nb);

    double w_sq0 = 0.0, w_sq1 = 0.0;
    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint16_t d_bits = d0_base[b];
                const int8_t* qs = q0_base + static_cast<size_t>(b) * 32u;
                p00 = pack_q8_hi4_dev(qs, tig * 4);
                p01 = pack_q8_hi4_dev(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + g] = d_bits;
                const double d = static_cast<double>(__half2float(__ushort_as_half(d_bits)));
                int lsq = 0, hsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = static_cast<int>(qs[tig * 4 + j]);
                    const int q1 = static_cast<int>(qs[16 + tig * 4 + j]);
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    const int h0 = 16 * (q0 >> 4) + 8;
                    const int h1 = 16 * (q1 >> 4) + 8;
                    lsq += c0 * c0 + c1 * c1;
                    hsq += h0 * h0 + h1 * h1;
                }
                err_sq0 += d * d * static_cast<double>(lsq);
                w_sq0 += d * d * static_cast<double>(hsq);
            } else if (tig == 0) {
                d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + g] = 0;
            }
            if (v1) {
                const uint16_t d_bits = d1_base[b];
                const int8_t* qs = q1_base + static_cast<size_t>(b) * 32u;
                p10 = pack_q8_hi4_dev(qs, tig * 4);
                p11 = pack_q8_hi4_dev(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + 8 + g] = d_bits;
                const double d = static_cast<double>(__half2float(__ushort_as_half(d_bits)));
                int lsq = 0, hsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = static_cast<int>(qs[tig * 4 + j]);
                    const int q1 = static_cast<int>(qs[16 + tig * 4 + j]);
                    const int c0 = (q0 & 15) - 8;
                    const int c1 = (q1 & 15) - 8;
                    const int h0 = 16 * (q0 >> 4) + 8;
                    const int h1 = 16 * (q1 >> 4) + 8;
                    lsq += c0 * c0 + c1 * c1;
                    hsq += h0 * h0 + h1 * h1;
                }
                err_sq1 += d * d * static_cast<double>(lsq);
                w_sq1 += d * d * static_cast<double>(hsq);
            } else if (tig == 0) {
                d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + 8 + g] = 0;
            }
            hi_tiled[(static_cast<size_t>(tile) * nb + b) * 32u + lane] =
                make_uint2(static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p10) << 16),
                           static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p11) << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[static_cast<size_t>(r0) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq0)) * kBoundSafety);
            if (v1) rho_sb[static_cast<size_t>(r1) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq1)) * kBoundSafety);
        }
    }
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 1);
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 2);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 1);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 2);
    if (tig == 0) {
        if (v0) w_norm[static_cast<size_t>(r0)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq0)) * kBoundSafety);
        if (v1) w_norm[static_cast<size_t>(r1)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq1)) * kBoundSafety);
    }
}

__device__ __forceinline__ int decode_q6k_elem_dev(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return static_cast<int>(low4 | (hi2 << 4)) - 32;
}

static __global__ void repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src,
                                         uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled,
                                         uint16_t* __restrict__ rho_sb,
                                         uint16_t* __restrict__ w_norm,
                                         int n_in, int n_out) {
    const int tile = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + static_cast<size_t>(v0 ? r0 : 0) * static_cast<size_t>(nsb) * 210u;
    const uint8_t* src1 = src + static_cast<size_t>(v1 ? r1 : 0) * static_cast<size_t>(nsb) * 210u;

    double w_sq0 = 0.0, w_sq1 = 0.0;
    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot,
                              uint16_t& plo, uint16_t& phi, double& esq, double& wsq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 210u;
                    const float d_all = load_half_u8_dev(blk + 208);
                    const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192)[sub1];
                    const float ds0 = d_all * static_cast<float>(sc0);
                    const float ds1 = d_all * static_cast<float>(sc1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w0[j] = ds0 * static_cast<float>(decode_q6k_elem_dev(blk, sub0, tig * 4 + j));
                        w1[j] = ds1 * static_cast<float>(decode_q6k_elem_dev(blk, sub1, tig * 4 + j));
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= static_cast<uint16_t>((q0 & 0xF) << (4 * j));
                    o1 |= static_cast<uint16_t>((q1 & 0xF) << (4 * j));
                    const double wh0 = static_cast<double>(d_q) * static_cast<double>(q0);
                    const double wh1 = static_cast<double>(d_q) * static_cast<double>(q1);
                    const double e0 = static_cast<double>(w0[j]) - wh0;
                    const double e1 = static_cast<double>(w1[j]) - wh1;
                    esq += e0 * e0 + e1 * e1;
                    wsq += wh0 * wh0 + wh1 * wh1;
                }
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0, w_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1, w_sq1);
            hi_tiled[(static_cast<size_t>(tile) * nb + b) * 32u + lane] =
                make_uint2(static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p10) << 16),
                           static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p11) << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[static_cast<size_t>(r0) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq0)) * kBoundSafety);
            if (v1) rho_sb[static_cast<size_t>(r1) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq1)) * kBoundSafety);
        }
    }
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 1);
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 2);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 1);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 2);
    if (tig == 0) {
        if (v0) w_norm[static_cast<size_t>(r0)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq0)) * kBoundSafety);
        if (v1) w_norm[static_cast<size_t>(r1)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq1)) * kBoundSafety);
    }
}

__device__ __forceinline__ void get_scale_min_k4_dev(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4));
    }
}

template <bool IS_Q5K>
static __global__ void repack_q45_k_tiled_kernel(const uint8_t* __restrict__ src,
                                          uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled,
                                          uint16_t* __restrict__ m_tiled,
                                          uint16_t* __restrict__ rho_sb,
                                          uint16_t* __restrict__ w_norm,
                                          int n_in, int n_out) {
    const int tile = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + static_cast<size_t>(v0 ? r0 : 0) * static_cast<size_t>(nsb) * kBlkBytes;
    const uint8_t* src1 = src + static_cast<size_t>(v1 ? r1 : 0) * static_cast<size_t>(nsb) * kBlkBytes;

    double w_sq0 = 0.0, w_sq1 = 0.0;
    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot,
                              uint16_t& plo, uint16_t& phi, double& esq, double& wsq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = 0;
                        m_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + static_cast<size_t>(sb) * kBlkBytes;
                const float d_all = load_half_u8_dev(blk);
                const float m_all = load_half_u8_dev(blk + 2);
                uint8_t sc_u = 0, mn_u = 0;
                get_scale_min_k4_dev(sub, blk + 4, sc_u, mn_u);
                const double d_sub = static_cast<double>(d_all) * static_cast<double>(sc_u);
                const double m_sub = static_cast<double>(m_all) * static_cast<double>(mn_u);
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn(static_cast<float>(d_eff));
                const __half m_h = __float2half_rn(static_cast<float>(off_eff));
                const double d_q = static_cast<double>(__half2float(d_h));
                const double off_q = static_cast<double>(__half2float(m_h));
                if (tig == 0) {
                    d_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = __half_as_ushort(d_h);
                    m_tiled[(static_cast<size_t>(tile) * nb + b) * 16u + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= static_cast<uint16_t>((hi4 & 0xF) << (4 * j));
                            const double wh = d_q * static_cast<double>(hi4) + off_q;
                            const double e = (d_eff - d_q) * static_cast<double>(hi4) + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                            wsq += wh * wh;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= static_cast<uint16_t>((hi4 & 0xF) << (4 * j));
                            const double wh = d_q * static_cast<double>(hi4) + off_q;
                            const double e = (d_eff - d_q) * static_cast<double>(hi4) + (off_eff - off_q);
                            esq += e * e;
                            wsq += wh * wh;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0, w_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1, w_sq1);
            hi_tiled[(static_cast<size_t>(tile) * nb + b) * 32u + lane] =
                make_uint2(static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p10) << 16),
                           static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p11) << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[static_cast<size_t>(r0) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq0)) * kBoundSafety);
            if (v1) rho_sb[static_cast<size_t>(r1) * kRhoGroups + grp] =
                f32_to_f16_round_up_dev(static_cast<float>(sqrt(err_sq1)) * kBoundSafety);
        }
    }
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 1);
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 2);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 1);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 2);
    if (tig == 0) {
        if (v0) w_norm[static_cast<size_t>(r0)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq0)) * kBoundSafety);
        if (v1) w_norm[static_cast<size_t>(r1)] = f32_to_f16_round_up_dev(static_cast<float>(sqrt(w_sq1)) * kBoundSafety);
    }
}

// ---- Per-step Prep kernel: FP32 x -> int8 + FP32 scale, group L2 norms, ||x - x_hat||_2 ----

static __global__ void __launch_bounds__(128) bitplane_prep_f32_kernel(
    const float* __restrict__ x, int n_in, int T,
    int8_t* __restrict__ xq_qs, float* __restrict__ xq_dx, float* __restrict__ x_sum,
    float* __restrict__ x_norm, float* __restrict__ dx_norm, float* __restrict__ x_norm_sb,
    unsigned int* __restrict__ d_max_lo,
    unsigned long long* __restrict__ d_seed_best,
    unsigned long long* __restrict__ d_best) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kRhoGroups;
    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(n_in);
    int8_t* qt = xq_qs + static_cast<size_t>(t) * static_cast<size_t>(n_in);

    double w_grp[kRhoGroups];
#pragma unroll
    for (int g = 0; g < kRhoGroups; ++g) w_grp[g] = 0.0;
    double w_dx_sq = 0.0;
    int local_nf = 0;

    for (int b = warp; b < nb32; b += 4) {
        const float xv = xt[(b << 5) + lane];
        if (!isfinite(xv)) local_nf = 1;
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const bool fin = isfinite(amax);
        const float dx = fin ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (fin && amax > 0.0f) ? max(-127, min(127, __float2int_rn(xv * inv))) : 0;
        qt[(b << 5) + lane] = static_cast<int8_t>(q);

        int qsum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);

        const double xd = static_cast<double>(xv);
        const double err = xd - static_cast<double>(dx) * static_cast<double>(q);
        const double b_x_sq = warp_sum_f64(xd * xd);
        const double b_err_sq = warp_sum_f64(err * err);

        if (lane == 0) {
            xq_dx[static_cast<size_t>(t) * nb32 + b] = dx;
            x_sum[static_cast<size_t>(t) * nb32 + b] = static_cast<float>(qsum) * dx;
            w_grp[b / bpg] += b_x_sq;
            w_dx_sq += b_err_sq;
        }
    }

    local_nf = __any_sync(0xffffffffu, local_nf != 0);
    __shared__ double s_grp[4][kRhoGroups];
    __shared__ double s_dx[4];
    __shared__ int s_nf[4];
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) s_grp[warp][g] = w_grp[g];
        s_dx[warp] = w_dx_sq;
        s_nf[warp] = local_nf;
    }
    __syncthreads();

    if (tid == 0) {
        const int any_nf = s_nf[0] | s_nf[1] | s_nf[2] | s_nf[3];
        double tot = 0.0;
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) {
            const double gs = s_grp[0][g] + s_grp[1][g] + s_grp[2][g] + s_grp[3][g];
            tot += gs;
            x_norm_sb[static_cast<size_t>(t) * kRhoGroups + g] = static_cast<float>(sqrt(gs));
        }
        const double tot_dx = s_dx[0] + s_dx[1] + s_dx[2] + s_dx[3];
        const bool ok = (any_nf == 0) && isfinite(tot) && isfinite(tot_dx);
        x_norm[t] = ok ? static_cast<float>(sqrt(tot)) : __int_as_float(0x7FC00000);
        dx_norm[t] = ok ? static_cast<float>(sqrt(tot_dx)) : __int_as_float(0x7FC00000);
        d_max_lo[t] = ok ? 0u : 0xFFFFFFFFu;
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }
}

// ---- Stage 1 Screen: INT8 Tensor Core m16n8k32 over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (16*hi4 + 8), 1 = Q6_K (zero offset), 2 = Q4_K/Q5_K (m_tiled offset).
template <int MODE, int MAX_NTILES, bool WRITE_AP = false>
static __global__ void __launch_bounds__(128) bitplane_stage1_tc_kernel(
    const uint2* __restrict__ hi_tiled,
    const uint16_t* __restrict__ d_tiled,
    const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb,
    const uint16_t* __restrict__ w_norm,
    const int8_t* __restrict__ xq_qs,
    const float* __restrict__ xq_dx,
    const float* __restrict__ x_sum,
    const float* __restrict__ x_norm,
    const float* __restrict__ dx_norm,
    const float* __restrict__ x_norm_sb,
    int n_in, int n_vocab, int T,
    unsigned int* __restrict__ d_max_lo,
    float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best,
    float* __restrict__ d_tile_ap = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_vocab + 15) >> 4;
    const int tile = static_cast<int>(blockIdx.x) * WARPS + warp;
    const bool tile_valid = (tile < n_tiles);

    alignas(16) __shared__ int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];
    __shared__ float s_xnorm[MAX_T];
    __shared__ float s_dxnorm[MAX_T];

    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = (t < T) ? x_norm_sb[static_cast<size_t>(t) * kRhoGroups + gg] : 0.0f;
    }
    if (tid < MAX_T) {
        s_xnorm[tid] = (tid < T) ? x_norm[tid] : 0.0f;
        s_dxnorm[tid] = (tid < T) ? dx_norm[tid] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_vocab;
    const bool v1 = r1 < n_vocab;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int safe_tile = tile_valid ? tile : 0;
    const uint2* hi2_base = hi_tiled + static_cast<size_t>(safe_tile) * nb32 * 32u + lane;
    const uint16_t* dt_base = d_tiled + static_cast<size_t>(safe_tile) * nb32 * 16u;
    const uint16_t* mt_base = HAS_OFF ? (m_tiled + static_cast<size_t>(safe_tile) * nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
            if (t < T) {
                const size_t tb = static_cast<size_t>(t) * nb32 + static_cast<size_t>(k_blk0 + b);
                const float dx = xq_dx[tb];
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[tb];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[tb];
                }
                const uint4* src4 = reinterpret_cast<const uint4*>(xq_qs + tb * 32u);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_valid) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint2 pk = __ldg(hi2_base + static_cast<size_t>(k_blk0 + b) * 32u);
            const uint32_t a0 = unpack_s4x4_dev(static_cast<uint16_t>(pk.x & 0xFFFFu));
            const uint32_t a1 = unpack_s4x4_dev(static_cast<uint16_t>(pk.x >> 16));
            const uint32_t a2 = unpack_s4x4_dev(static_cast<uint16_t>(pk.y & 0xFFFFu));
            const uint32_t a3 = unpack_s4x4_dev(static_cast<uint16_t>(pk.y >> 16));
            const uint16_t* db = dt_base + static_cast<size_t>(k_blk0 + b) * 16u;
            const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
            const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
            float off0 = 0.0f, off1 = 0.0f;
            if constexpr (HAS_OFF) {
                const uint16_t* mb = mt_base + static_cast<size_t>(k_blk0 + b) * 16u;
                off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
            }

#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float f0 = static_cast<float>(d[0]);
                const float f1 = static_cast<float>(d[1]);
                const float f2 = static_cast<float>(d[2]);
                const float f3 = static_cast<float>(d[3]);
                if constexpr (IS_Q6K) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                } else if constexpr (HAS_OFF) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                } else {
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                }
            }
        }
        }
        __syncthreads();
    }
    if (!tile_valid) return;

    // Load 8 FP16 per-group residual norms in one 16B coalesced load per row + row ||w_hat||_2.
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + static_cast<size_t>(r0) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + static_cast<size_t>(r1) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }
    const float wn0 = v0 ? __half2float(__ushort_as_half(__ldg(w_norm + static_cast<size_t>(r0)))) : 0.0f;
    const float wn1 = v1 ? __half2float(__ushort_as_half(__ldg(w_norm + static_cast<size_t>(r1)))) : 0.0f;
    const float fp_eps = static_cast<float>(n_in) * kFpAccumEpsPerElem;

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = (tc < T) && isfinite(s_xnorm[tc]);
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float bound_r0 = 0.0f, bound_r1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    bound_r0 = fmaf(r0_g[gg], xn, bound_r0);
                    bound_r1 = fmaf(r1_g[gg], xn, bound_r1);
                }
                const float x_err_scale = s_dxnorm[tc] + fp_eps * s_xnorm[tc];
                bound_r0 = fmaf(wn0, x_err_scale, bound_r0) + 1e-3f * fabsf(ap0) + 1e-4f;
                bound_r1 = fmaf(wn1, x_err_scale, bound_r1) + 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const bool ok0 = active && v0 && isfinite(ap0) && isfinite(bound_r0);
            const bool ok1 = active && v1 && isfinite(ap1) && isfinite(bound_r1);
            const float lo0 = ok0 ? (ap0 - bound_r0) : -INFINITY;
            const float hi0 = (active && v0) ? (ok0 ? (ap0 + bound_r0) : INFINITY) : -INFINITY;
            const float lo1 = ok1 ? (ap1 - bound_r1) : -INFINITY;
            const float hi1 = (active && v1) ? (ok1 ? (ap1 + bound_r1) : INFINITY) : -INFINITY;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            const float my_ap0 = (active && v0 && isfinite(ap0)) ? ap0 : -INFINITY;
            const float my_ap1 = (active && v1 && isfinite(ap1)) ? ap1 : -INFINITY;
            float best_ap = (my_ap1 > my_ap0) ? my_ap1 : my_ap0;
            int32_t best_r = (my_ap1 > my_ap0) ? r1 : r0;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                const size_t t_idx = static_cast<size_t>(tc) * static_cast<size_t>(n_tiles) + static_cast<size_t>(tile);
                d_tile_hi[t_idx] = tile_hi;
                if constexpr (WRITE_AP) {
                    d_tile_ap[t_idx] = best_ap;
                } else {
                    if (isfinite(tile_lo)) {
                        const unsigned int lo_ord = float_to_u32_ordered(tile_lo);
                        if (lo_ord > *reinterpret_cast<volatile unsigned int*>(d_max_lo + tc)) {
                            atomicMax(d_max_lo + tc, lo_ord);
                        }
                    }
                    if (isfinite(best_ap)) {
                        const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                        if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                            atomicMax(d_seed_best + tc, seed_cand);
                        }
                    }
                }
            }
        }
    }
#else
    (void)hi_tiled; (void)d_tiled; (void)m_tiled; (void)rho_sb; (void)w_norm;
    (void)xq_qs; (void)xq_dx; (void)x_sum; (void)x_norm; (void)dx_norm; (void)x_norm_sb;
    (void)n_in; (void)n_vocab; (void)T; (void)d_max_lo; (void)d_tile_hi; (void)d_seed_best; (void)d_tile_ap;
#endif
}

// ---- Exact FP32 dot product helpers for Seed & Stage 2 (0-ULP match to ik2 / qwen4) ----

struct ExactWeightSource {
    const uint2* hi_tiled;
    const uint2* lo_tiled;
    const uint16_t* d_tiled;
    const int8_t* q8;
    const uint16_t* q8d;
    const uint8_t* raw_w;
};

// 0-ULP bit-exact match to ik2::k::mv_q8p_row (split-plane Q8_0: hi_tiled + lo_tiled + d_tiled).
__device__ __forceinline__ float exact_dot_q8_split_warp(const uint2* __restrict__ hi_tiled,
                                                         const uint2* __restrict__ lo_tiled,
                                                         const uint16_t* __restrict__ d_tiled,
                                                         int row, const float* __restrict__ x,
                                                         int n_in, int lane) {
    const int nb = n_in >> 5;
    const int tile = row >> 4;
    const int in_tile = row & 15;
    const int g = in_tile & 7;
    const bool hi_row = (in_tile >= 8);
    const int b_off = lane >> 3;
    const int quad = lane & 7;
    const int half16 = quad >> 2;
    const int src_lane = (g << 2) | (quad & 3);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int it = 0, n_it = n_in >> 7; it < n_it; ++it) {
        const int b = it * 4 + b_off;
        const size_t cell = (static_cast<size_t>(tile) * nb + b) * 32u + src_lane;
        const uint2 hp = __ldg(hi_tiled + cell);
        const uint2 lp = __ldg(lo_tiled + cell);
        const uint32_t hw = half16 ? hp.y : hp.x;
        const uint32_t lw = half16 ? lp.y : lp.x;
        const uint16_t hi16 = hi_row ? static_cast<uint16_t>(hw >> 16) : static_cast<uint16_t>(hw & 0xFFFFu);
        const uint16_t lo16 = hi_row ? static_cast<uint16_t>(lw >> 16) : static_cast<uint16_t>(lw & 0xFFFFu);
        const uint32_t w = combine_hi4_lo4_x4_dev(hi16, lo16);
        const float4 xv = __ldg(x4 + it * 32 + lane);
        const float dv = __half2float(__ushort_as_half(
            __ldg(d_tiled + (static_cast<size_t>(tile) * nb + b) * 16u + in_tile)));
        acc += dv * (static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * xv.x +
                     static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * xv.y +
                     static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * xv.z +
                     static_cast<float>(static_cast<int8_t>(w >> 24)) * xv.w);
    }
    return warp_sum_f32(acc);
}

// 0-ULP bit-exact match to ik2::k::mv_q8p_row (attached planar Q8_0).
__device__ __forceinline__ float exact_dot_q8_planar_warp(const int8_t* __restrict__ q,
                                                          const uint16_t* __restrict__ d,
                                                          int row, const float* __restrict__ x,
                                                          int n_in, int lane) {
    const uint32_t* qr = reinterpret_cast<const uint32_t*>(q + static_cast<size_t>(row) * n_in);
    const uint16_t* dr = d + static_cast<size_t>(row) * (n_in >> 5);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int it = 0, n_it = n_in >> 7; it < n_it; ++it) {
        const uint32_t w = __ldg(qr + it * 32 + lane);
        const float4 xv = __ldg(x4 + it * 32 + lane);
        const float dv = __half2float(__ushort_as_half(__ldg(dr + it * 4 + (lane >> 3))));
        acc += dv * (static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * xv.x +
                     static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * xv.y +
                     static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * xv.z +
                     static_cast<float>(static_cast<int8_t>(w >> 24)) * xv.w);
    }
    return warp_sum_f32(acc);
}

// Exact match to qwen4 dot_quant_rows<QUANT_Q8_0>.
__device__ __forceinline__ float exact_dot_q8_raw_warp(const uint8_t* __restrict__ raw_w,
                                                       int row, const float* __restrict__ x,
                                                       int n_in, int lane) {
    const int nb = n_in >> 5;
    const uint8_t* rsrc = raw_w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34u;
    const int grp = lane >> 2;
    const int at = (lane & 3) * 8;
    float sum = 0.0f;
    for (int b = grp; b < nb; b += 8) {
        const uint8_t* blk = rsrc + static_cast<size_t>(b) * 34u;
        const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + at);
        const int base = (b << 5) + at;
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t pair = __ldg(q + i);
            w[2 * i] = static_cast<float>(static_cast<int8_t>(pair & 255));
            w[2 * i + 1] = static_cast<float>(static_cast<int8_t>(pair >> 8));
        }
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + base));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + base + 4));
        float acc = 0.0f;
        acc = fmaf(w[0], x0.x, acc);
        acc = fmaf(w[1], x0.y, acc);
        acc = fmaf(w[2], x0.z, acc);
        acc = fmaf(w[3], x0.w, acc);
        acc = fmaf(w[4], x1.x, acc);
        acc = fmaf(w[5], x1.y, acc);
        acc = fmaf(w[6], x1.z, acc);
        acc = fmaf(w[7], x1.w, acc);
        sum = fmaf(load_half_u8_dev(blk), acc, sum);
    }
    return warp_sum_f32(sum);
}

// 0-ULP bit-exact match to qwen4 dot_quant_rows<QUANT_Q6_K>.
__device__ __forceinline__ float exact_dot_q6_k_warp(const uint8_t* __restrict__ raw_w,
                                                     int row, const float* __restrict__ x,
                                                     int n_in, int lane) {
    const int nb = n_in >> 8;
    const uint8_t* rsrc = raw_w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 210u;
    const int half = lane >> 4, sub = (lane >> 3) & 1, at = (lane & 7) * 4;
    const int first = 4 * half + sub, second = first + 2;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rsrc + static_cast<size_t>(b) * 210u;
        const uint16_t* lo = reinterpret_cast<const uint16_t*>(blk + 64 * half + 32 * sub + at);
        const uint16_t* hi = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * half + at);
        const uint32_t nibbles = static_cast<uint32_t>(lo[0]) | (static_cast<uint32_t>(lo[1]) << 16);
        const uint32_t tops = static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float s_first = static_cast<float>(sc[2 * first + (at >> 4)]);
        const float s_second = static_cast<float>(sc[2 * second + (at >> 4)]);
        const int x_first = (b << 8) + 32 * first + at;
        const int x_second = (b << 8) + 32 * second + at;
        float acc_first = 0.0f, acc_second = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q1 = static_cast<int>((nibbles >> (8 * c)) & 15u) |
                           static_cast<int>(((tops >> (8 * c + 2 * sub)) & 3u) << 4);
            const int q2 = static_cast<int>((nibbles >> (8 * c + 4)) & 15u) |
                           static_cast<int>(((tops >> (8 * c + 2 * sub + 4)) & 3u) << 4);
            acc_first = fmaf(static_cast<float>(q1 - 32), x[x_first + c], acc_first);
            acc_second = fmaf(static_cast<float>(q2 - 32), x[x_second + c], acc_second);
        }
        sum = fmaf(load_half_u8_dev(blk + 208), fmaf(s_first, acc_first, s_second * acc_second), sum);
    }
    return warp_sum_f32(sum);
}

// 0-ULP bit-exact match to qwen4 dot_quant_rows<QUANT_Q4_K>.
__device__ __forceinline__ float exact_dot_q4_k_warp(const uint8_t* __restrict__ raw_w,
                                                     int row, const float* __restrict__ x,
                                                     int n_in, int lane) {
    const int nb = n_in >> 8;
    const uint8_t* rsrc = raw_w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 144u;
    const int pair = lane >> 3, at = (lane & 7) * 4;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rsrc + static_cast<size_t>(b) * 144u;
        const uint8_t* sc = blk + 4;
        const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
        const int lo = (b << 8) + 64 * pair + at, hi = lo + 32;
        float qx_lo = 0.0f, qx_hi = 0.0f, x_lo = 0.0f, x_hi = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float ql = static_cast<float>((q >> (8 * i)) & 15u);
            const float qh = static_cast<float>((q >> (8 * i + 4)) & 15u);
            const float l = x[lo + i], h = x[hi + i];
            qx_lo = fmaf(ql, l, qx_lo);
            qx_hi = fmaf(qh, h, qx_hi);
            x_lo += l;
            x_hi += h;
        }
        int s_lo, m_lo, s_hi, m_hi;
        if (pair < 2) {
            s_lo = sc[2 * pair] & 63;
            m_lo = sc[2 * pair + 4] & 63;
            s_hi = sc[2 * pair + 1] & 63;
            m_hi = sc[2 * pair + 5] & 63;
        } else {
            s_lo = (sc[2 * pair + 4] & 15) | ((sc[2 * pair - 4] >> 6) << 4);
            m_lo = (sc[2 * pair + 4] >> 4) | ((sc[2 * pair] >> 6) << 4);
            s_hi = (sc[2 * pair + 5] & 15) | ((sc[2 * pair - 3] >> 6) << 4);
            m_hi = (sc[2 * pair + 5] >> 4) | ((sc[2 * pair + 1] >> 6) << 4);
        }
        const float d = load_half_u8_dev(blk);
        const float dmin = load_half_u8_dev(blk + 2);
        sum = fmaf(d * s_lo, qx_lo, sum);
        sum = fmaf(d * s_hi, qx_hi, sum);
        sum = fmaf(-dmin * m_lo, x_lo, sum);
        sum = fmaf(-dmin * m_hi, x_hi, sum);
    }
    return warp_sum_f32(sum);
}

// 0-ULP bit-exact match to qwen4 dot_quant_rows<QUANT_Q5_K>.
__device__ __forceinline__ float exact_dot_q5_k_warp(const uint8_t* __restrict__ raw_w,
                                                     int row, const float* __restrict__ x,
                                                     int n_in, int lane) {
    const int nb = n_in >> 8;
    const uint8_t* rsrc = raw_w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 176u;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rsrc + static_cast<size_t>(b) * 176u;
        const float d = load_half_u8_dev(blk);
        const float dmin = load_half_u8_dev(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t hm = blk[16 + lane];
        const uint8_t* qs = blk + 48;

        const float s0 = d * static_cast<float>(sc[0] & 63), m0 = dmin * static_cast<float>(sc[4] & 63);
        const float s1 = d * static_cast<float>(sc[1] & 63), m1 = dmin * static_cast<float>(sc[5] & 63);
        const float s2 = d * static_cast<float>(sc[2] & 63), m2 = dmin * static_cast<float>(sc[6] & 63);
        const float s3 = d * static_cast<float>(sc[3] & 63), m3 = dmin * static_cast<float>(sc[7] & 63);
        const float s4 = d * static_cast<float>((sc[8] & 15) | ((sc[0] >> 6) << 4)),
                    m4 = dmin * static_cast<float>((sc[8] >> 4) | ((sc[4] >> 6) << 4));
        const float s5 = d * static_cast<float>((sc[9] & 15) | ((sc[1] >> 6) << 4)),
                    m5 = dmin * static_cast<float>((sc[9] >> 4) | ((sc[5] >> 6) << 4));
        const float s6 = d * static_cast<float>((sc[10] & 15) | ((sc[2] >> 6) << 4)),
                    m6 = dmin * static_cast<float>((sc[10] >> 4) | ((sc[6] >> 6) << 4));
        const float s7 = d * static_cast<float>((sc[11] & 15) | ((sc[3] >> 6) << 4)),
                    m7 = dmin * static_cast<float>((sc[11] >> 4) | ((sc[7] >> 6) << 4));

        const uint8_t q01 = qs[lane];
        const uint8_t q23 = qs[32 + lane];
        const uint8_t q45 = qs[64 + lane];
        const uint8_t q67 = qs[96 + lane];

        const float w0 = fmaf(s0, static_cast<float>((q01 & 15) | ((hm & 1) << 4)), -m0);
        const float w1 = fmaf(s1, static_cast<float>((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1);
        const float w2 = fmaf(s2, static_cast<float>((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2);
        const float w3 = fmaf(s3, static_cast<float>((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3);
        const float w4 = fmaf(s4, static_cast<float>((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4);
        const float w5 = fmaf(s5, static_cast<float>((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5);
        const float w6 = fmaf(s6, static_cast<float>((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6);
        const float w7 = fmaf(s7, static_cast<float>((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7);

        const float* xb = x + (b << 8) + lane;
        sum = fmaf(w0, xb[0], sum);
        sum = fmaf(w1, xb[32], sum);
        sum = fmaf(w2, xb[64], sum);
        sum = fmaf(w3, xb[96], sum);
        sum = fmaf(w4, xb[128], sum);
        sum = fmaf(w5, xb[160], sum);
        sum = fmaf(w6, xb[192], sum);
        sum = fmaf(w7, xb[224], sum);
    }
    return warp_sum_f32(sum);
}

template <int SRC>
__device__ __forceinline__ float exact_dot_dispatch(const ExactWeightSource& src, int row,
                                                    const float* __restrict__ x, int n_in, int lane) {
    if constexpr (SRC == kSrcQ8Split) return exact_dot_q8_split_warp(src.hi_tiled, src.lo_tiled, src.d_tiled, row, x, n_in, lane);
    else if constexpr (SRC == kSrcQ8Planar) return exact_dot_q8_planar_warp(src.q8, src.q8d, row, x, n_in, lane);
    else if constexpr (SRC == kSrcQ6K) return exact_dot_q6_k_warp(src.raw_w, row, x, n_in, lane);
    else if constexpr (SRC == kSrcQ4K) return exact_dot_q4_k_warp(src.raw_w, row, x, n_in, lane);
    else if constexpr (SRC == kSrcQ5K) return exact_dot_q5_k_warp(src.raw_w, row, x, n_in, lane);
    else return exact_dot_q8_raw_warp(src.raw_w, row, x, n_in, lane);
}

// ---- Seed pass: 1 warp/token evaluates exact dot of top approximate row to tighten d_max_lo ----

template <int SRC>
static __global__ void __launch_bounds__(32) bitplane_eval_seed_kernel(
    ExactWeightSource src, const float* __restrict__ x, const float* __restrict__ d_x_norm,
    int n_in, int n_vocab,
    const unsigned long long* __restrict__ d_seed_best,
    unsigned int* __restrict__ d_max_lo,
    unsigned long long* __restrict__ d_best) {
    const int t = static_cast<int>(blockIdx.x);
    if (!isfinite(d_x_norm[t])) return;
    const int lane = static_cast<int>(threadIdx.x);
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_vocab) return;
    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(n_in);
    const float val = exact_dot_dispatch<SRC>(src, row, xt, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        atomicMax(d_max_lo + t, float_to_u32_ordered(val));
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

// ---- Stage 2: Exact tile refinement only on surviving tiles (tile_hi >= final_lo) ----
// Flat 1D work-balanced grid across (chunk16, token) so a single heavy/outlier token saturates ALL SMs,
// warp-ballot coalesced 16-tile pruning, and warp-uniform dynamic d_max_lo tightening (0-ULP exact!).

template <int SRC>
static __global__ void __launch_bounds__(128) bitplane_stage2_tiles_kernel(
    ExactWeightSource src, const float* __restrict__ x, const float* __restrict__ d_x_norm,
    int n_in, int n_vocab, int n_tiles, int T,
    unsigned int* __restrict__ d_max_lo,
    const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int n_chunks = (n_tiles + 15) >> 4;
    const int total_work = T * n_chunks;

    for (int idx = global_warp; idx < total_work; idx += total_warps) {
        const int chunk = idx / T;
        const int t = idx - chunk * T;
        if (!isfinite(d_x_norm[t])) continue;

        unsigned int lo_ord = (lane == 0)
            ? *reinterpret_cast<const volatile unsigned int*>(d_max_lo + t) : 0u;
        lo_ord = __shfl_sync(0xffffffffu, lo_ord, 0);
        float final_lo = (lo_ord > 0u) ? u32_ordered_to_float(lo_ord) : -INFINITY;

        const float* th = d_tile_hi + static_cast<size_t>(t) * static_cast<size_t>(n_tiles);
        const int tile0 = chunk << 4;
        const int tile = tile0 + lane;
        const bool surv = (lane < 16) && (tile < n_tiles) && (th[tile] >= final_lo);
        uint32_t mask = __ballot_sync(0xffffffffu, surv);
        if (!mask) continue;

        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(n_in);
        unsigned long long best = 0ull;
        while (mask) {
            const int b = __ffs(mask) - 1;
            mask &= (mask - 1u);
            const int cur_tile = tile0 + b;

            // Warp-uniform re-check of dynamic threshold in case another warp raised d_max_lo[t].
            unsigned int cur_lo = (lane == 0)
                ? *reinterpret_cast<const volatile unsigned int*>(d_max_lo + t) : 0u;
            cur_lo = __shfl_sync(0xffffffffu, cur_lo, 0);
            if (cur_lo > lo_ord) {
                lo_ord = cur_lo;
                final_lo = u32_ordered_to_float(lo_ord);
                if (th[cur_tile] < final_lo) continue;
            }

            const int r0 = cur_tile << 4;
            const int r_end = min(r0 + 16, n_vocab);
            for (int row = r0; row < r_end; ++row) {
                const float val = exact_dot_dispatch<SRC>(src, row, xt, n_in, lane);
                if (lane == 0 && isfinite(val)) {
                    const unsigned long long cand = pack_val_row(val, row);
                    if (cand > best) best = cand;
                }
            }
            if (lane == 0 && best != 0ull) {
                const unsigned int best_ord = static_cast<unsigned int>(best >> 32);
                if (best_ord > lo_ord) {
                    atomicMax(d_max_lo + t, best_ord);
                    lo_ord = best_ord;
                }
            }
            lo_ord = __shfl_sync(0xffffffffu, lo_ord, 0);
            final_lo = (lo_ord > 0u) ? u32_ordered_to_float(lo_ord) : -INFINITY;
        }
        if (lane == 0 && best != 0ull) {
            atomicMax(d_best + t, best);
        }
    }
}

static __global__ void __launch_bounds__(32) bitplane_extract_tokens_kernel(
    const unsigned long long* __restrict__ d_best,
    const float* __restrict__ d_x_norm,
    int T, int* __restrict__ out_tokens, float* __restrict__ out_scores) {
    const int t = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    const unsigned long long packed = d_best[t];
    const bool ok = (packed != 0ull) && isfinite(d_x_norm[t]);
    const float score = ok ? u32_ordered_to_float(static_cast<uint32_t>(packed >> 32))
                           : __int_as_float(0x7FC00000);
    const int tok = ok ? static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull)) : 0;
    if (out_tokens) out_tokens[t] = tok;
    if (out_scores) out_scores[t] = score;
}

// ---- Exact 2-stage Top-K (K <= 20) refinement kernels ----

inline constexpr int kMaxTopK = 20;
inline constexpr int kTopKSeedTiles = 20;
inline constexpr int kTopKStage2Blocks = 32;

// Select the top `kTopKSeedTiles` tiles by approximate max score `d_tile_ap[t][tile]`.
static __global__ void __launch_bounds__(256) bitplane_select_seed_tiles_kernel(
    const float* __restrict__ d_tile_ap,
    const float* __restrict__ d_x_norm,
    int n_tiles,
    int* __restrict__ d_seed_tiles) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    int* out = d_seed_tiles + static_cast<size_t>(t) * kTopKSeedTiles;
    if (!isfinite(d_x_norm[t])) {
        if (tid < kTopKSeedTiles) out[tid] = -1;
        return;
    }
    const float* ap = d_tile_ap + static_cast<size_t>(t) * static_cast<size_t>(n_tiles);

    // Keep each thread's local top-4 tiles so even clustered peaks on one stride are captured.
    constexpr int kLocal = 4;
    float lv[kLocal] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int lt[kLocal] = {-1, -1, -1, -1};
    for (int tile = tid; tile < n_tiles; tile += 256) {
        const float v = ap[tile];
        if (v > lv[kLocal - 1]) {
            int pos = kLocal - 1;
            while (pos > 0 && v > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                lt[pos] = lt[pos - 1];
                --pos;
            }
            lv[pos] = v;
            lt[pos] = tile;
        }
    }

    __shared__ float s_cur_v[256];
    __shared__ int s_cur_t[256];
    __shared__ float s_red_v[256];
    __shared__ int s_red_tid[256];
    __shared__ int s_win_tid;

    int cursor = 0;
    s_cur_v[tid] = lv[0];
    s_cur_t[tid] = lt[0];
    __syncthreads();

    for (int s = 0; s < kTopKSeedTiles; ++s) {
        s_red_v[tid] = s_cur_v[tid];
        s_red_tid[tid] = tid;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                const float ov = s_red_v[tid + off];
                const int ot = s_red_tid[tid + off];
                if (ov > s_red_v[tid] || (ov == s_red_v[tid] && ot < s_red_tid[tid])) {
                    s_red_v[tid] = ov;
                    s_red_tid[tid] = ot;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int w = s_red_tid[0];
            s_win_tid = w;
            out[s] = isfinite(s_cur_v[w]) ? s_cur_t[w] : -1;
        }
        __syncthreads();
        if (tid == s_win_tid) {
            ++cursor;
            if (cursor < kLocal) {
                s_cur_v[tid] = lv[cursor];
                s_cur_t[tid] = lt[cursor];
            } else {
                s_cur_v[tid] = -INFINITY;
                s_cur_t[tid] = -1;
            }
        }
        __syncthreads();
    }
}

// Evaluate all 16 exact dot products in each of the `kTopKSeedTiles` seed tiles per token.
template <int SRC>
static __global__ void __launch_bounds__(128) bitplane_eval_seed_topk_kernel(
    ExactWeightSource src,
    const float* __restrict__ x,
    const float* __restrict__ d_x_norm,
    int n_in, int n_vocab,
    const int* __restrict__ d_seed_tiles,
    unsigned long long* __restrict__ d_seed_scores) {
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    unsigned long long* dst = d_seed_scores + (static_cast<size_t>(t) * kTopKSeedTiles + s) * 16u;
    const int tile = isfinite(d_x_norm[t]) ? d_seed_tiles[static_cast<size_t>(t) * kTopKSeedTiles + s] : -1;
    if (tile < 0) {
        if (threadIdx.x < 16) dst[threadIdx.x] = 0ull;
        return;
    }
    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(n_in);
    const int r0 = tile << 4;
    for (int j = 0; j < 4; ++j) {
        const int in_tile = warp + j * 4;
        const int row = r0 + in_tile;
        unsigned long long pk = 0ull;
        if (row < n_vocab) {
            const float val = exact_dot_dispatch<SRC>(src, row, xt, n_in, lane);
            if (lane == 0 && isfinite(val)) pk = pack_val_row(val, row);
        }
        if (lane == 0) dst[in_tile] = pk;
    }
}

// Extract the `top_k`-th largest exact score from the seed tiles as a sound lower bound `d_max_lo[t]`.
static __global__ void __launch_bounds__(256) bitplane_kth_lo_kernel(
    const unsigned long long* __restrict__ d_seed_scores,
    const float* __restrict__ d_x_norm,
    int top_k,
    unsigned int* __restrict__ d_max_lo) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (!isfinite(d_x_norm[t])) {
        if (tid == 0) d_max_lo[t] = 0xFFFFFFFFu;
        return;
    }
    constexpr int kN = kTopKSeedTiles * 16;  // 320
    const unsigned long long* src = d_seed_scores + static_cast<size_t>(t) * kN;
    __shared__ unsigned long long s_pk[kN];
    for (int i = tid; i < kN; i += 256) s_pk[i] = src[i];
    __syncthreads();

    __shared__ unsigned long long s_red_v[256];
    __shared__ int s_red_i[256];
    unsigned long long kth = 0ull;

    for (int k = 0; k < top_k; ++k) {
        unsigned long long bv = s_pk[tid];
        int bi = tid;
        if (tid + 256 < kN && s_pk[tid + 256] > bv) {
            bv = s_pk[tid + 256];
            bi = tid + 256;
        }
        s_red_v[tid] = bv;
        s_red_i[tid] = bi;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && s_red_v[tid + off] > s_red_v[tid]) {
                s_red_v[tid] = s_red_v[tid + off];
                s_red_i[tid] = s_red_i[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0) {
            kth = s_red_v[0];
            if (kth != 0ull) s_pk[s_red_i[0]] = 0ull;
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_max_lo[t] = (kth != 0ull) ? static_cast<uint32_t>(kth >> 32) : 0u;
    }
}

// Stage 2 exact refinement for Top-K: skip every tile with tile_hi < kth_lo, keep per-block top-K.
template <int SRC>
static __global__ void __launch_bounds__(128) bitplane_stage2_topk_tiles_kernel(
    ExactWeightSource src,
    const float* __restrict__ x,
    const float* __restrict__ d_x_norm,
    int n_in, int n_vocab, int n_tiles, int top_k,
    const unsigned int* __restrict__ d_max_lo,
    const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_topk_parts) {
    const int t = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    unsigned long long* dst = d_topk_parts + (static_cast<size_t>(t) * kTopKStage2Blocks + blk) * kMaxTopK;

    if (!isfinite(d_x_norm[t])) {
        if (tid < top_k) dst[tid] = 0ull;
        return;
    }

    const unsigned int lo_ord = d_max_lo[t];
    const float final_lo = (lo_ord > 0u) ? u32_ordered_to_float(lo_ord) : -INFINITY;
    const float* th = d_tile_hi + static_cast<size_t>(t) * static_cast<size_t>(n_tiles);
    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(n_in);

    __shared__ unsigned long long s_top[kMaxTopK];
    __shared__ unsigned long long s_cand[16];
    if (tid < kMaxTopK) s_top[tid] = 0ull;
    __syncthreads();

    for (int tile = blk; tile < n_tiles; tile += kTopKStage2Blocks) {
        if (th[tile] < final_lo) continue;
        const int r0 = tile << 4;
        for (int j = 0; j < 4; ++j) {
            const int in_tile = warp + j * 4;
            const int row = r0 + in_tile;
            unsigned long long pk = 0ull;
            if (row < n_vocab) {
                const float val = exact_dot_dispatch<SRC>(src, row, xt, n_in, lane);
                if (lane == 0 && isfinite(val)) pk = pack_val_row(val, row);
            }
            if (lane == 0) s_cand[in_tile] = pk;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned long long min_v = s_top[top_k - 1];
            for (int i = 0; i < 16; ++i) {
                const unsigned long long c = s_cand[i];
                if (c > min_v) {
                    int pos = top_k - 1;
                    while (pos > 0 && c > s_top[pos - 1]) {
                        s_top[pos] = s_top[pos - 1];
                        --pos;
                    }
                    s_top[pos] = c;
                    min_v = s_top[top_k - 1];
                }
            }
        }
        __syncthreads();
    }

    if (tid < top_k) dst[tid] = s_top[tid];
}

// Merge `kTopKStage2Blocks * top_k` (<= 640) exact candidates per token into final sorted Top-K output.
template <typename OutEntry>
static __global__ void __launch_bounds__(256) bitplane_merge_topk_kernel(
    const unsigned long long* __restrict__ d_topk_parts,
    const float* __restrict__ d_x_norm,
    int top_k, int out_stride,
    OutEntry* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    OutEntry* dst = out + static_cast<size_t>(t) * out_stride;

    if (!isfinite(d_x_norm[t])) {
        if (tid < out_stride) dst[tid] = OutEntry{-1, 0.0f};
        return;
    }

    constexpr int kMaxCand = kTopKStage2Blocks * kMaxTopK;  // 640
    const int n_cand = kTopKStage2Blocks * top_k;
    const unsigned long long* base = d_topk_parts + static_cast<size_t>(t) * kTopKStage2Blocks * kMaxTopK;

    __shared__ unsigned long long s_pk[kMaxCand];
    for (int i = tid; i < n_cand; i += 256) {
        const int b = i / top_k;
        const int j = i - b * top_k;
        s_pk[i] = base[b * kMaxTopK + j];
    }
    __syncthreads();

    __shared__ unsigned long long s_red_v[256];
    __shared__ int s_red_i[256];

    for (int k = 0; k < top_k; ++k) {
        unsigned long long bv = 0ull;
        int bi = -1;
        for (int i = tid; i < n_cand; i += 256) {
            const unsigned long long v = s_pk[i];
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
        s_red_v[tid] = bv;
        s_red_i[tid] = bi;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && s_red_v[tid + off] > s_red_v[tid]) {
                s_red_v[tid] = s_red_v[tid + off];
                s_red_i[tid] = s_red_i[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0) {
            const unsigned long long win = s_red_v[0];
            if (win != 0ull) {
                s_pk[s_red_i[0]] = 0ull;
                const int id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(win & 0xFFFFFFFFull));
                const float sc = u32_ordered_to_float(static_cast<uint32_t>(win >> 32));
                dst[k] = OutEntry{id, sc};
            } else {
                dst[k] = OutEntry{-1, 0.0f};
            }
        }
        __syncthreads();
    }
    for (int k = top_k + tid; k < out_stride; k += 256) {
        dst[k] = OutEntry{-1, 0.0f};
    }
}

// ---- Exact full-GEMV and FP16-decode helpers for split-plane Q8_0 (0-ULP match to mv_q8p) ----

static __global__ void __launch_bounds__(128) mv_exact_q8_split_kernel(
    const uint2* __restrict__ hi_tiled,
    const uint2* __restrict__ lo_tiled,
    const uint16_t* __restrict__ d_tiled,
    int n_rows, int n_in,
    const float* __restrict__ x, float* __restrict__ y) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const float val = exact_dot_q8_split_warp(hi_tiled, lo_tiled, d_tiled, row, x, n_in, lane);
    if (lane == 0) y[row] = val;
}

static __global__ void __launch_bounds__(256) decode_q8_split_rows_f16_kernel(
    const uint2* __restrict__ hi_tiled,
    const uint2* __restrict__ lo_tiled,
    const uint16_t* __restrict__ d_tiled,
    int r0, int rn, int n_in, uint16_t* __restrict__ out_f16) {
    const size_t total_quads = static_cast<size_t>(rn) * static_cast<size_t>(n_in >> 2);
    const size_t qidx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (qidx >= total_quads) return;
    const int quads_per_row = n_in >> 2;
    const int local_r = static_cast<int>(qidx / quads_per_row);
    const int col_q = static_cast<int>(qidx % quads_per_row);
    const int row = r0 + local_r;
    const int nb = n_in >> 5;
    const int b = col_q >> 3;
    const int q_in_b = col_q & 7;
    const int half16 = q_in_b >> 2;
    const int tig = q_in_b & 3;
    const int tile = row >> 4;
    const int in_tile = row & 15;
    const int g = in_tile & 7;
    const bool hi_row = (in_tile >= 8);
    const int src_lane = (g << 2) | tig;
    const size_t cell = (static_cast<size_t>(tile) * nb + b) * 32u + src_lane;
    const uint2 hp = __ldg(hi_tiled + cell);
    const uint2 lp = __ldg(lo_tiled + cell);
    const uint32_t hw = half16 ? hp.y : hp.x;
    const uint32_t lw = half16 ? lp.y : lp.x;
    const uint16_t hi16 = hi_row ? static_cast<uint16_t>(hw >> 16) : static_cast<uint16_t>(hw & 0xFFFFu);
    const uint16_t lo16 = hi_row ? static_cast<uint16_t>(lw >> 16) : static_cast<uint16_t>(lw & 0xFFFFu);
    const uint32_t w = combine_hi4_lo4_x4_dev(hi16, lo16);
    const float dv = __half2float(__ushort_as_half(
        __ldg(d_tiled + (static_cast<size_t>(tile) * nb + b) * 16u + in_tile)));
    uint16_t* dst = out_f16 + qidx * 4u;
    dst[0] = __half_as_ushort(__float2half_rn(dv * static_cast<float>(static_cast<int8_t>(w & 0xFFu))));
    dst[1] = __half_as_ushort(__float2half_rn(dv * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu))));
    dst[2] = __half_as_ushort(__float2half_rn(dv * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu))));
    dst[3] = __half_as_ushort(__float2half_rn(dv * static_cast<float>(static_cast<int8_t>(w >> 24))));
}

}  // namespace detail

struct HeadBitplane {
    static constexpr int kMaxT = tintero::bitplane::kMaxT;
    static constexpr int kMaxTopK = detail::kMaxTopK;

    int type = 0;
    int src_kind = detail::kSrcQ8Raw;
    int n_in = 0;
    int n_rows = 0;       // Total weight matrix rows (e.g. 201024)
    int n_vocab = 0;      // Active vocabulary rows for argmax (<= n_rows, e.g. 200058)
    int n_tiles = 0;      // (n_rows + 15) / 16
    int nb32 = 0;         // n_in / 32

    // Non-owning exact source pointers (attached mode only).
    const int8_t* ref_q8 = nullptr;
    const uint16_t* ref_q8d = nullptr;
    const uint8_t* ref_raw = nullptr;

    // Owned GPU buffers.
    uint2* hi_tiled = nullptr;
    uint2* lo_tiled = nullptr;    // Non-null only in zero-extra-VRAM split-plane Q8_0 mode.
    uint16_t* d_tiled = nullptr;
    uint16_t* m_tiled = nullptr;
    uint16_t* rho_sb = nullptr;
    uint16_t* w_norm = nullptr;

    // Per-step scratch (allocated once; fixed addresses for CUDA Graph capture).
    int8_t* d_xq_qs = nullptr;
    float* d_xq_dx = nullptr;
    float* d_x_sum = nullptr;
    float* d_x_norm = nullptr;
    float* d_dx_norm = nullptr;
    float* d_x_norm_sb = nullptr;
    unsigned int* d_max_lo = nullptr;
    float* d_tile_hi = nullptr;
    unsigned long long* d_seed_best = nullptr;
    unsigned long long* d_best = nullptr;

    // Optional Top-K scratch (allocated once via prepare_topk(); ~1.1 MiB for 248K vocab).
    float* d_tile_ap = nullptr;
    int* d_topk_seed_tiles = nullptr;
    unsigned long long* d_topk_seed_scores = nullptr;
    unsigned long long* d_topk_parts = nullptr;

    BitplaneBytes bytes{};

    HeadBitplane() = default;
    HeadBitplane(const HeadBitplane&) = delete;
    HeadBitplane& operator=(const HeadBitplane&) = delete;
    ~HeadBitplane() { free(); }

    static bool supported() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
            (void)cudaGetLastError();
            return false;
        }
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return major >= 8;
    }

    bool ready() const { return hi_tiled != nullptr && n_in > 0 && n_vocab > 0; }
    bool topk_ready() const {
        return ready() && d_tile_ap != nullptr && d_topk_seed_tiles != nullptr &&
               d_topk_seed_scores != nullptr && d_topk_parts != nullptr;
    }
    bool owns_q8_planes() const { return ready() && src_kind == detail::kSrcQ8Split && lo_tiled != nullptr; }
    size_t total_bytes() const { return bytes.total; }
    size_t net_extra_bytes() const { return bytes.net_extra; }
    int quant_type() const { return type; }
    int vocab_rows() const { return n_vocab; }
    int matrix_rows() const { return n_rows; }

    bool prepare_topk() {
        if (!ready()) return false;
        if (topk_ready()) return true;
        auto alloc_ok = [](auto** p, size_t nbytes) -> bool {
            return cudaMalloc(reinterpret_cast<void**>(p), nbytes) == cudaSuccess;
        };
        const bool ok =
            alloc_ok(&d_tile_ap, static_cast<size_t>(kMaxT) * static_cast<size_t>(n_tiles) * sizeof(float)) &&
            alloc_ok(&d_topk_seed_tiles, static_cast<size_t>(kMaxT) * detail::kTopKSeedTiles * sizeof(int)) &&
            alloc_ok(&d_topk_seed_scores, static_cast<size_t>(kMaxT) * detail::kTopKSeedTiles * 16u * sizeof(unsigned long long)) &&
            alloc_ok(&d_topk_parts, static_cast<size_t>(kMaxT) * detail::kTopKStage2Blocks * detail::kMaxTopK * sizeof(unsigned long long));
        if (!ok) {
            (void)cudaGetLastError();
            auto cu_free = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cu_free(d_tile_ap);
            cu_free(d_topk_seed_tiles);
            cu_free(d_topk_seed_scores);
            cu_free(d_topk_parts);
            return false;
        }
        return true;
    }

    void free() {
        auto cu_free = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cu_free(hi_tiled);
        cu_free(lo_tiled);
        cu_free(d_tiled);
        cu_free(m_tiled);
        cu_free(rho_sb);
        cu_free(w_norm);
        cu_free(d_xq_qs);
        cu_free(d_xq_dx);
        cu_free(d_x_sum);
        cu_free(d_x_norm);
        cu_free(d_dx_norm);
        cu_free(d_x_norm_sb);
        cu_free(d_max_lo);
        cu_free(d_tile_hi);
        cu_free(d_seed_best);
        cu_free(d_best);
        cu_free(d_tile_ap);
        cu_free(d_topk_seed_tiles);
        cu_free(d_topk_seed_scores);
        cu_free(d_topk_parts);
        ref_q8 = nullptr;
        ref_q8d = nullptr;
        ref_raw = nullptr;
        type = n_in = n_rows = n_vocab = n_tiles = nb32 = 0;
        src_kind = detail::kSrcQ8Raw;
        bytes = {};
    }

    // Zero-extra-VRAM split-plane Q8_0 initialization directly from host GGUF Q8_0 bytes.
    // Streams through a small temporary device staging buffer (~9.6 MiB) so peak VRAM
    // never holds both planar Q8_0 and split-plane Q8_0 simultaneously.
    bool init_q8_split_from_host_raw(const uint8_t* host_raw_q8, int n_in_, int n_rows_, int n_vocab_,
                                     cudaStream_t stream) {
        free();
        if (!supported() || !host_raw_q8 || n_in_ <= 0 || (n_in_ % 256) != 0 || n_rows_ <= 0 || n_vocab_ <= 0) {
            return false;
        }
        const int vocab = std::min(n_vocab_, n_rows_);
        if (!alloc_common(kTypeQ8_0, detail::kSrcQ8Split, n_in_, n_rows_, vocab, true)) {
            return false;
        }

        const int chunk_tiles = std::min(n_tiles, 256);  // 4096 rows (~9.6 MiB staging for K=2304)
        const size_t row_bytes = static_cast<size_t>(nb32) * 34u;
        uint8_t* d_stage = nullptr;
        if (cudaMalloc(&d_stage, static_cast<size_t>(chunk_tiles) * 16u * row_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        for (int t0 = 0; t0 < n_tiles; t0 += chunk_tiles) {
            const int nt = std::min(chunk_tiles, n_tiles - t0);
            const int r0 = t0 * 16;
            const int rn = std::min(nt * 16, n_rows - r0);
            if (cudaMemcpyAsync(d_stage, host_raw_q8 + static_cast<size_t>(r0) * row_bytes,
                                static_cast<size_t>(rn) * row_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                cudaFree(d_stage);
                (void)cudaGetLastError();
                free();
                return false;
            }
            const unsigned grid = static_cast<unsigned>((nt + 7) / 8);
            detail::repack_q8_0_raw_chunk_kernel<true><<<grid, 256, 0, stream>>>(
                d_stage, hi_tiled, lo_tiled, d_tiled, rho_sb, w_norm, n_in, n_rows, t0, nt);
        }
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        cudaFree(d_stage);
        if (sync_err != cudaSuccess) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        return true;
    }

    // Attached mode for existing planar Q8_0 weights (d_q8, d_q8d remain owned by caller).
    bool init_q8_attached_planar(const int8_t* d_q8, const uint16_t* d_q8d,
                                 int n_in_, int n_rows_, int n_vocab_, cudaStream_t stream) {
        free();
        if (!supported() || !d_q8 || !d_q8d || n_in_ <= 0 || (n_in_ % 256) != 0 || n_rows_ <= 0 || n_vocab_ <= 0) {
            return false;
        }
        const int vocab = std::min(n_vocab_, n_rows_);
        if (!alloc_common(kTypeQ8_0, detail::kSrcQ8Planar, n_in_, vocab, vocab, false)) {
            return false;
        }
        ref_q8 = d_q8;
        ref_q8d = d_q8d;
        const unsigned grid = static_cast<unsigned>((n_tiles + 7) / 8);
        detail::repack_q8_0_planar_kernel<<<grid, 256, 0, stream>>>(
            d_q8, d_q8d, hi_tiled, d_tiled, rho_sb, w_norm, n_in, n_vocab);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        return true;
    }

    // Attached mode for existing GPU-resident GGUF block weights (Q8_0, Q6_K, Q4_K, Q5_K).
    bool init_attached_raw(int ggml_type, const void* d_raw_weights,
                           int n_in_, int n_rows_, int n_vocab_, cudaStream_t stream) {
        free();
        if (!supported() || !is_supported_type(ggml_type) || !d_raw_weights ||
            n_in_ <= 0 || (n_in_ % 256) != 0 || n_rows_ <= 0 || n_vocab_ <= 0) {
            return false;
        }
        const int vocab = std::min(n_vocab_, n_rows_);
        const int sk = (ggml_type == kTypeQ6_K) ? detail::kSrcQ6K
                     : (ggml_type == kTypeQ4_K) ? detail::kSrcQ4K
                     : (ggml_type == kTypeQ5_K) ? detail::kSrcQ5K
                                                : detail::kSrcQ8Raw;
        if (!alloc_common(ggml_type, sk, n_in_, vocab, vocab, false)) {
            return false;
        }
        ref_raw = static_cast<const uint8_t*>(d_raw_weights);
        const unsigned grid = static_cast<unsigned>((n_tiles + 7) / 8);
        if (ggml_type == kTypeQ8_0) {
            detail::repack_q8_0_raw_chunk_kernel<false><<<grid, 256, 0, stream>>>(
                ref_raw, hi_tiled, nullptr, d_tiled, rho_sb, w_norm, n_in, n_vocab, 0, n_tiles);
        } else if (ggml_type == kTypeQ6_K) {
            detail::repack_q6_k_tiled_kernel<<<grid, 256, 0, stream>>>(
                ref_raw, hi_tiled, d_tiled, rho_sb, w_norm, n_in, n_vocab);
        } else if (ggml_type == kTypeQ4_K) {
            detail::repack_q45_k_tiled_kernel<false><<<grid, 256, 0, stream>>>(
                ref_raw, hi_tiled, d_tiled, m_tiled, rho_sb, w_norm, n_in, n_vocab);
        } else {
            detail::repack_q45_k_tiled_kernel<true><<<grid, 256, 0, stream>>>(
                ref_raw, hi_tiled, d_tiled, m_tiled, rho_sb, w_norm, n_in, n_vocab);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        return true;
    }

    // Exact greedy argmax over [0, n_vocab) for T tokens (d_x [T][n_in] FP32).
    // 100% CUDA Graph capturable; `out_scores` may be nullptr.
    bool argmax_f32(const float* d_x, int T, int* out_tokens, float* out_scores, cudaStream_t stream) const {
        if (!ready() || !d_x || !out_tokens || T < 1) return false;
        if (T > kMaxT) {
            for (int t0 = 0; t0 < T; t0 += kMaxT) {
                const int nt = std::min(kMaxT, T - t0);
                if (!argmax_f32(d_x + static_cast<size_t>(t0) * n_in, nt, out_tokens + t0,
                                out_scores ? (out_scores + t0) : nullptr, stream)) {
                    return false;
                }
            }
            return true;
        }

        detail::bitplane_prep_f32_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
            d_x, n_in, T, d_xq_qs, d_xq_dx, d_x_sum, d_x_norm, d_dx_norm, d_x_norm_sb,
            d_max_lo, d_seed_best, d_best);

        const int active_tiles = (n_vocab + 15) >> 4;
        const unsigned grid_s1 = static_cast<unsigned>((active_tiles + 3) / 4);
        const int ntiles_n = (T <= 8) ? 1 : 2;
        const bool is_q6k = (type == kTypeQ6_K);
        const bool has_off = type_has_offset(type);
        if (is_q6k) {
            if (ntiles_n == 1) {
                detail::bitplane_stage1_tc_kernel<1, 1><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best);
            } else {
                detail::bitplane_stage1_tc_kernel<1, 2><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best);
            }
        } else if (has_off) {
            if (ntiles_n == 1) {
                detail::bitplane_stage1_tc_kernel<2, 1><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, m_tiled, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best);
            } else {
                detail::bitplane_stage1_tc_kernel<2, 2><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, m_tiled, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best);
            }
        } else {
            if (ntiles_n == 1) {
                detail::bitplane_stage1_tc_kernel<0, 1><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best);
            } else {
                detail::bitplane_stage1_tc_kernel<0, 2><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best);
            }
        }

        const detail::ExactWeightSource src{hi_tiled, lo_tiled, d_tiled, ref_q8, ref_q8d, ref_raw};
        const unsigned n_chunks16 = static_cast<unsigned>((active_tiles + 15) >> 4);
        const unsigned work_blocks = (static_cast<unsigned>(T) * n_chunks16 + 3u) >> 2;
        const unsigned grid_s2 = std::min(512u, std::max(64u, work_blocks));
        auto launch_exact = [&](auto src_tag) {
            constexpr int kSrc = decltype(src_tag)::value;
            detail::bitplane_eval_seed_kernel<kSrc><<<static_cast<unsigned>(T), 32, 0, stream>>>(
                src, d_x, d_x_norm, n_in, n_vocab, d_seed_best, d_max_lo, d_best);
            detail::bitplane_stage2_tiles_kernel<kSrc><<<grid_s2, 128, 0, stream>>>(
                src, d_x, d_x_norm, n_in, n_vocab, active_tiles, T, d_max_lo, d_tile_hi, d_best);
        };
        switch (src_kind) {
            case detail::kSrcQ8Split:  launch_exact(std::integral_constant<int, detail::kSrcQ8Split>{}); break;
            case detail::kSrcQ8Planar: launch_exact(std::integral_constant<int, detail::kSrcQ8Planar>{}); break;
            case detail::kSrcQ6K:      launch_exact(std::integral_constant<int, detail::kSrcQ6K>{}); break;
            case detail::kSrcQ4K:      launch_exact(std::integral_constant<int, detail::kSrcQ4K>{}); break;
            case detail::kSrcQ5K:      launch_exact(std::integral_constant<int, detail::kSrcQ5K>{}); break;
            default:                   launch_exact(std::integral_constant<int, detail::kSrcQ8Raw>{}); break;
        }

        detail::bitplane_extract_tokens_kernel<<<1, 32, 0, stream>>>(
            d_best, d_x_norm, T, out_tokens, out_scores);
        return cudaGetLastError() == cudaSuccess;
    }

    // Exact top-K (1 <= top_k <= 20) over [0, n_vocab) for T tokens (d_x [T][n_in] FP32).
    // 0-ULP mathematically exact via Cauchy-Schwarz tile upper bounds; 100% CUDA Graph capturable.
    // `OutEntry` must be aggregate-constructible as OutEntry{int id, float score} (e.g. qwen4::RankedLogit).
    template <typename OutEntry>
    bool topk_f32(const float* d_x, int T, int top_k, OutEntry* out, int out_stride, cudaStream_t stream) const {
        if (!topk_ready() || !d_x || !out || T < 1 || top_k < 1 || top_k > kMaxTopK || out_stride < top_k) return false;
        if (T > kMaxT) {
            for (int t0 = 0; t0 < T; t0 += kMaxT) {
                const int nt = std::min(kMaxT, T - t0);
                if (!topk_f32(d_x + static_cast<size_t>(t0) * n_in, nt, top_k,
                              out + static_cast<size_t>(t0) * out_stride, out_stride, stream)) {
                    return false;
                }
            }
            return true;
        }
        const int eff_k = std::min(top_k, n_vocab);

        detail::bitplane_prep_f32_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
            d_x, n_in, T, d_xq_qs, d_xq_dx, d_x_sum, d_x_norm, d_dx_norm, d_x_norm_sb,
            d_max_lo, d_seed_best, d_best);

        const int active_tiles = (n_vocab + 15) >> 4;
        const unsigned grid_s1 = static_cast<unsigned>((active_tiles + 3) / 4);
        const int ntiles_n = (T <= 8) ? 1 : 2;
        const bool is_q6k = (type == kTypeQ6_K);
        const bool has_off = type_has_offset(type);
        if (is_q6k) {
            if (ntiles_n == 1) {
                detail::bitplane_stage1_tc_kernel<1, 1, true><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best, d_tile_ap);
            } else {
                detail::bitplane_stage1_tc_kernel<1, 2, true><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best, d_tile_ap);
            }
        } else if (has_off) {
            if (ntiles_n == 1) {
                detail::bitplane_stage1_tc_kernel<2, 1, true><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, m_tiled, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best, d_tile_ap);
            } else {
                detail::bitplane_stage1_tc_kernel<2, 2, true><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, m_tiled, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best, d_tile_ap);
            }
        } else {
            if (ntiles_n == 1) {
                detail::bitplane_stage1_tc_kernel<0, 1, true><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best, d_tile_ap);
            } else {
                detail::bitplane_stage1_tc_kernel<0, 2, true><<<grid_s1, 128, 0, stream>>>(
                    hi_tiled, d_tiled, nullptr, rho_sb, w_norm, d_xq_qs, d_xq_dx, d_x_sum,
                    d_x_norm, d_dx_norm, d_x_norm_sb, n_in, n_vocab, T, d_max_lo, d_tile_hi, d_seed_best, d_tile_ap);
            }
        }

        detail::bitplane_select_seed_tiles_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            d_tile_ap, d_x_norm, active_tiles, d_topk_seed_tiles);

        const detail::ExactWeightSource src{hi_tiled, lo_tiled, d_tiled, ref_q8, ref_q8d, ref_raw};
        const dim3 grid_seed(detail::kTopKSeedTiles, static_cast<unsigned>(T));
        const dim3 grid_s2(detail::kTopKStage2Blocks, static_cast<unsigned>(T));
        auto launch_exact = [&](auto src_tag) {
            constexpr int kSrc = decltype(src_tag)::value;
            detail::bitplane_eval_seed_topk_kernel<kSrc><<<grid_seed, 128, 0, stream>>>(
                src, d_x, d_x_norm, n_in, n_vocab, d_topk_seed_tiles, d_topk_seed_scores);
            detail::bitplane_kth_lo_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
                d_topk_seed_scores, d_x_norm, eff_k, d_max_lo);
            detail::bitplane_stage2_topk_tiles_kernel<kSrc><<<grid_s2, 128, 0, stream>>>(
                src, d_x, d_x_norm, n_in, n_vocab, active_tiles, eff_k, d_max_lo, d_tile_hi, d_topk_parts);
        };
        switch (src_kind) {
            case detail::kSrcQ8Split:  launch_exact(std::integral_constant<int, detail::kSrcQ8Split>{}); break;
            case detail::kSrcQ8Planar: launch_exact(std::integral_constant<int, detail::kSrcQ8Planar>{}); break;
            case detail::kSrcQ6K:      launch_exact(std::integral_constant<int, detail::kSrcQ6K>{}); break;
            case detail::kSrcQ4K:      launch_exact(std::integral_constant<int, detail::kSrcQ4K>{}); break;
            case detail::kSrcQ5K:      launch_exact(std::integral_constant<int, detail::kSrcQ5K>{}); break;
            default:                   launch_exact(std::integral_constant<int, detail::kSrcQ8Raw>{}); break;
        }

        detail::bitplane_merge_topk_kernel<OutEntry><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            d_topk_parts, d_x_norm, eff_k, out_stride, out);
        return cudaGetLastError() == cudaSuccess;
    }

    // 0-ULP exact single-token GEMV from split-plane Q8_0 (used for kLogits / kCand when split-plane owns output.weight).
    void mv_exact_f32(const float* d_x, float* d_y, cudaStream_t stream) const {
        if (!owns_q8_planes()) return;
        const unsigned grid = static_cast<unsigned>((n_rows + 3) / 4);
        detail::mv_exact_q8_split_kernel<<<grid, 128, 0, stream>>>(
            hi_tiled, lo_tiled, d_tiled, n_rows, n_in, d_x, d_y);
    }

    // 0-ULP exact FP16 decode of rows [r0, r0+rn) from split-plane Q8_0 (for multi-token prefill GEMMs).
    void decode_rows_f16(int r0, int rn, uint16_t* d_out_f16, cudaStream_t stream) const {
        if (!owns_q8_planes() || rn <= 0) return;
        const size_t total_quads = static_cast<size_t>(rn) * static_cast<size_t>(n_in >> 2);
        const unsigned grid = static_cast<unsigned>((total_quads + 255u) / 256u);
        detail::decode_q8_split_rows_f16_kernel<<<grid, 256, 0, stream>>>(
            hi_tiled, lo_tiled, d_tiled, r0, rn, n_in, d_out_f16);
    }

private:
    bool alloc_common(int ggml_type, int sk, int n_in_, int n_rows_, int n_vocab_, bool split_q8) {
        type = ggml_type;
        src_kind = sk;
        n_in = n_in_;
        n_rows = n_rows_;
        n_vocab = n_vocab_;
        n_tiles = (n_rows + 15) >> 4;
        nb32 = n_in >> 5;
        bytes = estimate_bitplane_bytes(ggml_type, n_in, n_rows, split_q8, kMaxT);

        auto alloc_ok = [](auto** p, size_t nbytes) -> bool {
            if (nbytes == 0) return true;
            return cudaMalloc(reinterpret_cast<void**>(p), nbytes) == cudaSuccess;
        };
        const bool ok =
            alloc_ok(&hi_tiled, bytes.hi_tiled) &&
            alloc_ok(&lo_tiled, bytes.lo_tiled) &&
            alloc_ok(&d_tiled, bytes.d_tiled) &&
            alloc_ok(&m_tiled, bytes.m_tiled) &&
            alloc_ok(&rho_sb, bytes.rho_sb) &&
            alloc_ok(&w_norm, bytes.w_norm) &&
            alloc_ok(&d_xq_qs, static_cast<size_t>(kMaxT) * static_cast<size_t>(n_in) * sizeof(int8_t)) &&
            alloc_ok(&d_xq_dx, static_cast<size_t>(kMaxT) * static_cast<size_t>(nb32) * sizeof(float)) &&
            alloc_ok(&d_x_sum, static_cast<size_t>(kMaxT) * static_cast<size_t>(nb32) * sizeof(float)) &&
            alloc_ok(&d_x_norm, static_cast<size_t>(kMaxT) * sizeof(float)) &&
            alloc_ok(&d_dx_norm, static_cast<size_t>(kMaxT) * sizeof(float)) &&
            alloc_ok(&d_x_norm_sb, static_cast<size_t>(kMaxT) * static_cast<size_t>(kRhoGroups) * sizeof(float)) &&
            alloc_ok(&d_max_lo, static_cast<size_t>(kMaxT) * sizeof(unsigned int)) &&
            alloc_ok(&d_tile_hi, static_cast<size_t>(kMaxT) * static_cast<size_t>(n_tiles) * sizeof(float)) &&
            alloc_ok(&d_seed_best, static_cast<size_t>(kMaxT) * sizeof(unsigned long long)) &&
            alloc_ok(&d_best, static_cast<size_t>(kMaxT) * sizeof(unsigned long long));
        if (!ok) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        return true;
    }
};

#endif  // STRATA_USE_HIP

}  // namespace tintero::bitplane
