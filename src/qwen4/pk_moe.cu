// Persistent/cooperative single-launch MoE decode kernel for CUDA (sm_75+).
// Architecture inspired by Basalt's pk_moe.cu / dec_moe_vram.cu (jesdga95/basalt, MIT license),
// adapted to Tintero's Q4_K and IQ low-bit Q8_1 __dp4a format decoders and exact combine arithmetic.
#ifndef STRATA_USE_HIP

#include "pk_moe.hpp"
#include "iq_lowbit.cuh"
#include "../q4k.cuh"
#include "../ik2/ik2_iq_tables.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {
namespace {

constexpr int kPkThreads = 256;
constexpr int kPkTileSlots = 8;
constexpr int kPkSyncArrive = 0;
constexpr int kPkSyncGroups = 1;
constexpr int kPkSyncSpans = 1 + kPkMoeCap;
static_assert(kPkSyncSpans + kPkMoeMaxSpans <= kPkMoeSyncWords, "kPkMoeSyncWords too small");

__device__ const uint32_t kPkIQ3XXSGrid[256] = {IK2_IQ3XXS_GRID};

__device__ __forceinline__ uint32_t pk_iq_signs8(uint32_t s7) {
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
}

__device__ __forceinline__ float pk_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void pk_nanosleep(unsigned ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void)ns;
#endif
}

__device__ __forceinline__ uint32_t pk_ld_acquire_gpu(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    __threadfence();
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void pk_red_release_add_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    __threadfence();
    atomicAdd(p, v);
#endif
}

__device__ __forceinline__ uint32_t pk_arrive_gpu(uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    __threadfence();
    uint32_t v = atomicAdd(p, 1u);
    __threadfence();
    return v;
#endif
}

// ---- Q4_K and IQ Q8_1 __dp4a dot products (matching gpu_engine.cu arithmetic) ----

template <int NT>
__device__ __forceinline__ void pk_dot_q4k_q8_1_gate_up_rows(
    const uint8_t* __restrict__ g_row, const uint8_t* __restrict__ u_row,
    const int8_t* __restrict__ xq_base, const __half2* __restrict__ xds_base,
    const int tok_ids[NT], int K, int lane, float g_out[NT], float u_out[NT]) {
    float g_sum[NT], u_sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int pair = lane >> 3;
    const int at = (lane & 7) * 4;
    const bool first_in_sub = ((lane & 7) == 0);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* g_blk = g_row + size_t(b) * 144;
        const uint8_t* u_blk = u_row + size_t(b) * 144;
        const uint8_t* g_sc = g_blk + 4;
        const uint8_t* u_sc = u_blk + 4;
        const uint32_t gq = *reinterpret_cast<const uint32_t*>(g_blk + 16 + 4 * lane);
        const uint32_t uq = *reinterpret_cast<const uint32_t*>(u_blk + 16 + 4 * lane);
        const int gql = static_cast<int>(gq & 0x0F0F0F0Fu);
        const int gqh = static_cast<int>((gq >> 4) & 0x0F0F0F0Fu);
        const int uql = static_cast<int>(uq & 0x0F0F0F0Fu);
        const int uqh = static_cast<int>((uq >> 4) & 0x0F0F0F0Fu);

        int gs_lo, gm_lo, gs_hi, gm_hi;
        int us_lo, um_lo, us_hi, um_hi;
        if (pair < 2) {
            gs_lo = g_sc[2 * pair] & 63;      gm_lo = g_sc[2 * pair + 4] & 63;
            gs_hi = g_sc[2 * pair + 1] & 63;  gm_hi = g_sc[2 * pair + 5] & 63;
            us_lo = u_sc[2 * pair] & 63;      um_lo = u_sc[2 * pair + 4] & 63;
            us_hi = u_sc[2 * pair + 1] & 63;  um_hi = u_sc[2 * pair + 5] & 63;
        } else {
            gs_lo = (g_sc[2 * pair + 4] & 15) | ((g_sc[2 * pair - 4] >> 6) << 4);
            gm_lo = (g_sc[2 * pair + 4] >> 4) | ((g_sc[2 * pair] >> 6) << 4);
            gs_hi = (g_sc[2 * pair + 5] & 15) | ((g_sc[2 * pair - 3] >> 6) << 4);
            gm_hi = (g_sc[2 * pair + 5] >> 4) | ((g_sc[2 * pair + 1] >> 6) << 4);
            us_lo = (u_sc[2 * pair + 4] & 15) | ((u_sc[2 * pair - 4] >> 6) << 4);
            um_lo = (u_sc[2 * pair + 4] >> 4) | ((u_sc[2 * pair] >> 6) << 4);
            us_hi = (u_sc[2 * pair + 5] & 15) | ((u_sc[2 * pair - 3] >> 6) << 4);
            um_hi = (u_sc[2 * pair + 5] >> 4) | ((u_sc[2 * pair + 1] >> 6) << 4);
        }
        const float gd = tintero::q4k::load_half_u8(g_blk), gdmin = tintero::q4k::load_half_u8(g_blk + 2);
        const float ud = tintero::q4k::load_half_u8(u_blk), udmin = tintero::q4k::load_half_u8(u_blk + 2);
        const float gds_lo = gd * float(gs_lo), gds_hi = gd * float(gs_hi);
        const float gdm_lo = -gdmin * float(gm_lo), gdm_hi = -gdmin * float(gm_hi);
        const float uds_lo = ud * float(us_lo), uds_hi = ud * float(us_hi);
        const float udm_lo = -udmin * float(um_lo), udm_hi = -udmin * float(um_hi);

        const int lo = (b << 8) + 64 * pair + at;
        const int hi = lo + 32;
        const int sb_lo = (b << 3) + 2 * pair;
        const int sb_hi = sb_lo + 1;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t tidx = size_t(tok_ids[t]);
            const int8_t* xq_t = xq_base + tidx * K;
            const __half2* xds_t = xds_base + tidx * K_blks;
            const int xl = *reinterpret_cast<const int*>(xq_t + lo);
            const int xh = *reinterpret_cast<const int*>(xq_t + hi);
            const float2 dsx_lo = __half22float2(xds_t[sb_lo]);
            const float2 dsx_hi = __half22float2(xds_t[sb_hi]);

            const int gdl = __dp4a(gql, xl, 0);
            const int gdh = __dp4a(gqh, xh, 0);
            g_sum[t] = fmaf(gds_lo * dsx_lo.x, tintero::q4k::i32_to_f32_fast_dp4a(gdl), g_sum[t]);
            g_sum[t] = fmaf(gds_hi * dsx_hi.x, tintero::q4k::i32_to_f32_fast_dp4a(gdh), g_sum[t]);

            const int udl = __dp4a(uql, xl, 0);
            const int udh = __dp4a(uqh, xh, 0);
            u_sum[t] = fmaf(uds_lo * dsx_lo.x, tintero::q4k::i32_to_f32_fast_dp4a(udl), u_sum[t]);
            u_sum[t] = fmaf(uds_hi * dsx_hi.x, tintero::q4k::i32_to_f32_fast_dp4a(udh), u_sum[t]);

            if (first_in_sub) {
                g_sum[t] = fmaf(gdm_lo, dsx_lo.y, g_sum[t]);
                g_sum[t] = fmaf(gdm_hi, dsx_hi.y, g_sum[t]);
                u_sum[t] = fmaf(udm_lo, dsx_lo.y, u_sum[t]);
                u_sum[t] = fmaf(udm_hi, dsx_hi.y, u_sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        g_out[t] = tintero::q4k::warp_reduce_sum(g_sum[t]);
        u_out[t] = tintero::q4k::warp_reduce_sum(u_sum[t]);
    }
}

__host__ __device__ constexpr int pk_iq_block_bytes(uint32_t q) {
    return q == QUANT_IQ3_XXS ? 98 : q == QUANT_IQ4_XS ? 136 : iq_lowbit::block_bytes(q);
}

template <Quant Q>
__device__ __forceinline__ void pk_decode8_iq_i8(const uint8_t* __restrict__ blk, int g8,
                                                 float& db, int32_t& w0, int32_t& w1, float& delta) {
    if constexpr (iq_lowbit::is_type(Q)) {
        iq_lowbit::decode8_i8<Q, false>(blk, g8, db, w0, w1, delta);
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int ib32 = g8 >> 2, l = g8 & 3;
        const float d = iq_lowbit::ld_half_aligned2(blk);
        const uint32_t sh = iq_lowbit::ld_u16_aligned2(blk + 2);
        const int ls = ((blk[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (int((sh >> (2 * ib32)) & 3u) << 4);
        db = d * static_cast<float>(ls - 32);
        const uint32_t shift = (l & 2) ? 4u : 0u;
        const uint8_t* qp = blk + 8 + 16 * ib32 + 8 * (l & 1);
        const uint32_t q0 = (uint32_t(iq_lowbit::ld_u16_aligned2(qp)) |
                             (uint32_t(iq_lowbit::ld_u16_aligned2(qp + 2)) << 16)) >> shift;
        const uint32_t q1 = (uint32_t(iq_lowbit::ld_u16_aligned2(qp + 4)) |
                             (uint32_t(iq_lowbit::ld_u16_aligned2(qp + 6)) << 16)) >> shift;
        w0 = iq_lowbit::pack_iq4nl_4(q0);
        w1 = iq_lowbit::pack_iq4nl_4(q1);
        delta = 0.0f;
    } else {
        static_assert(Q == QUANT_IQ3_XXS);
        const int ib32 = g8 >> 2, l = g8 & 3;
        const float d = iq_lowbit::ld_half_aligned2(blk);
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
        const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
        db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t signs = pk_iq_signs8((aux >> (7 * l)) & 127u);
        const uint32_t qp = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * g8);
        w0 = iq_lowbit::sign_u8x4_i8<false>(__ldg(kPkIQ3XXSGrid + (qp & 0xFFu)), signs);
        w1 = iq_lowbit::sign_u8x4_i8<false>(__ldg(kPkIQ3XXSGrid + (qp >> 8)), signs >> 4);
        delta = 0.0f;
    }
}

template <Quant Q, int NT>
__device__ __forceinline__ void pk_dot_iq_q8_1_gate_up_rows(
    const uint8_t* __restrict__ g_row, const uint8_t* __restrict__ u_row,
    const int8_t* __restrict__ xq_base, const __half2* __restrict__ xds_base,
    const int tok_ids[NT], int K, int lane, float g_out[NT], float u_out[NT]) {
    float g_sum[NT], u_sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int ib32 = lane >> 2;
    const int lane_off = lane << 3;
    constexpr int bb = pk_iq_block_bytes(Q);

    for (int b = 0; b < nb; ++b) {
        const int x_off = (b << 8) + lane_off;
        const int sb = (b << 3) + ib32;
        int2 xv[NT];
        float dx[NT];
        int xsum[Q == QUANT_IQ1_M ? NT : 1];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t tidx = size_t(tok_ids[t]);
            xv[t] = *reinterpret_cast<const int2*>(xq_base + tidx * K + x_off);
            dx[t] = __low2float(xds_base[tidx * K_blks + sb]);
            if constexpr (Q == QUANT_IQ1_M) {
                int xs = __dp4a(0x01010101, xv[t].x, 0);
                xsum[t] = __dp4a(0x01010101, xv[t].y, xs);
            }
        }
        {
            float db, delta;
            int32_t w0, w1;
            pk_decode8_iq_i8<Q>(g_row + size_t(b) * bb, lane, db, w0, w1, delta);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int acc = __dp4a(w0, xv[t].x, 0);
                acc = __dp4a(w1, xv[t].y, acc);
                if constexpr (Q == QUANT_IQ1_M) {
                    g_sum[t] = fmaf(db * dx[t], fmaf(delta, static_cast<float>(xsum[t]), static_cast<float>(acc)), g_sum[t]);
                } else {
                    g_sum[t] = fmaf(db * dx[t], static_cast<float>(acc), g_sum[t]);
                }
            }
        }
        {
            float db, delta;
            int32_t w0, w1;
            pk_decode8_iq_i8<Q>(u_row + size_t(b) * bb, lane, db, w0, w1, delta);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int acc = __dp4a(w0, xv[t].x, 0);
                acc = __dp4a(w1, xv[t].y, acc);
                if constexpr (Q == QUANT_IQ1_M) {
                    u_sum[t] = fmaf(db * dx[t], fmaf(delta, static_cast<float>(xsum[t]), static_cast<float>(acc)), u_sum[t]);
                } else {
                    u_sum[t] = fmaf(db * dx[t], static_cast<float>(acc), u_sum[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        g_out[t] = tintero::q4k::warp_reduce_sum(g_sum[t]);
        u_out[t] = tintero::q4k::warp_reduce_sum(u_sum[t]);
    }
}

template <Quant Q, int NT>
__device__ __forceinline__ void pk_dot_iq_q8_1_rows_contig(
    const uint8_t* __restrict__ w_row,
    const int8_t* __restrict__ xq_base, const __half2* __restrict__ xds_base,
    int slot0, int K, int lane, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int ib32 = lane >> 2;
    const int lane_off = lane << 3;
    constexpr int bb = pk_iq_block_bytes(Q);

    for (int b = 0; b < nb; ++b) {
        const int x_off = (b << 8) + lane_off;
        const int sb = (b << 3) + ib32;
        float db, delta;
        int32_t w0, w1;
        pk_decode8_iq_i8<Q>(w_row + size_t(b) * bb, lane, db, w0, w1, delta);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t sidx = size_t(slot0 + t);
            const int2 xv = *reinterpret_cast<const int2*>(xq_base + sidx * K + x_off);
            const float dx = __low2float(xds_base[sidx * K_blks + sb]);
            int acc = __dp4a(w0, xv.x, 0);
            acc = __dp4a(w1, xv.y, acc);
            if constexpr (Q == QUANT_IQ1_M) {
                int xs = __dp4a(0x01010101, xv.x, 0);
                xs = __dp4a(0x01010101, xv.y, xs);
                sum[t] = fmaf(db * dx, fmaf(delta, static_cast<float>(xs), static_cast<float>(acc)), sum[t]);
            } else {
                sum[t] = fmaf(db * dx, static_cast<float>(acc), sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = tintero::q4k::warp_reduce_sum(sum[t]);
}

// ---- Shared memory layout (~8.8 KiB -> 3-4+ CTAs/SM in default 48 KiB SMEM carveout) ----

struct PkShared {
    alignas(16) int32_t gexp[kPkMoeCap];
    alignas(16) uint16_t start[kPkMoeCap + 1];
    alignas(16) uint8_t tok[kPkMoeCap];
    alignas(16) uint8_t dst[kPkMoeCap];
    int32_t ng;
    int32_t ne;
    int32_t last;

    union {
        struct {
            alignas(16) int32_t ids[kPkMoeCap];
            uint16_t first[kPkMoeCap];
            uint16_t cnt[kPkMoeCap];
            uint16_t gstart[kPkMoeCap];
            uint16_t gidx[kPkMoeCap];
        } plan;
        struct {
            alignas(16) float mid[4][32];
        } p1;
        struct {
            alignas(16) int8_t hq[kPkTileSlots * kPkMoeMaxFfDim];
            alignas(16) __half2 hds[kPkTileSlots * (kPkMoeMaxFfDim / 32)];
            alignas(16) float out[kPkTileSlots * kPkMoeSpan];
        } p2;
    } stage;
};

// Every block independently builds the deduplicated active-expert plan from exp_ids[0..n-1]
// in shared memory, preserving routing order. Eliminates the separate bucket kernel launch.
__device__ __forceinline__ void pk_plan(PkShared& sm, const PkMoeArgs& a, int tid) {
    const int n = a.M * a.k_used;
    const int32_t e = (tid < n) ? a.exp_ids[tid] : -1;
    sm.stage.plan.ids[tid] = e;
    __syncthreads();

    int first = tid, rank = 0, cnt = 0;
    const bool mine = (tid < n && e >= 0);
    if (mine) {
        const int n4 = (n + 3) & ~3;
        #pragma unroll 4
        for (int j = 0; j < n4; j += 4) {
            const int4 k4 = *reinterpret_cast<const int4*>(sm.stage.plan.ids + j);
            const bool m0 = (k4.x == e);
            const bool m1 = (k4.y == e);
            const bool m2 = (k4.z == e);
            const bool m3 = (k4.w == e);
            first = (m3 && j + 3 < first) ? j + 3 : first;
            first = (m2 && j + 2 < first) ? j + 2 : first;
            first = (m1 && j + 1 < first) ? j + 1 : first;
            first = (m0 && j < first) ? j : first;
            rank += (m0 && j < tid) + (m1 && j + 1 < tid) + (m2 && j + 2 < tid) + (m3 && j + 3 < tid);
            cnt += int(m0) + int(m1) + int(m2) + int(m3);
        }
    }
    const bool is_first = mine && (first == tid);
    sm.stage.plan.first[tid] = static_cast<uint16_t>(is_first ? 1 : 0);
    sm.stage.plan.cnt[tid] = static_cast<uint16_t>(is_first ? cnt : 0);
    __syncthreads();

    static_assert(kPkMoeCap % 32 == 0);
    constexpr int kPerLane = kPkMoeCap / 32;
    if (tid < 32) {
        int f[kPerLane], c[kPerLane];
        int sf = 0, sc = 0;
        #pragma unroll
        for (int q = 0; q < kPerLane; ++q) {
            f[q] = sm.stage.plan.first[kPerLane * tid + q];
            c[q] = sm.stage.plan.cnt[kPerLane * tid + q];
            sf += f[q];
            sc += c[q];
        }
        int fi = sf, ci = sc;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int fu = __shfl_up_sync(0xffffffffu, fi, d);
            const int cu = __shfl_up_sync(0xffffffffu, ci, d);
            if (tid >= d) { fi += fu; ci += cu; }
        }
        const int ng = __shfl_sync(0xffffffffu, fi, 31);
        const int ne = __shfl_sync(0xffffffffu, ci, 31);
        int gi = fi - sf;
        int es = ci - sc;
        #pragma unroll
        for (int q = 0; q < kPerLane; ++q) {
            if (f[q]) {
                sm.stage.plan.gidx[kPerLane * tid + q] = static_cast<uint16_t>(gi);
                sm.stage.plan.gstart[kPerLane * tid + q] = static_cast<uint16_t>(es);
                sm.start[gi] = static_cast<uint16_t>(es);
            }
            gi += f[q];
            es += c[q];
        }
        if (tid == 0) {
            sm.start[ng] = static_cast<uint16_t>(ne);
            sm.ng = ng;
            sm.ne = ne;
        }
    }
    __syncthreads();

    if (mine) {
        const int pos = sm.stage.plan.gstart[first] + rank;
        sm.tok[pos] = static_cast<uint8_t>(tid / a.k_used);
        sm.dst[pos] = static_cast<uint8_t>(tid);
        if (is_first) {
            sm.gexp[sm.stage.plan.gidx[tid]] = a.slot_of ? a.slot_of[e] : e;
        }
    }
    __syncthreads();
}

// L2-hot weighted combine for one 64-column span, preserving exact routing order and shared expert FMA.
__device__ __forceinline__ void pk_combine_span(const PkMoeArgs& a, int sp, int tid) {
    constexpr int q = kPkMoeSpan / 4; // 16 float4s per token
    const int total = a.M * q;
    const int k_used = a.k_used;
    const int width = a.width;
    for (int i = tid; i < total; i += kPkThreads) {
        const int m = i / q;
        const int col = sp * kPkMoeSpan + (i - m * q) * 4;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < k_used; ++j) {
            const int pair = m * k_used + j;
            const float w = a.exp_w[pair];
            const float4 v = __ldcg(reinterpret_cast<const float4*>(a.down_parts + size_t(pair) * width + col));
            sum.x = fmaf(v.x, w, sum.x);
            sum.y = fmaf(v.y, w, sum.y);
            sum.z = fmaf(v.z, w, sum.z);
            sum.w = fmaf(v.w, w, sum.w);
        }
        if (a.shexp_out && a.shexp_logit) {
            const float sw = pk_sigmoid(a.shexp_logit[m]);
            const float4 sv = *reinterpret_cast<const float4*>(a.shexp_out + size_t(m) * width + col);
            sum.x = fmaf(sv.x, sw, sum.x);
            sum.y = fmaf(sv.y, sw, sum.y);
            sum.z = fmaf(sv.z, sw, sum.z);
            sum.w = fmaf(sv.w, sw, sum.w);
        }
        *reinterpret_cast<float4*>(a.block_out + size_t(m) * width + col) = sum;
    }
}

template <Quant TG, Quant TD>
__global__ void __launch_bounds__(kPkThreads) pk_moe_kernel(PkMoeArgs a) {
    __shared__ PkShared sm;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pk_plan(sm, a, tid);

    const int ng = sm.ng;
    const int n_row_blks = a.ff_dim >> 5;
    const int nsp = a.width / kPkMoeSpan;
    const __half2* hidden_ds = reinterpret_cast<const __half2*>(a.hidden_ds);
    __half2* mid_ds = reinterpret_cast<__half2*>(a.mid_ds);
    uint32_t* done = a.sync + kPkSyncGroups;
    uint32_t* span = a.sync + kPkSyncSpans;

    if (ng == 0) {
        for (int sp = static_cast<int>(blockIdx.x); sp < nsp; sp += static_cast<int>(gridDim.x)) {
            pk_combine_span(a, sp, tid);
        }
        return;
    }

    // ---- Phase 1: Fused Gate + Up + SwiGLU -> Q8_1 ----
    const int total_p1 = ng * n_row_blks;
    for (int it = static_cast<int>(blockIdx.x); it < total_p1; it += static_cast<int>(gridDim.x)) {
        const int g = it / n_row_blks;
        const int row_blk = it - g * n_row_blks;
        const int row0 = row_blk << 5;
        const int e0 = sm.start[g];
        const int e1 = sm.start[g + 1];
        const size_t e_idx = static_cast<size_t>(sm.gexp[g]);
        const uint8_t* gate_exp = a.gate_exps + e_idx * a.g_exp_bytes;
        const uint8_t* up_exp = a.up_exps + e_idx * a.u_exp_bytes;

        for (int pos = e0; pos < e1; ) {
            const int rem = e1 - pos;
            const int cnt = rem >= 4 ? 4 : rem;
            int tids[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < cnt) tids[k] = sm.tok[pos + k];
            }

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int r_local = (sub << 3) + warp;
                const int row = row0 + r_local;
                const uint8_t* g_row = gate_exp + size_t(row) * a.g_row_bytes;
                const uint8_t* u_row = up_exp + size_t(row) * a.u_row_bytes;
                auto run_dot = [&](auto nt_tag) {
                    constexpr int NT = decltype(nt_tag)::value;
                    float gv[NT], uv[NT];
                    if constexpr (TG == QUANT_Q4_K) {
                        pk_dot_q4k_q8_1_gate_up_rows<NT>(g_row, u_row, a.hidden_q8, hidden_ds, tids, a.K, lane, gv, uv);
                    } else {
                        pk_dot_iq_q8_1_gate_up_rows<TG, NT>(g_row, u_row, a.hidden_q8, hidden_ds, tids, a.K, lane, gv, uv);
                    }
                    if (lane == 0) {
                        #pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            sm.stage.p1.mid[k][r_local] = (gv[k] * pk_sigmoid(gv[k])) * uv[k];
                        }
                    }
                };
                if (cnt == 4) run_dot(std::integral_constant<int, 4>{});
                else if (cnt == 3) run_dot(std::integral_constant<int, 3>{});
                else if (cnt == 2) run_dot(std::integral_constant<int, 2>{});
                else run_dot(std::integral_constant<int, 1>{});
            }
            __syncthreads();

            if (warp < cnt) {
                const float v = sm.stage.p1.mid[warp][lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d = amax * (1.0f / 127.0f);
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = __float2int_rn(v * id);
                const size_t pidx = static_cast<size_t>(pos + warp);
                a.mid_q8[pidx * a.ff_dim + row0 + lane] = static_cast<int8_t>(q);
                int qsum = q;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                if (lane == 0) {
                    mid_ds[pidx * n_row_blks + row_blk] = __floats2half2_rn(d, d * float(qsum));
                }
            }
            pos += cnt;
            __syncthreads();
        }
        // All 256 threads have completed their stores to mid_q8/mid_ds before __syncthreads() above.
        if (tid == 0) pk_red_release_add_gpu(done + g, 1u);
    }

    // ---- Phase 2: Down Projection (SMEM-cached Q8_1 mid) + L2-hot Weighted Combine ----
    const int total_p2 = ng * nsp;
    int g_staged = -1;
    for (int it = static_cast<int>(blockIdx.x); it < total_p2; it += static_cast<int>(gridDim.x)) {
        const int g = it / nsp;
        const int sp = it - g * nsp;
        const int e0 = sm.start[g];
        const int e1 = sm.start[g + 1];
        const int g_cnt = e1 - e0;
        const size_t e_idx = static_cast<size_t>(sm.gexp[g]);
        const uint8_t* down_exp = a.down_exps + e_idx * a.d_exp_bytes;

        if (g != g_staged) {
            if (tid == 0) {
                while (pk_ld_acquire_gpu(done + g) < static_cast<unsigned>(n_row_blks)) {
                    pk_nanosleep(20);
                }
            }
            __syncthreads();
        }

        for (int t0 = 0; t0 < g_cnt; t0 += kPkTileSlots) {
            const int t_cnt = min(kPkTileSlots, g_cnt - t0);
            if (g != g_staged || g_cnt > kPkTileSlots) {
                // Coalesced L2-bypassing (__ldcg) load of this group's Q8_1 mid into shared memory.
                const int n_int4 = (t_cnt * a.ff_dim) >> 4;
                const int4* src_q4 = reinterpret_cast<const int4*>(a.mid_q8 + size_t(e0 + t0) * a.ff_dim);
                int4* dst_q4 = reinterpret_cast<int4*>(sm.stage.p2.hq);
                for (int i = tid; i < n_int4; i += kPkThreads) {
                    dst_q4[i] = __ldcg(src_q4 + i);
                }
                const int n_ds = t_cnt * n_row_blks;
                const uint32_t* src_ds = reinterpret_cast<const uint32_t*>(mid_ds + size_t(e0 + t0) * n_row_blks);
                uint32_t* dst_ds = reinterpret_cast<uint32_t*>(sm.stage.p2.hds);
                for (int i = tid; i < n_ds; i += kPkThreads) {
                    dst_ds[i] = __ldcg(src_ds + i);
                }
                __syncthreads();
                if (g_cnt <= kPkTileSlots) g_staged = g;
            }

            // 8 warps x 8 sub-iterations = 64 output rows in this span.
            constexpr int kSubRows = kPkMoeSpan / 8; // 8
            #pragma unroll
            for (int sub = 0; sub < kSubRows; ++sub) {
                const int r_local = (sub << 3) + warp;
                const int row = sp * kPkMoeSpan + r_local;
                const uint8_t* w_row = down_exp + size_t(row) * a.d_row_bytes;
                for (int off = 0; off < t_cnt; ) {
                    const int rem = t_cnt - off;
                    const int cnt = rem >= 4 ? 4 : rem;
                    auto run_down = [&](auto nt_tag) {
                        constexpr int NT = decltype(nt_tag)::value;
                        float v[NT];
                        if constexpr (TD == QUANT_Q4_K) {
                            int dummy[NT] = {};
                            tintero::q4k::dot_q4k_q8_1_rows<NT, true>(
                                w_row, sm.stage.p2.hq, sm.stage.p2.hds, dummy, off, a.ff_dim, lane, v);
                        } else {
                            pk_dot_iq_q8_1_rows_contig<TD, NT>(
                                w_row, sm.stage.p2.hq, sm.stage.p2.hds, off, a.ff_dim, lane, v);
                        }
                        if (lane == 0) {
                            #pragma unroll
                            for (int k = 0; k < NT; ++k) {
                                sm.stage.p2.out[(off + k) * kPkMoeSpan + r_local] = v[k];
                            }
                        }
                    };
                    if (cnt == 4) run_down(std::integral_constant<int, 4>{});
                    else if (cnt == 3) run_down(std::integral_constant<int, 3>{});
                    else if (cnt == 2) run_down(std::integral_constant<int, 2>{});
                    else run_down(std::integral_constant<int, 1>{});
                    off += cnt;
                }
            }
            __syncthreads();

            // Coalesced float4 stores to L2-hot down_parts.
            constexpr int q = kPkMoeSpan / 4; // 16
            const int nq = t_cnt * q;
            for (int i = tid; i < nq; i += kPkThreads) {
                const int e = i / q;
                const int c = i - e * q;
                const int col = sp * kPkMoeSpan + c * 4;
                *reinterpret_cast<float4*>(a.down_parts + size_t(sm.dst[e0 + t0 + e]) * a.width + col) =
                    *reinterpret_cast<const float4*>(&sm.stage.p2.out[e * kPkMoeSpan + c * 4]);
            }
            __syncthreads();
        }

        if (tid == 0) {
            sm.last = (pk_arrive_gpu(span + sp) + 1u == static_cast<unsigned>(ng)) ? 1 : 0;
        }
        __syncthreads();
        if (sm.last) {
            pk_combine_span(a, sp, tid);
            __syncthreads();
        }
    }

    // Last CTA across the grid resets all sync words so back-to-back launches and CUDA graph
    // replays need zero cudaMemset calls.
    __syncthreads();
    if (tid == 0) {
        sm.last = (pk_arrive_gpu(a.sync + kPkSyncArrive) + 1u == gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (sm.last) {
        for (int g = tid; g < ng; g += kPkThreads) done[g] = 0u;
        for (int sp = tid; sp < nsp; sp += kPkThreads) span[sp] = 0u;
        if (tid == 0) a.sync[kPkSyncArrive] = 0u;
    }
}

template <Quant TG, Quant TD>
int pk_moe_coop_blocks() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 0;
    }
    if (cached[dev] != 0) return cached[dev] > 0 ? cached[dev] : 0;

    int coop = 0, sms = 0, per = 0;
    if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !coop ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, pk_moe_kernel<TG, TD>, kPkThreads, 0) != cudaSuccess ||
        sms <= 0 || per <= 0) {
        cudaGetLastError();
        cached[dev] = -1;
        return 0;
    }
    cached[dev] = sms * per;
    return cached[dev];
}

template <Quant TG, Quant TD>
bool launch_pk_moe_typed(const PkMoeArgs& args, cudaStream_t stream) {
    const int blocks = pk_moe_coop_blocks<TG, TD>();
    if (blocks <= 0) return false;
    PkMoeArgs copy = args;
    void* params[] = {&copy};
    const cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(pk_moe_kernel<TG, TD>),
        dim3(static_cast<unsigned>(blocks)), dim3(kPkThreads), params, 0, stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "tintero: pk_moe cooperative launch failed (%s)\n", cudaGetErrorString(err));
        return false;
    }
    return true;
}

#define PK_MOE_PAIRS(X) \
    X(QUANT_Q4_K,    QUANT_Q4_K)    \
    X(QUANT_IQ4_XS,  QUANT_IQ4_XS)  \
    X(QUANT_IQ3_XXS, QUANT_IQ3_XXS) \
    X(QUANT_IQ3_S,   QUANT_IQ3_S)   \
    X(QUANT_IQ2_XXS, QUANT_IQ2_XXS) \
    X(QUANT_IQ2_XS,  QUANT_IQ2_XS)  \
    X(QUANT_IQ2_S,   QUANT_IQ2_S)   \
    X(QUANT_IQ1_M,   QUANT_IQ1_M)   \
    X(QUANT_IQ2_XXS, QUANT_IQ3_S)   \
    X(QUANT_IQ2_XXS, QUANT_IQ4_XS)  \
    X(QUANT_IQ2_XS,  QUANT_IQ3_S)   \
    X(QUANT_IQ2_XS,  QUANT_IQ4_XS)  \
    X(QUANT_IQ2_S,   QUANT_IQ3_S)   \
    X(QUANT_IQ2_S,   QUANT_IQ4_XS)  \
    X(QUANT_IQ3_XXS, QUANT_IQ4_XS)  \
    X(QUANT_IQ3_XXS, QUANT_Q4_K)    \
    X(QUANT_IQ3_S,   QUANT_IQ4_XS)  \
    X(QUANT_IQ4_XS,  QUANT_Q4_K)    \
    X(QUANT_IQ1_M,   QUANT_IQ3_S)   \
    X(QUANT_IQ1_M,   QUANT_IQ4_XS)  \
    X(QUANT_Q4_K,    QUANT_IQ4_XS)

constexpr uint32_t pk_pair_key(uint32_t tg, uint32_t td) {
    return (tg << 8) | td;
}

} // namespace

bool pk_moe_supported_pair(uint32_t gate_type, uint32_t down_type) {
    switch (pk_pair_key(gate_type, down_type)) {
#define PK_CASE_OK(TG, TD) case pk_pair_key(TG, TD): return true;
        PK_MOE_PAIRS(PK_CASE_OK)
#undef PK_CASE_OK
        default: return false;
    }
}

bool pk_moe_shapes_ok(int K, int ff_dim, int width, int k_used, int M) {
    return M >= 1 && M <= kPkMoeMaxTokens &&
           k_used >= 1 && k_used <= kPkMoeMaxK &&
           (M * k_used) <= kPkMoeCap &&
           K > 0 && (K % 256) == 0 &&
           ff_dim > 0 && (ff_dim % 256) == 0 && ff_dim <= kPkMoeMaxFfDim &&
           width > 0 && (width % kPkMoeSpan) == 0 && (width / kPkMoeSpan) <= kPkMoeMaxSpans;
}

bool launch_pk_moe(const PkMoeArgs& args, cudaStream_t stream) {
    if (!pk_moe_shapes_ok(args.K, args.ff_dim, args.width, args.k_used, args.M)) return false;
    if (!args.gate_exps || !args.up_exps || !args.down_exps || !args.hidden_q8 || !args.hidden_ds ||
        !args.exp_ids || !args.exp_w || !args.mid_q8 || !args.mid_ds || !args.down_parts ||
        !args.block_out || !args.sync) {
        return false;
    }
    if (args.shexp_out && !args.shexp_logit) return false;
    if ((reinterpret_cast<uintptr_t>(args.down_parts) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(args.block_out) & 15) != 0 ||
        (args.shexp_out && (reinterpret_cast<uintptr_t>(args.shexp_out) & 15) != 0) ||
        (reinterpret_cast<uintptr_t>(args.mid_q8) & 15) != 0) {
        return false;
    }
    switch (pk_pair_key(args.gate_type, args.down_type)) {
#define PK_CASE_RUN(TG, TD) case pk_pair_key(TG, TD): return launch_pk_moe_typed<TG, TD>(args, stream);
        PK_MOE_PAIRS(PK_CASE_RUN)
#undef PK_CASE_RUN
        default: return false;
    }
}

} // namespace qwen4

#endif // STRATA_USE_HIP
