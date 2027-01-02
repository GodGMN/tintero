#pragma once

#include "top20.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace qwen4 {

// 1-bit / 2-bit per-32-group LM-head shortlist proxy.
//
// Scores all `vocab` rows via a compact 1-bit (sign + L2 scale) or 2-bit ({-3,-1,+1,+3} + L2 scale)
// quantized proxy, selects the top `k_cand` candidate rows via a 2-pass GPU histogram, and lets
// the caller evaluate exact quantized dot products only on those `k_cand` rows.
//
// - 1-bit proxy (96 bytes / 256 elems = 384 B/row for K=2048): ~91 MiB for 248K vocab.
//   Used for MTP drafting (100% lossless because the target model verifies every draft token).
// - 2-bit proxy (160 bytes / 256 elems = 640 B/row for K=2048): ~152 MiB for 248K vocab.
//   Opt-in for single-token decode (`TINTERO_QWEN4_HEAD_PROXY=1`) with exact top-4096 rescore.

namespace head_proxy_detail {

constexpr int kHistBins = 1024;
constexpr int kAuxMaxOrd = 0;
constexpr int kAuxMinOrd = 1;
constexpr int kAuxCutBin = 2;
constexpr int kAuxEqBudget = 3;
constexpr int kAuxOutCount = 4;
constexpr int kAuxEqTaken = 5;
constexpr int kAuxNonFinite = 6;
constexpr int kAuxInts = 16;

__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ord_to_f32(uint32_t u) {
    const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float wp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float wp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

template <int BITS>
__global__ void build_proxy_kernel(const float* __restrict__ w_f32,
                                   void* __restrict__ codes_v,
                                   __half* __restrict__ scales,
                                   int K, int row0, int rn) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_groups = K >> 5;
    if (g >= n_groups || r >= rn) return;

    const float w = w_f32[size_t(r) * K + (g << 5) + lane];
    const size_t dst = size_t(row0 + r) * n_groups + g;

    if constexpr (BITS == 1) {
        const float sum_abs = wp_sum(fabsf(w));
        const float sc = sum_abs * (1.0f / 32.0f);
        const uint32_t mask = __ballot_sync(0xffffffff, w >= 0.0f);
        if (lane == 0) {
            static_cast<uint32_t*>(codes_v)[dst] = mask;
            scales[dst] = __float2half_rn(sc);
        }
    } else {
        static_assert(BITS == 2);
        const float amax = wp_max(fabsf(w));
        float sc = amax * (1.0f / 3.0f);
        uint32_t q = 2u;
        if (sc > 0.0f) {
            // Two Lloyd-Max / least-squares iterations for symmetric 2-bit levels {-3, -1, +1, +3}.
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const float u = w / sc;
                q = (u >= 0.0f) ? ((u >= 2.0f) ? 3u : 2u) : ((u <= -2.0f) ? 0u : 1u);
                const float c = static_cast<float>(static_cast<int>(q) * 2 - 3);
                const float num = wp_sum(w * c);
                const float den = wp_sum(c * c);
                sc = (den > 0.0f && num > 0.0f) ? (num / den) : sc;
            }
            const float u = w / sc;
            q = (u >= 0.0f) ? ((u >= 2.0f) ? 3u : 2u) : ((u <= -2.0f) ? 0u : 1u);
            const float c = static_cast<float>(static_cast<int>(q) * 2 - 3);
            const float num = wp_sum(w * c);
            const float den = wp_sum(c * c);
            sc = (den > 0.0f) ? fmaxf(0.0f, num / den) : 0.0f;
        }
        const uint32_t b0 = __ballot_sync(0xffffffff, (q & 1u) != 0u);
        const uint32_t b1 = __ballot_sync(0xffffffff, (q & 2u) != 0u);
        if (lane == 0) {
            static_cast<uint2*>(codes_v)[dst] = make_uint2(b0, b1);
            scales[dst] = __float2half_rn(sc);
        }
    }
}

__global__ void proxy_reset_aux_kernel(uint32_t* __restrict__ aux, uint32_t* __restrict__ hist) {
    // One block per active query, including the single-query case.
    aux += blockIdx.x * kAuxInts;
    hist += blockIdx.x * kHistBins;
    const int tid = threadIdx.x;
    if (tid == 0) {
        aux[kAuxMaxOrd] = 0u;
        aux[kAuxMinOrd] = 0xFFFFFFFFu;
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = 0u;
        aux[kAuxOutCount] = 0u;
        aux[kAuxEqTaken] = 0u;
        aux[kAuxNonFinite] = 0u;
    }
    for (int i = tid; i < kHistBins; i += blockDim.x) hist[i] = 0u;
}

// A compact draft screen stores original IDs followed by one live-row count.
// Graph replay keeps the addresses and grid fixed. No unfilled or stale FIFO
// row may contribute to the score range, histogram or exact candidate set.
__device__ __forceinline__ int live_rows(const int* ids, int capacity) {
    return ids ? ids[capacity] : capacity;
}

// 4 warps/block = 128 threads. Each warp scores one vocab row at a time.
// For K <= 2048, builds a 4-element signed subset-sum LUT in shared memory
// (group stride 129 floats -> coprime with 32 banks) so 1-bit is 8 LUT loads
// and 2-bit is 16 LUT loads per 32 weights with zero branches.
// For 2048 < K <= 4096, falls back to conflict-free sx[n_groups * 33] layout.
template <int BITS>
__global__ void proxy_gemv_smem_kernel(const void* __restrict__ codes_v,
                                       const __half* __restrict__ scales,
                                       const int* __restrict__ ids,
                                       const float* __restrict__ x,
                                       float* __restrict__ scores,
                                       uint32_t* __restrict__ aux,
                                       int K, int vocab) {
    extern __shared__ float smem[];
    const int n_groups = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool use_lut4 = (K <= 2048);

    float* sx = smem;
    float* sx_sum = smem + n_groups * 33;

    if (use_lut4) {
        // Each group of 32 floats -> 8 quadruples * 16 signed subset sums = 128 floats, padded to 129.
        const int n_quads = n_groups * 8;
        for (int q = tid; q < n_quads; q += blockDim.x) {
            const int g = q >> 3;
            const int n = q & 7;
            const float* xp = x + (q << 2);
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float* dst = smem + g * 129 + n * 16;
            const float p00 = -x0 - x1, p01 = x0 - x1, p10 = -x0 + x1, p11 = x0 + x1;
            const float q00 = -x2 - x3, q01 = x2 - x3, q10 = -x2 + x3, q11 = x2 + x3;
            dst[0]  = p00 + q00; dst[1]  = p01 + q00; dst[2]  = p10 + q00; dst[3]  = p11 + q00;
            dst[4]  = p00 + q01; dst[5]  = p01 + q01; dst[6]  = p10 + q01; dst[7]  = p11 + q01;
            dst[8]  = p00 + q10; dst[9]  = p01 + q10; dst[10] = p10 + q10; dst[11] = p11 + q10;
            dst[12] = p00 + q11; dst[13] = p01 + q11; dst[14] = p10 + q11; dst[15] = p11 + q11;
        }
    } else {
        for (int g = warp; g < n_groups; g += 4) {
            const float xv = x[(g << 5) + lane];
            sx[g * 33 + lane] = xv;
            const float gs = wp_sum(xv);
            if (lane == 0) sx_sum[g] = gs;
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    float local_min = INFINITY;
    int local_nf = 0;

    vocab = live_rows(ids, vocab);
    const int row_step = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < vocab; row += row_step) {
        float acc = 0.0f;
        const size_t base = size_t(row) * n_groups;
        if (use_lut4) {
            for (int g = lane; g < n_groups; g += 32) {
                const float sc = __half2float(scales[base + g]);
                const float* gl = smem + g * 129;
                if constexpr (BITS == 1) {
                    const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                    float s0 = gl[0 * 16 + (m0 & 15u)]
                             + gl[1 * 16 + ((m0 >> 4) & 15u)]
                             + gl[2 * 16 + ((m0 >> 8) & 15u)]
                             + gl[3 * 16 + ((m0 >> 12) & 15u)]
                             + gl[4 * 16 + ((m0 >> 16) & 15u)]
                             + gl[5 * 16 + ((m0 >> 20) & 15u)]
                             + gl[6 * 16 + ((m0 >> 24) & 15u)]
                             + gl[7 * 16 + (m0 >> 28)];
                    acc = fmaf(s0, sc, acc);
                } else {
                    const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                    const uint32_t m0 = m.x, m1 = m.y;
                    float s0 = gl[0 * 16 + (m0 & 15u)]
                             + gl[1 * 16 + ((m0 >> 4) & 15u)]
                             + gl[2 * 16 + ((m0 >> 8) & 15u)]
                             + gl[3 * 16 + ((m0 >> 12) & 15u)]
                             + gl[4 * 16 + ((m0 >> 16) & 15u)]
                             + gl[5 * 16 + ((m0 >> 20) & 15u)]
                             + gl[6 * 16 + ((m0 >> 24) & 15u)]
                             + gl[7 * 16 + (m0 >> 28)];
                    float s1 = gl[0 * 16 + (m1 & 15u)]
                             + gl[1 * 16 + ((m1 >> 4) & 15u)]
                             + gl[2 * 16 + ((m1 >> 8) & 15u)]
                             + gl[3 * 16 + ((m1 >> 12) & 15u)]
                             + gl[4 * 16 + ((m1 >> 16) & 15u)]
                             + gl[5 * 16 + ((m1 >> 20) & 15u)]
                             + gl[6 * 16 + ((m1 >> 24) & 15u)]
                             + gl[7 * 16 + (m1 >> 28)];
                    acc = fmaf(fmaf(2.0f, s1, s0), sc, acc);
                }
            }
        } else {
            for (int g = lane; g < n_groups; g += 32) {
                const float sc = __half2float(scales[base + g]);
                const float* xg = sx + g * 33;
                const float gsum = sx_sum[g];
                if constexpr (BITS == 1) {
                    const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                    float s0 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        if ((m0 >> j) & 1u) s0 += xg[j];
                    }
                    acc = fmaf(fmaf(2.0f, s0, -gsum), sc, acc);
                } else {
                    const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                    float s0 = 0.0f, s1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const float xv = xg[j];
                        if ((m.x >> j) & 1u) s0 += xv;
                        if ((m.y >> j) & 1u) s1 += xv;
                    }
                    acc = fmaf(fmaf(4.0f, s1, fmaf(2.0f, s0, -3.0f * gsum)), sc, acc);
                }
            }
        }
        acc = wp_sum(acc);
        if (lane == 0) {
            scores[row] = acc;
            if (isfinite(acc)) {
                local_max = fmaxf(local_max, acc);
                local_min = fminf(local_min, acc);
            } else {
                local_nf = 1;
            }
        }
    }

    __shared__ float sm_max[4], sm_min[4];
    __shared__ int sm_nf[4];
    if (lane == 0) {
        sm_max[warp] = local_max;
        sm_min[warp] = local_min;
        sm_nf[warp] = local_nf;
    }
    __syncthreads();
    if (tid == 0) {
        float bmax = -INFINITY, bmin = INFINITY;
        int bnf = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            bmax = fmaxf(bmax, sm_max[w]);
            bmin = fminf(bmin, sm_min[w]);
            bnf |= sm_nf[w];
        }
        if (isfinite(bmax)) atomicMax(&aux[kAuxMaxOrd], f32_to_ord(bmax));
        if (isfinite(bmin)) atomicMin(&aux[kAuxMinOrd], f32_to_ord(bmin));
        if (bnf) atomicOr(&aux[kAuxNonFinite], 1u);
    }
}

// 8 warps/block = 256 threads, ~2.5 KB SMEM (100% occupancy on SM89).
// Quantizes x per 32-element group to int8 and stores transposed sx_q8[b * n_groups + g]
// so consecutive lanes access consecutive SMEM banks with zero bank conflicts.
// Portable to the HIP build: the shim maps __dp4a to AMD's packed signed dot product and every shuffle here
// is a full-wave 0xffffffff mask, which is what require_full_wave_mask accepts on wave32 RDNA.
// Each wave reads a vocabulary row once for up to four independent MTP queries.
// The grouped path has no row mapping and uses 64 groups of 32 features.
template <int BITS, int Queries = 1>
__global__ void proxy_gemv_dp4a_kernel(const void* __restrict__ codes_v,
                                       const __half* __restrict__ scales,
                                       const int* __restrict__ ids,
                                       const float* __restrict__ x,
                                       float* __restrict__ scores,
                                       uint32_t* __restrict__ aux,
                                       int K, int vocab) {
#if defined(STRATA_USE_HIP) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    extern __shared__ uint32_t smem_u32[];
    static_assert(Queries == 1 || (Queries >= 2 && Queries <= 4 && BITS == 1));
    const int n_groups = Queries == 1 ? K >> 5 : 64;
    const int groups = Queries * n_groups;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t* sx_q8 = reinterpret_cast<int32_t*>(smem_u32);
    float* sx_sc = reinterpret_cast<float*>(sx_q8 + 8 * groups);
    int32_t* sx_qsum = reinterpret_cast<int32_t*>(sx_sc + groups);

    for (int g = warp; g < groups; g += 8) {
        const float xv = x[(g << 5) + lane];
        float amax = fabsf(xv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const bool fin = isfinite(amax);
        const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = fin ? max(-127, min(127, __float2int_rn(xv * inv))) : 0;
        int32_t qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) {
            sx_sc[g] = fin ? (amax * (1.0f / 127.0f)) : amax;
            sx_qsum[g] = qsum;
        }
        const int32_t q0 = q & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, q, 8) & 0xFF;
        const int32_t q2 = __shfl_down_sync(0xffffffffu, q, 16) & 0xFF;
        const int32_t q3 = __shfl_down_sync(0xffffffffu, q, 24) & 0xFF;
        if (lane < 8) {
            sx_q8[lane * groups + g] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    __syncthreads();

    // With K=2048 each lane reuses exactly two groups per query across
    // all output rows assigned to this wave. Keep them out of the LDS loop.
    int32_t packed[2][8][Queries], sums[2][Queries];
    float scales_x[2][Queries];
    if constexpr (Queries > 1) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            #pragma unroll
            for (int t = 0; t < Queries; ++t) {
                const int g = lane + 32 * u + t * n_groups;
                scales_x[u][t] = sx_sc[g];
                sums[u][t] = sx_qsum[g];
                #pragma unroll
                for (int b = 0; b < 8; ++b) packed[u][b][t] = sx_q8[b * groups + g];
            }
        }
    }

    float local_max[Queries], local_min[Queries];
    int local_nf[Queries] = {};
    #pragma unroll
    for (int t = 0; t < Queries; ++t) {
        local_max[t] = -INFINITY;
        local_min[t] = INFINITY;
    }

    vocab = live_rows(ids, vocab);
    const int row_step = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < vocab; row += row_step) {
        float acc[Queries] = {};
        const size_t base = size_t(row) * n_groups;
        if constexpr (Queries > 1) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int g = lane + 32 * u;
                const float scale = __half2float(scales[base + g]);
                const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                #pragma unroll
                for (int t = 0; t < Queries; ++t) {
                    int32_t s0 = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b)
                        s0 = __dp4a(static_cast<int32_t>((m0 >> b) & 0x01010101u), packed[u][b][t], s0);
                    acc[t] = fmaf(static_cast<float>(2 * s0 - sums[u][t]), scale * scales_x[u][t], acc[t]);
                }
            }
        } else {
            for (int g = lane; g < n_groups; g += 32) {
                const float scale = __half2float(scales[base + g]);
                const float sc = scale * sx_sc[g];
                const int32_t qsum = sx_qsum[g];
                if constexpr (BITS == 1) {
                    const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                    int32_t s0 = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b)
                        s0 = __dp4a(static_cast<int32_t>((m0 >> b) & 0x01010101u), sx_q8[b * n_groups + g], s0);
                    acc[0] = fmaf(static_cast<float>(2 * s0 - qsum), sc, acc[0]);
                } else {
                    const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                    const uint32_t m0 = m.x, m1 = m.y;
                    int32_t s0 = 0, s1 = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const int32_t xq = sx_q8[b * n_groups + g];
                        s0 = __dp4a(static_cast<int32_t>((m0 >> b) & 0x01010101u), xq, s0);
                        s1 = __dp4a(static_cast<int32_t>((m1 >> b) & 0x01010101u), xq, s1);
                    }
                    acc[0] = fmaf(static_cast<float>(4 * s1 + 2 * s0 - 3 * qsum), sc, acc[0]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Queries; ++t) {
            const float score = wp_sum(acc[t]);
            if (lane == 0) {
                scores[size_t(t) * vocab + row] = score;
                if (isfinite(score)) {
                    local_max[t] = fmaxf(local_max[t], score);
                    local_min[t] = fminf(local_min[t], score);
                } else {
                    local_nf[t] = 1;
                }
            }
        }
    }

    __shared__ float sm_max[Queries][8], sm_min[Queries][8];
    __shared__ int sm_nf[Queries][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < Queries; ++t) {
            sm_max[t][warp] = local_max[t];
            sm_min[t][warp] = local_min[t];
            sm_nf[t][warp] = local_nf[t];
        }
    }
    __syncthreads();
    if (tid < Queries) {
        float bmax = -INFINITY, bmin = INFINITY;
        int bnf = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bmax = fmaxf(bmax, sm_max[tid][w]);
            bmin = fminf(bmin, sm_min[tid][w]);
            bnf |= sm_nf[tid][w];
        }
        uint32_t* row_aux = aux + tid * kAuxInts;
        if (isfinite(bmax)) atomicMax(&row_aux[kAuxMaxOrd], f32_to_ord(bmax));
        if (isfinite(bmin)) atomicMin(&row_aux[kAuxMinOrd], f32_to_ord(bmin));
        if (bnf) atomicOr(&row_aux[kAuxNonFinite], 1u);
    }
#endif
}

inline int proxy_opt_tristate() {
    static const int v = []() {
        const char* p = std::getenv("TINTERO_QWEN4_OPT_PROXY");
        if (p && p[0] != '\0') return (std::string_view(p) != "0") ? 1 : 0;
        const char* m = std::getenv("TINTERO_QWEN4_DENSE_OPT");
        if (m && m[0] != '\0') return (std::string_view(m) != "0") ? 1 : 0;
        return -1;
    }();
    return v;
}

inline bool proxy_opt_enabled() {
    const int tri = proxy_opt_tristate();
    return tri != 0;
}

inline bool proxy_carveout_enabled(int cc_major, int cc_minor) {
    const int tri = proxy_opt_tristate();
    if (tri >= 0) return tri != 0;
#ifdef STRATA_USE_HIP
    return false;
#else
    return (cc_major == 8 && cc_minor == 9) || cc_major >= 9;
#endif
}

__global__ void proxy_hist_kernel(const float* __restrict__ scores,
                                  const uint32_t* __restrict__ aux,
                                  uint32_t* __restrict__ hist,
                                  int vocab, const int* ids) {
    vocab = live_rows(ids, vocab);
    __shared__ uint32_t sh[kHistBins];
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const float hi = ord_to_f32(aux[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = scores[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist[i], sh[i]);
    }
}

__global__ void proxy_find_cut_kernel(const uint32_t* __restrict__ hist,
                                      uint32_t* __restrict__ aux,
                                      int k_cand) {
    uint32_t above = 0;
    for (int b = kHistBins - 1; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (above + c >= static_cast<uint32_t>(k_cand)) {
            aux[kAuxCutBin] = static_cast<uint32_t>(b);
            aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand) - above;
            return;
        }
        above += c;
    }
    aux[kAuxCutBin] = 0u;
    aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand);
}

// Bit-exact parallel reverse prefix scan over kHistBins bins in 1 block of 256 threads.
__global__ void proxy_find_cut_parallel_kernel(const uint32_t* __restrict__ hist,
                                               uint32_t* __restrict__ aux,
                                               int k_cand) {
    static_assert(kHistBins % 256 == 0, "kHistBins must be a multiple of 256");
    constexpr int kPerThread = kHistBins / 256;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t csum = 0u;
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        csum += hist[(kHistBins - 1) - (tid * kPerThread + i)];
    }
    uint32_t wsum = csum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wsum, off);
        if (lane >= off) wsum += up;
    }
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[8];
    if (lane == 31) sm_w[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            sm_woff[w] = run;
            run += sm_w[w];
        }
    }
    __syncthreads();
    const uint32_t end_above = sm_woff[warp] + wsum;
    const uint32_t start_above = end_above - csum;
    const uint32_t target = static_cast<uint32_t>(k_cand);
    if (target == 0u) {
        if (tid == 0) {
            aux[kAuxCutBin] = kHistBins - 1;
            aux[kAuxEqBudget] = 0u;
        }
        return;
    }
    if (start_above < target && end_above >= target) {
        uint32_t above = start_above;
        for (int i = 0; i < kPerThread; ++i) {
            const int b = (kHistBins - 1) - (tid * kPerThread + i);
            const uint32_t c = hist[b];
            if (above + c >= target) {
                aux[kAuxCutBin] = static_cast<uint32_t>(b);
                aux[kAuxEqBudget] = target - above;
                return;
            }
            above += c;
        }
    } else if (tid == 255 && end_above < target) {
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = target;
    }
}

template<bool Fused>
__global__ void proxy_collect_kernel(const float* __restrict__ scores,
                                     uint32_t* __restrict__ aux,
                                     int* __restrict__ cand_ids,
                                     int vocab, int k_cand, const int* ids, const uint32_t* hist, bool adaptive) {
    vocab = live_rows(ids, vocab);
    const float hi = ord_to_f32(aux[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;
    // A single workgroup can choose the cutoff and collect IDs without
    // publishing a second grid. The gap is a proxy logit margin, not a probability.
    if constexpr (Fused) {
        if (threadIdx.x == 0) {
            int target = k_cand, above = 0, top = -1;
            for (int b = kHistBins - 1; b >= 0; --b) {
                const int n = int(hist[b]);
                if (!n) continue;
                if (adaptive && above < 2 && above + n >= 2 && inv_span > 0 && !aux[kAuxNonFinite]) {
                    const float gap = above == 1 ? float(top - b) / inv_span : 0.0f;
                    target = min(k_cand, gap >= 4 ? 256 : gap >= 2 ? 512 : gap >= 1 ? 1024 : 2048);
                }
                if (!above) top = b;
                if (above + n >= target) {
                    aux[kAuxCutBin] = b;
                    aux[kAuxEqBudget] = target - above;
                    break;
                }
                above += n;
            }
        }
        __syncthreads();
    }
    const int cut_bin = static_cast<int>(aux[kAuxCutBin]);
    const uint32_t eq_budget = aux[kAuxEqBudget];

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = scores[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        bool take = (bin > cut_bin);
        if (!take && bin == cut_bin) {
            take = (atomicAdd(&aux[kAuxEqTaken], 1u) < eq_budget);
        }
        if (take) {
            const uint32_t pos = atomicAdd(&aux[kAuxOutCount], 1u);
            if (pos < static_cast<uint32_t>(k_cand)) {
                cand_ids[pos] = ids ? ids[row] : row;
            }
        }
    }
}

__global__ void proxy_fill_all_kernel(int* __restrict__ cand_ids, uint32_t* __restrict__ aux, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) cand_ids[i] = i;
    if (i == 0) {
        aux[kAuxOutCount] = static_cast<uint32_t>(vocab);
        aux[kAuxNonFinite] = 0u;
    }
}

inline bool proxy_tail_prob_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("TINTERO_QWEN4_PROXY_TAIL_PROB");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

__global__ void proxy_argmax_candidates_kernel(const int* __restrict__ cand_ids,
                                               const float* __restrict__ cand_scores,
                                               const uint32_t* __restrict__ aux,
                                               const uint32_t* __restrict__ hist,
                                               const int* __restrict__ row_ids,
                                               int k_cap,
                                               int proxy_cap,
                                               int full_vocab,
                                               int* __restrict__ out_id,
                                               float* __restrict__ out_prob = nullptr,
                                               int* out_count = nullptr) {
    const int n_cand = min(static_cast<int>(aux[kAuxOutCount]), k_cap);
    if (!threadIdx.x && out_count) *out_count = n_cand;
    float best_v = -INFINITY;
    int best_id = 0x7fffffff;
    for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
        const float v = cand_scores[i];
        const int id = cand_ids[i];
        if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_id;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = sv[threadIdx.x + stride];
            const int oi = si[threadIdx.x + stride];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (out_prob) {
        const float max_v = sv[0];
        const int win_id = (si[0] == 0x7fffffff) ? 0 : si[0];
        float sum_exp = 0.0f;
        if (isfinite(max_v)) {
            for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
                const float v = cand_scores[i];
                if (isfinite(v)) sum_exp += __expf(v - max_v);
            }
        }
        __syncthreads();
        sv[threadIdx.x] = sum_exp;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) sv[threadIdx.x] += sv[threadIdx.x + stride];
            __syncthreads();
        }
        const float cand_sum = sv[0];
        float tail_sum = 0.0f;
        if (hist && full_vocab > n_cand && isfinite(max_v)) {
            const float hi = ord_to_f32(aux[kAuxMaxOrd]);
            const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
            const float lo = fmaxf(raw_lo, hi - 64.0f);
            const float span = hi - lo;
            const int cut_bin = static_cast<int>(aux[kAuxCutBin]);
            float t_exp = 0.0f;
            int t_cnt = 0;
            if (span > 0.0f && cut_bin > 0) {
                const float bin_w = span / float(kHistBins - 1);
                for (int b = threadIdx.x; b < cut_bin; b += blockDim.x) {
                    const uint32_t c = hist[b];
                    if (c > 0u) {
                        const float v_b = lo + (float(b) + 0.5f) * bin_w;
                        // Keep proxy tail strictly below max_v so 1-bit jitter cannot blow up expf.
                        const float diff = fminf(v_b - max_v, -0.5f);
                        t_exp += float(c) * __expf(diff);
                        t_cnt += static_cast<int>(c);
                    }
                }
            }
            __syncthreads();
            sv[threadIdx.x] = t_exp;
            si[threadIdx.x] = t_cnt;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (threadIdx.x < stride) {
                    sv[threadIdx.x] += sv[threadIdx.x + stride];
                    si[threadIdx.x] += si[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0 && si[0] > 0 && isfinite(sv[0])) {
                const int live_v = live_rows(row_ids, proxy_cap);
                const int eff_full = max(full_vocab, live_v);
                const int rem_vocab = max(0, eff_full - n_cand);
                tail_sum = sv[0] * (float(rem_vocab) / float(si[0]));
            }
        }
        if (threadIdx.x == 0) {
            const float denom = cand_sum + tail_sum;
            *out_id = win_id;
            *out_prob = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        }
    } else if (threadIdx.x == 0) {
        *out_id = (si[0] == 0x7fffffff) ? 0 : si[0];
    }
}

__global__ void reduce_top20_candidates_stage1(const int* __restrict__ cand_ids,
                                               const float* __restrict__ cand_scores,
                                               const uint32_t* __restrict__ aux,
                                               int k_cap,
                                               uint64_t* __restrict__ out) {
    using Sort = cub::BlockRadixSort<uint64_t, 128, 8>;
    __shared__ typename Sort::TempStorage storage;
    const int n_cand = min(static_cast<int>(aux[kAuxOutCount]), k_cap);
    uint64_t items[8];
    for (int i = 0; i < 8; ++i) {
        const int idx = blockIdx.x * top_tile + threadIdx.x + 128 * i;
        items[i] = (idx < n_cand) ? rank_logit(cand_scores[idx], static_cast<unsigned>(cand_ids[idx])) : 0ull;
    }
    Sort(storage).SortDescendingBlockedToStriped(items);
    if (threadIdx.x < shortlist) {
        out[size_t(blockIdx.x) * shortlist + threadIdx.x] = items[0];
    }
}

__global__ void unpack_top20_candidates_kernel(const uint64_t* __restrict__ keys,
                                               const int* __restrict__ cand_ids,
                                               const float* __restrict__ cand_scores,
                                               const uint32_t* __restrict__ aux,
                                               int k_cap,
                                               RankedLogit* __restrict__ out) {
    const int i = threadIdx.x;
    if (i >= shortlist) return;
    const uint64_t key = keys[i];
    if (aux[kAuxNonFinite] || !key || key == UINT64_MAX) {
        out[i] = {-1, 0.0f};
        return;
    }
    const int id = static_cast<int>(~static_cast<unsigned>(key));
    const uint32_t ord = static_cast<uint32_t>(key >> 32);
    const float score = ord_to_f32(ord);
    (void)cand_ids;
    (void)cand_scores;
    (void)aux;
    (void)k_cap;
    out[i] = {id, score};
}

inline bool proxy_1bit_mma_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("TINTERO_QWEN4_PROXY_1BIT_MMA");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

__device__ __forceinline__ uint32_t unpack_4bit_to_i8x4(uint32_t nib) {
    return (nib * 0x00204081u) & 0x01010101u;
}

// SM80+ (including Blackwell sm_120a) INT8 Tensor Core batched 1-bit LM-head proxy GEMM.
// Each warp computes 16 vocab rows x B (2..8) queries per 32-element group using a single
// `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` instruction (zero warp reduction, zero weight
// shuffles via L1-broadcast uint4/uint2 loads, dead-column skipping for B < 8, resident-wave grid).
// Requires K % 512 == 0 (n_groups % 16 == 0) and 2 <= B <= 8.
template <int B>
__global__ void proxy_gemm_1bit_mma_kernel(const void* __restrict__ codes_v,
                                           const __half* __restrict__ scales,
                                           const float* __restrict__ x,
                                           float* __restrict__ scores,
                                           uint32_t* __restrict__ aux,
                                           int K, int vocab) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint32_t smem_u32[];
    const int n_groups = K >> 5;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int t4 = lane & 3;     // 0..3

    // Bank-conflict-free SMEM layout:
    //   s_x[g * 64 + half * 32 + tok * 4 + t4] -> lane reads s_x[g * 64 + half * 32 + lane]!
    //   s_sc2[g * 8 + tok]  = 2.0f * x_sc
    //   s_bias[g * 8 + tok] = -float(qsum) * x_sc
    uint32_t* s_x = smem_u32;
    float* s_sc2 = reinterpret_cast<float*>(s_x + n_groups * 64);
    float* s_bias = s_sc2 + n_groups * 8;

    const int total_tg = n_groups * 8;
    for (int tg = warp; tg < total_tg; tg += 8) {
        const int g = tg >> 3;
        const int tok = tg & 7;
        if (tok >= B) {
            if (lane == 0) {
                s_sc2[g * 8 + tok] = 0.0f;
                s_bias[g * 8 + tok] = 0.0f;
            }
            if (lane < 4) {
                s_x[g * 64 + tok * 4 + lane] = 0u;
                s_x[g * 64 + 32 + tok * 4 + lane] = 0u;
            }
        } else {
            const float xv = x[size_t(tok) * K + (g << 5) + lane];
            float amax = fabsf(xv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const bool fin = isfinite(amax);
            const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t q = fin ? max(-127, min(127, __float2int_rn(xv * inv))) : 0;
            int32_t qsum = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
            }
            if (lane == 0) {
                const float xsc = fin ? (amax * (1.0f / 127.0f)) : amax;
                s_sc2[g * 8 + tok] = 2.0f * xsc;
                s_bias[g * 8 + tok] = fin ? (-static_cast<float>(qsum) * xsc) : amax;
            }
            const uint32_t b0 = static_cast<uint32_t>(q & 0xFF);
            const uint32_t b1 = static_cast<uint32_t>(__shfl_down_sync(0xffffffffu, q, 1) & 0xFF);
            const uint32_t b2 = static_cast<uint32_t>(__shfl_down_sync(0xffffffffu, q, 2) & 0xFF);
            const uint32_t b3 = static_cast<uint32_t>(__shfl_down_sync(0xffffffffu, q, 3) & 0xFF);
            if ((lane & 3) == 0) {
                const int idx4 = lane >> 2; // 0..7
                const int half = idx4 >> 2; // 0..1
                const int t4_w = idx4 & 3;  // 0..3
                s_x[g * 64 + half * 32 + tok * 4 + t4_w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    }
    __syncthreads();

    const int col0 = 2 * t4;
    const int col1 = col0 + 1;
    const bool act0 = (col0 < B);
    const bool act1 = (col1 < B);
    float lmax0 = -INFINITY, lmin0 = INFINITY;
    float lmax1 = -INFINITY, lmin1 = INFINITY;
    int lnf0 = 0, lnf1 = 0;

    const uint32_t* codes_u32 = static_cast<const uint32_t*>(codes_v);
    const int row_step = gridDim.x * 128;
    const int sh0 = 4 * t4;
    const int sh1 = 16 + 4 * t4;

    for (int row0 = (blockIdx.x * 8 + warp) * 16; row0 < vocab; row0 += row_step) {
        const int r0 = row0 + group;
        const int r1 = r0 + 8;
        const int r0_c = min(r0, vocab - 1);
        const int r1_c = min(r1, vocab - 1);
        const uint32_t* c0_ptr = codes_u32 + size_t(r0_c) * n_groups;
        const uint32_t* c1_ptr = codes_u32 + size_t(r1_c) * n_groups;
        const __half* s0_ptr = scales + size_t(r0_c) * n_groups;
        const __half* s1_ptr = scales + size_t(r1_c) * n_groups;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        #pragma unroll 4
        for (int g4 = 0; g4 < n_groups; g4 += 4) {
            // Uniform across t4=0..3: L1 broadcasts 16B codes + 8B scales with ZERO shuffles!
            const uint4 vc0 = __ldg(reinterpret_cast<const uint4*>(c0_ptr + g4));
            const uint4 vc1 = __ldg(reinterpret_cast<const uint4*>(c1_ptr + g4));
            const uint2 vs0 = __ldg(reinterpret_cast<const uint2*>(s0_ptr + g4));
            const uint2 vs1 = __ldg(reinterpret_cast<const uint2*>(s1_ptr + g4));
            const uint32_t mc0[4] = {vc0.x, vc0.y, vc0.z, vc0.w};
            const uint32_t mc1[4] = {vc1.x, vc1.y, vc1.z, vc1.w};
            __half2 h0a, h0b, h1a, h1b;
            memcpy(&h0a, &vs0.x, 4); memcpy(&h0b, &vs0.y, 4);
            memcpy(&h1a, &vs1.x, 4); memcpy(&h1b, &vs1.y, 4);
            const float2 f0a = __half22float2(h0a), f0b = __half22float2(h0b);
            const float2 f1a = __half22float2(h1a), f1b = __half22float2(h1b);
            const float sc0[4] = {f0a.x, f0a.y, f0b.x, f0b.y};
            const float sc1[4] = {f1a.x, f1a.y, f1b.x, f1b.y};

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = g4 + j;
                const uint32_t m0 = mc0[j];
                const uint32_t m1 = mc1[j];
                const uint32_t a0 = unpack_4bit_to_i8x4((m0 >> sh0) & 0xFu);
                const uint32_t a1 = unpack_4bit_to_i8x4((m1 >> sh0) & 0xFu);
                const uint32_t a2 = unpack_4bit_to_i8x4((m0 >> sh1) & 0xFu);
                const uint32_t a3 = unpack_4bit_to_i8x4((m1 >> sh1) & 0xFu);
                const uint32_t b0 = s_x[g * 64 + lane];
                const uint32_t b1 = s_x[g * 64 + 32 + lane];
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                const int32_t z = 0;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
                if (act0) {
                    const float xsc2 = s_sc2[g * 8 + col0];
                    const float xbi  = s_bias[g * 8 + col0];
                    acc0 = fmaf(fmaf(static_cast<float>(d0), xsc2, xbi), sc0[j], acc0);
                    acc2 = fmaf(fmaf(static_cast<float>(d2), xsc2, xbi), sc1[j], acc2);
                }
                if (act1) {
                    const float xsc2 = s_sc2[g * 8 + col1];
                    const float xbi  = s_bias[g * 8 + col1];
                    acc1 = fmaf(fmaf(static_cast<float>(d1), xsc2, xbi), sc0[j], acc1);
                    acc3 = fmaf(fmaf(static_cast<float>(d3), xsc2, xbi), sc1[j], acc3);
                }
            }
        }

        if (r0 < vocab) {
            if (act0) {
                scores[size_t(col0) * vocab + r0] = acc0;
                if (isfinite(acc0)) { lmax0 = fmaxf(lmax0, acc0); lmin0 = fminf(lmin0, acc0); }
                else { lnf0 = 1; }
            }
            if (act1) {
                scores[size_t(col1) * vocab + r0] = acc1;
                if (isfinite(acc1)) { lmax1 = fmaxf(lmax1, acc1); lmin1 = fminf(lmin1, acc1); }
                else { lnf1 = 1; }
            }
        }
        if (r1 < vocab) {
            if (act0) {
                scores[size_t(col0) * vocab + r1] = acc2;
                if (isfinite(acc2)) { lmax0 = fmaxf(lmax0, acc2); lmin0 = fminf(lmin0, acc2); }
                else { lnf0 = 1; }
            }
            if (act1) {
                scores[size_t(col1) * vocab + r1] = acc3;
                if (isfinite(acc3)) { lmax1 = fmaxf(lmax1, acc3); lmin1 = fminf(lmin1, acc3); }
                else { lnf1 = 1; }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, off));
        lmin0 = fminf(lmin0, __shfl_xor_sync(0xffffffffu, lmin0, off));
        lnf0  |= __shfl_xor_sync(0xffffffffu, lnf0, off);
        lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, off));
        lmin1 = fminf(lmin1, __shfl_xor_sync(0xffffffffu, lmin1, off));
        lnf1  |= __shfl_xor_sync(0xffffffffu, lnf1, off);
    }

    __shared__ float sm_max[8][8], sm_min[8][8];
    __shared__ int sm_nf[8][8];
    if (group == 0) {
        sm_max[col0][warp] = lmax0; sm_min[col0][warp] = lmin0; sm_nf[col0][warp] = lnf0;
        sm_max[col1][warp] = lmax1; sm_min[col1][warp] = lmin1; sm_nf[col1][warp] = lnf1;
    }
    __syncthreads();
    if (tid < B) {
        float bmax = -INFINITY, bmin = INFINITY;
        int bnf = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bmax = fmaxf(bmax, sm_max[tid][w]);
            bmin = fminf(bmin, sm_min[tid][w]);
            bnf |= sm_nf[tid][w];
        }
        uint32_t* row_aux = aux + tid * kAuxInts;
        if (isfinite(bmax)) atomicMax(&row_aux[kAuxMaxOrd], f32_to_ord(bmax));
        if (isfinite(bmin)) atomicMin(&row_aux[kAuxMinOrd], f32_to_ord(bmin));
        if (bnf) atomicOr(&row_aux[kAuxNonFinite], 1u);
    }
#else
    (void)codes_v; (void)scales; (void)x; (void)scores; (void)aux; (void)K; (void)vocab;
#endif
}

// Batched multi-query (1 <= B <= 8) 1-bit / 2-bit dp4a proxy GEMV.
// Compile-time B keeps acc[B] in registers (zero local-memory spills) and reads codes+scales ONCE for all B rows.
template <int BITS, int B>
__global__ void proxy_gemv_dp4a_batch_kernel(const void* __restrict__ codes_v,
                                             const __half* __restrict__ scales,
                                             const float* __restrict__ x,
                                             float* __restrict__ scores,
                                             uint32_t* __restrict__ aux,
                                             int K, int vocab) {
#if defined(STRATA_USE_HIP) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    extern __shared__ uint32_t smem_u32[];
    const int n_groups = K >> 5;
    const int groups = B * n_groups;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t* sx_q8 = reinterpret_cast<int32_t*>(smem_u32);
    float* sx_sc = reinterpret_cast<float*>(sx_q8 + 8 * groups);
    int32_t* sx_qsum = reinterpret_cast<int32_t*>(sx_sc + groups);

    for (int g = warp; g < groups; g += 8) {
        const float xv = x[(g << 5) + lane];
        float amax = fabsf(xv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const bool fin = isfinite(amax);
        const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = fin ? max(-127, min(127, __float2int_rn(xv * inv))) : 0;
        int32_t qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) {
            sx_sc[g] = fin ? (amax * (1.0f / 127.0f)) : amax;
            sx_qsum[g] = qsum;
        }
        const int32_t q0 = q & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, q, 8) & 0xFF;
        const int32_t q2 = __shfl_down_sync(0xffffffffu, q, 16) & 0xFF;
        const int32_t q3 = __shfl_down_sync(0xffffffffu, q, 24) & 0xFF;
        if (lane < 8) {
            sx_q8[lane * groups + g] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    __syncthreads();

    float local_max[B], local_min[B];
    int local_nf[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        local_max[t] = -INFINITY;
        local_min[t] = INFINITY;
        local_nf[t] = 0;
    }

    const int row_step = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < vocab; row += row_step) {
        float acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0.0f;
        const size_t base = size_t(row) * n_groups;
        for (int g = lane; g < n_groups; g += 32) {
            const float scale = __half2float(scales[base + g]);
            if constexpr (BITS == 1) {
                const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int gt = t * n_groups + g;
                    int32_t s0 = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        s0 = __dp4a(static_cast<int32_t>((m0 >> b) & 0x01010101u), sx_q8[b * groups + gt], s0);
                    }
                    acc[t] = fmaf(static_cast<float>(2 * s0 - sx_qsum[gt]), scale * sx_sc[gt], acc[t]);
                }
            } else {
                const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                const uint32_t m0 = m.x, m1 = m.y;
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const int gt = t * n_groups + g;
                    int32_t s0 = 0, s1 = 0;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const int32_t xq = sx_q8[b * groups + gt];
                        s0 = __dp4a(static_cast<int32_t>((m0 >> b) & 0x01010101u), xq, s0);
                        s1 = __dp4a(static_cast<int32_t>((m1 >> b) & 0x01010101u), xq, s1);
                    }
                    acc[t] = fmaf(static_cast<float>(4 * s1 + 2 * s0 - 3 * sx_qsum[gt]), scale * sx_sc[gt], acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float score = wp_sum(acc[t]);
            if (lane == 0) {
                scores[size_t(t) * vocab + row] = score;
                if (isfinite(score)) {
                    local_max[t] = fmaxf(local_max[t], score);
                    local_min[t] = fminf(local_min[t], score);
                } else {
                    local_nf[t] = 1;
                }
            }
        }
    }

    __shared__ float sm_max[B][8], sm_min[B][8];
    __shared__ int sm_nf[B][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            sm_max[t][warp] = local_max[t];
            sm_min[t][warp] = local_min[t];
            sm_nf[t][warp] = local_nf[t];
        }
    }
    __syncthreads();
    if (tid < B) {
        float bmax = -INFINITY, bmin = INFINITY;
        int bnf = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bmax = fmaxf(bmax, sm_max[tid][w]);
            bmin = fminf(bmin, sm_min[tid][w]);
            bnf |= sm_nf[tid][w];
        }
        uint32_t* row_aux = aux + tid * kAuxInts;
        if (isfinite(bmax)) atomicMax(&row_aux[kAuxMaxOrd], f32_to_ord(bmax));
        if (isfinite(bmin)) atomicMin(&row_aux[kAuxMinOrd], f32_to_ord(bmin));
        if (bnf) atomicOr(&row_aux[kAuxNonFinite], 1u);
    }
#else
    (void)codes_v; (void)scales; (void)x; (void)scores; (void)aux; (void)K; (void)vocab;
#endif
}

__global__ void proxy_hist_batch_kernel(const float* __restrict__ scores,
                                        const uint32_t* __restrict__ aux,
                                        uint32_t* __restrict__ hist,
                                        int vocab) {
    const int q = blockIdx.y;
    scores += size_t(q) * vocab;
    aux += q * kAuxInts;
    hist += q * kHistBins;
    __shared__ uint32_t sh[kHistBins];
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const float hi = ord_to_f32(aux[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = scores[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist[i], sh[i]);
    }
}

__global__ void proxy_find_cut_batch_kernel(const uint32_t* __restrict__ hist,
                                            uint32_t* __restrict__ aux,
                                            int k_cand) {
    static_assert(kHistBins % 256 == 0, "kHistBins must be a multiple of 256");
    constexpr int kPerThread = kHistBins / 256;
    const int q = blockIdx.x;
    hist += q * kHistBins;
    aux += q * kAuxInts;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t csum = 0u;
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        csum += hist[(kHistBins - 1) - (tid * kPerThread + i)];
    }
    uint32_t wsum = csum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wsum, off);
        if (lane >= off) wsum += up;
    }
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[8];
    if (lane == 31) sm_w[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            sm_woff[w] = run;
            run += sm_w[w];
        }
    }
    __syncthreads();
    const uint32_t end_above = sm_woff[warp] + wsum;
    const uint32_t start_above = end_above - csum;
    const uint32_t target = static_cast<uint32_t>(k_cand);
    if (target == 0u) {
        if (tid == 0) {
            aux[kAuxCutBin] = kHistBins - 1;
            aux[kAuxEqBudget] = 0u;
        }
        return;
    }
    if (start_above < target && end_above >= target) {
        uint32_t above = start_above;
        for (int i = 0; i < kPerThread; ++i) {
            const int b = (kHistBins - 1) - (tid * kPerThread + i);
            const uint32_t c = hist[b];
            if (above + c >= target) {
                aux[kAuxCutBin] = static_cast<uint32_t>(b);
                aux[kAuxEqBudget] = target - above;
                return;
            }
            above += c;
        }
    } else if (tid == 255 && end_above < target) {
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = target;
    }
}

__global__ void proxy_collect_batch_kernel(const float* __restrict__ scores,
                                           uint32_t* __restrict__ aux,
                                           int* __restrict__ cand_ids,
                                           int vocab, int k_cand) {
    const int q = blockIdx.y;
    scores += size_t(q) * vocab;
    aux += q * kAuxInts;
    cand_ids += size_t(q) * k_cand;
    const float hi = ord_to_f32(aux[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;
    const int cut_bin = static_cast<int>(aux[kAuxCutBin]);
    const uint32_t eq_budget = aux[kAuxEqBudget];

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = scores[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        bool take = (bin > cut_bin);
        if (!take && bin == cut_bin) {
            take = (atomicAdd(&aux[kAuxEqTaken], 1u) < eq_budget);
        }
        if (take) {
            const uint32_t pos = atomicAdd(&aux[kAuxOutCount], 1u);
            if (pos < static_cast<uint32_t>(k_cand)) {
                cand_ids[pos] = row;
            }
        }
    }
}

// Single-block-per-row top-20 sort directly over <= 1024 exact-rescored candidates.
__global__ void proxy_top20_batch_kernel(const int* __restrict__ cand_ids,
                                         const float* __restrict__ cand_scores,
                                         const uint32_t* __restrict__ aux,
                                         int k_cap, RankedLogit* __restrict__ out, int out_stride) {
    using Sort = cub::BlockRadixSort<uint64_t, 128, 8>;
    __shared__ typename Sort::TempStorage storage;
    const int q = blockIdx.x;
    const int* cids = cand_ids + size_t(q) * k_cap;
    const float* csc = cand_scores + size_t(q) * k_cap;
    const uint32_t* qaux = aux + q * kAuxInts;
    const int n_cand = min(static_cast<int>(qaux[kAuxOutCount]), min(k_cap, top_tile));
    uint64_t items[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = threadIdx.x + 128 * i;
        items[i] = (idx < n_cand) ? rank_logit(csc[idx], static_cast<unsigned>(cids[idx])) : 0ull;
    }
    Sort(storage).SortDescendingBlockedToStriped(items);
    if (threadIdx.x < shortlist) {
        RankedLogit* dst = out + size_t(q) * out_stride;
        const uint64_t key = items[0];
        if (qaux[kAuxNonFinite] || !key || key == UINT64_MAX) {
            dst[threadIdx.x] = {-1, 0.0f};
        } else {
            const int id = static_cast<int>(~static_cast<unsigned>(key));
            const uint32_t ord = static_cast<uint32_t>(key >> 32);
            dst[threadIdx.x] = {id, ord_to_f32(ord)};
        }
    }
}

} // namespace head_proxy_detail

struct HeadProxy {
    int bits = 0;      // 1 or 2
    int width = 0;     // K (multiple of 32, <= 4096 for smem fast path)
    int vocab = 0;
    int full_vocab = 0;
    int k_cand = 0;
    bool fused_cut = false, adaptive_cut = false;
    int sm_count = 0;
    bool use_dp4a = false;
    bool use_int8_mma = false;
    void* d_codes = nullptr;
    __half* d_scales = nullptr;
    float* d_proxy_scores = nullptr;
    uint32_t* d_aux = nullptr;
    uint32_t* d_hist = nullptr;
    int* d_row_ids = nullptr;  // [vocab] original IDs + number of live rows, or null for identity
    int* d_cand_ids = nullptr;
    float* d_cand_scores = nullptr;
    size_t bytes = 0;

    HeadProxy() = default;
    HeadProxy(const HeadProxy&) = delete;
    HeadProxy& operator=(const HeadProxy&) = delete;
    ~HeadProxy() { release(); }

    bool ready() const { return d_codes != nullptr && bits > 0; }

    // Which screen shortlist_candidates() launches: the packed dp4a GEMV or the portable shared-memory one.
    // Printed with the proxy's startup line so a run records which kernel it measured.
    const char* screen() const {
        return (use_dp4a && head_proxy_detail::proxy_opt_enabled()) ? "dp4a" : "smem";
    }

    static size_t estimate_bytes(int bits_, int width_, int vocab_, int k_cand_) {
        const size_t n_groups = static_cast<size_t>(width_ >> 5);
        const size_t code_bytes = size_t(vocab_) * n_groups * (bits_ == 1 ? sizeof(uint32_t) : sizeof(uint2));
        const size_t scale_bytes = size_t(vocab_) * n_groups * sizeof(__half);
        const size_t work_bytes = size_t(vocab_) * sizeof(float) +
                                  size_t(k_cand_) * (sizeof(int) + sizeof(float)) +
                                  size_t(head_proxy_detail::kHistBins + head_proxy_detail::kAuxInts) * sizeof(uint32_t);
        return code_bytes + scale_bytes + work_bytes;
    }

    void release() {
        auto fr = [](auto*& p) {
            if (p) { cudaFree(p); p = nullptr; }
        };
        fr(d_codes);
        fr(d_scales);
        fr(d_proxy_scores);
        fr(d_aux);
        fr(d_hist);
        fr(d_row_ids);
        fr(d_cand_ids);
        fr(d_cand_scores);
        bits = width = vocab = full_vocab = k_cand = 0;
        use_dp4a = false;
        use_int8_mma = false;
        bytes = 0;
    }

    // Build proxy in slices using caller-supplied dequant callback:
    //   dequant_slice(int row0, int rn, float* d_tmp_f32, cudaStream_t s)
    template <typename DequantFn>
    void init(int bits_, int width_, int vocab_, int k_cand_, cudaStream_t stream, DequantFn&& dequant_slice,
              const int* ids = nullptr, int initial_rows = 0) {
        release();
        if ((bits_ != 1 && bits_ != 2) || width_ <= 0 || (width_ % 32) != 0 || width_ > 4096 || vocab_ <= 0) {
            return;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (sm_count <= 0) sm_count = 32;

        bits = bits_;
        width = width_;
        vocab = vocab_;
        k_cand = std::clamp(k_cand_, 64, vocab_);

#ifdef STRATA_USE_HIP
        {
            // __dp4a is one v_dot4_i32_i8 (RDNA 2) or v_dot4_i32_iu8 (RDNA 3/4) instruction on these archs.
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                const char* arch = prop.gcnArchName;
                use_dp4a = (std::strncmp(arch, "gfx103", 6) == 0 || std::strncmp(arch, "gfx11", 5) == 0 ||
                            std::strncmp(arch, "gfx12", 5) == 0) && (width % 32 == 0) && (width <= 4096);
            }
        }
#else
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        use_dp4a = (cc_maj > 7 || (cc_maj == 7 && cc_min >= 5)) && (width % 32 == 0) && (width <= 4096);
        use_int8_mma = (cc_maj >= 8) && (width % 512 == 0) && (width <= 4096);
        if (head_proxy_detail::proxy_carveout_enabled(cc_maj, cc_min)) {
            // 33 KB SMEM/CTA fits 3 CTAs/SM on SM89 with 100 KB carveout vs 1 CTA/SM at default 64 KB (bit-exact).
            if (bits == 1) {
                (void)cudaFuncSetAttribute(head_proxy_detail::proxy_gemv_smem_kernel<1>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            } else {
                (void)cudaFuncSetAttribute(head_proxy_detail::proxy_gemv_smem_kernel<2>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            }
            (void)cudaGetLastError();
        }
#endif
        const size_t n_groups = static_cast<size_t>(width >> 5);
        const size_t code_bytes = size_t(vocab) * n_groups * (bits == 1 ? sizeof(uint32_t) : sizeof(uint2));
        const size_t scale_bytes = size_t(vocab) * n_groups * sizeof(__half);
        auto alloc = [](auto** p, size_t n, const char* what) {
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(p), n);
            if (err != cudaSuccess) throw std::runtime_error(std::string("Qwen4 head proxy ") + what + ": " + cudaGetErrorString(err));
        };
        try {
            alloc(&d_codes, code_bytes, "codes");
            alloc(&d_scales, scale_bytes, "scales");
            alloc(&d_proxy_scores, size_t(vocab) * sizeof(float), "scores");
            alloc(&d_aux, head_proxy_detail::kAuxInts * sizeof(uint32_t), "aux");
            alloc(&d_hist, head_proxy_detail::kHistBins * sizeof(uint32_t), "hist");
            alloc(&d_cand_ids, size_t(k_cand) * sizeof(int), "cand_ids");
            alloc(&d_cand_scores, size_t(k_cand) * sizeof(float), "cand_scores");
            bytes = estimate_bytes(bits, width, vocab, k_cand);

            const int rows = ids ? initial_rows : vocab;
            if (ids) {
                if (rows <= k_cand || rows > vocab) throw std::invalid_argument("invalid Qwen4 proxy row count");
                const size_t map_bytes = size_t(vocab + 1) * sizeof(int);
                alloc(&d_row_ids, map_bytes, "row IDs");
                bytes += map_bytes;
                if (cudaMemcpyAsync(d_row_ids, ids, size_t(rows) * sizeof(int), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_row_ids + vocab, &rows, sizeof(int), cudaMemcpyHostToDevice, stream) != cudaSuccess)
                    throw std::runtime_error("cannot upload Qwen4 proxy row IDs");
            }
            constexpr int kSlice = 4096;
            const int slice_rows = std::min(kSlice, rows);
            float* d_tmp = nullptr;
            alloc(&d_tmp, size_t(slice_rows) * width * sizeof(float), "tmp");
            try {
                for (int r0 = 0; r0 < rows; r0 += slice_rows) {
                    const int rn = std::min(slice_rows, rows - r0);
                    dequant_slice(r0, rn, d_tmp, stream);
                    if (bits == 1) {
                        head_proxy_detail::build_proxy_kernel<1><<<dim3(static_cast<unsigned>(n_groups), rn), 32, 0, stream>>>(
                            d_tmp, d_codes, d_scales, width, r0, rn);
                    } else {
                        head_proxy_detail::build_proxy_kernel<2><<<dim3(static_cast<unsigned>(n_groups), rn), 32, 0, stream>>>(
                            d_tmp, d_codes, d_scales, width, r0, rn);
                    }
                }
                cudaError_t err = cudaStreamSynchronize(stream);
                if (err != cudaSuccess) throw std::runtime_error(std::string("Qwen4 head proxy sync: ") + cudaGetErrorString(err));
            } catch (...) {
                cudaFree(d_tmp);
                throw;
            }
            cudaFree(d_tmp);
        } catch (...) {
            release();
            throw;
        }
    }

    // Populate d_cand_ids[0..n_cand) with the top k_cand candidate row indices.
    void shortlist_candidates(const float* d_x, cudaStream_t stream, int limit = 0) const {
        const int rows = !d_row_ids && limit > k_cand && limit < vocab ? limit : vocab;
        if (rows <= k_cand) {
            head_proxy_detail::proxy_fill_all_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(
                d_cand_ids, d_aux, rows);
            return;
        }
        head_proxy_detail::proxy_reset_aux_kernel<<<1, 256, 0, stream>>>(d_aux, d_hist);
        const int n_groups = width >> 5;
        if (use_dp4a && head_proxy_detail::proxy_opt_enabled()) {
            const size_t smem_bytes = size_t(n_groups) * (8 * sizeof(int32_t) + sizeof(float) + sizeof(int32_t));
            const int grid = std::min((rows + 7) / 8, sm_count * 12);
            if (bits == 1) {
                head_proxy_detail::proxy_gemv_dp4a_kernel<1><<<grid, 256, smem_bytes, stream>>>(
                    d_codes, d_scales, d_row_ids, d_x, d_proxy_scores, d_aux, width, rows);
            } else {
                head_proxy_detail::proxy_gemv_dp4a_kernel<2><<<grid, 256, smem_bytes, stream>>>(
                    d_codes, d_scales, d_row_ids, d_x, d_proxy_scores, d_aux, width, rows);
            }
        } else {
            const size_t smem_bytes = (width <= 2048)
                ? (size_t(n_groups) * 129 * sizeof(float))
                : ((size_t(n_groups) * 33 + size_t(n_groups)) * sizeof(float));
            const int grid = std::min((rows + 3) / 4, sm_count * 12);
            if (bits == 1) {
                head_proxy_detail::proxy_gemv_smem_kernel<1><<<grid, 128, smem_bytes, stream>>>(
                    d_codes, d_scales, d_row_ids, d_x, d_proxy_scores, d_aux, width, rows);
            } else {
                head_proxy_detail::proxy_gemv_smem_kernel<2><<<grid, 128, smem_bytes, stream>>>(
                    d_codes, d_scales, d_row_ids, d_x, d_proxy_scores, d_aux, width, rows);
            }
        }
        collect_candidates(rows, d_proxy_scores, d_aux, d_hist, stream);
    }

    // Only the scheduled scores and histogram are private. The candidate
    // buffers are reused after each exact rescore on the same stream.
    void collect_candidates(int rows, const float* scores, uint32_t* aux, uint32_t* hist, cudaStream_t stream) const {
        const int hgrid = std::min((rows + 255) / 256, sm_count * 4);
        head_proxy_detail::proxy_hist_kernel<<<hgrid, 256, 0, stream>>>(scores, aux, hist, rows, d_row_ids);
        if (fused_cut) {
            head_proxy_detail::proxy_collect_kernel<true><<<1, 256, 0, stream>>>(
                scores, aux, d_cand_ids, rows, k_cand, d_row_ids, hist, adaptive_cut);
            return;
        }
        if (head_proxy_detail::proxy_opt_enabled()) {
            head_proxy_detail::proxy_find_cut_parallel_kernel<<<1, 256, 0, stream>>>(hist, aux, k_cand);
        } else {
            head_proxy_detail::proxy_find_cut_kernel<<<1, 1, 0, stream>>>(hist, aux, k_cand);
        }
        head_proxy_detail::proxy_collect_kernel<false><<<hgrid, 256, 0, stream>>>(scores, aux, d_cand_ids, rows, k_cand, d_row_ids, nullptr, false);
    }

    void argmax_candidates(int* d_out_id, cudaStream_t stream, float* d_out_prob = nullptr, int* count = nullptr) const {
        argmax_candidates(d_out_id, stream, d_out_prob, d_aux, d_hist, count);
    }

    void argmax_candidates(int* d_out_id, cudaStream_t stream, float* d_out_prob,
                           const uint32_t* aux, const uint32_t* hist, int* count = nullptr) const {
        const uint32_t* tail_hist = head_proxy_detail::proxy_tail_prob_enabled() ? hist : nullptr;
        const int eff_full = (full_vocab > vocab) ? full_vocab : vocab;
        head_proxy_detail::proxy_argmax_candidates_kernel<<<1, 256, 0, stream>>>(
            d_cand_ids, d_cand_scores, aux, tail_hist, d_row_ids, k_cand, vocab, eff_full, d_out_id, d_out_prob, count);
    }

    void top20_candidates(uint64_t* keys, uint64_t* next, RankedLogit* out, cudaStream_t stream) const {
        int tiles = (k_cand + top_tile - 1) / top_tile;
        head_proxy_detail::reduce_top20_candidates_stage1<<<tiles, 128, 0, stream>>>(
            d_cand_ids, d_cand_scores, d_aux, k_cand, keys);
        while (tiles > 1) {
            const int count = tiles * shortlist;
            tiles = (count + top_tile - 1) / top_tile;
            reduce_top20<false><<<dim3(tiles, 1), 128, 0, stream>>>(nullptr, keys, count, next);
            auto* tmp = keys;
            keys = next;
            next = tmp;
        }
        head_proxy_detail::unpack_top20_candidates_kernel<<<1, shortlist, 0, stream>>>(
            keys, d_cand_ids, d_cand_scores, d_aux, k_cand, out);
    }

    // Batched multi-query shortlist for DFlash2 draft head (1 <= B <= 8, k_cand <= 1024, no row mapping).
    void shortlist_batch_candidates(const float* d_x, int B,
                                    float* d_scores_batch, uint32_t* d_aux_batch,
                                    uint32_t* d_hist_batch, int* d_cand_ids_batch,
                                    cudaStream_t stream, int mma_override = -1) const {
        if (B <= 0 || B > 8 || !ready() || d_row_ids != nullptr || !use_dp4a) return;
        head_proxy_detail::proxy_reset_aux_kernel<<<B, 256, 0, stream>>>(d_aux_batch, d_hist_batch);
        const int n_groups = width >> 5;
        const bool want_mma = (bits == 1) && (B >= 3) && use_int8_mma &&
                              ((mma_override >= 0) ? (mma_override != 0) : head_proxy_detail::proxy_1bit_mma_enabled());
        if (want_mma) {
            const size_t smem_bytes = size_t(n_groups) * (64 * sizeof(uint32_t) + 8 * sizeof(float) + 8 * sizeof(float));
            const int grid = std::min((vocab + 127) / 128, sm_count * 4);
            auto launch_mma = [&](auto b_tag) {
                constexpr int kB = decltype(b_tag)::value;
                head_proxy_detail::proxy_gemm_1bit_mma_kernel<kB><<<grid, 256, smem_bytes, stream>>>(
                    d_codes, d_scales, d_x, d_scores_batch, d_aux_batch, width, vocab);
            };
            switch (B) {
                case 2: launch_mma(std::integral_constant<int, 2>{}); break;
                case 3: launch_mma(std::integral_constant<int, 3>{}); break;
                case 4: launch_mma(std::integral_constant<int, 4>{}); break;
                case 5: launch_mma(std::integral_constant<int, 5>{}); break;
                case 6: launch_mma(std::integral_constant<int, 6>{}); break;
                case 7: launch_mma(std::integral_constant<int, 7>{}); break;
                default: launch_mma(std::integral_constant<int, 8>{}); break;
            }
        } else {
            const size_t smem_bytes = size_t(B) * size_t(n_groups) * (8 * sizeof(int32_t) + sizeof(float) + sizeof(int32_t));
            const int grid = std::min((vocab + 7) / 8, sm_count * 12);
            auto launch_b = [&](auto b_tag) {
                constexpr int kB = decltype(b_tag)::value;
                if (bits == 1) {
                    head_proxy_detail::proxy_gemv_dp4a_batch_kernel<1, kB><<<grid, 256, smem_bytes, stream>>>(
                        d_codes, d_scales, d_x, d_scores_batch, d_aux_batch, width, vocab);
                } else {
                    head_proxy_detail::proxy_gemv_dp4a_batch_kernel<2, kB><<<grid, 256, smem_bytes, stream>>>(
                        d_codes, d_scales, d_x, d_scores_batch, d_aux_batch, width, vocab);
                }
            };
            switch (B) {
                case 1: launch_b(std::integral_constant<int, 1>{}); break;
                case 2: launch_b(std::integral_constant<int, 2>{}); break;
                case 3: launch_b(std::integral_constant<int, 3>{}); break;
                case 4: launch_b(std::integral_constant<int, 4>{}); break;
                case 5: launch_b(std::integral_constant<int, 5>{}); break;
                case 6: launch_b(std::integral_constant<int, 6>{}); break;
                case 7: launch_b(std::integral_constant<int, 7>{}); break;
                default: launch_b(std::integral_constant<int, 8>{}); break;
            }
        }
        const int hgrid = std::min((vocab + 255) / 256, sm_count * 4);
        head_proxy_detail::proxy_hist_batch_kernel<<<dim3(hgrid, B), 256, 0, stream>>>(
            d_scores_batch, d_aux_batch, d_hist_batch, vocab);
        head_proxy_detail::proxy_find_cut_batch_kernel<<<B, 256, 0, stream>>>(
            d_hist_batch, d_aux_batch, k_cand);
        head_proxy_detail::proxy_collect_batch_kernel<<<dim3(hgrid, B), 256, 0, stream>>>(
            d_scores_batch, d_aux_batch, d_cand_ids_batch, vocab, k_cand);
    }

    void top20_batch_candidates(const int* d_cand_ids_batch, const float* d_cand_scores_batch,
                                const uint32_t* d_aux_batch, int B,
                                RankedLogit* out, int out_stride, cudaStream_t stream) const {
        if (B <= 0) return;
        head_proxy_detail::proxy_top20_batch_kernel<<<B, 128, 0, stream>>>(
            d_cand_ids_batch, d_cand_scores_batch, d_aux_batch, k_cand, out, out_stride);
    }
};

} // namespace qwen4
