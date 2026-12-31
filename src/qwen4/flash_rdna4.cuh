#pragma once

#include "splitkv.cuh"
#ifdef STRATA_USE_HIP
#include "mma_emulation.cuh"
#endif

namespace qwen4 {

#ifdef STRATA_USE_HIP
#if defined(__gfx1201__) || (defined(__gfx1100__) || defined(__gfx1101__))
__device__ __forceinline__ uint32_t flash_pair(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// XOR the lane index with a single bit. Lane zero sees the same
// 16, 8, 4, 2, 1 reduction tree as warp_reduce_sum.
template <bool Max, int Offset = 16>
__device__ __forceinline__ float flash_reduce(float value) {
    // Keep all five lane bits, OR none, then XOR the requested offset.
    constexpr int mask = 31 | (Offset << 10);
    const int bits = __builtin_amdgcn_ds_swizzle(__float_as_int(value), mask);
    const float other = __int_as_float(bits);
    const float result = Max ? fmaxf(value, other) : value + other;
    if constexpr (Offset > 1) return flash_reduce<Max, Offset / 2>(result);
    return result;
}

// The gfx1201 FP16 scan assigns two adjacent value columns to each of
// 128 lanes. Read each pair once for all eight heads, without staging V.
template<bool Mixed>
__device__ __forceinline__ void flash_value_pairs(const __half* values, size_t stride, const int* sel,
                                                  int count, int j0, const __half probs[8][40],
                                                  const float* alpha, float (&acc)[8][2],
                                                  RecentKV recent, int query, int kv_head) {
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        acc[h][0] *= alpha[h];
        acc[h][1] *= alpha[h];
    }
    // Keep the rescale separate from the first K16 addition, as in the
    // generic scan. Unrolling both halves can contract them into an FMA.
    #pragma unroll 1
    for (int sub = 0; sub < 32; sub += 16) {
        uint32_t v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int j = j0 + sub + i;
            const int pos = j < count ? (sel ? sel[j] : j) : -1;
            if constexpr (Mixed)
                v[i] = pos >= 0 ? recent.load<true, uint32_t>(pos, kv_head * 256 + 2 * threadIdx.x, query) : 0;
            else
                v[i] = pos >= 0 ? flash_pair(values + size_t(pos) * stride + 2 * threadIdx.x) : 0;
        }
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float lo = 0.0f, hi = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = (j & 1) * 8 + (j >> 1) * 2;
                const uint32_t p = flash_pair(&probs[h][sub + k]);
                // Pair consecutive keys within each column in mma16816 order.
                lo = mma_emu::dot2_f16((v[k] & 0xffffu) | (v[k + 1] << 16), p, lo);
                hi = mma_emu::dot2_f16((v[k] >> 16) | (v[k + 1] & 0xffff0000u), p, hi);
            }
            acc[h][0] += lo;
            acc[h][1] += hi;
        }
    }
}
#endif

// One 128-thread block per query and KV head. A quad scores one key
// against eight query heads, then each wave normalizes two heads.
template <bool Dense, bool Mixed>
#if defined(__gfx1201__) || (defined(__gfx1100__) || defined(__gfx1101__))
// Limit register pressure from the unrolled key scan to avoid spills.
__attribute__((amdgpu_waves_per_eu(16)))
#endif
__global__ void attn_flash_rdna4_kernel(const __half* __restrict__ qg_half, const float* __restrict__ qg_f32,
                                       const __half* __restrict__ keys, const __half* __restrict__ values,
                                       const int* __restrict__ selected, const int* __restrict__ visible,
                                       const int* __restrict__ use_selected, float* __restrict__ out,
                                       int heads, int kv_heads, int selected_stride, RecentKV recent) {
#if defined(__gfx1201__) || (defined(__gfx1100__) || defined(__gfx1101__))
    constexpr int dim = 256;
    const int m = blockIdx.x, kv_head = blockIdx.y;
    const int per_kv = heads / kv_heads;
    const int query = Mixed ? *recent.position + m : 0;
    const int count = visible[m];
    const int* sel = !Dense && use_selected[m] ? selected + size_t(m) * selected_stride : nullptr;
    const size_t stride = size_t(kv_heads) * dim;
    const size_t first = size_t(m) * heads + kv_head * per_kv;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = tid >> 2, part = tid & 3;

    // Padding separates the LDS banks used by the four head pairs.
    __shared__ __align__(16) __half s_q[8][296];
    __shared__ float s_scores[8][40];
    __shared__ __half s_probs[8][40];
    __shared__ float s_m[8], s_l[8], s_alpha[8];

    // Keep Q in LDS across all 32-key steps. Zero missing heads for GQA.
    for (int h = warp; h < 8; h += 4) {
        uint4 q = make_uint4(0, 0, 0, 0);
        if (h < per_kv) memcpy(&q, qg_half + (first + h) * 2 * dim + lane * 8, sizeof(q));
        memcpy(&s_q[h][lane * 8], &q, sizeof(q));
    }
    if (tid < 8) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[8][2] = {};
    for (int j0 = 0; j0 < count; j0 += 32) {
        const int j = j0 + row;
        const int pos = j < count ? (sel ? sel[j] : j) : 0;

        // Match the two original FP32 orders. Dense sums all 16 K16
        // products in sequence. Selected sums two halves independently,
        // even on contiguous rows at the start of a selected chunk.
        float score[2][2] = {};
        // Unroll FP16 loads. Expanding eight Q8 groups together spills registers.
        constexpr int key_unroll = Mixed ? 1 : 8;
        #pragma unroll key_unroll
        for (int k = 0; k < dim; k += 32) {
            // The four lanes fetch one contiguous 64-byte segment. Each
            // lane pair supplies one K16 product in mma16816 pair order.
            uint32_t pairs[4];
            const int offset = kv_head * dim + k + 8 * part;
            if constexpr (Mixed) {
                const uint4 raw = recent.load<false, uint4>(pos, offset, query);
                memcpy(pairs, &raw, sizeof(pairs));
            } else {
                memcpy(pairs, keys + size_t(pos) * stride + offset, sizeof(pairs));
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = k + 16 * p;
                uint32_t v[8];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    v[2 * t] = p ? mma_emu::quad_lane<2>(pairs[t]) : mma_emu::quad_lane<0>(pairs[t]);
                    v[2 * t + 1] = p ? mma_emu::quad_lane<3>(pairs[t]) : mma_emu::quad_lane<1>(pairs[t]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int d = (t & 1) * 8 + (t >> 1) * 2;
                        sum = mma_emu::dot2_f16(v[t], flash_pair(&s_q[2 * part + i][col + d]), sum);
                    }
                    score[Dense ? 0 : k / 128][i] += sum;
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            s_scores[2 * part + i][row] = Dense ? score[0][i] : score[0][i] + score[1][i];
        __syncthreads();

        const bool valid = j0 + lane < count;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = warp * 2 + hh;
            if (h < per_kv) {
                const float val = valid ? s_scores[h][lane] * rsqrtf(float(dim)) : -INFINITY;
                const float rmax = flash_reduce<true>(val);
                const float m_old = s_m[h];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float prob = valid ? expf(val - m_new) : 0.0f;
                const float sum = flash_reduce<false>(prob);
                s_probs[h][lane] = __float2half_rn(prob);
                if (lane == 0) {
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + sum;
                    s_alpha[h] = alpha;
                }
            } else {
                s_probs[h][lane] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[h] = 1.0f;
            }
        }
        __syncthreads();
        flash_value_pairs<Mixed>(Mixed ? nullptr : values + kv_head * dim, stride, sel, count, j0,
                                 s_probs, s_alpha, acc, recent, query, kv_head);
        __syncthreads();
    }

    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h >= per_kv) break;
        const float inv = 1.0f / s_l[h];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = 2 * tid + i;
            const float gate = qg_f32[(first + h) * 2 * dim + dim + d];
            out[(first + h) * dim + d] = acc[h][i] * inv * (1.0f / (1.0f + expf(-gate)));
        }
    }
#endif
}
#endif

} // namespace qwen4
