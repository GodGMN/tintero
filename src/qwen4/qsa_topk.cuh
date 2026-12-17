#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4 {

namespace qsa_detail {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f to +0.0f
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
// The selected pool IDs are distinct. A bit per pool and an exclusive
// scan of word populations recover ascending order without a sorting network.
// A block has eight Wave32s. Each thread owns two consecutive words.
__device__ __forceinline__ void order_pools_gfx1201(int* ids, int count) {
    __shared__ uint32_t bits[512];
    __shared__ int totals[8];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    bits[tid] = bits[tid + 256] = 0;
    __syncthreads();
    for (int i = tid; i < count; i += 256) {
        const int p = ids[i];
        atomicOr(&bits[p >> 5], 1u << (p & 31));
    }
    __syncthreads();
    uint32_t lo = bits[2 * tid], hi = bits[2 * tid + 1];
    const int n = __popc(lo) + __popc(hi);
    int sum = n;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += up;
    }
    if (lane == 31) totals[wave] = sum;
    __syncthreads();
    int dst = sum - n;
    #pragma unroll
    for (int w = 0; w < 8; ++w)
        if (w < wave) dst += totals[w];
    for (; lo; lo &= lo - 1) ids[dst++] = 64 * tid + __ffs(lo) - 1;
    for (; hi; hi &= hi - 1) ids[dst++] = 64 * tid + 32 + __ffs(hi) - 1;
    __syncthreads();
}
#endif

// Parallel 256-thread reverse prefix scan over a 256-bin histogram (highest bin index first).
// Finds the unique winning bin and remaining count inside that bin; writes results to s_win_bin/s_win_rem.
__device__ __forceinline__ void block_rev_scan_256(const uint32_t* s_hist, int rem_in,
                                                   uint32_t* sm_w, uint32_t* sm_woff,
                                                   int& s_win_bin, int& s_win_rem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t c = s_hist[255 - tid];
    uint32_t wsum = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wsum, off);
        if (lane >= off) wsum += up;
    }
    if (lane == 31) sm_w[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sm_woff[w] = run;
            run += sm_w[w];
        }
        s_win_bin = 0;
        s_win_rem = rem_in;
    }
    __syncthreads();
    const uint32_t end_above = sm_woff[warp] + wsum;
    const uint32_t start_above = end_above - c;
    const uint32_t target = static_cast<uint32_t>(rem_in);
    if (start_above < target && end_above >= target) {
        s_win_bin = 255 - tid;
        s_win_rem = static_cast<int>(target - start_above);
    }
    __syncthreads();
}

// Parallel 256-thread forward prefix scan over a 256-bin histogram (lowest bin index first, for tie-breaking).
__device__ __forceinline__ void block_fwd_scan_256(const uint32_t* s_hist, int rem_in,
                                                   uint32_t* sm_w, uint32_t* sm_woff,
                                                   int& s_win_bin, int& s_win_rem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t c = s_hist[tid];
    uint32_t wsum = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wsum, off);
        if (lane >= off) wsum += up;
    }
    if (lane == 31) sm_w[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sm_woff[w] = run;
            run += sm_w[w];
        }
        s_win_bin = 255;
        s_win_rem = rem_in;
    }
    __syncthreads();
    const uint32_t end_below = sm_woff[warp] + wsum;
    const uint32_t start_below = end_below - c;
    const uint32_t target = static_cast<uint32_t>(rem_in);
    if (start_below < target && end_below >= target) {
        s_win_bin = tid;
        s_win_rem = static_cast<int>(target - start_below);
    }
    __syncthreads();
}

// 4-head ReLU dot-product reduction across a 32-lane warp in 8 shuffles (vs 20 for 4x warp_reduce_sum).
// Returns total = sum_{h=0..3} max(0, sum_{lane=0..31} d_h) in lane 0.
__device__ __forceinline__ float warp_reduce_4heads_relu(float d0, float d1, float d2, float d3, int lane) {
    const float s01 = (lane & 1) ? d0 : d1;
    const float v01 = ((lane & 1) ? d1 : d0) + __shfl_xor_sync(0xffffffff, s01, 1);
    const float s23 = (lane & 1) ? d2 : d3;
    const float v23 = ((lane & 1) ? d3 : d2) + __shfl_xor_sync(0xffffffff, s23, 1);
    const float s_sw = (lane & 2) ? v01 : v23;
    float v = ((lane & 2) ? v23 : v01) + __shfl_xor_sync(0xffffffff, s_sw, 2);
    // Now (lane & 3) == h holds the partial sum of head h across its 4-lane group.
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v = fmaxf(v, 0.0f);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

} // namespace qsa_detail

__global__ void qsa_score_pools_chunk_kernel(const float* __restrict__ iq, const __half* __restrict__ pooled_keys,
                                             float* __restrict__ scores, const int* __restrict__ d_pos,
                                             int pool_size, int top_pools, int index_heads, int dim,
                                             int score_stride) {
    const int m = blockIdx.y;
    const int pools = (*d_pos + m + 1) / pool_size;
    if (pools <= top_pools) return;
    const int lane = threadIdx.x;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;
    iq += size_t(m) * index_heads * dim;
    scores += size_t(m) * score_stride;
    if (dim == 128 && index_heads == 4) {
        const float4 q0 = reinterpret_cast<const float4*>(iq)[lane];
        const float4 q1 = reinterpret_cast<const float4*>(iq + 128)[lane];
        const float4 q2 = reinterpret_cast<const float4*>(iq + 256)[lane];
        const float4 q3 = reinterpret_cast<const float4*>(iq + 384)[lane];
        for (int p = warp_id; p < pools; p += total_warps) {
            const uint2 raw = reinterpret_cast<const uint2*>(pooled_keys + size_t(p) * 128)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            float d0 = fmaf(q0.w, f1.y, fmaf(q0.z, f1.x, fmaf(q0.y, f0.y, q0.x * f0.x)));
            float d1 = fmaf(q1.w, f1.y, fmaf(q1.z, f1.x, fmaf(q1.y, f0.y, q1.x * f0.x)));
            float d2 = fmaf(q2.w, f1.y, fmaf(q2.z, f1.x, fmaf(q2.y, f0.y, q2.x * f0.x)));
            float d3 = fmaf(q3.w, f1.y, fmaf(q3.z, f1.x, fmaf(q3.y, f0.y, q3.x * f0.x)));
            d0 = qsa_detail::warp_reduce_sum(d0);
            d1 = qsa_detail::warp_reduce_sum(d1);
            d2 = qsa_detail::warp_reduce_sum(d2);
            d3 = qsa_detail::warp_reduce_sum(d3);
            if (lane == 0) {
                scores[p] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }
    for (int p = warp_id; p < pools; p += total_warps) {
        const __half* pk = pooled_keys + size_t(p) * dim;
        float total = 0.0f;
        for (int h = 0; h < index_heads; ++h) {
            const float* qh = iq + size_t(h) * dim;
            float dot = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                dot = fmaf(qh[i], __half2float(pk[i]), dot);
            }
            dot = qsa_detail::warp_reduce_sum(dot);
            if (lane == 0 && dot > 0.0f) total += dot;
        }
        if (lane == 0) scores[p] = total;
    }
}

// Single-read M=2 QSA pool scorer + 12-bit (4096-bin) packed-16bit SMEM histograms (16 KB SMEM -> high occupancy).
// Reads pooled_keys ONCE for both tokens; exact same fmaf order as qsa_score_pools_chunk_kernel (bit-exact).
__global__ void qsa_score_pools_multi2_hist_kernel(const float* __restrict__ iq,
                                                   const __half* __restrict__ pooled_keys,
                                                   float* __restrict__ scores,
                                                   const int* __restrict__ d_pos,
                                                   int pool_size, int top_pools,
                                                   int index_heads, int dim,
                                                   int score_stride,
                                                   uint32_t* __restrict__ d_hist) {
    const int pools0 = (*d_pos + 1) / pool_size;
    const int pools1 = (*d_pos + 2) / pool_size;
    const bool act0 = (pools0 > top_pools);
    const bool act1 = (pools1 > top_pools);
    if (!act0 && !act1) return;

    const int lane = threadIdx.x;
    const int tid = threadIdx.y * blockDim.x + lane;
    const int nthreads = blockDim.x * blockDim.y;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;

    __shared__ uint32_t s_hist[2][2048];
    if (act0) {
        for (int b = tid; b < 2048; b += nthreads) s_hist[0][b] = 0u;
    }
    if (act1) {
        for (int b = tid; b < 2048; b += nthreads) s_hist[1][b] = 0u;
    }
    __syncthreads();

    const float* iq0 = iq;
    const float* iq1 = iq + size_t(index_heads) * dim;
    float* sc0 = scores;
    float* sc1 = scores + score_stride;

    if (dim == 128 && index_heads == 4) {
        const float4 q0_0 = reinterpret_cast<const float4*>(iq0)[lane];
        const float4 q0_1 = reinterpret_cast<const float4*>(iq0 + 128)[lane];
        const float4 q0_2 = reinterpret_cast<const float4*>(iq0 + 256)[lane];
        const float4 q0_3 = reinterpret_cast<const float4*>(iq0 + 384)[lane];
        const float4 q1_0 = reinterpret_cast<const float4*>(iq1)[lane];
        const float4 q1_1 = reinterpret_cast<const float4*>(iq1 + 128)[lane];
        const float4 q1_2 = reinterpret_cast<const float4*>(iq1 + 256)[lane];
        const float4 q1_3 = reinterpret_cast<const float4*>(iq1 + 384)[lane];

        for (int p = warp_id; p < pools1; p += total_warps) {
            const uint2 raw = reinterpret_cast<const uint2*>(pooled_keys + size_t(p) * 128)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            if (act0 && p < pools0) {
                float d0 = fmaf(q0_0.w, f1.y, fmaf(q0_0.z, f1.x, fmaf(q0_0.y, f0.y, q0_0.x * f0.x)));
                float d1 = fmaf(q0_1.w, f1.y, fmaf(q0_1.z, f1.x, fmaf(q0_1.y, f0.y, q0_1.x * f0.x)));
                float d2 = fmaf(q0_2.w, f1.y, fmaf(q0_2.z, f1.x, fmaf(q0_2.y, f0.y, q0_2.x * f0.x)));
                float d3 = fmaf(q0_3.w, f1.y, fmaf(q0_3.z, f1.x, fmaf(q0_3.y, f0.y, q0_3.x * f0.x)));
                const float tot0 = qsa_detail::warp_reduce_4heads_relu(d0, d1, d2, d3, lane);
                if (lane == 0) {
                    sc0[p] = tot0;
                    const uint32_t bin = qsa_detail::float_to_ordered_u32(tot0) >> 20;
                    atomicAdd(&s_hist[0][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                }
            }
            if (act1) {
                float d0 = fmaf(q1_0.w, f1.y, fmaf(q1_0.z, f1.x, fmaf(q1_0.y, f0.y, q1_0.x * f0.x)));
                float d1 = fmaf(q1_1.w, f1.y, fmaf(q1_1.z, f1.x, fmaf(q1_1.y, f0.y, q1_1.x * f0.x)));
                float d2 = fmaf(q1_2.w, f1.y, fmaf(q1_2.z, f1.x, fmaf(q1_2.y, f0.y, q1_2.x * f0.x)));
                float d3 = fmaf(q1_3.w, f1.y, fmaf(q1_3.z, f1.x, fmaf(q1_3.y, f0.y, q1_3.x * f0.x)));
                const float tot1 = qsa_detail::warp_reduce_4heads_relu(d0, d1, d2, d3, lane);
                if (lane == 0) {
                    sc1[p] = tot1;
                    const uint32_t bin = qsa_detail::float_to_ordered_u32(tot1) >> 20;
                    atomicAdd(&s_hist[1][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                }
            }
        }
    } else {
        for (int p = warp_id; p < pools1; p += total_warps) {
            const __half* pk = pooled_keys + size_t(p) * dim;
            if (act0 && p < pools0) {
                float total = 0.0f;
                for (int h = 0; h < index_heads; ++h) {
                    const float* qh = iq0 + size_t(h) * dim;
                    float dot = 0.0f;
                    for (int i = lane; i < dim; i += 32) dot = fmaf(qh[i], __half2float(pk[i]), dot);
                    dot = qsa_detail::warp_reduce_sum(dot);
                    if (lane == 0 && dot > 0.0f) total += dot;
                }
                if (lane == 0) {
                    sc0[p] = total;
                    const uint32_t bin = qsa_detail::float_to_ordered_u32(total) >> 20;
                    atomicAdd(&s_hist[0][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                }
            }
            if (act1) {
                float total = 0.0f;
                for (int h = 0; h < index_heads; ++h) {
                    const float* qh = iq1 + size_t(h) * dim;
                    float dot = 0.0f;
                    for (int i = lane; i < dim; i += 32) dot = fmaf(qh[i], __half2float(pk[i]), dot);
                    dot = qsa_detail::warp_reduce_sum(dot);
                    if (lane == 0 && dot > 0.0f) total += dot;
                }
                if (lane == 0) {
                    sc1[p] = total;
                    const uint32_t bin = qsa_detail::float_to_ordered_u32(total) >> 20;
                    atomicAdd(&s_hist[1][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                }
            }
        }
    }

    __syncthreads();
    if (act0) {
        for (int b = tid; b < 2048; b += nthreads) {
            const uint32_t v = s_hist[0][b];
            if (v) {
                const uint32_t lo = v & 0xffffu;
                const uint32_t hi = v >> 16;
                if (lo) atomicAdd(&d_hist[2 * b], lo);
                if (hi) atomicAdd(&d_hist[2 * b + 1], hi);
            }
        }
    }
    if (act1) {
        for (int b = tid; b < 2048; b += nthreads) {
            const uint32_t v = s_hist[1][b];
            if (v) {
                const uint32_t lo = v & 0xffffu;
                const uint32_t hi = v >> 16;
                if (lo) atomicAdd(&d_hist[4096 + 2 * b], lo);
                if (hi) atomicAdd(&d_hist[4096 + 2 * b + 1], hi);
            }
        }
    }
}

// Register-resident multi-query QSA pool scorer + 12-bit packed histogram for NQ in {3, 4}
// with dim == 128, index_heads == 4. Reads pooled_keys ONCE across all NQ tokens (NQ-fold BW cut)
// and uses 8-shuffle 4-head warp reduction.
template <int NQ>
__global__ void qsa_score_pools_multi_reg_hist_kernel(const float* __restrict__ iq,
                                                      const __half* __restrict__ pooled_keys,
                                                      float* __restrict__ scores,
                                                      const int* __restrict__ d_pos,
                                                      int pool_size, int top_pools,
                                                      int score_stride,
                                                      uint32_t* __restrict__ d_hist) {
    static_assert(NQ >= 2 && NQ <= 4);
    const int pos0 = *d_pos;
    int pools[NQ];
    bool act[NQ];
    bool any = false;
    #pragma unroll
    for (int m = 0; m < NQ; ++m) {
        pools[m] = (pos0 + m + 1) / pool_size;
        act[m] = (pools[m] > top_pools);
        any = any || act[m];
    }
    if (!any) return;
    const int max_pools = pools[NQ - 1];
    const int lane = threadIdx.x;
    const int tid = threadIdx.y * blockDim.x + lane;
    const int nthreads = blockDim.x * blockDim.y;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;

    __shared__ uint32_t s_hist[NQ][2048];
    #pragma unroll
    for (int m = 0; m < NQ; ++m) {
        if (act[m]) {
            for (int b = tid; b < 2048; b += nthreads) s_hist[m][b] = 0u;
        }
    }
    __syncthreads();

    float4 q0[NQ], q1[NQ], q2[NQ], q3[NQ];
    #pragma unroll
    for (int m = 0; m < NQ; ++m) {
        const float* iqm = iq + size_t(m) * 512;
        q0[m] = reinterpret_cast<const float4*>(iqm)[lane];
        q1[m] = reinterpret_cast<const float4*>(iqm + 128)[lane];
        q2[m] = reinterpret_cast<const float4*>(iqm + 256)[lane];
        q3[m] = reinterpret_cast<const float4*>(iqm + 384)[lane];
    }

    for (int p = warp_id; p < max_pools; p += total_warps) {
        const uint2 raw = reinterpret_cast<const uint2*>(pooled_keys + size_t(p) * 128)[lane];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        #pragma unroll
        for (int m = 0; m < NQ; ++m) {
            if (act[m] && p < pools[m]) {
                const float d0 = fmaf(q0[m].w, f1.y, fmaf(q0[m].z, f1.x, fmaf(q0[m].y, f0.y, q0[m].x * f0.x)));
                const float d1 = fmaf(q1[m].w, f1.y, fmaf(q1[m].z, f1.x, fmaf(q1[m].y, f0.y, q1[m].x * f0.x)));
                const float d2 = fmaf(q2[m].w, f1.y, fmaf(q2[m].z, f1.x, fmaf(q2[m].y, f0.y, q2[m].x * f0.x)));
                const float d3 = fmaf(q3[m].w, f1.y, fmaf(q3[m].z, f1.x, fmaf(q3[m].y, f0.y, q3[m].x * f0.x)));
                const float tot = qsa_detail::warp_reduce_4heads_relu(d0, d1, d2, d3, lane);
                if (lane == 0) {
                    scores[size_t(m) * score_stride + p] = tot;
                    const uint32_t bin = qsa_detail::float_to_ordered_u32(tot) >> 20;
                    atomicAdd(&s_hist[m][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int m = 0; m < NQ; ++m) {
        if (act[m]) {
            uint32_t* dh = d_hist + size_t(m) * 4096;
            for (int b = tid; b < 2048; b += nthreads) {
                const uint32_t v = s_hist[m][b];
                if (v) {
                    const uint32_t lo = v & 0xffffu;
                    const uint32_t hi = v >> 16;
                    if (lo) atomicAdd(&dh[2 * b], lo);
                    if (hi) atomicAdd(&dh[2 * b + 1], hi);
                }
            }
        }
    }
}

// Multi-token QSA pool scorer + 12-bit histogram for M in [3, kMaxVerifyTokens] (blockIdx.y = token m).
__global__ void qsa_score_pools_chunk_hist_kernel(const float* __restrict__ iq,
                                                  const __half* __restrict__ pooled_keys,
                                                  float* __restrict__ scores,
                                                  const int* __restrict__ d_pos,
                                                  int pool_size, int top_pools,
                                                  int index_heads, int dim,
                                                  int score_stride,
                                                  uint32_t* __restrict__ d_hist) {
    const int m = blockIdx.y;
    const int pools = (*d_pos + m + 1) / pool_size;
    if (pools <= top_pools) return;
    const int lane = threadIdx.x;
    const int tid = threadIdx.y * blockDim.x + lane;
    const int nthreads = blockDim.x * blockDim.y;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;
    iq += size_t(m) * index_heads * dim;
    scores += size_t(m) * score_stride;
    d_hist += size_t(m) * 4096;

    __shared__ uint32_t s_hist[4096];
    for (int b = tid; b < 4096; b += nthreads) s_hist[b] = 0u;
    __syncthreads();

    if (dim == 128 && index_heads == 4) {
        const float4 q0 = reinterpret_cast<const float4*>(iq)[lane];
        const float4 q1 = reinterpret_cast<const float4*>(iq + 128)[lane];
        const float4 q2 = reinterpret_cast<const float4*>(iq + 256)[lane];
        const float4 q3 = reinterpret_cast<const float4*>(iq + 384)[lane];
        for (int p = warp_id; p < pools; p += total_warps) {
            const uint2 raw = reinterpret_cast<const uint2*>(pooled_keys + size_t(p) * 128)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            float d0 = fmaf(q0.w, f1.y, fmaf(q0.z, f1.x, fmaf(q0.y, f0.y, q0.x * f0.x)));
            float d1 = fmaf(q1.w, f1.y, fmaf(q1.z, f1.x, fmaf(q1.y, f0.y, q1.x * f0.x)));
            float d2 = fmaf(q2.w, f1.y, fmaf(q2.z, f1.x, fmaf(q2.y, f0.y, q2.x * f0.x)));
            float d3 = fmaf(q3.w, f1.y, fmaf(q3.z, f1.x, fmaf(q3.y, f0.y, q3.x * f0.x)));
            d0 = qsa_detail::warp_reduce_sum(d0);
            d1 = qsa_detail::warp_reduce_sum(d1);
            d2 = qsa_detail::warp_reduce_sum(d2);
            d3 = qsa_detail::warp_reduce_sum(d3);
            if (lane == 0) {
                const float total = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                scores[p] = total;
                atomicAdd(&s_hist[qsa_detail::float_to_ordered_u32(total) >> 20], 1u);
            }
        }
    } else {
        for (int p = warp_id; p < pools; p += total_warps) {
            const __half* pk = pooled_keys + size_t(p) * dim;
            float total = 0.0f;
            for (int h = 0; h < index_heads; ++h) {
                const float* qh = iq + size_t(h) * dim;
                float dot = 0.0f;
                for (int i = lane; i < dim; i += 32) dot = fmaf(qh[i], __half2float(pk[i]), dot);
                dot = qsa_detail::warp_reduce_sum(dot);
                if (lane == 0 && dot > 0.0f) total += dot;
            }
            if (lane == 0) {
                scores[p] = total;
                atomicAdd(&s_hist[qsa_detail::float_to_ordered_u32(total) >> 20], 1u);
            }
        }
    }

    __syncthreads();
    for (int b = tid; b < 4096; b += nthreads) {
        const uint32_t c = s_hist[b];
        if (c) atomicAdd(&d_hist[b], c);
    }
}

// Multi-token Step 1: parallel 256-thread scan of 4096-bin histogram per token (grid = M, block = 256).
// Self-cleaning: zeroes every non-zero bin in d_hist.
__global__ void qsa_topk_find_pivot_multi_kernel(uint32_t* __restrict__ d_hist,
                                                 uint32_t* __restrict__ d_pivot,
                                                 const int* __restrict__ d_pos,
                                                 int pool_size, int top_pools,
                                                 int* __restrict__ d_visible,
                                                 int* __restrict__ d_use_selected) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = *d_pos + m;
    const int length = pos + 1;
    const int pools = (pool_size > 0) ? (length / pool_size) : 0;
    if (pool_size <= 0 || pools <= top_pools) {
        if (tid == 0) {
            d_visible[m] = length;
            d_use_selected[m] = 0;
        }
        return;
    }

    uint32_t* mh = d_hist + size_t(m) * 4096;
    uint32_t* mp = d_pivot + size_t(m) * 4;

    __shared__ uint32_t s_hist[4096];
    __shared__ uint32_t s_chunk[256];
    __shared__ uint32_t sm_w[8], sm_woff[8];
    __shared__ int s_win_chunk, s_win_rem;

    uint32_t csum = 0u;
    const int base = tid * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t v = mh[base + i];
        s_hist[base + i] = v;
        if (v) mh[base + i] = 0u;
        csum += v;
    }
    s_chunk[tid] = csum;
    __syncthreads();

    qsa_detail::block_rev_scan_256(s_chunk, top_pools, sm_w, sm_woff, s_win_chunk, s_win_rem);

    if (tid == 0) {
        int rem = s_win_rem;
        const int win_chunk = s_win_chunk;
        uint32_t pivot_hi = 0u;
        for (int i = 15; i >= 0; --i) {
            const int b = win_chunk * 16 + i;
            const int cnt = static_cast<int>(s_hist[b]);
            if (cnt < rem) {
                rem -= cnt;
            } else {
                pivot_hi = static_cast<uint32_t>(b);
                break;
            }
        }
        mp[0] = pivot_hi;
        mp[1] = static_cast<uint32_t>(rem);
        mp[2] = 0u;
        mp[3] = 0u;
    }
}

// Multi-token Step 2: parallel multi-block filter per token (grid = dim3(48, M), block = 256).
__global__ void qsa_topk_filter_multi_kernel(const float* __restrict__ scores,
                                             uint32_t* __restrict__ d_pivot,
                                             int* __restrict__ d_gt_idx,
                                             int* __restrict__ d_eq_idx,
                                             uint32_t* __restrict__ d_eq_key,
                                             const int* __restrict__ d_pos,
                                             int pool_size, int top_pools,
                                             int score_stride, int gt_stride, int eq_stride) {
    const int m = blockIdx.y;
    const int pos = *d_pos + m;
    const int pools = (pool_size > 0) ? ((pos + 1) / pool_size) : 0;
    if (pool_size <= 0 || pools <= top_pools) return;

    scores += size_t(m) * score_stride;
    d_pivot += size_t(m) * 4;
    d_gt_idx += size_t(m) * gt_stride;
    d_eq_idx += size_t(m) * eq_stride;
    d_eq_key += size_t(m) * eq_stride;

    const uint32_t pivot_hi = d_pivot[0];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int stride = gridDim.x * blockDim.x;

    for (int base = blockIdx.x * blockDim.x; base < pools; base += stride) {
        const int p = base + tid;
        uint32_t k = 0u;
        bool is_gt = false;
        bool is_eq = false;
        if (p < pools) {
            k = qsa_detail::float_to_ordered_u32(scores[p]);
            const uint32_t hi = k >> 20;
            is_gt = (hi > pivot_hi);
            is_eq = (hi == pivot_hi);
        }
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        if (gt_mask) {
            uint32_t gt_base = 0u;
            if (lane == 0) gt_base = atomicAdd(&d_pivot[2], static_cast<uint32_t>(__popc(gt_mask)));
            gt_base = __shfl_sync(0xffffffffu, gt_base, 0);
            if (is_gt) d_gt_idx[gt_base + __popc(gt_mask & lane_mask)] = p;
        }
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (eq_mask) {
            uint32_t eq_base = 0u;
            if (lane == 0) eq_base = atomicAdd(&d_pivot[3], static_cast<uint32_t>(__popc(eq_mask)));
            eq_base = __shfl_sync(0xffffffffu, eq_base, 0);
            if (is_eq) {
                const uint32_t dst = eq_base + __popc(eq_mask & lane_mask);
                d_eq_idx[dst] = p;
                d_eq_key[dst] = k;
            }
        }
    }
}

// Multi-token Step 3: parallel radix pivot resolution + ascending pool order + expansion (grid = M, block = 256).
__global__ void qsa_topk_finalize_multi_kernel(const uint32_t* __restrict__ d_pivot,
                                               const int* __restrict__ d_gt_idx,
                                               const int* __restrict__ d_eq_idx,
                                               const uint32_t* __restrict__ d_eq_key,
                                               const int* __restrict__ d_pos,
                                               int pool_size, int top_pools,
                                               int gt_stride, int eq_stride, int selected_stride,
                                               int* __restrict__ selected_pos,
                                               int* __restrict__ d_visible,
                                               int* __restrict__ d_use_selected) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = *d_pos + m;
    const int length = pos + 1;
    const int pools = (pool_size > 0) ? (length / pool_size) : 0;
    if (pool_size <= 0 || pools <= top_pools) return;

    d_pivot += size_t(m) * 4;
    d_gt_idx += size_t(m) * gt_stride;
    d_eq_idx += size_t(m) * eq_stride;
    d_eq_key += size_t(m) * eq_stride;
    selected_pos += size_t(m) * selected_stride;

    const int rem_in_bucket = static_cast<int>(d_pivot[1]);
    const int n_gt = static_cast<int>(d_pivot[2]);
    const int n_eq = static_cast<int>(d_pivot[3]);

    __shared__ int s_out[2048];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t sm_w[8], sm_woff[8];
    __shared__ int s_win_bin, s_win_rem;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_exact_cnt;

    for (int i = tid; i < n_gt; i += 256) s_out[i] = d_gt_idx[i];
    if (tid == 0) s_out_cnt = static_cast<uint32_t>(n_gt);
    __syncthreads();

    if (n_eq <= rem_in_bucket) {
        for (int i = tid; i < n_eq; i += 256) s_out[n_gt + i] = d_eq_idx[i];
        __syncthreads();
    } else {
        uint32_t pref = 0u;
        uint32_t msk = 0u;
        int cur_rem = rem_in_bucket;
        const int shifts[3] = {12, 4, 0};
        const uint32_t bmasks[3] = {0xffu, 0xffu, 0x0fu};

        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const uint32_t bm = bmasks[pass];
            s_hist[tid] = 0u;
            __syncthreads();

            for (int i = tid; i < n_eq; i += 256) {
                const uint32_t lo = d_eq_key[i] & 0xfffffu;
                if ((lo & msk) == pref) {
                    atomicAdd(&s_hist[(lo >> sh) & bm], 1u);
                }
            }
            __syncthreads();

            qsa_detail::block_rev_scan_256(s_hist, cur_rem, sm_w, sm_woff, s_win_bin, s_win_rem);
            pref |= (static_cast<uint32_t>(s_win_bin) << sh);
            msk |= (bm << sh);
            cur_rem = s_win_rem;
        }

        const uint32_t lo_thresh = pref;
        const int rem_exact = cur_rem;
        if (tid == 0) s_exact_cnt = 0u;
        __syncthreads();

        for (int i = tid; i < n_eq; i += 256) {
            const uint32_t lo = d_eq_key[i] & 0xfffffu;
            if (lo > lo_thresh) {
                const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                s_out[dst] = d_eq_idx[i];
            } else if (lo == lo_thresh) {
                atomicAdd(&s_exact_cnt, 1u);
            }
        }
        __syncthreads();

        const int n_exact = static_cast<int>(s_exact_cnt);
        if (n_exact <= rem_exact) {
            for (int i = tid; i < n_eq; i += 256) {
                if ((d_eq_key[i] & 0xfffffu) == lo_thresh) {
                    const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                    s_out[dst] = d_eq_idx[i];
                }
            }
            __syncthreads();
        } else {
            uint32_t ppref = 0u;
            uint32_t pmsk = 0u;
            int prem = rem_exact;
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = 16 - pass * 8;
                s_hist[tid] = 0u;
                __syncthreads();

                for (int i = tid; i < n_eq; i += 256) {
                    if ((d_eq_key[i] & 0xfffffu) == lo_thresh) {
                        const uint32_t p = static_cast<uint32_t>(d_eq_idx[i]);
                        if ((p & pmsk) == ppref) {
                            atomicAdd(&s_hist[(p >> sh) & 0xffu], 1u);
                        }
                    }
                }
                __syncthreads();

                qsa_detail::block_fwd_scan_256(s_hist, prem, sm_w, sm_woff, s_win_bin, s_win_rem);
                ppref |= (static_cast<uint32_t>(s_win_bin) << sh);
                pmsk |= (0xffu << sh);
                prem = s_win_rem;
            }

            const int p_thresh = static_cast<int>(ppref);
            for (int i = tid; i < n_eq; i += 256) {
                if ((d_eq_key[i] & 0xfffffu) == lo_thresh && d_eq_idx[i] <= p_thresh) {
                    const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                    s_out[dst] = d_eq_idx[i];
                }
            }
            __syncthreads();
        }
    }

#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
    if (pools <= 16384) {
        qsa_detail::order_pools_gfx1201(s_out, top_pools);
    } else
#endif
    {
        int n_pow2 = 1;
        while (n_pow2 < top_pools) n_pow2 <<= 1;
        for (int i = top_pools + tid; i < n_pow2; i += 256) s_out[i] = 0x7fffffff;
        __syncthreads();

        if (n_pow2 <= 256) {
            int val = (tid < n_pow2) ? s_out[tid] : 0x7fffffff;
            for (int k = 2; k <= 32 && k <= n_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool want_min = (((tid & k) == 0) == ((tid & j) == 0));
                    val = want_min ? min(val, other) : max(val, other);
                }
            }
            if (tid < n_pow2) s_out[tid] = val;
            __syncthreads();
            for (int k = 64; k <= n_pow2; k <<= 1) {
                for (int j = k >> 1; j >= 32; j >>= 1) {
                    if (tid < n_pow2) {
                        const int ixj = tid ^ j;
                        if (ixj > tid) {
                            const int a = s_out[tid];
                            const int b = s_out[ixj];
                            const bool asc = ((tid & k) == 0);
                            if ((asc && a > b) || (!asc && a < b)) {
                                s_out[tid] = b;
                                s_out[ixj] = a;
                            }
                        }
                    }
                    __syncthreads();
                }
                val = (tid < n_pow2) ? s_out[tid] : 0x7fffffff;
                #pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const int other = __shfl_xor_sync(0xffffffffu, val, j);
                    const bool want_min = (((tid & k) == 0) == ((tid & j) == 0));
                    val = want_min ? min(val, other) : max(val, other);
                }
                if (tid < n_pow2) s_out[tid] = val;
                __syncthreads();
            }
        } else {
            for (int k = 2; k <= n_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < n_pow2; i += 256) {
                        const int ixj = i ^ j;
                        if (ixj > i) {
                            const int a = s_out[i];
                            const int b = s_out[ixj];
                            const bool asc = ((i & k) == 0);
                            if ((asc && a > b) || (!asc && a < b)) {
                                s_out[i] = b;
                                s_out[ixj] = a;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int sel_base = top_pools * pool_size;
    for (int idx = tid; idx < sel_base; idx += 256) {
        const int out_pool = idx / pool_size;
        const int off = idx - out_pool * pool_size;
        selected_pos[idx] = s_out[out_pool] * pool_size + off;
    }
    const int tail_start = pools * pool_size;
    const int tail_len = length - tail_start;
    for (int j = tid; j < tail_len; j += 256) {
        selected_pos[sel_base + j] = tail_start + j;
    }
    if (tid == 0) {
        d_visible[m] = sel_base + tail_len;
        d_use_selected[m] = 1;
    }
}

#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
namespace qsa_detail {

// One block of eight Wave32s per query. Stripe each bin across four LDS
// counters to reduce contention when many scores have the same exponent.
__device__ __forceinline__ void select_pools_gfx1201(const float* scores, int pools, int pool_size,
                                                    int top_pools, int* selected_pos) {
    constexpr int batch = 16;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ uint32_t hist[256][4], sums[256], totals[8], offsets[8];
    __shared__ int bin, remaining;
    uint32_t threshold = 0, mask = 0;
    int rem_eq = top_pools;
    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) hist[tid][j] = 0;
        __syncthreads();

        for (int base = tid * batch; base < pools; base += 256 * batch) {
            // The score stride need not be vector aligned. Never read a
            // future pool, including at the end of the last query row.
            float values[batch];
            if (base + batch <= pools) {
                __builtin_memcpy(values, scores + base, sizeof(values));
            } else {
                #pragma unroll
                for (int j = 0; j < batch; ++j)
                    values[j] = base + j < pools ? scores[base + j] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < batch; ++j) {
                const uint32_t key = float_to_ordered_u32(values[j]);
                if (base + j < pools && (key & mask) == threshold)
                    atomicAdd(&hist[(key >> shift) & 255][tid & 3], 1u);
            }
        }
        __syncthreads();
        sums[tid] = hist[tid][0] + hist[tid][1] + hist[tid][2] + hist[tid][3];
        __syncthreads();
        block_rev_scan_256(sums, rem_eq, totals, offsets, bin, remaining);
        threshold |= uint32_t(bin) << shift;
        mask |= 255u << shift;
        rem_eq = remaining;
        // If the whole winning bin fits, its lower bound selects the same
        // set. The equality quota covers every key at that lower bound.
        if (uint32_t(rem_eq) == sums[bin]) break;
    }

    // Each wave owns a contiguous range in pool order. Pack counts above
    // and equal to the threshold into the low and high 16 bits. A tile has
    // at most 2,048 entries, so no carry can cross between counts.
    constexpr int rounds = 8;
    const uint32_t lane_mask = (1u << lane) - 1u;
    int gt_before = 0, eq_before = 0;
    for (int base = 0; base < pools; base += 256 * rounds) {
        const int first = base + wave * 32 * rounds + lane;
        uint32_t gt[rounds], eq[rounds], count = 0;
        #pragma unroll
        for (int j = 0; j < rounds; ++j) {
            const int p = first + 32 * j;
            const uint32_t key = p < pools ? float_to_ordered_u32(scores[p]) : 0;
            gt[j] = __ballot_sync(0xffffffffu, p < pools && key > threshold);
            eq[j] = __ballot_sync(0xffffffffu, p < pools && key == threshold);
            count += __popc(gt[j]) + (__popc(eq[j]) << 16);
        }
        if (lane == 0) totals[wave] = count;
        __syncthreads();
        uint32_t prefix = 0, total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = totals[w];
            total += v;
            if (w < wave) prefix += v;
        }
        __syncthreads();

        // Count only ties that fit in the quota. Both ranks come from the
        // same prefix, keeping winners in ascending order across tiles.
        #pragma unroll
        for (int j = 0; j < rounds; ++j) {
            const int eq_rank = eq_before + (prefix >> 16) + __popc(eq[j] & lane_mask);
            const int gt_rank = gt_before + (prefix & 0xffffu) + __popc(gt[j] & lane_mask);
            if (((gt[j] >> lane) & 1u) || (((eq[j] >> lane) & 1u) && eq_rank < rem_eq)) {
                const int out_pool = gt_rank + min(eq_rank, rem_eq);
                const int p = first + 32 * j;
                for (int k = 0; k < pool_size; ++k)
                    selected_pos[out_pool * pool_size + k] = p * pool_size + k;
            }
            prefix += __popc(gt[j]) + (__popc(eq[j]) << 16);
        }
        gt_before += total & 0xffffu;
        eq_before += total >> 16;
    }
}

// 4-head ReLU dot-product reduction across a 32-lane warp in 8 shuffles (vs 20 for 4x warp_reduce_sum).
// Returns total = sum_{h=0..3} max(0, sum_{lane=0..31} d_h) in lane 0.
__device__ __forceinline__ float warp_reduce_4heads_relu(float d0, float d1, float d2, float d3, int lane) {
    const float s01 = (lane & 1) ? d0 : d1;
    const float v01 = ((lane & 1) ? d1 : d0) + __shfl_xor_sync(0xffffffff, s01, 1);
    const float s23 = (lane & 1) ? d2 : d3;
    const float v23 = ((lane & 1) ? d3 : d2) + __shfl_xor_sync(0xffffffff, s23, 1);
    const float s_sw = (lane & 2) ? v01 : v23;
    float v = ((lane & 2) ? v23 : v01) + __shfl_xor_sync(0xffffffff, s_sw, 2);
    // Now (lane & 3) == h holds the partial sum of head h across its 4-lane group.
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v = fmaxf(v, 0.0f);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

} // namespace qsa_detail
#endif

// Exact GPU-side 4-pass 8-bit Radix Top-K pool selection with tie-breaking (smaller pool index wins)
// and strictly ascending output order. ZERO host syncs, 100% CUDA Graph compatible!
// Each block selects for one token of a prefill chunk. Decode launches one block.
__global__ void qsa_topk_select_kernel(const float* __restrict__ scores,
                                       const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools,
                                       int* __restrict__ selected_pos,
                                       int* __restrict__ d_visible,
                                       int* __restrict__ d_use_selected,
                                       int score_stride = 0, int selected_stride = 0) {
    const int tid = threadIdx.x;
    const int pos = *d_pos + pos_offset + blockIdx.x;
    d_visible += blockIdx.x;
    d_use_selected += blockIdx.x;
    const int length = pos + 1;
    const int pools = pool_size > 0 ? length / pool_size : 0;

    if (pool_size <= 0 || pools <= top_pools) {
        if (tid == 0) {
            *d_visible = length;
            *d_use_selected = 0;
        }
        return;
    }

    scores += size_t(blockIdx.x) * score_stride;
    selected_pos += size_t(blockIdx.x) * selected_stride;
#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
    if (top_pools > 0) qsa_detail::select_pools_gfx1201(scores, pools, pool_size, top_pools, selected_pos);
#else
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_warp_counts[8];
    __shared__ int s_warp_offsets[8];
    __shared__ int s_chunk_total;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = top_pools;
    }
    __syncthreads();

    // 4-pass 8-bit radix selection to find the exact K-th largest ordered float key
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int p = tid; p < pools; p += 256) {
            const uint32_t k = qsa_detail::float_to_ordered_u32(scores[p]);
            if ((k & msk) == pref) {
                atomicAdd(&hist[(k >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const int cnt = static_cast<int>(hist[b]);
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    s_mask = msk | (0xffu << shift);
                    s_rem = rem;
                    break;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int rem_eq = s_rem;

    // Single ascending pass: take all key > threshold and the first rem_eq with key == threshold
    int eq_seen = 0;
    int out_seen = 0;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = 0; base < pools; base += 256) {
        const int p = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (p < pools) {
            const uint32_t k = qsa_detail::float_to_ordered_u32(scores[p]);
            is_gt = (k > threshold);
            is_eq = (k == threshold);
        }

        // Block exclusive prefix sum of is_eq
        const uint32_t eq_ballot = __ballot_sync(0xffffffff, is_eq);
        const int eq_in_warp = __popc(eq_ballot & lane_mask);
        if (lane == 0) s_warp_counts[warp] = __popc(eq_ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                s_warp_offsets[w] = acc;
                acc += s_warp_counts[w];
            }
            s_chunk_total = acc;
        }
        __syncthreads();
        const int eq_rank = eq_seen + s_warp_offsets[warp] + eq_in_warp;
        eq_seen += s_chunk_total;
        __syncthreads();

        const bool take = is_gt || (is_eq && (eq_rank < rem_eq));

        // Block exclusive prefix sum of take
        const uint32_t take_ballot = __ballot_sync(0xffffffff, take);
        const int take_in_warp = __popc(take_ballot & lane_mask);
        if (lane == 0) s_warp_counts[warp] = __popc(take_ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                s_warp_offsets[w] = acc;
                acc += s_warp_counts[w];
            }
            s_chunk_total = acc;
        }
        __syncthreads();
        if (take) {
            const int out_pool = out_seen + s_warp_offsets[warp] + take_in_warp;
            const int out_base = out_pool * pool_size;
            const int src_base = p * pool_size;
            for (int j = 0; j < pool_size; ++j) {
                selected_pos[out_base + j] = src_base + j;
            }
        }
        out_seen += s_chunk_total;
        __syncthreads();
    }
#endif

    const int tail_start = pools * pool_size;
    const int tail_len = length - tail_start;
    const int sel_base = top_pools * pool_size;
    for (int j = tid; j < tail_len; j += 256) {
        selected_pos[sel_base + j] = tail_start + j;
    }
    if (tid == 0) {
        *d_visible = sel_base + tail_len;
        *d_use_selected = 1;
    }
}

} // namespace qwen4
