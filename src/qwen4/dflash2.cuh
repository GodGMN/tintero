#pragma once

#include "top20.cuh"
#include "weights.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qwen4 {
namespace dflash2_k {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float load_f16_u8(const uint8_t* p) {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

// Generic dequantize one element of a Q8_0 / F16 / BF16 / F32 row (used by selector walk).
template <Quant Q>
__device__ __forceinline__ float unpack_elem(const uint8_t* row, int i) {
    if constexpr (Q == QUANT_F32) {
        return reinterpret_cast<const float*>(row)[i];
    } else if constexpr (Q == QUANT_F16) {
        return load_f16_u8(row + size_t(i) * 2);
    } else if constexpr (Q == QUANT_BF16) {
        const uint16_t bits = static_cast<uint16_t>(row[size_t(i) * 2]) |
                              (static_cast<uint16_t>(row[size_t(i) * 2 + 1]) << 8);
        return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    } else if constexpr (Q == QUANT_Q8_0) {
        const uint8_t* blk = row + size_t(i >> 5) * 34;
        return load_f16_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
    } else {
        return 0.0f;
    }
}

// Gather embeddings for B tokens into [B, width] (1 stream, unlike target's 4-stream broadcast).
template <Quant Q>
__global__ void embed_rows_kernel(const uint8_t* __restrict__ embd, size_t row_bytes,
                                  const int* __restrict__ tokens, float* __restrict__ out,
                                  int width, int B) {
    const int m = blockIdx.x;
    if (m >= B) return;
    const uint8_t* row = embd + size_t(tokens[m]) * row_bytes;
    float* dst = out + size_t(m) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        if constexpr (Q == QUANT_Q8_0) {
            const uint8_t* blk = row + size_t(i >> 5) * 34;
            dst[i] = load_f16_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
        } else if constexpr (Q == QUANT_F16) {
            dst[i] = load_f16_u8(row + size_t(i) * 2);
        } else if constexpr (Q == QUANT_BF16) {
            const uint16_t bits = static_cast<uint16_t>(row[size_t(i) * 2]) |
                                  (static_cast<uint16_t>(row[size_t(i) * 2 + 1]) << 8);
            dst[i] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
        } else if constexpr (Q == QUANT_F32) {
            dst[i] = reinterpret_cast<const float*>(row)[i];
        } else if constexpr (Q == QUANT_Q4_K) {
            const uint8_t* blk = row + size_t(i >> 8) * 144;
            const int g = (i & 255) >> 5;
            const int l = i & 31;
            const uint8_t* sc = blk + 4;
            int scale, mval;
            if (g < 4) {
                scale = sc[g] & 63;
                mval = sc[g + 4] & 63;
            } else {
                scale = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                mval = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
            }
            const int q = (blk[16 + 32 * (g >> 1) + l] >> (4 * (g & 1))) & 15;
            dst[i] = load_f16_u8(blk) * float(scale * q) - load_f16_u8(blk + 2) * float(mval);
        } else if constexpr (Q == QUANT_Q6_K) {
            const uint8_t* blk = row + size_t(i >> 8) * 210;
            const int g = (i & 255) >> 5;
            const int l = i & 31;
            const int packed = blk[64 * (g >> 2) + 32 * (g & 1) + l];
            const int low = (packed >> (4 * ((g & 3) >> 1))) & 15;
            const int high = (blk[128 + 32 * (g >> 2) + l] >> (2 * (g & 3))) & 3;
            const int8_t sc = static_cast<int8_t>(blk[192 + 2 * g + (l >> 4)]);
            dst[i] = load_f16_u8(blk + 208) * float(sc) * float((low | (high << 4)) - 32);
        } else if constexpr (Q == QUANT_Q5_K) {
            const uint8_t* blk = row + size_t(i >> 8) * 176;
            const int g = (i & 255) >> 5;
            const int l = i & 31;
            const uint8_t* sc = blk + 4;
            int scale, mval;
            if (g < 4) {
                scale = sc[g] & 63;
                mval = sc[g + 4] & 63;
            } else {
                scale = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                mval = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
            }
            int q = (blk[48 + 32 * (g >> 1) + l] >> (4 * (g & 1))) & 15;
            q |= ((blk[16 + l] >> g) & 1) << 4;
            dst[i] = load_f16_u8(blk) * float(scale * q) - load_f16_u8(blk + 2) * float(mval);
        } else if constexpr (Q == QUANT_Q5_0) {
            const uint8_t* blk = row + size_t(i >> 5) * 22;
            const int j = i & 31;
            const int low = (blk[6 + (j & 15)] >> (4 * (j >> 4))) & 15;
            const int high = (blk[2 + (j >> 3)] >> (j & 7)) & 1;
            dst[i] = load_f16_u8(blk) * float((low | (high << 4)) - 16);
        } else if constexpr (Q == QUANT_IQ4_NL) {
            static constexpr int8_t kvals[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            const uint8_t* blk = row + size_t(i >> 5) * 18;
            const int j = i & 31;
            const int idx = (j < 16) ? (blk[2 + j] & 15) : (blk[2 + (j - 16)] >> 4);
            dst[i] = load_f16_u8(blk) * float(kvals[idx]);
        }
    }
}

// Copy target tap [M, width] into interleaved [M, n_taps * width] at tap_idx.
__global__ void capture_tap_kernel(const float* __restrict__ hidden, float* __restrict__ taps,
                                   int M, int width, int n_taps, int tap_idx) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= width) return;
    taps[(size_t(m) * n_taps + tap_idx) * width + i] = hidden[size_t(m) * width + i];
}

// RMSNorm per row: out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * w[i].
__global__ void rmsnorm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    float* __restrict__ out, int rows, int dim, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + size_t(r) * dim;
    float* yr = out + size_t(r) * dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nwarps; ++k) tot += s_sum[k];
        s_inv = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// Per-head RMSNorm + NeoX split-half RoPE (all dims rotated, pairs (i, i + head_dim/2)).
__global__ void head_norm_rope_neox_kernel(float* __restrict__ x, const float* __restrict__ norm_w,
                                           int rows, int heads, int head_dim, int rope_dim,
                                           int start_pos, float freq_base, float eps,
                                           const int* __restrict__ start_pos_ptr = nullptr) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= heads || m >= rows) return;
    float* xh = x + (size_t(m) * heads + h) * head_dim;
    const int lane = threadIdx.x;

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        const float v = xh[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, sq, 0) / float(head_dim) + eps);
    for (int i = lane; i < head_dim; i += 32) {
        xh[i] = xh[i] * inv * norm_w[i];
    }
    __syncwarp();

    const int pairs = rope_dim >> 1;
    const int pos0 = start_pos_ptr ? *start_pos_ptr : start_pos;
    const float pos = float(pos0 + m);
    for (int i = lane; i < pairs; i += 32) {
        const float freq = powf(freq_base, -2.0f * float(i) / float(rope_dim));
        const float theta = pos * freq;
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = xh[i];
        const float x1 = xh[i + pairs];
        xh[i] = c * x0 - s * x1;
        xh[i + pairs] = s * x0 + c * x1;
    }
}

// Write injected K/V rows into circular FP16 context KV ring buffer of capacity `cap`.
__global__ void store_kv_ring_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                     __half* __restrict__ k_ring, __half* __restrict__ v_ring,
                                     int kv_dim, int cap, int start_pos, int count,
                                     const int* __restrict__ start_pos_ptr = nullptr) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count || c >= kv_dim) return;
    const int pos0 = start_pos_ptr ? *start_pos_ptr : start_pos;
    const int slot = (pos0 + m) % cap;
    k_ring[size_t(slot) * kv_dim + c] = __float2half_rn(k[size_t(m) * kv_dim + c]);
    v_ring[size_t(slot) * kv_dim + c] = __float2half_rn(v[size_t(m) * kv_dim + c]);
}

// DFlash2 causal dynamic grouped convolution (side = 0 pre-block, side = 1 post-block).
// Matches llama.cpp's build_dflash2_conv bit-for-bit.
__global__ void dflash2_conv_kernel(const float* __restrict__ h,
                                    const float* __restrict__ dyn,
                                    const float* __restrict__ base,
                                    float* __restrict__ out,
                                    int B, int dim, int kernel_size, int group_size, int side) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || c >= dim) return;
    const int n_groups = dim / group_size;
    const int g = c / group_size;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel_size; ++tap) {
        if (t >= tap) {
            const float w_base = base[(size_t(side) * kernel_size + tap) * dim + c];
            const float w_dyn = dyn[((size_t(t) * 2 + side) * kernel_size + tap) * n_groups + g];
            sum = fmaf(w_base + w_dyn, h[size_t(t - tap) * dim + c], sum);
        }
    }
    out[size_t(t) * dim + c] = sum;
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_silu(g[i]) * u[i];
}

// DFlash2 sliding-window GQA attention over context ring buffer [k_begin .. ctx_len-1]
// + noise-block K/V [0 .. (causal ? t : B-1)].
// Grid: (heads, B), Block: 128 threads (4 warps cooperatively scan keys, each lane handles head_dim/32 dims).
__global__ void dflash2_attn_kernel(const float* __restrict__ q,
                                    const __half* __restrict__ k_ring,
                                    const __half* __restrict__ v_ring,
                                    const float* __restrict__ k_blk,
                                    const float* __restrict__ v_blk,
                                    float* __restrict__ out,
                                    int B, int heads, int kv_heads, int head_dim,
                                    int ctx_len, int cap, int window, bool causal,
                                    const int* __restrict__ ctx_len_ptr = nullptr) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    if (head >= heads || t >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = 4;

    const int kv_head = head / (heads / kv_heads);
    const int kv_dim = kv_heads * head_dim;
    const float scale = rsqrtf(float(head_dim));

    const float* qh = q + (size_t(t) * heads + head) * head_dim;
    float q_reg[8];
    float acc[8];
    const int elems = head_dim >> 5; // 4 for head_dim=128, 2 for head_dim=64
    for (int e = 0; e < elems; ++e) {
        q_reg[e] = qh[lane + e * 32] * scale;
        acc[e] = 0.0f;
    }

    const int cur_ctx = ctx_len_ptr ? *ctx_len_ptr : ctx_len;
    const int pos_q = cur_ctx + t;
    const int k_begin = (window > 0 && pos_q >= window) ? (pos_q - window + 1) : 0;
    const int ctx_vis = max(0, cur_ctx - k_begin);
    const int blk_vis = causal ? (t + 1) : B;
    const int total_k = ctx_vis + blk_vis;

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int idx = warp; idx < total_k; idx += kWarps) {
        float dot = 0.0f;
        float v_reg[8];
        if (idx < ctx_vis) {
            const int slot = (k_begin + idx) % cap;
            const __half* kh = k_ring + size_t(slot) * kv_dim + size_t(kv_head) * head_dim;
            const __half* vh = v_ring + size_t(slot) * kv_dim + size_t(kv_head) * head_dim;
            for (int e = 0; e < elems; ++e) {
                const int d = lane + e * 32;
                dot = fmaf(q_reg[e], __half2float(kh[d]), dot);
                v_reg[e] = __half2float(vh[d]);
            }
        } else {
            const int j = idx - ctx_vis;
            const float* kh = k_blk + (size_t(j) * kv_heads + kv_head) * head_dim;
            const float* vh = v_blk + (size_t(j) * kv_heads + kv_head) * head_dim;
            for (int e = 0; e < elems; ++e) {
                const int d = lane + e * 32;
                dot = fmaf(q_reg[e], kh[d], dot);
                v_reg[e] = vh[d];
            }
        }
        dot = warp_sum(dot);
        const float new_m = fmaxf(m_val, dot);
        const float alpha = (l_val > 0.0f) ? expf(m_val - new_m) : 0.0f;
        const float p = expf(dot - new_m);
        l_val = l_val * alpha + p;
        for (int e = 0; e < elems; ++e) {
            acc[e] = fmaf(p, v_reg[e], acc[e] * alpha);
        }
        m_val = new_m;
    }

    // Merge the 4 warps' online softmax states in shared memory.
    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][256];

    if (lane == 0) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    for (int e = 0; e < elems; ++e) {
        s_o[warp][lane + e * 32] = acc[e];
    }
    __syncthreads();

    float* oh = out + (size_t(t) * heads + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float gm = -INFINITY;
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
        }
        float den = 0.0f;
        float num = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float f = expf(s_m[w] - gm);
                den = fmaf(s_l[w], f, den);
                num = fmaf(s_o[w][d], f, num);
            }
        }
        oh[d] = (den > 0.0f) ? (num / den) : 0.0f;
    }
}

struct SelectorStepOut {
    int token;
    float confidence;
    int cand_ids[16];
    double cand_probs[16];
};

// DFlash2 conditional lattice walk over top-K (<=16) candidates for rows 0..n_draft-1.
// Launches 1 block of 16 warps (512 threads): warp k scores candidate k against `prev` and `gate[r]`.
template <Quant Q>
__global__ void selector_walk_kernel(const RankedLogit* __restrict__ top20_rows, int top20_stride,
                                     const float* __restrict__ gates,
                                     const uint8_t* __restrict__ pred_w, size_t pred_rb,
                                     const uint8_t* __restrict__ succ_w, size_t succ_rb,
                                     int anchor_token, int n_draft, int top_k, int rank,
                                     float logit_scale, float softcap, bool softcap_post,
                                     double temperature, const double* __restrict__ uniforms,
                                     bool confidence, SelectorStepOut* __restrict__ out,
                                     const int* __restrict__ anchor_token_ptr = nullptr,
                                     const double* __restrict__ temperature_ptr = nullptr) {
    const int k = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;

    __shared__ int s_prev;
    __shared__ int s_ids[16];
    __shared__ float s_scores[16];

    if (threadIdx.x == 0) s_prev = anchor_token_ptr ? *anchor_token_ptr : anchor_token;
    __syncthreads();

    for (int r = 0; r < n_draft; ++r) {
        const RankedLogit cand = (k < top_k) ? top20_rows[r * top20_stride + k] : RankedLogit{-1, -INFINITY};
        if (k < top_k && lane == 0) s_ids[k] = cand.id;

        float score = -INFINITY;
        if (k < top_k && cand.id >= 0) {
            const int prev = s_prev;
            const uint8_t* p_row = pred_w + size_t(prev) * pred_rb;
            const uint8_t* s_row = succ_w + size_t(cand.id) * succ_rb;
            const float* g_row = gates + size_t(r) * rank;
            float edge = 0.0f;
            for (int j = lane; j < rank; j += 32) {
                const float pv = unpack_elem<Q>(p_row, j);
                const float sv = unpack_elem<Q>(s_row, j);
                edge = fmaf(pv * g_row[j], sv, edge);
            }
            edge = warp_sum(edge);
            float unary = cand.score * logit_scale;
            if (softcap > 0.0f && !softcap_post) unary = softcap * tanhf(unary / softcap);
            score = unary + edge;
            if (softcap > 0.0f && softcap_post) score = softcap * tanhf(score / softcap);
        }
        if (k < top_k && lane == 0) s_scores[k] = score;
        __syncthreads();

        if (threadIdx.x == 0) {
            int best = 0;
            for (int i = 1; i < top_k; ++i) {
                if (s_scores[i] > s_scores[best] || (s_scores[i] == s_scores[best] && s_ids[i] < s_ids[best])) {
                    best = i;
                }
            }
            SelectorStepOut res{};
            const double cur_temp = temperature_ptr ? *temperature_ptr : temperature;
            if (cur_temp > 0.0 && uniforms != nullptr) {
                double probs[16];
                double sum = 0.0;
                const double smax = double(s_scores[best]);
                for (int i = 0; i < top_k; ++i) {
                    probs[i] = exp((double(s_scores[i]) - smax) / cur_temp);
                    sum += probs[i];
                }
                for (int i = 0; i < top_k; ++i) probs[i] /= sum;

                // Sort indices by token id for seed stability (matching llama.cpp DFlash2).
                int order[16];
                for (int i = 0; i < top_k; ++i) order[i] = i;
                for (int i = 1; i < top_k; ++i) {
                    int key = order[i];
                    int j = i - 1;
                    while (j >= 0 && s_ids[order[j]] > s_ids[key]) {
                        order[j + 1] = order[j];
                        --j;
                    }
                    order[j + 1] = key;
                }
                double u = uniforms[r];
                int picked = best;
                for (int idx = 0; idx < top_k; ++idx) {
                    const int i = order[idx];
                    u -= probs[i];
                    if (u < 0.0) {
                        picked = i;
                        break;
                    }
                }
                res.token = s_ids[picked];
                for (int i = 0; i < top_k; ++i) {
                    res.cand_ids[i] = s_ids[i];
                    res.cand_probs[i] = probs[i];
                }
                for (int i = top_k; i < 16; ++i) {
                    res.cand_ids[i] = -1;
                    res.cand_probs[i] = 0.0;
                }
            } else {
                res.token = s_ids[best];
                if (confidence) {
                    float sum = 0.0f;
                    for (int i = 0; i < top_k; ++i) sum += expf(s_scores[i] - s_scores[best]);
                    res.confidence = 1.0f / sum;
                }
                for (int i = 0; i < top_k; ++i) {
                    res.cand_ids[i] = s_ids[i];
                    res.cand_probs[i] = (i == best) ? 1.0 : 0.0;
                }
                for (int i = top_k; i < 16; ++i) {
                    res.cand_ids[i] = -1;
                    res.cand_probs[i] = 0.0;
                }
            }
            out[r] = res;
            s_prev = res.token;
        }
        __syncthreads();
    }
}

} // namespace dflash2_k
} // namespace qwen4
