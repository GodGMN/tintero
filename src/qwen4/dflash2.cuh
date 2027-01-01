#pragma once

#include "nvfp4.cuh"
#include "pdl.cuh"
#include "top20.cuh"
#include "weights.hpp"
#include "../q4k.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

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
// Uses vectorized float4 loads/stores when dim % 4 == 0 (up to 16 warps = 512 threads).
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
    if ((dim & 3) == 0) {
        const int n4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = __ldg(x4 + i);
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            const float v = xr[i];
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_sum(sq);
    __shared__ float s_sum[16];
    __shared__ float s_inv;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_inv = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    if ((dim & 3) == 0) {
        const int n4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 xv = __ldg(x4 + i);
            const float4 wv = __ldg(w4 + i);
            y4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                xv.z * inv * wv.z, xv.w * inv * wv.w);
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            yr[i] = xr[i] * inv * w[i];
        }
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

// Fused post-block DFlash2 causal dynamic grouped convolution + residual add (eliminates add_inplace launch).
__global__ void dflash2_conv_add_kernel(const float* __restrict__ h,
                                        const float* __restrict__ dyn,
                                        const float* __restrict__ base,
                                        float* __restrict__ x_io,
                                        int B, int dim, int kernel_size, int group_size) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || c >= dim) return;
    const int n_groups = dim / group_size;
    const int g = c / group_size;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel_size; ++tap) {
        if (t >= tap) {
            const float w_base = base[(size_t(1) * kernel_size + tap) * dim + c];
            const float w_dyn = dyn[((size_t(t) * 2 + 1) * kernel_size + tap) * n_groups + g];
            sum = fmaf(w_base + w_dyn, h[size_t(t - tap) * dim + c], sum);
        }
    }
    x_io[size_t(t) * dim + c] += sum;
}

// Fused post-block DFlash2 causal dynamic grouped conv + residual add + next RMSNorm!
// Eliminates 10 kernel launches and 10 full d_df_x GMEM roundtrips per draft step.
// Grid: B, Block: 512 (requires dim % 4 == 0, dim <= 8192, group_size % 4 == 0).
// If norm_skip_row0 is true (final layer -> out_norm), skips RMSNorm on row 0 and writes row t>=1 to norm_out[t-1].
__global__ void dflash2_conv_add_rmsnorm_kernel(const float* __restrict__ h,
                                                const float* __restrict__ dyn,
                                                const float* __restrict__ base,
                                                float* __restrict__ x_io,
                                                const float* __restrict__ norm_w,
                                                float* __restrict__ norm_out,
                                                int B, int dim, int kernel_size, int group_size,
                                                float eps, bool norm_skip_row0 = false) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = dim >> 2;
    const int n_groups = dim / group_size;

    // Preload read-only norm_w before pdl_wait so weight fetch overlaps upstream GEMM epilogue.
    float4 nw[4];
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        nw[u] = (i4 < n4) ? __ldg(nw4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    pdl_wait();

    float4 x_new[4];
    float sq = 0.0f;
    float4* x4 = reinterpret_cast<float4*>(x_io + size_t(t) * dim);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        if (i4 < n4) {
            const int c0 = i4 << 2;
            const int g = c0 / group_size;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int tap = 0; tap < kernel_size; ++tap) {
                if (t >= tap) {
                    const float4 wb = __ldg(reinterpret_cast<const float4*>(base + (size_t(kernel_size) + tap) * dim + c0));
                    const float4 hv = __ldg(reinterpret_cast<const float4*>(h + size_t(t - tap) * dim + c0));
                    const float wd = __ldg(dyn + ((size_t(t) * 2 + 1) * kernel_size + tap) * n_groups + g);
                    s0 = fmaf(wb.x + wd, hv.x, s0);
                    s1 = fmaf(wb.y + wd, hv.y, s1);
                    s2 = fmaf(wb.z + wd, hv.z, s2);
                    s3 = fmaf(wb.w + wd, hv.w, s3);
                }
            }
            float4 xv = x4[i4];
            xv.x += s0; xv.y += s1; xv.z += s2; xv.w += s3;
            x4[i4] = xv;
            x_new[u] = xv;
            sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
        } else {
            x_new[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if (norm_skip_row0 && t == 0) {
        pdl_trigger();
        return;
    }

    sq = warp_sum(sq);
    __shared__ float s_sum[16];
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    float tot = s_sum[lane & 15];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float inv = rsqrtf(tot / float(dim) + eps);

    const int out_row = norm_skip_row0 ? (t - 1) : t;
    float4* y4 = reinterpret_cast<float4*>(norm_out + size_t(out_row) * dim);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        if (i4 < n4) {
            y4[i4] = make_float4(x_new[u].x * inv * nw[u].x, x_new[u].y * inv * nw[u].y,
                                 x_new[u].z * inv * nw[u].z, x_new[u].w * inv * nw[u].w);
        }
    }
    pdl_trigger();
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

// Fused pre-block DFlash2 causal dynamic grouped conv -> direct Q8_1 quantization.
// Eliminates FP32 d_df_conv_out roundtrip and 10 quantize_to_q8_1 launches per draft step!
// Grid: ((dim / 32 + 3) / 4, B), Block: (32, 4).
__global__ void dflash2_conv_q8_1_kernel(const float* __restrict__ h,
                                         const float* __restrict__ dyn,
                                         const float* __restrict__ base,
                                         int8_t* __restrict__ q_out,
                                         __half2* __restrict__ ds_out,
                                         int B, int dim, int kernel_size, int group_size) {
    const int t = blockIdx.y;
    const int blk_in_row = blockIdx.x * blockDim.y + threadIdx.y;
    const int n_blks_row = dim >> 5;
    if (t >= B || blk_in_row >= n_blks_row) return;
    const int lane = threadIdx.x;
    const int c = (blk_in_row << 5) + lane;
    const int n_groups = dim / group_size;
    const int g = c / group_size;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel_size; ++tap) {
        if (t >= tap) {
            const float w_base = __ldg(base + size_t(tap) * dim + c);
            const float w_dyn = __ldg(dyn + ((size_t(t) * 2) * kernel_size + tap) * n_groups + g);
            sum = fmaf(w_base + w_dyn, __ldg(h + size_t(t - tap) * dim + c), sum);
        }
    }
    const int global_blk = t * n_blks_row + blk_in_row;
    tintero::q4k::store_q8_1_value(sum, global_blk, q_out, ds_out);
}

// Fused packed SwiGLU [B, 2 * ff_dim] -> direct Q8_1 quantization [B * ff_dim / 32].
// Eliminates FP32 d_df_ff_g roundtrip and 5 quantize_to_q8_1 launches per draft step!
// Grid: ((ff_dim / 32 + 3) / 4, B), Block: (32, 4).
__global__ void swiglu_packed_q8_1_kernel(const float* __restrict__ gu,
                                          int8_t* __restrict__ q_out,
                                          __half2* __restrict__ ds_out,
                                          int B, int ff_dim) {
    const int t = blockIdx.y;
    const int blk_in_row = blockIdx.x * blockDim.y + threadIdx.y;
    const int n_blks_row = ff_dim >> 5;
    if (t >= B || blk_in_row >= n_blks_row) return;
    const int lane = threadIdx.x;
    const int i = (blk_in_row << 5) + lane;
    const float* row = gu + size_t(t) * size_t(2 * ff_dim);
    const float val = d_silu(__ldg(row + i)) * __ldg(row + ff_dim + i);
    const int global_blk = t * n_blks_row + blk_in_row;
    tintero::q4k::store_q8_1_value(val, global_blk, q_out, ds_out);
}

// Fused pre-block DFlash2 causal dynamic grouped conv -> direct NVFP4 quantization.
// Grid: B, Block: 512 (requires dim % 16 == 0, dim <= 8192).
__global__ void dflash2_conv_nvfp4_kernel(const float* __restrict__ h,
                                          const float* __restrict__ dyn,
                                          const float* __restrict__ base,
                                          uint8_t* __restrict__ x_fp4,
                                          uint8_t* __restrict__ x_sf,
                                          float* __restrict__ x_outer,
                                          int B, int dim, int kernel_size, int group_size) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = dim >> 2;
    const int n_groups = dim / group_size;
    pdl_wait();

    float4 vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        if (i4 < n4) {
            const int c0 = i4 << 2;
            const int g = c0 / group_size; // group_size >= 4
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int tap = 0; tap < kernel_size; ++tap) {
                if (t >= tap) {
                    const float4 wb = __ldg(reinterpret_cast<const float4*>(base + size_t(tap) * dim + c0));
                    const float4 hv = __ldg(reinterpret_cast<const float4*>(h + size_t(t - tap) * dim + c0));
                    const float wd = __ldg(dyn + ((size_t(t) * 2) * kernel_size + tap) * n_groups + g);
                    s0 = fmaf(wb.x + wd, hv.x, s0);
                    s1 = fmaf(wb.y + wd, hv.y, s1);
                    s2 = fmaf(wb.z + wd, hv.z, s2);
                    s3 = fmaf(wb.w + wd, hv.w, s3);
                }
            }
            vals[u] = make_float4(s0, s1, s2, s3);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3))));
        } else {
            vals[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[16];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float outer = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            x_outer[t] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(t) * (dim >> 1));
    uint8_t* sf_row = x_sf + size_t(t) * (dim >> 4);

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        const bool active = (i4 < n4);
        const float4 v = vals[u];
        float bm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        if (active) {
            uint8_t sf_byte = 0;
            if (outer > 0.0f && bm > 0.0f) {
                const float sc = bm * inv_6_outer;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
                sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
            }
            if ((tid & 3) == 0) sf_row[i4 >> 2] = sf_byte;
            float sf_f32 = 0.0f;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t h2_bits = 0;
                const uint16_t pair = static_cast<uint16_t>(sf_byte);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
                sf_f32 = __low2float(*reinterpret_cast<const __half2*>(&h2_bits));
            }
#else
            sf_f32 = nvfp4::f8_e4m3_to_f32(sf_byte);
#endif
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t packed2 = 0;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
            uint16_t p0 = 0, p1 = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p0) : "f"(v.x * inv), "f"(v.y * inv));
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p1) : "f"(v.z * inv), "f"(v.w * inv));
            packed2 = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
#else
            const uint8_t b0 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.x * inv) | (nvfp4::encode_e2m1_rn(v.y * inv) << 4));
            const uint8_t b1 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.z * inv) | (nvfp4::encode_e2m1_rn(v.w * inv) << 4));
            packed2 = static_cast<uint16_t>(b0 | (uint16_t(b1) << 8));
#endif
            fp4_u16[i4] = packed2;
        }
    }
    pdl_trigger();
}

// Fused packed SwiGLU [B, 2 * ff_dim] -> direct NVFP4 quantization.
// Grid: B, Block: 512 (requires ff_dim % 16 == 0, ff_dim <= 8192).
__global__ void swiglu_packed_nvfp4_kernel(const float* __restrict__ gu,
                                           uint8_t* __restrict__ x_fp4,
                                           uint8_t* __restrict__ x_sf,
                                           float* __restrict__ x_outer,
                                           int B, int ff_dim) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = ff_dim >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(gu + size_t(t) * size_t(2 * ff_dim));
    const float4* u4 = reinterpret_cast<const float4*>(gu + size_t(t) * size_t(2 * ff_dim) + ff_dim);
    pdl_wait();

    float4 vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        if (i4 < n4) {
            const float4 gv = __ldg(g4 + i4);
            const float4 uv = __ldg(u4 + i4);
            const float4 r = make_float4(
                d_silu(gv.x) * uv.x, d_silu(gv.y) * uv.y,
                d_silu(gv.z) * uv.z, d_silu(gv.w) * uv.w);
            vals[u] = r;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        } else {
            vals[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[16];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float outer = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            x_outer[t] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(t) * (ff_dim >> 1));
    uint8_t* sf_row = x_sf + size_t(t) * (ff_dim >> 4);

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        const bool active = (i4 < n4);
        const float4 v = vals[u];
        float bm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        if (active) {
            uint8_t sf_byte = 0;
            if (outer > 0.0f && bm > 0.0f) {
                const float sc = bm * inv_6_outer;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
                sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
            }
            if ((tid & 3) == 0) sf_row[i4 >> 2] = sf_byte;
            float sf_f32 = 0.0f;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t h2_bits = 0;
                const uint16_t pair = static_cast<uint16_t>(sf_byte);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
                sf_f32 = __low2float(*reinterpret_cast<const __half2*>(&h2_bits));
            }
#else
            sf_f32 = nvfp4::f8_e4m3_to_f32(sf_byte);
#endif
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t packed2 = 0;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
            uint16_t p0 = 0, p1 = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p0) : "f"(v.x * inv), "f"(v.y * inv));
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p1) : "f"(v.z * inv), "f"(v.w * inv));
            packed2 = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
#else
            const uint8_t b0 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.x * inv) | (nvfp4::encode_e2m1_rn(v.y * inv) << 4));
            const uint8_t b1 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.z * inv) | (nvfp4::encode_e2m1_rn(v.w * inv) << 4));
            packed2 = static_cast<uint16_t>(b0 | (uint16_t(b1) << 8));
#endif
            fp4_u16[i4] = packed2;
        }
    }
    pdl_trigger();
}

// SwiGLU over row-interleaved packed [gate, up] of shape [B, 2 * ff_dim] -> [B, ff_dim].
__global__ void swiglu_packed_kernel(const float* __restrict__ gu, float* __restrict__ out, int B, int ff_dim) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || i >= ff_dim) return;
    const float* row = gu + size_t(t) * size_t(2 * ff_dim);
    out[size_t(t) * ff_dim + i] = d_silu(row[i]) * row[ff_dim + i];
}

// Fused all-layer DFlash2 K-norm + NeoX RoPE + KV ring store over packed [n, n_layers * 2 * kv_dim].
struct DfInjectLayers {
    static constexpr int kMaxLayers = 8;
    const float* k_norms[kMaxLayers];
    __half* k_rings[kMaxLayers];
    __half* v_rings[kMaxLayers];
};

__global__ void dflash_inject_all_layers_kernel(const float* __restrict__ all_kv,
                                                DfInjectLayers layers,
                                                int n, int kv_heads, int head_dim, int rope_dim,
                                                int cap, int start_pos, float freq_base, float eps,
                                                const int* __restrict__ start_pos_ptr = nullptr) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int il = blockIdx.z;
    const int lane = threadIdx.x;
    const int kv_dim = kv_heads * head_dim;
    const int n_layers = gridDim.z;
    const size_t row_stride = size_t(n_layers) * 2 * kv_dim;
    const float* row = all_kv + size_t(m) * row_stride + size_t(il) * 2 * kv_dim;
    const float* k_in = row + size_t(h) * head_dim;
    const float* v_in = row + kv_dim + size_t(h) * head_dim;
    const float* norm_w = layers.k_norms[il];

    float k_reg[8];
    const int elems = head_dim >> 5;
    float sq = 0.0f;
    for (int e = 0; e < elems; ++e) {
        const float v = k_in[lane + e * 32];
        k_reg[e] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, sq, 0) / float(head_dim) + eps);
    __shared__ float sk[256];
    for (int e = 0; e < elems; ++e) {
        const int d = lane + e * 32;
        sk[d] = k_reg[e] * inv * norm_w[d];
    }
    __syncwarp();

    const int pairs = rope_dim >> 1;
    const int pos0 = start_pos_ptr ? *start_pos_ptr : start_pos;
    const float pos = float(pos0 + m);
    for (int i = lane; i < pairs; i += 32) {
        const float freq = powf(freq_base, -2.0f * float(i) / float(rope_dim));
        float s, c;
        sincosf(pos * freq, &s, &c);
        const float x0 = sk[i];
        const float x1 = sk[i + pairs];
        sk[i] = c * x0 - s * x1;
        sk[i + pairs] = s * x0 + c * x1;
    }
    __syncwarp();

    const int slot = (pos0 + m) % cap;
    __half* k_dst = layers.k_rings[il] + size_t(slot) * kv_dim + size_t(h) * head_dim;
    __half* v_dst = layers.v_rings[il] + size_t(slot) * kv_dim + size_t(h) * head_dim;
    for (int e = 0; e < elems; ++e) {
        const int d = lane + e * 32;
        k_dst[d] = __float2half_rn(sk[d]);
        v_dst[d] = __float2half_rn(v_in[d]);
    }
}

// Split-head Q+K norm + NeoX RoPE directly over packed [B, q_dim + 2 * kv_dim] output of w_qkv!
__global__ void dflash_qkv_norm_rope_kernel(const float* __restrict__ qkv,
                                            const float* __restrict__ q_norm_w,
                                            const float* __restrict__ k_norm_w,
                                            float* __restrict__ q_out,
                                            float* __restrict__ k_out,
                                            float* __restrict__ v_out,
                                            int B, int heads, int kv_heads, int head_dim, int rope_dim,
                                            int start_pos, float freq_base, float eps,
                                            const int* __restrict__ start_pos_ptr = nullptr) {
    const int idx = blockIdx.x; // 0..heads+2*kv_heads-1
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int q_dim = heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const size_t stride = size_t(q_dim + 2 * kv_dim);
    const float* row = qkv + size_t(m) * stride;

    if (idx >= heads + kv_heads) {
        const int h = idx - (heads + kv_heads);
        const float* src = row + q_dim + kv_dim + size_t(h) * head_dim;
        float* dst = v_out + (size_t(m) * kv_heads + h) * head_dim;
        for (int i = lane; i < head_dim; i += 32) dst[i] = src[i];
        return;
    }

    const bool is_q = (idx < heads);
    const int h = is_q ? idx : (idx - heads);
    const float* src = is_q ? (row + size_t(h) * head_dim) : (row + q_dim + size_t(h) * head_dim);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    float* dst = is_q ? (q_out + (size_t(m) * heads + h) * head_dim)
                      : (k_out + (size_t(m) * kv_heads + h) * head_dim);

    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        const float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, sq, 0) / float(head_dim) + eps);
    __shared__ float sh[256];
    for (int i = lane; i < head_dim; i += 32) sh[i] = src[i] * inv * norm_w[i];
    __syncwarp();

    const int pairs = rope_dim >> 1;
    const int pos0 = start_pos_ptr ? *start_pos_ptr : start_pos;
    const float pos = float(pos0 + m);
    for (int i = lane; i < pairs; i += 32) {
        const float freq = powf(freq_base, -2.0f * float(i) / float(rope_dim));
        float s, c;
        sincosf(pos * freq, &s, &c);
        const float x0 = sh[i];
        const float x1 = sh[i + pairs];
        dst[i] = c * x0 - s * x1;
        dst[i + pairs] = s * x0 + c * x1;
    }
    for (int i = rope_dim + lane; i < head_dim; i += 32) dst[i] = sh[i];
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

// GQA-grouped split-context DFlash2 sliding-window attention (per_kv <= 8, head_dim == 128).
// Shares each K/V ring load across ALL per_kv query heads AND splits the context window across n_splits CTAs!
// Grid: (kv_heads, B, n_splits), Block: 128 threads (4 warps).
template <int PER_KV>
__global__ void dflash2_attn_gqa_split_kernel(const float* __restrict__ q,
                                              const __half* __restrict__ k_ring,
                                              const __half* __restrict__ v_ring,
                                              const float* __restrict__ k_blk,
                                              const float* __restrict__ v_blk,
                                              float* __restrict__ part_m,
                                              float* __restrict__ part_l,
                                              float* __restrict__ part_o,
                                              int B, int heads, int kv_heads, int head_dim,
                                              int ctx_len, int cap, int window, bool causal,
                                              const int* __restrict__ ctx_len_ptr = nullptr) {
    const int kv_head = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int n_splits = gridDim.z;
    if (kv_head >= kv_heads || t >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = 4;

    const int kv_dim = kv_heads * head_dim;
    const float scale = rsqrtf(float(head_dim));
    const int cur_ctx = ctx_len_ptr ? *ctx_len_ptr : ctx_len;
    const int pos_q = cur_ctx + t;
    const int k_begin = (window > 0 && pos_q >= window) ? (pos_q - window + 1) : 0;
    const int ctx_vis = max(0, cur_ctx - k_begin);
    const int blk_vis = causal ? (t + 1) : B;
    const int total_k = ctx_vis + blk_vis;

    const int s_begin = (total_k * sp) / n_splits;
    const int s_end = (total_k * (sp + 1)) / n_splits;

    const int h0 = kv_head * PER_KV;
    float q_reg[PER_KV][4];
    float acc[PER_KV][4];
    float m_val[PER_KV];
    float l_val[PER_KV];
    #pragma unroll
    for (int hh = 0; hh < PER_KV; ++hh) {
        const float* qh = q + (size_t(t) * heads + h0 + hh) * 128;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(qh) + lane);
        q_reg[hh][0] = qv.x * scale;
        q_reg[hh][1] = qv.y * scale;
        q_reg[hh][2] = qv.z * scale;
        q_reg[hh][3] = qv.w * scale;
        acc[hh][0] = acc[hh][1] = acc[hh][2] = acc[hh][3] = 0.0f;
        m_val[hh] = -INFINITY;
        l_val[hh] = 0.0f;
    }

    for (int idx = s_begin + warp; idx < s_end; idx += kWarps) {
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        if (idx < ctx_vis) {
            const int slot = (k_begin + idx) % cap;
            const __half2* kh2 = reinterpret_cast<const __half2*>(k_ring + size_t(slot) * kv_dim + size_t(kv_head) * 128);
            const __half2* vh2 = reinterpret_cast<const __half2*>(v_ring + size_t(slot) * kv_dim + size_t(kv_head) * 128);
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kh2) + lane);
            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(vh2) + lane);
            __half2 kh0, kh1, vh0, vh1;
            memcpy(&kh0, &ku.x, 4); memcpy(&kh1, &ku.y, 4);
            memcpy(&vh0, &vu.x, 4); memcpy(&vh1, &vu.y, 4);
            const float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
            const float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
        } else {
            const int j = idx - ctx_vis;
            const float4 kv = __ldg(reinterpret_cast<const float4*>(k_blk + (size_t(j) * kv_heads + kv_head) * 128) + lane);
            const float4 vv = __ldg(reinterpret_cast<const float4*>(v_blk + (size_t(j) * kv_heads + kv_head) * 128) + lane);
            k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
            v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
        }
        #pragma unroll
        for (int hh = 0; hh < PER_KV; ++hh) {
            float dot = q_reg[hh][0] * k0 + q_reg[hh][1] * k1 + q_reg[hh][2] * k2 + q_reg[hh][3] * k3;
            dot = warp_sum(dot);
            const float new_m = fmaxf(m_val[hh], dot);
            const float alpha = (l_val[hh] > 0.0f) ? expf(m_val[hh] - new_m) : 0.0f;
            const float p = expf(dot - new_m);
            l_val[hh] = l_val[hh] * alpha + p;
            acc[hh][0] = fmaf(p, v0, acc[hh][0] * alpha);
            acc[hh][1] = fmaf(p, v1, acc[hh][1] * alpha);
            acc[hh][2] = fmaf(p, v2, acc[hh][2] * alpha);
            acc[hh][3] = fmaf(p, v3, acc[hh][3] * alpha);
            m_val[hh] = new_m;
        }
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    #pragma unroll
    for (int hh = 0; hh < PER_KV; ++hh) {
        if (lane == 0) {
            s_m[warp] = m_val[hh];
            s_l[warp] = l_val[hh];
        }
        s_o[warp][lane * 4 + 0] = acc[hh][0];
        s_o[warp][lane * 4 + 1] = acc[hh][1];
        s_o[warp][lane * 4 + 2] = acc[hh][2];
        s_o[warp][lane * 4 + 3] = acc[hh][3];
        __syncthreads();

        const int head = h0 + hh;
        const size_t slot_idx = (size_t(t) * heads + head) * n_splits + sp;
        float gm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
        }
        float den = 0.0f;
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float f = expf(s_m[w] - gm);
                den = fmaf(s_l[w], f, den);
                num = fmaf(s_o[w][tid], f, num);
            }
        }
        part_o[slot_idx * 128 + tid] = num;
        if (tid == 0) {
            part_m[slot_idx] = gm;
            part_l[slot_idx] = den;
        }
        __syncthreads();
    }
}

__global__ void dflash2_attn_gqa_reduce_kernel(const float* __restrict__ part_m,
                                               const float* __restrict__ part_l,
                                               const float* __restrict__ part_o,
                                               float* __restrict__ out,
                                               int B, int heads, int n_splits) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const size_t base = (size_t(t) * heads + head) * n_splits;
    float gm = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base + sp] > 0.0f) gm = fmaxf(gm, part_m[base + sp]);
    }
    float den = 0.0f;
    float num = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float lv = part_l[base + sp];
        if (lv > 0.0f) {
            const float f = expf(part_m[base + sp] - gm);
            den = fmaf(lv, f, den);
            num = fmaf(part_o[(base + sp) * 128 + d], f, num);
        }
    }
    out[(size_t(t) * heads + head) * 128 + d] = (den > 0.0f) ? (num / den) : 0.0f;
}

// Fused GQA split-context attention reduction + direct NVFP4 quantization (head_dim == 128).
// Eliminates d_df_attn_out FP32 roundtrip + 5 quantize_rows_nvfp4 launches per draft step!
// Grid: B, Block: 512 (requires q_dim = heads * 128 <= 8192, heads <= 64).
__global__ void dflash2_attn_gqa_reduce_nvfp4_kernel(const float* __restrict__ part_m,
                                                     const float* __restrict__ part_l,
                                                     const float* __restrict__ part_o,
                                                     uint8_t* __restrict__ x_fp4,
                                                     uint8_t* __restrict__ x_sf,
                                                     float* __restrict__ x_outer,
                                                     int B, int heads, int n_splits) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_dim = heads * 128;
    const int n4 = q_dim >> 2;
    pdl_wait();

    float4 vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        if (i4 < n4) {
            const int head = i4 >> 5; // 32 float4s per head (128 floats)
            const int d4 = i4 & 31;
            const size_t base = (size_t(t) * heads + head) * n_splits;
            float gm = -INFINITY;
            for (int sp = 0; sp < n_splits; ++sp) {
                if (__ldg(part_l + base + sp) > 0.0f) gm = fmaxf(gm, __ldg(part_m + base + sp));
            }
            float den = 0.0f;
            float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                const float lv = __ldg(part_l + base + sp);
                if (lv > 0.0f) {
                    const float f = expf(__ldg(part_m + base + sp) - gm);
                    den = fmaf(lv, f, den);
                    const float4 ov = __ldg(reinterpret_cast<const float4*>(part_o + (base + sp) * 128) + d4);
                    n0 = fmaf(ov.x, f, n0);
                    n1 = fmaf(ov.y, f, n1);
                    n2 = fmaf(ov.z, f, n2);
                    n3 = fmaf(ov.w, f, n3);
                }
            }
            const float inv_d = (den > 0.0f) ? (1.0f / den) : 0.0f;
            const float4 v = make_float4(n0 * inv_d, n1 * inv_d, n2 * inv_d, n3 * inv_d);
            vals[u] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        } else {
            vals[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[16];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    float mx = s_wmax[lane & 15];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float outer = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) x_outer[t] = outer;

    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(t) * (q_dim >> 1));
    uint8_t* sf_row = x_sf + size_t(t) * (q_dim >> 4);

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 512 + tid;
        const bool active = (i4 < n4);
        const float4 v = vals[u];
        float bm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        if (active) {
            uint8_t sf_byte = 0;
            if (outer > 0.0f && bm > 0.0f) {
                const float sc = bm * inv_6_outer;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
                sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
            }
            if ((tid & 3) == 0) sf_row[i4 >> 2] = sf_byte;
            float sf_f32 = 0.0f;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            {
                uint32_t h2_bits = 0;
                const uint16_t pair = static_cast<uint16_t>(sf_byte);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
                sf_f32 = __low2float(*reinterpret_cast<const __half2*>(&h2_bits));
            }
#else
            sf_f32 = nvfp4::f8_e4m3_to_f32(sf_byte);
#endif
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t packed2 = 0;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
            uint16_t p0 = 0, p1 = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p0) : "f"(v.x * inv), "f"(v.y * inv));
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p1) : "f"(v.z * inv), "f"(v.w * inv));
            packed2 = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
#else
            const uint8_t b0 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.x * inv) | (nvfp4::encode_e2m1_rn(v.y * inv) << 4));
            const uint8_t b1 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.z * inv) | (nvfp4::encode_e2m1_rn(v.w * inv) << 4));
            packed2 = static_cast<uint16_t>(b0 | (uint16_t(b1) << 8));
#endif
            fp4_u16[i4] = packed2;
        }
    }
    pdl_trigger();
}

struct SelectorStepOut {
    int token;
    float confidence;
    int cand_ids[16];
    double cand_probs[16];
};

// DFlash2 conditional lattice walk over top-K (<=16) candidates for rows 0..n_draft-1.
// Launches 1 block of 16 warps (512 threads): warp k scores candidate k against `prev` and `gate[r]`.
// Preloads p_row * gate[r] once into SMEM (up to rank=2048) via warp-vectorized Q8_0 unpack,
// parallelizes softmax + token-id rank sort across warp 0, and selectively prefetches top-2 pred_w rows.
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
                                     const double* __restrict__ temperature_ptr = nullptr,
                                     int prefetch_pred_mode = 0) {
    const int tid = threadIdx.x;
    const int k = tid >> 5;   // 0..15
    const int lane = tid & 31;

    __shared__ int s_prev;
    __shared__ int s_ids[16];
    __shared__ float s_scores[16];
    __shared__ double s_probs[16];
    __shared__ int s_order[16];
    __shared__ float s_pg[2048];

    pdl_wait();
    const int init_prev = anchor_token_ptr ? *anchor_token_ptr : anchor_token;
    if (tid == 0) s_prev = init_prev;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Prefetch succ_w rows for all candidates, plus pred_w for anchor and either top-2 (mode 1) or all (mode 2).
    if (prefetch_pred_mode > 0 && k == 0 && init_prev >= 0) {
        const uint8_t* a_row = pred_w + size_t(init_prev) * pred_rb;
        for (size_t off = size_t(lane) * 128; off < pred_rb; off += 32 * 128) {
            const uint8_t* p = a_row + off;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
        }
    }
    if (k < top_k) {
        for (int rr = 0; rr < n_draft; ++rr) {
            const int cid = top20_rows[rr * top20_stride + k].id;
            if (cid >= 0) {
                const uint8_t* s_row = succ_w + size_t(cid) * succ_rb;
                for (size_t off = size_t(lane) * 128; off < succ_rb; off += 32 * 128) {
                    const uint8_t* p = s_row + off;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
                }
                if (rr + 1 < n_draft && ((prefetch_pred_mode == 1 && k < 2) || prefetch_pred_mode >= 2)) {
                    const uint8_t* pr_row = pred_w + size_t(cid) * pred_rb;
                    for (size_t off = size_t(lane) * 128; off < pred_rb; off += 32 * 128) {
                        const uint8_t* p = pr_row + off;
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
                    }
                }
            }
        }
    }
#else
    (void)prefetch_pred_mode;
#endif
    __syncthreads();

    const bool use_smem_pg = (rank <= 2048);
    for (int r = 0; r < n_draft; ++r) {
        const int prev = s_prev;
        const uint8_t* p_row = pred_w + size_t(prev) * pred_rb;
        const float* g_row = gates + size_t(r) * rank;
        if (use_smem_pg) {
            if constexpr (Q == QUANT_Q8_0) {
                if ((rank & 31) == 0) {
                    const int nblk = rank >> 5;
                    for (int b = k; b < nblk; b += 16) {
                        const uint8_t* pblk = p_row + size_t(b) * 34;
                        float dp = 0.0f;
                        if (lane == 0) dp = load_f16_u8(pblk);
                        dp = __shfl_sync(0xffffffffu, dp, 0);
                        const int j = (b << 5) + lane;
                        s_pg[j] = dp * static_cast<float>(static_cast<int8_t>(pblk[2 + lane])) * g_row[j];
                    }
                } else {
                    for (int j = tid; j < rank; j += 512) {
                        s_pg[j] = unpack_elem<Q>(p_row, j) * g_row[j];
                    }
                }
            } else {
                for (int j = tid; j < rank; j += 512) {
                    s_pg[j] = unpack_elem<Q>(p_row, j) * g_row[j];
                }
            }
            __syncthreads();
        }

        const RankedLogit cand = (k < top_k) ? top20_rows[r * top20_stride + k] : RankedLogit{-1, -INFINITY};
        if (k < top_k && lane == 0) s_ids[k] = cand.id;

        float score = -INFINITY;
        if (k < top_k && cand.id >= 0) {
            const uint8_t* s_row = succ_w + size_t(cand.id) * succ_rb;
            float edge = 0.0f;
            if constexpr (Q == QUANT_Q8_0) {
                if ((rank & 31) == 0) {
                    const int nblk = rank >> 5;
                    for (int b = 0; b < nblk; ++b) {
                        const uint8_t* sblk = s_row + size_t(b) * 34;
                        float ds = 0.0f;
                        if (lane == 0) ds = load_f16_u8(sblk);
                        ds = __shfl_sync(0xffffffffu, ds, 0);
                        const int j = (b << 5) + lane;
                        const float pg = use_smem_pg ? s_pg[j] : (unpack_elem<Q>(p_row, j) * g_row[j]);
                        edge = fmaf(pg * ds, static_cast<float>(static_cast<int8_t>(sblk[2 + lane])), edge);
                    }
                } else {
                    for (int j = lane; j < rank; j += 32) {
                        const float pg = use_smem_pg ? s_pg[j] : (unpack_elem<Q>(p_row, j) * g_row[j]);
                        edge = fmaf(pg, unpack_elem<Q>(s_row, j), edge);
                    }
                }
            } else {
                for (int j = lane; j < rank; j += 32) {
                    const float pg = use_smem_pg ? s_pg[j] : (unpack_elem<Q>(p_row, j) * g_row[j]);
                    edge = fmaf(pg, unpack_elem<Q>(s_row, j), edge);
                }
            }
            edge = warp_sum(edge);
            float unary = cand.score * logit_scale;
            if (softcap > 0.0f && !softcap_post) unary = softcap * tanhf(unary / softcap);
            score = unary + edge;
            if (softcap > 0.0f && softcap_post) score = softcap * tanhf(score / softcap);
        }
        if (k < top_k && lane == 0) s_scores[k] = score;
        __syncthreads();

        // Warp 0 computes best index + parallel softmax probabilities + parallel exact token-id rank sort.
        if (k == 0) {
            float my_sc = (lane < top_k) ? s_scores[lane] : -INFINITY;
            int my_id = (lane < top_k) ? s_ids[lane] : 0x7fffffff;
            int my_idx = lane;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
                const int oid = __shfl_xor_sync(0xffffffffu, my_id, off);
                const int oidx = __shfl_xor_sync(0xffffffffu, my_idx, off);
                if (osc > my_sc || (osc == my_sc && oid < my_id)) {
                    my_sc = osc;
                    my_id = oid;
                    my_idx = oidx;
                }
            }
            const int best = __shfl_sync(0xffffffffu, my_idx, 0);
            const float smax_f = __shfl_sync(0xffffffffu, my_sc, 0);
            const double cur_temp = temperature_ptr ? *temperature_ptr : temperature;

            if (cur_temp > 0.0 && uniforms != nullptr) {
                const float inv_t = 1.0f / static_cast<float>(cur_temp);
                const float pf = (lane < top_k) ? expf((s_scores[lane] - smax_f) * inv_t) : 0.0f;
                float sumf = pf;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sumf += __shfl_xor_sync(0xffffffffu, sumf, off);
                }
                sumf = __shfl_sync(0xffffffffu, sumf, 0);
                const double p = (lane < top_k && sumf > 0.0f) ? double(pf / sumf) : 0.0;
                if (lane < 16) s_probs[lane] = p;
                // Parallel rank sort by token id (stable on tie by original index), matching llama.cpp DFlash2.
                if (lane < top_k) {
                    const int id_l = s_ids[lane];
                    int rpos = 0;
                    for (int j = 0; j < top_k; ++j) {
                        const int id_j = s_ids[j];
                        if (id_j < id_l || (id_j == id_l && j < lane)) ++rpos;
                    }
                    s_order[rpos] = lane;
                }
                __syncwarp();

                if (lane == 0) {
                    double u = uniforms[r];
                    int picked = best;
                    for (int idx = 0; idx < top_k; ++idx) {
                        const int i = s_order[idx];
                        u -= s_probs[i];
                        if (u < 0.0) {
                            picked = i;
                            break;
                        }
                    }
                    out[r].token = s_ids[picked];
                    out[r].confidence = static_cast<float>(s_probs[best]);
                    s_prev = s_ids[picked];
                }
                if (lane < 16) {
                    out[r].cand_ids[lane] = (lane < top_k) ? s_ids[lane] : -1;
                    out[r].cand_probs[lane] = (lane < top_k) ? s_probs[lane] : 0.0;
                }
            } else {
                const float ex = (lane < top_k) ? expf(s_scores[lane] - smax_f) : 0.0f;
                float sum = ex;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                if (lane == 0) {
                    out[r].token = s_ids[best];
                    out[r].confidence = confidence ? inv_sum : 1.0f;
                    s_prev = s_ids[best];
                }
                if (lane < 16) {
                    out[r].cand_ids[lane] = (lane < top_k) ? s_ids[lane] : -1;
                    out[r].cand_probs[lane] = (lane < top_k) ? double(ex * inv_sum) : 0.0;
                }
            }
        }
        __syncthreads();
    }
}

} // namespace dflash2_k
} // namespace qwen4
