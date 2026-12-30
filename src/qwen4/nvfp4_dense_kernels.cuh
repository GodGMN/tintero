#pragma once

// Native Blackwell sm_120a NVFP4 dense, Hyper-Connection, shared-expert, and prefill kernels.
//
// Key architectural wins over Q8_0 on RTX 5090 (sm_120a):
//   - Cuts dense + HC + shared-expert DRAM traffic by 47% (1,857 MB -> 994 MB per step).
//   - Per-row NVFP4 activation scale (x_outer[tok]) eliminates ALL FP32 FMAs from the inner
//     K-loop of every m16n8k64 Tensor Core kernel (pure hardware UE4M3 block-scaled MMA).
//   - Zero weight shared memory (planar NVFP4 is 4-byte aligned per k64 tile) -> maximum SM
//     occupancy and direct-register __ldg streaming into mma.sync.m16n8k64.
//   - Full 170-SM occupancy at M=1 (256-CTA hc_up_reduce, __hfma2 SIMD dot16) and M=2..8 (split-K).

#include "nvfp4.cuh"
#include "nvfp4_moe_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwen4::nvfp4_dense {

// ============================================================================
// 0. Fast FP16x2 (__hfma2) E2M1 dot16 helper for M=1 bandwidth-bound GEMV
// ============================================================================
__device__ __forceinline__ float dot16_e2m1_h2(uint32_t w_lo, uint32_t w_hi, const float* __restrict__ xp) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    nvfp4_k::decode_e2m1x8(w_lo, h0, h1, h2, h3);
    nvfp4_k::decode_e2m1x8(w_hi, h4, h5, h6, h7);
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
    const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
    const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
    __half2 a0 = __hmul2(h0, __floats2half2_rn(x0.x, x0.y));
    __half2 a1 = __hmul2(h1, __floats2half2_rn(x0.z, x0.w));
    a0 = __hfma2(h2, __floats2half2_rn(x1.x, x1.y), a0);
    a1 = __hfma2(h3, __floats2half2_rn(x1.z, x1.w), a1);
    a0 = __hfma2(h4, __floats2half2_rn(x2.x, x2.y), a0);
    a1 = __hfma2(h5, __floats2half2_rn(x2.z, x2.w), a1);
    a0 = __hfma2(h6, __floats2half2_rn(x3.x, x3.y), a0);
    a1 = __hfma2(h7, __floats2half2_rn(x3.z, x3.w), a1);
    const float2 s = __half22float2(__hadd2(a0, a1));
    return s.x + s.y;
}

#ifdef QWEN4_HAS_SM120A_FP4
// Pure hardware-accumulating Blackwell m16n8k64 FP4 MMA (zero inner-loop FP32 FMAs!).
__device__ __forceinline__ void mma_m16n8k64_acc(
    float (&sum)[4],
    uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t w_scales,
    uint32_t xq0, uint32_t xq1, uint32_t x_scales) {
    const uint16_t zero = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(xq0), "r"(xq1),
          "r"(w_scales), "r"(x_scales), "h"(zero));
}

__device__ __forceinline__ uint32_t sanitize_ue4m3x4(uint32_t raw_sf) {
    return (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
}
#endif

// ============================================================================
// 1. M=1 NVFP4 Dense GEMV (full SM saturation, vectorized uint4 + __hfma2)
// Grid: ((N + ROWS - 1) / ROWS), Block: (32, ROWS). Requires K % 256 == 0.
// ============================================================================
template <int ROWS>
__global__ void gemv_nvfp4_m1_kernel(const uint8_t* __restrict__ w_slab,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int K, int N) {
    const int row = blockIdx.x * ROWS + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(N, K);
    const uint8_t* w_fp4 = w_slab + size_t(row) * fp4_rb;
    const uint8_t* w_sf  = w_slab + sf_off + size_t(row) * sf_rb;
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + meta_off);

    float sum = 0.0f;
    if ((K & 1023) == 0) {
        const int n1024 = K >> 10;
        for (int g = 0; g < n1024; ++g) {
            const int b0 = (g << 6) + (lane << 1);
            const uint4 ww = __ldg(reinterpret_cast<const uint4*>(w_fp4 + size_t(b0) * 8));
            const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(w_sf + b0));
            float sf0, sf1;
            nvfp4_k::decode_f8_e4m3x2(s2, sf0, sf1);
            const float* xp0 = x + size_t(b0) * 16;
            sum = fmaf(dot16_e2m1_h2(ww.x, ww.y, xp0), sf0, sum);
            sum = fmaf(dot16_e2m1_h2(ww.z, ww.w, xp0 + 16), sf1, sum);
        }
    } else if ((K & 511) == 0) {
        const int n512 = K >> 9;
        for (int g = 0; g < n512; ++g) {
            const int b = (g << 5) + lane;
            const uint2 ww = __ldg(reinterpret_cast<const uint2*>(w_fp4 + size_t(b) * 8));
            const float sf = nvfp4_k::decode_f8_e4m3_one(__ldg(w_sf + b));
            sum = fmaf(dot16_e2m1_h2(ww.x, ww.y, x + size_t(b) * 16), sf, sum);
        }
    } else {
        const int nb = K >> 4;
        for (int b = lane; b < nb; b += 32) {
            const uint2 ww = __ldg(reinterpret_cast<const uint2*>(w_fp4 + size_t(b) * 8));
            const float sf = nvfp4_k::decode_f8_e4m3_one(__ldg(w_sf + b));
            sum = fmaf(dot16_e2m1_h2(ww.x, ww.y, x + size_t(b) * 16), sf, sum);
        }
    }
    const float v = nvfp4_k::warp_reduce_sum(sum) * w_s2;
    if (lane == 0) y[row] = v;
}

inline void launch_gemv_nvfp4_m1(const uint8_t* w_slab, const float* x, float* y, int K, int N, cudaStream_t s) {
    if (N >= 2048) {
        gemv_nvfp4_m1_kernel<4><<<(N + 3) / 4, dim3(32, 4), 0, s>>>(w_slab, x, y, K, N);
    } else {
        gemv_nvfp4_m1_kernel<2><<<(N + 1) / 2, dim3(32, 2), 0, s>>>(w_slab, x, y, K, N);
    }
}

// ============================================================================
// 3. M=1 Fused NVFP4 Hyper-Connections & Shared-Expert Gate+Up+SwiGLU
// ============================================================================
// hc_down_nvfp4_m1: Grid (down_rows), Block (32, 8). Requires K % 1024 == 0 (e.g. K=8192).
__global__ void hc_down_nvfp4_m1_kernel(const uint8_t* __restrict__ w_slab,
                                        const float* __restrict__ x,
                                        float* __restrict__ low,
                                        float* __restrict__ scatter,
                                        int K, int rank, int streams, int down_rows) {
    const int row = blockIdx.x;
    if (row >= down_rows) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(down_rows, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(down_rows, K);
    const uint8_t* w_fp4 = w_slab + size_t(row) * fp4_rb;
    const uint8_t* w_sf  = w_slab + sf_off + size_t(row) * sf_rb;

    float sum = 0.0f;
    const int n1024 = K >> 10;
    for (int g = warp; g < n1024; g += 8) {
        const int b0 = (g << 6) + (lane << 1);
        const uint4 ww = __ldg(reinterpret_cast<const uint4*>(w_fp4 + size_t(b0) * 8));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(w_sf + b0));
        float sf0, sf1;
        nvfp4_k::decode_f8_e4m3x2(s2, sf0, sf1);
        const float* xp0 = x + size_t(b0) * 16;
        sum = fmaf(dot16_e2m1_h2(ww.x, ww.y, xp0), sf0, sum);
        sum = fmaf(dot16_e2m1_h2(ww.z, ww.w, xp0 + 16), sf1, sum);
    }
    sum = nvfp4_k::warp_reduce_sum(sum);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v += sm[i];
        const float w_s2 = *reinterpret_cast<const float*>(w_slab + meta_off);
        const float vm = (v * w_s2) * (1.0f / float(streams));
        if (row < rank) {
            low[row] = vm * nvfp4_k::sigmoid_f(vm);
        } else {
            scatter[row - rank] = 2.0f * nvfp4_k::sigmoid_f(vm);
        }
    }
}

// hc_up_reduce_nvfp4_m1: Grid (width / 8 = 256 CTAs!), Block (32, 8).
// Saturates all 170 SMs on RTX 5090 (vs 64 CTAs in Q8_0!). Specialized for rank == 256, streams == 4.
__global__ void hc_up_reduce_nvfp4_m1_kernel(const uint8_t* __restrict__ w_slab,
                                             const float* __restrict__ d_low,
                                             const float* __restrict__ normalized,
                                             float* __restrict__ hidden,
                                             int width) {
    __shared__ float s_low[256];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    s_low[tid] = __ldg(d_low + tid);
    __syncthreads();

    const int i = blockIdx.x * 8 + threadIdx.y;
    if (i >= width) return;
    const int lane = threadIdx.x; // 0..31 -> half = lane >> 4 (0 or 1 stream), b = lane & 15 (16 blocks of 16)
    const int half = lane >> 4;
    const int b = lane & 15;
    const int tot_rows = 4 * width;
    const size_t fp4_rb = 128; // 256 / 2
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const size_t sf_rb  = 16;  // 256 / 16
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));

    // Process 2 streams simultaneously per warp (lanes 0..15 = st_even, lanes 16..31 = st_odd).
    float out_sum = 0.0f;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int st = pair * 2 + half;
        const int r = st * width + i;
        const uint2 ww = __ldg(reinterpret_cast<const uint2*>(w_slab + size_t(r) * fp4_rb + size_t(b) * 8));
        const float sf = nvfp4_k::decode_f8_e4m3_one(__ldg(w_slab + sf_off + size_t(r) * sf_rb + b));
        float acc = dot16_e2m1_h2(ww.x, ww.y, &s_low[b * 16]) * sf;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        const float g0 = __shfl_sync(0xffffffffu, acc, 0) * w_s2;
        const float g1 = __shfl_sync(0xffffffffu, acc, 16) * w_s2;
        if (lane == 0) {
            out_sum = fmaf(__ldg(normalized + size_t(pair * 2) * width + i), nvfp4_k::sigmoid_f(g0), out_sum);
            out_sum = fmaf(__ldg(normalized + size_t(pair * 2 + 1) * width + i), nvfp4_k::sigmoid_f(g1), out_sum);
        }
    }
    if (lane == 0) hidden[i] = out_sum * 0.25f;
}

// M=1 Fused Shared-Expert Gate + Up + SwiGLU (NVFP4 planar slabs).
// Grid: ((ff_dim + 1) / 2), Block: (32, 2). Requires K % 512 == 0.
__global__ void shexp_fused_gate_up_nvfp4_m1_kernel(const uint8_t* __restrict__ g_slab,
                                                    const uint8_t* __restrict__ u_slab,
                                                    const float* __restrict__ hidden,
                                                    float* __restrict__ out,
                                                    int K, int ff_dim) {
    const int row = blockIdx.x * 2 + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4 = g_slab + size_t(row) * fp4_rb;
    const uint8_t* g_sf  = g_slab + sf_off + size_t(row) * sf_rb;
    const uint8_t* u_fp4 = u_slab + size_t(row) * fp4_rb;
    const uint8_t* u_sf  = u_slab + sf_off + size_t(row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    float sg = 0.0f, su = 0.0f;
    if ((K & 1023) == 0) {
        const int n1024 = K >> 10;
        for (int g = 0; g < n1024; ++g) {
            const int b0 = (g << 6) + (lane << 1);
            const uint4 gw = __ldg(reinterpret_cast<const uint4*>(g_fp4 + size_t(b0) * 8));
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(u_fp4 + size_t(b0) * 8));
            const uint16_t gs2 = __ldg(reinterpret_cast<const uint16_t*>(g_sf + b0));
            const uint16_t us2 = __ldg(reinterpret_cast<const uint16_t*>(u_sf + b0));
            float gs0, gs1, us0, us1;
            nvfp4_k::decode_f8_e4m3x2(gs2, gs0, gs1);
            nvfp4_k::decode_f8_e4m3x2(us2, us0, us1);
            const float* xp0 = hidden + size_t(b0) * 16;
            sg = fmaf(dot16_e2m1_h2(gw.x, gw.y, xp0), gs0, sg);
            sg = fmaf(dot16_e2m1_h2(gw.z, gw.w, xp0 + 16), gs1, sg);
            su = fmaf(dot16_e2m1_h2(uw.x, uw.y, xp0), us0, su);
            su = fmaf(dot16_e2m1_h2(uw.z, uw.w, xp0 + 16), us1, su);
        }
    } else {
        const int n512 = K >> 9;
        for (int g = 0; g < n512; ++g) {
            const int b = (g << 5) + lane;
            const uint2 gw = __ldg(reinterpret_cast<const uint2*>(g_fp4 + size_t(b) * 8));
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(u_fp4 + size_t(b) * 8));
            const float gs = nvfp4_k::decode_f8_e4m3_one(__ldg(g_sf + b));
            const float us = nvfp4_k::decode_f8_e4m3_one(__ldg(u_sf + b));
            const float* xp = hidden + size_t(b) * 16;
            sg = fmaf(dot16_e2m1_h2(gw.x, gw.y, xp), gs, sg);
            su = fmaf(dot16_e2m1_h2(uw.x, uw.y, xp), us, su);
        }
    }
    const float gv = nvfp4_k::warp_reduce_sum(sg) * g_s2;
    const float uv = nvfp4_k::warp_reduce_sum(su) * u_s2;
    if (lane == 0) out[row] = (gv * nvfp4_k::sigmoid_f(gv)) * uv;
}

// ============================================================================
// 4. M=2..8 Direct-Register Blackwell m16n8k64 NVFP4 Dense GEMM (ZERO weight SMEM!)
// Grid: ((N + 15) / 16, split_k), Block: (32, KWARPS). Requires K % 256 == 0.
// ============================================================================
template <int NT, bool SplitK>
__device__ __forceinline__ void emit_nvfp4_quad(float* __restrict__ y, int N, int r0, int r1,
                                                int col0, int col1, float v0, float v1, float v2, float v3) {
    if constexpr (SplitK) {
        if (r0 < N) {
            if (col0 < NT) atomicAdd(&y[size_t(col0) * N + r0], v0);
            if (col1 < NT) atomicAdd(&y[size_t(col1) * N + r0], v1);
        }
        if (r1 < N) {
            if (col0 < NT) atomicAdd(&y[size_t(col0) * N + r1], v2);
            if (col1 < NT) atomicAdd(&y[size_t(col1) * N + r1], v3);
        }
    } else {
        if (r0 < N) {
            if (col0 < NT) y[size_t(col0) * N + r0] = v0;
            if (col1 < NT) y[size_t(col1) * N + r0] = v1;
        }
        if (r1 < N) {
            if (col0 < NT) y[size_t(col0) * N + r1] = v2;
            if (col1 < NT) y[size_t(col1) * N + r1] = v3;
        }
    }
}

template <int NT, int KWARPS, bool SplitK>
__global__ void gemm_nvfp4_mma_small_kernel(const uint8_t* __restrict__ w_slab,
                                            const uint8_t* __restrict__ x_fp4,
                                            const uint8_t* __restrict__ x_sf,
                                            const float* __restrict__ x_outer,
                                            float* __restrict__ y,
                                            int K, int N) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(NT >= 2 && NT <= 8);
    static_assert(KWARPS == 1 || KWARPS == 2 || KWARPS == 4);
    const int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2; // 0..7
    const int tid = lane & 3;    // 0..3
    const int n64 = K >> 6;

    const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;
    const int split_n  = SplitK ? static_cast<int>(gridDim.y) : 1;
    const int k_begin = (split_id * n64) / split_n;
    const int k_end   = ((split_id + 1) * n64) / split_n;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const int r0 = row0 + group;
    const int r1 = r0 + 8;
    const int r0_c = min(r0, N - 1);
    const int r1_c = min(r1, N - 1);
    const uint8_t* a_fp4 = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4 = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < NT) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb + 4 * tid;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    float sum[4] = {};
    #pragma unroll 4
    for (int k64 = k_begin + warp; k64 < k_end; k64 += KWARPS) {
        const size_t off32 = size_t(k64) * 32;
        const size_t off4  = size_t(k64) * 4;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
        const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
        const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32));
        const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16));
        const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_self + off4));
        mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const float sc0 = w_s2 * ((col0 < NT) ? __ldg(x_outer + col0) : 0.0f);
    const float sc1 = w_s2 * ((col1 < NT) ? __ldg(x_outer + col1) : 0.0f);

    __shared__ float s_red[KWARPS > 1 ? KWARPS : 1][16][8];
    if constexpr (KWARPS == 1) {
        emit_nvfp4_quad<NT, SplitK>(y, N, r0, r1, col0, col1,
                                    sum[0] * sc0, sum[1] * sc1, sum[2] * sc0, sum[3] * sc1);
    } else {
        s_red[warp][group][col0] = sum[0];
        s_red[warp][group][col1] = sum[1];
        s_red[warp][group + 8][col0] = sum[2];
        s_red[warp][group + 8][col1] = sum[3];
        __syncthreads();
        if (warp == 0) {
            float v0 = s_red[0][group][col0], v1 = s_red[0][group][col1];
            float v2 = s_red[0][group + 8][col0], v3 = s_red[0][group + 8][col1];
            #pragma unroll
            for (int kw = 1; kw < KWARPS; ++kw) {
                v0 += s_red[kw][group][col0];
                v1 += s_red[kw][group][col1];
                v2 += s_red[kw][group + 8][col0];
                v3 += s_red[kw][group + 8][col1];
            }
            emit_nvfp4_quad<NT, SplitK>(y, N, r0, r1, col0, col1,
                                        v0 * sc0, v1 * sc1, v2 * sc0, v3 * sc1);
        }
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)K; (void)N;
#endif
}

template <int NT>
inline void launch_nvfp4_mma_small_nt(const uint8_t* w_slab,
                                      const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                      float* y, int K, int N, cudaStream_t s) {
    const int row_tiles = (N + 15) / 16;
    const int n64 = K >> 6;
    int split_k = 1;
    if (row_tiles < 512 && n64 >= 2) {
        const int want = (512 + row_tiles - 1) / row_tiles;
        if (want >= 16 && n64 >= 16) split_k = 16;
        else if (want >= 8 && n64 >= 8) split_k = 8;
        else if (want >= 4 && n64 >= 4) split_k = 4;
        else if (want >= 2 && n64 >= 2) split_k = 2;
    }
    const int n64_per_split = n64 / split_k;
    int kwarps = 1;
    if (N >= 65536) {
        kwarps = (n64_per_split >= 2) ? 2 : 1;
    } else if (n64_per_split >= 4) {
        kwarps = 4;
    } else if (n64_per_split >= 2) {
        kwarps = 2;
    }
    if (split_k > 1) {
        cudaMemsetAsync(y, 0, size_t(NT) * N * sizeof(float), s);
        const dim3 grid(row_tiles, split_k);
        if (kwarps == 4) {
            gemm_nvfp4_mma_small_kernel<NT, 4, true><<<grid, dim3(32, 4), 0, s>>>(w_slab, x_fp4, x_sf, x_outer, y, K, N);
        } else if (kwarps == 2) {
            gemm_nvfp4_mma_small_kernel<NT, 2, true><<<grid, dim3(32, 2), 0, s>>>(w_slab, x_fp4, x_sf, x_outer, y, K, N);
        } else {
            gemm_nvfp4_mma_small_kernel<NT, 1, true><<<grid, dim3(32, 1), 0, s>>>(w_slab, x_fp4, x_sf, x_outer, y, K, N);
        }
    } else {
        if (kwarps == 4) {
            gemm_nvfp4_mma_small_kernel<NT, 4, false><<<row_tiles, dim3(32, 4), 0, s>>>(w_slab, x_fp4, x_sf, x_outer, y, K, N);
        } else if (kwarps == 2) {
            gemm_nvfp4_mma_small_kernel<NT, 2, false><<<row_tiles, dim3(32, 2), 0, s>>>(w_slab, x_fp4, x_sf, x_outer, y, K, N);
        } else {
            gemm_nvfp4_mma_small_kernel<NT, 1, false><<<row_tiles, dim3(32, 1), 0, s>>>(w_slab, x_fp4, x_sf, x_outer, y, K, N);
        }
    }
}

inline void launch_nvfp4_mma_small(const uint8_t* w_slab,
                                   const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                   float* y, int M, int K, int N, cudaStream_t s) {
    switch (M) {
        case 2: launch_nvfp4_mma_small_nt<2>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
        case 3: launch_nvfp4_mma_small_nt<3>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
        case 4: launch_nvfp4_mma_small_nt<4>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
        case 5: launch_nvfp4_mma_small_nt<5>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
        case 6: launch_nvfp4_mma_small_nt<6>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
        case 7: launch_nvfp4_mma_small_nt<7>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
        default: launch_nvfp4_mma_small_nt<8>(w_slab, x_fp4, x_sf, x_outer, y, K, N, s); break;
    }
}

// ============================================================================
// 5. M=2..8 Fused NVFP4 HC Down Act + HC Up Reduce (128 CTAs x 4 warps, ZERO weight SMEM!)
// ============================================================================
__global__ void hc_down_nvfp4_act_kernel(const float* __restrict__ raw, float* __restrict__ low,
                                         float* __restrict__ scatter, int M, int rank, int streams, int down_rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * down_rows;
    if (idx >= total) return;
    const int m = idx / down_rows;
    const int r = idx - m * down_rows;
    const float vm = raw[idx] * (1.0f / float(streams));
    if (r < rank) low[size_t(m) * rank + r] = vm * nvfp4_k::sigmoid_f(vm);
    else scatter[size_t(m) * streams + (r - rank)] = 2.0f * nvfp4_k::sigmoid_f(vm);
}

inline void launch_hc_down_nvfp4_mma(const uint8_t* w_slab,
                                     const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                     float* tmp_raw, float* low, float* scatter,
                                     int M, int K, int rank, int streams, int down_rows, cudaStream_t s) {
    launch_nvfp4_mma_small(w_slab, x_fp4, x_sf, x_outer, tmp_raw, M, K, down_rows, s);
    const int total = M * down_rows;
    hc_down_nvfp4_act_kernel<<<(total + 255) / 256, 256, 0, s>>>(tmp_raw, low, scatter, M, rank, streams, down_rows);
}

// hc_up_reduce_nvfp4_mma_kernel: Grid (width / 16 = 128 CTAs), Block (32, 4) = 1 warp per stream!
// Quantizes d_low[NT][256] directly into 1.2 KiB SMEM, runs 4 direct-register m16n8k64 MMAs per warp,
// reduces all 4 streams and writes hidden[NT][width]. Total SMEM = 3.3 KiB (vs 41.1 KiB in Q8_0!).
template <int NT>
__global__ void hc_up_reduce_nvfp4_mma_kernel(const uint8_t* __restrict__ w_slab,
                                              const float* __restrict__ d_low,
                                              const float* __restrict__ normalized,
                                              float* __restrict__ hidden,
                                              int width) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(NT >= 2 && NT <= 8);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..3 == stream index!
    const int group = lane >> 2;  // 0..7
    const int tid = lane & 3;     // 0..3
    const int col_base = blockIdx.x * 16;

    __shared__ uint8_t s_low_fp4[NT][128];
    __shared__ uint8_t s_low_sf[NT][16];
    __shared__ float s_low_outer[NT];
    __shared__ float s_h[4][NT][16];

    // Step 1: 4 warps cooperatively quantize d_low[NT][256] (each warp handles tokens warp, warp+4).
    for (int t = warp; t < NT; t += 4) {
        const float* lrow = d_low + size_t(t) * 256;
        // 32 lanes x 8 floats = 256 elements (4 float2s per lane; 8 lanes per 16-elem block!).
        float amax = 0.0f;
        float2 vals[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int b = p * 4 + (lane >> 3);
            const int q_lane = lane & 7;
            vals[p] = __ldg(reinterpret_cast<const float2*>(lrow + (b << 4) + (q_lane << 1)));
            amax = fmaxf(amax, fmaxf(fabsf(vals[p].x), fabsf(vals[p].y)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float outer = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (lane == 0) s_low_outer[t] = outer;
        const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int b = p * 4 + (lane >> 3);
            const int q_lane = lane & 7;
            float bm = fmaxf(fabsf(vals[p].x), fabsf(vals[p].y));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            uint8_t sf_byte = 0;
            if (outer > 0.0f && bm > 0.0f) {
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
            }
            if (q_lane == 0) s_low_sf[t][b] = sf_byte;
            const float sf_f32 = nvfp4_k::decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(vals[p].x * inv), "f"(vals[p].y * inv));
            s_low_fp4[t][(b << 3) + q_lane] = static_cast<uint8_t>(pair & 0xFFu);
        }
    }
    __syncthreads();

    // Step 2: Each warp computes 16 output cols x NT tokens for its stream (K=256 = 4 m16n8k64 ops!).
    const int tot_rows = 4 * width;
    const size_t fp4_rb = 128;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const size_t sf_rb  = 16;
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));

    const int r0 = warp * width + col_base + group;
    const int r1 = r0 + 8;
    const uint8_t* a_fp4 = w_slab + size_t(r0) * fp4_rb;
    const uint8_t* b_fp4 = w_slab + size_t(r1) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1 : r0) * sf_rb;
    const int tok_self = (group < NT) ? group : 0;

    float sum[4] = {};
    #pragma unroll
    for (int k64 = 0; k64 < 4; ++k64) {
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + k64 * 32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + k64 * 32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + k64 * 32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + k64 * 32 + 16 + 4 * tid));
        const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + k64 * 4)));
        const uint32_t xq0 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][k64 * 32 + 4 * tid]);
        const uint32_t xq1 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][k64 * 32 + 16 + 4 * tid]);
        const uint32_t x_scales = *reinterpret_cast<const uint32_t*>(&s_low_sf[tok_self][k64 * 4]);
        mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    if (col0 < NT) {
        const float sc0 = w_s2 * s_low_outer[col0];
        s_h[warp][col0][group]     = sum[0] * sc0;
        s_h[warp][col0][group + 8] = sum[2] * sc0;
    }
    if (col1 < NT) {
        const float sc1 = w_s2 * s_low_outer[col1];
        s_h[warp][col1][group]     = sum[1] * sc1;
        s_h[warp][col1][group + 8] = sum[3] * sc1;
    }
    __syncthreads();

    // Step 3: Reduce all 4 streams coalesced (128 threads cover NT * 16 <= 128 outputs in 1 step!).
    const int flat = warp * 32 + lane;
    if (flat < NT * 16) {
        const int t = flat >> 4;
        const int loc = flat & 15;
        float h = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float x = __ldg(normalized + (size_t(t) * 4 + st) * width + col_base + loc);
            h = fmaf(x, nvfp4_k::sigmoid_f(s_h[st][t][loc]), h);
        }
        hidden[size_t(t) * width + col_base + loc] = h * 0.25f;
    }
#else
    (void)w_slab; (void)d_low; (void)normalized; (void)hidden; (void)width;
#endif
}

inline void launch_hc_up_reduce_nvfp4_mma_small(const uint8_t* w_slab, const float* d_low,
                                                const float* normalized, float* hidden,
                                                int M, int width, cudaStream_t s) {
    const int blocks = width / 16;
    switch (M) {
        case 2: hc_up_reduce_nvfp4_mma_kernel<2><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
        case 3: hc_up_reduce_nvfp4_mma_kernel<3><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
        case 4: hc_up_reduce_nvfp4_mma_kernel<4><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
        case 5: hc_up_reduce_nvfp4_mma_kernel<5><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
        case 6: hc_up_reduce_nvfp4_mma_kernel<6><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
        case 7: hc_up_reduce_nvfp4_mma_kernel<7><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
        default: hc_up_reduce_nvfp4_mma_kernel<8><<<blocks, dim3(32, 4), 0, s>>>(w_slab, d_low, normalized, hidden, width); break;
    }
}

// ============================================================================
// 6. M=2..8 Fused Shared-Expert Gate+Up+SwiGLU NVFP4 MMA (8 gate + 8 up in ONE m16n8k64!)
// Grid: ((ff_dim + 7) / 8), Block: (32, 4). ZERO weight SMEM!
// ============================================================================
template <int NT>
__global__ void shexp_fused_gate_up_nvfp4_mma_kernel(const uint8_t* __restrict__ g_slab,
                                                     const uint8_t* __restrict__ u_slab,
                                                     const uint8_t* __restrict__ x_fp4,
                                                     const uint8_t* __restrict__ x_sf,
                                                     const float* __restrict__ x_outer,
                                                     float* __restrict__ out,
                                                     int K, int ff_dim) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(NT >= 2 && NT <= 8);
    const int row_base = blockIdx.x * 8;
    if (row_base >= ff_dim) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..3
    const int group = lane >> 2;  // 0..7
    const int tid = lane & 3;
    const int row = row_base + group;
    const int row_c = min(row, ff_dim - 1);
    const int n64 = K >> 6;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    const uint8_t* g_fp4 = g_slab + size_t(row_c) * fp4_rb;
    const uint8_t* u_fp4 = u_slab + size_t(row_c) * fp4_rb;
    const uint8_t* sf_row = ((tid & 1) ? (u_slab + sf_off) : (g_slab + sf_off)) + size_t(row_c) * sf_rb;

    const int tok_self = (group < NT) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb + 4 * tid;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    float sum[4] = {};
    #pragma unroll 4
    for (int k64 = warp; k64 < n64; k64 += 4) {
        const size_t off32 = size_t(k64) * 32;
        const size_t off4  = size_t(k64) * 4;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4 + off32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4 + off32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4 + off32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4 + off32 + 16 + 4 * tid));
        const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
        const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32));
        const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16));
        const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_self + off4));
        mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
    }

    __shared__ float s_g[4][8][8];
    __shared__ float s_u[4][8][8];
    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    s_g[warp][group][col0] = sum[0];
    s_g[warp][group][col1] = sum[1];
    s_u[warp][group][col0] = sum[2];
    s_u[warp][group][col1] = sum[3];
    __syncthreads();

    if (warp == 0 && row < ff_dim) {
        if (col0 < NT) {
            const float xo = __ldg(x_outer + col0);
            const float gv = (s_g[0][group][col0] + s_g[1][group][col0] + s_g[2][group][col0] + s_g[3][group][col0]) * (g_s2 * xo);
            const float uv = (s_u[0][group][col0] + s_u[1][group][col0] + s_u[2][group][col0] + s_u[3][group][col0]) * (u_s2 * xo);
            out[size_t(col0) * ff_dim + row] = (gv * nvfp4_k::sigmoid_f(gv)) * uv;
        }
        if (col1 < NT) {
            const float xo = __ldg(x_outer + col1);
            const float gv = (s_g[0][group][col1] + s_g[1][group][col1] + s_g[2][group][col1] + s_g[3][group][col1]) * (g_s2 * xo);
            const float uv = (s_u[0][group][col1] + s_u[1][group][col1] + s_u[2][group][col1] + s_u[3][group][col1]) * (u_s2 * xo);
            out[size_t(col1) * ff_dim + row] = (gv * nvfp4_k::sigmoid_f(gv)) * uv;
        }
    }
#else
    (void)g_slab; (void)u_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)out; (void)K; (void)ff_dim;
#endif
}

inline void launch_shexp_gate_up_nvfp4_mma_small(const uint8_t* g_slab, const uint8_t* u_slab,
                                                 const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                                 float* out, int M, int K, int ff_dim, cudaStream_t s) {
    const int blocks = (ff_dim + 7) / 8;
    switch (M) {
        case 2: shexp_fused_gate_up_nvfp4_mma_kernel<2><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
        case 3: shexp_fused_gate_up_nvfp4_mma_kernel<3><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
        case 4: shexp_fused_gate_up_nvfp4_mma_kernel<4><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
        case 5: shexp_fused_gate_up_nvfp4_mma_kernel<5><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
        case 6: shexp_fused_gate_up_nvfp4_mma_kernel<6><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
        case 7: shexp_fused_gate_up_nvfp4_mma_kernel<7><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
        default: shexp_fused_gate_up_nvfp4_mma_kernel<8><<<blocks, dim3(32, 4), 0, s>>>(g_slab, u_slab, x_fp4, x_sf, x_outer, out, K, ff_dim); break;
    }
}

// ============================================================================
// 7. Prefill (M > 8) Direct-Register 64x64 / 64x32 NVFP4 Tensor Core GEMM
// ZERO weight SMEM, only 2.3 KiB activation SMEM, ZERO inner-loop FP32 FMAs!
// Grid: ((N + 63) / 64, (M + 8*TN - 1) / (8*TN)), Block: (32, 4).
// ============================================================================
template <int TN_TILES>
__global__ void gemm_nvfp4_mma_prefill_kernel(const uint8_t* __restrict__ w_slab,
                                              const uint8_t* __restrict__ x_fp4,
                                              const uint8_t* __restrict__ x_sf,
                                              const float* __restrict__ x_outer,
                                              float* __restrict__ y,
                                              int M, int N, int K) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(TN_TILES == 4 || TN_TILES == 8);
    constexpr int TOK_TILE = TN_TILES * 8;
    const int row_cta = blockIdx.x * 64;
    const int tok_cta = blockIdx.y * TOK_TILE;
    if (row_cta >= N || tok_cta >= M) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int lid = warp * 32 + lane; // 0..127
    const int group = lane >> 2;      // 0..7
    const int tid = lane & 3;         // 0..3
    const int row_w = row_cta + warp * 16;
    const int r0 = row_w + group;
    const int r1 = r0 + 8;
    const int r0_c = min(r0, N - 1);
    const int r1_c = min(r1, N - 1);
    const int n64 = K >> 6;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const uint8_t* a_fp4 = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4 = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    // Only 2.3 KiB SMEM for TN=8 (64 tokens x 32B fp4 + 64 x 4B sf) -> maximum SM occupancy!
    __shared__ uint32_t s_xfp4[TOK_TILE][8];
    __shared__ uint32_t s_xsf[TOK_TILE];

    float acc[TN_TILES][4] = {};

    for (int k64 = 0; k64 < n64; ++k64) {
        const size_t off32 = size_t(k64) * 32;
        const size_t off4  = size_t(k64) * 4;
        // Cooperatively load TOK_TILE x 32B fp4 (TOK_TILE * 8 uint32s across 128 threads).
        #pragma unroll
        for (int u = 0; u < (TOK_TILE * 8) / 128; ++u) {
            const int idx = u * 128 + lid;
            const int lt = idx >> 3;
            const int c4 = idx & 7;
            const int gt = tok_cta + lt;
            s_xfp4[lt][c4] = (gt < M)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_fp4 + size_t(gt) * fp4_rb + off32) + c4)
                : 0u;
        }
        if (lid < TOK_TILE) {
            const int gt = tok_cta + lid;
            s_xsf[lid] = (gt < M)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sf + size_t(gt) * sf_rb + off4))
                : 0u;
        }
        __syncthreads();

        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
        const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));

        #pragma unroll
        for (int tn = 0; tn < TN_TILES; ++tn) {
            const int lt_b = tn * 8 + group;
            const uint32_t xq0 = s_xfp4[lt_b][tid];
            const uint32_t xq1 = s_xfp4[lt_b][4 + tid];
            const uint32_t x_scales = s_xsf[lt_b];
            mma_m16n8k64_acc(acc[tn], q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tn = 0; tn < TN_TILES; ++tn) {
        const int gt0 = tok_cta + tn * 8 + 2 * tid;
        const int gt1 = gt0 + 1;
        const float sc0 = (gt0 < M) ? (w_s2 * __ldg(x_outer + gt0)) : 0.0f;
        const float sc1 = (gt1 < M) ? (w_s2 * __ldg(x_outer + gt1)) : 0.0f;
        if (r0 < N) {
            if (gt0 < M) y[size_t(gt0) * N + r0] = acc[tn][0] * sc0;
            if (gt1 < M) y[size_t(gt1) * N + r0] = acc[tn][1] * sc1;
        }
        if (r1 < N) {
            if (gt0 < M) y[size_t(gt0) * N + r1] = acc[tn][2] * sc0;
            if (gt1 < M) y[size_t(gt1) * N + r1] = acc[tn][3] * sc1;
        }
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)N; (void)K;
#endif
}

inline void launch_nvfp4_mma_prefill(const uint8_t* w_slab,
                                     const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                     float* y, int M, int N, int K, cudaStream_t s) {
    if (M >= 64) {
        gemm_nvfp4_mma_prefill_kernel<8><<<dim3((N + 63) / 64, (M + 63) / 64), dim3(32, 4), 0, s>>>(
            w_slab, x_fp4, x_sf, x_outer, y, M, N, K);
    } else {
        gemm_nvfp4_mma_prefill_kernel<4><<<dim3((N + 63) / 64, (M + 31) / 32), dim3(32, 4), 0, s>>>(
            w_slab, x_fp4, x_sf, x_outer, y, M, N, K);
    }
}

} // namespace qwen4::nvfp4_dense
