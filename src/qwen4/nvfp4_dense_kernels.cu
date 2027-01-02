// Native Blackwell sm_120a NVFP4 dense, Hyper-Connection, shared-expert, and prefill kernels.
// Compiled as a separate CUDA translation unit to keep gpu_engine.cu ptxas fast.

#include "nvfp4_dense_kernels.hpp"
#include "nvfp4.cuh"
#include "pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef STRATA_USE_HIP
#include <cooperative_groups.h>
#endif

#include <cstdint>
#include <cstring>
#include <type_traits>

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define QWEN4_HAS_SM120A_FP4 1
#endif
#endif

namespace qwen4::nvfp4_dense {
namespace {

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_exact_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_exact_f(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float decode_f8_e4m3_one(uint8_t b) {
#ifdef QWEN4_HAS_SM120A_FP4
    const uint16_t pair = static_cast<uint16_t>(b);
    uint32_t out = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    const __half lo = __ushort_as_half(static_cast<uint16_t>(out & 0xFFFFu));
    const float f = __half2float(lo);
    return ((b & 0x7Fu) == 0x7Fu) ? 0.0f : f;
#else
    return nvfp4::f8_e4m3_to_f32(b);
#endif
}

__device__ __forceinline__ void decode_f8_e4m3x2(uint16_t two_bytes, float& s0, float& s1) {
#ifdef QWEN4_HAS_SM120A_FP4
    uint32_t out = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_bytes));
    const __half2 h2 = __halves2half2(__ushort_as_half(static_cast<uint16_t>(out & 0xFFFFu)),
                                      __ushort_as_half(static_cast<uint16_t>(out >> 16)));
    const float2 f2 = __half22float2(h2);
    s0 = ((two_bytes & 0x7Fu) == 0x7Fu) ? 0.0f : f2.x;
    s1 = (((two_bytes >> 8) & 0x7Fu) == 0x7Fu) ? 0.0f : f2.y;
#else
    s0 = nvfp4::f8_e4m3_to_f32(static_cast<uint8_t>(two_bytes & 0xFFu));
    s1 = nvfp4::f8_e4m3_to_f32(static_cast<uint8_t>(two_bytes >> 8));
#endif
}

__device__ __forceinline__ void decode_e2m1x8(uint32_t packed,
                                              __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#ifdef QWEN4_HAS_SM120A_FP4
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(packed));
    h0 = __halves2half2(__ushort_as_half(r0 & 0xFFFFu), __ushort_as_half(r0 >> 16));
    h1 = __halves2half2(__ushort_as_half(r1 & 0xFFFFu), __ushort_as_half(r1 >> 16));
    h2 = __halves2half2(__ushort_as_half(r2 & 0xFFFFu), __ushort_as_half(r2 >> 16));
    h3 = __halves2half2(__ushort_as_half(r3 & 0xFFFFu), __ushort_as_half(r3 >> 16));
#else
    h0 = __floats2half2_rn(nvfp4::e2m1_to_f32(packed & 0xFu), nvfp4::e2m1_to_f32((packed >> 4) & 0xFu));
    h1 = __floats2half2_rn(nvfp4::e2m1_to_f32((packed >> 8) & 0xFu), nvfp4::e2m1_to_f32((packed >> 12) & 0xFu));
    h2 = __floats2half2_rn(nvfp4::e2m1_to_f32((packed >> 16) & 0xFu), nvfp4::e2m1_to_f32((packed >> 20) & 0xFu));
    h3 = __floats2half2_rn(nvfp4::e2m1_to_f32((packed >> 24) & 0xFu), nvfp4::e2m1_to_f32((packed >> 28) & 0xFu));
#endif
}

// ============================================================================
// 0. Fast FP16x2 (__hfma2) E2M1 dot16 helpers (global & SMEM variants)
// ============================================================================
__device__ __forceinline__ float dot16_e2m1_h2_global(uint32_t w_lo, uint32_t w_hi,
                                                      const float* __restrict__ xp) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    decode_e2m1x8(w_lo, h0, h1, h2, h3);
    decode_e2m1x8(w_hi, h4, h5, h6, h7);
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

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ float dot16_e2m1_h2_global_h2(uint32_t w_lo, uint32_t w_hi,
                                                         const __half2* __restrict__ xp) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    decode_e2m1x8(w_lo, h0, h1, h2, h3);
    decode_e2m1x8(w_hi, h4, h5, h6, h7);
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + 4));
    __half2 a0 = __hmul2(h0, u32_to_h2(x0.x));
    __half2 a1 = __hmul2(h1, u32_to_h2(x0.y));
    a0 = __hfma2(h2, u32_to_h2(x0.z), a0);
    a1 = __hfma2(h3, u32_to_h2(x0.w), a1);
    a0 = __hfma2(h4, u32_to_h2(x1.x), a0);
    a1 = __hfma2(h5, u32_to_h2(x1.y), a1);
    a0 = __hfma2(h6, u32_to_h2(x1.z), a0);
    a1 = __hfma2(h7, u32_to_h2(x1.w), a1);
    const float2 s = __half22float2(__hadd2(a0, a1));
    return s.x + s.y;
}

__device__ __forceinline__ float dot16_e2m1_h2_smem(uint32_t w_lo, uint32_t w_hi,
                                                    const __half2* sx) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    decode_e2m1x8(w_lo, h0, h1, h2, h3);
    decode_e2m1x8(w_hi, h4, h5, h6, h7);
    const uint4 x0 = *reinterpret_cast<const uint4*>(sx);
    const uint4 x1 = *reinterpret_cast<const uint4*>(sx + 4);
    __half2 a0 = __hmul2(h0, u32_to_h2(x0.x));
    __half2 a1 = __hmul2(h1, u32_to_h2(x0.y));
    a0 = __hfma2(h2, u32_to_h2(x0.z), a0);
    a1 = __hfma2(h3, u32_to_h2(x0.w), a1);
    a0 = __hfma2(h4, u32_to_h2(x1.x), a0);
    a1 = __hfma2(h5, u32_to_h2(x1.y), a1);
    a0 = __hfma2(h6, u32_to_h2(x1.z), a0);
    a1 = __hfma2(h7, u32_to_h2(x1.w), a1);
    const float2 s = __half22float2(__hadd2(a0, a1));
    return s.x + s.y;
}

#ifdef QWEN4_HAS_SM120A_FP4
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

// Coalesced 128-bit (uint4) load of 64 contiguous FP4 bytes (2 consecutive k64 tiles = 128 weights)
// per 4-lane quad, transposed in-warp (4 shuffles) into exact m16n8k64 (q0_e, q2_e, q0_o, q2_o) layout.
__device__ __forceinline__ void load_2k64_u4(const uint8_t* __restrict__ row_ptr,
                                             size_t off64, int tid,
                                             uint32_t& q0_e, uint32_t& q2_e,
                                             uint32_t& q0_o, uint32_t& q2_o) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr + off64) + tid);
    const uint32_t u0_s = __shfl_xor_sync(0xffffffffu, (tid & 1) ? v.x : v.y, 1);
    const uint32_t u1_s = __shfl_xor_sync(0xffffffffu, (tid & 1) ? v.z : v.w, 1);
    const uint32_t p0 = (tid & 1) ? u0_s : v.x;
    const uint32_t p1 = (tid & 1) ? v.y  : u0_s;
    const uint32_t p2 = (tid & 1) ? u1_s : v.z;
    const uint32_t p3 = (tid & 1) ? v.w  : u1_s;
    const uint32_t w0_s = __shfl_xor_sync(0xffffffffu, (tid & 2) ? p0 : p2, 2);
    const uint32_t w1_s = __shfl_xor_sync(0xffffffffu, (tid & 2) ? p1 : p3, 2);
    q0_e = (tid & 2) ? w0_s : p0;
    q2_e = (tid & 2) ? w1_s : p1;
    q0_o = (tid & 2) ? p2   : w0_s;
    q2_o = (tid & 2) ? p3   : w1_s;
}
#endif

// ============================================================================
// 1. M=1 SMEM-cached __half2 NVFP4 Dense GEMV (eliminates f32->f16 per row!)
// Block: (32, ROWS * KWARPS) = 256 threads. Supports K <= 4096, K % 256 == 0.
// ============================================================================
template <int ROWS, int KWARPS>
__global__ void gemv_nvfp4_m1_smem_kernel(const uint8_t* __restrict__ w_slab,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          int K, int N) {
    static_assert(ROWS * KWARPS == 8);
    __shared__ __half2 s_x[2048]; // up to K=4096 (8 KiB)
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const int tid = warp * 32 + lane;
    const int n4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < n4; i += 256) {
        const float4 v = __ldg(x4 + i);
        s_x[2 * i]     = __floats2half2_rn(v.x, v.y);
        s_x[2 * i + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int r_loc = warp / KWARPS;
    const int kw    = warp - r_loc * KWARPS;
    const int row   = blockIdx.x * ROWS + r_loc;

    float sum = 0.0f;
    float w_s2 = 0.0f;
    if (row < N) {
        const size_t fp4_rb   = nvfp4::fp4_row_bytes(K);
        const size_t sf_off   = nvfp4::sf_offset(N, K);
        const size_t sf_rb    = nvfp4::sf_row_bytes(K);
        const size_t meta_off = nvfp4::meta_offset(N, K);
        const uint8_t* w_fp4  = w_slab + size_t(row) * fp4_rb;
        const uint8_t* w_sf   = w_slab + sf_off + size_t(row) * sf_rb;
        w_s2 = *reinterpret_cast<const float*>(w_slab + meta_off);

        if ((K & 1023) == 0) {
            const int n1024 = K >> 10;
            for (int g = kw; g < n1024; g += KWARPS) {
                const int b0 = (g << 6) + (lane << 1);
                const uint4 ww = __ldg(reinterpret_cast<const uint4*>(w_fp4 + size_t(b0) * 8));
                const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(w_sf + b0));
                float sf0, sf1;
                decode_f8_e4m3x2(s2, sf0, sf1);
                const __half2* sx0 = &s_x[b0 * 8];
                sum = fmaf(dot16_e2m1_h2_smem(ww.x, ww.y, sx0), sf0, sum);
                sum = fmaf(dot16_e2m1_h2_smem(ww.z, ww.w, sx0 + 8), sf1, sum);
            }
        } else if ((K & 511) == 0) {
            const int n512 = K >> 9;
            for (int g = kw; g < n512; g += KWARPS) {
                const int b = (g << 5) + lane;
                const uint2 ww = __ldg(reinterpret_cast<const uint2*>(w_fp4 + size_t(b) * 8));
                const float sf = decode_f8_e4m3_one(__ldg(w_sf + b));
                sum = fmaf(dot16_e2m1_h2_smem(ww.x, ww.y, &s_x[b * 8]), sf, sum);
            }
        } else {
            const int nb = K >> 4;
            for (int b = kw * 32 + lane; b < nb; b += 32 * KWARPS) {
                const uint2 ww = __ldg(reinterpret_cast<const uint2*>(w_fp4 + size_t(b) * 8));
                const float sf = decode_f8_e4m3_one(__ldg(w_sf + b));
                sum = fmaf(dot16_e2m1_h2_smem(ww.x, ww.y, &s_x[b * 8]), sf, sum);
            }
        }
        sum = warp_reduce_sum(sum);
    }
    if constexpr (KWARPS == 1) {
        if (row < N && lane == 0) y[row] = sum * w_s2;
    } else {
        __shared__ float s_part[ROWS][KWARPS];
        if (lane == 0) s_part[r_loc][kw] = sum;
        __syncthreads();
        if (row < N && kw == 0 && lane == 0) {
            float tot = s_part[r_loc][0];
            #pragma unroll
            for (int k = 1; k < KWARPS; ++k) tot += s_part[r_loc][k];
            y[row] = tot * w_s2;
        }
    }
}

__global__ void gemv_nvfp4_m1_global_kernel(const uint8_t* __restrict__ w_slab,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            int K, int N) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const size_t fp4_rb   = nvfp4::fp4_row_bytes(K);
    const size_t sf_off   = nvfp4::sf_offset(N, K);
    const size_t sf_rb    = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(N, K);
    const uint8_t* w_fp4  = w_slab + size_t(row) * fp4_rb;
    const uint8_t* w_sf   = w_slab + sf_off + size_t(row) * sf_rb;
    const float w_s2      = *reinterpret_cast<const float*>(w_slab + meta_off);

    float sum = 0.0f;
    const int n1024 = K >> 10;
    for (int g = 0; g < n1024; ++g) {
        const int b0 = (g << 6) + (lane << 1);
        const uint4 ww = __ldg(reinterpret_cast<const uint4*>(w_fp4 + size_t(b0) * 8));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(w_sf + b0));
        float sf0, sf1;
        decode_f8_e4m3x2(s2, sf0, sf1);
        const float* xp0 = x + size_t(b0) * 16;
        sum = fmaf(dot16_e2m1_h2_global(ww.x, ww.y, xp0), sf0, sum);
        sum = fmaf(dot16_e2m1_h2_global(ww.z, ww.w, xp0 + 16), sf1, sum);
    }
    const float v = warp_reduce_sum(sum) * w_s2;
    if (lane == 0) y[row] = v;
}

// ============================================================================
// 2. M=1 Fused NVFP4 Hyper-Connections & Shared-Expert Gate+Up+SwiGLU
// ============================================================================
__global__ void hc_down_nvfp4_m1_kernel(const uint8_t* __restrict__ w_slab,
                                        const float* __restrict__ x,
                                        const __half2* __restrict__ x_h2,
                                        float* __restrict__ low,
                                        float* __restrict__ scatter,
                                        int K, int rank, int streams, int down_rows) {
    const int row = blockIdx.x;
    if (row >= down_rows) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const size_t fp4_rb   = nvfp4::fp4_row_bytes(K);
    const size_t sf_off   = nvfp4::sf_offset(down_rows, K);
    const size_t sf_rb    = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(down_rows, K);
    const uint8_t* w_fp4  = w_slab + size_t(row) * fp4_rb;
    const uint8_t* w_sf   = w_slab + sf_off + size_t(row) * sf_rb;

    float sum = 0.0f;
    const int n1024 = K >> 10;
    if (x_h2) {
        for (int g = warp; g < n1024; g += 8) {
            const int b0 = (g << 6) + (lane << 1);
            const uint4 ww = __ldg(reinterpret_cast<const uint4*>(w_fp4 + size_t(b0) * 8));
            const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(w_sf + b0));
            float sf0, sf1;
            decode_f8_e4m3x2(s2, sf0, sf1);
            const __half2* xp0 = x_h2 + size_t(b0) * 8;
            sum = fmaf(dot16_e2m1_h2_global_h2(ww.x, ww.y, xp0), sf0, sum);
            sum = fmaf(dot16_e2m1_h2_global_h2(ww.z, ww.w, xp0 + 8), sf1, sum);
        }
    } else {
        for (int g = warp; g < n1024; g += 8) {
            const int b0 = (g << 6) + (lane << 1);
            const uint4 ww = __ldg(reinterpret_cast<const uint4*>(w_fp4 + size_t(b0) * 8));
            const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(w_sf + b0));
            float sf0, sf1;
            decode_f8_e4m3x2(s2, sf0, sf1);
            const float* xp0 = x + size_t(b0) * 16;
            sum = fmaf(dot16_e2m1_h2_global(ww.x, ww.y, xp0), sf0, sum);
            sum = fmaf(dot16_e2m1_h2_global(ww.z, ww.w, xp0 + 16), sf1, sum);
        }
    }
    sum = warp_reduce_sum(sum);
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
            low[row] = vm * sigmoid_f(vm);
        } else {
            scatter[row - rank] = 2.0f * sigmoid_f(vm);
        }
    }
}

// hc_up_reduce_nvfp4_m1: Grid (width / 8 = 256 CTAs), Block (32, 8).
// Caches d_low[256] as __half2 in SMEM (zero __ldg on SMEM, zero inner f32->f16!).
__global__ void hc_up_reduce_nvfp4_m1_kernel(const uint8_t* __restrict__ w_slab,
                                             const float* __restrict__ d_low,
                                             const float* __restrict__ normalized,
                                             float* __restrict__ hidden,
                                             int width) {
    __shared__ __half2 s_low_h2[128];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < 128) {
        const float2 v = __ldg(reinterpret_cast<const float2*>(d_low) + tid);
        s_low_h2[tid] = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();

    const int i = blockIdx.x * 8 + threadIdx.y;
    if (i >= width) return;
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int b    = lane & 15;
    const int tot_rows = 4 * width;
    const size_t fp4_rb = 128;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const size_t sf_rb  = 16;
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));

    float out_sum = 0.0f;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int st = pair * 2 + half;
        const int r  = st * width + i;
        const uint2 ww = __ldg(reinterpret_cast<const uint2*>(w_slab + size_t(r) * fp4_rb + size_t(b) * 8));
        const float sf = decode_f8_e4m3_one(__ldg(w_slab + sf_off + size_t(r) * sf_rb + b));
        float acc = dot16_e2m1_h2_smem(ww.x, ww.y, &s_low_h2[b * 8]) * sf;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        const float g0 = __shfl_sync(0xffffffffu, acc, 0) * w_s2;
        const float g1 = __shfl_sync(0xffffffffu, acc, 16) * w_s2;
        if (lane == 0) {
            out_sum = fmaf(__ldg(normalized + size_t(pair * 2) * width + i), sigmoid_f(g0), out_sum);
            out_sum = fmaf(__ldg(normalized + size_t(pair * 2 + 1) * width + i), sigmoid_f(g1), out_sum);
        }
    }
    if (lane == 0) hidden[i] = out_sum * 0.25f;
}

// M=1 Fused Shared-Expert Gate+Up+SwiGLU: 4 rows/CTA x 2 warps/row, SMEM __half2 x cache.
__global__ void shexp_fused_gate_up_nvfp4_m1_kernel(const uint8_t* __restrict__ g_slab,
                                                    const uint8_t* __restrict__ u_slab,
                                                    const float* __restrict__ hidden,
                                                    float* __restrict__ out,
                                                    int K, int ff_dim) {
    __shared__ __half2 s_x[2048];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const int tid  = warp * 32 + lane;
    const int n4   = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(hidden);
    for (int i = tid; i < n4; i += 256) {
        const float4 v = __ldg(x4 + i);
        s_x[2 * i]     = __floats2half2_rn(v.x, v.y);
        s_x[2 * i + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int r_loc = warp >> 1; // 0..3
    const int kw    = warp & 1;  // 0..1
    const int row   = blockIdx.x * 4 + r_loc;

    float sg = 0.0f, su = 0.0f;
    float g_s2 = 0.0f, u_s2 = 0.0f;
    if (row < ff_dim) {
        const size_t fp4_rb   = nvfp4::fp4_row_bytes(K);
        const size_t sf_off   = nvfp4::sf_offset(ff_dim, K);
        const size_t sf_rb    = nvfp4::sf_row_bytes(K);
        const size_t meta_off = nvfp4::meta_offset(ff_dim, K);
        const uint8_t* g_fp4  = g_slab + size_t(row) * fp4_rb;
        const uint8_t* g_sf   = g_slab + sf_off + size_t(row) * sf_rb;
        const uint8_t* u_fp4  = u_slab + size_t(row) * fp4_rb;
        const uint8_t* u_sf   = u_slab + sf_off + size_t(row) * sf_rb;
        g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
        u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

        if ((K & 1023) == 0) {
            const int n1024 = K >> 10;
            for (int g = kw; g < n1024; g += 2) {
                const int b0 = (g << 6) + (lane << 1);
                const uint4 gw = __ldg(reinterpret_cast<const uint4*>(g_fp4 + size_t(b0) * 8));
                const uint4 uw = __ldg(reinterpret_cast<const uint4*>(u_fp4 + size_t(b0) * 8));
                const uint16_t gs2 = __ldg(reinterpret_cast<const uint16_t*>(g_sf + b0));
                const uint16_t us2 = __ldg(reinterpret_cast<const uint16_t*>(u_sf + b0));
                float gs0, gs1, us0, us1;
                decode_f8_e4m3x2(gs2, gs0, gs1);
                decode_f8_e4m3x2(us2, us0, us1);
                const __half2* sx0 = &s_x[b0 * 8];
                sg = fmaf(dot16_e2m1_h2_smem(gw.x, gw.y, sx0), gs0, sg);
                sg = fmaf(dot16_e2m1_h2_smem(gw.z, gw.w, sx0 + 8), gs1, sg);
                su = fmaf(dot16_e2m1_h2_smem(uw.x, uw.y, sx0), us0, su);
                su = fmaf(dot16_e2m1_h2_smem(uw.z, uw.w, sx0 + 8), us1, su);
            }
        } else {
            const int n512 = K >> 9;
            for (int g = kw; g < n512; g += 2) {
                const int b = (g << 5) + lane;
                const uint2 gw = __ldg(reinterpret_cast<const uint2*>(g_fp4 + size_t(b) * 8));
                const uint2 uw = __ldg(reinterpret_cast<const uint2*>(u_fp4 + size_t(b) * 8));
                const float gs = decode_f8_e4m3_one(__ldg(g_sf + b));
                const float us = decode_f8_e4m3_one(__ldg(u_sf + b));
                const __half2* sx = &s_x[b * 8];
                sg = fmaf(dot16_e2m1_h2_smem(gw.x, gw.y, sx), gs, sg);
                su = fmaf(dot16_e2m1_h2_smem(uw.x, uw.y, sx), us, su);
            }
        }
        sg = warp_reduce_sum(sg);
        su = warp_reduce_sum(su);
    }
    __shared__ float s_g[4][2], s_u[4][2];
    if (lane == 0) { s_g[r_loc][kw] = sg; s_u[r_loc][kw] = su; }
    __syncthreads();
    if (row < ff_dim && kw == 0 && lane == 0) {
        const float gv = (s_g[r_loc][0] + s_g[r_loc][1]) * g_s2;
        const float uv = (s_u[r_loc][0] + s_u[r_loc][1]) * u_s2;
        out[row] = (gv * sigmoid_f(gv)) * uv;
    }
}

// ============================================================================
// 3. M=2..8 Direct-Register Blackwell m16n8k64 NVFP4 Dense GEMM (runtime M!)
// Only 4 template instantiations total -> compiles in seconds, zero memset for N>=2048.
// ============================================================================
template <bool SplitK>
__device__ __forceinline__ void emit_nvfp4_quad(float* __restrict__ y, int M, int N, int r0, int r1,
                                                int col0, int col1, float v0, float v1, float v2, float v3) {
    if constexpr (SplitK) {
        if (r0 < N) {
            if (col0 < M) atomicAdd(&y[size_t(col0) * N + r0], v0);
            if (col1 < M) atomicAdd(&y[size_t(col1) * N + r0], v1);
        }
        if (r1 < N) {
            if (col0 < M) atomicAdd(&y[size_t(col0) * N + r1], v2);
            if (col1 < M) atomicAdd(&y[size_t(col1) * N + r1], v3);
        }
    } else {
        if (r0 < N) {
            if (col0 < M) y[size_t(col0) * N + r0] = v0;
            if (col1 < M) y[size_t(col1) * N + r0] = v1;
        }
        if (r1 < N) {
            if (col0 < M) y[size_t(col0) * N + r1] = v2;
            if (col1 < M) y[size_t(col1) * N + r1] = v3;
        }
    }
}

template <int KWARPS, bool SplitK>
__global__ void gemm_nvfp4_mma_small_kernel(const uint8_t* __restrict__ w_slab,
                                            const uint8_t* __restrict__ x_fp4,
                                            const uint8_t* __restrict__ x_sf,
                                            const float* __restrict__ x_outer,
                                            float* __restrict__ y,
                                            int M, int K, int N) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(KWARPS == 2 || KWARPS == 4 || KWARPS == 8);
    const int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int group = lane >> 2; // 0..7
    const int tid   = lane & 3;  // 0..3
    const int n64   = K >> 6;

    const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;
    const int split_n  = SplitK ? static_cast<int>(gridDim.y) : 1;
    const int k_begin  = (split_id * n64) / split_n;
    const int k_end    = ((split_id + 1) * n64) / split_n;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, N - 1);
    const int r1_c = min(r1, N - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb + 4 * tid;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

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
    const float sc0 = w_s2 * ((col0 < M) ? __ldg(x_outer + col0) : 0.0f);
    const float sc1 = w_s2 * ((col1 < M) ? __ldg(x_outer + col1) : 0.0f);

    __shared__ float s_red[KWARPS][16][8];
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();
    if (warp == 0) {
        float v0 = s_red[0][group][col0],     v1 = s_red[0][group][col1];
        float v2 = s_red[0][group + 8][col0], v3 = s_red[0][group + 8][col1];
        #pragma unroll
        for (int kw = 1; kw < KWARPS; ++kw) {
            v0 += s_red[kw][group][col0];
            v1 += s_red[kw][group][col1];
            v2 += s_red[kw][group + 8][col0];
            v3 += s_red[kw][group + 8][col1];
        }
        emit_nvfp4_quad<SplitK>(y, M, N, r0, r1, col0, col1,
                                v0 * sc0, v1 * sc1, v2 * sc0, v3 * sc1);
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)K; (void)N;
#endif
}

// High-bandwidth 128-bit uint4 coalesced small-M NVFP4 GEMM (K % 128 == 0, 16 rows/CTA).
template <int KWARPS>
__global__ void gemm_nvfp4_mma_small_u4_kernel(const uint8_t* __restrict__ w_slab,
                                               const uint8_t* __restrict__ x_fp4,
                                               const uint8_t* __restrict__ x_sf,
                                               const float* __restrict__ x_outer,
                                               float* __restrict__ y,
                                               int M, int K, int N) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(KWARPS == 4 || KWARPS == 8);
    const int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int n128  = K >> 7;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, N - 1);
    const int r1_c = min(r1, N - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

    float sum[4] = {};
    #pragma unroll 2
    for (int k128 = warp; k128 < n128; k128 += KWARPS) {
        const size_t off64 = size_t(k128) * 64;
        const size_t off8  = size_t(k128) * 8;
        uint32_t a0_e, a2_e, a0_o, a2_o;
        uint32_t b0_e, b2_e, b0_o, b2_o;
        uint32_t x0_e, x1_e, x0_o, x1_o;
        load_2k64_u4(a_fp4, off64, tid, a0_e, a2_e, a0_o, a2_o);
        load_2k64_u4(b_fp4, off64, tid, b0_e, b2_e, b0_o, b2_o);
        load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
        const uint2 ws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
        const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
        mma_m16n8k64_acc(sum, a0_e, b0_e, a2_e, b2_e, sanitize_ue4m3x4(ws2.x), x0_e, x1_e, xs2.x);
        mma_m16n8k64_acc(sum, a0_o, b0_o, a2_o, b2_o, sanitize_ue4m3x4(ws2.y), x0_o, x1_o, xs2.y);
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const float sc0 = w_s2 * ((col0 < M) ? __ldg(x_outer + col0) : 0.0f);
    const float sc1 = w_s2 * ((col1 < M) ? __ldg(x_outer + col1) : 0.0f);

    __shared__ float s_red[KWARPS][16][8];
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();
    if (warp == 0) {
        float v0 = s_red[0][group][col0],     v1 = s_red[0][group][col1];
        float v2 = s_red[0][group + 8][col0], v3 = s_red[0][group + 8][col1];
        #pragma unroll
        for (int kw = 1; kw < KWARPS; ++kw) {
            v0 += s_red[kw][group][col0];
            v1 += s_red[kw][group][col1];
            v2 += s_red[kw][group + 8][col0];
            v3 += s_red[kw][group + 8][col1];
        }
        emit_nvfp4_quad<false>(y, M, N, r0, r1, col0, col1,
                               v0 * sc0, v1 * sc1, v2 * sc0, v3 * sc1);
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)K; (void)N;
#endif
}

// High-bandwidth 2-N-tile (32 rows/warp) 128-bit uint4 NVFP4 small-M GEMM (K % 128 == 0).
// Reuses each x_fp4 load across 2 m16n8k64 weight tiles (4 MMAs per k128!).
// NWARPS * KWARPS warps/CTA; KWARPS == 1 needs zero SMEM and zero __syncthreads().
template <int NWARPS, int KWARPS>
__global__ void gemm_nvfp4_mma_small_u4_nt2_kernel(const uint8_t* __restrict__ w_slab,
                                                   const uint8_t* __restrict__ x_fp4,
                                                   const uint8_t* __restrict__ x_sf,
                                                   const float* __restrict__ x_outer,
                                                   float* __restrict__ y,
                                                   int M, int K, int N) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert((NWARPS == 1 && KWARPS == 4) || (NWARPS == 4 && KWARPS == 1));
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int nw    = (KWARPS == 1) ? warp : 0;
    const int kw    = (KWARPS == 1) ? 0 : warp;
    const int row0  = (blockIdx.x * NWARPS + nw) * 32;
    if (row0 >= N) return;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int n128  = K >> 7;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const int ra0 = row0 + group;
    const int ra1 = ra0 + 8;
    const int rb0 = row0 + 16 + group;
    const int rb1 = rb0 + 8;
    const int ra0_c = min(ra0, N - 1), ra1_c = min(ra1, N - 1);
    const int rb0_c = min(rb0, N - 1), rb1_c = min(rb1, N - 1);

    const uint8_t* wa0 = w_slab + size_t(ra0_c) * fp4_rb;
    const uint8_t* wa1 = w_slab + size_t(ra1_c) * fp4_rb;
    const uint8_t* wb0 = w_slab + size_t(rb0_c) * fp4_rb;
    const uint8_t* wb1 = w_slab + size_t(rb1_c) * fp4_rb;
    const uint8_t* sfa = w_slab + sf_off + size_t((tid & 1) ? ra1_c : ra0_c) * sf_rb;
    const uint8_t* sfb = w_slab + sf_off + size_t((tid & 1) ? rb1_c : rb0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

    float sum_a[4] = {};
    float sum_b[4] = {};
    #pragma unroll 2
    for (int k128 = kw; k128 < n128; k128 += KWARPS) {
        const size_t off64 = size_t(k128) * 64;
        const size_t off8  = size_t(k128) * 8;
        uint32_t x0_e, x1_e, x0_o, x1_o;
        load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
        const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));

        uint32_t a0_e, a2_e, a0_o, a2_o;
        uint32_t a1_e, a3_e, a1_o, a3_o;
        load_2k64_u4(wa0, off64, tid, a0_e, a2_e, a0_o, a2_o);
        load_2k64_u4(wa1, off64, tid, a1_e, a3_e, a1_o, a3_o);
        const uint2 wsa = __ldg(reinterpret_cast<const uint2*>(sfa + off8));
        mma_m16n8k64_acc(sum_a, a0_e, a1_e, a2_e, a3_e, sanitize_ue4m3x4(wsa.x), x0_e, x1_e, xs2.x);
        mma_m16n8k64_acc(sum_a, a0_o, a1_o, a2_o, a3_o, sanitize_ue4m3x4(wsa.y), x0_o, x1_o, xs2.y);

        uint32_t b0_e, b2_e, b0_o, b2_o;
        uint32_t b1_e, b3_e, b1_o, b3_o;
        load_2k64_u4(wb0, off64, tid, b0_e, b2_e, b0_o, b2_o);
        load_2k64_u4(wb1, off64, tid, b1_e, b3_e, b1_o, b3_o);
        const uint2 wsb = __ldg(reinterpret_cast<const uint2*>(sfb + off8));
        mma_m16n8k64_acc(sum_b, b0_e, b1_e, b2_e, b3_e, sanitize_ue4m3x4(wsb.x), x0_e, x1_e, xs2.x);
        mma_m16n8k64_acc(sum_b, b0_o, b1_o, b2_o, b3_o, sanitize_ue4m3x4(wsb.y), x0_o, x1_o, xs2.y);
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const float sc0 = w_s2 * ((col0 < M) ? __ldg(x_outer + col0) : 0.0f);
    const float sc1 = w_s2 * ((col1 < M) ? __ldg(x_outer + col1) : 0.0f);

    if constexpr (KWARPS == 1) {
        emit_nvfp4_quad<false>(y, M, N, ra0, ra1, col0, col1,
                               sum_a[0] * sc0, sum_a[1] * sc1, sum_a[2] * sc0, sum_a[3] * sc1);
        emit_nvfp4_quad<false>(y, M, N, rb0, rb1, col0, col1,
                               sum_b[0] * sc0, sum_b[1] * sc1, sum_b[2] * sc0, sum_b[3] * sc1);
    } else {
        __shared__ float s_red[KWARPS][32][8];
        s_red[kw][group][col0]      = sum_a[0];
        s_red[kw][group][col1]      = sum_a[1];
        s_red[kw][group + 8][col0]  = sum_a[2];
        s_red[kw][group + 8][col1]  = sum_a[3];
        s_red[kw][group + 16][col0] = sum_b[0];
        s_red[kw][group + 16][col1] = sum_b[1];
        s_red[kw][group + 24][col0] = sum_b[2];
        s_red[kw][group + 24][col1] = sum_b[3];
        __syncthreads();
        if (kw == 0) {
            float va0 = s_red[0][group][col0],      va1 = s_red[0][group][col1];
            float va2 = s_red[0][group + 8][col0],  va3 = s_red[0][group + 8][col1];
            float vb0 = s_red[0][group + 16][col0], vb1 = s_red[0][group + 16][col1];
            float vb2 = s_red[0][group + 24][col0], vb3 = s_red[0][group + 24][col1];
            #pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                va0 += s_red[w][group][col0];      va1 += s_red[w][group][col1];
                va2 += s_red[w][group + 8][col0];  va3 += s_red[w][group + 8][col1];
                vb0 += s_red[w][group + 16][col0]; vb1 += s_red[w][group + 16][col1];
                vb2 += s_red[w][group + 24][col0]; vb3 += s_red[w][group + 24][col1];
            }
            emit_nvfp4_quad<false>(y, M, N, ra0, ra1, col0, col1,
                                   va0 * sc0, va1 * sc1, va2 * sc0, va3 * sc1);
            emit_nvfp4_quad<false>(y, M, N, rb0, rb1, col0, col1,
                                   vb0 * sc0, vb1 * sc1, vb2 * sc0, vb3 * sc1);
        }
        __syncthreads();
    }
    pdl_trigger();
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)K; (void)N;
#endif
}

// High-bandwidth 128-bit uint4 small-M NVFP4 GEMM with per-(token, k128-group) outer scale.
// Paired with Mega-Fused Cluster GDN (ssm_out K=4096 = 32 heads x 128 -> 1 outer scale per head).
template <int KWARPS>
__global__ void gemm_nvfp4_mma_small_u4_k128scale_kernel(const uint8_t* __restrict__ w_slab,
                                                         const uint8_t* __restrict__ x_fp4,
                                                         const uint8_t* __restrict__ x_sf,
                                                         const float* __restrict__ x_outer_k128,
                                                         float* __restrict__ y,
                                                         int M, int K, int N) {
#ifdef QWEN4_HAS_SM120A_FP4
    static_assert(KWARPS == 4 || KWARPS == 8);
    const int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int n128  = K >> 7;
    const int col0  = 2 * tid;
    const int col1  = col0 + 1;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, N - 1);
    const int r1_c = min(r1, N - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

    float sum[4] = {};
    #pragma unroll 2
    for (int k128 = warp; k128 < n128; k128 += KWARPS) {
        const size_t off64 = size_t(k128) * 64;
        const size_t off8  = size_t(k128) * 8;
        uint32_t a0_e, a2_e, a0_o, a2_o;
        uint32_t b0_e, b2_e, b0_o, b2_o;
        uint32_t x0_e, x1_e, x0_o, x1_o;
        load_2k64_u4(a_fp4, off64, tid, a0_e, a2_e, a0_o, a2_o);
        load_2k64_u4(b_fp4, off64, tid, b0_e, b2_e, b0_o, b2_o);
        load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
        const uint2 ws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
        const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
        float tile[4] = {};
        mma_m16n8k64_acc(tile, a0_e, b0_e, a2_e, b2_e, sanitize_ue4m3x4(ws2.x), x0_e, x1_e, xs2.x);
        mma_m16n8k64_acc(tile, a0_o, b0_o, a2_o, b2_o, sanitize_ue4m3x4(ws2.y), x0_o, x1_o, xs2.y);
        const float ho0 = (col0 < M) ? __ldg(x_outer_k128 + size_t(col0) * n128 + k128) : 0.0f;
        const float ho1 = (col1 < M) ? __ldg(x_outer_k128 + size_t(col1) * n128 + k128) : 0.0f;
        sum[0] = fmaf(tile[0], ho0, sum[0]);
        sum[1] = fmaf(tile[1], ho1, sum[1]);
        sum[2] = fmaf(tile[2], ho0, sum[2]);
        sum[3] = fmaf(tile[3], ho1, sum[3]);
    }

    __shared__ float s_red[KWARPS][16][8];
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();
    if (warp == 0) {
        float v0 = s_red[0][group][col0],     v1 = s_red[0][group][col1];
        float v2 = s_red[0][group + 8][col0], v3 = s_red[0][group + 8][col1];
        #pragma unroll
        for (int kw = 1; kw < KWARPS; ++kw) {
            v0 += s_red[kw][group][col0];
            v1 += s_red[kw][group][col1];
            v2 += s_red[kw][group + 8][col0];
            v3 += s_red[kw][group + 8][col1];
        }
        emit_nvfp4_quad<false>(y, M, N, r0, r1, col0, col1,
                               v0 * w_s2, v1 * w_s2, v2 * w_s2, v3 * w_s2);
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer_k128; (void)y; (void)M; (void)K; (void)N;
#endif
}

// ============================================================================
// 3b. Mega-Fusion B1: Blackwell sm_120a Hardware Cluster (1x4x1) Mega-Fused GDN Verify
// Grid: (value_heads, 4), Cluster: (1, 4, 1), Block: 256 (8 warps = 4 rows/warp = 32 rows/CTA).
// Collapses conv4+SiLU+Q/K L2+stashes + DeltaNet ping-pong + per-head RMSNorm+gate+NVFP4 quant
// into ONE cluster launch per recurrent layer (eliminates 60 launches/step + d_ssm_in GMEM traffic!).
// ============================================================================
__global__ void recurrent_verify_gdn_mega_nvfp4_kernel(
    const float* __restrict__ qkv_base, size_t qkv_stride,
    const float* __restrict__ beta_base, size_t ba_stride,
    const float* __restrict__ alpha_base, size_t alpha_stride,
    const float* __restrict__ z_base, size_t z_stride,
    const float* __restrict__ conv_state_in,
    float* __restrict__ conv_state_out,
    const float* __restrict__ conv_w,
    const int* __restrict__ d_pos,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    float* __restrict__ conv_snaps,
    float* __restrict__ dst_qkv,
    float* __restrict__ dst_ba,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_sf,
    float* __restrict__ x_outer_head,
    int channels, int key_heads, int value_heads, int M, float eps, bool silu_gate) {
#if defined(QWEN4_HAS_SM120A_FP4)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    constexpr int kMaxM = 8;
    const int head  = blockIdx.x; // 0..value_heads-1
    const int blk_y = blockIdx.y; // 0..3 == cluster.block_rank()
    const int tid   = threadIdx.x; // 0..255
    const int warp  = tid >> 5;    // 0..7
    const int lane  = tid & 31;    // 0..31

    const int key_width = key_heads * 128;
    const int kh = head % key_heads;
    const bool write_qk = (head < key_heads);
    const bool is_q_cta = (blk_y == 0);
    const bool is_k_cta = (blk_y == 1);
    const int c_qk = is_q_cta ? (kh * 128 + tid) : (key_width + kh * 128 + tid);
    const int c_v  = 2 * key_width + head * 128 + blk_y * 32 + lane;

    alignas(16) __shared__ float s_q[kMaxM][128];
    alignas(16) __shared__ float s_k[kMaxM][128];
    __shared__ float s_v[kMaxM][32];
    __shared__ float s_out[kMaxM][32];
    __shared__ float s_decay[kMaxM];
    __shared__ float s_update[kMaxM];
    __shared__ float s_sq_part[kMaxM];
    __shared__ float s_amax_part[kMaxM];
    __shared__ float s_w[2][4];

    // Preload read-only weights & prior conv_state_in BEFORE pdl_wait()!
    const float a_h   = __ldg(ssm_a + head);
    const float dt_h  = __ldg(dt + head);
    const float nw_my = __ldg(ssm_norm + blk_y * 32 + lane);

    float buf_qk[4];
    float w_qk[4];
    if ((is_q_cta || is_k_cta) && tid < 128) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            buf_qk[t] = conv_state_in[size_t(t) * channels + c_qk];
        }
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(conv_w) + c_qk);
        w_qk[0] = w4.x; w_qk[1] = w4.y; w_qk[2] = w4.z; w_qk[3] = w4.w;
    }

    float buf_v[4];
    float w_v[4];
    if (warp == 4) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            buf_v[t] = conv_state_in[size_t(t) * channels + c_v];
        }
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(conv_w) + c_v);
        w_v[0] = w4.x; w_v[1] = w4.y; w_v[2] = w4.z; w_v[3] = w4.w;
    }

    pdl_wait();

    if (warp == 5 && lane < M) {
        const float al = __ldg(alpha_base + size_t(lane) * alpha_stride + head);
        const float bt = __ldg(beta_base  + size_t(lane) * ba_stride    + head);
        s_decay[lane]  = expf(a_h * softplus_exact_f(al + dt_h));
        s_update[lane] = sigmoid_exact_f(bt);
    }

    int cur = (*d_pos) & 3;
    for (int m = 0; m < M; ++m) {
        const float* qkv_m = qkv_base + size_t(m) * qkv_stride;
        const int next = (cur + 1) & 3;
        const int sb = m & 1;

        float out_qk = 0.0f;
        if ((is_q_cta || is_k_cta) && tid < 128) {
            buf_qk[cur] = qkv_m[c_qk];
            float sum = 0.0f;
            int slot = next;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                sum = fmaf(buf_qk[slot], w_qk[t], sum);
                slot = (slot + 1) & 3;
            }
            out_qk = sum * sigmoid_exact_f(sum);
            if (conv_snaps && write_qk && m + 1 < M) {
                float* snap = conv_snaps + size_t(m) * 4 * channels;
                #pragma unroll
                for (int t = 0; t < 4; ++t) snap[size_t(t) * channels + c_qk] = buf_qk[t];
            }
            const float sq = warp_reduce_sum(out_qk * out_qk);
            if (lane == 0) s_w[sb][warp] = sq;
        }
        __syncthreads();

        if ((is_q_cta || is_k_cta) && tid < 128) {
            const float scale = rsqrtf(s_w[sb][0] + s_w[sb][1] + s_w[sb][2] + s_w[sb][3] + eps);
            out_qk *= scale;
            if (is_q_cta) s_q[m][tid] = out_qk;
            else          s_k[m][tid] = out_qk;
            if (dst_qkv && write_qk && m + 1 < M) {
                dst_qkv[size_t(m) * channels + c_qk] = out_qk;
            }
        }
        if (warp == 4) {
            buf_v[cur] = qkv_m[c_v];
            float sum = 0.0f;
            int slot = next;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                sum = fmaf(buf_v[slot], w_v[t], sum);
                slot = (slot + 1) & 3;
            }
            const float out_v = sum * sigmoid_exact_f(sum);
            s_v[m][lane] = out_v;
            if (conv_snaps && m + 1 < M) {
                float* snap = conv_snaps + size_t(m) * 4 * channels;
                #pragma unroll
                for (int t = 0; t < 4; ++t) snap[size_t(t) * channels + c_v] = buf_v[t];
            }
            if (dst_qkv && m + 1 < M) {
                dst_qkv[size_t(m) * channels + c_v] = out_v;
            }
        }
        if (warp == 5 && dst_ba && head == 0 && blk_y == 0 && m + 1 < M && lane < value_heads) {
            dst_ba[size_t(m) * (2 * value_heads) + lane] = beta_base[size_t(m) * ba_stride + lane];
            dst_ba[size_t(m) * (2 * value_heads) + value_heads + lane] = alpha_base[size_t(m) * alpha_stride + lane];
        }
        cur = next;
    }

    // Write final post-M conv_state into distinct conv_state_out buffer (100% race-free!).
    if ((is_q_cta || is_k_cta) && write_qk && tid < 128) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            conv_state_out[size_t(t) * channels + c_qk] = buf_qk[t];
        }
    }
    if (warp == 4) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            conv_state_out[size_t(t) * channels + c_v] = buf_v[t];
        }
    }

    // Hardware cluster barrier #1: broadcast s_q (from rank 0) and s_k (from rank 1) via DSMEM!
    cluster.sync();
    const int n_f4 = M * 32;
    if (blk_y != 0 && tid < n_f4) {
        const float4* src_q = reinterpret_cast<const float4*>(cluster.map_shared_rank(&s_q[0][0], 0));
        reinterpret_cast<float4*>(&s_q[0][0])[tid] = src_q[tid];
    }
    if (blk_y != 1 && tid < n_f4) {
        const float4* src_k = reinterpret_cast<const float4*>(cluster.map_shared_rank(&s_k[0][0], 1));
        reinterpret_cast<float4*>(&s_k[0][0])[tid] = src_k[tid];
    }
    __syncthreads();

    // DeltaNet recurrence: 8 warps x 4 rows/warp = 32 rows/CTA, reading state_in -> writing state_out!
    const float q_scale = rsqrtf(128.0f);
    const size_t head_state_off = size_t(head) * 128 * 128;
    const int j_base = blk_y * 32 + warp * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j_loc = warp * 4 + r;
        const int j = j_base + r;
        const float4* in_ptr = reinterpret_cast<const float4*>(state_in + head_state_off + size_t(j) * 128);
        float4* out_ptr = reinterpret_cast<float4*>(state_out + head_state_off + size_t(j) * 128);
        float4 rv = in_ptr[lane];
        for (int m = 0; m < M; ++m) {
            const float4 qv = reinterpret_cast<const float4*>(s_q[m])[lane];
            const float4 kv = reinterpret_cast<const float4*>(s_k[m])[lane];
            const float vj = s_v[m][j_loc];
            const float decay = s_decay[m];
            const float update = s_update[m];

            rv.x *= decay; rv.y *= decay; rv.z *= decay; rv.w *= decay;
            float pred = rv.x * kv.x + rv.y * kv.y + rv.z * kv.z + rv.w * kv.w;
            pred = __shfl_sync(0xffffffffu, warp_reduce_sum(pred), 0);
            const float delta = (vj - pred) * update;
            rv.x = fmaf(delta, kv.x, rv.x);
            rv.y = fmaf(delta, kv.y, rv.y);
            rv.z = fmaf(delta, kv.z, rv.z);
            rv.w = fmaf(delta, kv.w, rv.w);
            float val = rv.x * qv.x + rv.y * qv.y + rv.z * qv.z + rv.w * qv.w;
            val = warp_reduce_sum(val);
            if (lane == 0) s_out[m][j_loc] = val * q_scale;
        }
        out_ptr[lane] = rv;
    }
    __syncthreads();

    // Fused per-head RMSNorm + gate + per-head exact NVFP4 quantization!
    // Warp m (0..M-1) owns all 32 local channels (lane 0..31) for token m.
    float o_val = 0.0f;
    if (warp < M) {
        o_val = s_out[warp][lane];
        const float sq_p = warp_reduce_sum(o_val * o_val);
        if (lane == 0) s_sq_part[warp] = sq_p;
    }
    cluster.sync();

    float g_val = 0.0f;
    if (warp < M) {
        float tot_sq = (lane < 4) ? *cluster.map_shared_rank(&s_sq_part[warp], lane) : 0.0f;
        tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, 2);
        tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, 1);
        const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(tot_sq * (1.0f / 128.0f) + eps), 0);
        const float zv = __ldg(z_base + size_t(warp) * z_stride + size_t(head) * 128 + blk_y * 32 + lane);
        const float gate = silu_gate ? (zv * sigmoid_exact_f(zv)) : sigmoid_exact_f(zv);
        g_val = o_val * inv_rms * nw_my * gate;
        float mx = fabsf(g_val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) s_amax_part[warp] = mx;
    }
    cluster.sync();

    if (warp < M) {
        float gmx = (lane < 4) ? *cluster.map_shared_rank(&s_amax_part[warp], lane) : 0.0f;
        gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, 2));
        gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, 1));
        const float outer = __shfl_sync(0xffffffffu, (gmx > 0.0f) ? (gmx / (6.0f * 448.0f)) : 0.0f, 0);
        if (blk_y == 0 && lane == 0) {
            x_outer_head[size_t(warp) * value_heads + head] = outer;
        }
        const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
        float bm = fabsf(g_val);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        if (outer > 0.0f && bm > 0.0f) {
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
        }
        if ((lane & 15) == 0) {
            x_sf[size_t(warp) * (size_t(value_heads) * 8) + size_t(head) * 8 + blk_y * 2 + (lane >> 4)] = sf_byte;
        }
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        const float qv0 = g_val * inv;
        const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
        if ((lane & 1) == 0) {
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(qv0), "f"(qv1));
            x_fp4[size_t(warp) * (size_t(value_heads) * 64) + size_t(head) * 64 + blk_y * 16 + (lane >> 1)] =
                static_cast<uint8_t>(pair & 0xFFu);
        }
    }
    cluster.sync();
    pdl_trigger();
#else
    (void)qkv_base; (void)qkv_stride; (void)beta_base; (void)ba_stride; (void)alpha_base; (void)alpha_stride;
    (void)z_base; (void)z_stride; (void)conv_state_in; (void)conv_state_out; (void)conv_w; (void)d_pos;
    (void)dt; (void)ssm_a; (void)ssm_norm; (void)state_in; (void)state_out;
    (void)conv_snaps; (void)dst_qkv; (void)dst_ba; (void)x_fp4; (void)x_sf; (void)x_outer_head;
    (void)channels; (void)key_heads; (void)value_heads; (void)M; (void)eps; (void)silu_gate;
#endif
}

// ============================================================================
// 4. M=2..8 Non-Atomic Split-K=8 NVFP4 HC Down + Fused Reduce & Activation
// Zero cudaMemsetAsync, zero atomicAdd! Grid: ((down_rows+15)/16, 8), Block (32, 4).
// ============================================================================
constexpr int kHcDownSplits = 8;

__global__ void hc_down_nvfp4_mma_split_kernel(const uint8_t* __restrict__ w_slab,
                                               const uint8_t* __restrict__ x_fp4,
                                               const uint8_t* __restrict__ x_sf,
                                               const float* __restrict__ x_outer,
                                               float* __restrict__ tmp_part,
                                               int M, int K, int down_rows) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row0 = blockIdx.x * 16;
    if (row0 >= down_rows) return;
    const int split_id = blockIdx.y; // 0..7
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int n64   = K >> 6;
    const int k_begin = (split_id * n64) / kHcDownSplits;
    const int k_end   = ((split_id + 1) * n64) / kHcDownSplits;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(down_rows, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(down_rows, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, down_rows - 1);
    const int r1_c = min(r1, down_rows - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

    float sum[4] = {};
    if ((K & 127) == 0 && (k_begin & 1) == 0 && (k_end & 1) == 0) {
        const int k128_begin = k_begin >> 1;
        const int k128_end   = k_end >> 1;
        #pragma unroll 2
        for (int k128 = k128_begin + warp; k128 < k128_end; k128 += 4) {
            const size_t off64 = size_t(k128) * 64;
            const size_t off8  = size_t(k128) * 8;
            uint32_t a0_e, a2_e, a0_o, a2_o;
            uint32_t b0_e, b2_e, b0_o, b2_o;
            uint32_t x0_e, x1_e, x0_o, x1_o;
            load_2k64_u4(a_fp4, off64, tid, a0_e, a2_e, a0_o, a2_o);
            load_2k64_u4(b_fp4, off64, tid, b0_e, b2_e, b0_o, b2_o);
            load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
            const uint2 ws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
            const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
            mma_m16n8k64_acc(sum, a0_e, b0_e, a2_e, b2_e, sanitize_ue4m3x4(ws2.x), x0_e, x1_e, xs2.x);
            mma_m16n8k64_acc(sum, a0_o, b0_o, a2_o, b2_o, sanitize_ue4m3x4(ws2.y), x0_o, x1_o, xs2.y);
        }
    } else {
        #pragma unroll 4
        for (int k64 = k_begin + warp; k64 < k_end; k64 += 4) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
            const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
            const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 4 * tid));
            const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16 + 4 * tid));
            const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_self + off4));
            mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
        }
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    __shared__ float s_red[4][16][8];
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();
    if (warp == 0) {
        const float sc0 = w_s2 * ((col0 < M) ? __ldg(x_outer + col0) : 0.0f);
        const float sc1 = w_s2 * ((col1 < M) ? __ldg(x_outer + col1) : 0.0f);
        const size_t stride = size_t(M) * down_rows;
        float* dst = tmp_part + size_t(split_id) * stride;
        if (r0 < down_rows) {
            if (col0 < M) dst[size_t(col0) * down_rows + r0] = (s_red[0][group][col0] + s_red[1][group][col0] + s_red[2][group][col0] + s_red[3][group][col0]) * sc0;
            if (col1 < M) dst[size_t(col1) * down_rows + r0] = (s_red[0][group][col1] + s_red[1][group][col1] + s_red[2][group][col1] + s_red[3][group][col1]) * sc1;
        }
        if (r1 < down_rows) {
            if (col0 < M) dst[size_t(col0) * down_rows + r1] = (s_red[0][group + 8][col0] + s_red[1][group + 8][col0] + s_red[2][group + 8][col0] + s_red[3][group + 8][col0]) * sc0;
            if (col1 < M) dst[size_t(col1) * down_rows + r1] = (s_red[0][group + 8][col1] + s_red[1][group + 8][col1] + s_red[2][group + 8][col1] + s_red[3][group + 8][col1]) * sc1;
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)tmp_part; (void)M; (void)K; (void)down_rows;
#endif
}

// ============================================================================
// 4a. Blackwell Hardware Cluster (1x8x1, DSMEM reduction) Fused NVFP4 HC Down + SiLU + Scatter
// Grid: ((down_rows+15)/16, 8), Cluster: (1, 8, 1), Block: (32, 4).
// Preloads first weight tile BEFORE pdl_wait(), reduces 8 K-splits via SM-to-SM DSMEM crossbar
// in rank-0 CTA, writes low[M, rank] & scatter[M, streams] directly -> ZERO tmp_part traffic,
// ZERO global atomics, eliminates hc_down_nvfp4_reduce_act_quant (81 launches/step)!
// ============================================================================
__global__ void hc_down_nvfp4_cluster_kernel(const uint8_t* __restrict__ w_slab,
                                             const uint8_t* __restrict__ x_fp4,
                                             const uint8_t* __restrict__ x_sf,
                                             const float* __restrict__ x_outer,
                                             float* __restrict__ low,
                                             float* __restrict__ scatter,
                                             int M, int K, int rank, int streams, int down_rows) {
#if defined(QWEN4_HAS_SM120A_FP4)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    const int row0 = blockIdx.x * 16;
    const int split_id = blockIdx.y; // 0..7 == cluster.block_rank()
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;    // 0..3
    const int n64   = K >> 6;
    const int k_begin = (split_id * n64) / kHcDownSplits;
    const int k_end   = ((split_id + 1) * n64) / kHcDownSplits;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(down_rows, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(down_rows, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, down_rows - 1);
    const int r1_c = min(r1, down_rows - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    float sum[4] = {};
    if ((K & 127) == 0 && (k_begin & 1) == 0 && (k_end & 1) == 0) {
        const int k128_begin = k_begin >> 1;
        const int k128_end   = k_end >> 1;
        const int k0 = k128_begin + warp;
        // Preload first k128 weight tile BEFORE pdl_wait() so DRAM fetch overlaps upstream hc_rmsnorm!
        uint32_t pa0_e = 0, pa2_e = 0, pa0_o = 0, pa2_o = 0;
        uint32_t pb0_e = 0, pb2_e = 0, pb0_o = 0, pb2_o = 0;
        uint2 pws2 = make_uint2(0, 0);
        if (k0 < k128_end) {
            const size_t off64 = size_t(k0) * 64;
            const size_t off8  = size_t(k0) * 8;
            load_2k64_u4(a_fp4, off64, tid, pa0_e, pa2_e, pa0_o, pa2_o);
            load_2k64_u4(b_fp4, off64, tid, pb0_e, pb2_e, pb0_o, pb2_o);
            pws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
        }
        pdl_wait();
        if (k0 < k128_end) {
            const size_t off64 = size_t(k0) * 64;
            const size_t off8  = size_t(k0) * 8;
            uint32_t x0_e, x1_e, x0_o, x1_o;
            load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
            const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
            mma_m16n8k64_acc(sum, pa0_e, pb0_e, pa2_e, pb2_e, sanitize_ue4m3x4(pws2.x), x0_e, x1_e, xs2.x);
            mma_m16n8k64_acc(sum, pa0_o, pb0_o, pa2_o, pb2_o, sanitize_ue4m3x4(pws2.y), x0_o, x1_o, xs2.y);
        }
        #pragma unroll 2
        for (int k128 = k0 + 4; k128 < k128_end; k128 += 4) {
            const size_t off64 = size_t(k128) * 64;
            const size_t off8  = size_t(k128) * 8;
            uint32_t a0_e, a2_e, a0_o, a2_o;
            uint32_t b0_e, b2_e, b0_o, b2_o;
            uint32_t x0_e, x1_e, x0_o, x1_o;
            load_2k64_u4(a_fp4, off64, tid, a0_e, a2_e, a0_o, a2_o);
            load_2k64_u4(b_fp4, off64, tid, b0_e, b2_e, b0_o, b2_o);
            load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
            const uint2 ws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
            const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
            mma_m16n8k64_acc(sum, a0_e, b0_e, a2_e, b2_e, sanitize_ue4m3x4(ws2.x), x0_e, x1_e, xs2.x);
            mma_m16n8k64_acc(sum, a0_o, b0_o, a2_o, b2_o, sanitize_ue4m3x4(ws2.y), x0_o, x1_o, xs2.y);
        }
    } else {
        pdl_wait();
        #pragma unroll 4
        for (int k64 = k_begin + warp; k64 < k_end; k64 += 4) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
            const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
            const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 4 * tid));
            const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16 + 4 * tid));
            const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_self + off4));
            mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
        }
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    __shared__ float s_red[4][16][8];
    __shared__ float s_part[16][8];
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();

    if (warp == 0) {
        s_part[group][col0]     = s_red[0][group][col0]     + s_red[1][group][col0]     + s_red[2][group][col0]     + s_red[3][group][col0];
        s_part[group][col1]     = s_red[0][group][col1]     + s_red[1][group][col1]     + s_red[2][group][col1]     + s_red[3][group][col1];
        s_part[group + 8][col0] = s_red[0][group + 8][col0] + s_red[1][group + 8][col0] + s_red[2][group + 8][col0] + s_red[3][group + 8][col0];
        s_part[group + 8][col1] = s_red[0][group + 8][col1] + s_red[1][group + 8][col1] + s_red[2][group + 8][col1] + s_red[3][group + 8][col1];
    }
    cluster.sync();

    const int flat  = warp * 32 + lane; // 0..127 -> 16 rows x 8 tokens
    const int loc_r = flat >> 3;
    const int m     = flat & 7;
    const int r     = row0 + loc_r;
    float total_v = 0.0f;
    if (split_id == 0 && m < M && r < down_rows) {
        total_v = s_part[loc_r][m];
        #pragma unroll
        for (int s = 1; s < kHcDownSplits; ++s) {
            const float* peer = cluster.map_shared_rank(&s_part[0][0], s);
            total_v += peer[flat];
        }
    }
    cluster.sync();

    if (split_id == 0) {
        if (m < M && r < down_rows) {
            const float vm = (total_v * w_s2 * __ldg(x_outer + m)) * (1.0f / float(streams));
            if (r < rank) {
                low[size_t(m) * rank + r] = vm * sigmoid_f(vm);
            } else {
                scatter[size_t(m) * streams + (r - rank)] = 2.0f * sigmoid_f(vm);
            }
        }
        pdl_trigger();
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)low; (void)scatter;
    (void)M; (void)K; (void)rank; (void)streams; (void)down_rows;
#endif
}

// ============================================================================
// 4b. Mega-Fusion B2b: Hardware Cluster (1x4x1, 8 warps/CTA) HC Down + Inline NVFP4 Quant
// Grid: ((down_rows+15)/16, 4), Cluster: (1, 4, 1), Block: (32, 8).
// Each cluster owns 16 contiguous rows = 1 exact NVFP4 scale block of low[M, 256].
// Rank 0 sums ONLY 3 DSMEM peers, applies SiLU/scatter, and emits low_fp4/low_sf/low_outer
// directly using fixed_outer (0.125 -> covers |act| up to 336 with full E4M3 precision!),
// feeding fast hc_up_reduce_nvfp4_mma_fp4_kernel directly with ZERO reduce_act_quant launch!
// ============================================================================
constexpr int kHcDownCluster4Splits = 4;

__global__ void hc_down_nvfp4_cluster4_fp4_kernel(const uint8_t* __restrict__ w_slab,
                                                  const uint8_t* __restrict__ x_fp4,
                                                  const uint8_t* __restrict__ x_sf,
                                                  const float* __restrict__ x_outer,
                                                  uint8_t* __restrict__ low_fp4,
                                                  uint8_t* __restrict__ low_sf,
                                                  float* __restrict__ low_outer,
                                                  float* __restrict__ scatter,
                                                  int M, int K, int rank, int streams, int down_rows,
                                                  float fixed_outer) {
#if defined(QWEN4_HAS_SM120A_FP4)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    const int row0 = blockIdx.x * 16;
    const int split_id = blockIdx.y; // 0..3 == cluster.block_rank()
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..7
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;    // 0..3
    const int n64   = K >> 6;
    const int k_begin = (split_id * n64) / kHcDownCluster4Splits;
    const int k_end   = ((split_id + 1) * n64) / kHcDownCluster4Splits;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(down_rows, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(down_rows, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, down_rows - 1);
    const int r1_c = min(r1, down_rows - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    float sum[4] = {};
    if ((K & 127) == 0 && (k_begin & 1) == 0 && (k_end & 1) == 0) {
        const int k128_begin = k_begin >> 1;
        const int k128_end   = k_end >> 1;
        const int k0 = k128_begin + warp;
        uint32_t pa0_e = 0, pa2_e = 0, pa0_o = 0, pa2_o = 0;
        uint32_t pb0_e = 0, pb2_e = 0, pb0_o = 0, pb2_o = 0;
        uint2 pws2 = make_uint2(0, 0);
        if (k0 < k128_end) {
            const size_t off64 = size_t(k0) * 64;
            const size_t off8  = size_t(k0) * 8;
            load_2k64_u4(a_fp4, off64, tid, pa0_e, pa2_e, pa0_o, pa2_o);
            load_2k64_u4(b_fp4, off64, tid, pb0_e, pb2_e, pb0_o, pb2_o);
            pws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
        }
        pdl_wait();
        if (k0 < k128_end) {
            const size_t off64 = size_t(k0) * 64;
            const size_t off8  = size_t(k0) * 8;
            uint32_t x0_e, x1_e, x0_o, x1_o;
            load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
            const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
            mma_m16n8k64_acc(sum, pa0_e, pb0_e, pa2_e, pb2_e, sanitize_ue4m3x4(pws2.x), x0_e, x1_e, xs2.x);
            mma_m16n8k64_acc(sum, pa0_o, pb0_o, pa2_o, pb2_o, sanitize_ue4m3x4(pws2.y), x0_o, x1_o, xs2.y);
        }
        #pragma unroll 2
        for (int k128 = k0 + 8; k128 < k128_end; k128 += 8) {
            const size_t off64 = size_t(k128) * 64;
            const size_t off8  = size_t(k128) * 8;
            uint32_t a0_e, a2_e, a0_o, a2_o;
            uint32_t b0_e, b2_e, b0_o, b2_o;
            uint32_t x0_e, x1_e, x0_o, x1_o;
            load_2k64_u4(a_fp4, off64, tid, a0_e, a2_e, a0_o, a2_o);
            load_2k64_u4(b_fp4, off64, tid, b0_e, b2_e, b0_o, b2_o);
            load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
            const uint2 ws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
            const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
            mma_m16n8k64_acc(sum, a0_e, b0_e, a2_e, b2_e, sanitize_ue4m3x4(ws2.x), x0_e, x1_e, xs2.x);
            mma_m16n8k64_acc(sum, a0_o, b0_o, a2_o, b2_o, sanitize_ue4m3x4(ws2.y), x0_o, x1_o, xs2.y);
        }
    } else {
        pdl_wait();
        #pragma unroll 4
        for (int k64 = k_begin + warp; k64 < k_end; k64 += 8) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
            const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
            const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 4 * tid));
            const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16 + 4 * tid));
            const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_self + off4));
            mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
        }
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    // Token-major s_part[8][16] so 16 contiguous rows for each token sit in one half-warp!
    __shared__ float s_red[8][8][16];
    __shared__ float s_part[8][16];
    s_red[warp][col0][group]     = sum[0];
    s_red[warp][col1][group]     = sum[1];
    s_red[warp][col0][group + 8] = sum[2];
    s_red[warp][col1][group + 8] = sum[3];
    __syncthreads();

    const int flat = warp * 32 + lane; // 0..255
    if (flat < 128) {
        const int m = flat >> 4;     // 0..7
        const int loc_r = flat & 15; // 0..15
        float v = s_red[0][m][loc_r] + s_red[1][m][loc_r] + s_red[2][m][loc_r] + s_red[3][m][loc_r]
                + s_red[4][m][loc_r] + s_red[5][m][loc_r] + s_red[6][m][loc_r] + s_red[7][m][loc_r];
        s_part[m][loc_r] = v;
    }
    cluster.sync();

    float total_v = 0.0f;
    const int m     = flat >> 4;
    const int loc_r = flat & 15;
    const int r     = row0 + loc_r;
    if (split_id == 0 && flat < M * 16 && r < down_rows) {
        total_v = s_part[m][loc_r];
        #pragma unroll
        for (int s = 1; s < kHcDownCluster4Splits; ++s) {
            const float* peer = cluster.map_shared_rank(&s_part[0][0], s);
            total_v += peer[flat];
        }
    }
    cluster.sync();

    if (split_id == 0 && warp < 4) {
        const bool active = (flat < M * 16) && (r < down_rows);
        if (row0 < rank) {
            float act = 0.0f;
            if (active) {
                const float vm = (total_v * w_s2 * __ldg(x_outer + m)) * (1.0f / float(streams));
                act = vm * sigmoid_f(vm);
            }
            float bm = fabsf(act);
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            uint8_t sf_byte = 0;
            const float inv_6_outer = 1.0f / (6.0f * fixed_outer);
            if (bm > 0.0f) {
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
            }
            if (active && loc_r == 0) {
                low_sf[size_t(m) * (rank >> 4) + blockIdx.x] = sf_byte;
                if (blockIdx.x == 0) low_outer[m] = fixed_outer;
            }
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f) ? (1.0f / (sf_f32 * fixed_outer)) : 0.0f;
            const float qv0 = act * inv;
            const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
            if (active && (loc_r & 1) == 0) {
                uint16_t pair = 0;
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                    : "=h"(pair) : "f"(qv0), "f"(qv1));
                low_fp4[size_t(m) * (rank >> 1) + blockIdx.x * 8 + (loc_r >> 1)] = static_cast<uint8_t>(pair & 0xFFu);
            }
        } else if (active) {
            const float vm = (total_v * w_s2 * __ldg(x_outer + m)) * (1.0f / float(streams));
            scatter[size_t(m) * streams + (r - rank)] = 2.0f * sigmoid_f(vm);
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)low_fp4; (void)low_sf; (void)low_outer; (void)scatter;
    (void)M; (void)K; (void)rank; (void)streams; (void)down_rows; (void)fixed_outer;
#endif
}

__global__ void hc_down_nvfp4_reduce_act_kernel(const float* __restrict__ tmp_part,
                                                float* __restrict__ low,
                                                float* __restrict__ scatter,
                                                int M, int rank, int streams, int down_rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * down_rows;
    if (idx >= total) return;
    float v = 0.0f;
    #pragma unroll
    for (int s = 0; s < kHcDownSplits; ++s) {
        v += __ldg(tmp_part + size_t(s) * total + idx);
    }
    const int m = idx / down_rows;
    const int r = idx - m * down_rows;
    const float vm = v * (1.0f / float(streams));
    if (r < rank) low[size_t(m) * rank + r] = vm * sigmoid_f(vm);
    else scatter[size_t(m) * streams + (r - rank)] = 2.0f * sigmoid_f(vm);
}

// ============================================================================
// 4b. Fused HC Residual Add + Per-Stream RMSNorm + Compact FP16 norm_h2 + NVFP4 Quant
// Grid: M, Block: 512 (4 streams x 128 threads/stream x 4 float4s = 8192 floats/CTA!).
// Eliminates FP32 d_norm write/read (2x less bandwidth) and 81 quantize_rows_nvfp4 launches!
// ============================================================================
__global__ void hc_rmsnorm_nvfp4_kernel(float* __restrict__ residual,
                                        const float* __restrict__ gamma,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ scatter,
                                        __half2* __restrict__ norm_h2,
                                        uint8_t* __restrict__ x_fp4,
                                        uint8_t* __restrict__ x_sf,
                                        float* __restrict__ x_outer,
                                        int M, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int st = tid >> 7;         // 0..3
    const int t_st = tid & 127;      // 0..127
    const int warp = tid >> 5;       // 0..15
    const int w_st = (tid >> 5) & 3; // 0..3
    const int lane = tid & 31;

    float4* res4 = reinterpret_cast<float4*>(residual + (size_t(m) * 4 + st) * 2048);
    const float4* g4 = reinterpret_cast<const float4*>(gamma + size_t(st) * 2048);
    const float4* bo4 = block_out ? reinterpret_cast<const float4*>(block_out + size_t(m) * 2048) : nullptr;
    const float sc_w = bo4 ? __ldg(scatter + size_t(m) * 4 + st) : 0.0f;

    float4 v[4];
    float sq = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 128 + t_st;
        float4 x = res4[i4];
        if (bo4) {
            const float4 o = __ldg(bo4 + i4);
            x.x = fmaf(sc_w, o.x, x.x);
            x.y = fmaf(sc_w, o.y, x.y);
            x.z = fmaf(sc_w, o.z, x.z);
            x.w = fmaf(sc_w, o.w, x.w);
            res4[i4] = x;
        }
        v[u] = x;
        sq = fmaf(x.x, x.x, sq);
        sq = fmaf(x.y, x.y, sq);
        sq = fmaf(x.z, x.z, sq);
        sq = fmaf(x.w, x.w, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_sq[4][4];
    __shared__ float s_inv[4];
    if (lane == 0) s_sq[st][w_st] = sq;
    __syncthreads();
    if (tid < 4) {
        const float tot = s_sq[tid][0] + s_sq[tid][1] + s_sq[tid][2] + s_sq[tid][3];
        s_inv[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv[st];
    uint2* yh = reinterpret_cast<uint2*>(norm_h2 + (size_t(m) * 4 + st) * 1024);
    float amax = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 128 + t_st;
        const float4 gm = __ldg(g4 + i4);
        float4 r;
        r.x = v[u].x * inv_rms * gm.x;
        r.y = v[u].y * inv_rms * gm.y;
        r.z = v[u].z * inv_rms * gm.z;
        r.w = v[u].w * inv_rms * gm.w;
        v[u] = r;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        const __half2 h0 = __floats2half2_rn(r.x, r.y);
        const __half2 h1 = __floats2half2_rn(r.z, r.w);
        uint2 u2;
        memcpy(&u2.x, &h0, 4);
        memcpy(&u2.y, &h1, 4);
        yh[i4] = u2;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[16];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < 16) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) {
            const float outer = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            x_outer[m] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(m) * 4096) + st * 512;
    uint8_t* sf_row = x_sf + size_t(m) * 512 + st * 128;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 128 + t_st;
        const float4 r = v[u];
        float bm = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        if (outer > 0.0f && bm > 0.0f) {
            const float sc = bm * inv_6_outer;
#ifdef QWEN4_HAS_SM120A_FP4
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
            sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
        }
        if ((tid & 3) == 0) sf_row[i4 >> 2] = sf_byte;
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        uint16_t packed2 = 0;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t p0 = 0, p1 = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(p0) : "f"(r.x * inv), "f"(r.y * inv));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(p1) : "f"(r.z * inv), "f"(r.w * inv));
        packed2 = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
#else
        const uint8_t b0 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(r.x * inv) | (nvfp4::encode_e2m1_rn(r.y * inv) << 4));
        const uint8_t b1 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(r.z * inv) | (nvfp4::encode_e2m1_rn(r.w * inv) << 4));
        packed2 = static_cast<uint16_t>(b0 | (uint16_t(b1) << 8));
#endif
        fp4_u16[i4] = packed2;
    }
}

// Low-barrier variant of hc_rmsnorm_nvfp4_kernel: cuts CTA barriers from 4 to 2 via redundant
// warp-local RMS/outer reductions and preloads gamma early before the first barrier (bit-exact).
__global__ void hc_rmsnorm_nvfp4_fast_kernel(float* __restrict__ residual,
                                             const float* __restrict__ gamma,
                                             const float* __restrict__ block_out,
                                             const float* __restrict__ scatter,
                                             __half2* __restrict__ norm_h2,
                                             uint8_t* __restrict__ x_fp4,
                                             uint8_t* __restrict__ x_sf,
                                             float* __restrict__ x_outer,
                                             int M, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int st = tid >> 7;         // 0..3
    const int t_st = tid & 127;      // 0..127
    const int warp = tid >> 5;       // 0..15
    const int w_st = (tid >> 5) & 3; // 0..3
    const int lane = tid & 31;

    float4* res4 = reinterpret_cast<float4*>(residual + (size_t(m) * 4 + st) * 2048);
    const float4* g4 = reinterpret_cast<const float4*>(gamma + size_t(st) * 2048);
    const float4* bo4 = block_out ? reinterpret_cast<const float4*>(block_out + size_t(m) * 2048) : nullptr;
    const float sc_w = bo4 ? __ldg(scatter + size_t(m) * 4 + st) : 0.0f;

    float4 v[4];
    float4 gm[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        gm[u] = __ldg(g4 + u * 128 + t_st);
    }
    pdl_wait();
    float sq = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 128 + t_st;
        float4 x = res4[i4];
        if (bo4) {
            const float4 o = __ldg(bo4 + i4);
            x.x = fmaf(sc_w, o.x, x.x);
            x.y = fmaf(sc_w, o.y, x.y);
            x.z = fmaf(sc_w, o.z, x.z);
            x.w = fmaf(sc_w, o.w, x.w);
            res4[i4] = x;
        }
        v[u] = x;
        sq = fmaf(x.x, x.x, sq);
        sq = fmaf(x.y, x.y, sq);
        sq = fmaf(x.z, x.z, sq);
        sq = fmaf(x.w, x.w, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_sq[4][4];
    if (lane == 0) s_sq[st][w_st] = sq;
    __syncthreads(); // Barrier 1 (of 2)

    const float tot = s_sq[st][0] + s_sq[st][1] + s_sq[st][2] + s_sq[st][3];
    const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    uint2* yh = reinterpret_cast<uint2*>(norm_h2 + (size_t(m) * 4 + st) * 1024);
    float amax = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 128 + t_st;
        float4 r;
        r.x = v[u].x * inv_rms * gm[u].x;
        r.y = v[u].y * inv_rms * gm[u].y;
        r.z = v[u].z * inv_rms * gm[u].z;
        r.w = v[u].w * inv_rms * gm[u].w;
        v[u] = r;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        const __half2 h0 = __floats2half2_rn(r.x, r.y);
        const __half2 h1 = __floats2half2_rn(r.z, r.w);
        uint2 u2;
        memcpy(&u2.x, &h0, 4);
        memcpy(&u2.y, &h1, 4);
        yh[i4] = u2;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[16];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads(); // Barrier 2 (of 2)

    float mx = s_wmax[lane & 15];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float outer = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) x_outer[m] = outer;

    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(m) * 4096) + st * 512;
    uint8_t* sf_row = x_sf + size_t(m) * 512 + st * 128;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i4 = u * 128 + t_st;
        const float4 r = v[u];
        float bm = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        if (outer > 0.0f && bm > 0.0f) {
            const float sc = bm * inv_6_outer;
#ifdef QWEN4_HAS_SM120A_FP4
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
            sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
        }
        if ((tid & 3) == 0) sf_row[i4 >> 2] = sf_byte;
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        uint16_t packed2 = 0;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t p0 = 0, p1 = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(p0) : "f"(r.x * inv), "f"(r.y * inv));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(p1) : "f"(r.z * inv), "f"(r.w * inv));
        packed2 = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
#else
        const uint8_t b0 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(r.x * inv) | (nvfp4::encode_e2m1_rn(r.y * inv) << 4));
        const uint8_t b1 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(r.z * inv) | (nvfp4::encode_e2m1_rn(r.w * inv) << 4));
        packed2 = static_cast<uint16_t>(b0 | (uint16_t(b1) << 8));
#endif
        fp4_u16[i4] = packed2;
    }
    pdl_trigger();
}

// ============================================================================
// 4b-cluster. Blackwell Hardware Cluster (4x1x1, DSMEM cross-stream max) HC RMSNorm + NVFP4
// Grid: (4, M), Cluster: (4, 1, 1), Block: 256 (1 CTA/stream -> 32 CTAs for M=8 = 4x SM occupancy!).
// Preloads gamma BEFORE pdl_wait(), reduces exact global outer[m] across 4 streams via DSMEM.
// ============================================================================
__global__ void hc_rmsnorm_nvfp4_cluster_kernel(float* __restrict__ residual,
                                                const float* __restrict__ gamma,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ scatter,
                                                __half2* __restrict__ norm_h2,
                                                uint8_t* __restrict__ x_fp4,
                                                uint8_t* __restrict__ x_sf,
                                                float* __restrict__ x_outer,
                                                int M, float eps) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    const int st = blockIdx.x;  // 0..3 == cluster.block_rank()
    const int m  = blockIdx.y;  // 0..M-1
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;

    float4* res4 = reinterpret_cast<float4*>(residual + (size_t(m) * 4 + st) * 2048);
    const float4* g4 = reinterpret_cast<const float4*>(gamma + size_t(st) * 2048);
    const float4* bo4 = block_out ? reinterpret_cast<const float4*>(block_out + size_t(m) * 2048) : nullptr;

    // Preload read-only gamma before pdl_wait so weight fetch overlaps upstream block_out write!
    const float4 gm0 = __ldg(g4 + tid);
    const float4 gm1 = __ldg(g4 + 256 + tid);

    pdl_wait();

    const float sc_w = bo4 ? __ldg(scatter + size_t(m) * 4 + st) : 0.0f;
    float4 v0 = res4[tid];
    float4 v1 = res4[256 + tid];
    if (bo4) {
        const float4 o0 = __ldg(bo4 + tid);
        const float4 o1 = __ldg(bo4 + 256 + tid);
        v0.x = fmaf(sc_w, o0.x, v0.x); v0.y = fmaf(sc_w, o0.y, v0.y);
        v0.z = fmaf(sc_w, o0.z, v0.z); v0.w = fmaf(sc_w, o0.w, v0.w);
        v1.x = fmaf(sc_w, o1.x, v1.x); v1.y = fmaf(sc_w, o1.y, v1.y);
        v1.z = fmaf(sc_w, o1.z, v1.z); v1.w = fmaf(sc_w, o1.w, v1.w);
        res4[tid]       = v0;
        res4[256 + tid] = v1;
    }

    float sq = v0.x * v0.x;
    sq = fmaf(v0.y, v0.y, sq); sq = fmaf(v0.z, v0.z, sq); sq = fmaf(v0.w, v0.w, sq);
    sq = fmaf(v1.x, v1.x, sq); sq = fmaf(v1.y, v1.y, sq); sq = fmaf(v1.z, v1.z, sq); sq = fmaf(v1.w, v1.w, sq);
    sq = warp_reduce_sum(sq);

    __shared__ float s_sq[8];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();

    const float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
    const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);

    float4 r0, r1;
    r0.x = v0.x * inv_rms * gm0.x; r0.y = v0.y * inv_rms * gm0.y;
    r0.z = v0.z * inv_rms * gm0.z; r0.w = v0.w * inv_rms * gm0.w;
    r1.x = v1.x * inv_rms * gm1.x; r1.y = v1.y * inv_rms * gm1.y;
    r1.z = v1.z * inv_rms * gm1.z; r1.w = v1.w * inv_rms * gm1.w;

    uint2* yh = reinterpret_cast<uint2*>(norm_h2 + (size_t(m) * 4 + st) * 1024);
    {
        const __half2 h0a = __floats2half2_rn(r0.x, r0.y);
        const __half2 h0b = __floats2half2_rn(r0.z, r0.w);
        const __half2 h1a = __floats2half2_rn(r1.x, r1.y);
        const __half2 h1b = __floats2half2_rn(r1.z, r1.w);
        uint2 u0, u1;
        memcpy(&u0.x, &h0a, 4); memcpy(&u0.y, &h0b, 4);
        memcpy(&u1.x, &h1a, 4); memcpy(&u1.y, &h1b, 4);
        yh[tid]       = u0;
        yh[256 + tid] = u1;
    }

    float amax = fmaxf(fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w))),
                       fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[8];
    __shared__ float s_stream_max;
    __shared__ float s_outer;
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float smx = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) smx = fmaxf(smx, __shfl_xor_sync(0xffffffffu, smx, off));
        if (lane == 0) s_stream_max = smx;
    }
    cluster.sync();

    if (warp == 0) {
        float gmx = (lane < 4) ? *cluster.map_shared_rank(&s_stream_max, lane) : 0.0f;
        gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, 2));
        gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, 1));
        if (lane == 0) {
            const float outer = (gmx > 0.0f) ? (gmx / (6.0f * 448.0f)) : 0.0f;
            s_outer = outer;
            if (st == 0) x_outer[m] = outer;
        }
    }
    cluster.sync(); // Ensures all peers finished reading s_stream_max AND s_outer is visible to CTA!

    const float outer = s_outer;
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(m) * 4096) + st * 512;
    uint8_t* sf_row = x_sf + size_t(m) * 512 + st * 128;

    auto emit_q4 = [&](int i4, const float4& r) {
        float bm = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        if (outer > 0.0f && bm > 0.0f) {
            const float sc = bm * inv_6_outer;
#ifdef QWEN4_HAS_SM120A_FP4
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
            sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
        }
        if ((tid & 3) == 0) sf_row[i4 >> 2] = sf_byte;
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        uint16_t packed2 = 0;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t p0 = 0, p1 = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(p0) : "f"(r.x * inv), "f"(r.y * inv));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(p1) : "f"(r.z * inv), "f"(r.w * inv));
        packed2 = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
#else
        const uint8_t b0 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(r.x * inv) | (nvfp4::encode_e2m1_rn(r.y * inv) << 4));
        const uint8_t b1 = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(r.z * inv) | (nvfp4::encode_e2m1_rn(r.w * inv) << 4));
        packed2 = static_cast<uint16_t>(b0 | (uint16_t(b1) << 8));
#endif
        fp4_u16[i4] = packed2;
    };

    emit_q4(tid, r0);
    emit_q4(256 + tid, r1);
    pdl_trigger();
#else
    (void)residual; (void)gamma; (void)block_out; (void)scatter; (void)norm_h2;
    (void)x_fp4; (void)x_sf; (void)x_outer; (void)M; (void)eps;
#endif
}

// Fused HC down split-K reduction + SiLU activation + single-pass NVFP4 quant of low[M, 256] (eliminates 128x redundant quant!).
// Grid: M, Block: 256 (rank == 256, streams == 4).
__global__ void hc_down_nvfp4_reduce_act_quant_kernel(const float* __restrict__ tmp_part,
                                                      uint8_t* __restrict__ low_fp4,
                                                      uint8_t* __restrict__ low_sf,
                                                      float* __restrict__ low_outer,
                                                      float* __restrict__ scatter,
                                                      int M, int down_rows) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t total = size_t(M) * down_rows;
    const size_t base = size_t(m) * down_rows;
    pdl_wait();

    float v = 0.0f;
    #pragma unroll
    for (int s = 0; s < kHcDownSplits; ++s) {
        v += __ldg(tmp_part + size_t(s) * total + base + tid);
    }
    const float vm = v * 0.25f;
    const float act = vm * sigmoid_f(vm);

    if (tid < 4 && (256 + tid) < down_rows) {
        float vs = 0.0f;
        #pragma unroll
        for (int s = 0; s < kHcDownSplits; ++s) {
            vs += __ldg(tmp_part + size_t(s) * total + base + 256 + tid);
        }
        scatter[size_t(m) * 4 + tid] = 2.0f * sigmoid_f(vs * 0.25f);
    }

    float amax = fabsf(act);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) {
            const float outer = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            low_outer[m] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    float bm = fabsf(act);
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    uint8_t sf_byte = 0;
    if (outer > 0.0f && bm > 0.0f) {
        const float sc = bm * inv_6_outer;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t enc = 0;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
        sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
        sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
    }
    if ((tid & 15) == 0) low_sf[size_t(m) * 16 + (tid >> 4)] = sf_byte;
    const float sf_f32 = decode_f8_e4m3_one(sf_byte);
    const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
    const float qv0 = act * inv;
    const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
    if ((tid & 1) == 0) {
        uint8_t packed = 0;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t pair = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(pair) : "f"(qv0), "f"(qv1));
        packed = static_cast<uint8_t>(pair & 0xFFu);
#else
        packed = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(qv0) | (nvfp4::encode_e2m1_rn(qv1) << 4));
#endif
        low_fp4[size_t(m) * 128 + (tid >> 1)] = packed;
    }
    pdl_trigger();
}

// ============================================================================
// 4c. Single-Launch Fused Split-K=8 NVFP4 HC Down + Reduce + SiLU + NVFP4 Quant
// Eliminates 81 hc_down_nvfp4_reduce_act_quant_kernel launches per verify step!
// Uses lock-free acq_rel arrival counter (self-reset by last CTA, CUDA-Graph safe).
// Grid: ((down_rows+15)/16, 8), Block: (32, 4). Requires M <= 8, rank == 256, streams == 4.
// ============================================================================
__global__ void hc_down_nvfp4_mma_split_act_quant_kernel(const uint8_t* __restrict__ w_slab,
                                                         const uint8_t* __restrict__ x_fp4,
                                                         const uint8_t* __restrict__ x_sf,
                                                         const float* __restrict__ x_outer,
                                                         float* __restrict__ tmp_part,
                                                         uint8_t* __restrict__ low_fp4,
                                                         uint8_t* __restrict__ low_sf,
                                                         float* __restrict__ low_outer,
                                                         float* __restrict__ scatter,
                                                         int* __restrict__ done_cnt,
                                                         int M, int K, int down_rows) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row0 = blockIdx.x * 16;
    const int split_id = blockIdx.y; // 0..7
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int n64   = K >> 6;
    const int k_begin = (split_id * n64) / kHcDownSplits;
    const int k_end   = ((split_id + 1) * n64) / kHcDownSplits;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(down_rows, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(down_rows, K));

    const int r0   = row0 + group;
    const int r1   = r0 + 8;
    const int r0_c = min(r0, down_rows - 1);
    const int r1_c = min(r1, down_rows - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

    float sum[4] = {};
    if ((K & 127) == 0 && (k_begin & 1) == 0 && (k_end & 1) == 0) {
        const int k128_begin = k_begin >> 1;
        const int k128_end   = k_end >> 1;
        #pragma unroll 2
        for (int k128 = k128_begin + warp; k128 < k128_end; k128 += 4) {
            const size_t off64 = size_t(k128) * 64;
            const size_t off8  = size_t(k128) * 8;
            uint32_t a0_e, a2_e, a0_o, a2_o;
            uint32_t b0_e, b2_e, b0_o, b2_o;
            uint32_t x0_e, x1_e, x0_o, x1_o;
            load_2k64_u4(a_fp4, off64, tid, a0_e, a2_e, a0_o, a2_o);
            load_2k64_u4(b_fp4, off64, tid, b0_e, b2_e, b0_o, b2_o);
            load_2k64_u4(xf_self, off64, tid, x0_e, x1_e, x0_o, x1_o);
            const uint2 ws2 = __ldg(reinterpret_cast<const uint2*>(sf_row + off8));
            const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_self + off8));
            mma_m16n8k64_acc(sum, a0_e, b0_e, a2_e, b2_e, sanitize_ue4m3x4(ws2.x), x0_e, x1_e, xs2.x);
            mma_m16n8k64_acc(sum, a0_o, b0_o, a2_o, b2_o, sanitize_ue4m3x4(ws2.y), x0_o, x1_o, xs2.y);
        }
    } else {
        #pragma unroll 4
        for (int k64 = k_begin + warp; k64 < k_end; k64 += 4) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
            const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
            const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 4 * tid));
            const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16 + 4 * tid));
            const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_self + off4));
            mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
        }
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    __shared__ float s_red[4][16][8];
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();

    const size_t total = size_t(M) * down_rows;
    if (warp == 0) {
        const float sc0 = w_s2 * ((col0 < M) ? __ldg(x_outer + col0) : 0.0f);
        const float sc1 = w_s2 * ((col1 < M) ? __ldg(x_outer + col1) : 0.0f);
        float* dst = tmp_part + size_t(split_id) * total;
        if (r0 < down_rows) {
            if (col0 < M) dst[size_t(col0) * down_rows + r0] = (s_red[0][group][col0] + s_red[1][group][col0] + s_red[2][group][col0] + s_red[3][group][col0]) * sc0;
            if (col1 < M) dst[size_t(col1) * down_rows + r0] = (s_red[0][group][col1] + s_red[1][group][col1] + s_red[2][group][col1] + s_red[3][group][col1]) * sc1;
        }
        if (r1 < down_rows) {
            if (col0 < M) dst[size_t(col0) * down_rows + r1] = (s_red[0][group + 8][col0] + s_red[1][group + 8][col0] + s_red[2][group + 8][col0] + s_red[3][group + 8][col0]) * sc0;
            if (col1 < M) dst[size_t(col1) * down_rows + r1] = (s_red[0][group + 8][col1] + s_red[1][group + 8][col1] + s_red[2][group + 8][col1] + s_red[3][group + 8][col1]) * sc1;
        }
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (warp == 0 && lane == 0) {
        int old = 0;
        asm volatile("atom.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(done_cnt) : "memory");
        const int last = (old == int(gridDim.x * gridDim.y) - 1) ? 1 : 0;
        if (last) *done_cnt = 0;
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last arriving CTA reduces all 8 splits + SiLU + scatter + NVFP4 quant (1 warp = 1 token, zero __syncthreads!).
    // Reads tmp_part via coherent L2 global loads (never __ldg).
    for (int m = warp; m < M; m += 4) {
        const size_t base = size_t(m) * down_rows;
        float act[8];
        float bm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = 0.0f;
            const size_t idx = base + size_t(lane * 8 + j);
            #pragma unroll
            for (int s = 0; s < kHcDownSplits; ++s) {
                v += tmp_part[size_t(s) * total + idx];
            }
            const float vm = v * 0.25f;
            const float a = vm * sigmoid_f(vm);
            act[j] = a;
            bm = fmaxf(bm, fabsf(a));
        }
        if (lane < 4 && (256 + lane) < down_rows) {
            float vs = 0.0f;
            const size_t idx = base + size_t(256 + lane);
            #pragma unroll
            for (int s = 0; s < kHcDownSplits; ++s) {
                vs += tmp_part[size_t(s) * total + idx];
            }
            scatter[size_t(m) * 4 + lane] = 2.0f * sigmoid_f(vs * 0.25f);
        }

        float amax = bm;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float outer = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (lane == 0) low_outer[m] = outer;
        const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;

        // Adjacent lanes (2k, 2k+1) share one 16-element NVFP4 scale block.
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        if (outer > 0.0f && bm > 0.0f) {
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
        }
        if ((lane & 1) == 0) low_sf[size_t(m) * 16 + (lane >> 1)] = sf_byte;
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;

        uint16_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }" : "=h"(p0) : "f"(act[0] * inv), "f"(act[1] * inv));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }" : "=h"(p1) : "f"(act[2] * inv), "f"(act[3] * inv));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }" : "=h"(p2) : "f"(act[4] * inv), "f"(act[5] * inv));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }" : "=h"(p3) : "f"(act[6] * inv), "f"(act[7] * inv));
        const uint32_t packed4 = (uint32_t(p0 & 0xFFu)) |
                                 (uint32_t(p1 & 0xFFu) << 8) |
                                 (uint32_t(p2 & 0xFFu) << 16) |
                                 (uint32_t(p3 & 0xFFu) << 24);
        reinterpret_cast<uint32_t*>(low_fp4 + size_t(m) * 128)[lane] = packed4;
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)tmp_part;
    (void)low_fp4; (void)low_sf; (void)low_outer; (void)scatter; (void)done_cnt;
    (void)M; (void)K; (void)down_rows;
#endif
}

// Prefill fused HC low activation + scatter + NVFP4 quantization (Grid: M, Block: 256, rank == 256, streams == 4).
__global__ void hc_low_act_quant_prefill_kernel(const float* __restrict__ down_out,
                                                uint8_t* __restrict__ low_fp4,
                                                uint8_t* __restrict__ low_sf,
                                                float* __restrict__ low_outer,
                                                float* __restrict__ scatter,
                                                int M, int down_rows, bool merged) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = down_out + size_t(m) * down_rows;

    const float vm = __ldg(row + tid) * 0.25f;
    const float act = vm * sigmoid_f(vm);
    if (merged && tid < 4 && (256 + tid) < down_rows) {
        scatter[size_t(m) * 4 + tid] = 2.0f * sigmoid_f(__ldg(row + 256 + tid) * 0.25f);
    }

    float amax = fabsf(act);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) {
            const float outer = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            low_outer[m] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    float bm = fabsf(act);
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    uint8_t sf_byte = 0;
    if (outer > 0.0f && bm > 0.0f) {
        const float sc = bm * inv_6_outer;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t enc = 0;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
        sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
        sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
    }
    if ((tid & 15) == 0) low_sf[size_t(m) * 16 + (tid >> 4)] = sf_byte;
    const float sf_f32 = decode_f8_e4m3_one(sf_byte);
    const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
    const float qv0 = act * inv;
    const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
    if ((tid & 1) == 0) {
        uint8_t packed = 0;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t pair = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(pair) : "f"(qv0), "f"(qv1));
        packed = static_cast<uint8_t>(pair & 0xFFu);
#else
        packed = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(qv0) | (nvfp4::encode_e2m1_rn(qv1) << 4));
#endif
        low_fp4[size_t(m) * 128 + (tid >> 1)] = packed;
    }
}

// ============================================================================
// 5b. M=2..8 Fused NVFP4 HC Up Reduce reading pre-quantized low_fp4 + compact FP16 norm_h
// Zero redundant quantization across the 128 CTAs and 2x less norm bandwidth!
// ============================================================================
__global__ void hc_up_reduce_nvfp4_mma_fp4_kernel(const uint8_t* __restrict__ w_slab,
                                                  const uint8_t* __restrict__ low_fp4,
                                                  const uint8_t* __restrict__ low_sf,
                                                  const float* __restrict__ low_outer,
                                                  const __half* __restrict__ normalized_h,
                                                  float* __restrict__ hidden,
                                                  int M, int width,
                                                  uint8_t* __restrict__ hid_fp4,
                                                  uint8_t* __restrict__ hid_sf,
                                                  float* __restrict__ hid_outer,
                                                  float fixed_outer) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y; // 0..3 == stream index
    const int group    = lane >> 2;   // 0..7
    const int tid      = lane & 3;    // 0..3
    const int col_base = blockIdx.x * 16;

    const int tot_rows = 4 * width;
    const size_t fp4_rb = 128;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const size_t sf_rb  = 16;
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));

    const int r0 = warp * width + col_base + group;
    const int r1 = r0 + 8;
    const uint8_t* a_fp4  = w_slab + size_t(r0) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1 : r0) * sf_rb;
    const int tok_self    = (group < M) ? group : 0;
    const uint8_t* lf_self = low_fp4 + size_t(tok_self) * 128;
    const uint8_t* ls_self = low_sf  + size_t(tok_self) * 16;

    // Preload all 4 weight tiles (2x k128 = 256 elems) BEFORE pdl_wait() to hide DRAM latency behind HC down!
    uint32_t a0_e0, a2_e0, a0_o0, a2_o0, b0_e0, b2_e0, b0_o0, b2_o0;
    uint32_t a0_e1, a2_e1, a0_o1, a2_o1, b0_e1, b2_e1, b0_o1, b2_o1;
    load_2k64_u4(a_fp4, 0, tid, a0_e0, a2_e0, a0_o0, a2_o0);
    load_2k64_u4(b_fp4, 0, tid, b0_e0, b2_e0, b0_o0, b2_o0);
    load_2k64_u4(a_fp4, 64, tid, a0_e1, a2_e1, a0_o1, a2_o1);
    load_2k64_u4(b_fp4, 64, tid, b0_e1, b2_e1, b0_o1, b2_o1);
    const uint2 ws0 = __ldg(reinterpret_cast<const uint2*>(sf_row + 0));
    const uint2 ws1 = __ldg(reinterpret_cast<const uint2*>(sf_row + 8));

    pdl_wait();

    float sum[4] = {};
    {
        uint32_t x0_e, x1_e, x0_o, x1_o;
        load_2k64_u4(lf_self, 0, tid, x0_e, x1_e, x0_o, x1_o);
        const uint2 xs0 = __ldg(reinterpret_cast<const uint2*>(ls_self + 0));
        mma_m16n8k64_acc(sum, a0_e0, b0_e0, a2_e0, b2_e0, sanitize_ue4m3x4(ws0.x), x0_e, x1_e, xs0.x);
        mma_m16n8k64_acc(sum, a0_o0, b0_o0, a2_o0, b2_o0, sanitize_ue4m3x4(ws0.y), x0_o, x1_o, xs0.y);
        load_2k64_u4(lf_self, 64, tid, x0_e, x1_e, x0_o, x1_o);
        const uint2 xs1 = __ldg(reinterpret_cast<const uint2*>(ls_self + 8));
        mma_m16n8k64_acc(sum, a0_e1, b0_e1, a2_e1, b2_e1, sanitize_ue4m3x4(ws1.x), x0_e, x1_e, xs1.x);
        mma_m16n8k64_acc(sum, a0_o1, b0_o1, a2_o1, b2_o1, sanitize_ue4m3x4(ws1.y), x0_o, x1_o, xs1.y);
    }

    __shared__ float s_h[4][8][16];
    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    if (col0 < M) {
        const float sc0 = w_s2 * __ldg(low_outer + col0);
        s_h[warp][col0][group]     = sum[0] * sc0;
        s_h[warp][col0][group + 8] = sum[2] * sc0;
    }
    if (col1 < M) {
        const float sc1 = w_s2 * __ldg(low_outer + col1);
        s_h[warp][col1][group]     = sum[1] * sc1;
        s_h[warp][col1][group + 8] = sum[3] * sc1;
    }
    __syncthreads();

    const int flat = warp * 32 + lane;
    const bool active = (flat < M * 16);
    const int t = flat >> 4;
    const int loc = flat & 15;
    float hv = 0.0f;
    if (active) {
        float h = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float x = __half2float(__ldg(normalized_h + (size_t(t) * 4 + st) * width + col_base + loc));
            h = fmaf(x, sigmoid_f(s_h[st][t][loc]), h);
        }
        hv = h * 0.25f;
        hidden[size_t(t) * width + col_base + loc] = hv;
    }
    if (hid_fp4 != nullptr) {
        // 16 contiguous columns (loc = 0..15) form 1 exact NVFP4 scale block in one half-warp!
        float bm = fabsf(hv);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        const float inv_6_outer = 1.0f / (6.0f * fixed_outer);
        if (bm > 0.0f) {
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
        }
        if (active && loc == 0) {
            hid_sf[size_t(t) * (width >> 4) + blockIdx.x] = sf_byte;
            if (blockIdx.x == 0) hid_outer[t] = fixed_outer;
        }
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f) ? (1.0f / (sf_f32 * fixed_outer)) : 0.0f;
        const float qv0 = hv * inv;
        const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
        if (active && (loc & 1) == 0) {
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(qv0), "f"(qv1));
            hid_fp4[size_t(t) * (width >> 1) + blockIdx.x * 8 + (loc >> 1)] = static_cast<uint8_t>(pair & 0xFFu);
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)low_fp4; (void)low_sf; (void)low_outer; (void)normalized_h; (void)hidden; (void)M; (void)width;
    (void)hid_fp4; (void)hid_sf; (void)hid_outer; (void)fixed_outer;
#endif
}

// ============================================================================
// 5c. M=2..8 Fused NVFP4 HC Up Reduce (FP32 d_low from cluster HC down + compact FP16 norm_h)
// Preloads ALL 4 weight tiles BEFORE pdl_wait() so 100% of weight DRAM fetch hides behind HC down!
// ============================================================================
__global__ void hc_up_reduce_nvfp4_mma_h2_kernel(const uint8_t* __restrict__ w_slab,
                                                 const float* __restrict__ d_low,
                                                 const __half* __restrict__ normalized_h,
                                                 float* __restrict__ hidden,
                                                 int M, int width) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y; // 0..3 == stream index
    const int group    = lane >> 2;   // 0..7
    const int tid      = lane & 3;    // 0..3
    const int col_base = blockIdx.x * 16;

    const int tot_rows = 4 * width;
    const size_t fp4_rb = 128;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const size_t sf_rb  = 16;
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));

    const int r0 = warp * width + col_base + group;
    const int r1 = r0 + 8;
    const uint8_t* a_fp4  = w_slab + size_t(r0) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1 : r0) * sf_rb;

    // Preload ALL 4 weight tiles (256 elems = 128 B/row) BEFORE pdl_wait()!
    uint32_t a0_e0, a2_e0, a0_o0, a2_o0, b0_e0, b2_e0, b0_o0, b2_o0;
    uint32_t a0_e1, a2_e1, a0_o1, a2_o1, b0_e1, b2_e1, b0_o1, b2_o1;
    load_2k64_u4(a_fp4, 0, tid, a0_e0, a2_e0, a0_o0, a2_o0);
    load_2k64_u4(b_fp4, 0, tid, b0_e0, b2_e0, b0_o0, b2_o0);
    load_2k64_u4(a_fp4, 64, tid, a0_e1, a2_e1, a0_o1, a2_o1);
    load_2k64_u4(b_fp4, 64, tid, b0_e1, b2_e1, b0_o1, b2_o1);
    const uint2 ws0 = __ldg(reinterpret_cast<const uint2*>(sf_row + 0));
    const uint2 ws1 = __ldg(reinterpret_cast<const uint2*>(sf_row + 8));

    pdl_wait();

    __shared__ uint8_t s_low_fp4[8][128];
    __shared__ uint8_t s_low_sf[8][16];
    __shared__ float s_low_outer[8];
    __shared__ float s_h[4][8][16];

    for (int t = warp; t < M; t += 4) {
        const float* lrow = d_low + size_t(t) * 256;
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
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(vals[p].x * inv), "f"(vals[p].y * inv));
            s_low_fp4[t][(b << 3) + q_lane] = static_cast<uint8_t>(pair & 0xFFu);
        }
    }
    __syncthreads();

    const int tok_self = (group < M) ? group : 0;
    float sum[4] = {};
    {
        const uint32_t xq0_0 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][0  + 4 * tid]);
        const uint32_t xq1_0 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][16 + 4 * tid]);
        const uint32_t xs_0  = *reinterpret_cast<const uint32_t*>(&s_low_sf[tok_self][0]);
        mma_m16n8k64_acc(sum, a0_e0, b0_e0, a2_e0, b2_e0, sanitize_ue4m3x4(ws0.x), xq0_0, xq1_0, xs_0);

        const uint32_t xq0_1 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][32 + 4 * tid]);
        const uint32_t xq1_1 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][48 + 4 * tid]);
        const uint32_t xs_1  = *reinterpret_cast<const uint32_t*>(&s_low_sf[tok_self][4]);
        mma_m16n8k64_acc(sum, a0_o0, b0_o0, a2_o0, b2_o0, sanitize_ue4m3x4(ws0.y), xq0_1, xq1_1, xs_1);

        const uint32_t xq0_2 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][64 + 4 * tid]);
        const uint32_t xq1_2 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][80 + 4 * tid]);
        const uint32_t xs_2  = *reinterpret_cast<const uint32_t*>(&s_low_sf[tok_self][8]);
        mma_m16n8k64_acc(sum, a0_e1, b0_e1, a2_e1, b2_e1, sanitize_ue4m3x4(ws1.x), xq0_2, xq1_2, xs_2);

        const uint32_t xq0_3 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][96  + 4 * tid]);
        const uint32_t xq1_3 = *reinterpret_cast<const uint32_t*>(&s_low_fp4[tok_self][112 + 4 * tid]);
        const uint32_t xs_3  = *reinterpret_cast<const uint32_t*>(&s_low_sf[tok_self][12]);
        mma_m16n8k64_acc(sum, a0_o1, b0_o1, a2_o1, b2_o1, sanitize_ue4m3x4(ws1.y), xq0_3, xq1_3, xs_3);
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    if (col0 < M) {
        const float sc0 = w_s2 * s_low_outer[col0];
        s_h[warp][col0][group]     = sum[0] * sc0;
        s_h[warp][col0][group + 8] = sum[2] * sc0;
    }
    if (col1 < M) {
        const float sc1 = w_s2 * s_low_outer[col1];
        s_h[warp][col1][group]     = sum[1] * sc1;
        s_h[warp][col1][group + 8] = sum[3] * sc1;
    }
    __syncthreads();

    const int flat = warp * 32 + lane;
    if (flat < M * 16) {
        const int t = flat >> 4;
        const int loc = flat & 15;
        float h = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float x = __half2float(__ldg(normalized_h + (size_t(t) * 4 + st) * width + col_base + loc));
            h = fmaf(x, sigmoid_f(s_h[st][t][loc]), h);
        }
        hidden[size_t(t) * width + col_base + loc] = h * 0.25f;
    }
    pdl_trigger();
#else
    (void)w_slab; (void)d_low; (void)normalized_h; (void)hidden; (void)M; (void)width;
#endif
}

// ============================================================================
// 5. M=2..8 Fused NVFP4 HC Up Reduce (128 CTAs x 4 warps, runtime M, 3.3 KiB SMEM)
// ============================================================================
__global__ void hc_up_reduce_nvfp4_mma_kernel(const uint8_t* __restrict__ w_slab,
                                              const float* __restrict__ d_low,
                                              const float* __restrict__ normalized,
                                              float* __restrict__ hidden,
                                              int M, int width) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y; // 0..3 == stream index
    const int group    = lane >> 2;   // 0..7
    const int tid      = lane & 3;    // 0..3
    const int col_base = blockIdx.x * 16;

    __shared__ uint8_t s_low_fp4[8][128];
    __shared__ uint8_t s_low_sf[8][16];
    __shared__ float s_low_outer[8];
    __shared__ float s_h[4][8][16];

    for (int t = warp; t < M; t += 4) {
        const float* lrow = d_low + size_t(t) * 256;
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
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(vals[p].x * inv), "f"(vals[p].y * inv));
            s_low_fp4[t][(b << 3) + q_lane] = static_cast<uint8_t>(pair & 0xFFu);
        }
    }
    __syncthreads();

    const int tot_rows = 4 * width;
    const size_t fp4_rb = 128;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const size_t sf_rb  = 16;
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));

    const int r0 = warp * width + col_base + group;
    const int r1 = r0 + 8;
    const uint8_t* a_fp4  = w_slab + size_t(r0) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1 : r0) * sf_rb;
    const int tok_self    = (group < M) ? group : 0;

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
    if (col0 < M) {
        const float sc0 = w_s2 * s_low_outer[col0];
        s_h[warp][col0][group]     = sum[0] * sc0;
        s_h[warp][col0][group + 8] = sum[2] * sc0;
    }
    if (col1 < M) {
        const float sc1 = w_s2 * s_low_outer[col1];
        s_h[warp][col1][group]     = sum[1] * sc1;
        s_h[warp][col1][group + 8] = sum[3] * sc1;
    }
    __syncthreads();

    const int flat = warp * 32 + lane;
    if (flat < M * 16) {
        const int t = flat >> 4;
        const int loc = flat & 15;
        float h = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float x = __ldg(normalized + (size_t(t) * 4 + st) * width + col_base + loc);
            h = fmaf(x, sigmoid_f(s_h[st][t][loc]), h);
        }
        hidden[size_t(t) * width + col_base + loc] = h * 0.25f;
    }
#else
    (void)w_slab; (void)d_low; (void)normalized; (void)hidden; (void)M; (void)width;
#endif
}

// ============================================================================
// 6. M=2..8 Fused Shared-Expert Gate+Up+SwiGLU NVFP4 MMA (runtime M, 1 kernel!)
// ============================================================================
__global__ void shexp_fused_gate_up_nvfp4_mma_kernel(const uint8_t* __restrict__ g_slab,
                                                     const uint8_t* __restrict__ u_slab,
                                                     const uint8_t* __restrict__ x_fp4,
                                                     const uint8_t* __restrict__ x_sf,
                                                     const float* __restrict__ x_outer,
                                                     float* __restrict__ out,
                                                     int M, int K, int ff_dim) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row_base = blockIdx.x * 8;
    if (row_base >= ff_dim) return;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;
    const int row   = row_base + group;
    const int row_c = min(row, ff_dim - 1);
    const int n64   = K >> 6;

    const size_t fp4_rb   = nvfp4::fp4_row_bytes(K);
    const size_t sf_off   = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb    = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    const uint8_t* g_fp4  = g_slab + size_t(row_c) * fp4_rb;
    const uint8_t* u_fp4  = u_slab + size_t(row_c) * fp4_rb;
    const uint8_t* sf_row = ((tid & 1) ? (u_slab + sf_off) : (g_slab + sf_off)) + size_t(row_c) * sf_rb;

    const int tok_self = (group < M) ? group : 0;
    const uint8_t* xf_self = x_fp4 + size_t(tok_self) * fp4_rb;
    const uint8_t* xs_self = x_sf  + size_t(tok_self) * sf_rb;

    pdl_wait();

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
        const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 4 * tid));
        const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_self + off32 + 16 + 4 * tid));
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
        if (col0 < M) {
            const float xo = __ldg(x_outer + col0);
            const float gv = (s_g[0][group][col0] + s_g[1][group][col0] + s_g[2][group][col0] + s_g[3][group][col0]) * (g_s2 * xo);
            const float uv = (s_u[0][group][col0] + s_u[1][group][col0] + s_u[2][group][col0] + s_u[3][group][col0]) * (u_s2 * xo);
            out[size_t(col0) * ff_dim + row] = (gv * sigmoid_f(gv)) * uv;
        }
        if (col1 < M) {
            const float xo = __ldg(x_outer + col1);
            const float gv = (s_g[0][group][col1] + s_g[1][group][col1] + s_g[2][group][col1] + s_g[3][group][col1]) * (g_s2 * xo);
            const float uv = (s_u[0][group][col1] + s_u[1][group][col1] + s_u[2][group][col1] + s_u[3][group][col1]) * (u_s2 * xo);
            out[size_t(col1) * ff_dim + row] = (gv * sigmoid_f(gv)) * uv;
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)g_slab; (void)u_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)out; (void)M; (void)K; (void)ff_dim;
#endif
}

// ============================================================================
// 6b. M=2..8 Fused Shared-Expert Down NVFP4 MMA (quantizes x[M, 512] in SMEM!)
// Grid: (width / 16 = 128), Block: (32, 4). Eliminates 40 quant launches/step!
// ============================================================================
__global__ void shexp_down_nvfp4_mma_kernel(const uint8_t* __restrict__ w_slab,
                                            const float* __restrict__ x_f32,
                                            float* __restrict__ y,
                                            int M, int width,
                                            const float* __restrict__ shexp_logit) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row0 = blockIdx.x * 16;
    if (row0 >= width) return;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int group = lane >> 2;
    const int tid   = lane & 3;

    alignas(16) __shared__ uint8_t s_xfp4[8][256];
    alignas(16) __shared__ uint8_t s_xsf[8][32];
    __shared__ float s_xout[8];

    const size_t fp4_rb = 256;
    const size_t sf_off = nvfp4::sf_offset(width, 512);
    const size_t sf_rb  = 32;
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(width, 512));

    pdl_wait();

    // Step 1: 4 warps cooperatively quantize x_f32[0..M-1][512] into 2.3 KiB SMEM.
    // Each warp processes tokens warp, warp+4; 32 lanes x 4 float4s = 512 floats (4 lanes = 16-elem block!).
    for (int t = warp; t < M; t += 4) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(t) * 512);
        float4 vals[4];
        float amax = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i4 = p * 32 + lane;
            vals[p] = __ldg(x4 + i4);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vals[p].x), fabsf(vals[p].y)),
                                     fmaxf(fabsf(vals[p].z), fabsf(vals[p].w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float outer = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (lane == 0) s_xout[t] = outer;
        const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_xfp4[t]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i4 = p * 32 + lane;
            const float4 v = vals[p];
            float bm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            uint8_t sf_byte = 0;
            if (outer > 0.0f && bm > 0.0f) {
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
            }
            if ((lane & 3) == 0) s_xsf[t][i4 >> 2] = sf_byte;
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t p0 = 0, p1 = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p0) : "f"(v.x * inv), "f"(v.y * inv));
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(p1) : "f"(v.z * inv), "f"(v.w * inv));
            dst16[i4] = static_cast<uint16_t>((p0 & 0xFFu) | ((p1 & 0xFFu) << 8));
        }
    }
    __syncthreads();

    // Step 2: 4 warps split K=512 (8 k64 tiles -> 2 k64s per warp).
    const int r0 = row0 + group;
    const int r1 = r0 + 8;
    const int r0_c = min(r0, width - 1);
    const int r1_c = min(r1, width - 1);
    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;
    const int tok_self = (group < M) ? group : 0;

    float sum[4] = {};
    #pragma unroll
    for (int k64 = warp; k64 < 8; k64 += 4) {
        const size_t off32 = size_t(k64) * 32;
        const size_t off4  = size_t(k64) * 4;
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + off32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + off32 + 16 + 4 * tid));
        const uint32_t w_scales = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + off4)));
        const uint32_t xq0 = *reinterpret_cast<const uint32_t*>(&s_xfp4[tok_self][off32 + 4 * tid]);
        const uint32_t xq1 = *reinterpret_cast<const uint32_t*>(&s_xfp4[tok_self][off32 + 16 + 4 * tid]);
        const uint32_t x_scales = *reinterpret_cast<const uint32_t*>(&s_xsf[tok_self][off4]);
        mma_m16n8k64_acc(sum, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
    }

    __shared__ float s_red[4][16][8];
    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    s_red[warp][group][col0]     = sum[0];
    s_red[warp][group][col1]     = sum[1];
    s_red[warp][group + 8][col0] = sum[2];
    s_red[warp][group + 8][col1] = sum[3];
    __syncthreads();

    if (warp == 0) {
        const float gate0 = (shexp_logit && col0 < M) ? sigmoid_f(__ldg(shexp_logit + col0)) : 1.0f;
        const float gate1 = (shexp_logit && col1 < M) ? sigmoid_f(__ldg(shexp_logit + col1)) : 1.0f;
        const float sc0 = (col0 < M) ? (w_s2 * s_xout[col0] * gate0) : 0.0f;
        const float sc1 = (col1 < M) ? (w_s2 * s_xout[col1] * gate1) : 0.0f;
        if (r0 < width) {
            if (col0 < M) y[size_t(col0) * width + r0] = (s_red[0][group][col0] + s_red[1][group][col0] + s_red[2][group][col0] + s_red[3][group][col0]) * sc0;
            if (col1 < M) y[size_t(col1) * width + r0] = (s_red[0][group][col1] + s_red[1][group][col1] + s_red[2][group][col1] + s_red[3][group][col1]) * sc1;
        }
        if (r1 < width) {
            if (col0 < M) y[size_t(col0) * width + r1] = (s_red[0][group + 8][col0] + s_red[1][group + 8][col0] + s_red[2][group + 8][col0] + s_red[3][group + 8][col0]) * sc0;
            if (col1 < M) y[size_t(col1) * width + r1] = (s_red[0][group + 8][col1] + s_red[1][group + 8][col1] + s_red[2][group + 8][col1] + s_red[3][group + 8][col1]) * sc1;
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_slab; (void)x_f32; (void)y; (void)M; (void)width; (void)shexp_logit;
#endif
}

// ============================================================================
// 6c. Prefill (M > 8) Fused NVFP4 HC Up + Stream Reduction (eliminates d_gate!)
// Grid: (width / 16, (M + 31) / 32), Block: (32, 4) = 1 warp per stream!
// Eliminates writing + reading 64 MiB d_gate per mixer in 2048-token chunks!
// ============================================================================
__global__ void hc_up_reduce_nvfp4_mma_prefill_kernel(const uint8_t* __restrict__ w_slab,
                                                      const uint8_t* __restrict__ low_fp4,
                                                      const uint8_t* __restrict__ low_sf,
                                                      const float* __restrict__ low_outer,
                                                      const float* __restrict__ normalized,
                                                      float* __restrict__ hidden,
                                                      int M, int width) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int col_base = blockIdx.x * 16;
    const int tok_cta  = blockIdx.y * 32;
    if (col_base >= width || tok_cta >= M) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3 == stream index
    const int lid   = warp * 32 + lane; // 0..127
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;    // 0..3

    __shared__ uint32_t s_low_fp4[32][32]; // 32 toks x 128 B = 4 KiB
    __shared__ uint32_t s_low_sf[32][4];   // 32 toks x 16 B  = 512 B
    __shared__ float s_low_out[32];        // 128 B
    __shared__ float s_h[4][32][16];       // 8 KiB (total 12.6 KiB!)

    // Cooperatively load all 32 tokens x K=256 (128B fp4 = 8 uint4s/tok -> 256 uint4s across 128 threads = 2/thread).
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = u * 128 + lid; // 0..255
        const int lt  = idx >> 3;      // 0..31
        const int c16 = idx & 7;       // 0..7
        const int gt  = tok_cta + lt;
        const uint4 v = (gt < M)
            ? __ldg(reinterpret_cast<const uint4*>(low_fp4 + size_t(gt) * 128) + c16)
            : make_uint4(0, 0, 0, 0);
        s_low_fp4[lt][c16 * 4 + 0] = v.x;
        s_low_fp4[lt][c16 * 4 + 1] = v.y;
        s_low_fp4[lt][c16 * 4 + 2] = v.z;
        s_low_fp4[lt][c16 * 4 + 3] = v.w;
    }
    if (lid < 32) {
        const int gt = tok_cta + lid;
        const uint4 sv = (gt < M)
            ? __ldg(reinterpret_cast<const uint4*>(low_sf + size_t(gt) * 16))
            : make_uint4(0, 0, 0, 0);
        s_low_sf[lid][0] = sv.x;
        s_low_sf[lid][1] = sv.y;
        s_low_sf[lid][2] = sv.z;
        s_low_sf[lid][3] = sv.w;
    } else if (lid < 64) {
        const int lt = lid - 32;
        const int gt = tok_cta + lt;
        s_low_out[lt] = (gt < M) ? __ldg(low_outer + gt) : 0.0f;
    }
    __syncthreads();

    const int tot_rows = 4 * width;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));
    const int r0 = warp * width + col_base + group;
    const int r1 = r0 + 8;
    const uint8_t* a_fp4  = w_slab + size_t(r0) * 128;
    const uint8_t* b_fp4  = w_slab + size_t(r1) * 128;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1 : r0) * 16;

    float acc[4][4] = {};
    #pragma unroll
    for (int k64 = 0; k64 < 4; ++k64) {
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + k64 * 32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + k64 * 32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + k64 * 32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + k64 * 32 + 16 + 4 * tid));
        const uint32_t ws = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + k64 * 4)));
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lt = nt * 8 + group;
            mma_m16n8k64_acc(acc[nt], q0, q1, q2, q3, ws,
                             s_low_fp4[lt][k64 * 8 + tid],
                             s_low_fp4[lt][k64 * 8 + 4 + tid],
                             s_low_sf[lt][k64]);
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lt0 = nt * 8 + 2 * tid;
        const int lt1 = lt0 + 1;
        const float sc0 = w_s2 * s_low_out[lt0];
        const float sc1 = w_s2 * s_low_out[lt1];
        s_h[warp][lt0][group]     = acc[nt][0] * sc0;
        s_h[warp][lt0][group + 8] = acc[nt][2] * sc0;
        s_h[warp][lt1][group]     = acc[nt][1] * sc1;
        s_h[warp][lt1][group + 8] = acc[nt][3] * sc1;
    }
    __syncthreads();

    // 128 threads reduce 32 * 16 = 512 outputs (4 outputs per thread).
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int flat = u * 128 + lid;
        const int lt   = flat >> 4; // 0..31
        const int loc  = flat & 15; // 0..15
        const int gt   = tok_cta + lt;
        if (gt < M) {
            float h = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float x = __ldg(normalized + (size_t(gt) * 4 + st) * width + col_base + loc);
                h = fmaf(x, sigmoid_f(s_h[st][lt][loc]), h);
            }
            hidden[size_t(gt) * width + col_base + loc] = h * 0.25f;
        }
    }
#else
    (void)w_slab; (void)low_fp4; (void)low_sf; (void)low_outer; (void)normalized; (void)hidden; (void)M; (void)width;
#endif
}

// Prefill fused NVFP4 HC Up + Stream Reduction reading compact FP16 norm_h (2x less norm bandwidth!).
__global__ void hc_up_reduce_nvfp4_mma_prefill_h2_kernel(const uint8_t* __restrict__ w_slab,
                                                         const uint8_t* __restrict__ low_fp4,
                                                         const uint8_t* __restrict__ low_sf,
                                                         const float* __restrict__ low_outer,
                                                         const __half* __restrict__ normalized_h,
                                                         float* __restrict__ hidden,
                                                         int M, int width) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int col_base = blockIdx.x * 16;
    const int tok_cta  = blockIdx.y * 32;
    if (col_base >= width || tok_cta >= M) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3 == stream index
    const int lid   = warp * 32 + lane; // 0..127
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;    // 0..3

    __shared__ uint32_t s_low_fp4[32][36]; // padded stride 36 (16-byte aligned, bank-conflict free!)
    __shared__ uint32_t s_low_sf[32][4];
    __shared__ float s_low_out[32];
    __shared__ float s_h[4][32][16];

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = u * 128 + lid;
        const int lt  = idx >> 3;
        const int c16 = idx & 7;
        const int gt  = tok_cta + lt;
        const uint4 v = (gt < M)
            ? __ldg(reinterpret_cast<const uint4*>(low_fp4 + size_t(gt) * 128) + c16)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_low_fp4[lt][c16 * 4]) = v;
    }
    if (lid < 32) {
        const int gt = tok_cta + lid;
        const uint4 sv = (gt < M)
            ? __ldg(reinterpret_cast<const uint4*>(low_sf + size_t(gt) * 16))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_low_sf[lid][0]) = sv;
    } else if (lid < 64) {
        const int lt = lid - 32;
        const int gt = tok_cta + lt;
        s_low_out[lt] = (gt < M) ? __ldg(low_outer + gt) : 0.0f;
    }
    __syncthreads();

    const int tot_rows = 4 * width;
    const size_t sf_off = nvfp4::sf_offset(tot_rows, 256);
    const float w_s2 = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(tot_rows, 256));
    const int r0 = warp * width + col_base + group;
    const int r1 = r0 + 8;
    const uint8_t* a_fp4  = w_slab + size_t(r0) * 128;
    const uint8_t* b_fp4  = w_slab + size_t(r1) * 128;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1 : r0) * 16;

    float acc[4][4] = {};
    #pragma unroll
    for (int k64 = 0; k64 < 4; ++k64) {
        const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + k64 * 32 + 4 * tid));
        const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + k64 * 32 + 4 * tid));
        const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + k64 * 32 + 16 + 4 * tid));
        const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + k64 * 32 + 16 + 4 * tid));
        const uint32_t ws = sanitize_ue4m3x4(__ldg(reinterpret_cast<const uint32_t*>(sf_row + k64 * 4)));
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lt = nt * 8 + group;
            mma_m16n8k64_acc(acc[nt], q0, q1, q2, q3, ws,
                             s_low_fp4[lt][k64 * 8 + tid],
                             s_low_fp4[lt][k64 * 8 + 4 + tid],
                             s_low_sf[lt][k64]);
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lt0 = nt * 8 + 2 * tid;
        const int lt1 = lt0 + 1;
        const float sc0 = w_s2 * s_low_out[lt0];
        const float sc1 = w_s2 * s_low_out[lt1];
        s_h[warp][lt0][group]     = acc[nt][0] * sc0;
        s_h[warp][lt0][group + 8] = acc[nt][2] * sc0;
        s_h[warp][lt1][group]     = acc[nt][1] * sc1;
        s_h[warp][lt1][group + 8] = acc[nt][3] * sc1;
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int flat = u * 128 + lid;
        const int lt   = flat >> 4;
        const int loc  = flat & 15;
        const int gt   = tok_cta + lt;
        if (gt < M) {
            float h = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float x = __half2float(__ldg(normalized_h + (size_t(gt) * 4 + st) * width + col_base + loc));
                h = fmaf(x, sigmoid_f(s_h[st][lt][loc]), h);
            }
            hidden[size_t(gt) * width + col_base + loc] = h * 0.25f;
        }
    }
#else
    (void)w_slab; (void)low_fp4; (void)low_sf; (void)low_outer; (void)normalized_h; (void)hidden; (void)M; (void)width;
#endif
}

// ============================================================================
// 7. Prefill (M > 8) Software-Pipelined 128x64 (K_TILE=128) NVFP4 Tensor Core GEMM
// 8 warps (4x2 warp tiling), 27 KiB double-buffered SMEM, 1 __syncthreads() per k128,
// 16 m16n8k64 MMAs per warp per k128, zero inner-loop FP32 FMAs!
// ============================================================================
__global__ void gemm_nvfp4_mma_prefill_128x64_kernel(const uint8_t* __restrict__ w_slab,
                                                     const uint8_t* __restrict__ x_fp4,
                                                     const uint8_t* __restrict__ x_sf,
                                                     const float* __restrict__ x_outer,
                                                     float* __restrict__ y,
                                                     int M, int N, int K) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row_cta = blockIdx.x * 128;
    const int tok_cta = blockIdx.y * 64;
    if (row_cta >= N || tok_cta >= M) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..7
    const int lid   = warp * 32 + lane; // 0..255
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;    // 0..3
    const int wm    = warp >> 1;   // 0..3 (4 row warps, 32 rows each)
    const int wn    = warp & 1;    // 0..1 (2 tok warps, 32 toks each)

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));
    const int n128      = K >> 7;

    __shared__ uint32_t s_wfp4[2][128][20];
    __shared__ uint32_t s_wsf[2][128][2];
    __shared__ uint32_t s_xfp4[2][64][20];
    __shared__ uint32_t s_xsf[2][64][2];

    // Precompute per-thread global load addresses for coalesced uint4/uint2 streaming.
    const int w_lr0 = lid >> 2;        // 0..63
    const int w_lr1 = w_lr0 + 64;      // 64..127
    const int w_c16 = lid & 3;         // 0..3
    const int w_gr0 = row_cta + w_lr0;
    const int w_gr1 = row_cta + w_lr1;
    const uint8_t* gw_p0 = (w_gr0 < N) ? (w_slab + size_t(w_gr0) * fp4_rb + size_t(w_c16) * 16) : nullptr;
    const uint8_t* gw_p1 = (w_gr1 < N) ? (w_slab + size_t(w_gr1) * fp4_rb + size_t(w_c16) * 16) : nullptr;

    const int wsf_gr = row_cta + lid;
    const uint8_t* gwsf_p = (lid < 128 && wsf_gr < N) ? (w_slab + sf_off + size_t(wsf_gr) * sf_rb) : nullptr;

    const int x_lt  = lid >> 2;        // 0..63
    const int x_c16 = lid & 3;         // 0..3
    const int x_gt  = tok_cta + x_lt;
    const uint8_t* gx_p = (x_gt < M) ? (x_fp4 + size_t(x_gt) * fp4_rb + size_t(x_c16) * 16) : nullptr;

    const int xsf_lt = lid - 128;
    const int xsf_gt = tok_cta + xsf_lt;
    const uint8_t* gxsf_p = (lid >= 128 && lid < 192 && xsf_gt < M) ? (x_sf + size_t(xsf_gt) * sf_rb) : nullptr;

    float acc[2][4][4] = {};
    uint4 rw0, rw1, rx;
    uint2 rwsf, rxsf;

    #define LOAD_STAGE(KIDX) do { \
        const size_t _o64 = size_t(KIDX) * 64; \
        const size_t _o8  = size_t(KIDX) * 8; \
        rw0  = gw_p0  ? __ldg(reinterpret_cast<const uint4*>(gw_p0 + _o64)) : make_uint4(0, 0, 0, 0); \
        rw1  = gw_p1  ? __ldg(reinterpret_cast<const uint4*>(gw_p1 + _o64)) : make_uint4(0, 0, 0, 0); \
        rwsf = gwsf_p ? __ldg(reinterpret_cast<const uint2*>(gwsf_p + _o8)) : make_uint2(0, 0); \
        rx   = gx_p   ? __ldg(reinterpret_cast<const uint4*>(gx_p + _o64))  : make_uint4(0, 0, 0, 0); \
        rxsf = gxsf_p ? __ldg(reinterpret_cast<const uint2*>(gxsf_p + _o8)) : make_uint2(0, 0); \
    } while (0)

    #define STORE_STAGE(ST) do { \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][w_lr0][w_c16 * 4]) = rw0; \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][w_lr1][w_c16 * 4]) = rw1; \
        if (lid < 128) { \
            s_wsf[(ST)][lid][0] = sanitize_ue4m3x4(rwsf.x); \
            s_wsf[(ST)][lid][1] = sanitize_ue4m3x4(rwsf.y); \
        } \
        *reinterpret_cast<uint4*>(&s_xfp4[(ST)][x_lt][x_c16 * 4]) = rx; \
        if (lid >= 128 && lid < 192) { \
            s_xsf[(ST)][xsf_lt][0] = rxsf.x; \
            s_xsf[(ST)][xsf_lt][1] = rxsf.y; \
        } \
    } while (0)

    LOAD_STAGE(0);
    STORE_STAGE(0);
    __syncthreads();

    for (int k128 = 0; k128 < n128; ++k128) {
        const int st = k128 & 1;
        if (k128 + 1 < n128) {
            LOAD_STAGE(k128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kw = sub * 8;
            uint32_t xq0[4], xq1[4], xs[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lt = wn * 32 + nt * 8 + group;
                xq0[nt] = s_xfp4[st][lt][kw + tid];
                xq1[nt] = s_xfp4[st][lt][kw + 4 + tid];
                xs[nt]  = s_xsf[st][lt][sub];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int lr0 = wm * 32 + mt * 16 + group;
                const int lr1 = lr0 + 8;
                const uint32_t q0 = s_wfp4[st][lr0][kw + tid];
                const uint32_t q1 = s_wfp4[st][lr1][kw + tid];
                const uint32_t q2 = s_wfp4[st][lr0][kw + 4 + tid];
                const uint32_t q3 = s_wfp4[st][lr1][kw + 4 + tid];
                const uint32_t ws = s_wsf[st][(tid & 1) ? lr1 : lr0][sub];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_m16n8k64_acc(acc[mt][nt], q0, q1, q2, q3, ws, xq0[nt], xq1[nt], xs[nt]);
                }
            }
        }

        if (k128 + 1 < n128) {
            STORE_STAGE((k128 + 1) & 1);
            __syncthreads();
        }
    }
    #undef LOAD_STAGE
    #undef STORE_STAGE

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gt0 = tok_cta + wn * 32 + nt * 8 + 2 * tid;
        const int gt1 = gt0 + 1;
        const float sc0 = (gt0 < M) ? (w_s2 * __ldg(x_outer + gt0)) : 0.0f;
        const float sc1 = (gt1 < M) ? (w_s2 * __ldg(x_outer + gt1)) : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = row_cta + wm * 32 + mt * 16 + group;
            const int r1 = r0 + 8;
            if (r0 < N) {
                if (gt0 < M) y[size_t(gt0) * N + r0] = acc[mt][nt][0] * sc0;
                if (gt1 < M) y[size_t(gt1) * N + r0] = acc[mt][nt][1] * sc1;
            }
            if (r1 < N) {
                if (gt0 < M) y[size_t(gt0) * N + r1] = acc[mt][nt][2] * sc0;
                if (gt1 < M) y[size_t(gt1) * N + r1] = acc[mt][nt][3] * sc1;
            }
        }
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// 7b. Prefill (M >= 128, N >= 1024) Double-Buffered 128x128 (K_TILE=128) NVFP4 GEMM
// 8 warps (4x2 warp tiling -> 32x64/warp = 32 m16n8k64 MMAs/warp/k128!), stride-20 bank-conflict-free SMEM!
// ============================================================================
__global__ void gemm_nvfp4_mma_prefill_128x128_kernel(const uint8_t* __restrict__ w_slab,
                                                      const uint8_t* __restrict__ x_fp4,
                                                      const uint8_t* __restrict__ x_sf,
                                                      const float* __restrict__ x_outer,
                                                      float* __restrict__ y,
                                                      int M, int N, int K) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row_cta = blockIdx.x * 128;
    const int tok_cta = blockIdx.y * 128;
    if (row_cta >= N || tok_cta >= M) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..7
    const int lid   = warp * 32 + lane; // 0..255
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int wm    = warp >> 1; // 0..3 (32 rows/warp)
    const int wn    = warp & 1;  // 0..1 (64 toks/warp)

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));
    const int n128      = K >> 7;

    __shared__ uint32_t s_wfp4[2][128][20]; // 20 KiB
    __shared__ uint32_t s_xfp4[2][128][20]; // 20 KiB
    __shared__ uint32_t s_wsf[2][128][2];   // 2 KiB
    __shared__ uint32_t s_xsf[2][128][2];   // 2 KiB (Total: 44 KiB -> 2 CTAs/SM on RTX 5090!)

    const int lr0 = lid >> 2;   // 0..63
    const int lr1 = lr0 + 64;   // 64..127
    const int c16 = lid & 3;    // 0..3
    const int w_gr0 = row_cta + lr0;
    const int w_gr1 = row_cta + lr1;
    const uint8_t* gw_p0 = (w_gr0 < N) ? (w_slab + size_t(w_gr0) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gw_p1 = (w_gr1 < N) ? (w_slab + size_t(w_gr1) * fp4_rb + size_t(c16) * 16) : nullptr;

    const int x_gt0 = tok_cta + lr0;
    const int x_gt1 = tok_cta + lr1;
    const uint8_t* gx_p0 = (x_gt0 < M) ? (x_fp4 + size_t(x_gt0) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gx_p1 = (x_gt1 < M) ? (x_fp4 + size_t(x_gt1) * fp4_rb + size_t(c16) * 16) : nullptr;

    const int wsf_gr = row_cta + lid;
    const uint8_t* gwsf_p = (lid < 128 && wsf_gr < N) ? (w_slab + sf_off + size_t(wsf_gr) * sf_rb) : nullptr;
    const int xsf_lt = lid - 128;
    const int xsf_gt = tok_cta + xsf_lt;
    const uint8_t* gxsf_p = (lid >= 128 && xsf_gt < M) ? (x_sf + size_t(xsf_gt) * sf_rb) : nullptr;

    float acc[2][8][4] = {};
    uint4 rw0, rw1, rx0, rx1;
    uint2 rwsf, rxsf;

    #define LOAD128_STAGE(KIDX) do { \
        const size_t _o64 = size_t(KIDX) * 64; \
        const size_t _o8  = size_t(KIDX) * 8; \
        rw0  = gw_p0  ? __ldg(reinterpret_cast<const uint4*>(gw_p0 + _o64)) : make_uint4(0, 0, 0, 0); \
        rw1  = gw_p1  ? __ldg(reinterpret_cast<const uint4*>(gw_p1 + _o64)) : make_uint4(0, 0, 0, 0); \
        rx0  = gx_p0  ? __ldg(reinterpret_cast<const uint4*>(gx_p0 + _o64)) : make_uint4(0, 0, 0, 0); \
        rx1  = gx_p1  ? __ldg(reinterpret_cast<const uint4*>(gx_p1 + _o64)) : make_uint4(0, 0, 0, 0); \
        rwsf = gwsf_p ? __ldg(reinterpret_cast<const uint2*>(gwsf_p + _o8)) : make_uint2(0, 0); \
        rxsf = gxsf_p ? __ldg(reinterpret_cast<const uint2*>(gxsf_p + _o8)) : make_uint2(0, 0); \
    } while (0)

    #define STORE128_STAGE(ST) do { \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][lr0][c16 * 4]) = rw0; \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][lr1][c16 * 4]) = rw1; \
        *reinterpret_cast<uint4*>(&s_xfp4[(ST)][lr0][c16 * 4]) = rx0; \
        *reinterpret_cast<uint4*>(&s_xfp4[(ST)][lr1][c16 * 4]) = rx1; \
        if (lid < 128) { \
            s_wsf[(ST)][lid][0] = sanitize_ue4m3x4(rwsf.x); \
            s_wsf[(ST)][lid][1] = sanitize_ue4m3x4(rwsf.y); \
        } else { \
            s_xsf[(ST)][xsf_lt][0] = rxsf.x; \
            s_xsf[(ST)][xsf_lt][1] = rxsf.y; \
        } \
    } while (0)

    LOAD128_STAGE(0);
    STORE128_STAGE(0);
    __syncthreads();

    for (int k128 = 0; k128 < n128; ++k128) {
        const int st = k128 & 1;
        if (k128 + 1 < n128) {
            LOAD128_STAGE(k128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kw = sub * 8;
            uint32_t xq0[8], xq1[8], xs[8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int lt = wn * 64 + nt * 8 + group;
                xq0[nt] = s_xfp4[st][lt][kw + tid];
                xq1[nt] = s_xfp4[st][lt][kw + 4 + tid];
                xs[nt]  = s_xsf[st][lt][sub];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = wm * 32 + mt * 16 + group;
                const int r1 = r0 + 8;
                const uint32_t q0 = s_wfp4[st][r0][kw + tid];
                const uint32_t q1 = s_wfp4[st][r1][kw + tid];
                const uint32_t q2 = s_wfp4[st][r0][kw + 4 + tid];
                const uint32_t q3 = s_wfp4[st][r1][kw + 4 + tid];
                const uint32_t ws = s_wsf[st][(tid & 1) ? r1 : r0][sub];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    mma_m16n8k64_acc(acc[mt][nt], q0, q1, q2, q3, ws, xq0[nt], xq1[nt], xs[nt]);
                }
            }
        }

        if (k128 + 1 < n128) {
            STORE128_STAGE((k128 + 1) & 1);
            __syncthreads();
        }
    }
    #undef LOAD128_STAGE
    #undef STORE128_STAGE

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int gt0 = tok_cta + wn * 64 + nt * 8 + 2 * tid;
        const int gt1 = gt0 + 1;
        const float sc0 = (gt0 < M) ? (w_s2 * __ldg(x_outer + gt0)) : 0.0f;
        const float sc1 = (gt1 < M) ? (w_s2 * __ldg(x_outer + gt1)) : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = row_cta + wm * 32 + mt * 16 + group;
            const int r1 = r0 + 8;
            if (r0 < N) {
                if (gt0 < M) y[size_t(gt0) * N + r0] = acc[mt][nt][0] * sc0;
                if (gt1 < M) y[size_t(gt1) * N + r0] = acc[mt][nt][1] * sc1;
            }
            if (r1 < N) {
                if (gt0 < M) y[size_t(gt0) * N + r1] = acc[mt][nt][2] * sc0;
                if (gt1 < M) y[size_t(gt1) * N + r1] = acc[mt][nt][3] * sc1;
            }
        }
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// 7c. Dedicated 64x64 (K_TILE=128) NVFP4 Prefill GEMM for small-N shapes (HC down N=260, shexp N=512)
// Eliminates wasted 124-row tail on N=260 and increases CTA count from 96 -> 160 on 170 SMs!
// ============================================================================
__global__ void gemm_nvfp4_mma_prefill_64x64_kernel(const uint8_t* __restrict__ w_slab,
                                                    const uint8_t* __restrict__ x_fp4,
                                                    const uint8_t* __restrict__ x_sf,
                                                    const float* __restrict__ x_outer,
                                                    float* __restrict__ y,
                                                    int M, int N, int K) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row_cta = blockIdx.x * 64;
    const int tok_cta = blockIdx.y * 64;
    if (row_cta >= N || tok_cta >= M) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int lid   = warp * 32 + lane; // 0..127
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int wm    = warp >> 1; // 0..1 (32 rows/warp)
    const int wn    = warp & 1;  // 0..1 (32 toks/warp)

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));
    const int n128      = K >> 7;

    __shared__ uint32_t s_wfp4[2][64][20]; // 10 KiB
    __shared__ uint32_t s_xfp4[2][64][20]; // 10 KiB
    __shared__ uint32_t s_wsf[2][64][2];   // 1 KiB
    __shared__ uint32_t s_xsf[2][64][2];   // 1 KiB (Total: 22 KiB!)

    const int lr0 = lid >> 2;   // 0..31
    const int lr1 = lr0 + 32;   // 32..63
    const int c16 = lid & 3;    // 0..3
    const int w_gr0 = row_cta + lr0;
    const int w_gr1 = row_cta + lr1;
    const uint8_t* gw_p0 = (w_gr0 < N) ? (w_slab + size_t(w_gr0) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gw_p1 = (w_gr1 < N) ? (w_slab + size_t(w_gr1) * fp4_rb + size_t(c16) * 16) : nullptr;
    const int x_gt0 = tok_cta + lr0;
    const int x_gt1 = tok_cta + lr1;
    const uint8_t* gx_p0 = (x_gt0 < M) ? (x_fp4 + size_t(x_gt0) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gx_p1 = (x_gt1 < M) ? (x_fp4 + size_t(x_gt1) * fp4_rb + size_t(c16) * 16) : nullptr;

    const int sf_r = lid & 63;
    const uint8_t* gwsf_p = (lid < 64 && row_cta + sf_r < N) ? (w_slab + sf_off + size_t(row_cta + sf_r) * sf_rb) : nullptr;
    const uint8_t* gxsf_p = (lid >= 64 && tok_cta + sf_r < M) ? (x_sf + size_t(tok_cta + sf_r) * sf_rb) : nullptr;

    float acc[2][4][4] = {};
    uint4 rw0, rw1, rx0, rx1;
    uint2 rwsf, rxsf;

    #define LOAD64_STAGE(KIDX) do { \
        const size_t _o64 = size_t(KIDX) * 64; \
        const size_t _o8  = size_t(KIDX) * 8; \
        rw0  = gw_p0  ? __ldg(reinterpret_cast<const uint4*>(gw_p0 + _o64)) : make_uint4(0, 0, 0, 0); \
        rw1  = gw_p1  ? __ldg(reinterpret_cast<const uint4*>(gw_p1 + _o64)) : make_uint4(0, 0, 0, 0); \
        rx0  = gx_p0  ? __ldg(reinterpret_cast<const uint4*>(gx_p0 + _o64)) : make_uint4(0, 0, 0, 0); \
        rx1  = gx_p1  ? __ldg(reinterpret_cast<const uint4*>(gx_p1 + _o64)) : make_uint4(0, 0, 0, 0); \
        rwsf = gwsf_p ? __ldg(reinterpret_cast<const uint2*>(gwsf_p + _o8)) : make_uint2(0, 0); \
        rxsf = gxsf_p ? __ldg(reinterpret_cast<const uint2*>(gxsf_p + _o8)) : make_uint2(0, 0); \
    } while (0)

    #define STORE64_STAGE(ST) do { \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][lr0][c16 * 4]) = rw0; \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][lr1][c16 * 4]) = rw1; \
        *reinterpret_cast<uint4*>(&s_xfp4[(ST)][lr0][c16 * 4]) = rx0; \
        *reinterpret_cast<uint4*>(&s_xfp4[(ST)][lr1][c16 * 4]) = rx1; \
        if (lid < 64) { \
            s_wsf[(ST)][sf_r][0] = sanitize_ue4m3x4(rwsf.x); \
            s_wsf[(ST)][sf_r][1] = sanitize_ue4m3x4(rwsf.y); \
        } else { \
            s_xsf[(ST)][sf_r][0] = rxsf.x; \
            s_xsf[(ST)][sf_r][1] = rxsf.y; \
        } \
    } while (0)

    LOAD64_STAGE(0);
    STORE64_STAGE(0);
    __syncthreads();

    for (int k128 = 0; k128 < n128; ++k128) {
        const int st = k128 & 1;
        if (k128 + 1 < n128) {
            LOAD64_STAGE(k128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kw = sub * 8;
            uint32_t xq0[4], xq1[4], xs[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lt = wn * 32 + nt * 8 + group;
                xq0[nt] = s_xfp4[st][lt][kw + tid];
                xq1[nt] = s_xfp4[st][lt][kw + 4 + tid];
                xs[nt]  = s_xsf[st][lt][sub];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = wm * 32 + mt * 16 + group;
                const int r1 = r0 + 8;
                const uint32_t q0 = s_wfp4[st][r0][kw + tid];
                const uint32_t q1 = s_wfp4[st][r1][kw + tid];
                const uint32_t q2 = s_wfp4[st][r0][kw + 4 + tid];
                const uint32_t q3 = s_wfp4[st][r1][kw + 4 + tid];
                const uint32_t ws = s_wsf[st][(tid & 1) ? r1 : r0][sub];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_m16n8k64_acc(acc[mt][nt], q0, q1, q2, q3, ws, xq0[nt], xq1[nt], xs[nt]);
                }
            }
        }

        if (k128 + 1 < n128) {
            STORE64_STAGE((k128 + 1) & 1);
            __syncthreads();
        }
    }
    #undef LOAD64_STAGE
    #undef STORE64_STAGE

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gt0 = tok_cta + wn * 32 + nt * 8 + 2 * tid;
        const int gt1 = gt0 + 1;
        const float sc0 = (gt0 < M) ? (w_s2 * __ldg(x_outer + gt0)) : 0.0f;
        const float sc1 = (gt1 < M) ? (w_s2 * __ldg(x_outer + gt1)) : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = row_cta + wm * 32 + mt * 16 + group;
            const int r1 = r0 + 8;
            if (r0 < N) {
                if (gt0 < M) y[size_t(gt0) * N + r0] = acc[mt][nt][0] * sc0;
                if (gt1 < M) y[size_t(gt1) * N + r0] = acc[mt][nt][1] * sc1;
            }
            if (r1 < N) {
                if (gt0 < M) y[size_t(gt0) * N + r1] = acc[mt][nt][2] * sc0;
                if (gt1 < M) y[size_t(gt1) * N + r1] = acc[mt][nt][3] * sc1;
            }
        }
    }
#else
    (void)w_slab; (void)x_fp4; (void)x_sf; (void)x_outer; (void)y; (void)M; (void)N; (void)K;
#endif
}

// Lightweight 64x32 prefill kernel for short prompts (9 <= M < 64).
__global__ void gemm_nvfp4_mma_prefill_64x32_kernel(const uint8_t* __restrict__ w_slab,
                                                    const uint8_t* __restrict__ x_fp4,
                                                    const uint8_t* __restrict__ x_sf,
                                                    const float* __restrict__ x_outer,
                                                    float* __restrict__ y,
                                                    int M, int N, int K) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int row_cta = blockIdx.x * 64;
    const int tok_cta = blockIdx.y * 32;
    if (row_cta >= N || tok_cta >= M) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int lid   = warp * 32 + lane;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int r0    = row_cta + warp * 16 + group;
    const int r1    = r0 + 8;
    const int r0_c  = min(r0, N - 1);
    const int r1_c  = min(r1, N - 1);
    const int n64   = K >> 6;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + nvfp4::meta_offset(N, K));

    const uint8_t* a_fp4  = w_slab + size_t(r0_c) * fp4_rb;
    const uint8_t* b_fp4  = w_slab + size_t(r1_c) * fp4_rb;
    const uint8_t* sf_row = w_slab + sf_off + size_t((tid & 1) ? r1_c : r0_c) * sf_rb;

    __shared__ uint32_t s_xfp4[32][8];
    __shared__ uint32_t s_xsf[32];
    float acc[4][4] = {};

    for (int k64 = 0; k64 < n64; ++k64) {
        const size_t off32 = size_t(k64) * 32;
        const size_t off4  = size_t(k64) * 4;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 128 + lid;
            const int lt = idx >> 3;
            const int c4 = idx & 7;
            const int gt = tok_cta + lt;
            s_xfp4[lt][c4] = (gt < M)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_fp4 + size_t(gt) * fp4_rb + off32) + c4)
                : 0u;
        }
        if (lid < 32) {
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
        for (int tn = 0; tn < 4; ++tn) {
            const int lt = tn * 8 + group;
            mma_m16n8k64_acc(acc[tn], q0, q1, q2, q3, w_scales, s_xfp4[lt][tid], s_xfp4[lt][4 + tid], s_xsf[lt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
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


// ============================================================================
// 8. M=2..8 BF16 Tensor Core (m16n8k16) Small-M GEMM (+ optional 1-row aux)
// Accelerates BF16 router+shexp_gate, ssm_ba, qsa_idx_q, and ple_proj on SM80+.
// ============================================================================
template <int SPLIT_K>
__global__ void gemm_bf16_mma_small_kernel(const uint8_t* __restrict__ w_bf16, size_t row_bytes,
                                           const uint8_t* __restrict__ w_aux_bf16,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           float* __restrict__ y_aux,
                                           int M, int K, int N) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int n_blocks = (N + 15) >> 4;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    // Extra block computes the single auxiliary BF16 row (e.g. shared-expert gate).
    if (w_aux_bf16 != nullptr && blockIdx.x == n_blocks) {
        pdl_wait();
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w_aux_bf16);
        const int n2 = K >> 1;
        const int tid = warp * 32 + lane;
        const int stride = SPLIT_K * 32;
        float acc[8] = {};
        for (int i2 = tid; i2 < n2; i2 += stride) {
            const float2 wv = __bfloat1622float2(__ldg(w2 + i2));
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(x + size_t(m) * K) + i2);
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, acc[m]));
                }
            }
        }
        __shared__ float s_aux[SPLIT_K][8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                float v = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) s_aux[warp][m] = v;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < SPLIT_K; ++w) tot += s_aux[w][lane];
            y_aux[lane] = tot;
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    const int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    pdl_wait();
    const int group = lane >> 2; // 0..7
    const int tig   = lane & 3;  // 0..3
    const int r0 = min(row0 + group, N - 1);
    const int r1 = min(row0 + group + 8, N - 1);
    const uint8_t* w0_ptr = w_bf16 + size_t(r0) * row_bytes;
    const uint8_t* w1_ptr = w_bf16 + size_t(r1) * row_bytes;
    const float* x_row = x + size_t(group < M ? group : 0) * K;

    float sum[4] = {};
    for (int k = warp * 16; k < K; k += SPLIT_K * 16) {
        const size_t o0 = size_t(k + 2 * tig) * 2;
        const size_t o1 = size_t(k + 8 + 2 * tig) * 2;
        const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + o0));
        const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + o0));
        const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + o1));
        const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + o1));
        const float2 xf0 = __ldg(reinterpret_cast<const float2*>(x_row + k + 2 * tig));
        const float2 xf1 = __ldg(reinterpret_cast<const float2*>(x_row + k + 8 + 2 * tig));
        const __nv_bfloat162 bh0 = __floats2bfloat162_rn(xf0.x, xf0.y);
        const __nv_bfloat162 bh1 = __floats2bfloat162_rn(xf1.x, xf1.y);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    __shared__ float s_acc[SPLIT_K][16][8];
    const int c0 = 2 * tig;
    const int c1 = c0 + 1;
    s_acc[warp][group][c0]     = sum[0];
    s_acc[warp][group][c1]     = sum[1];
    s_acc[warp][group + 8][c0] = sum[2];
    s_acc[warp][group + 8][c1] = sum[3];
    __syncthreads();

    if (warp == 0) {
        const int out_r0 = row0 + group;
        const int out_r1 = out_r0 + 8;
        if (out_r0 < N) {
            if (c0 < M) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < SPLIT_K; ++w) v += s_acc[w][group][c0];
                y[size_t(c0) * N + out_r0] = v;
            }
            if (c1 < M) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < SPLIT_K; ++w) v += s_acc[w][group][c1];
                y[size_t(c1) * N + out_r0] = v;
            }
        }
        if (out_r1 < N) {
            if (c0 < M) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < SPLIT_K; ++w) v += s_acc[w][group + 8][c0];
                y[size_t(c0) * N + out_r1] = v;
            }
            if (c1 < M) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < SPLIT_K; ++w) v += s_acc[w][group + 8][c1];
                y[size_t(c1) * N + out_r1] = v;
            }
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_bf16; (void)row_bytes; (void)w_aux_bf16; (void)x; (void)y; (void)y_aux; (void)M; (void)K; (void)N;
#endif
}

// ============================================================================
// 8b. M=1..8 Vectorized uint4 BF16 GEMV (+ optional 1-row aux) with PDL
// 4 warps/CTA (128 threads), 128-bit uint4 weight loads (8 BF16s/load) + float4
// activation loads via __ldg, zero pipeline drain between HC up and MoE routing.
// Requires K % 8 == 0 and 16-byte aligned w_bf16, row_bytes, w_aux_bf16, x.
// ============================================================================
template <int NT>
__global__ void __launch_bounds__(128) gemv_bf16_u4_pdl_kernel(
    const uint8_t* __restrict__ w_bf16, size_t row_bytes,
    const uint8_t* __restrict__ w_aux_bf16,
    const float* __restrict__ x,
    float* __restrict__ y, float* __restrict__ y_aux,
    int K, int N) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int b = static_cast<int>(blockIdx.x);
    const bool is_aux = (w_aux_bf16 != nullptr && b == N);
    if (b > N || (!w_aux_bf16 && b == N)) return;

    const uint8_t* row_ptr = is_aux ? w_aux_bf16 : (w_bf16 + size_t(b) * row_bytes);
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.y);
    const int n8 = K >> 3; // number of 8-BF16 (16-byte) chunks

    pdl_wait();
    const uint4* w_u4 = reinterpret_cast<const uint4*>(row_ptr);
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    for (int c = tid; c < n8; c += 128) {
        const uint4 wr = __ldg(w_u4 + c);
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
        const float2 w45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.z));
        const float2 w67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.w));
        const int x_off = c << 3;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* xt = x + size_t(t) * K + x_off;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4));
            float acc = fmaf(w01.x, x0.x, fmaf(w01.y, x0.y, fmaf(w23.x, x0.z, fmaf(w23.y, x0.w, sum[t]))));
            sum[t] = fmaf(w45.x, x1.x, fmaf(w45.y, x1.y, fmaf(w67.x, x1.z, fmaf(w67.y, x1.w, acc))));
        }
    }

    __shared__ float sm[4][NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = sum[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sm[warp][t] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        const float total = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
        if (is_aux) y_aux[lane] = total;
        else y[size_t(lane) * N + b] = total;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_bf16; (void)row_bytes; (void)w_aux_bf16; (void)x; (void)y; (void)y_aux; (void)K; (void)N;
#endif
}

// ============================================================================
// 11. On-GPU Q8_0 -> planar NVFP4 converter (for DFlash2 draft weights & head)
// ============================================================================
__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__global__ void q8_0_amax_kernel(const uint8_t* __restrict__ src, size_t row_bytes,
                                 uint32_t* __restrict__ out_amax_bits, int N, int K) {
    const int nblk = K >> 5;
    const size_t total_blks = size_t(N) * nblk;
    const size_t idx0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    float mx = 0.0f;
    for (size_t idx = idx0; idx < total_blks; idx += stride) {
        const size_t r = idx / nblk;
        const size_t b = idx - r * nblk;
        const uint8_t* blk = src + r * row_bytes + b * 34;
        const float d = fabsf(load_f16_le(blk));
        if (d > 0.0f) {
            int max_q = 0;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int q = static_cast<int>(static_cast<int8_t>(blk[2 + i]));
                const int aq = (q < 0) ? -q : q;
                if (aq > max_q) max_q = aq;
            }
            mx = fmaxf(mx, d * float(max_q));
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float s_m[8];
    if (lane == 0) s_m[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_m[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0 && v > 0.0f) {
            atomicMax(out_amax_bits, __float_as_uint(v));
        }
    }
}

__global__ void q8_0_finalize_meta_kernel(uint8_t* __restrict__ nvfp4_slab, int N, int K) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const size_t meta_off = nvfp4::meta_offset(N, K);
    auto* meta = reinterpret_cast<nvfp4::Nvfp4Meta*>(nvfp4_slab + meta_off);
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(nvfp4_slab + meta_off);
    const float amax = __uint_as_float(bits);
    meta->weight_scale_2 = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
    meta->input_scale = 1.0f;
    meta->pad = 0;
}

__global__ void q8_0_to_nvfp4_rows_kernel(const uint8_t* __restrict__ src, size_t row_bytes,
                                          uint8_t* __restrict__ nvfp4_slab, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nblk = K >> 5;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(N, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const float w_s2 = *reinterpret_cast<const float*>(nvfp4_slab + nvfp4::meta_offset(N, K));
    const float inv_6_s2 = (w_s2 > 0.0f) ? (1.0f / (6.0f * w_s2)) : 0.0f;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const uint8_t* srow = src + size_t(row) * row_bytes;
        uint8_t* dfp4 = nvfp4_slab + size_t(row) * fp4_rb;
        uint8_t* dsf  = nvfp4_slab + sf_off + size_t(row) * sf_rb;
        for (int b = warp; b < nblk; b += nwarps) {
            const uint8_t* blk = srow + size_t(b) * 34;
            float d = 0.0f;
            if (lane == 0) d = load_f16_le(blk);
            d = __shfl_sync(0xffffffffu, d, 0);
            const float val = d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            float bm = fabsf(val);
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            uint8_t sf_byte = 0;
            if (w_s2 > 0.0f && bm > 0.0f) {
                const float sc = bm * inv_6_s2;
#ifdef QWEN4_HAS_SM120A_FP4
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(sc));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
                sf_byte = nvfp4::f32_to_f8_e4m3_rn(sc);
#endif
            }
            if ((lane & 15) == 0) dsf[b * 2 + (lane >> 4)] = sf_byte;
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f && w_s2 > 0.0f) ? (1.0f / (sf_f32 * w_s2)) : 0.0f;
            const float qv0 = val * inv;
            const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
            if ((lane & 1) == 0) {
                uint8_t packed = 0;
#ifdef QWEN4_HAS_SM120A_FP4
                uint16_t pair = 0;
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                    : "=h"(pair) : "f"(qv0), "f"(qv1));
                packed = static_cast<uint8_t>(pair & 0xFFu);
#else
                packed = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(qv0) | (nvfp4::encode_e2m1_rn(qv1) << 4));
#endif
                dfp4[b * 16 + (lane >> 1)] = packed;
            }
        }
    }
}

} // namespace

// ============================================================================
// Public host launchers
// ============================================================================
void launch_gemv_nvfp4_m1(const uint8_t* w_slab, const float* x, float* y,
                          int K, int N, cudaStream_t s) {
    if (K <= 4096) {
        if (N <= 2048 && K >= 4096) {
            gemv_nvfp4_m1_smem_kernel<2, 4><<<(N + 1) / 2, dim3(32, 8), 0, s>>>(w_slab, x, y, K, N);
        } else if (N < 4096 && K >= 2048) {
            gemv_nvfp4_m1_smem_kernel<4, 2><<<(N + 3) / 4, dim3(32, 8), 0, s>>>(w_slab, x, y, K, N);
        } else {
            gemv_nvfp4_m1_smem_kernel<8, 1><<<(N + 7) / 8, dim3(32, 8), 0, s>>>(w_slab, x, y, K, N);
        }
    } else {
        gemv_nvfp4_m1_global_kernel<<<(N + 3) / 4, dim3(32, 4), 0, s>>>(w_slab, x, y, K, N);
    }
}

void launch_hc_down_nvfp4_m1(const uint8_t* w_slab, const float* x, const __half2* x_h2,
                             float* low, float* scatter,
                             int K, int rank, int streams, int down_rows, cudaStream_t s) {
    hc_down_nvfp4_m1_kernel<<<down_rows, dim3(32, 8), 0, s>>>(w_slab, x, x_h2, low, scatter, K, rank, streams, down_rows);
}

void launch_hc_up_reduce_nvfp4_m1(const uint8_t* w_slab, const float* d_low,
                                  const float* normalized, float* hidden,
                                  int width, cudaStream_t s) {
    hc_up_reduce_nvfp4_m1_kernel<<<width / 8, dim3(32, 8), 0, s>>>(w_slab, d_low, normalized, hidden, width);
}

void launch_shexp_gate_up_nvfp4_m1(const uint8_t* g_slab, const uint8_t* u_slab,
                                   const float* hidden, float* out,
                                   int K, int ff_dim, cudaStream_t s) {
    shexp_fused_gate_up_nvfp4_m1_kernel<<<(ff_dim + 3) / 4, dim3(32, 8), 0, s>>>(
        g_slab, u_slab, hidden, out, K, ff_dim);
}

void launch_nvfp4_mma_small(const uint8_t* w_slab,
                            const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                            float* y, int M, int K, int N, cudaStream_t s, bool use_pdl) {
    const int row_tiles = (N + 15) / 16;
    const int n64 = K >> 6;
    // Fast 128-bit uint4 coalesced paths when K % 128 == 0 and N >= 2048.
    if ((K & 127) == 0 && row_tiles >= 128) {
        const int n128 = K >> 7;
        if (N >= 16384) {
            // Very large N (e.g. DFlash2 LM head): 128 rows/CTA, KWARPS=1 -> zero SMEM, zero __syncthreads()!
            launch_pdl(use_pdl, dim3((N + 127) / 128), dim3(32, 4), 0, s,
                       gemm_nvfp4_mma_small_u4_nt2_kernel<4, 1>,
                       w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
            return;
        }
        if (N >= 4096 && n128 >= 4) {
            // Large dense projections (e.g. ssm_qkv N=6144, attn_q N=4096): 32 rows/CTA, 2x x-reuse, 128-192 CTAs.
            launch_pdl(use_pdl, dim3((N + 31) / 32), dim3(32, 4), 0, s,
                       gemm_nvfp4_mma_small_u4_nt2_kernel<1, 4>,
                       w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
            return;
        }
        if (row_tiles <= 170 && n128 >= 16) {
            launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 8), 0, s,
                       gemm_nvfp4_mma_small_u4_kernel<8>,
                       w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
            return;
        }
        if (n128 >= 4) {
            launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 4), 0, s,
                       gemm_nvfp4_mma_small_u4_kernel<4>,
                       w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
            return;
        }
    }
    // Avoid cudaMemsetAsync + atomicAdd overhead whenever row_tiles >= 128 (all Qwen4 dense layers!).
    if (row_tiles >= 128 || n64 < 8) {
        if (row_tiles <= 170 && n64 >= 16) {
            launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 8), 0, s,
                       gemm_nvfp4_mma_small_kernel<8, false>, w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
        } else if (n64 >= 4) {
            launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 4), 0, s,
                       gemm_nvfp4_mma_small_kernel<4, false>, w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
        } else {
            launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 2), 0, s,
                       gemm_nvfp4_mma_small_kernel<2, false>, w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
        }
        return;
    }
    int split_k = 2;
    const int want = (256 + row_tiles - 1) / row_tiles;
    if (want >= 8 && n64 >= 32) split_k = 8;
    else if (want >= 4 && n64 >= 16) split_k = 4;
    cudaMemsetAsync(y, 0, size_t(M) * N * sizeof(float), s);
    launch_pdl(use_pdl, dim3(row_tiles, split_k), dim3(32, 4), 0, s,
               gemm_nvfp4_mma_small_kernel<4, true>,
               w_slab, x_fp4, x_sf, x_outer, y, M, K, N);
}

void launch_nvfp4_mma_small_k128scale(const uint8_t* w_slab,
                                      const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer_k128,
                                      float* y, int M, int K, int N, cudaStream_t s, bool use_pdl) {
    const int row_tiles = (N + 15) / 16;
    const int n128 = K >> 7;
    if (row_tiles <= 170 && n128 >= 16) {
        launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 8), 0, s,
                   gemm_nvfp4_mma_small_u4_k128scale_kernel<8>,
                   w_slab, x_fp4, x_sf, x_outer_k128, y, M, K, N);
    } else {
        launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 4), 0, s,
                   gemm_nvfp4_mma_small_u4_k128scale_kernel<4>,
                   w_slab, x_fp4, x_sf, x_outer_k128, y, M, K, N);
    }
}

cudaError_t launch_recurrent_verify_gdn_mega_nvfp4(
    const float* qkv_base, size_t qkv_stride,
    const float* beta_base, size_t ba_stride,
    const float* alpha_base, size_t alpha_stride,
    const float* z_base, size_t z_stride,
    const float* conv_state_in, float* conv_state_out,
    const float* conv_w, const int* d_pos,
    const float* dt, const float* ssm_a, const float* ssm_norm,
    const float* state_in, float* state_out,
    float* conv_snaps, float* dst_qkv, float* dst_ba,
    uint8_t* x_fp4, uint8_t* x_sf, float* x_outer_head,
    int channels, int key_heads, int value_heads, int M, float eps, bool silu_gate,
    cudaStream_t s, bool use_pdl) {
    return launch_cluster_pdl(use_pdl, dim3(1, 4, 1), dim3(value_heads, 4), dim3(256), 0, s,
                              recurrent_verify_gdn_mega_nvfp4_kernel,
                              qkv_base, qkv_stride, beta_base, ba_stride, alpha_base, alpha_stride,
                              z_base, z_stride, conv_state_in, conv_state_out, conv_w, d_pos,
                              dt, ssm_a, ssm_norm, state_in, state_out, conv_snaps, dst_qkv, dst_ba,
                              x_fp4, x_sf, x_outer_head,
                              channels, key_heads, value_heads, M, eps, silu_gate);
}

void launch_hc_down_nvfp4_mma(const uint8_t* w_slab,
                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                              float* tmp_part, float* low, float* scatter,
                              int M, int K, int rank, int streams, int down_rows, cudaStream_t s,
                              bool use_pdl) {
    const int row_tiles = (down_rows + 15) / 16;
    launch_pdl(use_pdl, dim3(row_tiles, kHcDownSplits), dim3(32, 4), 0, s,
               hc_down_nvfp4_mma_split_kernel,
               w_slab, x_fp4, x_sf, x_outer, tmp_part, M, K, down_rows);
    const int total = M * down_rows;
    hc_down_nvfp4_reduce_act_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        tmp_part, low, scatter, M, rank, streams, down_rows);
}

void launch_hc_rmsnorm_nvfp4(float* residual, const float* gamma,
                             const float* block_out, const float* scatter,
                             __half2* norm_h2, uint8_t* x_fp4, uint8_t* x_sf, float* x_outer,
                             int M, float eps, cudaStream_t s, bool fast_barriers, bool use_pdl) {
    if (fast_barriers) {
        launch_pdl(use_pdl, dim3(M), dim3(512), 0, s,
                   hc_rmsnorm_nvfp4_fast_kernel,
                   residual, gamma, block_out, scatter, norm_h2, x_fp4, x_sf, x_outer, M, eps);
    } else {
        hc_rmsnorm_nvfp4_kernel<<<M, 512, 0, s>>>(
            residual, gamma, block_out, scatter, norm_h2, x_fp4, x_sf, x_outer, M, eps);
    }
}

cudaError_t launch_hc_rmsnorm_nvfp4_cluster(float* residual, const float* gamma,
                                            const float* block_out, const float* scatter,
                                            __half2* norm_h2, uint8_t* x_fp4, uint8_t* x_sf, float* x_outer,
                                            int M, float eps, cudaStream_t s, bool use_pdl) {
    return launch_cluster_pdl(use_pdl, dim3(4, 1, 1), dim3(4, M), dim3(256), 0, s,
                              hc_rmsnorm_nvfp4_cluster_kernel,
                              residual, gamma, block_out, scatter, norm_h2, x_fp4, x_sf, x_outer, M, eps);
}

cudaError_t launch_hc_down_nvfp4_cluster(const uint8_t* w_slab,
                                         const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                         float* low, float* scatter,
                                         int M, int K, int rank, int streams, int down_rows,
                                         cudaStream_t s, bool use_pdl) {
    const int row_tiles = (down_rows + 15) / 16;
    return launch_cluster_pdl(use_pdl, dim3(1, kHcDownSplits, 1), dim3(row_tiles, kHcDownSplits), dim3(32, 4), 0, s,
                              hc_down_nvfp4_cluster_kernel,
                              w_slab, x_fp4, x_sf, x_outer, low, scatter, M, K, rank, streams, down_rows);
}

cudaError_t launch_hc_down_nvfp4_cluster4_fp4(const uint8_t* w_slab,
                                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                              uint8_t* low_fp4, uint8_t* low_sf, float* low_outer,
                                              float* scatter,
                                              int M, int K, int rank, int streams, int down_rows,
                                              cudaStream_t s, bool use_pdl, float fixed_outer) {
    const int row_tiles = (down_rows + 15) / 16;
    return launch_cluster_pdl(use_pdl, dim3(1, kHcDownCluster4Splits, 1),
                              dim3(row_tiles, kHcDownCluster4Splits), dim3(32, 8), 0, s,
                              hc_down_nvfp4_cluster4_fp4_kernel,
                              w_slab, x_fp4, x_sf, x_outer, low_fp4, low_sf, low_outer, scatter,
                              M, K, rank, streams, down_rows, fixed_outer);
}

void launch_hc_down_nvfp4_mma_quant(const uint8_t* w_slab,
                                    const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                    float* tmp_part, uint8_t* low_fp4, uint8_t* low_sf, float* low_outer,
                                    float* scatter, int M, int K, int rank, int streams, int down_rows, cudaStream_t s,
                                    int* done_cnt, bool use_pdl) {
    const int row_tiles = (down_rows + 15) / 16;
    if (done_cnt != nullptr && M >= 1 && M <= 8 && rank == 256 && streams == 4) {
        hc_down_nvfp4_mma_split_act_quant_kernel<<<dim3(row_tiles, kHcDownSplits), dim3(32, 4), 0, s>>>(
            w_slab, x_fp4, x_sf, x_outer, tmp_part, low_fp4, low_sf, low_outer, scatter, done_cnt, M, K, down_rows);
        return;
    }
    launch_pdl(use_pdl, dim3(row_tiles, kHcDownSplits), dim3(32, 4), 0, s,
               hc_down_nvfp4_mma_split_kernel,
               w_slab, x_fp4, x_sf, x_outer, tmp_part, M, K, down_rows);
    launch_pdl(use_pdl, dim3(M), dim3(256), 0, s,
               hc_down_nvfp4_reduce_act_quant_kernel,
               tmp_part, low_fp4, low_sf, low_outer, scatter, M, down_rows);
}

void launch_hc_low_act_quant_prefill(const float* down_out,
                                     uint8_t* low_fp4, uint8_t* low_sf, float* low_outer,
                                     float* scatter, int M, int rank, int streams, int down_rows,
                                     bool merged, cudaStream_t s) {
    (void)rank; (void)streams;
    hc_low_act_quant_prefill_kernel<<<M, 256, 0, s>>>(
        down_out, low_fp4, low_sf, low_outer, scatter, M, down_rows, merged);
}

void launch_hc_up_reduce_nvfp4_mma_small(const uint8_t* w_slab, const float* d_low,
                                         const float* normalized, float* hidden,
                                         int M, int width, cudaStream_t s, bool use_pdl) {
    (void)use_pdl;
    hc_up_reduce_nvfp4_mma_kernel<<<width / 16, dim3(32, 4), 0, s>>>(
        w_slab, d_low, normalized, hidden, M, width);
}

void launch_hc_up_reduce_nvfp4_mma_small_h2(const uint8_t* w_slab, const float* d_low,
                                            const __half* normalized_h, float* hidden,
                                            int M, int width, cudaStream_t s, bool use_pdl) {
    launch_pdl(use_pdl, dim3(width / 16), dim3(32, 4), 0, s,
               hc_up_reduce_nvfp4_mma_h2_kernel,
               w_slab, d_low, normalized_h, hidden, M, width);
}

void launch_hc_up_reduce_nvfp4_mma_small_fp4(const uint8_t* w_slab,
                                             const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                             const __half* normalized_h, float* hidden,
                                             int M, int width, cudaStream_t s, bool use_pdl,
                                             uint8_t* hid_fp4, uint8_t* hid_sf, float* hid_outer,
                                             float fixed_outer) {
    launch_pdl(use_pdl, dim3(width / 16), dim3(32, 4), 0, s,
               hc_up_reduce_nvfp4_mma_fp4_kernel,
               w_slab, low_fp4, low_sf, low_outer, normalized_h, hidden, M, width,
               hid_fp4, hid_sf, hid_outer, fixed_outer);
}

void launch_shexp_gate_up_nvfp4_mma_small(const uint8_t* g_slab, const uint8_t* u_slab,
                                          const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                          float* out, int M, int K, int ff_dim, cudaStream_t s,
                                          bool use_pdl) {
    launch_pdl(use_pdl, dim3((ff_dim + 7) / 8), dim3(32, 4), 0, s,
               shexp_fused_gate_up_nvfp4_mma_kernel,
               g_slab, u_slab, x_fp4, x_sf, x_outer, out, M, K, ff_dim);
}

void launch_shexp_down_nvfp4_mma_small(const uint8_t* w_slab, const float* x_f32, float* y,
                                       int M, int width, cudaStream_t s,
                                       const float* shexp_logit, bool use_pdl) {
    launch_pdl(use_pdl, dim3((width + 15) / 16), dim3(32, 4), 0, s,
               shexp_down_nvfp4_mma_kernel,
               w_slab, x_f32, y, M, width, shexp_logit);
}

void launch_hc_up_reduce_nvfp4_mma_prefill(const uint8_t* w_slab,
                                           const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                           const float* normalized, float* hidden,
                                           int M, int width, cudaStream_t s) {
    hc_up_reduce_nvfp4_mma_prefill_kernel<<<dim3(width / 16, (M + 31) / 32), dim3(32, 4), 0, s>>>(
        w_slab, low_fp4, low_sf, low_outer, normalized, hidden, M, width);
}

void launch_hc_up_reduce_nvfp4_mma_prefill_h2(const uint8_t* w_slab,
                                              const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                              const __half* normalized_h, float* hidden,
                                              int M, int width, cudaStream_t s) {
    hc_up_reduce_nvfp4_mma_prefill_h2_kernel<<<dim3(width / 16, (M + 31) / 32), dim3(32, 4), 0, s>>>(
        w_slab, low_fp4, low_sf, low_outer, normalized_h, hidden, M, width);
}

void launch_nvfp4_mma_prefill(const uint8_t* w_slab,
                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                              float* y, int M, int N, int K, cudaStream_t s) {
    if (M >= 64 && (K % 128 == 0)) {
        if (N <= 512) {
            gemm_nvfp4_mma_prefill_64x64_kernel<<<dim3((N + 63) / 64, (M + 63) / 64), dim3(32, 4), 0, s>>>(
                w_slab, x_fp4, x_sf, x_outer, y, M, N, K);
        } else if (M >= 128 && N >= 1024) {
            gemm_nvfp4_mma_prefill_128x128_kernel<<<dim3((N + 127) / 128, (M + 127) / 128), dim3(32, 8), 0, s>>>(
                w_slab, x_fp4, x_sf, x_outer, y, M, N, K);
        } else {
            gemm_nvfp4_mma_prefill_128x64_kernel<<<dim3((N + 127) / 128, (M + 63) / 64), dim3(32, 8), 0, s>>>(
                w_slab, x_fp4, x_sf, x_outer, y, M, N, K);
        }
    } else {
        gemm_nvfp4_mma_prefill_64x32_kernel<<<dim3((N + 63) / 64, (M + 31) / 32), dim3(32, 4), 0, s>>>(
            w_slab, x_fp4, x_sf, x_outer, y, M, N, K);
    }
}

void launch_bf16_mma_small(const uint8_t* w_bf16, size_t row_bytes,
                           const float* x, float* y,
                           int M, int K, int N, cudaStream_t s, bool use_pdl) {
    const int n_blocks = (N + 15) >> 4;
    if (N <= 2048) {
        launch_pdl(use_pdl, dim3(n_blocks), dim3(32, 8), 0, s,
                   gemm_bf16_mma_small_kernel<8>,
                   w_bf16, row_bytes, static_cast<const uint8_t*>(nullptr), x, y, static_cast<float*>(nullptr), M, K, N);
    } else {
        launch_pdl(use_pdl, dim3(n_blocks), dim3(32, 4), 0, s,
                   gemm_bf16_mma_small_kernel<4>,
                   w_bf16, row_bytes, static_cast<const uint8_t*>(nullptr), x, y, static_cast<float*>(nullptr), M, K, N);
    }
}

void launch_bf16_mma_small_aux(const uint8_t* w_bf16, size_t row_bytes,
                               const uint8_t* w_aux_bf16,
                               const float* x, float* y, float* y_aux,
                               int M, int K, int N, cudaStream_t s, bool use_pdl) {
    const int n_blocks = ((N + 15) >> 4) + (w_aux_bf16 ? 1 : 0);
    if (N <= 2048) {
        launch_pdl(use_pdl, dim3(n_blocks), dim3(32, 8), 0, s,
                   gemm_bf16_mma_small_kernel<8>,
                   w_bf16, row_bytes, w_aux_bf16, x, y, y_aux, M, K, N);
    } else {
        launch_pdl(use_pdl, dim3(n_blocks), dim3(32, 4), 0, s,
                   gemm_bf16_mma_small_kernel<4>,
                   w_bf16, row_bytes, w_aux_bf16, x, y, y_aux, M, K, N);
    }
}

void launch_bf16_gemv_u4_pdl(const uint8_t* w_bf16, size_t row_bytes,
                             const uint8_t* w_aux_bf16,
                             const float* x, float* y, float* y_aux,
                             int M, int K, int N, cudaStream_t s, bool use_pdl) {
    const int blocks = N + (w_aux_bf16 ? 1 : 0);
    auto run = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        launch_pdl(use_pdl, dim3(blocks), dim3(32, 4), 0, s,
                   gemv_bf16_u4_pdl_kernel<NT>,
                   w_bf16, row_bytes, w_aux_bf16, x, y, y_aux, K, N);
    };
    switch (M) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        default: run(std::integral_constant<int, 8>{}); break;
    }
}

void launch_quantize_q8_0_to_nvfp4(const uint8_t* q8_src, size_t q8_row_bytes,
                                   uint8_t* nvfp4_slab, int N, int K, cudaStream_t s) {
    if (N <= 0 || K <= 0) return;
    const size_t meta_off = nvfp4::meta_offset(N, K);
    cudaMemsetAsync(nvfp4_slab + meta_off, 0, sizeof(nvfp4::Nvfp4Meta), s);
    const size_t total_blks = size_t(N) * size_t(K >> 5);
    const int amax_grid = static_cast<int>(total_blks > 0 ? ((total_blks + 255) / 256 < 1024 ? (total_blks + 255) / 256 : 1024) : 1);
    q8_0_amax_kernel<<<amax_grid, 256, 0, s>>>(q8_src, q8_row_bytes, reinterpret_cast<uint32_t*>(nvfp4_slab + meta_off), N, K);
    q8_0_finalize_meta_kernel<<<1, 1, 0, s>>>(nvfp4_slab, N, K);
    const int row_grid = (N < 4096) ? N : 4096;
    q8_0_to_nvfp4_rows_kernel<<<row_grid, 256, 0, s>>>(q8_src, q8_row_bytes, nvfp4_slab, N, K);
}

} // namespace qwen4::nvfp4_dense
