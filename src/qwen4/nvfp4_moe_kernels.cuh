#pragma once

// Blackwell (sm_120a) hardware-accelerated NVFP4 MoE kernels with fast sm_80/sm_89 fallback.
//
// Operates directly on Tintero's 128-byte-aligned planar NVFP4 expert slabs (nvfp4.cuh):
//   [0,          fp4_bytes) : packed E2M1 [rows, K / 2] (lo=even, hi=odd)
//   [sf_offset,  meta_off)  : OCP FP8 E4M3FN block-16 scales [rows, K / 16]
//   [meta_off,   +16)       : Nvfp4Meta { float weight_scale_2; float input_scale; uint64_t pad; }
//
// On Blackwell (sm_120a / sm_121a):
//   - M=1 & small-M decode: hardware `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` with
//     coalesced 128-bit/64-bit loads and exact FP32 activation accumulation (W4A32).
//   - Prefill & grouped decode (opt-in/auto): native Blackwell FP4 Tensor Cores via
//     `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
//     with zero weight bit-shuffling (ModelOpt packs positions 0..7 contiguously per uint32).

#include "nvfp4.cuh"
#include "pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define QWEN4_HAS_SM120A_FP4 1
#endif
#endif

namespace qwen4::nvfp4_k {

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Fast 2-cycle __byte_perm E2M1 pair decode for sm_80/sm_89 (returns exact {0, 0.5, 1, 1.5, 2, 3, 4, 6} in __half2).
// FP16 bit patterns for {0, 0.5, 1, 1.5, 2, 3, 4, 6} all have low byte 0x00 and high bytes:
//   {0x00, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46}.
__device__ __forceinline__ __half2 decode_e2m1_pair_sw(uint32_t byte_val) {
    // Expand 2 nibbles (lo=bits[3:0], hi=bits[7:4]) into two FP16 lanes via __byte_perm.
    const uint32_t lo_mag = byte_val & 7u;
    const uint32_t hi_mag = (byte_val >> 4) & 7u;
    const uint32_t sel = (lo_mag << 4) | (hi_mag << 12);
    // Low byte of each half = 0x00 (byte 0 of 0x3e3c3800 is 0x00!).
    // Wait: select byte 0 for low bytes of both halves, and mag-indexed high bytes from LUT!
    // Byte indices in {0x3e3c3800, 0x46444240}: 0=0x00, 1=0x38, 2=0x3c, 3=0x3e, 4=0x40, 5=0x42, 6=0x44, 7=0x46.
    const uint32_t h2 = __byte_perm(0x3e3c3800u, 0x46444240u, sel);
    const uint32_t sgn = ((byte_val & 8u) << 12) | ((byte_val & 0x80u) << 24);
    const uint32_t bits = h2 | sgn;
    return *reinterpret_cast<const __half2*>(&bits);
}

// Unpack 4 packed FP4 bytes (8 E2M1 values: byte0.lo, byte0.hi, ..., byte3.hi) into 4 __half2 pairs.
__device__ __forceinline__ void decode_e2m1x8(uint32_t w4, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#ifdef QWEN4_HAS_SM120A_FP4
    uint32_t r0, r1, r2, r3;
    asm("{\n\t"
        "  .reg .b8 b0, b1, b2, b3;\n\t"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w4));
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
    h2 = *reinterpret_cast<const __half2*>(&r2);
    h3 = *reinterpret_cast<const __half2*>(&r3);
#else
    h0 = decode_e2m1_pair_sw(w4 & 0xFFu);
    h1 = decode_e2m1_pair_sw((w4 >> 8) & 0xFFu);
    h2 = decode_e2m1_pair_sw((w4 >> 16) & 0xFFu);
    h3 = decode_e2m1_pair_sw((w4 >> 24) & 0xFFu);
#endif
}

// Unpack 2 OCP FP8 E4M3FN bytes packed in low 16 bits of `s2` into 2 floats.
__device__ __forceinline__ void decode_f8_e4m3x2(uint16_t s2, float& f0, float& f1) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(s2));
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    f0 = v.x;
    f1 = v.y;
#else
    f0 = nvfp4::f8_e4m3_to_f32(static_cast<uint8_t>(s2 & 0xFFu));
    f1 = nvfp4::f8_e4m3_to_f32(static_cast<uint8_t>(s2 >> 8));
#endif
}

__device__ __forceinline__ float decode_f8_e4m3_one(uint8_t b) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits = 0;
    const uint16_t pair = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
    return __low2float(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    return nvfp4::f8_e4m3_to_f32(b);
#endif
}

// Dot 16 packed E2M1 weights (two uint32 words w_lo, w_hi) with 16 FP32 activations at `xp`.
__device__ __forceinline__ float dot16_e2m1_f32(uint32_t w_lo, uint32_t w_hi, const float* __restrict__ xp) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    decode_e2m1x8(w_lo, h0, h1, h2, h3);
    decode_e2m1x8(w_hi, h4, h5, h6, h7);
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    const float2 f4 = __half22float2(h4);
    const float2 f5 = __half22float2(h5);
    const float2 f6 = __half22float2(h6);
    const float2 f7 = __half22float2(h7);
    float s = f0.x * x0.x;
    s = fmaf(f0.y, x0.y, s);
    s = fmaf(f1.x, x0.z, s);
    s = fmaf(f1.y, x0.w, s);
    s = fmaf(f2.x, x1.x, s);
    s = fmaf(f2.y, x1.y, s);
    s = fmaf(f3.x, x1.z, s);
    s = fmaf(f3.y, x1.w, s);
    s = fmaf(f4.x, x2.x, s);
    s = fmaf(f4.y, x2.y, s);
    s = fmaf(f5.x, x2.z, s);
    s = fmaf(f5.y, x2.w, s);
    s = fmaf(f6.x, x3.x, s);
    s = fmaf(f6.y, x3.y, s);
    s = fmaf(f7.x, x3.z, s);
    s = fmaf(f7.y, x3.w, s);
    return s;
}

__device__ __forceinline__ float dot16_unpacked_f32(const float2 w[8], const float* __restrict__ xp) {
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    float s = w[0].x * x0.x;
    s = fmaf(w[0].y, x0.y, s);
    s = fmaf(w[1].x, x0.z, s);
    s = fmaf(w[1].y, x0.w, s);
    s = fmaf(w[2].x, x1.x, s);
    s = fmaf(w[2].y, x1.y, s);
    s = fmaf(w[3].x, x1.z, s);
    s = fmaf(w[3].y, x1.w, s);
    s = fmaf(w[4].x, x2.x, s);
    s = fmaf(w[4].y, x2.y, s);
    s = fmaf(w[5].x, x2.z, s);
    s = fmaf(w[5].y, x2.w, s);
    s = fmaf(w[6].x, x3.x, s);
    s = fmaf(w[6].y, x3.y, s);
    s = fmaf(w[7].x, x3.z, s);
    s = fmaf(w[7].y, x3.w, s);
    return s;
}

__device__ __forceinline__ void unpack16_e2m1(uint32_t w_lo, uint32_t w_hi, float2 out[8]) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    decode_e2m1x8(w_lo, h0, h1, h2, h3);
    decode_e2m1x8(w_hi, h4, h5, h6, h7);
    out[0] = __half22float2(h0);
    out[1] = __half22float2(h1);
    out[2] = __half22float2(h2);
    out[3] = __half22float2(h3);
    out[4] = __half22float2(h4);
    out[5] = __half22float2(h5);
    out[6] = __half22float2(h6);
    out[7] = __half22float2(h7);
}

// ============================================================================
// 1. M=1 Fused Gate + Up + SwiGLU (NVFP4 planar slabs, W4A32)
// Grid: ((ff_dim + 3) / 4, k_used), Block: (32, 4). Requires K % 512 == 0.
// ============================================================================
__global__ void moe_nvfp4_m1_gate_up_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                            const uint8_t* __restrict__ up_exps, size_t u_eb,
                                            const float* __restrict__ hidden,
                                            const int* __restrict__ exp_ids,
                                            float* __restrict__ moe_mid,
                                            int K, int ff_dim,
                                            const int* __restrict__ slot_of) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const int exp = exp_ids[slot];
    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;

    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4 = g_slab + size_t(row) * fp4_rb;
    const uint8_t* g_sf  = g_slab + sf_off + size_t(row) * sf_rb;
    const uint8_t* u_fp4 = u_slab + size_t(row) * fp4_rb;
    const uint8_t* u_sf  = u_slab + sf_off + size_t(row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    if ((K & 1023) == 0) {
        const int n1024 = K >> 10;
        for (int g = 0; g < n1024; ++g) {
            const int b0 = (g << 6) + (lane << 1);
            const uint4 gw = __ldg(reinterpret_cast<const uint4*>(g_fp4 + size_t(b0) * 8));
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(u_fp4 + size_t(b0) * 8));
            const uint16_t gs2 = __ldg(reinterpret_cast<const uint16_t*>(g_sf + b0));
            const uint16_t us2 = __ldg(reinterpret_cast<const uint16_t*>(u_sf + b0));
            float gs0, gs1, us0, us1;
            decode_f8_e4m3x2(gs2, gs0, gs1);
            decode_f8_e4m3x2(us2, us0, us1);
            const float* xp0 = hidden + size_t(b0) * 16;
            const float* xp1 = xp0 + 16;
            sum_g = fmaf(dot16_e2m1_f32(gw.x, gw.y, xp0), gs0, sum_g);
            sum_g = fmaf(dot16_e2m1_f32(gw.z, gw.w, xp1), gs1, sum_g);
            sum_u = fmaf(dot16_e2m1_f32(uw.x, uw.y, xp0), us0, sum_u);
            sum_u = fmaf(dot16_e2m1_f32(uw.z, uw.w, xp1), us1, sum_u);
        }
    } else {
        const int n512 = K >> 9;
        for (int g = 0; g < n512; ++g) {
            const int b = (g << 5) + lane;
            const uint2 gw = __ldg(reinterpret_cast<const uint2*>(g_fp4 + size_t(b) * 8));
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(u_fp4 + size_t(b) * 8));
            const float gs = decode_f8_e4m3_one(__ldg(g_sf + b));
            const float us = decode_f8_e4m3_one(__ldg(u_sf + b));
            const float* xp = hidden + size_t(b) * 16;
            sum_g = fmaf(dot16_e2m1_f32(gw.x, gw.y, xp), gs, sum_g);
            sum_u = fmaf(dot16_e2m1_f32(uw.x, uw.y, xp), us, sum_u);
        }
    }
    const float g_val = warp_reduce_sum(sum_g) * g_s2;
    const float u_val = warp_reduce_sum(sum_u) * u_s2;
    if (lane == 0) {
        moe_mid[size_t(slot) * ff_dim + row] = (g_val * sigmoid_f(g_val)) * u_val;
    }
}

// ============================================================================
// 2. M=1 Down Projection + Weighted Expert Reduction + Shared Expert Combine
// Grid: ((width + 3) / 4, 1), Block: (32, 4). Requires ff_dim % 512 == 0.
// ============================================================================
__global__ void moe_nvfp4_m1_down_reduce_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                                const float* __restrict__ moe_mid,
                                                const int* __restrict__ exp_ids,
                                                const float* __restrict__ exp_weights,
                                                const float* __restrict__ shexp_out,
                                                const float* __restrict__ shexp_logit,
                                                float* __restrict__ out,
                                                int ff_dim, int width, int k_used,
                                                const int* __restrict__ slot_of) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int lane = threadIdx.x;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb = nvfp4::sf_row_bytes(ff_dim);
    const size_t meta_off = nvfp4::meta_offset(width, ff_dim);
    const int n512 = ff_dim >> 9;

    // Accumulate weighted per-lane partials across all experts so we run a single warp_reduce_sum
    // instead of k_used serialized reductions; unroll pairs when ff_dim == 512 to double global MLP.
    float acc_lane = 0.0f;
    if (n512 == 1) {
        int slot = 0;
        for (; slot + 1 < k_used; slot += 2) {
            const int exp0 = exp_ids[slot];
            const int exp1 = exp_ids[slot + 1];
            const size_t e0 = size_t(slot_of ? slot_of[exp0] : exp0);
            const size_t e1 = size_t(slot_of ? slot_of[exp1] : exp1);
            const uint8_t* s0 = down_exps + e0 * d_eb;
            const uint8_t* s1 = down_exps + e1 * d_eb;
            const uint2 dw0 = __ldg(reinterpret_cast<const uint2*>(s0 + size_t(row) * fp4_rb) + lane);
            const uint2 dw1 = __ldg(reinterpret_cast<const uint2*>(s1 + size_t(row) * fp4_rb) + lane);
            const float ds0 = decode_f8_e4m3_one(__ldg(s0 + sf_off + size_t(row) * sf_rb + lane));
            const float ds1 = decode_f8_e4m3_one(__ldg(s1 + sf_off + size_t(row) * sf_rb + lane));
            const float w0 = (*reinterpret_cast<const float*>(s0 + meta_off)) * exp_weights[slot] * ds0;
            const float w1 = (*reinterpret_cast<const float*>(s1 + meta_off)) * exp_weights[slot + 1] * ds1;
            const float d0 = dot16_e2m1_f32(dw0.x, dw0.y, moe_mid + size_t(slot) * ff_dim + size_t(lane) * 16);
            const float d1 = dot16_e2m1_f32(dw1.x, dw1.y, moe_mid + size_t(slot + 1) * ff_dim + size_t(lane) * 16);
            acc_lane = fmaf(d0, w0, acc_lane);
            acc_lane = fmaf(d1, w1, acc_lane);
        }
        if (slot < k_used) {
            const int exp0 = exp_ids[slot];
            const size_t e0 = size_t(slot_of ? slot_of[exp0] : exp0);
            const uint8_t* s0 = down_exps + e0 * d_eb;
            const uint2 dw0 = __ldg(reinterpret_cast<const uint2*>(s0 + size_t(row) * fp4_rb) + lane);
            const float ds0 = decode_f8_e4m3_one(__ldg(s0 + sf_off + size_t(row) * sf_rb + lane));
            const float w0 = (*reinterpret_cast<const float*>(s0 + meta_off)) * exp_weights[slot] * ds0;
            const float d0 = dot16_e2m1_f32(dw0.x, dw0.y, moe_mid + size_t(slot) * ff_dim + size_t(lane) * 16);
            acc_lane = fmaf(d0, w0, acc_lane);
        }
    } else {
        for (int slot = 0; slot < k_used; ++slot) {
            const int exp = exp_ids[slot];
            const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
            const uint8_t* d_slab = down_exps + e_idx * d_eb;
            const uint8_t* d_fp4 = d_slab + size_t(row) * fp4_rb;
            const uint8_t* d_sf  = d_slab + sf_off + size_t(row) * sf_rb;
            const float d_w = (*reinterpret_cast<const float*>(d_slab + meta_off)) * exp_weights[slot];
            const float* mid_slot = moe_mid + size_t(slot) * ff_dim;

            float sum = 0.0f;
            for (int g = 0; g < n512; ++g) {
                const int b = (g << 5) + lane;
                const uint2 dw = __ldg(reinterpret_cast<const uint2*>(d_fp4 + size_t(b) * 8));
                const float ds = decode_f8_e4m3_one(__ldg(d_sf + b));
                sum = fmaf(dot16_e2m1_f32(dw.x, dw.y, mid_slot + size_t(b) * 16), ds, sum);
            }
            acc_lane = fmaf(sum, d_w, acc_lane);
        }
    }
    const float acc = warp_reduce_sum(acc_lane);
    if (lane == 0) {
        out[row] = fmaf(shexp_out[row], sigmoid_f(shexp_logit[0]), acc);
    }
}

// ============================================================================
// 3. Bucketed Grouped Gate + Up + SwiGLU (W4A32, M = 2..2048)
// Grid: ((ff_dim + 3) / 4, grid_y), Block: (32, 4).
// ============================================================================
template <int NT>
__device__ __forceinline__ void nvfp4_grouped_gate_up_chunk(
    const uint8_t* __restrict__ g_fp4, const uint8_t* __restrict__ g_sf, float g_s2,
    const uint8_t* __restrict__ u_fp4, const uint8_t* __restrict__ u_sf, float u_s2,
    const float* __restrict__ hidden, const int* __restrict__ bucket_tok,
    float* __restrict__ moe_mid, int t, int row, int K, int ff_dim, int lane) {
    int tids[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) tids[k] = bucket_tok[t + k];
    float sum_g[NT], sum_u[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) { sum_g[k] = 0.0f; sum_u[k] = 0.0f; }

    const int n512 = K >> 9;
    if ((K & 1023) == 0) {
        const int n1024 = K >> 10;
        for (int g = 0; g < n1024; ++g) {
            const int b0 = (g << 6) + (lane << 1);
            const uint4 gw = __ldg(reinterpret_cast<const uint4*>(g_fp4 + size_t(b0) * 8));
            const uint4 uw = __ldg(reinterpret_cast<const uint4*>(u_fp4 + size_t(b0) * 8));
            const uint16_t gs2 = __ldg(reinterpret_cast<const uint16_t*>(g_sf + b0));
            const uint16_t us2 = __ldg(reinterpret_cast<const uint16_t*>(u_sf + b0));
            float gs0, gs1, us0, us1;
            decode_f8_e4m3x2(gs2, gs0, gs1);
            decode_f8_e4m3x2(us2, us0, us1);
            float2 wg0[8], wg1[8], wu0[8], wu1[8];
            unpack16_e2m1(gw.x, gw.y, wg0);
            unpack16_e2m1(gw.z, gw.w, wg1);
            unpack16_e2m1(uw.x, uw.y, wu0);
            unpack16_e2m1(uw.z, uw.w, wu1);
            const size_t x_off0 = size_t(b0) * 16;
            const size_t x_off1 = x_off0 + 16;
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float* base_x = hidden + size_t(tids[k]) * K;
                sum_g[k] = fmaf(dot16_unpacked_f32(wg0, base_x + x_off0), gs0, sum_g[k]);
                sum_g[k] = fmaf(dot16_unpacked_f32(wg1, base_x + x_off1), gs1, sum_g[k]);
                sum_u[k] = fmaf(dot16_unpacked_f32(wu0, base_x + x_off0), us0, sum_u[k]);
                sum_u[k] = fmaf(dot16_unpacked_f32(wu1, base_x + x_off1), us1, sum_u[k]);
            }
        }
    } else {
        for (int g = 0; g < n512; ++g) {
            const int b = (g << 5) + lane;
            const uint2 gw = __ldg(reinterpret_cast<const uint2*>(g_fp4 + size_t(b) * 8));
            const uint2 uw = __ldg(reinterpret_cast<const uint2*>(u_fp4 + size_t(b) * 8));
            const float gs = decode_f8_e4m3_one(__ldg(g_sf + b));
            const float us = decode_f8_e4m3_one(__ldg(u_sf + b));
            float2 wg[8], wu[8];
            unpack16_e2m1(gw.x, gw.y, wg);
            unpack16_e2m1(uw.x, uw.y, wu);
            const size_t x_off = size_t(b) * 16;
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float* xp = hidden + size_t(tids[k]) * K + x_off;
                sum_g[k] = fmaf(dot16_unpacked_f32(wg, xp), gs, sum_g[k]);
                sum_u[k] = fmaf(dot16_unpacked_f32(wu, xp), us, sum_u[k]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float gv = warp_reduce_sum(sum_g[k]) * g_s2;
        const float uv = warp_reduce_sum(sum_u[k]) * u_s2;
        if (lane == 0) {
            moe_mid[size_t(t + k) * ff_dim + row] = (gv * sigmoid_f(gv)) * uv;
        }
    }
}

template <int MAX_NT>
__global__ void moe_nvfp4_grouped_gate_up_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                                 const uint8_t* __restrict__ up_exps, size_t u_eb,
                                                 const float* __restrict__ hidden,
                                                 const int* __restrict__ exp_offsets,
                                                 const int* __restrict__ bucket_tok,
                                                 float* __restrict__ moe_mid,
                                                 int K, int ff_dim,
                                                 const int* __restrict__ slot_of,
                                                 const int* __restrict__ active_experts,
                                                 const int* __restrict__ n_active) {
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4 = g_slab + size_t(row) * fp4_rb;
    const uint8_t* g_sf  = g_slab + sf_off + size_t(row) * sf_rb;
    const uint8_t* u_fp4 = u_slab + size_t(row) * fp4_rb;
    const uint8_t* u_sf  = u_slab + sf_off + size_t(row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if constexpr (MAX_NT >= 8) {
            if (rem >= 8) {
                nvfp4_grouped_gate_up_chunk<8>(g_fp4, g_sf, g_s2, u_fp4, u_sf, u_s2, hidden, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
                t += 8;
                continue;
            }
        }
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                nvfp4_grouped_gate_up_chunk<4>(g_fp4, g_sf, g_s2, u_fp4, u_sf, u_s2, hidden, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
                t += 4;
                continue;
            }
            if (rem == 3) {
                nvfp4_grouped_gate_up_chunk<3>(g_fp4, g_sf, g_s2, u_fp4, u_sf, u_s2, hidden, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
                t += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                nvfp4_grouped_gate_up_chunk<2>(g_fp4, g_sf, g_s2, u_fp4, u_sf, u_s2, hidden, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
                t += 2;
                continue;
            }
        }
        nvfp4_grouped_gate_up_chunk<1>(g_fp4, g_sf, g_s2, u_fp4, u_sf, u_s2, hidden, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
        t += 1;
    }
}

// ============================================================================
// 4. Bucketed Grouped Down Projection -> slot_buf (W4A32, M = 2..2048)
// Grid: ((width + 3) / 4, grid_y), Block: (32, 4).
// ============================================================================
template <int NT>
__device__ __forceinline__ void nvfp4_grouped_down_chunk(
    const uint8_t* __restrict__ d_fp4, const uint8_t* __restrict__ d_sf, float d_s2,
    const float* __restrict__ moe_mid, float* __restrict__ slot_out,
    int t, int row, int ff_dim, int width, int lane) {
    float sum[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) sum[k] = 0.0f;

    const int n512 = ff_dim >> 9;
    for (int g = 0; g < n512; ++g) {
        const int b = (g << 5) + lane;
        const uint2 dw = __ldg(reinterpret_cast<const uint2*>(d_fp4 + size_t(b) * 8));
        const float ds = decode_f8_e4m3_one(__ldg(d_sf + b));
        float2 wd[8];
        unpack16_e2m1(dw.x, dw.y, wd);
        const size_t x_off = size_t(b) * 16;
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float* xp = moe_mid + size_t(t + k) * ff_dim + x_off;
            sum[k] = fmaf(dot16_unpacked_f32(wd, xp), ds, sum[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float v = warp_reduce_sum(sum[k]) * d_s2;
        if (lane == 0) slot_out[size_t(t + k) * width + row] = v;
    }
}

template <int MAX_NT>
__global__ void moe_nvfp4_grouped_down_slot_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                                   const float* __restrict__ moe_mid,
                                                   const int* __restrict__ exp_offsets,
                                                   float* __restrict__ slot_out,
                                                   int ff_dim, int width,
                                                   const int* __restrict__ slot_of,
                                                   const int* __restrict__ active_experts,
                                                   const int* __restrict__ n_active) {
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int lane = threadIdx.x;

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* d_slab = down_exps + e_idx * d_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb = nvfp4::sf_row_bytes(ff_dim);
    const size_t meta_off = nvfp4::meta_offset(width, ff_dim);

    const uint8_t* d_fp4 = d_slab + size_t(row) * fp4_rb;
    const uint8_t* d_sf  = d_slab + sf_off + size_t(row) * sf_rb;
    const float d_s2 = *reinterpret_cast<const float*>(d_slab + meta_off);

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if constexpr (MAX_NT >= 8) {
            if (rem >= 8) {
                nvfp4_grouped_down_chunk<8>(d_fp4, d_sf, d_s2, moe_mid, slot_out, t, row, ff_dim, width, lane);
                t += 8;
                continue;
            }
        }
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                nvfp4_grouped_down_chunk<4>(d_fp4, d_sf, d_s2, moe_mid, slot_out, t, row, ff_dim, width, lane);
                t += 4;
                continue;
            }
            if (rem == 3) {
                nvfp4_grouped_down_chunk<3>(d_fp4, d_sf, d_s2, moe_mid, slot_out, t, row, ff_dim, width, lane);
                t += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                nvfp4_grouped_down_chunk<2>(d_fp4, d_sf, d_s2, moe_mid, slot_out, t, row, ff_dim, width, lane);
                t += 2;
                continue;
            }
        }
        nvfp4_grouped_down_chunk<1>(d_fp4, d_sf, d_s2, moe_mid, slot_out, t, row, ff_dim, width, lane);
        t += 1;
    }
}

// ============================================================================
// 5. Blackwell sm_120a Native FP4 Tensor Core Grouped MoE (W4A4 m16n8k64!)
//
// Each warp computes 8 gate rows + 8 up rows (packed as A[16x64]) x up to 8 tokens (B[8x64])
// in a single `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` op!
// Zero bit-shuffling on ModelOpt NVFP4 weights (positions 0..7 are already packed per uint32).
// ============================================================================
#ifdef QWEN4_HAS_SM120A_FP4

struct Sm120ActFrag {
    uint32_t q[2];
    uint32_t scales;
    float outer;
};

// Dynamically quantize 64 FP32 activations of one token (owned by a 4-lane group `lane >> 2`)
// into the exact B-operand layout of m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3.
__device__ __forceinline__ Sm120ActFrag quantize_act64_f32(const float* __restrict__ row_ptr) {
    const int t = threadIdx.x & 3;
    float x[2][8], peak[2];
    Sm120ActFrag frag{};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int start = j * 32 + 8 * t;
        const float4 v0 = *reinterpret_cast<const float4*>(row_ptr + start);
        const float4 v1 = *reinterpret_cast<const float4*>(row_ptr + start + 4);
        x[j][0] = v0.x; x[j][1] = v0.y; x[j][2] = v0.z; x[j][3] = v0.w;
        x[j][4] = v1.x; x[j][5] = v1.y; x[j][6] = v1.z; x[j][7] = v1.w;
        float m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(x[j][i]));
        peak[j] = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    }
    float m = fmaxf(peak[0], peak[1]);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    // Power-of-two outer scale keeps UE4M3 scales cleanly in [1..448] for any activation magnitude.
    const float outer = frag.outer = (m > 0.0f) ? (0.25f * __uint_as_float(__float_as_uint(m) & 0x7f800000u)) : 1.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float scale = peak[j] / (6.0f * outer);
        uint16_t enc = 0;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(scale));
        const uint32_t sf = max(1u, static_cast<uint32_t>(enc & 0x7Fu));
        frag.scales |= __shfl_sync(0xffffffffu, sf, 0, 4) << (16 * j);
        frag.scales |= __shfl_sync(0xffffffffu, sf, 2, 4) << (16 * j + 8);
        const float sf_f32 = decode_f8_e4m3_one(static_cast<uint8_t>(sf));
        const float inv = (sf_f32 > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(x[j][i] * inv), "f"(x[j][i + 1] * inv));
            frag.q[j] |= static_cast<uint32_t>(pair) << (4 * i);
        }
    }
    return frag;
}

__device__ __forceinline__ void mma_m16n8k64_loaded(
    float (&sum)[4],
    uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t w_scales,
    const Sm120ActFrag& x) {
    const int t = threadIdx.x & 3;
    float d[4] = {};
    const uint16_t zero = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(x.q[0]), "r"(x.q[1]),
          "r"(w_scales), "r"(x.scales), "h"(zero));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum[i] += d[i] * __shfl_sync(0xffffffffu, x.outer, 4 * (2 * t + (i & 1)));
    }
}

__device__ __forceinline__ void mma_m16n8k64_planar(
    float (&sum)[4],
    const uint8_t* a_fp4, const uint8_t* a_sf,
    const uint8_t* b_fp4, const uint8_t* b_sf,
    const Sm120ActFrag& x) {
    const int t = threadIdx.x & 3;
    const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + 4 * t));
    const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + 4 * t));
    const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4 + 16 + 4 * t));
    const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4 + 16 + 4 * t));
    const uint32_t raw_sf = __ldg(reinterpret_cast<const uint32_t*>((t & 1) ? b_sf : a_sf));
    const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
    mma_m16n8k64_loaded(sum, q0, q1, q2, q3, w_scales, x);
}

__device__ __forceinline__ void mma_m16n8k64_acc_direct(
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

// Coalesced 128-bit (uint4) load of 64 contiguous FP4 bytes (2 consecutive k64 tiles) per 4-lane quad,
// transposed in-warp (4 shuffles) into exact m16n8k64 (q0_e, q2_e, q0_o, q2_o) layout.
__device__ __forceinline__ void moe_load_2k64_u4(const uint8_t* __restrict__ row_ptr,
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

template <int TN>
__device__ __forceinline__ void moe_nvfp4_mma_gate_up_tile(
    const uint8_t* g_fp4_row, const uint8_t* g_sf_row, float g_s2,
    const uint8_t* u_fp4_row, const uint8_t* u_sf_row, float u_s2,
    const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
    const int* bucket_tok, float* moe_mid,
    int t0, int end, int row, int ff_dim, int n64, size_t fp4_rb, size_t sf_rb, int r_in_warp, int t_sub) {
    const uint8_t* xf_rows[TN];
    const uint8_t* xs_rows[TN];
    int cnts[TN];
    #pragma unroll
    for (int tg = 0; tg < TN; ++tg) {
        const int base_t = t0 + tg * 8;
        const int cnt = max(0, min(8, end - base_t));
        cnts[tg] = cnt;
        const int tok_slot = (r_in_warp < cnt) ? (base_t + r_in_warp) : min(base_t, end - 1);
        const int tid = bucket_tok[tok_slot];
        xf_rows[tg] = x_fp4 + size_t(tid) * fp4_rb;
        xs_rows[tg] = x_sf + size_t(tid) * sf_rb;
    }
    float acc[TN][4] = {};
    if ((n64 & 1) == 0) {
        const int n128 = n64 >> 1;
        const uint8_t* w_sf_ptr = (t_sub & 1) ? u_sf_row : g_sf_row;
        #pragma unroll 2
        for (int k128 = 0; k128 < n128; ++k128) {
            const size_t off64 = size_t(k128) * 64;
            const size_t off8  = size_t(k128) * 8;
            uint32_t g0_e, g2_e, g0_o, g2_o;
            uint32_t u0_e, u2_e, u0_o, u2_o;
            moe_load_2k64_u4(g_fp4_row, off64, t_sub, g0_e, g2_e, g0_o, g2_o);
            moe_load_2k64_u4(u_fp4_row, off64, t_sub, u0_e, u2_e, u0_o, u2_o);
            const uint2 raw_sf2 = __ldg(reinterpret_cast<const uint2*>(w_sf_ptr + off8));
            const uint32_t ws_e = (raw_sf2.x & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf2.x, 0x7f7f7f7fu);
            const uint32_t ws_o = (raw_sf2.y & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf2.y, 0x7f7f7f7fu);
            #pragma unroll
            for (int tg = 0; tg < TN; ++tg) {
                uint32_t x0_e, x1_e, x0_o, x1_o;
                moe_load_2k64_u4(xf_rows[tg], off64, t_sub, x0_e, x1_e, x0_o, x1_o);
                const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_rows[tg] + off8));
                mma_m16n8k64_acc_direct(acc[tg], g0_e, u0_e, g2_e, u2_e, ws_e, x0_e, x1_e, xs2.x);
                mma_m16n8k64_acc_direct(acc[tg], g0_o, u0_o, g2_o, u2_o, ws_o, x0_o, x1_o, xs2.y);
            }
        }
    } else {
        #pragma unroll 4
        for (int k64 = 0; k64 < n64; ++k64) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4_row + off32 + 4 * t_sub));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4_row + off32 + 4 * t_sub));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t raw_sf = __ldg(reinterpret_cast<const uint32_t*>(((t_sub & 1) ? u_sf_row : g_sf_row) + off4));
            const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
            #pragma unroll
            for (int tg = 0; tg < TN; ++tg) {
                const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_rows[tg] + off32 + 4 * t_sub));
                const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_rows[tg] + off32 + 16 + 4 * t_sub));
                const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_rows[tg] + off4));
                mma_m16n8k64_acc_direct(acc[tg], q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
            }
        }
    }
    if (row < ff_dim) {
        #pragma unroll
        for (int tg = 0; tg < TN; ++tg) {
            const int base_t = t0 + tg * 8;
            const int cnt = cnts[tg];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int local_t = t_sub * 2 + j;
                if (local_t < cnt) {
                    const int tid = bucket_tok[base_t + local_t];
                    const float xo = __ldg(x_outer + tid);
                    const float gv = (j ? acc[tg][1] : acc[tg][0]) * (g_s2 * xo);
                    const float uv = (j ? acc[tg][3] : acc[tg][2]) * (u_s2 * xo);
                    moe_mid[size_t(base_t + local_t) * ff_dim + row] = (gv * sigmoid_f(gv)) * uv;
                }
            }
        }
    }
}

template <int TN, bool AtomicAccum = false>
__device__ __forceinline__ void moe_nvfp4_mma_down_tile(
    const uint8_t* a_fp4_row, const uint8_t* a_sf_row,
    const uint8_t* b_fp4_row, const uint8_t* b_sf_row, float d_s2,
    const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
    float* dst_out, const int* bucket_tok, const float* bucket_w,
    int t0, int end, int row0, int row1, int width, int n64, size_t fp4_rb, size_t sf_rb, int r_in_warp, int t_sub) {
    const uint8_t* xf_rows[TN];
    const uint8_t* xs_rows[TN];
    int cnts[TN];
    #pragma unroll
    for (int tg = 0; tg < TN; ++tg) {
        const int base_t = t0 + tg * 8;
        const int cnt = max(0, min(8, end - base_t));
        cnts[tg] = cnt;
        const int tok_slot = (r_in_warp < cnt) ? (base_t + r_in_warp) : min(base_t, end - 1);
        xf_rows[tg] = x_fp4 + size_t(tok_slot) * fp4_rb;
        xs_rows[tg] = x_sf + size_t(tok_slot) * sf_rb;
    }
    float acc[TN][4] = {};
    if ((n64 & 1) == 0) {
        const int n128 = n64 >> 1;
        const uint8_t* w_sf_ptr = (t_sub & 1) ? b_sf_row : a_sf_row;
        #pragma unroll 2
        for (int k128 = 0; k128 < n128; ++k128) {
            const size_t off64 = size_t(k128) * 64;
            const size_t off8  = size_t(k128) * 8;
            uint32_t a0_e, a2_e, a0_o, a2_o;
            uint32_t b0_e, b2_e, b0_o, b2_o;
            moe_load_2k64_u4(a_fp4_row, off64, t_sub, a0_e, a2_e, a0_o, a2_o);
            moe_load_2k64_u4(b_fp4_row, off64, t_sub, b0_e, b2_e, b0_o, b2_o);
            const uint2 raw_sf2 = __ldg(reinterpret_cast<const uint2*>(w_sf_ptr + off8));
            const uint32_t ws_e = (raw_sf2.x & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf2.x, 0x7f7f7f7fu);
            const uint32_t ws_o = (raw_sf2.y & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf2.y, 0x7f7f7f7fu);
            #pragma unroll
            for (int tg = 0; tg < TN; ++tg) {
                uint32_t x0_e, x1_e, x0_o, x1_o;
                moe_load_2k64_u4(xf_rows[tg], off64, t_sub, x0_e, x1_e, x0_o, x1_o);
                const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_rows[tg] + off8));
                mma_m16n8k64_acc_direct(acc[tg], a0_e, b0_e, a2_e, b2_e, ws_e, x0_e, x1_e, xs2.x);
                mma_m16n8k64_acc_direct(acc[tg], a0_o, b0_o, a2_o, b2_o, ws_o, x0_o, x1_o, xs2.y);
            }
        }
    } else {
        #pragma unroll 4
        for (int k64 = 0; k64 < n64; ++k64) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4_row + off32 + 4 * t_sub));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4_row + off32 + 4 * t_sub));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t raw_sf = __ldg(reinterpret_cast<const uint32_t*>(((t_sub & 1) ? b_sf_row : a_sf_row) + off4));
            const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
            #pragma unroll
            for (int tg = 0; tg < TN; ++tg) {
                const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_rows[tg] + off32 + 4 * t_sub));
                const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_rows[tg] + off32 + 16 + 4 * t_sub));
                const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_rows[tg] + off4));
                mma_m16n8k64_acc_direct(acc[tg], q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
            }
        }
    }
    #pragma unroll
    for (int tg = 0; tg < TN; ++tg) {
        const int base_t = t0 + tg * 8;
        const int cnt = cnts[tg];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local_t = t_sub * 2 + j;
            if (local_t < cnt) {
                const int slot_idx = base_t + local_t;
                if constexpr (AtomicAccum) {
                    const float sc = d_s2 * __ldg(x_outer + slot_idx) * __ldg(bucket_w + slot_idx);
                    const int tok = __ldg(bucket_tok + slot_idx);
                    if (row0 < width) atomicAdd(&dst_out[size_t(tok) * width + row0], (j ? acc[tg][1] : acc[tg][0]) * sc);
                    if (row1 < width) atomicAdd(&dst_out[size_t(tok) * width + row1], (j ? acc[tg][3] : acc[tg][2]) * sc);
                } else {
                    const float sc = d_s2 * __ldg(x_outer + slot_idx);
                    if (row0 < width) dst_out[size_t(slot_idx) * width + row0] = (j ? acc[tg][1] : acc[tg][0]) * sc;
                    if (row1 < width) dst_out[size_t(slot_idx) * width + row1] = (j ? acc[tg][3] : acc[tg][2]) * sc;
                }
            }
        }
    }
}
#endif // QWEN4_HAS_SM120A_FP4

// Fast single-pass register-cached activation quantizer (zero 2nd global read!).
// Every 4 consecutive lanes own 4 float4s = 16 elements (1 NVFP4 block), writing coalesced uint16_t fp4.
template <int THREADS, int MAX_V4>
__global__ void quantize_rows_nvfp4_fast_kernel(const float* __restrict__ x,
                                                uint8_t* __restrict__ x_fp4,
                                                uint8_t* __restrict__ x_sf,
                                                float* __restrict__ x_outer,
                                                int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4   = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(row) * K);

    pdl_wait();

    float4 vals[MAX_V4];
    float amax = 0.0f;
    #pragma unroll
    for (int u = 0; u < MAX_V4; ++u) {
        const int i4 = u * THREADS + tid;
        if (i4 < n4) {
            const float4 v = __ldg(x4 + i4);
            vals[u] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    constexpr int NWARPS = THREADS / 32;
    __shared__ float s_wmax[NWARPS];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < NWARPS) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = NWARPS / 2; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float outer = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            x_outer[row] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    uint16_t* fp4_u16 = reinterpret_cast<uint16_t*>(x_fp4 + size_t(row) * (K >> 1));
    uint8_t* sf_row   = x_sf + size_t(row) * (K >> 4);

    #pragma unroll
    for (int u = 0; u < MAX_V4; ++u) {
        const int i4 = u * THREADS + tid;
        const bool active = (i4 < n4);
        const float4 v = active ? vals[u] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float bm = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        if (active) {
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

// General fallback quantizer for arbitrary K % 64 == 0 (K > 8192).
__global__ void quantize_rows_nvfp4_kernel(const float* __restrict__ x,
                                           uint8_t* __restrict__ x_fp4,
                                           uint8_t* __restrict__ x_sf,
                                           float* __restrict__ x_outer,
                                           int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = x + size_t(row) * K;

    float amax = 0.0f;
    const int n4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    for (int i = tid; i < n4; i += 256) {
        const float4 v = __ldg(x4 + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float outer = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0] = outer;
            x_outer[row] = outer;
        }
    }
    __syncthreads();

    const float outer = s_wmax[0];
    const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
    const int nb = K >> 4;
    const int q_lane = tid & 7;
    const int blk_start = tid >> 3;
    uint8_t* fp4_row = x_fp4 + size_t(row) * (K >> 1);
    uint8_t* sf_row  = x_sf  + size_t(row) * nb;

    for (int b = blk_start; b < nb; b += 32) {
        const float2 v = __ldg(reinterpret_cast<const float2*>(x_row + (b << 4) + (q_lane << 1)));
        float bm = fmaxf(fabsf(v.x), fabsf(v.y));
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
        if (q_lane == 0) sf_row[b] = sf_byte;
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        uint8_t packed = 0;
#ifdef QWEN4_HAS_SM120A_FP4
        uint16_t pair = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(pair) : "f"(v.x * inv), "f"(v.y * inv));
        packed = static_cast<uint8_t>(pair & 0xFFu);
#else
        packed = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(v.x * inv) | (nvfp4::encode_e2m1_rn(v.y * inv) << 4));
#endif
        fp4_row[(b << 3) + q_lane] = packed;
    }
}

inline void launch_quantize_rows_nvfp4(const float* x, uint8_t* x_fp4, uint8_t* x_sf,
                                       float* x_outer, int M, int K, cudaStream_t s = nullptr,
                                       bool use_pdl = false) {
    if (M <= 0 || K <= 0) return;
    if (K <= 1024) {
        launch_pdl(use_pdl, dim3(M), dim3(128), 0, s,
                   quantize_rows_nvfp4_fast_kernel<128, 2>, x, x_fp4, x_sf, x_outer, M, K);
    } else if (K <= 2048) {
        launch_pdl(use_pdl, dim3(M), dim3(512), 0, s,
                   quantize_rows_nvfp4_fast_kernel<512, 1>, x, x_fp4, x_sf, x_outer, M, K);
    } else if (K <= 4096) {
        launch_pdl(use_pdl, dim3(M), dim3(512), 0, s,
                   quantize_rows_nvfp4_fast_kernel<512, 2>, x, x_fp4, x_sf, x_outer, M, K);
    } else if (K <= 8192) {
        launch_pdl(use_pdl, dim3(M), dim3(512), 0, s,
                   quantize_rows_nvfp4_fast_kernel<512, 4>, x, x_fp4, x_sf, x_outer, M, K);
    } else {
        quantize_rows_nvfp4_kernel<<<M, 256, 0, s>>>(x, x_fp4, x_sf, x_outer, M, K);
    }
}

// Blackwell sm_120a FP4 Tensor Core Gate + Up + SwiGLU (8 output rows/warp, 4 warps/CTA = 32 rows/CTA).
// Direct-register zero-barrier m16n8k64 with per-row outer scale.
// Grid: ((ff_dim + 31) / 32, grid_y), Block: (32, 4).
__global__ void moe_nvfp4_mma_gate_up_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                             const uint8_t* __restrict__ up_exps, size_t u_eb,
                                             const uint8_t* __restrict__ x_fp4,
                                             const uint8_t* __restrict__ x_sf,
                                             const float* __restrict__ x_outer,
                                             const int* __restrict__ exp_offsets,
                                             const int* __restrict__ bucket_tok,
                                             float* __restrict__ moe_mid,
                                             int K, int ff_dim,
                                             const int* __restrict__ slot_of,
                                             const int* __restrict__ active_experts,
                                             const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row_base = (blockIdx.x * blockDim.y + warp) * 8;
    const int r_in_warp = lane >> 2; // 0..7
    const int row = row_base + r_in_warp;
    if (row_base >= ff_dim) return;
    const int safe_row = (row < ff_dim) ? row : (ff_dim - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4_row = g_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* g_sf_row  = g_slab + sf_off + size_t(safe_row) * sf_rb;
    const uint8_t* u_fp4_row = u_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* u_sf_row  = u_slab + sf_off + size_t(safe_row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    const int t_sub = lane & 3;
    const int n64 = K >> 6;
    for (int t0 = start; t0 < end; ) {
        const int rem = end - t0;
        if (rem > 32) {
            moe_nvfp4_mma_gate_up_tile<8>(g_fp4_row, g_sf_row, g_s2, u_fp4_row, u_sf_row, u_s2,
                                          x_fp4, x_sf, x_outer, bucket_tok, moe_mid,
                                          t0, end, row, ff_dim, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 64;
        } else if (rem > 16) {
            moe_nvfp4_mma_gate_up_tile<4>(g_fp4_row, g_sf_row, g_s2, u_fp4_row, u_sf_row, u_s2,
                                          x_fp4, x_sf, x_outer, bucket_tok, moe_mid,
                                          t0, end, row, ff_dim, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 32;
        } else if (rem > 8) {
            moe_nvfp4_mma_gate_up_tile<2>(g_fp4_row, g_sf_row, g_s2, u_fp4_row, u_sf_row, u_s2,
                                          x_fp4, x_sf, x_outer, bucket_tok, moe_mid,
                                          t0, end, row, ff_dim, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 16;
        } else {
            moe_nvfp4_mma_gate_up_tile<1>(g_fp4_row, g_sf_row, g_s2, u_fp4_row, u_sf_row, u_s2,
                                          x_fp4, x_sf, x_outer, bucket_tok, moe_mid,
                                          t0, end, row, ff_dim, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 8;
        }
    }
    pdl_trigger();
#else
    (void)gate_exps; (void)g_eb; (void)up_exps; (void)u_eb;
    (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)exp_offsets; (void)bucket_tok; (void)moe_mid; (void)K; (void)ff_dim;
    (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

// Mega-Fusion B3a: Blackwell sm_120a FP4 Tensor Core Gate + Up + SwiGLU + Inline Fixed-Outer NVFP4 Quant!
// Warps 0..3 compute 32 contiguous rows (2 exact 16-elem NVFP4 blocks) into 1 KiB SMEM, then quantize
// directly into mid_fp4/mid_sf/mid_outer with fixed_outer (0.25 -> covers |SwiGLU| up to 672!),
// eliminating 40 quantize_rows_nvfp4 launches + 40 FP32 d_moe_mid DRAM roundtrips per verify step!
// Grid: ((ff_dim + 31) / 32, grid_y), Block: (32, 4). Requires ff_dim % 32 == 0, K % 64 == 0.
__global__ void moe_nvfp4_mma_gate_up_emit_fp4_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                                      const uint8_t* __restrict__ up_exps, size_t u_eb,
                                                      const uint8_t* __restrict__ x_fp4,
                                                      const uint8_t* __restrict__ x_sf,
                                                      const float* __restrict__ x_outer,
                                                      const int* __restrict__ exp_offsets,
                                                      const int* __restrict__ bucket_tok,
                                                      uint8_t* __restrict__ mid_fp4,
                                                      uint8_t* __restrict__ mid_sf,
                                                      float* __restrict__ mid_outer,
                                                      int K, int ff_dim,
                                                      const int* __restrict__ slot_of,
                                                      const int* __restrict__ active_experts,
                                                      const int* __restrict__ n_active,
                                                      float fixed_outer = 0.25f) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) { pdl_trigger(); return; }
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) { pdl_trigger(); return; }
    const int row_cta = blockIdx.x * 32;
    if (row_cta >= ff_dim) { pdl_trigger(); return; }

    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..3
    const int r_in_warp = lane >> 2; // 0..7
    const int t_sub = lane & 3;      // 0..3
    const int local_row = warp * 8 + r_in_warp; // 0..31
    const int row = row_cta + local_row;
    const int safe_row = (row < ff_dim) ? row : (ff_dim - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4_row = g_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* g_sf_row  = g_slab + sf_off + size_t(safe_row) * sf_rb;
    const uint8_t* u_fp4_row = u_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* u_sf_row  = u_slab + sf_off + size_t(safe_row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    const int n64 = K >> 6;
    const float inv_6_outer = 1.0f / (6.0f * fixed_outer);
    __shared__ float s_mid[8][32];

    for (int t0 = start; t0 < end; t0 += 8) {
        const int cnt = min(8, end - t0);
        const int tok_slot = (r_in_warp < cnt) ? (t0 + r_in_warp) : t0;
        const int tok_id_lane = bucket_tok[tok_slot];
        const uint8_t* xf_row = x_fp4 + size_t(tok_id_lane) * fp4_rb;
        const uint8_t* xs_row = x_sf  + size_t(tok_id_lane) * sf_rb;

        float acc[4] = {};
        if ((n64 & 1) == 0) {
            const int n128 = n64 >> 1;
            const uint8_t* w_sf_ptr = (t_sub & 1) ? u_sf_row : g_sf_row;
            #pragma unroll 2
            for (int k128 = 0; k128 < n128; ++k128) {
                const size_t off64 = size_t(k128) * 64;
                const size_t off8  = size_t(k128) * 8;
                uint32_t g0_e, g2_e, g0_o, g2_o;
                uint32_t u0_e, u2_e, u0_o, u2_o;
                uint32_t x0_e, x1_e, x0_o, x1_o;
                moe_load_2k64_u4(g_fp4_row, off64, t_sub, g0_e, g2_e, g0_o, g2_o);
                moe_load_2k64_u4(u_fp4_row, off64, t_sub, u0_e, u2_e, u0_o, u2_o);
                moe_load_2k64_u4(xf_row, off64, t_sub, x0_e, x1_e, x0_o, x1_o);
                const uint2 raw_sf2 = __ldg(reinterpret_cast<const uint2*>(w_sf_ptr + off8));
                const uint32_t ws_e = (raw_sf2.x & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf2.x, 0x7f7f7f7fu);
                const uint32_t ws_o = (raw_sf2.y & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf2.y, 0x7f7f7f7fu);
                const uint2 xs2 = __ldg(reinterpret_cast<const uint2*>(xs_row + off8));
                mma_m16n8k64_acc_direct(acc, g0_e, u0_e, g2_e, u2_e, ws_e, x0_e, x1_e, xs2.x);
                mma_m16n8k64_acc_direct(acc, g0_o, u0_o, g2_o, u2_o, ws_o, x0_o, x1_o, xs2.y);
            }
        } else {
            #pragma unroll 4
            for (int k64 = 0; k64 < n64; ++k64) {
                const size_t off32 = size_t(k64) * 32;
                const size_t off4  = size_t(k64) * 4;
                const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4_row + off32 + 4 * t_sub));
                const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4_row + off32 + 4 * t_sub));
                const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4_row + off32 + 16 + 4 * t_sub));
                const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4_row + off32 + 16 + 4 * t_sub));
                const uint32_t raw_sf = __ldg(reinterpret_cast<const uint32_t*>(((t_sub & 1) ? u_sf_row : g_sf_row) + off4));
                const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
                const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_row + off32 + 4 * t_sub));
                const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_row + off32 + 16 + 4 * t_sub));
                const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_row + off4));
                mma_m16n8k64_acc_direct(acc, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local_t = t_sub * 2 + j;
            if (local_t < cnt) {
                const int tok_id = bucket_tok[t0 + local_t];
                const float xo = __ldg(x_outer + tok_id);
                const float gv = (j ? acc[1] : acc[0]) * (g_s2 * xo);
                const float uv = (j ? acc[3] : acc[2]) * (u_s2 * xo);
                s_mid[local_t][local_row] = (row < ff_dim) ? ((gv * sigmoid_f(gv)) * uv) : 0.0f;
            }
        }
        __syncthreads();

        // Each warp quantizes 1 token across 32 contiguous channels (lanes 0..15 = blk 0, lanes 16..31 = blk 1).
        for (int base = 0; base < cnt; base += 4) {
            const int lt = base + warp;
            const bool active = (lt < cnt);
            const float v = active ? s_mid[lt][lane] : 0.0f;
            float bm = fabsf(v);
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            uint8_t sf_byte = 0;
            if (bm > 0.0f) {
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
            }
            const int slot_idx = t0 + lt;
            if (active && (lane & 15) == 0) {
                mid_sf[size_t(slot_idx) * (ff_dim >> 4) + blockIdx.x * 2 + (lane >> 4)] = sf_byte;
                if (blockIdx.x == 0 && lane == 0) mid_outer[slot_idx] = fixed_outer;
            }
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f) ? (1.0f / (sf_f32 * fixed_outer)) : 0.0f;
            const float qv0 = v * inv;
            const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
            if (active && (lane & 1) == 0) {
                uint16_t pair = 0;
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                    : "=h"(pair) : "f"(qv0), "f"(qv1));
                mid_fp4[size_t(slot_idx) * (ff_dim >> 1) + blockIdx.x * 16 + (lane >> 1)] = static_cast<uint8_t>(pair & 0xFFu);
            }
        }
        if (t0 + 8 < end) __syncthreads();
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)gate_exps; (void)g_eb; (void)up_exps; (void)u_eb;
    (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)exp_offsets; (void)bucket_tok; (void)mid_fp4; (void)mid_sf; (void)mid_outer;
    (void)K; (void)ff_dim; (void)slot_of; (void)active_experts; (void)n_active; (void)fixed_outer;
#endif
}

// Blackwell sm_120a FP4 Tensor Core Down Projection -> slot_buf (16 output rows/warp, 4 warps/CTA = 64 rows/CTA).
// Grid: ((width + 63) / 64, grid_y), Block: (32, 4).
__global__ void moe_nvfp4_mma_down_slot_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                               const uint8_t* __restrict__ x_fp4,
                                               const uint8_t* __restrict__ x_sf,
                                               const float* __restrict__ x_outer,
                                               const int* __restrict__ exp_offsets,
                                               float* __restrict__ slot_out,
                                               int ff_dim, int width,
                                               const int* __restrict__ slot_of,
                                               const int* __restrict__ active_experts,
                                               const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row_base = (blockIdx.x * blockDim.y + warp) * 16;
    const int r_in_warp = lane >> 2; // 0..7
    const int row0 = row_base + r_in_warp;
    const int row1 = row0 + 8;
    if (row_base >= width) return;
    const int safe_r0 = (row0 < width) ? row0 : (width - 1);
    const int safe_r1 = (row1 < width) ? row1 : (width - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* d_slab = down_exps + e_idx * d_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb = nvfp4::sf_row_bytes(ff_dim);
    const size_t meta_off = nvfp4::meta_offset(width, ff_dim);

    const uint8_t* a_fp4_row = d_slab + size_t(safe_r0) * fp4_rb;
    const uint8_t* a_sf_row  = d_slab + sf_off + size_t(safe_r0) * sf_rb;
    const uint8_t* b_fp4_row = d_slab + size_t(safe_r1) * fp4_rb;
    const uint8_t* b_sf_row  = d_slab + sf_off + size_t(safe_r1) * sf_rb;
    const float d_s2 = *reinterpret_cast<const float*>(d_slab + meta_off);

    const int t_sub = lane & 3;
    const int n64 = ff_dim >> 6;
    for (int t0 = start; t0 < end; ) {
        const int rem = end - t0;
        if (rem > 32) {
            moe_nvfp4_mma_down_tile<8, false>(a_fp4_row, a_sf_row, b_fp4_row, b_sf_row, d_s2,
                                              x_fp4, x_sf, x_outer, slot_out, nullptr, nullptr,
                                              t0, end, row0, row1, width, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 64;
        } else if (rem > 16) {
            moe_nvfp4_mma_down_tile<4, false>(a_fp4_row, a_sf_row, b_fp4_row, b_sf_row, d_s2,
                                              x_fp4, x_sf, x_outer, slot_out, nullptr, nullptr,
                                              t0, end, row0, row1, width, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 32;
        } else if (rem > 8) {
            moe_nvfp4_mma_down_tile<2, false>(a_fp4_row, a_sf_row, b_fp4_row, b_sf_row, d_s2,
                                              x_fp4, x_sf, x_outer, slot_out, nullptr, nullptr,
                                              t0, end, row0, row1, width, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 16;
        } else {
            moe_nvfp4_mma_down_tile<1, false>(a_fp4_row, a_sf_row, b_fp4_row, b_sf_row, d_s2,
                                              x_fp4, x_sf, x_outer, slot_out, nullptr, nullptr,
                                              t0, end, row0, row1, width, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
            t0 += 8;
        }
    }
    pdl_trigger();
#else
    (void)down_exps; (void)d_eb; (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)exp_offsets; (void)slot_out;
    (void)ff_dim; (void)width; (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

// Blackwell sm_120a FP4 Tensor Core Down Projection -> direct weighted atomicAdd into out[tok, width].
// Eliminates slot_out GMEM roundtrip and moe_sum_slots_kernel launch (out pre-seeded with gated shexp).
// Grid: ((width + 63) / 64, grid_y), Block: (32, 4).
__global__ void moe_nvfp4_mma_down_accum_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                                const uint8_t* __restrict__ x_fp4,
                                                const uint8_t* __restrict__ x_sf,
                                                const float* __restrict__ x_outer,
                                                const int* __restrict__ exp_offsets,
                                                const int* __restrict__ bucket_tok,
                                                const float* __restrict__ bucket_w,
                                                float* __restrict__ out,
                                                int ff_dim, int width,
                                                const int* __restrict__ slot_of,
                                                const int* __restrict__ active_experts,
                                                const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row_base = (blockIdx.x * blockDim.y + warp) * 16;
    const int r_in_warp = lane >> 2;
    const int row0 = row_base + r_in_warp;
    const int row1 = row0 + 8;
    if (row_base >= width) return;
    const int safe_r0 = (row0 < width) ? row0 : (width - 1);
    const int safe_r1 = (row1 < width) ? row1 : (width - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* d_slab = down_exps + e_idx * d_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb = nvfp4::sf_row_bytes(ff_dim);
    const size_t meta_off = nvfp4::meta_offset(width, ff_dim);

    const uint8_t* a_fp4_row = d_slab + size_t(safe_r0) * fp4_rb;
    const uint8_t* a_sf_row  = d_slab + sf_off + size_t(safe_r0) * sf_rb;
    const uint8_t* b_fp4_row = d_slab + size_t(safe_r1) * fp4_rb;
    const uint8_t* b_sf_row  = d_slab + sf_off + size_t(safe_r1) * sf_rb;
    const float d_s2 = *reinterpret_cast<const float*>(d_slab + meta_off);

    const int t_sub = lane & 3;
    const int n64 = ff_dim >> 6;
    for (int t0 = start; t0 < end; t0 += 8) {
        moe_nvfp4_mma_down_tile<1, true>(a_fp4_row, a_sf_row, b_fp4_row, b_sf_row, d_s2,
                                         x_fp4, x_sf, x_outer, out, bucket_tok, bucket_w,
                                         t0, end, row0, row1, width, n64, fp4_rb, sf_rb, r_in_warp, t_sub);
    }
    pdl_trigger();
#else
    (void)down_exps; (void)d_eb; (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)exp_offsets; (void)bucket_tok; (void)bucket_w; (void)out;
    (void)ff_dim; (void)width; (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

#ifdef QWEN4_HAS_SM120A_FP4
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n");
}
__device__ __forceinline__ void cp_async_wait_group_1() {
    asm volatile("cp.async.wait_group 1;\n");
}
__device__ __forceinline__ void cp_async_wait_group_0() {
    asm volatile("cp.async.wait_group 0;\n");
}
#endif

// Blackwell sm_120a 2-stage cp.async double-buffered Gate+Up+SwiGLU for verify (M <= 16, K <= 2048, K % 128 == 0).
// Stages x_fp4/x_sf once in bank-conflict-free SMEM and pipelines 128-bit weight loads per warp with zero
// CTA-wide __syncthreads() inside the K loop. Mathematically bit-exact to moe_nvfp4_mma_gate_up_kernel.
// Grid: ((ff_dim + 31) / 32, grid_y), Block: (32, 4).
__global__ void moe_nvfp4_mma_gate_up_async_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                                   const uint8_t* __restrict__ up_exps, size_t u_eb,
                                                   const uint8_t* __restrict__ x_fp4,
                                                   const uint8_t* __restrict__ x_sf,
                                                   const float* __restrict__ x_outer,
                                                   const int* __restrict__ exp_offsets,
                                                   const int* __restrict__ bucket_tok,
                                                   float* __restrict__ moe_mid,
                                                   int K, int ff_dim,
                                                   const int* __restrict__ slot_of,
                                                   const int* __restrict__ active_experts,
                                                   const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..3
    const int tid = warp * 32 + lane;
    const int row_base = (blockIdx.x * blockDim.y + warp) * 8;
    const int r_in_warp = lane >> 2; // 0..7
    const int t_sub = lane & 3;      // 0..3
    const int row = row_base + r_in_warp;
    if (row_base >= ff_dim) return;
    const int safe_row = (row < ff_dim) ? row : (ff_dim - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4_row = g_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* u_fp4_row = u_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* g_sf_row  = g_slab + sf_off + size_t(safe_row) * sf_rb;
    const uint8_t* u_sf_row  = u_slab + sf_off + size_t(safe_row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    const int n128 = K >> 7;
    const int fp4_v4 = static_cast<int>(fp4_rb >> 4); // uint4s per row (<= 64 for K <= 2048)
    const int sf_u32 = static_cast<int>(sf_rb >> 2);  // uint32s per row (<= 32 for K <= 2048)

    // Bank-conflict-free padded SMEM: stride 260/36/20 -> 0 bank conflicts on all LDS.32 accesses, 16B aligned.
    alignas(16) __shared__ uint32_t s_xf[8][260];
    alignas(16) __shared__ uint32_t s_xs[8][36];
    alignas(16) __shared__ uint32_t s_g[2][4][8][20];
    alignas(16) __shared__ uint32_t s_u[2][4][8][20];

    for (int t0 = start; t0 < end; t0 += 8) {
        const int cnt = min(8, end - t0);
        // Cooperatively stage cnt <= 8 input rows (duplicated for lanes >= cnt) once per CTA.
        const int total_xf_v4 = 8 * fp4_v4;
        for (int idx = tid; idx < total_xf_v4; idx += 128) {
            const int tok = idx / fp4_v4;
            const int v = idx - tok * fp4_v4;
            const int tid_tok = bucket_tok[(tok < cnt) ? (t0 + tok) : t0];
            reinterpret_cast<uint4*>(&s_xf[tok][0])[v] =
                __ldg(reinterpret_cast<const uint4*>(x_fp4 + size_t(tid_tok) * fp4_rb) + v);
        }
        const int total_xs_u32 = 8 * sf_u32;
        for (int idx = tid; idx < total_xs_u32; idx += 128) {
            const int tok = idx / sf_u32;
            const int s = idx - tok * sf_u32;
            const int tid_tok = bucket_tok[(tok < cnt) ? (t0 + tok) : t0];
            s_xs[tok][s] = __ldg(reinterpret_cast<const uint32_t*>(x_sf + size_t(tid_tok) * sf_rb) + s);
        }
        __syncthreads();

        // Prime stage 0 (warp-private 16B cp.async.cg: 4 lanes = 64B = 1 row of K=128).
        cp_async_cg_16(&s_g[0][warp][r_in_warp][t_sub * 4], g_fp4_row + size_t(t_sub) * 16);
        cp_async_cg_16(&s_u[0][warp][r_in_warp][t_sub * 4], u_fp4_row + size_t(t_sub) * 16);
        cp_async_commit_group();

        float acc[4] = {};
        for (int k128 = 0; k128 < n128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n128) {
                const size_t noff = size_t(k128 + 1) * 64 + size_t(t_sub) * 16;
                cp_async_cg_16(&s_g[nxt][warp][r_in_warp][t_sub * 4], g_fp4_row + noff);
                cp_async_cg_16(&s_u[nxt][warp][r_in_warp][t_sub * 4], u_fp4_row + noff);
                cp_async_commit_group();
                cp_async_wait_group_1();
            } else {
                cp_async_wait_group_0();
            }
            __syncwarp();

            const uint2 raw_sf2 = __ldg(reinterpret_cast<const uint2*>(
                ((t_sub & 1) ? u_sf_row : g_sf_row) + size_t(k128) * 8));

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k64 = (k128 << 1) + sub;
                const uint32_t raw_sf = sub ? raw_sf2.y : raw_sf2.x;
                const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
                const uint32_t q0 = s_g[cur][warp][r_in_warp][sub * 8 + t_sub];
                const uint32_t q1 = s_u[cur][warp][r_in_warp][sub * 8 + t_sub];
                const uint32_t q2 = s_g[cur][warp][r_in_warp][sub * 8 + 4 + t_sub];
                const uint32_t q3 = s_u[cur][warp][r_in_warp][sub * 8 + 4 + t_sub];
                const uint32_t xq0 = s_xf[r_in_warp][k64 * 8 + t_sub];
                const uint32_t xq1 = s_xf[r_in_warp][k64 * 8 + 4 + t_sub];
                const uint32_t x_scales = s_xs[r_in_warp][k64];
                mma_m16n8k64_acc_direct(acc, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
            }
            __syncwarp();
        }

        if (row < ff_dim) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int local_t = t_sub * 2 + j;
                if (local_t < cnt) {
                    const int tid_tok = bucket_tok[t0 + local_t];
                    const float xo = __ldg(x_outer + tid_tok);
                    const float gv = (j ? acc[1] : acc[0]) * (g_s2 * xo);
                    const float uv = (j ? acc[3] : acc[2]) * (u_s2 * xo);
                    moe_mid[size_t(t0 + local_t) * ff_dim + row] = (gv * sigmoid_f(gv)) * uv;
                }
            }
        }
        if (t0 + 8 < end) __syncthreads();
    }
    pdl_trigger();
#else
    (void)gate_exps; (void)g_eb; (void)up_exps; (void)u_eb;
    (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)exp_offsets; (void)bucket_tok; (void)moe_mid; (void)K; (void)ff_dim;
    (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

// Blackwell sm_120a 2-stage cp.async double-buffered Down Projection for verify (M <= 16, ff_dim <= 1024, ff_dim % 128 == 0).
// Mathematically bit-exact to moe_nvfp4_mma_down_slot_kernel.
// Grid: ((width + 63) / 64, grid_y), Block: (32, 4).
__global__ void moe_nvfp4_mma_down_slot_async_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                                     const uint8_t* __restrict__ x_fp4,
                                                     const uint8_t* __restrict__ x_sf,
                                                     const float* __restrict__ x_outer,
                                                     const int* __restrict__ exp_offsets,
                                                     float* __restrict__ slot_out,
                                                     int ff_dim, int width,
                                                     const int* __restrict__ slot_of,
                                                     const int* __restrict__ active_experts,
                                                     const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int row_base = (blockIdx.x * blockDim.y + warp) * 16;
    const int r_in_warp = lane >> 2; // 0..7
    const int t_sub = lane & 3;      // 0..3
    const int row0 = row_base + r_in_warp;
    const int row1 = row0 + 8;
    if (row_base >= width) return;
    const int safe_r0 = (row0 < width) ? row0 : (width - 1);
    const int safe_r1 = (row1 < width) ? row1 : (width - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* d_slab = down_exps + e_idx * d_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb  = nvfp4::sf_row_bytes(ff_dim);
    const size_t meta_off = nvfp4::meta_offset(width, ff_dim);

    const uint8_t* a_fp4_row = d_slab + size_t(safe_r0) * fp4_rb;
    const uint8_t* b_fp4_row = d_slab + size_t(safe_r1) * fp4_rb;
    const uint8_t* a_sf_row  = d_slab + sf_off + size_t(safe_r0) * sf_rb;
    const uint8_t* b_sf_row  = d_slab + sf_off + size_t(safe_r1) * sf_rb;
    const float d_s2 = *reinterpret_cast<const float*>(d_slab + meta_off);

    const int n128 = ff_dim >> 7;
    const int fp4_v4 = static_cast<int>(fp4_rb >> 4); // <= 32 for ff_dim <= 1024
    const int sf_u32 = static_cast<int>(sf_rb >> 2);  // <= 16 for ff_dim <= 1024

    alignas(16) __shared__ uint32_t s_xf[8][132];
    alignas(16) __shared__ uint32_t s_xs[8][20];
    alignas(16) __shared__ uint32_t s_a[2][4][8][20];
    alignas(16) __shared__ uint32_t s_b[2][4][8][20];

    for (int t0 = start; t0 < end; t0 += 8) {
        const int cnt = min(8, end - t0);
        const int total_xf_v4 = 8 * fp4_v4;
        for (int idx = tid; idx < total_xf_v4; idx += 128) {
            const int tok = idx / fp4_v4;
            const int v = idx - tok * fp4_v4;
            const int tok_slot = (tok < cnt) ? (t0 + tok) : t0;
            reinterpret_cast<uint4*>(&s_xf[tok][0])[v] =
                __ldg(reinterpret_cast<const uint4*>(x_fp4 + size_t(tok_slot) * fp4_rb) + v);
        }
        const int total_xs_u32 = 8 * sf_u32;
        for (int idx = tid; idx < total_xs_u32; idx += 128) {
            const int tok = idx / sf_u32;
            const int s = idx - tok * sf_u32;
            const int tok_slot = (tok < cnt) ? (t0 + tok) : t0;
            s_xs[tok][s] = __ldg(reinterpret_cast<const uint32_t*>(x_sf + size_t(tok_slot) * sf_rb) + s);
        }
        __syncthreads();

        cp_async_cg_16(&s_a[0][warp][r_in_warp][t_sub * 4], a_fp4_row + size_t(t_sub) * 16);
        cp_async_cg_16(&s_b[0][warp][r_in_warp][t_sub * 4], b_fp4_row + size_t(t_sub) * 16);
        cp_async_commit_group();

        float acc[4] = {};
        for (int k128 = 0; k128 < n128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n128) {
                const size_t noff = size_t(k128 + 1) * 64 + size_t(t_sub) * 16;
                cp_async_cg_16(&s_a[nxt][warp][r_in_warp][t_sub * 4], a_fp4_row + noff);
                cp_async_cg_16(&s_b[nxt][warp][r_in_warp][t_sub * 4], b_fp4_row + noff);
                cp_async_commit_group();
                cp_async_wait_group_1();
            } else {
                cp_async_wait_group_0();
            }
            __syncwarp();

            const uint2 raw_sf2 = __ldg(reinterpret_cast<const uint2*>(
                ((t_sub & 1) ? b_sf_row : a_sf_row) + size_t(k128) * 8));

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k64 = (k128 << 1) + sub;
                const uint32_t raw_sf = sub ? raw_sf2.y : raw_sf2.x;
                const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
                const uint32_t q0 = s_a[cur][warp][r_in_warp][sub * 8 + t_sub];
                const uint32_t q1 = s_b[cur][warp][r_in_warp][sub * 8 + t_sub];
                const uint32_t q2 = s_a[cur][warp][r_in_warp][sub * 8 + 4 + t_sub];
                const uint32_t q3 = s_b[cur][warp][r_in_warp][sub * 8 + 4 + t_sub];
                const uint32_t xq0 = s_xf[r_in_warp][k64 * 8 + t_sub];
                const uint32_t xq1 = s_xf[r_in_warp][k64 * 8 + 4 + t_sub];
                const uint32_t x_scales = s_xs[r_in_warp][k64];
                mma_m16n8k64_acc_direct(acc, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
            }
            __syncwarp();
        }

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local_t = t_sub * 2 + j;
            if (local_t < cnt) {
                const float sc = d_s2 * __ldg(x_outer + t0 + local_t);
                if (row0 < width) slot_out[size_t(t0 + local_t) * width + row0] = (j ? acc[1] : acc[0]) * sc;
                if (row1 < width) slot_out[size_t(t0 + local_t) * width + row1] = (j ? acc[3] : acc[2]) * sc;
            }
        }
        if (t0 + 8 < end) __syncthreads();
    }
    pdl_trigger();
#else
    (void)down_exps; (void)d_eb; (void)x_fp4; (void)x_sf; (void)x_outer;
    (void)exp_offsets; (void)slot_out;
    (void)ff_dim; (void)width; (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

// ============================================================================
// 6. Blackwell sm_120a Fused Gate+Up+SwiGLU -> NVFP4 (Verify M<=16 & Prefill M>16)
// Eliminates FP32 d_moe_mid DRAM roundtrip and separate quantize_rows_nvfp4 launch!
// Uses per-k64 outer scales (n_k64 = ff_dim / 64) for higher accuracy + single-pass CTA quantization.
// ============================================================================

struct MoeWorkTile {
    int exp;
    int t_start;
    int t_count;
};

// Build load-balanced 64-token work tiles across all active experts (eliminates hot-expert skew in prefill).
// Grid: 1, Block: 256.
__global__ void build_moe_work_tiles_kernel(const int* __restrict__ exp_offsets,
                                            int n_experts,
                                            MoeWorkTile* __restrict__ tiles,
                                            int* __restrict__ n_tiles_out) {
    const int tid = threadIdx.x;
    __shared__ int s_total;
    if (tid == 0) s_total = 0;
    __syncthreads();

    for (int base = 0; base < n_experts; base += blockDim.x) {
        const int exp = base + tid;
        int start = 0, end = 0, cnt = 0;
        if (exp < n_experts) {
            start = exp_offsets[exp];
            end = exp_offsets[exp + 1];
            cnt = (end > start) ? ((end - start + 63) >> 6) : 0;
        }
        int dst = 0;
        if (cnt > 0) dst = atomicAdd(&s_total, cnt);
        for (int s = 0; s < cnt; ++s) {
            const int t0 = start + (s << 6);
            tiles[dst + s] = {exp, t0, min(64, end - t0)};
        }
    }
    __syncthreads();
    if (tid == 0) *n_tiles_out = s_total;
}

// Pre-gather quantized activations by bucket_tok into contiguous expert-bucket order ONCE per layer.
// Grid: pairs, Block: 256 (K % 64 == 0).
__global__ void pack_moe_x_nvfp4_kernel(const uint8_t* __restrict__ x_fp4,
                                        const uint8_t* __restrict__ x_sf,
                                        const float* __restrict__ x_outer,
                                        const int* __restrict__ bucket_tok,
                                        uint8_t* __restrict__ packed_fp4,
                                        uint8_t* __restrict__ packed_sf,
                                        float* __restrict__ packed_outer,
                                        int pairs, int K) {
    const int slot = blockIdx.x;
    if (slot >= pairs) return;
    const int tid = threadIdx.x;
    const int tok = bucket_tok[slot];
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);

    const uint4* src4 = reinterpret_cast<const uint4*>(x_fp4 + size_t(tok) * fp4_rb);
    uint4* dst4 = reinterpret_cast<uint4*>(packed_fp4 + size_t(slot) * fp4_rb);
    const int n16 = static_cast<int>(fp4_rb >> 4);
    for (int i = tid; i < n16; i += blockDim.x) {
        dst4[i] = __ldg(src4 + i);
    }

    const uint32_t* s_src = reinterpret_cast<const uint32_t*>(x_sf + size_t(tok) * sf_rb);
    uint32_t* s_dst = reinterpret_cast<uint32_t*>(packed_sf + size_t(slot) * sf_rb);
    const int ns4 = static_cast<int>(sf_rb >> 2);
    for (int i = tid; i < ns4; i += blockDim.x) {
        s_dst[i] = __ldg(s_src + i);
    }
    if (tid == 0) {
        packed_outer[slot] = __ldg(x_outer + tok);
    }
}

// Verify (M <= 16) fused Gate+Up+SwiGLU -> NVFP4 (64 rows = 1 k64 tile per CTA, 8 warps/CTA).
// Grid: (ff_dim / 64, max_active), Block: (32, 8).
__global__ void moe_nvfp4_mma_gate_up_fp4_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                                 const uint8_t* __restrict__ up_exps, size_t u_eb,
                                                 const uint8_t* __restrict__ x_fp4,
                                                 const uint8_t* __restrict__ x_sf,
                                                 const float* __restrict__ x_outer,
                                                 const int* __restrict__ exp_offsets,
                                                 const int* __restrict__ bucket_tok,
                                                 uint8_t* __restrict__ mid_fp4,
                                                 uint8_t* __restrict__ mid_sf,
                                                 float* __restrict__ mid_outer_k64,
                                                 int K, int ff_dim,
                                                 const int* __restrict__ slot_of,
                                                 const int* __restrict__ active_experts,
                                                 const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const int r_in_warp = lane >> 2; // 0..7
    const int t_sub = lane & 3;      // 0..3
    const int local_row = warp * 8 + r_in_warp; // 0..63
    const int row = blockIdx.x * 64 + local_row;
    const int safe_row = min(row, ff_dim - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);

    const uint8_t* g_fp4_row = g_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* g_sf_row  = g_slab + sf_off + size_t(safe_row) * sf_rb;
    const uint8_t* u_fp4_row = u_slab + size_t(safe_row) * fp4_rb;
    const uint8_t* u_sf_row  = u_slab + sf_off + size_t(safe_row) * sf_rb;
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);

    const int n64 = K >> 6;
    const int mid_fp4_rb = ff_dim >> 1;
    const int mid_sf_rb  = ff_dim >> 4;
    const int n_mid_k64  = ff_dim >> 6;

    __shared__ float s_mid[8][65];

    for (int t0 = start; t0 < end; t0 += 8) {
        const int cnt = min(8, end - t0);
        const int tok_slot = (r_in_warp < cnt) ? (t0 + r_in_warp) : t0;
        const int tid_tok = bucket_tok[tok_slot];
        const uint8_t* xf_row = x_fp4 + size_t(tid_tok) * fp4_rb + 4 * t_sub;
        const uint8_t* xs_row = x_sf + size_t(tid_tok) * sf_rb;

        float acc[4] = {};
        #pragma unroll 4
        for (int k64 = 0; k64 < n64; ++k64) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4_row + off32 + 4 * t_sub));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4_row + off32 + 4 * t_sub));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(g_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(u_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t raw_sf = __ldg(reinterpret_cast<const uint32_t*>(((t_sub & 1) ? u_sf_row : g_sf_row) + off4));
            const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
            const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_row + off32));
            const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_row + off32 + 16));
            const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_row + off4));
            mma_m16n8k64_acc_direct(acc, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
        }

        const int lt0 = t_sub * 2;
        const int lt1 = lt0 + 1;
        if (lt0 < cnt) {
            const float xo = __ldg(x_outer + bucket_tok[t0 + lt0]);
            const float gv = acc[0] * (g_s2 * xo);
            const float uv = acc[2] * (u_s2 * xo);
            s_mid[lt0][local_row] = (gv * sigmoid_f(gv)) * uv;
        }
        if (lt1 < cnt) {
            const float xo = __ldg(x_outer + bucket_tok[t0 + lt1]);
            const float gv = acc[1] * (g_s2 * xo);
            const float uv = acc[3] * (u_s2 * xo);
            s_mid[lt1][local_row] = (gv * sigmoid_f(gv)) * uv;
        }
        __syncthreads();

        // 1 warp per token (warp < cnt) quantizes 64 elements directly to NVFP4.
        if (warp < cnt) {
            const float v0 = s_mid[warp][lane * 2];
            const float v1 = s_mid[warp][lane * 2 + 1];
            float amax = fmaxf(fabsf(v0), fabsf(v1));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float outer = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
            const int slot_out_idx = t0 + warp;
            if (lane == 0) {
                mid_outer_k64[size_t(slot_out_idx) * n_mid_k64 + blockIdx.x] = outer;
            }
            const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
            float bm = fmaxf(fabsf(v0), fabsf(v1));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            uint8_t sf_byte = 0;
            if (outer > 0.0f && bm > 0.0f) {
                uint16_t enc = 0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
                sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
            }
            if ((lane & 7) == 0) {
                mid_sf[size_t(slot_out_idx) * mid_sf_rb + blockIdx.x * 4 + (lane >> 3)] = sf_byte;
            }
            const float sf_f32 = decode_f8_e4m3_one(sf_byte);
            const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(v0 * inv), "f"(v1 * inv));
            mid_fp4[size_t(slot_out_idx) * mid_fp4_rb + blockIdx.x * 32 + lane] = static_cast<uint8_t>(pair & 0xFFu);
        }
        if (t0 + 8 < end) __syncthreads();
    }
    pdl_trigger();
#else
    (void)gate_exps; (void)g_eb; (void)up_exps; (void)u_eb;
    (void)x_fp4; (void)x_sf; (void)x_outer; (void)exp_offsets; (void)bucket_tok;
    (void)mid_fp4; (void)mid_sf; (void)mid_outer_k64; (void)K; (void)ff_dim;
    (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

// Verify (M <= 16) Down projection consuming fused per-k64 NVFP4 intermediate (zero FP32 d_moe_mid!).
// Grid: ((width + 63) / 64, max_active), Block: (32, 4).
__global__ void moe_nvfp4_mma_down_slot_k64_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                                   const uint8_t* __restrict__ x_fp4,
                                                   const uint8_t* __restrict__ x_sf,
                                                   const float* __restrict__ x_outer_k64,
                                                   const int* __restrict__ exp_offsets,
                                                   float* __restrict__ slot_out,
                                                   int ff_dim, int width,
                                                   const int* __restrict__ slot_of,
                                                   const int* __restrict__ active_experts,
                                                   const int* __restrict__ n_active) {
#ifdef QWEN4_HAS_SM120A_FP4
    pdl_wait();
    const int exp = active_experts ? ((blockIdx.y < *n_active) ? active_experts[blockIdx.y] : -1)
                                   : static_cast<int>(blockIdx.y);
    if (exp < 0) return;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row_base = (blockIdx.x * blockDim.y + warp) * 16;
    const int r_in_warp = lane >> 2; // 0..7
    const int t_sub = lane & 3;
    const int row0 = row_base + r_in_warp;
    const int row1 = row0 + 8;
    if (row_base >= width) return;
    const int safe_r0 = min(row0, width - 1);
    const int safe_r1 = min(row1, width - 1);

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* d_slab = down_exps + e_idx * d_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb  = nvfp4::sf_row_bytes(ff_dim);
    const size_t meta_off = nvfp4::meta_offset(width, ff_dim);

    const uint8_t* a_fp4_row = d_slab + size_t(safe_r0) * fp4_rb;
    const uint8_t* a_sf_row  = d_slab + sf_off + size_t(safe_r0) * sf_rb;
    const uint8_t* b_fp4_row = d_slab + size_t(safe_r1) * fp4_rb;
    const uint8_t* b_sf_row  = d_slab + sf_off + size_t(safe_r1) * sf_rb;
    const float d_s2 = *reinterpret_cast<const float*>(d_slab + meta_off);

    const int n64 = ff_dim >> 6;
    for (int t0 = start; t0 < end; t0 += 8) {
        const int cnt = min(8, end - t0);
        const int tok_slot = (r_in_warp < cnt) ? (t0 + r_in_warp) : t0;
        const uint8_t* xf_row = x_fp4 + size_t(tok_slot) * fp4_rb + 4 * t_sub;
        const uint8_t* xs_row = x_sf + size_t(tok_slot) * sf_rb;
        const float* xo_row = x_outer_k64 + size_t(tok_slot) * n64;

        float acc[4] = {};
        #pragma unroll
        for (int k64 = 0; k64 < n64; ++k64) {
            const size_t off32 = size_t(k64) * 32;
            const size_t off4  = size_t(k64) * 4;
            const uint32_t q0 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4_row + off32 + 4 * t_sub));
            const uint32_t q1 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4_row + off32 + 4 * t_sub));
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(a_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t q3 = __ldg(reinterpret_cast<const uint32_t*>(b_fp4_row + off32 + 16 + 4 * t_sub));
            const uint32_t raw_sf = __ldg(reinterpret_cast<const uint32_t*>(((t_sub & 1) ? b_sf_row : a_sf_row) + off4));
            const uint32_t w_scales = (raw_sf & 0x7f7f7f7fu) & ~__vcmpeq4(raw_sf, 0x7f7f7f7fu);
            const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xf_row + off32));
            const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xf_row + off32 + 16));
            const uint32_t x_scales = __ldg(reinterpret_cast<const uint32_t*>(xs_row + off4));
            const float xo_self = __ldg(xo_row + k64);
            const float xo0 = __shfl_sync(0xffffffffu, xo_self, 4 * (2 * t_sub));
            const float xo1 = __shfl_sync(0xffffffffu, xo_self, 4 * (2 * t_sub + 1));
            float d[4] = {};
            mma_m16n8k64_acc_direct(d, q0, q1, q2, q3, w_scales, xq0, xq1, x_scales);
            acc[0] = fmaf(d[0], xo0, acc[0]);
            acc[1] = fmaf(d[1], xo1, acc[1]);
            acc[2] = fmaf(d[2], xo0, acc[2]);
            acc[3] = fmaf(d[3], xo1, acc[3]);
        }
        const int lt0 = t_sub * 2;
        const int lt1 = lt0 + 1;
        if (lt0 < cnt) {
            if (row0 < width) slot_out[size_t(t0 + lt0) * width + row0] = acc[0] * d_s2;
            if (row1 < width) slot_out[size_t(t0 + lt0) * width + row1] = acc[2] * d_s2;
        }
        if (lt1 < cnt) {
            if (row0 < width) slot_out[size_t(t0 + lt1) * width + row0] = acc[1] * d_s2;
            if (row1 < width) slot_out[size_t(t0 + lt1) * width + row1] = acc[3] * d_s2;
        }
    }
    pdl_trigger();
#else
    (void)down_exps; (void)d_eb; (void)x_fp4; (void)x_sf; (void)x_outer_k64;
    (void)exp_offsets; (void)slot_out; (void)ff_dim; (void)width;
    (void)slot_of; (void)active_experts; (void)n_active;
#endif
}

// Prefill (M > 16) load-balanced double-buffered 64x64 (K_TILE=128) SMEM-pipelined Gate+Up+SwiGLU -> NVFP4!
// Stride-20 SMEM eliminates all 4-way bank conflicts; union reuses staging SMEM for fused SwiGLU->FP4 quantization.
// Grid: (ff_dim / 64, max_tiles), Block: (32, 8).
__global__ void moe_nvfp4_prefill_gate_up_fp4_kernel(const uint8_t* __restrict__ gate_exps, size_t g_eb,
                                                     const uint8_t* __restrict__ up_exps, size_t u_eb,
                                                     const uint8_t* __restrict__ x_packed_fp4,
                                                     const uint8_t* __restrict__ x_packed_sf,
                                                     const float* __restrict__ x_packed_outer,
                                                     const MoeWorkTile* __restrict__ work_tiles,
                                                     const int* __restrict__ n_tiles,
                                                     uint8_t* __restrict__ mid_fp4,
                                                     uint8_t* __restrict__ mid_sf,
                                                     float* __restrict__ mid_outer_k64,
                                                     int K, int ff_dim,
                                                     const int* __restrict__ slot_of) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int exp = wt.exp;
    const int t_start = wt.t_start;
    const int t_count = wt.t_count;
    const int row_cta = blockIdx.x * 64;
    if (row_cta >= ff_dim || t_count <= 0) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..7
    const int lid   = warp * 32 + lane; // 0..255
    const int group = lane >> 2;   // 0..7
    const int tid   = lane & 3;    // 0..3
    const int wm    = warp >> 1;   // 0..3 (16 gate+up pairs/warp)
    const int wn    = warp & 1;    // 0..1 (32 tokens/warp)

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_slab = gate_exps + e_idx * g_eb;
    const uint8_t* u_slab = up_exps + e_idx * u_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(K);
    const size_t sf_off = nvfp4::sf_offset(ff_dim, K);
    const size_t sf_rb  = nvfp4::sf_row_bytes(K);
    const size_t meta_off = nvfp4::meta_offset(ff_dim, K);
    const float g_s2 = *reinterpret_cast<const float*>(g_slab + meta_off);
    const float u_s2 = *reinterpret_cast<const float*>(u_slab + meta_off);
    const int n128 = K >> 7;

    union PrefillGuSmem {
        struct {
            uint32_t gfp4[2][64][20];
            uint32_t ufp4[2][64][20];
            uint32_t xfp4[2][64][20];
            uint32_t gsf[2][64][2];
            uint32_t usf[2][64][2];
            uint32_t xsf[2][64][2];
        } st;
        float mid[64][65];
    };
    __shared__ PrefillGuSmem smem;

    const int lr_ld = lid >> 2; // 0..63
    const int c16   = lid & 3;  // 0..3
    const int gr    = row_cta + lr_ld;
    const uint8_t* gg_p = (gr < ff_dim) ? (g_slab + size_t(gr) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gu_p = (gr < ff_dim) ? (u_slab + size_t(gr) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gx_p = (lr_ld < t_count) ? (x_packed_fp4 + size_t(t_start + lr_ld) * fp4_rb + size_t(c16) * 16) : nullptr;

    const int sf_r = lid & 63;
    const uint8_t* ggsf_p = (lid < 64 && row_cta + sf_r < ff_dim) ? (g_slab + sf_off + size_t(row_cta + sf_r) * sf_rb) : nullptr;
    const uint8_t* gusf_p = (lid >= 64 && lid < 128 && row_cta + sf_r < ff_dim) ? (u_slab + sf_off + size_t(row_cta + sf_r) * sf_rb) : nullptr;
    const uint8_t* gxsf_p = (lid >= 128 && lid < 192 && sf_r < t_count) ? (x_packed_sf + size_t(t_start + sf_r) * sf_rb) : nullptr;

    float acc[2][4][4] = {};
    uint4 rg, ru, rx;
    uint2 rgsf, rusf, rxsf;

    #define MOE_GU_LOAD(KIDX) do { \
        const size_t _o64 = size_t(KIDX) * 64; \
        const size_t _o8  = size_t(KIDX) * 8; \
        rg   = gg_p   ? __ldg(reinterpret_cast<const uint4*>(gg_p + _o64)) : make_uint4(0, 0, 0, 0); \
        ru   = gu_p   ? __ldg(reinterpret_cast<const uint4*>(gu_p + _o64)) : make_uint4(0, 0, 0, 0); \
        rx   = gx_p   ? __ldg(reinterpret_cast<const uint4*>(gx_p + _o64)) : make_uint4(0, 0, 0, 0); \
        rgsf = ggsf_p ? __ldg(reinterpret_cast<const uint2*>(ggsf_p + _o8)) : make_uint2(0, 0); \
        rusf = gusf_p ? __ldg(reinterpret_cast<const uint2*>(gusf_p + _o8)) : make_uint2(0, 0); \
        rxsf = gxsf_p ? __ldg(reinterpret_cast<const uint2*>(gxsf_p + _o8)) : make_uint2(0, 0); \
    } while (0)

    #define MOE_GU_STORE(ST) do { \
        *reinterpret_cast<uint4*>(&smem.st.gfp4[(ST)][lr_ld][c16 * 4]) = rg; \
        *reinterpret_cast<uint4*>(&smem.st.ufp4[(ST)][lr_ld][c16 * 4]) = ru; \
        *reinterpret_cast<uint4*>(&smem.st.xfp4[(ST)][lr_ld][c16 * 4]) = rx; \
        if (lid < 64) { \
            smem.st.gsf[(ST)][sf_r][0] = (rgsf.x & 0x7f7f7f7fu) & ~__vcmpeq4(rgsf.x, 0x7f7f7f7fu); \
            smem.st.gsf[(ST)][sf_r][1] = (rgsf.y & 0x7f7f7f7fu) & ~__vcmpeq4(rgsf.y, 0x7f7f7f7fu); \
        } else if (lid < 128) { \
            smem.st.usf[(ST)][sf_r][0] = (rusf.x & 0x7f7f7f7fu) & ~__vcmpeq4(rusf.x, 0x7f7f7f7fu); \
            smem.st.usf[(ST)][sf_r][1] = (rusf.y & 0x7f7f7f7fu) & ~__vcmpeq4(rusf.y, 0x7f7f7f7fu); \
        } else if (lid < 192) { \
            smem.st.xsf[(ST)][sf_r][0] = rxsf.x; \
            smem.st.xsf[(ST)][sf_r][1] = rxsf.y; \
        } \
    } while (0)

    MOE_GU_LOAD(0);
    MOE_GU_STORE(0);
    __syncthreads();

    for (int k128 = 0; k128 < n128; ++k128) {
        const int st = k128 & 1;
        if (k128 + 1 < n128) {
            MOE_GU_LOAD(k128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kw = sub * 8;
            uint32_t xq0[4], xq1[4], xs[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lt = wn * 32 + nt * 8 + group;
                xq0[nt] = smem.st.xfp4[st][lt][kw + tid];
                xq1[nt] = smem.st.xfp4[st][lt][kw + 4 + tid];
                xs[nt]  = smem.st.xsf[st][lt][sub];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int lr = wm * 16 + mt * 8 + group;
                const uint32_t q0 = smem.st.gfp4[st][lr][kw + tid];
                const uint32_t q1 = smem.st.ufp4[st][lr][kw + tid];
                const uint32_t q2 = smem.st.gfp4[st][lr][kw + 4 + tid];
                const uint32_t q3 = smem.st.ufp4[st][lr][kw + 4 + tid];
                const uint32_t ws = (tid & 1) ? smem.st.usf[st][lr][sub] : smem.st.gsf[st][lr][sub];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_m16n8k64_acc_direct(acc[mt][nt], q0, q1, q2, q3, ws, xq0[nt], xq1[nt], xs[nt]);
                }
            }
        }

        if (k128 + 1 < n128) {
            MOE_GU_STORE((k128 + 1) & 1);
            __syncthreads();
        }
    }
    #undef MOE_GU_LOAD
    #undef MOE_GU_STORE

    __syncthreads(); // Done reading smem.st; reuse SMEM for smem.mid!

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lt0 = wn * 32 + nt * 8 + 2 * tid;
        const int lt1 = lt0 + 1;
        const float xo0 = (lt0 < t_count) ? __ldg(x_packed_outer + t_start + lt0) : 0.0f;
        const float xo1 = (lt1 < t_count) ? __ldg(x_packed_outer + t_start + lt1) : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int lr = wm * 16 + mt * 8 + group;
            if (lt0 < t_count) {
                const float gv = acc[mt][nt][0] * (g_s2 * xo0);
                const float uv = acc[mt][nt][2] * (u_s2 * xo0);
                smem.mid[lt0][lr] = (gv * sigmoid_f(gv)) * uv;
            }
            if (lt1 < t_count) {
                const float gv = acc[mt][nt][1] * (g_s2 * xo1);
                const float uv = acc[mt][nt][3] * (u_s2 * xo1);
                smem.mid[lt1][lr] = (gv * sigmoid_f(gv)) * uv;
            }
        }
    }
    __syncthreads();

    const int mid_fp4_rb = ff_dim >> 1;
    const int mid_sf_rb  = ff_dim >> 4;
    const int n_mid_k64  = ff_dim >> 6;
    for (int lt = warp; lt < t_count; lt += 8) {
        const float v0 = smem.mid[lt][lane * 2];
        const float v1 = smem.mid[lt][lane * 2 + 1];
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float outer = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        const int slot_out_idx = t_start + lt;
        if (lane == 0) {
            mid_outer_k64[size_t(slot_out_idx) * n_mid_k64 + blockIdx.x] = outer;
        }
        const float inv_6_outer = (outer > 0.0f) ? (1.0f / (6.0f * outer)) : 0.0f;
        float bm = fmaxf(fabsf(v0), fabsf(v1));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        if (outer > 0.0f && bm > 0.0f) {
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
        }
        if ((lane & 7) == 0) {
            mid_sf[size_t(slot_out_idx) * mid_sf_rb + blockIdx.x * 4 + (lane >> 3)] = sf_byte;
        }
        const float sf_f32 = decode_f8_e4m3_one(sf_byte);
        const float inv = (sf_f32 > 0.0f && outer > 0.0f) ? (1.0f / (sf_f32 * outer)) : 0.0f;
        uint16_t pair = 0;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
            : "=h"(pair) : "f"(v0 * inv), "f"(v1 * inv));
        mid_fp4[size_t(slot_out_idx) * mid_fp4_rb + blockIdx.x * 32 + lane] = static_cast<uint8_t>(pair & 0xFFu);
    }
#else
    (void)gate_exps; (void)g_eb; (void)up_exps; (void)u_eb;
    (void)x_packed_fp4; (void)x_packed_sf; (void)x_packed_outer;
    (void)work_tiles; (void)n_tiles; (void)mid_fp4; (void)mid_sf; (void)mid_outer_k64;
    (void)K; (void)ff_dim; (void)slot_of;
#endif
}

// Prefill (M > 16) load-balanced double-buffered 128x64 (K_TILE=128) SMEM-pipelined Down projection!
// Grid: (width / 128, max_tiles), Block: (32, 8).
__global__ void moe_nvfp4_prefill_down_k64_kernel(const uint8_t* __restrict__ down_exps, size_t d_eb,
                                                  const uint8_t* __restrict__ mid_fp4,
                                                  const uint8_t* __restrict__ mid_sf,
                                                  const float* __restrict__ mid_outer_k64,
                                                  const MoeWorkTile* __restrict__ work_tiles,
                                                  const int* __restrict__ n_tiles,
                                                  float* __restrict__ slot_out,
                                                  int ff_dim, int width,
                                                  const int* __restrict__ slot_of,
                                                  const int* __restrict__ bucket_tok = nullptr,
                                                  const float* __restrict__ bucket_w = nullptr) {
#ifdef QWEN4_HAS_SM120A_FP4
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int exp = wt.exp;
    const int t_start = wt.t_start;
    const int t_count = wt.t_count;
    const int row_cta = blockIdx.x * 128;
    if (row_cta >= width || t_count <= 0) return;

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..7
    const int lid   = warp * 32 + lane;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int wm    = warp >> 1; // 0..3 (32 rows/warp)
    const int wn    = warp & 1;  // 0..1 (32 toks/warp)

    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* d_slab = down_exps + e_idx * d_eb;
    const size_t fp4_rb = nvfp4::fp4_row_bytes(ff_dim);
    const size_t sf_off = nvfp4::sf_offset(width, ff_dim);
    const size_t sf_rb  = nvfp4::sf_row_bytes(ff_dim);
    const float d_s2    = *reinterpret_cast<const float*>(d_slab + nvfp4::meta_offset(width, ff_dim));
    const int n64  = ff_dim >> 6;
    const int n128 = ff_dim >> 7;

    __shared__ uint32_t s_wfp4[2][128][20];
    __shared__ uint32_t s_xfp4[2][64][20];
    __shared__ uint32_t s_wsf[2][128][2];
    __shared__ uint32_t s_xsf[2][64][2];
    __shared__ float s_xout[2][64][2];

    const int lr0 = lid >> 2;   // 0..63
    const int lr1 = lr0 + 64;   // 64..127
    const int c16 = lid & 3;    // 0..3
    const int gr0 = row_cta + lr0;
    const int gr1 = row_cta + lr1;
    const uint8_t* gw_p0 = (gr0 < width) ? (d_slab + size_t(gr0) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gw_p1 = (gr1 < width) ? (d_slab + size_t(gr1) * fp4_rb + size_t(c16) * 16) : nullptr;
    const uint8_t* gx_p  = (lr0 < t_count) ? (mid_fp4 + size_t(t_start + lr0) * fp4_rb + size_t(c16) * 16) : nullptr;

    const int wsf_gr = row_cta + lid;
    const uint8_t* gwsf_p = (lid < 128 && wsf_gr < width) ? (d_slab + sf_off + size_t(wsf_gr) * sf_rb) : nullptr;
    const int xsf_lt = lid - 128;
    const uint8_t* gxsf_p = (lid >= 128 && lid < 192 && xsf_lt < t_count) ? (mid_sf + size_t(t_start + xsf_lt) * sf_rb) : nullptr;
    const int xo_lt = lid - 192;
    const float* gxo_p = (lid >= 192 && xo_lt < t_count) ? (mid_outer_k64 + size_t(t_start + xo_lt) * n64) : nullptr;

    float acc[2][4][4] = {};
    uint4 rw0, rw1, rx;
    uint2 rwsf, rxsf;
    float2 rxo;

    #define MOE_DN_LOAD(KIDX) do { \
        const size_t _o64 = size_t(KIDX) * 64; \
        const size_t _o8  = size_t(KIDX) * 8; \
        rw0  = gw_p0  ? __ldg(reinterpret_cast<const uint4*>(gw_p0 + _o64)) : make_uint4(0, 0, 0, 0); \
        rw1  = gw_p1  ? __ldg(reinterpret_cast<const uint4*>(gw_p1 + _o64)) : make_uint4(0, 0, 0, 0); \
        rx   = gx_p   ? __ldg(reinterpret_cast<const uint4*>(gx_p + _o64))  : make_uint4(0, 0, 0, 0); \
        rwsf = gwsf_p ? __ldg(reinterpret_cast<const uint2*>(gwsf_p + _o8)) : make_uint2(0, 0); \
        rxsf = gxsf_p ? __ldg(reinterpret_cast<const uint2*>(gxsf_p + _o8)) : make_uint2(0, 0); \
        rxo  = gxo_p  ? __ldg(reinterpret_cast<const float2*>(gxo_p + (KIDX) * 2)) : make_float2(0.0f, 0.0f); \
    } while (0)

    #define MOE_DN_STORE(ST) do { \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][lr0][c16 * 4]) = rw0; \
        *reinterpret_cast<uint4*>(&s_wfp4[(ST)][lr1][c16 * 4]) = rw1; \
        *reinterpret_cast<uint4*>(&s_xfp4[(ST)][lr0][c16 * 4]) = rx; \
        if (lid < 128) { \
            s_wsf[(ST)][lid][0] = (rwsf.x & 0x7f7f7f7fu) & ~__vcmpeq4(rwsf.x, 0x7f7f7f7fu); \
            s_wsf[(ST)][lid][1] = (rwsf.y & 0x7f7f7f7fu) & ~__vcmpeq4(rwsf.y, 0x7f7f7f7fu); \
        } else if (lid < 192) { \
            s_xsf[(ST)][xsf_lt][0] = rxsf.x; \
            s_xsf[(ST)][xsf_lt][1] = rxsf.y; \
        } else { \
            s_xout[(ST)][xo_lt][0] = rxo.x; \
            s_xout[(ST)][xo_lt][1] = rxo.y; \
        } \
    } while (0)

    MOE_DN_LOAD(0);
    MOE_DN_STORE(0);
    __syncthreads();

    for (int k128 = 0; k128 < n128; ++k128) {
        const int st = k128 & 1;
        if (k128 + 1 < n128) {
            MOE_DN_LOAD(k128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kw = sub * 8;
            uint32_t xq0[4], xq1[4], xs[4];
            float xo0[4], xo1[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lt = wn * 32 + nt * 8 + group;
                xq0[nt] = s_xfp4[st][lt][kw + tid];
                xq1[nt] = s_xfp4[st][lt][kw + 4 + tid];
                xs[nt]  = s_xsf[st][lt][sub];
                const int ot0 = wn * 32 + nt * 8 + 2 * tid;
                xo0[nt] = s_xout[st][ot0][sub];
                xo1[nt] = s_xout[st][ot0 + 1][sub];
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
                    float d[4] = {};
                    mma_m16n8k64_acc_direct(d, q0, q1, q2, q3, ws, xq0[nt], xq1[nt], xs[nt]);
                    acc[mt][nt][0] = fmaf(d[0], xo0[nt], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(d[1], xo1[nt], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(d[2], xo0[nt], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(d[3], xo1[nt], acc[mt][nt][3]);
                }
            }
        }

        if (k128 + 1 < n128) {
            MOE_DN_STORE((k128 + 1) & 1);
            __syncthreads();
        }
    }
    #undef MOE_DN_LOAD
    #undef MOE_DN_STORE

    if (bucket_tok != nullptr && bucket_w != nullptr) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lt0 = wn * 32 + nt * 8 + 2 * tid;
            const int lt1 = lt0 + 1;
            const bool ok0 = (lt0 < t_count);
            const bool ok1 = (lt1 < t_count);
            const int tok0 = ok0 ? __ldg(bucket_tok + t_start + lt0) : 0;
            const int tok1 = ok1 ? __ldg(bucket_tok + t_start + lt1) : 0;
            const float sc0 = ok0 ? (__ldg(bucket_w + t_start + lt0) * d_s2) : 0.0f;
            const float sc1 = ok1 ? (__ldg(bucket_w + t_start + lt1) * d_s2) : 0.0f;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = row_cta + wm * 32 + mt * 16 + group;
                const int r1 = r0 + 8;
                if (r0 < width) {
                    if (ok0) atomicAdd(&slot_out[size_t(tok0) * width + r0], acc[mt][nt][0] * sc0);
                    if (ok1) atomicAdd(&slot_out[size_t(tok1) * width + r0], acc[mt][nt][1] * sc1);
                }
                if (r1 < width) {
                    if (ok0) atomicAdd(&slot_out[size_t(tok0) * width + r1], acc[mt][nt][2] * sc0);
                    if (ok1) atomicAdd(&slot_out[size_t(tok1) * width + r1], acc[mt][nt][3] * sc1);
                }
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lt0 = wn * 32 + nt * 8 + 2 * tid;
            const int lt1 = lt0 + 1;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = row_cta + wm * 32 + mt * 16 + group;
                const int r1 = r0 + 8;
                if (r0 < width) {
                    if (lt0 < t_count) slot_out[size_t(t_start + lt0) * width + r0] = acc[mt][nt][0] * d_s2;
                    if (lt1 < t_count) slot_out[size_t(t_start + lt1) * width + r0] = acc[mt][nt][1] * d_s2;
                }
                if (r1 < width) {
                    if (lt0 < t_count) slot_out[size_t(t_start + lt0) * width + r1] = acc[mt][nt][2] * d_s2;
                    if (lt1 < t_count) slot_out[size_t(t_start + lt1) * width + r1] = acc[mt][nt][3] * d_s2;
                }
            }
        }
    }
#else
    (void)down_exps; (void)d_eb; (void)mid_fp4; (void)mid_sf; (void)mid_outer_k64;
    (void)work_tiles; (void)n_tiles; (void)slot_out; (void)ff_dim; (void)width; (void)slot_of;
    (void)bucket_tok; (void)bucket_w;
#endif
}

// Runtime probe: returns true only when compiled with sm_120a/sm_121a FP4 MMA PTX.
__global__ void probe_sm120a_fp4_kernel(int* out) {
#ifdef QWEN4_HAS_SM120A_FP4
    *out = 1;
#else
    *out = 0;
#endif
}

inline bool sm120a_fp4_mma_compiled(cudaStream_t stream = nullptr) {
    int* d_flag = nullptr;
    int h_flag = 0;
    if (cudaMalloc(&d_flag, sizeof(int)) != cudaSuccess) return false;
    probe_sm120a_fp4_kernel<<<1, 1, 0, stream>>>(d_flag);
    if (cudaMemcpyAsync(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess) {
        cudaStreamSynchronize(stream);
    }
    cudaFree(d_flag);
    return h_flag != 0;
}

} // namespace qwen4::nvfp4_k
