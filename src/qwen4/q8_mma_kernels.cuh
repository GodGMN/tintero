#pragma once

// Native INT8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) GEMM kernels
// directly multiplying Q8_0 weights [N, K] x Q8_1 activations [M, K] -> FP32 [M, N] on sm_80+.
//
// Why this is fast on Ampere/Ada/Blackwell:
//   - Q8_0 and Q8_1 both use 32-element quantization blocks, matching m16n8k32's K=32 exactly.
//   - Every mma.sync computes the exact integer dot product of one Q8_0 block x one Q8_1 block
//     with zero FP16 dequantization and zero Q8_1 offset terms (Q8_0 is symmetric).
//   - Small-M (M=2..8): high-occupancy KWARPS + split-K across CTAs saturates 170+ SMs on cold DRAM,
//     plus fused INT8 MMA Hyper-Connection up+reduce+Q8_1 kernel.
//   - Prefill (M>8): 64x32 tiled INT8 MMA with 4x weight reuse, 0-bank-conflict SMEM activation reuse,
//     and zero FP16 dequantization.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "pdl.cuh"

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define QWEN4_HAS_SM80_Q8_MMA 1
#endif

namespace qwen4::q8_mma {

__device__ __forceinline__ float load_fp16_align2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

__device__ __forceinline__ uint32_t load_u32_q8_block(const uint8_t* p, int ib) {
    if (ib & 1) {
        // Odd Q8_0 block inside a 16B-aligned tile: ib*34 + 2 is 4-byte aligned (36, 104, 172, 240).
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return load_u32_align2(p);
}

__device__ __forceinline__ float q8_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Cooperatively load a 16-row x 272-byte (17 uint4s = 8 Q8_0 blocks) weight tile using all 32 lanes.
__device__ __forceinline__ void load_sw_16x17(uint4 dst[16][17], const uint8_t* __restrict__ w,
                                              size_t row_bytes, int row0, int N, size_t w_off, int lane) {
    #pragma unroll
    for (int idx = lane; idx < 272; idx += 32) {
        // Exact integer division by 17 for 0 <= idx < 272: (271 * 3856) >> 16 == 15.
        const int r = (idx * 3856) >> 16;
        const int c = idx - r * 17;
        const int gr = row0 + r;
        dst[r][c] = (gr < N)
            ? __ldg(reinterpret_cast<const uint4*>(w + size_t(gr) * row_bytes + w_off) + c)
            : make_uint4(0, 0, 0, 0);
    }
}

template <int NT, bool SplitK>
__device__ __forceinline__ void emit_small_quad(float* __restrict__ y, int N, int r0, int r1,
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

#ifdef QWEN4_HAS_SM80_Q8_MMA
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ============================================================================
// 1. Small-M (M = 2..8) Q8_0 x Q8_1 INT8 Tensor Core GEMM (DFlash2 / MTP verify)
// Grid: ((N + 15) / 16, split_k), Block: (32, KWARPS) where KWARPS in {1, 2, 4}.
// Requires: K % 256 == 0, 16-byte aligned w & row_bytes.
// ============================================================================
template <int NT, int KWARPS, bool SplitK>
__global__ void gemm_q8_0_q8_1_mma_small_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                float* __restrict__ y, int K, int N) {
#ifdef QWEN4_HAS_SM80_Q8_MMA
    static_assert(NT >= 2 && NT <= 8);
    static_assert(KWARPS == 1 || KWARPS == 2 || KWARPS == 4);
    const int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2; // 0..7
    const int tid = lane & 3;    // 0..3
    const int nb = K >> 5;
    const int n8 = nb >> 3;

    const int split_id = SplitK ? static_cast<int>(blockIdx.y) : 0;
    const int split_n  = SplitK ? static_cast<int>(gridDim.y) : 1;
    const int g8_begin = (split_id * n8) / split_n;
    const int g8_end   = ((split_id + 1) * n8) / split_n;

    __shared__ uint4 s_w[KWARPS][16][17];
    __shared__ float s_red[KWARPS > 1 ? KWARPS : 1][16][8];

    const int tok_self = (group < NT) ? group : 0;
    const int8_t* xq_self = xq + size_t(tok_self) * K + 4 * tid;
    const __half2* xds_self = xds + size_t(tok_self) * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);

    for (int g8 = g8_begin + warp; g8 < g8_end; g8 += KWARPS) {
        load_sw_16x17(s_w[warp], w, row_bytes, row0, N, size_t(g8) * 272, lane);
        __syncwarp();

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = (g8 << 3) + ib;
            const uint8_t* blk0 = sw_r0 + ib * 34;
            const uint8_t* blk1 = sw_r1 + ib * 34;
            const float dw0 = load_fp16_align2(blk0);
            const float dw1 = load_fp16_align2(blk1);
            const uint32_t a0 = load_u32_q8_block(blk0 + 2 + 4 * tid, ib);
            const uint32_t a1 = load_u32_q8_block(blk1 + 2 + 4 * tid, ib);
            const uint32_t a2 = load_u32_q8_block(blk0 + 18 + 4 * tid, ib);
            const uint32_t a3 = load_u32_q8_block(blk1 + 18 + 4 * tid, ib);

            const int x_off = b << 5;
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off + 16));
            const float dx_self = __low2float(xds_self[b]);

            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const float dx_c0 = __shfl_sync(0xffffffffu, dx_self, (2 * tid) * 4);
            const float dx_c1 = __shfl_sync(0xffffffffu, dx_self, (2 * tid + 1) * 4);
            acc0 = fmaf(dw0 * dx_c0, static_cast<float>(d0), acc0);
            acc1 = fmaf(dw0 * dx_c1, static_cast<float>(d1), acc1);
            acc2 = fmaf(dw1 * dx_c0, static_cast<float>(d2), acc2);
            acc3 = fmaf(dw1 * dx_c1, static_cast<float>(d3), acc3);
        }
        __syncwarp();
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const int r0 = row0 + group;
    const int r1 = r0 + 8;

    if constexpr (KWARPS == 1) {
        emit_small_quad<NT, SplitK>(y, N, r0, r1, col0, col1, acc0, acc1, acc2, acc3);
    } else {
        s_red[warp][group][col0] = acc0;
        s_red[warp][group][col1] = acc1;
        s_red[warp][group + 8][col0] = acc2;
        s_red[warp][group + 8][col1] = acc3;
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
            emit_small_quad<NT, SplitK>(y, N, r0, r1, col0, col1, v0, v1, v2, v3);
        }
    }
#else
    (void)w; (void)row_bytes; (void)xq; (void)xds; (void)y; (void)K; (void)N;
#endif
}

// ============================================================================
// 2. Prefill (M > 8) Q8_0 x Q8_1 INT8 Tensor Core GEMM (64 rows x 32 tokens / CTA)
// Zero FP16 dequantization! 4x weight reuse per warp + 4x SMEM activation reuse across warps.
// Grid: ((N + 63) / 64, (M + 31) / 32), Block: (32, 4).
// ============================================================================
__global__ void gemm_q8_0_q8_1_mma_prefill_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                  const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                  float* __restrict__ y, int M, int N, int K) {
#ifdef QWEN4_HAS_SM80_Q8_MMA
    const int row_cta = blockIdx.x * 64;
    const int tok_cta = blockIdx.y * 32;
    if (row_cta >= N || tok_cta >= M) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int lid = warp * 32 + lane; // 0..127
    const int group = lane >> 2;      // 0..7
    const int tid = lane & 3;         // 0..3
    const int row_w = row_cta + warp * 16;
    const int nb = K >> 5;
    const int n8 = nb >> 3;

    // 27.1 KiB SMEM/CTA -> fits 3 CTAs/SM (12 warps/SM) on sm_89 / sm_120.
    __shared__ uint4 s_w[4][16][17];
    __shared__ int8_t s_x[32][256 + 16];
    __shared__ float s_dx[32][8];

    float acc[4][4] = {};
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);

    for (int g8 = 0; g8 < n8; ++g8) {
        const size_t w_off = size_t(g8) * 272;
        if (lane < 17) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int gr = row_w + r;
                s_w[warp][r][lane] = (gr < N)
                    ? __ldg(reinterpret_cast<const uint4*>(w + size_t(gr) * row_bytes + w_off) + lane)
                    : make_uint4(0, 0, 0, 0);
            }
        }
        const int x_col_base = g8 << 8;
        const int b_base = g8 << 3;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 128 + lid;
            const int lt = idx >> 4;
            const int c16 = idx & 15;
            const int gt = tok_cta + lt;
            *reinterpret_cast<uint4*>(&s_x[lt][c16 * 16]) = (gt < M)
                ? __ldg(reinterpret_cast<const uint4*>(xq + size_t(gt) * K + x_col_base) + c16)
                : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 128 + lid;
            const int lt = idx >> 3;
            const int ib = idx & 7;
            const int gt = tok_cta + lt;
            s_dx[lt][ib] = (gt < M) ? __low2float(xds[size_t(gt) * nb + b_base + ib]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blk0 = sw_r0 + ib * 34;
            const uint8_t* blk1 = sw_r1 + ib * 34;
            const float dw0 = load_fp16_align2(blk0);
            const float dw1 = load_fp16_align2(blk1);
            const uint32_t a0 = load_u32_align2(blk0 + 2 + 4 * tid);
            const uint32_t a1 = load_u32_align2(blk1 + 2 + 4 * tid);
            const uint32_t a2 = load_u32_align2(blk0 + 18 + 4 * tid);
            const uint32_t a3 = load_u32_align2(blk1 + 18 + 4 * tid);

            const int x_ib = ib << 5;
            #pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                const int lt_b = tn * 8 + group;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[lt_b][x_ib + 4 * tid]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[lt_b][x_ib + 16 + 4 * tid]);
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

                const float dx_c0 = s_dx[tn * 8 + 2 * tid][ib];
                const float dx_c1 = s_dx[tn * 8 + 2 * tid + 1][ib];
                acc[tn][0] = fmaf(dw0 * dx_c0, static_cast<float>(d0), acc[tn][0]);
                acc[tn][1] = fmaf(dw0 * dx_c1, static_cast<float>(d1), acc[tn][1]);
                acc[tn][2] = fmaf(dw1 * dx_c0, static_cast<float>(d2), acc[tn][2]);
                acc[tn][3] = fmaf(dw1 * dx_c1, static_cast<float>(d3), acc[tn][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = row_w + group;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
        const int gt0 = tok_cta + tn * 8 + 2 * tid;
        const int gt1 = gt0 + 1;
        if (r0 < N) {
            if (gt0 < M) y[size_t(gt0) * N + r0] = acc[tn][0];
            if (gt1 < M) y[size_t(gt1) * N + r0] = acc[tn][1];
        }
        if (r1 < N) {
            if (gt0 < M) y[size_t(gt0) * N + r1] = acc[tn][2];
            if (gt1 < M) y[size_t(gt1) * N + r1] = acc[tn][3];
        }
    }
#else
    (void)w; (void)row_bytes; (void)xq; (void)xds; (void)y; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// 3. Fused Hyper-Connection Up + Reduce + Hidden Q8_1 Quant INT8 MMA (M = 2..8)
// Specialized for width == 2048, streams == 4, rank == 256, 16B aligned w.
// Grid: (width / 32) = 64 CTAs, Block: (32, 8) = 4 streams x 2 halves of 16 rows.
// ============================================================================
template <int NT>
__global__ void hc_up_reduce_q8_mma_fused_hidden_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                        const float* __restrict__ d_low,
                                                        const float* __restrict__ normalized,
                                                        float* __restrict__ hidden,
                                                        int8_t* __restrict__ h_q8, __half2* __restrict__ h_ds,
                                                        int width) {
#ifdef QWEN4_HAS_SM80_Q8_MMA
    static_assert(NT >= 2 && NT <= 8);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7 -> st = warp >> 1 (0..3), half = warp & 1 (0..1)
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int blk_base = blockIdx.x * 32;

    // 34.8 KiB + 2 KiB + 0.25 KiB + 4 KiB = 41.1 KiB SMEM (< 48 KiB static limit).
    __shared__ uint4 s_w[8][16][17];
    __shared__ int8_t s_low_q[NT][256];
    __shared__ float s_low_d[NT][8];
    __shared__ float s_h[4][NT][32];

    for (int b = warp; b < NT * 8; b += 8) {
        const float v = d_low[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_low_q[b >> 3][(b & 7) * 32 + lane] = static_cast<int8_t>(__float2int_rn(v * id));
        if (lane == 0) s_low_d[b >> 3][b & 7] = d;
    }
    __syncthreads();

    const int st = warp >> 1;
    const int half = warp & 1;
    const int row_base = st * width + blk_base + half * 16;
    load_sw_16x17(s_w[warp], w, row_bytes, row_base, 4 * width, 0, lane);
    __syncwarp();

    const int tok_self = (group < NT) ? group : 0;
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* blk0 = sw_r0 + ib * 34;
        const uint8_t* blk1 = sw_r1 + ib * 34;
        const float dw0 = load_fp16_align2(blk0);
        const float dw1 = load_fp16_align2(blk1);
        const uint32_t a0 = load_u32_q8_block(blk0 + 2 + 4 * tid, ib);
        const uint32_t a1 = load_u32_q8_block(blk1 + 2 + 4 * tid, ib);
        const uint32_t a2 = load_u32_q8_block(blk0 + 18 + 4 * tid, ib);
        const uint32_t a3 = load_u32_q8_block(blk1 + 18 + 4 * tid, ib);

        const int x_off = (ib << 5) + 4 * tid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_low_q[tok_self][x_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_low_q[tok_self][x_off + 16]);

        int32_t d0, d1, d2, d3;
        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        const int col0 = 2 * tid;
        const int col1 = col0 + 1;
        const float dx_c0 = (col0 < NT) ? s_low_d[col0][ib] : 0.0f;
        const float dx_c1 = (col1 < NT) ? s_low_d[col1][ib] : 0.0f;
        acc0 = fmaf(dw0 * dx_c0, static_cast<float>(d0), acc0);
        acc1 = fmaf(dw0 * dx_c1, static_cast<float>(d1), acc1);
        acc2 = fmaf(dw1 * dx_c0, static_cast<float>(d2), acc2);
        acc3 = fmaf(dw1 * dx_c1, static_cast<float>(d3), acc3);
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const int loc0 = half * 16 + group;
    const int loc1 = loc0 + 8;
    if (col0 < NT) {
        s_h[st][col0][loc0] = acc0;
        s_h[st][col0][loc1] = acc2;
    }
    if (col1 < NT) {
        s_h[st][col1][loc0] = acc1;
        s_h[st][col1][loc1] = acc3;
    }
    __syncthreads();

    if (warp < NT) {
        const int t = warp;
        float h = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float x = normalized[(size_t(t) * 4 + s) * width + blk_base + lane];
            h = fmaf(x, q8_sigmoid(s_h[s][t][lane]), h);
        }
        const float v = h * 0.25f;
        hidden[size_t(t) * width + blk_base + lane] = v;

        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        h_q8[size_t(t) * width + blk_base + lane] = static_cast<int8_t>(q);
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) h_ds[size_t(t) * (width >> 5) + blockIdx.x] = __floats2half2_rn(d, d * float(qsum));
    }
#else
    (void)w; (void)row_bytes; (void)d_low; (void)normalized; (void)hidden; (void)h_q8; (void)h_ds; (void)width;
#endif
}

// ============================================================================
// Launchers
// ============================================================================
template <int NT>
inline void launch_small_nt(const uint8_t* w, size_t row_bytes,
                            const int8_t* xq, const __half2* xds,
                            float* y, int K, int N, cudaStream_t s) {
    const int row_tiles = (N + 15) / 16;
    const int n8 = K >> 8;
    // Target >= 512 CTAs across the grid to saturate high-SM GPUs (e.g., 170 SMs on RTX 5090).
    int split_k = 1;
    if (row_tiles < 512 && n8 >= 2) {
        const int want = (512 + row_tiles - 1) / row_tiles;
        if (want >= 16 && n8 >= 16) split_k = 16;
        else if (want >= 8 && n8 >= 8) split_k = 8;
        else if (want >= 4 && n8 >= 4) split_k = 4;
        else if (want >= 2 && n8 >= 2) split_k = 2;
    }
    const int n8_per_split = n8 / split_k;
    int kwarps = 1;
    if (N >= 65536) {
        kwarps = (n8_per_split >= 2) ? 2 : 1;
    } else if (n8_per_split >= 4) {
        kwarps = 4;
    } else if (n8_per_split >= 2) {
        kwarps = 2;
    }

    if (split_k > 1) {
        cudaMemsetAsync(y, 0, size_t(NT) * N * sizeof(float), s);
        const dim3 grid(row_tiles, split_k);
        if (kwarps == 4) {
            gemm_q8_0_q8_1_mma_small_kernel<NT, 4, true><<<grid, dim3(32, 4), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
        } else if (kwarps == 2) {
            gemm_q8_0_q8_1_mma_small_kernel<NT, 2, true><<<grid, dim3(32, 2), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
        } else {
            gemm_q8_0_q8_1_mma_small_kernel<NT, 1, true><<<grid, dim3(32, 1), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
        }
    } else {
        if (kwarps == 4) {
            gemm_q8_0_q8_1_mma_small_kernel<NT, 4, false><<<row_tiles, dim3(32, 4), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
        } else if (kwarps == 2) {
            gemm_q8_0_q8_1_mma_small_kernel<NT, 2, false><<<row_tiles, dim3(32, 2), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
        } else {
            gemm_q8_0_q8_1_mma_small_kernel<NT, 1, false><<<row_tiles, dim3(32, 1), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
        }
    }
}

inline void launch_small(const uint8_t* w, size_t row_bytes,
                         const int8_t* xq, const __half2* xds,
                         float* y, int M, int K, int N, cudaStream_t s) {
    switch (M) {
        case 2: launch_small_nt<2>(w, row_bytes, xq, xds, y, K, N, s); break;
        case 3: launch_small_nt<3>(w, row_bytes, xq, xds, y, K, N, s); break;
        case 4: launch_small_nt<4>(w, row_bytes, xq, xds, y, K, N, s); break;
        case 5: launch_small_nt<5>(w, row_bytes, xq, xds, y, K, N, s); break;
        case 6: launch_small_nt<6>(w, row_bytes, xq, xds, y, K, N, s); break;
        case 7: launch_small_nt<7>(w, row_bytes, xq, xds, y, K, N, s); break;
        default: launch_small_nt<8>(w, row_bytes, xq, xds, y, K, N, s); break;
    }
}

inline void launch_prefill(const uint8_t* w, size_t row_bytes,
                           const int8_t* xq, const __half2* xds,
                           float* y, int M, int N, int K, cudaStream_t s) {
    gemm_q8_0_q8_1_mma_prefill_kernel<<<dim3((N + 63) / 64, (M + 31) / 32), dim3(32, 4), 0, s>>>(
        w, row_bytes, xq, xds, y, M, N, K);
}

inline void launch_hc_up_reduce_fused_small(const uint8_t* w, size_t row_bytes,
                                            const float* d_low, const float* normalized,
                                            float* hidden, int8_t* h_q8, __half2* h_ds,
                                            int M, int width, cudaStream_t s) {
    const int blocks = width / 32;
    switch (M) {
        case 2: hc_up_reduce_q8_mma_fused_hidden_kernel<2><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
        case 3: hc_up_reduce_q8_mma_fused_hidden_kernel<3><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
        case 4: hc_up_reduce_q8_mma_fused_hidden_kernel<4><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
        case 5: hc_up_reduce_q8_mma_fused_hidden_kernel<5><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
        case 6: hc_up_reduce_q8_mma_fused_hidden_kernel<6><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
        case 7: hc_up_reduce_q8_mma_fused_hidden_kernel<7><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
        default: hc_up_reduce_q8_mma_fused_hidden_kernel<8><<<blocks, dim3(32, 8), 0, s>>>(w, row_bytes, d_low, normalized, hidden, h_q8, h_ds, width); break;
    }
}

// ============================================================================
// 4. Dual-output Small-M Q8_0 x Q8_1 MMA (e.g., fused attn_k + attn_v)
// Zero cudaMemsetAsync, zero atomicAdd, reads xq/xds once, PDL-enabled.
// ============================================================================
template <int NT, int KWARPS>
__global__ void gemm_q8_0_q8_1_mma_small_dual_kernel(const uint8_t* __restrict__ w_a, size_t rb_a, int Na,
                                                     const uint8_t* __restrict__ w_b, size_t rb_b, int Nb,
                                                     const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                     float* __restrict__ y_a, float* __restrict__ y_b, int K) {
#ifdef QWEN4_HAS_SM80_Q8_MMA
    static_assert(NT >= 2 && NT <= 8);
    static_assert(KWARPS == 1 || KWARPS == 2 || KWARPS == 4);
    const int a_tiles = (Na + 15) >> 4;
    const bool is_b = static_cast<int>(blockIdx.x) >= a_tiles;
    const uint8_t* w = is_b ? w_b : w_a;
    const size_t row_bytes = is_b ? rb_b : rb_a;
    float* y = is_b ? y_b : y_a;
    const int N = is_b ? Nb : Na;
    const int row0 = (is_b ? (static_cast<int>(blockIdx.x) - a_tiles) : static_cast<int>(blockIdx.x)) * 16;
    if (row0 >= N) return;

    pdl_wait();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int nb = K >> 5;
    const int n8 = nb >> 3;

    __shared__ uint4 s_w[KWARPS][16][17];
    __shared__ float s_red[KWARPS > 1 ? KWARPS : 1][16][8];

    const int tok_self = (group < NT) ? group : 0;
    const int8_t* xq_self = xq + size_t(tok_self) * K + 4 * tid;
    const __half2* xds_self = xds + size_t(tok_self) * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);

    for (int g8 = warp; g8 < n8; g8 += KWARPS) {
        load_sw_16x17(s_w[warp], w, row_bytes, row0, N, size_t(g8) * 272, lane);
        __syncwarp();

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = (g8 << 3) + ib;
            const uint8_t* blk0 = sw_r0 + ib * 34;
            const uint8_t* blk1 = sw_r1 + ib * 34;
            const float dw0 = load_fp16_align2(blk0);
            const float dw1 = load_fp16_align2(blk1);
            const uint32_t a0 = load_u32_q8_block(blk0 + 2 + 4 * tid, ib);
            const uint32_t a1 = load_u32_q8_block(blk1 + 2 + 4 * tid, ib);
            const uint32_t a2 = load_u32_q8_block(blk0 + 18 + 4 * tid, ib);
            const uint32_t a3 = load_u32_q8_block(blk1 + 18 + 4 * tid, ib);

            const int x_off = b << 5;
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off + 16));
            const float dx_self = __low2float(xds_self[b]);

            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const float dx_c0 = __shfl_sync(0xffffffffu, dx_self, (2 * tid) * 4);
            const float dx_c1 = __shfl_sync(0xffffffffu, dx_self, (2 * tid + 1) * 4);
            acc0 = fmaf(dw0 * dx_c0, static_cast<float>(d0), acc0);
            acc1 = fmaf(dw0 * dx_c1, static_cast<float>(d1), acc1);
            acc2 = fmaf(dw1 * dx_c0, static_cast<float>(d2), acc2);
            acc3 = fmaf(dw1 * dx_c1, static_cast<float>(d3), acc3);
        }
        __syncwarp();
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const int r0 = row0 + group;
    const int r1 = r0 + 8;

    if constexpr (KWARPS == 1) {
        emit_small_quad<NT, false>(y, N, r0, r1, col0, col1, acc0, acc1, acc2, acc3);
    } else {
        s_red[warp][group][col0] = acc0;
        s_red[warp][group][col1] = acc1;
        s_red[warp][group + 8][col0] = acc2;
        s_red[warp][group + 8][col1] = acc3;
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
            emit_small_quad<NT, false>(y, N, r0, r1, col0, col1, v0, v1, v2, v3);
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w_a; (void)rb_a; (void)Na; (void)w_b; (void)rb_b; (void)Nb;
    (void)xq; (void)xds; (void)y_a; (void)y_b; (void)K;
#endif
}

template <int NT>
inline void launch_small_dual_nt(const uint8_t* w_a, size_t rb_a, int Na,
                                 const uint8_t* w_b, size_t rb_b, int Nb,
                                 const int8_t* xq, const __half2* xds,
                                 float* y_a, float* y_b, int K, cudaStream_t s, bool use_pdl) {
    const int blocks = ((Na + 15) >> 4) + ((Nb + 15) >> 4);
    const int n8 = K >> 8;
    if (n8 >= 4) {
        launch_pdl(use_pdl, dim3(blocks), dim3(32, 4), 0, s,
                   gemm_q8_0_q8_1_mma_small_dual_kernel<NT, 4>,
                   w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K);
    } else if (n8 >= 2) {
        launch_pdl(use_pdl, dim3(blocks), dim3(32, 2), 0, s,
                   gemm_q8_0_q8_1_mma_small_dual_kernel<NT, 2>,
                   w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K);
    } else {
        launch_pdl(use_pdl, dim3(blocks), dim3(32, 1), 0, s,
                   gemm_q8_0_q8_1_mma_small_dual_kernel<NT, 1>,
                   w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K);
    }
}

inline void launch_small_dual(const uint8_t* w_a, size_t rb_a, int Na,
                              const uint8_t* w_b, size_t rb_b, int Nb,
                              const int8_t* xq, const __half2* xds,
                              float* y_a, float* y_b, int M, int K, cudaStream_t s, bool use_pdl = false) {
    switch (M) {
        case 2: launch_small_dual_nt<2>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
        case 3: launch_small_dual_nt<3>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
        case 4: launch_small_dual_nt<4>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
        case 5: launch_small_dual_nt<5>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
        case 6: launch_small_dual_nt<6>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
        case 7: launch_small_dual_nt<7>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
        default: launch_small_dual_nt<8>(w_a, rb_a, Na, w_b, rb_b, Nb, xq, xds, y_a, y_b, K, s, use_pdl); break;
    }
}

// ============================================================================
// 5. Fused Q8_0 x Q8_1 MMA LM Head (Inline Greedy Argmax & Inline Top-20)
// Eliminates d_logits GMEM writes (~8 MB) and select_top20 pass; 100% CUDA Graph safe.
// ============================================================================
inline constexpr int kHeadTopKBlocks = 340;
inline constexpr int kHeadMaxTopK = 20;

__device__ __forceinline__ uint32_t head_f32_to_u32_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float head_u32_ord_to_f32(uint32_t u) {
    const uint32_t f = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(f);
}

__device__ __forceinline__ unsigned long long head_pack_score_row(float v, int row) {
    return (static_cast<unsigned long long>(head_f32_to_u32_ord(v)) << 32) |
           static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<uint32_t>(row));
}

template <int NT, int KWARPS>
__global__ void __launch_bounds__(KWARPS * 32) gemm_q8_0_q8_1_mma_head_greedy_kernel(
    const uint8_t* __restrict__ w, size_t row_bytes,
    const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
    unsigned long long* __restrict__ d_best, int K, int N) {
#ifdef QWEN4_HAS_SM80_Q8_MMA
    static_assert(NT >= 2 && NT <= 8);
    static_assert(KWARPS == 2 || KWARPS == 4);
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    if (row0 >= N) return;

    pdl_wait();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int nb = K >> 5;
    const int n8 = nb >> 3;

    __shared__ uint4 s_w[KWARPS][16][17];
    __shared__ float s_red[KWARPS][16][8];

    const int tok_self = (group < NT) ? group : 0;
    const int8_t* xq_self = xq + size_t(tok_self) * K + 4 * tid;
    const __half2* xds_self = xds + size_t(tok_self) * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);

    for (int g8 = warp; g8 < n8; g8 += KWARPS) {
        load_sw_16x17(s_w[warp], w, row_bytes, row0, N, size_t(g8) * 272, lane);
        __syncwarp();

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = (g8 << 3) + ib;
            const uint8_t* blk0 = sw_r0 + ib * 34;
            const uint8_t* blk1 = sw_r1 + ib * 34;
            const float dw0 = load_fp16_align2(blk0);
            const float dw1 = load_fp16_align2(blk1);
            const uint32_t a0 = load_u32_q8_block(blk0 + 2 + 4 * tid, ib);
            const uint32_t a1 = load_u32_q8_block(blk1 + 2 + 4 * tid, ib);
            const uint32_t a2 = load_u32_q8_block(blk0 + 18 + 4 * tid, ib);
            const uint32_t a3 = load_u32_q8_block(blk1 + 18 + 4 * tid, ib);

            const int x_off = b << 5;
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off + 16));
            const float dx_self = __low2float(xds_self[b]);

            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const float dx_c0 = __shfl_sync(0xffffffffu, dx_self, (2 * tid) * 4);
            const float dx_c1 = __shfl_sync(0xffffffffu, dx_self, (2 * tid + 1) * 4);
            acc0 = fmaf(dw0 * dx_c0, static_cast<float>(d0), acc0);
            acc1 = fmaf(dw0 * dx_c1, static_cast<float>(d1), acc1);
            acc2 = fmaf(dw1 * dx_c0, static_cast<float>(d2), acc2);
            acc3 = fmaf(dw1 * dx_c1, static_cast<float>(d3), acc3);
        }
        __syncwarp();
    }

    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    s_red[warp][group][col0] = acc0;
    s_red[warp][group][col1] = acc1;
    s_red[warp][group + 8][col0] = acc2;
    s_red[warp][group + 8][col1] = acc3;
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
        const int r0 = row0 + group;
        const int r1 = r0 + 8;
        unsigned long long best0 = 0ull, best1 = 0ull;
        if (col0 < NT) {
            if (r0 < N && isfinite(v0)) best0 = head_pack_score_row(v0, r0);
            if (r1 < N && isfinite(v2)) {
                const unsigned long long c = head_pack_score_row(v2, r1);
                if (c > best0) best0 = c;
            }
        }
        if (col1 < NT) {
            if (r0 < N && isfinite(v1)) best1 = head_pack_score_row(v1, r0);
            if (r1 < N && isfinite(v3)) {
                const unsigned long long c = head_pack_score_row(v3, r1);
                if (c > best1) best1 = c;
            }
        }
        // Butterfly reduce across group (bits 4,3,2) while preserving tid (bits 1,0).
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const unsigned long long o0 = __shfl_xor_sync(0xffffffffu, best0, off);
            const unsigned long long o1 = __shfl_xor_sync(0xffffffffu, best1, off);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (group == 0) {
            if (col0 < NT && best0 > *reinterpret_cast<const volatile unsigned long long*>(d_best + col0)) {
                atomicMax(d_best + col0, best0);
            }
            if (col1 < NT && best1 > *reinterpret_cast<const volatile unsigned long long*>(d_best + col1)) {
                atomicMax(d_best + col1, best1);
            }
        }
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w; (void)row_bytes; (void)xq; (void)xds; (void)d_best; (void)K; (void)N;
#endif
}

__global__ void __launch_bounds__(32) q8_head_extract_greedy_kernel(
    unsigned long long* __restrict__ d_best, int M,
    int* __restrict__ out_tokens, float* __restrict__ out_scores) {
    const int t = static_cast<int>(threadIdx.x);
    if (t < M) {
        const unsigned long long packed = d_best[t];
        const bool ok = (packed != 0ull);
        if (out_tokens) out_tokens[t] = ok ? static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull)) : 0;
        if (out_scores) out_scores[t] = ok ? head_u32_ord_to_f32(static_cast<uint32_t>(packed >> 32)) : __int_as_float(0x7FC00000);
    }
    if (t < 8) d_best[t] = 0ull;
}

template <int NT>
inline void launch_small_head_greedy_nt(const uint8_t* w, size_t row_bytes,
                                        const int8_t* xq, const __half2* xds,
                                        unsigned long long* d_best, int* out_tokens, float* out_scores,
                                        int K, int N, cudaStream_t s, bool use_pdl) {
    const int row_tiles = (N + 15) >> 4;
    const int n8 = K >> 8;
    if (n8 >= 4) {
        launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 4), 0, s,
                   gemm_q8_0_q8_1_mma_head_greedy_kernel<NT, 4>,
                   w, row_bytes, xq, xds, d_best, K, N);
    } else {
        launch_pdl(use_pdl, dim3(row_tiles), dim3(32, 2), 0, s,
                   gemm_q8_0_q8_1_mma_head_greedy_kernel<NT, 2>,
                   w, row_bytes, xq, xds, d_best, K, N);
    }
    q8_head_extract_greedy_kernel<<<1, 32, 0, s>>>(d_best, NT, out_tokens, out_scores);
}

inline void launch_small_head_greedy(const uint8_t* w, size_t row_bytes,
                                     const int8_t* xq, const __half2* xds,
                                     unsigned long long* d_best, int* out_tokens, float* out_scores,
                                     int M, int K, int N, cudaStream_t s, bool use_pdl = false) {
    switch (M) {
        case 2: launch_small_head_greedy_nt<2>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
        case 3: launch_small_head_greedy_nt<3>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
        case 4: launch_small_head_greedy_nt<4>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
        case 5: launch_small_head_greedy_nt<5>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
        case 6: launch_small_head_greedy_nt<6>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
        case 7: launch_small_head_greedy_nt<7>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
        default: launch_small_head_greedy_nt<8>(w, row_bytes, xq, xds, d_best, out_tokens, out_scores, K, N, s, use_pdl); break;
    }
}

template <int NT, int KWARPS>
__global__ void __launch_bounds__(KWARPS * 32) gemm_q8_0_q8_1_mma_head_topk_kernel(
    const uint8_t* __restrict__ w, size_t row_bytes,
    const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
    int* __restrict__ d_tile_ctr,
    unsigned long long* __restrict__ d_parts,
    int K, int N, int top_k) {
#ifdef QWEN4_HAS_SM80_Q8_MMA
    static_assert(NT >= 2 && NT <= 8);
    static_assert(KWARPS == 2 || KWARPS == 4);
    pdl_wait();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid_flat = warp * 32 + lane;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int nb = K >> 5;
    const int n8 = nb >> 3;
    const int row_tiles = (N + 15) >> 4;
    const int col0 = 2 * tid;
    const int col1 = col0 + 1;

    __shared__ uint4 s_w[KWARPS][16][17];
    __shared__ float s_red[KWARPS][16][8];
    __shared__ unsigned long long s_top[NT][kHeadMaxTopK];
    __shared__ unsigned long long s_tile_pk[NT][16];
    __shared__ int s_tile_base;

    for (int i = tid_flat; i < NT * kHeadMaxTopK; i += KWARPS * 32) {
        s_top[i / kHeadMaxTopK][i % kHeadMaxTopK] = 0ull;
    }
    __syncthreads();

    const int tok_self = (group < NT) ? group : 0;
    const int8_t* xq_self = xq + size_t(tok_self) * K + 4 * tid;
    const __half2* xds_self = xds + size_t(tok_self) * nb;
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);

    while (true) {
        if (tid_flat == 0) s_tile_base = atomicAdd(d_tile_ctr, 4);
        __syncthreads();
        const int tile0 = s_tile_base;
        if (tile0 >= row_tiles) break;
        const int tile_end = min(tile0 + 4, row_tiles);

        for (int tile = tile0; tile < tile_end; ++tile) {
            const int row0 = tile * 16;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (int g8 = warp; g8 < n8; g8 += KWARPS) {
                load_sw_16x17(s_w[warp], w, row_bytes, row0, N, size_t(g8) * 272, lane);
                __syncwarp();

                #pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = (g8 << 3) + ib;
                    const uint8_t* blk0 = sw_r0 + ib * 34;
                    const uint8_t* blk1 = sw_r1 + ib * 34;
                    const float dw0 = load_fp16_align2(blk0);
                    const float dw1 = load_fp16_align2(blk1);
                    const uint32_t a0 = load_u32_q8_block(blk0 + 2 + 4 * tid, ib);
                    const uint32_t a1 = load_u32_q8_block(blk1 + 2 + 4 * tid, ib);
                    const uint32_t a2 = load_u32_q8_block(blk0 + 18 + 4 * tid, ib);
                    const uint32_t a3 = load_u32_q8_block(blk1 + 18 + 4 * tid, ib);

                    const int x_off = b << 5;
                    const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off));
                    const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xq_self + x_off + 16));
                    const float dx_self = __low2float(xds_self[b]);

                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

                    const float dx_c0 = __shfl_sync(0xffffffffu, dx_self, (2 * tid) * 4);
                    const float dx_c1 = __shfl_sync(0xffffffffu, dx_self, (2 * tid + 1) * 4);
                    acc0 = fmaf(dw0 * dx_c0, static_cast<float>(d0), acc0);
                    acc1 = fmaf(dw0 * dx_c1, static_cast<float>(d1), acc1);
                    acc2 = fmaf(dw1 * dx_c0, static_cast<float>(d2), acc2);
                    acc3 = fmaf(dw1 * dx_c1, static_cast<float>(d3), acc3);
                }
                __syncwarp();
            }

            s_red[warp][group][col0] = acc0;
            s_red[warp][group][col1] = acc1;
            s_red[warp][group + 8][col0] = acc2;
            s_red[warp][group + 8][col1] = acc3;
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
                const int r0 = row0 + group;
                const int r1 = r0 + 8;
                if (col0 < NT) {
                    s_tile_pk[col0][group]     = (r0 < N && isfinite(v0)) ? head_pack_score_row(v0, r0) : 0ull;
                    s_tile_pk[col0][group + 8] = (r1 < N && isfinite(v2)) ? head_pack_score_row(v2, r1) : 0ull;
                }
                if (col1 < NT) {
                    s_tile_pk[col1][group]     = (r0 < N && isfinite(v1)) ? head_pack_score_row(v1, r0) : 0ull;
                    s_tile_pk[col1][group + 8] = (r1 < N && isfinite(v3)) ? head_pack_score_row(v3, r1) : 0ull;
                }
            }
            __syncthreads();

            if (tid_flat < NT) {
                unsigned long long* top = s_top[tid_flat];
                const int last = top_k - 1;
                unsigned long long min_v = top[last];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const unsigned long long c = s_tile_pk[tid_flat][i];
                    if (c > min_v) {
                        int p = last;
                        while (p > 0 && c > top[p - 1]) {
                            top[p] = top[p - 1];
                            --p;
                        }
                        top[p] = c;
                        min_v = top[last];
                    }
                }
            }
            __syncthreads();
        }
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid_flat; i < NT * top_k; i += KWARPS * 32) {
        const int t = i / top_k;
        const int j = i - t * top_k;
        d_parts[(size_t(t) * n_blocks + blk) * top_k + j] = s_top[t][j];
    }
    __syncthreads();
    pdl_trigger();
#else
    (void)w; (void)row_bytes; (void)xq; (void)xds; (void)d_tile_ctr; (void)d_parts; (void)K; (void)N; (void)top_k;
#endif
}

template <typename OutEntry>
__global__ void __launch_bounds__(256) q8_head_merge_topk_kernel(
    unsigned long long* __restrict__ d_parts,
    int* __restrict__ d_tile_ctr,
    int n_blocks, int top_k, int out_stride,
    OutEntry* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n_cand = n_blocks * top_k;
    unsigned long long* base = d_parts + size_t(t) * n_cand;
    OutEntry* dst = out + size_t(t) * out_stride;

    __shared__ unsigned long long s_red_v[256];
    __shared__ int s_red_i[256];

    for (int k = 0; k < top_k; ++k) {
        unsigned long long bv = 0ull;
        int bi = -1;
        for (int i = tid; i < n_cand; i += 256) {
            const unsigned long long v = base[i];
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
                base[s_red_i[0]] = 0ull;
                const int id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(win & 0xFFFFFFFFull));
                const float sc = head_u32_ord_to_f32(static_cast<uint32_t>(win >> 32));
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
    if (t == 0 && tid == 0) *d_tile_ctr = 0;
}

template <int NT, typename OutEntry>
inline void launch_small_head_topk_nt(const uint8_t* w, size_t row_bytes,
                                      const int8_t* xq, const __half2* xds,
                                      int* d_tile_ctr, unsigned long long* d_parts,
                                      int K, int N, int top_k, int out_stride,
                                      OutEntry* out, cudaStream_t s, bool use_pdl) {
    const int n8 = K >> 8;
    const int eff_k = (top_k > kHeadMaxTopK) ? kHeadMaxTopK : (top_k < 1 ? 1 : top_k);
    if (n8 >= 4) {
        launch_pdl(use_pdl, dim3(kHeadTopKBlocks), dim3(32, 4), 0, s,
                   gemm_q8_0_q8_1_mma_head_topk_kernel<NT, 4>,
                   w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, eff_k);
    } else {
        launch_pdl(use_pdl, dim3(kHeadTopKBlocks), dim3(32, 2), 0, s,
                   gemm_q8_0_q8_1_mma_head_topk_kernel<NT, 2>,
                   w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, eff_k);
    }
    q8_head_merge_topk_kernel<OutEntry><<<NT, 256, 0, s>>>(d_parts, d_tile_ctr, kHeadTopKBlocks, eff_k, out_stride, out);
}

template <typename OutEntry>
inline void launch_small_head_topk(const uint8_t* w, size_t row_bytes,
                                   const int8_t* xq, const __half2* xds,
                                   int* d_tile_ctr, unsigned long long* d_parts,
                                   int M, int K, int N, int top_k, int out_stride,
                                   OutEntry* out, cudaStream_t s, bool use_pdl = false) {
    switch (M) {
        case 2: launch_small_head_topk_nt<2>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
        case 3: launch_small_head_topk_nt<3>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
        case 4: launch_small_head_topk_nt<4>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
        case 5: launch_small_head_topk_nt<5>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
        case 6: launch_small_head_topk_nt<6>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
        case 7: launch_small_head_topk_nt<7>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
        default: launch_small_head_topk_nt<8>(w, row_bytes, xq, xds, d_tile_ctr, d_parts, K, N, top_k, out_stride, out, s, use_pdl); break;
    }
}

} // namespace qwen4::q8_mma
