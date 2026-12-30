#pragma once

// Native INT8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) GEMM kernels
// directly multiplying Q8_0 weights [N, K] x Q8_1 activations [M, K] -> FP32 [M, N] on sm_80+.
//
// Why this is fast on Ampere/Ada/Blackwell:
//   - Q8_0 and Q8_1 both use 32-element quantization blocks, matching m16n8k32's K=32 exactly.
//   - Every mma.sync computes the exact integer dot product of one Q8_0 block x one Q8_1 block
//     with zero FP16 dequantization and zero Q8_1 offset terms (Q8_0 is symmetric).
//   - For M=2..8 (DFlash2 / MTP verify): replaces compute-bound __dp4a ALU loops (52 TOPS on 5090)
//     with INT8 Tensor Cores (838 TOPS on 5090, 16x higher compute throughput).
//   - For M>8 (prefill): eliminates dequant_to_f16 global write/read + uses 64x32 tiled INT8 MMA
//     with 4x weight reuse and 4x SMEM activation reuse.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define QWEN4_HAS_SM80_Q8_MMA 1
#endif

namespace qwen4::q8_mma {

__device__ __forceinline__ float load_fp16_u8(const uint8_t* p) {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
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
// Grid: ((N + 15) / 16), Block: (32, KWARPS) where KWARPS in {1, 2, 4}.
// Requires: K % 256 == 0, 16-byte aligned w & row_bytes.
// ============================================================================
template <int NT, int KWARPS>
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

    // 16 rows x 17 uint4s (272 bytes = 8 Q8_0 blocks) per K-warp.
    __shared__ uint4 s_w[KWARPS][16][17];
    __shared__ float s_red[KWARPS > 1 ? KWARPS : 1][16][8];

    const int tok_self = (group < NT) ? group : 0;
    const int8_t* xq_self = xq + size_t(tok_self) * K + 4 * tid;
    const __half2* xds_self = xds + size_t(tok_self) * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8_t* sw_r0 = reinterpret_cast<const uint8_t*>(&s_w[warp][group][0]);
    const uint8_t* sw_r1 = reinterpret_cast<const uint8_t*>(&s_w[warp][group + 8][0]);

    for (int g8 = warp; g8 < n8; g8 += KWARPS) {
        const size_t w_off = size_t(g8) * 272;
        if (lane < 17) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int gr = row0 + r;
                s_w[warp][r][lane] = (gr < N)
                    ? __ldg(reinterpret_cast<const uint4*>(w + size_t(gr) * row_bytes + w_off) + lane)
                    : make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = (g8 << 3) + ib;
            const uint8_t* blk0 = sw_r0 + ib * 34;
            const uint8_t* blk1 = sw_r1 + ib * 34;
            const float dw0 = load_fp16_u8(blk0);
            const float dw1 = load_fp16_u8(blk1);
            const uint32_t a0 = load_u32_align2(blk0 + 2 + 4 * tid);
            const uint32_t a1 = load_u32_align2(blk1 + 2 + 4 * tid);
            const uint32_t a2 = load_u32_align2(blk0 + 18 + 4 * tid);
            const uint32_t a3 = load_u32_align2(blk1 + 18 + 4 * tid);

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
        if (r0 < N) {
            if (col0 < NT) y[size_t(col0) * N + r0] = acc0;
            if (col1 < NT) y[size_t(col1) * N + r0] = acc1;
        }
        if (r1 < N) {
            if (col0 < NT) y[size_t(col0) * N + r1] = acc2;
            if (col1 < NT) y[size_t(col1) * N + r1] = acc3;
        }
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
#else
    (void)w; (void)row_bytes; (void)xq; (void)xds; (void)y; (void)K; (void)N;
#endif
}

// ============================================================================
// 2. Prefill (M > 8) Q8_0 x Q8_1 INT8 Tensor Core GEMM (64 rows x 32 tokens / CTA)
// Zero FP16 dequantization! 4x weight reuse per warp + 4x SMEM activation reuse across warps.
// Grid: ((N + 63) / 64, (M + 31) / 32), Block: (32, 4).
// Requires: K % 256 == 0, 16-byte aligned w & row_bytes.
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
    // 272-byte row stride (256 + 16) is 16B aligned for uint4 and gives 0 bank conflicts on m16n8k32 B-loads.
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
        // Cooperatively load 32 tokens x 256 int8 activations (512 uint4s across 128 threads = 4 uint4s/thread).
        const int x_col_base = g8 << 8;
        const int b_base = g8 << 3;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 128 + lid; // 0..511
            const int lt = idx >> 4;       // 0..31 token
            const int c16 = idx & 15;      // 0..15 uint4 col
            const int gt = tok_cta + lt;
            *reinterpret_cast<uint4*>(&s_x[lt][c16 * 16]) = (gt < M)
                ? __ldg(reinterpret_cast<const uint4*>(xq + size_t(gt) * K + x_col_base) + c16)
                : make_uint4(0, 0, 0, 0);
        }
        // Load 32 x 8 = 256 activation scales (2 per thread).
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 128 + lid; // 0..255
            const int lt = idx >> 3;       // 0..31
            const int ib = idx & 7;        // 0..7
            const int gt = tok_cta + lt;
            s_dx[lt][ib] = (gt < M) ? __low2float(xds[size_t(gt) * nb + b_base + ib]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blk0 = sw_r0 + ib * 34;
            const uint8_t* blk1 = sw_r1 + ib * 34;
            const float dw0 = load_fp16_u8(blk0);
            const float dw1 = load_fp16_u8(blk1);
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

template <int NT>
inline void launch_small_nt(const uint8_t* w, size_t row_bytes,
                            const int8_t* xq, const __half2* xds,
                            float* y, int K, int N, cudaStream_t s) {
    const int blocks = (N + 15) / 16;
    const int n8 = K >> 8;
    if (N >= 4096 || n8 < 2) {
        gemm_q8_0_q8_1_mma_small_kernel<NT, 1><<<blocks, dim3(32, 1), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
    } else if (N >= 1024 || n8 < 4) {
        gemm_q8_0_q8_1_mma_small_kernel<NT, 2><<<blocks, dim3(32, 2), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
    } else {
        gemm_q8_0_q8_1_mma_small_kernel<NT, 4><<<blocks, dim3(32, 4), 0, s>>>(w, row_bytes, xq, xds, y, K, N);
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

} // namespace qwen4::q8_mma
