#pragma once

// Host-callable launchers for native Blackwell sm_120a NVFP4 dense, Hyper-Connection,
// shared-expert, and double-buffered 128x64 prefill kernels (compiled in nvfp4_dense_kernels.cu).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4::nvfp4_dense {

// M=1 SMEM-cached __half2 NVFP4 dense GEMV (K % 256 == 0).
void launch_gemv_nvfp4_m1(const uint8_t* w_slab, const float* x, float* y,
                          int K, int N, cudaStream_t s);

// M=1 fused NVFP4 Hyper-Connections & Shared-Expert Gate+Up+SwiGLU.
// If x_h2 != nullptr, reads pre-converted FP16x2 normalized residual directly (zero f32->f16).
void launch_hc_down_nvfp4_m1(const uint8_t* w_slab, const float* x, const __half2* x_h2,
                             float* low, float* scatter,
                             int K, int rank, int streams, int down_rows, cudaStream_t s);

void launch_hc_up_reduce_nvfp4_m1(const uint8_t* w_slab, const float* d_low,
                                  const float* normalized, float* hidden,
                                  int width, cudaStream_t s);

void launch_shexp_gate_up_nvfp4_m1(const uint8_t* g_slab, const uint8_t* u_slab,
                                   const float* hidden, float* out,
                                   int K, int ff_dim, cudaStream_t s);

// M=2..8 direct-register Blackwell m16n8k64 NVFP4 dense GEMM (zero weight SMEM, zero memset for N>=2048).
void launch_nvfp4_mma_small(const uint8_t* w_slab,
                            const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                            float* y, int M, int K, int N, cudaStream_t s);

// M=2..8 non-atomic split-K=8 NVFP4 HC down + fused reduction & activation.
// tmp_part must hold at least 8 * M * down_rows floats.
void launch_hc_down_nvfp4_mma(const uint8_t* w_slab,
                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                              float* tmp_part, float* low, float* scatter,
                              int M, int K, int rank, int streams, int down_rows, cudaStream_t s);

// M=2..8 fused NVFP4 HC up + stream reduction (128 CTAs x 4 warps, 3.3 KiB SMEM).
void launch_hc_up_reduce_nvfp4_mma_small(const uint8_t* w_slab, const float* d_low,
                                         const float* normalized, float* hidden,
                                         int M, int width, cudaStream_t s);

// M=2..8 fused NVFP4 Shared-Expert Gate+Up+SwiGLU (8 gate + 8 up in one m16n8k64).
void launch_shexp_gate_up_nvfp4_mma_small(const uint8_t* g_slab, const uint8_t* u_slab,
                                          const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                          float* out, int M, int K, int ff_dim, cudaStream_t s);

// M=2..8 fused NVFP4 Shared-Expert Down (quantizes d_shexp_g[M, 512] in SMEM + m16n8k64 -> zero quant launch!).
void launch_shexp_down_nvfp4_mma_small(const uint8_t* w_slab, const float* x_f32, float* y,
                                       int M, int width, cudaStream_t s);

// Prefill (M > 8) fused NVFP4 HC Up + Stream Reduction (eliminates d_gate 64 MiB DRAM roundtrip!).
void launch_hc_up_reduce_nvfp4_mma_prefill(const uint8_t* w_slab,
                                           const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                           const float* normalized, float* hidden,
                                           int M, int width, cudaStream_t s);

// Prefill (M > 8) double-buffered 128x64 (K_TILE=128) & 64x32 NVFP4 Tensor Core GEMM.
void launch_nvfp4_mma_prefill(const uint8_t* w_slab,
                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                              float* y, int M, int N, int K, cudaStream_t s);

} // namespace qwen4::nvfp4_dense
