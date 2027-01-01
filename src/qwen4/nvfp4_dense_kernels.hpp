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
                            float* y, int M, int K, int N, cudaStream_t s, bool use_pdl = false);

// M=2..8 NVFP4 dense GEMM with per-(token, k128-group) outer scale x_outer_k128[M, K/128] (for Mega-Fused GDN ssm_out).
void launch_nvfp4_mma_small_k128scale(const uint8_t* w_slab,
                                      const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer_k128,
                                      float* y, int M, int K, int N, cudaStream_t s, bool use_pdl = false);

// Blackwell sm_120a Hardware Cluster (1x4x1, 128 CTAs) Mega-Fused GDN Verify:
// Fuses conv4 + SiLU + Q/K L2 norm + rollback stashes + DeltaNet ping-pong + per-head RMSNorm + gate + per-head NVFP4 quant!
// Eliminates 60 launches/step and d_ssm_in global roundtrip. Requires conv_state_out != conv_state_in and state_out != state_in.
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
    cudaStream_t s, bool use_pdl = false);

// M=2..8 non-atomic split-K=8 NVFP4 HC down + fused reduction & activation.
// tmp_part must hold at least 8 * M * down_rows floats.
void launch_hc_down_nvfp4_mma(const uint8_t* w_slab,
                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                              float* tmp_part, float* low, float* scatter,
                              int M, int K, int rank, int streams, int down_rows, cudaStream_t s,
                              bool use_pdl = false);

// Fused HC residual add + per-stream RMSNorm + compact FP16 norm_h2 + NVFP4 quantization (streams=4, width=2048).
void launch_hc_rmsnorm_nvfp4(float* residual, const float* gamma,
                             const float* block_out, const float* scatter,
                             __half2* norm_h2, uint8_t* x_fp4, uint8_t* x_sf, float* x_outer,
                             int M, float eps, cudaStream_t s, bool fast_barriers = false,
                             bool use_pdl = false);

// Blackwell sm_120a Hardware Cluster (4 CTAs/token, DSMEM cross-stream max) HC RMSNorm + norm_h2 + NVFP4 quant.
// 4x SM occupancy vs single-CTA hc_rmsnorm_nvfp4 (32 CTAs for M=8), bit-exact outer scale.
cudaError_t launch_hc_rmsnorm_nvfp4_cluster(float* residual, const float* gamma,
                                            const float* block_out, const float* scatter,
                                            __half2* norm_h2, uint8_t* x_fp4, uint8_t* x_sf, float* x_outer,
                                            int M, float eps, cudaStream_t s, bool use_pdl = false);

// Blackwell sm_120a Hardware Cluster (8 K-split CTAs/cluster, DSMEM reduction) fused HC down + SiLU + scatter.
// Eliminates tmp_part global traffic, atomic counters, and hc_down_nvfp4_reduce_act_quant launch (81 launches/step!).
cudaError_t launch_hc_down_nvfp4_cluster(const uint8_t* w_slab,
                                         const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                         float* low, float* scatter,
                                         int M, int K, int rank, int streams, int down_rows,
                                         cudaStream_t s, bool use_pdl = false);

// M=2..8 non-atomic split-K=8 NVFP4 HC down + fused reduction, SiLU activation, and single-pass NVFP4 quant of low[M, 256].
// If done_cnt != nullptr (1 zero-initialized device int), fuses split-K reduction + SiLU + NVFP4 quant into ONE kernel!
void launch_hc_down_nvfp4_mma_quant(const uint8_t* w_slab,
                                    const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                    float* tmp_part, uint8_t* low_fp4, uint8_t* low_sf, float* low_outer,
                                    float* scatter, int M, int K, int rank, int streams, int down_rows, cudaStream_t s,
                                    int* done_cnt = nullptr, bool use_pdl = false);

// Prefill (M > 8) fused HC low activation + scatter + NVFP4 quantization (eliminates d_low FP32 & quant launch).
void launch_hc_low_act_quant_prefill(const float* down_out,
                                     uint8_t* low_fp4, uint8_t* low_sf, float* low_outer,
                                     float* scatter, int M, int rank, int streams, int down_rows,
                                     bool merged, cudaStream_t s);

// M=2..8 fused NVFP4 HC up + stream reduction (128 CTAs x 4 warps, 3.3 KiB SMEM).
void launch_hc_up_reduce_nvfp4_mma_small(const uint8_t* w_slab, const float* d_low,
                                         const float* normalized, float* hidden,
                                         int M, int width, cudaStream_t s, bool use_pdl = false);

// M=2..8 fused NVFP4 HC up + stream reduction reading FP32 d_low (from cluster HC down) & compact FP16 norm_h,
// preloading ALL 4 weight tiles before pdl_wait() to hide weight DRAM latency behind HC down!
void launch_hc_up_reduce_nvfp4_mma_small_h2(const uint8_t* w_slab, const float* d_low,
                                            const __half* normalized_h, float* hidden,
                                            int M, int width, cudaStream_t s, bool use_pdl = false);

// Blackwell sm_120a Hardware Cluster (4 K-split CTAs/cluster, 8 warps/CTA, DSMEM reduction) fused HC down +
// SiLU + scatter + inline fixed-outer NVFP4 quantization directly into low_fp4/low_sf/low_outer!
// Eliminates tmp_part global traffic AND hc_down_nvfp4_reduce_act_quant (81 launches/step) while feeding fast hc_up_fp4.
cudaError_t launch_hc_down_nvfp4_cluster4_fp4(const uint8_t* w_slab,
                                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                              uint8_t* low_fp4, uint8_t* low_sf, float* low_outer,
                                              float* scatter,
                                              int M, int K, int rank, int streams, int down_rows,
                                              cudaStream_t s, bool use_pdl = false,
                                              float fixed_outer = 0.125f);

// M=2..8 fused NVFP4 HC up + stream reduction reading pre-quantized low_fp4 & compact FP16 norm_h2 (zero redundant quant!).
// When hid_fp4 != nullptr, also emits inline fixed-outer NVFP4-quantized hidden directly (eliminates 80 quantize_rows_nvfp4 launches!).
void launch_hc_up_reduce_nvfp4_mma_small_fp4(const uint8_t* w_slab,
                                             const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                             const __half* normalized_h, float* hidden,
                                             int M, int width, cudaStream_t s, bool use_pdl = false,
                                             uint8_t* hid_fp4 = nullptr, uint8_t* hid_sf = nullptr,
                                             float* hid_outer = nullptr, float fixed_outer = 0.125f);

// M=2..8 fused NVFP4 Shared-Expert Gate+Up+SwiGLU (8 gate + 8 up in one m16n8k64).
void launch_shexp_gate_up_nvfp4_mma_small(const uint8_t* g_slab, const uint8_t* u_slab,
                                          const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                                          float* out, int M, int K, int ff_dim, cudaStream_t s,
                                          bool use_pdl = false);

// M=2..8 fused NVFP4 Shared-Expert Down (quantizes d_shexp_g[M, 512] in SMEM + m16n8k64 -> zero quant launch!).
// If shexp_logit != nullptr, scales each token's output by sigmoid(shexp_logit[m]) directly into y.
void launch_shexp_down_nvfp4_mma_small(const uint8_t* w_slab, const float* x_f32, float* y,
                                       int M, int width, cudaStream_t s,
                                       const float* shexp_logit = nullptr, bool use_pdl = false);

// Prefill (M > 8) fused NVFP4 HC Up + Stream Reduction (eliminates d_gate 64 MiB DRAM roundtrip!).
void launch_hc_up_reduce_nvfp4_mma_prefill(const uint8_t* w_slab,
                                           const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                           const float* normalized, float* hidden,
                                           int M, int width, cudaStream_t s);

// Prefill (M > 8) fused NVFP4 HC Up + Stream Reduction reading compact FP16 norm_h (2x less norm bandwidth!).
void launch_hc_up_reduce_nvfp4_mma_prefill_h2(const uint8_t* w_slab,
                                              const uint8_t* low_fp4, const uint8_t* low_sf, const float* low_outer,
                                              const __half* normalized_h, float* hidden,
                                              int M, int width, cudaStream_t s);

// Prefill (M > 8) double-buffered 128x64 (K_TILE=128) & 64x32 NVFP4 Tensor Core GEMM.
void launch_nvfp4_mma_prefill(const uint8_t* w_slab,
                              const uint8_t* x_fp4, const uint8_t* x_sf, const float* x_outer,
                              float* y, int M, int N, int K, cudaStream_t s);

// M=2..8 BF16 Tensor Core (m16n8k16) small-M GEMM for BF16 projections (router, ssm_ba, qsa_idx_q, ple_proj).
void launch_bf16_mma_small(const uint8_t* w_bf16, size_t row_bytes,
                           const float* x, float* y,
                           int M, int K, int N, cudaStream_t s, bool use_pdl = false);

// M=2..8 BF16 Tensor Core small-M GEMM with fused 1-row auxiliary output (MoE router + shared-expert gate).
void launch_bf16_mma_small_aux(const uint8_t* w_bf16, size_t row_bytes,
                               const uint8_t* w_aux_bf16,
                               const float* x, float* y, float* y_aux,
                               int M, int K, int N, cudaStream_t s, bool use_pdl = false);

// M=1..8 vectorized uint4 BF16 GEMV + optional 1-row aux with hardware PDL (for router+shexp_gate, ssm_ba, idx_k/q).
void launch_bf16_gemv_u4_pdl(const uint8_t* w_bf16, size_t row_bytes,
                             const uint8_t* w_aux_bf16,
                             const float* x, float* y, float* y_aux,
                             int M, int K, int N, cudaStream_t s, bool use_pdl = false);

// On-GPU conversion from resident QUANT_Q8_0 [N, K] (row_bytes = (K/32)*34) to planar QUANT_NVFP4 slab.
// Requires K % 64 == 0 and slab_out allocated with at least nvfp4::expert_bytes(N, K) bytes.
void launch_quantize_q8_0_to_nvfp4(const uint8_t* q8_src, size_t q8_row_bytes,
                                   uint8_t* nvfp4_slab, int N, int K, cudaStream_t s);

} // namespace qwen4::nvfp4_dense
