#pragma once

// Clean-room host CPU expert evaluation for NemoChonk Nano (MXFP4, Q2_K, IQ2_XXS, IQ2_XS, IQ3_XXS).
// Portable AVX2 + FMA + F16C baseline with optional AVX-512 fast path (detected at runtime via
// CPUID, never required) and scalar fallback.

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace nemo::cpu {

constexpr int kMaxTokens = 64;

enum class SimdLevel : int {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
};

struct ExpertJob {
    const uint8_t* up = nullptr;    // hidden rows x latent cols
    const uint8_t* down = nullptr;  // latent rows x hidden cols
    int nt = 0;                     // tokens routed to this expert (1..kMaxTokens)
    int token[kMaxTokens]{};        // input row index in compressed [0..M-1]
    int slot[kMaxTokens]{};         // output slot index in out buffer
};

struct LayerDesc {
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    size_t up_rb = 0;
    size_t down_rb = 0;
    int latent = 0;
    int hidden = 0;
};

// Runtime CPU capability queries (implemented in cpu_features.cpp without AVX2/AVX-512 flags).
bool has_avx2();
bool has_avx512();
SimdLevel simd_level();
bool available();

// Quantization types supported by the NemoChonk CPU expert engine.
bool supported(uint32_t ggml_type);
size_t row_bytes(uint32_t ggml_type, int K);

// Exact NemoChonk expert activation: (16 * tanh(max(x, 0) / 16))^2.
inline float relu_squared_capped(float x) {
    if (x <= 0.0f) return 0.0f;
    const float f = 16.0f * std::tanh(x * (1.0f / 16.0f));
    return f * f;
}

// Reference scalar dequantization of one row of K elements (K % 32 == 0 for MXFP4, K % 256 == 0 otherwise).
void dequant_row_scalar(uint32_t ggml_type, const uint8_t* row, int K, float* dst);

// High-precision FP32-activation matvec: y[t][r] = sum_k W[r][k] * x[t][k] for rows [r0, r1).
void matvec_rows_fp32(uint32_t ggml_type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                      const float* const* x, int nt, float* const* y);

// Quantized Q8_1-activation matvec (matches GPU DP4A precision and runs AVX2 / optional AVX-512).
void matvec_rows_q8_host(uint32_t ggml_type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                         const float* const* x, int nt, float* const* y);

// Evaluate all routed expert jobs for one NemoChonk layer:
//   parts[slot * latent + r] = down( relu_squared_capped( up( compressed[token] ) ) )
// Uses a persistent spinning worker pool (`threads <= 0` picks physical cores minus one, clamped to [1, 16]).
void run_layer(const LayerDesc& d, const ExpertJob* jobs, int n_jobs,
               const float* compressed, int M, float* parts,
               int threads = 0, int spin_us = 2000);

// Self-check comparing SIMD FP32 matvec against FP64 scalar reference; returns max relative error.
double self_check(uint32_t ggml_type, const uint8_t* w, size_t rb, int K, int rows);

// Measure sustained single-expert CPU throughput in GB/s for startup prefill split calibration.
double benchmark_gbps(uint32_t ggml_type, int latent_dim, int hidden_dim, int threads = 0);

} // namespace nemo::cpu
