// Host (AVX2 + FMA) evaluation of routed MoE experts straight from their GGUF blocks.
//
// Experimental (TINTERO_QWEN4_CPU_MISS=1): when a routed expert is not in the VRAM expert cache, the
// engine can compute it here from the pinned host pool instead of uploading ~1.8 MiB of weights over
// PCIe. Only the hidden rows (M x width floats) come down and the per-slot down_parts (width floats
// per routed slot) go back up.
//
// Arithmetic: FP32 activations times dequantized weights, the same as the engine's M == 1 FP32
// kernels and TINTERO_QWEN4_FP32=1 (the M >= 2 GPU path quantizes gate/up inputs to Q8_1 instead),
// with a different summation order. Results match the GPU to rounding, not bit for bit.
#pragma once
#include <cstddef>
#include <cstdint>

namespace qwen4::cpu {

constexpr int kMaxTokens = 16;   // tokens in one decode or verify pass (kMaxVerifyTokens)

struct ExpertJob {
    const uint8_t* gate = nullptr;   // ff rows x width
    const uint8_t* up = nullptr;     // ff rows x width
    const uint8_t* down = nullptr;   // width rows x ff
    int nt = 0;                      // tokens routed to this expert in this call
    int token[kMaxTokens];           // index of the input row (0..M-1)
    int slot[kMaxTokens];            // routed slot (token * k_used + s): where the down_parts row goes
};

struct LayerDesc {
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    size_t gate_rb = 0, up_rb = 0, down_rb = 0;
    int width = 0, ff = 0;
};

#ifdef TINTERO_QWEN4_CPU_EXPERTS

bool available();

// ggml type ids of the block formats implemented here.
bool supported(uint32_t ggml_type);
size_t row_bytes(uint32_t ggml_type, int K);

// Reference: dequantize one row of K weights (scalar, same formulas as unpack_host_row).
void dequant_row_scalar(uint32_t ggml_type, const uint8_t* row, int K, float* dst);

// y[t][r] = sum_k W[r][k] * x[t][k] for rows [r0, r1) of a quantized matrix (K % 256 == 0) and nt inputs.
// xsum32[t][k/32] must hold the sum of x[t] over each 32-wide sub-block.
void matvec_rows(uint32_t ggml_type, const uint8_t* w, size_t row_bytes, int K, int r0, int r1,
                 const float* const* x, const float* const* xsum32, int nt, float* const* y);

void block_sums32(const float* x, int K, float* out);

// Evaluate every job: parts[slot * width + r] = down( silu(gate x) * (up x) ) for each (job, token).
// hidden: M x width FP32 rows. Runs on `threads` threads (<= 0: up to 16) that keep spinning for
// `spin_us` after a call, so the next layer's call finds them awake. One caller at a time.
void run_layer(const LayerDesc& d, const ExpertJob* jobs, int n_jobs, const float* hidden, int M,
               float* parts, int threads, int spin_us = 2000);

// Largest |avx - scalar| / (|scalar| + 1e-3) over a few rows of one matrix; a start-up self check.
double self_check(uint32_t ggml_type, const uint8_t* w, size_t row_bytes, int K, int rows);

#else

// Not built for this platform or backend: the engine keeps the upload path.
inline bool available() { return false; }
inline bool supported(uint32_t) { return false; }
inline void run_layer(const LayerDesc&, const ExpertJob*, int, const float*, int, float*, int, int = 2000) {}
inline double self_check(uint32_t, const uint8_t*, size_t, int, int) { return 0.0; }

#endif

}  // namespace qwen4::cpu
