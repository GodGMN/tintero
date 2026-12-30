#pragma once

#include "weights.hpp"

#ifndef STRATA_USE_HIP
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>

namespace qwen4 {

// Persistent/cooperative single-launch MoE decode kernel for CUDA (sm_75+, no Blackwell dependency).
// Inspired by Basalt's pk_moe.cu / dec_moe_vram.cu (jesdga95/basalt, MIT license):
// fuses routing plan + gate/up + SwiGLU->Q8_1 + SMEM-cached down + L2-hot weighted combine
// + shared-expert add into one cooperative launch synchronized in L2 via GPU-scope atomics.

constexpr int kPkMoeMaxTokens = 16;
constexpr int kPkMoeMaxK = 16;
constexpr int kPkMoeCap = kPkMoeMaxTokens * kPkMoeMaxK; // 256
constexpr int kPkMoeSpan = 64;
constexpr int kPkMoeMaxSpans = 128; // up to width = 8192
constexpr int kPkMoeMaxFfDim = 512; // covers ff_dim = 256, 512 (keeps SMEM < 9 KiB for 3-4 CTAs/SM)
constexpr int kPkMoeSyncWords = 512; // 1 arrive + 256 group counters + 128 span counters (+ pad)

struct PkMoeArgs {
    const uint8_t* gate_exps = nullptr;
    size_t g_row_bytes = 0;
    size_t g_exp_bytes = 0;
    const uint8_t* up_exps = nullptr;
    size_t u_row_bytes = 0;
    size_t u_exp_bytes = 0;
    const uint8_t* down_exps = nullptr;
    size_t d_row_bytes = 0;
    size_t d_exp_bytes = 0;

    const int8_t* hidden_q8 = nullptr;
    const void* hidden_ds = nullptr; // const __half2*
    const int* exp_ids = nullptr;
    const float* exp_w = nullptr;
    const int* slot_of = nullptr; // optional VRAM cache row table

    const float* shexp_out = nullptr;   // optional [M, width]
    const float* shexp_logit = nullptr; // optional [M]

    int8_t* mid_q8 = nullptr;    // L2-hot scratch [M * k_used * ff_dim]
    void* mid_ds = nullptr;      // L2-hot scratch [M * k_used * (ff_dim / 32)] (__half2*)
    float* down_parts = nullptr; // L2-hot scratch [M * k_used * width]
    float* block_out = nullptr;  // [M, width]
    uint32_t* sync = nullptr;    // [kPkMoeSyncWords], zeroed once at alloc (self-resetting)

    int K = 0;
    int ff_dim = 0;
    int width = 0;
    int k_used = 0;
    int M = 0;
    uint32_t gate_type = 0;
    uint32_t down_type = 0;
};

bool pk_moe_supported_pair(uint32_t gate_type, uint32_t down_type);
bool pk_moe_shapes_ok(int K, int ff_dim, int width, int k_used, int M);

#ifndef STRATA_USE_HIP
// Returns true if the cooperative kernel was launched, false if the device/pair/shape cannot run it.
bool launch_pk_moe(const PkMoeArgs& args, cudaStream_t stream);
#endif

} // namespace qwen4
