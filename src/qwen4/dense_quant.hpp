#pragma once

// Load-time BF16/F16 -> Q8_0 quantization policy and fast parallel converter for Qwen4 dense
// and hyper-connection projections. Quantizing BF16/F16 HC and dense projections at load time
// (inspired by Basalt's dense_i8 / hc8 load-time quantization) cuts VRAM and decode memory
// bandwidth by ~47% and unlocks Tintero's fused Q8_0 x Q8_1 __dp4a decode kernels on all GPUs.

#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

namespace qwen4 {

enum class DenseQuantClass : uint8_t {
    None = 0,
    HyperConnection = 1,
    AttnKv = 2,
    DenseProj = 3,
};

inline bool is_bf16_or_f16(uint32_t type) {
    return type == QUANT_BF16 || type == QUANT_F16;
}

inline bool is_non_float_quant(uint32_t type) {
    return type != QUANT_F32 && type != QUANT_F16 && type != QUANT_BF16;
}

// Classify a 2D BF16/F16 weight tensor for load-time Q8_0 quantization.
// Conservatively skips 1D norms/biases, tiny matrices (< 64 rows), router gates, SSM scalars,
// QSA indexer projections, PLE projections, embeddings, LM heads, and DFlash2 drafter weights.
inline DenseQuantClass classify_dense_q8_tensor(std::string_view name, uint32_t type,
                                                int64_t rows, int64_t width, int64_t shape2) {
    if (!is_bf16_or_f16(type)) return DenseQuantClass::None;
    if (shape2 != 1 || rows < 64 || width < 256 || (width % 32) != 0) return DenseQuantClass::None;
    if (!name.ends_with(".weight")) return DenseQuantClass::None;
    if (name.starts_with("dflash.") || name.starts_with("v.") || name.starts_with("mm.")) {
        return DenseQuantClass::None;
    }
    if (name == "token_embd.weight" || name == "output.weight" ||
        name == "mtp.token_embd.weight" || name == "mtp.output.weight" ||
        name == "per_layer_token_embd.weight") {
        return DenseQuantClass::None;
    }

    // Hyper-connection down/up projections (4-stream residual mixers across trunk, head, and MTP).
    if (name.ends_with(".hc_attn_down_inject.weight") || name.ends_with(".hc_attn_down.weight") ||
        name.ends_with(".hc_attn_up.weight") ||
        name.ends_with(".hc_ffn_down_inject.weight") || name.ends_with(".hc_ffn_down.weight") ||
        name.ends_with(".hc_ffn_up.weight") ||
        name.ends_with(".nextn.hc_head_down.weight") || name.ends_with(".nextn.hc_head_up.weight") ||
        name == "output_hc_down.weight" || name == "output_hc_up.weight") {
        return DenseQuantClass::HyperConnection;
    }

    // Attention K/V projections.
    if (name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight")) {
        return DenseQuantClass::AttnKv;
    }

    // Other large trunk/MTP dense projections (attention Q/O, recurrent QKV/gate/out, shared/dense FFN).
    if (name.ends_with(".attn_q.weight") || name.ends_with(".attn_output.weight") ||
        name.ends_with(".attn_qkv.weight") || name.ends_with(".attn_gate.weight") ||
        name.ends_with(".attn_qkv_gate.weight") ||
        name.ends_with(".ssm_out.weight") ||
        name.ends_with(".ffn_gate_shexp.weight") || name.ends_with(".ffn_up_shexp.weight") ||
        name.ends_with(".ffn_down_shexp.weight") ||
        name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") ||
        name.ends_with(".ffn_down.weight")) {
        return DenseQuantClass::DenseProj;
    }

    return DenseQuantClass::None;
}

inline bool env_is_true(const char* v) {
    return v && v[0] != '\0' && std::string_view(v) != "0";
}

inline bool env_is_false(const char* v) {
    return v && std::string_view(v) == "0";
}

// Decide whether load-time BF16/F16 -> Q8_0 quantization of dense & HC projections should run.
// - Explicit TINTERO_QWEN4_QUANT_DENSE_Q8=0/1 always wins.
// - Auto mode enables on quantized production models (width >= 1024 and quantized routed experts)
//   while staying off for full-precision BF16/F16/F32 checkpoints, LoRA runs, Hadamard models,
//   and parity-reference modes (TINTERO_QWEN4_KEEP_BF16_KV_PROJ=1, TINTERO_QWEN4_FP32=1, TINTERO_QWEN4_DENSE_Q8=0).
inline bool should_quant_dense_q8(int width, bool has_quantized_experts, bool has_lora, bool has_hadamard,
                                  const char* env_quant_dense, const char* env_keep_bf16_kv,
                                  const char* env_fp32, const char* env_dense_q8) {
    if (env_quant_dense && env_quant_dense[0] != '\0') {
        return env_is_true(env_quant_dense);
    }
    if (env_is_true(env_keep_bf16_kv) || env_is_true(env_fp32) || env_is_false(env_dense_q8)) {
        return false;
    }
    if (has_lora || has_hadamard) return false;
    return width >= 1024 && has_quantized_experts;
}

// IEEE-754 round-to-nearest-even float32 -> binary16 bits (matches __float2half_rn).
inline uint16_t f32_to_fp16_bits_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u); // inf
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13)); // NaN
    }
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign); // underflow -> signed zero
    }
    if (unbiased < -14) {
        // Subnormal binary16
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -14 - unbiased + 13; // in [14, 23]
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t hmant = sig >> shift;
        if (rem > half || (rem == half && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    const uint32_t hexp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            if (hexp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | ((hexp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void quantize_block32_to_q8_0(const float xb[32], uint8_t* blk) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const uint16_t db = f32_to_fp16_bits_rn(d);
    std::memcpy(blk, &db, 2);
    for (int j = 0; j < 32; ++j) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(xb[j] * id)), -127, 127);
        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

// Directly quantize BF16 or F16 raw host rows [rows, width] into Q8_0 bytes in parallel,
// avoiding any full-tensor float32 temporary allocation.
inline void quantize_bf16_f16_to_q8_0_parallel(const uint8_t* src, uint32_t src_type,
                                               int rows, int width, std::vector<uint8_t>& out,
                                               unsigned max_threads = 0) {
    const int nb = width / 32;
    const size_t src_rb = size_t(width) * 2;
    const size_t dst_rb = size_t(nb) * 34;
    out.resize(size_t(rows) * dst_rb);
    if (rows <= 0 || width <= 0) return;

    const bool is_bf16 = (src_type == QUANT_BF16);
    auto run_range = [&](int r0, int r1) {
        float xb[32];
        for (int r = r0; r < r1; ++r) {
            const uint8_t* srow = src + size_t(r) * src_rb;
            uint8_t* drow = out.data() + size_t(r) * dst_rb;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* sb = srow + size_t(b) * 64;
                if (is_bf16) {
                    for (int j = 0; j < 32; ++j) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, sb + size_t(j) * 2, 2);
                        xb[j] = bf16_bits_to_f32(bits);
                    }
                } else {
                    for (int j = 0; j < 32; ++j) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, sb + size_t(j) * 2, 2);
                        xb[j] = fp16_bits_to_f32(bits);
                    }
                }
                quantize_block32_to_q8_0(xb, drow + size_t(b) * 34);
            }
        }
    };

    const size_t elems = size_t(rows) * size_t(width);
    unsigned hw = max_threads ? max_threads : std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    const unsigned workers = (elems >= 65536 && rows >= 8)
        ? std::min<unsigned>({hw, 8u, static_cast<unsigned>(rows)})
        : 1u;
    if (workers <= 1) {
        run_range(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (unsigned w = 1; w < workers; ++w) {
        const int r0 = static_cast<int>((size_t(rows) * w) / workers);
        const int r1 = static_cast<int>((size_t(rows) * (w + 1)) / workers);
        pool.emplace_back(run_range, r0, r1);
    }
    run_range(0, static_cast<int>(size_t(rows) / workers));
    for (auto& th : pool) th.join();
}

} // namespace qwen4
