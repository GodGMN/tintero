#pragma once

// Load-time transcoding of Q8_0 coda expert layers (e.g. L20..23 in Inkling-2-Mini)
// into 4-bit NVFP4 or IQ4_NL blocks matching Tintero's ggml block formats.
//
// Pure C++20 (no CUDA/HIP headers) so it compiles directly on CPU-only hosts and MSVC,
// serves the parallel host pinned-RAM loader (12 GB GPU-served / pinned host), and provides
// the exact reference implementation for unit tests.

#include "ik2_iq_tables.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ik2::coda {

inline constexpr int kTypeQ8_0 = 8;
inline constexpr int kTypeIQ4_NL = 20;
inline constexpr int kTypeNVFP4 = 40;

inline constexpr int kQ8BlockValues = 32;
inline constexpr size_t kQ8BlockBytes = 34;

inline constexpr int kIQ4BlockValues = 32;
inline constexpr size_t kIQ4BlockBytes = 18;

inline constexpr int kNVFP4BlockValues = 64;
inline constexpr size_t kNVFP4BlockBytes = 36;

enum class Mode {
    Off,
    Auto,
    Nvfp4,
    Iq4Nl,
    Invalid,
};

inline Mode parse_mode(const char* raw) {
    if (!raw || !*raw) return Mode::Off;
    std::string s;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p) {
        if (!std::isspace(*p)) s.push_back(static_cast<char>(std::tolower(*p)));
    }
    if (s.empty() || s == "off" || s == "0" || s == "false" || s == "none") return Mode::Off;
    if (s == "auto" || s == "1" || s == "true") return Mode::Auto;
    if (s == "nvfp4" || s == "fp4") return Mode::Nvfp4;
    if (s == "iq4" || s == "iq4_nl" || s == "iq4nl") return Mode::Iq4Nl;
    return Mode::Invalid;
}

inline const char* type_name(int ggml_type) {
    if (ggml_type == kTypeNVFP4) return "NVFP4";
    if (ggml_type == kTypeIQ4_NL) return "IQ4_NL";
    if (ggml_type == kTypeQ8_0) return "Q8_0";
    return "unknown";
}

inline size_t role_bytes_for_type(int ggml_type, int rows, int cols) {
    const size_t n = static_cast<size_t>(std::max(0, rows)) * static_cast<size_t>(std::max(0, cols));
    if (ggml_type == kTypeNVFP4) return (n / kNVFP4BlockValues) * kNVFP4BlockBytes;
    if (ggml_type == kTypeIQ4_NL) return (n / kIQ4BlockValues) * kIQ4BlockBytes;
    if (ggml_type == kTypeQ8_0) return (n / kQ8BlockValues) * kQ8BlockBytes;
    return 0;
}

struct LayerQuantSummary {
    int ty[3] = {0, 0, 0};
    size_t eb[3] = {0, 0, 0};

    bool all_type(int t) const { return ty[0] == t && ty[1] == t && ty[2] == t; }
    size_t slot_bytes() const { return eb[0] + eb[1] + eb[2]; }
};

struct CodaPlan {
    int coda_start = 0;        // first transcoded layer index (n_layer if none)
    int n_coda_layers = 0;     // number of trailing Q8_0 coda layers
    int target_type = 0;       // kTypeNVFP4 or kTypeIQ4_NL (0 if ineligible)
    size_t target_role_bytes = 0;
    size_t target_slot_bytes = 0;
    size_t raw_coda_bytes = 0;
    size_t transcoded_coda_bytes = 0;
    size_t savings_bytes = 0;
    std::string error;         // non-empty if explicit forced mode has incompatible geometry

    bool eligible() const { return n_coda_layers > 0 && target_type != 0 && error.empty(); }
};

// Detect trailing Q8_0 coda layers and choose the target 4-bit type.
// In Auto mode, requires at least one 4-bit body layer before the Q8_0 coda and matches its type.
// In explicit Nvfp4 / Iq4Nl mode, targets trailing Q8_0 coda layers (and validates block alignment).
inline CodaPlan detect_coda_plan(const std::vector<LayerQuantSummary>& layers, int E, int C, int F, Mode mode) {
    CodaPlan plan{};
    const int n_layer = static_cast<int>(layers.size());
    plan.coda_start = n_layer;
    if (mode == Mode::Off || mode == Mode::Invalid || n_layer <= 0 || E <= 0 || C <= 0 || F <= 0) return plan;

    int start = n_layer;
    while (start > 0 && layers[start - 1].all_type(kTypeQ8_0)) --start;
    const int n_coda = n_layer - start;
    if (n_coda <= 0) return plan;

    // Auto mode only transcodes a Q8_0 coda trailing a 4-bit body (never an all-Q8_0 model).
    if (mode == Mode::Auto && start == 0) return plan;

    int target = 0;
    if (mode == Mode::Nvfp4) {
        if ((C % kNVFP4BlockValues) != 0 || (F % kNVFP4BlockValues) != 0) {
            plan.error = "IK2_TRANSCODE_CODA=nvfp4 requires C and F multiples of 64";
            return plan;
        }
        target = kTypeNVFP4;
    } else if (mode == Mode::Iq4Nl) {
        if ((C % kIQ4BlockValues) != 0 || (F % kIQ4BlockValues) != 0) {
            plan.error = "IK2_TRANSCODE_CODA=iq4 requires C and F multiples of 32";
            return plan;
        }
        target = kTypeIQ4_NL;
    } else {
        int n_nvfp4 = 0, n_iq4 = 0;
        for (int l = 0; l < start; ++l) {
            if (layers[l].all_type(kTypeNVFP4)) ++n_nvfp4;
            else if (layers[l].all_type(kTypeIQ4_NL)) ++n_iq4;
        }
        if (n_nvfp4 > 0 && n_nvfp4 >= n_iq4 && (C % kNVFP4BlockValues) == 0 && (F % kNVFP4BlockValues) == 0) {
            target = kTypeNVFP4;
        } else if (n_iq4 > 0 && (C % kIQ4BlockValues) == 0 && (F % kIQ4BlockValues) == 0) {
            target = kTypeIQ4_NL;
        } else {
            return plan;
        }
    }

    const size_t role_b = role_bytes_for_type(target, F, C);
    const size_t slot_b = 3 * role_b;
    size_t raw_b = 0;
    for (int l = start; l < n_layer; ++l) raw_b += static_cast<size_t>(E) * layers[l].slot_bytes();
    const size_t tc_b = static_cast<size_t>(n_coda) * static_cast<size_t>(E) * slot_b;

    plan.coda_start = start;
    plan.n_coda_layers = n_coda;
    plan.target_type = target;
    plan.target_role_bytes = role_b;
    plan.target_slot_bytes = slot_b;
    plan.raw_coda_bytes = raw_b;
    plan.transcoded_coda_bytes = tc_b;
    plan.savings_bytes = raw_b > tc_b ? (raw_b - tc_b) : 0;
    return plan;
}

// ---- Scalar bit-exact helpers (pure C++20, MSVC/GCC/Clang safe)

inline float bits_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 1024u)) {
                mm <<= 1;
                ++sh;
            }
            u = sign | (static_cast<uint32_t>(113 - sh) << 23) | ((mm & 1023u) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7F800000u | (m << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    return bits_to_f32(u);
}

// IEEE 754 binary16 round-to-nearest-even, saturating finite overflows to +/-65504.0f (never Inf).
inline uint16_t f32_to_f16_sat(float v) {
    if (!std::isfinite(v)) return 0u;
    const uint32_t u = f32_to_bits(v);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t ax = u & 0x7FFFFFFFu;
    // Saturate >= 65504.0f (0x477FE000) to finite max 0x7BFF.
    if (ax >= 0x477FE000u) return static_cast<uint16_t>(sign | 0x7BFFu);
    // Below smallest normal half (2^-14 = 0x38800000): subnormal or zero.
    if (ax < 0x38800000u) {
        // Values below 2^-25 round to zero in RNE.
        if (ax < 0x33000000u) return sign;
        const int exp = static_cast<int>(ax >> 23) - 127;
        const uint32_t mant = (ax & 0x007FFFFFu) | 0x00800000u;
        const int shift = -14 - exp + 13;  // in [14..24]
        const uint32_t half_bit = uint32_t(1) << (shift - 1);
        const uint32_t mask = (uint32_t(1) << shift) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t q = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t exp = (ax >> 23) - 112u;
    const uint32_t mant = ax & 0x007FFFFFu;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = (exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
    if (q > 0x7BFFu) q = 0x7BFFu;
    return static_cast<uint16_t>(sign | q);
}

// Unsigned E4M3FN encoding for non-negative scale in [0, 448], returning a byte in [0x00, 0x7E] (never 0x7F NaN).
inline uint8_t f32_to_e4m3fn_unsigned(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 0u;
    const uint32_t ax = f32_to_bits(v) & 0x7FFFFFFFu;
    if (ax >= 0x43E00000u) return 0x7Eu;  // >= 448.0f -> finite max 448.0f
    if (ax < 0x3C800000u) {
        // Subnormal E4M3FN (< 2^-6): round to nearest multiple of 2^-9 via addition of 2^14.
        const uint32_t sub = f32_to_bits(bits_to_f32(ax) + 16384.0f) - 0x46800000u;
        return static_cast<uint8_t>(std::min<uint32_t>(sub, 0x07u));
    }
    const uint32_t lsb = (ax >> 20) & 1u;
    const uint32_t enc = ((ax + 0x7FFFFu + lsb) >> 20) - (120u << 3);
    return static_cast<uint8_t>(std::min<uint32_t>(enc, 0x7Eu));
}

// Standard E4M3FN decode for unsigned byte in [0x00, 0x7E] (= 2 * ggml_ue4m3_to_fp32(x)).
inline float e4m3fn_unsigned_to_f32(uint8_t x) {
    const uint32_t mag = x & 0x7Fu;
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    const uint32_t e = (mag >> 3) & 0xFu;
    const uint32_t m = mag & 7u;
    if (e == 0u) return static_cast<float>(m) * 0x1.0p-9f;
    return bits_to_f32(((e + 120u) << 23) | (m << 20));
}

// ggml's ue4m3 scale decode (identical to ik2_matmul_kernels.cu::ue4m3).
inline float ggml_ue4m3_to_f32(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 7u;
    if (e == 0u) return static_cast<float>(m) * 0x1.0p-10f;
    return bits_to_f32(((e + 119u) << 23) | (m << 20));
}

// Quantize one float to 4-bit FP4 E2M1 nibble:
// magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign (0 -> +0).
inline uint8_t quantize_e2m1(float x) {
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    const float a = std::fabs(x);
    const uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u : (a < 1.75f) ? 3u
                    : (a < 2.5f)  ? 4u : (a < 3.5f)  ? 5u : (a < 5.0f)  ? 6u : 7u;
    return m == 0u ? 0u : static_cast<uint8_t>(s | m);
}

// Nearest index in IK2_IQ4NL_VALUES ({-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}).
inline uint8_t nearest_iq4nl(float v) {
    static constexpr float kMid[15] = {
        -115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f, -4.5f,
        7.0f,    19.0f,  31.5f,  45.5f,  61.0f,  79.0f,  101.0f,
    };
    int lo = 0;
    if (v >= kMid[lo + 7]) lo += 8;
    if (v >= kMid[lo + 3]) lo += 4;
    if (v >= kMid[lo + 1]) lo += 2;
    if (v >= kMid[lo]) lo += 1;
    return static_cast<uint8_t>(lo);
}

// ---- Transcoding kernels (host C++20)

// Transcode one Q8_0 matrix [rows, cols] (cols % 64 == 0) into ggml NVFP4 blocks (36 B / 64 vals)
// and return the matrix outer scale (for Layer::scale[r][e]).
// Sub-block nibble packing matches Tintero's ggml layout:
//   byte b[4 + sb*8 + j] stores value j (0..7) in low nibble and value j+8 (8..15) in high nibble.
inline float q8_0_to_nvfp4_matrix(const uint8_t* src_q8, uint8_t* dst_nvfp4, int rows, int cols) {
    const size_t total_elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t n_q8 = total_elems / kQ8BlockValues;
    const size_t n_nv = total_elems / kNVFP4BlockValues;

    // Pass 1: exact matrix global amax.
    float amax = 0.0f;
    for (size_t bi = 0; bi < n_q8; ++bi) {
        const uint8_t* b = src_q8 + bi * kQ8BlockBytes;
        const float d = std::fabs(f16_to_f32(static_cast<uint16_t>(b[0] | (b[1] << 8))));
        if (!std::isfinite(d) || d == 0.0f) continue;
        int mq = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>(static_cast<int8_t>(b[2 + j]));
            const int aq = q < 0 ? -q : q;
            if (aq > mq) mq = aq;
        }
        const float bm = d * static_cast<float>(mq);
        if (bm > amax) amax = bm;
    }

    const float outer_scale = (amax > 0.0f) ? std::max(amax / (6.0f * 448.0f), 1e-30f) : 1.0f;

    // Pass 2: encode 64-value NVFP4 blocks (each built from 2 consecutive 32-value Q8_0 blocks).
    for (size_t blk = 0; blk < n_nv; ++blk) {
        const uint8_t* q8_0 = src_q8 + (2 * blk) * kQ8BlockBytes;
        const uint8_t* q8_1 = q8_0 + kQ8BlockBytes;
        uint8_t* dst = dst_nvfp4 + blk * kNVFP4BlockBytes;

        float d0 = f16_to_f32(static_cast<uint16_t>(q8_0[0] | (q8_0[1] << 8)));
        float d1 = f16_to_f32(static_cast<uint16_t>(q8_1[0] | (q8_1[1] << 8)));
        if (!std::isfinite(d0)) d0 = 0.0f;
        if (!std::isfinite(d1)) d1 = 0.0f;

        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t* qs = ((sb < 2) ? q8_0 : q8_1) + 2 + ((sb & 1) ? 16 : 0);
            const float d_q8 = (sb < 2) ? d0 : d1;
            float v[16];
            float am_sub = 0.0f;
            for (int i = 0; i < 16; ++i) {
                v[i] = d_q8 * static_cast<float>(static_cast<int8_t>(qs[i]));
                const float av = std::fabs(v[i]);
                if (av > am_sub) am_sub = av;
            }

            uint8_t sc_byte = 0u;
            float inv = 0.0f;
            if (am_sub > 0.0f) {
                const float sc_f = std::min(am_sub / (outer_scale * 6.0f), 448.0f);
                sc_byte = f32_to_e4m3fn_unsigned(sc_f);
                const float s_sub = e4m3fn_unsigned_to_f32(sc_byte);
                const float denom = outer_scale * s_sub;
                if (denom > 0.0f) inv = 1.0f / denom;
            }
            dst[sb] = sc_byte;

            uint8_t* dp = dst + 4 + sb * 8;
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = quantize_e2m1(v[j] * inv);
                const uint8_t hi = quantize_e2m1(v[j + 8] * inv);
                dp[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    return outer_scale;
}

// Transcode `n_blocks` Q8_0 blocks (34 B / 32 vals each) into IQ4_NL blocks (18 B / 32 vals each).
// Uses signed FP16 scale (matching ggml's asymmetric [-127..113] table) with one least-squares scale
// refinement step and exact post-FP16-rounding re-quantization.
inline void q8_0_to_iq4_nl_blocks(const uint8_t* src_q8, uint8_t* dst_iq4, size_t n_blocks) {
    static constexpr int8_t kIq4Values[16] = {IK2_IQ4NL_VALUES};
    for (size_t bi = 0; bi < n_blocks; ++bi) {
        const uint8_t* s = src_q8 + bi * kQ8BlockBytes;
        uint8_t* dst = dst_iq4 + bi * kIQ4BlockBytes;

        float d_q8 = f16_to_f32(static_cast<uint16_t>(s[0] | (s[1] << 8)));
        if (!std::isfinite(d_q8)) d_q8 = 0.0f;

        float x[32];
        float amax = 0.0f;
        float max_val = 0.0f;
        for (int i = 0; i < 32; ++i) {
            x[i] = d_q8 * static_cast<float>(static_cast<int8_t>(s[2 + i]));
            const float ax = std::fabs(x[i]);
            if (ax > amax) {
                amax = ax;
                max_val = x[i];
            }
        }

        if (amax == 0.0f) {
            dst[0] = 0u;
            dst[1] = 0u;
            std::memset(dst + 2, 0x88, 16);
            continue;
        }

        const float d0 = max_val / -127.0f;
        const float id0 = 1.0f / d0;
        float sum_xq = 0.0f;
        float sum_qq = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const uint8_t qi = nearest_iq4nl(x[i] * id0);
            const float qv = static_cast<float>(kIq4Values[qi]);
            sum_xq += x[i] * qv;
            sum_qq += qv * qv;
        }

        const float d_ref = (sum_qq > 0.0f) ? (sum_xq / sum_qq) : d0;
        uint16_t d_f16 = f32_to_f16_sat(d_ref);
        float d_act = f16_to_f32(d_f16);
        if (d_act == 0.0f) {
            d_f16 = f32_to_f16_sat(d0);
            d_act = f16_to_f32(d_f16);
        }

        uint8_t q[32];
        if (d_act != 0.0f) {
            const float inv_d = 1.0f / d_act;
            for (int i = 0; i < 32; ++i) q[i] = nearest_iq4nl(x[i] * inv_d);
        } else {
            d_f16 = 0u;
            for (int i = 0; i < 32; ++i) q[i] = 8u;
        }

        dst[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
        dst[1] = static_cast<uint8_t>(d_f16 >> 8);
        for (int j = 0; j < 16; ++j) {
            dst[2 + j] = static_cast<uint8_t>(q[j] | (q[j + 16] << 4));
        }
    }
}

inline void q8_0_to_iq4_nl_matrix(const uint8_t* src_q8, uint8_t* dst_iq4, int rows, int cols) {
    const size_t n_blocks = (static_cast<size_t>(rows) * static_cast<size_t>(cols)) / kQ8BlockValues;
    q8_0_to_iq4_nl_blocks(src_q8, dst_iq4, n_blocks);
}

// ---- Reference decoders (for pure C++ verification tests)

inline void decode_q8_0(const uint8_t* blocks, size_t n_values, float* out) {
    const size_t nb = n_values / kQ8BlockValues;
    for (size_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blocks + bi * kQ8BlockBytes;
        float d = f16_to_f32(static_cast<uint16_t>(b[0] | (b[1] << 8)));
        if (!std::isfinite(d)) d = 0.0f;
        for (int j = 0; j < 32; ++j) out[bi * 32 + j] = d * static_cast<float>(static_cast<int8_t>(b[2 + j]));
    }
}

inline void decode_nvfp4(const uint8_t* blocks, size_t n_values, float outer_scale, float* out) {
    static constexpr int8_t kNvfp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const size_t nb = n_values / kNVFP4BlockValues;
    for (size_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blocks + bi * kNVFP4BlockBytes;
        for (int sb = 0; sb < 4; ++sb) {
            const float sc = outer_scale * ggml_ue4m3_to_f32(b[sb]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = b[4 + sb * 8 + j];
                out[bi * 64 + sb * 16 + j] = static_cast<float>(kNvfp4Values[byte & 0xFu]) * sc;
                out[bi * 64 + sb * 16 + j + 8] = static_cast<float>(kNvfp4Values[byte >> 4]) * sc;
            }
        }
    }
}

inline void decode_iq4_nl(const uint8_t* blocks, size_t n_values, float* out) {
    static constexpr int8_t kIq4Values[16] = {IK2_IQ4NL_VALUES};
    const size_t nb = n_values / kIQ4BlockValues;
    for (size_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blocks + bi * kIQ4BlockBytes;
        const float d = f16_to_f32(static_cast<uint16_t>(b[0] | (b[1] << 8)));
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = b[2 + j];
            out[bi * 32 + j] = d * static_cast<float>(kIq4Values[q & 0xFu]);
            out[bi * 32 + j + 16] = d * static_cast<float>(kIq4Values[q >> 4]);
        }
    }
}

}  // namespace ik2::coda
