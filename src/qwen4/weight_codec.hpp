#pragma once

// Scalar GGUF decoding shared by the reference engine and device projections.
#include "iq_lowbit.cuh"
#include "nvfp4.cuh"
#ifndef TINTERO_SYCL
#include "ternary.cuh"
#endif
#include "../ik2/ik2_iq_tables.h"
#include <stdexcept>

#ifdef TINTERO_SYCL
#define Q4_UNPACK_INLINE inline
#define Q4_UNPACK
#else
#define Q4_UNPACK_INLINE __host__ __device__ __forceinline__
#define Q4_UNPACK __host__ __device__
#endif

namespace qwen4 {
namespace {

#ifndef TINTERO_SYCL
__device__ const uint32_t d_q4_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};
#endif
[[maybe_unused]] static constexpr uint32_t h_q4_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};

Q4_UNPACK_INLINE uint32_t q4_iq3xxs_grid_at(int idx) {
#if QWEN4_DEVICE_PASS
    return __ldg(d_q4_iq3xxs_grid + idx);
#else
    return h_q4_iq3xxs_grid[idx];
#endif
}

Q4_UNPACK_INLINE uint32_t q4_iq_signs8(uint32_t s7) {
#if QWEN4_DEVICE_PASS
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
#else
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s7 | ((p & 1u) << 7);
#endif
}

Q4_UNPACK float half_at(const uint8_t* p) {
#ifdef TINTERO_SYCL
    return iq_lowbit::half_bits_to_float(iq_lowbit::u16_at(p));
#else
    return __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] | p[1] << 8)));
#endif
}

template <Quant type>
Q4_UNPACK float unpack(const uint8_t* row, int i) {
    if constexpr (type == QUANT_F32) {
        float value;
        memcpy(&value, row + size_t(i) * sizeof(float), sizeof(value));
        return value;
    } else if constexpr (type == QUANT_F16) {
        return half_at(row + size_t(i) * 2);
    } else if constexpr (type == QUANT_BF16) {
        const auto* p = row + size_t(i) * 2;
        uint32_t bits = uint32_t(p[0] | p[1] << 8) << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        return value;
    } else if constexpr (type == QUANT_F8_E4M3) {
        return nvfp4::f8_e4m3_to_f32(row[i]);
    } else if constexpr (type == QUANT_Q8_0) {
        const auto* block = row + size_t(i / 32) * 34;
        return half_at(block) * static_cast<int8_t>(block[2 + i % 32]);
    } else if constexpr (type == QUANT_Q5_0) {
        const auto* block = row + size_t(i / 32) * 22;
        const int j = i % 32;
        const int low = block[6 + j % 16] >> (4 * (j / 16)) & 15;
        const int high = block[2 + j / 8] >> (j % 8) & 1;
        return half_at(block) * ((low | high << 4) - 16);
    } else if constexpr (type == QUANT_IQ4_NL) {
        static constexpr int8_t kvalues_iq4nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113
        };
        const auto* block = row + size_t(i / 32) * 18;
        const int j = i % 32;
        const int idx = (j < 16) ? (block[2 + j] & 15) : (block[2 + (j - 16)] >> 4);
        return half_at(block) * static_cast<float>(kvalues_iq4nl[idx]);
    } else if constexpr (type == QUANT_IQ4_XS) {
        static constexpr int8_t kvalues_iq4nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113
        };
        const auto* block = row + size_t(i / 256) * 136;
        const int loc = i % 256;
        const int ib = loc / 32;
        const int j = loc % 32;
        const float d = half_at(block);
        const uint32_t sh = uint32_t(block[2]) | (uint32_t(block[3]) << 8);
        const int ls = ((block[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
        const uint8_t q = block[8 + 16 * ib + (j & 15)];
        return d * static_cast<float>(ls - 32) * static_cast<float>(kvalues_iq4nl[j < 16 ? (q & 15) : (q >> 4)]);
    } else if constexpr (iq_lowbit::is_type(type)) {
        return iq_lowbit::value<type>(row + size_t(i / 256) * iq_lowbit::block_bytes(type), i % 256);
#ifndef TINTERO_SYCL
    } else if constexpr (type == QUANT_TQ1_0) {
        return tq1_0::value(row + size_t(i / 256) * tq1_0::kBlockBytes, i % 256);
#endif
    } else if constexpr (type == QUANT_IQ3_XXS) {
        const auto* block = row + size_t(i / 256) * 98;
        const int loc = i % 256;
        const int ib32 = loc / 32;
        const int l = (loc % 32) / 8;
        const int j = loc % 8;
        const float d = half_at(block);
        const auto* q = block + 2 + 64 + 4 * ib32;
        const uint32_t aux = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t signs = q4_iq_signs8((aux >> (7 * l)) & 127u);
        const uint32_t g = q4_iq3xxs_grid_at(block[2 + 8 * ib32 + 2 * l + (j >> 2)]);
        const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
        return db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if constexpr (type == QUANT_Q2_K) {
        const auto* block = row + size_t(i / 256) * 84;
        const int loc = i % 256;
        const int n = loc / 128;
        const int sub = (loc % 128) / 32;
        const int l = loc % 32;
        const int is = 8 * n + 2 * sub + (l / 16);
        const uint8_t sc = block[is];
        const int q = (block[16 + 32 * n + l] >> (2 * sub)) & 3;
        return half_at(block + 80) * static_cast<float>(sc & 15) * static_cast<float>(q) -
               half_at(block + 82) * static_cast<float>(sc >> 4);
    } else if constexpr (type == QUANT_Q3_K) {
        const auto* block = row + size_t(i / 256) * 110;
        const int loc = i % 256;
        const int n = loc / 128;
        const int sub = (loc % 128) / 32;
        const int l = loc % 32;
        const int is = loc / 16;
        const uint8_t* scales = block + 96;
        int sc;
        if (is < 4) sc = (scales[is] & 15) | ((scales[8 + is] & 3) << 4);
        else if (is < 8) sc = (scales[is] & 15) | (((scales[8 + is - 4] >> 2) & 3) << 4);
        else if (is < 12) sc = (scales[is - 8] >> 4) | (((scales[8 + is - 8] >> 4) & 3) << 4);
        else sc = (scales[is - 8] >> 4) | (((scales[8 + is - 12] >> 6) & 3) << 4);
        const int q2 = (block[32 + 32 * n + l] >> (2 * sub)) & 3;
        const int hbit = (block[l] >> (loc / 32)) & 1;
        return half_at(block + 108) * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4));
    } else if constexpr (type == QUANT_Q4_K || type == QUANT_Q5_K) {
        constexpr int block_bytes = type == QUANT_Q4_K ? 144 : 176;
        constexpr int quant_offset = type == QUANT_Q4_K ? 16 : 48;
        const auto* block = row + size_t(i / 256) * block_bytes;
        const auto* scales = block + 4;
        const int group = i % 256 / 32;
        const int lane = i % 32;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        int q = block[quant_offset + 32 * (group / 2) + lane] >> (4 * (group % 2)) & 15;
        if constexpr (type == QUANT_Q5_K) q |= ((block[16 + lane] >> group) & 1) << 4;
        return half_at(block) * scale * q - half_at(block + 2) * minimum;
    } else {
        static_assert(type == QUANT_Q6_K);
        const auto* block = row + size_t(i / 256) * 210;
        const int group = i % 256 / 32;
        const int lane = i % 32;
        const int packed = block[64 * (group / 4) + 32 * (group % 2) + lane];
        const int low = (packed >> (4 * (group % 4 / 2))) & 15;
        const int high = (block[128 + 32 * (group / 4) + lane] >> (2 * (group % 4))) & 3;
        const auto scale = static_cast<int8_t>(block[192 + 2 * group + lane / 16]);
        return half_at(block + 208) * scale * ((low | high << 4) - 32);
    }
}

template <Quant type> struct Format { static constexpr Quant value = type; };

template <typename F> void dispatch(uint32_t type, F&& f) {
    switch (type) {
        case QUANT_F32: return f(Format<QUANT_F32>{});
        case QUANT_F16: return f(Format<QUANT_F16>{});
        case QUANT_BF16: return f(Format<QUANT_BF16>{});
        case QUANT_F8_E4M3: return f(Format<QUANT_F8_E4M3>{});
        case QUANT_Q5_0: return f(Format<QUANT_Q5_0>{});
        case QUANT_Q8_0: return f(Format<QUANT_Q8_0>{});
        case QUANT_Q2_K: return f(Format<QUANT_Q2_K>{});
        case QUANT_Q3_K: return f(Format<QUANT_Q3_K>{});
        case QUANT_Q4_K: return f(Format<QUANT_Q4_K>{});
        case QUANT_Q5_K: return f(Format<QUANT_Q5_K>{});
        case QUANT_Q6_K: return f(Format<QUANT_Q6_K>{});
        case QUANT_IQ2_XXS: return f(Format<QUANT_IQ2_XXS>{});
        case QUANT_IQ2_XS: return f(Format<QUANT_IQ2_XS>{});
        case QUANT_IQ2_S: return f(Format<QUANT_IQ2_S>{});
        case QUANT_IQ3_S: return f(Format<QUANT_IQ3_S>{});
        case QUANT_IQ1_M: return f(Format<QUANT_IQ1_M>{});
        case QUANT_IQ3_XXS: return f(Format<QUANT_IQ3_XXS>{});
        case QUANT_IQ4_NL: return f(Format<QUANT_IQ4_NL>{});
        case QUANT_IQ4_XS: return f(Format<QUANT_IQ4_XS>{});
#ifndef TINTERO_SYCL
        case QUANT_TQ1_0: return f(Format<QUANT_TQ1_0>{});
#endif
        default: throw std::runtime_error("Qwen4: unsupported GGUF weight type " + std::to_string(type));
    }
}

} // namespace
} // namespace qwen4

#undef Q4_UNPACK_INLINE
#undef Q4_UNPACK
