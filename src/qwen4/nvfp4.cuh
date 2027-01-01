#pragma once

// Native NVFP4 (FP4 E2M1 + UE4M3 block-16 scales + FP32 tensor scale) planar slab codec
// and reference math for NVIDIA ModelOpt checkpoints (e.g. nvidia/Qwen4-35B-A3B-NVFP4).
//
// Each expert slab is a single contiguous, 128-byte-aligned blob compatible with both
// Blackwell TMA (cp.async.bulk) and Tintero's Strata VRAM/RAM/disk expert cache:
//   [0,                        fp4_bytes) : packed E2M1 bytes [rows, cols / 2] (lo=even, hi=odd)
//   [fp4_bytes,                meta_off)  : OCP FP8 E4M3FN block-16 scales [rows, cols / 16]
//   [meta_off,                 meta_off+16): Nvfp4Meta { float weight_scale_2; float input_scale; uint64_t pad; }
//   [meta_off + 16,            expert_bytes): zero padding to 128-byte boundary.
//
// Exact dequantization:
//   W[r, c] = e2m1(nibble(r, c)) * f8_e4m3(sf[r, c / 16]) * weight_scale_2.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define QWEN4_NVFP4_HD __host__ __device__ __forceinline__
#else
#define QWEN4_NVFP4_HD inline
#endif

namespace qwen4::nvfp4 {

static constexpr int kBlockSize = 16;
static constexpr float kE2M1Max = 6.0f;
static constexpr float kE4M3Max = 448.0f;
static constexpr size_t kSlabAlign = 128;

struct Nvfp4Meta {
    float weight_scale_2 = 1.0f;
    float input_scale = 1.0f;
    uint64_t pad = 0;
};
static_assert(sizeof(Nvfp4Meta) == 16, "Nvfp4Meta must be 16 bytes");

QWEN4_NVFP4_HD size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

QWEN4_NVFP4_HD size_t fp4_row_bytes(int cols) {
    return static_cast<size_t>(cols) / 2;
}

QWEN4_NVFP4_HD size_t sf_row_bytes(int cols) {
    return static_cast<size_t>(cols) / kBlockSize;
}

QWEN4_NVFP4_HD size_t fp4_bytes(int rows, int cols) {
    return static_cast<size_t>(rows) * fp4_row_bytes(cols);
}

QWEN4_NVFP4_HD size_t sf_offset(int rows, int cols) {
    return align_up(fp4_bytes(rows, cols), 16);
}

QWEN4_NVFP4_HD size_t sf_bytes(int rows, int cols) {
    return static_cast<size_t>(rows) * sf_row_bytes(cols);
}

QWEN4_NVFP4_HD size_t meta_offset(int rows, int cols) {
    return align_up(sf_offset(rows, cols) + sf_bytes(rows, cols), 16);
}

QWEN4_NVFP4_HD size_t expert_bytes(int rows, int cols) {
    return align_up(meta_offset(rows, cols) + sizeof(Nvfp4Meta), kSlabAlign);
}

// Exact FP4 E2M1 decode for 4-bit code (bit 3 = sign, bits 2:1 = exp bias 1, bit 0 = mant).
QWEN4_NVFP4_HD float e2m1_to_f32(uint8_t code) {
    static constexpr float kTable[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kTable[code & 0xFu];
}

// Round-to-nearest-even FP32 -> FP4 E2M1 4-bit code.
// Midpoints between representable magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
//   0.25 (even=0), 0.75 (even=1.0), 1.25 (even=1.0), 1.75 (even=2.0),
//   2.50 (even=2.0), 3.50 (even=4.0), 5.00 (even=4.0).
QWEN4_NVFP4_HD uint8_t encode_e2m1_rn(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t mag = 0;
    if (a <= 0.25f)      mag = 0; // 0.0 (even LSB 0)
    else if (a < 0.75f)  mag = 1; // 0.5
    else if (a <= 1.25f) mag = 2; // 1.0 (even LSB 0)
    else if (a < 1.75f)  mag = 3; // 1.5
    else if (a <= 2.50f) mag = 4; // 2.0 (even LSB 0)
    else if (a < 3.50f)  mag = 5; // 3.0
    else if (a <= 5.00f) mag = 6; // 4.0 (even LSB 0)
    else                 mag = 7; // 6.0
    return static_cast<uint8_t>(sign | mag);
}

// Exact OCP FP8 E4M3FN decode (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF = NaN -> 0.0f).
QWEN4_NVFP4_HD float f8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0xFu && m == 0x7u) return 0.0f; // NaN guarded to 0
    if (e == 0u) {
        if (m == 0u) {
            float z = 0.0f;
            uint32_t bits = s;
            std::memcpy(&z, &bits, 4);
            return z;
        }
        // Subnormal: (-1)^s * (m / 8) * 2^-6 = (-1)^s * m * 2^-9
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Exact round-to-nearest-even FP32 -> OCP FP8 E4M3FN (saturated to [-448, +448]).
QWEN4_NVFP4_HD uint8_t f32_to_f8_e4m3_rn(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    float a = fabsf(x);
    if (a >= kE4M3Max) return static_cast<uint8_t>(sign | 0x7Eu); // +/- 448.0
    if (a == 0.0f) return sign;

    // Subnormal range: < 2^-6 = 1/64 = 0.015625; step is 2^-9 = 1/512.
    if (a < 0.015625f) {
        const float scaled = a * 512.0f;
        const int fl = static_cast<int>(scaled);
        const float frac = scaled - static_cast<float>(fl);
        int q = fl;
        if (frac > 0.5f || (frac == 0.5f && (fl & 1))) ++q;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u); // rounds up to smallest normal 2^-6
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }

    // Normal range: exponent in [1..15], bias 7 -> f32 exp in [121..135].
    const int f32_exp = static_cast<int>((abs_bits >> 23) & 0xFFu);
    const int e4 = f32_exp - 120; // >= 1
    const uint32_t mant23 = abs_bits & 0x7FFFFFu;
    uint32_t m3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0xFFFFFu;
    const uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (m3 & 1u))) {
        ++m3;
    }
    int final_e = e4;
    if (m3 == 8u) {
        m3 = 0u;
        ++final_e;
    }
    // Clamp max finite (e=15, m=6 -> 448.0; e=15, m=7 is NaN).
    if (final_e > 15 || (final_e == 15 && m3 >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(final_e) << 3) | static_cast<uint8_t>(m3));
}

// Pack one expert's safetensors slices (fp4 + ue4m3 scales + scalars) into a 128-byte-aligned planar slab.
inline void pack_nvfp4_expert(const uint8_t* fp4_src, const uint8_t* sf_src,
                              float weight_scale_2, float input_scale,
                              int rows, int cols, uint8_t* dst) {
    const size_t fb = fp4_bytes(rows, cols);
    const size_t sfo = sf_offset(rows, cols);
    const size_t sfb = sf_bytes(rows, cols);
    const size_t mo = meta_offset(rows, cols);
    const size_t eb = expert_bytes(rows, cols);
    std::memcpy(dst, fp4_src, fb);
    if (sfo > fb) std::memset(dst + fb, 0, sfo - fb);
    std::memcpy(dst + sfo, sf_src, sfb);
    if (mo > sfo + sfb) std::memset(dst + sfo + sfb, 0, mo - (sfo + sfb));
    Nvfp4Meta meta{weight_scale_2, input_scale, 0};
    std::memcpy(dst + mo, &meta, sizeof(meta));
    if (eb > mo + sizeof(meta)) std::memset(dst + mo + sizeof(meta), 0, eb - (mo + sizeof(meta)));
}

QWEN4_NVFP4_HD Nvfp4Meta read_meta(const uint8_t* expert_slab, int rows, int cols) {
    Nvfp4Meta m;
    std::memcpy(&m, expert_slab + meta_offset(rows, cols), sizeof(m));
    return m;
}

// Scalar reference dequant of element (r, c) inside one planar NVFP4 expert slab.
QWEN4_NVFP4_HD float unpack_elem(const uint8_t* expert_slab, int rows, int cols, int r, int c) {
    const uint8_t packed = expert_slab[static_cast<size_t>(r) * fp4_row_bytes(cols) + (c >> 1)];
    const uint8_t nib = (c & 1) ? static_cast<uint8_t>(packed >> 4) : static_cast<uint8_t>(packed & 0xFu);
    const uint8_t sfb = expert_slab[sf_offset(rows, cols) + static_cast<size_t>(r) * sf_row_bytes(cols) + (c >> 4)];
    const Nvfp4Meta m = read_meta(expert_slab, rows, cols);
    return e2m1_to_f32(nib) * f8_e4m3_to_f32(sfb) * m.weight_scale_2;
}

// Exact CPU reference dot product of row r in an NVFP4 expert slab with FP32 vector x[0..cols-1].
inline float dot_nvfp4_f32_ref(const uint8_t* expert_slab, int rows, int cols, int r, const float* x) {
    const uint8_t* w_row = expert_slab + static_cast<size_t>(r) * fp4_row_bytes(cols);
    const uint8_t* sf_row = expert_slab + sf_offset(rows, cols) + static_cast<size_t>(r) * sf_row_bytes(cols);
    const float w_s2 = read_meta(expert_slab, rows, cols).weight_scale_2;
    double acc = 0.0;
    const int nb = cols / kBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float sf = f8_e4m3_to_f32(sf_row[b]);
        double bsum = 0.0;
        const uint8_t* wp = w_row + size_t(b) * 8;
        const float* xp = x + size_t(b) * kBlockSize;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = wp[j];
            bsum += static_cast<double>(e2m1_to_f32(byte & 0xFu)) * static_cast<double>(xp[2 * j]);
            bsum += static_cast<double>(e2m1_to_f32(byte >> 4)) * static_cast<double>(xp[2 * j + 1]);
        }
        acc += bsum * static_cast<double>(sf);
    }
    return static_cast<float>(acc * static_cast<double>(w_s2));
}

// Reference ModelOpt-compatible FP32 -> NVFP4 planar slab encoder (for tests & verification).
inline void quantize_f32_to_nvfp4_expert(const float* src, int rows, int cols,
                                         uint8_t* dst, float input_scale = 1.0f) {
    float global_amax = 0.0f;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    for (size_t i = 0; i < total; ++i) global_amax = std::max(global_amax, std::fabs(src[i]));
    const float s2 = (global_amax > 0.0f) ? (global_amax / (kE2M1Max * kE4M3Max)) : 1.0f;
    const float inv_s2_e2m1 = (global_amax > 0.0f) ? (1.0f / (s2 * kE2M1Max)) : 0.0f;

    const size_t sfo = sf_offset(rows, cols);
    const size_t mo = meta_offset(rows, cols);
    const size_t eb = expert_bytes(rows, cols);
    std::memset(dst, 0, eb);

    const int nb = cols / kBlockSize;
    for (int r = 0; r < rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        uint8_t* w_row = dst + static_cast<size_t>(r) * fp4_row_bytes(cols);
        uint8_t* sf_row = dst + sfo + static_cast<size_t>(r) * sf_row_bytes(cols);
        for (int b = 0; b < nb; ++b) {
            const float* xb = row + size_t(b) * kBlockSize;
            float bmax = 0.0f;
            for (int j = 0; j < kBlockSize; ++j) bmax = std::max(bmax, std::fabs(xb[j]));
            const uint8_t sf_byte = f32_to_f8_e4m3_rn(bmax * inv_s2_e2m1);
            sf_row[b] = sf_byte;
            const float denom = f8_e4m3_to_f32(sf_byte) * s2;
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            uint8_t* wp = w_row + size_t(b) * 8;
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = encode_e2m1_rn(xb[2 * j] * inv);
                const uint8_t hi = encode_e2m1_rn(xb[2 * j + 1] * inv);
                wp[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    Nvfp4Meta meta{s2, input_scale, 0};
    std::memcpy(dst + mo, &meta, sizeof(meta));
}

// Dynamic activation quantization of one FP32 vector [cols] -> NVFP4 (packed fp4 + ue4m3 scales + act_scale_2).
inline float quantize_vec_f32_to_nvfp4(const float* src, int cols, uint8_t* fp4_out, uint8_t* sf_out) {
    float global_amax = 0.0f;
    for (int i = 0; i < cols; ++i) global_amax = std::max(global_amax, std::fabs(src[i]));
    const float s2 = (global_amax > 0.0f) ? (global_amax / (kE2M1Max * kE4M3Max)) : 1.0f;
    const float inv_s2_e2m1 = (global_amax > 0.0f) ? (1.0f / (s2 * kE2M1Max)) : 0.0f;
    const int nb = cols / kBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float* xb = src + size_t(b) * kBlockSize;
        float bmax = 0.0f;
        for (int j = 0; j < kBlockSize; ++j) bmax = std::max(bmax, std::fabs(xb[j]));
        const uint8_t sf_byte = f32_to_f8_e4m3_rn(bmax * inv_s2_e2m1);
        sf_out[b] = sf_byte;
        const float denom = f8_e4m3_to_f32(sf_byte) * s2;
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        uint8_t* wp = fp4_out + size_t(b) * 8;
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = encode_e2m1_rn(xb[2 * j] * inv);
            const uint8_t hi = encode_e2m1_rn(xb[2 * j + 1] * inv);
            wp[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    return s2;
}

// Reference W4A4 dot product matching Blackwell mma.sync...mxf4nvf4.block_scale.ue4m3 semantics.
inline float dot_nvfp4_w4a4_ref(const uint8_t* expert_slab, int rows, int cols, int r,
                                const uint8_t* x_fp4, const uint8_t* x_sf, float x_scale_2) {
    const uint8_t* w_row = expert_slab + static_cast<size_t>(r) * fp4_row_bytes(cols);
    const uint8_t* w_sf = expert_slab + sf_offset(rows, cols) + static_cast<size_t>(r) * sf_row_bytes(cols);
    const float w_s2 = read_meta(expert_slab, rows, cols).weight_scale_2;
    double acc = 0.0;
    const int nb = cols / kBlockSize;
    for (int b = 0; b < nb; ++b) {
        const float sf_prod = f8_e4m3_to_f32(w_sf[b]) * f8_e4m3_to_f32(x_sf[b]);
        double bsum = 0.0;
        const uint8_t* wp = w_row + size_t(b) * 8;
        const uint8_t* xp = x_fp4 + size_t(b) * 8;
        for (int j = 0; j < 8; ++j) {
            bsum += static_cast<double>(e2m1_to_f32(wp[j] & 0xFu)) * static_cast<double>(e2m1_to_f32(xp[j] & 0xFu));
            bsum += static_cast<double>(e2m1_to_f32(wp[j] >> 4)) * static_cast<double>(e2m1_to_f32(xp[j] >> 4));
        }
        acc += bsum * static_cast<double>(sf_prod);
    }
    return static_cast<float>(acc * static_cast<double>(w_s2) * static_cast<double>(x_scale_2));
}

} // namespace qwen4::nvfp4
