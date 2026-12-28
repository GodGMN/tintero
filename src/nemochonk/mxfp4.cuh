#pragma once

// Clean-room MIT implementation of GGML MXFP4 (type 39):
// 32-element FP4 E2M1 blocks with one shared E8M0 exponent byte (17 bytes/block).
//   byte 0:      uint8_t e   (shared E8M0 biased exponent)
//   bytes 1..16: uint8_t qs[16]
//                low nibble  (qs[j] & 0x0F) -> element j      (0..15)
//                high nibble (qs[j] >> 4)   -> element j + 16 (16..31)
//
// Doubled E2M1 integer codes {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} paired with
// half-scale 2^(e - 128) = 0.5 * 2^(e - 127) allow integer DP4A / AVX2 maddubs dot products
// without any fractional scaling inside the nibble lookup.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define NEMO_MXFP4_HD __host__ __device__ __forceinline__
#else
#define NEMO_MXFP4_HD inline
#endif

namespace nemo::mxfp4 {

constexpr int kType = 39;
constexpr int kBlockElements = 32;
constexpr int kBlockBytes = 17;
constexpr int kGroupedTileTokens = 8;

// Doubled FP4 E2M1 table: value = kValues[nibble] * e8m0_to_fp32_half(e).
inline constexpr int8_t kValues[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Shifted unsigned LUT (kValues[n] + 12 in [0, 24]) for unsigned-by-signed SIMD dot products.
inline constexpr uint8_t kValuesU8Bias12[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10, 9, 8, 6, 4, 0,
};

// Half of the E8M0 scale: 0.5 * 2^(e - 127) = 2^(e - 128).
// Subnormal IEEE-754 representation handles e = 0 (2^-128) and e = 1 (2^-127).
NEMO_MXFP4_HD float e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline double e8m0_to_fp64_half(uint8_t e) {
    return std::ldexp(1.0, static_cast<int>(e) - 128);
}

inline size_t row_bytes(int cols) {
    return static_cast<size_t>(cols / kBlockElements) * kBlockBytes;
}

inline void dequantize_block_f32(const uint8_t* blk, float* dst) {
    const float scale = e8m0_to_fp32_half(blk[0]);
    const uint8_t* qs = blk + 1;
    for (int j = 0; j < 16; ++j) {
        const uint8_t packed = qs[j];
        dst[j] = static_cast<float>(kValues[packed & 0x0Fu]) * scale;
        dst[j + 16] = static_cast<float>(kValues[packed >> 4]) * scale;
    }
}

inline void dequantize_row_f32(const uint8_t* row, int cols, float* dst) {
    const int nb = cols / kBlockElements;
    for (int b = 0; b < nb; ++b) {
        dequantize_block_f32(row + static_cast<size_t>(b) * kBlockBytes, dst + b * kBlockElements);
    }
}

inline void dequantize_row_f64(const uint8_t* row, int cols, double* dst) {
    const int nb = cols / kBlockElements;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * kBlockBytes;
        const double scale = e8m0_to_fp64_half(blk[0]);
        const uint8_t* qs = blk + 1;
        for (int j = 0; j < 16; ++j) {
            const uint8_t packed = qs[j];
            dst[b * kBlockElements + j] = static_cast<double>(kValues[packed & 0x0Fu]) * scale;
            dst[b * kBlockElements + j + 16] = static_cast<double>(kValues[packed >> 4]) * scale;
        }
    }
}

inline double dot_row_f64(const uint8_t* row, const float* x, int cols) {
    const int nb = cols / kBlockElements;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * kBlockBytes;
        const double scale = e8m0_to_fp64_half(blk[0]);
        const uint8_t* qs = blk + 1;
        const float* xp = x + b * kBlockElements;
        double blk_sum = 0.0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t packed = qs[j];
            blk_sum += static_cast<double>(kValues[packed & 0x0Fu]) * static_cast<double>(xp[j]);
            blk_sum += static_cast<double>(kValues[packed >> 4]) * static_cast<double>(xp[j + 16]);
        }
        acc += blk_sum * scale;
    }
    return acc;
}

// Reference encoder from FP32 to GGML MXFP4 blocks (for tests and synthetic fixtures).
inline uint8_t encode_e2m1_code(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    uint8_t mag = 0;
    if (a >= 5.0f) mag = 7;
    else if (a >= 3.5f) mag = 6;
    else if (a >= 2.5f) mag = 5;
    else if (a >= 1.75f) mag = 4;
    else if (a >= 1.25f) mag = 3;
    else if (a >= 0.75f) mag = 2;
    else if (a >= 0.25f) mag = 1;
    else mag = 0;
    return (mag == 0) ? 0u : static_cast<uint8_t>(sign | mag);
}

inline void quantize_row_mxfp4(const float* src, int cols, uint8_t* dst) {
    const int nb = cols / kBlockElements;
    for (int b = 0; b < nb; ++b) {
        const float* xp = src + b * kBlockElements;
        float amax = 0.0f;
        for (int i = 0; i < kBlockElements; ++i) {
            const float a = std::fabs(xp[i]);
            if (a > amax) amax = a;
        }
        uint8_t e = 0;
        float inv_scale = 0.0f;
        if (amax > 0.0f) {
            // Choose smallest power-of-two scale s = 2^(e - 127) >= amax / 6.0.
            const int exp2 = static_cast<int>(std::ceil(std::log2(static_cast<double>(amax) / 6.0)));
            int biased = exp2 + 127;
            if (biased < 0) biased = 0;
            if (biased > 254) biased = 254;
            e = static_cast<uint8_t>(biased);
            const float full_scale = 2.0f * e8m0_to_fp32_half(e);
            inv_scale = (full_scale > 0.0f) ? (1.0f / full_scale) : 0.0f;
        }
        uint8_t* blk = dst + static_cast<size_t>(b) * kBlockBytes;
        blk[0] = e;
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = encode_e2m1_code(xp[j] * inv_scale);
            const uint8_t hi = encode_e2m1_code(xp[j + 16] * inv_scale);
            blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Alignment-safe 4-byte load for 17-byte MXFP4 blocks.
// Rows of multiple-of-128 elements (including 256, 768, 4096) have 4-byte-aligned row sizes,
// so aligned word loads [base, base+1] are always in bounds when mis != 0.
__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t mis = static_cast<uint32_t>(addr & 3u);
    const auto* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
    const uint32_t lo = base[0];
    if (mis == 0u) return lo;
    const uint32_t hi = base[1];
    const uint32_t shift = mis * 8u;
#if defined(__HIP_PLATFORM_AMD__)
    return (lo >> shift) | (hi << (32u - shift));
#else
    return __funnelshift_r(lo, hi, shift);
#endif
}

// Decode four 4-bit FP4 E2M1 codes stored in the low nibbles of each byte of `nibs`
// into four packed signed int8 values equal to 2 * E2M1(nibble) in [-12, 12].
// On AMD RDNA 3/4, __builtin_amdgcn_perm compiles to a single v_perm_b32 instruction.
// On NVIDIA CUDA, __byte_perm compiles to PTX prmt.b32.
__device__ __forceinline__ uint32_t decode4_mxfp4_i8(uint32_t nibs) {
    constexpr uint32_t kPosLo = 0x03020100u; // {0, 1, 2, 3}
    constexpr uint32_t kPosHi = 0x0C080604u; // {4, 6, 8, 12}
    const uint32_t mag_idx = nibs & 0x07070707u;
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t pos = __builtin_amdgcn_perm(kPosHi, kPosLo, mag_idx);
#else
    const uint32_t packed = (mag_idx & 0x00070007u) | ((mag_idx >> 4) & 0x00700070u);
    const uint32_t sel = (packed & 0x00FFu) | ((packed >> 8) & 0xFF00u);
    const uint32_t pos = __byte_perm(kPosLo, kPosHi, sel);
#endif
    // Carry-free per-byte two's complement negation (handles nibble 8 == -0 cleanly).
    const uint32_t neg = (0x80808080u - pos) ^ 0x80808080u;
    const uint32_t neg_mask = ((nibs & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~neg_mask) | (neg & neg_mask);
}

// Decode one 4-byte slice `sub` (0..3) of a 32-element MXFP4 block `blk`:
//   a -> elements [4*sub .. 4*sub + 3]      (low nibbles)
//   c -> elements [16 + 4*sub .. 19 + 4*sub] (high nibbles)
//   d -> half-scale 2^(e - 128)
__device__ __forceinline__ void decode_sub4(const uint8_t* blk, int sub,
                                            uint32_t& a, uint32_t& c, float& d) {
    const uint32_t raw = load_u32_unaligned(blk + 1 + sub * 4);
    a = decode4_mxfp4_i8(raw);
    c = decode4_mxfp4_i8(raw >> 4);
    d = e8m0_to_fp32_half(blk[0]);
}

// Descriptor for grouped multi-token MXFP4 prefill tiles (up to 8 slots sharing one expert).
struct GroupedTile {
    const uint8_t* w;
    int count;
    int in_idx[kGroupedTileTokens];
    int out_slot[kGroupedTileTokens];
};

// Grouped multi-token MXFP4 GEMM kernel for prefill: loads each weight block once
// and reuses it across up to 8 tokens routed to the same expert.
__global__ void project_mxfp4_grouped_kernel(const GroupedTile* __restrict__ tiles,
                                             int cols, int rows, size_t row_stride,
                                             const int8_t* __restrict__ x,
                                             const half* __restrict__ scales,
                                             float* __restrict__ y) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const GroupedTile tile = tiles[blockIdx.y];
    const int lane = threadIdx.x;
    const int blk_in_256 = lane >> 2;
    const int sub = lane & 3;
    const uint8_t* p = tile.w + static_cast<size_t>(row) * row_stride;

    float sum[kGroupedTileTokens] = {};
    for (int b = 0; b < cols; b += 256) {
        uint32_t a, c;
        float da;
        decode_sub4(p + blk_in_256 * kBlockBytes, sub, a, c, da);
        const int i = b + blk_in_256 * 32 + sub * 4;
        const int j = i + 16;
        p += 8 * kBlockBytes;

        #pragma unroll
        for (int t = 0; t < kGroupedTileTokens; ++t) {
            if (t >= tile.count) break;
            const int offset = tile.in_idx[t] * cols;
            const int8_t* q = x + offset;
            const int acc_i = __dp4a(static_cast<int>(a), *reinterpret_cast<const int*>(q + i), 0);
            const int acc_ij = __dp4a(static_cast<int>(c), *reinterpret_cast<const int*>(q + j), acc_i);
            const float dx = __half2float(scales[(offset + i) >> 5]);
            sum[t] = fmaf(dx * da, static_cast<float>(acc_ij), sum[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < kGroupedTileTokens; ++t) {
        if (t >= tile.count) break;
        float v = sum[t];
        for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
        if (!lane) y[static_cast<size_t>(tile.out_slot[t]) * rows + row] = v;
    }
}

// High-precision FP32-activation MXFP4 decode GEMV kernel (no input quantization).
__global__ void gemv_mxfp4_f32_kernel(const uint8_t* __restrict__ w,
                                      int cols, int rows, size_t row_stride,
                                      const float* __restrict__ x,
                                      float* __restrict__ y) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const int blk_in_256 = lane >> 2;
    const int sub = lane & 3;
    const uint8_t* p = w + static_cast<size_t>(row) * row_stride;

    float sum = 0.0f;
    for (int b = 0; b < cols; b += 256) {
        uint32_t a, c;
        float da;
        decode_sub4(p + blk_in_256 * kBlockBytes, sub, a, c, da);
        const int i = b + blk_in_256 * 32 + sub * 4;
        const int j = i + 16;
        p += 8 * kBlockBytes;

        const float4 xi = *reinterpret_cast<const float4*>(x + i);
        const float4 xj = *reinterpret_cast<const float4*>(x + j);
        const float dot_i =
            static_cast<float>(static_cast<int8_t>(a & 0xFFu)) * xi.x +
            static_cast<float>(static_cast<int8_t>((a >> 8) & 0xFFu)) * xi.y +
            static_cast<float>(static_cast<int8_t>((a >> 16) & 0xFFu)) * xi.z +
            static_cast<float>(static_cast<int8_t>((a >> 24) & 0xFFu)) * xi.w;
        const float dot_j =
            static_cast<float>(static_cast<int8_t>(c & 0xFFu)) * xj.x +
            static_cast<float>(static_cast<int8_t>((c >> 8) & 0xFFu)) * xj.y +
            static_cast<float>(static_cast<int8_t>((c >> 16) & 0xFFu)) * xj.z +
            static_cast<float>(static_cast<int8_t>((c >> 24) & 0xFFu)) * xj.w;
        sum = fmaf(da, dot_i + dot_j, sum);
    }
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    if (!lane) y[row] = sum;
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace nemo::mxfp4

#undef NEMO_MXFP4_HD
