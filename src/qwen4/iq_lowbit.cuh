#pragma once

// One weight of a 256-weight block of the low-bit IQ formats that RCO mixes into GSQ-RCO GGUFs: IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_S and IQ1_M. Each decoder gives the same float as ggml's dequantize_row_* (ggml-quants.c) for that
// position. Blocks are only 2-byte aligned (IQ1_M 1-byte), so every multi-byte field is assembled from bytes.

#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>

#include "iq_lowbit_tables.h"
#include "weights.hpp"

namespace qwen4::iq_lowbit {

static __device__ const uint64_t d_iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
static __device__ const uint64_t d_iq2xs_grid[512] = {Q4_IQ2XS_GRID};
static __device__ const uint64_t d_iq2s_grid[1024] = {Q4_IQ2S_GRID};
static __device__ const uint32_t d_iq3s_grid[512] = {Q4_IQ3S_GRID};
static __device__ const uint64_t d_iq1s_grid[2048] = {Q4_IQ1S_GRID};
[[maybe_unused]] static const uint64_t h_iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
[[maybe_unused]] static const uint64_t h_iq2xs_grid[512] = {Q4_IQ2XS_GRID};
[[maybe_unused]] static const uint64_t h_iq2s_grid[1024] = {Q4_IQ2S_GRID};
[[maybe_unused]] static const uint32_t h_iq3s_grid[512] = {Q4_IQ3S_GRID};
[[maybe_unused]] static const uint64_t h_iq1s_grid[2048] = {Q4_IQ1S_GRID};

#ifdef __CUDA_ARCH__
#define Q4_IQ_GRID(name, i) __ldg(d_##name + (i))
#else
#define Q4_IQ_GRID(name, i) h_##name[i]
#endif

__host__ __device__ constexpr bool is_type(uint32_t q) {
    return q == QUANT_IQ2_XXS || q == QUANT_IQ2_XS || q == QUANT_IQ2_S || q == QUANT_IQ3_S || q == QUANT_IQ1_M;
}

__host__ __device__ constexpr int block_bytes(uint32_t q) {
    return q == QUANT_IQ2_XXS ? 66 : q == QUANT_IQ2_XS ? 74 : q == QUANT_IQ2_S ? 82 : q == QUANT_IQ3_S ? 110
         : q == QUANT_IQ1_M ? 56 : 0;
}

__host__ __device__ __forceinline__ float half_bits_to_float(uint16_t bits) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = uint32_t(bits >> 15) << 31;
    uint32_t exp = (bits >> 10) & 31u, man = bits & 1023u, out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {   // subnormal: normalise
            exp = 113;
            while (!(man & 1024u)) { man <<= 1; --exp; }
            out = sign | (exp << 23) | ((man & 1023u) << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &out, sizeof f);
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t u16_at(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8); }

__host__ __device__ __forceinline__ uint32_t u32_at(const uint8_t* p) { return u16_at(p) | (u16_at(p + 2) << 16); }

// ggml's ksigns_iq2xs: seven sign bits and an eighth that makes the count even.
__host__ __device__ __forceinline__ uint32_t signs8(uint32_t s7) {
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s7 | ((p & 1u) << 7);
}

__host__ __device__ __forceinline__ uint32_t grid_byte(uint64_t g, int j) { return uint32_t(g >> (8 * j)) & 0xFFu; }

// Weight `loc` (0..255) of the block at `blk`.
template <uint32_t Q>
__host__ __device__ __forceinline__ float value(const uint8_t* blk, int loc) {
    const int ib32 = loc >> 5, l = (loc >> 3) & 3, j = loc & 7;
    if constexpr (Q == QUANT_IQ2_XXS) {
        // d, then per 32: 4 grid bytes and a u32 of 4 x 7 sign bits and a 4-bit scale
        const uint8_t* q = blk + 2 + 8 * ib32;
        const uint32_t aux = u32_at(q + 4);
        const float db = half_bits_to_float(u16_at(blk)) * (0.5f + float(aux >> 28)) * 0.25f;
        const uint32_t signs = signs8((aux >> (7 * l)) & 127u);
        const float w = float(grid_byte(Q4_IQ_GRID(iq2xxs_grid, q[l]), j));
        return db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if constexpr (Q == QUANT_IQ2_XS) {
        // d, 32 u16 (9-bit grid index, 7 sign bits), 8 scale bytes (two 4-bit scales a 32)
        const uint32_t q = u16_at(blk + 2 + 2 * (4 * ib32 + l));
        const uint32_t sc = (blk[66 + ib32] >> (4 * (l >> 1))) & 15u;
        const float db = half_bits_to_float(u16_at(blk)) * (0.5f + float(sc)) * 0.25f;
        const uint32_t signs = signs8(q >> 9);
        const float w = float(grid_byte(Q4_IQ_GRID(iq2xs_grid, q & 511u), j));
        return db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if constexpr (Q == QUANT_IQ2_S) {
        // d, 32 grid low bytes, 32 sign bytes, 8 qh (2 high bits a 8), 8 scale bytes
        const uint32_t idx = blk[2 + 4 * ib32 + l] | ((uint32_t(blk[66 + ib32]) << (8 - 2 * l)) & 0x300u);
        const uint32_t signs = blk[34 + 4 * ib32 + l];
        const uint32_t sc = (blk[74 + ib32] >> (4 * (l >> 1))) & 15u;
        const float db = half_bits_to_float(u16_at(blk)) * (0.5f + float(sc)) * 0.25f;
        const float w = float(grid_byte(Q4_IQ_GRID(iq2s_grid, idx), j));
        return db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if constexpr (Q == QUANT_IQ3_S) {
        // d, 64 grid low bytes, 8 qh (1 high bit a 4), 32 sign bytes, 4 scale bytes (two 4-bit scales a 64)
        const int h = j >> 2;
        const uint32_t idx = blk[2 + 8 * ib32 + 2 * l + h] | ((uint32_t(blk[66 + ib32]) << (8 - 2 * l - h)) & 256u);
        const uint32_t signs = blk[74 + 4 * ib32 + l];
        const uint32_t sc = (blk[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15u;
        const float db = half_bits_to_float(u16_at(blk)) * float(1u + 2u * sc);
        const float w = float((Q4_IQ_GRID(iq3s_grid, idx) >> (8 * (j & 3))) & 0xFFu);
        return db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else {
        static_assert(Q == QUANT_IQ1_M);
        // 32 grid low bytes, 16 qh (3 high bits + delta sign a 8), 8 scale bytes (3-bit scales; the block's FP16
        // d in their top nibbles)
        const uint8_t* sc = blk + 48;
        const uint32_t s0 = u16_at(sc), s1 = u16_at(sc + 2), s2 = u16_at(sc + 4), s3 = u16_at(sc + 6);
        const float d = half_bits_to_float(uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) |
                                                    (s3 & 0xF000u)));
        const uint32_t s = u16_at(sc + 2 * (ib32 >> 1));
        const float dl = d * float(2u * ((s >> (6 * (ib32 & 1) + 3 * (l >> 1))) & 7u) + 1u);
        const uint32_t qh = blk[32 + 2 * ib32 + (l >> 1)];
        const uint32_t idx = blk[4 * ib32 + l] | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
        const float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const float g = float(int8_t(grid_byte(Q4_IQ_GRID(iq1s_grid, idx), j)));
        return dl * (g + delta);
    }
}

}  // namespace qwen4::iq_lowbit
