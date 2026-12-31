#pragma once

// One weight of a 256-weight block of the low-bit IQ formats that RCO mixes into GSQ-RCO GGUFs: IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_S and IQ1_M. Each decoder gives the same float as ggml's dequantize_row_* (ggml-quants.c) for that
// position. Blocks are only 2-byte aligned (IQ1_M 1-byte), so every multi-byte field is assembled from bytes.

#include <cstdint>
#include <cstring>

#ifdef TINTERO_SYCL
#ifdef __SYCL_DEVICE_ONLY__
#include <sycl/sycl.hpp>
#endif
#define Q4_INLINE inline
#define Q4_HD
#else
#include <cuda_fp16.h>
#define Q4_INLINE __host__ __device__ __forceinline__
#define Q4_HD __host__ __device__
#endif

#include "device_arch.cuh"
#include "iq_lowbit_tables.h"
#include "weights.hpp"

namespace qwen4::iq_lowbit {

#ifndef TINTERO_SYCL
static __device__ __constant__ int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ int32_t pack_iq4nl_4(uint32_t q) {
#if defined(__CUDA_ARCH__)
    // Pack the low nibbles as four byte selectors. Each permutation
    // addresses half of kIQ4NLValues, with bit 3 selecting the half.
    const uint32_t pairs = (q & 0x000f000fu) | ((q >> 4) & 0x00f000f0u);
    const uint32_t idx = (pairs & 255u) | (pairs >> 8);
    const uint32_t lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, idx);
    const uint32_t hi = __byte_perm(0x26190d01u, 0x71594535u, idx);
    const uint32_t mask = ((q >> 3) & 0x01010101u) * 255u;
    return static_cast<int32_t>((lo & ~mask) | (hi & mask));
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    // RDNA 3/4 v_perm_b32 takes 4 byte selectors directly (bytes 0..3 from src1, 4..7 from src0).
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    const uint32_t mask = ((q >> 3) & 0x01010101u) * 255u;
    return static_cast<int32_t>((lo & ~mask) | (hi & mask));
#else
    uint32_t r = static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[q & 15u]));
    r |= static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[(q >> 8) & 15u])) << 8;
    r |= static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[(q >> 16) & 15u])) << 16;
    r |= static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[(q >> 24) & 15u])) << 24;
    return static_cast<int32_t>(r);
#endif
}

static __device__ const uint64_t d_iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
static __device__ const uint64_t d_iq2xs_grid[512] = {Q4_IQ2XS_GRID};
static __device__ const uint64_t d_iq2s_grid[1024] = {Q4_IQ2S_GRID};
static __device__ const uint32_t d_iq3s_grid[512] = {Q4_IQ3S_GRID};
static __device__ const uint64_t d_iq1s_grid[2048] = {Q4_IQ1S_GRID};
#endif
[[maybe_unused]] static constexpr uint64_t h_iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
[[maybe_unused]] static constexpr uint64_t h_iq2xs_grid[512] = {Q4_IQ2XS_GRID};
[[maybe_unused]] static constexpr uint64_t h_iq2s_grid[1024] = {Q4_IQ2S_GRID};
[[maybe_unused]] static constexpr uint32_t h_iq3s_grid[512] = {Q4_IQ3S_GRID};
[[maybe_unused]] static constexpr uint64_t h_iq1s_grid[2048] = {Q4_IQ1S_GRID};

#if QWEN4_DEVICE_PASS
#define Q4_IQ_GRID(name, i) __ldg(d_##name + (i))
#else
#define Q4_IQ_GRID(name, i) h_##name[i]
#endif

Q4_HD constexpr bool is_type(uint32_t q) {
    return q == QUANT_IQ2_XXS || q == QUANT_IQ2_XS || q == QUANT_IQ2_S || q == QUANT_IQ3_S || q == QUANT_IQ1_M;
}

Q4_HD constexpr int block_bytes(uint32_t q) {
    return q == QUANT_IQ2_XXS ? 66 : q == QUANT_IQ2_XS ? 74 : q == QUANT_IQ2_S ? 82 : q == QUANT_IQ3_S ? 110
         : q == QUANT_IQ1_M ? 56 : 0;
}

Q4_INLINE float half_bits_to_float(uint16_t bits) {
#if QWEN4_DEVICE_PASS
    return __half2float(__ushort_as_half(bits));
#elif defined(TINTERO_SYCL) && defined(__SYCL_DEVICE_ONLY__)
    // Let the SYCL compiler lower the binary16 conversion directly. Keep
    // the scalar reference independent of the device implementation.
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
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

Q4_INLINE uint32_t u16_at(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8); }

Q4_INLINE uint32_t u32_at(const uint8_t* p) { return u16_at(p) | (u16_at(p + 2) << 16); }

// ggml's ksigns_iq2xs: seven sign bits and an eighth that makes the count even.
Q4_INLINE uint32_t signs8(uint32_t s7) {
#if QWEN4_DEVICE_PASS
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
#else
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s7 | ((p & 1u) << 7);
#endif
}

Q4_INLINE uint32_t grid_byte(uint64_t g, int j) { return uint32_t(g >> (8 * j)) & 0xFFu; }

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ uint32_t ld_u16_aligned2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float ld_half_aligned2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

// Pack 4 non-zero unsigned grid bytes (in [1..127]) with 4 sign bits into 4 signed int8 bytes (for __dp4a).
template <bool Permute = false>
__device__ __forceinline__ int32_t sign_u8x4_i8(uint32_t g, uint32_t s4) {
#if QWEN4_DEVICE_RDNA4_WMMA || defined(__gfx1100__)
    if constexpr (Permute) {
        // With nonzero grid bytes, subtracting from four packed copies
        // of 256 gives the bytewise negatives. Bit 2 selects the sign.
        const uint32_t sel = (((s4 & 15u) * 0x00810204u) & 0x04040404u) | 0x03020100u;
        return __builtin_amdgcn_perm(0x01010100u - g, g, sel);
    }
#endif
    const uint32_t m = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int32_t>((g ^ (m * 0xFFu)) + m);
}

#if QWEN4_DEVICE_RDNA4_WMMA
struct Iq3SGroup {
    int32_t w[8];
    float scale;
};

// One lane stages 32 IQ3_S weights for the WMMA tile. The 110-byte
// blocks guarantee only two-byte alignment for the grid indices.
__device__ __forceinline__ Iq3SGroup decode32_iq3_s(const uint8_t* blk, int ib32) {
    Iq3SGroup g{};
    const uint32_t sc = (blk[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15u;
    g.scale = ld_half_aligned2(blk) * float(1u + 2u * sc);
    const uint32_t qh = blk[66 + ib32];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t pair = ld_u16_aligned2(blk + 2 + 8 * ib32 + (j & ~1));
        const uint32_t idx = ((pair >> (8 * (j & 1))) & 255u) | ((qh << (8 - j)) & 256u);
        const uint32_t signs = blk[74 + 4 * ib32 + j / 2] >> (4 * (j & 1));
        const uint32_t v = __ldg(d_iq3s_grid + idx);
        g.w[j] = sign_u8x4_i8<true>(v, signs);
    }
    return g;
}
#endif

// Unpack 4 non-zero unsigned grid bytes (in [1..127]) with 4 sign bits into 4 signed floats.
template <bool Permute = false>
__device__ __forceinline__ void unpack_u8x4_signed_f32(uint32_t g, uint32_t s4, float w[4]) {
    const int32_t sg = sign_u8x4_i8<Permute>(g, s4);
    w[0] = static_cast<float>(static_cast<int8_t>(sg));
    w[1] = static_cast<float>(static_cast<int8_t>(sg >> 8));
    w[2] = static_cast<float>(static_cast<int8_t>(sg >> 16));
    w[3] = static_cast<float>(static_cast<int8_t>(sg >> 24));
}

__device__ __forceinline__ void unpack_i8x4_delta_f32(uint32_t g, float delta, float w[4]) {
    w[0] = static_cast<float>(static_cast<int8_t>(g)) + delta;
    w[1] = static_cast<float>(static_cast<int8_t>(g >> 8)) + delta;
    w[2] = static_cast<float>(static_cast<int8_t>(g >> 16)) + delta;
    w[3] = static_cast<float>(static_cast<int8_t>(g >> 24)) + delta;
}

__device__ __forceinline__ void store_half2_4(float db, const float w[4], uint32_t* dst) {
    const __half2 h0 = __floats2half2_rn(db * w[0], db * w[1]);
    const __half2 h1 = __floats2half2_rn(db * w[2], db * w[3]);
    memcpy(dst + 0, &h0, 4);
    memcpy(dst + 1, &h1, 4);
}

// Decode one 8-weight group `g8` (0..31) of the 256-weight block at `blk` into scale `db`, two packed int8x4
// words (`w0`, `w1`) for __dp4a, and `delta` (non-zero only for IQ1_M, where weight j is db * (int8(w) + delta)).
// Caller's block pointers must be 2-byte aligned for IQ2_* and IQ3_S; IQ1_M is 1-byte safe.
template <uint32_t Q, bool Permute = false>
__device__ __forceinline__ void decode8_i8(const uint8_t* __restrict__ blk, int g8,
                                           float& db, int32_t& w0, int32_t& w1, float& delta) {
    const int ib32 = g8 >> 2, l = g8 & 3;
    if constexpr (Q == QUANT_IQ2_XXS) {
        const float d = ld_half_aligned2(blk);
        const uint8_t* q = blk + 2 + 8 * ib32;
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(q + 4);
        const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
        db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint32_t signs = signs8((aux >> (7 * l)) & 127u);
        const uint64_t g = __ldg(d_iq2xxs_grid + q[l]);
        w0 = sign_u8x4_i8<Permute>(static_cast<uint32_t>(g), signs);
        w1 = sign_u8x4_i8<Permute>(static_cast<uint32_t>(g >> 32), signs >> 4);
        delta = 0.0f;
    } else if constexpr (Q == QUANT_IQ2_XS) {
        const float d = ld_half_aligned2(blk);
        const uint32_t q = ld_u16_aligned2(blk + 2 + 2 * g8);
        const uint32_t sc = (blk[66 + ib32] >> (4 * (l >> 1))) & 15u;
        db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint32_t signs = signs8(q >> 9);
        const uint64_t g = __ldg(d_iq2xs_grid + (q & 511u));
        w0 = sign_u8x4_i8<Permute>(static_cast<uint32_t>(g), signs);
        w1 = sign_u8x4_i8<Permute>(static_cast<uint32_t>(g >> 32), signs >> 4);
        delta = 0.0f;
    } else if constexpr (Q == QUANT_IQ2_S) {
        const float d = ld_half_aligned2(blk);
        const uint32_t idx = uint32_t(blk[2 + g8]) | ((uint32_t(blk[66 + ib32]) << (8 - 2 * l)) & 0x300u);
        const uint32_t signs = blk[34 + g8];
        const uint32_t sc = (blk[74 + ib32] >> (4 * (l >> 1))) & 15u;
        db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint64_t g = __ldg(d_iq2s_grid + idx);
        w0 = sign_u8x4_i8<Permute>(static_cast<uint32_t>(g), signs);
        w1 = sign_u8x4_i8<Permute>(static_cast<uint32_t>(g >> 32), signs >> 4);
        delta = 0.0f;
    } else if constexpr (Q == QUANT_IQ3_S) {
        const float d = ld_half_aligned2(blk);
        const uint32_t qp = ld_u16_aligned2(blk + 2 + 2 * g8);
        const uint32_t qh = blk[66 + ib32];
        const uint32_t idx0 = (qp & 0xFFu) | ((qh << (8 - 2 * l)) & 256u);
        const uint32_t idx1 = (qp >> 8) | ((qh << (7 - 2 * l)) & 256u);
        const uint32_t signs = blk[74 + g8];
        const uint32_t sc = (blk[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15u;
        db = d * static_cast<float>(1u + 2u * sc);
        const uint32_t g0 = __ldg(d_iq3s_grid + idx0);
        const uint32_t g1 = __ldg(d_iq3s_grid + idx1);
        w0 = sign_u8x4_i8<Permute>(g0, signs);
        w1 = sign_u8x4_i8<Permute>(g1, signs >> 4);
        delta = 0.0f;
    } else {
        static_assert(Q == QUANT_IQ1_M);
        const uint8_t* sc = blk + 48;
        const uint16_t d_bits = uint16_t((uint32_t(sc[1]) >> 4) | (uint32_t(sc[3]) & 0xF0u) |
                                         ((uint32_t(sc[5]) & 0xF0u) << 4) | ((uint32_t(sc[7]) & 0xF0u) << 8));
        const float d = half_bits_to_float(d_bits);
        const uint32_t s = u16_at(sc + 2 * (ib32 >> 1));
        db = d * static_cast<float>(2u * ((s >> (6 * (ib32 & 1) + 3 * (l >> 1))) & 7u) + 1u);
        const uint32_t qh = blk[32 + (g8 >> 1)];
        const uint32_t idx = uint32_t(blk[g8]) | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
        delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const uint64_t g = __ldg(d_iq1s_grid + idx);
        w0 = static_cast<int32_t>(static_cast<uint32_t>(g));
        w1 = static_cast<int32_t>(static_cast<uint32_t>(g >> 32));
    }
}

// Decode one 8-weight group `g8` (0..31) of the 256-weight block at `blk` into scale `db` and 8 signed weights `w`.
template <uint32_t Q, bool Permute = false>
__device__ __forceinline__ void decode8(const uint8_t* __restrict__ blk, int g8, float& db, float w[8]) {
    int32_t w0, w1;
    float delta;
    decode8_i8<Q, Permute>(blk, g8, db, w0, w1, delta);
    if constexpr (Q == QUANT_IQ1_M) {
        unpack_i8x4_delta_f32(static_cast<uint32_t>(w0), delta, w);
        unpack_i8x4_delta_f32(static_cast<uint32_t>(w1), delta, w + 4);
    } else {
        w[0] = static_cast<float>(static_cast<int8_t>(w0));
        w[1] = static_cast<float>(static_cast<int8_t>(w0 >> 8));
        w[2] = static_cast<float>(static_cast<int8_t>(w0 >> 16));
        w[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24));
        w[4] = static_cast<float>(static_cast<int8_t>(w1));
        w[5] = static_cast<float>(static_cast<int8_t>(w1 >> 8));
        w[6] = static_cast<float>(static_cast<int8_t>(w1 >> 16));
        w[7] = static_cast<float>(static_cast<int8_t>(w1 >> 24));
    }
}

// Unpack 16 consecutive weights starting at `k` (multiple of 16) as packed FP16 into `out` (4-byte aligned).
template <uint32_t Q>
__device__ __forceinline__ void unpack16(const uint8_t* __restrict__ row, int k, __half* __restrict__ out) {
    const uint8_t* blk = row + size_t(k >> 8) * block_bytes(Q);
    const int loc = k & 255;
    const int ib32 = loc >> 5, l0 = (loc >> 3) & 3, g8_0 = loc >> 3;
    uint32_t* dst = reinterpret_cast<uint32_t*>(out);
    float w[4];
    if constexpr (Q == QUANT_IQ2_XXS) {
        const float d = ld_half_aligned2(blk);
        const uint8_t* q = blk + 2 + 8 * ib32;
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(q + 4);
        const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint32_t s0 = signs8((aux >> (7 * l0)) & 127u);
        const uint32_t s1 = signs8((aux >> (7 * (l0 + 1))) & 127u);
        const uint64_t g0 = __ldg(d_iq2xxs_grid + q[l0]);
        const uint64_t g1 = __ldg(d_iq2xxs_grid + q[l0 + 1]);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g0), s0, w);
        store_half2_4(db, w, dst + 0);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g0 >> 32), s0 >> 4, w);
        store_half2_4(db, w, dst + 2);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g1), s1, w);
        store_half2_4(db, w, dst + 4);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g1 >> 32), s1 >> 4, w);
        store_half2_4(db, w, dst + 6);
    } else if constexpr (Q == QUANT_IQ2_XS) {
        const float d = ld_half_aligned2(blk);
        const uint32_t sc = (blk[66 + ib32] >> (4 * (l0 >> 1))) & 15u;
        const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint32_t q0 = ld_u16_aligned2(blk + 2 + 2 * g8_0);
        const uint32_t q1 = ld_u16_aligned2(blk + 2 + 2 * (g8_0 + 1));
        const uint32_t s0 = signs8(q0 >> 9);
        const uint32_t s1 = signs8(q1 >> 9);
        const uint64_t g0 = __ldg(d_iq2xs_grid + (q0 & 511u));
        const uint64_t g1 = __ldg(d_iq2xs_grid + (q1 & 511u));
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g0), s0, w);
        store_half2_4(db, w, dst + 0);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g0 >> 32), s0 >> 4, w);
        store_half2_4(db, w, dst + 2);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g1), s1, w);
        store_half2_4(db, w, dst + 4);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g1 >> 32), s1 >> 4, w);
        store_half2_4(db, w, dst + 6);
    } else if constexpr (Q == QUANT_IQ2_S) {
        const float d = ld_half_aligned2(blk);
        const uint32_t sc = (blk[74 + ib32] >> (4 * (l0 >> 1))) & 15u;
        const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint32_t qh = blk[66 + ib32];
        const uint32_t qs = ld_u16_aligned2(blk + 2 + g8_0);
        const uint32_t sg = ld_u16_aligned2(blk + 34 + g8_0);
        const uint32_t idx0 = (qs & 0xFFu) | ((qh << (8 - 2 * l0)) & 0x300u);
        const uint32_t idx1 = (qs >> 8) | ((qh << (6 - 2 * l0)) & 0x300u);
        const uint64_t g0 = __ldg(d_iq2s_grid + idx0);
        const uint64_t g1 = __ldg(d_iq2s_grid + idx1);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g0), sg, w);
        store_half2_4(db, w, dst + 0);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g0 >> 32), sg >> 4, w);
        store_half2_4(db, w, dst + 2);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g1), sg >> 8, w);
        store_half2_4(db, w, dst + 4);
        unpack_u8x4_signed_f32(static_cast<uint32_t>(g1 >> 32), sg >> 12, w);
        store_half2_4(db, w, dst + 6);
    } else if constexpr (Q == QUANT_IQ3_S) {
        const float d = ld_half_aligned2(blk);
        const uint32_t sc = (blk[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15u;
        const float db = d * static_cast<float>(1u + 2u * sc);
        const uint32_t qh = blk[66 + ib32];
        const uint32_t qp0 = ld_u16_aligned2(blk + 2 + 2 * g8_0);
        const uint32_t qp1 = ld_u16_aligned2(blk + 2 + 2 * (g8_0 + 1));
        const uint32_t sg = ld_u16_aligned2(blk + 74 + g8_0);
        const uint32_t g00 = __ldg(d_iq3s_grid + ((qp0 & 0xFFu) | ((qh << (8 - 2 * l0)) & 256u)));
        const uint32_t g01 = __ldg(d_iq3s_grid + ((qp0 >> 8) | ((qh << (7 - 2 * l0)) & 256u)));
        const uint32_t g10 = __ldg(d_iq3s_grid + ((qp1 & 0xFFu) | ((qh << (6 - 2 * l0)) & 256u)));
        const uint32_t g11 = __ldg(d_iq3s_grid + ((qp1 >> 8) | ((qh << (5 - 2 * l0)) & 256u)));
        unpack_u8x4_signed_f32(g00, sg, w);
        store_half2_4(db, w, dst + 0);
        unpack_u8x4_signed_f32(g01, sg >> 4, w);
        store_half2_4(db, w, dst + 2);
        unpack_u8x4_signed_f32(g10, sg >> 8, w);
        store_half2_4(db, w, dst + 4);
        unpack_u8x4_signed_f32(g11, sg >> 12, w);
        store_half2_4(db, w, dst + 6);
    } else {
        static_assert(Q == QUANT_IQ1_M);
        const uint8_t* sc = blk + 48;
        const uint16_t d_bits = uint16_t((uint32_t(sc[1]) >> 4) | (uint32_t(sc[3]) & 0xF0u) |
                                         ((uint32_t(sc[5]) & 0xF0u) << 4) | ((uint32_t(sc[7]) & 0xF0u) << 8));
        const float d = half_bits_to_float(d_bits);
        const uint32_t s = u16_at(sc + 2 * (ib32 >> 1));
        const float dl = d * static_cast<float>(2u * ((s >> (6 * (ib32 & 1) + 3 * (l0 >> 1))) & 7u) + 1u);
        const uint32_t qh = blk[32 + (g8_0 >> 1)];
        const uint32_t idx0 = uint32_t(blk[g8_0]) | ((qh << 8) & 0x700u);
        const uint32_t idx1 = uint32_t(blk[g8_0 + 1]) | ((qh << 4) & 0x700u);
        const float delta0 = (qh & 0x08u) ? -0.125f : 0.125f;
        const float delta1 = (qh & 0x80u) ? -0.125f : 0.125f;
        const uint64_t g0 = __ldg(d_iq1s_grid + idx0);
        const uint64_t g1 = __ldg(d_iq1s_grid + idx1);
        unpack_i8x4_delta_f32(static_cast<uint32_t>(g0), delta0, w);
        store_half2_4(dl, w, dst + 0);
        unpack_i8x4_delta_f32(static_cast<uint32_t>(g0 >> 32), delta0, w);
        store_half2_4(dl, w, dst + 2);
        unpack_i8x4_delta_f32(static_cast<uint32_t>(g1), delta1, w);
        store_half2_4(dl, w, dst + 4);
        unpack_i8x4_delta_f32(static_cast<uint32_t>(g1 >> 32), delta1, w);
        store_half2_4(dl, w, dst + 6);
    }
}

#endif

// Weight `loc` (0..255) of the block at `blk`.
template <uint32_t Q>
Q4_INLINE float value(const uint8_t* blk, int loc) {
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

#undef Q4_INLINE
#undef Q4_HD
