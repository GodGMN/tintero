// Host (AVX2 + FMA) evaluation of routed MoE experts from GGUF blocks. See cpu_experts.hpp.
#include "cpu_experts.hpp"
#include "../ik2/ik2_iq_tables.h"
#include "iq_lowbit_tables.h"

#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <cstdlib>
#if defined(__linux__)
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <set>
#endif

namespace qwen4::cpu {
namespace {

enum : uint32_t {
    T_Q2_K = 10,
    T_Q3_K = 11,
    T_Q4_K = 12,
    T_Q5_K = 13,
    T_Q6_K = 14,
    T_IQ2_XXS = 16,
    T_IQ2_XS = 17,
    T_IQ3_XXS = 18,
    T_IQ3_S = 21,
    T_IQ2_S = 22,
    T_IQ4_XS = 23,
    T_IQ1_M = 29,
};

alignas(64) static constexpr uint64_t kIQ2XXSGrid[256] = {Q4_IQ2XXS_GRID};
alignas(64) static constexpr uint64_t kIQ2XSGrid[512] = {Q4_IQ2XS_GRID};
alignas(64) static constexpr uint64_t kIQ2SGrid[1024] = {Q4_IQ2S_GRID};
alignas(64) static constexpr uint32_t kIQ3XXSGrid[256] = {IK2_IQ3XXS_GRID};
alignas(64) static constexpr uint32_t kIQ3SGrid[512] = {Q4_IQ3S_GRID};
alignas(64) static constexpr uint64_t kIQ1SGrid[2048] = {Q4_IQ1S_GRID};

inline float half_bits(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

inline float half_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return half_bits(h);
}

inline uint32_t u16_at(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8); }

inline int block_bytes(uint32_t type) {
    switch (type) {
        case T_Q2_K: return 84;
        case T_Q3_K: return 110;
        case T_Q4_K: return 144;
        case T_Q5_K: return 176;
        case T_Q6_K: return 210;
        case T_IQ2_XXS: return 66;
        case T_IQ2_XS: return 74;
        case T_IQ3_XXS: return 98;
        case T_IQ3_S: return 110;
        case T_IQ2_S: return 82;
        case T_IQ4_XS: return 136;
        case T_IQ1_M: return 56;
        default: return 0;
    }
}

struct Sub {
    __m256i q;
    float a0, a1, b0, b1;
};

struct BlockHead {
    float d = 0.0f, dmin = 0.0f;
};

inline BlockHead head_of(uint32_t type, const uint8_t* blk) {
    switch (type) {
        case T_Q2_K: return {half_at(blk + 80), half_at(blk + 82)};
        case T_Q3_K: return {half_at(blk + 108), 0.0f};
        case T_Q4_K:
        case T_Q5_K: return {half_at(blk), half_at(blk + 2)};
        case T_Q6_K: return {half_at(blk + 208), 0.0f};
        case T_IQ1_M: {
            const uint8_t* sc = blk + 48;
            const uint16_t d_bits = uint16_t((uint32_t(sc[1]) >> 4) | (uint32_t(sc[3]) & 0xF0u) |
                                             ((uint32_t(sc[5]) & 0xF0u) << 4) | ((uint32_t(sc[7]) & 0xF0u) << 8));
            return {half_bits(d_bits), 0.0f};
        }
        default: return {half_at(blk), 0.0f};   // IQ4_XS, IQ3_XXS, IQ3_S, IQ2_*
    }
}

inline int q3k_scale(const uint8_t* scales, int is) {
    if (is < 4) return (scales[is] & 15) | ((scales[8 + is] & 3) << 4);
    if (is < 8) return (scales[is] & 15) | (((scales[8 + is - 4] >> 2) & 3) << 4);
    if (is < 12) return (scales[is - 8] >> 4) | (((scales[8 + is - 8] >> 4) & 3) << 4);
    return (scales[is - 8] >> 4) | (((scales[8 + is - 12] >> 6) & 3) << 4);
}

inline Sub sub_q2k(const uint8_t* blk, int g, BlockHead h) {
    const int n = g / 4, sub = g % 4;
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16 + 32 * n));
    if (sub > 0) v = _mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * sub));
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x03));
    const uint8_t sc0 = blk[2 * g], sc1 = blk[2 * g + 1];
    return {v, h.d * float(sc0 & 15), h.d * float(sc1 & 15), h.dmin * float(sc0 >> 4), h.dmin * float(sc1 >> 4)};
}

inline Sub sub_q3k(const uint8_t* blk, int g, BlockHead h) {
    const int n = g / 4, sub = g % 4;
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32 + 32 * n));
    if (sub > 0) v = _mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * sub));
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x03));
    const __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
    const __m256i bit = _mm256_set1_epi8(static_cast<char>(1 << g));
    const __m256i has = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bit), bit);
    // Unsigned q_u = q2 + (hbit ? 4 : 0) in [0..7], so signed q = q_u - 4.
    v = _mm256_or_si256(v, _mm256_and_si256(has, _mm256_set1_epi8(4)));
    const uint8_t* scales = blk + 96;
    const float a0 = h.d * float(q3k_scale(scales, 2 * g) - 32);
    const float a1 = h.d * float(q3k_scale(scales, 2 * g + 1) - 32);
    return {v, a0, a1, 4.0f * a0, 4.0f * a1};
}

inline Sub sub_q4k_q5k(const uint8_t* blk, int g, BlockHead h, bool q5) {
    const uint8_t* sc = blk + 4;
    int s, m;
    if (g < 4) {
        s = sc[g] & 63;
        m = sc[g + 4] & 63;
    } else {
        s = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
        m = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
    }
    const uint8_t* qs = blk + (q5 ? 48 : 16) + 32 * (g / 2);
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
    if (g & 1) v = _mm256_srli_epi16(v, 4);
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
    if (q5) {
        const __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
        const __m256i bit = _mm256_set1_epi8(static_cast<char>(1 << g));
        const __m256i has = _mm256_cmpeq_epi8(_mm256_and_si256(hb, bit), bit);
        v = _mm256_or_si256(v, _mm256_and_si256(has, _mm256_set1_epi8(16)));
    }
    const float ds = h.d * static_cast<float>(s);
    const float dm = h.dmin * static_cast<float>(m);
    return {v, ds, ds, dm, dm};
}

inline Sub sub_q6k(const uint8_t* blk, int g, BlockHead h) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64 * (g / 4) + 32 * (g % 2)));
    if ((g % 4) / 2) v = _mm256_srli_epi16(v, 4);
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
    __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + 32 * (g / 4)));
    hi = _mm256_srl_epi16(hi, _mm_cvtsi32_si128(2 * (g % 4)));
    hi = _mm256_and_si256(hi, _mm256_set1_epi8(0x03));
    v = _mm256_or_si256(v, _mm256_slli_epi16(hi, 4));
    v = _mm256_sub_epi8(v, _mm256_set1_epi8(32));
    const float a0 = h.d * static_cast<float>(static_cast<int8_t>(blk[192 + 2 * g]));
    const float a1 = h.d * static_cast<float>(static_cast<int8_t>(blk[192 + 2 * g + 1]));
    return {v, a0, a1, 0.0f, 0.0f};
}

inline Sub sub_iq4xs(const uint8_t* blk, int ib, BlockHead h) {
    alignas(16) static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                   1, 13, 25, 38, 53, 69, 89, 113};
    const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
    const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
    const float dl = h.d * static_cast<float>(ls - 32);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 16 * ib));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(kIQ4NL));
    const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(raw, mask));
    const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    return {_mm256_set_m128i(hi, lo), dl, dl, 0.0f, 0.0f};
}

inline __m256i expand_sign_bits32(uint32_t s32) {
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bits = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(s32)), shuf);
    const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bits), bits);
    return _mm256_or_si256(neg, _mm256_set1_epi8(1));
}

inline __m256i load_iq3xxs_mag_sgn(const uint8_t* blk, int ib32, BlockHead h, float& db, __m256i& sgn) {
    uint32_t aux;
    std::memcpy(&aux, blk + 66 + 4 * ib32, 4);
    db = h.d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    const uint8_t* gp = blk + 2 + 8 * ib32;
    const __m128i lo = _mm_setr_epi32(
        static_cast<int>(kIQ3XXSGrid[gp[0]]), static_cast<int>(kIQ3XXSGrid[gp[1]]),
        static_cast<int>(kIQ3XXSGrid[gp[2]]), static_cast<int>(kIQ3XXSGrid[gp[3]]));
    const __m128i hi = _mm_setr_epi32(
        static_cast<int>(kIQ3XXSGrid[gp[4]]), static_cast<int>(kIQ3XXSGrid[gp[5]]),
        static_cast<int>(kIQ3XXSGrid[gp[6]]), static_cast<int>(kIQ3XXSGrid[gp[7]]));
    uint32_t s32 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t s8 = s7 | (static_cast<uint32_t>(std::popcount(s7) & 1) << 7);
        s32 |= s8 << (8 * l);
    }
    sgn = expand_sign_bits32(s32);
    return _mm256_set_m128i(hi, lo);
}

inline __m256i load_iq3s_mag_sgn(const uint8_t* blk, int ib32, BlockHead h, float& db, __m256i& sgn) {
    const uint32_t sc = (blk[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15u;
    db = h.d * static_cast<float>(1u + 2u * sc);
    const uint8_t* gp = blk + 2 + 8 * ib32;
    const uint32_t qh = blk[66 + ib32];
    const __m128i lo = _mm_setr_epi32(
        static_cast<int>(kIQ3SGrid[gp[0] | ((qh & 1u) << 8)]),
        static_cast<int>(kIQ3SGrid[gp[1] | (((qh >> 1) & 1u) << 8)]),
        static_cast<int>(kIQ3SGrid[gp[2] | (((qh >> 2) & 1u) << 8)]),
        static_cast<int>(kIQ3SGrid[gp[3] | (((qh >> 3) & 1u) << 8)]));
    const __m128i hi = _mm_setr_epi32(
        static_cast<int>(kIQ3SGrid[gp[4] | (((qh >> 4) & 1u) << 8)]),
        static_cast<int>(kIQ3SGrid[gp[5] | (((qh >> 5) & 1u) << 8)]),
        static_cast<int>(kIQ3SGrid[gp[6] | (((qh >> 6) & 1u) << 8)]),
        static_cast<int>(kIQ3SGrid[gp[7] | (((qh >> 7) & 1u) << 8)]));
    uint32_t s32;
    std::memcpy(&s32, blk + 74 + 4 * ib32, 4);
    sgn = expand_sign_bits32(s32);
    return _mm256_set_m128i(hi, lo);
}

inline __m256i load_iq2xxs_mag_sgn(const uint8_t* blk, int ib32, BlockHead h, float& db, __m256i& sgn) {
    const uint8_t* q = blk + 2 + 8 * ib32;
    uint32_t aux;
    std::memcpy(&aux, q + 4, 4);
    db = h.d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    uint32_t s32 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t s8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
        s32 |= s8 << (8 * l);
    }
    sgn = expand_sign_bits32(s32);
    return _mm256_setr_epi64x(
        static_cast<long long>(kIQ2XXSGrid[q[0]]), static_cast<long long>(kIQ2XXSGrid[q[1]]),
        static_cast<long long>(kIQ2XXSGrid[q[2]]), static_cast<long long>(kIQ2XXSGrid[q[3]]));
}

inline __m256i load_iq2xs_mag_sgn(const uint8_t* blk, int ib32, BlockHead h, float& a0, float& a1, __m256i& sgn) {
    const uint8_t scb = blk[66 + ib32];
    a0 = h.d * (0.5f + static_cast<float>(scb & 15u)) * 0.25f;
    a1 = h.d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
    uint64_t g[4];
    uint32_t s32 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = u16_at(blk + 2 + 8 * ib32 + 2 * l);
        g[l] = kIQ2XSGrid[q & 511u];
        const uint32_t s7 = q >> 9;
        const uint32_t s8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
        s32 |= s8 << (8 * l);
    }
    sgn = expand_sign_bits32(s32);
    return _mm256_setr_epi64x(
        static_cast<long long>(g[0]), static_cast<long long>(g[1]),
        static_cast<long long>(g[2]), static_cast<long long>(g[3]));
}

inline __m256i load_iq2s_mag_sgn(const uint8_t* blk, int ib32, BlockHead h, float& a0, float& a1, __m256i& sgn) {
    const uint8_t scb = blk[74 + ib32];
    a0 = h.d * (0.5f + static_cast<float>(scb & 15u)) * 0.25f;
    a1 = h.d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
    const uint32_t qh = blk[66 + ib32];
    uint64_t g[4];
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = uint32_t(blk[2 + 4 * ib32 + l]) | (((qh >> (2 * l)) & 3u) << 8);
        g[l] = kIQ2SGrid[idx];
    }
    uint32_t s32;
    std::memcpy(&s32, blk + 34 + 4 * ib32, 4);
    sgn = expand_sign_bits32(s32);
    return _mm256_setr_epi64x(
        static_cast<long long>(g[0]), static_cast<long long>(g[1]),
        static_cast<long long>(g[2]), static_cast<long long>(g[3]));
}

inline __m256i load_iq1m_signed(const uint8_t* blk, int ib32, BlockHead h, float& a0, float& a1, float delta[4]) {
    const uint32_t s16 = u16_at(blk + 48 + 2 * (ib32 >> 1));
    a0 = h.d * static_cast<float>(2u * ((s16 >> (6 * (ib32 & 1))) & 7u) + 1u);
    a1 = h.d * static_cast<float>(2u * ((s16 >> (6 * (ib32 & 1) + 3)) & 7u) + 1u);
    uint64_t g[4];
    for (int l = 0; l < 4; ++l) {
        const int g8 = 4 * ib32 + l;
        const uint32_t qh = blk[32 + (g8 >> 1)];
        const uint32_t idx = uint32_t(blk[g8]) | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
        g[l] = kIQ1SGrid[idx];
        delta[l] = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    }
    return _mm256_setr_epi64x(
        static_cast<long long>(g[0]), static_cast<long long>(g[1]),
        static_cast<long long>(g[2]), static_cast<long long>(g[3]));
}

inline Sub sub_iq2xxs(const uint8_t* blk, int ib32, BlockHead h) {
    float db;
    __m256i sgn;
    const __m256i mag = load_iq2xxs_mag_sgn(blk, ib32, h, db, sgn);
    return {_mm256_sign_epi8(mag, sgn), db, db, 0.0f, 0.0f};
}

inline Sub sub_iq2xs(const uint8_t* blk, int ib32, BlockHead h) {
    float a0, a1;
    __m256i sgn;
    const __m256i mag = load_iq2xs_mag_sgn(blk, ib32, h, a0, a1, sgn);
    return {_mm256_sign_epi8(mag, sgn), a0, a1, 0.0f, 0.0f};
}

inline Sub sub_iq2s(const uint8_t* blk, int ib32, BlockHead h) {
    float a0, a1;
    __m256i sgn;
    const __m256i mag = load_iq2s_mag_sgn(blk, ib32, h, a0, a1, sgn);
    return {_mm256_sign_epi8(mag, sgn), a0, a1, 0.0f, 0.0f};
}

inline Sub sub_iq3xxs(const uint8_t* blk, int ib32, BlockHead h) {
    float db;
    __m256i sgn;
    const __m256i mag = load_iq3xxs_mag_sgn(blk, ib32, h, db, sgn);
    return {_mm256_sign_epi8(mag, sgn), db, db, 0.0f, 0.0f};
}

inline Sub sub_iq3s(const uint8_t* blk, int ib32, BlockHead h) {
    float db;
    __m256i sgn;
    const __m256i mag = load_iq3s_mag_sgn(blk, ib32, h, db, sgn);
    return {_mm256_sign_epi8(mag, sgn), db, db, 0.0f, 0.0f};
}

inline Sub sub_of(uint32_t type, const uint8_t* blk, int g, BlockHead h) {
    switch (type) {
        case T_Q2_K: return sub_q2k(blk, g, h);
        case T_Q3_K: return sub_q3k(blk, g, h);
        case T_Q4_K: return sub_q4k_q5k(blk, g, h, false);
        case T_Q5_K: return sub_q4k_q5k(blk, g, h, true);
        case T_Q6_K: return sub_q6k(blk, g, h);
        case T_IQ2_XXS: return sub_iq2xxs(blk, g, h);
        case T_IQ2_XS: return sub_iq2xs(blk, g, h);
        case T_IQ2_S: return sub_iq2s(blk, g, h);
        case T_IQ3_XXS: return sub_iq3xxs(blk, g, h);
        case T_IQ3_S: return sub_iq3s(blk, g, h);
        default: return sub_iq4xs(blk, g, h);
    }
}

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline __m256 bytes8_to_ps(__m128i b) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)); }

template <uint32_t TYPE>
void matvec_rows_t(const uint8_t* w, size_t rb, int K, int r0, int r1,
                   const float* const* x, const float* const* xsum32, int nt, float* const* y) {
    const int nb = K / 256;
    const int bb = block_bytes(TYPE);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + size_t(r) * rb;
        __m256 acc[kMaxTokens];
        float off[kMaxTokens];
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_setzero_ps();
            off[t] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + size_t(b) * bb;
            const BlockHead h = head_of(TYPE, blk);
            for (int g = 0; g < 8; ++g) {
                const int k0 = b * 256 + g * 32;
                if constexpr (TYPE == T_IQ1_M) {
                    float a0, a1, delta[4];
                    const __m256i qs = load_iq1m_signed(blk, g, h, a0, a1, delta);
                    const __m128i lo = _mm256_castsi256_si128(qs);
                    const __m128i hi = _mm256_extracti128_si256(qs, 1);
                    const __m256 q0 = _mm256_add_ps(bytes8_to_ps(lo), _mm256_set1_ps(delta[0]));
                    const __m256 q1 = _mm256_add_ps(bytes8_to_ps(_mm_srli_si128(lo, 8)), _mm256_set1_ps(delta[1]));
                    const __m256 q2 = _mm256_add_ps(bytes8_to_ps(hi), _mm256_set1_ps(delta[2]));
                    const __m256 q3 = _mm256_add_ps(bytes8_to_ps(_mm_srli_si128(hi, 8)), _mm256_set1_ps(delta[3]));
                    const __m256 va0 = _mm256_set1_ps(a0), va1 = _mm256_set1_ps(a1);
                    for (int t = 0; t < nt; ++t) {
                        const float* xp = x[t] + k0;
                        __m256 s0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp + 8), _mm256_mul_ps(q0, _mm256_loadu_ps(xp)));
                        __m256 s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp + 24), _mm256_mul_ps(q2, _mm256_loadu_ps(xp + 16)));
                        acc[t] = _mm256_fmadd_ps(va0, s0, acc[t]);
                        acc[t] = _mm256_fmadd_ps(va1, s1, acc[t]);
                    }
                    continue;
                }
                const Sub s = sub_of(TYPE, blk, g, h);
                const __m128i lo = _mm256_castsi256_si128(s.q);
                const __m128i hi = _mm256_extracti128_si256(s.q, 1);
                const __m256 q0 = bytes8_to_ps(lo);
                const __m256 q1 = bytes8_to_ps(_mm_srli_si128(lo, 8));
                const __m256 q2 = bytes8_to_ps(hi);
                const __m256 q3 = bytes8_to_ps(_mm_srli_si128(hi, 8));
                const __m256 a0 = _mm256_set1_ps(s.a0);
                const __m256 a1 = _mm256_set1_ps(s.a1);
                for (int t = 0; t < nt; ++t) {
                    const float* xp = x[t] + k0;
                    const __m256 x0 = _mm256_loadu_ps(xp);
                    const __m256 x1 = _mm256_loadu_ps(xp + 8);
                    const __m256 x2 = _mm256_loadu_ps(xp + 16);
                    const __m256 x3 = _mm256_loadu_ps(xp + 24);
                    __m256 s0 = _mm256_mul_ps(q0, x0);
                    s0 = _mm256_fmadd_ps(q1, x1, s0);
                    __m256 s1 = _mm256_mul_ps(q2, x2);
                    s1 = _mm256_fmadd_ps(q3, x3, s1);
                    acc[t] = _mm256_fmadd_ps(a0, s0, acc[t]);
                    acc[t] = _mm256_fmadd_ps(a1, s1, acc[t]);
                    if constexpr (TYPE == T_Q4_K || TYPE == T_Q5_K) {
                        off[t] += s.b0 * xsum32[t][k0 >> 5];
                    } else if constexpr (TYPE == T_Q2_K || TYPE == T_Q3_K) {
                        off[t] += s.b0 * hsum(_mm256_add_ps(x0, x1)) + s.b1 * hsum(_mm256_add_ps(x2, x3));
                    }
                }
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = hsum(acc[t]) - off[t];
    }
}

// Worker threads that stay awake between calls. A decode step calls run_layer once per MoE layer with
// about 0.3 ms of GPU work in between: threads that sleep in that gap (an OpenMP team with the default
// wait policy) cost more to wake than the experts cost to compute. Workers here spin for `spin_us`
// after the last call and only then block.
// Return one logical CPU id per distinct physical core (sorted ascending).
static std::vector<int> physical_core_cpus() {
    std::vector<int> out;
#if defined(__linux__)
    const int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    std::set<std::pair<int, int>> seen;
    for (int cpu = 0; cpu < ncpu; ++cpu) {
        int pkg = 0, core = cpu;
        std::ifstream fpkg("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
        std::ifstream fcore("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
        if (fpkg >> pkg && fcore >> core) {
            if (seen.insert({pkg, core}).second) out.push_back(cpu);
        }
    }
    if (out.empty()) {
        for (int cpu = 0; cpu < ncpu; ++cpu) out.push_back(cpu);
    }
#endif
    return out;
}

static void pin_current_thread(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

static bool cpu_pin_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("TINTERO_QWEN4_CPU_PIN");
        if (!v || !*v) return false;
        return std::atoi(v) != 0;
    }();
    return on;
}

class SpinPool {
public:
    SpinPool() : phys_cpus_(physical_core_cpus()) {}

    ~SpinPool() {
        stop_.store(true);
        wake_.fetch_add(1);
        wake_.notify_all();
        for (auto& t : workers_) t.join();
    }

    void resize(int threads) {
        const int base = (size_t(threads) < phys_cpus_.size()) ? 1 : 0;
        if (cpu_pin_enabled() && !caller_pinned_ && size_t(base) < phys_cpus_.size()) {
            pin_current_thread(phys_cpus_[base]);
            caller_pinned_ = true;
        }
        const int want = std::max(0, threads - 1);   // the caller works too
        if (static_cast<int>(workers_.size()) >= want) return;
        for (int i = static_cast<int>(workers_.size()); i < want; ++i) {
            const int pin_cpu = (cpu_pin_enabled() && size_t(base + i + 1) < phys_cpus_.size()) ? phys_cpus_[base + i + 1] : -1;
            workers_.emplace_back([this, pin_cpu] {
                if (pin_cpu >= 0) pin_current_thread(pin_cpu);
                loop();
            });
        }
    }

    void set_spin_us(int us) { spin_us_.store(us, std::memory_order_relaxed); }

    template <class F>
    void run(int n, F&& f) {
        if (n <= 0) return;
        struct Thunk {
            static void call(void* ctx, int i) { (*static_cast<F*>(ctx))(i); }
        };
        fn_ = &Thunk::call;
        ctx_ = &f;
        finished_.store(0, std::memory_order_relaxed);
        // gen | count | next: a worker claims task `next` with one compare-exchange, so a claim always
        // belongs to the call that published it, and fn_/ctx_ outlive every claimed task.
        const uint64_t gen = (ticket_.load(std::memory_order_relaxed) >> 40) + 1;
        ticket_.store((gen << 40) | (uint64_t(n) << 20), std::memory_order_release);
        wake_.fetch_add(1, std::memory_order_release);
        if (sleepers_.load(std::memory_order_acquire) > 0) wake_.notify_all();
        work();
        while (finished_.load(std::memory_order_acquire) < n) _mm_pause();
    }

private:
    bool work() {
        bool did = false;
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            const uint32_t next = uint32_t(t & 0xFFFFF), count = uint32_t((t >> 20) & 0xFFFFF);
            if (next >= count) return did;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            fn_(ctx_, static_cast<int>(next));
            finished_.fetch_add(1, std::memory_order_release);
            did = true;
        }
    }

    void loop() {
        auto idle_since = std::chrono::steady_clock::now();
        unsigned spins = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            if (work()) {
                idle_since = std::chrono::steady_clock::now();
                spins = 0;
                continue;
            }
            _mm_pause();
            if ((++spins & 255) != 0) continue;
            if (std::chrono::steady_clock::now() - idle_since < std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed))) continue;
            const uint32_t w = wake_.load(std::memory_order_acquire);
            sleepers_.fetch_add(1, std::memory_order_acq_rel);
            const uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t & 0xFFFFF) >= ((t >> 20) & 0xFFFFF) && !stop_.load()) wake_.wait(w);
            sleepers_.fetch_sub(1, std::memory_order_acq_rel);
            idle_since = std::chrono::steady_clock::now();
        }
    }

    std::vector<int> phys_cpus_;
    bool caller_pinned_ = false;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int> finished_{0};
    std::atomic<uint32_t> wake_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    void (*fn_)(void*, int) = nullptr;
    void* ctx_ = nullptr;
    std::atomic<int> spin_us_{2000};
};

struct alignas(32) Q8Block {
    int8_t q[32];
    float d;
    float s;
    float s0;
    float s1;
    float s8[4];
    int32_t qsum;
};

inline void quantize_q8_1(const float* x, int K, Q8Block* out) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + i * 32;
        const __m256 v0 = _mm256_loadu_ps(xp);
        const __m256 v1 = _mm256_loadu_ps(xp + 8);
        const __m256 v2 = _mm256_loadu_ps(xp + 16);
        const __m256 v3 = _mm256_loadu_ps(xp + 24);
        out[i].s8[0] = hsum(v0);
        out[i].s8[1] = hsum(v1);
        out[i].s8[2] = hsum(v2);
        out[i].s8[3] = hsum(v3);
        out[i].s0 = out[i].s8[0] + out[i].s8[1];
        out[i].s1 = out[i].s8[2] + out[i].s8[3];
        out[i].s = out[i].s0 + out[i].s1;
        const __m256 am = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
            _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
        __m128 am128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        am128 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
        am128 = _mm_max_ss(am128, _mm_movehdup_ps(am128));
        const float maxv = _mm_cvtss_f32(am128);
        out[i].d = maxv / 127.0f;
        const __m256 vid = _mm256_set1_ps(maxv > 0.0f ? (127.0f / maxv) : 0.0f);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m128i b01 = _mm_packs_epi16(
            _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1)),
            _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1)));
        const __m128i b23 = _mm_packs_epi16(
            _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1)),
            _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1)));
        const __m256i qvec = _mm256_set_m128i(b23, b01);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[i].q), qvec);
        // Horizontal sum of 32 signed int8 quants for unsigned-shifted LUT dot products (IQ4_XS).
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), qvec);
        const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(1, 0, 3, 2)));
        out[i].qsum = _mm_cvtsi128_si32(s32);
    }
}

inline __m256i dot32_u8_s8(__m256i wu, __m256i xs) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xs), _mm256_set1_epi16(1));
}

template <uint32_t TYPE, int NT_STATIC>
void matvec_rows_q8_t(const uint8_t* w, size_t rb, int K, int r0, int r1,
                      const Q8Block* const* xq, int nt_dyn, float* const* y) {
    const int nt = (NT_STATIC > 0) ? NT_STATIC : nt_dyn;
    constexpr int kCap = (NT_STATIC > 0) ? NT_STATIC : kMaxTokens;
    const int nb = K / 256;
    const int bb = block_bytes(TYPE);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + size_t(r) * rb;
        __m256 acc[kCap];
        float off[kCap];
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_setzero_ps();
            off[t] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + size_t(b) * bb;
            const BlockHead h = head_of(TYPE, blk);
            if constexpr (TYPE == T_Q4_K) {
                const uint8_t* sc = blk + 4;
                for (int s = 0; s < 4; ++s) {
                    const int g0 = 2 * s, g1 = g0 + 1;
                    int s0, m0, s1, m1;
                    if (g0 < 4) {
                        s0 = sc[g0] & 63; m0 = sc[g0 + 4] & 63;
                        s1 = sc[g1] & 63; m1 = sc[g1 + 4] & 63;
                    } else {
                        s0 = (sc[g0 + 4] & 15) | ((sc[g0 - 4] >> 6) << 4);
                        m0 = (sc[g0 + 4] >> 4) | ((sc[g0] >> 6) << 4);
                        s1 = (sc[g1 + 4] & 15) | ((sc[g1 - 4] >> 6) << 4);
                        m1 = (sc[g1 + 4] >> 4) | ((sc[g1] >> 6) << 4);
                    }
                    const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16 + 32 * s));
                    const __m256i v0 = _mm256_and_si256(packed, mask4);
                    const __m256i v1 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask4);
                    const float ds0 = h.d * static_cast<float>(s0), dm0 = h.dmin * static_cast<float>(m0);
                    const float ds1 = h.d * static_cast<float>(s1), dm1 = h.dmin * static_cast<float>(m1);
                    const int ib0 = b * 8 + g0;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb0 = xq[t][ib0];
                        const Q8Block& qb1 = xq[t][ib0 + 1];
                        const __m256i p0 = dot32_u8_s8(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb0.q)));
                        const __m256i p1 = dot32_u8_s8(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb1.q)));
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds0 * qb0.d), _mm256_cvtepi32_ps(p0), acc[t]);
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds1 * qb1.d), _mm256_cvtepi32_ps(p1), acc[t]);
                        off[t] = std::fmaf(dm1, qb1.s, std::fmaf(dm0, qb0.s, off[t]));
                    }
                }
            } else if constexpr (TYPE == T_IQ4_XS) {
                // Shifted unsigned LUT: kIQ4NL[i] + 128 in [1..241].
                // sum((qu - 128) * qx) = dot32_u8_s8(qu, qx) - 128 * qsum(qx).
                alignas(32) static const uint8_t kIQ4NLU8[32] = {
                    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
                    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
                };
                const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(kIQ4NLU8));
                const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
                for (int pair = 0; pair < 4; ++pair) {
                    const int ib0 = 2 * pair, ib1 = ib0 + 1;
                    const uint8_t sb = blk[4 + pair];
                    const int ls0 = (sb & 15) | (int((sh >> (2 * ib0)) & 3u) << 4);
                    const int ls1 = (sb >> 4) | (int((sh >> (2 * ib1)) & 3u) << 4);
                    const float dl0 = h.d * static_cast<float>(ls0 - 32);
                    const float dl1 = h.d * static_cast<float>(ls1 - 32);
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 8 + 32 * pair));
                    const __m256i lo_both = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mask4));
                    const __m256i hi_both = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4));
                    const __m256i q0 = _mm256_permute2x128_si256(lo_both, hi_both, 0x20);
                    const __m256i q1 = _mm256_permute2x128_si256(lo_both, hi_both, 0x31);
                    const int qbi0 = b * 8 + ib0;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb0 = xq[t][qbi0];
                        const Q8Block& qb1 = xq[t][qbi0 + 1];
                        const __m256i p0 = dot32_u8_s8(q0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb0.q)));
                        const __m256i p1 = dot32_u8_s8(q1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb1.q)));
                        const float s0 = dl0 * qb0.d;
                        const float s1 = dl1 * qb1.d;
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s0), _mm256_cvtepi32_ps(p0), acc[t]);
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s1), _mm256_cvtepi32_ps(p1), acc[t]);
                        off[t] = std::fmaf(128.0f * s1, static_cast<float>(qb1.qsum),
                                           std::fmaf(128.0f * s0, static_cast<float>(qb0.qsum), off[t]));
                    }
                }
            } else if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ3_S || TYPE == T_IQ2_XXS) {
                for (int g = 0; g < 8; ++g) {
                    float db;
                    __m256i sgn;
                    const __m256i mag = (TYPE == T_IQ3_XXS)
                        ? load_iq3xxs_mag_sgn(blk, g, h, db, sgn)
                        : (TYPE == T_IQ3_S)
                            ? load_iq3s_mag_sgn(blk, g, h, db, sgn)
                            : load_iq2xxs_mag_sgn(blk, g, h, db, sgn);
                    const int ib = b * 8 + g;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb = xq[t][ib];
                        const __m256i xs = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)), sgn);
                        const __m256i p = dot32_u8_s8(mag, xs);
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(db * qb.d), _mm256_cvtepi32_ps(p), acc[t]);
                    }
                }
            } else if constexpr (TYPE == T_IQ2_XS || TYPE == T_IQ2_S) {
                for (int g = 0; g < 8; ++g) {
                    float a0, a1;
                    __m256i sgn;
                    const __m256i mag = (TYPE == T_IQ2_XS)
                        ? load_iq2xs_mag_sgn(blk, g, h, a0, a1, sgn)
                        : load_iq2s_mag_sgn(blk, g, h, a0, a1, sgn);
                    const int ib = b * 8 + g;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb = xq[t][ib];
                        const __m256i xs = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)), sgn);
                        const __m256i p = dot32_u8_s8(mag, xs);
                        const __m256 scv = _mm256_set_m128(_mm_set1_ps(a1 * qb.d), _mm_set1_ps(a0 * qb.d));
                        acc[t] = _mm256_fmadd_ps(scv, _mm256_cvtepi32_ps(p), acc[t]);
                    }
                }
            } else if constexpr (TYPE == T_IQ1_M) {
                for (int g = 0; g < 8; ++g) {
                    float a0, a1, delta[4];
                    const __m256i qs = load_iq1m_signed(blk, g, h, a0, a1, delta);
                    const __m256i q_abs = _mm256_abs_epi8(qs);
                    const int ib = b * 8 + g;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb = xq[t][ib];
                        const __m256i xs = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)), qs);
                        const __m256i p = dot32_u8_s8(q_abs, xs);
                        const __m256 scv = _mm256_set_m128(_mm_set1_ps(a1 * qb.d), _mm_set1_ps(a0 * qb.d));
                        acc[t] = _mm256_fmadd_ps(scv, _mm256_cvtepi32_ps(p), acc[t]);
                        off[t] = std::fmaf(-a1, std::fmaf(delta[3], qb.s8[3], delta[2] * qb.s8[2]),
                                           std::fmaf(-a0, std::fmaf(delta[1], qb.s8[1], delta[0] * qb.s8[0]), off[t]));
                    }
                }
            } else {
                for (int g = 0; g < 8; ++g) {
                    const Sub s = sub_of(TYPE, blk, g, h);
                    const int ib = b * 8 + g;
                    if constexpr (TYPE == T_Q5_K) {
                        for (int t = 0; t < nt; ++t) {
                            const Q8Block& qb = xq[t][ib];
                            const __m256i p = dot32_u8_s8(s.q, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)));
                            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s.a0 * qb.d), _mm256_cvtepi32_ps(p), acc[t]);
                            off[t] = std::fmaf(s.b0, qb.s, off[t]);
                        }
                    } else if constexpr (TYPE == T_Q2_K || TYPE == T_Q3_K) {
                        for (int t = 0; t < nt; ++t) {
                            const Q8Block& qb = xq[t][ib];
                            const __m256i p = dot32_u8_s8(s.q, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)));
                            const __m256 scv = _mm256_set_m128(_mm_set1_ps(s.a1 * qb.d), _mm_set1_ps(s.a0 * qb.d));
                            acc[t] = _mm256_fmadd_ps(scv, _mm256_cvtepi32_ps(p), acc[t]);
                            off[t] = std::fmaf(s.b1, qb.s1, std::fmaf(s.b0, qb.s0, off[t]));
                        }
                    } else {
                        const __m256i q_abs = _mm256_abs_epi8(s.q);
                        for (int t = 0; t < nt; ++t) {
                            const Q8Block& qb = xq[t][ib];
                            const __m256i xs = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)), s.q);
                            const __m256i p = dot32_u8_s8(q_abs, xs);
                            if constexpr (TYPE == T_Q6_K) {
                                const __m256 scv = _mm256_set_m128(_mm_set1_ps(s.a1 * qb.d), _mm_set1_ps(s.a0 * qb.d));
                                acc[t] = _mm256_fmadd_ps(scv, _mm256_cvtepi32_ps(p), acc[t]);
                            } else {
                                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s.a0 * qb.d), _mm256_cvtepi32_ps(p), acc[t]);
                            }
                        }
                    }
                }
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = hsum(acc[t]) - off[t];
    }
}

template <uint32_t TYPE>
void matvec_rows_q8_dispatch(const uint8_t* w, size_t rb, int K, int r0, int r1,
                             const Q8Block* const* xq, int nt, float* const* y) {
    if (nt == 1) { matvec_rows_q8_t<TYPE, 1>(w, rb, K, r0, r1, xq, 1, y); return; }
    if (nt == 2) { matvec_rows_q8_t<TYPE, 2>(w, rb, K, r0, r1, xq, 2, y); return; }
    if (nt == 3) { matvec_rows_q8_t<TYPE, 3>(w, rb, K, r0, r1, xq, 3, y); return; }
    if (nt == 4) { matvec_rows_q8_t<TYPE, 4>(w, rb, K, r0, r1, xq, 4, y); return; }
    matvec_rows_q8_t<TYPE, 0>(w, rb, K, r0, r1, xq, nt, y);
}

void matvec_rows_q8(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                    const Q8Block* const* xq, int nt, float* const* y) {
    switch (type) {
        case T_Q2_K: matvec_rows_q8_dispatch<T_Q2_K>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_Q3_K: matvec_rows_q8_dispatch<T_Q3_K>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_Q4_K: matvec_rows_q8_dispatch<T_Q4_K>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_Q5_K: matvec_rows_q8_dispatch<T_Q5_K>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_Q6_K: matvec_rows_q8_dispatch<T_Q6_K>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_IQ2_XXS: matvec_rows_q8_dispatch<T_IQ2_XXS>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_IQ2_XS: matvec_rows_q8_dispatch<T_IQ2_XS>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_IQ2_S: matvec_rows_q8_dispatch<T_IQ2_S>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_IQ3_XXS: matvec_rows_q8_dispatch<T_IQ3_XXS>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_IQ3_S: matvec_rows_q8_dispatch<T_IQ3_S>(w, rb, K, r0, r1, xq, nt, y); break;
        case T_IQ1_M: matvec_rows_q8_dispatch<T_IQ1_M>(w, rb, K, r0, r1, xq, nt, y); break;
        default: matvec_rows_q8_dispatch<T_IQ4_XS>(w, rb, K, r0, r1, xq, nt, y); break;
    }
}

SpinPool& pool() {
    static SpinPool p;
    return p;
}

}  // namespace

bool supported(uint32_t t) {
    return t == T_Q2_K || t == T_Q3_K || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K ||
           t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S ||
           t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS || t == T_IQ1_M;
}

size_t row_bytes(uint32_t t, int K) { return size_t(K / 256) * size_t(block_bytes(t)); }

void dequant_row_scalar(uint32_t type, const uint8_t* row, int K, float* dst) {
    static constexpr int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * block_bytes(type);
        if (type == T_Q2_K) {
            const float d = half_at(blk + 80), dmin = half_at(blk + 82);
            for (int i = 0; i < 256; ++i) {
                const int n = i / 128, sub = (i % 128) / 32, l = i % 32;
                const uint8_t sc = blk[8 * n + 2 * sub + (l / 16)];
                const int q = (blk[16 + 32 * n + l] >> (2 * sub)) & 3;
                dst[b * 256 + i] = d * float(sc & 15) * float(q) - dmin * float(sc >> 4);
            }
        } else if (type == T_Q3_K) {
            const float d = half_at(blk + 108);
            const uint8_t* scales = blk + 96;
            for (int i = 0; i < 256; ++i) {
                const int n = i / 128, sub = (i % 128) / 32, l = i % 32, is = i / 16;
                const int sc = q3k_scale(scales, is);
                const int q2 = (blk[32 + 32 * n + l] >> (2 * sub)) & 3;
                const int hbit = (blk[l] >> (i / 32)) & 1;
                dst[b * 256 + i] = d * float(sc - 32) * float(q2 - (hbit ? 0 : 4));
            }
        } else if (type == T_Q4_K || type == T_Q5_K) {
            const bool is_q5 = type == T_Q5_K;
            const float d = half_at(blk), dmin = half_at(blk + 2);
            const uint8_t* sc = blk + 4;
            for (int g = 0; g < 8; ++g) {
                int s, m;
                if (g < 4) {
                    s = sc[g] & 63;
                    m = sc[g + 4] & 63;
                } else {
                    s = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                    m = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
                }
                const uint8_t* qs = blk + (is_q5 ? 48 : 16) + 32 * (g / 2);
                for (int lane = 0; lane < 32; ++lane) {
                    int q = (qs[lane] >> (4 * (g & 1))) & 15;
                    if (is_q5) q |= ((blk[16 + lane] >> g) & 1) << 4;
                    dst[b * 256 + g * 32 + lane] = d * s * q - dmin * m;
                }
            }
        } else if (type == T_Q6_K) {
            const float d = half_at(blk + 208);
            for (int g = 0; g < 8; ++g) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int packed = blk[64 * (g / 4) + 32 * (g % 2) + lane];
                    const int low = (packed >> (4 * ((g % 4) / 2))) & 15;
                    const int high = (blk[128 + 32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
                    const int8_t sc = static_cast<int8_t>(blk[192 + 2 * g + lane / 16]);
                    dst[b * 256 + g * 32 + lane] = d * sc * ((low | (high << 4)) - 32);
                }
            }
        } else if (type == T_IQ2_XXS) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* q = blk + 2 + 8 * ib;
                uint32_t aux;
                std::memcpy(&aux, q + 4, 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t signs = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
                    const uint64_t g = kIQ2XXSGrid[q[l]];
                    for (int j = 0; j < 8; ++j) {
                        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (type == T_IQ2_XS) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t scb = blk[66 + ib];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t q = u16_at(blk + 2 + 8 * ib + 2 * l);
                    const uint32_t sc = (scb >> (4 * (l >> 1))) & 15u;
                    const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
                    const uint32_t s7 = q >> 9;
                    const uint32_t signs = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
                    const uint64_t g = kIQ2XSGrid[q & 511u];
                    for (int j = 0; j < 8; ++j) {
                        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (type == T_IQ2_S) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t qh = blk[66 + ib];
                const uint8_t scb = blk[74 + ib];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = uint32_t(blk[2 + 4 * ib + l]) | (((qh >> (2 * l)) & 3u) << 8);
                    const uint32_t signs = blk[34 + 4 * ib + l];
                    const uint32_t sc = (scb >> (4 * (l >> 1))) & 15u;
                    const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
                    const uint64_t g = kIQ2SGrid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (type == T_IQ1_M) {
            const uint8_t* sc = blk + 48;
            const uint16_t d_bits = uint16_t((uint32_t(sc[1]) >> 4) | (uint32_t(sc[3]) & 0xF0u) |
                                             ((uint32_t(sc[5]) & 0xF0u) << 4) | ((uint32_t(sc[7]) & 0xF0u) << 8));
            const float d = half_bits(d_bits);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t s16 = u16_at(sc + 2 * (ib >> 1));
                for (int l = 0; l < 4; ++l) {
                    const int g8 = 4 * ib + l;
                    const float db = d * static_cast<float>(2u * ((s16 >> (6 * (ib & 1) + 3 * (l >> 1))) & 7u) + 1u);
                    const uint32_t qh = blk[32 + (g8 >> 1)];
                    const uint32_t idx = uint32_t(blk[g8]) | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
                    const float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                    const uint64_t g = kIQ1SGrid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const float w = static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu)) + delta;
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w;
                    }
                }
            }
        } else if (type == T_IQ3_XXS) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux;
                std::memcpy(&aux, blk + 66 + 4 * ib, 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t signs = s7 | (static_cast<uint32_t>(std::popcount(s7) & 1) << 7);
                    const uint32_t g0 = kIQ3XXSGrid[blk[2 + 8 * ib + 2 * l]];
                    const uint32_t g1 = kIQ3XXSGrid[blk[2 + 8 * ib + 2 * l + 1]];
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t g = (j < 4) ? g0 : g1;
                        const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (type == T_IQ3_S) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t sc = (blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
                const float db = d * static_cast<float>(1u + 2u * sc);
                const uint32_t qh = blk[66 + ib];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t signs = blk[74 + 4 * ib + l];
                    const uint32_t g0 = kIQ3SGrid[blk[2 + 8 * ib + 2 * l] | (((qh >> (2 * l)) & 1u) << 8)];
                    const uint32_t g1 = kIQ3SGrid[blk[2 + 8 * ib + 2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8)];
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t g = (j < 4) ? g0 : g1;
                        const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else {
            const float d = half_at(blk);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qs = blk + 8 + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 256 + ib * 32 + j] = dl * static_cast<float>(kIQ4NL[qs[j] & 15]);
                    dst[b * 256 + ib * 32 + j + 16] = dl * static_cast<float>(kIQ4NL[qs[j] >> 4]);
                }
            }
        }
    }
}

void matvec_rows(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                 const float* const* x, const float* const* xsum32, int nt, float* const* y) {
    switch (type) {
        case T_Q2_K: matvec_rows_t<T_Q2_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_Q3_K: matvec_rows_t<T_Q3_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_Q4_K: matvec_rows_t<T_Q4_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_Q5_K: matvec_rows_t<T_Q5_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_Q6_K: matvec_rows_t<T_Q6_K>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_IQ2_XXS: matvec_rows_t<T_IQ2_XXS>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_IQ2_XS: matvec_rows_t<T_IQ2_XS>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_IQ2_S: matvec_rows_t<T_IQ2_S>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_IQ3_XXS: matvec_rows_t<T_IQ3_XXS>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_IQ3_S: matvec_rows_t<T_IQ3_S>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        case T_IQ1_M: matvec_rows_t<T_IQ1_M>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
        default: matvec_rows_t<T_IQ4_XS>(w, rb, K, r0, r1, x, xsum32, nt, y); break;
    }
}

void block_sums32(const float* x, int K, float* out) {
    for (int i = 0; i < K / 32; ++i) {
        __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(x + i * 32), _mm256_loadu_ps(x + i * 32 + 8)),
                                 _mm256_add_ps(_mm256_loadu_ps(x + i * 32 + 16), _mm256_loadu_ps(x + i * 32 + 24)));
        out[i] = hsum(s);
    }
}

void run_layer(const LayerDesc& d, const ExpertJob* jobs, int n_jobs, const float* hidden, int M,
               float* parts, int threads, int spin_us) {
    if (n_jobs <= 0) return;
    const int W = d.width, F = d.ff;
    // The scheduler thread is the only caller, so these scratch buffers can be static.
    static std::vector<Q8Block> xq, mq;
    xq.resize(size_t(M) * (W / 32));
    for (int m = 0; m < M; ++m) quantize_q8_1(hidden + size_t(m) * W, W, xq.data() + size_t(m) * (W / 32));
    mq.resize(size_t(n_jobs) * kMaxTokens * (F / 32));

    if (threads <= 0) {
        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        // Physical cores minus 1 (when >= 4) avoids SMT contention and leaves one core
        // free for the GPU doorbell / OS thread so SpinPool barriers do not stall on desktop.
        const int phys = (hw >= 8) ? (hw / 2) : hw;
        threads = std::clamp(phys >= 4 ? (phys - 1) : phys, 1, 16);
    }
    SpinPool& P = pool();
    P.set_spin_us(spin_us);
    P.resize(threads);

    // Phase A: fuse gate + up + SwiGLU + Q8_1 quantization per 32-row-aligned chunk so
    // g/u/mid stay in L1 cache and SwiGLU runs in parallel across all workers.
    const int n_fblocks = F / 32;
    const int want_gate_chunks = std::max(1, (threads * 2 + n_jobs - 1) / n_jobs);
    const int gate_chunks = std::clamp(want_gate_chunks, 1, n_fblocks);
    const int down_chunks = (n_jobs == 1) ? std::max(1, threads) : std::max(1, (W + 341) / 342);

    P.run(n_jobs * gate_chunks, [&](int task) {
        const int j = task / gate_chunks;
        const int c = task % gate_chunks;
        const ExpertJob& job = jobs[j];
        const int b0 = (c * n_fblocks) / gate_chunks;
        const int b1 = ((c + 1) * n_fblocks) / gate_chunks;
        const int r0 = b0 * 32, r1 = b1 * 32;
        const int nr = r1 - r0;
        const Q8Block* xs[kMaxTokens];
        // Small stack scratch when chunk <= 512 rows (always true for Qwen4 F=512); heap fallback otherwise.
        float g_buf[kMaxTokens * 512];
        float u_buf[kMaxTokens * 512];
        std::vector<float> g_heap, u_heap;
        float* g_base = g_buf;
        float* u_base = u_buf;
        if (nr > 512) {
            g_heap.resize(size_t(job.nt) * nr);
            u_heap.resize(size_t(job.nt) * nr);
            g_base = g_heap.data();
            u_base = u_heap.data();
        }
        float* ys_g[kMaxTokens];
        float* ys_u[kMaxTokens];
        for (int t = 0; t < job.nt; ++t) {
            xs[t] = xq.data() + size_t(job.token[t]) * (W / 32);
            ys_g[t] = g_base + size_t(t) * nr - r0;
            ys_u[t] = u_base + size_t(t) * nr - r0;
        }
        matvec_rows_q8(d.gate_type, job.gate, d.gate_rb, W, r0, r1, xs, job.nt, ys_g);
        matvec_rows_q8(d.up_type, job.up, d.up_rb, W, r0, r1, xs, job.nt, ys_u);
        for (int t = 0; t < job.nt; ++t) {
            float* gp = g_base + size_t(t) * nr;
            const float* up = u_base + size_t(t) * nr;
            for (int i = 0; i < nr; ++i) {
                gp[i] = (gp[i] * (1.0f / (1.0f + std::exp(-gp[i])))) * up[i];
            }
            quantize_q8_1(gp, nr, mq.data() + (size_t(j) * kMaxTokens + t) * (F / 32) + b0);
        }
    });
    // Phase B: down rows, written straight into each routed slot's down_parts row.
    P.run(n_jobs * down_chunks, [&](int task) {
        const int j = task / down_chunks;
        const int c = task % down_chunks;
        const ExpertJob& job = jobs[j];
        const Q8Block* xs[kMaxTokens];
        float* ys[kMaxTokens];
        for (int t = 0; t < job.nt; ++t) {
            xs[t] = mq.data() + (size_t(j) * kMaxTokens + t) * (F / 32);
            ys[t] = parts + size_t(job.slot[t]) * W;
        }
        const int r0 = (c * W) / down_chunks, r1 = ((c + 1) * W) / down_chunks;
        matvec_rows_q8(d.down_type, job.down, d.down_rb, F, r0, r1, xs, job.nt, ys);
    });
}

double self_check(uint32_t type, const uint8_t* w, size_t rb, int K, int rows) {
    std::vector<float> x(K), sums(K / 32), ref(K), y(rows);
    uint32_t seed = 12345u;
    for (int i = 0; i < K; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = (static_cast<float>(seed >> 8) / 8388608.0f) - 1.0f;
    }
    block_sums32(x.data(), K, sums.data());
    const float* xs[1] = {x.data()};
    const float* ss[1] = {sums.data()};
    float* ys[1] = {y.data()};
    matvec_rows(type, w, rb, K, 0, rows, xs, ss, 1, ys);
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        dequant_row_scalar(type, w + size_t(r) * rb, K, ref.data());
        double acc = 0.0;
        for (int i = 0; i < K; ++i) acc += double(ref[i]) * double(x[i]);
        worst = std::max(worst, std::fabs(double(y[r]) - acc) / (std::fabs(acc) + 1e-3));
    }
    return worst;
}

}  // namespace qwen4::cpu
