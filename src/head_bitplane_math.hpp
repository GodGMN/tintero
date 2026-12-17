#pragma once

// Shared pure-C++20 mathematical primitives, bit-plane packing/repacking helpers,
// Cauchy-Schwarz interval bound verification, and VRAM footprint estimation for the
// exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
//
// Zero CUDA/HIP dependencies so host code, memory planners, and CPU unit tests compile
// identically on Linux (GCC/Clang) and Windows (MSVC).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tintero::bitplane {

inline constexpr int kTypeQ8_0 = 8;
inline constexpr int kTypeQ4_K = 12;
inline constexpr int kTypeQ5_K = 13;
inline constexpr int kTypeQ6_K = 14;

inline constexpr int kTileRows = 16;
inline constexpr int kRhoGroups = 8;
inline constexpr int kMaxT = 16;
inline constexpr float kBoundSafety = 1.005f;
// FP32 accumulation safety multiplier per inner-dimension element (> 2 * unit roundoff 2^-24).
inline constexpr float kFpAccumEpsPerElem = 1.5e-7f;

inline bool is_supported_type(int ggml_type) {
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ4_K ||
           ggml_type == kTypeQ5_K || ggml_type == kTypeQ6_K;
}

inline bool type_has_offset(int ggml_type) {
    return ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K;
}

inline size_t type_row_bytes(int ggml_type, int n_in) {
    switch (ggml_type) {
        case kTypeQ8_0: return static_cast<size_t>(n_in / 32) * 34u;
        case kTypeQ4_K: return static_cast<size_t>(n_in / 256) * 144u;
        case kTypeQ5_K: return static_cast<size_t>(n_in / 256) * 176u;
        case kTypeQ6_K: return static_cast<size_t>(n_in / 256) * 210u;
        default: return 0u;
    }
}

struct BitplaneBytes {
    size_t hi_tiled = 0;
    size_t lo_tiled = 0;      // Non-zero only in split-plane Q8_0 mode (replaces original Q8_0 storage).
    size_t d_tiled = 0;
    size_t m_tiled = 0;       // Q4_K / Q5_K combined offset plane.
    size_t rho_sb = 0;        // 8-group FP16 rounded-up residual L2 norms.
    size_t w_norm = 0;        // Per-row FP16 rounded-up ||w_hat||_2 (bounds FP32 x quantization error).
    size_t scratch = 0;       // Per-token runtime buffers (T <= kMaxT).
    size_t total = 0;
    size_t replaced_raw = 0;  // Original matrix bytes freed when split_q8_replace == true.
    size_t net_extra = 0;     // Net steady-state VRAM delta (total - replaced_raw, clamped >= 0).
};

inline BitplaneBytes estimate_bitplane_bytes(int ggml_type, int n_in, int n_out,
                                             bool split_q8_replace = false,
                                             int max_t = kMaxT) {
    BitplaneBytes b{};
    if (!is_supported_type(ggml_type) || n_in <= 0 || (n_in % 256) != 0 || n_out <= 0 || max_t <= 0) {
        return b;
    }
    const size_t n_tiles = static_cast<size_t>((n_out + kTileRows - 1) / kTileRows);
    const size_t nb32 = static_cast<size_t>(n_in / 32);
    const size_t mt = static_cast<size_t>(max_t);
    const bool split_q8 = split_q8_replace && (ggml_type == kTypeQ8_0);
    const bool has_off = type_has_offset(ggml_type);

    b.hi_tiled = n_tiles * nb32 * 32u * 8u;   // uint2 = 8 bytes
    b.lo_tiled = split_q8 ? b.hi_tiled : 0u;
    b.d_tiled = n_tiles * nb32 * 16u * sizeof(uint16_t);
    b.m_tiled = has_off ? b.d_tiled : 0u;
    b.rho_sb = static_cast<size_t>(n_out) * static_cast<size_t>(kRhoGroups) * sizeof(uint16_t);
    b.w_norm = static_cast<size_t>(n_out) * sizeof(uint16_t);

    // Scratch buffers:
    //   d_xq_qs    [mt][n_in] int8_t
    //   d_xq_dx    [mt][nb32] float
    //   d_x_sum    [mt][nb32] float
    //   d_x_norm   [mt] float
    //   d_dx_norm  [mt] float
    //   d_x_norm_sb[mt][kRhoGroups] float
    //   d_max_lo   [mt] uint32_t
    //   d_tile_hi  [mt][n_tiles] float
    //   d_seed_best[mt] uint64_t
    //   d_best     [mt] uint64_t
    b.scratch = mt * static_cast<size_t>(n_in) * sizeof(int8_t) +
                mt * nb32 * 2u * sizeof(float) +
                mt * (2u + static_cast<size_t>(kRhoGroups)) * sizeof(float) +
                mt * sizeof(uint32_t) +
                mt * n_tiles * sizeof(float) +
                mt * 2u * sizeof(uint64_t);

    b.total = b.hi_tiled + b.lo_tiled + b.d_tiled + b.m_tiled + b.rho_sb + b.w_norm + b.scratch;
    if (split_q8) {
        // Planar Q8_0 (n_out * n_in bytes of int8 + n_out * nb32 * 2 bytes of fp16 scales) == n_out * nb32 * 34.
        b.replaced_raw = static_cast<size_t>(n_out) * nb32 * 34u;
    }
    b.net_extra = (b.total > b.replaced_raw) ? (b.total - b.replaced_raw) : 0u;
    return b;
}

// ---- Bitwise FP32 / FP16 / ordered-float conversions (host-portable) ----

inline uint32_t f32_to_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t u = 0;
    if (e == 0u) {
        if (m == 0u) {
            u = sign;
        } else {
            uint32_t mm = m;
            uint32_t sh = 0;
            while ((mm & 1024u) == 0u) {
                mm <<= 1;
                ++sh;
            }
            u = sign | ((113u - sh) << 23) | ((mm & 1023u) << 13);
        }
    } else if (e == 31u) {
        u = sign | 0x7F800000u | (m << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    return bits_to_f32(u);
}

inline uint16_t f32_to_f16_rn_host(float f) {
    const uint32_t u = f32_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
    if (ax >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);  // >= 65536 -> Inf
    if (ax >= 0x477FE000u) return static_cast<uint16_t>(sign | 0x7C00u);  // >= 65520 rounds to Inf
    if (ax < 0x38800000u) {
        // Subnormal or underflow to zero.
        if (ax < 0x33000000u) return sign;
        const uint32_t e = ax >> 23;
        const uint32_t shift = 126u - e;
        const uint32_t sig = (ax & 0x007FFFFFu) | 0x00800000u;
        const uint32_t lsb = (sig >> shift) & 1u;
        const uint32_t round_add = (uint32_t(1) << (shift - 1u)) - 1u + lsb;
        const uint32_t mant = (sig + round_add) >> shift;
        return static_cast<uint16_t>(sign | mant);
    }
    const uint32_t lsb = (ax >> 13) & 1u;
    const uint32_t rounded = ax + 0x00000FFFu + lsb;
    const uint32_t exp = ((rounded >> 23) - 112u) << 10;
    const uint32_t mant = (rounded >> 13) & 0x03FFu;
    return static_cast<uint16_t>(sign | exp | mant);
}

// IEEE-754 FP16 round-toward-+infinity for non-negative upper bounds (rho_sb, w_norm).
// Guarantees f16_to_f32_host(f32_to_f16_round_up_host(v)) >= v for every finite v >= 0.
inline uint16_t f32_to_f16_round_up_host(float v) {
    if (!(v > 0.0f)) return 0u;
    if (!std::isfinite(v) || v > 65504.0f) return 0x7C00u;  // +Inf
    uint16_t h = f32_to_f16_rn_host(v);
    if (f16_to_f32_host(h) < v && h < 0x7C00u) ++h;
    return h;
}

// Order-preserving float <-> uint32_t mapping. Canonicalizes -0.0f to +0.0f so exact
// zero ties never depend on sign bit.
inline uint32_t float_to_u32_ordered_host(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = f32_to_bits(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline float u32_ordered_to_float_host(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return bits_to_f32(u);
}

// Packs (score, row) into uint64_t so unsigned max selects highest score, breaking ties
// strictly by lowest row index.
inline uint64_t pack_val_row_host(float val, int32_t row) {
    return (static_cast<uint64_t>(float_to_u32_ordered_host(val)) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(row));
}

inline int32_t unpack_row_host(uint64_t packed) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull));
}

inline float unpack_val_host(uint64_t packed) {
    return u32_ordered_to_float_host(static_cast<uint32_t>(packed >> 32));
}

// ---- Exact 4-bit nibble packing / lossless Q8_0 split-plane reconstruction ----

inline uint16_t pack_q8_hi4_host(const int8_t* qs, int k0) {
    const uint16_t h0 = static_cast<uint16_t>((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = static_cast<uint16_t>((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = static_cast<uint16_t>((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = static_cast<uint16_t>((qs[k0 + 3] >> 4) & 0xF);
    return static_cast<uint16_t>(h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

inline uint16_t pack_q8_lo4_host(const int8_t* qs, int k0) {
    const uint16_t l0 = static_cast<uint16_t>(qs[k0 + 0] & 0xF);
    const uint16_t l1 = static_cast<uint16_t>(qs[k0 + 1] & 0xF);
    const uint16_t l2 = static_cast<uint16_t>(qs[k0 + 2] & 0xF);
    const uint16_t l3 = static_cast<uint16_t>(qs[k0 + 3] & 0xF);
    return static_cast<uint16_t>(l0 | (l1 << 4) | (l2 << 8) | (l3 << 12));
}

// Sign-extend 4 packed signed 4-bit nibbles into 4 packed int8 bytes.
inline uint32_t unpack_s4x4_host(uint16_t p) {
    const uint32_t v = static_cast<uint32_t>(p & 0x000Fu) |
                       (static_cast<uint32_t>(p & 0x00F0u) << 4) |
                       (static_cast<uint32_t>(p & 0x0F00u) << 8) |
                       (static_cast<uint32_t>(p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

// Losslessly reconstruct 4 exact int8 weights from packed hi4 and lo4 nibbles.
inline uint32_t combine_hi4_lo4_x4_host(uint16_t hi16, uint16_t lo16) {
    const uint32_t hi = static_cast<uint32_t>(hi16 & 0x000Fu) |
                        (static_cast<uint32_t>(hi16 & 0x00F0u) << 4) |
                        (static_cast<uint32_t>(hi16 & 0x0F00u) << 8) |
                        (static_cast<uint32_t>(hi16 & 0xF000u) << 12);
    const uint32_t lo = static_cast<uint32_t>(lo16 & 0x000Fu) |
                        (static_cast<uint32_t>(lo16 & 0x00F0u) << 4) |
                        (static_cast<uint32_t>(lo16 & 0x0F00u) << 8) |
                        (static_cast<uint32_t>(lo16 & 0xF000u) << 12);
    return (hi << 4) | lo;
}

// ---- GGML block decode helpers (host reference) ----

inline int decode_q6k_elem_host(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return static_cast<int>(low4 | (hi2 << 4)) - 32;
}

inline void get_scale_min_k4_u8_host(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4));
    }
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline void decode_row_f32_host(int ggml_type, const uint8_t* row_raw, int n_in, float* out) {
    if (ggml_type == kTypeQ8_0) {
        const int nb = n_in / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row_raw + static_cast<size_t>(b) * 34u;
            const float d = f16_to_f32_host(read_u16_le(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(qs[j]);
        }
    } else if (ggml_type == kTypeQ6_K) {
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row_raw + static_cast<size_t>(sb) * 210u;
            const float d_all = f16_to_f32_host(read_u16_le(blk + 208));
            const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
            for (int sub = 0; sub < 16; ++sub) {
                const float ds = d_all * static_cast<float>(sc[sub]);
                for (int j = 0; j < 16; ++j) {
                    out[sb * 256 + sub * 16 + j] = ds * static_cast<float>(decode_q6k_elem_host(blk, sub, j));
                }
            }
        }
    } else if (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K) {
        const bool is_q5 = (ggml_type == kTypeQ5_K);
        const size_t blk_bytes = is_q5 ? 176u : 144u;
        const int nsb = n_in / 256;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row_raw + static_cast<size_t>(sb) * blk_bytes;
            const float d_all = f16_to_f32_host(read_u16_le(blk));
            const float m_all = f16_to_f32_host(read_u16_le(blk + 2));
            for (int sub = 0; sub < 8; ++sub) {
                uint8_t sc_u = 0, mn_u = 0;
                get_scale_min_k4_u8_host(sub, blk + 4, sc_u, mn_u);
                const float d_sub = d_all * static_cast<float>(sc_u);
                const float m_sub = m_all * static_cast<float>(mn_u);
                const int pair = sub >> 1;
                const int sh = 4 * (sub & 1);
                const uint8_t* qs = blk + (is_q5 ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                for (int k = 0; k < 32; ++k) {
                    int q = (qs[k] >> sh) & 0x0F;
                    if (is_q5) q |= ((qh[k] >> sub) & 1) << 4;
                    out[sb * 256 + sub * 32 + k] = d_sub * static_cast<float>(q) - m_sub;
                }
            }
        }
    }
}

// ---- CPU reference implementation of Bitplane repack + Stage 1 + Seed + Stage 2 ----

struct Uint2Host {
    uint32_t x = 0;
    uint32_t y = 0;
};

struct CpuBitplaneIndex {
    int type = 0;
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;
    int nb32 = 0;
    bool split_q8 = false;

    std::vector<uint8_t> raw_w;        // Kept when !split_q8
    std::vector<Uint2Host> hi_tiled;   // [n_tiles * nb32 * 32]
    std::vector<Uint2Host> lo_tiled;   // [n_tiles * nb32 * 32] (only when split_q8)
    std::vector<uint16_t> d_tiled;     // [n_tiles * nb32 * 16]
    std::vector<uint16_t> m_tiled;     // [n_tiles * nb32 * 16] (Q4_K / Q5_K only)
    std::vector<uint16_t> rho_sb;      // [n_out * kRhoGroups]
    std::vector<uint16_t> w_norm;      // [n_out]
};

inline CpuBitplaneIndex build_cpu_bitplane(int ggml_type, const uint8_t* raw_w,
                                           int n_in, int n_out, bool split_q8 = false) {
    CpuBitplaneIndex idx{};
    idx.type = ggml_type;
    idx.n_in = n_in;
    idx.n_out = n_out;
    idx.n_tiles = (n_out + kTileRows - 1) / kTileRows;
    idx.nb32 = n_in / 32;
    idx.split_q8 = split_q8 && (ggml_type == kTypeQ8_0);

    const size_t rb = type_row_bytes(ggml_type, n_in);
    if (!idx.split_q8) {
        idx.raw_w.assign(raw_w, raw_w + static_cast<size_t>(n_out) * rb);
    }
    const size_t hi_len = static_cast<size_t>(idx.n_tiles) * static_cast<size_t>(idx.nb32) * 32u;
    const size_t d_len = static_cast<size_t>(idx.n_tiles) * static_cast<size_t>(idx.nb32) * 16u;
    idx.hi_tiled.assign(hi_len, Uint2Host{});
    if (idx.split_q8) idx.lo_tiled.assign(hi_len, Uint2Host{});
    idx.d_tiled.assign(d_len, 0u);
    if (type_has_offset(ggml_type)) idx.m_tiled.assign(d_len, 0u);
    idx.rho_sb.assign(static_cast<size_t>(n_out) * kRhoGroups, 0u);
    idx.w_norm.assign(static_cast<size_t>(n_out), 0u);

    const int bpg = idx.nb32 / kRhoGroups;
    for (int tile = 0; tile < idx.n_tiles; ++tile) {
        for (int g = 0; g < 8; ++g) {
            const int rows[2] = {tile * 16 + g, tile * 16 + 8 + g};
            double w_sq[2] = {0.0, 0.0};
            for (int grp = 0; grp < kRhoGroups; ++grp) {
                double err_sq[2] = {0.0, 0.0};
                const int b_begin = grp * bpg;
                const int b_end = (grp + 1) * bpg;
                for (int b = b_begin; b < b_end; ++b) {
                    uint16_t hi_p[2][2][4] = {};  // [row_slot 0..1][half 0..1][tig 0..3]
                    uint16_t lo_p[2][2][4] = {};
                    for (int s = 0; s < 2; ++s) {
                        const int r = rows[s];
                        const int row_slot = s * 8 + g;
                        if (r >= n_out) continue;
                        const uint8_t* rsrc = raw_w + static_cast<size_t>(r) * rb;
                        if (ggml_type == kTypeQ8_0) {
                            const uint8_t* blk = rsrc + static_cast<size_t>(b) * 34u;
                            const uint16_t d_bits = read_u16_le(blk);
                            const float d = f16_to_f32_host(d_bits);
                            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                            idx.d_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + row_slot] = d_bits;
                            for (int tig = 0; tig < 4; ++tig) {
                                hi_p[s][0][tig] = pack_q8_hi4_host(qs, tig * 4);
                                hi_p[s][1][tig] = pack_q8_hi4_host(qs, 16 + tig * 4);
                                if (idx.split_q8) {
                                    lo_p[s][0][tig] = pack_q8_lo4_host(qs, tig * 4);
                                    lo_p[s][1][tig] = pack_q8_lo4_host(qs, 16 + tig * 4);
                                }
                            }
                            int lsq = 0;
                            int hsq = 0;
                            for (int j = 0; j < 32; ++j) {
                                const int hi4 = static_cast<int>(qs[j] >> 4);
                                const int lo_c = (static_cast<int>(qs[j]) & 15) - 8;
                                const int w_hat_i = 16 * hi4 + 8;
                                lsq += lo_c * lo_c;
                                hsq += w_hat_i * w_hat_i;
                            }
                            err_sq[s] += static_cast<double>(d) * static_cast<double>(d) * static_cast<double>(lsq);
                            w_sq[s] += static_cast<double>(d) * static_cast<double>(d) * static_cast<double>(hsq);
                        } else if (ggml_type == kTypeQ6_K) {
                            const int sb = b >> 3;
                            const int g32 = b & 7;
                            const int sub0 = 2 * g32;
                            const int sub1 = sub0 + 1;
                            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * 210u;
                            const float d_all = f16_to_f32_host(read_u16_le(blk + 208));
                            const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
                            const float ds0 = d_all * static_cast<float>(sc[sub0]);
                            const float ds1 = d_all * static_cast<float>(sc[sub1]);
                            float wv[32];
                            float mn = 0.0f, mx = 0.0f;
                            for (int j = 0; j < 16; ++j) {
                                wv[j] = ds0 * static_cast<float>(decode_q6k_elem_host(blk, sub0, j));
                                wv[16 + j] = ds1 * static_cast<float>(decode_q6k_elem_host(blk, sub1, j));
                                mn = std::min({mn, wv[j], wv[16 + j]});
                                mx = std::max({mx, wv[j], wv[16 + j]});
                            }
                            const float d32 = std::max(-mn / 8.0f, mx / 7.0f);
                            const uint16_t d_h = f32_to_f16_rn_host(d32);
                            const float d_q = f16_to_f32_host(d_h);
                            idx.d_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + row_slot] = d_h;
                            const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                            int q4[32];
                            for (int j = 0; j < 32; ++j) {
                                q4[j] = (d_q > 0.0f) ? std::clamp(static_cast<int>(std::nearbyint(wv[j] * inv_d)), -8, 7) : 0;
                                const double wh = static_cast<double>(d_q) * static_cast<double>(q4[j]);
                                const double e = static_cast<double>(wv[j]) - wh;
                                err_sq[s] += e * e;
                                w_sq[s] += wh * wh;
                            }
                            for (int tig = 0; tig < 4; ++tig) {
                                uint16_t o0 = 0, o1 = 0;
                                for (int j = 0; j < 4; ++j) {
                                    o0 |= static_cast<uint16_t>((q4[tig * 4 + j] & 0xF) << (4 * j));
                                    o1 |= static_cast<uint16_t>((q4[16 + tig * 4 + j] & 0xF) << (4 * j));
                                }
                                hi_p[s][0][tig] = o0;
                                hi_p[s][1][tig] = o1;
                            }
                        } else {
                            const bool is_q5 = (ggml_type == kTypeQ5_K);
                            const size_t blk_bytes = is_q5 ? 176u : 144u;
                            const int sb = b >> 3;
                            const int sub = b & 7;
                            const int pair = sub >> 1;
                            const int sh = 4 * (sub & 1);
                            const uint8_t* blk = rsrc + static_cast<size_t>(sb) * blk_bytes;
                            const float d_all = f16_to_f32_host(read_u16_le(blk));
                            const float m_all = f16_to_f32_host(read_u16_le(blk + 2));
                            uint8_t sc_u = 0, mn_u = 0;
                            get_scale_min_k4_u8_host(sub, blk + 4, sc_u, mn_u);
                            const double d_sub = static_cast<double>(d_all) * static_cast<double>(sc_u);
                            const double m_sub = static_cast<double>(m_all) * static_cast<double>(mn_u);
                            const double d_eff = is_q5 ? (2.0 * d_sub) : d_sub;
                            const double off_eff = (is_q5 ? 16.5 : 8.0) * d_sub - m_sub;
                            const uint16_t d_h = f32_to_f16_rn_host(static_cast<float>(d_eff));
                            const uint16_t m_h = f32_to_f16_rn_host(static_cast<float>(off_eff));
                            const double d_q = static_cast<double>(f16_to_f32_host(d_h));
                            const double off_q = static_cast<double>(f16_to_f32_host(m_h));
                            idx.d_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + row_slot] = d_h;
                            idx.m_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + row_slot] = m_h;
                            const uint8_t* qs = blk + (is_q5 ? 48 : 16) + 32 * pair;
                            const uint8_t* qh = blk + 16;
                            int hi4_v[32];
                            for (int k = 0; k < 32; ++k) {
                                int q = (qs[k] >> sh) & 0x0F;
                                if (is_q5) {
                                    q |= ((qh[k] >> sub) & 1) << 4;
                                    const int v = q - 16;
                                    hi4_v[k] = v >> 1;
                                    const double lo = (v & 1) ? 0.5 : -0.5;
                                    const double wh = d_q * static_cast<double>(hi4_v[k]) + off_q;
                                    const double e = (d_eff - d_q) * static_cast<double>(hi4_v[k]) +
                                                     (off_eff - off_q) + d_sub * lo;
                                    err_sq[s] += e * e;
                                    w_sq[s] += wh * wh;
                                } else {
                                    hi4_v[k] = q - 8;
                                    const double wh = d_q * static_cast<double>(hi4_v[k]) + off_q;
                                    const double e = (d_eff - d_q) * static_cast<double>(hi4_v[k]) +
                                                     (off_eff - off_q);
                                    err_sq[s] += e * e;
                                    w_sq[s] += wh * wh;
                                }
                            }
                            for (int tig = 0; tig < 4; ++tig) {
                                uint16_t o0 = 0, o1 = 0;
                                for (int j = 0; j < 4; ++j) {
                                    o0 |= static_cast<uint16_t>((hi4_v[tig * 4 + j] & 0xF) << (4 * j));
                                    o1 |= static_cast<uint16_t>((hi4_v[16 + tig * 4 + j] & 0xF) << (4 * j));
                                }
                                hi_p[s][0][tig] = o0;
                                hi_p[s][1][tig] = o1;
                            }
                        }
                    }
                    for (int tig = 0; tig < 4; ++tig) {
                        const int lane = (g << 2) | tig;
                        const size_t cell = (static_cast<size_t>(tile) * idx.nb32 + b) * 32u + lane;
                        idx.hi_tiled[cell] = Uint2Host{
                            static_cast<uint32_t>(hi_p[0][0][tig]) | (static_cast<uint32_t>(hi_p[1][0][tig]) << 16),
                            static_cast<uint32_t>(hi_p[0][1][tig]) | (static_cast<uint32_t>(hi_p[1][1][tig]) << 16)
                        };
                        if (idx.split_q8) {
                            idx.lo_tiled[cell] = Uint2Host{
                                static_cast<uint32_t>(lo_p[0][0][tig]) | (static_cast<uint32_t>(lo_p[1][0][tig]) << 16),
                                static_cast<uint32_t>(lo_p[0][1][tig]) | (static_cast<uint32_t>(lo_p[1][1][tig]) << 16)
                            };
                        }
                    }
                }
                for (int s = 0; s < 2; ++s) {
                    if (rows[s] < n_out) {
                        idx.rho_sb[static_cast<size_t>(rows[s]) * kRhoGroups + grp] =
                            f32_to_f16_round_up_host(static_cast<float>(std::sqrt(err_sq[s])) * kBoundSafety);
                    }
                }
            }
            for (int s = 0; s < 2; ++s) {
                if (rows[s] < n_out) {
                    idx.w_norm[static_cast<size_t>(rows[s])] =
                        f32_to_f16_round_up_host(static_cast<float>(std::sqrt(w_sq[s])) * kBoundSafety);
                }
            }
        }
    }
    return idx;
}

inline float exact_dot_row_cpu(const CpuBitplaneIndex& idx, int row, const float* x) {
    if (idx.split_q8) {
        const int tile = row >> 4;
        const int in_tile = row & 15;
        const int g = in_tile & 7;
        const bool hi_row = (in_tile >= 8);
        float acc = 0.0f;
        for (int b = 0; b < idx.nb32; ++b) {
            const float dv = f16_to_f32_host(idx.d_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + in_tile]);
            for (int half16 = 0; half16 < 2; ++half16) {
                for (int tig = 0; tig < 4; ++tig) {
                    const int src_lane = (g << 2) | tig;
                    const size_t cell = (static_cast<size_t>(tile) * idx.nb32 + b) * 32u + src_lane;
                    const uint32_t hw = half16 ? idx.hi_tiled[cell].y : idx.hi_tiled[cell].x;
                    const uint32_t lw = half16 ? idx.lo_tiled[cell].y : idx.lo_tiled[cell].x;
                    const uint16_t hi16 = hi_row ? static_cast<uint16_t>(hw >> 16) : static_cast<uint16_t>(hw & 0xFFFFu);
                    const uint16_t lo16 = hi_row ? static_cast<uint16_t>(lw >> 16) : static_cast<uint16_t>(lw & 0xFFFFu);
                    const uint32_t w = combine_hi4_lo4_x4_host(hi16, lo16);
                    const float* xp = x + b * 32 + half16 * 16 + tig * 4;
                    acc += dv * (static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * xp[0] +
                                 static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * xp[1] +
                                 static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * xp[2] +
                                 static_cast<float>(static_cast<int8_t>(w >> 24)) * xp[3]);
                }
            }
        }
        return acc;
    }
    const size_t rb = type_row_bytes(idx.type, idx.n_in);
    std::vector<float> w(idx.n_in);
    decode_row_f32_host(idx.type, idx.raw_w.data() + static_cast<size_t>(row) * rb, idx.n_in, w.data());
    float acc = 0.0f;
    for (int k = 0; k < idx.n_in; ++k) acc = std::fma(w[k], x[k], acc);
    return acc;
}

struct SimArgmaxResult {
    int best_row = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    int seed_row = -1;
    int total_tiles = 0;
    int surviving_tiles = 0;
    int bound_violations = 0;  // Count of rows where |exact - approx| > rad (must be 0!).
    bool nonfinite = false;
};

inline SimArgmaxResult simulate_bitplane_argmax(const CpuBitplaneIndex& idx, const float* x,
                                                int n_vocab_limit = -1, bool check_all_bounds = false) {
    SimArgmaxResult res{};
    const int n_vocab = (n_vocab_limit > 0 && n_vocab_limit < idx.n_out) ? n_vocab_limit : idx.n_out;
    const int n_tiles = (n_vocab + kTileRows - 1) / kTileRows;
    res.total_tiles = n_tiles;

    // Prep: quantize x to per-32 int8 + FP32 scale, compute group L2 norms and ||x - x_hat||_2.
    std::vector<int8_t> xq(idx.n_in);
    std::vector<float> x_dx(idx.nb32);
    std::vector<float> x_sum(idx.nb32);
    std::array<double, kRhoGroups> grp_sq{};
    double tot_sq = 0.0;
    double dx_sq = 0.0;
    const int bpg = idx.nb32 / kRhoGroups;
    for (int b = 0; b < idx.nb32; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (!std::isfinite(xb[j])) {
                res.nonfinite = true;
                res.best_row = 0;
                res.best_val = std::numeric_limits<float>::quiet_NaN();
                return res;
            }
            amax = std::max(amax, std::fabs(xb[j]));
        }
        const float dx = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        x_dx[b] = dx;
        int qsum = 0;
        const int grp = b / bpg;
        for (int j = 0; j < 32; ++j) {
            const int q = (amax > 0.0f) ? std::clamp(static_cast<int>(std::nearbyint(xb[j] * inv)), -127, 127) : 0;
            xq[b * 32 + j] = static_cast<int8_t>(q);
            qsum += q;
            const double xv = static_cast<double>(xb[j]);
            const double err = xv - static_cast<double>(dx) * static_cast<double>(q);
            grp_sq[grp] += xv * xv;
            tot_sq += xv * xv;
            dx_sq += err * err;
        }
        x_sum[b] = static_cast<float>(qsum) * dx;
    }
    std::array<float, kRhoGroups> x_norm_sb{};
    for (int g = 0; g < kRhoGroups; ++g) x_norm_sb[g] = static_cast<float>(std::sqrt(grp_sq[g]));
    const float x_norm = static_cast<float>(std::sqrt(tot_sq));
    const float dx_norm = static_cast<float>(std::sqrt(dx_sq));
    const float fp_eps = static_cast<float>(idx.n_in) * kFpAccumEpsPerElem;

    // Stage 1: 4-bit approximate dot + 8-group Cauchy-Schwarz bounds + seed tracking.
    const bool is_q6k = (idx.type == kTypeQ6_K);
    const bool has_off = type_has_offset(idx.type);
    std::vector<float> tile_hi(n_tiles, -std::numeric_limits<float>::infinity());
    uint32_t max_lo_ord = 0u;
    uint64_t seed_best = 0ull;

    for (int tile = 0; tile < n_tiles; ++tile) {
        float t_lo = -std::numeric_limits<float>::infinity();
        float t_hi = -std::numeric_limits<float>::infinity();
        uint64_t t_seed = 0ull;
        const int r_end = std::min((tile + 1) * 16, n_vocab);
        for (int r = tile * 16; r < r_end; ++r) {
            const int in_tile = r & 15;
            const int g = in_tile & 7;
            const bool hi_row = (in_tile >= 8);
            float ap = 0.0f;
            for (int b = 0; b < idx.nb32; ++b) {
                int32_t dot = 0;
                for (int half16 = 0; half16 < 2; ++half16) {
                    for (int tig = 0; tig < 4; ++tig) {
                        const int src_lane = (g << 2) | tig;
                        const size_t cell = (static_cast<size_t>(tile) * idx.nb32 + b) * 32u + src_lane;
                        const uint32_t hw = half16 ? idx.hi_tiled[cell].y : idx.hi_tiled[cell].x;
                        const uint16_t h16 = hi_row ? static_cast<uint16_t>(hw >> 16) : static_cast<uint16_t>(hw & 0xFFFFu);
                        const uint32_t s4 = unpack_s4x4_host(h16);
                        const int8_t* xp = xq.data() + b * 32 + half16 * 16 + tig * 4;
                        dot += static_cast<int32_t>(static_cast<int8_t>(s4 & 0xFFu)) * xp[0] +
                               static_cast<int32_t>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * xp[1] +
                               static_cast<int32_t>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * xp[2] +
                               static_cast<int32_t>(static_cast<int8_t>(s4 >> 24)) * xp[3];
                    }
                }
                const float dw = f16_to_f32_host(idx.d_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + in_tile]);
                if (is_q6k) {
                    ap = std::fma(dw * x_dx[b], static_cast<float>(dot), ap);
                } else if (has_off) {
                    const float off = f16_to_f32_host(idx.m_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + in_tile]);
                    ap = std::fma(dw * x_dx[b], static_cast<float>(dot), std::fma(off, x_sum[b], ap));
                } else {
                    ap = std::fma(dw, std::fma(16.0f * x_dx[b], static_cast<float>(dot), 8.0f * x_sum[b]), ap);
                }
            }
            float rad = 0.0f;
            for (int grp = 0; grp < kRhoGroups; ++grp) {
                const float rg = f16_to_f32_host(idx.rho_sb[static_cast<size_t>(r) * kRhoGroups + grp]);
                rad = std::fma(rg, x_norm_sb[grp], rad);
            }
            const float wn = f16_to_f32_host(idx.w_norm[static_cast<size_t>(r)]);
            rad = std::fma(wn, dx_norm + fp_eps * x_norm, rad);
            rad += 1e-3f * std::fabs(ap) + 1e-4f;

            if (check_all_bounds) {
                const float ex = exact_dot_row_cpu(idx, r, x);
                if (std::fabs(ex - ap) > rad) ++res.bound_violations;
            }
            const float lo = std::isfinite(ap) && std::isfinite(rad) ? (ap - rad) : -std::numeric_limits<float>::infinity();
            const float hi = std::isfinite(ap) && std::isfinite(rad) ? (ap + rad) : std::numeric_limits<float>::infinity();
            t_lo = std::max(t_lo, lo);
            t_hi = std::max(t_hi, hi);
            if (std::isfinite(ap)) {
                const uint64_t sc = pack_val_row_host(ap, r);
                if (sc > t_seed) t_seed = sc;
            }
        }
        tile_hi[tile] = t_hi;
        if (std::isfinite(t_lo)) {
            const uint32_t lo_ord = float_to_u32_ordered_host(t_lo);
            if (lo_ord > max_lo_ord) max_lo_ord = lo_ord;
        }
        if (t_seed > seed_best) seed_best = t_seed;
    }

    // Seed pass: evaluate exact dot of top approximate row and tighten max_lo.
    uint64_t best = 0ull;
    if (seed_best != 0ull) {
        res.seed_row = unpack_row_host(seed_best);
        const float sv = exact_dot_row_cpu(idx, res.seed_row, x);
        if (std::isfinite(sv)) {
            const uint32_t sv_ord = float_to_u32_ordered_host(sv);
            if (sv_ord > max_lo_ord) max_lo_ord = sv_ord;
            best = pack_val_row_host(sv, res.seed_row);
        }
    }

    // Stage 2: exact evaluation ONLY on surviving tiles (tile_hi >= final_lo).
    const float final_lo = (max_lo_ord > 0u) ? u32_ordered_to_float_host(max_lo_ord)
                                             : -std::numeric_limits<float>::infinity();
    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tile_hi[tile] < final_lo) continue;
        ++res.surviving_tiles;
        const int r_end = std::min((tile + 1) * 16, n_vocab);
        for (int r = tile * 16; r < r_end; ++r) {
            const float val = exact_dot_row_cpu(idx, r, x);
            if (std::isfinite(val)) {
                const uint64_t cand = pack_val_row_host(val, r);
                if (cand > best) best = cand;
            }
        }
    }
    if (best != 0ull) {
        res.best_row = unpack_row_host(best);
        res.best_val = unpack_val_host(best);
    }
    return res;
}

}  // namespace tintero::bitplane
