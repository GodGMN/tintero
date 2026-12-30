#pragma once

// Exact ReLU^2 sparsity exploitation for NemoChonk routed-expert W2 (down projection).
//
// After (16 * tanh(max(x, 0) / 16))^2, ~84% of intermediate activations are exact IEEE zeros.
// Row-major 256-weight GGUF blocks tie 256 columns together, so skipping zeros cannot avoid
// reading them. Repacking W2 column-major decouples columns while remaining bit-exact to
// row-major GGUF dequantization for every expert format supported by NemoChonk:
//   - Q2_K    (type 10): 2-bit quants (4 rows/byte), 1B sc per 16 cols, fp16 (d, dmin) per 256 cols
//   - IQ2_XXS (type 16): base-6 signed grid values (3 rows/byte), 4-bit sc per 32 cols, fp16 d per 256 cols
//   - IQ2_XS  (type 17): base-6 signed grid values (3 rows/byte), 4-bit sc per 16 cols, fp16 d per 256 cols
//   - IQ3_XXS (type 18): 4-bit signed grid values (2 rows/byte), 4-bit sc per 32 cols, fp16 d per 256 cols
//
// Clean-room MIT implementation for Tintero.

#include "model.hpp"
#include "../ik2/ik2_iq_tables.h"
#include "../qwen4/iq_lowbit_tables.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEMO_SPARSE_W2_HD __host__ __device__
#else
#define NEMO_SPARSE_W2_HD
#endif

namespace nemo {

#define NEMO_SPARSE_W2_BASE6_LUT \
    0xd5d5d5u, 0xd5d5e7u, 0xd5d5f8u, 0xd5d508u, 0xd5d519u, 0xd5d52bu, 0xd5e7d5u, 0xd5e7e7u, \
    0xd5e7f8u, 0xd5e708u, 0xd5e719u, 0xd5e72bu, 0xd5f8d5u, 0xd5f8e7u, 0xd5f8f8u, 0xd5f808u, \
    0xd5f819u, 0xd5f82bu, 0xd508d5u, 0xd508e7u, 0xd508f8u, 0xd50808u, 0xd50819u, 0xd5082bu, \
    0xd519d5u, 0xd519e7u, 0xd519f8u, 0xd51908u, 0xd51919u, 0xd5192bu, 0xd52bd5u, 0xd52be7u, \
    0xd52bf8u, 0xd52b08u, 0xd52b19u, 0xd52b2bu, 0xe7d5d5u, 0xe7d5e7u, 0xe7d5f8u, 0xe7d508u, \
    0xe7d519u, 0xe7d52bu, 0xe7e7d5u, 0xe7e7e7u, 0xe7e7f8u, 0xe7e708u, 0xe7e719u, 0xe7e72bu, \
    0xe7f8d5u, 0xe7f8e7u, 0xe7f8f8u, 0xe7f808u, 0xe7f819u, 0xe7f82bu, 0xe708d5u, 0xe708e7u, \
    0xe708f8u, 0xe70808u, 0xe70819u, 0xe7082bu, 0xe719d5u, 0xe719e7u, 0xe719f8u, 0xe71908u, \
    0xe71919u, 0xe7192bu, 0xe72bd5u, 0xe72be7u, 0xe72bf8u, 0xe72b08u, 0xe72b19u, 0xe72b2bu, \
    0xf8d5d5u, 0xf8d5e7u, 0xf8d5f8u, 0xf8d508u, 0xf8d519u, 0xf8d52bu, 0xf8e7d5u, 0xf8e7e7u, \
    0xf8e7f8u, 0xf8e708u, 0xf8e719u, 0xf8e72bu, 0xf8f8d5u, 0xf8f8e7u, 0xf8f8f8u, 0xf8f808u, \
    0xf8f819u, 0xf8f82bu, 0xf808d5u, 0xf808e7u, 0xf808f8u, 0xf80808u, 0xf80819u, 0xf8082bu, \
    0xf819d5u, 0xf819e7u, 0xf819f8u, 0xf81908u, 0xf81919u, 0xf8192bu, 0xf82bd5u, 0xf82be7u, \
    0xf82bf8u, 0xf82b08u, 0xf82b19u, 0xf82b2bu, 0x08d5d5u, 0x08d5e7u, 0x08d5f8u, 0x08d508u, \
    0x08d519u, 0x08d52bu, 0x08e7d5u, 0x08e7e7u, 0x08e7f8u, 0x08e708u, 0x08e719u, 0x08e72bu, \
    0x08f8d5u, 0x08f8e7u, 0x08f8f8u, 0x08f808u, 0x08f819u, 0x08f82bu, 0x0808d5u, 0x0808e7u, \
    0x0808f8u, 0x080808u, 0x080819u, 0x08082bu, 0x0819d5u, 0x0819e7u, 0x0819f8u, 0x081908u, \
    0x081919u, 0x08192bu, 0x082bd5u, 0x082be7u, 0x082bf8u, 0x082b08u, 0x082b19u, 0x082b2bu, \
    0x19d5d5u, 0x19d5e7u, 0x19d5f8u, 0x19d508u, 0x19d519u, 0x19d52bu, 0x19e7d5u, 0x19e7e7u, \
    0x19e7f8u, 0x19e708u, 0x19e719u, 0x19e72bu, 0x19f8d5u, 0x19f8e7u, 0x19f8f8u, 0x19f808u, \
    0x19f819u, 0x19f82bu, 0x1908d5u, 0x1908e7u, 0x1908f8u, 0x190808u, 0x190819u, 0x19082bu, \
    0x1919d5u, 0x1919e7u, 0x1919f8u, 0x191908u, 0x191919u, 0x19192bu, 0x192bd5u, 0x192be7u, \
    0x192bf8u, 0x192b08u, 0x192b19u, 0x192b2bu, 0x2bd5d5u, 0x2bd5e7u, 0x2bd5f8u, 0x2bd508u, \
    0x2bd519u, 0x2bd52bu, 0x2be7d5u, 0x2be7e7u, 0x2be7f8u, 0x2be708u, 0x2be719u, 0x2be72bu, \
    0x2bf8d5u, 0x2bf8e7u, 0x2bf8f8u, 0x2bf808u, 0x2bf819u, 0x2bf82bu, 0x2b08d5u, 0x2b08e7u, \
    0x2b08f8u, 0x2b0808u, 0x2b0819u, 0x2b082bu, 0x2b19d5u, 0x2b19e7u, 0x2b19f8u, 0x2b1908u, \
    0x2b1919u, 0x2b192bu, 0x2b2bd5u, 0x2b2be7u, 0x2b2bf8u, 0x2b2b08u, 0x2b2b19u, 0x2b2b2bu, \
    0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, \
    0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, \
    0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, \
    0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, \
    0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u, 0x000000u

namespace sparse_w2_detail {

inline constexpr uint64_t h_iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
inline constexpr uint64_t h_iq2xs_grid[512] = {Q4_IQ2XS_GRID};
inline constexpr uint32_t h_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};
inline constexpr uint32_t h_base6_lut[256] = {NEMO_SPARSE_W2_BASE6_LUT};

inline constexpr size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

inline uint16_t u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
}

inline uint32_t u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline void store_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

inline void store_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

inline float host_half_to_float(uint16_t bits) {
    const uint32_t sign = uint32_t(bits >> 15) << 31;
    uint32_t exp = (bits >> 10) & 31u;
    uint32_t man = bits & 1023u;
    uint32_t out = 0;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            exp = 113;
            while (!(man & 1024u)) {
                man <<= 1;
                --exp;
            }
            out = sign | (exp << 23) | ((man & 1023u) << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (man << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint32_t host_signs8(uint32_t s7) {
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return (s7 & 127u) | ((p & 1u) << 7);
}

inline uint32_t encode_iq2_sym(uint32_t mag, uint32_t sign_bit) {
    const uint32_t mag_idx = (mag == 8u) ? 0u : (mag == 25u ? 1u : 2u);
    return sign_bit ? (2u - mag_idx) : (3u + mag_idx);
}

inline uint32_t encode_iq3_nib(uint32_t mag, uint32_t sign_bit) {
    const uint32_t mag_idx = (mag == 62u) ? 7u : ((mag - 4u) >> 3);
    return mag_idx | (sign_bit << 3);
}

inline int decode_iq3_nib(uint32_t nib) {
    const uint32_t m_idx = nib & 7u;
    const int mag = (m_idx == 7u) ? 62 : int(4u + 8u * m_idx);
    return (nib & 8u) ? -mag : mag;
}

inline constexpr int row_block_bytes(int type) {
    switch (type) {
    case 10: return 84;
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    default: return 0;
    }
}

} // namespace sparse_w2_detail

inline constexpr bool sparse_w2_supports(int type) {
    return type == 10 || type == 16 || type == 17 || type == 18;
}

inline bool sparse_w2_parse_flag(const char* raw) {
    if (!raw || !*raw) return true;
    std::string val;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p)
        val.push_back(static_cast<char>(std::tolower(*p)));
    if (val == "0" || val == "false" || val == "off" || val == "no") return false;
    if (val == "1" || val == "true" || val == "on" || val == "yes") return true;
    return true;
}

// Controlled by TINTERO_NEMOCHONK_SPARSE_W2 (default: enabled).
// Set to 0 / false / off / no for A/B comparison against the row-major dense W2 path.
inline bool sparse_w2_enabled() {
    return sparse_w2_parse_flag(std::getenv("TINTERO_NEMOCHONK_SPARSE_W2"));
}

struct SparseW2Layout {
    int type = 0;
    int rows = 0;
    int cols = 0;
    int n_blk = 0;
    int n_grp = 0;
    int group_cols = 0;
    size_t d_blk_stride = 0;
    size_t sc_grp_stride = 0;
    size_t qs_col_stride = 0;
    size_t d_off = 0;
    size_t sc_off = 0;
    size_t qs_off = 0;
    size_t total_bytes = 0;
};

inline SparseW2Layout sparse_w2_layout(int type, int rows, int cols) {
    if (!sparse_w2_supports(type) || rows <= 0 || cols <= 0 || (cols % 256) != 0)
        throw std::invalid_argument("unsupported NemoChonk sparse W2 type or dimensions");
    SparseW2Layout l{};
    l.type = type;
    l.rows = rows;
    l.cols = cols;
    l.n_blk = cols / 256;
    if (type == 10) {
        l.group_cols = 16;
        l.n_grp = cols / 16;
        l.d_blk_stride = sparse_w2_detail::align16(size_t(rows) * 4u);
        l.sc_grp_stride = sparse_w2_detail::align16(size_t(rows));
        l.qs_col_stride = sparse_w2_detail::align16(size_t((rows + 3) / 4));
    } else if (type == 16 || type == 17) {
        l.group_cols = (type == 16) ? 32 : 16;
        l.n_grp = cols / l.group_cols;
        l.d_blk_stride = sparse_w2_detail::align16(size_t(rows) * 2u);
        l.sc_grp_stride = sparse_w2_detail::align16(size_t((rows + 1) / 2));
        l.qs_col_stride = sparse_w2_detail::align16(size_t((rows + 2) / 3));
    } else {
        // type == 18 (IQ3_XXS)
        l.group_cols = 32;
        l.n_grp = cols / 32;
        l.d_blk_stride = sparse_w2_detail::align16(size_t(rows) * 2u);
        l.sc_grp_stride = sparse_w2_detail::align16(size_t((rows + 1) / 2));
        l.qs_col_stride = sparse_w2_detail::align16(size_t((rows + 1) / 2));
    }
    l.d_off = 0;
    const size_t d_bytes = size_t(l.n_blk) * l.d_blk_stride;
    l.sc_off = sparse_w2_detail::align16(d_bytes);
    const size_t sc_bytes = size_t(l.n_grp) * l.sc_grp_stride;
    l.qs_off = sparse_w2_detail::align16(l.sc_off + sc_bytes);
    const size_t qs_bytes = size_t(cols) * l.qs_col_stride;
    l.total_bytes = sparse_w2_detail::align16(l.qs_off + qs_bytes);
    return l;
}

// Warps per block. Small batches split the super-blocks across more warps for lower latency.
inline constexpr int sparse_w2_warps(int tokens, int n_blk) {
    return tokens <= 32 && n_blk == 16 ? 16 : n_blk >= 4 ? 4 : 1;
}

// Row total from the per-warp parts, part[w * stride]. FP32 addition is not associative, so every split must add
// the super-block sums in one order or a row's result would depend on the batch size: block b goes to part b % 4 in
// ascending order, then the four parts are added. A 4-warp block has already done the first step in its warps.
NEMO_SPARSE_W2_HD inline float sparse_w2_reduce(const float* part, int stride, int warps) {
    float total = 0.0f;
    for (int s = 0; s < (warps < 4 ? warps : 4); ++s) {
        float lane_sum = 0.0f;
        for (int w = s; w < warps; w += 4) lane_sum += part[w * stride];
        total = s ? total + lane_sum : lane_sum;
    }
    return total;
}

inline size_t sparse_w2_bytes(int type, int rows, int cols) {
    return sparse_w2_layout(type, rows, cols).total_bytes;
}

// Host repacker: converts row-major GGUF W2 [rows x cols] into column-major SparseW2Layout.
// Produces bit-identical bytes to repack_w2_col_major_gpu.
inline void repack_w2_col_major(int type, const uint8_t* src, uint8_t* dst, int rows, int cols) {
    using namespace sparse_w2_detail;
    const SparseW2Layout l = sparse_w2_layout(type, rows, cols);
    std::memset(dst, 0, l.total_bytes);
    const size_t blk_bytes = size_t(row_block_bytes(type));
    const size_t row_stride = size_t(l.n_blk) * blk_bytes;
    uint8_t* const d_sec = dst + l.d_off;
    uint8_t* const sc_sec = dst + l.sc_off;
    uint8_t* const qs_sec = dst + l.qs_off;

    if (type == 10) {
        for (int b = 0; b < l.n_blk; ++b) {
            uint8_t* d_dst = d_sec + size_t(b) * l.d_blk_stride;
            for (int r = 0; r < rows; ++r) {
                const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 84u;
                const uint32_t d_dmin = uint32_t(u16_le(blk + 80)) | (uint32_t(u16_le(blk + 82)) << 16);
                store_u32_le(d_dst + size_t(r) * 4u, d_dmin);
                for (int lg = 0; lg < 16; ++lg)
                    sc_sec[size_t(b * 16 + lg) * l.sc_grp_stride + size_t(r)] = blk[lg];
            }
            for (int loc = 0; loc < 256; ++loc) {
                const int c = b * 256 + loc;
                uint8_t* q_dst = qs_sec + size_t(c) * l.qs_col_stride;
                const int qs_off = 16 + (loc >> 7) * 32 + (loc & 31);
                const int shift = 2 * ((loc >> 5) & 3);
                for (int r0 = 0; r0 < rows; r0 += 4) {
                    uint8_t packed = 0;
                    for (int k = 0; k < 4; ++k) {
                        const int r = r0 + k;
                        if (r < rows) {
                            const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 84u;
                            const uint32_t q = (uint32_t(blk[qs_off]) >> shift) & 3u;
                            packed |= static_cast<uint8_t>(q << (2 * k));
                        }
                    }
                    q_dst[r0 >> 2] = packed;
                }
            }
        }
    } else if (type == 16) {
        for (int b = 0; b < l.n_blk; ++b) {
            uint8_t* d_dst = d_sec + size_t(b) * l.d_blk_stride;
            for (int r = 0; r < rows; ++r) {
                const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 66u;
                store_u16_le(d_dst + size_t(r) * 2u, u16_le(blk));
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint8_t* sc_dst = sc_sec + size_t(b * 8 + ib32) * l.sc_grp_stride;
                for (int r0 = 0; r0 < rows; r0 += 2) {
                    const uint8_t* blk0 = src + size_t(r0) * row_stride + size_t(b) * 66u;
                    const uint32_t sc0 = (u32_le(blk0 + 2 + 8 * ib32 + 4) >> 28) & 15u;
                    uint32_t sc1 = 0;
                    if (r0 + 1 < rows) {
                        const uint8_t* blk1 = src + size_t(r0 + 1) * row_stride + size_t(b) * 66u;
                        sc1 = (u32_le(blk1 + 2 + 8 * ib32 + 4) >> 28) & 15u;
                    }
                    sc_dst[r0 >> 1] = static_cast<uint8_t>(sc0 | (sc1 << 4));
                }
            }
            for (int loc = 0; loc < 256; ++loc) {
                const int c = b * 256 + loc;
                uint8_t* q_dst = qs_sec + size_t(c) * l.qs_col_stride;
                const int ib32 = loc >> 5;
                const int ll = (loc >> 3) & 3;
                const int j = loc & 7;
                for (int r0 = 0; r0 < rows; r0 += 3) {
                    uint32_t s[3] = {3u, 3u, 3u};
                    for (int k = 0; k < 3; ++k) {
                        const int r = r0 + k;
                        if (r < rows) {
                            const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 66u;
                            const uint8_t* q = blk + 2 + 8 * ib32;
                            const uint32_t aux = u32_le(q + 4);
                            const uint32_t signs = host_signs8((aux >> (7 * ll)) & 127u);
                            const uint32_t mag = static_cast<uint32_t>((h_iq2xxs_grid[q[ll]] >> (8 * j)) & 0xffu);
                            s[k] = encode_iq2_sym(mag, (signs >> j) & 1u);
                        }
                    }
                    q_dst[r0 / 3] = static_cast<uint8_t>(s[0] + 6u * s[1] + 36u * s[2]);
                }
            }
        }
    } else if (type == 17) {
        for (int b = 0; b < l.n_blk; ++b) {
            uint8_t* d_dst = d_sec + size_t(b) * l.d_blk_stride;
            for (int r = 0; r < rows; ++r) {
                const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 74u;
                store_u16_le(d_dst + size_t(r) * 2u, u16_le(blk));
            }
            for (int lg = 0; lg < 16; ++lg) {
                const int ib32 = lg >> 1;
                const int shift = 4 * (lg & 1);
                uint8_t* sc_dst = sc_sec + size_t(b * 16 + lg) * l.sc_grp_stride;
                for (int r0 = 0; r0 < rows; r0 += 2) {
                    const uint8_t* blk0 = src + size_t(r0) * row_stride + size_t(b) * 74u;
                    const uint32_t sc0 = (uint32_t(blk0[66 + ib32]) >> shift) & 15u;
                    uint32_t sc1 = 0;
                    if (r0 + 1 < rows) {
                        const uint8_t* blk1 = src + size_t(r0 + 1) * row_stride + size_t(b) * 74u;
                        sc1 = (uint32_t(blk1[66 + ib32]) >> shift) & 15u;
                    }
                    sc_dst[r0 >> 1] = static_cast<uint8_t>(sc0 | (sc1 << 4));
                }
            }
            for (int loc = 0; loc < 256; ++loc) {
                const int c = b * 256 + loc;
                uint8_t* q_dst = qs_sec + size_t(c) * l.qs_col_stride;
                const int g8 = loc >> 3;
                const int j = loc & 7;
                for (int r0 = 0; r0 < rows; r0 += 3) {
                    uint32_t s[3] = {3u, 3u, 3u};
                    for (int k = 0; k < 3; ++k) {
                        const int r = r0 + k;
                        if (r < rows) {
                            const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 74u;
                            const uint32_t qv = u16_le(blk + 2 + 2 * g8);
                            const uint32_t signs = host_signs8(qv >> 9);
                            const uint32_t mag = static_cast<uint32_t>((h_iq2xs_grid[qv & 511u] >> (8 * j)) & 0xffu);
                            s[k] = encode_iq2_sym(mag, (signs >> j) & 1u);
                        }
                    }
                    q_dst[r0 / 3] = static_cast<uint8_t>(s[0] + 6u * s[1] + 36u * s[2]);
                }
            }
        }
    } else {
        // type == 18 (IQ3_XXS)
        for (int b = 0; b < l.n_blk; ++b) {
            uint8_t* d_dst = d_sec + size_t(b) * l.d_blk_stride;
            for (int r = 0; r < rows; ++r) {
                const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 98u;
                store_u16_le(d_dst + size_t(r) * 2u, u16_le(blk));
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint8_t* sc_dst = sc_sec + size_t(b * 8 + ib32) * l.sc_grp_stride;
                for (int r0 = 0; r0 < rows; r0 += 2) {
                    const uint8_t* blk0 = src + size_t(r0) * row_stride + size_t(b) * 98u;
                    const uint32_t sc0 = (u32_le(blk0 + 66 + 4 * ib32) >> 28) & 15u;
                    uint32_t sc1 = 0;
                    if (r0 + 1 < rows) {
                        const uint8_t* blk1 = src + size_t(r0 + 1) * row_stride + size_t(b) * 98u;
                        sc1 = (u32_le(blk1 + 66 + 4 * ib32) >> 28) & 15u;
                    }
                    sc_dst[r0 >> 1] = static_cast<uint8_t>(sc0 | (sc1 << 4));
                }
            }
            for (int loc = 0; loc < 256; ++loc) {
                const int c = b * 256 + loc;
                uint8_t* q_dst = qs_sec + size_t(c) * l.qs_col_stride;
                const int g8 = loc >> 3;
                const int ib32 = loc >> 5;
                const int ll = g8 & 3;
                const int j = loc & 7;
                for (int r0 = 0; r0 < rows; r0 += 2) {
                    uint32_t n0 = 0, n1 = 0;
                    {
                        const uint8_t* blk = src + size_t(r0) * row_stride + size_t(b) * 98u;
                        const uint32_t aux = u32_le(blk + 66 + 4 * ib32);
                        const uint32_t signs = host_signs8((aux >> (7 * ll)) & 127u);
                        const uint32_t gidx = blk[2 + 2 * g8 + (j >> 2)];
                        const uint32_t mag = (h_iq3xxs_grid[gidx] >> (8 * (j & 3))) & 0xffu;
                        n0 = encode_iq3_nib(mag, (signs >> j) & 1u);
                    }
                    if (r0 + 1 < rows) {
                        const uint8_t* blk = src + size_t(r0 + 1) * row_stride + size_t(b) * 98u;
                        const uint32_t aux = u32_le(blk + 66 + 4 * ib32);
                        const uint32_t signs = host_signs8((aux >> (7 * ll)) & 127u);
                        const uint32_t gidx = blk[2 + 2 * g8 + (j >> 2)];
                        const uint32_t mag = (h_iq3xxs_grid[gidx] >> (8 * (j & 3))) & 0xffu;
                        n1 = encode_iq3_nib(mag, (signs >> j) & 1u);
                    }
                    q_dst[r0 >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
                }
            }
        }
    }
}

// Host FP64 dequantizer for one weight (r, c) from row-major GGUF W2.
inline double dequant_row_major_at(int type, const uint8_t* src, int rows, int cols, int r, int c) {
    using namespace sparse_w2_detail;
    (void)rows;
    const int n_blk = cols / 256;
    const int b = c >> 8;
    const int loc = c & 255;
    const size_t blk_bytes = size_t(row_block_bytes(type));
    const uint8_t* blk = src + (size_t(r) * size_t(n_blk) + size_t(b)) * blk_bytes;
    if (type == 10) {
        const double d = host_half_to_float(u16_le(blk + 80));
        const double dmin = host_half_to_float(u16_le(blk + 82));
        const uint8_t sc = blk[loc >> 4];
        const uint32_t q = (uint32_t(blk[16 + (loc >> 7) * 32 + (loc & 31)]) >> (2 * ((loc >> 5) & 3))) & 3u;
        return d * double(sc & 15u) * double(q) - dmin * double(sc >> 4);
    } else if (type == 16) {
        const int ib32 = loc >> 5, ll = (loc >> 3) & 3, j = loc & 7;
        const double d = host_half_to_float(u16_le(blk));
        const uint8_t* q = blk + 2 + 8 * ib32;
        const uint32_t aux = u32_le(q + 4);
        const double db = d * (0.5 + double(aux >> 28)) * 0.25;
        const uint32_t signs = host_signs8((aux >> (7 * ll)) & 127u);
        const double mag = double((h_iq2xxs_grid[q[ll]] >> (8 * j)) & 0xffu);
        return db * (((signs >> j) & 1u) ? -mag : mag);
    } else if (type == 17) {
        const int ib32 = loc >> 5, ll = (loc >> 3) & 3, j = loc & 7;
        const double d = host_half_to_float(u16_le(blk));
        const uint32_t qv = u16_le(blk + 2 + 2 * (4 * ib32 + ll));
        const uint32_t sc = (uint32_t(blk[66 + ib32]) >> (4 * (ll >> 1))) & 15u;
        const double db = d * (0.5 + double(sc)) * 0.25;
        const uint32_t signs = host_signs8(qv >> 9);
        const double mag = double((h_iq2xs_grid[qv & 511u] >> (8 * j)) & 0xffu);
        return db * (((signs >> j) & 1u) ? -mag : mag);
    } else {
        // type == 18 (IQ3_XXS)
        const int g8 = loc >> 3, ib32 = loc >> 5, ll = g8 & 3, j = loc & 7;
        const double d = host_half_to_float(u16_le(blk));
        const uint32_t aux = u32_le(blk + 66 + 4 * ib32);
        const double db = d * (0.5 + double(aux >> 28)) * 0.5;
        const uint32_t signs = host_signs8((aux >> (7 * ll)) & 127u);
        const uint32_t gidx = blk[2 + 2 * g8 + (j >> 2)];
        const double mag = double((h_iq3xxs_grid[gidx] >> (8 * (j & 3))) & 0xffu);
        return db * (((signs >> j) & 1u) ? -mag : mag);
    }
}

// Host FP64 dequantizer for one weight (r, c) from column-major repacked W2.
inline double dequant_col_major_at(int type, const uint8_t* col_data, int rows, int cols, int r, int c) {
    using namespace sparse_w2_detail;
    const SparseW2Layout l = sparse_w2_layout(type, rows, cols);
    const int b = c >> 8;
    const uint8_t* d_sec = col_data + l.d_off + size_t(b) * l.d_blk_stride;
    const uint8_t* q_col = col_data + l.qs_off + size_t(c) * l.qs_col_stride;
    if (type == 10) {
        const uint32_t d_dmin = u32_le(d_sec + size_t(r) * 4u);
        const double d = host_half_to_float(static_cast<uint16_t>(d_dmin & 0xffffu));
        const double dmin = host_half_to_float(static_cast<uint16_t>(d_dmin >> 16));
        const uint8_t sc = col_data[l.sc_off + size_t(c >> 4) * l.sc_grp_stride + size_t(r)];
        const uint32_t q = (uint32_t(q_col[r >> 2]) >> (2 * (r & 3))) & 3u;
        return d * double(sc & 15u) * double(q) - dmin * double(sc >> 4);
    } else if (type == 16 || type == 17) {
        const double d = host_half_to_float(u16_le(d_sec + size_t(r) * 2u));
        const int g = (type == 16) ? (c >> 5) : (c >> 4);
        const uint8_t sc_byte = col_data[l.sc_off + size_t(g) * l.sc_grp_stride + size_t(r >> 1)];
        const uint32_t sc = (uint32_t(sc_byte) >> (4 * (r & 1))) & 15u;
        const uint32_t w3 = h_base6_lut[q_col[r / 3]];
        const int8_t signed_mag = static_cast<int8_t>((w3 >> (8 * (r % 3))) & 0xffu);
        return d * (0.5 + double(sc)) * 0.25 * double(signed_mag);
    } else {
        const double d = host_half_to_float(u16_le(d_sec + size_t(r) * 2u));
        const int g = c >> 5;
        const uint8_t sc_byte = col_data[l.sc_off + size_t(g) * l.sc_grp_stride + size_t(r >> 1)];
        const uint32_t sc = (uint32_t(sc_byte) >> (4 * (r & 1))) & 15u;
        const uint32_t nib = (uint32_t(q_col[r >> 1]) >> (4 * (r & 1))) & 15u;
        return d * (0.5 + double(sc)) * 0.5 * double(decode_iq3_nib(nib));
    }
}

// Host FP64 reference GEMV directly on row-major GGUF W2.
inline void dense_w2_gemv_host_fp64(int type, const uint8_t* row_data, int rows, int cols,
                                    const float* x, double* y) {
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int c = 0; c < cols; ++c) {
            if (x[c] != 0.0f) acc += dequant_row_major_at(type, row_data, rows, cols, r, c) * double(x[c]);
        }
        y[r] = acc;
    }
}

// Host FP32 sparse GEMV on column-major repacked W2. Mirrors the GPU kernel's accumulation order for the split
// it would use with `tokens` rows in the batch.
inline void sparse_w2_gemv_host(int type, const uint8_t* col_data, int rows, int cols,
                                const float* x, float* y, int tokens = 1) {
    using namespace sparse_w2_detail;
    const SparseW2Layout l = sparse_w2_layout(type, rows, cols);
    const int warps = sparse_w2_warps(tokens, l.n_blk);
    std::vector<float> part(size_t(warps) * size_t(rows), 0.0f), acc(static_cast<size_t>(rows));
    const int local_groups = 256 / l.group_cols;
    for (int b = 0; b < l.n_blk; ++b) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        bool any_in_blk = false;
        for (int loc = 0; loc < 256; ++loc) {
            if (x[b * 256 + loc] != 0.0f) {
                any_in_blk = true;
                break;
            }
        }
        if (!any_in_blk) continue;
        const uint8_t* d_ptr = col_data + l.d_off + size_t(b) * l.d_blk_stride;
        for (int lg = 0; lg < local_groups; ++lg) {
            int active_cols[32];
            float active_vals[32];
            int nnz = 0;
            const int base_c = b * 256 + lg * l.group_cols;
            for (int k = 0; k < l.group_cols; ++k) {
                const float xv = x[base_c + k];
                if (xv != 0.0f) {
                    active_cols[nnz] = base_c + k;
                    active_vals[nnz] = xv;
                    ++nnz;
                }
            }
            if (!nnz) continue;
            const int g = b * local_groups + lg;
            const uint8_t* sc_ptr = col_data + l.sc_off + size_t(g) * l.sc_grp_stride;
            if (type == 10) {
                float gx = 0.0f;
                for (int i = 0; i < nnz; ++i) gx += active_vals[i];
                for (int r = 0; r < rows; ++r) {
                    const uint32_t d_dmin = u32_le(d_ptr + size_t(r) * 4u);
                    const float d = host_half_to_float(static_cast<uint16_t>(d_dmin & 0xffffu));
                    const float dmin = host_half_to_float(static_cast<uint16_t>(d_dmin >> 16));
                    const uint8_t sc = sc_ptr[r];
                    const float s = d * float(sc & 15u);
                    const float m = dmin * float(sc >> 4);
                    float gsum = 0.0f;
                    for (int i = 0; i < nnz; ++i) {
                        const uint8_t* q_col = col_data + l.qs_off + size_t(active_cols[i]) * l.qs_col_stride;
                        const uint32_t q = (uint32_t(q_col[r >> 2]) >> (2 * (r & 3))) & 3u;
                        gsum = std::fma(active_vals[i], float(q), gsum);
                    }
                    acc[size_t(r)] = std::fma(s, gsum, std::fma(-m, gx, acc[size_t(r)]));
                }
            } else if (type == 16 || type == 17) {
                for (int r = 0; r < rows; ++r) {
                    const float d = host_half_to_float(u16_le(d_ptr + size_t(r) * 2u));
                    const uint32_t sc = (uint32_t(sc_ptr[r >> 1]) >> (4 * (r & 1))) & 15u;
                    const float eff = d * (0.5f + float(sc)) * 0.25f;
                    float gsum = 0.0f;
                    for (int i = 0; i < nnz; ++i) {
                        const uint8_t* q_col = col_data + l.qs_off + size_t(active_cols[i]) * l.qs_col_stride;
                        const uint32_t w3 = h_base6_lut[q_col[r / 3]];
                        const int8_t smag = static_cast<int8_t>((w3 >> (8 * (r % 3))) & 0xffu);
                        gsum = std::fma(active_vals[i], float(smag), gsum);
                    }
                    acc[size_t(r)] = std::fma(eff, gsum, acc[size_t(r)]);
                }
            } else {
                for (int r = 0; r < rows; ++r) {
                    const float d = host_half_to_float(u16_le(d_ptr + size_t(r) * 2u));
                    const uint32_t sc = (uint32_t(sc_ptr[r >> 1]) >> (4 * (r & 1))) & 15u;
                    const float eff = d * (0.5f + float(sc)) * 0.5f;
                    float gsum = 0.0f;
                    for (int i = 0; i < nnz; ++i) {
                        const uint8_t* q_col = col_data + l.qs_off + size_t(active_cols[i]) * l.qs_col_stride;
                        const uint32_t nib = (uint32_t(q_col[r >> 1]) >> (4 * (r & 1))) & 15u;
                        gsum = std::fma(active_vals[i], float(decode_iq3_nib(nib)), gsum);
                    }
                    acc[size_t(r)] = std::fma(eff, gsum, acc[size_t(r)]);
                }
            }
        }
        for (int r = 0; r < rows; ++r) part[size_t(b % warps) * size_t(rows) + size_t(r)] += acc[size_t(r)];
    }
    for (int r = 0; r < rows; ++r) y[r] = sparse_w2_reduce(part.data() + r, rows, warps);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace sparse_w2_detail {

static __device__ const uint64_t d_iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
static __device__ const uint64_t d_iq2xs_grid[512] = {Q4_IQ2XS_GRID};
static __device__ const uint32_t d_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};
static __device__ const uint32_t d_base6_lut[256] = {NEMO_SPARSE_W2_BASE6_LUT};

__device__ __forceinline__ uint16_t d_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
}

__device__ __forceinline__ uint32_t d_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ uint32_t d_signs8(uint32_t s7) {
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
}

__device__ __forceinline__ uint32_t d_encode_iq2_sym(uint32_t mag, uint32_t sign_bit) {
    const uint32_t mag_idx = (mag == 8u) ? 0u : (mag == 25u ? 1u : 2u);
    return sign_bit ? (2u - mag_idx) : (3u + mag_idx);
}

__device__ __forceinline__ uint32_t d_encode_iq3_nib(uint32_t mag, uint32_t sign_bit) {
    const uint32_t mag_idx = (mag == 62u) ? 7u : ((mag - 4u) >> 3);
    return mag_idx | (sign_bit << 3);
}

__device__ __forceinline__ float d_decode_iq3_nib_f(uint32_t nib) {
    const uint32_t m_idx = nib & 7u;
    const int mag = (m_idx == 7u) ? 62 : int(4u + 8u * m_idx);
    return float((nib & 8u) ? -mag : mag);
}

// GPU repacker: one 256-thread block handles one (row_tile, 256-col super-block b).
// Every output byte in d, sc, and qs is written by a unique thread without atomics or barriers.
template <int Type>
__global__ void repack_w2_col_major_kernel(const uint8_t* __restrict__ src,
                                           uint8_t* __restrict__ dst,
                                           SparseW2Layout l) {
    constexpr int RPack = (Type == 10) ? 4 : (Type == 18 ? 2 : 6);
    constexpr size_t BlkBytes = (Type == 10) ? 84u : (Type == 16 ? 66u : (Type == 17 ? 74u : 98u));
    const int tile = int(blockIdx.x);
    const int b = int(blockIdx.y);
    const int loc = int(threadIdx.x); // 0..255
    const int r0 = tile * RPack;
    const int rows = l.rows;
    const size_t row_stride = size_t(l.n_blk) * BlkBytes;
    const bool is_last_tile = (r0 + RPack >= rows);

    uint8_t* const d_blk = dst + l.d_off + size_t(b) * l.d_blk_stride;
    uint8_t* const sc_sec = dst + l.sc_off;
    uint8_t* const qs_sec = dst + l.qs_off;

    // 1. Repack super-block FP16 scale(s) d (and dmin for Q2_K).
    if (loc < RPack) {
        const int r = r0 + loc;
        if (r < rows) {
            const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * BlkBytes;
            if constexpr (Type == 10) {
                const uint32_t d_dmin = uint32_t(d_u16_le(blk + 80)) | (uint32_t(d_u16_le(blk + 82)) << 16);
                reinterpret_cast<uint32_t*>(d_blk)[r] = d_dmin;
            } else {
                reinterpret_cast<uint16_t*>(d_blk)[r] = d_u16_le(blk);
            }
        }
    }
    if (is_last_tile && loc == 0) {
        const size_t used_d = size_t(rows) * (Type == 10 ? 4u : 2u);
        for (size_t off = used_d; off < l.d_blk_stride; ++off) d_blk[off] = 0;
    }

    // 2. Repack sub-group scales sc.
    constexpr int LocalGroups = (Type == 10 || Type == 17) ? 16 : 8;
    if (loc < LocalGroups) {
        const int g = b * LocalGroups + loc;
        uint8_t* sc_grp = sc_sec + size_t(g) * l.sc_grp_stride;
        if constexpr (Type == 10) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = r0 + k;
                if (r < rows) {
                    const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 84u;
                    sc_grp[r] = blk[loc];
                }
            }
            if (is_last_tile) {
                for (size_t off = size_t(rows); off < l.sc_grp_stride; ++off) sc_grp[off] = 0;
            }
        } else {
            // 2 rows per byte (RPack is 2 for IQ3_XXS and 6 for IQ2_XXS/IQ2_XS).
            #pragma unroll
            for (int p = 0; p < RPack / 2; ++p) {
                const int ra = r0 + 2 * p;
                if (ra < rows) {
                    auto read_sc = [&](int r) -> uint32_t {
                        const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * BlkBytes;
                        if constexpr (Type == 16) {
                            return (d_u32_le(blk + 2 + 8 * loc + 4) >> 28) & 15u;
                        } else if constexpr (Type == 17) {
                            const int ib32 = loc >> 1;
                            return (uint32_t(blk[66 + ib32]) >> (4 * (loc & 1))) & 15u;
                        } else {
                            return (d_u32_le(blk + 66 + 4 * loc) >> 28) & 15u;
                        }
                    };
                    const uint32_t sc0 = read_sc(ra);
                    const uint32_t sc1 = (ra + 1 < rows) ? read_sc(ra + 1) : 0u;
                    sc_grp[ra >> 1] = static_cast<uint8_t>(sc0 | (sc1 << 4));
                }
            }
            if (is_last_tile) {
                const size_t used_sc = size_t((rows + 1) / 2);
                for (size_t off = used_sc; off < l.sc_grp_stride; ++off) sc_grp[off] = 0;
            }
        }
    }

    // 3. Repack column-major quantized weights qs for column c = b * 256 + loc.
    const int c = b * 256 + loc;
    uint8_t* q_col = qs_sec + size_t(c) * l.qs_col_stride;
    if constexpr (Type == 10) {
        const int qs_off = 16 + (loc >> 7) * 32 + (loc & 31);
        const int shift = 2 * ((loc >> 5) & 3);
        uint8_t packed = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = r0 + k;
            if (r < rows) {
                const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 84u;
                const uint32_t q = (uint32_t(blk[qs_off]) >> shift) & 3u;
                packed |= static_cast<uint8_t>(q << (2 * k));
            }
        }
        q_col[r0 >> 2] = packed;
        if (is_last_tile) {
            const size_t used_q = size_t((rows + 3) / 4);
            for (size_t off = used_q; off < l.qs_col_stride; ++off) q_col[off] = 0;
        }
    } else if constexpr (Type == 16 || Type == 17) {
        const int ib32 = loc >> 5;
        const int ll = (loc >> 3) & 3;
        const int g8 = loc >> 3;
        const int j = loc & 7;
        auto read_sym = [&](int r) -> uint32_t {
            if (r >= rows) return 3u;
            const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * BlkBytes;
            if constexpr (Type == 16) {
                const uint8_t* q = blk + 2 + 8 * ib32;
                const uint32_t aux = d_u32_le(q + 4);
                const uint32_t signs = d_signs8((aux >> (7 * ll)) & 127u);
                const uint64_t gv = __ldg(d_iq2xxs_grid + q[ll]);
                const uint32_t mag = static_cast<uint32_t>((gv >> (8 * j)) & 0xffu);
                return d_encode_iq2_sym(mag, (signs >> j) & 1u);
            } else {
                const uint32_t qv = d_u16_le(blk + 2 + 2 * g8);
                const uint32_t signs = d_signs8(qv >> 9);
                const uint64_t gv = __ldg(d_iq2xs_grid + (qv & 511u));
                const uint32_t mag = static_cast<uint32_t>((gv >> (8 * j)) & 0xffu);
                return d_encode_iq2_sym(mag, (signs >> j) & 1u);
            }
        };
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int ra = r0 + 3 * p;
            if (ra < rows) {
                const uint32_t s0 = read_sym(ra + 0);
                const uint32_t s1 = read_sym(ra + 1);
                const uint32_t s2 = read_sym(ra + 2);
                q_col[ra / 3] = static_cast<uint8_t>(s0 + 6u * s1 + 36u * s2);
            }
        }
        if (is_last_tile) {
            const size_t used_q = size_t((rows + 2) / 3);
            for (size_t off = used_q; off < l.qs_col_stride; ++off) q_col[off] = 0;
        }
    } else {
        // type == 18 (IQ3_XXS)
        const int g8 = loc >> 3;
        const int ib32 = loc >> 5;
        const int ll = g8 & 3;
        const int j = loc & 7;
        auto read_nib = [&](int r) -> uint32_t {
            if (r >= rows) return 0u;
            const uint8_t* blk = src + size_t(r) * row_stride + size_t(b) * 98u;
            const uint32_t aux = d_u32_le(blk + 66 + 4 * ib32);
            const uint32_t signs = d_signs8((aux >> (7 * ll)) & 127u);
            const uint32_t gidx = blk[2 + 2 * g8 + (j >> 2)];
            const uint32_t mag = (__ldg(d_iq3xxs_grid + gidx) >> (8 * (j & 3))) & 0xffu;
            return d_encode_iq3_nib(mag, (signs >> j) & 1u);
        };
        const uint32_t n0 = read_nib(r0);
        const uint32_t n1 = read_nib(r0 + 1);
        q_col[r0 >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
        if (is_last_tile) {
            const size_t used_q = size_t((rows + 1) / 2);
            for (size_t off = used_q; off < l.qs_col_stride; ++off) q_col[off] = 0;
        }
    }
}

// Sparse column-major W2 GEMV kernel (1 packed weight byte per lane = 32 contiguous bytes/warp,
// Split-K across NW warps per block). Each warp scans its assigned 256-column super-blocks with
// __ballot_sync, iterates active columns in strictly ascending order via __ffs + __shfl_sync
// (zero shared memory in the inner loop), groups scale loads per active 16/32-column sub-group,
// and reduces the per-super-block row sums in the order of sparse_w2_reduce, the same for every NW.
// Deterministic, zero atomics, full-wave-convergent for all `rows >= 1`.
template <int Type, int NW>
__global__ void sparse_w2_gemv_kernel(const uint8_t* __restrict__ w_single,
                                      const uint8_t* const* __restrict__ routes,
                                      SparseW2Layout l,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      const int* __restrict__ n_active,
                                      const int* __restrict__ out_slots) {
    constexpr int Rpt = (Type == 10) ? 4 : (Type == 18 ? 2 : 3);
    constexpr int GroupCols = (Type == 10 || Type == 17) ? 16 : 32;
    constexpr int LocalGroups = 256 / GroupCols;

    const int lane = int(threadIdx.x); // 0..31
    const int warp = int(threadIdx.y); // 0..NW-1
    const int tok = int(blockIdx.y);
    if (n_active && tok >= *n_active) return;
    const int out_tok = out_slots ? out_slots[tok] : tok;
    const int byte_idx = int(blockIdx.x) * 32 + lane;
    const int r0 = byte_idx * Rpt;
    const int rows = l.rows;
    const bool valid_byte = (r0 < rows);

    const uint8_t* const base = routes ? routes[tok] : w_single;
    const uint8_t* const d_sec = base + l.d_off;
    const uint8_t* const sc_sec = base + l.sc_off;
    const uint8_t* const qs_sec = base + l.qs_off;
    const float* const x_vec = x + size_t(tok) * size_t(l.cols);
    float* const y_vec = y + size_t(out_tok) * size_t(rows);

    float part[Rpt] = {};

    for (int b = warp; b < l.n_blk; b += NW) {
        float acc[Rpt] = {};
        bool d_loaded = false;
        if constexpr (Type == 10) {
            float d_val[4] = {}, dmin_val[4] = {};
            const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(d_sec + size_t(b) * l.d_blk_stride);
            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int base_c = b * 256 + ib32 * 32;
                const float xv = x_vec[base_c + lane];
                const unsigned mask = __ballot_sync(0xffffffffu, xv != 0.0f);
                if (!mask) continue;

                if (!d_loaded) {
                    if (r0 + 3 < rows) {
                        const uint4 dd4 = __ldg(reinterpret_cast<const uint4*>(d_ptr + r0));
                        const uint32_t dd[4] = {dd4.x, dd4.y, dd4.z, dd4.w};
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            d_val[k] = __half2float(__ushort_as_half(static_cast<uint16_t>(dd[k] & 0xffffu)));
                            dmin_val[k] = __half2float(__ushort_as_half(static_cast<uint16_t>(dd[k] >> 16)));
                        }
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int r = r0 + k;
                            if (r < rows) {
                                const uint32_t dd = __ldg(d_ptr + r);
                                d_val[k] = __half2float(__ushort_as_half(static_cast<uint16_t>(dd & 0xffffu)));
                                dmin_val[k] = __half2float(__ushort_as_half(static_cast<uint16_t>(dd >> 16)));
                            }
                        }
                    }
                    d_loaded = true;
                }

                #pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    unsigned sub = half_idx == 0 ? (mask & 0x0000ffffu) : (mask & 0xffff0000u);
                    if (!sub) continue;
                    const int g = b * LocalGroups + 2 * ib32 + half_idx;
                    const uint8_t* sc_ptr = sc_sec + size_t(g) * l.sc_grp_stride;
                    float s_val_r[4] = {}, m_val_r[4] = {};
                    if (r0 + 3 < rows) {
                        const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(sc_ptr + r0));
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t sc = (sc4 >> (8 * k)) & 0xffu;
                            s_val_r[k] = d_val[k] * float(sc & 15u);
                            m_val_r[k] = dmin_val[k] * float(sc >> 4);
                        }
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int r = r0 + k;
                            if (r < rows) {
                                const uint8_t sc = __ldg(sc_ptr + r);
                                s_val_r[k] = d_val[k] * float(sc & 15u);
                                m_val_r[k] = dmin_val[k] * float(sc >> 4);
                            }
                        }
                    }
                    float gsum[4] = {};
                    float gx = 0.0f;
                    while (sub) {
                        const int bit = __ffs(sub) - 1;
                        sub &= sub - 1u;
                        const float xc = __shfl_sync(0xffffffffu, xv, bit);
                        gx += xc;
                        if (valid_byte) {
                            const int col = base_c + bit;
                            const uint8_t q4 = __ldg(qs_sec + size_t(col) * l.qs_col_stride + size_t(byte_idx));
                            gsum[0] = fmaf(xc, float(q4 & 3u), gsum[0]);
                            gsum[1] = fmaf(xc, float((q4 >> 2) & 3u), gsum[1]);
                            gsum[2] = fmaf(xc, float((q4 >> 4) & 3u), gsum[2]);
                            gsum[3] = fmaf(xc, float((q4 >> 6) & 3u), gsum[3]);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[k] = fmaf(s_val_r[k], gsum[k], fmaf(-m_val_r[k], gx, acc[k]));
                }
            }
        } else if constexpr (Type == 16 || Type == 17) {
            float d_val[3] = {};
            const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(d_sec + size_t(b) * l.d_blk_stride);
            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int base_c = b * 256 + ib32 * 32;
                const float xv = x_vec[base_c + lane];
                const unsigned mask = __ballot_sync(0xffffffffu, xv != 0.0f);
                if (!mask) continue;

                if (!d_loaded) {
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const int r = r0 + k;
                        if (r < rows) d_val[k] = __half2float(__ushort_as_half(__ldg(d_ptr + r))) * 0.25f;
                    }
                    d_loaded = true;
                }

                constexpr int SubPasses = (Type == 17) ? 2 : 1;
                #pragma unroll
                for (int sp = 0; sp < SubPasses; ++sp) {
                    unsigned sub = (SubPasses == 1) ? mask : (sp == 0 ? (mask & 0x0000ffffu) : (mask & 0xffff0000u));
                    if (!sub) continue;
                    const int g = b * LocalGroups + ib32 * SubPasses + sp;
                    const uint8_t* sc_ptr = sc_sec + size_t(g) * l.sc_grp_stride;
                    float eff[3] = {};
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const int r = r0 + k;
                        if (r < rows) {
                            const uint32_t sc = (uint32_t(__ldg(sc_ptr + (r >> 1))) >> (4 * (r & 1))) & 15u;
                            eff[k] = d_val[k] * (0.5f + float(sc));
                        }
                    }
                    float gsum[3] = {};
                    while (sub) {
                        const int bit = __ffs(sub) - 1;
                        sub &= sub - 1u;
                        const float xc = __shfl_sync(0xffffffffu, xv, bit);
                        if (valid_byte) {
                            const int col = base_c + bit;
                            const uint8_t code = __ldg(qs_sec + size_t(col) * l.qs_col_stride + size_t(byte_idx));
                            const uint32_t w3 = __ldg(d_base6_lut + code);
                            gsum[0] = fmaf(xc, float(static_cast<int8_t>(w3)), gsum[0]);
                            gsum[1] = fmaf(xc, float(static_cast<int8_t>(w3 >> 8)), gsum[1]);
                            gsum[2] = fmaf(xc, float(static_cast<int8_t>(w3 >> 16)), gsum[2]);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) acc[k] = fmaf(eff[k], gsum[k], acc[k]);
                }
            }
        } else {
            // type == 18 (IQ3_XXS)
            float d_val[2] = {};
            const uint16_t* d_ptr = reinterpret_cast<const uint16_t*>(d_sec + size_t(b) * l.d_blk_stride);
            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int base_c = b * 256 + ib32 * 32;
                const float xv = x_vec[base_c + lane];
                unsigned sub = __ballot_sync(0xffffffffu, xv != 0.0f);
                if (!sub) continue;

                if (!d_loaded) {
                    if (r0 + 1 < rows) {
                        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(d_ptr + r0));
                        d_val[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(dd & 0xffffu))) * 0.5f;
                        d_val[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(dd >> 16))) * 0.5f;
                    } else if (r0 < rows) {
                        d_val[0] = __half2float(__ushort_as_half(__ldg(d_ptr + r0))) * 0.5f;
                    }
                    d_loaded = true;
                }

                const int g = b * LocalGroups + ib32;
                const uint8_t* sc_ptr = sc_sec + size_t(g) * l.sc_grp_stride;
                float eff[2] = {};
                if (valid_byte) {
                    const uint8_t sc_byte = __ldg(sc_ptr + byte_idx);
                    eff[0] = d_val[0] * (0.5f + float(sc_byte & 15u));
                    eff[1] = d_val[1] * (0.5f + float(sc_byte >> 4));
                }
                float gsum[2] = {};
                while (sub) {
                    const int bit = __ffs(sub) - 1;
                    sub &= sub - 1u;
                    const float xc = __shfl_sync(0xffffffffu, xv, bit);
                    if (valid_byte) {
                        const int col = base_c + bit;
                        const uint8_t packed = __ldg(qs_sec + size_t(col) * l.qs_col_stride + size_t(byte_idx));
                        gsum[0] = fmaf(xc, d_decode_iq3_nib_f(packed & 15u), gsum[0]);
                        gsum[1] = fmaf(xc, d_decode_iq3_nib_f(packed >> 4), gsum[1]);
                    }
                }
                acc[0] = fmaf(eff[0], gsum[0], acc[0]);
                acc[1] = fmaf(eff[1], gsum[1], acc[1]);
            }
        }
        #pragma unroll
        for (int k = 0; k < Rpt; ++k) part[k] += acc[k];
    }

    if constexpr (NW == 1) {
        #pragma unroll
        for (int k = 0; k < Rpt; ++k) {
            const int r = r0 + k;
            if (r < rows) y_vec[r] = part[k];
        }
    } else {
        __shared__ float s_part[NW][32 * Rpt];
        #pragma unroll
        for (int k = 0; k < Rpt; ++k) s_part[warp][lane * Rpt + k] = part[k];
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int k = 0; k < Rpt; ++k) {
                const int r = r0 + k;
                if (r < rows) y_vec[r] = sparse_w2_reduce(&s_part[0][lane * Rpt + k], 32 * Rpt, NW);
            }
        }
    }
}

} // namespace sparse_w2_detail

inline void repack_w2_col_major_gpu(int type, const uint8_t* d_src, uint8_t* d_dst,
                                    int rows, int cols, cudaStream_t stream = nullptr) {
    const SparseW2Layout l = sparse_w2_layout(type, rows, cols);
    auto launch = [&]<int Type, int RPack>() {
        const dim3 grid((rows + RPack - 1) / RPack, l.n_blk);
        sparse_w2_detail::repack_w2_col_major_kernel<Type><<<grid, 256, 0, stream>>>(d_src, d_dst, l);
    };
    switch (type) {
    case 10: launch.template operator()<10, 4>(); break;
    case 16: launch.template operator()<16, 6>(); break;
    case 17: launch.template operator()<17, 6>(); break;
    case 18: launch.template operator()<18, 2>(); break;
    default: throw std::invalid_argument("unsupported NemoChonk sparse W2 type");
    }
}

inline void sparse_w2_project(Weight w, const float* x, float* y, int tokens,
                              const uint8_t* const* routes = nullptr,
                              const int* n_active = nullptr,
                              const int* out_slots = nullptr,
                              cudaStream_t stream = nullptr) {
    if (tokens <= 0) return;
    const SparseW2Layout l = sparse_w2_layout(w.type, w.rows, w.cols);
    auto launch = [&]<int Type, int Rpt>() {
        const int rows_per_block = 32 * Rpt;
        const dim3 grid((w.rows + rows_per_block - 1) / rows_per_block, tokens);
        const int warps = sparse_w2_warps(tokens, l.n_blk);
        if (warps == 16) {
            sparse_w2_detail::sparse_w2_gemv_kernel<Type, 16><<<grid, dim3(32, 16), 0, stream>>>(
                w.data, routes, l, x, y, n_active, out_slots);
        } else if (warps == 4) {
            sparse_w2_detail::sparse_w2_gemv_kernel<Type, 4><<<grid, dim3(32, 4), 0, stream>>>(
                w.data, routes, l, x, y, n_active, out_slots);
        } else {
            sparse_w2_detail::sparse_w2_gemv_kernel<Type, 1><<<grid, dim3(32, 1), 0, stream>>>(
                w.data, routes, l, x, y, n_active, out_slots);
        }
    };
    switch (w.type) {
    case 10: launch.template operator()<10, 4>(); break;
    case 16: launch.template operator()<16, 3>(); break;
    case 17: launch.template operator()<17, 3>(); break;
    case 18: launch.template operator()<18, 2>(); break;
    default: throw std::invalid_argument("unsupported NemoChonk sparse W2 projection");
    }
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

#undef NEMO_SPARSE_W2_BASE6_LUT
#undef NEMO_SPARSE_W2_HD

} // namespace nemo
