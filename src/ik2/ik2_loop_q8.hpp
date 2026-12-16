#pragma once

// Per-row symmetric INT8 (Q8_ROW) quantization for looped-core message gate controllers
// (lp_down [R, 2*C], lp_forget [C, R], lp_gain [C, R]).
// Pure C++20 (no CUDA/HIP headers) so it can be shared between engine load, memory planning,
// and CPU-only unit tests across Linux, macOS, and Windows MSVC.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ik2::loop_q8 {

// Below this row amax, 127.0f / amax risks overflowing float32 or underflowing scale; treat row as zero.
inline constexpr float kMinScaleAmax = 1e-35f;

inline constexpr size_t align_up(size_t n, size_t align) {
    return align <= 1 ? n : ((n + align - 1) / align) * align;
}

// Binary Q8_ROW layout for a [rows, cols] row-major matrix:
//   [0 .. rows*4 - 1]                   : float scales[rows]
//   [rows*4 .. data_offset(rows) - 1]   : zero padding to 16-byte boundary
//   [data_offset(rows) .. end]          : int8_t weights[rows][row_stride(cols)], tail bytes [cols..stride) = 0
// Every row starts on an 8-byte boundary and the weight block starts on a 16-byte boundary,
// so int32 / uint2 vectorized GPU loads are unconditionally aligned for any (rows, cols).
inline constexpr size_t data_offset(int rows) {
    return rows > 0 ? align_up(static_cast<size_t>(rows) * sizeof(float), 16) : 0;
}

inline constexpr size_t row_stride(int cols) {
    return cols > 0 ? align_up(static_cast<size_t>(cols), 8) : 0;
}

inline constexpr size_t matrix_bytes(int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0;
    return data_offset(rows) + static_cast<size_t>(rows) * row_stride(cols);
}

// One core module holds D [R, 2*C], F [C, R], and G [C, R].
inline constexpr size_t module_q8_bytes(int rank, int C) {
    return matrix_bytes(rank, 2 * C) + 2 * matrix_bytes(C, rank);
}

// One core layer has 4 modules (q/attn, k, v, ffn/mlp).
inline constexpr size_t layer_q8_bytes(int rank, int C) {
    return 4 * module_q8_bytes(rank, C);
}

inline constexpr size_t module_f32_bytes(int rank, int C) {
    if (rank <= 0 || C <= 0) return 0;
    return (static_cast<size_t>(rank) * 2 * static_cast<size_t>(C) +
            2 * static_cast<size_t>(C) * static_cast<size_t>(rank)) *
           sizeof(float);
}

inline constexpr size_t layer_f32_bytes(int rank, int C) {
    return 4 * module_f32_bytes(rank, C);
}

inline constexpr size_t layer_bf16_bytes(int rank, int C) {
    return layer_f32_bytes(rank, C) / 2;
}

inline const float* scales_ptr(const uint8_t* blob) {
    return reinterpret_cast<const float*>(blob);
}

inline float* scales_ptr(uint8_t* blob) {
    return reinterpret_cast<float*>(blob);
}

inline const int8_t* weights_ptr(const uint8_t* blob, int rows) {
    return reinterpret_cast<const int8_t*>(blob + data_offset(rows));
}

inline int8_t* weights_ptr(uint8_t* blob, int rows) {
    return reinterpret_cast<int8_t*>(blob + data_offset(rows));
}

// Quantize row-major F32 [rows, cols] into pre-allocated Q8_ROW buffer of size matrix_bytes(rows, cols).
inline void quantize_f32_to_q8_row(const float* src, int rows, int cols, uint8_t* dst) {
    if (rows <= 0 || cols <= 0) return;
    const size_t doff = data_offset(rows);
    const size_t stride = row_stride(cols);
    const size_t sc_bytes = static_cast<size_t>(rows) * sizeof(float);
    if (doff > sc_bytes) std::memset(dst + sc_bytes, 0, doff - sc_bytes);

    float* scales = scales_ptr(dst);
    int8_t* weights = weights_ptr(dst, rows);

    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * static_cast<size_t>(cols);
        int8_t* dr = weights + static_cast<size_t>(r) * stride;
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float v = sr[c];
            if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
        }
        if (amax > kMinScaleAmax) {
            scales[r] = amax * (1.0f / 127.0f);
            const float inv = 127.0f / amax;
            for (int c = 0; c < cols; ++c) {
                const float v = sr[c];
                const float vf = std::isfinite(v) ? v : 0.0f;
                int q = static_cast<int>(std::nearbyint(vf * inv));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                dr[c] = static_cast<int8_t>(q);
            }
        } else {
            scales[r] = 0.0f;
            std::memset(dr, 0, static_cast<size_t>(cols));
        }
        for (size_t c = static_cast<size_t>(cols); c < stride; ++c) dr[c] = 0;
    }
}

inline std::vector<uint8_t> quantize_f32_to_q8_row(const std::vector<float>& src, int rows, int cols) {
    std::vector<uint8_t> out(matrix_bytes(rows, cols), 0);
    if (!out.empty()) quantize_f32_to_q8_row(src.data(), rows, cols, out.data());
    return out;
}

// Dequantize Q8_ROW [rows, cols] into row-major F32 [rows, cols].
inline void dequantize_q8_row_to_f32(const uint8_t* src, int rows, int cols, float* dst) {
    if (rows <= 0 || cols <= 0) return;
    const size_t stride = row_stride(cols);
    const float* scales = scales_ptr(src);
    const int8_t* weights = weights_ptr(src, rows);
    for (int r = 0; r < rows; ++r) {
        const float sc = scales[r];
        const int8_t* wr = weights + static_cast<size_t>(r) * stride;
        float* dr = dst + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) dr[c] = static_cast<float>(wr[c]) * sc;
    }
}

// Single-row Q8_ROW dot product against an F32 vector x[cols].
inline float dot_q8_row_f32(const uint8_t* blob, int rows, int cols, int row, const float* x) {
    const float sc = scales_ptr(blob)[row];
    if (sc == 0.0f) return 0.0f;
    const size_t stride = row_stride(cols);
    const int8_t* wr = weights_ptr(blob, rows) + static_cast<size_t>(row) * stride;
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) acc += static_cast<float>(wr[c]) * x[c];
    return acc * sc;
}

// Exact CPU model of the 2-limb INT8 DP4A dot product used by the prefill Q8 apply kernel.
// Quantizes activation g[R] into two signed INT8 limbs (hi + lo/254), keeping ~16-bit precision
// on g even under strong outliers, then accumulates exact int32 products with Q8_ROW weights.
inline void quantize_two_limb_i8(const float* g, int R, int8_t* q_hi, int8_t* q_lo, float& scale_out) {
    float amax = 0.0f;
    for (int r = 0; r < R; ++r) {
        const float v = g[r];
        if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
    }
    if (amax <= kMinScaleAmax) {
        scale_out = 0.0f;
        for (int r = 0; r < R; ++r) q_hi[r] = 0, q_lo[r] = 0;
        return;
    }
    scale_out = amax * (1.0f / 127.0f);
    const float inv_hi = 127.0f / amax;
    for (int r = 0; r < R; ++r) {
        const float v = std::isfinite(g[r]) ? g[r] : 0.0f;
        const float qf = v * inv_hi;
        int hi = static_cast<int>(std::nearbyint(qf));
        if (hi < -127) hi = -127;
        if (hi > 127) hi = 127;
        int lo = static_cast<int>(std::nearbyint((qf - static_cast<float>(hi)) * 254.0f));
        if (lo < -127) lo = -127;
        if (lo > 127) lo = 127;
        q_hi[r] = static_cast<int8_t>(hi);
        q_lo[r] = static_cast<int8_t>(lo);
    }
}

// Full CPU reference loop gate over T tokens:
//   g = D [rms(x); rms(m)]              (D [R, 2*C], F [C, R], G [C, R])
//   y = (1 - tanh(F g)) x + tanh(G g) m
inline void loop_gate_f64_ref(const float* x, const float* m, const float* D, const float* F_cr, const float* G_cr,
                              int T, int C, int R, float eps, double* y) {
    std::vector<double> g(static_cast<size_t>(R));
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(C);
        const float* mr = m + static_cast<size_t>(t) * static_cast<size_t>(C);
        double* yr = y + static_cast<size_t>(t) * static_cast<size_t>(C);
        double sx = 0.0, sm = 0.0;
        for (int c = 0; c < C; ++c) {
            sx += static_cast<double>(xr[c]) * xr[c];
            sm += static_cast<double>(mr[c]) * mr[c];
        }
        const double rx = 1.0 / std::sqrt(sx / static_cast<double>(C) + static_cast<double>(eps));
        const double rm = 1.0 / std::sqrt(sm / static_cast<double>(C) + static_cast<double>(eps));
        for (int r = 0; r < R; ++r) {
            const float* dr = D + static_cast<size_t>(r) * static_cast<size_t>(2 * C);
            double ax = 0.0, am = 0.0;
            for (int c = 0; c < C; ++c) {
                ax += static_cast<double>(dr[c]) * xr[c];
                am += static_cast<double>(dr[C + c]) * mr[c];
            }
            g[static_cast<size_t>(r)] = rx * ax + rm * am;
        }
        for (int c = 0; c < C; ++c) {
            const float* fr = F_cr + static_cast<size_t>(c) * static_cast<size_t>(R);
            const float* gr = G_cr + static_cast<size_t>(c) * static_cast<size_t>(R);
            double f = 0.0, gn = 0.0;
            for (int r = 0; r < R; ++r) {
                f += static_cast<double>(fr[r]) * g[static_cast<size_t>(r)];
                gn += static_cast<double>(gr[r]) * g[static_cast<size_t>(r)];
            }
            yr[c] = (1.0 - std::tanh(f)) * static_cast<double>(xr[c]) + std::tanh(gn) * static_cast<double>(mr[c]);
        }
    }
}

// CPU evaluation of Q8_ROW loop gate (both decode-style FP32 g and prefill-style 2-limb DP4A g).
inline void loop_gate_q8_cpu(const float* x, const float* m, const uint8_t* D_q8, const uint8_t* F_q8,
                             const uint8_t* G_q8, int T, int C, int R, float eps, float* y, bool two_limb_dp4a = false) {
    const float* d_sc = scales_ptr(D_q8);
    const int8_t* d_w = weights_ptr(D_q8, R);
    const size_t d_stride = row_stride(2 * C);
    const float* f_sc = scales_ptr(F_q8);
    const int8_t* f_w = weights_ptr(F_q8, C);
    const float* g_sc = scales_ptr(G_q8);
    const int8_t* g_w = weights_ptr(G_q8, C);
    const size_t fg_stride = row_stride(R);

    std::vector<float> g(static_cast<size_t>(R));
    std::vector<int8_t> g_hi(static_cast<size_t>(R)), g_lo(static_cast<size_t>(R));
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(C);
        const float* mr = m + static_cast<size_t>(t) * static_cast<size_t>(C);
        float* yr = y + static_cast<size_t>(t) * static_cast<size_t>(C);
        float sx = 0.0f, sm = 0.0f;
        for (int c = 0; c < C; ++c) sx += xr[c] * xr[c], sm += mr[c] * mr[c];
        const float rx = 1.0f / std::sqrt(sx / static_cast<float>(C) + eps);
        const float rm = 1.0f / std::sqrt(sm / static_cast<float>(C) + eps);
        for (int r = 0; r < R; ++r) {
            const int8_t* dr = d_w + static_cast<size_t>(r) * d_stride;
            float ax = 0.0f, am = 0.0f;
            for (int c = 0; c < C; ++c) {
                ax += static_cast<float>(dr[c]) * xr[c];
                am += static_cast<float>(dr[C + c]) * mr[c];
            }
            g[static_cast<size_t>(r)] = (rx * ax + rm * am) * d_sc[r];
        }
        float gs = 0.0f;
        if (two_limb_dp4a) quantize_two_limb_i8(g.data(), R, g_hi.data(), g_lo.data(), gs);
        for (int c = 0; c < C; ++c) {
            const int8_t* fr = f_w + static_cast<size_t>(c) * fg_stride;
            const int8_t* gr = g_w + static_cast<size_t>(c) * fg_stride;
            float f_val = 0.0f, gn_val = 0.0f;
            if (two_limb_dp4a) {
                int32_t af_hi = 0, af_lo = 0, ag_hi = 0, ag_lo = 0;
                for (int r = 0; r < R; ++r) {
                    af_hi += static_cast<int32_t>(fr[r]) * static_cast<int32_t>(g_hi[static_cast<size_t>(r)]);
                    af_lo += static_cast<int32_t>(fr[r]) * static_cast<int32_t>(g_lo[static_cast<size_t>(r)]);
                    ag_hi += static_cast<int32_t>(gr[r]) * static_cast<int32_t>(g_hi[static_cast<size_t>(r)]);
                    ag_lo += static_cast<int32_t>(gr[r]) * static_cast<int32_t>(g_lo[static_cast<size_t>(r)]);
                }
                constexpr float kInvLo = 1.0f / 254.0f;
                f_val = (static_cast<float>(af_hi) + static_cast<float>(af_lo) * kInvLo) * (f_sc[c] * gs);
                gn_val = (static_cast<float>(ag_hi) + static_cast<float>(ag_lo) * kInvLo) * (g_sc[c] * gs);
            } else {
                for (int r = 0; r < R; ++r) {
                    const float gv = g[static_cast<size_t>(r)];
                    f_val += static_cast<float>(fr[r]) * gv;
                    gn_val += static_cast<float>(gr[r]) * gv;
                }
                f_val *= f_sc[c];
                gn_val *= g_sc[c];
            }
            yr[c] = (1.0f - std::tanh(f_val)) * xr[c] + std::tanh(gn_val) * mr[c];
        }
    }
}

}  // namespace ik2::loop_q8
