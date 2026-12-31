#pragma once

// Clean-room Block-16 (BT=16, D=128) GatedDeltaNet (GDN) prefill kernels for AMD HIP Wave32
// RDNA 3 (gfx1100) and RDNA 4 (gfx1201) using native f16->f32 WMMA instructions.
//
// Precision preservation across long contexts (up to 256K tokens):
//   1. Exact power-of-two tile scaling maps every tile's maximum magnitude into [2^10, 2^11)
//      (for all normal FP32 magnitudes in [2^-106, 2^126]), keeping both halves inside normal
//      IEEE-754 FP16 range with zero exponent-shift rounding error.
//   2. Each scaled FP32 operand x' is split into two FP16 halves:
//        hi = rn_f16(x'),   lo = rn_f16(x' - float(hi))
//      giving ~22 bits of mantissa precision. Matrix products use the 3-term expansion
//        (A_hi * B_hi) + (A_hi * B_lo + A_lo * B_hi)
//      with separate FP32 hi/lo accumulators and two-step exact power-of-two rescaling
//      ((acc * inv_A) * inv_B) to avoid exponent overflow/underflow when combining tiny tiles.
//   3. Exponential decays are factored out of Q, K, and W_tilde via the identity
//        T_{t,u} = exp(G_t - G_u) * T_tilde_{t,u},   W_t = exp(G_t) * W_tilde_t,
//      and all intra-chunk decay differences sum forward/backward without subtracting large
//      prefix sums, eliminating catastrophic cancellation and FP16 underflow under extreme decays.
//
// Gated at runtime by TINTERO_QWEN4_HIP_GDN_WMMA=1 for clean A/B benchmarking.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(STRATA_USE_HIP)
#include "device_arch.cuh"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define QWEN4_GDN_HD __host__ __device__ __forceinline__
#else
#define QWEN4_GDN_HD inline
#endif

#if defined(STRATA_USE_HIP) && (defined(__gfx1200__) || defined(__gfx1201__)) && !defined(QWEN4_NO_RDNA4_WMMA)
#define QWEN4_GDN_WMMA_RDNA4 1
#define QWEN4_GDN_WMMA_RDNA3 0
#elif defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__))
#define QWEN4_GDN_WMMA_RDNA4 0
#define QWEN4_GDN_WMMA_RDNA3 1
#else
#define QWEN4_GDN_WMMA_RDNA4 0
#define QWEN4_GDN_WMMA_RDNA3 0
#endif

#define QWEN4_GDN_WMMA_NATIVE (QWEN4_GDN_WMMA_RDNA3 || QWEN4_GDN_WMMA_RDNA4)

namespace qwen4::gdn_wmma {

constexpr int kBlockTokens = 16;
constexpr int kStateDim = 128;

// Map tile amax into [2^10, 2^11) = [1024, 2048). Both hi (<= 2048 << 65504) and lo (<= 0.5,
// normal down to 2^-14 for elements within 2^-13 of amax) stay cleanly inside normal FP16 range.
constexpr int kScaleTargetExp = 10;
constexpr int kScaleMaxShift = 116;  // 127 +/- 116 in [11, 243], always normal FP32 powers of two.

struct Pow2Scale {
    float fwd;  // 2^k
    float inv;  // 2^-k
};

// MSVC has no __builtin_memcpy, also not through nvcc. HIP keeps the clang builtin.
template <typename To, typename From>
QWEN4_GDN_HD To copy_bits(const From& from) {
    static_assert(sizeof(To) == sizeof(From), "copy_bits needs equal sizes");
    To to;
#if defined(__HIPCC__)
    __builtin_memcpy(&to, &from, sizeof(to));
#else
    std::memcpy(&to, &from, sizeof(to));
#endif
    return to;
}

// Exact IEEE-754 power-of-two tile scaling for finite FP32 values across the entire normal range.
QWEN4_GDN_HD Pow2Scale compute_pow2_scale(float amax) {
    const uint32_t bits = copy_bits<uint32_t>(amax);
    const uint32_t exp_bits = (bits >> 23) & 0xffu;
    int k = 0;
    if (exp_bits == 0u) {
        k = ((bits & 0x7fffffu) != 0u) ? kScaleMaxShift : 0;
    } else if (exp_bits == 0xffu) {
        k = 0;
    } else {
        const int exp_unbiased = static_cast<int>(exp_bits) - 127;
        k = kScaleTargetExp - exp_unbiased;
        if (k > kScaleMaxShift) k = kScaleMaxShift;
        if (k < -kScaleMaxShift) k = -kScaleMaxShift;
    }
    const uint32_t fwd_bits = static_cast<uint32_t>(127 + k) << 23;
    const uint32_t inv_bits = static_cast<uint32_t>(127 - k) << 23;
    Pow2Scale out;
    out.fwd = copy_bits<float>(fwd_bits);
    out.inv = copy_bits<float>(inv_bits);
    return out;
}

// Per-(head, 16-token chunk) metadata shared between prep and scan.
struct alignas(16) ChunkMeta {
    float exp_G[kBlockTokens];      // exp(sum_{u=0}^t g[u]) for t < len, else 0
    float exp_G_rev[kBlockTokens];  // exp(sum_{u=t+1}^{len-1} g[u]) for t < len, else 0
    float g_end;                    // exp(sum_{u=0}^{len-1} g[u])
    float fwd_q;
    float inv_q;
    float fwd_k;
    float inv_k;
    float inv_w;
    float inv_m;
    float _pad;
};
static_assert(sizeof(ChunkMeta) == 40 * sizeof(float), "ChunkMeta must be 40 floats (160 bytes)");

// Portable host IEEE-754 binary16 round-to-nearest-even conversion (for CPU reference & unit tests).
inline uint16_t host_float_to_f16_bits(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | (frac >> 13));
    }
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (unbiased >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15) << 10;
        const uint32_t mant = frac >> 13;
        const uint32_t rem = frac & 0x1fffu;
        uint32_t out = h_exp | mant;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ++out;
        return static_cast<uint16_t>(sign | out);
    }
    if (unbiased < -25) {
        return static_cast<uint16_t>(sign);
    }
    // Subnormal half: implicit leading 1 at bit 23.
    const uint32_t full = 0x800000u | frac;
    const int shift = -14 - unbiased + 13;  // in [14, 24]
    const uint32_t mant = full >> shift;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem = full & ((1u << shift) - 1u);
    uint32_t out = mant;
    if (rem > half_bit || (rem == half_bit && (mant & 1u))) ++out;
    return static_cast<uint16_t>(sign | out);
}

inline float host_f16_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            int e = -14;
            uint32_t m = frac;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float host_round_f16(float x) {
    return host_f16_bits_to_float(host_float_to_f16_bits(x));
}

inline void host_split_hilo(float x, float fwd, float& hi, float& lo) {
    const float xs = x * fwd;
    hi = host_round_f16(xs);
    lo = host_round_f16(xs - hi);
}

// Host simulation of the exact Block-16 power-of-two scaled hi+lo WMMA GDN algorithm.
// Operates on one head (Q, K, V: M x D, g, beta: M, state: D x D in-place, out: M x D).
inline void host_block16_hilo_head(const float* Q, const float* K, const float* V,
                                   const float* g, const float* beta,
                                   float* state, float* out, int M) {
    constexpr int BT = kBlockTokens;
    constexpr int D = kStateDim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto tile_scale = [](const float* X, int count) {
        float amax = 0.0f;
        for (int i = 0; i < count; ++i) amax = std::fmax(amax, std::fabs(X[i]));
        return compute_pow2_scale(amax);
    };

    auto matmul_hilo_scaled = [](const float* A, Pow2Scale sa, int rowsA,
                                 const float* B, Pow2Scale sb, int rowsB, int Kdim, float* C) {
        float A_hi[2048], A_lo[2048];
        float B_hi[2048], B_lo[2048];
        for (int i = 0; i < rowsA * Kdim; ++i) host_split_hilo(A[i], sa.fwd, A_hi[i], A_lo[i]);
        for (int i = 0; i < rowsB * Kdim; ++i) host_split_hilo(B[i], sb.fwd, B_hi[i], B_lo[i]);

        for (int r = 0; r < rowsA; ++r) {
            for (int c = 0; c < rowsB; ++c) {
                float acc_hi = 0.0f;
                float acc_lo = 0.0f;
                for (int k = 0; k < Kdim; ++k) {
                    const float ah = A_hi[r * Kdim + k];
                    const float al = A_lo[r * Kdim + k];
                    const float bh = B_hi[c * Kdim + k];
                    const float bl = B_lo[c * Kdim + k];
                    acc_hi = std::fma(ah, bh, acc_hi);
                    acc_lo = std::fma(ah, bl, acc_lo);
                    acc_lo = std::fma(al, bh, acc_lo);
                }
                C[r * rowsB + c] = ((acc_hi + acc_lo) * sa.inv) * sb.inv;
            }
        }
    };

    const int n_chunks = (M + BT - 1) / BT;
    for (int c = 0; c < n_chunks; ++c) {
        const int m0 = c * BT;
        const int len = (M - m0 < BT) ? (M - m0) : BT;

        float qc[BT * D] = {};
        float kc[BT * D] = {};
        float vc[BT * D] = {};
        float gc[BT] = {};
        float bc[BT] = {};
        for (int t = 0; t < len; ++t) {
            std::memcpy(qc + t * D, Q + size_t(m0 + t) * D, D * sizeof(float));
            std::memcpy(kc + t * D, K + size_t(m0 + t) * D, D * sizeof(float));
            std::memcpy(vc + t * D, V + size_t(m0 + t) * D, D * sizeof(float));
            gc[t] = g[m0 + t];
            bc[t] = beta[m0 + t];
        }

        // Cancellation-free prefix, suffix, and pairwise decay factors.
        float G[BT] = {};
        float G_rev[BT] = {};
        {
            float acc = 0.0f;
            for (int t = 0; t < BT; ++t) {
                acc += gc[t];
                G[t] = acc;
            }
            for (int t = len - 2; t >= 0; --t) G_rev[t] = G_rev[t + 1] + gc[t + 1];
        }
        float exp_G[BT] = {};
        float exp_G_rev[BT] = {};
        for (int t = 0; t < len; ++t) {
            exp_G[t] = std::exp(G[t]);
            exp_G_rev[t] = std::exp(G_rev[t]);
        }
        const float g_end = std::exp(G[len - 1]);

        float exp_diff[BT][BT] = {};
        for (int t = 0; t < len; ++t) {
            exp_diff[t][t] = 1.0f;
            float acc = 0.0f;
            for (int u = t - 1; u >= 0; --u) {
                acc += gc[u + 1];
                exp_diff[t][u] = std::exp(acc);
            }
        }

        // Gram matrices via 3-term hi+lo matmul using chunk-wide Q/K scales (matching prep_kernel).
        const Pow2Scale sq = tile_scale(qc, BT * D);
        const Pow2Scale sk = tile_scale(kc, BT * D);
        float KK[BT * BT] = {};
        float QK[BT * BT] = {};
        matmul_hilo_scaled(kc, sk, BT, kc, sk, BT, D, KK);
        matmul_hilo_scaled(qc, sq, BT, kc, sk, BT, D, QK);

        float A_tilde[BT][BT] = {};
        float A_dec[BT][BT] = {};
        float M_mat[BT * BT] = {};
        for (int t = 0; t < len; ++t) {
            for (int u = 0; u < t; ++u) {
                A_tilde[t][u] = bc[t] * KK[t * BT + u];
                A_dec[t][u] = exp_diff[t][u] * A_tilde[t][u];
            }
            for (int u = 0; u <= t; ++u) {
                M_mat[t * BT + u] = exp_diff[t][u] * QK[t * BT + u];
            }
        }

        // Unit lower-triangular solves in FP32.
        float T_tilde[BT][BT] = {};
        float T_dec[BT][BT] = {};
        for (int i = 0; i < BT; ++i) {
            T_tilde[i][i] = 1.0f;
            T_dec[i][i] = 1.0f;
            for (int j = 0; j < i; ++j) {
                float s1 = 0.0f, s2 = 0.0f;
                for (int k = j; k < i; ++k) {
                    s1 = std::fma(-A_tilde[i][k], T_tilde[k][j], s1);
                    s2 = std::fma(-A_dec[i][k], T_dec[k][j], s2);
                }
                T_tilde[i][j] = s1;
                T_dec[i][j] = s2;
            }
        }

        float W_tilde[BT * D] = {};
        float U[BT * D] = {};
        for (int d = 0; d < D; ++d) {
            float bk[BT], bv[BT];
            for (int t = 0; t < BT; ++t) {
                bk[t] = bc[t] * kc[t * D + d];
                bv[t] = bc[t] * vc[t * D + d];
            }
            for (int i = 0; i < BT; ++i) {
                float sw = bk[i], su = bv[i];
                for (int k = 0; k < i; ++k) {
                    sw = std::fma(T_tilde[i][k], bk[k], sw);
                    su = std::fma(T_dec[i][k], bv[k], su);
                }
                W_tilde[i * D + d] = sw;
                U[i * D + d] = su;
            }
        }

        // Scan step: per-(16-row x 64-col) state tiles with chunk-wide W/Q/M/K scales (matching scan_kernel).
        const Pow2Scale sw = tile_scale(W_tilde, BT * D);
        const Pow2Scale sm = tile_scale(M_mat, BT * BT);
        float P[D * BT] = {};
        float SQ[D * BT] = {};
        for (int wr = 0; wr < D / 16; ++wr) {
            for (int wc = 0; wc < 2; ++wc) {
                float S_sub[16 * 64];
                float W_sub[BT * 64];
                float Q_sub[BT * 64];
                for (int r = 0; r < 16; ++r)
                    std::memcpy(S_sub + r * 64, state + (wr * 16 + r) * D + wc * 64, 64 * sizeof(float));
                for (int t = 0; t < BT; ++t) {
                    std::memcpy(W_sub + t * 64, W_tilde + t * D + wc * 64, 64 * sizeof(float));
                    std::memcpy(Q_sub + t * 64, qc + t * D + wc * 64, 64 * sizeof(float));
                }
                const Pow2Scale ss = tile_scale(S_sub, 16 * 64);
                float P_part[16 * BT], SQ_part[16 * BT];
                matmul_hilo_scaled(S_sub, ss, 16, W_sub, sw, BT, 64, P_part);
                matmul_hilo_scaled(S_sub, ss, 16, Q_sub, sq, BT, 64, SQ_part);
                for (int r = 0; r < 16; ++r) {
                    for (int t = 0; t < BT; ++t) {
                        P[(wr * 16 + r) * BT + t] += P_part[r * BT + t];
                        SQ[(wr * 16 + r) * BT + t] += SQ_part[r * BT + t];
                    }
                }
            }
        }

        float V_new[D * BT] = {};
        float V_tilde[D * BT] = {};
        for (int j = 0; j < D; ++j) {
            for (int t = 0; t < BT; ++t) {
                const float eg = exp_G[t];
                const float vn = (eg != 0.0f) ? (U[t * D + j] - eg * P[j * BT + t]) : U[t * D + j];
                V_new[j * BT + t] = (t < len) ? vn : 0.0f;
                const float egr = exp_G_rev[t];
                V_tilde[j * BT + t] = (egr != 0.0f) ? (egr * V_new[j * BT + t]) : 0.0f;
            }
        }

        // O = q_scale * (exp_G * (S @ Q^T) + V_new @ M^T), per 16-row wave tile.
        for (int wr = 0; wr < D / 16; ++wr) {
            const float* vn_tile = V_new + wr * 16 * BT;
            const Pow2Scale sv = tile_scale(vn_tile, 16 * BT);
            float VM_part[16 * BT];
            matmul_hilo_scaled(vn_tile, sv, 16, M_mat, sm, BT, BT, VM_part);
            for (int r = 0; r < 16; ++r) {
                for (int t = 0; t < len; ++t) {
                    const float eg = exp_G[t];
                    const float y = (eg != 0.0f ? std::fma(eg, SQ[(wr * 16 + r) * BT + t], VM_part[r * BT + t])
                                                : VM_part[r * BT + t]) * q_scale;
                    out[size_t(m0 + t) * D + wr * 16 + r] = y;
                }
            }
        }

        // State update: S = g_end * S + V_tilde @ K, per 16-row wave tile.
        float KT[D * BT];
        for (int d = 0; d < D; ++d)
            for (int t = 0; t < BT; ++t) KT[d * BT + t] = kc[t * D + d];
        for (int wr = 0; wr < D / 16; ++wr) {
            const float* vt_tile = V_tilde + wr * 16 * BT;
            const Pow2Scale svt = tile_scale(vt_tile, 16 * BT);
            float dS_part[16 * D];
            matmul_hilo_scaled(vt_tile, svt, 16, KT, sk, D, BT, dS_part);
            for (int r = 0; r < 16; ++r) {
                for (int d = 0; d < D; ++d) {
                    float& cell = state[(wr * 16 + r) * D + d];
                    const float delta = dS_part[r * D + d];
                    cell = (g_end != 0.0f) ? std::fma(cell, g_end, delta) : delta;
                }
            }
        }
    }
}

#if defined(STRATA_USE_HIP)

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ float wave_reduce_max(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d));
    return v;
}

__device__ __forceinline__ void split_fp32_to_hilo(float x, float fwd, __half& hi, __half& lo) {
    const float xs = x * fwd;
    const __half h = __float2half_rn(xs);
    const float r = xs - __half2float(h);
    hi = h;
    lo = __float2half_rn(r);
}

using WmmaFloat8 = float __attribute__((ext_vector_type(8)));

#if QWEN4_GDN_WMMA_RDNA4
using WmmaFrag = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ WmmaFrag wmma_load(const __half* row_ptr, int lane) {
    WmmaFrag frag;
    __builtin_memcpy(&frag, row_ptr + ((lane >> 4) << 3), sizeof(frag));
    return frag;
}

__device__ __forceinline__ void wmma_mac(const WmmaFrag& a, const WmmaFrag& b, WmmaFloat8& acc) {
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
}

__device__ __forceinline__ int wmma_d_row(int i, int lane) {
    return ((lane >> 4) << 3) + i;
}

#elif QWEN4_GDN_WMMA_RDNA3
using WmmaFrag = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ WmmaFrag wmma_load(const __half* row_ptr, int) {
    WmmaFrag frag;
    __builtin_memcpy(&frag, row_ptr, sizeof(frag));
    return frag;
}

__device__ __forceinline__ void wmma_mac(const WmmaFrag& a, const WmmaFrag& b, WmmaFloat8& acc) {
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}

__device__ __forceinline__ int wmma_d_row(int i, int lane) {
    return (i << 1) + (lane >> 4);
}
#endif

__device__ __forceinline__ int wmma_d_col(int lane) {
    return lane & 15;
}

// Pass 1 (parallel across all 16-token chunks and value heads):
// Computes Gram matrices K@K^T and Q@K^T via native 3-term hi+lo WMMA, solves exact FP32
// unit lower-triangular T_tilde and T_dec in parallel on wave 0, and emits scaled hi+lo
// W_tilde, FP32 U, scaled hi+lo M_causal, and per-chunk ChunkMeta.
static __global__ void __launch_bounds__(128) recurrent_gdn_wmma_prep_kernel(
        const float* __restrict__ qkv_base, size_t qkv_stride,
        const float* __restrict__ beta_base, size_t ba_stride,
        const float* __restrict__ alpha_base, size_t alpha_stride,
        const float* __restrict__ dt, const float* __restrict__ ssm_a,
        __half* __restrict__ wy_W_hi, __half* __restrict__ wy_W_lo,
        float* __restrict__ wy_U,
        __half* __restrict__ wy_M_hi, __half* __restrict__ wy_M_lo,
        ChunkMeta* __restrict__ wy_meta,
        int key_heads, int M, int n_chunks) {
#if QWEN4_GDN_WMMA_NATIVE
    constexpr int BT = kBlockTokens;
    constexpr int D = kStateDim;
    const int c = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane & 15;

    const int m0 = c * BT;
    const int len = (M - m0 < BT) ? (M - m0) : BT;
    const int kh = head % key_heads;
    const int key_width = key_heads * D;
    const size_t chunk_idx = size_t(head) * n_chunks + c;
    const size_t hc_off = chunk_idx * BT * D;
    const size_t hm_off = chunk_idx * BT * BT;
    ChunkMeta* meta = wy_meta + chunk_idx;

    __shared__ __align__(16) __half s_q_hi[BT][136];
    __shared__ __align__(16) __half s_q_lo[BT][136];
    __shared__ __align__(16) __half s_k_hi[BT][136];
    __shared__ __align__(16) __half s_k_lo[BT][136];
    __shared__ float s_g[BT];
    __shared__ float s_beta[BT];
    __shared__ float s_exp_diff[BT][17];
    __shared__ float s_part[2][BT][17];
    __shared__ float s_A_tilde[BT][17];
    __shared__ float s_A_dec[BT][17];
    __shared__ float s_T_tilde[BT][17];
    __shared__ float s_T_dec[BT][17];
    __shared__ float s_wave_q[4];
    __shared__ float s_wave_k[4];
    __shared__ float s_wave_w[4];

    // 1. Load beta/alpha and compute log-decays g[t] and updates beta[t].
    if (tid < BT) {
        if (tid < len) {
            const int m = m0 + tid;
            const float al = alpha_base[size_t(m) * alpha_stride + head];
            const float bt = beta_base[size_t(m) * ba_stride + head];
            s_g[tid] = ssm_a[head] * gdn_softplus(al + dt[head]);
            s_beta[tid] = gdn_sigmoid(bt);
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }

    // Load Q and K column d = tid across all 16 tokens (100% coalesced across threads 0..127).
    float q_col[BT];
    float k_col[BT];
    float local_amax_q = 0.0f;
    float local_amax_k = 0.0f;
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        if (t < len) {
            const float* row = qkv_base + size_t(m0 + t) * qkv_stride;
            q_col[t] = row[kh * D + tid];
            k_col[t] = row[key_width + kh * D + tid];
            local_amax_q = fmaxf(local_amax_q, fabsf(q_col[t]));
            local_amax_k = fmaxf(local_amax_k, fabsf(k_col[t]));
        } else {
            q_col[t] = 0.0f;
            k_col[t] = 0.0f;
        }
    }
    const float wmax_q = wave_reduce_max(local_amax_q);
    const float wmax_k = wave_reduce_max(local_amax_k);
    if (lane == 0) {
        s_wave_q[warp] = wmax_q;
        s_wave_k[warp] = wmax_k;
    }
    __syncthreads();

    // Compute exact power-of-two scales for Q and K, stage hi+lo into LDS, and build decays.
    const float amax_q = fmaxf(fmaxf(s_wave_q[0], s_wave_q[1]), fmaxf(s_wave_q[2], s_wave_q[3]));
    const float amax_k = fmaxf(fmaxf(s_wave_k[0], s_wave_k[1]), fmaxf(s_wave_k[2], s_wave_k[3]));
    const Pow2Scale sq = compute_pow2_scale(amax_q);
    const Pow2Scale sk = compute_pow2_scale(amax_k);

    if (tid == 0) {
        float G[BT];
        float acc = 0.0f;
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            acc += s_g[t];
            G[t] = acc;
        }
        float G_rev[BT];
        #pragma unroll
        for (int t = 0; t < BT; ++t) G_rev[t] = 0.0f;
        for (int t = len - 2; t >= 0; --t) G_rev[t] = G_rev[t + 1] + s_g[t + 1];
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            meta->exp_G[t] = (t < len) ? expf(G[t]) : 0.0f;
            meta->exp_G_rev[t] = (t < len) ? expf(G_rev[t]) : 0.0f;
        }
        meta->g_end = expf(G[len - 1]);
        meta->fwd_q = sq.fwd;
        meta->inv_q = sq.inv;
        meta->fwd_k = sk.fwd;
        meta->inv_k = sk.inv;
        meta->_pad = 0.0f;
    }
    if (tid < BT) {
        const int t = tid;
        if (t < len) {
            s_exp_diff[t][t] = 1.0f;
            float acc = 0.0f;
            for (int u = t - 1; u >= 0; --u) {
                acc += s_g[u + 1];
                s_exp_diff[t][u] = expf(acc);
            }
            for (int u = t + 1; u < BT; ++u) s_exp_diff[t][u] = 0.0f;
        } else {
            #pragma unroll
            for (int u = 0; u < BT; ++u) s_exp_diff[t][u] = 0.0f;
        }
    }

    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        split_fp32_to_hilo(q_col[t], sq.fwd, s_q_hi[t][tid], s_q_lo[t][tid]);
        split_fp32_to_hilo(k_col[t], sk.fwd, s_k_hi[t][tid], s_k_lo[t][tid]);
    }
    __syncthreads();

    // 2. Gram matrices: Warps 0,1 compute K@K^T; Warps 2,3 compute Q@K^T (each splits D=128 into 64+64).
    const bool is_qk = (warp >= 2);
    const int wc = warp & 1;
    const __half (*lhs_hi)[136] = is_qk ? s_q_hi : s_k_hi;
    const __half (*lhs_lo)[136] = is_qk ? s_q_lo : s_k_lo;
    WmmaFloat8 g_hi = {};
    WmmaFloat8 g_lo = {};
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int k = wc * 64 + kt * 16;
        const WmmaFrag a_hi = wmma_load(&lhs_hi[p][k], lane);
        const WmmaFrag a_lo = wmma_load(&lhs_lo[p][k], lane);
        const WmmaFrag b_hi = wmma_load(&s_k_hi[p][k], lane);
        const WmmaFrag b_lo = wmma_load(&s_k_lo[p][k], lane);
        wmma_mac(a_hi, b_hi, g_hi);
        wmma_mac(a_hi, b_lo, g_lo);
        wmma_mac(a_lo, b_hi, g_lo);
    }
    const float inv_lhs = is_qk ? sq.inv : sk.inv;
    float g_val[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_val[i] = ((g_hi[i] + g_lo[i]) * inv_lhs) * sk.inv;
    }
    if (wc == 1) {
        const int col = wmma_d_col(lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_part[is_qk ? 1 : 0][wmma_d_row(i, lane)][col] = g_val[i];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int col = wmma_d_col(lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wmma_d_row(i, lane);
            const float kk = g_val[i] + s_part[0][r][col];
            const float a_t = (r > col && r < len) ? (s_beta[r] * kk) : 0.0f;
            s_A_tilde[r][col] = a_t;
            s_A_dec[r][col] = (r > col && r < len) ? (s_exp_diff[r][col] * a_t) : 0.0f;
        }
    } else if (warp == 2) {
        const int col = wmma_d_col(lane);
        float m_val[8];
        float local_amax_m = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wmma_d_row(i, lane);
            const float qk = g_val[i] + s_part[1][r][col];
            m_val[i] = (r >= col && r < len) ? (s_exp_diff[r][col] * qk) : 0.0f;
            local_amax_m = fmaxf(local_amax_m, fabsf(m_val[i]));
        }
        const float amax_m = wave_reduce_max(local_amax_m);
        const Pow2Scale sm = compute_pow2_scale(amax_m);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wmma_d_row(i, lane);
            split_fp32_to_hilo(m_val[i], sm.fwd, wy_M_hi[hm_off + r * BT + col], wy_M_lo[hm_off + r * BT + col]);
        }
        if (lane == 0) meta->inv_m = sm.inv;
    }
    __syncthreads();

    // 3. Exact FP32 unit lower-triangular solves on wave 0:
    //    lanes 0..15 solve T_tilde = (I + A_tilde)^-1; lanes 16..31 solve T_dec = (I + A_dec)^-1.
    if (warp == 0) {
        const bool dec_half = (lane >= 16);
        const int j = lane & 15;
        const float (*A_mat)[17] = dec_half ? s_A_dec : s_A_tilde;
        float (*T_mat)[17] = dec_half ? s_T_dec : s_T_tilde;
        float col_t[BT];
        #pragma unroll
        for (int i = 0; i < BT; ++i) {
            float sum = (j == i) ? 1.0f : 0.0f;
            #pragma unroll
            for (int k = 0; k < i; ++k) sum = fmaf(-A_mat[i][k], col_t[k], sum);
            col_t[i] = sum;
            T_mat[i][j] = sum;
        }
    }
    __syncthreads();

    // 4. Exact FP32 W_tilde = T_tilde @ (beta * K) and U = T_dec @ (beta * V).
    //    k_col[0..15] is still in registers; each thread owns one full column d = tid.
    float bk[BT];
    float bv[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        bk[t] = s_beta[t] * k_col[t];
        const float vv = (t < len) ? qkv_base[size_t(m0 + t) * qkv_stride + 2 * key_width + head * D + tid] : 0.0f;
        bv[t] = s_beta[t] * vv;
    }

    float w_col[BT];
    float local_amax_w = 0.0f;
    #pragma unroll
    for (int i = 0; i < BT; ++i) {
        float sw = bk[i];
        float su = bv[i];
        #pragma unroll
        for (int k = 0; k < i; ++k) {
            sw = fmaf(s_T_tilde[i][k], bk[k], sw);
            su = fmaf(s_T_dec[i][k], bv[k], su);
        }
        w_col[i] = sw;
        local_amax_w = fmaxf(local_amax_w, fabsf(sw));
        wy_U[hc_off + i * D + tid] = su;
    }

    const float wmax_w = wave_reduce_max(local_amax_w);
    if (lane == 0) s_wave_w[warp] = wmax_w;
    __syncthreads();

    const float amax_w = fmaxf(fmaxf(s_wave_w[0], s_wave_w[1]), fmaxf(s_wave_w[2], s_wave_w[3]));
    const Pow2Scale sw = compute_pow2_scale(amax_w);
    #pragma unroll
    for (int i = 0; i < BT; ++i) {
        split_fp32_to_hilo(w_col[i], sw.fwd, wy_W_hi[hc_off + i * D + tid], wy_W_lo[hc_off + i * D + tid]);
    }
    if (tid == 0) meta->inv_w = sw.inv;
#else
    (void)qkv_base; (void)qkv_stride; (void)beta_base; (void)ba_stride;
    (void)alpha_base; (void)alpha_stride; (void)dt; (void)ssm_a;
    (void)wy_W_hi; (void)wy_W_lo; (void)wy_U; (void)wy_M_hi; (void)wy_M_lo; (void)wy_meta;
    (void)key_heads; (void)M; (void)n_chunks;
#endif
}

// Pass 2 (register-resident FP32 state in native WMMA accumulator layout):
// Grid: dim3(value_heads, 4), Block: 128 threads (4 Wave32 warps).
// Each block owns 32 value rows x 128 key columns of state S; each wave owns 16 x 64
// (four WmmaFloat8 tiles = 32 VGPRs/lane). All four chunk products run on native f16->f32
// WMMA with power-of-two scaling and 3-term (hi, lo) splitting.
static __global__ void __launch_bounds__(128) recurrent_gdn_wmma_scan_kernel(
        const float* __restrict__ qkv_base, size_t qkv_stride,
        const __half* __restrict__ wy_W_hi, const __half* __restrict__ wy_W_lo,
        const float* __restrict__ wy_U,
        const __half* __restrict__ wy_M_hi, const __half* __restrict__ wy_M_lo,
        const ChunkMeta* __restrict__ wy_meta,
        float* __restrict__ state_mem, float* __restrict__ raw_out,
        int key_heads, int value_heads, int M, int n_chunks) {
#if QWEN4_GDN_WMMA_NATIVE
    constexpr int BT = kBlockTokens;
    constexpr int D = kStateDim;
    const int head = blockIdx.x;
    const int j0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane & 15;
    const int wr = warp >> 1;  // 0 or 1: 16 value rows per wave
    const int wc = warp & 1;   // 0 or 1: 64 key columns per wave
    const int kh = head % key_heads;
    const int key_width = key_heads * D;
    const int val_width = value_heads * D;
    const float q_scale = rsqrtf(float(D));

    // Shared memory (< 32 KiB per block -> 2 workgroups/CU on 64 KiB LDS):
    //   tile_s (17,408 B) + tile_x (8,704 B) + s_V (3,072 B) + s_M (1,536 B) + meta (176 B) = 30,896 B.
    union StateOrKt {
        struct {
            __half S_hi[32][136];
            __half S_lo[32][136];
        } s;
        struct {
            __half KT_hi[D][24];
            __half KT_lo[D][24];
        } kt;
    };
    union OperandOrPart {
        struct {
            __half X_hi[BT][136];
            __half X_lo[BT][136];
        } x;
        struct {
            float part[2][BT][17];
            float u[BT][33];
        } p;
    };
    __shared__ __align__(16) StateOrKt tile_s;
    __shared__ __align__(16) OperandOrPart tile_x;
    __shared__ __align__(16) __half s_V_hi[32][24];
    __shared__ __align__(16) __half s_V_lo[32][24];
    __shared__ __align__(16) __half s_M_hi[BT][24];
    __shared__ __align__(16) __half s_M_lo[BT][24];
    __shared__ ChunkMeta s_meta;
    __shared__ float s_inv_v[2];
    __shared__ float s_inv_vt[2];

    // Load initial FP32 state into native WMMA accumulator registers (4 tiles of 16x16 per wave).
    float* S_head = state_mem + size_t(head) * D * D;
    WmmaFloat8 s_reg[4];
    {
        const int col_off = wmma_d_col(lane);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = wc * 64 + nt * 16 + col_off;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wr * 16 + wmma_d_row(i, lane);
                s_reg[nt][i] = S_head[size_t(j0 + r) * D + col];
            }
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        const size_t chunk_idx = size_t(head) * n_chunks + c;
        const size_t hc_off = chunk_idx * BT * D;
        const size_t hm_off = chunk_idx * BT * BT;
        const int m0 = c * BT;
        const int len = (M - m0 < BT) ? (M - m0) : BT;

        // 1. Load metadata, stage per-wave power-of-two scaled S -> (S_hi, S_lo), plus W and M.
        if (tid < static_cast<int>(sizeof(ChunkMeta) / sizeof(float))) {
            float v = 0.0f;
            __builtin_memcpy(&v, reinterpret_cast<const char*>(wy_meta + chunk_idx) + tid * 4, 4);
            __builtin_memcpy(reinterpret_cast<char*>(&s_meta) + tid * 4, &v, 4);
        }
        float local_amax_s = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_amax_s = fmaxf(local_amax_s, fabsf(s_reg[nt][i]));
        }
        const Pow2Scale ss = compute_pow2_scale(wave_reduce_max(local_amax_s));
        {
            const int col_off = wmma_d_col(lane);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = wc * 64 + nt * 16 + col_off;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = wr * 16 + wmma_d_row(i, lane);
                    split_fp32_to_hilo(s_reg[nt][i], ss.fwd, tile_s.s.S_hi[r][col], tile_s.s.S_lo[r][col]);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int idx = tid + 128 * n;
            const int row = idx >> 4;
            const int col = (idx & 15) * 8;
            __builtin_memcpy(&tile_x.x.X_hi[row][col], wy_W_hi + hc_off + row * D + col, 16);
            __builtin_memcpy(&tile_x.x.X_lo[row][col], wy_W_lo + hc_off + row * D + col, 16);
        }
        {
            const int mr = tid >> 3;
            const int mc = (tid & 7) * 2;
            __builtin_memcpy(&s_M_hi[mr][mc], wy_M_hi + hm_off + mr * BT + mc, 4);
            __builtin_memcpy(&s_M_lo[mr][mc], wy_M_lo + hm_off + mr * BT + mc, 4);
        }
        __syncthreads();

        // 2. P = S_0 @ W_tilde^T (each wave accumulates its 64-wide K half).
        WmmaFloat8 p_hi = {};
        WmmaFloat8 p_lo = {};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k = wc * 64 + kt * 16;
            const WmmaFrag sa_hi = wmma_load(&tile_s.s.S_hi[wr * 16 + p][k], lane);
            const WmmaFrag sa_lo = wmma_load(&tile_s.s.S_lo[wr * 16 + p][k], lane);
            const WmmaFrag wb_hi = wmma_load(&tile_x.x.X_hi[p][k], lane);
            const WmmaFrag wb_lo = wmma_load(&tile_x.x.X_lo[p][k], lane);
            wmma_mac(sa_hi, wb_hi, p_hi);
            wmma_mac(sa_hi, wb_lo, p_lo);
            wmma_mac(sa_lo, wb_hi, p_lo);
        }
        float p_val[8];
        const float inv_w = s_meta.inv_w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) p_val[i] = ((p_hi[i] + p_lo[i]) * ss.inv) * inv_w;
        __syncthreads();

        // Exchange upper K-half via tile_x.p.part and stage U[:, j0..j0+31] coalesced into tile_x.p.u.
        if (wc == 1) {
            const int tok = wmma_d_col(lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) tile_x.p.part[wr][wmma_d_row(i, lane)][tok] = p_val[i];
        }
        {
            const int ut = tid >> 3;
            const int uc = (tid & 7) * 4;
            float4 uv;
            __builtin_memcpy(&uv, wy_U + hc_off + ut * D + j0 + uc, sizeof(uv));
            tile_x.p.u[ut][uc + 0] = uv.x;
            tile_x.p.u[ut][uc + 1] = uv.y;
            tile_x.p.u[ut][uc + 2] = uv.z;
            tile_x.p.u[ut][uc + 3] = uv.w;
        }
        __syncthreads();

        // Waves wc == 0 form exact FP32 V_new = U^T - exp_G * (S_0 @ W_tilde^T), keep v_reg in registers,
        // and write power-of-two scaled (V_hi, V_lo) into s_V.
        float v_reg[8];
        if (wc == 0) {
            const int tok = wmma_d_col(lane);
            const float eg = s_meta.exp_G[tok];
            float local_amax_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wmma_d_row(i, lane);
                const float p_tot = p_val[i] + tile_x.p.part[wr][r][tok];
                const float u_val = tile_x.p.u[tok][wr * 16 + r];
                const float vn = (tok < len) ? ((eg != 0.0f) ? (u_val - eg * p_tot) : u_val) : 0.0f;
                v_reg[i] = vn;
                local_amax_v = fmaxf(local_amax_v, fabsf(vn));
            }
            const Pow2Scale sv = compute_pow2_scale(wave_reduce_max(local_amax_v));
            if (lane == 0) s_inv_v[wr] = sv.inv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wr * 16 + wmma_d_row(i, lane);
                split_fp32_to_hilo(v_reg[i], sv.fwd, s_V_hi[r][tok], s_V_lo[r][tok]);
            }
        }
        __syncthreads();

        // 3. Stage Q from qkv_base (100% coalesced across d = tid) into tile_x.x.
        {
            const float fwd_q = s_meta.fwd_q;
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                const float qv = (t < len) ? qkv_base[size_t(m0 + t) * qkv_stride + kh * D + tid] : 0.0f;
                split_fp32_to_hilo(qv, fwd_q, tile_x.x.X_hi[t][tid], tile_x.x.X_lo[t][tid]);
            }
        }
        __syncthreads();

        // Compute S_0 @ Q^T across all 4 waves, and V_new @ M_causal^T on waves wc == 0.
        WmmaFloat8 sq_hi = {};
        WmmaFloat8 sq_lo = {};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k = wc * 64 + kt * 16;
            const WmmaFrag sa_hi = wmma_load(&tile_s.s.S_hi[wr * 16 + p][k], lane);
            const WmmaFrag sa_lo = wmma_load(&tile_s.s.S_lo[wr * 16 + p][k], lane);
            const WmmaFrag qb_hi = wmma_load(&tile_x.x.X_hi[p][k], lane);
            const WmmaFrag qb_lo = wmma_load(&tile_x.x.X_lo[p][k], lane);
            wmma_mac(sa_hi, qb_hi, sq_hi);
            wmma_mac(sa_hi, qb_lo, sq_lo);
            wmma_mac(sa_lo, qb_hi, sq_lo);
        }
        float sq_val[8];
        const float inv_q = s_meta.inv_q;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq_val[i] = ((sq_hi[i] + sq_lo[i]) * ss.inv) * inv_q;

        WmmaFloat8 vm_hi = {};
        WmmaFloat8 vm_lo = {};
        if (wc == 0) {
            const WmmaFrag va_hi = wmma_load(&s_V_hi[wr * 16 + p][0], lane);
            const WmmaFrag va_lo = wmma_load(&s_V_lo[wr * 16 + p][0], lane);
            const WmmaFrag mb_hi = wmma_load(&s_M_hi[p][0], lane);
            const WmmaFrag mb_lo = wmma_load(&s_M_lo[p][0], lane);
            wmma_mac(va_hi, mb_hi, vm_hi);
            wmma_mac(va_hi, mb_lo, vm_lo);
            wmma_mac(va_lo, mb_hi, vm_lo);
        }
        __syncthreads();

        // 4. All reads of tile_s.s, tile_x.x, and s_V (V_new) are complete:
        //    - wc == 1 writes its S_0 @ Q^T half into tile_x.p.part
        //    - all 128 threads load K from qkv_base and transpose directly into tile_s.kt
        //    - wc == 0 builds decayed V_tilde = exp_G_rev * V_new and overwrites s_V in place
        if (wc == 1) {
            const int tok = wmma_d_col(lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) tile_x.p.part[wr][wmma_d_row(i, lane)][tok] = sq_val[i];
        }
        {
            const float fwd_k = s_meta.fwd_k;
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                const float kv = (t < len) ? qkv_base[size_t(m0 + t) * qkv_stride + key_width + kh * D + tid] : 0.0f;
                split_fp32_to_hilo(kv, fwd_k, tile_s.kt.KT_hi[tid][t], tile_s.kt.KT_lo[tid][t]);
            }
        }
        if (wc == 0) {
            const int tok = wmma_d_col(lane);
            const float egr = s_meta.exp_G_rev[tok];
            float vt_reg[8];
            float local_amax_vt = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vt_reg[i] = (egr != 0.0f) ? (egr * v_reg[i]) : 0.0f;
                local_amax_vt = fmaxf(local_amax_vt, fabsf(vt_reg[i]));
            }
            const Pow2Scale svt = compute_pow2_scale(wave_reduce_max(local_amax_vt));
            if (lane == 0) s_inv_vt[wr] = svt.inv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wr * 16 + wmma_d_row(i, lane);
                split_fp32_to_hilo(vt_reg[i], svt.fwd, s_V_hi[r][tok], s_V_lo[r][tok]);
            }
        }
        __syncthreads();

        // Write chunk outputs from waves wc == 0.
        if (wc == 0) {
            const int tok = wmma_d_col(lane);
            const int m = m0 + tok;
            if (m < M) {
                const float eg = s_meta.exp_G[tok];
                const float inv_v = s_inv_v[wr];
                const float inv_m = s_meta.inv_m;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = wmma_d_row(i, lane);
                    const float sq_tot = sq_val[i] + tile_x.p.part[wr][r][tok];
                    const float vm_tot = ((vm_hi[i] + vm_lo[i]) * inv_v) * inv_m;
                    const float y = ((eg != 0.0f) ? fmaf(eg, sq_tot, vm_tot) : vm_tot) * q_scale;
                    raw_out[size_t(m) * val_width + head * D + j0 + wr * 16 + r] = y;
                }
            }
        }

        // Update FP32 state S = g_end * S + V_tilde @ K directly in native WMMA accumulator registers.
        {
            const float g_end = s_meta.g_end;
            const float inv_vt = s_inv_vt[wr];
            const float inv_k = s_meta.inv_k;
            const WmmaFrag va_hi = wmma_load(&s_V_hi[wr * 16 + p][0], lane);
            const WmmaFrag va_lo = wmma_load(&s_V_lo[wr * 16 + p][0], lane);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col0 = wc * 64 + nt * 16;
                WmmaFloat8 ds_hi = {};
                WmmaFloat8 ds_lo = {};
                const WmmaFrag kb_hi = wmma_load(&tile_s.kt.KT_hi[col0 + p][0], lane);
                const WmmaFrag kb_lo = wmma_load(&tile_s.kt.KT_lo[col0 + p][0], lane);
                wmma_mac(va_hi, kb_hi, ds_hi);
                wmma_mac(va_hi, kb_lo, ds_lo);
                wmma_mac(va_lo, kb_hi, ds_lo);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float delta = ((ds_hi[i] + ds_lo[i]) * inv_vt) * inv_k;
                    s_reg[nt][i] = (g_end != 0.0f) ? fmaf(s_reg[nt][i], g_end, delta) : delta;
                }
            }
        }
        __syncthreads();
    }

    // Store final FP32 state back to state_mem.
    {
        const int col_off = wmma_d_col(lane);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = wc * 64 + nt * 16 + col_off;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wr * 16 + wmma_d_row(i, lane);
                S_head[size_t(j0 + r) * D + col] = s_reg[nt][i];
            }
        }
    }
#else
    (void)qkv_base; (void)qkv_stride; (void)wy_W_hi; (void)wy_W_lo; (void)wy_U;
    (void)wy_M_hi; (void)wy_M_lo; (void)wy_meta; (void)state_mem; (void)raw_out;
    (void)key_heads; (void)value_heads; (void)M; (void)n_chunks;
#endif
}

inline bool arch_supported(const char* gcn_arch_name) {
    if (!gcn_arch_name) return false;
    auto match = [&](const char* prefix, size_t len) {
        return std::strncmp(gcn_arch_name, prefix, len) == 0 &&
               (gcn_arch_name[len] == '\0' || gcn_arch_name[len] == ':');
    };
#if !defined(QWEN4_NO_RDNA4_WMMA)
    if (match("gfx1201", 7)) return true;
#endif
    return match("gfx1100", 7) || match("gfx1101", 7);
}

inline bool available(hipStream_t stream = nullptr) {
    hipDevice_t device = 0;
    const hipError_t status = stream ? hipStreamGetDevice(stream, &device) : hipGetDevice(&device);
    if (status != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool supported = false;
    if (cached_device != device) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) return false;
        supported = arch_supported(properties.gcnArchName);
        cached_device = device;
    }
    return supported;
}

inline void launch_prefill(const float* qkv_base, size_t qkv_stride,
                           const float* beta_base, size_t ba_stride,
                           const float* alpha_base, size_t alpha_stride,
                           const float* dt, const float* ssm_a,
                           __half* wy_W_hi, __half* wy_W_lo, float* wy_U,
                           __half* wy_M_hi, __half* wy_M_lo, ChunkMeta* wy_meta,
                           float* state_mem, float* raw_out,
                           int key_heads, int value_heads, int M, hipStream_t stream) {
    const int n_chunks = (M + kBlockTokens - 1) / kBlockTokens;
    recurrent_gdn_wmma_prep_kernel<<<dim3(n_chunks, value_heads), 128, 0, stream>>>(
        qkv_base, qkv_stride, beta_base, ba_stride, alpha_base, alpha_stride,
        dt, ssm_a, wy_W_hi, wy_W_lo, wy_U, wy_M_hi, wy_M_lo, wy_meta,
        key_heads, M, n_chunks);
    recurrent_gdn_wmma_scan_kernel<<<dim3(value_heads, 4), 128, 0, stream>>>(
        qkv_base, qkv_stride, wy_W_hi, wy_W_lo, wy_U, wy_M_hi, wy_M_lo, wy_meta,
        state_mem, raw_out, key_heads, value_heads, M, n_chunks);
}

#else

inline bool arch_supported(const char*) { return false; }

#endif  // STRATA_USE_HIP

}  // namespace qwen4::gdn_wmma

#undef QWEN4_GDN_HD
