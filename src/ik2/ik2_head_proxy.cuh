#pragma once

// Opt-in 2-bit / 1-bit LM-head shortlist proxy for Inkling-2-Mini (CUDA).
// Builds compact per-32-weight Lloyd-Max 2-bit (or 1-bit sign) codes once at startup,
// scores the full vocabulary via conflict-free 4-element LUT4 in shared memory (using
// opt-in dynamic SMEM up to K=4096 on sm_80+), selects top-K candidates on GPU, and
// exact-rescores only those K candidates through ik2::k::mv_candidates.
// Completely CUDA-graph capturable (zero host syncs during decode).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>

#ifndef STRATA_USE_HIP
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace ik2 {

#ifdef STRATA_USE_HIP

struct HeadProxy {
    int bits = 0, K = 0, vocab = 0, k_cand = 0;
    size_t bytes = 0;
    bool ready() const { return false; }
    static size_t estimate_bytes(int, int, int, int) { return 0; }
    void free() {}
};

#else

namespace proxy_k {

static constexpr int kHistBins = 2048;
static constexpr int kAuxMaxOrd = 0;
static constexpr int kAuxMinOrd = 1;
static constexpr int kAuxCutBin = 2;
static constexpr int kAuxEqBudget = 3;
static constexpr int kAuxOutCount = 4;
static constexpr int kAuxEqTaken = 5;
static constexpr int kAuxNonFinite = 6;
static constexpr int kAuxSlots = 8;

__device__ __forceinline__ float wp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float wp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float wp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ord_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

template <int BITS>
__global__ void quantize_rows_kernel(const float* __restrict__ w_f32,
                                     void* __restrict__ codes_v,
                                     __half* __restrict__ scales,
                                     int K, int r0, int rn) {
    const int n_groups = K >> 5;
    const int g = blockIdx.x * blockDim.y + threadIdx.y;
    const int r = blockIdx.y;
    if (g >= n_groups || r >= rn) return;
    const int lane = threadIdx.x;
    const float w = w_f32[size_t(r) * K + (g << 5) + lane];
    const size_t dst = size_t(r0 + r) * n_groups + g;

    if constexpr (BITS == 1) {
        const float sum_abs = wp_sum(fabsf(w));
        const float sc = sum_abs * (1.0f / 32.0f);
        const uint32_t mask = __ballot_sync(0xffffffff, w >= 0.0f);
        if (lane == 0) {
            static_cast<uint32_t*>(codes_v)[dst] = mask;
            scales[dst] = __float2half_rn(sc);
        }
    } else {
        static_assert(BITS == 2);
        const float amax = wp_max(fabsf(w));
        float sc = amax * (1.0f / 3.0f);
        uint32_t q = 2u;
        if (sc > 0.0f) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const float u = w / sc;
                q = (u >= 0.0f) ? ((u >= 2.0f) ? 3u : 2u) : ((u <= -2.0f) ? 0u : 1u);
                const float c = static_cast<float>(static_cast<int>(q) * 2 - 3);
                const float num = wp_sum(w * c);
                const float den = wp_sum(c * c);
                sc = (den > 0.0f && num > 0.0f) ? (num / den) : sc;
            }
            const float u = w / sc;
            q = (u >= 0.0f) ? ((u >= 2.0f) ? 3u : 2u) : ((u <= -2.0f) ? 0u : 1u);
            const float c = static_cast<float>(static_cast<int>(q) * 2 - 3);
            const float num = wp_sum(w * c);
            const float den = wp_sum(c * c);
            sc = (den > 0.0f) ? fmaxf(0.0f, num / den) : 0.0f;
        }
        const uint32_t b0 = __ballot_sync(0xffffffff, (q & 1u) != 0u);
        const uint32_t b1 = __ballot_sync(0xffffffff, (q & 2u) != 0u);
        if (lane == 0) {
            static_cast<uint2*>(codes_v)[dst] = make_uint2(b0, b1);
            scales[dst] = __float2half_rn(sc);
        }
    }
}

template <int = 0>
__global__ void reset_aux_kernel(uint32_t* __restrict__ aux, uint32_t* __restrict__ hist) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        aux[kAuxMaxOrd] = 0u;
        aux[kAuxMinOrd] = 0xFFFFFFFFu;
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = 0u;
        aux[kAuxOutCount] = 0u;
        aux[kAuxEqTaken] = 0u;
        aux[kAuxNonFinite] = 0u;
    }
    for (int i = tid; i < kHistBins; i += blockDim.x) hist[i] = 0u;
}

template <int BITS, bool USE_LUT4>
__global__ void gemv_smem_kernel(const void* __restrict__ codes_v,
                                 const __half* __restrict__ scales,
                                 const float* __restrict__ x,
                                 float* __restrict__ scores,
                                 uint32_t* __restrict__ aux,
                                 int K, int vocab) {
    extern __shared__ float smem[];
    const int n_groups = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* sx = smem;
    float* sx_sum = smem + n_groups * 33;

    if constexpr (USE_LUT4) {
        const int n_quads = n_groups * 8;
        for (int q = tid; q < n_quads; q += blockDim.x) {
            const int g = q >> 3;
            const int n = q & 7;
            const float* xp = x + (q << 2);
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float* dst = smem + g * 129 + n * 16;
            const float p00 = -x0 - x1, p01 = x0 - x1, p10 = -x0 + x1, p11 = x0 + x1;
            const float q00 = -x2 - x3, q01 = x2 - x3, q10 = -x2 + x3, q11 = x2 + x3;
            dst[0]  = p00 + q00; dst[1]  = p01 + q00; dst[2]  = p10 + q00; dst[3]  = p11 + q00;
            dst[4]  = p00 + q01; dst[5]  = p01 + q01; dst[6]  = p10 + q01; dst[7]  = p11 + q01;
            dst[8]  = p00 + q10; dst[9]  = p01 + q10; dst[10] = p10 + q10; dst[11] = p11 + q10;
            dst[12] = p00 + q11; dst[13] = p01 + q11; dst[14] = p10 + q11; dst[15] = p11 + q11;
        }
    } else {
        for (int g = warp; g < n_groups; g += 4) {
            const float xv = x[(g << 5) + lane];
            sx[g * 33 + lane] = xv;
            const float gs = wp_sum(xv);
            if (lane == 0) sx_sum[g] = gs;
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    float local_min = INFINITY;
    int local_nf = 0;

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < vocab; row += stride) {
        const size_t base = size_t(row) * n_groups;
        float acc = 0.0f;

        if constexpr (USE_LUT4) {
            for (int g = lane; g < n_groups; g += 32) {
                const float sc = __half2float(__ldg(scales + base + g));
                const float* lut = smem + g * 129;
                if constexpr (BITS == 1) {
                    const uint32_t m = __ldg(static_cast<const uint32_t*>(codes_v) + base + g);
                    const float s =
                        lut[0 * 16 + (m & 15u)] +
                        lut[1 * 16 + ((m >> 4) & 15u)] +
                        lut[2 * 16 + ((m >> 8) & 15u)] +
                        lut[3 * 16 + ((m >> 12) & 15u)] +
                        lut[4 * 16 + ((m >> 16) & 15u)] +
                        lut[5 * 16 + ((m >> 20) & 15u)] +
                        lut[6 * 16 + ((m >> 24) & 15u)] +
                        lut[7 * 16 + (m >> 28)];
                    acc = fmaf(sc, s, acc);
                } else {
                    const uint2 bits = __ldg(static_cast<const uint2*>(codes_v) + base + g);
                    const uint32_t b0 = bits.x, b1 = bits.y;
                    const float s0 =
                        lut[0 * 16 + (b0 & 15u)] +
                        lut[1 * 16 + ((b0 >> 4) & 15u)] +
                        lut[2 * 16 + ((b0 >> 8) & 15u)] +
                        lut[3 * 16 + ((b0 >> 12) & 15u)] +
                        lut[4 * 16 + ((b0 >> 16) & 15u)] +
                        lut[5 * 16 + ((b0 >> 20) & 15u)] +
                        lut[6 * 16 + ((b0 >> 24) & 15u)] +
                        lut[7 * 16 + (b0 >> 28)];
                    const float s1 =
                        lut[0 * 16 + (b1 & 15u)] +
                        lut[1 * 16 + ((b1 >> 4) & 15u)] +
                        lut[2 * 16 + ((b1 >> 8) & 15u)] +
                        lut[3 * 16 + ((b1 >> 12) & 15u)] +
                        lut[4 * 16 + ((b1 >> 16) & 15u)] +
                        lut[5 * 16 + ((b1 >> 20) & 15u)] +
                        lut[6 * 16 + ((b1 >> 24) & 15u)] +
                        lut[7 * 16 + (b1 >> 28)];
                    acc = fmaf(sc, fmaf(2.0f, s1, s0), acc);
                }
            }
        } else {
            for (int g = lane; g < n_groups; g += 32) {
                const float sc = __half2float(__ldg(scales + base + g));
                const float* gx = sx + g * 33;
                const float gsum = sx_sum[g];
                if constexpr (BITS == 1) {
                    const uint32_t mask = __ldg(static_cast<const uint32_t*>(codes_v) + base + g);
                    float pos = 0.0f;
                    uint32_t m = mask;
                    while (m) {
                        const int bit = __ffs(m) - 1;
                        pos += gx[bit];
                        m &= (m - 1u);
                    }
                    acc = fmaf(sc, 2.0f * pos - gsum, acc);
                } else {
                    const uint2 bits = __ldg(static_cast<const uint2*>(codes_v) + base + g);
                    uint32_t m0 = bits.x, m1 = bits.y;
                    float s0 = 0.0f, s1 = 0.0f;
                    while (m0) {
                        const int bit = __ffs(m0) - 1;
                        s0 += gx[bit];
                        m0 &= (m0 - 1u);
                    }
                    while (m1) {
                        const int bit = __ffs(m1) - 1;
                        s1 += gx[bit];
                        m1 &= (m1 - 1u);
                    }
                    acc = fmaf(sc, 2.0f * s0 + 4.0f * s1 - 3.0f * gsum, acc);
                }
            }
        }

        acc = wp_sum(acc);
        if (lane == 0) {
            scores[row] = acc;
            if (isfinite(acc)) {
                local_max = fmaxf(local_max, acc);
                local_min = fminf(local_min, acc);
            } else {
                local_nf = 1;
            }
        }
    }

    local_max = wp_max(local_max);
    local_min = wp_min(local_min);
    local_nf = __any_sync(0xffffffff, local_nf != 0);
    if (lane == 0) {
        if (local_max > -INFINITY) atomicMax(&aux[kAuxMaxOrd], float_to_ord(local_max));
        if (local_min < INFINITY) atomicMin(&aux[kAuxMinOrd], float_to_ord(local_min));
        if (local_nf) atomicExch(&aux[kAuxNonFinite], 1u);
    }
}

template <int = 0>
__global__ void hist_kernel(const float* __restrict__ scores,
                            const uint32_t* __restrict__ aux,
                            uint32_t* __restrict__ hist,
                            int vocab) {
    if (aux[kAuxNonFinite]) return;
    __shared__ uint32_t s_hist[kHistBins];
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) s_hist[i] = 0u;
    __syncthreads();

    const float vmin = ord_to_float(aux[kAuxMinOrd]);
    const float vmax = ord_to_float(aux[kAuxMaxOrd]);
    const float span = vmax - vmin;
    const float inv = (span > 1e-12f) ? (float(kHistBins - 1) / span) : 0.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        const float s = scores[i];
        int bin = (inv > 0.0f) ? static_cast<int>((s - vmin) * inv) : (kHistBins - 1);
        bin = max(0, min(kHistBins - 1, bin));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) {
        const uint32_t c = s_hist[i];
        if (c) atomicAdd(&hist[i], c);
    }
}

template <int = 0>
__global__ void pivot_kernel(const uint32_t* __restrict__ hist,
                             uint32_t* __restrict__ aux,
                             int k_cand) {
    if (threadIdx.x != 0) return;
    if (aux[kAuxNonFinite]) {
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand);
        return;
    }
    uint32_t above = 0u;
    for (int b = kHistBins - 1; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (above + c >= static_cast<uint32_t>(k_cand)) {
            aux[kAuxCutBin] = static_cast<uint32_t>(b);
            aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand) - above;
            return;
        }
        above += c;
    }
    aux[kAuxCutBin] = 0u;
    aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand);
}

template <int = 0>
__global__ void gather_kernel(const float* __restrict__ scores,
                              uint32_t* __restrict__ aux,
                              int* __restrict__ cand_ids,
                              int vocab, int k_cand) {
    const int stride = gridDim.x * blockDim.x;
    if (aux[kAuxNonFinite]) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k_cand; i += stride) {
            cand_ids[i] = (i < vocab) ? i : -1;
        }
        return;
    }
    const float vmin = ord_to_float(aux[kAuxMinOrd]);
    const float vmax = ord_to_float(aux[kAuxMaxOrd]);
    const float span = vmax - vmin;
    const float inv = (span > 1e-12f) ? (float(kHistBins - 1) / span) : 0.0f;
    const int cut_bin = static_cast<int>(aux[kAuxCutBin]);
    const uint32_t eq_budget = aux[kAuxEqBudget];

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        const float s = scores[i];
        int bin = (inv > 0.0f) ? static_cast<int>((s - vmin) * inv) : (kHistBins - 1);
        bin = max(0, min(kHistBins - 1, bin));
        if (bin > cut_bin) {
            const uint32_t pos = atomicAdd(&aux[kAuxOutCount], 1u);
            if (pos < static_cast<uint32_t>(k_cand)) cand_ids[pos] = i;
        } else if (bin == cut_bin) {
            const uint32_t eq_pos = atomicAdd(&aux[kAuxEqTaken], 1u);
            if (eq_pos < eq_budget) {
                const uint32_t pos = atomicAdd(&aux[kAuxOutCount], 1u);
                if (pos < static_cast<uint32_t>(k_cand)) cand_ids[pos] = i;
            }
        }
    }
}

template <int = 0>
__global__ void fill_all_kernel(int* __restrict__ cand_ids, uint32_t* __restrict__ aux, int k_cand) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && aux) aux[kAuxNonFinite] = 0u;
    if (i < k_cand) cand_ids[i] = i;
}

// Single-block argmax over rescored candidates; writes winning vocab id to *argmax_out.
template <int = 0>
__global__ void argmax_candidates_kernel(const int* __restrict__ cand_ids,
                                         const float* __restrict__ cand_scores,
                                         int k_cand, int* __restrict__ argmax_out) {
    const int tid = threadIdx.x;
    float best_v = -INFINITY;
    int best_id = 0;
    for (int i = tid; i < k_cand; i += blockDim.x) {
        const int id = cand_ids[i];
        const float v = cand_scores[i];
        if (id >= 0 && (v > best_v || (v == best_v && id < best_id))) {
            best_v = v;
            best_id = id;
        }
    }
    __shared__ float sv[256];
    __shared__ int sid[256];
    sv[tid] = best_v;
    sid[tid] = best_id;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = sv[tid + off];
            const int oid = sid[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oid < sid[tid])) {
                sv[tid] = ov;
                sid[tid] = oid;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *argmax_out = sid[0];
}

// Pack k_cand (<= cand_cap) rescored candidates directly into ik2's cand_topk buffer layout:
// out[0] = count, out[1] = 0, out[2 .. 2+count-1] = vocab ids, (float*)(out + 2 + cand_cap)[0..count-1] = logits.
template <int = 0>
__global__ void pack_candidates_kernel(const int* __restrict__ cand_ids,
                                       const float* __restrict__ cand_scores,
                                       int k_cand, int cand_cap, int* __restrict__ cand_out) {
    const int n = k_cand < cand_cap ? k_cand : cand_cap;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        cand_out[0] = n;
        cand_out[1] = 0;
    }
    if (i < n) {
        cand_out[2 + i] = cand_ids[i];
        reinterpret_cast<float*>(cand_out + 2 + cand_cap)[i] = cand_scores[i];
    }
}

}  // namespace proxy_k

struct HeadProxy {
    int bits = 0;
    int K = 0;
    int vocab = 0;
    int k_cand = 0;
    bool use_lut4 = false;
    size_t smem_bytes = 0;
    size_t bytes = 0;

    void* d_codes = nullptr;
    __half* d_scales = nullptr;
    float* d_scores = nullptr;
    uint32_t* d_hist = nullptr;
    uint32_t* d_aux = nullptr;
    int* d_cand_ids = nullptr;
    float* d_cand_scores = nullptr;

    bool ready() const { return d_codes != nullptr && bits > 0 && vocab > 0 && k_cand > 0; }

    static size_t estimate_bytes(int bits_, int K_, int vocab_, int k_cand_) {
        if (bits_ != 1 && bits_ != 2) return 0;
        const size_t n_groups = size_t(K_ >> 5);
        const size_t total_g = size_t(vocab_) * n_groups;
        const size_t codes_b = total_g * (bits_ == 1 ? sizeof(uint32_t) : sizeof(uint2));
        const size_t scales_b = total_g * sizeof(__half);
        const size_t scores_b = size_t(vocab_) * sizeof(float);
        const size_t scratch_b = size_t(proxy_k::kHistBins + proxy_k::kAuxSlots) * sizeof(uint32_t) +
                                 size_t(k_cand_) * (sizeof(int) + sizeof(float));
        return codes_b + scales_b + scores_b + scratch_b;
    }

    void free() {
        auto cu_free = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cu_free(d_codes);
        cu_free(d_scales);
        cu_free(d_scores);
        cu_free(d_hist);
        cu_free(d_aux);
        cu_free(d_cand_ids);
        cu_free(d_cand_scores);
        bits = K = vocab = k_cand = 0;
        use_lut4 = false;
        smem_bytes = 0;
        bytes = 0;
    }

    ~HeadProxy() { free(); }

    HeadProxy() = default;
    HeadProxy(const HeadProxy&) = delete;
    HeadProxy& operator=(const HeadProxy&) = delete;

    // Build proxy codes on GPU in streaming row chunks using `dequant_rows(r0, rn, d_tmp, stream)`.
    bool init(int bits_, int K_, int vocab_, int k_cand_, cudaStream_t stream,
              const std::function<void(int r0, int rn, float* d_tmp, cudaStream_t)>& dequant_rows) {
        free();
        if ((bits_ != 1 && bits_ != 2) || K_ <= 0 || (K_ % 32) != 0 || K_ > 8192 || vocab_ <= 0) {
            return false;
        }
        bits = bits_;
        K = K_;
        vocab = vocab_;
        k_cand = std::clamp(k_cand_, 1, vocab_);

        const size_t n_groups = size_t(K >> 5);
        const size_t total_g = size_t(vocab) * n_groups;
        const size_t codes_b = total_g * (bits == 1 ? sizeof(uint32_t) : sizeof(uint2));
        const size_t scales_b = total_g * sizeof(__half);

        auto alloc_ok = [](auto** p, size_t b) -> bool {
            return cudaMalloc(reinterpret_cast<void**>(p), b) == cudaSuccess;
        };
        if (!alloc_ok(&d_codes, codes_b) ||
            !alloc_ok(&d_scales, scales_b) ||
            !alloc_ok(&d_scores, size_t(vocab) * sizeof(float)) ||
            !alloc_ok(&d_hist, size_t(proxy_k::kHistBins) * sizeof(uint32_t)) ||
            !alloc_ok(&d_aux, size_t(proxy_k::kAuxSlots) * sizeof(uint32_t)) ||
            !alloc_ok(&d_cand_ids, size_t(k_cand) * sizeof(int)) ||
            !alloc_ok(&d_cand_scores, size_t(k_cand) * sizeof(float))) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        bytes = estimate_bytes(bits, K, vocab, k_cand);

        // Prefer 4-element conflict-free LUT4 in SMEM whenever device dynamic SMEM holds it (up to K=4096 on sm_80+).
        const size_t lut4_smem = n_groups * 129 * sizeof(float);
        const size_t fallback_smem = (n_groups * 33 + n_groups) * sizeof(float);
        int dev = 0, max_optin = 48 * 1024;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        }
        use_lut4 = (K <= 4096) && (lut4_smem <= size_t(max_optin));
        if (use_lut4 && lut4_smem > 48 * 1024) {
            cudaError_t err = (bits == 1)
                ? cudaFuncSetAttribute(proxy_k::gemv_smem_kernel<1, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, int(lut4_smem))
                : cudaFuncSetAttribute(proxy_k::gemv_smem_kernel<2, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, int(lut4_smem));
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                use_lut4 = false;
            }
        }
        smem_bytes = use_lut4 ? lut4_smem : fallback_smem;

        const int chunk = std::min(vocab, 4096);
        float* d_tmp = nullptr;
        if (cudaMalloc(&d_tmp, size_t(chunk) * K * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            free();
            return false;
        }
        for (int r0 = 0; r0 < vocab; r0 += chunk) {
            const int rn = std::min(chunk, vocab - r0);
            dequant_rows(r0, rn, d_tmp, stream);
            const dim3 grid((unsigned)((n_groups + 3) / 4), (unsigned)rn);
            const dim3 block(32, 4);
            if (bits == 1) {
                proxy_k::quantize_rows_kernel<1><<<grid, block, 0, stream>>>(
                    d_tmp, d_codes, d_scales, K, r0, rn);
            } else {
                proxy_k::quantize_rows_kernel<2><<<grid, block, 0, stream>>>(
                    d_tmp, d_codes, d_scales, K, r0, rn);
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaFree(d_tmp);
            free();
            return false;
        }
        cudaFree(d_tmp);
        return true;
    }

    // Populate d_cand_ids[0..k_cand-1] with top-k_cand approximate vocab indices (CUDA-graph safe).
    void shortlist_candidates(const float* d_x, cudaStream_t stream) const {
        if (k_cand >= vocab) {
            proxy_k::fill_all_kernel<<<(unsigned)((vocab + 255) / 256), 256, 0, stream>>>(d_cand_ids, d_aux, vocab);
            return;
        }
        proxy_k::reset_aux_kernel<<<1, 256, 0, stream>>>(d_aux, d_hist);
        const unsigned gemv_blocks = (unsigned)std::clamp((vocab + 3) / 4, 1, 512);
        if (bits == 1) {
            if (use_lut4) {
                proxy_k::gemv_smem_kernel<1, true><<<gemv_blocks, 128, smem_bytes, stream>>>(
                    d_codes, d_scales, d_x, d_scores, d_aux, K, vocab);
            } else {
                proxy_k::gemv_smem_kernel<1, false><<<gemv_blocks, 128, smem_bytes, stream>>>(
                    d_codes, d_scales, d_x, d_scores, d_aux, K, vocab);
            }
        } else {
            if (use_lut4) {
                proxy_k::gemv_smem_kernel<2, true><<<gemv_blocks, 128, smem_bytes, stream>>>(
                    d_codes, d_scales, d_x, d_scores, d_aux, K, vocab);
            } else {
                proxy_k::gemv_smem_kernel<2, false><<<gemv_blocks, 128, smem_bytes, stream>>>(
                    d_codes, d_scales, d_x, d_scores, d_aux, K, vocab);
            }
        }
        const unsigned hblocks = (unsigned)std::clamp((vocab + 255) / 256, 1, 256);
        proxy_k::hist_kernel<<<hblocks, 256, 0, stream>>>(d_scores, d_aux, d_hist, vocab);
        proxy_k::pivot_kernel<<<1, 1, 0, stream>>>(d_hist, d_aux, k_cand);
        proxy_k::gather_kernel<<<hblocks, 256, 0, stream>>>(d_scores, d_aux, d_cand_ids, vocab, k_cand);
    }

    void argmax_rescored(int* argmax_out, cudaStream_t stream) const {
        proxy_k::argmax_candidates_kernel<<<1, 256, 0, stream>>>(d_cand_ids, d_cand_scores, k_cand, argmax_out);
    }

    void pack_rescored_candidates(int cand_cap, int* cand_out, cudaStream_t stream) const {
        const int n = std::min(k_cand, cand_cap);
        proxy_k::pack_candidates_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
            d_cand_ids, d_cand_scores, k_cand, cand_cap, cand_out);
    }
};

#endif

}  // namespace ik2
