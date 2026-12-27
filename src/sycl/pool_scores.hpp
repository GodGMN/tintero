#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#endif

namespace tintero::intel {

// Host QSA indexer. Keys are stored as [tile, channel, pool within tile].
// Each lane scores an independent pool, preserving the scalar dot order.
inline constexpr size_t pool_tile = 16;

inline void score_tiles(const float* keys, const float* query, float* scores,
                        size_t pools, size_t dim, size_t heads) {
    for (size_t pool = 0; pool < pools; pool += pool_tile) {
        const auto* base = keys + pool * dim;
        for (size_t h = 0; h < heads; ++h) {
            float dots[pool_tile] = {};
            for (size_t i = 0; i < dim; ++i) {
                const float q = query[h * dim + i];
                for (size_t j = 0; j < pool_tile; ++j) dots[j] += q * base[i * pool_tile + j];
            }
            for (size_t j = 0; j < std::min(pool_tile, pools - pool); ++j)
                scores[pool + j] += std::max(0.0f, dots[j]);
        }
    }
}

#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
// Reuse each key across the four index heads. Keep multiply and add
// separate so that a near tie cannot change the selected pool.
template<size_t tiles>
__attribute__((target("avx512f")))
inline void score_four(const uint16_t* keys, const float* query, float* scores, size_t pools) {
    constexpr size_t dim = 128;
    for (size_t pool = 0; pool < pools; pool += tiles * pool_tile) {
        const auto* base = keys + pool * dim;
        __m512 sums[tiles][4]{};
#pragma unroll 4
        for (size_t i = 0; i < dim; ++i) {
            __m512 key[tiles];
#pragma unroll
            for (size_t t = 0; t < tiles; ++t) {
                const auto* p = base + (t * dim + i) * pool_tile;
                if constexpr (tiles == 4) {
                    if (i % 2 == 0 && i < dim - 16) __builtin_prefetch(p + 16 * pool_tile);
                }
                key[t] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
            }
#pragma unroll
            for (size_t h = 0; h < 4; ++h) {
                const auto q = _mm512_set1_ps(query[h * dim + i]);
#pragma unroll
                for (size_t t = 0; t < tiles; ++t) {
                    const auto product = _mm512_mul_round_ps(q, key[t], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    sums[t][h] = _mm512_add_ps(sums[t][h], product);
                }
            }
        }
#pragma unroll
        for (size_t t = 0; t < tiles; ++t) {
            auto total = _mm512_setzero_ps();
            for (auto v : sums[t]) total = _mm512_add_ps(total, _mm512_max_ps(v, _mm512_setzero_ps()));
            const size_t j = pool + t * pool_tile;
            const auto n = std::min(pool_tile, pools - j);
            _mm512_mask_storeu_ps(scores + j, (1u << n) - 1, total);
        }
    }
}
#endif

// Keep the FP32 tiled fallback on hosts without vector FP16 conversion.
inline bool compact_pools(size_t dim, size_t heads) {
#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
    return heads == 4 && dim == 128 && __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

inline void score_pools(const float* keys, const uint16_t* packed, const float* query, float* scores,
                        size_t pools, size_t dim, size_t heads) {
#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
    if (compact_pools(dim, heads)) {
        // Four independent tiles share a query broadcast. Only the last
        // tile can have fewer than 16 valid pools.
        const size_t full = pools / (4 * pool_tile) * (4 * pool_tile);
        score_four<4>(packed, query, scores, full);
        if (pools > full) score_four<1>(packed + full * dim, query, scores + full, pools - full);
        return;
    }
#endif
    score_tiles(keys, query, scores, pools, dim, heads);
}

// The indexer sums positive dot products, so the unsigned FP32 bits
// sort in score order. Invert the low word to prefer earlier pools on
// ties. A bitmap then emits selected pools in causal order without a sort.
inline std::vector<int> rank_pools(const std::vector<float>& scores, size_t count) {
    std::vector<uint64_t> ranks(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        const auto bits = std::bit_cast<uint32_t>(scores[i]);
        ranks[i] = (uint64_t(bits) << 32) | ~uint32_t(i);
    }
    std::nth_element(ranks.begin(), ranks.begin() + count, ranks.end(), std::greater<uint64_t>());
    std::vector<uint64_t> selected((scores.size() + 63) / 64);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t pool = ~uint32_t(ranks[i]);
        selected[pool / 64] |= uint64_t(1) << (pool % 64);
    }
    std::vector<int> result;
    result.reserve(count);
    for (size_t i = 0; i < selected.size(); ++i) {
        for (auto mask = selected[i]; mask; mask &= mask - 1)
            result.push_back(int(i * 64 + std::countr_zero(mask)));
    }
    return result;
}

#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
// Find the score at rank k without disturbing the causal order of scores.
// Write the two strict partitions at opposite ends of a second buffer.
// Equal scores need no storage and an all-equal input takes just one pass.
__attribute__((target("avx512f")))
inline float pool_cutoff(const std::vector<float>& scores, size_t k) {
    size_t n = scores.size();
    std::vector<float> scratch(2 * n);
    const float* src = scores.data();
    auto* dst = scratch.data();
    for (int pass = 0; n > 80 && pass < 16; ++pass) {
        const float a = src[n / 4], b = src[n / 2], c = src[3 * n / 4];
        const float pivot = std::max(std::min(a, b), std::min(std::max(a, b), c));
        const auto threshold = _mm512_set1_ps(pivot);
        size_t high = 0, low = n;
        for (size_t j = 0; j < n; j += 16) {
            const __mmask16 mask = (1u << std::min<size_t>(16, n - j)) - 1;
            const auto v = _mm512_maskz_loadu_ps(mask, src + j);
            const auto gt = _mm512_mask_cmp_ps_mask(mask, v, threshold, _CMP_GT_OQ);
            const auto lt = _mm512_mask_cmp_ps_mask(mask, v, threshold, _CMP_LT_OQ);
            low -= std::popcount(lt);
            _mm512_mask_compressstoreu_ps(dst + high, gt, v);
            _mm512_mask_compressstoreu_ps(dst + low, lt, v);
            high += std::popcount(gt);
        }
        if (k <= high) {
            src = dst;
            n = high;
        } else if (k > low) {
            src = dst + low;
            k -= low;
            n -= low;
        } else {
            return pivot;
        }
        dst = dst == scratch.data() ? scratch.data() + scores.size() : scratch.data();
    }
    std::copy_n(src, n, dst);
    std::nth_element(dst, dst + k - 1, dst + n, std::greater<float>());
    return dst[k - 1];
}

__attribute__((target("avx512f")))
inline std::vector<int> select_pools(const std::vector<float>& scores, size_t count) {
    const float cutoff = pool_cutoff(scores, count);
    size_t ties = count - std::count_if(scores.begin(), scores.end(), [=](float v) { return v > cutoff; });
    std::vector<int> result;
    result.reserve(count);
    for (size_t i = 0; i < scores.size(); i += 16) {
        const __mmask16 mask = (1u << std::min<size_t>(16, scores.size() - i)) - 1;
        const auto v = _mm512_maskz_loadu_ps(mask, scores.data() + i);
        auto selected = _mm512_mask_cmp_ps_mask(mask, v, _mm512_set1_ps(cutoff), _CMP_GE_OQ);
        for (; selected; selected &= selected - 1) {
            const size_t j = i + std::countr_zero(selected);
            if (scores[j] == cutoff) {
                if (!ties) continue;
                --ties;
            }
            result.push_back(int(j));
        }
    }
    return result;
}
#endif

inline std::vector<int> top_pools(const std::vector<float>& scores, size_t count) {
#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
    if (count && scores.size() >= 512 && __builtin_cpu_supports("avx512f"))
        return select_pools(scores, count);
#endif
    return rank_pools(scores, count);
}

} // namespace tintero::intel
