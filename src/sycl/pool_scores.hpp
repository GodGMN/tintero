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
__attribute__((target("avx512f")))
inline void score_four(const float* keys, const float* query, float* scores, size_t pools) {
    constexpr size_t dim = 128;
    for (size_t pool = 0; pool < pools; pool += pool_tile) {
        const auto* base = keys + pool * dim;
        __m512 sums[4] = {};
        for (size_t i = 0; i < dim; ++i) {
            const auto key = _mm512_loadu_ps(base + i * pool_tile);
#pragma unroll
            for (size_t h = 0; h < 4; ++h) {
                const auto q = _mm512_set1_ps(query[h * dim + i]);
                const auto product = _mm512_mul_round_ps(q, key, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                sums[h] = _mm512_add_ps(sums[h], product);
            }
        }
        auto total = _mm512_setzero_ps();
        for (auto v : sums) total = _mm512_add_ps(total, _mm512_max_ps(v, _mm512_setzero_ps()));
        const auto n = std::min(pool_tile, pools - pool);
        _mm512_mask_storeu_ps(scores + pool, (1u << n) - 1, total);
    }
}
#endif

inline void score_pools(const float* keys, const float* query, float* scores,
                        size_t pools, size_t dim, size_t heads) {
#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
    if (heads == 4 && dim == 128 && __builtin_cpu_supports("avx512f"))
        return score_four(keys, query, scores, pools);
#endif
    score_tiles(keys, query, scores, pools, dim, heads);
}

// The indexer sums positive dot products, so the unsigned FP32 bits
// sort in score order. Invert the low word to prefer earlier pools on
// ties. A bitmap then emits selected pools in causal order without a sort.
inline std::vector<int> top_pools(const std::vector<float>& scores, size_t count) {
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

} // namespace tintero::intel
