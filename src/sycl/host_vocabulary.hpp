#pragma once

#include "projection.hpp"
#include "prompt_parallel.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) && defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#define TINTERO_Q6_AVX512 __attribute__((target("avx2,fma,f16c,avx512f")))
#endif

namespace tintero::intel {

// Optional host work during a cached B50 vocabulary projection. Read
// original Q6_K rows from the mapping, preserving the device's 32 lane
// accumulators and the order in which the subgroup combines them.
class HostVocabulary {
    static constexpr size_t width = 2048;

#ifdef TINTERO_Q6_AVX512
    TINTERO_Q6_AVX512
    static float reduce(__m512 a, __m512 b) {
        auto x = _mm512_add_ps(a, b);
        x = _mm512_add_ps(x, _mm512_shuffle_f32x4(x, x, _MM_SHUFFLE(1, 0, 3, 2)));
        x = _mm512_add_ps(x, _mm512_shuffle_f32x4(x, x, _MM_SHUFFLE(2, 3, 0, 1)));
        x = _mm512_add_ps(x, _mm512_permute_ps(x, _MM_SHUFFLE(1, 0, 3, 2)));
        x = _mm512_add_ps(x, _mm512_permute_ps(x, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtss_f32(_mm512_castps512_ps128(x));
    }

    TINTERO_Q6_AVX512
    static qwen4::Weights::TargetTiles::Winner maximum(const float* p, size_t start, size_t n) {
        const auto limit = _mm512_set1_ps(std::numeric_limits<float>::max());
        auto best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        __mmask16 bad = 0;
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const auto v = _mm512_loadu_ps(p + i);
            bad |= _mm512_cmp_ps_mask(_mm512_abs_ps(v), limit, _CMP_NLE_UQ);
            best = _mm512_max_ps(best, v);
        }
        float score = _mm512_reduce_max_ps(best);
        for (; i < n; ++i) {
            if (!std::isfinite(p[i])) bad = 1;
            score = std::max(score, p[i]);
        }
        if (bad) throw std::runtime_error("Invalid Qwen4 logits");
        // Look up the first matching ID and use its original signed zero.
        i = 0;
        for (; i + 16 <= n; i += 16) {
            const unsigned mask = _mm512_cmpeq_ps_mask(_mm512_loadu_ps(p + i), _mm512_set1_ps(score));
            if (mask) {
                i += std::countr_zero(mask);
                return {p[i], int(start + i)};
            }
        }
        for (; i < n; ++i)
            if (p[i] == score) return {p[i], int(start + i)};
        throw std::logic_error("Missing host vocabulary peak");
    }

    template<unsigned N>
    TINTERO_Q6_AVX512
    static void dot(const uint8_t* src, const float* x, float* dst, size_t rows) {
        __m512 a[N]{}, b[N]{};
        for (unsigned block = 0; block < width / 256; ++block) {
            const auto* p = src + block * 210;
            uint16_t bits;
            std::memcpy(&bits, p + 208, 2);
            const float scale = _cvtsh_ss(bits);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const auto l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j / 4 * 64 + j % 2 * 32));
                const auto h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + j / 4 * 32));
                const auto lo = _mm256_and_si256(_mm256_srli_epi16(l, 4 * (j / 2 % 2)), _mm256_set1_epi8(15));
                const auto hi = _mm256_and_si256(_mm256_srli_epi16(h, 2 * (j % 4)), _mm256_set1_epi8(3));
                const auto code = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
                const auto q = _mm256_sub_epi8(code, _mm256_set1_epi8(32));
                const auto left = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q)));
                const auto right = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1)));
                const auto u = _mm512_mul_ps(left, _mm512_set1_ps(scale * int8_t(p[192 + j * 2])));
                const auto v = _mm512_mul_ps(right, _mm512_set1_ps(scale * int8_t(p[193 + j * 2])));
#pragma unroll
                for (unsigned t = 0; t < N; ++t) {
                    const auto* col = x + t * width + block * 256 + j * 32;
                    a[t] = _mm512_fmadd_ps(u, _mm512_loadu_ps(col), a[t]);
                    b[t] = _mm512_fmadd_ps(v, _mm512_loadu_ps(col + 16), b[t]);
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < N; ++t) dst[t * rows] = reduce(a[t], b[t]);
    }
#endif

public:
    using Winner = qwen4::Weights::TargetTiles::Winner;
    static constexpr size_t stride = width / 256 * 210;
    static constexpr size_t chunk = (64u << 20) / stride;
    static constexpr size_t rows = 248320;
    static constexpr size_t max_batch = 5;
    std::array<bool, max_batch + 1> checked{};
    std::vector<float> scores, reference;

    static bool supported() {
#ifdef TINTERO_Q6_AVX512
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
#else
        return false;
#endif
    }

    // Stop only at an existing maximum tile boundary. A partial chunk
    // must keep its own tail separate from the next physical chunk.
    static constexpr size_t prefix = 5 * chunk;

    void project(std::span<const uint8_t> data, std::span<const float> inputs) {
        const size_t count = data.size() / stride;
        const size_t n = inputs.size() / width;
        if (!supported() || !count || data.size() != count * stride || !n ||
            n > max_batch || inputs.size() != n * width)
            throw std::invalid_argument("Invalid B50 host vocabulary projection");
#ifdef TINTERO_Q6_AVX512
        if (scores.size() < n * count) scores.resize(n * count);
        auto run = [&]<size_t N>() {
            constexpr size_t block = 128;
            for_prompt_tokens((count + block - 1) / block, [&](size_t i) {
                const size_t end = std::min(count, (i + 1) * block);
                for (size_t j = i * block; j < end; ++j)
                    dot<N>(data.data() + j * stride, inputs.data(), scores.data() + j, count);
            });
        };
        switch (n) {
            case 1: return run.template operator()<1>();
            case 2: return run.template operator()<2>();
            case 3: return run.template operator()<3>();
            case 4: return run.template operator()<4>();
            case 5: return run.template operator()<5>();
        }
#endif
    }

    size_t peaks(size_t start, size_t n, std::span<Winner> out) const {
        const size_t count = rows - start;
        if (start >= rows || (start % chunk) % vocabulary_tile || !n || n > max_batch ||
            scores.size() < count * n)
            throw std::logic_error("Invalid B50 host tile range");
#ifdef TINTERO_Q6_AVX512
        const bool avx = supported();
#endif
        size_t used = 0;
        for (size_t i = start; i < rows;) {
            const size_t end = std::min({(i / chunk + 1) * chunk, rows, i + vocabulary_tile});
            if ((used + 1) * n > out.size()) throw std::logic_error("Invalid B50 host peak capacity");
            for (size_t t = 0; t < n; ++t) {
                const float* p = scores.data() + t * count;
#ifdef TINTERO_Q6_AVX512
                if (avx) {
                    out[used * n + t] = maximum(p + (i - start), i, end - i);
                    continue;
                }
#endif
                Winner peak{p[i - start], int(i)};
                for (size_t j = i; j < end; ++j) {
                    const float v = p[j - start];
                    if (!std::isfinite(v)) throw std::runtime_error("Invalid Qwen4 logits");
                    if (v > peak.score) peak = {v, int(j)};
                }
                out[used * n + t] = peak;
            }
            ++used;
            i = end;
        }
        return used;
    }
};

} // namespace tintero::intel

#undef TINTERO_Q6_AVX512
