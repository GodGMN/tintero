#pragma once

#include "projection.hpp"
#include "xmx_attention.hpp"
#include "qwen4/attention.hpp"
#include <algorithm>
#include <limits>
#include <optional>

namespace qwen4 {

// One sequence and one attention layer. The host indexer selects causal
// positions, while the full K/V rows remain in device memory in binary16.
struct SyclAttentionState {
    static constexpr size_t dim = 256;
    using KV = tintero::intel::DeviceBuffer<sycl::half>;
    std::optional<KV> cache;
    std::optional<tintero::intel::DeviceBuffer<int>> positions;
    tintero::intel::DeviceBuffer<float> params;

    SyclAttentionState(sycl::queue& q, const AttentionState& state)
        : params(q, 2 * dim + state.rope_freq.size()) {
        Vec host = state.q_norm;
        host.insert(host.end(), state.k_norm.begin(), state.k_norm.end());
        host.insert(host.end(), state.rope_freq.begin(), state.rope_freq.end());
        q.memcpy(params.data(), host.data(), host.size() * sizeof(float)).wait_and_throw();
    }

    void reserve(sycl::queue& q, const AttentionState& state, size_t selected, size_t batch) {
        const size_t stride = 2 * dim * state.kv_heads;
        const size_t size = stride * state.positions;
        if (!cache || size + batch * stride > cache->size()) {
            KV next(q, cache ? cache->size() * 2 : 16 * stride);
            if (size)
                q.memcpy(next.data(), cache->data(), size * sizeof(sycl::half)).wait_and_throw();
            cache.emplace(std::move(next));
        }
        if (selected && (!positions || positions->size() < selected))
            positions.emplace(q, 2 * selected);
    }

    void attend(sycl::queue& q, const AttentionState& state, size_t position, const std::vector<int>& selected,
                const float* qg, const float* k, const float* v, float* work, float* scores,
                sycl::half* split, size_t full, sycl::half* gathered, bool subgroup32) {
        const size_t heads = state.heads, kv_heads = state.kv_heads;
        const size_t width = dim * kv_heads;
        const size_t pairs = state.rope_freq.size();
        const size_t visible = selected.empty() ? position + 1 : selected.size();
        const float eps = state.epsilon;
        const auto* norm = params.data();
        auto* kv = cache->data();
        const int* ids = nullptr;
        if (!selected.empty()) {
            q.memcpy(positions->data(), selected.data(), selected.size() * sizeof(int));
            ids = positions->data();
        }

        // Read the original vectors throughout the split-half rotation. The
        // scratch query and new cache row are separate from the projections.
        q.parallel_for(sycl::nd_range<1>((heads + kv_heads) * dim, dim), [=](sycl::nd_item<1> it) {
            const size_t h = it.get_group(0), i = it.get_local_id(0);
            const bool query = h < heads;
            const auto* src = query ? qg + 2 * h * dim : k + (h - heads) * dim;
            const auto* gamma = query ? norm : norm + dim;
            const float energy = sycl::reduce_over_group(it.get_group(), src[i] * src[i], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(energy / dim + eps);
            float value = src[i] * inv * gamma[i];
            if (i < 2 * pairs) {
                const size_t first = i < pairs ? i : i - pairs;
                const size_t other = i < pairs ? i + pairs : first;
                const float theta = float(position) * norm[2 * dim + first];
                const float peer = src[other] * inv * gamma[other];
                value = sycl::cos(theta) * value + sycl::sin(theta) * (i < pairs ? -peer : peer);
            }
            if (query) {
                work[h * dim + i] = value;
            } else {
                const size_t j = (h - heads) * dim + i;
                kv[2 * position * width + j] = sycl::half(value);
                kv[(2 * position + 1) * width + j] = sycl::half(v[j]);
            }
        });

        constexpr size_t lanes = 32;
        constexpr size_t shared = 4;
        if (subgroup32 && (heads / kv_heads) % shared == 0 && visible >= 256) {
            // Each lane loads eight channels of one key and reuses them
            // across neighbouring queries belonging to the same KV head.
            q.parallel_for(sycl::nd_range<1>(heads / shared * visible * lanes, lanes),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const size_t index = it.get_group(0), lane = it.get_local_id(0);
                const size_t h = index / visible * shared, j = index % visible;
                const size_t pos = ids ? size_t(ids[j]) : j;
                const auto* key = kv + 2 * pos * width + h / (heads / kv_heads) * dim;
                float dots[shared] = {};
#pragma unroll
                for (size_t i = lane; i < dim; i += lanes) {
                    const float value = float(key[i]);
#pragma unroll
                    for (size_t t = 0; t < shared; ++t)
                        dots[t] += work[(h + t) * dim + i] * value;
                }
#pragma unroll
                for (size_t t = 0; t < shared; ++t) {
                    float dot = sycl::reduce_over_group(it.get_sub_group(), dots[t], sycl::plus<float>());
                    if (!lane) scores[(h + t) * visible + j] = dot * (1.0f / 16.0f);
                }
            });
        } else {
            q.parallel_for(sycl::nd_range<1>(heads * visible * lanes, lanes), [=](sycl::nd_item<1> it) {
                const size_t index = it.get_group(0), lane = it.get_local_id(0);
                const size_t h = index / visible, j = index % visible;
                const size_t pos = ids ? size_t(ids[j]) : j;
                const auto* key = kv + 2 * pos * width + h / (heads / kv_heads) * dim;
                float dot = 0;
                for (size_t i = lane; i < dim; i += lanes)
                    dot += work[h * dim + i] * float(key[i]);
                dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
                if (lane == 0) scores[index] = dot * (1.0f / 16.0f);
            });
        }

        constexpr size_t group = 128;
        q.parallel_for(sycl::nd_range<1>(heads * group, group), [=](sycl::nd_item<1> it) {
            auto* row = scores + it.get_group(0) * visible;
            const size_t lane = it.get_local_id(0);
            float peak = -std::numeric_limits<float>::infinity();
            for (size_t j = lane; j < visible; j += group) peak = sycl::fmax(peak, row[j]);
            peak = sycl::reduce_over_group(it.get_group(), peak, sycl::maximum<float>());
            float total = 0;
            for (size_t j = lane; j < visible; j += group) {
                row[j] = sycl::exp(row[j] - peak);
                total += row[j];
            }
            total = sycl::reduce_over_group(it.get_group(), total, sycl::plus<float>());
            for (size_t j = lane; j < visible; j += group) {
                const float p = row[j] / total;
                if (j < full) {
                    // Store the FP16 rounding residual separately to retain
                    // small probabilities in the FP32 matrix accumulation.
                    const size_t index = 2 * it.get_group(0) * full + j;
                    const sycl::half hi(p);
                    split[index] = hi;
                    split[index + full] = sycl::half(p - float(hi));
                } else {
                    row[j] = p;
                }
            }
        });

        // Queries have no further readers. Reuse their space for the result.
        if (full) {
            // QSA pools can be shorter than a matrix tile. Compact only the
            // selected V rows and reuse them across all grouped query heads.
            if (gathered) {
                q.parallel_for(sycl::range<1>(full * width), [=](sycl::id<1> id) {
                    const size_t i = id[0], pos = ids[i / width];
                    gathered[i] = kv[(2 * pos + 1) * width + i % width];
                });
            }
            tintero::intel::xmx_attention_values(q, heads, kv_heads, dim, full,
                gathered ? gathered : kv + width, gathered ? width : 2 * width, split, work);
        }
        q.parallel_for(sycl::range<1>(heads * dim), [=](sycl::id<1> id) {
            const size_t i = id[0], h = i / dim;
            const size_t offset = h / (heads / kv_heads) * dim + i % dim;
            float sum = full ? work[i] : 0.0f;
            for (size_t j = full; j < visible; ++j) {
                const size_t pos = ids ? size_t(ids[j]) : j;
                sum += scores[h * visible + j] * float(kv[(2 * pos + 1) * width + offset]);
            }
            work[i] = sum / (1.0f + sycl::exp(-qg[2 * h * dim + dim + i % dim]));
        });
    }
};

} // namespace qwen4
