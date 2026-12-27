#include "attention.hpp"

#ifdef TINTERO_SYCL
#include "sycl/pool_scores.hpp"
#include "sycl/prompt_parallel.hpp"
#include <array>
#include <bit>
#include <sycl/sycl.hpp>
#else
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {

uint16_t pack_half(float value) {
#ifdef TINTERO_SYCL
    return std::bit_cast<uint16_t>(sycl::half(value));
#else
    return static_cast<__half_raw>(__float2half_rn(value)).x;
#endif
}

float unpack_half(uint16_t bits) {
#ifdef TINTERO_SYCL
    return static_cast<float>(std::bit_cast<sycl::half>(bits));
#else
    return __half2float(__half(__half_raw{bits}));
#endif
}

void append_half(std::vector<uint16_t>& dest, const Vec& src) {
    const size_t start = dest.size();
    dest.resize(start + src.size());
    std::transform(src.begin(), src.end(), dest.begin() + start, pack_half);
}

void expect_size(const Vec& values, size_t count, const std::string& name) {
    if (values.size() != count) {
        throw std::runtime_error("Qwen4: unexpected projection or norm width for " + name);
    }
}

int positive_dimension(Weights& weights, const std::string& suffix) {
    const int64_t value = weights.integer(weights.key(suffix));
    if (value < 1 || value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Qwen4: invalid " + suffix);
    }
    return static_cast<int>(value);
}

void configure(Weights& weights, const std::string& prefix, int layer, AttentionState& state) {
    state.heads = positive_dimension(weights, "attention.head_count");
    state.kv_heads = positive_dimension(weights, "attention.head_count_kv");
    state.head_dim = positive_dimension(weights, "attention.key_length");
    const int rope_dim = positive_dimension(weights, "rope.dimension_count");
    const float rope_base = weights.number(weights.key("rope.freq_base"));
    state.epsilon = weights.number(weights.key("attention.layer_norm_rms_epsilon"));
    const bool has_value_length = weights.has(weights.key("attention.value_length"));
    if (state.heads % state.kv_heads ||
        (has_value_length && state.head_dim != positive_dimension(weights, "attention.value_length")) ||
        rope_dim % 2 || rope_dim > state.head_dim || !(rope_base > 0) || !(state.epsilon > 0)) {
        throw std::runtime_error("Qwen4: unsupported attention dimensions or normalization");
    }
    // Text positions are [p,p,p,0]. This checkpoint assigns all rotated pairs to the first three axes.
    const auto sections = weights.integers(weights.key("rope.dimension_sections"));
    if (sections.size() != 4 || sections[3] != 0 ||
        sections[0] != (rope_dim / 2 + 2) / 3 ||
        sections[1] != (rope_dim / 2 + 1) / 3 ||
        sections[2] != rope_dim / 2 / 3) {
        throw std::runtime_error("Qwen4: unsupported interleaved text RoPE sections");
    }

    const float step = std::pow(rope_base, -2.0f / rope_dim);
    state.rope_freq.resize(rope_dim / 2);
    for (size_t i = 0; i < state.rope_freq.size(); ++i) {
        state.rope_freq[i] = std::pow(step, static_cast<float>(i));
    }

    state.q_norm = weights.tensor(prefix + "attn_q_norm.weight");
    state.k_norm = weights.tensor(prefix + "attn_k_norm.weight");
    expect_size(state.q_norm, state.head_dim, prefix + "attn_q_norm");
    expect_size(state.k_norm, state.head_dim, prefix + "attn_k_norm");

    if (!weights.arch().qsa) return;
    const auto ratios = weights.integers(weights.key("attention.compress_ratios"));
    if (layer < 0 || static_cast<size_t>(layer) >= ratios.size() || ratios[layer] < 0 ||
        ratios[layer] > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Qwen4: invalid QSA compression ratio");
    }
    state.pool_size = static_cast<int>(ratios[layer]);
    if (state.pool_size == 0) return;

    const int budget = positive_dimension(weights, "attention.indexer.top_k");
    const int index_dim = positive_dimension(weights, "attention.indexer.key_length");
    if (state.pool_size < 2 || budget % state.pool_size || index_dim < rope_dim) {
        throw std::runtime_error("Qwen4: invalid QSA pool or indexer dimensions");
    }
    state.top_pools = budget / state.pool_size;
    state.index_heads = positive_dimension(weights, "attention.indexer.head_count");
    state.index_q_norm = weights.tensor(prefix + "indexer.q_norm.weight");
    state.index_k_norm = weights.tensor(prefix + "indexer.k_norm.weight");
    expect_size(state.index_q_norm, index_dim, prefix + "indexer.q_norm");
    expect_size(state.index_k_norm, index_dim, prefix + "indexer.k_norm");
    state.pool_sum.assign(index_dim, 0.0f);
}

// Weighted RMSNorm and partial split-half RoPE. Only the first rope_dim channels rotate.
void normalize_rotate(float* head, const Vec& norm, const AttentionState& state, int position) {
    const float energy = std::inner_product(head, head + norm.size(), head, 0.0f);
    const float inv_rms = 1.0f / std::sqrt(energy / norm.size() + state.epsilon);
    for (size_t i = 0; i < norm.size(); ++i) head[i] = (head[i] * inv_rms) * norm[i];
    const size_t pairs = state.rope_freq.size();
    for (size_t i = 0; i < pairs; ++i) {
        const float theta = position * state.rope_freq[i];
        const float c = std::cos(theta), s = std::sin(theta);
        const float x = head[i], y = head[i + pairs];
        head[i] = c * x - s * y;
        head[i + pairs] = s * x + c * y;
    }
}

float dot_cached(const float* query, const uint16_t* key, size_t dim) {
    float result = 0.0f;
    for (size_t i = 0; i < dim; ++i) result += query[i] * unpack_half(key[i]);
    return result;
}

void append_pool(int position, AttentionState& state, const float* keys) {
    const size_t dim = state.index_k_norm.size();
    for (size_t i = 0; i < dim; ++i) state.pool_sum[i] += unpack_half(pack_half(keys[i]));

    const int length = position + 1;
    const int pools = length / state.pool_size;
    if (length % state.pool_size == 0) {
        for (auto& x : state.pool_sum) x /= state.pool_size;
        normalize_rotate(state.pool_sum.data(), state.index_k_norm, state, length - state.pool_size);
#ifdef TINTERO_SYCL
        if (state.device) {
            constexpr size_t tile = tintero::intel::pool_tile;
            const size_t pool = pools - 1;
            const size_t required = (pool / tile + 1) * tile * dim;
            if (state.tiled_keys.size() < required) state.tiled_keys.resize(required);
            auto* keys = state.tiled_keys.data() + pool / tile * tile * dim;
            for (size_t i = 0; i < dim; ++i)
                keys[i * tile + pool % tile] = unpack_half(pack_half(state.pool_sum[i]));
        } else
#endif
        {
            append_half(state.pooled_keys, state.pool_sum);
        }
        std::fill(state.pool_sum.begin(), state.pool_sum.end(), 0.0f);
    }
}

// Only complete pools at this query's own position participate in ranking.
// Later queries in a prompt chunk may already have appended more keys.
std::vector<int> rank_positions(int position, const AttentionState& state, float* query) {
    const size_t dim = state.index_k_norm.size();
    const int length = position + 1;
    const int pools = length / state.pool_size;
    for (int h = 0; h < state.index_heads; ++h) {
        normalize_rotate(query + h * dim, state.index_q_norm, state, position);
    }
    // The common 1/sqrt(index_dim) multiplier preserves the order of the scores.
    Vec scores(pools, 0.0f);
#ifdef TINTERO_SYCL
    if (state.device) {
        tintero::intel::score_pools(state.tiled_keys.data(), query, scores.data(),
                                     scores.size(), dim, state.index_heads);
    } else
#endif
    {
        for (int pool = 0; pool < pools; ++pool) {
            const auto* key = state.pooled_keys.data() + pool * dim;
            for (int h = 0; h < state.index_heads; ++h) {
                scores[pool] += std::max(0.0f, dot_cached(query + h * dim, key, dim));
            }
        }
    }
    std::vector<int> ranked;
#ifdef TINTERO_SYCL
    if (state.device) {
        ranked = tintero::intel::top_pools(scores, state.top_pools);
    } else
#endif
    {
        ranked.resize(pools);
        std::iota(ranked.begin(), ranked.end(), 0);
        std::nth_element(ranked.begin(), ranked.begin() + state.top_pools, ranked.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        ranked.resize(state.top_pools);
        std::sort(ranked.begin(), ranked.end());
    }
    std::vector<int> positions;
    positions.reserve(size_t(state.pool_size) * state.top_pools + length % state.pool_size);
    for (int pool : ranked) {
        for (int j = 0; j < state.pool_size; ++j) positions.push_back(pool * state.pool_size + j);
    }
    for (int j = pools * state.pool_size; j < length; ++j) positions.push_back(j);
    return positions;
}

#ifndef TINTERO_SYCL
// Empty means every causal key is visible.
std::vector<int> select_positions(Weights& weights, const std::string& prefix, const Vec& hidden,
                                  int position, AttentionState& state) {
    if (!state.pool_size) return {};
    const size_t dim = state.index_k_norm.size();
    const Vec keys = weights.mul(prefix + "indexer.k_proj.weight", hidden);
    expect_size(keys, dim, prefix + "indexer.k_proj");
    append_pool(position, state, keys.data());
    if ((position + 1) / state.pool_size <= state.top_pools) return {};
    Vec query = weights.mul(prefix + "indexer.q_proj.weight", hidden);
    expect_size(query, dim * state.index_heads, prefix + "indexer.q_proj");
    return rank_positions(position, state, query.data());
}
#endif

} // namespace

#ifdef TINTERO_SYCL
void prime_attention(Weights& weights, int layer, const Vec& hidden, AttentionState& state, size_t n) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    if (!state.positions) configure(weights, prefix, layer, state);
    if (n > size_t(std::numeric_limits<int>::max() - state.positions))
        throw std::runtime_error("Qwen4: MTP attention position overflow");
    weights.append_kv(prefix, hidden, state, n);
    if (state.pool_size) {
        const auto name = prefix + "indexer.k_proj.weight";
        Vec keys;
        if (n == 1) keys = weights.mul(name, hidden);
        else if (!weights.mul_batch(name, hidden, keys)) throw std::runtime_error("SYCL MTP indexer projection");
        const auto dim = state.index_k_norm.size();
        expect_size(keys, n * dim, name);
        for (size_t t = 0; t < n; ++t)
            append_pool(state.positions + int(t), state, keys.data() + t * dim);
    }
    state.positions += int(n);
}

Vec attention_batch(Weights& weights, int layer, const Vec& hidden, int position, AttentionState& state,
                    size_t n, std::span<Vec> partial_pools) {
    if (!state.device) return {};
    if (position != state.positions || position > std::numeric_limits<int>::max() - int(n))
        throw std::runtime_error("Qwen4: nonsequential attention batch");
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::vector<std::vector<int>> selections(n);
    Vec keys, queries;
    const size_t dim = state.index_k_norm.size();
    if (state.pool_size) {
        if (!weights.mul_batch(prefix + "indexer.k_proj.weight", hidden, keys)) return {};
        expect_size(keys, n * dim, prefix + "indexer.k_proj");
        if ((position + int(n)) / state.pool_size > state.top_pools) {
            if (!weights.mul_batch(prefix + "indexer.q_proj.weight", hidden, queries)) return {};
            expect_size(queries, n * dim * state.index_heads, prefix + "indexer.q_proj");
        }
    }
    auto prepare_selections = [&] {
        if (!state.pool_size) return;
        // Update the partial pool in sequence, then freeze the key storage
        // while each query writes its own selection and rotates its own heads.
        for (size_t t = 0; t < n; ++t) {
            append_pool(position + int(t), state, keys.data() + t * dim);
            // Complete pools have fixed indices and are overwritten on reuse.
            if (t < partial_pools.size()) partial_pools[t] = state.pool_sum;
        }
        if (!queries.empty()) {
            tintero::intel::for_prompt_tokens(n, [&](size_t t) {
                const int pos = position + int(t);
                if ((pos + 1) / state.pool_size > state.top_pools)
                    selections[t] = rank_positions(pos, state, queries.data() + t * dim * state.index_heads);
            });
        }
    };
    Vec output;
    if (!weights.attention_block(prefix, hidden, selections, state, output, prepare_selections))
        throw std::runtime_error("Qwen4: lost device attention state");
    state.positions += n;
    return output;
}
#endif

Vec attention(Weights& weights, int layer, const Vec& hidden, int position, AttentionState& state) {
    if (position != state.positions || position == std::numeric_limits<int>::max()) {
        throw std::runtime_error("Qwen4: attention expects sequential positions starting at zero");
    }
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    if (position == 0) configure(weights, prefix, layer, state);
    const size_t d = state.head_dim;
    const size_t kv_stride = d * state.kv_heads;
#ifdef TINTERO_SYCL
    Vec idx_keys, idx_query;
    if (state.pool_size) {
        const size_t dim = state.index_k_norm.size();
        idx_keys = weights.mul(prefix + "indexer.k_proj.weight", hidden);
        expect_size(idx_keys, dim, prefix + "indexer.k_proj");
        if ((position + 1) / state.pool_size > state.top_pools) {
            idx_query = weights.mul(prefix + "indexer.q_proj.weight", hidden);
            expect_size(idx_query, dim * state.index_heads, prefix + "indexer.q_proj");
        }
    }
    std::vector<int> selected;
    // Update the pool and rank after attention_block() initializes state.device
    // on position 0, so pool 0 uses tiled_keys even when pool_size == 1.
    auto prepare_selections = [&] {
        if (!state.pool_size) return;
        append_pool(position, state, idx_keys.data());
        if (!idx_query.empty()) selected = rank_positions(position, state, idx_query.data());
    };
    Vec projected;
    if (weights.attention_block(prefix, hidden, {&selected, 1}, state, projected, prepare_selections)) {
        ++state.positions;
        return projected;
    }
    prepare_selections();
#else
    const auto selected = select_positions(weights, prefix, hidden, position, state);
#endif
    Vec qg = weights.mul(prefix + "attn_q.weight", hidden);
    Vec k = weights.mul(prefix + "attn_k.weight", hidden);
    const Vec v = weights.mul(prefix + "attn_v.weight", hidden);
    expect_size(qg, 2 * d * state.heads, prefix + "attn_q");
    expect_size(k, kv_stride, prefix + "attn_k");
    expect_size(v, kv_stride, prefix + "attn_v");

    for (int h = 0; h < state.kv_heads; ++h) normalize_rotate(k.data() + h*d, state.k_norm, state, position);
    append_half(state.keys, k);
    append_half(state.values, v);
    const int visible = selected.empty() ? position + 1 : static_cast<int>(selected.size());
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    Vec scores(visible), output(d * state.heads, 0.0f);
    for (int h = 0; h < state.heads; ++h) {
        // The GGUF packs [query, gate] for each head. GQA shares consecutive heads.
        float* query = qg.data() + h * 2 * d;
        const float* gate = query + d;
        normalize_rotate(query, state.q_norm, state, position);
        const size_t head_offset = (h / (state.heads / state.kv_heads)) * d;
        for (int j = 0; j < visible; ++j) {
            const int pos = selected.empty() ? j : selected[j];
            const auto* key = state.keys.data() + pos * kv_stride + head_offset;
            scores[j] = dot_cached(query, key, d) * scale;
        }
        const float peak = *std::max_element(scores.begin(), scores.end());
        float denom = 0.0f;
        for (auto& s : scores) {
            s = std::exp(s - peak);
            denom += s;
        }
        float* out = output.data() + h * d;
        for (int j = 0; j < visible; ++j) {
            const int pos = selected.empty() ? j : selected[j];
            const auto* value = state.values.data() + pos * kv_stride + head_offset;
            const float p = scores[j] / denom;
            for (size_t i = 0; i < d; ++i) out[i] += p * unpack_half(value[i]);
        }
        for (size_t i = 0; i < d; ++i) out[i] /= 1.0f + std::exp(-gate[i]);
    }
    Vec result = weights.mul(prefix + "attn_output.weight", output);
    ++state.positions;
    return result;
}

} // namespace qwen4
