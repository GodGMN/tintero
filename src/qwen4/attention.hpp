#pragma once

#include "weights.hpp"

#include <cstdint>
#include <vector>

namespace qwen4 {

#ifdef TINTERO_SYCL
struct SyclAttentionState;
#endif

// One layer's sequence state. KV rows are stored in [position, kv head, channel] order.
struct AttentionState {
    std::vector<uint16_t> keys, values, pooled_keys;
#ifdef TINTERO_SYCL
    std::shared_ptr<SyclAttentionState> device;
    // Device attention tiles keys as [tile, channel, pool within tile].
    // AVX-512 reads those tiles in FP16 directly from pooled_keys.
    Vec tiled_keys;
#endif
    Vec pool_sum, q_norm, k_norm, index_q_norm, index_k_norm, rope_freq;
    int positions = 0;
    int heads = 0, kv_heads = 0, head_dim = 0;
    int pool_size = 0, top_pools = 0, index_heads = 0;
    float epsilon = 0.0f;
};

#ifdef TINTERO_SYCL
// Run the causal host indexer after its projections finish, while the
// in-order queue computes the full attention projections.
void index_positions(AttentionState& state, std::span<const float> keys, std::span<float> queries,
                     std::span<std::vector<int>> selections, std::span<Vec> partial_pools);
void prime_attention(Weights& weights, int layer, const Vec& hidden, AttentionState& state, size_t n);
Vec attention_batch(Weights& weights, int layer, Weights::PromptInput hidden, int position, AttentionState& state,
                    size_t n, std::span<Vec> partial_pools = {});
#endif
Vec attention(Weights& weights, int layer, const Vec& hidden, int position, AttentionState& state);

} // namespace qwen4
