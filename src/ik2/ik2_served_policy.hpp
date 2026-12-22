#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

#ifndef IK2_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define IK2_HD __host__ __device__
#else
#define IK2_HD
#endif
#endif

namespace ik2 {

// Sentinel in GPU-served pick records meaning a cold miss was skipped by opt-in cold-expert pruning.
inline constexpr int kServedPruned = (-2147483647 - 1);

// Default sequence position past which GPU-served partial-cache decode disables speculative
// verification (can be overridden with IK2_SERVED_SPEC_MAX_CTX; 0 disables the cutoff).
inline constexpr int kServedDefaultSpecMaxCtx = 2048;

inline std::size_t served_aligned_slot_bytes(std::size_t slot_bytes) {
    return (slot_bytes + 255) / 256 * 256;
}

// Per-visit coalesced VRAM staging capacity for multi-token verify blocks: `lg_bytes` (the idle
// attention scratch buffer `W.lg`) plus `extra_slots` (idle single-token scratch or prefill stage).
inline int served_block_stage_capacity(std::size_t lg_bytes, std::size_t slot_bytes, int extra_slots) {
    const std::size_t aligned = served_aligned_slot_bytes(slot_bytes);
    const std::size_t lg_slots = aligned > 0 ? (lg_bytes / aligned) : 0;
    const std::size_t total = lg_slots + static_cast<std::size_t>(std::max(0, extra_slots));
    constexpr std::size_t kMaxInt = 2147483647u;
    return static_cast<int>(std::min(total, kMaxInt));
}

// Maximum verify window width T in [0, block_max] such that every layer visit is guaranteed to fit
// all worst-case distinct cold misses (min(experts, T * top_k)) in per-visit VRAM staging without
// falling back to uncoalesced zero-copy PCIe reads.
inline int served_max_block_tokens(const std::vector<std::size_t>& layer_slot_bytes, int experts, int top_k,
                                   std::size_t lg_bytes, int extra_slots, int block_max) {
    if (layer_slot_bytes.empty() || experts <= 0 || top_k <= 0 || block_max <= 0) return 0;
    int min_cap = 2147483647;
    for (std::size_t sb : layer_slot_bytes) {
        if (sb == 0) return 0;
        min_cap = std::min(min_cap, served_block_stage_capacity(lg_bytes, sb, extra_slots));
    }
    if (min_cap >= experts) return block_max;
    return std::min(block_max, min_cap / top_k);
}

struct ServedBlockPlan {
    bool allow_batch = false;
    bool allow_block = false;
    int max_block_tokens = 0;
    int clamped_wmax = 1;
    bool wmax_clamped = false;
};

// Validate GPU-served multi-slot batching and speculative verify window width against per-visit
// VRAM staging capacity.
inline ServedBlockPlan plan_served_block(int max_block_tokens, int batch_width, int requested_wmax) {
    ServedBlockPlan p{};
    p.allow_batch = (batch_width <= 1);
    p.max_block_tokens = std::max(0, max_block_tokens);
    p.allow_block = p.allow_batch && (p.max_block_tokens >= 2);
    if (!p.allow_block) {
        p.clamped_wmax = 1;
        p.wmax_clamped = requested_wmax > 1;
        return p;
    }
    const int req = std::max(2, requested_wmax);
    p.clamped_wmax = std::min(req, p.max_block_tokens);
    p.wmax_clamped = (p.clamped_wmax < req);
    return p;
}

// Returns true when speculative verification may run at sequence position `pos` under GPU-served
// partial expert caching. `spec_max_ctx <= 0` disables the context-length cutoff.
inline bool served_allow_spec_at_pos(bool gpu_served, int pos, int spec_max_ctx) {
    if (!gpu_served || spec_max_ctx <= 0) return true;
    return pos < spec_max_ctx;
}

// Direct fetch-admission limits and slot encoding inside `arena_slots`.
// `arena_slots[k] >= 0` denotes a shared miss-arena slot, `-1` denotes hit/pruned/scratch,
// and `<= -2` encodes direct admission into hot VRAM slot `decode_served_direct_slot(v)`.
inline constexpr int kServedMaxVictims = 32;
inline constexpr int kServedMaxPicks = 32;

IK2_HD inline constexpr int encode_served_direct_slot(int hot_slot) { return -2 - hot_slot; }
IK2_HD inline constexpr bool is_served_direct_slot(int encoded) { return encoded <= -2; }
IK2_HD inline constexpr int decode_served_direct_slot(int encoded) { return -2 - encoded; }

// Pre-computed per-layer coldest active hot-slot candidates uploaded at the end of each token
// for CUDA-graph-safe GPU direct fetch-admission.
struct ServedLayerVictims {
    int32_t active_slots = 0;               // VMM-safe active slot upper bound for this layer
    int32_t count = 0;                      // number of valid candidates in [0, kServedMaxVictims]
    int32_t slot[kServedMaxVictims] = {};   // hot slot index in [0, active_slots)
    int32_t expert[kServedMaxVictims] = {}; // current resident expert id, or -1 if slot is empty
    float score[kServedMaxVictims] = {};    // pre-token score of resident expert (-1e30f if empty)
};

// Decide which kept misses in the current layer visit can be written directly into an active hot
// VRAM victim slot (skipping arena/scratch and avoiding post-token D2D/H2D promotion copies).
// `direct_used_mask` tracks per-layer victim indices already claimed or protected by an earlier
// pick or pass in the same token (reset to 0 at token start), guaranteeing:
//   1. Zero collisions between the K picks of the same visit.
//   2. Zero data races with `overlap = true` (`hit_blob` never aliases a chosen victim slot).
//   3. Multi-pass core safety (a slot replaced or hit in Pass 0 cannot be evicted in Pass 1/2).
//   4. VMM safety (every chosen slot satisfies `0 <= slot < victims->active_slots`).
IK2_HD inline void plan_served_direct_admissions(
    int n, int n_experts, const int* exp_id, const bool* is_miss, const bool* keep,
    const ServedLayerVictims* victims, const float* layer_scores, uint32_t* direct_used_mask,
    float score_decay, float score_cap, float direct_margin, int* out_direct_slot, int* out_evicted_expert) {
    if (n > kServedMaxPicks) n = kServedMaxPicks;
    for (int k = 0; k < n; ++k) {
        out_direct_slot[k] = -1;
        out_evicted_expert[k] = -1;
    }
    if (!victims || !layer_scores || !direct_used_mask || n <= 0 || n_experts <= 0) return;
    const int active = victims->active_slots;
    int nv = victims->count;
    if (active <= 0 || nv <= 0) return;
    if (nv > kServedMaxVictims) nv = kServedMaxVictims;

    uint32_t used = *direct_used_mask;
    // Protect any victim whose expert is routed in this visit: prevents overwriting a slot read
    // concurrently by `hit_blob` under `overlap = true`, and keeps experts hit in earlier core
    // passes from being evicted in later passes of the same token.
    for (int idx = 0; idx < nv; ++idx) {
        if ((used & (uint32_t(1) << idx)) != 0u) continue;
        const int ve = victims->expert[idx];
        if (ve < 0) continue;
        for (int j = 0; j < n; ++j) {
            if (exp_id[j] == ve) {
                used |= (uint32_t(1) << idx);
                break;
            }
        }
    }

    int miss_k[kServedMaxPicks];
    float miss_score[kServedMaxPicks];
    int nm = 0;
    for (int k = 0; k < n; ++k) {
        if (!keep[k] || !is_miss[k]) continue;
        const int e = exp_id[k];
        if (e < 0 || e >= n_experts) continue;
        bool dup = false;
        for (int j = 0; j < nm; ++j) {
            if (exp_id[miss_k[j]] == e) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        float sc = score_decay * layer_scores[e] + 1.0f;
        if (sc > score_cap) sc = score_cap;
        miss_k[nm] = k;
        miss_score[nm] = sc;
        ++nm;
    }
    if (nm == 0) {
        *direct_used_mask = used;
        return;
    }

    // Insertion-sort kept misses descending by projected score (tie-break by smaller expert id).
    for (int i = 1; i < nm; ++i) {
        const int key_k = miss_k[i];
        const float key_s = miss_score[i];
        const int key_e = exp_id[key_k];
        int j = i - 1;
        while (j >= 0) {
            const float prev_s = miss_score[j];
            const int prev_e = exp_id[miss_k[j]];
            if (prev_s > key_s || (prev_s == key_s && prev_e < key_e)) break;
            miss_k[j + 1] = miss_k[j];
            miss_score[j + 1] = prev_s;
            --j;
        }
        miss_k[j + 1] = key_k;
        miss_score[j + 1] = key_s;
    }

    int vi = 0;
    for (int mi = 0; mi < nm; ++mi) {
        const int k = miss_k[mi];
        const int e = exp_id[k];
        const float cand_sc = miss_score[mi];

        int chosen = -1;
        while (vi < nv) {
            const int idx = vi++;
            if ((used & (uint32_t(1) << idx)) != 0u) continue;
            const int vslot = victims->slot[idx];
            if (vslot < 0 || vslot >= active) continue;
            chosen = idx;
            break;
        }
        if (chosen < 0) break;

        const int ve = victims->expert[chosen];
        bool admit = false;
        if (ve < 0) {
            admit = true;
        } else {
            const float vic_sc = score_decay * victims->score[chosen];
            if (direct_margin > 0.0f) {
                admit = (cand_sc >= vic_sc + direct_margin);
            } else {
                admit = (cand_sc > vic_sc) || (cand_sc == vic_sc && e < ve);
            }
        }
        if (!admit) break;

        used |= (uint32_t(1) << chosen);
        out_direct_slot[k] = victims->slot[chosen];
        out_evicted_expert[k] = ve;
    }
    *direct_used_mask = used;
}

// Rank expert indices descending by saved profile count (tie-broken by expert index) and return the top `hot`.
inline std::vector<int> rank_hot_experts(const uint64_t* layer_counts, int experts, int hot) {
    const int k = std::clamp(hot, 0, experts);
    std::vector<int> ord(experts);
    std::iota(ord.begin(), ord.end(), 0);
    if (layer_counts) {
        bool any = false;
        for (int e = 0; e < experts; ++e)
            if (layer_counts[e] > 0) {
                any = true;
                break;
            }
        if (any) {
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                if (layer_counts[a] != layer_counts[b]) return layer_counts[a] > layer_counts[b];
                return a < b;
            });
        }
    }
    ord.resize(k);
    return ord;
}

// Allocate per-layer hot expert slot counts within `hot_budget` bytes by greedily maximizing
// expected decode time saved per byte of VRAM: looped layers (visited multiple times per token)
// and higher-frequency profile experts receive proportionally more VRAM slots.
// Layers with `pinned[l]` set keep all of their experts and are left out of the budget.
inline std::vector<int> allocate_served_hot_slots(const std::vector<std::size_t>& slot_bytes,
                                                  const std::vector<int>& visits_per_token, int experts,
                                                  std::size_t hot_budget, const uint64_t* counts = nullptr,
                                                  const std::vector<bool>& pinned = {}) {
    const int n_layer = int(slot_bytes.size());
    std::vector<int> hot(n_layer, 0);
    auto is_pinned = [&](int l) { return l < int(pinned.size()) && pinned[l]; };
    for (int l = 0; l < n_layer; ++l)
        if (is_pinned(l)) hot[l] = experts;
    if (n_layer == 0 || experts <= 0 || hot_budget == 0) return hot;

    std::size_t full_need = 0;
    for (int l = 0; l < n_layer; ++l)
        if (!is_pinned(l)) full_need += std::size_t(experts) * slot_bytes[l];
    if (hot_budget >= full_need) {
        std::fill(hot.begin(), hot.end(), experts);
        return hot;
    }

    // Zipf prior blended with empirical profile frequencies so unseen prompts still get balanced coverage.
    std::vector<double> zipf(experts, 0.0);
    double zipf_sum = 0.0;
    for (int k = 0; k < experts; ++k) {
        zipf[k] = 1.0 / std::pow(double(k + 1), 0.85);
        zipf_sum += zipf[k];
    }
    for (double& v : zipf) v /= zipf_sum;

    std::vector<std::vector<double>> gain(n_layer, std::vector<double>(experts, 0.0));
    for (int l = 0; l < n_layer; ++l) {
        std::vector<double> emp;
        double sum = 0.0;
        if (counts) {
            emp.resize(experts);
            for (int e = 0; e < experts; ++e) {
                emp[e] = double(counts[std::size_t(l) * experts + e]);
                sum += emp[e];
            }
            if (sum > 0.0) {
                std::sort(emp.begin(), emp.end(), std::greater<double>());
                for (double& v : emp) v /= sum;
            }
        }
        const double vis = double(std::max(1, visits_per_token[l]));
        const double mb = double(std::max<std::size_t>(1, slot_bytes[l])) / 1048576.0;
        // Bandwidth term (slot_bytes cancels) + small per-miss fixed-overhead term (~0.5 MiB equivalent).
        const double byte_factor = 1.0 + 0.5 / std::max(0.5, mb);
        for (int k = 0; k < experts; ++k) {
            const double p = (sum > 0.0) ? (0.7 * emp[k] + 0.3 * zipf[k]) : zipf[k];
            gain[l][k] = vis * p * byte_factor;
        }
    }

    std::size_t rem = hot_budget;
    for (;;) {
        int best_l = -1;
        double best_g = -1.0;
        for (int l = 0; l < n_layer; ++l) {
            if (is_pinned(l) || hot[l] >= experts || slot_bytes[l] > rem) continue;
            const double g = gain[l][hot[l]];
            if (g > best_g) {
                best_g = g;
                best_l = l;
            }
        }
        if (best_l < 0) break;
        ++hot[best_l];
        rem -= slot_bytes[best_l];
    }
    return hot;
}

// End-of-prompt exponential recency configuration for prefill score warming.
// With decay lambda = (1 - tail_heat_share)^(1 / window_tokens), the last `window_tokens`
// (~2,000) tokens receive `tail_heat_share` (~50%) of the total heat weight.
struct PrefillRecencyConfig {
    bool enabled = true;
    int window_tokens = 2000;
    float tail_heat_share = 0.50f;
};

inline double prefill_recency_decay_rate(int window_tokens, float tail_heat_share = 0.50f) {
    const int win = std::max(1, window_tokens);
    const double share = std::clamp(static_cast<double>(tail_heat_share), 0.05, 0.95);
    return std::exp(std::log(1.0 - share) / static_cast<double>(win));
}

// Decayed LFU scores for the GPU-served hot sets: each pick adds 1 (capped), every token multiplies by `decay`.
// The saved profile seeds the scores, so a fresh session starts from the usual experts and then follows the
// conversation.
struct ServedScores {
    std::vector<float> score;
    std::vector<uint8_t> final_had_prior;
    int experts = 0;
    float decay = 0.96f, cap = 4.0f;

    void init(int layers, int n_experts, const uint64_t* counts) {
        experts = n_experts;
        score.assign(std::size_t(layers) * n_experts, 0.0f);
        final_had_prior.assign(std::size_t(layers), 0);
        if (!counts) return;
        for (int l = 0; l < layers; ++l) {
            uint64_t top = 0;
            for (int e = 0; e < n_experts; ++e) top = std::max(top, counts[std::size_t(l) * n_experts + e]);
            if (!top) continue;
            for (int e = 0; e < n_experts; ++e)
                score[std::size_t(l) * n_experts + e] = cap * float(double(counts[std::size_t(l) * n_experts + e]) / double(top));
        }
    }
    void next_token() {
        for (float& v : score) v *= decay;
    }
    // Default prompt-end window for prefill score warming: at decay=0.96, 0.96^128 ~= 0.0054.
    static constexpr int kPrefillTailWindow = 128;

    void next_tokens(int n) {
        if (n <= 0) return;
        const float factor = (n == 1) ? decay : std::pow(decay, float(n));
        for (float& v : score) v *= factor;
    }
    void pick(int layer, int expert) {
        float& v = score[std::size_t(layer) * experts + expert];
        v = std::min(cap, v + 1.0f);
    }

    // Update one layer's decayed LFU scores from a prefill chunk's routing picks (`top[T * K]`).
    // Pass `decay_layer = true` once per physical layer per chunk (e.g. pass 0 of a looped core),
    // and `false` on later passes of the same chunk so all passes accumulate onto one decayed baseline.
    void observe_prefill(int layer, const int* top, int T, int K, bool decay_layer,
                         int tail_window = kPrefillTailWindow) {
        if (!top || T <= 0 || K <= 0 || experts <= 0 || layer < 0) return;
        const std::size_t base = std::size_t(layer) * std::size_t(experts);
        if (base + std::size_t(experts) > score.size()) return;
        float* s = score.data() + base;
        if (decay_layer) {
            const float factor = std::pow(decay, float(T));
            for (int e = 0; e < experts; ++e) s[e] *= factor;
        }
        const int win = std::max(1, tail_window);
        const int t0 = std::max(0, T - win);
        float w = 1.0f;
        for (int t = T - 1; t >= t0; --t) {
            const int* picks = top + std::size_t(t) * std::size_t(K);
            for (int k = 0; k < K; ++k) {
                const int e = picks[k];
                if (e >= 0 && e < experts) s[e] = std::min(cap, s[e] + w);
            }
            w *= decay;
        }
    }

    // Final-chunk-aware prefill score update: on non-final chunks (or when recency is disabled),
    // behaves identically to `observe_prefill`. On the final prefill chunk (`is_final_chunk == true`),
    // applies exponential recency weighting over the last ~`cfg.window_tokens` (~2,000) tokens
    // giving the recent tail ~`cfg.tail_heat_share` (~50%) heat share so decode starts warm for the
    // end of the prompt. `visits` is the layer's pass count (1 for outer layers, n_pass for looped core).
    void observe_prefill_with_recency(int layer, const int* top, int T, int K, bool decay_layer,
                                      bool is_final_chunk, int visits = 1,
                                      const PrefillRecencyConfig& cfg = {}) {
        if (!is_final_chunk || !cfg.enabled) {
            observe_prefill(layer, top, T, K, decay_layer);
            return;
        }
        if (!top || T <= 0 || K <= 0 || experts <= 0 || layer < 0) return;
        const std::size_t base = std::size_t(layer) * std::size_t(experts);
        if (base + std::size_t(experts) > score.size()) return;
        float* s = score.data() + base;
        if (final_had_prior.size() <= std::size_t(layer)) {
            final_had_prior.resize(std::size_t(layer) + 1, 0);
        }

        const float share = std::clamp(cfg.tail_heat_share, 0.05f, 0.95f);
        const int n_visits = std::max(1, visits);
        const double lambda = prefill_recency_decay_rate(cfg.window_tokens, share);

        std::vector<double> rec(std::size_t(experts), 0.0);
        double w = 1.0;
        for (int t = T - 1; t >= 0; --t) {
            const int* picks = top + std::size_t(t) * std::size_t(K);
            for (int k = 0; k < K; ++k) {
                const int e = picks[k];
                if (e >= 0 && e < experts) rec[std::size_t(e)] += w;
            }
            w *= lambda;
            if (w < 1e-9) break;
        }
        double max_rec = 0.0;
        for (double v : rec) max_rec = std::max(max_rec, v);

        if (decay_layer) {
            float prev_max = 0.0f;
            for (int e = 0; e < experts; ++e) prev_max = std::max(prev_max, s[e]);
            const bool had_prior = (prev_max > 0.0f);
            final_had_prior[std::size_t(layer)] = had_prior ? 1 : 0;
            const float chunk_decay = static_cast<float>(std::pow(lambda, static_cast<double>(T)));
            const float prior_scale = had_prior ? ((1.0f - share) * chunk_decay) : 0.0f;
            const float rec_scale = (max_rec > 0.0)
                ? static_cast<float>((had_prior ? share : 1.0f) * cap / (double(n_visits) * max_rec))
                : 0.0f;
            for (int e = 0; e < experts; ++e) {
                const float v = s[e] * prior_scale + static_cast<float>(rec[std::size_t(e)]) * rec_scale;
                s[e] = std::min(cap, v);
            }
        } else if (max_rec > 0.0) {
            const bool had_prior = final_had_prior[std::size_t(layer)] != 0;
            const float rec_scale = static_cast<float>((had_prior ? share : 1.0f) * cap / (double(n_visits) * max_rec));
            for (int e = 0; e < experts; ++e) {
                s[e] = std::min(cap, s[e] + static_cast<float>(rec[std::size_t(e)]) * rec_scale);
            }
        }
    }
    const float* layer(int l) const { return score.data() + std::size_t(l) * experts; }
};

// Each reserve is dedicated to one router pick of one physical layer visit.
// A miss temporarily makes that expert resident for the rest of the token.
struct ServedSlots {
    std::vector<int> owner, reserve;
    int hot = 0;

    ServedSlots() = default;
    ServedSlots(int slots, int visits_times_k, const std::vector<int>& initial_hot = {})
        : owner(slots, -1), reserve(visits_times_k), hot(slots - visits_times_k) {
        if (!initial_hot.empty()) {
            const int n = std::min(hot, int(initial_hot.size()));
            for (int i = 0; i < n; ++i) owner[i] = initial_hot[i];
        } else {
            for (int i = 0; i < hot; ++i) owner[i] = i;
        }
        for (int i = 0; i < visits_times_k; ++i) reserve[i] = hot + i;
    }

    void write_table(const uint8_t** table, int experts, const uint8_t* cold, const uint8_t* cache, std::size_t bytes) const {
        for (int e = 0; e < experts; ++e) table[e] = cold + e * bytes;
        for (int s = 0; s < int(owner.size()); ++s)
            if (owner[s] >= 0) table[owner[s]] = cache + s * bytes;
        for (int i = 0; i < int(reserve.size()); ++i) table[experts + i] = cache + reserve[i] * bytes;
    }

    // Select up to reserve.size() unique non-resident missed experts that outscore the coldest resident slots,
    // returning (reserve_slot, expert_id) pairs ready to copy into cache before calling refill().
    template <class Score>
    std::vector<std::pair<int, int>> plan_reserve_fills(const std::vector<std::pair<int, int>>& misses,
                                                        const Score* frequency) const {
        std::vector<std::pair<int, int>> out;
        if (hot <= 0 || reserve.empty() || misses.empty()) return out;

        std::vector<int> cand;
        cand.reserve(misses.size());
        for (const auto& [e, _] : misses) {
            if (e < 0) continue;
            if (std::find(owner.begin(), owner.end(), e) != owner.end()) continue;
            if (std::find(cand.begin(), cand.end(), e) != cand.end()) continue;
            cand.push_back(e);
        }
        if (cand.empty()) return out;

        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            if (frequency[a] != frequency[b]) return frequency[a] > frequency[b];
            return a < b;
        });

        std::vector<int> resident;
        resident.reserve(owner.size());
        for (int e : owner)
            if (e >= 0) resident.push_back(e);
        std::sort(resident.begin(), resident.end(), [&](int a, int b) {
            if (frequency[a] != frequency[b]) return frequency[a] < frequency[b];
            return a > b;
        });

        const int empty_hot = std::max(0, hot - int(resident.size()));
        const std::size_t cap = std::min(cand.size(), reserve.size());
        std::size_t ri = 0;
        for (std::size_t ci = 0; ci < cap; ++ci) {
            const int e = cand[ci];
            bool take = false;
            if (int(ci) < empty_hot) {
                take = true;
            } else if (ri < resident.size()) {
                const int old_e = resident[ri];
                take = (frequency[e] > frequency[old_e]) || (frequency[e] == frequency[old_e] && e < old_e);
                if (take) ++ri;
            }
            if (!take) break;
            out.push_back({reserve[out.size()], e});
        }
        return out;
    }

    template <class Score>
    void refill(const Score* frequency) {
        std::vector<int> used;
        for (int s = 0; s < int(owner.size()); ++s)
            if (owner[s] >= 0) used.push_back(s);
        std::sort(used.begin(), used.end(), [&](int a, int b) {
            if (frequency[owner[a]] != frequency[owner[b]]) return frequency[owner[a]] > frequency[owner[b]];
            return owner[a] < owner[b];
        });
        for (int i = hot; i < int(used.size()); ++i) owner[used[i]] = -1;
        int next = 0;
        for (int s = 0; s < int(owner.size()); ++s)
            if (owner[s] < 0) reserve[next++] = s;
    }
};

// Arena-backed per-layer hot expert pool: every slot in `owner[0..active-1]` is a hot VRAM slot
// (no per-visit reserve slots locked per layer). Misses during a token land in a shared GPU miss
// arena (for cross-pass loop reuse) or a shared K-slot scratch buffer, and `plan_promotions`
// selectively promotes only the missed experts that outscore the coldest resident hot slots.
struct ServedHotPool {
    struct Promotion {
        int expert = -1;
        int slot = -1;
        int evicted = -1;
        int arena_slot = -1;   // >= 0: copy D2D from shared arena; < 0: copy H2D from host
    };
    struct Move {
        int src_slot = -1;
        int dst_slot = -1;
        int expert = -1;
    };

    std::vector<int> owner;     // [max_slots]: expert id or -1
    std::vector<int> slot_of;   // [experts]: slot index or -1
    int max_slots = 0;
    int active = 0;

    ServedHotPool() = default;
    ServedHotPool(int cap, int experts, const std::vector<int>& initial_hot = {}) {
        init(cap, cap, experts, initial_hot);
    }

    void init(int cap, int active_slots, int experts, const std::vector<int>& initial_hot = {}) {
        max_slots = std::max(0, cap);
        active = std::clamp(active_slots, 0, max_slots);
        owner.assign(max_slots, -1);
        slot_of.assign(std::max(0, experts), -1);
        if (!initial_hot.empty()) {
            const int n = std::min(active, int(initial_hot.size()));
            for (int i = 0; i < n; ++i) {
                const int e = initial_hot[i];
                if (e >= 0 && e < experts && slot_of[e] < 0) {
                    owner[i] = e;
                    slot_of[e] = i;
                }
            }
        } else {
            const int n = std::min(active, experts);
            for (int i = 0; i < n; ++i) {
                owner[i] = i;
                slot_of[i] = i;
            }
        }
    }

    void write_table(const uint8_t** table, int experts, const uint8_t* cold, const uint8_t* cache,
                     std::size_t bytes) const {
        for (int e = 0; e < experts; ++e) table[e] = cold + std::size_t(e) * bytes;
        for (int s = 0; s < active; ++s) {
            if (owner[s] >= 0) table[owner[s]] = cache + std::size_t(s) * bytes;
        }
    }

    // Build the coldest up-to-`max_victims` candidate slots from `[0 .. active - 1]` for GPU direct
    // fetch-admission. Empty active slots come first (`expert = -1`), followed by occupied slots
    // sorted ascending by score (tie-broken by larger expert id, matching `plan_promotions`).
    template <class Score>
    ServedLayerVictims build_victims(const Score* scores, int max_victims = kServedMaxVictims) const {
        ServedLayerVictims out{};
        out.active_slots = active;
        if (active <= 0 || max_victims <= 0) return out;
        const int cap = std::min(std::min(max_victims, kServedMaxVictims), active);
        std::vector<int> cand;
        cand.reserve(active);
        for (int s = 0; s < active; ++s) cand.push_back(s);
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            const bool ea = owner[a] < 0;
            const bool eb = owner[b] < 0;
            if (ea != eb) return ea;
            if (ea) return a < b;
            const float sa = static_cast<float>(scores[owner[a]]);
            const float sb = static_cast<float>(scores[owner[b]]);
            if (sa != sb) return sa < sb;
            return owner[a] > owner[b];
        });
        const int n = std::min(cap, int(cand.size()));
        out.count = n;
        for (int i = 0; i < n; ++i) {
            const int s = cand[i];
            out.slot[i] = s;
            out.expert[i] = owner[s];
            out.score[i] = (owner[s] >= 0) ? static_cast<float>(scores[owner[s]]) : -1e30f;
        }
        return out;
    }

    // Commit a GPU direct fetch-admission (expert `expert` written directly into hot slot `slot`)
    // to host pool state, preserving the `owner[s] == e <=> slot_of[e] == s` bijection.
    bool apply_direct_admission(int expert, int slot, int* evicted_out = nullptr) {
        if (evicted_out) *evicted_out = -1;
        if (slot < 0 || slot >= active || expert < 0 || expert >= int(slot_of.size())) return false;
        const int prev_slot = slot_of[expert];
        if (prev_slot == slot && owner[slot] == expert) return true;
        if (prev_slot >= 0 && prev_slot < max_slots && owner[prev_slot] == expert) {
            owner[prev_slot] = -1;
        }
        const int old_e = owner[slot];
        if (old_e >= 0 && old_e < int(slot_of.size()) && slot_of[old_e] == slot) {
            slot_of[old_e] = -1;
        }
        owner[slot] = expert;
        slot_of[expert] = slot;
        if (evicted_out) *evicted_out = old_e;
        return true;
    }

    // Given this token's (expert, arena_slot) misses for this layer, plan promotions into `0..active-1`.
    // Deduplicates repeated misses (preferring a valid arena_slot >= 0 for fast D2D promotion).
    template <class Score>
    std::vector<Promotion> plan_promotions(const std::vector<std::pair<int, int>>& misses, const Score* scores,
                                           float margin = 0.0f) {
        std::vector<Promotion> out;
        if (active <= 0 || misses.empty()) return out;

        // Deduplicate misses not already resident; keep any valid arena_slot >= 0.
        std::vector<std::pair<int, int>> cand;
        cand.reserve(misses.size());
        for (const auto& [e, aslot] : misses) {
            if (e < 0 || e >= int(slot_of.size()) || slot_of[e] >= 0) continue;
            bool found = false;
            for (auto& c : cand) {
                if (c.first == e) {
                    if (c.second < 0 && aslot >= 0) c.second = aslot;
                    found = true;
                    break;
                }
            }
            if (!found) cand.push_back({e, aslot});
        }
        if (cand.empty()) return out;

        // Sort candidates descending by score (tie-break by smaller expert id).
        std::sort(cand.begin(), cand.end(), [&](const auto& a, const auto& b) {
            if (scores[a.first] != scores[b.first]) return scores[a.first] > scores[b.first];
            return a.first < b.first;
        });

        // 1. Fill any free active slots first.
        std::size_t ci = 0;
        for (int s = 0; s < active && ci < cand.size(); ++s) {
            if (owner[s] >= 0) continue;
            const int e = cand[ci].first;
            const int aslot = cand[ci].second;
            ++ci;
            owner[s] = e;
            slot_of[e] = s;
            out.push_back({e, s, -1, aslot});
        }
        if (ci >= cand.size()) return out;

        // 2. Compare remaining candidates against coldest resident slots in 0..active-1.
        std::vector<int> resident;
        resident.reserve(active);
        for (int s = 0; s < active; ++s) {
            if (owner[s] >= 0) resident.push_back(s);
        }
        std::sort(resident.begin(), resident.end(), [&](int a, int b) {
            if (scores[owner[a]] != scores[owner[b]]) return scores[owner[a]] < scores[owner[b]];
            return owner[a] > owner[b];
        });

        std::size_t ri = 0;
        while (ci < cand.size() && ri < resident.size()) {
            const int e = cand[ci].first;
            const int aslot = cand[ci].second;
            const int s = resident[ri];
            const int old_e = owner[s];
            const bool better = (margin > 0.0f)
                ? (static_cast<float>(scores[e]) >= static_cast<float>(scores[old_e]) + margin)
                : ((scores[e] > scores[old_e]) || (scores[e] == scores[old_e] && e < old_e));
            if (!better) break;
            slot_of[old_e] = -1;
            owner[s] = e;
            slot_of[e] = s;
            out.push_back({e, s, old_e, aslot});
            ++ci;
            ++ri;
        }
        return out;
    }

    // Shrink `active` down to `new_active` so trailing slots `[new_active .. old_active - 1]`
    // can be unmapped via elastic VMM. Moves any hotter experts out of the tail into colder head slots.
    template <class Score>
    std::vector<Move> shrink_to(int new_active, const Score* scores) {
        std::vector<Move> moves;
        new_active = std::clamp(new_active, 0, active);
        if (new_active == active) return moves;

        // Gather tail experts (hottest first) and head slots (empty first, then coldest first).
        std::vector<int> tail_slots;
        for (int s = new_active; s < active; ++s) {
            if (owner[s] >= 0) tail_slots.push_back(s);
        }
        std::sort(tail_slots.begin(), tail_slots.end(), [&](int a, int b) {
            if (scores[owner[a]] != scores[owner[b]]) return scores[owner[a]] > scores[owner[b]];
            return owner[a] < owner[b];
        });

        std::vector<int> head_slots;
        head_slots.reserve(new_active);
        for (int s = 0; s < new_active; ++s) head_slots.push_back(s);
        std::sort(head_slots.begin(), head_slots.end(), [&](int a, int b) {
            if ((owner[a] < 0) != (owner[b] < 0)) return owner[a] < 0;
            if (owner[a] < 0) return a < b;
            if (scores[owner[a]] != scores[owner[b]]) return scores[owner[a]] < scores[owner[b]];
            return owner[a] > owner[b];
        });

        std::size_t ti = 0, hi = 0;
        while (ti < tail_slots.size() && hi < head_slots.size()) {
            const int ts = tail_slots[ti];
            const int hs = head_slots[hi];
            const int te = owner[ts];
            const int he = owner[hs];
            const bool keep_tail = (he < 0) || (scores[te] > scores[he]) || (scores[te] == scores[he] && te < he);
            if (!keep_tail) break;
            if (he >= 0) slot_of[he] = -1;
            owner[hs] = te;
            slot_of[te] = hs;
            owner[ts] = -1;
            moves.push_back({ts, hs, te});
            ++ti;
            ++hi;
        }
        for (int s = new_active; s < active; ++s) {
            if (owner[s] >= 0) {
                slot_of[owner[s]] = -1;
                owner[s] = -1;
            }
        }
        active = new_active;
        return moves;
    }

    void grow_to(int new_active) {
        active = std::clamp(new_active, active, max_slots);
    }
};

// Execution schedule for one layer's prefill MoE: separates VRAM-resident hits from prefetched
// hits and missing experts so compute runs all resident hits first while H2D DMA stages misses.
struct PrefillMoeGroup {
    enum class Kind { kResidentHits, kPrefetchHits, kMissBatch };
    Kind kind = Kind::kResidentHits;
    int wait_batch = -1;       // -1: ready immediately; >= 0: prefetch or miss/stage batch index
    int row_start = 0;         // contiguous slice start in packed [0..S) rows when batched
    int row_count = 0;         // total routed token rows in this group
    std::vector<int> exps;     // experts executed in this group
};

struct PrefillMoePlan {
    std::vector<PrefillMoeGroup> groups;
    std::vector<int> row_order;   // active experts ordered group-by-group for contiguous batching
    int max_group_rows = 0;
    bool use_batch = false;
};

// Build a hits-first execution plan for `run_prefill_moe`.
// - Resident hits run first with zero stream waits.
// - Optional prefetched hits (`pf_batch[e] >= 0`) are grouped by ascending prefetch batch.
// - Missing experts are grouped into `miss_batch_size` batches matching the staging ring or H2D copy batches.
// When `want_batch` is true and the largest group fits in the prefill scratch (`lg_bytes` and `gu32_bytes`),
// `use_batch` is enabled even with misses: each group runs one gather + SwiGLU + per-expert GEMMs into
// `sorted_out`, and one `combine_prefill_groups` reduces in exact ascending expert order.
inline PrefillMoePlan plan_prefill_moe(const int* cnt, const std::vector<int>& hit_exps,
                                       const std::vector<int>& miss_exps, const int* pf_batch,
                                       int miss_batch_size, bool want_batch, int C, int F, int S,
                                       std::size_t lg_bytes, std::size_t gu32_bytes) {
    PrefillMoePlan plan;
    if (!cnt || S <= 0) return plan;

    PrefillMoeGroup resident;
    resident.kind = PrefillMoeGroup::Kind::kResidentHits;
    std::vector<std::pair<int, int>> pf_pairs;
    for (int e : hit_exps) {
        const int n = cnt[e];
        if (n <= 0) continue;
        const int pb = pf_batch ? pf_batch[e] : -1;
        if (pb >= 0) {
            pf_pairs.push_back({pb, e});
        } else {
            resident.exps.push_back(e);
            resident.row_count += n;
        }
    }

    int row_cursor = 0;
    auto emit_group = [&](PrefillMoeGroup&& g) {
        if (g.exps.empty() || g.row_count <= 0) return;
        g.row_start = row_cursor;
        row_cursor += g.row_count;
        plan.max_group_rows = std::max(plan.max_group_rows, g.row_count);
        plan.row_order.insert(plan.row_order.end(), g.exps.begin(), g.exps.end());
        plan.groups.push_back(std::move(g));
    };

    emit_group(std::move(resident));

    if (!pf_pairs.empty()) {
        std::stable_sort(pf_pairs.begin(), pf_pairs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        for (std::size_t i = 0; i < pf_pairs.size();) {
            PrefillMoeGroup g;
            g.kind = PrefillMoeGroup::Kind::kPrefetchHits;
            g.wait_batch = pf_pairs[i].first;
            while (i < pf_pairs.size() && pf_pairs[i].first == g.wait_batch) {
                const int e = pf_pairs[i].second;
                g.exps.push_back(e);
                g.row_count += cnt[e];
                ++i;
            }
            emit_group(std::move(g));
        }
    }

    const int bs = std::max(1, miss_batch_size);
    const int n_miss = int(miss_exps.size());
    for (int b0 = 0, b = 0; b0 < n_miss; b0 += bs, ++b) {
        const int b1 = std::min(n_miss, b0 + bs);
        PrefillMoeGroup g;
        g.kind = PrefillMoeGroup::Kind::kMissBatch;
        g.wait_batch = b;
        g.exps.reserve(std::size_t(b1 - b0));
        for (int m = b0; m < b1; ++m) {
            const int e = miss_exps[m];
            if (cnt[e] <= 0) continue;
            g.exps.push_back(e);
            g.row_count += cnt[e];
        }
        emit_group(std::move(g));
    }

    if (want_batch && !plan.groups.empty() && C > 0 && F > 0 && (C % 8) == 0 && plan.max_group_rows > 0) {
        // sorted_out occupies [S][C] floats at X.lg; sorted_input follows it with [max_group_rows][max(C, F)] f16.
        const std::size_t out_bytes = std::size_t(S) * std::size_t(C) * sizeof(float);
        const std::size_t in_bytes =
            std::size_t(plan.max_group_rows) * std::size_t(std::max(C, F)) * sizeof(uint16_t);
        const std::size_t gu_bytes =
            std::size_t(plan.max_group_rows) * 2 * std::size_t(F) * sizeof(float);
        plan.use_batch =
            (out_bytes <= lg_bytes) && (in_bytes <= lg_bytes - out_bytes) && (gu_bytes <= gu32_bytes);
    }
    return plan;
}

// Sort each token's K packed row indices in `inv[t*K .. (t+1)*K)` by ascending expert id `top[t*K + k]`.
// Keeps `combine_prefill_groups` FP32 summation order identical to ascending expert index order
// regardless of hits-first or staged-batch row packing.
inline void sort_token_rows_by_expert(const int* top, int* inv, int T, int K) {
    if (!top || !inv || T <= 0 || K <= 1) return;
    int exp_stack[64];
    std::vector<int> exp_heap;
    int* exps = exp_stack;
    if (K > 64) {
        exp_heap.resize(std::size_t(K));
        exps = exp_heap.data();
    }
    for (int t = 0; t < T; ++t) {
        const std::size_t base = std::size_t(t) * std::size_t(K);
        for (int k = 0; k < K; ++k) exps[k] = top[base + k];
        int* rows = inv + base;
        for (int i = 1; i < K; ++i) {
            const int e = exps[i];
            const int r = rows[i];
            int j = i - 1;
            while (j >= 0 && (exps[j] > e || (exps[j] == e && rows[j] > r))) {
                exps[j + 1] = exps[j];
                rows[j + 1] = rows[j];
                --j;
            }
            exps[j + 1] = e;
            rows[j + 1] = r;
        }
    }
}

// Execution strategy for short-prompt grouped MoE under GPU-served experts.
enum class ServedShortMode {
    Direct,      // Every active expert is already in VRAM: single grouped launch, zero DMA.
    SingleWave,  // All cold misses fit in the VRAM staging buffer at once (overlapped with VRAM hits; supports LoRA).
    MultiWave,   // Cold misses exceed staging buffer: ring-staged waves of `stage_slots / stage_ring` misses (!LoRA).
    Fallback,    // Cannot stage in the grouped path (no staging buffer, or LoRA with misses > stage_slots).
};

struct ServedShortWave {
    int miss_begin = 0;   // [miss_begin, miss_end) in ServedShortPlan::miss_experts / miss_dst_slots
    int miss_end = 0;
    int group_begin = 0;  // [group_begin, group_end) in gb / gn / gtok / grow
    int group_end = 0;
    int ring_slot = 0;    // [0, stage_ring) event / ring partition index
};

struct ServedShortPlan {
    ServedShortMode mode = ServedShortMode::Direct;
    int hit_experts = 0;
    int miss_expert_count = 0;
    int hit_groups = 0;
    int total_groups = 0;
    int wave_cap = 0;
    std::vector<int> miss_experts;
    std::vector<int> miss_dst_slots;
    std::vector<ServedShortWave> waves;
};

// Plan grouped MoE dispatch for a short prompt (or off-graph single token) under GPU-served experts.
// Populates `gb`, `gn`, `gtok`, `grow` so every group pointer refers strictly to VRAM (hot cache slots for
// hits, `stage_base` slots for cold misses). Hit groups are placed contiguously in `[0, hit_groups)` and
// miss groups follow per wave in `[hit_groups, total_groups)` so hit compute overlaps with cold-expert DMA.
// When `mode == ServedShortMode::Fallback`, the output group tables are left untouched and the caller must
// fall through to an ExpertCache or ring-staged `run_prefill_moe` path.
inline ServedShortPlan plan_served_short_groups(
    const int* top, int S, int K, int E, int group_max,
    const uint8_t* const* tab, const uint8_t* cold_base, std::size_t slot_bytes,
    uint8_t* stage_base, std::size_t stage_slot_stride, int stage_slots, int stage_ring,
    bool has_lora,
    const uint8_t** gb, int* gn, int* gtok, int* grow) {
    ServedShortPlan plan;
    if (S <= 0 || K <= 0 || E <= 0 || group_max <= 0) return plan;

    auto is_cold = [&](const uint8_t* p) {
        return cold_base != nullptr && slot_bytes > 0 && p >= cold_base &&
               p < cold_base + std::size_t(E) * slot_bytes;
    };

    std::vector<int> cnt(E, 0);
    std::vector<int> hit_exps;
    hit_exps.reserve(std::size_t(std::min(S, E)));
    plan.miss_experts.reserve(std::size_t(std::min(S, E)));
    for (int i = 0; i < S; ++i) {
        const int e = top[i];
        if (cnt[e]++ == 0) {
            if (is_cold(tab[e])) plan.miss_experts.push_back(e);
            else hit_exps.push_back(e);
        }
    }
    plan.hit_experts = int(hit_exps.size());
    plan.miss_expert_count = int(plan.miss_experts.size());

    const int n_miss = plan.miss_expert_count;
    const bool have_stage = stage_base != nullptr && stage_slot_stride > 0 && stage_slots > 0;
    if (n_miss == 0) {
        plan.mode = ServedShortMode::Direct;
    } else if (have_stage && n_miss <= stage_slots) {
        plan.mode = ServedShortMode::SingleWave;
        plan.wave_cap = n_miss;
    } else if (have_stage && !has_lora && stage_ring > 0 && stage_slots >= stage_ring) {
        plan.mode = ServedShortMode::MultiWave;
        plan.wave_cap = stage_slots / stage_ring;
    } else {
        plan.mode = ServedShortMode::Fallback;
        return plan;
    }

    std::vector<int> exp_cur(E, -1);
    int G = 0;
    for (int e : hit_exps) {
        const int ng = (cnt[e] + group_max - 1) / group_max;
        exp_cur[e] = G;
        for (int j = 0; j < ng; ++j) {
            gb[G + j] = tab[e];
            gn[G + j] = 0;
        }
        G += ng;
    }
    plan.hit_groups = G;

    if (n_miss > 0) {
        plan.miss_dst_slots.resize(std::size_t(n_miss));
        const int cap = plan.wave_cap;
        const int n_waves = (n_miss + cap - 1) / cap;
        plan.waves.reserve(std::size_t(n_waves));
        for (int b = 0; b < n_waves; ++b) {
            const int m0 = b * cap;
            const int m1 = std::min(n_miss, m0 + cap);
            const int r = (plan.mode == ServedShortMode::SingleWave) ? 0 : (b % stage_ring);
            const int g_begin = G;
            for (int m = m0; m < m1; ++m) {
                const int e = plan.miss_experts[std::size_t(m)];
                const int dst_slot = (plan.mode == ServedShortMode::SingleWave) ? m : (r * cap + (m - m0));
                plan.miss_dst_slots[std::size_t(m)] = dst_slot;
                const uint8_t* ptr = stage_base + std::size_t(dst_slot) * stage_slot_stride;
                const int ng = (cnt[e] + group_max - 1) / group_max;
                exp_cur[e] = G;
                for (int j = 0; j < ng; ++j) {
                    gb[G + j] = ptr;
                    gn[G + j] = 0;
                }
                G += ng;
            }
            plan.waves.push_back({m0, m1, g_begin, G, r});
        }
    }
    plan.total_groups = G;

    for (int i = 0; i < S; ++i) {
        const int e = top[i];
        int g = exp_cur[e];
        if (gn[g] == group_max) g = ++exp_cur[e];
        gtok[std::size_t(g) * std::size_t(group_max) + std::size_t(gn[g])] = i / K;
        grow[std::size_t(g) * std::size_t(group_max) + std::size_t(gn[g])] = i;
        ++gn[g];
    }
    return plan;
}

// Configuration for GPU-served dynamic prefill staging ring and zero-copy pointer-swap promotion.
struct DynamicPrefillStageConfig {
    bool dynamic_ring = true;       // temporarily borrow coldest non-hit hot slots to widen staging ring
    bool zero_copy_promote = true;  // swap slot ownership in-place when a staged miss beats a resident
    float max_borrow_frac = 0.25f;  // safe upper bound on fraction of active hot slots borrowed
    int min_resident_keep = 4;      // minimum active hot slots kept untouched
    float promote_margin = 0.25f;   // hysteresis advantage over coldest resident to swap ownership
};

struct ServedPrefillStageSlot {
    bool from_pool = false;    // false: served.stage[index]; true: borrowed sl.cache[index]
    int index = -1;
    int orig_expert = -1;      // for from_pool==true: resident expert occupying this slot before borrow (-1 if empty)
    int final_expert = -1;     // last missed expert written into this slot during the layer call (-1 if unused)
    bool promote = false;      // true iff final_expert wins zero-copy ownership swap into sl.pool
    bool need_restore = false; // true iff from_pool && !promote && final_expert >= 0 && orig_expert >= 0
};

struct ServedPrefillRingPlan {
    struct D2dPromotion {
        int expert = -1;
        int dst_slot = -1;
        int evicted = -1;
    };

    int ring_depth = 1;
    int batch_size = 1;
    int base_stage_used = 0;
    int borrowed_slots = 0;
    int zero_copy_promos = 0;
    int restore_count = 0;
    std::vector<int> miss_order;                    // exact permutation of miss_exps
    std::vector<ServedPrefillStageSlot> ring_slots; // [ring_depth * batch_size] physical slot descriptors
    std::vector<int> miss_ring_slot;                // [miss_order.size()] -> index in ring_slots
    std::vector<D2dPromotion> d2d_promotions;       // overflow promotable misses targeting disjoint unborrowed slots
};

// Compute how many coldest non-hit hot slots to temporarily borrow during prefill.
// Strictly bounded by `max_borrow_frac` of `active_hot_slots`, `min_resident_keep`, and `available_non_hit`.
inline int compute_served_prefill_borrow(int base_stage_slots, int active_hot_slots, int available_non_hit,
                                         int chunk_tokens, int n_miss, int n_promotable,
                                         const DynamicPrefillStageConfig& cfg = {}) {
    if (!cfg.dynamic_ring || active_hot_slots <= 0 || available_non_hit <= 0 ||
        chunk_tokens <= 1 || n_miss <= 0) {
        return 0;
    }
    const float clamped_frac = std::clamp(cfg.max_borrow_frac, 0.0f, 0.50f);
    const int frac_cap = static_cast<int>(std::floor(static_cast<float>(active_hot_slots) * clamped_frac));
    const int keep_cap = std::max(0, active_hot_slots - std::max(0, cfg.min_resident_keep));
    const int hard_cap = std::min({frac_cap, keep_cap, available_non_hit, n_miss});
    if (hard_cap <= 0) return 0;

    const float chunk_scale = std::clamp(static_cast<float>(chunk_tokens) / 256.0f, 0.25f, 1.0f);
    const int scaled_cap = std::max(1, static_cast<int>(std::floor(static_cast<float>(hard_cap) * chunk_scale)));

    const int base = std::max(0, base_stage_slots);
    const int deficit = std::max(0, n_miss - base);
    int borrow = std::min(deficit, scaled_cap);
    if (cfg.zero_copy_promote && n_promotable > 0) {
        borrow = std::max(borrow, std::min(n_promotable, hard_cap));
    }
    return std::min(borrow, hard_cap);
}

// Plan a dynamic prefill staging ring for one GPU-served layer visit.
// - Never borrows any slot holding an expert in `hit_exps`.
// - Borrows up to `compute_served_prefill_borrow(...)` coldest non-hit hot slots from `pool`.
// - Places top hysteresis-qualified misses on the final wave of borrowed slots so they promote
//   via zero-copy pointer/ownership swap (`apply_served_prefill_staging`) with zero D2D/H2D re-copy.
// - Marks any overwritten non-promoted borrowed slot with `need_restore = true` so its original
//   resident weights are restored cleanly after the chunk.
template <class Score>
inline ServedPrefillRingPlan plan_served_prefill_staging(
    const ServedHotPool& pool, const Score* scores,
    const std::vector<int>& hit_exps, const std::vector<int>& miss_exps,
    int base_stage_slots, int stage_ring, int chunk_tokens, bool allow_promote,
    const DynamicPrefillStageConfig& cfg = {}) {
    ServedPrefillRingPlan plan;
    plan.ring_depth = std::max(1, stage_ring);
    const int n_miss = int(miss_exps.size());
    const int base = std::max(0, base_stage_slots);
    if (n_miss <= 0 || base <= 0) {
        plan.batch_size = std::max(1, base / plan.ring_depth);
        return plan;
    }

    const int E = int(pool.slot_of.size());
    std::vector<uint8_t> is_hit(std::size_t(std::max(0, E)), 0);
    for (int e : hit_exps) {
        if (e >= 0 && e < E) is_hit[std::size_t(e)] = 1;
    }

    // Collect non-hit active hot slots sorted coldest-first (empty slots first).
    std::vector<int> cold_slots;
    cold_slots.reserve(std::size_t(std::max(0, pool.active)));
    for (int s = 0; s < pool.active; ++s) {
        const int oe = pool.owner[std::size_t(s)];
        if (oe >= 0 && oe < E && is_hit[std::size_t(oe)]) continue;
        cold_slots.push_back(s);
    }
    auto beats = [&](int cand_e, int vic_e) -> bool {
        if (vic_e < 0) return true;
        if (!scores) return false;
        const float cs = static_cast<float>(scores[cand_e]);
        const float vs = static_cast<float>(scores[vic_e]);
        if (cfg.promote_margin > 0.0f) return cs >= vs + cfg.promote_margin;
        return (cs > vs) || (cs == vs && cand_e < vic_e);
    };
    std::sort(cold_slots.begin(), cold_slots.end(), [&](int a, int b) {
        const int ea = pool.owner[std::size_t(a)];
        const int eb = pool.owner[std::size_t(b)];
        if ((ea < 0) != (eb < 0)) return ea < 0;
        if (ea < 0) return a < b;
        if (scores) {
            const float sa = static_cast<float>(scores[ea]);
            const float sb = static_cast<float>(scores[eb]);
            if (sa != sb) return sa < sb;
        }
        return ea > eb;
    });

    // Rank misses descending by score (tie-break by smaller expert id).
    std::vector<int> ranked_miss = miss_exps;
    std::sort(ranked_miss.begin(), ranked_miss.end(), [&](int a, int b) {
        if (scores && scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });

    int n_promotable = 0;
    if (allow_promote && scores) {
        const int lim = std::min(int(ranked_miss.size()), int(cold_slots.size()));
        for (int i = 0; i < lim; ++i) {
            const int ce = ranked_miss[std::size_t(i)];
            const int ve = pool.owner[std::size_t(cold_slots[std::size_t(i)])];
            if (beats(ce, ve)) ++n_promotable;
            else break;
        }
    }

    const int want_borrow = compute_served_prefill_borrow(
        base, pool.active, int(cold_slots.size()), chunk_tokens, n_miss,
        allow_promote ? n_promotable : 0, cfg);

    // Every ring entry has identical batch_size so plan_prefill_moe batches align cleanly.
    const int capped_want = std::min(want_borrow, n_miss);
    int total_avail = base + capped_want;
    plan.batch_size = std::max(1, total_avail / plan.ring_depth);
    int ring_cap = plan.ring_depth * plan.batch_size;

    // If n_miss < ring_cap, cap batch_size so unused tail slots never exceed base_stage_slots.
    int visited_count = std::min(n_miss, ring_cap);
    int actual_borrow = std::min(capped_want, visited_count);
    while (ring_cap - actual_borrow > base && plan.batch_size > 1) {
        --plan.batch_size;
        ring_cap = plan.ring_depth * plan.batch_size;
        visited_count = std::min(n_miss, ring_cap);
        actual_borrow = std::min(capped_want, visited_count);
    }
    if (ring_cap - actual_borrow > base) {
        // Degenerate tiny base (< stage_ring): shrink ring_depth to fit available physical slots.
        plan.ring_depth = std::max(1, std::min(plan.ring_depth, base + actual_borrow));
        plan.batch_size = 1;
        ring_cap = plan.ring_depth;
        visited_count = std::min(n_miss, ring_cap);
        actual_borrow = std::min(capped_want, visited_count);
    }

    // Determine which ring slot indices are visited at least once by misses 0..n_miss-1
    // and track the last miss position `last_m[rs]` that uses each ring slot.
    std::vector<int> last_m(std::size_t(ring_cap), -1);
    for (int m = 0; m < n_miss; ++m) {
        const int r = (m / plan.batch_size) % plan.ring_depth;
        const int c = m % plan.batch_size;
        last_m[std::size_t(r * plan.batch_size + c)] = m;
    }

    // Order visited ring slots round-robin across ring entries so borrowed slots spread evenly
    // across waves while never allocating a borrowed slot that goes unused.
    std::vector<int> visited_slots;
    visited_slots.reserve(std::size_t(visited_count));
    for (int c = 0; c < plan.batch_size; ++c) {
        for (int r = 0; r < plan.ring_depth; ++r) {
            const int rs = r * plan.batch_size + c;
            if (last_m[std::size_t(rs)] >= 0) visited_slots.push_back(rs);
        }
    }

    actual_borrow = std::min(actual_borrow, int(visited_slots.size()));
    plan.ring_slots.resize(std::size_t(ring_cap));
    std::vector<uint8_t> is_borrowed_rs(std::size_t(ring_cap), 0);
    std::vector<int> borrowed_rs_list;
    borrowed_rs_list.reserve(std::size_t(actual_borrow));
    for (int i = 0; i < actual_borrow; ++i) {
        const int rs = visited_slots[std::size_t(i)];
        const int pslot = cold_slots[std::size_t(i)];
        auto& slot = plan.ring_slots[std::size_t(rs)];
        slot.from_pool = true;
        slot.index = pslot;
        slot.orig_expert = pool.owner[std::size_t(pslot)];
        is_borrowed_rs[std::size_t(rs)] = 1;
        borrowed_rs_list.push_back(rs);
    }
    int base_idx = 0;
    for (int rs = 0; rs < ring_cap; ++rs) {
        if (is_borrowed_rs[std::size_t(rs)]) continue;
        auto& slot = plan.ring_slots[std::size_t(rs)];
        slot.from_pool = false;
        slot.index = base_idx++;
    }
    plan.base_stage_used = base_idx;
    plan.borrowed_slots = actual_borrow;

    // Place top zero-copy-promotable misses onto the final wave position `last_m[rs]` of the
    // coldest borrowed slots so they survive intact in sl.cache with zero D2D/H2D re-copy.
    plan.miss_order.assign(std::size_t(n_miss), -1);
    std::vector<uint8_t> miss_placed(std::size_t(n_miss), 0);
    if (allow_promote && cfg.zero_copy_promote && scores && actual_borrow > 0) {
        const int zc_lim = std::min(n_promotable, actual_borrow);
        for (int i = 0; i < zc_lim; ++i) {
            const int rs = borrowed_rs_list[std::size_t(i)];
            const int cand_e = ranked_miss[std::size_t(i)];
            auto& slot = plan.ring_slots[std::size_t(rs)];
            if (!beats(cand_e, slot.orig_expert)) break;
            const int pos = last_m[std::size_t(rs)];
            if (pos < 0 || plan.miss_order[std::size_t(pos)] >= 0) continue;
            plan.miss_order[std::size_t(pos)] = cand_e;
            miss_placed[std::size_t(i)] = 1;
            slot.final_expert = cand_e;
            slot.promote = true;
            slot.need_restore = false;
            ++plan.zero_copy_promos;
        }
    }

    // Fill all remaining positions in `miss_order` with the remaining misses.
    int fill_pos = 0;
    for (int i = 0; i < n_miss; ++i) {
        if (miss_placed[std::size_t(i)]) continue;
        while (fill_pos < n_miss && plan.miss_order[std::size_t(fill_pos)] >= 0) ++fill_pos;
        if (fill_pos < n_miss) {
            plan.miss_order[std::size_t(fill_pos++)] = ranked_miss[std::size_t(i)];
        }
    }

    // Populate `miss_ring_slot` and finalize `final_expert` / `need_restore` for every ring slot.
    plan.miss_ring_slot.resize(std::size_t(n_miss));
    for (int m = 0; m < n_miss; ++m) {
        const int r = (m / plan.batch_size) % plan.ring_depth;
        const int c = m % plan.batch_size;
        const int rs = r * plan.batch_size + c;
        plan.miss_ring_slot[std::size_t(m)] = rs;
        plan.ring_slots[std::size_t(rs)].final_expert = plan.miss_order[std::size_t(m)];
    }
    for (int rs : borrowed_rs_list) {
        auto& slot = plan.ring_slots[std::size_t(rs)];
        if (!slot.promote && slot.final_expert >= 0 && slot.orig_expert >= 0) {
            slot.need_restore = true;
            ++plan.restore_count;
        }
    }

    // Any extra promotable misses beyond `zero_copy_promos` can promote via D2D (zero PCIe copy)
    // strictly into disjoint unborrowed cold slots `cold_slots[actual_borrow ..)` so D2D copies
    // never race with active borrowed staging slots or hit slots.
    if (allow_promote && scores) {
        int dst_ci = actual_borrow;
        for (int i = 0; i < n_miss && dst_ci < int(cold_slots.size()); ++i) {
            if (miss_placed[std::size_t(i)]) continue;
            const int cand_e = ranked_miss[std::size_t(i)];
            const int dst_slot = cold_slots[std::size_t(dst_ci)];
            const int ve = pool.owner[std::size_t(dst_slot)];
            if (!beats(cand_e, ve)) break;
            plan.d2d_promotions.push_back({cand_e, dst_slot, ve});
            ++dst_ci;
        }
    }
    return plan;
}

// Commit zero-copy pointer-swap promotions (and any disjoint D2D promotions) from a completed
// `ServedPrefillRingPlan` into `pool`.
// Borrowed slots marked `promote` swap ownership to `final_expert` with zero weight copies;
// non-promoted borrowed slots keep their original `owner` mapping (and caller restores weights
// for any slot with `need_restore == true`).
inline int apply_served_prefill_staging(ServedHotPool& pool, const ServedPrefillRingPlan& plan,
                                        bool apply_d2d = true) {
    int swapped = 0;
    for (const auto& slot : plan.ring_slots) {
        if (!slot.from_pool || !slot.promote || slot.final_expert < 0) continue;
        if (pool.apply_direct_admission(slot.final_expert, slot.index)) {
            ++swapped;
        }
    }
    if (apply_d2d) {
        for (const auto& dp : plan.d2d_promotions) {
            pool.apply_direct_admission(dp.expert, dp.dst_slot);
        }
    }
    return swapped;
}
}
