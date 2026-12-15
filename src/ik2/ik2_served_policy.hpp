#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

namespace ik2 {

// Sentinel in GPU-served pick records meaning a cold miss was skipped by opt-in cold-expert pruning.
inline constexpr int kServedPruned = (-2147483647 - 1);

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

// Decayed LFU scores for the GPU-served hot sets: each pick adds 1 (capped), every token multiplies by `decay`.
// The saved profile seeds the scores, so a fresh session starts from the usual experts and then follows the
// conversation.
struct ServedScores {
    std::vector<float> score;
    int experts = 0;
    float decay = 0.96f, cap = 4.0f;

    void init(int layers, int n_experts, const uint64_t* counts) {
        experts = n_experts;
        score.assign(std::size_t(layers) * n_experts, 0.0f);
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

    // Given this token's (expert, arena_slot) misses for this layer, plan promotions into `0..active-1`.
    // Deduplicates repeated misses (preferring a valid arena_slot >= 0 for fast D2D promotion).
    template <class Score>
    std::vector<Promotion> plan_promotions(const std::vector<std::pair<int, int>>& misses, const Score* scores) {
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
            const bool better = (scores[e] > scores[old_e]) || (scores[e] == scores[old_e] && e < old_e);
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
}
