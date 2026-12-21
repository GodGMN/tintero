#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace qwen4 {

// Keep the legacy switch as the fallback for absent or invalid overrides.
constexpr int cache_decay_interval(const char* value, bool fast) {
    const int fallback = fast ? 8 : 64;
    if (!value) return fallback;
    int interval = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') return fallback;
        interval = interval * 10 + (*value - '0');
        if (interval > 256) return fallback;
    }
    return interval > 0 ? interval : fallback;
}

// Smooth EMA usage decay + selective PCIe admission policy for offloaded expert caches.
struct SelectiveAdmitParams {
    float decay = 0.96f;        // multiplicative usage decay applied every `decay_every` decode rounds
    int decay_every = 2;        // decode rounds between EMA decay passes
    float fetch_min = 0.5f;     // minimum decayed usage required to admit a PCIe miss into VRAM
    float fetch_margin = 0.25f; // minimum usage advantage over the coldest resident victim to evict
    float seed_lo = 0.5f;       // initial usage assigned to the coldest profile-seeded resident
    float seed_hi = 1.5f;       // initial usage assigned to the hottest profile-seeded resident
};

constexpr SelectiveAdmitParams default_selective_admit(double coverage_frac) {
    SelectiveAdmitParams p{};
    // Under mid/low VRAM coverage (<= 65%, e.g. 12 GB cards), keep a longer EMA tail (0.96)
    // so hot domain experts survive bursty speculative rounds; above 65%, adapt slightly faster.
    p.decay = (coverage_frac > 0.65) ? 0.90f : 0.96f;
    return p;
}

constexpr float seeded_resident_usage(std::size_t rank, std::size_t total_seeded,
                                      float seed_lo = 0.5f, float seed_hi = 1.5f) {
    if (total_seeded <= 1) return seed_hi;
    const float frac = static_cast<float>(rank) / static_cast<float>(total_seeded - 1);
    const float clamped = frac < 0.0f ? 0.0f : (frac > 1.0f ? 1.0f : frac);
    return seed_hi - (seed_hi - seed_lo) * clamped;
}

constexpr bool should_admit_vram(float cand_usage, float victim_usage,
                                 float fetch_min, float fetch_margin) {
    return cand_usage >= fetch_min && cand_usage >= victim_usage + fetch_margin;
}

// Configuration for dynamic prefill staging ring borrowing and zero-copy promotion.
struct PrefillStageConfig {
    bool dynamic_ring = true;       // temporarily borrow coldest resident rows to widen prefill staging
    bool zero_copy_promote = true;  // swap slot ownership in-place when a staged expert beats a cold resident
    float max_borrow_frac = 0.25f;  // safe upper bound on fraction of resident rows borrowed per chunk
    int min_resident_keep = 8;      // minimum resident rows kept untouched during prefill
    float promote_min = 0.50f;      // minimum heat/usage required to promote a staged expert
    float promote_margin = 0.25f;   // hysteresis margin over the coldest resident victim
};

// Configuration for end-of-prompt exponential recency weighting.
// Choosing lambda = (1 - tail_heat_share)^(1 / window_tokens) ensures that for a long prompt,
// the final `window_tokens` (~2,000) tokens receive `tail_heat_share` (~50%) of the total heat.
struct PrefillRecencyConfig {
    bool enabled = true;
    int window_tokens = 2000;
    float tail_heat_share = 0.50f;
};

// Per-token exponential decay rate lambda in (0, 1) such that the last `window_tokens` tokens
// carry `tail_heat_share` of the infinite geometric series mass: 1 - lambda^W = share.
inline double recency_decay_rate(int window_tokens, float tail_heat_share = 0.50f) {
    const int win = std::max(1, window_tokens);
    const double share = std::clamp(static_cast<double>(tail_heat_share), 0.05, 0.95);
    return std::exp(std::log(1.0 - share) / static_cast<double>(win));
}

// Exact exponential recency weight for token `token_idx` in [0, chunk_tokens), where the final
// token (`chunk_tokens - 1`) has weight 1.0 and earlier tokens decay by `lambda^distance`.
inline float recency_token_weight(int token_idx, int chunk_tokens,
                                  int window_tokens = 2000, float tail_heat_share = 0.50f) {
    if (chunk_tokens <= 0) return 0.0f;
    const int dist = std::max(0, (chunk_tokens - 1) - token_idx);
    const double lambda = recency_decay_rate(window_tokens, tail_heat_share);
    return static_cast<float>(std::pow(lambda, static_cast<double>(dist)));
}

// Mean exponential weight of a token uniformly distributed across a chunk of `chunk_tokens` tokens,
// used to accumulate non-final chunk counts consistently with per-token exponential decay.
inline float recency_chunk_mean_weight(int chunk_tokens,
                                       int window_tokens = 2000, float tail_heat_share = 0.50f) {
    if (chunk_tokens <= 0) return 0.0f;
    if (chunk_tokens == 1) return 1.0f;
    const double lambda = recency_decay_rate(window_tokens, tail_heat_share);
    const double denom = static_cast<double>(chunk_tokens) * (1.0 - lambda);
    if (denom <= 1e-12) return 1.0f;
    return static_cast<float>((1.0 - std::pow(lambda, static_cast<double>(chunk_tokens))) / denom);
}

// Update a layer's prompt recency heat from a non-final prefill chunk's per-expert routing counts.
inline void apply_chunk_recency_counts(float* heat, int n_experts, const uint32_t* chunk_counts,
                                       int chunk_tokens, const PrefillRecencyConfig& cfg = {}) {
    if (!heat || !chunk_counts || n_experts <= 0 || chunk_tokens <= 0) return;
    if (!cfg.enabled) {
        for (int e = 0; e < n_experts; ++e) heat[e] += static_cast<float>(chunk_counts[e]);
        return;
    }
    const double lambda = recency_decay_rate(cfg.window_tokens, cfg.tail_heat_share);
    const float decay = static_cast<float>(std::pow(lambda, static_cast<double>(chunk_tokens)));
    const float mean_w = recency_chunk_mean_weight(chunk_tokens, cfg.window_tokens, cfg.tail_heat_share);
    for (int e = 0; e < n_experts; ++e) {
        heat[e] = heat[e] * decay + static_cast<float>(chunk_counts[e]) * mean_w;
    }
}

// Update a layer's prompt recency heat from per-token routing IDs (`route_ids[chunk_tokens * top_k]`).
// On non-final chunks, decays prior heat by lambda^chunk_tokens and adds chunk-mean weighted counts.
// On the final chunk (`is_final_chunk == true`), applies exact per-token exponential recency weighting
// over the prompt tail so the last `cfg.window_tokens` (~2,000) tokens receive ~`cfg.tail_heat_share` (~50%)
// of the combined prompt heat.
inline void apply_prefill_recency_routes(float* heat, int n_experts, const int* route_ids,
                                         int chunk_tokens, int top_k, bool is_final_chunk,
                                         const PrefillRecencyConfig& cfg = {}) {
    if (!heat || !route_ids || n_experts <= 0 || chunk_tokens <= 0 || top_k <= 0) return;
    if (!cfg.enabled) {
        const std::size_t total = static_cast<std::size_t>(chunk_tokens) * static_cast<std::size_t>(top_k);
        for (std::size_t i = 0; i < total; ++i) {
            const int e = route_ids[i];
            if (e >= 0 && e < n_experts) heat[e] += 1.0f;
        }
        return;
    }
    const double lambda = recency_decay_rate(cfg.window_tokens, cfg.tail_heat_share);
    const float decay = static_cast<float>(std::pow(lambda, static_cast<double>(chunk_tokens)));
    for (int e = 0; e < n_experts; ++e) heat[e] *= decay;

    if (!is_final_chunk) {
        const float mean_w = recency_chunk_mean_weight(chunk_tokens, cfg.window_tokens, cfg.tail_heat_share);
        const std::size_t total = static_cast<std::size_t>(chunk_tokens) * static_cast<std::size_t>(top_k);
        for (std::size_t i = 0; i < total; ++i) {
            const int e = route_ids[i];
            if (e >= 0 && e < n_experts) heat[e] += mean_w;
        }
        return;
    }

    // Exact per-token exponential weighting from the end of the final chunk backwards.
    // Because prior chunks also decayed by lambda^(tokens), the last `window_tokens` naturally
    // carry `tail_heat_share` of the total prompt heat regardless of chunk size.
    double w = 1.0;
    for (int t = chunk_tokens - 1; t >= 0; --t) {
        const float wf = static_cast<float>(w);
        const std::size_t base = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
        for (int k = 0; k < top_k; ++k) {
            const int e = route_ids[base + static_cast<std::size_t>(k)];
            if (e >= 0 && e < n_experts) heat[e] += wf;
        }
        w *= lambda;
    }
}

// Compute how many coldest resident rows to temporarily borrow as additional prefill staging slots.
// Bounded to a safe fraction of `resident_slots`, preserving `min_resident_keep`, never exceeding
// `available_borrowable`, and scaled monotonically with `chunk_tokens` and `expected_misses`.
inline int compute_dynamic_prefill_borrow(int base_staging_slots, int resident_slots,
                                          int available_borrowable, int chunk_tokens,
                                          int expected_misses, const PrefillStageConfig& cfg = {}) {
    if (!cfg.dynamic_ring || resident_slots <= 0 || available_borrowable <= 0 ||
        chunk_tokens <= 1 || expected_misses <= 0) {
        return 0;
    }
    const float clamped_frac = std::clamp(cfg.max_borrow_frac, 0.0f, 0.50f);
    const int frac_cap = static_cast<int>(std::floor(static_cast<float>(resident_slots) * clamped_frac));
    const int keep_cap = std::max(0, resident_slots - std::max(0, cfg.min_resident_keep));
    const int hard_cap = std::min({frac_cap, keep_cap, available_borrowable});
    if (hard_cap <= 0) return 0;

    // Scale borrowing with chunk size: ramp smoothly from 0.25x on tiny chunks up to 1.0x at >= 256 tokens.
    const float chunk_scale = std::clamp(static_cast<float>(chunk_tokens) / 256.0f, 0.25f, 1.0f);
    const int scaled_cap = std::max(1, static_cast<int>(std::floor(static_cast<float>(hard_cap) * chunk_scale)));

    const int base = std::max(0, base_staging_slots);
    const int deficit = std::max(0, expected_misses - base);
    if (deficit <= 0) return 0;
    return std::min(deficit, scaled_cap);
}

// Modular host-side controller for Qwen4's dynamic prefill staging ring and zero-copy promotion.
// Tracks borrowed resident rows per chunk so every row is either zero-copy promoted (ownership
// swapped without re-copying weights) or cleanly returned/restored at chunk end with zero leaks.
struct PrefillStagingRing {
    struct BorrowedSlot {
        int row = -1;
        int orig_key = -1;
        uint16_t orig_score = 0;
        uint32_t orig_stamp = 0;
        float orig_usage = -1.0f;
        int staged_key = -1;
        int staged_expert = -1;
        float staged_heat = 0.0f;
        bool promoted = false;
    };

    struct BypassSlot {
        int row = -1;
        int staged_key = -1;
        int staged_expert = -1;
    };

    struct Assignment {
        int expert = -1;
        int key = -1;
        int row = -1;
        bool is_bypass = false;
        bool is_borrowed = false;
        int borrow_idx = -1;
    };

    struct Promotion {
        int row = -1;
        int new_key = -1;
        int evicted_key = -1;
        float new_usage = 0.0f;
        uint16_t new_score = 0;
    };

    struct Restore {
        int row = -1;
        int staged_key = -1;
        int orig_key = -1;
        uint16_t orig_score = 0;
        uint32_t orig_stamp = 0;
        float orig_usage = -1.0f;
        bool restore_weights = false; // true when orig_key >= 0 && orig_score > 0 (hot resident)
        bool keep_staged = false;     // true when orig was free/cold: keep newly staged expert at score=0
    };

    struct MissInput {
        int expert = -1;
        int key = -1;
        float heat = 0.0f; // EMA-comparable heat/usage score of this miss
    };

    struct PoolSnapshot {
        int bypass_rows = 0;
        int rows = 0;
        const int* owner = nullptr;        // [rows]
        const uint16_t* score = nullptr;   // [rows]
        const uint32_t* stamp = nullptr;   // [rows]
        const float* row_usage = nullptr;  // [rows]
        uint32_t current_call = 0;
        std::function<bool(int key)> can_borrow_key; // optional filter (e.g. RAM-backed check)
        int cur_layer = -1;  // optional layer id for cyclic Belady farthest-layer ordering on score==0 rows
        int n_layers = 0;
        int n_experts = 0;
    };

    int pool_idx = -1;
    std::vector<BorrowedSlot> borrowed;
    std::vector<BypassSlot> bypass_used;
    std::vector<Assignment> assignments;
    std::vector<MissInput> overflow;

    bool active() const { return pool_idx >= 0 || !borrowed.empty() || !bypass_used.empty(); }

    void reset() {
        pool_idx = -1;
        borrowed.clear();
        bypass_used.clear();
        assignments.clear();
        overflow.clear();
    }

    // Plan staging assignments for one prefill layer call:
    // - Borrows up to `compute_dynamic_prefill_borrow(...)` coldest un-stamped resident rows in
    //   `[bypass_rows .. rows)` (empty rows first, then score==0, then lowest usage/oldest stamp).
    // - Places the hottest misses into borrowed resident rows (enabling 0-copy promotion swaps).
    // - Places the coldest misses into base `[0 .. bypass_rows)` transient slots (0 resident evictions).
    // - Returns any remaining misses in `overflow` for standard pool eviction.
    void begin_chunk(int pool_id, const PoolSnapshot& snap, int chunk_tokens,
                     std::vector<MissInput> misses, const PrefillStageConfig& cfg = {},
                     bool is_final_chunk = true) {
        reset();
        if (misses.empty() || snap.rows <= snap.bypass_rows || !snap.owner || !snap.score || !snap.stamp) {
            overflow = std::move(misses);
            return;
        }
        pool_idx = pool_id;

        // Sort misses descending by heat (tie-break by smaller expert id) so hottest candidates
        // claim borrowed resident rows for zero-copy promotion, while coldest 1-shot misses use
        // transient bypass rows.
        std::sort(misses.begin(), misses.end(), [](const MissInput& a, const MissInput& b) {
            if (a.heat != b.heat) return a.heat > b.heat;
            return a.expert < b.expert;
        });

        const int resident_slots = snap.rows - snap.bypass_rows;
        std::vector<int> borrow_cands;
        borrow_cands.reserve(static_cast<std::size_t>(resident_slots));
        for (int r = snap.bypass_rows; r < snap.rows; ++r) {
            if (snap.stamp[r] == snap.current_call) continue; // pinned hit in this call
            const int ok = snap.owner[r];
            if (ok >= 0 && snap.can_borrow_key && !snap.can_borrow_key(ok)) continue;
            borrow_cands.push_back(r);
        }

        // Order borrow candidates coldest-first: empty -> score==0 (Belady farthest-layer first
        // when multi-layer pool metadata is provided, avoiding cyclic LRU thrashing of L+1)
        // -> lowest usage -> lowest score -> oldest stamp.
        const bool use_cyclic_belady = (snap.cur_layer >= 0 && snap.n_layers > 1 && snap.n_experts > 0);
        auto cyclic_back_dist = [&](int r) -> int {
            const int layer = snap.owner[r] / snap.n_experts;
            return ((snap.cur_layer - 1 - layer) % snap.n_layers + snap.n_layers) % snap.n_layers;
        };
        auto row_eff_usage = [&](int r) -> float {
            if (snap.owner[r] < 0) return -1.0f;
            if (snap.score[r] == 0) return 0.0f;
            if (snap.row_usage && snap.row_usage[r] >= 0.0f) return snap.row_usage[r];
            return static_cast<float>(snap.score[r]) / 64.0f;
        };
        std::sort(borrow_cands.begin(), borrow_cands.end(), [&](int a, int b) {
            const bool ea = (snap.owner[a] < 0), eb = (snap.owner[b] < 0);
            if (ea != eb) return ea;
            const bool ca = (snap.score[a] == 0), cb = (snap.score[b] == 0);
            if (ca != cb) return ca;
            if (ca && !ea && use_cyclic_belady) {
                const int da = cyclic_back_dist(a), db = cyclic_back_dist(b);
                if (da != db) return da < db;
                return a < b;
            }
            const float ua = row_eff_usage(a), ub = row_eff_usage(b);
            if (ua != ub) return ua < ub;
            if (snap.score[a] != snap.score[b]) return snap.score[a] < snap.score[b];
            if (snap.stamp[a] != snap.stamp[b]) return snap.stamp[a] < snap.stamp[b];
            return a < b;
        });

        int borrow_n = compute_dynamic_prefill_borrow(
            snap.bypass_rows, resident_slots, static_cast<int>(borrow_cands.size()),
            chunk_tokens, static_cast<int>(misses.size()), cfg);

        // Even when base bypass slots could fit all misses, allow borrowing up to promotable
        // candidates on the final chunk (still strictly within the safe fraction & keep floor)
        // when both dynamic_ring and zero_copy_promote are enabled so hot tail misses land
        // directly in resident rows without a second copy.
        if (is_final_chunk && cfg.dynamic_ring && cfg.zero_copy_promote &&
            borrow_n < static_cast<int>(borrow_cands.size())) {
            const float clamped_frac = std::clamp(cfg.max_borrow_frac, 0.0f, 0.50f);
            const int frac_cap = static_cast<int>(std::floor(static_cast<float>(resident_slots) * clamped_frac));
            const int keep_cap = std::max(0, resident_slots - std::max(0, cfg.min_resident_keep));
            const int hard_cap = std::min({frac_cap, keep_cap, static_cast<int>(borrow_cands.size())});
            int promotable = 0;
            const int limit = std::min(hard_cap, static_cast<int>(misses.size()));
            for (int i = 0; i < limit; ++i) {
                const int r = borrow_cands[static_cast<std::size_t>(i)];
                const float vic_u = std::max(0.0f, row_eff_usage(r));
                const bool empty = (snap.owner[r] < 0);
                if ((empty && misses[static_cast<std::size_t>(i)].heat >= cfg.promote_min) ||
                    should_admit_vram(misses[static_cast<std::size_t>(i)].heat, vic_u,
                                      cfg.promote_min, cfg.promote_margin)) {
                    ++promotable;
                } else {
                    break;
                }
            }
            borrow_n = std::max(borrow_n, promotable);
        }

        borrowed.reserve(static_cast<std::size_t>(borrow_n));
        for (int i = 0; i < borrow_n; ++i) {
            const int r = borrow_cands[static_cast<std::size_t>(i)];
            BorrowedSlot bs{};
            bs.row = r;
            bs.orig_key = snap.owner[r];
            bs.orig_score = snap.score[r];
            bs.orig_stamp = snap.stamp[r];
            bs.orig_usage = snap.row_usage ? snap.row_usage[r] : -1.0f;
            borrowed.push_back(bs);
        }

        // Assign hottest `n_to_borrowed` misses to borrowed resident rows.
        const int n_total = static_cast<int>(misses.size());
        const int n_to_borrowed = std::min(borrow_n, n_total);
        assignments.reserve(static_cast<std::size_t>(std::min(n_total, borrow_n + snap.bypass_rows)));
        for (int i = 0; i < n_to_borrowed; ++i) {
            auto& bs = borrowed[static_cast<std::size_t>(i)];
            bs.staged_key = misses[static_cast<std::size_t>(i)].key;
            bs.staged_expert = misses[static_cast<std::size_t>(i)].expert;
            bs.staged_heat = misses[static_cast<std::size_t>(i)].heat;
            assignments.push_back({bs.staged_expert, bs.staged_key, bs.row, false, true, i});
        }

        // Assign coldest remaining misses (from the tail of sorted `misses`) to transient bypass rows
        // `[0 .. bypass_rows)` so 1-shot cold misses never evict resident rows.
        const int remaining = n_total - n_to_borrowed;
        const int n_to_bypass = std::min(std::max(0, snap.bypass_rows), remaining);
        bypass_used.reserve(static_cast<std::size_t>(n_to_bypass));
        const int bypass_start = n_total - n_to_bypass;
        for (int i = 0; i < n_to_bypass; ++i) {
            const auto& m = misses[static_cast<std::size_t>(bypass_start + i)];
            bypass_used.push_back({i, m.key, m.expert});
            assignments.push_back({m.expert, m.key, i, true, false, -1});
        }

        // Any middle misses beyond borrowed + bypass go to `overflow`.
        if (bypass_start > n_to_borrowed) {
            overflow.assign(misses.begin() + n_to_borrowed, misses.begin() + bypass_start);
        }
    }

    // Complete the chunk: decide zero-copy promotions (ownership swap) vs clean returns/restores
    // for every borrowed slot, and clear all transient ring state so zero slots leak.
    void finish_chunk(const PrefillStageConfig& cfg,
                      std::vector<Promotion>& promotions_out,
                      std::vector<Restore>& restores_out,
                      std::vector<BypassSlot>& bypass_clears_out,
                      bool is_final_chunk = true) {
        promotions_out.clear();
        restores_out.clear();
        bypass_clears_out = bypass_used;

        for (auto& bs : borrowed) {
            if (bs.staged_key < 0) continue; // borrowed but unused: original resident untouched
            const bool orig_hot = (bs.orig_key >= 0 && bs.orig_score > 0);
            const float vic_u = !orig_hot
                ? 0.0f
                : (bs.orig_usage >= 0.0f ? bs.orig_usage : static_cast<float>(bs.orig_score) / 64.0f);
            const bool can_promote = cfg.zero_copy_promote && is_final_chunk && (
                (bs.orig_key < 0 && bs.staged_heat >= cfg.promote_min) ||
                should_admit_vram(bs.staged_heat, vic_u, cfg.promote_min, cfg.promote_margin));
            if (can_promote) {
                bs.promoted = true;
                const uint16_t new_sc = static_cast<uint16_t>(
                    std::clamp<int>(static_cast<int>(bs.staged_heat * 64.0f), 64, 512));
                promotions_out.push_back({bs.row, bs.staged_key, bs.orig_key, bs.staged_heat, new_sc});
            } else {
                const bool need_restore = orig_hot;
                const bool keep_staged = !orig_hot;
                restores_out.push_back({
                    bs.row, bs.staged_key, bs.orig_key, bs.orig_score, bs.orig_stamp, bs.orig_usage,
                    need_restore, keep_staged
                });
            }
        }
        reset();
    }
};

} // namespace qwen4
