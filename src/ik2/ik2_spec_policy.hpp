#pragma once

#include "../spec_pace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ik2::engine {

constexpr int kBlockMax = 16;

// Fast O(1) trigram + 8-gram rolling suffix index (adapted from Basalt's SuffixDrafter,
// https://github.com/jesdga95/basalt, MIT License) for simultaneous context-copy drafting
// alongside DFlash2. Allocates lazily so unused instances hold zero heap memory.
struct SuffixIndex {
    static constexpr int kMinMatch = 3;
    static constexpr int kLongOrder = 8;
    static constexpr int kMaxMatch = 64;
    static constexpr int kWays = 4;
    static constexpr size_t kFirstCap = 4096;
    static constexpr size_t kMaxCap = 1u << 20;   // 1M slots (~512k tokens at <= 0.5 load)
    static constexpr uint32_t kLongBit = 0x80000000u;

    struct Slot {
        uint64_t key = 0;
        uint32_t pos[kWays] = {};
        uint8_t n = 0;
    };

    std::vector<int> hist_;
    std::vector<Slot> table_, long_;
    std::vector<uint32_t> dirty_;
    size_t mask_ = 0;
    size_t used_[2] = {0, 0};

    static uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    void ensure_init() {
        if (!table_.empty()) return;
        table_.assign(kFirstCap, Slot{});
        long_.assign(kFirstCap, Slot{});
        mask_ = kFirstCap - 1;
        used_[0] = used_[1] = 0;
    }

    void reset() {
        hist_.clear();
        for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};
        dirty_.clear();
        used_[0] = used_[1] = 0;
    }

    Slot* find_slot(std::vector<Slot>& tab, uint64_t key, bool insert) {
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            Slot& s = tab[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                if (!insert) return nullptr;
                s.key = key;
                dirty_.push_back((uint32_t) i | (&tab == &long_ ? kLongBit : 0u));
                ++used_[&tab == &long_ ? 1 : 0];
                return &s;
            }
        }
        return nullptr;
    }

    const Slot* find_slot_ro(const std::vector<Slot>& tab, uint64_t key) const {
        if (tab.empty()) return nullptr;
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            const Slot& s = tab[i];
            if (s.key == key) return &s;
            if (s.key == 0) return nullptr;
        }
        return nullptr;
    }

    void grow() {
        const size_t cap = std::min(kMaxCap, (mask_ + 1) * 2);
        if (cap == mask_ + 1) return;
        std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
        table_.assign(cap, Slot{});
        long_.assign(cap, Slot{});
        mask_ = cap - 1;
        std::vector<uint32_t> was = std::move(dirty_);
        dirty_.clear();
        used_[0] = used_[1] = 0;
        for (const uint32_t d : was) {
            const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
            *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
        }
    }

    static void push_pos(Slot* s, size_t end) {
        if (!s) return;
        for (int w = kWays - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < kWays) ++s->n;
    }

    uint64_t tri_key(int a, int b, int c) const {
        return mix64((uint64_t) (uint32_t) a * 0x9E3779B97F4A7C15ull ^ mix64((uint64_t) (uint32_t) b + 0x632BE59BD9B4E019ull) ^
                     ((uint64_t) (uint32_t) c << 1)) | 1ull;
    }

    void append(const int* tokens, size_t n) {
        ensure_init();
        hist_.reserve(hist_.size() + n);
        for (size_t i = 0; i < n; ++i) {
            hist_.push_back(tokens[i]);
            const size_t end = hist_.size() - 1;
            if (end < 2) continue;
            if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();
            push_pos(find_slot(table_, tri_key(hist_[end - 2], hist_[end - 1], hist_[end]), true), end);
            if (end >= (size_t) kLongOrder - 1) {
                uint64_t h = 0x9E3779B97F4A7C15ull;
                for (int j = 0; j < kLongOrder; ++j) h = mix64(h ^ (uint32_t) hist_[end - (size_t) j]) + (uint64_t) j;
                push_pos(find_slot(long_, h | 1ull, true), end);
            }
        }
    }

    void sync(const int* tokens, size_t n, bool verify_prefix = false) {
        const size_t h = hist_.size();
        bool same_prefix = (h <= n);
        if (same_prefix && h > 0) {
            if (verify_prefix || hist_[0] != tokens[0] || hist_[h - 1] != tokens[h - 1])
                same_prefix = (std::memcmp(hist_.data(), tokens, h * sizeof(int)) == 0);
        }
        if (same_prefix) {
            if (n > h) append(tokens + h, n - h);
            return;
        }
        reset();
        if (n > 0) append(tokens, n);
    }

    int propose_after(int anchor, int max_k, int* out, int& match_out) const {
        match_out = 0;
        const size_t base_n = hist_.size(), tot = base_n + 1;
        if (tot < 4 || max_k <= 0 || table_.empty()) return 0;
        const size_t cur = base_n;
        auto at = [&](size_t idx) -> int { return idx < base_n ? hist_[idx] : anchor; };
        const uint64_t tkey = tri_key(at(cur - 2), at(cur - 1), at(cur));
        uint64_t lkey = 0;
        if (tot >= (size_t) kLongOrder) {
            uint64_t h = 0x9E3779B97F4A7C15ull;
            for (int j = 0; j < kLongOrder; ++j) h = mix64(h ^ (uint32_t) at(cur - (size_t) j)) + (uint64_t) j;
            lkey = h | 1ull;
        }
        const Slot* slots[2] = {tot >= (size_t) kLongOrder ? find_slot_ro(long_, lkey) : nullptr,
                                find_slot_ro(table_, tkey)};
        size_t best_end = 0;
        int best_len = 0;
        for (const Slot* s : slots) {
            if (!s) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= cur) continue;
                int len = 0;
                while (len < kMaxMatch && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
                if (len > best_len) { best_len = len; best_end = p; }
            }
        }
        if (best_len < kMinMatch) return 0;
        match_out = best_len;
        int k = 0;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
        return k;
    }
};

// Speculative decoding policy:
//   * Legacy acceptance-rate mode (DSpark / batch serve): expected tokens (1 - a^B)/(1 - a) over measured window time.
//   * Calibrated confidence-guided DraftPolicy (DFlash2, adapted from Basalt's DraftPolicy,
//     https://github.com/jesdga95/basalt, MIT License): per-draft calibrated confidence bins choose the optimal verify
//     width B in [2..wmax] per step, with depth-tracking cost scale (scale_ * base_[t]) and simultaneous O(1) context
//     suffix lookup (fast-skipping DFlash2 on strong >=6-token matches).
struct SpecCtl {
    static constexpr int kChanceBins = 9;
    static constexpr int kBuckets = 4;
    static constexpr double kScaleAlpha = 0.2;
    static constexpr double kCostAlpha = 0.1;
    static constexpr double kBasePrior = 3.0;
    static constexpr long kStale = 64;
    static constexpr int kProbes = 3;
    static constexpr double kChanceDecay = 0.98;
    static constexpr double kChancePriorN = 10.0;
    static constexpr double kProbeChance = 0.85;
    static constexpr double kLookupDecay = 0.97;
    static constexpr double kLookupPriorN = 4.0;
    static constexpr double kMargin = 0.05;

#ifdef STRATA_USE_HIP
    int wmax = 8;
#else
    int wmax = 5;
#endif
    bool adapt = true;
    // Keep the backend cost priors. Only request-local acceptance and confidence
    // may influence adaptation, never elapsed time or graph capture history.
    bool deterministic = getenv("IK2_DRAFT_DETERMINISTIC") && atoi(getenv("IK2_DRAFT_DETERMINISTIC"));
    bool suffix_on = !getenv("IK2_SPEC_SUFFIX") || atoi(getenv("IK2_SPEC_SUFFIX"));
    bool last_stochastic = false;
    double c_plain = 7.8e-3, c[kBlockMax + 1] = {};
    double draft_s = 4.6e-3;
    double S = 4.0, F = 1.0;   // (optimistic DFlash2 prior a=0.75 so requests start speculating on token 0)
    int plain_run = 0;
    int probe = getenv("IK2_DRAFT_PROBE") ? atoi(getenv("IK2_DRAFT_PROBE")) : 8;   // plain tokens before a look
    int probe_w = 4;
    double decay = getenv("IK2_DRAFT_DECAY") ? atof(getenv("IK2_DRAFT_DECAY")) : 0.85;
    uint64_t steps = 0, plain = 0, drafted = 0, accepted = 0;
    uint64_t suf_steps = 0, suf_skip = 0, suf_drafted = 0, suf_accepted = 0;
    uint64_t hist[kBlockMax] = {};

    // Calibrated DraftPolicy state
    double scale_ = 0.0;
    double base_[kBlockMax + 1] = {};
    double base_n_[kBlockMax + 1] = {};
    long seen_[kBlockMax + 1] = {};
    long round_ = 0;
    double c_ok_[kChanceBins] = {}, c_n_[kChanceBins] = {};
    double lk_ok_[kBuckets] = {}, lk_bad_[kBuckets] = {};
    SuffixIndex suffix;
    tintero::SuffixDraft edit_suffix;
    tintero::SpecPace pace{tintero::SpecPaceConfig::from_env()};

    static constexpr double shape_prior(int t) {
#ifdef STRATA_USE_HIP
        constexpr double s[kBlockMax + 1] = {
            0.0, 1.0, 1.84, 2.10, 2.39, 2.78, 2.92, 3.05, 3.17,
            3.29, 3.41, 3.52, 3.63, 3.74, 3.84, 3.94, 4.04};
#else
        constexpr double s[kBlockMax + 1] = {
            0.0, 1.0, 1.70, 1.94, 2.14, 2.33, 2.54, 2.73, 2.92,
            3.10, 3.28, 3.45, 3.62, 3.78, 3.94, 4.09, 4.24};
#endif
        return (t >= 1 && t <= kBlockMax) ? s[t] : 1.0;
    }

    static constexpr double init_scale() {
#ifdef STRATA_USE_HIP
        return 8.8e-3;
#else
        return 7.8e-3;
#endif
    }

    SpecCtl() {
        c_plain = init_scale();
        for (int b = 0; b <= kBlockMax; ++b) {
            base_[b] = shape_prior(b);
            c[b] = init_scale() * shape_prior(b);
        }
        pace.config().timing_enabled = !deterministic;
    }

    void reset_request(bool stochastic = false) {
        S = 4.0;
        F = 1.0;
        plain_run = 0;
        steps = plain = drafted = accepted = 0;
        suf_steps = suf_skip = suf_drafted = suf_accepted = 0;
        std::fill_n(hist, kBlockMax, 0);
        edit_suffix.reset();
        const bool clear_cal = deterministic || stochastic != last_stochastic;
        pace.config().timing_enabled = !deterministic;
        pace.reset_request(clear_cal, /*keep_timing=*/!deterministic);
        if (clear_cal) {
            std::fill_n(c_ok_, kChanceBins, 0.0);
            std::fill_n(c_n_, kChanceBins, 0.0);
            std::fill_n(lk_ok_, kBuckets, 0.0);
            std::fill_n(lk_bad_, kBuckets, 0.0);
            last_stochastic = stochastic;
        }
    }

    void sync_suffix(const int* tokens, size_t n, bool verify_prefix = false, bool is_prompt = false) {
        suffix.sync(tokens, n, verify_prefix);
        if (is_prompt) {
            edit_suffix.reset();
            edit_suffix.append(tokens, n);
            edit_suffix.enable_edit_tracking();
        } else {
            const size_t prompt_len = edit_suffix.empty() ? n : 0;
            edit_suffix.sync(tokens, n, verify_prefix, prompt_len);
        }
    }

    int propose_suffix(int anchor, int max_k, int* out, int& match_out) const {
        match_out = 0;
        if (max_k <= 0) return 0;
        int edit_out[kBlockMax] = {};
        int edit_match = 0;
        const int edit_k = edit_suffix.propose_after(anchor, edit_out, std::min(max_k, kBlockMax), 6, &edit_match);
        if (edit_k > 0 && edit_suffix.has_active_edit()) {
            std::copy_n(edit_out, edit_k, out);
            match_out = edit_match;
            return edit_k;
        }
        int exact_match = 0;
        const int exact_k = suffix.propose_after(anchor, max_k, out, exact_match);
        if (edit_k > 0 && (exact_k == 0 || (edit_suffix.edit_count() > 0 && edit_match >= exact_match))) {
            std::copy_n(edit_out, edit_k, out);
            match_out = edit_match;
            return edit_k;
        }
        match_out = exact_match;
        return exact_k;
    }

    static int bucket(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }

    static int chance_bin(float chance) {
        static constexpr float kEdge[kChanceBins - 1] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
        int b = 0;
        while (b < kChanceBins - 1 && chance >= kEdge[b]) ++b;
        return b;
    }

    double chance_rate(float chance) const {
        const int b = chance_bin(chance);
        const double ch = std::clamp((double) chance, 0.0, 1.0);
        return (c_ok_[b] + kChancePriorN * ch) / (c_n_[b] + kChancePriorN);
    }

    double pos_chance_rate(int pos, float chance) const {
        return pace.trust(pos, chance);
    }

    double lookup_rate(int match) const {
        static constexpr double kPriorQ[kBuckets] = {0.75, 0.88, 0.93, 0.96};
        const int b = bucket(match);
        return (lk_ok_[b] + kLookupPriorN * kPriorQ[b]) / (lk_ok_[b] + lk_bad_[b] + kLookupPriorN);
    }

    bool recent(int t) const { return base_n_[t] > 0.0 && round_ - seen_[t] <= kStale; }
    bool unmeasured(int t) const {
        return !deterministic && (base_n_[t] < kBasePrior + kProbes || !recent(t));
    }

    double base_from(int t, bool lately) const {
        int lo = 0, hi = 0, below = 0;
        for (int u = 1; u <= kBlockMax; ++u) {
            if (u == t || base_n_[u] <= 0.0 || (lately && !recent(u))) continue;
            if (u < t) { below = lo; lo = u; }
            else if (hi == 0) hi = u;
        }
        if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * (double) (t - lo) / (double) (hi - lo);
        if (lo > 0 && below > 0)
            return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double) (lo - below)) * (double) (t - lo);
        if (lo > 0) return base_[lo] * shape_prior(t) / shape_prior(lo);
        if (hi > 0) return base_[hi] * shape_prior(t) / shape_prior(hi);
        return -1.0;
    }

    double base_val(int t) const {
        if (recent(t)) return base_[t];
        for (const bool lately : {true, false}) {
            const double b = base_from(t, lately);
            if (b > 0.0) return b;
        }
        return shape_prior(t);
    }

    double cost(int t) const {
        t = std::clamp(t, 1, kBlockMax);
        const double sc = scale_ > 0.0 ? scale_ : init_scale();
        return sc * base_val(t);
    }

    double verify_cost(int t) const {
        const double full = cost(t);
        return std::max(0.45 * full, full - draft_s);
    }

    double drafter_tokens(const float* conf, int t) const {
        return pace.expected_tokens(conf, t);
    }

    int choose(int room) {   // room: the widest a step may be (1: plain)
        const int bmax = std::min(wmax, room);
        if (bmax < 2) return 1;
        if (!adapt) return bmax;
        pace.config().timing_enabled = !deterministic;
        if (!deterministic && !pace.should_speculate()) return 1;
        const double a = std::min(0.98, (S + 0.5) / (S + F + 1.0));
        int best = 1;
        double vb = 1.0 / c_plain;
        for (int b = 2; b <= bmax; ++b) {
            const double e = (1.0 - std::pow(a, b)) / (1.0 - a), v = e / cost(b);
            if (v > vb) vb = v, best = b;
        }
        if (best == 1 && (plain_run >= probe || (!deterministic && pace.is_probing())))
            best = std::min(probe_w, bmax);   // (a look at the acceptance again)
        return best;
    }

    int choose_window(const float* conf, int n_drafts, int room, bool prefix_stop = false) const {
        const int avail_drafts = std::min({n_drafts, wmax - 1, room - 1});
        if (avail_drafts < 1) return 1;
        if (!adapt) return avail_drafts + 1;
        const int trimmed = pace.trim_depth(conf, avail_drafts);
        const int most = std::max(2, trimmed + 1);
        double e = 1.0 + pos_chance_rate(0, conf[0]), all = pos_chance_rate(0, conf[0]);
        double best = e / cost(2);
        int best_t = 2;
        for (int t = 3; t <= most; ++t) {
            all *= pos_chance_rate(t - 2, conf[t - 2]);
            e += all;
            const double r = e / cost(t);
            if (r > best) {
                best = r;
                best_t = t;
            } else if (prefix_stop) {
                // Stopping at the first decline keeps {B >= t} strictly a function of conf[0..t-2]
                // (hence tokens[0..t-2]), guaranteeing zero bias in stochastic verification.
                break;
            }
        }
        if (best_t < most && unmeasured(best_t + 1)) {
            double joint = 1.0;
            for (int i = 0; i < best_t; ++i) joint *= pos_chance_rate(i, conf[i]);
            if (joint >= kProbeChance) ++best_t;
        }
        return best_t;
    }

    int choose_lookup_width(int lookup_k, int match, int room, bool skip_draft, double& out_rate) const {
        const int kmax = std::min({lookup_k, wmax - 1, room - 1});
        if (kmax < 1) { out_rate = 0.0; return 0; }
        const double q = lookup_rate(match);
        double e = 1.0, qi = 1.0, best = 0.0;
        int best_t = 2;
        for (int k = 1; k <= kmax; ++k) {
            qi *= q;
            e += qi;
            const double denom = skip_draft ? verify_cost(k + 1) : cost(k + 1);
            const double r = e / denom;
            if (r > best) { best = r; best_t = k + 1; }
        }
        out_rate = best;
        return best_t;
    }

    void observe_cost(int t, double dt) {
        if (deterministic) return;
        t = std::clamp(t, 1, kBlockMax);
        ++round_;
        if (dt <= 0.0) return;
        // Guard against one-time HIP/CUDA graph capture spikes while allowing genuine long-context latencies.
        const double cur = cost(t);
        if (scale_ <= 0.0) {
            if (dt > 0.14) return;
            scale_ = dt / shape_prior(t);
        } else if (dt > 2.5 * cur && dt > 0.08) {
            return;
        }
        if (!recent(t)) {
            base_[t] = base_val(t);
            base_n_[t] = kBasePrior;
        }
        scale_ += kScaleAlpha * (dt / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t] = (1.0 - w) * base_[t] + w * (dt / scale_);
        base_n_[t] += 1.0;
        seen_[t] = round_;
        for (int b = 1; b <= kBlockMax; ++b) c[b] = cost(b);
    }

    void observe_draft_time(double dt) {
        if (deterministic) return;
        if (dt > 0.0 && (dt < 0.03 || dt < 2.5 * draft_s))
            draft_s = 0.85 * draft_s + 0.15 * dt;
    }

    void observe_chances(const float* conf, int B, int acc) {
        if (!conf) return;
        const int tested = std::min(B - 1, acc + 1);
        for (int i = 0; i < tested; ++i) {
            const int b = chance_bin(conf[i]);
            c_ok_[b] = kChanceDecay * c_ok_[b] + (i < acc ? 1.0 : 0.0);
            c_n_[b] = kChanceDecay * c_n_[b] + 1.0;
        }
    }

    void took_plain(double t) {
        pace.config().timing_enabled = !deterministic;
        if (!deterministic) update_plain_cost(t);
        pace.observe_serial(t * 1e3);
        ++plain, ++plain_run;
    }

    void update_plain_cost(double t) {
#ifdef STRATA_USE_HIP
        if (t < 0.04 || t < 2.5 * c_plain) c_plain = 0.9 * c_plain + 0.1 * t;
#else
        // Bound capture outliers while still learning costs above the initial GPU prior.
        c_plain = 0.9 * c_plain + 0.1 * std::min(t, std::max(0.04, 2.5 * c_plain));
#endif
    }

    // A shared launch gives one cost sample, but each request tests its own
    // prefix. A stop on a matching draft contributes no rejection.
    void took_batch(int width, int matches, int misses, double elapsed, bool captured) {
        if (width == 1) {
            if (!captured && !deterministic) update_plain_cost(elapsed);
            ++plain;
            ++plain_run;
            return;
        }
        if (!captured) observe_cost(width, elapsed);
        S = decay * S + matches;
        F = decay * F + misses;
        plain_run = 0;
    }

    void took_spec(int B, int acc, double t, const float* conf = nullptr, bool from_lookup = false, int match = 0,
                   bool skipped_draft = false, bool captured = false) {
        pace.config().timing_enabled = !deterministic;
        if (!captured) observe_cost(B, skipped_draft ? (t + draft_s) : t);
        if (from_lookup) {
            const int b = bucket(match);
            lk_ok_[b] = kLookupDecay * lk_ok_[b] + acc;
            lk_bad_[b] = kLookupDecay * lk_bad_[b] + (acc < B - 1 ? 1.0 : 0.0);
            ++suf_steps;
            if (skipped_draft) ++suf_skip;
            suf_drafted += (uint64_t) (B - 1);
            suf_accepted += (uint64_t) acc;
        } else {
            observe_chances(conf, B, acc);
        }
        pace.observe_spec(B - 1, acc, t * 1e3, from_lookup ? nullptr : conf, from_lookup, captured);
        S = decay * S + acc, F = decay * F + (acc < B - 1 ? 1 : 0);
        ++steps, drafted += B - 1, accepted += acc, ++hist[acc];
        plain_run = 0;
    }
};

}  // namespace ik2::engine
