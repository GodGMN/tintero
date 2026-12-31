#pragma once

#include "../spec_pace.hpp"
#ifdef STRATA_USE_HIP
#include "engine.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace nemo {

using SuffixDraft = tintero::SuffixDraft;

#ifdef STRATA_USE_HIP
constexpr int kVerifyMaxTokens = hip_verify_rows;
#else
constexpr int kVerifyMaxTokens = 8;
#endif
constexpr int kMaxSuffixDraft = kVerifyMaxTokens - 1;

struct SpecConfig {
    // Opt-in: a verify window computes some experts on other hardware than a serial step, which can change tokens.
    bool enabled = false;
    int min_match = 6;
#ifdef STRATA_USE_HIP
    int max_draft = 3;
#else
    int max_draft = kMaxSuffixDraft;
#endif
    bool edit_tracking = true;
    tintero::SpecPaceConfig pace{};

    static SpecConfig from_env() {
        SpecConfig cfg;
        cfg.pace = tintero::SpecPaceConfig::from_env();
        if (const char* v = std::getenv("TINTERO_NEMOCHONK_SPEC"); v && *v)
            cfg.enabled = std::atoi(v) != 0;
        if (const char* v = std::getenv("TINTERO_NEMOCHONK_SUFFIX_MIN_MATCH"); v && *v)
            cfg.min_match = std::max(4, std::atoi(v));
        if (const char* v = std::getenv("TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT"); v && *v)
            cfg.max_draft = std::clamp(std::atoi(v), 1, kMaxSuffixDraft);
        if (const char* v = std::getenv("TINTERO_NEMOCHONK_SUFFIX_EDIT"); v && *v)
            cfg.edit_tracking = std::atoi(v) != 0;
        return cfg;
    }
};

struct VerifyStepResult {
    int proposed = 0;
    int accepted = 0;
    int keep = 0;
    int match_len = 0;
    bool rejected = false;
    bool stopped = false;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

// Context-suffix drafter + EWMA real-cost auto-pause controller for NemoChonk.
// Pure host C++20 so the decode/rollback state machine is directly unit-testable
// without requiring a GPU.
class SpecController {
  public:
    explicit SpecController(SpecConfig cfg = SpecConfig::from_env())
        : cfg_(cfg), pace_(cfg.pace) {}

    SpecConfig& config() { return cfg_; }
    const SpecConfig& config() const { return cfg_; }
    tintero::SpecPace& pace() { return pace_; }
    const tintero::SpecPace& pace() const { return pace_; }
    SuffixDraft& suffix() { return suffix_; }
    const SuffixDraft& suffix() const { return suffix_; }
    const tintero::SpecPaceStats& stats() const { return pace_.stats(); }

    void start_request(std::span<const int> prompt, bool keep_timing = true) {
        suffix_.reset();
        suffix_.reserve(prompt.size() + 256);
        suffix_.append(prompt.data(), prompt.size());
        if (cfg_.edit_tracking) suffix_.enable_edit_tracking();
        pace_.reset_request(/*clear_trust_table=*/false, keep_timing);
    }

    void commit_token(int token) {
        suffix_.append(token);
    }

    // A weak match should not pay for a full wide verification. Prefer
    // windows with specialized kernels, including the anchor in each width.
    int hybrid_copy(std::span<int> dest, int predicted = 0) const {
        const int room = std::min(int(dest.size()), cfg_.max_draft - predicted);
        if (!cfg_.enabled || room <= 0) return 0;
        int match = 0;
        const int copied = suffix_.propose_direct(dest.data(), room, cfg_.min_match, &match);
        if (cfg_.max_draft <= 3) return copied;
        // A learned replacement has already matched its right context.
        // Only committed anchors may use the widest copy window.
        const bool wide = !predicted && (match >= 12 || suffix_.has_active_edit());
        const int cap = match < 6 || (predicted && predicted < 3) ? 3 :
                        wide ? 15 : 7;
        return std::min(copied, std::max(0, cap-predicted));
    }

    // Search as if the neural draft had already been accepted. Roll back
    // both the token index and edit tracking before the target verifies it.
    int extend_mtp(std::span<const int> predicted, std::span<int> tail) {
        if (!cfg_.enabled || predicted.empty() || tail.empty() || cfg_.max_draft <= 3) return 0;
        const auto saved = suffix_.checkpoint();
        suffix_.append(predicted.data(), predicted.size());
        const int copied = hybrid_copy(tail, int(predicted.size()));
        suffix_.restore(saved);
        return copied;
    }

    int propose_next(int max_draft_room, int* out_drafts, int* match_len = nullptr) const {
        if (match_len) *match_len = 0;
        if (!cfg_.enabled || max_draft_room <= 0 || !pace_.should_speculate()) return 0;
        const int room = std::min(max_draft_room, std::clamp(cfg_.max_draft, 1, kMaxSuffixDraft));
        return suffix_.propose_direct(out_drafts, room, cfg_.min_match, match_len);
    }

    void record_serial(double ms) {
        pace_.observe_serial(ms);
    }

    void record_verify(int drafted, int accepted, double ms) {
        pace_.observe_spec(drafted, accepted, ms, nullptr, /*from_suffix=*/true);
    }

    // Run one speculative verify step starting from the committed `anchor` (not yet fed into the target).
    // Preserves exact bit-for-bit serial token parity (including stochastic RNG draw count, penalties,
    // think-budget, and stop handling) by rolling back the target to the exact accepted prefix `keep`.
    template <class VerifyFn, class RollbackFn, class PickFn, class EmitFn>
    VerifyStepResult run_verify_step(int anchor, int max_draft_room, int vocab_size,
                                     VerifyFn&& verify_fn, RollbackFn&& rollback_fn,
                                     PickFn&& pick_fn, EmitFn&& emit_fn,
                                     double measured_verify_ms = -1.0) {
        using Clock = std::chrono::steady_clock;
        VerifyStepResult res{};
        int drafts[kMaxSuffixDraft]{};
        const auto td0 = Clock::now();
        const int k = propose_next(max_draft_room, drafts, &res.match_len);
        const auto td1 = Clock::now();
        if (k <= 0) return res;
        res.draft_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.proposed = k;

        int window[kVerifyMaxTokens]{};
        window[0] = anchor;
        for (int i = 0; i < k; ++i) window[i + 1] = drafts[i];
        const int n = k + 1;

        const auto tv0 = Clock::now();
        auto logits = verify_fn(std::span<const int>(window, static_cast<size_t>(n)));
        const auto tv1 = Clock::now();
        res.verify_ms = measured_verify_ms >= 0.0
            ? measured_verify_ms
            : std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        for (int j = 0; j < n; ++j) {
            const int picked = pick_fn(j, logits.data() + static_cast<size_t>(j) * static_cast<size_t>(vocab_size));
            const bool keep_going = emit_fn(picked);
            res.keep = j + 1;
            if (j < k && picked == drafts[j]) {
                ++res.accepted;
                if (!keep_going) {
                    res.stopped = true;
                    break;
                }
            } else {
                if (j < k) res.rejected = true;
                if (!keep_going) res.stopped = true;
                break;
            }
        }

        rollback_fn(res.keep);
        record_verify(res.proposed, res.accepted, res.draft_ms + res.verify_ms);
        return res;
    }

  private:
    SpecConfig cfg_;
    SuffixDraft suffix_;
    tintero::SpecPace pace_;
};

}  // namespace nemo
