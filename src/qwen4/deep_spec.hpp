// Renewal-reward adaptive speculative verify-width controller for DFlash2 + SuffixDraft (LOOK).
//
// Selects optimal verify count (up to kMaxT - 1 drafts) by maximizing expected committed tokens
// per millisecond: E[accepted(k)] / (verify_ms(k + 1) + draft_ms), calibrated online from live
// measured verify latencies and realized acceptance rates.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace qwen4 {

struct DeepSpec {
    static constexpr int kMaxT = 16;
    static constexpr int kMaxK = kMaxT - 1;

    double cw[kMaxT + 1] = {};
    bool seen[kMaxT + 1] = {};
    double draft_ms = 0.45;
    double cal_df2 = 1.0;
    double cal_look = 0.92;
    double acc_ema = 0.60;
    int64_t rounds = 0;

    DeepSpec() { reset_costs(4.0); }

    void reset_costs(double t1_ms) {
        for (int t = 1; t <= kMaxT; ++t) {
            cw[t] = t1_ms * (1.0 + 0.055 * static_cast<double>(t - 1));
            seen[t] = false;
        }
        cw[1] = t1_ms;
    }

    double cost_of(int t) const {
        t = std::clamp(t, 1, kMaxT);
        if (seen[t]) return cw[t];
        int lo = t - 1, hi = t + 1;
        while (lo >= 1 && !seen[lo]) --lo;
        while (hi <= kMaxT && !seen[hi]) ++hi;
        if (lo >= 1 && hi <= kMaxT) {
            const double f = static_cast<double>(t - lo) / static_cast<double>(hi - lo);
            return cw[lo] + f * (cw[hi] - cw[lo]);
        }
        if (lo >= 1) return cw[lo] + (cw[1] * 0.055) * static_cast<double>(t - lo);
        if (hi <= kMaxT) return std::max(0.5, cw[hi] - (cw[1] * 0.055) * static_cast<double>(hi - t));
        return cw[t];
    }

    void observe_verify(int t, double ms) {
        if (t < 1 || t > kMaxT || ms <= 0.05 || ms > 500.0) return;
        if (!seen[t]) {
            cw[t] = ms;
            seen[t] = true;
            if (t == 1) {
                for (int i = 2; i <= kMaxT; ++i) {
                    if (!seen[i]) cw[i] = ms * (1.0 + 0.055 * static_cast<double>(i - 1));
                }
            }
        } else {
            cw[t] = 0.85 * cw[t] + 0.15 * ms;
        }
    }

    void observe_draft(double ms) {
        if (ms > 0.01 && ms < 50.0) draft_ms = 0.85 * draft_ms + 0.15 * ms;
    }

    void observe_outcome(int drafted, int accepted, bool from_look, double pred_sum_df2, int df2_n) {
        ++rounds;
        if (drafted <= 0) return;
        const double rate = static_cast<double>(accepted) / static_cast<double>(drafted);
        acc_ema = 0.88 * acc_ema + 0.12 * rate;
        if (from_look) {
            cal_look = std::clamp(0.85 * cal_look + 0.15 * rate, 0.35, 0.99);
            return;
        }
        if (df2_n > 0 && pred_sum_df2 > 0.25) {
            const int acc1 = std::min(accepted, df2_n);
            const double r1 = std::clamp(static_cast<double>(acc1) / pred_sum_df2, 0.50, 1.30);
            cal_df2 = 0.90 * cal_df2 + 0.10 * r1;
        }
    }

    // Choose optimal draft count k in [1..avail_k] (total verify width T = k + 1 <= max_t).
    // `step_probs[0..avail_k-1]` holds per-step survival probability estimates; `df2_n` are from
    // DFlash2 and any trailing `avail_k - df2_n` are from SuffixDraft (LOOK).
    int choose_k(const double* step_probs, int avail_k, int df2_n, int max_t, double round_draft_ms) const {
        const int cap_k = std::min(avail_k, std::min(max_t, kMaxT) - 1);
        if (cap_k <= 1) return std::max(0, cap_k);
        double best_rate = 1.0 / std::max(0.25, cost_of(1) + round_draft_ms * 0.25);
        int best_k = 1;
        double surv = 1.0;
        double exp_tok = 1.0;
        for (int k = 1; k <= cap_k; ++k) {
            const double cal = (k <= df2_n) ? cal_df2 : cal_look;
            const double pk = std::clamp(step_probs[k - 1] * cal, 0.0, 0.995);
            surv *= pk;
            exp_tok += surv;
            const double rate = exp_tok / std::max(0.25, cost_of(k + 1) + round_draft_ms);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        // Snap wide draft counts >= 9 to odd buckets {9, 11, 13, 15} to avoid CUDA graph capture thrash.
        if (best_k >= 9 && (best_k % 2 == 0)) {
            best_k = std::min(cap_k, best_k + 1);
        }
        return best_k;
    }
};

} // namespace qwen4
