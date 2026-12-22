#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <locale>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace tintero {

struct SpecPaceConfig {
    double ewma_alpha = 0.20;
    double pause_margin = 1.05;
    int pause_tokens = 60;
    int probe_passes = 2;
    int min_spec_obs = 4;
    double serial_ms_prior = 0.0;
    double outlier_ratio = 3.0;
    double outlier_floor_ms = 50.0;
    double trust_decay = 0.98;
    double trust_prior_n = 6.0;
    double min_cum_prob = 0.25;
    bool timing_enabled = true;

    static SpecPaceConfig from_env() {
        SpecPaceConfig cfg;
        if (const char* v = std::getenv("TINTERO_SPEC_PAUSE_TOKENS"); v && *v)
            cfg.pause_tokens = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("TINTERO_SPEC_PAUSE_MARGIN"); v && *v) {
            const double m = std::atof(v);
            if (std::isfinite(m) && m >= 0.5) cfg.pause_margin = m;
        }
        if (const char* v = std::getenv("TINTERO_SPEC_EWMA_ALPHA"); v && *v) {
            const double a = std::atof(v);
            if (std::isfinite(a) && a > 0.0 && a <= 1.0) cfg.ewma_alpha = a;
        }
        if (const char* v = std::getenv("TINTERO_SPEC_PROBE_PASSES"); v && *v)
            cfg.probe_passes = std::max(1, std::atoi(v));
        if (const char* v = std::getenv("TINTERO_SPEC_TRUST_MIN_PROB"); v && *v) {
            const double p = std::atof(v);
            if (std::isfinite(p) && p >= 0.0 && p <= 1.0) cfg.min_cum_prob = p;
        }
        return cfg;
    }
};

struct SpecPaceStats {
    uint64_t spec_passes = 0;
    uint64_t serial_passes = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;
    uint64_t pauses_triggered = 0;
    uint64_t paused_tokens = 0;
    uint64_t probes_started = 0;
    uint64_t probes_succeeded = 0;
    uint64_t probes_failed = 0;
    uint64_t suffix_hits = 0;
    uint64_t suffix_drafted = 0;
    uint64_t suffix_accepted = 0;
    uint64_t depth_trims = 0;
};

// Adaptive speculation controller:
//  - Tracks EWMA of accepted tokens and ms/pass with vs without speculation.
//  - Automatically pauses speculation for `pause_tokens` serial tokens whenever
//    ms_per_tok(spec) > ms_per_tok(serial) * pause_margin, then probes periodically
//    to recover when acceptance improves.
//  - Maintains an online calibrated per-position confidence table trust[pos][bin]
//    to trim low-probability draft tails before verification.
class SpecPace {
  public:
    static constexpr int kMaxPos = 16;
    static constexpr int kTrustBins = 8;
    static constexpr int kSpikeWindow = 8;      // a second outlier this soon is a trend, not a spike
    static constexpr int kMinSerialObs = 2;     // the first serial step can include warm-up work
    static constexpr int kSerialRefresh = 64;   // speculative passes before the serial cost is measured again

    explicit SpecPace(SpecPaceConfig cfg = {}) : cfg_(cfg) {
        reset_all();
    }

    SpecPaceConfig& config() { return cfg_; }
    const SpecPaceConfig& config() const { return cfg_; }
    const SpecPaceStats& stats() const { return stats_; }

    void reset_all() {
        stats_ = {};
        spec_ms_ = 0.0;
        spec_toks_ = 0.0;
        accepted_ewma_ = 0.0;
        serial_ms_ = 0.0;
        spec_obs_ = 0;
        serial_obs_ = 0;
        spec_since_serial_ = 0;
        serial_since_spike_ = spec_since_spike_ = kSpikeWindow;
        pause_remaining_ = 0;
        probe_left_ = 0;
        probe_ms_ = 0.0;
        probe_toks_ = 0.0;
        clear_trust();
    }

    void reset_request(bool clear_trust_table = false, bool keep_timing = true) {
        stats_ = {};
        pause_remaining_ = 0;
        probe_left_ = 0;
        probe_ms_ = 0.0;
        probe_toks_ = 0.0;
        if (!keep_timing) {
            spec_ms_ = 0.0;
            spec_toks_ = 0.0;
            accepted_ewma_ = 0.0;
            serial_ms_ = 0.0;
            spec_obs_ = 0;
            serial_obs_ = 0;
            spec_since_serial_ = 0;
            serial_since_spike_ = spec_since_spike_ = kSpikeWindow;
        }
        if (clear_trust_table) clear_trust();
    }

    void clear_trust() {
        for (int p = 0; p < kMaxPos; ++p) {
            trust_ok_[p].fill(0.0);
            trust_n_[p].fill(0.0);
        }
    }

    static int trust_bin(float conf) {
        static constexpr float kEdges[kTrustBins - 1] = {0.20f, 0.40f, 0.55f, 0.70f, 0.80f, 0.90f, 0.96f};
        int b = 0;
        while (b < kTrustBins - 1 && conf >= kEdges[b]) ++b;
        return b;
    }

    static double bin_midpoint(int bin) {
        static constexpr double kMid[kTrustBins] = {0.10, 0.30, 0.475, 0.625, 0.75, 0.85, 0.93, 0.98};
        return kMid[std::clamp(bin, 0, kTrustBins - 1)];
    }

    // Calibrated acceptance probability for draft position `pos` given raw confidence `conf`.
    double trust(int pos, float conf) const {
        const int p = std::clamp(pos, 0, kMaxPos - 1);
        const int b = trust_bin(conf);
        const double prior = std::clamp(static_cast<double>(conf), 0.0, 1.0);
        const double pn = std::max(0.0, cfg_.trust_prior_n);
        const double denom = trust_n_[p][b] + pn;
        return denom > 0.0 ? std::clamp((trust_ok_[p][b] + pn * prior) / denom, 0.0, 1.0) : prior;
    }

    // Direct lookup of cell trust[pos][bin] using the bin midpoint as prior.
    double trust_cell(int pos, int bin) const {
        const int p = std::clamp(pos, 0, kMaxPos - 1);
        const int b = std::clamp(bin, 0, kTrustBins - 1);
        const double prior = bin_midpoint(b);
        const double pn = std::max(0.0, cfg_.trust_prior_n);
        const double denom = trust_n_[p][b] + pn;
        return denom > 0.0 ? std::clamp((trust_ok_[p][b] + pn * prior) / denom, 0.0, 1.0) : prior;
    }

    // Update trust[pos][bin] from verified draft prefix. Positions beyond the first
    // rejection are censored and intentionally skipped to avoid selection bias.
    void observe_trust(const float* conf, int proposed, int accepted) {
        if (!conf || proposed <= 0) return;
        const int tested = std::min({proposed, std::max(0, accepted) + 1, kMaxPos});
        const double d = std::clamp(cfg_.trust_decay, 0.0, 1.0);
        for (int i = 0; i < tested; ++i) {
            const int b = trust_bin(conf[i]);
            trust_ok_[i][b] = d * trust_ok_[i][b] + (i < accepted ? 1.0 : 0.0);
            trust_n_[i][b] = d * trust_n_[i][b] + 1.0;
        }
    }

    // Prefix-monotone depth trimming: keeps the longest prefix [0..k) whose cumulative
    // calibrated acceptance probability stays >= threshold.
    int trim_depth(const float* conf, int proposed, double min_cum_prob = -1.0) const {
        if (!conf || proposed <= 0) return 0;
        const int limit = std::min(proposed, kMaxPos);
        const double thresh = min_cum_prob >= 0.0 ? min_cum_prob : cfg_.min_cum_prob;
        if (thresh <= 0.0) return limit;
        double cum = 1.0;
        int kept = 0;
        for (int i = 0; i < limit; ++i) {
            cum *= trust(i, conf[i]);
            if (cum < thresh) break;
            ++kept;
        }
        return kept;
    }

    int trim_depth_tracked(const float* conf, int proposed, double min_cum_prob = -1.0) {
        const int kept = trim_depth(conf, proposed, min_cum_prob);
        if (kept < std::min(proposed, kMaxPos)) ++stats_.depth_trims;
        return kept;
    }

    // Expected emitted tokens (1 anchor + calibrated accepted drafts) for window size B.
    double expected_tokens(const float* conf, int window_B) const {
        if (window_B <= 1 || !conf) return 1.0;
        double e = 1.0;
        double cum = 1.0;
        const int drafts = std::min(window_B - 1, kMaxPos);
        for (int i = 0; i < drafts; ++i) {
            cum *= trust(i, conf[i]);
            e += cum;
        }
        return e;
    }

    bool has_serial_ref() const {
        return serial_obs_ >= kMinSerialObs || cfg_.serial_ms_prior > 0.0;
    }

    // Request a serial token when speculation has run for min_spec_obs passes without enough serial
    // samples (and no prior was supplied), or when the last serial sample is kSerialRefresh passes old.
    bool needs_serial_baseline() const {
        return cfg_.timing_enabled && cfg_.pause_tokens > 0 && pause_remaining_ == 0 && probe_left_ == 0 &&
               ((!has_serial_ref() && spec_obs_ >= cfg_.min_spec_obs) || spec_since_serial_ >= kSerialRefresh);
    }

    bool is_paused() const {
        return cfg_.timing_enabled && pause_remaining_ > 0;
    }

    bool is_probing() const {
        return cfg_.timing_enabled && probe_left_ > 0;
    }

    int pause_remaining() const { return pause_remaining_; }
    int spec_observations() const { return spec_obs_; }
    int serial_observations() const { return serial_obs_; }

    bool should_speculate() const {
        if (!cfg_.timing_enabled || cfg_.pause_tokens <= 0) return true;
        if (pause_remaining_ > 0) return false;
        if (needs_serial_baseline()) return false;
        return true;
    }

    double spec_ms_ewma() const { return spec_ms_; }
    double spec_toks_ewma() const { return spec_toks_; }
    double accepted_ewma() const { return accepted_ewma_; }
    double serial_ms_ewma() const { return serial_obs_ > 0 ? serial_ms_ : cfg_.serial_ms_prior; }

    double spec_ms_per_tok() const {
        return (spec_obs_ > 0 && spec_toks_ > 0.0) ? (spec_ms_ / spec_toks_) : 0.0;
    }

    double serial_ms_per_tok() const {
        return serial_ms_ewma();
    }

    void observe_serial(double ms, bool captured = false) {
        ++stats_.serial_passes;
        if (cfg_.timing_enabled && !captured && ms > 0.0 && std::isfinite(ms)) {
            const bool replace = serial_obs_ < kMinSerialObs || spec_since_serial_ >= kSerialRefresh;
            spec_since_serial_ = 0;
            if (serial_obs_ == 0 || admit(ms, serial_ms_, serial_since_spike_)) {
                // A much faster sample shows that a lone first sample or an old average was not representative.
                if (serial_obs_ == 0 || (replace && ms * cfg_.outlier_ratio < serial_ms_)) {
                    serial_ms_ = ms;
                } else {
                    const double a = std::clamp(cfg_.ewma_alpha, 1e-4, 1.0);
                    serial_ms_ = (1.0 - a) * serial_ms_ + a * ms;
                }
                ++serial_obs_;
            }
        }
        if (cfg_.timing_enabled && pause_remaining_ > 0) {
            --pause_remaining_;
            ++stats_.paused_tokens;
            if (pause_remaining_ == 0) {
                probe_left_ = std::max(1, cfg_.probe_passes);
                probe_ms_ = 0.0;
                probe_toks_ = 0.0;
                ++stats_.probes_started;
            }
        }
    }

    void observe_spec(int drafted, int accepted, double ms, const float* conf = nullptr,
                      bool from_suffix = false, bool captured = false) {
        ++stats_.spec_passes;
        const int d_cnt = std::max(0, drafted);
        const int a_cnt = std::clamp(accepted, 0, d_cnt);
        stats_.drafted += static_cast<uint64_t>(d_cnt);
        stats_.accepted += static_cast<uint64_t>(a_cnt);
        if (from_suffix) {
            ++stats_.suffix_hits;
            stats_.suffix_drafted += static_cast<uint64_t>(d_cnt);
            stats_.suffix_accepted += static_cast<uint64_t>(a_cnt);
        } else if (conf && d_cnt > 0) {
            observe_trust(conf, d_cnt, a_cnt);
        }

        if (!cfg_.timing_enabled) return;
        if (spec_since_serial_ < kSerialRefresh) ++spec_since_serial_;
        if (captured || ms <= 0.0 || !std::isfinite(ms)) return;

        const double emitted = static_cast<double>(a_cnt + 1);
        const double a = std::clamp(cfg_.ewma_alpha, 1e-4, 1.0);

        if (probe_left_ > 0) {
            probe_ms_ += ms;
            probe_toks_ += emitted;
            --probe_left_;
            if (probe_left_ == 0) {
                const double probe_mpt = probe_toks_ > 0.0 ? (probe_ms_ / probe_toks_) : ms;
                const double serial_ref = serial_ms_per_tok();
                const int passes = std::max(1, cfg_.probe_passes);
                spec_ms_ = probe_ms_ / static_cast<double>(passes);
                spec_toks_ = probe_toks_ / static_cast<double>(passes);
                accepted_ewma_ = std::max(0.0, spec_toks_ - 1.0);
                spec_obs_ = std::max(spec_obs_, cfg_.min_spec_obs);
                if (cfg_.pause_tokens > 0 && serial_ref > 0.0 && probe_mpt > serial_ref * cfg_.pause_margin) {
                    ++stats_.probes_failed;
                    pause_remaining_ = cfg_.pause_tokens;
                    ++stats_.pauses_triggered;
                } else {
                    ++stats_.probes_succeeded;
                }
            }
            return;
        }

        if (spec_obs_ == 0 || admit(ms, spec_ms_, spec_since_spike_)) {
            if (spec_obs_ == 0) {
                spec_ms_ = ms;
                spec_toks_ = emitted;
                accepted_ewma_ = static_cast<double>(a_cnt);
            } else {
                spec_ms_ = (1.0 - a) * spec_ms_ + a * ms;
                spec_toks_ = (1.0 - a) * spec_toks_ + a * emitted;
                accepted_ewma_ = (1.0 - a) * accepted_ewma_ + a * static_cast<double>(a_cnt);
            }
            ++spec_obs_;
        }

        if (cfg_.pause_tokens > 0 && spec_obs_ >= cfg_.min_spec_obs && has_serial_ref()) {
            const double serial_ref = serial_ms_per_tok();
            if (serial_ref > 0.0 && spec_ms_per_tok() > serial_ref * cfg_.pause_margin) {
                pause_remaining_ = cfg_.pause_tokens;
                ++stats_.pauses_triggered;
            }
        }
    }

  private:
    // Drops an isolated spike. Outliers that keep coming are clamped instead, so the average follows a lasting change.
    bool admit(double& ms, double average, int& since_spike) const {
        const double limit = std::max(cfg_.outlier_ratio * average, cfg_.outlier_floor_ms);
        if (ms <= limit) {
            if (since_spike < kSpikeWindow) ++since_spike;
            return true;
        }
        const bool isolated = since_spike >= kSpikeWindow;
        since_spike = 0;
        ms = limit;
        return !isolated;
    }

    SpecPaceConfig cfg_;
    SpecPaceStats stats_;
    double spec_ms_ = 0.0;
    double spec_toks_ = 0.0;
    double accepted_ewma_ = 0.0;
    double serial_ms_ = 0.0;
    int spec_obs_ = 0;
    int serial_obs_ = 0;
    int spec_since_serial_ = 0;
    int serial_since_spike_ = kSpikeWindow;
    int spec_since_spike_ = kSpikeWindow;
    int pause_remaining_ = 0;
    int probe_left_ = 0;
    double probe_ms_ = 0.0;
    double probe_toks_ = 0.0;
    std::array<std::array<double, kTrustBins>, kMaxPos> trust_ok_{};
    std::array<std::array<double, kTrustBins>, kMaxPos> trust_n_{};
};

// Emit one structured SPEC_PACE telemetry line for logs/tooling.
inline void write_spec_pace_metrics(std::FILE* file, const char* engine, const char* path,
                                    const SpecPace& pace) {
    if (!file) return;
    const auto& st = pace.stats();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(6);
    out << "SPEC_PACE {\"version\":1,\"engine\":\"" << engine << "\",\"path\":\"" << path
        << "\",\"spec_passes\":" << st.spec_passes
        << ",\"serial_passes\":" << st.serial_passes
        << ",\"drafted\":" << st.drafted
        << ",\"accepted\":" << st.accepted
        << ",\"pauses\":" << st.pauses_triggered
        << ",\"paused_tokens\":" << st.paused_tokens
        << ",\"probes_started\":" << st.probes_started
        << ",\"probes_succeeded\":" << st.probes_succeeded
        << ",\"probes_failed\":" << st.probes_failed
        << ",\"suffix_hits\":" << st.suffix_hits
        << ",\"suffix_drafted\":" << st.suffix_drafted
        << ",\"suffix_accepted\":" << st.suffix_accepted
        << ",\"depth_trims\":" << st.depth_trims
        << ",\"spec_ms_per_tok\":" << pace.spec_ms_per_tok()
        << ",\"serial_ms_per_tok\":" << pace.serial_ms_per_tok()
        << ",\"accepted_ewma\":" << pace.accepted_ewma()
        << "}\n";
    std::fputs(out.str().c_str(), file);
}

// Generalized edit-aware context suffix drafter (MIT License, generalized from
// Tintero's qwen4::SuffixDraft). Indexes 4-gram token suffixes in a hash chain,
// learns up to 4 recent local edits (1..4 removed -> 1..4 added tokens) relative
// to the prompt, supports const lookahead after an uncommitted anchor, and
// supports exact O(removed) rollback via checkpoint()/restore().
class SuffixDraft {
  public:
    struct Edit {
        int from = 0;
        int to = 0;
        int removed = 0;
        int added = 0;
    };

    struct EditState {
        Edit edits[4]{};
        int count = 0;
        int resume = -1;
        int pending = 0;
        int mismatch = -1;
        int origin = -1;
    };

    struct Checkpoint {
        size_t size = 0;
        int source_end = 0;
        EditState edit_state{};
    };

    void reset() {
        tokens_.clear();
        previous_.clear();
        head_.clear();
        source_end_ = 0;
        edit_state_ = {};
    }

    void reserve(size_t n) {
        tokens_.reserve(n);
        previous_.reserve(n);
        head_.reserve(n);
    }

    size_t size() const { return tokens_.size(); }
    bool empty() const { return tokens_.empty(); }
    const std::vector<int>& tokens() const { return tokens_; }
    int source_end() const { return source_end_; }
    int edit_count() const { return edit_state_.count; }
    bool has_active_edit() const { return edit_state_.resume >= 0 && edit_state_.resume < source_end_; }

    void enable_edit_tracking() { source_end_ = static_cast<int>(tokens_.size()); }

    Checkpoint checkpoint() const {
        return {tokens_.size(), source_end_, edit_state_};
    }

    void restore(const Checkpoint& cp) {
        if (cp.size > tokens_.size()) return;
        for (size_t idx = tokens_.size(); idx-- > cp.size;) {
            if (idx >= 3) {
                const uint64_t key = key4(tokens_[idx - 3], tokens_[idx - 2], tokens_[idx - 1], tokens_[idx]);
                auto it = head_.find(key);
                if (it != head_.end() && it->second == static_cast<int>(idx)) {
                    if (previous_[idx] >= 0) it->second = previous_[idx];
                    else head_.erase(it);
                }
            }
            tokens_.pop_back();
            previous_.pop_back();
        }
        source_end_ = cp.source_end;
        edit_state_ = cp.edit_state;
    }

    void append(int token) {
        const int i = static_cast<int>(tokens_.size());
        tokens_.push_back(token);
        previous_.push_back(-1);
        if (i < 3) return;
        if (source_end_) {
            advance(token);
            if (edit_state_.resume < 0 || edit_state_.resume >= source_end_) learn_edit(i);
        }
        auto [it, inserted] = head_.try_emplace(key4(tokens_[i - 3], tokens_[i - 2], tokens_[i - 1], token), i);
        if (!inserted) {
            previous_[i] = it->second;
            it->second = i;
        }
    }

    void append(const int* data, size_t n) {
        reserve(tokens_.size() + n);
        for (size_t i = 0; i < n; ++i) append(data[i]);
    }

    // Incrementally sync with an external token history. If prompt_len > 0 and edit
    // tracking is not yet enabled, enables edit tracking at the prompt boundary.
    void sync(const int* data, size_t n, bool verify_prefix = false, size_t prompt_len = 0) {
        const size_t h = tokens_.size();
        bool same_prefix = (h <= n);
        if (same_prefix && h > 0) {
            if (verify_prefix || tokens_[0] != data[0] || tokens_[h - 1] != data[h - 1])
                same_prefix = (std::memcmp(tokens_.data(), data, h * sizeof(int)) == 0);
        }
        if (!same_prefix) {
            reset();
        }
        const size_t start = tokens_.size();
        if (prompt_len > 0 && source_end_ == 0 && start < prompt_len && n >= prompt_len) {
            append(data + start, prompt_len - start);
            enable_edit_tracking();
            if (n > prompt_len) append(data + prompt_len, n - prompt_len);
        } else if (n > start) {
            append(data + start, n - start);
            if (prompt_len > 0 && source_end_ == 0 && tokens_.size() == prompt_len)
                enable_edit_tracking();
        }
    }

    // Propose up to `room` tokens following the latest committed token t_{n-1}.
    int propose_direct(int* dest, int room, int min_match = 6, int* match_len_out = nullptr) const {
        if (match_len_out) *match_len_out = 0;
        const int n = static_cast<int>(tokens_.size());
        if (n < 4 || room <= 0 || min_match < 4) return 0;
        if (edit_state_.resume >= 0 && edit_state_.resume < source_end_) {
            const int copied = copy_edit(edit_state_.resume, dest, room, edit_state_.pending);
            if (copied > 0) {
                if (match_len_out) *match_len_out = std::max(min_match, 8);
                return copied;
            }
        }
        auto it = head_.find(key4(tokens_[n - 4], tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]));
        if (it == head_.end()) return 0;
        int best = 0, pos = -1, probes = 0;
        for (int j = it->second; j >= 3 && probes < 64; j = previous_[j], ++probes) {
            if (j >= n - 1) continue;
            if (tokens_[j] != tokens_[n - 1]) continue;
            int k = 1;
            while (k < 24 && j >= k && (n - 1) >= k && tokens_[j - k] == tokens_[n - 1 - k]) ++k;
            if (k >= min_match && k > best) {
                best = k;
                pos = j;
            }
            if (best >= 24) break;
        }
        if (pos < 0) return 0;
        if (match_len_out) *match_len_out = best;
        if (edit_state_.count > 0 && pos + 1 < source_end_)
            return copy_edit(pos + 1, dest, room);
        const int avail = std::min(room, n - 1 - pos);
        if (avail <= 0) return 0;
        std::copy_n(tokens_.begin() + pos + 1, avail, dest);
        return avail;
    }

    // Const lookahead: propose up to `room` tokens after [..., t_{n-1}, anchor] without mutating state.
    int propose_after(int anchor, int* dest, int room, int min_match = 6, int* match_len_out = nullptr) const {
        if (match_len_out) *match_len_out = 0;
        const int n = static_cast<int>(tokens_.size());
        if (n < 3 || room <= 0 || min_match < 4) return 0;
        if (edit_state_.resume >= 0 && edit_state_.resume < source_end_) {
            const Edit* edit = replacement(edit_state_.resume);
            const int expected = tokens_[edit ? edit->to + edit_state_.pending : edit_state_.resume];
            if (anchor == expected) {
                int r = edit_state_.resume;
                int p = edit_state_.pending;
                if (edit && p + 1 < edit->added) {
                    ++p;
                } else {
                    r += edit ? edit->removed : 1;
                    p = 0;
                }
                if (r < source_end_) {
                    const int copied = copy_edit(r, dest, room, p);
                    if (copied > 0) {
                        if (match_len_out) *match_len_out = std::max(min_match, 8);
                        return copied;
                    }
                }
            }
        }
        auto it = head_.find(key4(tokens_[n - 3], tokens_[n - 2], tokens_[n - 1], anchor));
        if (it == head_.end()) return 0;
        int best = 0, pos = -1, probes = 0;
        for (int j = it->second; j >= 3 && probes < 64; j = previous_[j], ++probes) {
            if (j + 1 >= n || tokens_[j] != anchor) continue;
            int k = 1;
            while (k < 24 && j >= k && n >= k && tokens_[j - k] == tokens_[n - k]) ++k;
            if (k >= min_match && k > best) {
                best = k;
                pos = j;
            }
            if (best >= 24) break;
        }
        if (pos < 0) return 0;
        if (match_len_out) *match_len_out = best;
        if (edit_state_.count > 0 && pos + 1 < source_end_)
            return copy_edit(pos + 1, dest, room);
        const int avail = std::min(room, n - 1 - pos);
        if (avail <= 0) return 0;
        std::copy_n(tokens_.begin() + pos + 1, avail, dest);
        return avail;
    }

    int extend_confirmed(int predicted, int* dest, int room, int min_match = 6, int* match_len_out = nullptr) const {
        return propose_after(predicted, dest, room, min_match, match_len_out);
    }

  private:
    std::vector<int> tokens_;
    std::vector<int> previous_;
    std::unordered_map<uint64_t, int> head_;
    int source_end_ = 0;
    EditState edit_state_{};

    static uint64_t key4(int a, int b, int c, int d) {
        uint64_t h = 14695981039346656037ULL;
        for (int id : {a, b, c, d})
            h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
        return h;
    }

    bool try_edit(int from, int change, int added, int i) {
        for (int removed = 1; removed <= 4 && from + removed + 3 <= source_end_; ++removed) {
            if (tokens_[from + removed - 1] == tokens_[i - 3]) continue;
            if (!std::equal(tokens_.begin() + i - 2, tokens_.begin() + i + 1,
                            tokens_.begin() + from + removed)) continue;
            int slot = 0;
            while (slot < edit_state_.count && (edit_state_.edits[slot].removed != removed ||
                   !std::equal(tokens_.begin() + from, tokens_.begin() + from + removed,
                               tokens_.begin() + edit_state_.edits[slot].from))) ++slot;
            if (slot == edit_state_.count && edit_state_.count < 4) ++edit_state_.count;
            for (int k = std::min(slot, edit_state_.count - 1); k > 0; --k)
                edit_state_.edits[k] = edit_state_.edits[k - 1];
            edit_state_.edits[0] = {from, change, removed, added};
            edit_state_.resume = from + removed + 3;
            edit_state_.pending = 0;
            edit_state_.mismatch = -1;
            return true;
        }
        return false;
    }

    void learn_edit(int i) {
        for (int added = 1; added <= 4; ++added) {
            const int change = i - 2 - added;
            if (change < source_end_ || change < 7) break;
            if (change == edit_state_.mismatch && tokens_[edit_state_.origin] != tokens_[change] &&
                try_edit(edit_state_.origin, change, added, i)) return;
            auto it = head_.find(key4(tokens_[change - 4], tokens_[change - 3],
                                      tokens_[change - 2], tokens_[change - 1]));
            if (it == head_.end()) continue;
            int probes = 0;
            for (int j = it->second; j >= 6 && probes < 16; j = previous_[j], ++probes) {
                if (j + 4 >= source_end_) continue;
                if (!std::equal(tokens_.begin() + change - 7, tokens_.begin() + change,
                                tokens_.begin() + j - 6)) continue;
                if (tokens_[j + 1] == tokens_[change]) return;
                if (try_edit(j + 1, change, added, i)) return;
            }
        }
    }

    const Edit* replacement(int first) const {
        for (int k = 0; k < edit_state_.count; ++k) {
            const auto& edit = edit_state_.edits[k];
            if (edit.removed <= source_end_ - first &&
                std::equal(tokens_.begin() + first, tokens_.begin() + first + edit.removed,
                           tokens_.begin() + edit.from)) {
                return &edit;
            }
        }
        return nullptr;
    }

    void advance(int token) {
        if (edit_state_.resume < 0 || edit_state_.resume >= source_end_) return;
        const Edit* edit = replacement(edit_state_.resume);
        if (token != tokens_[edit ? edit->to + edit_state_.pending : edit_state_.resume]) {
            if (!edit_state_.pending) {
                edit_state_.mismatch = static_cast<int>(tokens_.size()) - 1;
                edit_state_.origin = edit_state_.resume;
            }
            edit_state_.resume = -1;
            edit_state_.pending = 0;
        } else if (edit && edit_state_.pending + 1 < edit->added) {
            ++edit_state_.pending;
        } else {
            edit_state_.resume += edit ? edit->removed : 1;
            edit_state_.pending = 0;
        }
    }

    int copy_edit(int first, int* dest, int room, int skip = 0) const {
        int n = 0;
        while (n < room && first < source_end_) {
            const Edit* match = replacement(first);
            if (match) {
                const int count = std::min(room - n, match->added - skip);
                std::copy_n(tokens_.begin() + match->to + skip, count, dest + n);
                n += count;
                first += match->removed;
                skip = 0;
            } else {
                dest[n++] = tokens_[first++];
            }
        }
        return n;
    }
};

}  // namespace tintero
