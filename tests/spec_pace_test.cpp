#include "spec_pace.hpp"
#include "ik2/ik2_sampler.hpp"
#include "ik2/ik2_spec_policy.hpp"
#include "nemochonk/suffix_draft.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
    if (ok) return;
    std::fprintf(stderr, "spec_pace_test FAILED: %s\n", msg);
    std::exit(1);
}

void test_ewma_convergence_and_outliers() {
    tintero::SpecPaceConfig cfg;
    cfg.ewma_alpha = 0.25;
    cfg.pause_tokens = 60;
    cfg.pause_margin = 1.05;
    tintero::SpecPace pace(cfg);

    for (int i = 0; i < 40; ++i) pace.observe_serial(10.0);
    check(std::fabs(pace.serial_ms_ewma() - 10.0) < 1e-6, "serial EWMA did not converge");
    check(std::fabs(pace.serial_ms_per_tok() - 10.0) < 1e-6, "serial ms/tok mismatch");

    // 4 emitted tokens per pass in 16 ms => 4.0 ms/tok.
    for (int i = 0; i < 40; ++i) pace.observe_spec(4, 3, 16.0);
    check(std::fabs(pace.spec_ms_ewma() - 16.0) < 1e-3, "spec ms EWMA did not converge");
    check(std::fabs(pace.spec_toks_ewma() - 4.0) < 1e-3, "spec toks EWMA did not converge");
    check(std::fabs(pace.accepted_ewma() - 3.0) < 1e-3, "accepted EWMA did not converge");
    check(std::fabs(pace.spec_ms_per_tok() - 4.0) < 1e-3, "spec ms/tok did not converge");
    check(!pace.is_paused() && pace.should_speculate(), "fast spec must not pause");

    // One-off graph capture spike (both via outlier guard and captured flag) must not corrupt EWMA.
    const double before_ms = pace.spec_ms_ewma();
    pace.observe_spec(4, 3, 400.0, nullptr, false, /*captured=*/false);
    check(std::fabs(pace.spec_ms_ewma() - before_ms) < 1e-9, "outlier spike corrupted spec EWMA");
    pace.observe_spec(4, 3, 250.0, nullptr, false, /*captured=*/true);
    check(std::fabs(pace.spec_ms_ewma() - before_ms) < 1e-9, "captured pass corrupted spec EWMA");

    // Bootstrap serial calibration when no serial observation or prior exists.
    tintero::SpecPace cold;
    for (int i = 0; i < 3; ++i) {
        check(cold.should_speculate(), "cold pace should speculate during warmup");
        cold.observe_spec(4, 1, 15.0);
    }
    cold.observe_spec(4, 1, 15.0);
    check(cold.needs_serial_baseline() && !cold.should_speculate(),
          "cold pace should request a serial baseline after warmup");
    cold.observe_serial(12.0);
    check(cold.needs_serial_baseline(), "one serial sample must not be enough for a baseline");
    cold.observe_serial(12.0);
    check(!cold.needs_serial_baseline() && cold.should_speculate(),
          "pace should resume after serial baseline confirms spec is faster (7.5 <= 12.6)");
}

void test_autopause_trigger_and_recovery() {
    tintero::SpecPaceConfig cfg;
    cfg.ewma_alpha = 0.30;
    cfg.pause_margin = 1.05;
    cfg.pause_tokens = 60;
    cfg.probe_passes = 2;
    cfg.min_spec_obs = 4;
    tintero::SpecPace pace(cfg);

    // Establish 10 ms/tok serial baseline.
    for (int i = 0; i < 5; ++i) pace.observe_serial(10.0);

    // Run slow low-acceptance spec: 18 ms for 1 emitted token (0 accepted) => 18 > 10.5 ms/tok.
    for (int i = 0; i < 4; ++i) {
        check(pace.should_speculate(), "should speculate before min_spec_obs reached");
        pace.observe_spec(4, 0, 18.0);
    }
    check(pace.is_paused() && !pace.should_speculate(), "auto-pause failed to trigger");
    check(pace.pause_remaining() == 60, "pause duration should be 60 tokens");
    check(pace.stats().pauses_triggered == 1, "expected 1 pause triggered");

    // Step 59 paused serial tokens: must stay paused.
    for (int i = 0; i < 59; ++i) {
        check(!pace.should_speculate(), "exited pause too early");
        pace.observe_serial(10.0);
    }
    check(pace.is_paused() && pace.pause_remaining() == 1, "expected 1 token left in pause");
    // 60th token ends pause and starts periodic probe.
    pace.observe_serial(10.0);
    check(!pace.is_paused() && pace.is_probing() && pace.should_speculate(),
          "periodic probe did not start after 60 paused tokens");
    check(pace.stats().paused_tokens == 60 && pace.stats().probes_started == 1,
          "pause/probe counters mismatch");

    // Failed probe: still slower than serial => must re-pause for 60 tokens.
    pace.observe_spec(4, 0, 17.0);
    check(pace.is_probing(), "probe should wait for probe_passes=2");
    pace.observe_spec(4, 0, 17.0);
    check(pace.is_paused() && !pace.should_speculate(), "failed probe did not re-pause");
    check(pace.stats().probes_failed == 1 && pace.stats().pauses_triggered == 2,
          "failed probe counters mismatch");

    // Wait out the second pause.
    for (int i = 0; i < 60; ++i) pace.observe_serial(10.0);
    check(pace.is_probing() && pace.stats().probes_started == 2, "second probe did not start");

    // Successful recovery probe: workload switched to predictable copy (16 ms for 5 tokens = 3.2 ms/tok).
    pace.observe_spec(4, 4, 16.0);
    pace.observe_spec(4, 4, 16.0);
    check(!pace.is_paused() && !pace.is_probing() && pace.should_speculate(),
          "successful probe did not resume speculation");
    check(pace.stats().probes_succeeded == 1, "probes_succeeded mismatch");
    check(pace.spec_ms_per_tok() < 4.0, "EWMA did not re-seed cleanly from successful probe");

    // Subsequent good passes stay unpaused.
    for (int i = 0; i < 10; ++i) {
        pace.observe_spec(4, 3, 15.0);
        check(!pace.is_paused(), "falsely re-paused after recovery");
    }
}

// Runs the controller against fixed costs and returns the share of speculative steps over the last half.
double spec_share(tintero::SpecPace& pace, int steps, double serial_ms, double spec_ms, int accepted) {
    int spec = 0;
    for (int i = 0; i < steps; ++i) {
        if (pace.should_speculate()) {
            pace.observe_spec(7, accepted, spec_ms);
            spec += i >= steps / 2;
        } else {
            pace.observe_serial(serial_ms);
        }
    }
    return double(spec) / (steps - steps / 2);
}

void test_pause_follows_the_machine() {
    // Plain steps go from 15 to 80 ms (experts now come from disk). Speculation at 25 ms/token is 3x faster.
    tintero::SpecPace slower;
    for (int i = 0; i < 50; ++i) slower.observe_serial(15.0);
    for (int i = 0; i < 20; ++i) slower.observe_spec(4, 3, 50.0);
    check(spec_share(slower, 2000, 80.0, 100.0, 3) > 0.9, "pause got stuck after serial steps became slower");
    check(slower.serial_ms_per_tok() > 60.0, "serial reference did not follow a lasting slowdown");

    // Every other plain step is slow: 47 ms on average, still slower than speculation.
    tintero::SpecPace mixed;
    for (int i = 0; i < 50; ++i) mixed.observe_serial(15.0);
    for (int i = 0; i < 40; ++i) mixed.observe_serial(i % 2 ? 80.0 : 15.0);
    check(mixed.serial_ms_per_tok() > 25.0, "alternating slow serial steps were ignored");

    // One isolated spike is noise.
    tintero::SpecPace spike;
    for (int i = 0; i < 20; ++i) spike.observe_serial(15.0);
    spike.observe_serial(900.0);
    check(std::fabs(spike.serial_ms_per_tok() - 15.0) < 1e-9, "an isolated spike moved the serial reference");

    // The first plain step costs 400 ms (warm-up), the rest 10 ms. Speculation at 30 ms/token must pause,
    // whether or not the caller knows that the step recorded a graph.
    for (const bool flagged : {false, true}) {
        tintero::SpecPace first;
        for (int i = 0; i < 4; ++i) first.observe_spec(4, 0, 30.0);
        first.observe_serial(400.0, flagged);
        check(spec_share(first, 2000, 10.0, 30.0, 0) < 0.1, "a slow first serial step disabled the pause");
        check(std::fabs(first.serial_ms_per_tok() - 10.0) < 1e-6, "serial reference kept the warm-up step");
    }

    // Plain steps were slow in an earlier request and are fast now, but speculation always has a draft.
    tintero::SpecPace stale;
    for (int i = 0; i < 50; ++i) stale.observe_serial(200.0);
    stale.reset_request();
    check(spec_share(stale, 4000, 10.0, 30.0, 0) < 0.1, "a stale serial reference disabled the pause");

    // A lasting slowdown of speculation itself must also trigger the pause.
    tintero::SpecPace spec_slow;
    for (int i = 0; i < 20; ++i) spec_slow.observe_serial(20.0);
    for (int i = 0; i < 20; ++i) spec_slow.observe_spec(4, 1, 25.0);
    check(spec_share(spec_slow, 2000, 20.0, 120.0, 1) < 0.1, "a lasting speculative slowdown was ignored");

    // Good speculation pays for the refresh with at most one plain step in 64 windows.
    tintero::SpecPace good;
    check(spec_share(good, 6400, 20.0, 60.0, 7) > 0.98, "serial refresh is too frequent");
}

void test_trust_calibration_and_trimming() {
    tintero::SpecPaceConfig cfg;
    cfg.trust_decay = 0.98;
    cfg.trust_prior_n = 4.0;
    cfg.min_cum_prob = 0.25;
    tintero::SpecPace pace(cfg);

    float conf[8] = {0.92f, 0.92f, 0.92f, 0.92f, 0.92f, 0.92f, 0.92f, 0.92f};
    // Before calibration, cumulative 0.92^8 = 0.513 >= 0.25 => keeps all 8.
    check(pace.trim_depth(conf, 8) == 8, "initial high-conf trim_depth should keep all 8");

    // Train online: positions 0..2 always accepted, position 3 always rejected.
    // Positions 4..7 are censored and MUST NOT be penalized.
    const double pos5_before = pace.trust_cell(5, tintero::SpecPace::trust_bin(0.92f));
    for (int i = 0; i < 30; ++i) pace.observe_trust(conf, 8, 3);

    check(pace.trust(0, 0.92f) > 0.95, "pos 0 high-conf trust should rise near 1.0");
    check(pace.trust(3, 0.92f) < 0.20, "pos 3 overconfident trust should drop below 0.20");
    check(std::fabs(pace.trust_cell(5, tintero::SpecPace::trust_bin(0.92f)) - pos5_before) < 1e-12,
          "censored position > accepted was erroneously updated");

    // Now trim_depth must trim before position 3 (keeping exactly 3 drafts).
    const int trimmed = pace.trim_depth_tracked(conf, 8);
    check(trimmed == 3, "calibrated trust[pos][bin] did not trim overconfident pos 3");
    check(pace.stats().depth_trims == 1, "depth_trims counter did not increment");

    // Prefix-monotonicity check: mutating conf[3..7] must not affect whether trim_depth >= 3.
    float alt[8] = {0.92f, 0.92f, 0.92f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    check(pace.trim_depth(alt, 8) == 3, "prefix-monotonicity violated");
}

void test_suffix_draft_edits_and_exact_rollback() {
    tintero::SuffixDraft draft;
    // Prompt: [10..16] [20,21] [30,31,32] [20,21] [40..49]
    for (int id = 10; id < 17; ++id) draft.append(id);
    for (int id : {20, 21, 30, 31, 32, 20, 21}) draft.append(id);
    for (int id = 40; id < 50; ++id) draft.append(id);
    draft.enable_edit_tracking();

    // Generate with an edit: replace [20,21] -> [50,51,52], then right-context [30,31,32].
    for (int id = 10; id < 17; ++id) draft.append(id);
    for (int id : {50, 51, 52, 30, 31}) draft.append(id);

    // Const lookahead via propose_after(anchor=32) must NOT mutate draft, and should find edit
    // after 32 is committed. First commit 32 so edit is learned:
    draft.append(32);
    check(draft.edit_count() == 1 && draft.has_active_edit(), "edit was not learned");

    // propose_direct should predict the edited replacement [50, 51, 52, 40, 41, 42]
    int out[6] = {};
    int mlen = 0;
    const int got = draft.propose_direct(out, 6, 6, &mlen);
    const int expected[6] = {50, 51, 52, 40, 41, 42};
    check(got == 6 && mlen >= 6 && std::equal(out, out + 6, expected),
          "propose_direct returned wrong edited continuation");

    // propose_after(50) (without appending 50!) should predict [51, 52, 40, 41, 42]
    int after_out[5] = {};
    const size_t size_before = draft.size();
    const int after_got = draft.propose_after(50, after_out, 5, 6, &mlen);
    const int after_expected[5] = {51, 52, 40, 41, 42};
    check(draft.size() == size_before, "propose_after mutated SuffixDraft");
    check(after_got == 5 && std::equal(after_out, after_out + 5, after_expected),
          "propose_after returned wrong edited continuation");

    // Exact rollback test via checkpoint()/restore().
    const auto cp = draft.checkpoint();
    tintero::SuffixDraft ref = draft;

    // Speculatively append a diverging sequence that creates another edit and pollutes hash chains.
    for (int id : {99, 88, 77, 10, 11, 12, 13, 14, 15, 16, 777, 30, 31, 32}) draft.append(id);
    check(draft.size() > ref.size(), "speculative appends did not grow draft");

    draft.restore(cp);
    check(draft.size() == ref.size() && draft.tokens() == ref.tokens(), "rollback size/tokens mismatch");
    check(draft.edit_count() == ref.edit_count() && draft.has_active_edit() == ref.has_active_edit(),
          "rollback edit state mismatch");

    // Verify both produce identical proposals on every subsequent committed token.
    for (int tok : {50, 51, 52, 40, 41}) {
        int a[4] = {}, b[4] = {};
        int ma = 0, mb = 0;
        const int ga = draft.propose_after(tok, a, 4, 6, &ma);
        const int gb = ref.propose_after(tok, b, 4, 6, &mb);
        check(ga == gb && ma == mb && std::equal(a, a + ga, b),
              "propose_after diverged after checkpoint/restore rollback");
        draft.append(tok);
        ref.append(tok);
        const int da = draft.propose_direct(a, 4, 6, &ma);
        const int db = ref.propose_direct(b, 4, 6, &mb);
        check(da == db && ma == mb && std::equal(a, a + da, b),
              "propose_direct diverged after checkpoint/restore rollback");
    }
}

void test_inkling_spec_ctl_integration() {
    ik2::engine::SpecCtl ctl;
    ctl.deterministic = false;
    ctl.wmax = 8;
    ctl.pace.config().pause_tokens = 20;
    ctl.pace.config().probe_passes = 2;
    ctl.pace.config().min_spec_obs = 4;
    ctl.pace.config().ewma_alpha = 0.35;

    // Establish plain latency ~10 ms/tok.
    for (int i = 0; i < 4; ++i) ctl.took_plain(0.010);

    // A plain step that recorded a graph is not a timing sample.
    ik2::engine::SpecCtl capture;
    capture.deterministic = false;
    capture.took_plain(0.400, /*captured=*/true);
    check(!capture.pace.has_serial_ref() && capture.pace.serial_observations() == 0,
          "a captured plain step became the serial reference");

    // Slow speculation (25 ms for 0 accepted drafts => 25 ms/tok) must trigger EWMA auto-pause.
    for (int i = 0; i < 5; ++i) ctl.took_spec(5, 0, 0.025);
    check(ctl.pace.is_paused(), "Inkling SpecCtl did not enter EWMA auto-pause");
    check(ctl.choose(8) == 1, "Inkling SpecCtl must return plain (1) while paused");

    // Run 20 plain tokens -> should probe and recover when fast.
    for (int i = 0; i < 20; ++i) {
        check(ctl.choose(8) == 1, "Inkling SpecCtl broke pause early");
        ctl.took_plain(0.010);
    }
    check(ctl.pace.is_probing(), "Inkling SpecCtl did not start recovery probe");
    check(ctl.choose(8) >= 2, "Inkling SpecCtl did not allow probe window");
    ctl.took_spec(5, 4, 0.014);
    ctl.took_spec(5, 4, 0.014);
    check(!ctl.pace.is_paused() && !ctl.pace.is_probing(), "Inkling SpecCtl did not recover from probe");

    // Edit-aware suffix lookup through SpecCtl::sync_suffix + propose_suffix.
    std::vector<int> prompt = {10, 11, 12, 13, 14, 15, 16, 20, 21, 30, 31, 32, 20, 21, 40, 41, 42, 43, 44, 45};
    ctl.reset_request();
    ctl.sync_suffix(prompt.data(), prompt.size(), /*verify_prefix=*/true, /*is_prompt=*/true);
    std::vector<int> hist = prompt;
    for (int tok : {10, 11, 12, 13, 14, 15, 16, 50, 51, 30, 31, 32}) hist.push_back(tok);
    ctl.sync_suffix(hist.data(), hist.size());
    int out[6] = {};
    int match = 0;
    const int k = ctl.propose_suffix(50, 5, out, match);
    const int expected[5] = {51, 40, 41, 42, 43};
    check(k == 5 && match >= 6 && std::equal(out, out + 5, expected),
          "Inkling SpecCtl::propose_suffix did not return edit-aware continuation");
}

// Stateful mock recurrent + causal-KV target model to prove exact serial parity and rollback
// for NemoChonk's SpecController across greedy, stochastic+penalized, and auto-pause regimes.
struct MockNemoTarget {
    static constexpr int kVocab = 128;
    int pos = 0;
    double rec_state = 0.0;
    std::array<int, 3> conv_hist{0, 0, 0};
    std::vector<int> kv_tokens;
    std::vector<int> scripted;  // optional scripted sequence to exercise suffix hits & edits

    // Verify rollback checkpoint + saved inputs (mirrors nemo::Engine::Impl's verify_rec + verify_gdp).
    int verify_pos0 = -1;
    int verify_len = 0;
    double saved_rec = 0.0;
    std::array<int, 3> saved_conv{0, 0, 0};
    std::vector<int> saved_inputs;

    void reset() {
        pos = 0;
        rec_state = 0.0;
        conv_hist = {0, 0, 0};
        kv_tokens.clear();
        verify_pos0 = -1;
        verify_len = 0;
    }

    void step_recurrent(int tok) {
        const double conv = 0.1 * conv_hist[0] + 0.2 * conv_hist[1] + 0.3 * conv_hist[2] + 0.4 * tok;
        conv_hist = {conv_hist[1], conv_hist[2], tok};
        rec_state = std::tanh(0.85 * rec_state + 0.01 * conv);
    }

    void fill_logits(int at_pos, float* out) const {
        for (int v = 0; v < kVocab; ++v) {
            const double phase = rec_state * 3.1 + 0.17 * (at_pos + 1) + 0.31 * v;
            out[v] = static_cast<float>(std::sin(phase) + 0.25 * std::cos(phase * 1.7));
        }
        if (at_pos < static_cast<int>(scripted.size())) {
            const int target = scripted[at_pos];
            out[target] += 8.0f;
            out[(target + 1) % kVocab] += 7.4f;  // close runner-up so stochastic sampling varies!
        }
    }

    std::vector<float> forward(std::span<const int> tokens) {
        std::vector<float> logits(kVocab);
        for (int tok : tokens) {
            step_recurrent(tok);
            if (static_cast<int>(kv_tokens.size()) <= pos) kv_tokens.resize(pos + 1);
            kv_tokens[pos] = tok;
            ++pos;
        }
        fill_logits(pos, logits.data());
        return logits;
    }

    std::vector<float> verify(std::span<const int> tokens) {
        verify_pos0 = pos;
        verify_len = static_cast<int>(tokens.size());
        saved_rec = rec_state;
        saved_conv = conv_hist;
        saved_inputs.assign(tokens.begin(), tokens.end());
        std::vector<float> all(tokens.size() * kVocab);
        for (size_t i = 0; i < tokens.size(); ++i) {
            step_recurrent(tokens[i]);
            if (static_cast<int>(kv_tokens.size()) <= pos) kv_tokens.resize(pos + 1);
            kv_tokens[pos] = tokens[i];
            ++pos;
            fill_logits(pos, all.data() + i * kVocab);
        }
        return all;
    }

    void rollback_verify(int keep) {
        check(verify_len > 0 && keep >= 0 && keep <= verify_len, "invalid mock rollback");
        if (keep < verify_len) {
            rec_state = saved_rec;
            conv_hist = saved_conv;
            for (int i = 0; i < keep; ++i) step_recurrent(saved_inputs[i]);
            pos = verify_pos0 + keep;
        }
        verify_pos0 = -1;
        verify_len = 0;
    }
};

void run_nemochonk_parity_case(const std::vector<int>& prompt, const std::vector<int>& scripted,
                               int limit, const ik2::engine::SampleCfg& sampling, uint64_t seed,
                               const std::vector<int>& stops, double fake_serial_ms, double fake_verify_ms,
                               bool expect_spec_hits, bool expect_pause) {
    MockNemoTarget serial_eng;
    serial_eng.scripted = scripted;
    MockNemoTarget spec_eng;
    spec_eng.scripted = scripted;

    // 1) Pure serial reference
    std::vector<int> serial_out;
    {
        auto logits = serial_eng.forward(prompt);
        std::mt19937_64 rng(seed);
        ik2::engine::PenaltyHistory hist;
        hist.reset(sampling, prompt);
        for (int i = 0; i < limit; ++i) {
            if (i) logits = serial_eng.forward(std::span(serial_out).last(1));
            int id;
            if (sampling.temp == 0 && !sampling.penalizes()) {
                id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            } else {
                auto cands = ik2::engine::logit_candidates(logits.data(), MockNemoTarget::kVocab, sampling, hist);
                id = ik2::engine::pick_weighted(cands, sampling, rng);
            }
            serial_out.push_back(id);
            if (std::find(stops.begin(), stops.end(), id) != stops.end()) break;
            hist.push(id);
        }
    }

    // 2) Speculative SuffixDraft + EWMA SpecPace path
    nemo::SpecConfig cfg;
    cfg.enabled = true;
    cfg.min_match = 6;
    cfg.max_draft = 7;
    cfg.edit_tracking = true;
    cfg.pace.ewma_alpha = 0.35;
    cfg.pace.pause_tokens = 12;
    cfg.pace.probe_passes = 2;
    cfg.pace.min_spec_obs = 3;
    nemo::SpecController ctrl(cfg);
    ctrl.start_request(prompt, /*keep_timing=*/false);

    std::vector<int> spec_out;
    {
        auto logits = spec_eng.forward(prompt);
        std::mt19937_64 rng(seed);
        ik2::engine::PenaltyHistory hist;
        hist.reset(sampling, prompt);
        auto pick_row = [&](const float* row) -> int {
            if (sampling.temp == 0 && !sampling.penalizes())
                return int(std::max_element(row, row + MockNemoTarget::kVocab) - row);
            auto cands = ik2::engine::logit_candidates(row, MockNemoTarget::kVocab, sampling, hist);
            return ik2::engine::pick_weighted(cands, sampling, rng);
        };
        auto emit = [&](int id) -> bool {
            spec_out.push_back(id);
            ctrl.commit_token(id);
            if (std::find(stops.begin(), stops.end(), id) != stops.end()) return false;
            hist.push(id);
            return int(spec_out.size()) < limit;
        };

        if (limit > 0) {
            bool keep_going = emit(pick_row(logits.data()));
            while (keep_going && int(spec_out.size()) < limit) {
                const int anchor = spec_out.back();
                const int rem = limit - int(spec_out.size());
                const int max_draft_room = std::min(rem - 1, nemo::kMaxSuffixDraft);
                if (max_draft_room > 0) {
                    auto res = ctrl.run_verify_step(
                        anchor, max_draft_room, MockNemoTarget::kVocab,
                        [&](std::span<const int> w) { return spec_eng.verify(w); },
                        [&](int keep) { spec_eng.rollback_verify(keep); },
                        [&](int /*j*/, const float* row) { return pick_row(row); },
                        emit, fake_verify_ms);
                    if (res.proposed > 0) {
                        if (res.stopped) break;
                        continue;
                    }
                }
                logits = spec_eng.forward(std::span(spec_out).last(1));
                ctrl.record_serial(fake_serial_ms);
                keep_going = emit(pick_row(logits.data()));
            }
        }
    }

    check(spec_out == serial_out, "NemoChonk speculative output diverged from serial");
    check(spec_eng.pos == serial_eng.pos, "NemoChonk final position diverged after rollback");
    check(std::fabs(spec_eng.rec_state - serial_eng.rec_state) < 1e-12,
          "NemoChonk recurrent state diverged after rollback");
    check(spec_eng.conv_hist == serial_eng.conv_hist,
          "NemoChonk conv history diverged after rollback");
    if (expect_spec_hits) {
        check(ctrl.stats().suffix_hits > 0 && ctrl.stats().accepted > 0,
              "expected NemoChonk suffix hits and accepted drafts");
    }
    if (expect_pause) {
        check(ctrl.stats().pauses_triggered > 0 && ctrl.stats().paused_tokens > 0,
              "expected NemoChonk EWMA auto-pause on slow low-acceptance verify");
    }
}

void test_nemochonk_parity_and_pause() {
    // Prompt with repeated code structure + edit target.
    std::vector<int> prompt;
    for (int id = 10; id < 20; ++id) prompt.push_back(id);
    for (int id : {20, 21, 30, 31, 32, 20, 21}) prompt.push_back(id);
    for (int id = 40; id < 65; ++id) prompt.push_back(id);

    // Scripted continuation: copies prompt with edit [20,21]->[50,51,52], hits stop=127 near end.
    std::vector<int> scripted(prompt.size(), 0);
    for (int id = 10; id < 20; ++id) scripted.push_back(id);
    for (int id : {50, 51, 52, 30, 31, 32, 50, 51, 52}) scripted.push_back(id);
    for (int id = 40; id < 62; ++id) scripted.push_back(id);
    scripted.push_back(127);

    // Case 1: Greedy edit-aware copy with stop token.
    ik2::engine::SampleCfg greedy{};
    greedy.temp = 0.0;
    run_nemochonk_parity_case(prompt, scripted, 60, greedy, 42, {127},
                              /*serial_ms=*/10.0, /*verify_ms=*/14.0,
                              /*expect_spec_hits=*/true, /*expect_pause=*/false);

    // Case 2: Stochastic + penalties with fixed seed — exact bit-for-bit parity!
    ik2::engine::SampleCfg stoch{};
    stoch.temp = 0.85;
    stoch.top_p = 0.95;
    stoch.repetition_penalty = 1.15;
    stoch.frequency_penalty = 0.15;
    run_nemochonk_parity_case(prompt, scripted, 55, stoch, 1234567ULL, {127},
                              /*serial_ms=*/10.0, /*verify_ms=*/14.0,
                              /*expect_spec_hits=*/true, /*expect_pause=*/false);

    // Case 3: Adversarial low-acceptance (suffix matches trigger verify, then target diverges every time)
    // with verify_ms = 25 ms > serial_ms = 10 ms => must trigger auto-pause while keeping exact parity!
    std::vector<int> adv_scripted(prompt.size(), 0);
    for (int r = 0; r < 6; ++r) {
        for (int id = 10; id < 17; ++id) adv_scripted.push_back(id);
        adv_scripted.push_back(90 + r);  // immediate mismatch after 7-token match!
    }
    run_nemochonk_parity_case(prompt, adv_scripted, 48, greedy, 99, {},
                              /*serial_ms=*/10.0, /*verify_ms=*/25.0,
                              /*expect_spec_hits=*/false, /*expect_pause=*/true);
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void test_nemochonk_hybrid() {
    nemo::SpecConfig cfg;
    cfg.enabled = true;
    cfg.max_draft = 7;
    cfg.min_match = 6;
    nemo::SpecController ctrl(cfg);
    const std::vector<int> prompt{1,2,3,4,5,6,7,8,9,10,11,12,1,2,3};
    ctrl.start_request(prompt);
    const std::array<int,3> chain{4,5,6};
    std::array<int,6> tail{};
    check(ctrl.extend_mtp(chain, tail) == 4 && tail[0] == 7 && tail[3] == 10 && !tail[4],
          "hybrid proposal exceeded the configured window");
    check(ctrl.extend_mtp(chain, std::span(tail).first(1)) == 1, "hybrid proposal exceeded output budget");
    check(ctrl.suffix().tokens() == prompt, "unverified tokens leaked into the suffix index");
    ctrl.commit_token(99);
    check(ctrl.extend_mtp(chain, tail) == 0, "extended a rejected continuation");

    ctrl.config().max_draft = 15;
    ctrl.config().min_match = 8;
    const std::vector<int> source{10,11,12,13,14,15,16,20,21,30,31,32,20,21,40,41,42,43,44,45,46,47,48,49,50,51};
    ctrl.start_request(source);
    for (int id : {10,11,12,13,14,15,16,60,61,62,30,31,32}) ctrl.commit_token(id);
    std::array<int,15> copy{};
    check(ctrl.hybrid_copy(copy) == 15 && copy[0] == 60 && copy[3] == 40 && copy[14] == 51,
          "tracked edit did not use the full verification window");
    check(ctrl.hybrid_copy(std::span(copy).first(5)) == 5, "tracked edit exceeded the remaining budget");
    check(ctrl.hybrid_copy(copy, 3) == 4, "unverified neural draft triggered a wide edit copy");
}

void test_nemochonk_speculation_is_opt_in() {
    set_env("TINTERO_NEMOCHONK_SPEC", "");
    check(!nemo::SpecConfig{}.enabled && !nemo::SpecConfig::from_env().enabled,
          "NemoChonk speculation must be off by default");
    nemo::SpecController off;
    const std::vector<int> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7};
    off.start_request(prompt);
    int draft[nemo::kMaxSuffixDraft] = {};
    check(off.propose_next(4, draft) == 0, "disabled NemoChonk speculation proposed a draft");
    set_env("TINTERO_NEMOCHONK_SPEC", "1");
    nemo::SpecController on;
    on.start_request(prompt);
    check(on.propose_next(4, draft) > 0 && draft[0] == 8, "TINTERO_NEMOCHONK_SPEC=1 did not enable speculation");
    set_env("TINTERO_NEMOCHONK_SPEC", "0");
    check(!nemo::SpecConfig::from_env().enabled, "TINTERO_NEMOCHONK_SPEC=0 did not disable speculation");
    set_env("TINTERO_NEMOCHONK_SPEC", "");
}

void test_telemetry_serialization() {
    tintero::SpecPaceConfig cfg;
    cfg.pause_tokens = 2;
    cfg.probe_passes = 1;
    cfg.min_spec_obs = 1;
    tintero::SpecPace pace(cfg);
    pace.observe_serial(10.0);
    pace.observe_serial(10.0);
    pace.observe_spec(4, 0, 20.0, nullptr, /*from_suffix=*/true);
    pace.observe_serial(10.0);
    pace.observe_serial(10.0);
    pace.observe_spec(4, 3, 12.0, nullptr, /*from_suffix=*/true);

    std::FILE* f = std::tmpfile();
    check(f != nullptr, "tmpfile failed");
    tintero::write_spec_pace_metrics(f, "nemochonk", "serve", pace);
    std::rewind(f);
    char buf[1024] = {};
    check(std::fgets(buf, sizeof(buf), f) != nullptr, "missing SPEC_PACE output");
    std::fclose(f);
    const std::string line(buf);
    check(line.rfind("SPEC_PACE {", 0) == 0, "missing SPEC_PACE prefix");
    check(line.find("\"engine\":\"nemochonk\"") != std::string::npos, "missing engine field");
    check(line.find("\"pauses\":1") != std::string::npos, "missing pauses count");
    check(line.find("\"paused_tokens\":2") != std::string::npos, "missing paused_tokens count");
    check(line.find("\"probes_succeeded\":1") != std::string::npos, "missing probes_succeeded count");
    check(line.find("\"suffix_hits\":2") != std::string::npos, "missing suffix_hits count");
}

}  // namespace

int main() {
    test_ewma_convergence_and_outliers();
    test_autopause_trigger_and_recovery();
    test_pause_follows_the_machine();
    test_trust_calibration_and_trimming();
    test_suffix_draft_edits_and_exact_rollback();
    test_inkling_spec_ctl_integration();
    test_nemochonk_parity_and_pause();
    test_nemochonk_hybrid();
    test_nemochonk_speculation_is_opt_in();
    test_telemetry_serialization();
    std::printf("spec_pace_test: all checks passed\n");
    return 0;
}
