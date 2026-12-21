#include "ik2_spec_policy.hpp"
#include <cstdio>

using ik2::engine::SpecCtl;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main() {
    SpecCtl a, b;
    a.deterministic = b.deterministic = true;
    a.probe = b.probe = 2;
    float high[7] = {.99f,.98f,.97f,.96f,.95f,.94f,.93f};
    float low[7] = {.05f,.04f,.03f,.02f,.01f,.01f,.01f};
    const int initial = a.choose(8);
    const double prior = a.cost(4);
    check(a.choose_window(high, 7, 8) > a.choose_window(low, 7, 8), "confidence did not change width");
    bool saw_plain = false, saw_wide = false;
    for (int i = 0; i < 160; ++i) {
        int n = a.choose(8);
        check(n == b.choose(8), "elapsed time affected chosen width");
        check(a.choose_window(high, 7, 8, true) == b.choose_window(high, 7, 8, true), "stochastic widths differ");
        a.observe_draft_time(.001);
        b.observe_draft_time(.025);
        if (n == 1) {
            saw_plain = true;
            a.took_plain(.001);
            b.took_plain(.035);
        } else {
            const int accepted = i < 60 ? 0 : n - 1;
            saw_wide |= i > 100 && n > 2;
            a.took_spec(n, accepted, .002, high);
            b.took_spec(n, accepted, .075, high, false, 0, false, true);
        }
    }
    check(saw_plain && saw_wide, "policy did not adapt to rejection and recovery");
    check(a.cost(4) == prior && b.cost(4) == prior && a.c_plain == b.c_plain &&
          a.verify_cost(4) == b.verify_cost(4), "cost priors changed");
    a.took_spec(4, 3, .01, nullptr, true, 12);
    a.reset_request();
    SpecCtl fresh;
    fresh.deterministic = true;
    check(a.choose(8) == initial && a.chance_rate(high[0]) == fresh.chance_rate(high[0]) &&
          a.lookup_rate(12) == fresh.lookup_rate(12), "history crossed requests");
    check(a.choose(1) == 1 && a.choose(2) <= 2, "exceeded remaining budget");
    a.adapt = false;
    check(a.choose(8) == a.wmax, "fixed width override lost");
    b.deterministic = false;
    b.took_plain(.001);
    check(b.c_plain != a.c_plain, "legacy timing feedback disabled");

    // A single elapsed sample covers every active slot, including mixed
    // outcomes. Captures may update acceptance, never the steady-state cost.
    SpecCtl shared;
    shared.deterministic = false;
    shared.wmax = 7;
    shared.probe = 2;
    shared.decay = 0.85;
    const double initial_plain = shared.c_plain;
    shared.took_batch(4, 5, 2, .035, true);
    check(shared.S == 4 * shared.decay + 5 && shared.F == shared.decay + 2, "wrong batch evidence");
    check(shared.round_ == 0, "capture changed speculative cost");
    shared.took_batch(4, 0, 4, .035, false);
    check(shared.round_ == 1, "shared time counted once per slot");
    check(shared.choose(7) == 1, "poor batch should fall back to plain");
    shared.took_batch(1, 0, 0, .03, true);
    check(shared.c_plain == initial_plain && shared.choose(7) == 1, "plain capture changed cost or probe");
    shared.took_batch(1, 0, 0, .012, false);
    check(shared.c_plain != initial_plain && shared.choose(3) == 3, "probe should respect context room");
    for (int i = 0; i < 10; ++i) shared.took_batch(4, 12, 0, .010, false);
    check(shared.choose(7) > 1 && shared.plain_run == 0, "batch failed to recover");
    shared.adapt = false;
    check(shared.choose(16) == 7 && shared.choose(1) == 1, "fixed batch exceeded budget");

    // Verify 16-token window policy support and monotonic cost priors.
    static_assert(ik2::engine::kBlockMax == 16);
    for (int t = 2; t <= ik2::engine::kBlockMax; ++t)
        check(SpecCtl::shape_prior(t) > SpecCtl::shape_prior(t - 1), "shape_prior must increase");
    SpecCtl wide;
    wide.deterministic = true;
    wide.wmax = ik2::engine::kBlockMax;
    float high15[15];
    float drop8[15];
    for (int i = 0; i < 15; ++i) {
        high15[i] = 0.99f;
        drop8[i] = i < 7 ? 0.99f : 0.05f;
    }
    check(wide.choose_window(high15, 15, 16) > 8, "high-confidence 15-draft window should exceed 8");
    check(wide.choose_window(drop8, 15, 16) <= 8, "low-confidence tail should trim window to <= 8");
    wide.took_spec(16, 15, .02, high15);
    check(wide.hist[15] == 1 && wide.accepted == 15 && wide.drafted == 15, "16-token stats accounting failed");
    wide.adapt = false;
    check(wide.choose(16) == 16, "fixed width 16 override failed");
}
