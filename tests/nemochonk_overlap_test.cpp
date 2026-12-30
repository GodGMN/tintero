#include "../src/nemochonk/mtp_overlap.hpp"

using namespace nemo;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected MTP decision");
}

static void selection_test() {
    using Action = MtpSelection::Action;
    MtpSelection fixed(parse_draft_policy("always"));
    for (int i = 0; i < 32; ++i) {
        check(fixed.next(100) == Action::draft);
        check(!fixed.observe(0, 3, 65536));
    }
    bool threw = false;
    try { parse_draft_policy("invalid"); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw);

    // Exactly half of the drafts pass the short-context threshold.
    // At long context the same sample pauses, even with partial hits.
    for (int pos : {16384, 16385}) {
        MtpSelection policy(parse_draft_policy("auto"));
        for (int i = 1; i <= 8; ++i)
            check(policy.observe(1, 2, pos) == (i == 8 && pos > 16384));
        if (pos == 16384) {
            for (int i = 1; i <= 16; ++i)
                check(policy.observe(1, 3, pos) == (i == 16));
        }
        for (int i = 32; i; --i) check(policy.next(i+9) == Action::retain_state);
        check(policy.next(9) == Action::draft);
        for (int i = 0; i < 8; ++i) check(!policy.observe(i < 5, 1, 65536));
        check(policy.pauses == 1 && policy.retries == 1 && policy.skipped == 32);
    }

    MtpSelection misses(DraftPolicy::adaptive);
    for (int gap : {32, 64, 128, 128}) {
        for (int i = 0; i < 4; ++i) check(misses.observe(0, 1, 512) == (i == 3));
        for (int i = 0; i < gap; ++i) check(misses.next(512-i) == Action::retain_state);
        check(misses.next(256) == Action::draft);
    }
    for (int i = 0; i < 8; ++i) check(!misses.observe(1, 1, 512));
    for (int i = 0; i < 16; ++i) check(misses.observe(0, 1, 512) == (i == 15));
    // A good sample resets backoff. A short tail never asks for states.
    for (int i = 32+8; i >= 2; --i) check(misses.next(i) == Action::target);
    check(misses.retries == 4);
    MtpSelection productive(DraftPolicy::adaptive);
    for (int i = 0; i < 8; ++i) check(!productive.observe(1, 1, 65536));
    for (int hits : {9, 10, 9}) {
        for (int i = 0; i < 16; ++i) productive.observe(i < hits, 1, 65536);
        check(productive.pauses == 0);
    }
    for (int i = 0; i < 16; ++i) check(productive.observe(i < 9, 1, 65536) == (i == 15));
    MtpSelection replay(DraftPolicy::adaptive);
    check(replay.next(32) == Action::draft);
}

int main() {
    selection_test();
    for (auto flag : {"0", "1"}) {
        MtpOverlap fixed(parse_overlap(flag));
        for (int i = 0; i < 24; ++i) {
            check(fixed.launch(4090+i, 12, 3) == (flag[0] == '1'));
            fixed.observe(i < 12, false, i >= 12);
        }
    }
    bool threw = false;
    try { parse_overlap("2"); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw);

    MtpOverlap policy(parse_overlap("auto"));
    for (int i = 0; i < 5; ++i) {
        check(policy.launch(32+i*4, 192, 3));
        policy.observe(true, false, true); // Accepted drafts, wrong next anchor.
    }
    policy.observe(false, false, false); // No second reply on a reused window.
    check(policy.launch(52, 128, 3));
    policy.observe(true, true, true);
    for (int i = 0; i < 6; ++i) {
        check(policy.launch(56+i, 128, 1));
        policy.observe(true, false, false);
    }
    for (bool full : {true, false, true, true}) {
        check(!policy.launch(80, 64, 1));
        policy.observe(false, false, full);
    }
    check(policy.launch(4096, 12, 1));
    policy.observe(true, true, true);
    check(policy.launch(4098, 10, 1)); // Productive across the graph boundary.

    // A replay starts without evidence from the previous request.
    for (int depth : {1, 2, 3}) {
        MtpOverlap fresh(OverlapMode::adaptive);
        int budget = 16 * (depth + 1);
        check(fresh.launch(4096, budget-1, depth));
        check(!fresh.launch(4097, budget-1, depth));
        check(fresh.launch(6144, budget, depth));
        fresh.observe(true, true, true);
        check(fresh.launch(6148, budget-4, depth));
        for (int i = 0; i < 6; ++i) fresh.observe(true, false, false);
        check(!fresh.launch(6160, budget, depth));
        fresh.observe(false, false, true);
        fresh.observe(false, false, true);
        check(!fresh.launch(6164, budget-1, depth));
    }
}
