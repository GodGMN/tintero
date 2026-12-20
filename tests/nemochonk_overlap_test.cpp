#include "../src/nemochonk/mtp_overlap.hpp"

using namespace nemo;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected MTP overlap decision");
}

int main() {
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
