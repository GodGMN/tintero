#include "../src/qwen4/verify_policy.hpp"

#include "../src/qwen4/mtp_depth.hpp"
#include <cstdio>
#include <cstring>

using qwen4::grouped_verification_blocker;
using qwen4::resident_mtp_graph_requested;
using qwen4::split_fast_group;
using qwen4::strict_draft_verification;

static_assert(resident_mtp_graph_requested("gfx1151", 1, 1));
static_assert(resident_mtp_graph_requested("gfx1151:xnack-", 1, 1));
static_assert(!resident_mtp_graph_requested("gfx1151", 1, -1));
static_assert(!resident_mtp_graph_requested("gfx1151", 1, 0));
static_assert(!resident_mtp_graph_requested("gfx1151", 2, 1));
static_assert(!resident_mtp_graph_requested("gfx11510", 1, 1));
static_assert(!resident_mtp_graph_requested("gfx1201", 1, 1));

static_assert(strict_draft_verification(true, 1, nullptr));
static_assert(strict_draft_verification(true, 2, ""));
static_assert(!strict_draft_verification(true, 1, "0"));
static_assert(!strict_draft_verification(true, 2, "0"));
static_assert(strict_draft_verification(true, 2, "1"));
static_assert(strict_draft_verification(true, 3, "0"));
static_assert(strict_draft_verification(true, 4, "0"));
static_assert(!strict_draft_verification(false, 4, nullptr));
static_assert(!strict_draft_verification(false, 4, "0"));
static_assert(strict_draft_verification(false, 4, "1"));

// Three or more rows never share the generic fast kernels. Grouped kernels and target-only rows can.
static_assert(split_fast_group(true, 3, false));
static_assert(!split_fast_group(true, 2, false));
static_assert(!split_fast_group(true, 4, true));
static_assert(!split_fast_group(false, 4, false));

namespace {

int failures = 0;

// `expected` is a fragment of the reason, or null when grouped verification must be selected.
void check(const char* name, const char* reason, const char* expected) {
    const bool ok = expected ? reason && std::strstr(reason, expected) : reason == nullptr;
    if (ok) return;
    std::printf("FAIL %s: got \"%s\"\n", name, reason ? reason : "grouped");
    ++failures;
}

}  // namespace

int main() {
    qwen4::MtpDepth depth(3), single(1);
    auto window = [&](int accepted, double ms, int expected) {
        for (int i = 0; i < 8; ++i) {
            depth.observe(accepted, ms);
            single.observe(0, ms);
        }
        if (depth.depth() != expected || single.depth() != 1) ++failures;
    };
    window(0, 10, 2);
    window(0, 7, 2);
    window(0, 7, 1);
    window(0, 6.9, 2);  // Too small a gain to switch.
    window(0, 7, 3);
    window(2, 12, 3);  // More expensive round, cheaper tokens.

    const char* const other_gpu = "needs gfx1201";
    for (int slots = 2; slots <= 4; ++slots) {
        check("unset", grouped_verification_blocker(true, slots, nullptr, nullptr), nullptr);
        check("empty", grouped_verification_blocker(true, slots, "", nullptr), nullptr);
        check("fast", grouped_verification_blocker(true, slots, "0", nullptr), nullptr);
        check("explicit exact", grouped_verification_blocker(true, slots, "1", nullptr), "VERIFY_DECODE_MATH");
        check("other GPU", grouped_verification_blocker(true, slots, nullptr, other_gpu), other_gpu);
    }
    for (int slots : {0, 1, 5, 32})
        check("slot count", grouped_verification_blocker(true, slots, nullptr, nullptr), "slots");
    check("no MTP", grouped_verification_blocker(false, 4, nullptr, nullptr), "MTP");
    // The user's own setting is named before a hardware limit.
    check("precedence", grouped_verification_blocker(true, 4, "1", other_gpu), "VERIFY_DECODE_MATH");
    if (!failures) std::puts("qwen4 verify policy: all checks passed");
    return failures != 0;
}
