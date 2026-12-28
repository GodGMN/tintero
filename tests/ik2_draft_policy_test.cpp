#include "../src/ik2/ik2_draft_policy.h"

#include <cassert>
#include <initializer_list>

static void window(DraftPolicy& policy, int accepted) {
    for (int i = 0; i < 6; ++i) {
        assert(!policy.skip());
        policy.observe(accepted);
    }
}

int main() {
    DraftPolicy policy;
    window(policy, 1);
    window(policy, 2);
    for (int pause : {12, 24, 48, 48}) {
        window(policy, 0);
        for (int i = 0; i < pause; ++i) assert(policy.skip());
    }
    assert(policy.skipped() == 132);
    window(policy, 3);
    for (int n : {0, 0, 2, 1, 0, 2}) policy.observe(n);
    for (int i = 0; i < 12; ++i) assert(policy.skip());
    assert(!policy.skip());
    assert(policy.skipped() == 144);
}
