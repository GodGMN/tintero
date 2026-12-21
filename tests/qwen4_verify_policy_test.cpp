#include "../src/qwen4/verify_policy.hpp"

using qwen4::strict_draft_verification;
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

int main() {}
