#include "../src/qwen4/prefill_defaults.hpp"

using qwen4::prefill_defaults;

static_assert(prefill_defaults(4719, 12282, true).chunk == 256);
static_assert(prefill_defaults(4799, 12282, true).reserve_mib == 640);
static_assert(prefill_defaults(4800, 12282, true).reserve_mib == 832);
static_assert(prefill_defaults(4931, 12282, true).window == 1024);
static_assert(prefill_defaults(6399, 12282, true).chunk == 256);
static_assert(prefill_defaults(6400, 12282, true).window == 8192);
static_assert(prefill_defaults(6400, 12282, true).reserve_mib == 640);
static_assert(prefill_defaults(0, 0, true).chunk == 1024);
static_assert(prefill_defaults(4719, 12282, false).chunk == 1024);
static_assert(prefill_defaults(70000, 80000, true).chunk == 2048);

int main() {}
