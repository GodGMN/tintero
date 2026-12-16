#include "../src/qwen4/cache_decay.hpp"

using qwen4::cache_decay_interval;

static_assert(cache_decay_interval(nullptr, false) == 64);
static_assert(cache_decay_interval(nullptr, true) == 8);
static_assert(cache_decay_interval("", false) == 64);
static_assert(cache_decay_interval("0", true) == 8);
static_assert(cache_decay_interval("-1", false) == 64);
static_assert(cache_decay_interval("1", false) == 1);
static_assert(cache_decay_interval("12", true) == 12);
static_assert(cache_decay_interval("12x", true) == 8);
static_assert(cache_decay_interval("256", false) == 256);
static_assert(cache_decay_interval("257", false) == 64);
static_assert(cache_decay_interval("99999999999999999999", true) == 8);

int main() {}
