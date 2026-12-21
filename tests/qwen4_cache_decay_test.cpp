#include "../src/qwen4/cache_decay.hpp"

using qwen4::cache_decay_interval;
using qwen4::default_selective_admit;
using qwen4::seeded_resident_usage;
using qwen4::should_admit_vram;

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

// Selective EMA admission invariants:
static_assert(default_selective_admit(0.35).decay > 0.95f && default_selective_admit(0.35).decay < 0.97f);
static_assert(default_selective_admit(0.54).decay > 0.95f && default_selective_admit(0.54).decay < 0.97f);
static_assert(default_selective_admit(0.80).decay > 0.89f && default_selective_admit(0.80).decay < 0.91f);
static_assert(seeded_resident_usage(0, 100) == 1.5f);
static_assert(seeded_resident_usage(99, 100) == 0.5f);
static_assert(seeded_resident_usage(0, 1) == 1.5f);
// 1-shot cold miss (usage 1.0) must NOT evict a proven hot resident (usage >= 0.80).
static_assert(!should_admit_vram(1.0f, 0.80f, 0.5f, 0.25f));
static_assert(!should_admit_vram(1.0f, 1.50f, 0.5f, 0.25f));
// 1-shot miss DOES evict cold prefill rows (0.0) or cold idle tail (<= 0.75).
static_assert(should_admit_vram(1.0f, 0.0f, 0.5f, 0.25f));
static_assert(should_admit_vram(1.0f, 0.5f, 0.5f, 0.25f));
// 2nd sighting (usage >= 1.96) DOES evict even a top-seeded idle resident (usage 1.5).
static_assert(should_admit_vram(1.96f, 1.5f, 0.5f, 0.25f));
// Below fetch_min (e.g. decayed residual) is never admitted even against 0.0.
static_assert(!should_admit_vram(0.49f, 0.0f, 0.5f, 0.25f));

int main() {}
