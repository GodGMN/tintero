#pragma once

#include <cstddef>

namespace qwen4 {

// Keep the legacy switch as the fallback for absent or invalid overrides.
constexpr int cache_decay_interval(const char* value, bool fast) {
    const int fallback = fast ? 8 : 64;
    if (!value) return fallback;
    int interval = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') return fallback;
        interval = interval * 10 + (*value - '0');
        if (interval > 256) return fallback;
    }
    return interval > 0 ? interval : fallback;
}

// Smooth EMA usage decay + selective PCIe admission policy for offloaded expert caches.
struct SelectiveAdmitParams {
    float decay = 0.96f;        // multiplicative usage decay applied every `decay_every` decode rounds
    int decay_every = 2;        // decode rounds between EMA decay passes
    float fetch_min = 0.5f;     // minimum decayed usage required to admit a PCIe miss into VRAM
    float fetch_margin = 0.25f; // minimum usage advantage over the coldest resident victim to evict
    float seed_lo = 0.5f;       // initial usage assigned to the coldest profile-seeded resident
    float seed_hi = 1.5f;       // initial usage assigned to the hottest profile-seeded resident
};

constexpr SelectiveAdmitParams default_selective_admit(double coverage_frac) {
    SelectiveAdmitParams p{};
    // Under mid/low VRAM coverage (<= 65%, e.g. 12 GB cards), keep a longer EMA tail (0.96)
    // so hot domain experts survive bursty speculative rounds; above 65%, adapt slightly faster.
    p.decay = (coverage_frac > 0.65) ? 0.90f : 0.96f;
    return p;
}

constexpr float seeded_resident_usage(std::size_t rank, std::size_t total_seeded,
                                      float seed_lo = 0.5f, float seed_hi = 1.5f) {
    if (total_seeded <= 1) return seed_hi;
    const float frac = static_cast<float>(rank) / static_cast<float>(total_seeded - 1);
    const float clamped = frac < 0.0f ? 0.0f : (frac > 1.0f ? 1.0f : frac);
    return seed_hi - (seed_hi - seed_lo) * clamped;
}

constexpr bool should_admit_vram(float cand_usage, float victim_usage,
                                 float fetch_min, float fetch_margin) {
    return cand_usage >= fetch_min && cand_usage >= victim_usage + fetch_margin;
}

} // namespace qwen4
