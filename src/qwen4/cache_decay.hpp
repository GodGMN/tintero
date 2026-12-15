#pragma once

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

} // namespace qwen4
