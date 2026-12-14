#pragma once

#include <cstddef>

namespace qwen4 {

struct PrefillDefaults {
    int chunk;
    int window;
    int reserve_mib;
};

constexpr PrefillDefaults prefill_defaults(std::size_t free_mib, std::size_t total_mib,
                                           bool desktop_35b) {
    // Smaller windows limit transient storage when only one expert layer fits.
    // Extra headroom below 4800 MiB can prevent that layer from loading.
    if (desktop_35b && total_mib && free_mib < 6400)
        return {256, 1024, free_mib >= 4800 ? 832 : 640};
    return {total_mib >= 60 * 1024 ? 2048 : 1024, 8192, 640};
}

} // namespace qwen4
