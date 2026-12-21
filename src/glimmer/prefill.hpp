#pragma once

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace glimmer {

constexpr int default_prefill = 128;
constexpr int max_splits = 256;

struct PrefillConfig {
    int rows;
    bool global_flash, local_flash;
};

inline PrefillConfig prefill_config(bool gfx1201, bool packed, int context, const char* size,
                                    const char* global, const char* local) {
    if (!gfx1201) return {default_prefill, false, false};
    const auto enabled = [packed](const char* value) {
        return value ? std::string_view(value) == "1" : packed;
    };
    // Long contexts already reserve a large global attention workspace.
    int rows = packed && context <= 65536 ? 256 : default_prefill;
    if (packed && size) {
        const std::string_view s(size);
        if (s == "128") rows = 128;
        else if (s == "256") rows = 256;
        else if (s == "512") rows = 512;
        else if (s == "1024") rows = 1024;
        else throw std::runtime_error("TINTERO_GLIMMER_PREFILL expects 128, 256, 512 or 1024");
    }
    return {rows, enabled(global), enabled(local)};
}

// Round up to stable launch shapes for graph replay.
inline int attention_splits(int pos, int n) {
    if (pos < 1024) return 0;
    int splits = 16;
    while (splits < max_splits && (splits * n < 2048 || splits * 512 < pos)) splits *= 2;
    return splits;
}

inline int attention_workspace_tiles(PrefillConfig config, int context) {
    const int local = config.local_flash ? 16 * config.rows : 0;
    if (!config.global_flash || context <= 1024) return local;
    // The short-tail occupancy rule rounds n * splits up to at most 4096.
    return std::max({local, 4096, config.rows * attention_splits(context, config.rows)});
}

} // namespace glimmer
