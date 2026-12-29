#pragma once

#include <cstdlib>
#include <string>
#include <string_view>

namespace tintero::prefix_identity {

// A process-wide compatibility label for a private disk cache. It never
// grants access to the cache and does not change the in-memory prefix key.
inline std::string_view scope() {
    const char* value = std::getenv("TINTERO_PREFIX_SCOPE");
    return value ? value : "";
}

inline bool scoped_disk() {
    const char* path = std::getenv("TINTERO_PREFIX_PERSIST_DIR");
    return path && *path && !scope().empty();
}

inline void append_math(std::string& config) {
    for (const char* key : {"ROCBLAS_USE_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT_BATCHED",
                            "ROCBLAS_DEFAULT_ATOMICS_MODE", "HIPBLASLT_TUNING_OVERRIDE_FILE",
                            "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE"}) {
        if (const char* value = std::getenv(key)) {
            config += '\0';
            config += key;
            config += '=';
            config += value;
        }
    }
}

inline void append_scope(std::string& config) {
    const auto tag = scope();
    if (tag.empty()) return;
    config += '\0';
    config += "TINTERO_PREFIX_SCOPE=";
    config += tag;
    append_math(config);
}

inline std::string cuda_device(const char* name, int major, int minor) {
    if (!*name || major <= 0) return {};
    return "cuda/sm" + std::to_string(major) + "." + std::to_string(minor) + "/" + name;
}

} // namespace tintero::prefix_identity
