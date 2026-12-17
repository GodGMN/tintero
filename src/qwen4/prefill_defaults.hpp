#pragma once

#include <cstddef>

namespace qwen4 {

struct PrefillDefaults {
    int chunk;
    int window;
    int reserve_mib;
};

constexpr PrefillDefaults prefill_defaults(std::size_t free_mib, std::size_t total_mib,
                                           bool desktop_35b, bool windows_wddm = false) {
    // Smaller windows limit transient storage when only one expert layer fits.
    // Extra headroom below 4800 MiB can prevent that layer from loading.
    if (desktop_35b && total_mib && free_mib < 6400)
        return {256, 1024, free_mib >= 4800 ? 832 : 640};
    // On Windows WDDM, NVIDIA begins paging allocations to shared system RAM
    // once free VRAM falls near ~600 MiB. Leave 1 GiB headroom on 16 GB+ cards
    // so long-context decode stays in VRAM instead of spilling over PCIe.
    const int reserve_mib = (windows_wddm && total_mib >= 14 * 1024 && free_mib >= 10 * 1024) ? 1024 : 640;
    return {total_mib >= 60 * 1024 ? 2048 : 1024, 8192, reserve_mib};
}

struct PrefillPlan {
    int chunk;
    bool split;
};

// An explicit split request retains the original opt-in on compatible
// shapes. Never promote a smaller user chunk or pair an automatic 2048
// chunk with an explicit request for unsplit arithmetic.
constexpr PrefillPlan prefill_plan(int chunk, bool explicit_chunk, int split_override,
                                   bool compatible, bool automatic) {
    if (!compatible || split_override == 0) return {chunk, false};
    if (automatic && !explicit_chunk) chunk = 2048;
    return {chunk, chunk == 2048 && (automatic || split_override > 0)};
}

// Full 2048-token windows can share MoE work. Keep an incomplete final
// window on the original 1024 + remainder schedule, including small tails.
constexpr int prefill_window_rows(int window, int remaining, bool split_prompt_gemm) {
    if (split_prompt_gemm && window == 2048 && remaining > 1024 && remaining < 2048) return 1024;
    return remaining < window ? remaining : window;
}

constexpr std::size_t elastic_kv_min_free_bytes(std::size_t headroom_bytes,
                                                bool windows_wddm,
                                                bool explicit_reserve) {
    if (windows_wddm || explicit_reserve) return headroom_bytes;
    const std::size_t half = headroom_bytes / 2;
    const std::size_t cap = std::size_t(256) << 20;
    return half < cap ? half : cap;
}

constexpr std::size_t elastic_pool_keep_free_bytes(std::size_t headroom_bytes,
                                                   bool windows_wddm,
                                                   bool explicit_reserve) {
    if (windows_wddm || explicit_reserve) return headroom_bytes;
    const std::size_t cap = std::size_t(512) << 20;
    return headroom_bytes < cap ? headroom_bytes : cap;
}

} // namespace qwen4
