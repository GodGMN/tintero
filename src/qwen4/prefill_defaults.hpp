#pragma once

#include <cstddef>

namespace qwen4 {

// RDNA 3 (gfx1100 / gfx1151) can opt into 4096-token chunks. The gfx1201 recent-KV ring
// reserves room for the standard limit while writing a whole chunk.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int prefill_chunk_limit(bool wide) { return wide ? 4096 : 2048; }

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

// Low-VRAM fallbacks for the fixed reserve, tried in order until the dense
// weights and the smallest expert cache fit. Step 0 is the configuration as
// given. Step 1 shrinks the prompt buffers, overriding
// TINTERO_QWEN4_PREFILL_CHUNK / _WINDOW. Step 2 also cuts the free-VRAM
// headroom unless `keep_headroom` (an explicit
// TINTERO_QWEN4_VRAM_RESERVE_MIB, or WDDM): that lets the model load, but a
// long prompt can still run out of memory.
struct ReserveStep {
    int chunk;
    int window;
    std::size_t headroom;
};

constexpr int kReserveSteps = 3;

constexpr ReserveStep reserve_step(int step, int chunk, int window, std::size_t headroom,
                                   bool keep_headroom) {
    if (step >= 1) {
        if (chunk > 256) chunk = 256;
        if (window > 1024) window = 1024;
    }
    if (step >= 2 && !keep_headroom && headroom > (std::size_t(256) << 20)) headroom = std::size_t(256) << 20;
    return {chunk, window, headroom};
}

// Room the expert cache needs above one layer of experts so a long prompt can
// take its scratch back from it. The elastic reserve leaves that scratch out,
// and the headroom covers part of it. Zero without elastic VMM, where the
// reserve holds all of it. Measured on a T4 with the IQ3_XXS preset: at 256
// tokens per chunk and a 1,024-token window, 813 MiB of cache above one layer
// plus headroom read a 20K-token prompt and 613 MiB ran out of memory.
constexpr std::size_t prefill_borrow_bytes(int chunk, std::size_t window_bytes, std::size_t headroom,
                                           bool elastic) {
    if (!elastic) return 0;
    const std::size_t peak = (std::size_t(700) << 20) + std::size_t(chunk) * (std::size_t(290) << 10) + window_bytes;
    return peak > headroom ? peak - headroom : 0;
}

// Whether `reserve` leaves room for `need`.
constexpr bool reserve_fits(std::size_t free_bytes, std::size_t reserve, std::size_t need) {
    return free_bytes >= reserve && free_bytes - reserve >= need;
}

// First step whose reserve leaves room for `need[step]`; the last step when none does.
constexpr int pick_reserve_step(std::size_t free_bytes, const std::size_t* reserve,
                                const std::size_t* need, int steps) {
    for (int i = 0; i < steps; ++i) {
        if (reserve_fits(free_bytes, reserve[i], need[i])) return i;
    }
    return steps - 1;
}

// Largest populated context in [mapped_ctx, max_ctx] whose extra KV bytes fit inside
// free VRAM plus reclaimable expert-cache pools after keeping `min_free_bytes`.
template <class ShortBytes>
constexpr int estimate_elastic_kv_ctx(int mapped_ctx, int max_ctx, std::size_t free_bytes,
                                      std::size_t shrinkable_bytes, std::size_t min_free_bytes,
                                      ShortBytes kv_short_bytes) {
    if (mapped_ctx >= max_ctx) return max_ctx;
    const std::size_t avail = free_bytes + shrinkable_bytes;
    const std::size_t budget = avail > min_free_bytes ? avail - min_free_bytes : 0;
    int lo = mapped_ctx;
    int hi = max_ctx;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (kv_short_bytes(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

} // namespace qwen4
