#pragma once

#include "ik2_expert_cache_policy.hpp"

#include <array>
#include <charconv>
#include <numeric>
#include <ostream>
#include <string_view>

namespace ik2 {

inline constexpr int kExpertWarmupTail = 32;
inline constexpr std::array<int, 2> kExpertTraceWindows = {8, 24};
inline constexpr char kExpertTraceFormat[] = "IK2_EXPERT_CACHE_V1";

inline bool parse_expert_budget(std::string_view text, uint64_t& bytes) {
    constexpr uint64_t mib = 1 << 20;
    uint64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value > UINT64_MAX / mib)
        return false;
    bytes = value * mib;
    return true;
}

struct ExpertWarmupCopy {
    int index, slot;
};

inline std::vector<ExpertWarmupCopy> plan_expert_warmup(const ExpertCachePolicy& cache,
                                                       const std::vector<unsigned>& tail,
                                                       const std::vector<size_t>& copy_bytes,
                                                       uint64_t budget) {
    if (!budget) return {};
    std::vector<int> candidates;
    for (size_t idx = 0; idx < tail.size(); ++idx)
        if (tail[idx] && cache.loc[idx] < 0) candidates.push_back(int(idx));
    std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
        return tail[a] == tail[b] ? a < b : tail[a] > tail[b];
    });

    std::vector<std::vector<int>> available(cache.pools.size());
    std::vector<size_t> next(cache.pools.size(), 0);
    for (size_t p = 0; p < cache.pools.size(); ++p) {
        const auto& pool = cache.pools[p];
        auto& slots = available[p];
        for (int s = pool.free_head; s >= 0; s = pool.next[s]) slots.push_back(s);
        const size_t free = slots.size();
        for (int s = pool.prob_head; s >= 0; s = pool.next[s])
            if (pool.freq[s] == 0 && pool.used[s] <= cache.tick && pool.sseq[s] == 0) slots.push_back(s);
        std::stable_sort(slots.begin() + free, slots.end(),
                         [&](int a, int b) { return tail[pool.owner[a]] < tail[pool.owner[b]]; });
    }

    std::vector<ExpertWarmupCopy> copies;
    for (int idx : candidates) {
        const int layer = idx / cache.E;
        const int p = cache.layer_pool[layer];
        if (p < 0 || copy_bytes[layer] > budget || next[p] == available[p].size()) continue;
        const int slot = available[p][next[p]];
        const int old = cache.pools[p].owner[slot];
        if (old >= 0 && tail[old] >= tail[idx]) continue;
        ++next[p];
        budget -= copy_bytes[layer];
        copies.push_back({idx, slot});
    }
    return copies;
}

inline bool install_expert_warmup(ExpertCachePolicy& cache, ExpertCachePolicy::Pool& pool, ExpertWarmupCopy copy) {
    // The plan consumes each pool's free list in order before selecting victims.
    if (pool.owner[copy.slot] < 0)
        pool.free_head = pool.next[copy.slot];
    else
        cache.unlink(pool, copy.slot);
    return cache.insert(pool, copy.slot, copy.index, cache.tick, false);
}

struct ExpertTraceWindow {
    int steps = 0;
    std::vector<unsigned> counts;  // [visit][expert]
};

struct ExpertCacheTrace {
    ExpertCachePolicy initial;
    int picks = 0;
    std::vector<int> visits;       // visit -> physical layer
    std::vector<size_t> copy_bytes;
    std::vector<unsigned> tail;    // [layer][expert]
    std::array<ExpertTraceWindow, kExpertTraceWindows.size()> decode;
};

inline bool write_expert_cache_trace(std::ostream& out, const ExpertCacheTrace& trace) {
    const auto& cache = trace.initial;
    out << kExpertTraceFormat << '\n';
    out << cache.E << ' ' << cache.layer_pool.size() << ' ' << trace.visits.size() << ' ' << trace.picks
        << ' ' << cache.pools.size() << '\n';
    for (size_t l = 0; l < cache.layer_pool.size(); ++l) out << cache.layer_pool[l] << ' ' << trace.copy_bytes[l] << '\n';
    for (int l : trace.visits) out << l << ' ';
    out << '\n';
    for (const auto& pool : cache.pools) {
        out << pool.n_slots << ' ' << pool.slot_bytes << ' ' << pool.prob_cap << ' ' << pool.ghost_seq
            << ' ' << pool.prob_sz << ' ' << pool.main_sz << '\n';
        for (int head : {pool.prob_head, pool.main_head})
            for (int s = head; s >= 0; s = pool.next[s]) out << pool.owner[s] << ' ' << unsigned(pool.freq[s]) << '\n';
    }
    for (uint64_t stamp : cache.ghost_at) out << stamp << ' ';
    out << '\n';
    for (unsigned count : trace.tail) out << count << ' ';
    out << '\n';
    for (const auto& window : trace.decode) {
        if (window.steps < 2) {
            out << "0\n";
            continue;
        }
        out << window.steps << '\n';
        for (unsigned count : window.counts) out << count << ' ';
        out << '\n';
    }
    return bool(out);
}

}  // namespace ik2
