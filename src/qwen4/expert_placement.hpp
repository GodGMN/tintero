#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

namespace qwen4 {

// A remote layer costs one round trip per step regardless of the size of its experts.
// Prefer large layers, then try smaller ones with the remaining space.
inline std::vector<bool> place_remote_experts(std::span<const size_t> bytes, size_t budget) {
    std::vector<size_t> order(bytes.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return bytes[a] > bytes[b]; });
    std::vector<bool> remote(bytes.size());
    for (size_t layer : order) {
        if (!bytes[layer] || bytes[layer] > budget) continue;
        remote[layer] = true;
        budget -= bytes[layer];
    }
    return remote;
}

} // namespace qwen4
