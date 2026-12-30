#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ik2::engine {

// Never split a prefill GEMM to make a checkpoint. Otherwise the cold and
// resumed paths can see different rounding, even for an identical prefix.
inline int prefix_step(const char* setting, int chunk, int context) {
    if (!setting || !*setting) return 0;
    std::string_view text(setting);
    int step = 0;
    auto parsed = std::from_chars(text.data(), text.data() + text.size(), step);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        step < 0 || step >= context || chunk <= 0 || step % chunk) return -1;
    return step;
}

// Spread a bounded number of snapshots over a long prompt, retaining its
// last eligible point. One entry always remains for the prompt-end logits.
inline std::vector<int> prefix_points(int length, int reused, int step, int slots) {
    std::vector<int> points;
    if (step <= 0 || length <= step || slots < 2) return points;
    const int available = (length - 1) / step;
    const int keep = std::min(slots - 1, available);
    for (int i = 1; i <= keep; ++i) {
        const int pos = int(int64_t(i) * available / keep) * step;
        if (pos > reused) points.push_back(pos);
    }
    return points;
}

// Only prompt-end snapshots have logits. An interior point exactly at the
// new end needs the preceding checkpoint and a replay of the final chunk.
template<class Snap>
int prefix_checkpoint(const std::vector<Snap>& snaps, size_t shared, size_t length, int alignment) {
    int best = -1;
    for (size_t i = 0; i < snaps.size(); ++i) {
        const int pos = snaps[i].pos;
        if (pos < 0 || size_t(pos) > shared || size_t(pos) > length) continue;
        if (size_t(pos) == length ? snaps[i].logits.empty() : pos % alignment != 0) continue;
        if (best < 0 || pos > snaps[best].pos) best = int(i);
    }
    return best;
}

// In checkpoint mode a generated tail is never a reusable checkpoint. Replaying
// the latest complete prompt in place therefore loses nothing, and leaves an
// empty slot for a real branch. An earlier prompt can still have descendants.
template<class Snap>
bool prefix_needs_fork(const std::vector<Snap>& snaps, size_t reused, size_t length) {
    if (reused < length) return true;
    return std::any_of(snaps.begin(), snaps.end(), [reused](const Snap& sn) {
        return sn.pos >= 0 && size_t(sn.pos) > reused;
    });
}

} // namespace ik2::engine
