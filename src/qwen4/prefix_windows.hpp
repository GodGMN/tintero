#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <new>
#include <vector>

namespace qwen4 {

using PrefixWindows = std::map<size_t, std::vector<uint8_t>>;

// A window reuses live KV rows and has no logits for a prompt ending at that position.
inline void trim_prefix_windows(PrefixWindows& windows, size_t shared, size_t total) {
    windows.erase(shared < total ? windows.upper_bound(shared) : windows.lower_bound(total), windows.end());
}

// The final chunk can land inside a temporary reminder. Keep the previous device
// checkpoint before trim invalidates it, but only if this prefill will replace it.
template<class Download>
void backup_prefix_boundary(PrefixWindows& windows, size_t previous, size_t reused, size_t boundary,
                            Download download) {
    if (!previous || previous > reused || previous >= boundary || reused > boundary ||
        windows.contains(previous)) return;
    windows.clear();
    try {
        windows.emplace(previous, download(previous));
    } catch (const std::bad_alloc&) {
        // This optional copy can be skipped under host memory pressure.
    }
}

// When multi-turn live resume crosses a chunk boundary during decode, prefill starts
// past `boundary` and would otherwise leave the device checkpoint stuck at an older
// chunk. Refresh it at `reused` (the end of the previous reply) when that happens.
constexpr size_t live_turn_checkpoint(size_t saved_boundary, size_t reused, size_t boundary) {
    return (boundary && saved_boundary < boundary && reused > boundary) ? reused : 0;
}

// A partial tile cannot be extended without changing the math kernel.
// Once the chunk fills, cold prefill uses the original full chunk again.
constexpr bool can_resume_prompt_end(size_t shared, size_t previous, size_t total,
                                     size_t chunk, size_t tile) {
    if (!chunk || !tile || !shared || shared != previous || total <= shared) return false;
    return shared % chunk == 0 || (shared / chunk == total / chunk && shared % chunk % tile == 0);
}

// When resuming from an unaligned position (e.g. end of a previous turn), stop the first
// prefill step at the next chunk boundary if the prompt extends past it, so subsequent
// chunks and windows stay aligned to `chunk` and intermediate checkpoints align cleanly.
constexpr size_t next_aligned_span(size_t off, size_t total, size_t chunk, size_t step_w) {
    if (off >= total || !step_w) return 0;
    if (chunk && off % chunk != 0) {
        const size_t next_chunk = (off / chunk + 1) * chunk;
        if (next_chunk < total) return std::min(next_chunk - off, step_w);
    }
    return std::min(total - off, step_w);
}

// Never cross the checkpoint inside a single GPU launch. A restored half
// block first runs to the next compute boundary, then full blocks resume.
constexpr size_t next_prefix_span(size_t off, size_t total, size_t checkpoint, size_t compute_chunk) {
    const size_t stop = off < checkpoint ? checkpoint : total;
    return next_aligned_span(off, stop, compute_chunk, compute_chunk);
}

// Input positions are strictly increasing. They include surviving checkpoints
// and the boundaries we will actually cross while reading the rest of the prompt.
inline std::vector<size_t> prefix_window_plan(const std::vector<size_t>& positions, size_t limit, bool spread,
                                              size_t device_boundary = 0) {
    // When the device already holds the last window, plan one more point
    // and leave that last state on the device. Preserve the tail-only policy.
    if (device_boundary && spread && limit >= 3 && !positions.empty() && positions.back() == device_boundary) {
        auto keep = prefix_window_plan(positions, limit + 1, spread);
        keep.pop_back();
        return keep;
    }
    if (positions.size() <= limit) return positions;
    if (!spread || limit <= 2) return {positions.end() - limit, positions.end()};

    // Keep the last two windows for short edits. Fill gaps by maximizing the
    // distance to the nearest retained position, including the start of the prompt.
    std::vector<size_t> keep(positions.end() - 2, positions.end());
    while (keep.size() < limit) {
        size_t left = 0, right = 0, best = 0, distance = 0;
        for (size_t pos : positions) {
            while (keep[right] < pos) left = keep[right++];
            const size_t gap = std::min(pos - left, keep[right] - pos);
            if (gap >= distance) {
                best = pos;
                distance = gap;
            }
        }
        keep.insert(std::lower_bound(keep.begin(), keep.end(), best), best);
    }
    return keep;
}

// An extra checkpoint may use a spare host slot, but never displace a planned
// window or duplicate the current restore point or the device checkpoint.
inline size_t prefix_edit_point(const std::vector<size_t>& keep, size_t limit, size_t shared,
                                size_t chunk, size_t reused, size_t boundary) {
    if (keep.size() >= limit || !chunk) return 0;
    const size_t edit = shared / chunk * chunk;
    if (edit <= reused || edit >= boundary || std::binary_search(keep.begin(), keep.end(), edit)) return 0;
    return edit;
}

} // namespace qwen4
