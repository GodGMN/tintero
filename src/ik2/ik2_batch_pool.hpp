#pragma once

#include "ik2_batch_queue.hpp"
#include <set>
#include <string_view>

namespace ik2::batch_prefix {

constexpr int shift = 11;
static_assert(slab == 1 << shift);

constexpr int global_visits = 8, local_visits = 40;
constexpr int visits = global_visits + local_visits;

// Each global visit occupies two planes of a page. Each sliding visit
// instead contributes two windows to the auxiliary state. Count the loop
// before sizing either allocation, even for models with 48 visits in total.
inline bool supported_visits(const std::vector<bool>& sliding, int first, int end, int passes) {
    if (sliding.size() > visits || first < 1 || end <= first || end > int(sliding.size()) ||
        passes < 2 || passes > visits) return false;
    int global = 0, local = 0;
    for (int l = 0; l < int(sliding.size()); ++l)
        (sliding[l] ? local : global) += (l >= first && l < end) ? passes : 1;
    return global == global_visits && local == local_visits;
}

enum class Mode { Off, Copy, Share };

struct Options {
    Mode mode = Mode::Off;
    size_t budget = 0;
    uint64_t ttl = 64;  // Admissions since last use, including unrelated requests.
    bool trace = false;
    size_t pool_pages = 0;
};

inline Mode parse_mode(std::string_view s) {
    if (s.empty() || s == "off") return Mode::Off;
    if (s == "copy") return Mode::Copy;
    if (s == "share") return Mode::Share;
    throw std::invalid_argument("IK2_BATCH_PREFIX must be off, copy or share");
}

inline uint64_t parse_ttl(std::string_view s) {
    uint64_t n = 0;
    auto last = s.data() + s.size();
    auto result = std::from_chars(s.data(), last, n);
    if (result.ec != std::errc{} || result.ptr != last || n == 0)
        throw std::invalid_argument("IK2_BATCH_PREFIX_TTL must be a positive number of admissions");
    return n;
}

// A constrained pool must fit at least one full, entirely private request.
// Thus every queued request can make progress once older readers finish.
inline size_t pool_pages(std::string_view s, int capacity, size_t width, size_t page_mib) {
    if (capacity < slab || capacity % slab || !page_mib || !width || width > 8)
        throw std::invalid_argument("invalid pool geometry");
    size_t mib = 0;
    auto last = s.data() + s.size();
    auto result = std::from_chars(s.data(), last, mib);
    const size_t one = capacity / slab;
    if (result.ec != std::errc{} || result.ptr != last || mib % page_mib ||
        mib / page_mib < one || mib / page_mib > one * width ||
        mib > (std::numeric_limits<size_t>::max() >> 20))
        throw std::invalid_argument("IK2_BATCH_PREFIX_DEVICE_MIB must fit one to all slots in whole pages");
    return mib / page_mib;
}

using Bytes = std::shared_ptr<uint8_t>;

// A bounded allocation is useful when private storage for *every* slot
// would not fit. Recycling only happens on release of the final reference.
class Pool {
    struct State {
        Bytes backing;
        std::vector<size_t> free;
    };
    std::shared_ptr<State> state;
public:
    void init(Bytes backing, size_t count, size_t bytes) {
        if (state || !backing || !count || !bytes || count > std::numeric_limits<size_t>::max() / bytes)
            throw std::logic_error("invalid batch page pool");
        state = std::make_shared<State>();
        state->backing = std::move(backing);
        state->free.reserve(count);
        while (count) state->free.push_back(--count * bytes);
    }

    size_t available() const { return state ? state->free.size() : 0; }

    Bytes take() {
        if (!available()) return {};
        const size_t offset = state->free.back();
        state->free.pop_back();
        return Bytes(state->backing.get() + offset,
                     [owner = state, offset](uint8_t*) { owner->free.push_back(offset); });
    }
};

} // namespace ik2::batch_prefix
