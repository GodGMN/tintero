#pragma once

#include "model.hpp"

#include <algorithm>
#include <span>

namespace nemo {

// Keep all selected experts for each token together. Repeated routes cost a single row.
inline int fitting_tokens(std::span<const int> ids, int available) {
    if (available < selected || ids.size() % selected) throw std::invalid_argument("invalid expert group");
    if (available >= experts || ids.size() <= size_t(available)) return int(ids.size()) / selected;
    std::array<bool, experts> seen{};
    for (size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (id < 0 || id >= experts) throw std::out_of_range("invalid routed expert");
        if (!seen[id] && --available < 0) return int(i) / selected;
        seen[id] = true;
    }
    return int(ids.size()) / selected;
}

// One cache per routed layer. A row holds both projections, including when their types differ.
// A prefill batch may visit more experts than fit. Its extra rows live in a shared scratch area.
class Cache {
public:
    explicit Cache(int capacity = 0) : capacity_(capacity) {
        if (capacity < 0 || capacity > experts) throw std::invalid_argument("invalid expert cache capacity");
        row_.fill(-1);
        owner_.fill(-1);
    }

    int capacity() const { return capacity_; }
    int lookup(int id) const { return row_.at(id); }

    // RAM tracks only the mapped expert pages used to fill the device cache.
    template<class Discard>
    void touch(int id, Discard&& discard) {
        int row = row_.at(id);
        if (row < 0) {
            if (!capacity_) { discard(id); return; }
            row = int(std::min_element(stamp_.begin(), stamp_.begin()+capacity_) - stamp_.begin());
            int old = owner_[row];
            if (old >= 0) {
                discard(old);
                row_[old] = -1;
            }
            owner_[row] = id;
            row_[id] = row;
        }
        stamp_[row] = ++clock_;
    }

    template<class Upload>
    void prepare(std::span<const int> ids, std::span<int> slots, int scratch, Upload&& upload) {
        if (ids.empty() || ids.size() != slots.size() || scratch < 0)
            throw std::invalid_argument("invalid expert batch");
        std::array<int, experts> map = row_;
        std::array<int, experts> last{};
        int unique = 0;
        for (size_t j = 0; j < ids.size(); ++j) {
            const int id = ids[j];
            if (id < 0 || id >= experts) throw std::out_of_range("invalid routed expert");
            if (!last[id]) ++unique;
            last[id] = int(j) + 1;
        }
        if (unique > capacity_ + scratch) throw std::length_error("insufficient expert scratch");
        // Resolve every hit before assigning a miss. New rows for long prompts prefer the
        // latest tokens, which are closest to the start of generation.
        int extra = 0;
        for (size_t j = ids.size(); j-- > 0;) {
            const int id = ids[j];
            if (last[id] != int(j) + 1 || map[id] >= 0) continue;
            int victim = -1;
            for (int r = 0; r < capacity_; ++r) {
                if (owner_[r] < 0) { victim = r; break; }
                if (last[owner_[r]]) continue;
                if (victim < 0 || stamp_[r] < stamp_[victim]) victim = r;
            }
            if (victim < 0) {
                map[id] = capacity_ + extra++;
            } else {
                if (owner_[victim] >= 0) row_[owner_[victim]] = -1;
                owner_[victim] = -1;
                map[id] = victim;
            }
            upload(id, map[id]);
            if (victim >= 0) {
                owner_[victim] = id;
                row_[id] = victim;
            }
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const int r = slots[i] = map[ids[i]];
            if (r < capacity_) stamp_[r] = ++clock_;
        }
    }

private:
    int capacity_;
    uint64_t clock_ = 0;
    std::array<int, experts> row_, owner_;
    std::array<uint64_t, experts> stamp_{};
};

} // namespace nemo
