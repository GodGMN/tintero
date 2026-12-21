#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace qwen4 {

class SuffixDraft {
    std::vector<int> tokens_;
    std::vector<int> previous_;
    std::unordered_map<uint64_t, int> head_;

    static uint64_t key4(int a, int b, int c, int d) {
        uint64_t h = 14695981039346656037ULL;
        for (int id : {a, b, c, d}) h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
        return h;
    }

    struct Edit {
        int from, to, removed, added;
    };
    int source_end_ = 0;
    Edit edits_[4]{};
    int count_ = 0;
    int resume_ = -1, pending_ = 0;
    int mismatch_ = -1, origin_ = -1;

    bool try_edit(int from, int change, int added, int i) {
        for (int removed = 1; removed <= 4 && from + removed + 3 <= source_end_; ++removed) {
            if (tokens_[from + removed - 1] == tokens_[i - 3]) continue;
            if (!std::equal(tokens_.begin() + i - 2, tokens_.begin() + i + 1,
                            tokens_.begin() + from + removed)) continue;
            int slot = 0;
            while (slot < count_ && (edits_[slot].removed != removed ||
                   !std::equal(tokens_.begin() + from, tokens_.begin() + from + removed,
                               tokens_.begin() + edits_[slot].from))) ++slot;
            if (slot == count_ && count_ < 4) ++count_;
            for (int k = std::min(slot, count_ - 1); k > 0; --k) edits_[k] = edits_[k - 1];
            edits_[0] = {from, change, removed, added};
            resume_ = from + removed + 3;
            pending_ = 0;
            mismatch_ = -1;
            return true;
        }
        return false;
    }

    // A verified copy already identifies the source position. Nearby changes
    // need only the three matching tokens on the right to resume that copy.
    void learn_edit(int i) {
        for (int added = 1; added <= 4; ++added) {
            const int change = i - 2 - added;
            if (change < source_end_ || change < 7) break;
            if (change == mismatch_ && tokens_[origin_] != tokens_[change] &&
                try_edit(origin_, change, added, i)) return;
            auto it = head_.find(key4(tokens_[change - 4], tokens_[change - 3], tokens_[change - 2], tokens_[change - 1]));
            if (it == head_.end()) continue;
            int probes = 0;
            for (int j = it->second; j >= 6 && probes < 16; j = previous_[j], ++probes) {
                if (j + 4 >= source_end_) continue;
                if (!std::equal(tokens_.begin() + change - 7, tokens_.begin() + change, tokens_.begin() + j - 6)) continue;
                if (tokens_[j + 1] == tokens_[change]) return;
                if (try_edit(j + 1, change, added, i)) return;
            }
        }
    }

    const Edit* replacement(int first) const {
        for (int k = 0; k < count_; ++k) {
            const auto& edit = edits_[k];
            if (edit.removed <= source_end_ - first &&
                std::equal(tokens_.begin() + first, tokens_.begin() + first + edit.removed,
                           tokens_.begin() + edit.from)) {
                return &edit;
            }
        }
        return nullptr;
    }

    // Follow the prompt only while committed tokens agree, even when a
    // verification round ends partway through a replacement.
    void advance(int token) {
        if (resume_ < 0 || resume_ >= source_end_) return;
        const Edit* edit = replacement(resume_);
        if (token != tokens_[edit ? edit->to + pending_ : resume_]) {
            if (!pending_) {
                mismatch_ = static_cast<int>(tokens_.size()) - 1;
                origin_ = resume_;
            }
            resume_ = -1;
            pending_ = 0;
        } else if (edit && pending_ + 1 < edit->added) {
            ++pending_;
        } else {
            resume_ += edit ? edit->removed : 1;
            pending_ = 0;
        }
    }

    int copy_edit(int first, int* dest, int room, int skip = 0) const {
        int n = 0;
        while (n < room && first < source_end_) {
            const Edit* match = replacement(first);
            if (match) {
                const int count = std::min(room - n, match->added - skip);
                std::copy_n(tokens_.begin() + match->to + skip, count, dest + n);
                n += count;
                first += match->removed;
                skip = 0;
            } else {
                dest[n++] = tokens_[first++];
            }
        }
        return n;
    }

  public:
    void enable_edit_tracking() { source_end_ = static_cast<int>(tokens_.size()); }

    void reserve(size_t n) {
        tokens_.reserve(n);
        previous_.reserve(n);
        head_.reserve(n);
    }

    void append(int token) {
        const int i = static_cast<int>(tokens_.size());
        tokens_.push_back(token);
        previous_.push_back(-1);
        if (i < 3) return;
        if (source_end_) {
            advance(token);
            if (resume_ < 0 || resume_ >= source_end_) learn_edit(i);
        }
        auto [it, inserted] = head_.try_emplace(key4(tokens_[i - 3], tokens_[i - 2], tokens_[i - 1], token), i);
        if (!inserted) {
            previous_[i] = it->second;
            it->second = i;
        }
    }

    // Extend after [..., t_{n-1}, predicted] when matched with length >= min_match (including predicted).
    int extend_confirmed(int predicted, int* dest, int room, int min_match) const {
        const int n = static_cast<int>(tokens_.size());
        if (n < 3 || room <= 0 || min_match < 4) return 0;
        auto it = head_.find(key4(tokens_[n - 3], tokens_[n - 2], tokens_[n - 1], predicted));
        if (it == head_.end()) return 0;
        int best = 0, pos = -1, probes = 0;
        for (int j = it->second; j >= 3 && probes < 64; j = previous_[j], ++probes) {
            if (j + room >= n || tokens_[j] != predicted) continue;
            int k = 1;
            while (k < 24 && j >= k && n >= k && tokens_[j - k] == tokens_[n - k]) ++k;
            if (k >= min_match && k > best) {
                best = k;
                pos = j;
            }
            if (best >= 24) break;
        }
        if (pos < 0) return 0;
        std::copy_n(tokens_.begin() + pos + 1, room, dest);
        return room;
    }

    // Extend after [..., extra[0..n_extra-1]] (e.g., chained after a DFlash2 draft block) without mutating history.
    int extend_after(const int* extra, int n_extra, int* dest, int room, int min_match) const {
        const int n = static_cast<int>(tokens_.size());
        if (!extra || n_extra <= 0 || n + n_extra < 4 || room <= 0 || min_match < 4) return 0;
        auto tok_at = [&](int idx) -> int {
            return idx < n ? tokens_[idx] : extra[idx - n];
        };
        const int end = n + n_extra - 1;
        auto it = head_.find(key4(tok_at(end - 3), tok_at(end - 2), tok_at(end - 1), tok_at(end)));
        if (it == head_.end()) return 0;
        int best = 0, pos = -1, probes = 0;
        for (int j = it->second; j >= 3 && probes < 64; j = previous_[j], ++probes) {
            if (j + room >= n || tokens_[j] != tok_at(end)) continue;
            int k = 1;
            while (k < 24 && j >= k && end >= k && tokens_[j - k] == tok_at(end - k)) ++k;
            if (k >= min_match && k > best) {
                best = k;
                pos = j;
            }
            if (best >= 24) break;
        }
        if (pos < 0) return 0;
        if (count_ > 0 && pos + room < source_end_) return copy_edit(pos + 1, dest, room);
        std::copy_n(tokens_.begin() + pos + 1, room, dest);
        return room;
    }

    // Direct match ending at current emitted token t_{n-1} with length >= min_match.
    int propose_direct(int* dest, int room, int min_match) const {
        const int n = static_cast<int>(tokens_.size());
        if (n < 4 || room <= 0 || min_match < 4) return 0;
        if (resume_ >= 0 && room <= source_end_ - resume_)
            return copy_edit(resume_, dest, room, pending_);
        auto it = head_.find(key4(tokens_[n - 4], tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]));
        if (it == head_.end()) return 0;
        int best = 0, pos = -1, probes = 0;
        for (int j = it->second; j >= 3 && probes < 64; j = previous_[j], ++probes) {
            if (j >= n - 1 || j + room >= n) continue;
            if (tokens_[j] != tokens_[n - 1]) continue;
            int k = 1;
            while (k < 24 && j >= k && (n - 1) >= k && tokens_[j - k] == tokens_[n - 1 - k]) ++k;
            if (k >= min_match && k > best) {
                best = k;
                pos = j;
            }
            if (best >= 24) break;
        }
        if (pos < 0) return 0;
        if (count_ > 0 && pos + room < source_end_) return copy_edit(pos + 1, dest, room);
        std::copy_n(tokens_.begin() + pos + 1, room, dest);
        return room;
    }
};

} // namespace qwen4
