#pragma once

#include "gpu_engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <list>
#include <optional>
#include <string_view>

namespace qwen4 {

// A trusted renderer supplies the extent of the leading system turns and
// the template fingerprint. Independently check the canonical Qwen4 framing.
// A malformed or ambiguous hint just disables the extra checkpoint.
struct SystemPrefixKey {
    size_t tokens = 0;
    size_t position = 0;
    uint64_t generation = 0;
    bool ablate = false;
    std::array<char, 64> template_id{};

    bool operator==(const SystemPrefixKey&) const = default;

    static SystemPrefixKey parse(std::string_view hint, const std::vector<int>& ids, size_t chunk,
                                 uint64_t generation, bool ablate) {
        const auto sep = hint.find(':');
        if (sep == std::string_view::npos || !sep || !chunk) return {};
        SystemPrefixKey key;
        auto n = std::from_chars(hint.data(), hint.data() + sep, key.tokens);
        if (n.ec != std::errc{} || n.ptr != hint.data() + sep || key.tokens < chunk ||
            key.tokens >= ids.size() || ids.size() - key.tokens < 3) return {};
        const auto tag = hint.substr(sep + 1);
        if (tag.size() != key.template_id.size() || tag.find_first_not_of("0123456789abcdef") != tag.npos)
            return {};

        constexpr int start = 248045, end = 248046, system = 8678, user = 846, newline = 198;
        size_t i = 0;
        while (i < key.tokens) {
            if (key.tokens - i < 5 || ids[i] != start || ids[i+1] != system || ids[i+2] != newline) return {};
            i += 3;
            while (i < key.tokens && ids[i] != end) {
                if (ids[i] == start) return {};
                ++i;
            }
            if (key.tokens - i < 2 || ids[i+1] != newline) return {};
            i += 2;
        }
        if (ids[i] != start || ids[i+1] != user || ids[i+2] != newline) return {};
        key.position = key.tokens / chunk * chunk;
        key.generation = generation;
        key.ablate = ablate;
        std::copy(tag.begin(), tag.end(), key.template_id.begin());
        return key;
    }
};

// One per serial model session. Keys include the unaligned end of the last
// system turn so even an edit beyond the saved KV invalidates the match.
class SystemPrefixCache {
public:
    using Snapshot = GpuModel::PrefixSnapshot;
    struct Entry {
        SystemPrefixKey key;
        std::vector<int> tokens;
        Snapshot snapshot;

        static size_t charge(size_t ids, size_t bytes) {
            return sizeof(Entry) + 2 * sizeof(void*) + ids * sizeof(int) + bytes;
        }
        size_t bytes() const { return charge(tokens.capacity(), snapshot.data.capacity()); }
    };

    size_t budget = 0;
    size_t bytes() const {
        size_t total = 0;
        for (const auto& entry : entries_) total += entry.bytes();
        return total;
    }
    bool fits(const SystemPrefixKey& key, size_t snapshot_bytes) const {
        return key.position && snapshot_bytes && Entry::charge(key.tokens, snapshot_bytes) <= budget;
    }

    const Snapshot* find(const SystemPrefixKey& key, const std::vector<int>& ids) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->key == key && it->tokens.size() <= ids.size() &&
                std::equal(it->tokens.begin(), it->tokens.end(), ids.begin())) {
                entries_.splice(entries_.begin(), entries_, it);
                return &entries_.front().snapshot;
            }
        }
        return nullptr;
    }

    // Evict before allocating the transfer buffer. Nothing is published until
    // the entire request succeeds, including a STOP during the device copy.
    template<class Capture>
    std::optional<Entry> stage(const SystemPrefixKey& key, const std::vector<int>& ids,
                               size_t snapshot_bytes, Capture capture) {
        if (!fits(key, snapshot_bytes) || ids.size() < key.tokens) return {};
        const size_t room = budget - Entry::charge(key.tokens, snapshot_bytes);
        size_t used = bytes();
        while (used > room) {
            used -= entries_.back().bytes();
            entries_.pop_back();
        }
        try {
            Entry entry{key, {ids.begin(), ids.begin() + key.tokens}, capture()};
            if (entry.snapshot.position != static_cast<int>(key.position) || entry.snapshot.boundary ||
                entry.snapshot.data.size() != snapshot_bytes || entry.bytes() > budget - used) return {};
            return entry;
        } catch (const std::bad_alloc&) {
            return {};
        }
    }

    void publish(Entry&& entry) {
        try {
            entries_.push_front(std::move(entry));
        } catch (const std::bad_alloc&) {
            // The live prompt remains valid if the optional host cache is full.
        }
    }

    void unload(uint64_t generation) {
        entries_.remove_if([&](const auto& entry) { return entry.key.generation == generation; });
    }

private:
    std::list<Entry> entries_;
};

} // namespace qwen4
