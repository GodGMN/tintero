#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <functional>
#include <system_error>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qwen4 {

// One immutable GGUF tensor per cache. The caller serializes access between
// demand reads and the optional next-chunk prefetch.
class PleRowCache {
public:
    void init(size_t row_bytes, size_t byte_budget = 9u << 20) {
        width_ = row_bytes;
        sets_ = row_bytes ? std::min<size_t>(33554432, byte_budget / row_bytes) / ways : 0;
        if (sets_ >= 1024) {
            size_t p2 = 1;
            while ((p2 << 1) <= sets_) p2 <<= 1;
            sets_ = p2;
        }
        sets_mask_ = (sets_ > 0 && (sets_ & (sets_ - 1)) == 0) ? (sets_ - 1) : 0;
        keys_.assign(sets_ * ways, -1);
        bytes_.resize(keys_.size() * width_);
        lru_.assign(sets_, 0x76543210u);
    }

    bool enabled() const { return sets_ > 0; }

    // Non-mutating lookup for advisory probes (keeps LRU recency intact).
    const uint8_t* find(int64_t row) const {
        if (!enabled()) return nullptr;
        const size_t start = set_of(row) * ways;
        for (size_t i = 0; i < ways; ++i) {
            if (keys_[start + i] == row) return bytes_.data() + (start + i) * width_;
        }
        return nullptr;
    }

    // Demand lookup: promotes the matched way to MRU in its 8-way packed nibble order.
    const uint8_t* find(int64_t row) {
        if (!enabled()) return nullptr;
        const size_t set = set_of(row);
        const size_t start = set * ways;
        for (uint32_t w = 0; w < ways; ++w) {
            if (keys_[start + w] == row) {
                touch(set, w);
                return bytes_.data() + (start + w) * width_;
            }
        }
        return nullptr;
    }

    void insert(int64_t row, const uint8_t* data) {
        if (!enabled()) return;
        const size_t set = set_of(row);
        const size_t start = set * ways;
        for (uint32_t w = 0; w < ways; ++w) {
            if (keys_[start + w] == row) {
                touch(set, w);
                return;
            }
        }
        const uint32_t order = lru_[set];
        const uint32_t way = (order >> 28) & 0xFu;
        lru_[set] = (order << 4) | way;
        const size_t slot = start + way;
        std::memcpy(bytes_.data() + slot * width_, data, width_);
        keys_[slot] = row;
    }

private:
    static constexpr size_t ways = 8;

    static size_t mix(int64_t row) {
        const uint64_t x = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(x ^ (x >> 29));
    }

    size_t set_of(int64_t row) const {
        const size_t h = mix(row);
        return sets_mask_ ? (h & sets_mask_) : (h % sets_);
    }

    void touch(size_t set, uint32_t way) {
        const uint32_t order = lru_[set];
        if ((order & 0xFu) == way) return;
        for (uint32_t pos = 1; pos < ways; ++pos) {
            if (((order >> (pos * 4)) & 0xFu) == way) {
                const uint32_t low_mask = (1u << (pos * 4)) - 1u;
                const uint32_t hi_mask = pos == 7 ? 0u : (~0u << ((pos + 1) * 4));
                lru_[set] = (order & hi_mask) | ((order & low_mask) << 4) | way;
                return;
            }
        }
    }

    size_t width_ = 0;
    size_t sets_ = 0;
    size_t sets_mask_ = 0;
    std::vector<int64_t> keys_;
    std::vector<uint8_t> bytes_;
    std::vector<uint32_t> lru_;
};

struct PleReadStats {
    uint64_t rows = 0, hits = 0, reads = 0;
};

// Host directory for packed rows in VRAM. A gather reads the old slots and
// a contiguous tail of uploaded misses. Only after that gather may a scatter
// replace old slots, including ones referenced earlier in the same chunk.
class PleDeviceRows {
    static constexpr size_t ways = 4;
    static constexpr int32_t empty = INT32_MAX;
    struct Set {
        int32_t keys[ways] = {empty, empty, empty, empty};
        unsigned next = 0;
    };
    std::vector<Set> sets_;

public:
    static size_t capacity(size_t limit, size_t free_vram, size_t reserve, size_t available_ram,
                           size_t row_bytes, size_t table_rows, size_t chunk_rows) {
        if (!row_bytes || table_rows > INT32_MAX || free_vram <= reserve) return 0;
        // Keep half the remaining GPU headroom for transient allocations.
        // The upload tail must hold a completely cold chunk and its scatter map.
        const size_t budget = std::min(limit, (free_vram - reserve) / 2);
        if (budget < 3 || chunk_rows > (budget - 3) / (row_bytes + sizeof(int32_t))) return 0;
        const size_t data = budget - 3 - chunk_rows * (row_bytes + sizeof(int32_t));
        const size_t sets = std::min({table_rows / ways, data / row_bytes / ways,
                                      available_ram / 16 / sizeof(Set)});
        return sets * ways;
    }

    void init(size_t slots) { sets_.assign(slots / ways, Set{}); }
    size_t size() const { return sets_.size() * ways; }
    int32_t find(int64_t row) const {
        if (sets_.empty()) return -1;
        const size_t set = size_t(row) % sets_.size();
        for (size_t i = 0; i < ways; ++i)
            if (sets_[set].keys[i] == row) return int32_t(set * ways + i);
        return -1;
    }

    // Rewrite the authoritative indices in place. The read-ahead worker
    // only probes the directory and is joined before any replacement.
    void lookup(int64_t* ids, size_t n, std::vector<int64_t>& misses) const {
        misses.clear();
        for (size_t i = 0; i < n; ++i) {
            const int32_t slot = find(ids[i]);
            if (slot >= 0) ids[i] = slot;
            else {
                misses.push_back(ids[i]);
                ids[i] = int64_t(size() + misses.size() - 1);
            }
        }
    }

    // Called after all required file reads succeed. Temporary negative keys
    // prevent duplicate writes or two victims claiming the same slot. Extra
    // collisions use the upload tail for this gather and bypass admission.
    void admit(const std::vector<int64_t>& misses, int32_t* destinations) {
        for (size_t i = 0; i < misses.size(); ++i) {
            const int32_t row = int32_t(misses[i]);
            const size_t set = size_t(row) % sets_.size();
            Set& s = sets_[set];
            destinations[i] = -1;
            if (std::find(s.keys, s.keys + ways, ~row) != s.keys + ways || s.keys[s.next] < 0) continue;
            destinations[i] = int32_t(set * ways + s.next);
            s.keys[s.next] = ~row;
            s.next = (s.next + 1) % ways;
        }
        for (size_t i = 0; i < misses.size(); ++i) {
            if (destinations[i] < 0) continue;
            const size_t slot = size_t(destinations[i]);
            sets_[slot / ways].keys[slot % ways] = int32_t(misses[i]);
        }
    }
};

// File offsets matter for packed rows that straddle a page. Merge requests
// only while every page in the resulting span contains a requested byte.
struct PlePageHints {
    uint64_t offset = 0;
    size_t page = 0, depth = 0;
    std::function<void(int64_t, size_t)> hint;

    bool gap(int64_t prev, int64_t row, size_t width) const {
        const uint64_t last = offset + (uint64_t(prev) + 1) * width - 1;
        return (offset + uint64_t(row) * width) / page > last / page + 1;
    }

    // Spend remaining overlap on the window after the prefetched one.
    // This warms only the OS cache, without evicting the next chunk's RAM rows.
    size_t warm(std::vector<int64_t>& ids, size_t width, const std::atomic<bool>& stop) const {
        std::sort(ids.begin(), ids.end());
        const size_t rows_per_read = std::max<size_t>(1, 16384 / width);
        size_t issued = 0;
        for (size_t i = 0; i < ids.size() && !stop.load(std::memory_order_relaxed);) {
            const int64_t first = ids[i++];
            while (i < ids.size() && uint64_t(ids[i] - first) < rows_per_read &&
                   !gap(ids[i - 1], ids[i], width)) ++i;
            hint(first, size_t(ids[i - 1] - first + 1) * width);
            ++issued;
        }
        return issued;
    }
};

// Read each group of adjacent missing rows once. Each worker writes only its
// assigned output slots. Cache entries become visible after all reads succeed.
template<class ParallelFor, class Read, class Consume>
void read_ple_rows(const int64_t* ids, size_t count, size_t width, PleRowCache& cache,
                   ParallelFor parallel_for, Read read, Consume consume, PleReadStats* stats = nullptr,
                   const PlePageHints* pages = nullptr) {
    struct Item { int64_t row; size_t slot; };
    std::vector<Item> misses;
    misses.reserve(count);
    for (size_t slot = 0; slot < count; ++slot) {
        if (const auto* bytes = cache.find(ids[slot])) consume(slot, bytes);
        else misses.push_back({ids[slot], slot});
    }
    if (stats) {
        stats->rows += count;
        stats->hits += count - misses.size();
    }
    if (misses.empty()) return;
    std::sort(misses.begin(), misses.end(), [](const Item& a, const Item& b) { return a.row < b.row; });

    // A row wider than the target span still forms one read.
    const size_t rows_per_read = std::max<size_t>(1, 16384 / width);
    std::vector<size_t> runs{0};
    for (size_t i = 1; i < misses.size(); ++i) {
        if (uint64_t(misses[i].row - misses[runs.back()].row) >= rows_per_read ||
            (pages && pages->gap(misses[i - 1].row, misses[i].row, width))) runs.push_back(i);
    }
    runs.push_back(misses.size());
    if (stats) stats->reads += runs.size() - 1;
    std::vector<uint8_t> packed(cache.enabled() ? misses.size() * width : 0);
    // Prime the device queue once, then each worker advances it by one run.
    // Small batches (including decode) just use the existing blocking reads.
    const size_t nr = runs.size() - 1;
    const size_t depth = pages && nr > pages->depth ? pages->depth : 0;
    const auto hint = [&](size_t r) {
        const int64_t row = misses[runs[r]].row;
        pages->hint(row, size_t(misses[runs[r + 1] - 1].row - row + 1) * width);
    };
    for (size_t r = 0; r < depth; ++r) hint(r);
    auto run_one = [&](int r) {
        if (depth && r + depth < nr) hint(r + depth);
        const size_t first = runs[r], end = runs[r + 1];
        const int64_t row = misses[first].row;
        const size_t size = size_t(misses[end - 1].row - row + 1) * width;
        thread_local std::vector<uint8_t> raw;
        if (raw.size() < size) raw.resize(size);
        read(row, size, raw.data());
        for (size_t i = first; i < end; ++i) {
            const auto* src = raw.data() + size_t(misses[i].row - row) * width;
            consume(misses[i].slot, src);
            if (!packed.empty() && (i == first || misses[i].row != misses[i - 1].row))
                std::memcpy(packed.data() + i * width, src, width);
        }
    };
    if (nr == 1) run_one(0);
    else parallel_for(static_cast<int>(nr), run_one);
    if (!packed.empty()) {
        for (size_t i = 0; i < misses.size(); ++i) {
            if (i == 0 || misses[i].row != misses[i - 1].row)
                cache.insert(misses[i].row, packed.data() + i * width);
        }
    }
}

// The GPU uses its rolling history for the start of a chunk. The host only
// requests rows with a complete local history and can pass nullptr there.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void ple_chunk_hash(const int* tokens, int i, const int64_t* previous,
                           const int64_t* mults, const int64_t* offsets, const int64_t* vocabs,
                           int dilation, int heads_per_ngram, int64_t eos, int64_t* out) {
    uint64_t mixed = uint64_t(tokens[i]) * uint64_t(mults[0]);
    bool cut = false;
    for (int back = 1; back < dilation; ++back) {
        const int64_t prev = i >= back ? int64_t(tokens[i - back]) : previous[back - 1 - i];
        cut = cut || prev == eos;
        mixed ^= uint64_t(cut ? eos : prev) * uint64_t(mults[back]);
        for (int g = 0; g < heads_per_ngram; ++g) {
            const int h = (back - 1) * heads_per_ngram + g;
            out[h] = offsets[h] + int64_t(mixed % uint64_t(vocabs[h]));
        }
    }
}

// Use only n-grams whose history is present in this prompt window. Demand
// still uses the GPU's authoritative indices, including its restored history.
struct PlePrefetchHash {
    std::vector<int64_t> mults, offsets, vocabs;
    int heads_per_ngram = 0;
    int64_t eos = 0;

    bool valid(int64_t table_rows) const {
        if (heads_per_ngram <= 0 || mults.size() < 2 || vocabs.size() != offsets.size() ||
            offsets.size() != (mults.size() - 1) * size_t(heads_per_ngram)) return false;
        for (size_t h = 0; h < offsets.size(); ++h) {
            if (vocabs[h] <= 0 || offsets[h] < 0 || offsets[h] > table_rows - vocabs[h]) return false;
        }
        return true;
    }

    std::vector<int64_t> rows(const int* tokens, int begin, int end) const {
        const int first = std::max(begin, static_cast<int>(mults.size()) - 1);
        std::vector<int64_t> result;
        if (first >= end) return result;
        result.resize(size_t(end - first) * offsets.size());
        for (int i = first; i < end; ++i) {
            ple_chunk_hash(tokens, i, nullptr, mults.data(), offsets.data(), vocabs.data(),
                           static_cast<int>(mults.size()), heads_per_ngram, eos,
                           result.data() + size_t(i - first) * offsets.size());
        }
        return result;
    }
};

// Advisory only. Each draft round starts from emitted output, so rejected
// proposals cannot enter the next round's hash. Never fill either cache here.
struct PleDraftHints {
    std::vector<int> tail;

    void begin(const std::vector<int>& output, size_t dilation) {
        const size_t n = std::min(output.size(), dilation);
        tail.assign(output.end() - n, output.end());
    }

    size_t issue(const PlePrefetchHash& hash, const PlePageHints& pages, size_t width,
                 const PleDeviceRows& device, const PleRowCache& host) const {
        if (tail.size() < hash.mults.size()) return 0;
        const int end = static_cast<int>(tail.size());
        size_t issued = 0;
        for (int64_t row : hash.rows(tail.data(), end - 1, end)) {
            if (issued >= pages.depth) break;
            if (device.find(row) >= 0 || host.find(row)) continue;
            pages.hint(row, width);
            ++issued;
        }
        return issued;
    }
};

// Destruction also joins an in-flight read when a prefill unwinds early.
struct PleReadAhead {
    using Work = std::function<void(int, int)>;
    Work read;
    int next = 0, end = 0, chunk = 0, following = 0;
    std::atomic<bool> stop_extra{false};
    std::future<void> pending;

    ~PleReadAhead() {
        stop_extra.store(true, std::memory_order_relaxed);
        if (pending.valid()) pending.wait();
    }

    void start_next() {
        if (!read || next > end || (next == end && !following)) return;
        // After the last gather, the remaining layers can overlap one more window.
        // Its task joins before this window releases the prompt or row cache.
        const int begin = next;
        next += next == end ? following : std::min(chunk, end - next);
        stop_extra.store(false, std::memory_order_relaxed);
        try {
            pending = std::async(std::launch::async, read, begin, next);
        } catch (const std::system_error&) {
            read = {};
        }
    }

    void wait() {
        if (!pending.valid()) return;
        stop_extra.store(true, std::memory_order_relaxed);
        try {
            pending.get();
        } catch (const std::exception&) {
            // Advisory reads can fail. The synchronous reader retries required
            // rows and propagates its own error if they are still unreadable.
            read = {};
        }
    }
};

} // namespace qwen4
