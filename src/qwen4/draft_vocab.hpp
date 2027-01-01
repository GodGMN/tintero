#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qwen4 {

// A raw little-endian .u32 file refers to the original Qwen4 BPE IDs. It
// restricts only the MTP screen. Target logits and embeddings stay in ID order.
struct DraftVocab {
    static constexpr int tokens = 248320;
    static constexpr int max_fifo = 8192;
    std::vector<int> ids;
    int fifo = 0;

    static int parse_fifo(std::string_view text) {
        if (text.empty()) return 0;
        int n = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end || n < 0 || n > max_fifo)
            throw std::invalid_argument("TINTERO_QWEN4_DRAFT_FIFO must be 0..8192");
        return n;
    }

    static DraftVocab load(const std::string& path, int capacity, int candidates) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input) throw std::runtime_error("cannot open Qwen4 draft vocabulary: " + path);
        const std::streamoff bytes = input.tellg();
        if (bytes <= 0 || bytes % 4 || bytes > 4 * tokens || capacity < 0 || capacity > max_fifo ||
            bytes / 4 + capacity > tokens || bytes / 4 <= candidates)
            throw std::invalid_argument("invalid Qwen4 draft vocabulary size or FIFO capacity");
        std::vector<uint8_t> data(static_cast<size_t>(bytes));
        if (!input.seekg(0).read(reinterpret_cast<char*>(data.data()), bytes))
            throw std::runtime_error("short read of Qwen4 draft vocabulary");
        DraftVocab result;
        result.fifo = capacity;
        result.ids.reserve(data.size() / 4);
        std::vector<uint8_t> seen(tokens);
        for (size_t i = 0; i < data.size(); i += 4) {
            const uint32_t id = data[i] | (uint32_t(data[i+1]) << 8) | (uint32_t(data[i+2]) << 16) |
                                (uint32_t(data[i+3]) << 24);
            if (id >= tokens || seen[id])
                throw std::invalid_argument("out-of-range or duplicate Qwen4 draft vocabulary ID");
            seen[id] = 1;
            result.ids.push_back(static_cast<int>(id));
        }
        // Raw bytes, control and user-defined markers, excluding PAD fillers.
        if (std::find(seen.begin(), seen.begin() + 256, 0) != seen.begin() + 256 ||
            std::find(seen.begin() + 248044, seen.begin() + 248077, 0) != seen.begin() + 248077)
            throw std::invalid_argument("Qwen4 draft vocabulary is missing byte or control IDs");
        return result;
    }
};

// Owned by the generation coroutine, so alternating slots cannot learn from
// each other. Only actual prompt and emitted IDs enter the ring.
class DraftFifo {
    std::vector<uint8_t> present_;
    std::vector<int> ring_;
    size_t next_ = 0, dirty_ = 0;
    bool fresh_ = true;

public:
    explicit DraftFifo(const DraftVocab& table) : present_(DraftVocab::tokens), ring_(table.fifo, -1) {
        for (int id : table.ids) present_[id] = 1;
    }

    // Keep frequent prompt tokens near the end so new output evicts
    // less frequent entries first. Break ties by most recent occurrence.
    void seed_project(const std::vector<int>& prompt) {
        if (ring_.empty()) return;
        std::vector<int> counts(present_.size()), ids;
        std::vector<size_t> last(present_.size());
        for (size_t i = 0; i < prompt.size(); ++i) {
            const int id = prompt[i];
            if (static_cast<unsigned>(id) >= present_.size() || present_[id]) continue;
            if (!counts[id]++) ids.push_back(id);
            last[id] = i;
        }
        const size_t n = std::min(ids.size(), ring_.size());
        std::partial_sort(ids.begin(), ids.begin() + n, ids.end(), [&](int a, int b) {
            return counts[a] != counts[b] ? counts[a] > counts[b] : last[a] > last[b];
        });
        for (size_t i = n; i; --i) push(ids[i - 1]);
    }

    void push(int id) {
        if (ring_.empty() || static_cast<unsigned>(id) >= present_.size() || present_[id]) return;
        int& victim = ring_[next_ % ring_.size()];
        if (victim >= 0) present_[victim] = 0;
        victim = id;
        present_[id] = 1;
        ++next_;
        dirty_ = std::min(dirty_ + 1, ring_.size());
    }

    size_t size() const { return std::min(next_, ring_.size()); }

    // One contiguous write, or two on wrap. A slot switch restores the
    // request's whole ring. Even an empty new request must reset the GPU count.
    template<class Write>
    bool flush(bool switched, Write write) {
        if (!fresh_ && !switched && !dirty_) return false;
        if (fresh_ || switched || dirty_ == ring_.size()) {
            if (size()) write(0, ring_.data(), size());
        } else {
            const size_t start = (next_ - dirty_) % ring_.size();
            const size_t count = std::min(dirty_, ring_.size() - start);
            write(start, ring_.data() + start, count);
            if (dirty_ > count) write(0, ring_.data(), dirty_ - count);
        }
        dirty_ = 0;
        fresh_ = false;
        return true;
    }
};

} // namespace qwen4
