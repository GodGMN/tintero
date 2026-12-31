#pragma once

// Host-only prompt identity shared by the GPU slots and the checkpoint store.
#include "model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace glimmer {

// Projected picture rows for one request. Each run of patch tokens in the
// prompt takes the rows of the next SVE1 record.
struct ImageRows {
    static constexpr int patch = 200092;
    struct Span { int pos, count; size_t offset; };
    std::vector<Span> spans;
    std::vector<float> data;

    bool read(const std::string& path, const std::vector<int>& prompt) {
        std::ifstream file(path, std::ios::binary);
        if (!file) return false;
        for (int i = 0; i < int(prompt.size()); ++i) {
            if (prompt[i] != patch) continue;
            int32_t h[5];
            if (!file.read(reinterpret_cast<char*>(h), sizeof(h)) || h[0] != 0x31455653 ||
                h[1] <= 0 || h[1] > int(prompt.size()) - i || h[4] != width ||
                h[2] <= 0 || h[3] <= 0 || int64_t(h[2]) * h[3] != h[1]) return false;
            const int n = h[1];
            for (int j = 0; j < n; ++j) if (prompt[i + j] != patch) return false;
            const size_t offset = data.size(), count = size_t(n) * width;
            spans.push_back({i, n, offset});
            data.resize(offset + count);
            if (!file.read(reinterpret_cast<char*>(data.data() + offset), count * sizeof(float))) return false;
            i += n - 1;
        }
        return !spans.empty() && file.peek() == EOF;
    }

    // The IDs that identify a cached prefix. Different pictures share the same
    // patch ID, so each patch gets a negative ID derived from all rows of its
    // picture. No token has a negative ID, and every tier can keep comparing
    // and storing plain integers.
    std::vector<int> key(const std::vector<int>& prompt) const {
        auto mix = [](uint64_t v) {
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
            return v ^ (v >> 31);
        };
        std::vector<int> ids = prompt;
        for (const auto& span : spans) {
            uint64_t hash = mix(uint64_t(span.count));
            const float* rows = data.data() + span.offset;
            for (size_t i = 0; i < size_t(span.count) * width; i += 2) {
                uint64_t word;
                static_assert(width % 2 == 0 && sizeof(word) == 2 * sizeof(float));
                std::memcpy(&word, rows + i, sizeof(word));
                hash = mix(hash ^ word) + 0x9e3779b97f4a7c15ull;
            }
            for (int j = 0; j < span.count; ++j)
                ids[span.pos + j] = int(uint32_t(mix(hash + j)) | 0x80000000u);
        }
        return ids;
    }
};

struct PromptKey {
    std::vector<int> ids;
    int first = -1;
    int earliest = 0;
    // Mindfall MongrelKV prefix isolation: isolated slots never match, alias, or leak into text prefix caches.
    bool mongrel_kv_isolated = false;
    uint64_t isolation_tag = 0;

    int match(const std::vector<int>& prompt, int chunk) const {
        if (mongrel_kv_isolated) return 0;
        auto mismatch = std::mismatch(ids.begin(), ids.end(), prompt.begin(), prompt.end());
        const int common = int(mismatch.first - ids.begin());
        if (first >= 0 && common == int(prompt.size()) && common == int(ids.size())) return common;
        // Keep the same prefill shapes and absolute positions as a cold run.
        // A shorter prompt needs its final block to produce a new prediction.
        const int aligned = std::min(common, int(prompt.size()) - 1) / chunk * chunk;
        return earliest <= std::max(0, aligned + 1 - window) ? aligned : 0;
    }

    // Global rows of a common start survive any later prompt or rewind.
    int common(const std::vector<int>& prompt) const {
        if (mongrel_kv_isolated) return 0;
        return int(std::mismatch(ids.begin(), ids.end(), prompt.begin(), prompt.end()).first - ids.begin());
    }

    // Tokens a slot saves by taking this prompt, less those it would discard.
    // Zero leaves the choice to recency, so a short shared start does not
    // replace a resident conversation while another slot is free.
    int worth(int kept) const { return std::max(0, 2 * kept - int(ids.size())); }
    int gain(const std::vector<int>& prompt, int chunk) const {
        if (mongrel_kv_isolated) return 0;
        return worth(match(prompt, chunk));
    }
};

} // namespace glimmer
