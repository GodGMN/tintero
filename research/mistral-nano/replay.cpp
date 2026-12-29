// Offline replay for audit.py. Cache decisions and suffix predictions are independent.
// The mock preserves byte budgets, without emulating state contents or GPU latency.
#include "nemochonk/model.hpp"
#include "nemochonk/prefix_cache.hpp"
#include "suffix_trial.hpp"

#include <iostream>

struct Dummy {
    size_t state_bytes() const { return 32 * (nemo::state_size + nemo::channels * 3) * sizeof(float); }
    size_t row_layers() const { return 8; }
    size_t row_bytes() const { return 8 * 640 * 2; }
    void reset() {}
    void save_prefix() {}
    void restore_prefix() {}
    void read_state(std::span<uint8_t>, bool) const {}
    void write_state(std::span<const uint8_t>, size_t) {}
    void read_rows(size_t, size_t, uint8_t*) {}
    void write_rows(size_t, size_t, const uint8_t*) {}
};

// Supply recorded target IDs only after each decision. A rejected second
// row has no valid recorded winner. The sentinel must never be emitted.
struct Recorded {
    std::span<const int> ids;
    size_t cursor = 1;
    int decode_greedy(int anchor) {
        if (cursor >= ids.size() || ids[cursor-1] != anchor) throw std::runtime_error("bad anchor");
        return ids[cursor++];
    }
    void verify_greedy(std::span<const int> window, std::span<float>, std::span<int> winners) {
        winners[0] = decode_greedy(window[0]);
        winners[1] = winners[0] == window[1] && cursor < ids.size() ? ids[cursor] : -1;
        ++cursor;
    }
    void reject_draft(int) { --cursor; }
};

int main() {
    nemo::PrefixCache bare({}, 512);
    nemo::PrefixCache defaults({512u << 20, true}, 512);
    Dummy device;
    int prompt_len, count, limit;
    while (std::cin >> prompt_len >> count >> limit) {
        if (prompt_len < 1 || count < 1 || limit < count) return 2;
        std::vector<int> prompt(prompt_len), output(count);
        for (auto& id : prompt) if (!(std::cin >> id)) return 2;
        for (auto& id : output) if (!(std::cin >> id)) return 2;
        for (auto* cache : {&bare, &defaults}) {
            const size_t reused = cache->begin(device, prompt);
            for (size_t i = reused; i < prompt.size();) {
                const size_t chunk = cache->next(prompt.size());
                cache->advance(device, std::span(prompt).subspan(i, chunk), prompt);
                i += chunk;
            }
            cache->finish(device, std::vector<float>(nemo::vocab));
            for (int i = 0; i + 1 < count; ++i) cache->decoded(output[i]);
            std::cout << reused << ' ';
        }
        for (int minimum : {6, 4}) {
            Recorded target{output};
            auto t = generate(target, prompt, output.front(), limit, minimum);
            if (t.output != output || target.cursor != output.size()) return 3;
            std::cout << t.proposed << ' ' << t.matched << ' ' << t.saved << (minimum == 4 ? '\n' : ' ');
        }
    }
    return std::cin.eof() ? 0 : 2;
}
