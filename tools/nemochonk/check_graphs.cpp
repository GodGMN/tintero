// Check hidden states, complete logits and rollback across graph buckets.
// Supply 250 Ki real token IDs on stdin or use --synthetic for the 1 Mi probe.
#include "synthetic_kv.hpp"
#include <string_view>
#include "../../src/nemochonk/model.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
    using namespace nemo;
    const bool synthetic = argc == 3 && std::string_view(argv[2]) == "--synthetic";
    if (!synthetic && argc != 2) return 2;
    const int context = synthetic ? 1048576 : 256000;
    std::vector<int> ids;
    if (synthetic) {
        ids.resize(context);
        for (int i = 0; i < context; ++i) ids[i] = 1000 + i % 512;
    } else {
        for (int id; std::cin >> id;) ids.push_back(id);
        if (!std::cin.eof() || ids.size() != size_t(context)) return 2;
    }
    std::span<const int> input(ids);
    Engine gpu(argv[1], context, {.batch = 512, .mtp_steps = 3, .suffix_steps = 15});
    if (synthetic) fill_synthetic_kv(gpu);
    std::vector<float> states(4*width);
    std::vector<int> ends{4100, 8196, 16388, 32772, 65540, context};
    if (synthetic)
        ends = {36, 260, 2052, 4100, 8196, 16388, 32772, 65540, 131076, 262148, 524292, 786436, context};
    for (int end : ends) {
        const int start = end-16;
        if (synthetic) gpu.write_state(std::vector<uint8_t>(gpu.state_bytes()), start);
        while (gpu.position() < start) {
            int n = std::min(16384, start-gpu.position());
            gpu.forward(input.subspan(gpu.position(), n), false);
            std::cout << "prefix " << gpu.position() << std::endl;
        }
        gpu.save_prefix();
        auto window = input.subspan(start, 16);
        std::vector<float> ref, pair_states(16*width);
        for (int i = 0; i < 16; i += 2) {
            auto rows = gpu.verify(window.subspan(i, 2), std::span(pair_states).subspan(i*width, 2*width));
            ref.insert(ref.end(), rows.begin(), rows.end());
        }
        if (ref.size() != 16*vocab ||
            !std::all_of(ref.begin(), ref.end(), [](float f) { return std::isfinite(f); })) return 1;
        auto check = [&](int i, int n, const std::vector<float>& rows) {
            if (gpu.position() != start+i+n || rows.size() != size_t(n*vocab) ||
                std::memcmp(rows.data(), ref.data()+i*vocab, rows.size()*sizeof(float))) {
                std::cerr << "mismatch at " << start+i << " rows=" << n << "\n";
                std::exit(1);
            }
        };
        gpu.restore_prefix();
        for (int i = 0; i < 16; ++i) {
            check(i, 1, gpu.forward(window.subspan(i, 1), true, std::span(states).first(width)));
            if (std::memcmp(states.data(), pair_states.data()+i*width, width*sizeof(float))) {
                std::cerr << "draft input mismatch at " << start+i << "\n";
                return 1;
            }
        }
        gpu.restore_prefix();
        check(0, 16, gpu.verify(window, {}));
        gpu.reject_draft(12);
        check(13, 3, gpu.verify(window.last(3), {}));
        gpu.restore_prefix();
        check(0, 8, gpu.verify(window.first(8), {}));
        gpu.reject_draft(4);
        check(5, 3, gpu.verify(window.subspan(5,3), {}));
        for (int n : {5, 6, 7}) {
            gpu.restore_prefix();
            std::vector<float> draft_states(n*width);
            check(0, n, gpu.verify(window.first(n), draft_states));
            if (std::memcmp(draft_states.data(), pair_states.data(), n*width*sizeof(float))) return 1;
            gpu.reject_draft(n-2);
            check(n-1, n, gpu.verify(window.subspan(n-1, n), {}));
        }
        // A rejected second row must leave the anchor's GDP and convolution
        // history intact when the next pair overwrites the rejected KV entry.
        gpu.restore_prefix();
        std::array<int, 2> rejected{window[0], (window[1]+1) % vocab};
        auto pair = std::span(states).first(2*width);
        gpu.verify(rejected, pair);
        gpu.reject_draft(0);
        check(1, 2, gpu.verify(window.subspan(1, 2), pair));
        gpu.restore_prefix();
        for (int i = 0; i < 16; ++i) {
            auto row = ref.begin()+i*vocab;
            const int id = gpu.decode_greedy(window[i]);
            if (gpu.position() != start+i+1 || id != std::max_element(row, row+vocab)-row) {
                std::cerr << "single-token greedy mismatch at " << start+i << "\n";
                return 1;
            }
        }
        gpu.restore_prefix();
        for (int i = 0; i < 16; i += 4) check(i, 4, gpu.verify(window.subspan(i, 4), states));

        for (int accepted = 0; accepted < 2; ++accepted) {
            gpu.restore_prefix();
            gpu.verify(window.first(3), std::span(states).first(3*width));
            gpu.reject_draft(accepted);
            check(accepted+1, 3, gpu.verify(window.subspan(accepted+1, 3), std::span(states).first(3*width)));
        }

        gpu.restore_prefix();
        std::array<int, 4> draft;
        std::copy_n(window.begin(), 4, draft.begin());
        draft[2] = (draft[2]+1) % vocab;
        gpu.verify(draft, states);
        gpu.reject_draft(1);
        check(2, 4, gpu.verify(window.subspan(2, 4), states));

        gpu.restore_prefix();
        for (int i = 0; i < 16; i += 4) {
            std::array<int, 4> winners;
            gpu.verify_greedy(window.subspan(i, 4), states, winners);
            for (int j = 0; j < 4; ++j) {
                auto row = ref.begin()+(i+j)*vocab;
                if (winners[j] != std::max_element(row, row+vocab)-row) return 1;
            }
        }
        if (gpu.position() != end || gpu.traffic().uploads) return 1;
        std::cout << "matched logits, rollback and greedy IDs through " << end << std::endl;
    }
}
