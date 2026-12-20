// Compare the single-row and four-row HIP graphs with uncaptured two-row
// verification on the same live KV cache. Read 250 Ki token IDs from stdin.
#include "../../src/nemochonk/engine.hpp"
#include "../../src/nemochonk/model.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
    using namespace nemo;
    constexpr int context = 256000;
    std::vector<int> ids;
    for (int id; std::cin >> id;) ids.push_back(id);
    if (argc != 2 || !std::cin.eof() || ids.size() != context) return 2;
    std::span<const int> input(ids);
    Engine gpu(argv[1], context, {.batch = 512, .mtp_steps = 3});
    std::vector<float> states(4*width);
    for (int end : {4100, 8196, 16388, 32772, 65540, context}) {
        const int start = end-8;
        while (gpu.position() < start) {
            int n = std::min(16384, start-gpu.position());
            gpu.forward(input.subspan(gpu.position(), n), false);
            std::cout << "prefix " << gpu.position() << std::endl;
        }
        gpu.save_prefix();
        auto window = input.subspan(start, 8);
        std::vector<float> ref;
        for (int i = 0; i < 8; i += 2) {
            auto rows = gpu.verify(window.subspan(i, 2), std::span(states).first(2*width));
            ref.insert(ref.end(), rows.begin(), rows.end());
        }
        if (ref.size() != 8*vocab ||
            !std::all_of(ref.begin(), ref.end(), [](float f) { return std::isfinite(f); })) return 1;
        auto check = [&](int i, int n, const std::vector<float>& rows) {
            if (gpu.position() != start+i+n || rows.size() != size_t(n*vocab) ||
                std::memcmp(rows.data(), ref.data()+i*vocab, rows.size()*sizeof(float))) {
                std::cerr << "mismatch at " << start+i << " rows=" << n << "\n";
                std::exit(1);
            }
        };
        gpu.restore_prefix();
        for (int i = 0; i < 8; ++i) check(i, 1, gpu.forward(window.subspan(i, 1)));
        gpu.restore_prefix();
        for (int i = 0; i < 8; ++i) {
            auto row = ref.begin()+i*vocab;
            const int id = gpu.decode_greedy(window[i]);
            if (gpu.position() != start+i+1 || id != std::max_element(row, row+vocab)-row) {
                std::cerr << "single-token greedy mismatch at " << start+i << "\n";
                return 1;
            }
        }
        gpu.restore_prefix();
        for (int i = 0; i < 8; i += 4) check(i, 4, gpu.verify(window.subspan(i, 4), states));

        gpu.restore_prefix();
        std::array<int, 4> draft;
        std::copy_n(window.begin(), 4, draft.begin());
        draft[2] = (draft[2]+1) % vocab;
        gpu.verify(draft, states);
        gpu.reject_draft(1);
        check(2, 4, gpu.verify(window.subspan(2, 4), states));

        gpu.restore_prefix();
        for (int i = 0; i < 8; i += 4) {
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
