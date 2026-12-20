// Exercise both verification outcomes against the single-token target.
// Input lines use the same prefix length and forced token format as logits.cpp.
#include "../../src/nemochonk/engine.hpp"
#include "../../src/nemochonk/model.hpp"

#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using namespace nemo;
    Engine gpu(argv[1], 4096, {.batch = 512, .mtp = true});
    size_t failures = 0, checks = 0;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        int prefix, token;
        if (!(input >> prefix) || prefix < 1) return 2;
        std::vector<int> ids;
        while (input >> token) ids.push_back(token);
        if (!input.eof() || ids.size() < size_t(prefix) + 3) return 2;
        gpu.reset();
        gpu.forward(std::span(ids).first(prefix), false);
        gpu.save_prefix();
        auto forced = std::span(ids).subspan(prefix);
        std::vector<std::vector<float>> ref;
        for (auto& id : forced) ref.push_back(gpu.forward({&id, 1}));
        auto check = [&](std::span<const float> row, int step, const char* path) {
            ++checks;
            if (row.size() != vocab ||
                !std::all_of(row.begin(), row.end(), [](float f) { return std::isfinite(f); }) ||
                std::memcmp(row.data(), ref[step].data(), row.size_bytes())) {
                std::cerr << "mismatch " << prefix << " step " << step << " " << path << "\n";
                ++failures;
            }
        };
        std::vector<float> states(2 * width);
        for (bool reject : {false, true}) {
            gpu.restore_prefix();
            int i = 0;
            while (i + 1 < int(forced.size())) {
                int next = reject ? (forced[i + 1] + 1) % vocab : forced[i + 1];
                auto pair = gpu.verify(forced[i], next, states);
                check(std::span(pair).first(vocab), i, "anchor");
                ++i;
                if (reject)
                    gpu.reject_draft();
                else {
                    check(std::span(pair).last(vocab), i, "accepted");
                    ++i;
                }
                if (gpu.position() != prefix + i) return 1;
            }
            if (i < int(forced.size())) check(gpu.forward(forced.last(1)), i, "tail");
        }
    }
    std::cout << checks << " target rows, " << failures << " mismatches\n";
    return failures || !checks;
}
