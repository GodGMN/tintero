// Exercise both verification outcomes against the single-token target.
// Input lines use the same prefix length and forced token format as logits.cpp.
#include "../../src/nemochonk/engine.hpp"
#include "../../src/nemochonk/model.hpp"

#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const int depth = argc == 3 ? std::stoi(argv[2]) : 1;
    if (depth < 1 || depth > 3) return 2;
    using namespace nemo;
    Engine gpu(argv[1], 4096, {.batch = 512, .mtp_steps = depth});
    size_t failures = 0, checks = 0;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        int prefix, token;
        if (!(input >> prefix) || prefix < 1) return 2;
        std::vector<int> ids;
        while (input >> token) ids.push_back(token);
        if (!input.eof() || ids.size() < size_t(prefix) + depth + 2) return 2;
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
        std::vector<float> states((depth + 1) * width);
        // Reject at every possible index and also exercise full acceptance.
        // Compare later rows too, so a bad rollback cannot pass unnoticed.
        for (int keep = 0; keep <= depth; ++keep) {
            gpu.restore_prefix();
            int i = 0;
            while (i + depth < int(forced.size())) {
                std::vector<int> window(forced.begin() + i, forced.begin() + i + depth + 1);
                if (keep < depth) window[keep+1] = (window[keep+1] + 1) % vocab;
                auto rows = gpu.verify(window, states);
                for (int j = 0; j <= keep; ++j)
                    check(std::span(rows).subspan(j*vocab, vocab), i+j, j ? "accepted" : "anchor");
                if (keep < depth) gpu.reject_draft(keep);
                i += keep + 1;
                if (gpu.position() != prefix + i) return 1;
            }
            for (; i < int(forced.size()); ++i) check(gpu.forward(forced.subspan(i, 1)), i, "tail");
        }
    }
    std::cout << checks << " target rows, " << failures << " mismatches\n";
    return failures || !checks;
}
