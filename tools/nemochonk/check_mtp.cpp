// Exercise both verification outcomes against the single-token target.
// Input lines use the same prefix length and forced token format as logits.cpp.
#include "../../src/nemochonk/engine.hpp"
#include "../../src/nemochonk/model.hpp"

#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) return 2;
    const int depth = argc >= 3 ? std::stoi(argv[2]) : 1;
    const int batch = argc == 4 ? std::stoi(argv[3]) : 512;
    if (depth < 1 || depth > 7 || batch <= depth || batch > nemo::max_chunk) return 2;
    using namespace nemo;
    Engine gpu(argv[1], 4096, {.batch = batch, .mtp_steps = depth});
    size_t failures = 0, checks = 0;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        int prefix, token;
        if (!(input >> prefix) || prefix < 1) return 2;
        std::vector<int> ids;
        while (input >> token) ids.push_back(token);
        if (!input.eof() || ids.size() < size_t(prefix) + depth + 2) return 2;
        auto prompt = std::span(ids).first(prefix);
        gpu.reset();
        // Compare every shifted state sent to the worker with synchronous
        // readback, including the first carry and the final decode input.
        std::vector<float> expected((prefix+1)*width), previous(width);
        auto logits = gpu.forward(prompt, true, std::span(expected).subspan(width));
        gpu.reset();
        std::atomic_bool stop{false};
        size_t sent = 0;
        auto actual = gpu.prefill_mtp(prompt, previous, stop,
            [&](std::span<const int> chunk, std::span<const float> states) {
                if (chunk.empty() || sent+chunk.size() > prompt.size() ||
                    !std::equal(chunk.begin(), chunk.end(), prompt.begin()+sent) ||
                    states.size() != chunk.size()*width ||
                    std::memcmp(states.data(), expected.data()+sent*width, states.size_bytes()))
                    throw std::runtime_error("MTP prefill chunk mismatch");
                sent += chunk.size();
            });
        if (sent != prompt.size() || gpu.position() != prefix ||
            std::memcmp(previous.data(), expected.data()+prefix*width, width*sizeof(float)) ||
            actual.size() != vocab || std::memcmp(actual.data(), logits.data(), vocab*sizeof(float))) {
            std::cerr << "prefill mismatch at " << prefix << "\n";
            return 1;
        }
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
