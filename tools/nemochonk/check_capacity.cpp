// Decode latency probe. Synthetic KV rows exercise memory traffic and selection,
// but say nothing about retrieval quality or time to ingest a real prompt.
#include "synthetic_kv.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    constexpr int capacity = 1048576, steps = 32;
    nemo::Engine gpu(argv[1], capacity, {.batch = 512});
    std::vector<uint8_t> state(gpu.state_bytes(), 0);
    fill_synthetic_kv(gpu);
    using Clock = std::chrono::steady_clock;
    for (int end : {4096, 32768, 65536, 131072, 256000, 262144, 524288, 786432, capacity}) {
        std::vector<int> reference;
        for (int pass = 0; pass < 4; ++pass) {
            gpu.write_state(state, end-steps);
            std::vector<int> output;
            auto start = Clock::now();
            for (int j = 0; j < steps; ++j) output.push_back(gpu.decode_greedy(1000+j));
            const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
            if (gpu.position() != end || (pass && reference != output)) return 1;
            if (!pass) reference = output;
            std::cout << "synthetic " << end << ' ' << pass << ' ' << steps/seconds;
            if (!pass) for (int token : output) std::cout << ' ' << token;
            std::cout << std::endl;
        }
    }
}
