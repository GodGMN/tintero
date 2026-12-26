// Optional HIP experiment. Not built or called by audit.py or Tintero.
// Read the same fixtures as replay.cpp. Compare both modes against every
// original greedy ID. One prefill per request, then ABBA on its checkpoint.
#include "nemochonk/engine.hpp"
#include "suffix_trial.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <iostream>
#include <stdexcept>

static void sync_device() {
    const auto status = hipDeviceSynchronize();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    nemo::Engine target(argv[1], 4096, {.batch = 512, .mtp_steps = 1});
    std::cout << "case,pass,minimum,steps,proposed,matched,saved,ms\n";
    int n, count, limit, request = 0;
    while (std::cin >> n >> count >> limit) {
        if (n < 1 || n > 4096 || count < 1 || limit < count || limit > 4096-n) return 2;
        std::vector<int> prompt(n), expected(count);
        for (auto& i : prompt) if (!(std::cin >> i)) return 2;
        for (auto& i : expected) if (!(std::cin >> i)) return 2;
        target.reset();
        const auto before = target.traffic();
        const auto logits = target.forward(prompt);
        const int first = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        target.save_prefix();
        int pass = -2; // Warm both paths before collecting paired timings.
        for (int minimum : {0, 4, 0, 4, 4, 0}) {
            target.restore_prefix();
            sync_device();
            const auto start = std::chrono::steady_clock::now();
            auto t = generate(target, prompt, first, limit, minimum);
            sync_device();
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            if (t.output != expected || target.position() != n + count - 1 ||
                target.traffic().uploads != before.uploads) {
                std::cerr << "Divergence or expert upload at case " << request << " pass " << pass << '\n';
                return 1;
            }
            std::cout << request << ',' << pass++ << ',' << minimum << ',' << count - 1 << ','
                      << t.proposed << ',' << t.matched << ',' << t.saved << ',' << elapsed.count() << std::endl;
        }
        ++request;
    }
    return request && std::cin.eof() ? 0 : 2;
}
