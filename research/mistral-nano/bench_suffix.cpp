// GPU experiment only. Each prompt gets a fresh prefill and its own checkpoint.
#include "nemochonk/engine.hpp"
#include "suffix_trial.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void sync_device() {
    const auto status = hipDeviceSynchronize();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

// Greedy and verify return CPU IDs. On rejection the subsequent call or final
// device sync absorbs the async rollback. Only the warm-up fences it separately.
struct Timed {
    nemo::Engine& engine;
    bool warm;
    double single = 0, accepted = 0, rejected = 0, rollback = 0;
    int decode_greedy(int id) {
        const auto start = Clock::now();
        const int next = engine.decode_greedy(id);
        single += ms(start);
        return next;
    }
    void verify_greedy(std::span<const int> ids, std::span<float> states, std::span<int> winners) {
        const auto start = Clock::now();
        engine.verify_greedy(ids, states, winners);
        (winners[0] == ids[1] && winners[0] != 2 ? accepted : rejected) += ms(start);
    }
    void reject_draft(int keep) {
        const auto start = Clock::now();
        engine.reject_draft(keep);
        if (warm) sync_device();
        rollback += ms(start);
    }
};

#ifdef NANO_Q6_AB
namespace nemo { bool paired_experiment = false; }

static void prefill_ab(nemo::Engine& engine, std::span<const int> prompt, const std::vector<float>& ref) {
    if (ref.size() != 262144 || !std::all_of(ref.begin(), ref.end(), [](float f) { return std::isfinite(f); }))
        throw std::runtime_error("invalid reference logits");
    int pass = -1;
    for (bool paired : {true, false, true, true, false}) {
        nemo::paired_experiment = paired;
        engine.reset();
        sync_device();
        const auto start = Clock::now();
        auto logits = engine.forward(prompt);
        sync_device();
        const double elapsed = ms(start);
        if (logits.size() != ref.size() || std::memcmp(logits.data(), ref.data(), ref.size()*sizeof(float)) ||
            engine.position() != int(prompt.size())) throw std::runtime_error("prefill parity failure");
        std::cerr << "PP," << prompt.size() << ',' << pass++ << ',' << paired << ',' << elapsed << '\n';
    }
}
#endif

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    nemo::Engine target(argv[1], 4096, {.batch = 512, .mtp_steps = 1});
    std::cout << "case,n,pass,minimum,steps,proposed,matched,saved,ms,single_ms,hit_ms,miss_ms,rollback_ms,stop,pp_ms\n";
    int n, count, limit, request = 0;
    while (std::cin >> n >> count >> limit) {
        if (n < 1 || n > 4096 || count < 0 || limit < std::max(count, 1) || limit > 4096-n) return 2;
        std::vector<int> prompt(n), expected(count);
        for (auto& i : prompt) if (!(std::cin >> i)) return 2;
        for (auto& i : expected) if (!(std::cin >> i)) return 2;
        target.reset();
        const auto before = target.traffic();
        sync_device();
        const auto pp_start = Clock::now();
        const auto logits = target.forward(prompt);
        sync_device();
        const double pp = ms(pp_start);
        const int first = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
#ifdef NANO_Q6_AB
        if (n == 2047 || n == 4032) prefill_ab(target, prompt, logits);
#endif
        target.save_prefix();
        int pass = -2;
        for (int minimum : {0, 4, 0, 4, 4, 0}) {
            target.restore_prefix();
            sync_device();
            Timed timed{target, pass < 0};
            const auto start = Clock::now();
            auto t = generate(timed, prompt, first, limit, minimum);
            sync_device();
            const double elapsed = ms(start);
            if (expected.empty()) expected = t.output; // first greedy warm-up on new tasks
            const int steps = int(expected.size()) - 1;
            const bool eos = t.output.back() == 2;
            if (t.output != expected || target.position() != n + steps ||
                (count && eos != (limit > count)) || (!eos && steps+1 != limit) ||
                target.traffic().uploads != before.uploads) {
                std::cerr << "Divergence or expert upload at case " << request << " pass " << pass << '\n';
                return 1;
            }
            std::cout << request << ',' << n << ',' << pass++ << ',' << minimum << ',' << steps << ','
                      << t.proposed << ',' << t.matched << ',' << t.saved << ',' << elapsed << ','
                      << timed.single << ',' << timed.accepted << ',' << timed.rejected << ',' << timed.rollback
                      << ',' << (eos ? "stop" : "length") << ',' << pp << std::endl;
        }
        ++request;
    }
    return request && std::cin.eof() ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
