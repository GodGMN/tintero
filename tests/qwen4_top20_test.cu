#include "../src/qwen4/top20.cuh"
#include "../src/ik2/ik2_sampler.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace qwen4;
using namespace ik2::engine;

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    int vocab = 151937;
    constexpr int rows = 2, capacity = 262145;
    std::vector<float> logits(vocab * rows);
    std::mt19937 gen(123);
    for (int i = 0; i < vocab; ++i) {
        logits[i] = -float(gen() % 128);
        logits[vocab + i] = -float(gen() % 100000) * .001f;
    }
    // Signed zero ties span multiple blocks and straddle the top-k boundary.
    for (int i = 0; i < vocab; i += 23) logits[i] = (i % 2) ? -0.f : 0.f;
    float* device;
    uint64_t *a, *b;
    RankedLogit* out;
    check(cudaMalloc(&device, rows * capacity * sizeof(float)));
    check(cudaMalloc(&a, top20_scratch_bytes(rows, capacity)));
    check(cudaMalloc(&b, top20_scratch_bytes(rows, capacity)));
    check(cudaMalloc(&out, rows * shortlist * sizeof(RankedLogit)));
    auto run = [&](bool wave32 = false) {
        check(cudaMemcpy(device, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        select_top20(device, rows, vocab, a, b, out, nullptr, wave32);
        std::vector<RankedLogit> host(rows * shortlist);
        check(cudaMemcpy(host.data(), out, host.size() * sizeof(RankedLogit), cudaMemcpyDeviceToHost));
        return host;
    };
    auto host = run();
    SampleCfg cfg;
    cfg.top_k = 20;
    cfg.temp = 1;
    cfg.top_p = .95;
    for (int row = 0; row < rows; ++row) {
        auto full = logit_candidates(logits.data() + row * vocab, vocab, cfg, PenaltyHistory{});
        std::sort(full.begin(), full.end(), better_logit);
        std::vector<std::pair<float, int>> compact;
        for (int i = 0; i < shortlist; ++i) {
            auto entry = host[row * shortlist + i];
            if (entry.id != full[i].second || std::memcmp(&entry.score, &full[i].first, sizeof(float))) return 1;
            compact.emplace_back(entry.score, entry.id);
        }
        if (sample_dist(compact, cfg) != sample_dist(full, cfg)) return 2;
        std::mt19937_64 lhs(1729), rhs(1729);
        for (int i = 0; i < 32; ++i)
            if (pick_weighted(full, cfg, lhs) != pick_weighted(compact, cfg, rhs)) return 3;
    }
    for (float invalid : {NAN, INFINITY, -INFINITY}) {
        logits.back() = invalid;
        if (run()[shortlist].id != -1) return 4;
    }
#ifdef STRATA_USE_HIP
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0) {
        auto compare = [&] {
            const auto ref = run(), got = run(true);
            for (size_t i = 0; i < ref.size(); ++i)
                if (ref[i].id != got[i].id || std::memcmp(&ref[i].score, &got[i].score, sizeof(float)))
                    throw std::runtime_error("Wave32 top20 mismatch");
        };
        // Cover padding, both merge levels and the fallback beyond 256 tiles.
        for (int n : {1, 19, 20, 33, 1023, 1024, 1025, 16384, 16385, 248320, 262144, capacity}) {
            vocab = n;
            logits.resize(rows * n);
            for (int i = 0; i < n; ++i) {
                logits[i] = i % 2 ? -0.f : 0.f;
                logits[n + i] = float(int(gen() % 101) - 50);
            }
            logits.back() = 100.f;
            compare();
            for (float invalid : {NAN, INFINITY, -INFINITY}) {
                logits.back() = invalid;
                compare();
            }
        }
    }
#endif
    std::puts("top20 scores, ids, invalid tails, distributions and seeded samples match");
}
