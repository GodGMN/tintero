#include "../src/qwen4/cpu_experts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace qwen4::cpu;

int main() {
    if (!available()) {
        std::puts("Skipping Qwen4 host experts: AVX2, FMA and F16C required");
        return 77;
    }
    constexpr int k = 256;
    std::mt19937 rng(154);
    for (uint32_t type : {10u, 11u, 12u, 13u, 14u, 16u, 17u, 18u, 21u, 22u, 23u, 29u}) {
        if (!supported(type)) throw std::runtime_error("missing expert quantization");
        const size_t rb = row_bytes(type, k);
        std::vector<uint8_t> weights(rb * k);
        for (auto& v : weights) v = static_cast<uint8_t>(rng());
        for (int r = 0; r < k; ++r) {
            // Small, finite FP16 scales for the synthetic blocks.
            auto* blk = weights.data() + r * rb;
            if (type == 10u) {
                blk[80] = 0; blk[81] = 0x08;
                blk[82] = 0; blk[83] = 0x0c;
            } else if (type == 11u) {
                blk[108] = 0; blk[109] = 0x08;
            } else if (type == 14u) {
                blk[208] = 0; blk[209] = 0x08;
            } else if (type == 29u) {
                // IQ1_M spreads the 16-bit fp16 d across the high nibbles of sc[1,3,5,7].
                // 0x0800 -> nibbles 0, 0, 8, 0.
                blk[49] = (blk[49] & 0x0Fu) | 0x00u;
                blk[51] = (blk[51] & 0x0Fu) | 0x00u;
                blk[53] = (blk[53] & 0x0Fu) | 0x80u;
                blk[55] = (blk[55] & 0x0Fu) | 0x00u;
            } else {
                blk[0] = 0;
                blk[1] = 0x08;
                if (type == 12u || type == 13u) {
                    blk[2] = 0;
                    blk[3] = 0x0c;
                }
            }
        }
        if (!(self_check(type, weights.data(), rb, k, k) < 1e-3))
            throw std::runtime_error("AVX2 and scalar products disagree");

        const LayerDesc layer{type, type, type, rb, rb, rb, k, k};
        std::vector<float> hidden(k * kMaxTokens), expected(k * kMaxTokens), parts(k * kMaxTokens);
        for (auto& v : hidden) v = (int(rng() % 200) - 100) / 100.0f;
        ExpertJob job{};
        job.gate = job.up = job.down = weights.data();
        job.nt = 1;
        job.slot[0] = 0;
        for (int i = 0; i < kMaxTokens; ++i) {
            job.token[0] = i;
            run_layer(layer, &job, 1, hidden.data(), kMaxTokens, expected.data() + i * k, 1);
        }
        for (int n : {1, 2, 3, 4, kMaxTokens}) {
            job.nt = n;
            for (int t = 0; t < n; ++t) {
                job.token[t] = t;
                job.slot[t] = n - 1 - t;
            }
            for (int rep = 0; rep < 20; ++rep) {
                std::fill(parts.begin(), parts.end(), std::numeric_limits<float>::quiet_NaN());
                run_layer(layer, &job, 1, hidden.data(), n, parts.data(), 4, rep % 2 ? 2000 : 0);
                for (int t = 0; t < n; ++t) {
                    const float* ref = expected.data() + t * k;
                    if (!std::equal(ref, ref + k, parts.data() + job.slot[t] * k))
                        throw std::runtime_error("incorrect host expert slot");
                }
            }
        }
    }
    std::puts("Qwen4 host expert products and threaded slot placement passed");
}
