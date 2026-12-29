// Host model of the packed Q6_K reduction. Inputs to the reduction are
// independent FP32 partial sums, not model logits or GPU execution results.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

using Lanes = std::array<float, 32>;

float reference(Lanes x) {
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < d; ++i) x[i] += x[i + d];
    return x[0];
}

float paired(const Lanes& x) {
    float dot[4];
    for (int r = 0; r < 4; ++r) {
        float part[4];
        for (int w = 0; w < 4; ++w) part[w] = x[4*w+r] + x[4*w+r+16];
        dot[r] = (part[0] + part[2]) + (part[1] + part[3]);
    }
    return (dot[0] + dot[2]) + (dot[1] + dot[3]);
}

int main() {
    // All supported packed tile tails, including the extra tile of an odd grid.
    for (int n = 384; n <= 512; ++n) {
        int writes[512][16]{};
        const int half_grid = ((n + 15) / 16 + 1) / 2;
        for (int tile = 0; tile < 2 * half_grid; ++tile)
            for (int w = 0; w < 4; ++w)
                for (int lane = 0; lane < 32; ++lane)
                    for (int t : {0, 4}) {
                        const int token = 16 * tile + (lane / 16) * 8 + w + t;
                        if (token < n) ++writes[token][lane % 16];
                    }
        for (int i = 0; i < n; ++i)
            for (int count : writes[i])
                if (count != 1) throw std::runtime_error("incomplete or overlapping tile");
    }
    std::mt19937 gen(20261226);
    for (int i = 0; i < 32768; ++i) {
        Lanes x{};
        for (float& v : x) {
            // Finite normal inputs with cancellation and widely varying magnitudes.
            const uint32_t bits = (gen() & 0x807fffffu) | ((96u + gen() % 64u) << 23);
            v = std::bit_cast<float>(bits);
        }
        if (std::bit_cast<uint32_t>(reference(x)) != std::bit_cast<uint32_t>(paired(x)))
            throw std::runtime_error("FP32 mismatch");
    }
    // A single K16 dot with a single scale can change rounding even on one nonzero slice.
    const int w[] = {-32,31,21,-4,12,6,13,16,-24,13,25,-20,11,18,16,-22};
    const float scale = (1025.f/1024.f) * (1026.f/1024.f);
    Lanes x{};
    int dot = 0;
    for (int r = 0; r < 4; ++r) {
        int dot4 = 0;
        for (int i = r*4; i < 4*r+4; ++i) dot4 += (127-i) * w[i];
        x[r] = dot4 * scale;
        dot += dot4;
    }
    if (reference(x) == dot * scale) throw std::runtime_error("lost rounding counterexample");
    std::cout.precision(14);
    std::cout << "129 tile lengths, 32768 reductions OK. Masked vs K16: "
              << reference(x) << " vs " << dot * scale << '\n';
}
