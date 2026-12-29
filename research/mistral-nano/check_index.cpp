// CPU model of the proposed 325 Ki decode selector. Mirrors the scratch layout,
// three radix passes and position-order tie break of src/nemochonk/kernels.cuh.
// Validates size and selection logic only. Does not launch HIP or capture a graph.
#include <algorithm>
#include <bit>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

constexpr int limit = 332800, top_k = 2048;
constexpr size_t logits_bytes = 262144 * sizeof(float);

struct Scratch {
    int bins[(limit + 4095) / 4096][2048];
    unsigned prefix;
    int rank;
    int greater[(limit + 1023) / 1024], equal[(limit + 1023) / 1024];
};
static_assert(sizeof(Scratch) <= logits_bytes);

std::vector<int> select(const std::vector<unsigned>& keys, Scratch& s) {
    const int n = int(keys.size());
    s.rank = top_k;
    s.prefix = 0;
    for (int shift : {21, 10, 0}) {
        const unsigned bins = shift == 0 ? 1024 : 2048;
        const unsigned mask = shift == 21 ? 0u : ~((bins << shift) - 1u);
        for (int start = 0; start < n; start += 4096) {
            auto& histogram = s.bins[start / 4096];
            std::fill_n(histogram, bins, 0);
            for (int i = start; i < std::min(n, start + 4096); ++i)
                if ((keys[i] & mask) == s.prefix) ++histogram[(keys[i] >> shift) & (bins - 1)];
        }
        for (int digit = int(bins) - 1; digit >= 0; --digit) {
            int count = 0;
            for (int row = 0; row < (n + 4095) / 4096; ++row) count += s.bins[row][digit];
            if (count >= s.rank) {
                s.prefix |= unsigned(digit) << shift;
                break;
            }
            s.rank -= count;
        }
    }

    for (int start = 0; start < n; start += 1024) {
        const int block = start / 1024;
        s.greater[block] = s.equal[block] = 0;
        for (int i = start; i < std::min(n, start + 1024); ++i) {
            s.greater[block] += keys[i] > s.prefix;
            s.equal[block] += keys[i] == s.prefix;
        }
    }
    std::vector<int> picked(top_k, -1);
    for (int start = 0; start < n; start += 1024) {
        const int block = start / 1024;
        int ties = std::accumulate(s.equal, s.equal + block, 0);
        int dst = std::accumulate(s.greater, s.greater + block, 0) + std::min(ties, s.rank);
        for (int i = start; i < std::min(n, start + 1024); ++i)
            if (keys[i] > s.prefix || (keys[i] == s.prefix && ties++ < s.rank)) picked.at(dst++) = i;
    }
    return picked;
}

int main() {
    std::cout << sizeof(Scratch) << " B per row, " << logits_bytes - sizeof(Scratch) << " B spare\n";
    std::mt19937 rng(121);
    Scratch scratch;
    int runs = 0;
    for (int n : {255999, 256000, 256001, 262144, 262145, 327679, 332799, limit, 32769}) {
        for (int bins : {1, 17, 1000000}) {
            std::vector<unsigned> keys(n);
            for (auto& key : keys) {
                float score = float(int(rng() % bins) - bins / 2);
                if (rng() % 29 == 0) score = -0.f;
                const auto bits = std::bit_cast<unsigned>(score);
                key = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
            }
            std::vector<int> ref(n);
            std::iota(ref.begin(), ref.end(), 0);
            std::partial_sort(ref.begin(), ref.begin() + top_k, ref.end(), [&](int a, int b) {
                return keys[a] == keys[b] ? a < b : keys[a] > keys[b];
            });
            ref.resize(top_k);
            std::sort(ref.begin(), ref.end());
            if (select(keys, scratch) != ref) {
                std::cerr << "Selection mismatch at " << n << " positions, " << bins << " bins\n";
                return 1;
            }
            ++runs;
        }
    }
    std::cout << runs << " checks passed\n";
}
