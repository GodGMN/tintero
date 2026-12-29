// CPU only. Compare the order in q6_wmma_step with a single K16 dot and
// one accumulator. Inputs are Q8_0 embedding rows, not layer activations.
#include "nemochonk/model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <vector>
#include <stdexcept>

#include "q6_cpu.hpp"

using trial::fp16;
using trial::q6;

struct Error {
    size_t count = 0, changed = 0;
    double squared = 0, norm = 0, worst = 0;
    void add(float ref, float candidate) {
        if (!std::isfinite(ref) || !std::isfinite(candidate)) throw std::runtime_error("nonfinite");
        ++count;
        changed += std::bit_cast<uint32_t>(ref) != std::bit_cast<uint32_t>(candidate);
        const double diff = double(candidate)-ref;
        squared += diff*diff;
        norm += double(ref)*ref;
        worst = std::max(worst, std::abs(diff));
    }
    void report(const char* variant) const {
        if (!(norm > 0) || !count) throw std::runtime_error("empty input");
        std::printf("%s %zu %zu %.8g %.8g\n", variant, count, changed, std::sqrt(squared/norm), worst);
    }
};

template<size_t N> float reduce(std::array<float, N> sums) {
    for (int d = N/2; d; d /= 2)
        for (int j = 0; j < d; ++j) sums[j] += sums[j+d];
    return sums[0];
}

static void compare_projection(const nemo::Weight& w, const nemo::Weight& input) {
    if (w.cols != 3072 || w.type != 14 || input.type != 8 || input.cols != w.cols)
        throw std::runtime_error("expected Q6_K x Q8_0");
    Error sliced, serial;
    for (int t = 0; t < 64; ++t) {
        const int id = 1000 + t*4001;
        const auto* x = input.data + (input.stride/input.rows)*id;
        for (int r = 0; r < 256; ++r) {
            const auto* row = w.data + (w.stride/w.rows)*(r*w.rows/256);
            std::array<float, 32> lanes{};
            std::array<float, 8> slices{};
            float total = 0;
            for (int b = 0; b < w.cols; b += 256) {
                const auto* p = row + (b/256)*210;
                for (int s = 0; s < 8; ++s) {
                    const int base = (s/4)*128 + (s/2%2)*32 + (s%2)*16;
                    for (int k : {base, base+64}) {
                        const auto* q = x + ((b+k)/32)*34;
                        const float factor = (fp16(p+208)*int8_t(p[192+k/16]))*fp16(q);
                        int dot = 0;
                        for (int l = 0; l < 4; ++l) {
                            int d = 0;
                            for (int i = 0; i < 4; ++i) {
                                const int j = k + 4*l + i;
                                d += q6(p,j)*int8_t(q[2+j%32]);
                            }
                            lanes[4*s+l] = std::fma(factor, float(d), lanes[4*s+l]);
                            dot += d;
                        }
                        slices[s] = std::fma(factor, float(dot), slices[s]);
                        total = std::fma(factor, float(dot), total);
                    }
                }
            }
            const float ref = reduce(lanes);
            sliced.add(ref, reduce(slices));
            serial.add(ref, total);
        }
    }
    std::printf("shape %dx%d\n", w.cols, w.rows);
    sliced.report("K16-split8");
    serial.report("K16-serial");
}

// Ensure that half-filled 64x64 tiles cover each output exactly once.
static void check_layout() {
    for (int n = 384; n <= 512; ++n) {
        for (int rows : {16, 48, 64, 80}) {
            std::vector<int> writes(n*rows);
            for (int bx = 0; bx*64 < n; ++bx)
                for (int by = 0; by*64 < rows; ++by)
                    for (int w = 0; w < 4; ++w)
                        for (int lane = 0; lane < 32; ++lane)
                            for (int i = 0; i < 2; ++i)
                                for (int j = 0; j < 2; ++j)
                                    for (int t = 0; t < 8; ++t) {
                                        const int token = 64*bx + 32*(w/2) + 16*i + 8*(lane/16) + t;
                                        const int row = 64*by + 32*(w%2) + 16*j + lane%16;
                                        if (token < n && row < rows) ++writes[token*rows+row];
                                    }
            for (int count : writes) if (count != 1) throw std::runtime_error("K16 coverage");
        }
    }
    std::puts("516 K16 layouts OK");
}

int main(int argc, char** argv) {
    check_layout();
    if (argc == 1) return 0;
    if (argc != 2) return 2;
    strata::GgufFile f(argv[1]);
    nemo::Model model(f);
    std::printf("fixed_bytes=%zu expert_bytes=%zu\n", model.fixed_bytes, model.expert_set_bytes*nemo::experts);
    int groups = 0;
    size_t max_packed = 0;
    for (const auto& layer : model.block) {
        if (!layer.recurrent()) continue;
        size_t elements = 0;
        for (auto* w : {&layer.q, &layer.k, &layer.v, &layer.gate}) {
            if (w->type != 14) {
                elements = 0;
                break;
            }
            elements += size_t(w->cols)*w->rows;
        }
        groups += elements != 0;
        max_packed = std::max(max_packed, elements + elements/32*2*sizeof(float));
    }
    std::printf("Q6 GDP QKV+gate groups=%d max_packed_bytes=%zu\n", groups, max_packed);
    std::puts("variant count changed relative_l2 max_abs");
    for (int rows : {9216, 4608, 4096}) {
        nemo::Weight first;
        model.visit_dense([&](const nemo::Weight& w) {
            if (!first.data && w.rows == rows && w.cols == 3072 && w.type == 14) first = w;
        });
        compare_projection(first, model.input);
    }
}
