#include "../src/qwen4/router_fp32.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    constexpr int width = 2048, max_tokens = 2049, guard = 64;
    std::mt19937 rng(57);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> x(max_tokens * width), w(256 * width);
    for (float& v : x) v = sample(rng);
    for (float& v : w) v = sample(rng);
    float *dx, *dw, *dy;
    check(hipMalloc(&dx, x.size() * sizeof(float)));
    check(hipMalloc(&dw, w.size() * sizeof(float)));
    check(hipMalloc(&dy, (max_tokens * 256 + guard * 256) * sizeof(float)));
    check(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));

    for (int rows : {1, 256}) {
        // Compute all prefixes once, with scalar host FMA in the reference
        // order. The first 64 tokens also exercise unrotated dot products.
        std::vector<float> expected(max_tokens * rows);
        for (int t = 0; t < max_tokens; ++t) {
            for (int r = 0; r < rows; ++r) {
                float sum = 0;
                for (int i = 0; i < width; ++i) {
                    const int k = (i + t / 64 * 64) % width;
                    sum = std::fma(w[r * width + k], x[t * width + k], sum);
                }
                expected[t * rows + r] = sum;
            }
        }
        for (int count : {129, 159, 160, 191, 192, 193, 511, 512, 513, 1024, 1025, 2047, 2048, max_tokens}) {
            // A whole extra block of NaNs catches writes past the last token.
            std::vector<float> got((count + guard) * rows);
            check(hipMemset(dy, 0xff, got.size() * sizeof(float)));
            qwen4::launch_router_fp32(dw, dx, dy, rows, count, nullptr);
            check(hipGetLastError());
            check(hipMemcpy(got.data(), dy, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < count * rows; ++i) {
                if (std::memcmp(&got[i], &expected[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "%dx%d token %d row %d: got %a, expected %a\n",
                                 count, rows, i / rows, i % rows, got[i], expected[i]);
                    return 1;
                }
            }
            for (int i = count * rows; i < (count + guard) * rows; ++i) {
                if (!std::isnan(got[i])) {
                    std::fprintf(stderr, "%dx%d wrote past token %d\n", count, rows, count - 1);
                    return 1;
                }
            }
        }
    }
    // At K=0, adding 1 to 2^24 rounds back to 2^24 before cancellation.
    // Starting at K=64 cancels the large terms first, changing the winner.
    constexpr int tokens = 129;
    std::fill(w.begin(), w.end(), 0.0f);
    w[0] = 0x1p24f;
    w[1] = 1.0f;
    w[64] = -0x1p24f;
    w[width] = 0.5f;
    std::fill_n(x.begin(), tokens * width, 1.0f);
    check(hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dx, x.data(), tokens * width * sizeof(float), hipMemcpyHostToDevice));
    qwen4::launch_router_fp32(dw, dx, dy, 256, tokens, nullptr);
    check(hipGetLastError());
    std::vector<float> scores(tokens * 256);
    check(hipMemcpy(scores.data(), dy, scores.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int t = 0; t < tokens; ++t) {
        const auto first = scores.begin() + t * 256;
        const int winner = std::max_element(first, first + 256) - first;
        if (winner != (t >= 64 && t < 128 ? 0 : 1)) {
            std::fprintf(stderr, "token %d selected expert %d after K rotation\n", t, winner);
            return 1;
        }
    }
    check(hipFree(dy));
    check(hipFree(dw));
    check(hipFree(dx));
    std::puts("gfx1201 FP32 router and shared gate match host FMA");
    return 0;
}
