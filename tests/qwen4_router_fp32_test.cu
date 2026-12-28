#include "../src/qwen4/router_fp32.cuh"
#include "../src/qwen4/moe_route.cuh"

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

// Use the same device expf as the generic router with independently
// ranked expert IDs. The order of the eight FP32 additions matters.
static __global__ void reference_weights(const float* logits, const int* ids, float* weights) {
    const int row = blockIdx.x;
    const float* x = logits + row * 256;
    const int* top = ids + row * 8;
    float sum = 0.0f, values[8];
    for (int i = 0; i < 8; ++i) {
        values[i] = expf(x[top[i]] - x[top[0]]);
        sum += values[i];
    }
    for (int i = 0; i < 8; ++i) weights[row * 8 + i] = values[i] / sum;
}

template<class T>
static std::vector<T> download(const T* p, int n) {
    std::vector<T> v(n);
    check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

static void test_routing(int tokens, bool tied = false) {
    const int pairs = tokens * 8;
    const auto require = [&](bool ok, const char* message) {
        if (!ok) {
            std::fprintf(stderr, "MoE routing at %d tokens: %s\n", tokens, message);
            std::exit(1);
        }
    };
    std::mt19937 rng(tokens);
    std::uniform_real_distribution<float> sample(-8, 8);
    std::vector<float> logits(tokens * 256);
    std::vector<int> expected(pairs), offsets(257), active;
    for (int m = 0; m < tokens; ++m) {
        float* row = logits.data() + m * 256;
        int order[256];
        for (int e = 0; e < 256; ++e) {
            order[e] = e;
            if (tied) row[e] = e % 2 ? 0.0f : -0.0f;
            else if (m % 4 == 0) row[e] = float(rng() % 5);
            else if (m % 4 == 1) row[e] = e / 8 == m % 32 ? 1.0f : -INFINITY;
            else if (m % 4 == 2) row[e] = e == 255 ? std::nextafter(1.0f, 2.0f) : 1.0f;
            else row[e] = sample(rng);
        }
        std::stable_sort(order, order + 256, [&](int a, int b) { return row[a] > row[b]; });
        for (int i = 0; i < 8; ++i) {
            expected[m * 8 + i] = order[i];
            ++offsets[order[i] + 1];
        }
    }
    for (int e = 0; e < 256; ++e) {
        if (offsets[e + 1]) active.push_back(e);
        offsets[e + 1] += offsets[e];
    }

    int *ids, *ref, *off, *tok, *pos, *experts, *count;
    float *x, *w, *ref_w, *bucket_w;
    check(hipMalloc(&x, logits.size() * sizeof(float)));
    check(hipMemcpy(x, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMalloc(&ref, pairs * sizeof(int)));
    check(hipMemcpy(ref, expected.data(), pairs * sizeof(int), hipMemcpyHostToDevice));
    check(hipMalloc(&off, 257 * sizeof(int)));
    check(hipMalloc(&experts, 256 * sizeof(int)));
    check(hipMalloc(&count, sizeof(int)));
    check(hipMalloc(&tok, pairs * sizeof(int)));
    check(hipMalloc(&pos, pairs * sizeof(int)));
    check(hipMalloc(&ref_w, pairs * sizeof(float)));
    check(hipMalloc(&bucket_w, pairs * sizeof(float)));
    constexpr int guard = 4 * 8;
    check(hipMalloc(&ids, (pairs + guard) * sizeof(int)));
    check(hipMalloc(&w, (pairs + guard) * sizeof(float)));
    check(hipMemset(ids, 0xff, (pairs + guard) * sizeof(int)));
    check(hipMemset(w, 0xff, (pairs + guard) * sizeof(float)));
    reference_weights<<<tokens, 1>>>(x, ref, ref_w);
    qwen4::moe_route8_kernel<<<(tokens + 3) / 4, 128>>>(x, ids, w, tokens);
    check(hipGetLastError());
    const auto got = download(ids, pairs + guard);
    const auto weights = download(w, pairs + guard);
    require(std::equal(expected.begin(), expected.end(), got.begin()), "expert order");
    require(!std::memcmp(download(ref_w, pairs).data(), weights.data(), pairs * sizeof(float)), "weights");
    for (int i = pairs; i < pairs + guard; ++i)
        require(got[i] == -1 && std::isnan(weights[i]), "write past final token");

    int4* jobs = nullptr;
    const int capacity = 256 + pairs / 64;
    if (tokens >= 160) {
        check(hipMalloc(&jobs, (capacity + 1) * sizeof(int4)));
        check(hipMemset(jobs, 0xff, (capacity + 1) * sizeof(int4)));
    }
    qwen4::launch_moe_bucket8(ids, w, tokens, off, tok, bucket_w, pos, experts, count, nullptr, jobs);
    check(hipGetLastError());
    if (jobs) {
        const auto plan = download(jobs, capacity + 1);
        int next = 0;
        for (int e = 0; e < 256; ++e) {
            for (int start = offsets[e]; start < offsets[e + 1]; start += 64) {
                require(next < capacity, "tile count");
                const int4 job = plan[next++];
                require(job.x == e && job.y == start && job.z == std::min(64, offsets[e + 1] - start),
                        "expert tile");
            }
        }
        while (next < capacity) require(plan[next++].z == 0, "unused tile");
        require(plan[capacity].x == -1, "write past tile grid");
        check(hipFree(jobs));
    }
    require(download(off, 257) == offsets, "expert offsets");
    require(download(count, 1)[0] == int(active.size()), "active count");
    require(download(experts, int(active.size())) == active, "active list");
    const auto slots = download(pos, pairs);
    const auto rows = download(tok, pairs);
    const auto values = download(bucket_w, pairs);
    std::vector<bool> seen(pairs);
    for (int i = 0; i < pairs; ++i) {
        const int e = got[i], dst = slots[i];
        require(dst >= offsets[e] && dst < offsets[e + 1], "slot outside expert");
        require(!seen[dst] && rows[dst] == i / 8 && values[dst] == weights[i], "slot mapping");
        seen[dst] = true;
    }
    for (auto p : {ids, ref, off, tok, pos, experts, count}) check(hipFree(p));
    for (auto p : {x, w, ref_w, bucket_w}) check(hipFree(p));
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
    for (int n : {1, 2, 3, 4, 5, 8, 16, 17, 18, 19, 20, 127, 128, 129, 159, 160, 161, 511, 512, 1023, 1024, 1025, 2047, 2048})
        test_routing(n);
    test_routing(1, true);
    test_routing(4, true);
    test_routing(16, true);
    test_routing(17, true);
    test_routing(2048, true);
    std::puts("gfx1201 router projections, top-eight selection and expert buckets passed");
    return 0;
}
