#include "../src/qwen4/moe_down.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<typename T>
static T* upload(const std::vector<T>& data) {
    T* p;
    check(hipMalloc(&p, data.size() * sizeof(T)));
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

constexpr int width = 2048;

// Scalar reference using the full slot matrix and the original FMA order.
static __global__ void reference(const float* slots, const int* positions, const float* weights,
                                 const float* shared, const float* logits, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = idx / width, col = idx % width;
    float sum = 0.0f;
    for (int p = m * 8; p < (m + 1) * 8; ++p)
        sum = fmaf(slots[positions[p] * width + col], weights[p], sum);
    const float gate = 1.0f / (1.0f + expf(-logits[m]));
    out[idx] = fmaf(shared[idx], gate, sum);
}

static __global__ void mixer_sum(qwen4::HcSlots source, float4* out) {
    const int m = blockIdx.x;
    for (int col = threadIdx.x; col < width / 4; col += 256)
        out[m * (width / 4) + col] = source.load(m, col);
}

template<int Columns>
static void compare(const float* slots, const int* positions, const float* weights, const float* shared,
                    const float* logits, const std::vector<float>& expected) {
    std::vector<float> got(expected.size(), -999.0f);
    const int tokens = int(expected.size() / width);
    const int routes = tokens * 8;
    float* out = upload(got);
    float* stripe;
    check(hipMalloc(&stripe, routes * Columns * sizeof(float)));
    for (int col = 0; col < width; col += Columns) {
        check(hipMemcpy2D(stripe, Columns * sizeof(float), slots + col, width * sizeof(float),
                          Columns * sizeof(float), routes, hipMemcpyDeviceToDevice));
        qwen4::moe_sum8_kernel<Columns><<<tokens * (Columns / 256), 128>>>(
            stripe, positions, weights, shared + col, logits, out + col);
        check(hipGetLastError());
    }
    check(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "width %d, output[%zu]: got %a, expected %a\n", Columns, i, got[i], expected[i]);
            std::exit(1);
        }
    }
    check(hipFree(stripe));
    check(hipFree(out));
}

static void check_tokens(int tokens) {
    const int routes = tokens * 8;
    std::mt19937 rng(349);
    std::vector<int> order(routes);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    int* positions = upload(order);
    auto input = [&](int n, float range) {
        std::uniform_real_distribution<float> sample(-range, range);
        std::vector<float> values(n);
        for (auto& v : values) v = sample(rng);
        return upload(values);
    };
    float *slots = input(routes * width, 8), *weights = input(routes, 1);
    float *shared = input(tokens * width, 1), *logits = input(tokens, 12);
    std::vector<float> expected(tokens * width);
    float* ref = upload(expected);
    reference<<<tokens * 8, 256>>>(slots, positions, weights, shared, logits, ref);
    check(hipGetLastError());
    check(hipMemcpy(expected.data(), ref, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    compare<2048>(slots, positions, weights, shared, logits, expected);
    compare<1024>(slots, positions, weights, shared, logits, expected);
    compare<512>(slots, positions, weights, shared, logits, expected);
    if (tokens <= 4) {
        std::vector<float> got(expected.size());
        check(hipMemset(ref, 0, got.size() * sizeof(float)));
        const qwen4::HcSlots source{slots, positions, weights, shared, logits};
        mixer_sum<<<tokens, 256>>>(source, reinterpret_cast<float4*>(ref));
        check(hipGetLastError());
        check(hipMemcpy(got.data(), ref, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(float))) {
            std::fprintf(stderr, "HC mixer sum mismatch for %d tokens\n", tokens);
            std::exit(1);
        }
    }
    for (float* p : {slots, weights, shared, logits, ref}) check(hipFree(p));
    check(hipFree(positions));
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    for (int tokens : {2, 3, 4, 37}) check_tokens(tokens);
    std::puts("gfx1201 MoE stripes match the full eight-expert reduction");
    return 0;
}
