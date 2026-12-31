#include "../src/qwen4/ple_prefill.cuh"

#include <algorithm>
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

static void compare(const char* label, const float* ref, const float* result, int count) {
    std::vector<float> a(count), b(count);
    check(hipMemcpy(a.data(), ref, count * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), result, count * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, "%s[%d] expected %a, got %a\n", label, i, a[i], b[i]);
            std::exit(1);
        }
    }
}

static void test_ple(int tokens, int pos) {
    constexpr int width = 2048, streams = 4, ch = width * streams;
    const int count = tokens * ch;
    std::mt19937 rng(tokens + pos);
    std::uniform_real_distribution<float> sample(-1, 1);
    const auto data = [&](int n) {
        std::vector<float> v(n);
        for (auto& f : v) f = sample(rng);
        float* p;
        check(hipMalloc(&p, n * sizeof(float)));
        check(hipMemcpy(p, v.data(), n * sizeof(float), hipMemcpyHostToDevice));
        return p;
    };
    float *key = data(count), *value = data(tokens * width), *res = data(count);
    float *nk = data(ch), *nq = data(ch), *nc = data(ch), *conv = data(ch * 4), *hist = data(ch * 10);
    // Exercise both zero dot products and zero gated values.
    check(hipMemset(key, 0, width * sizeof(float)));
    check(hipMemset(value + width, 0, width * sizeof(float)));
    int* device_pos;
    check(hipMalloc(&device_pos, sizeof(int)));
    check(hipMemcpy(device_pos, &pos, sizeof(int), hipMemcpyHostToDevice));
    float *x[2], *norm[2], *gate[2];
    for (int pass = 0; pass < 2; ++pass) {
        check(hipMalloc(&x[pass], count * sizeof(float)));
        check(hipMemcpy(x[pass], res, count * sizeof(float), hipMemcpyDeviceToDevice));
        check(hipMalloc(&norm[pass], count * sizeof(float)));
        check(hipMalloc(&gate[pass], tokens * streams * sizeof(float)));
        qwen4::launch_ple_prefill(x[pass], key, value, nk, nq, nc, norm[pass], gate[pass], conv, hist,
                                   width, streams, 4, 3, 10, device_pos, tokens, 1e-6f, pass != 0, nullptr);
        check(hipGetLastError());
    }
    compare("gate", gate[0], gate[1], tokens * streams);
    compare("norm", norm[0], norm[1], count);
    compare("residual", x[0], x[1], count);
    for (auto* p : {key, value, res, nk, nq, nc, conv, hist, x[0], x[1], norm[0], norm[1], gate[0], gate[1]})
        check(hipFree(p));
    check(hipFree(device_pos));
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0 &&
        std::strncmp(prop.gcnArchName, "gfx1100", 7) != 0 &&
        std::strncmp(prop.gcnArchName, "gfx1101", 7) != 0) return 77;
    for (int pos : {0, 1, 3, 6, 8, 9, 10, 1024, 260096}) test_ple(133, pos);
    // Cover a full tile and every partial set of eight outputs in each dilation phase.
    for (int tail = 0; tail < 24; ++tail) test_ple(48 + tail, 19);
    for (int tokens : {17, 23, 24, 25, 33, 64, 129, 256, 511, 512, 1023, 1024, 1025, 2048})
        test_ple(tokens, 0);
    std::puts("gfx1201 PLE matches the generic prefill kernels");
    return 0;
}
