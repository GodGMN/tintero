#include "../src/qwen4/splitkv.cuh"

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

template<typename T>
static T* upload(const std::vector<T>& data) {
    T* p;
    check(hipMalloc(&p, data.size() * sizeof(T)));
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

template<class T>
static void compare(T* a, T* b, size_t count) {
    std::vector<T> ref(count), got(count);
    check(hipMemcpy(ref.data(), a, count * sizeof(T), hipMemcpyDeviceToHost));
    check(hipMemcpy(got.data(), b, count * sizeof(T), hipMemcpyDeviceToHost));
    if (std::memcmp(ref.data(), got.data(), count * sizeof(T))) {
        std::fprintf(stderr, "Split-KV mismatch in %zu elements of size %zu\n", count, sizeof(T));
        std::exit(1);
    }
}

template<int S>
static void test(int rows, bool pack) {
    constexpr int heads = 16;
    const int n = rows * heads;
    std::vector<float> m(n * S), l(n * S), o(n * S * 256), qg(n * 512);
    std::mt19937 rng(947);
    auto sample = [&] { return std::uniform_real_distribution<float>(-5, 5)(rng); };
    for (auto& x : qg) x = sample();
    for (int h = 0; h < n; ++h) {
        for (int s = 0; s < S; ++s) {
            const int i = h * S + s;
            // All empty, one visible, interleaved empty, underflow, tied maxima, dense.
            const bool empty = h == 0 || (h == 1 && s != S - 1) || (h == 2 && s % 3 == 0);
            const bool tiny = h == 3 && s % 2 == 0;
            m[i] = empty ? -INFINITY : tiny ? -1000.f : h == 4 ? 1.f : sample();
            l[i] = empty ? 0.f : 1.f + std::fabs(sample());
            for (int d = 0; d < 256; ++d)
                o[i * 256 + d] = empty || tiny ? NAN : sample();
        }
    }
    auto dm = upload(m), dl = upload(l), dout = upload(o), dg = upload(qg);
    const int size = n * 256;
    auto y = upload(std::vector<float>(2 * size, NAN));
    auto q = upload(std::vector<int8_t>(2 * size));
    auto ds = upload(std::vector<__half2>(2 * size / 32));
    const dim3 grid(heads, rows);
    qwen4::attn_splitkv_reduce_kernel<><<<grid, 256>>>(
        dm, dl, dout, dg, y, heads, S, pack ? q : nullptr, pack ? ds : nullptr);
    qwen4::attn_splitkv_reduce_kernel<S><<<grid, 256>>>(
        dm, dl, dout, dg, y + size, heads, S, pack ? q + size : nullptr, pack ? ds + size / 32 : nullptr);
    check(hipGetLastError());
    compare(y, y + size, size);
    if (pack) {
        compare(q, q + size, size);
        compare(ds, ds + size / 32, size / 32);
    }
    for (auto p : {dm, dl, dout, dg, y}) check(hipFree(p));
    check(hipFree(q));
    check(hipFree(ds));
}

// Position-independent keys make every softmax numerator exactly one.
// Small integer products and sums give an exact host oracle for all three outputs.
template<bool DoubleBuffer>
static void test_partials(int splits) {
    constexpr int stride = 1024, heads = 16;
    const std::vector<int> visible = {1, 399, 817, 961}, indexed = {0, 1, 0, 1};
    const int rows = visible.size(), slots = rows * heads * splits;
    std::vector<int> selected(rows * stride);
    std::vector<float> q(rows * heads * 512), expected(slots * 258, -123456.f);
    std::vector<__half> k(stride * 512), v(k.size());
    for (int i = 0; i < rows * stride; ++i) selected[i] = (53 * i + i / stride) % stride;
    for (int i = 0; i < int(q.size()); ++i) q[i] = float(i % 11 - 5);
    for (int i = 0; i < int(k.size()); ++i) {
        k[i] = __float2half(float(i % 512 % 7 - 3));
        v[i] = __float2half(float(i % 101 - 50));
    }
    auto out = upload(expected);
    for (int h = 0; h < rows * heads; ++h) {
        const int row = h / heads, base = (h % heads / 8) * 256;
        float score = 0;
        for (int d = 0; d < 256; ++d)
            score += q[h * 512 + d] * __half2float(k[base + d]) / 16.f;
        for (int s = 0; s < splits; ++s) {
            const int a = visible[row] * s / splits, b = visible[row] * (s + 1) / splits;
            const int slot = h * splits + s;
            expected[slot] = a < b ? score : -INFINITY;
            expected[slots + slot] = float(b - a);
            if (a == b) continue;
            for (int d = 0; d < 256; ++d) {
                float sum = 0;
                for (int j = a; j < b; ++j) {
                    const int pos = indexed[row] ? selected[row * stride + j] : j;
                    sum += __half2float(v[pos * 512 + base + d]);
                }
                expected[2 * slots + slot * 256 + d] = sum;
            }
        }
    }
    auto ref = upload(expected), dq = upload(q);
    auto dk = upload(k), dv = upload(v);
    auto sel = upload(selected), vis = upload(visible), use = upload(indexed);
    qwen4::attn_splitkv_decode_fp16_kernel<DoubleBuffer><<<dim3(2, rows, splits), 256>>>(
        dq, dk, dv, sel, vis, use, out, out + slots, out + 2 * slots, stride, splits);
    check(hipGetLastError());
    compare(ref, out, expected.size());
    for (auto p : {ref, out, dq}) check(hipFree(p));
    for (auto p : {dk, dv}) check(hipFree(p));
    for (auto p : {sel, vis, use}) check(hipFree(p));
}

int main() {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1201", 7)) return 77;
    for (int splits : {24, 48}) {
        test_partials<false>(splits);
        test_partials<true>(splits);
    }
    for (int rows = 1; rows <= 4; ++rows)
        for (bool pack : {false, true}) {
            test<24>(rows, pack);
            test<48>(rows, pack);
        }
    std::puts("Split-KV FP32 and Q8_1 results match");
}
