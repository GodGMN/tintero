#include "../src/qwen4/flash_rdna4.cuh"
#include <type_traits>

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
        dq, dk, dv, sel, vis, use, out, out + slots, out + 2 * slots, stride, splits, qwen4::RecentKV{});
    check(hipGetLastError());
    compare(ref, out, expected.size());
    for (auto p : {ref, out, dq}) check(hipFree(p));
    for (auto p : {dk, dv}) check(hipFree(p));
    for (auto p : {sel, vis, use}) check(hipFree(p));
}

// The same selected key is recent for the first query and cold for the
// next. Include both sides of the physical wrap, plus a dense cold row.
template<bool DoubleBuffer>
static void test_recent() {
    constexpr int first = 6200, rows = 3, stride = 8, slots = 16 * rows;
    constexpr int boundary = first - 4096 + 1;
    const std::vector<int> selected = {
        first, 6143, boundary, 6144, 17, boundary - 1, 0, 0,
        first, 6143, boundary, 6144, 17, boundary - 1, 0, 0};
    std::vector<__half> ring(qwen4::kRecentKvBytes / sizeof(__half));
    std::vector<int8_t> k((first + rows) * 512), v(k.size());
    std::vector<__half> ks(k.size() / 32), vs(ks.size());
    for (int i = 0; i < int(k.size()); ++i) {
        const int pos = i / 512, col = i % 512;
        k[i] = 2;
        v[i] = (pos + col) % 31;
        ks[i / 32] = __float2half(0.5f);
        vs[i / 32] = __float2half(float(1 + col / 32));
        ring[qwen4::recent_kv_offset(pos, false, col)] = __float2half(1.f);
        ring[qwen4::recent_kv_offset(pos, true, col)] = __float2half(float(pos % 97 - col));
    }
    std::vector<float> expected(slots * 258);
    for (int h = 0; h < slots; ++h) {
        const int row = h / 16;
        expected[h] = 16.f;
        expected[slots + h] = 6.f;
        for (int j = 0; j < 6; ++j) {
            const int pos = row == 2 ? j : selected[row * stride + j];
            for (int d = 0; d < 256; ++d) {
                const int col = h % 16 / 8 * 256 + d;
                expected[2 * slots + h * 256 + d] += pos >= boundary + row
                    ? pos % 97 - col : (pos + col) % 31 * (1 + col / 32);
            }
        }
    }
    auto ref = upload(expected), out = upload(std::vector<float>(expected.size()));
    auto dq = upload(std::vector<float>(slots * 512, 1.f));
    auto sel = upload(selected), vis = upload<int>({6, 6, 6}), use = upload<int>({1, 1, 0});
    auto dk = upload(k), dv = upload(v);
    auto dr = upload(ring), dks = upload(ks), dvs = upload(vs);
    auto pos = upload<int>({first});
    qwen4::RecentKV recent{dr, dk, dv, dks, dvs, pos};
    qwen4::attn_splitkv_decode_fp16_kernel<DoubleBuffer, true><<<dim3(2, rows), 256>>>(
        dq, nullptr, nullptr, sel, vis, use, out, out + slots, out + 2 * slots, stride, 1, recent);
    check(hipGetLastError());
    compare(ref, out, expected.size());
    for (auto p : {ref, out, dq}) check(hipFree(p));
    for (auto p : {dk, dv}) check(hipFree(p));
    for (auto p : {dr, dks, dvs}) check(hipFree(p));
    for (auto p : {sel, vis, use, pos}) check(hipFree(p));
}

// Materialize an independent FP16 cache per query. Compare the mixed
// kernels with the same arithmetic on contiguous, already decoded data.
// The last row of the previous chunk is 6143, so writes wrap immediately.
static void test_mixed_attention() {
    constexpr int first = 6144, rows = 3, width = 512, stride = 517;
    constexpr int cols = 16 * 256, splits = 24, slots = 16 * splits;
    const int n = (first + rows) * width;
    std::vector<__half> ring(qwen4::kRecentKvBytes / sizeof(__half)), ks(n / 32), vs(n / 32), kh(n), vh(n);
    std::vector<int8_t> k(n), v(n);
    std::vector<float> q(rows * 2 * cols);
    std::vector<__half> qh(q.size());
    std::mt19937 rng(2497);
    for (int i = 0; i < n / 32; ++i) {
        ks[i] = __float2half((1 + rng() % 9) * 0.001f);
        vs[i] = __float2half((1 + rng() % 7) * 0.003f);
    }
    for (int i = 0; i < n; ++i) {
        k[i] = int(rng() % 255) - 127;
        v[i] = int(rng() % 255) - 127;
        const int base = (i / width % 6144) * width * 2 + i % width;
        ring[base] = __float2half((int(rng() % 201) - 100) * .009f);
        ring[base + width] = __float2half((int(rng() % 201) - 100) * .012f);
    }
    for (int i = 0; i < int(q.size()); ++i) {
        q[i] = (int(rng() % 201) - 100) * .01f;
        qh[i] = __float2half(q[i]);
    }
    std::vector<int> selected(rows * stride);
    for (int r = 0; r < rows; ++r) {
        auto s = selected.data() + r * stride;
        for (int j = 0; j < stride; ++j) s[j] = (j * 179) % first;
        s[0] = 6143;
        s[1] = first + r;
        s[2] = 2049; // recent only for query 0
        s[3] = 2050;
    }
    auto pos = upload<int>({first}), sel = upload(selected);
    auto dq = upload(q);
    auto dh = upload(qh);
    auto dk = upload(k), dv = upload(v);
    auto dr = upload(ring), dks = upload(ks), dvs = upload(vs);
    auto fk = upload(kh), fv = upload(vh);
    qwen4::RecentKV recent{dr, dk, dv, dks, dvs, pos};
    auto ref = upload(std::vector<float>(slots * 258));
    auto out = upload(std::vector<float>(rows * cols));
    auto partial = upload(std::vector<float>(rows * slots * 258));
    auto run = [&](auto dense) {
        constexpr bool Dense = decltype(dense)::value;
        auto vis = upload<int>(Dense ? std::vector<int>{first + 1, first + 2, first + 3}
                                     : std::vector<int>{stride, stride - 1, first + 3});
        auto use = upload<int>(Dense ? std::vector<int>{0, 0, 0} : std::vector<int>{1, 1, 0});
        qwen4::attn_flash_rdna4_kernel<Dense, true><<<dim3(rows, 2), 128>>>(
            dh, dq, nullptr, nullptr, sel, vis, use, out, 16, 2, stride, recent);
        check(hipGetLastError());
        constexpr int total = rows * slots;
        qwen4::attn_splitkv_decode_fp16_kernel<Dense, true><<<dim3(2, rows, splits), 256>>>(
            dq, nullptr, nullptr, sel, vis, use, partial, partial + total, partial + 2 * total,
            stride, splits, recent);
        check(hipGetLastError());
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < n; ++i) {
                const int base = (i / width % 6144) * width * 2 + i % width;
                const bool cold = first + r - i / width >= 4096;
                kh[i] = cold ? __float2half(k[i] * __half2float(ks[i / 32])) : ring[base];
                vh[i] = cold ? __float2half(v[i] * __half2float(vs[i / 32])) : ring[base + width];
            }
            check(hipMemcpy(fk, kh.data(), n * sizeof(__half), hipMemcpyHostToDevice));
            check(hipMemcpy(fv, vh.data(), n * sizeof(__half), hipMemcpyHostToDevice));
            qwen4::attn_flash_rdna4_kernel<Dense, false><<<dim3(1, 2), 128>>>(
                dh + r * 2 * cols, dq + r * 2 * cols, fk, fv, sel + r * stride, vis + r, use + r,
                ref, 16, 2, stride, {});
            check(hipGetLastError());
            compare(ref, out + r * cols, cols);
            qwen4::attn_splitkv_decode_fp16_kernel<Dense, false><<<dim3(2, 1, splits), 256>>>(
                dq + r * 2 * cols, fk, fv, sel + r * stride, vis + r, use + r,
                ref, ref + slots, ref + 2 * slots, stride, splits, {});
            check(hipGetLastError());
            compare(ref, partial + r * slots, slots);
            compare(ref + slots, partial + total + r * slots, slots);
            compare(ref + 2 * slots, partial + 2 * total + r * slots * 256, slots * 256);
        }
        check(hipFree(vis));
        check(hipFree(use));
    };
    run(std::true_type{});
    run(std::false_type{});
    check(hipFree(partial));
    for (auto p : {ref, out, dq}) check(hipFree(p));
    for (auto p : {dk, dv}) check(hipFree(p));
    for (auto p : {dr, dks, dvs, dh, fk, fv}) check(hipFree(p));
    for (auto p : {sel, pos}) check(hipFree(p));
}

int main() {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1201", 7)) return 77;
    test_mixed_attention();
    test_recent<false>();
    test_recent<true>();
    for (int splits : {24, 48}) {
        test_partials<false>(splits);
        test_partials<true>(splits);
    }
    for (int rows = 1; rows <= 4; ++rows)
        for (bool pack : {false, true}) {
            test<24>(rows, pack);
            test<48>(rows, pack);
        }
    std::puts("Mixed Flash, Split-KV FP32 and Q8_1 results match");
}
