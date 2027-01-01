#include "../src/qwen4/recurrent.cuh"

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

template<typename T>
static void compare(const char* label, T* actual, const std::vector<T>& expected) {
    std::vector<T> got(expected.size());
    check(hipMemcpy(got.data(), actual, got.size() * sizeof(T), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &expected[i], sizeof(T))) {
            std::fprintf(stderr, "%s[%zu]: got %a, expected %a\n", label, i, float(got[i]), float(expected[i]));
            std::exit(1);
        }
    }
}

// One wave per head and token. Use the original separate FP32 store
// and lane-zero reduction to check rounding in the fused kernel.
constexpr int channels = 5 * 128, stride = channels + 3 * 128, qk = 2 * 128;
constexpr float eps = 1e-6f;

static __global__ void reference_conv(const float* x, float* out, const float* state,
                                      const float* w, int pos) {
    const int c = blockIdx.x * 32 + threadIdx.x, t = blockIdx.y;
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const int row = t + k - 3;
        const float v = row < 0 ? state[((pos + row + 4) % 4) * channels + c] : x[row * stride + c];
        sum = fmaf(v, w[4 * c + k], sum);
    }
    out[t * channels + c] = sum * (1.0f / (1.0f + expf(-sum)));
}

static __global__ void reference_norm(float* out) {
    float* row = out + blockIdx.y * channels + blockIdx.x * 128;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < 128; i += 32) sq = fmaf(row[i], row[i], sq);
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d);
    const float scale = rsqrtf(__shfl(sq, 0) + eps);
    for (int i = threadIdx.x; i < 128; i += 32) row[i] *= scale;
}

template<int Rows>
static void test_verify_conv(const std::vector<float>& input, const std::vector<float>& state,
                             const std::vector<float>& expected, float* weights, int* pos, int slot) {
    constexpr int heads = 3;
    for (bool merged : {false, true}) {
        const int pitch = merged ? stride : channels;
        const int ba_stride = merged ? 2 * heads : heads;
        std::vector<float> rows(Rows * pitch), ring = state;
        std::vector<float> ba(2 * Rows * heads);
        for (size_t i = 0; i < ba.size(); ++i) ba[i] = float(i) - 7.5f;
        const int alpha = merged ? heads : Rows * heads;
        for (int m = 0; m < Rows; ++m)
            std::memcpy(rows.data() + m * pitch, input.data() + m * stride, pitch * sizeof(float));
        std::vector<float> snaps(Rows * ring.size(), -123.0f), saved(Rows * channels, -123.0f);
        std::vector<float> saved_ba(2 * Rows * heads, -123.0f);
        float *x = upload(rows), *history = upload(ring), *values = upload(ba);
        float *snap = upload(snaps), *qkv = upload(saved), *gates = upload(saved_ba);
        qwen4::recurrent_verify_conv4_kernel<Rows><<<channels / 128, 32>>>(
            x, pitch, history, weights, channels, pos, qk, eps, snap, qkv,
            values, values + alpha, ba_stride, heads, gates);
        check(hipGetLastError());
        for (int m = 0; m < Rows; ++m) {
            std::memcpy(ring.data() + ((slot + m) % 4) * channels,
                        input.data() + m * stride, channels * sizeof(float));
            std::memcpy(rows.data() + m * pitch, expected.data() + m * channels, channels * sizeof(float));
            if (m + 1 == Rows) break; // Last snapshot row is a guard.
            std::memcpy(snaps.data() + m * ring.size(), ring.data(), ring.size() * sizeof(float));
            std::memcpy(saved.data() + m * channels, expected.data() + m * channels, channels * sizeof(float));
            for (int h = 0; h < heads; ++h) {
                saved_ba[2 * m * heads + h] = ba[m * ba_stride + h];
                saved_ba[(2 * m + 1) * heads + h] = ba[alpha + m * ba_stride + h];
            }
        }
        compare("verify QKV and gate", x, rows);
        compare("verify ring", history, ring);
        compare("rollback ring", snap, snaps);
        compare("rollback QKV", qkv, saved);
        compare("rollback beta/alpha", gates, saved_ba);
        for (float* p : {x, history, values, snap, qkv, gates}) check(hipFree(p));
    }
}

// Compare all four private rollback buffers as well as the packed outputs.
// Each slot has a different ring position and guard space after its last write.
static void test_batch_conv(const std::vector<float>& input, float* weights) {
    constexpr int heads = 3, counts[] = {2, 3, 4, 3};
    constexpr int ring = 4 * channels, gates = 2 * heads;
    constexpr int slot_size = ring + 4 * (ring + channels + gates);
    auto* positions = upload(std::vector<int>{7, 16, 5, 10});
    std::vector<float> initial(12 * stride + 4 * slot_size, -123.0f);
    std::memcpy(initial.data(), input.data(), 12 * stride * sizeof(float));
    for (int r = 0; r < 4; ++r)
        std::memcpy(initial.data() + 12 * stride + r * slot_size,
                    input.data() + (12 + 4 * r) * stride, ring * sizeof(float));
    auto* data = upload(initial);
    auto* ba = upload(input);
    qwen4::VerifyRecurrentBatch batch{};
    int offset = 0;
    for (int r = 0; r < 4; ++r) {
        float* state = data + 12 * stride + r * slot_size;
        auto& s = batch.slots[r];
        s = {offset, counts[r], state, state + ring, state + 5 * ring,
             state + 5 * ring + 4 * channels, nullptr, nullptr};
        const auto* beta = ba + offset * gates;
        auto reference = [&](auto rows) {
            qwen4::recurrent_verify_conv4_kernel<decltype(rows)::value><<<channels / 128, 32>>>(
                data + offset * stride, stride, state, weights, channels, positions + r, qk, eps,
                s.snapshots, s.saved_qkv, beta, beta + heads, gates, heads, s.saved_ba);
        };
        if (s.count == 2) reference(std::integral_constant<int, 2>{});
        else if (s.count == 3) reference(std::integral_constant<int, 3>{});
        else reference(std::integral_constant<int, 4>{});
        check(hipGetLastError());
        offset += s.count;
    }
    auto expected = initial;
    check(hipMemcpy(expected.data(), data, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(data, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
    qwen4::verify_batch_conv4_kernel<<<dim3(channels / 128, 4), 32>>>(
        batch, data, stride, weights, channels, positions, qk, eps, ba, heads);
    check(hipGetLastError());
    compare("batch convolution and rollback", data, expected);
    check(hipFree(data));
    check(hipFree(ba));
    check(hipFree(positions));
}

static void test_conv(std::mt19937& rng) {
    std::uniform_real_distribution<float> sample(-2, 2);
    std::vector<float> x(35 * stride), state(4 * channels), weights(4 * channels);
    for (auto* data : {&x, &state, &weights})
        for (auto& v : *data) v = sample(rng);
    for (int i = 0; i < 128 * 4; ++i) weights[i] = 0.0f;
    float *in = upload(x), *ring = upload(state), *w = upload(weights);
    test_batch_conv(x, w);
    for (int pos = 0; pos < 4; ++pos) {
        const int tokens = 32 + pos;
        std::vector<float> expected((tokens + 1) * channels, -123.0f);
        float *ref = upload(expected), *out = upload(expected);
        reference_conv<<<dim3(channels / 32, tokens), 32>>>(in, ref, ring, w, pos);
        reference_norm<<<dim3(qk / 128, tokens), 32>>>(ref);
        qwen4::conv4_norm_kernel<<<dim3(2, (tokens + 3) / 4), 128>>>(
            in, stride, out, ring, w, channels, pos, tokens, qk, eps);
        check(hipGetLastError());
        check(hipMemcpy(expected.data(), ref, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
        compare("conv", out, expected);
        compare("state", ring, state);

        // The in-place decode path must leave the adjacent gate untouched
        // and store the original input, not the normalized output, in the ring.
        std::vector<float> row(x.begin(), x.begin() + stride), history = state;
        auto* token = upload(row);
        auto* slots = upload(history);
        auto* position = upload(std::vector<int>{pos + 8});
        qwen4::recurrent_conv4_decode_kernel<<<channels / 128, 32>>>(
            token, slots, w, channels, position, qk, eps);
        check(hipGetLastError());
        std::memcpy(history.data() + pos * channels, x.data(), channels * sizeof(float));
        std::memcpy(row.data(), expected.data(), channels * sizeof(float));
        compare("decode conv and gate", token, row);
        compare("decode ring", slots, history);
        test_verify_conv<2>(x, state, expected, w, position, pos);
        test_verify_conv<3>(x, state, expected, w, position, pos);
        test_verify_conv<4>(x, state, expected, w, position, pos);
        test_verify_conv<5>(x, state, expected, w, position, pos);
        test_verify_conv<8>(x, state, expected, w, position, pos);
        check(hipFree(position));
        check(hipFree(slots));
        check(hipFree(token));
        check(hipFree(ref));
        check(hipFree(out));
    }
    for (float* p : {in, ring, w}) check(hipFree(p));
}

static __global__ void solve(const float* a, __half* out) {
    __shared__ float lower[32][33];
    __shared__ __half t[32][40];
    const int j = threadIdx.x;
    for (int i = 0; i < 32; ++i) lower[i][j] = a[i * 32 + j];
    __syncthreads();
    qwen4::wy_solve_32(lower, t, j);
    for (int i = 0; i < 32; ++i) out[i * 32 + j] = t[i][j];
}

static void test_solve(std::mt19937& rng) {
    std::uniform_real_distribution<float> sample(-0.25f, 0.25f);
    std::vector<float> a(32 * 32), t(32 * 32);
    for (int i = 0; i < 32; ++i) {
        t[i * 32 + i] = 1.0f;
        for (int k = 0; k < i; ++k) a[i * 32 + k] = sample(rng);
        // T[2,0] rounds to an FP16 midpoint in FP32. Rounding the
        // exact final FMA directly to FP16 would pick the higher neighbor.
        if (i == 1) a[32] = -0.5f;
        if (i == 2) {
            a[64] = -(0.125f + 0x1p-14f);
            a[65] = -0x1p-28f;
        }
        for (int j = 0; j < i; ++j) {
            float sum = 0.0f;
            for (int k = j; k < i; ++k) sum = std::fma(-a[i * 32 + k], t[k * 32 + j], sum);
            t[i * 32 + j] = sum;
        }
    }
    std::vector<__half> expected(t.size());
    float* lower = upload(a);
    __half* result = upload(expected);
    solve<<<1, 32>>>(lower, result);
    check(hipGetLastError());
    for (size_t i = 0; i < t.size(); ++i) expected[i] = __float2half_rn(t[i]);
    compare("inverse", result, expected);
    check(hipFree(lower));
    check(hipFree(result));
}

// Scalar reference for one value row. Reproduce the K16 pair order
// of mma16816 without sharing the scan's tiles or thread mapping.
static __device__ float dot16(const __half* a, const __half* b, int stride = 1) {
    float sum = 0.0f;
    for (int p = 0; p < 8; ++p) {
        const int k = (p % 2) * 8 + (p / 2) * 2;
        const __half2 x = __halves2half2(a[k], a[k + 1]);
        const __half2 y = __halves2half2(b[k * stride], b[(k + 1) * stride]);
        sum = qwen4::mma_emu::dot2_f16(__builtin_bit_cast(uint32_t, x), __builtin_bit_cast(uint32_t, y), sum);
    }
    return sum;
}

// Check the full-tile preparation products before masking or decay.
template<bool Reference>
static __global__ void prep_products(const __half* a, const __half* b, const __half* t,
                                     float* gram, __half* out) {
    const int tid = threadIdx.x;
    if constexpr (Reference) {
        for (int i = tid; i < 32 * 32; i += 128) {
            float sum = 0.0f;
            for (int d = 0; d < 128; d += 16)
                sum += dot16(a + (i / 32) * 128 + d, b + (i % 32) * 128 + d);
            gram[i] = sum;
        }
        for (int i = tid; i < 2 * 32 * 128; i += 128) {
            const __half* rhs = (i < 32 * 128 ? a : b) + i % 128;
            const __half* row = t + (i / 128 % 32) * 32;
            float sum = 0.0f;
            for (int d = 0; d < 32; d += 16) sum += dot16(row + d, rhs + d * 128, 128);
            out[i] = __float2half_rn(sum);
        }
        return;
    }
    __shared__ __half x[32][136], y[32][136], z[32][40];
    for (int i = 0; i < 32; ++i) {
        x[i][tid] = a[i * 128 + tid];
        y[i][tid] = b[i * 128 + tid];
        if (tid < 32) z[i][tid] = t[i * 32 + tid];
    }
    __syncthreads();
    if (tid < 64) {
        const int row = (tid / 32) * 16 + (tid % 32) / 4;
        float acc[4][4] = {};
        qwen4::wy_gram_rdna4(acc, x, y, row, tid % 4);
        for (int g = 0; g < 4; ++g)
            for (int i = 0; i < 4; ++i)
                gram[(row + (i / 2) * 8) * 32 + g * 8 + (tid % 4) * 2 + i % 2] = acc[g][i];
    }
    qwen4::wy_transform_rdna4(z, x, y, out, out + 32 * 128);
}

static void test_prep(std::mt19937& rng) {
    std::uniform_real_distribution<float> sample(-0.15f, 0.15f);
    std::vector<__half> data(2 * 32 * 128 + 32 * 32), out(2 * 32 * 128);
    std::vector<float> gram(32 * 32);
    for (auto& x : data) x = __float2half_rn(sample(rng));
    auto a = upload(data), b = a + 32 * 128, t = b + 32 * 128;
    auto ref = upload(out), actual = upload(out);
    auto ref_g = upload(gram), actual_g = upload(gram);
    prep_products<true><<<1, 128>>>(a, b, t, ref_g, ref);
    check(hipGetLastError());
    prep_products<false><<<1, 128>>>(a, b, t, actual_g, actual);
    check(hipGetLastError());
    check(hipMemcpy(gram.data(), ref_g, gram.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(out.data(), ref, out.size() * sizeof(__half), hipMemcpyDeviceToHost));
    compare("WY Gram", actual_g, gram);
    compare("WY transforms", actual, out);
    for (auto p : {a, ref, actual}) check(hipFree(p));
    for (auto p : {ref_g, actual_g}) check(hipFree(p));
}

template<bool Reference>
static __global__ void scan(const __half* w, const __half* u, const __half* q, const __half* k,
                            const __half* mat, const float* decay, float* state, float* out,
                            int heads, int tokens, int chunks) {
    if constexpr (!Reference) {
#if defined(QWEN4_MMA_RDNA3_WMMA) && (defined(__gfx1151__) || defined(__gfx1100__))
        qwen4::recurrent_wy_scan_gfx1151(w, u, q, k, mat, decay, state, out, heads, tokens, chunks);
#else
        qwen4::recurrent_wy_scan_rdna4(w, u, q, k, mat, decay, state, out, heads, tokens, chunks);
#endif
        return;
    }
    const int h = blockIdx.x, row = threadIdx.x;
    float* s = state + (h * 128 + row) * 128;
    for (int c = 0; c < chunks; ++c) {
        const int chunk = h * chunks + c, off = chunk * 32 * 128;
        __half old[128], v[32];
        for (int d = 0; d < 128; ++d) old[d] = __float2half_rn(s[d]);
        for (int t = 0; t < 32; ++t) {
            float pred = 0.0f;
            for (int d = 0; d < 128; d += 16) pred += dot16(old + d, w + off + t * 128 + d);
            v[t] = __float2half_rn(__half2float(u[off + t * 128 + row]) - pred);
        }
        for (int t = 0; t < 32 && c * 32 + t < tokens; ++t) {
            float y = 0.0f;
            for (int d = 0; d < 128; d += 16) y += dot16(old + d, q + off + t * 128 + d);
            for (int d = 0; d < 32; d += 16) y += dot16(v + d, mat + chunk * 1024 + t * 32 + d);
            out[((c * 32 + t) * heads + h) * 128 + row] = y * rsqrtf(128.0f);
        }
        for (int d = 0; d < 128; ++d) {
            const __half* col = k + off + d;
            s[d] = fmaf(s[d], decay[chunk], dot16(v, col, 128)) + dot16(v + 16, col + 16 * 128, 128);
        }
    }
}

// WMMA sums FP16 products in a different order than the scalar reference.
// Check both the FP32 state and the outputs. Padding must remain untouched.
static void compare_wmma(const char* label, float* actual, const std::vector<float>& expected) {
    std::vector<float> got(expected.size());
    check(hipMemcpy(got.data(), actual, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    double diff = 0, norm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double delta = double(got[i]) - expected[i];
        if (!std::isfinite(delta) || std::abs(delta) > 0.003 || (expected[i] == -123 && delta != 0)) {
            std::fprintf(stderr, "%s[%zu]: got %a, expected %a\n", label, i, got[i], expected[i]);
            std::exit(1);
        }
        if (expected[i] == -123) continue;
        diff += delta * delta;
        norm += double(expected[i]) * expected[i];
    }
    const double relative = std::sqrt(diff / norm);
    std::printf("%s relative L2 %.7g\n", label, relative);
    if (!(relative < 0.002)) std::exit(1);
}

static void test_scan(std::mt19937& rng, int tokens = 65, bool native = false) {
    constexpr int heads = 2;
    const int chunks = (tokens + 31) / 32;
    std::uniform_real_distribution<float> sample(-0.15f, 0.15f);
    auto matrix = [&](int width) {
        std::vector<__half> data(heads * chunks * 32 * width);
        for (auto& x : data) x = __float2half_rn(sample(rng));
        return upload(data);
    };
    auto w = matrix(128), u = matrix(128), q = matrix(128), k = matrix(128), mat = matrix(32);
    std::vector<float> state(heads * 128 * 128), decay(heads * chunks);
    // Include sentinel rows after the final token to catch tail writes.
    std::vector<float> out(chunks * 32 * heads * 128, -123.0f);
    for (auto& x : state) x = sample(rng);
    for (auto& x : decay) x = 0.75f + sample(rng);
    auto g = upload(decay), ref_s = upload(state), ref_y = upload(out), s = upload(state), y = upload(out);
    scan<true><<<heads, 128>>>(w, u, q, k, mat, g, ref_s, ref_y, heads, tokens, chunks);
    check(hipGetLastError());
    scan<false><<<dim3(heads, 4), 128>>>(w, u, q, k, mat, g, s, y, heads, tokens, chunks);
    check(hipGetLastError());
    check(hipMemcpy(state.data(), ref_s, state.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(out.data(), ref_y, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (native) {
        compare_wmma("WY output", y, out);
        compare_wmma("WY state", s, state);
    } else {
        compare("WY output", y, out);
        compare("WY state", s, state);
    }
    for (auto p : {w, u, q, k, mat}) check(hipFree(p));
    for (auto p : {g, ref_s, ref_y, s, y}) check(hipFree(p));
}

// One reference wave per state row, then a separate normalization launch.
static __global__ void delta_reference(const float* qkv, const float* ba, const float* dt, const float* a,
                                       float* state, float* raw, int keys, int heads, int tokens, int pitch) {
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int offset = (h * 128 + row) * 128 + 4 * lane;
    float s[4];
    for (int j = 0; j < 4; ++j) s[j] = state[offset + j];
    for (int m = 0; m < tokens; ++m) {
        const float* q = qkv + m * pitch + (h % keys) * 128 + lane * 4;
        const float* k = q + keys * 128;
        const float v = qkv[m * pitch + (2 * keys + h) * 128 + row];
        const float t = ba[(2 * m + 1) * heads + h] + dt[h];
        const float decay = expf(a[h] * (fmaxf(t, 0.0f) + log1pf(expf(-fabsf(t)))));
        const float update = 1.0f / (1.0f + expf(-ba[2 * m * heads + h]));
        for (auto& x : s) x *= decay;
        float pred = s[0] * k[0] + s[1] * k[1] + s[2] * k[2] + s[3] * k[3];
        for (int d = 16; d; d >>= 1) pred += __shfl_down(pred, d);
        const float delta = (v - __shfl(pred, 0)) * update;
        for (int j = 0; j < 4; ++j) s[j] = fmaf(delta, k[j], s[j]);
        float val = s[0] * q[0] + s[1] * q[1] + s[2] * q[2] + s[3] * q[3];
        for (int d = 16; d; d >>= 1) val += __shfl_down(val, d);
        if (!lane) raw[(m * heads + h) * 128 + row] = val * rsqrtf(128.0f);
    }
    for (int j = 0; j < 4; ++j) state[offset + j] = s[j];
}

static __global__ void delta_gate_reference(float* raw, const float* z, int pitch, const float* gamma, bool silu) {
    const int j = threadIdx.x, row = blockIdx.y * gridDim.x + blockIdx.x;
    const float x = raw[row * 128 + j], v = z[blockIdx.y * pitch + blockIdx.x * 128 + j];
    float sum = fmaf(x, x, 0.0f);
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d);
    __shared__ float part[4], inv;
    if (!(j % 32)) part[j / 32] = sum;
    __syncthreads();
    if (!j) inv = rsqrtf((part[0] + part[1] + part[2] + part[3]) / 128.0f + eps);
    __syncthreads();
    const float sigmoid = 1.0f / (1.0f + expf(-v));
    raw[row * 128 + j] = x * inv * gamma[j] * (silu ? v * sigmoid : sigmoid);
}

static void test_delta_gate(std::mt19937& rng, bool wide) {
    constexpr int keys = 2, heads = 6, pitch = (2 * keys + 2 * heads) * 128;
    auto random = [&](int n) {
        std::vector<float> v(n);
        for (auto& x : v) x = std::uniform_real_distribution<float>(-0.2f, 0.2f)(rng);
        return v;
    };
    float* qkv = upload(random(8 * pitch));
    float* z = qkv + (2 * keys + heads) * 128;
    float* ba = upload(random(16 * heads));
    float *dt = upload(random(heads)), *a = upload(random(heads)), *norm = upload(random(128));
    for (int n = 2; n <= 8; ++n) for (bool silu : {false, true}) {
        auto initial = random(128 * 128 * heads), output = random(n * heads * 128 + 32);
        float *s = upload(initial), *ref = upload(initial), *saved = upload(random(initial.size()));
        float *y = upload(output), *raw = upload(output);
        delta_reference<<<dim3(heads, 128), 32>>>(qkv, ba, dt, a, ref, raw, keys, heads, n, pitch);
        delta_gate_reference<<<dim3(heads, n), 128>>>(raw, z, pitch, norm, silu);
        if (!wide && n <= 4)
            qwen4::halo_verify_delta_gate_kernel<4><<<heads, 512>>>(qkv, pitch, ba, ba + heads, 2 * heads,
                dt, a, s, y, keys, heads, n, saved, z, pitch, norm, eps, silu);
        else
            qwen4::halo_verify_delta_gate_kernel<8><<<heads, 1024>>>(qkv, pitch, ba, ba + heads, 2 * heads,
                dt, a, s, y, keys, heads, n, saved, z, pitch, norm, eps, silu);
        compare("delta snapshot", saved, initial);
        check(hipMemcpy(initial.data(), ref, initial.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(output.data(), raw, output.size() * sizeof(float), hipMemcpyDeviceToHost));
        compare("delta state", s, initial);
        compare("delta output", y, output);
        for (float* p : {s, ref, saved, y, raw}) check(hipFree(p));
    }
    for (float* p : {qkv, ba, dt, a, norm}) check(hipFree(p));
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
#if defined(QWEN4_MMA_RDNA3_WMMA)
    if ((std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0 ||
         std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0) &&
        (prop.gcnArchName[7] == 0 || prop.gcnArchName[7] == ':')) {
        std::mt19937 conv_rng(349);
        test_conv(conv_rng);
        test_delta_gate(conv_rng, std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0);
        std::mt19937 rng(349);
        test_solve(rng);
        for (int n : {32, 33, 63, 64, 65, 257, 2048}) test_scan(rng, n, true);
        return 0;
    }
#endif
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    std::mt19937 rng(349);
    test_conv(rng);
    test_solve(rng);
    test_scan(rng);
    test_prep(rng);
    std::puts("gfx1201 recurrent convolution, WY solve, preparation and scan match the references");
    return 0;
}
