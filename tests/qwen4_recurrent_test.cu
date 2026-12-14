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

static void test_conv(std::mt19937& rng) {
    std::uniform_real_distribution<float> sample(-2, 2);
    std::vector<float> x(35 * stride), state(4 * channels), weights(4 * channels);
    for (auto* data : {&x, &state, &weights})
        for (auto& v : *data) v = sample(rng);
    for (int i = 0; i < 128 * 4; ++i) weights[i] = 0.0f;
    float *in = upload(x), *ring = upload(state), *w = upload(weights);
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

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    std::mt19937 rng(349);
    test_conv(rng);
    test_solve(rng);
    std::puts("gfx1201 recurrent convolution and WY solve match the references");
    return 0;
}
