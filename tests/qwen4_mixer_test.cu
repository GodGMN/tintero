#include "../src/qwen4/mixer.cuh"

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

// Use the original two-stage reduction with scalar loads. Store FP32
// before converting on the host to catch fused multiply/cast rounding.
static __global__ void reference_norm(float* residual, const float* gamma, const float* block,
                                      const float* scatter, float* norm, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int base = row * 2048;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid * 4 + j % 4 + (j / 4) * 1024;
        const float v = fmaf(scatter[row], block[(row / 4) * 2048 + col], residual[base + col]);
        residual[base + col] = v;
        sum += v * v;
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d);
    __shared__ float partial[8], scale;
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    sum = tid < 8 ? partial[tid] : 0.0f;
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d);
    if (tid == 0) scale = rsqrtf(sum * (1.0f / 2048.0f) + eps);
    __syncthreads();
    for (int col = tid; col < 2048; col += 256)
        norm[base + col] = residual[base + col] * scale * gamma[(row % 4) * 2048 + col];
}

static __global__ void reference_reduce(const __half* norm, const __half* gate, float* hidden) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    for (int st = 0; st < 4; ++st) {
        const int i = (blockIdx.y * 4 + st) * 2048 + col;
        const float prob = 1.0f / (1.0f + expf(-__half2float(gate[i])));
        sum = fmaf(__half2float(norm[i]), prob, sum);
    }
    hidden[blockIdx.y * 2048 + col] = sum * 0.25f;
}

template<typename T>
static T* upload(const std::vector<T>& data) {
    T* p;
    check(hipMalloc(&p, data.size() * sizeof(T)));
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

template<typename T>
static void compare(const char* label, T* actual, const float* reference, int count) {
    std::vector<float> fp32(count);
    std::vector<T> got(count);
    check(hipMemcpy(fp32.data(), reference, count * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(got.data(), actual, count * sizeof(T), hipMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
        const T expected = T(fp32[i]);
        if (std::memcmp(&got[i], &expected, sizeof(T))) {
            std::fprintf(stderr, "%s[%d]: got %a, expected %a\n", label, i, float(got[i]), float(expected));
            std::exit(1);
        }
    }
}

static void test_mixer(int tokens) {
    const int rows = tokens * 4, count = rows * 2048;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(349);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> x(count), g(8192), o(tokens * 2048), w(rows);
    std::vector<__half> logits(count);
    for (auto& v : x) v = sample(rng);
    for (auto& v : g) v = sample(rng);
    for (auto& v : o) v = sample(rng);
    for (auto& v : w) v = sample(rng);
    for (auto& v : logits) v = __float2half(sample(rng) * 12);
    // Rotate the zero stream through a full four-token tile. Each
    // stream uses epsilon once and has nonzero peers sharing gamma.
    for (int t = 0; t < 4; ++t) {
        const int row = t * 4 + t;
        std::fill_n(x.begin() + row * 2048, 2048, 0.0f);
        w[row] = 0;
    }
    float *res = upload(x), *ref = upload(x), *gamma = upload(g), *block = upload(o), *scatter = upload(w);
    __half *gate = upload(logits), *norm, *cached;
    float *expected, *hidden;
    check(hipMalloc(&expected, count * sizeof(float)));
    check(hipMalloc(&norm, count * sizeof(__half)));
    check(hipMalloc(&hidden, tokens * 2048 * sizeof(float)));
    check(hipMalloc(&cached, tokens * 2048 * sizeof(__half)));

    reference_norm<<<rows, 256>>>(ref, gamma, block, scatter, expected, eps);
    qwen4::launch_mixer_rmsnorm_fp16(reinterpret_cast<float4*>(res), reinterpret_cast<float4*>(gamma),
                                    norm, eps, reinterpret_cast<float4*>(block), scatter, tokens, nullptr);
    check(hipGetLastError());
    compare("residual", res, ref, count);
    compare("norm", norm, expected, count);
    reference_reduce<<<dim3(8, tokens), 256>>>(norm, gate, expected);
    qwen4::mixer_reduce_fp16_kernel<<<tokens * 16, 64>>>(norm, gate, hidden, cached);
    check(hipGetLastError());
    compare("hidden", hidden, expected, tokens * 2048);
    compare("cached", cached, expected, tokens * 2048);
    for (float* p : {res, ref, gamma, block, scatter, expected, hidden}) check(hipFree(p));
    for (__half* p : {gate, norm, cached}) check(hipFree(p));
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    // Exercise all four remainders and both ends of the tiled range.
    for (int tokens : {252, 255, 256, 257, 508, 511, 512, 513, 514, 515, 516, 1024, 1025, 1028})
        test_mixer(tokens);
    std::puts("gfx1201 mixer matches the FP32 and FP16 references");
    return 0;
}
