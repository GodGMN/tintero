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

// Read each Q8_0 value separately, using a single wave even for down.
// Each split-K partial contributes to lane zero in the original order.
static __device__ float reference_dot(const uint8_t* row, const float* x, int splits) {
    const int lane = threadIdx.x;
    float total = 0.0f;
    for (int split = 0; split < splits; ++split) {
        float partial = 0.0f;
        for (int group = split; group < (splits == 8 ? 32 : 1); group += splits) {
            const int b = group * 8 + lane / 4;
            const uint8_t* block = row + b * 34;
            const float scale = __half2float(__ushort_as_half(block[0] | (block[1] << 8)));
            float sum = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const int k = (lane % 4) * 8 + j;
                sum = fmaf(float(int8_t(block[2 + k])), x[b * 32 + k], sum);
            }
            partial = fmaf(scale, sum, partial);
        }
        for (int d = 16; d; d >>= 1) partial += __shfl_down(partial, d);
        total += partial;
    }
    return total;
}

static __global__ void reference_decode(const uint8_t* w, const float* norm, float* low, float* hidden) {
    const int row = blockIdx.x;
    if (!hidden) {
        const float v = reference_dot(w + row * 8704, norm, 8) * 0.25f;
        if (threadIdx.x == 0) low[row] = (row < 256 ? v : 2.0f) * (1.0f / (1.0f + expf(-v)));
        return;
    }
    float sum = 0.0f;
    for (int st = 0; st < 4; ++st) {
        const int i = st * 2048 + row;
        const float v = reference_dot(w + i * 272, low, 1);
        sum = fmaf(norm[i], 1.0f / (1.0f + expf(-v)), sum);
    }
    if (threadIdx.x == 0) hidden[row] = sum * 0.25f;
}

static void test_decode() {
    std::mt19937 rng(624);
    std::vector<uint8_t> weights(260 * 8704);
    std::vector<float> x(8192);
    for (float& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (size_t i = 0; i < weights.size(); i += 34) {
        weights[i] = rng();
        weights[i + 1] = i % 7 ? 0x14 : 0;
        for (int j = 2; j < 34; ++j) weights[i + j] = rng();
    }
    auto* w = upload(weights);
    auto* norm = upload(x);
    for (int rows : {256, 260}) {
        // Include untouched slots for padded blocks in both comparisons.
        std::vector<float> initial(260 + 2048 + 16, -123.0f);
        auto* ref = upload(initial);
        auto* got = upload(initial);
        reference_decode<<<rows, 32>>>(w, norm, ref, nullptr);
        qwen4::mixer_down_q8_decode_kernel<<<260, dim3(32, 8)>>>(w, 8704, norm, got, got + 256, rows);
        check(hipGetLastError());
        compare("decode low and scatter", got, ref, initial.size());
        reference_decode<<<2048, 32>>>(w, norm, ref, ref + 260);
        qwen4::mixer_up_q8_decode_kernel<<<516, dim3(32, 4)>>>(w, 272, got, norm, got + 260);
        check(hipGetLastError());
        compare("decode hidden", got, ref, initial.size());
        check(hipFree(ref));
        check(hipFree(got));
    }
    check(hipFree(norm));
    check(hipFree(w));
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

#if defined(QWEN4_MMA_RDNA3_WMMA)
static __global__ void reference_low(const float* projection, float* low, float* scatter, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * 260) return;
    const int token = i / 260, col = i % 260;
    const float v = projection[i] * 0.25f;
    const float prob = 1.0f / (1.0f + expf(-v));
    if (col < 256) low[token * 256 + col] = v * prob;
    else scatter[token * 4 + col - 256] = 2.0f * prob;
}

static void test_halo_down() {
    std::mt19937 rng(521);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    auto matrix = [&](int rows) {
        std::vector<__half> data(rows * 8192);
        for (auto& v : data) v = __float2half(sample(rng));
        return upload(data);
    };
    auto* w = matrix(260);
    for (int tokens : {64, 65, 95, 96, 128, 513, 2048}) {
        auto* x = matrix(tokens);
        auto* projection = upload(std::vector<float>(tokens * 260));
        const int lows = tokens * 256 + 64, gates = tokens * 4 + 32;
        auto* low = upload(std::vector<__half>(lows, __float2half(-123.0f)));
        auto* scatter = upload(std::vector<float>(gates, -123.0f));
        auto* ref_low = upload(std::vector<float>(lows, -123.0f));
        auto* ref_scatter = upload(std::vector<float>(gates, -123.0f));
        if (!qwen4::dense_wmma::launch_gemm(w, x, projection, tokens, 260, 8192, nullptr))
            std::exit(1);
        reference_low<<<(tokens * 260 + 255) / 256, 256>>>(projection, ref_low, ref_scatter, tokens);
        qwen4::launch_halo_hc_down(w, x, low, scatter, tokens, nullptr);
        check(hipGetLastError());
        compare("HC low", low, ref_low, lows);
        compare("HC scatter", scatter, ref_scatter, gates);
        for (float* p : {projection, scatter, ref_low, ref_scatter}) check(hipFree(p));
        check(hipFree(low));
        check(hipFree(x));
    }
    check(hipFree(w));
}
#endif

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
#if defined(QWEN4_MMA_RDNA3_WMMA)
    if (std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0) {
        test_decode();
        test_halo_down();
        for (int tokens : {256, 513, 2048, 4096}) test_mixer(tokens);
        std::puts("gfx1151 mixer matches the FP32 and FP16 references");
        return 0;
    }
#endif
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;

    test_decode();
    // Exercise all four remainders and both ends of the tiled range.
    for (int tokens : {252, 255, 256, 257, 508, 511, 512, 513, 514, 515, 516, 1024, 1025, 1028,
                       1536, 2047, 2048})
        test_mixer(tokens);
    std::puts("gfx1201 mixer matches the FP32 and FP16 references");
    return 0;
}
