#include "../src/qwen4/prefill_fp16.cuh"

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

static __global__ void activation_product(float a, float b, __half* out) {
    *out = qwen4::activation_to_fp16(a * b);
}

// Read ordinary row-major operands and compute one tile at a time.
// The host supplies independently dequantized weights and rounded inputs.
static __global__ void reference(const __half* w, const __half* x, float* out) {
#if QWEN4_DEVICE_RDNA4_WMMA
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int row = blockIdx.x * 16;
    const int token = blockIdx.y * 16;
    const int lane = threadIdx.x % 16;
    const int half_k = threadIdx.x / 16 * 8;
    Float8 sum = {};
    for (int i = 0; i < 512; i += 16) {
        const int k = (token * 8 + i) % 512 + half_k;
        Half8 a, b;
        __builtin_memcpy(&a, w + (row + lane) * 512 + k, sizeof(a));
        __builtin_memcpy(&b, x + (token + lane) * 512 + k, sizeof(b));
        sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sum);
    }
    for (int i = 0; i < 8; ++i)
        out[(token + lane) * 2048 + row + half_k + i] = sum[i];
#endif
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return 77;
#ifdef QWEN4_NO_RDNA4_WMMA
    return 77;
#endif
    constexpr int width = 512, rows = 2048, max_tokens = 2048;
    constexpr int count = rows * width;
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<uint8_t> blocks(count / 32 * 34);
    std::vector<__half> w(count), rounded(max_tokens * width);
    std::vector<float> x(max_tokens * width);
    for (int i = 0; i < count; i += 32) {
        const __half scale = __float2half(sample(rng) / 128);
        uint8_t* block = blocks.data() + i / 32 * 34;
        std::memcpy(block, &scale, sizeof(scale));
        for (int j = 0; j < 32; ++j) {
            block[2 + j] = uint8_t(rng());
            w[i + j] = __float2half(__half2float(scale) * int8_t(block[2 + j]));
        }
    }
    for (int i = 0; i < max_tokens * width; ++i) {
        x[i] = sample(rng);
        rounded[i] = __float2half(x[i]);
    }

    uint8_t* dq;
    __half *dw, *dx;
    float *input, *out;
    check(hipMalloc(&dq, blocks.size()));
    check(hipMalloc(&dw, count * sizeof(__half)));
    check(hipMalloc(&dx, rounded.size() * sizeof(__half)));
    check(hipMalloc(&input, x.size() * sizeof(float)));
    check(hipMalloc(&out, max_tokens * rows * sizeof(float)));
    check(hipMemcpy(dq, blocks.data(), blocks.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(input, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));

    // FP32 rounds this product to a half-way point. A fused multiply
    // with an FP16 result produces 0x3139 instead of the even 0x313a.
    activation_product<<<1, 1>>>(0x1.450776p-2f, 0x1.075c6ap-1f, dw);
    check(hipGetLastError());
    uint16_t product;
    check(hipMemcpy(&product, dw, sizeof(product), hipMemcpyDeviceToHost));
    if (product != 0x313a) {
        std::fprintf(stderr, "Expected FP32 then FP16 rounding, got 0x%04x\n", unsigned(product));
        return 1;
    }

    // The last group of 32 elements does not fill a 128-thread block.
    constexpr int tail = count - 32;
    check(hipMemset(dw, 0xff, count * sizeof(__half)));
    qwen4::q8_to_fp16_kernel<false><<<count / 1024, 128>>>(dq, dw, tail);
    check(hipGetLastError());
    std::vector<uint16_t> result(count);
    check(hipMemcpy(result.data(), dw, count * sizeof(__half), hipMemcpyDeviceToHost));
    if (std::memcmp(result.data(), w.data(), tail * sizeof(__half))) {
        std::fputs("Q8_0 conversion mismatch\n", stderr);
        return 1;
    }
    for (int i = tail; i < count; ++i) {
        if (result[i] != 0xffff) {
            std::fputs("Q8_0 conversion wrote past the last block\n", stderr);
            return 1;
        }
    }

    check(hipMemcpy(dw, w.data(), count * sizeof(__half), hipMemcpyHostToDevice));
    check(hipMemcpy(dx, rounded.data(), rounded.size() * sizeof(__half), hipMemcpyHostToDevice));
    reference<<<dim3(rows / 16, max_tokens / 16), 32>>>(dw, dx, out);
    check(hipGetLastError());
    std::vector<float> expected(max_tokens * rows);
    check(hipMemcpy(expected.data(), out, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int tokens : {144, 256, 512, 1024, max_tokens}) {
        std::vector<float> got(tokens * rows);
        check(hipMemset(out, 0xff, got.size() * sizeof(float)));
        qwen4::launch_shared_down_fp16(dq, input, out, tokens, dw, dx, nullptr);
        check(hipGetLastError());
        check(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(float))) {
            std::fprintf(stderr, "FP16 shared projection mismatch at %d tokens\n", tokens);
            return 1;
        }
    }
    check(hipFree(out));
    check(hipFree(input));
    check(hipFree(dx));
    check(hipFree(dw));
    check(hipFree(dq));
    std::puts("gfx1201 FP16 weights and packed shared projection match");
    return 0;
}
