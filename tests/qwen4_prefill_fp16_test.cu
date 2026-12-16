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

static void check_iq4_xs() {
    // Include a partial workgroup. Exercise every signed scale and both
    // nibbles of each byte independently of the GPU's packed loads.
    constexpr int blocks = 257;
    constexpr int count = blocks * 256;
    constexpr int values[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::mt19937 rng(71);
    std::vector<uint8_t> data(blocks * 136);
    std::vector<__half> expected(count), actual(count + 1024);
    for (int b = 0; b < blocks; ++b) {
        uint8_t* block = data.data() + b * 136;
        const __half d = __float2half((int(rng() % 8192) - 4096) / 65536.f);
        std::memcpy(block, &d, sizeof(d));
        for (int g = 0; g < 8; ++g) {
            const int s = (b * 8 + g) % 64;
            block[2 + g / 4] |= (s >> 4) << (2 * (g % 4));
            block[4 + g / 2] |= (s & 15) << (4 * (g % 2));
            for (int j = 0; j < 32; ++j) {
                const int code = rng() % 16;
                block[8 + 16 * g + j % 16] |= code << (4 * (j / 16));
                expected[b * 256 + g * 32 + j] = __float2half(__half2float(d) * (s - 32) * values[code]);
            }
        }
    }
    uint8_t* src;
    __half* dst;
    check(hipMalloc(&src, data.size()));
    check(hipMalloc(&dst, actual.size() * sizeof(__half)));
    check(hipMemset(dst, 0xff, actual.size() * sizeof(__half)));
    check(hipMemcpy(src, data.data(), data.size(), hipMemcpyHostToDevice));
    qwen4::iq4_xs_to_fp16_kernel<<<(count + 1023) / 1024, 128>>>(src, dst, count);
    check(hipGetLastError());
    check(hipMemcpy(actual.data(), dst, actual.size() * sizeof(__half), hipMemcpyDeviceToHost));
    check(hipFree(dst));
    check(hipFree(src));
    // Both gfx1201 kernels produce +0 for a zero scale. The CPU product
    // can produce -0. Compare exactly, allowing the two signs of zero.
    for (int i = 0; i < count; ++i) {
        if (__half2float(actual[i]) != __half2float(expected[i])) {
            std::fprintf(stderr, "IQ4_XS to FP16 mismatch at %d\n", i);
            std::exit(1);
        }
    }
    const uint16_t sentinel = 0xffff;
    for (size_t i = count; i < actual.size(); ++i) {
        if (std::memcmp(&actual[i], &sentinel, sizeof(sentinel))) {
            std::fputs("IQ4_XS conversion wrote past the last block\n", stderr);
            std::exit(1);
        }
    }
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
    check_iq4_xs();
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
