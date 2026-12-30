#include "qwen4/dense_quant.hpp"
#include "qwen4/q8_mma_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace qwen4;

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void check(bool c, const char* msg) {
    if (!c) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void quantize_x_q8_1(const float* x, int M, int K,
                            std::vector<int8_t>& xq, std::vector<__half2>& xds) {
    const int nb = K / 32;
    xq.resize(size_t(M) * K);
    xds.resize(size_t(M) * nb);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            const float* src = x + size_t(m) * K + size_t(b) * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qsum = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(src[j] * id)), -127, 127);
                xq[size_t(m) * K + size_t(b) * 32 + j] = static_cast<int8_t>(q);
                qsum += q;
            }
            const uint16_t d_bits = f32_to_fp16_bits_rn(d);
            const uint16_t s_bits = f32_to_fp16_bits_rn(d * float(qsum));
            uint32_t pair = uint32_t(d_bits) | (uint32_t(s_bits) << 16);
            __half2 h2;
            std::memcpy(&h2, &pair, 4);
            xds[size_t(m) * nb + b] = h2;
        }
    }
}

static float ref_dot_q8_0_q8_1(const uint8_t* w_row, const int8_t* xq_row, const __half2* xds_row, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + size_t(b) * 34;
        uint16_t dw_bits = 0;
        std::memcpy(&dw_bits, blk, 2);
        const float dw = fp16_bits_to_f32(dw_bits);
        uint32_t h2_bits = 0;
        std::memcpy(&h2_bits, &xds_row[b], 4);
        const float dx = fp16_bits_to_f32(static_cast<uint16_t>(h2_bits & 0xFFFFu));
        int32_t acc = 0;
        for (int j = 0; j < 32; ++j) {
            acc += static_cast<int32_t>(static_cast<int8_t>(blk[2 + j])) *
                   static_cast<int32_t>(xq_row[size_t(b) * 32 + j]);
        }
        sum += (dw * dx) * static_cast<float>(acc);
    }
    return sum;
}

int main() {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    if (prop.major < 8) {
        std::printf("qwen4_q8_mma_gpu_test: SKIP (requires sm_80+)\n");
        return 0;
    }

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.15f);

    // 1. Parity for small-M (M = 2, 3, 5, 8) across KWARPS = 1, 2, 4 shapes.
    struct Shape { int M, N, K; };
    const Shape small_shapes[] = {
        {2, 512, 2048},
        {3, 2048, 512},
        {5, 2048, 4096},
        {7, 4096, 2048},
        {8, 12288, 2048},
        {8, 260, 8192},
    };
    for (const auto& sh : small_shapes) {
        const size_t rb = size_t(sh.K / 32) * 34;
        std::vector<float> wf(size_t(sh.N) * sh.K), xf(size_t(sh.M) * sh.K);
        for (float& v : wf) v = nd(rng);
        for (float& v : xf) v = nd(rng) * 2.0f;
        std::vector<uint8_t> wq(size_t(sh.N) * rb);
        for (int r = 0; r < sh.N; ++r) {
            for (int b = 0; b < sh.K / 32; ++b) {
                quantize_block32_to_q8_0(wf.data() + size_t(r) * sh.K + size_t(b) * 32,
                                         wq.data() + size_t(r) * rb + size_t(b) * 34);
            }
        }
        std::vector<int8_t> xq;
        std::vector<__half2> xds;
        quantize_x_q8_1(xf.data(), sh.M, sh.K, xq, xds);

        uint8_t* d_w = nullptr;
        int8_t* d_xq = nullptr;
        __half2* d_xds = nullptr;
        float* d_y = nullptr;
        ck(cudaMalloc(&d_w, wq.size()), "mw");
        ck(cudaMalloc(&d_xq, xq.size()), "mxq");
        ck(cudaMalloc(&d_xds, xds.size() * sizeof(__half2)), "mxds");
        ck(cudaMalloc(&d_y, size_t(sh.M) * sh.N * sizeof(float)), "my");
        ck(cudaMemcpy(d_w, wq.data(), wq.size(), cudaMemcpyHostToDevice), "cw");
        ck(cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice), "cxq");
        ck(cudaMemcpy(d_xds, xds.data(), xds.size() * sizeof(__half2), cudaMemcpyHostToDevice), "cxds");

        q8_mma::launch_small(d_w, rb, d_xq, d_xds, d_y, sh.M, sh.K, sh.N, nullptr);
        ck(cudaDeviceSynchronize(), "sync small");
        std::vector<float> gy(size_t(sh.M) * sh.N);
        ck(cudaMemcpy(gy.data(), d_y, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h small");

        float max_err = 0.0f;
        const int step_r = std::max(1, sh.N / 32);
        for (int m = 0; m < sh.M; ++m) {
            for (int r = 0; r < sh.N; r += step_r) {
                const float ref = ref_dot_q8_0_q8_1(wq.data() + size_t(r) * rb,
                                                    xq.data() + size_t(m) * sh.K,
                                                    xds.data() + size_t(m) * (sh.K / 32), sh.K);
                max_err = std::max(max_err, std::fabs(gy[size_t(m) * sh.N + r] - ref));
            }
        }
        std::printf("Q8 MMA small (%dx%dx%d): max_err=%.2e\n", sh.M, sh.N, sh.K, max_err);
        check(max_err < 1e-3f, "Q8 MMA small matches CPU Q8_0xQ8_1 ref");

        if (sh.M == 8 && sh.N == 12288 && sh.K == 2048) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0");
            ck(cudaEventCreate(&e1), "e1");
            for (int i = 0; i < 20; ++i) q8_mma::launch_small(d_w, rb, d_xq, d_xds, d_y, sh.M, sh.K, sh.N, nullptr);
            ck(cudaDeviceSynchronize(), "warm");
            constexpr int ITERS = 200;
            ck(cudaEventRecord(e0), "r0");
            for (int i = 0; i < ITERS; ++i) q8_mma::launch_small(d_w, rb, d_xq, d_xds, d_y, sh.M, sh.K, sh.N, nullptr);
            ck(cudaEventRecord(e1), "r1");
            ck(cudaEventSynchronize(e1), "s1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            const double us = double(ms) * 1000.0 / ITERS;
            const double bw = double(wq.size()) / (us * 1e-6) / 1e9;
            std::printf("Q8 MMA M=8 12288x2048: %.2f us (%.1f GB/s)\n", us, bw);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(d_w); cudaFree(d_xq); cudaFree(d_xds); cudaFree(d_y);
    }

    // 2. Parity + microbench for Prefill Q8 MMA (M = 17, 64, 2048).
    const Shape prefill_shapes[] = {
        {17, 260, 2048},
        {64, 2048, 4096},
        {2048, 12288, 2048},
    };
    for (const auto& sh : prefill_shapes) {
        const size_t rb = size_t(sh.K / 32) * 34;
        std::vector<float> wf(size_t(sh.N) * sh.K), xf(size_t(sh.M) * sh.K);
        for (float& v : wf) v = nd(rng);
        for (float& v : xf) v = nd(rng) * 2.0f;
        std::vector<uint8_t> wq(size_t(sh.N) * rb);
        for (int r = 0; r < sh.N; ++r) {
            for (int b = 0; b < sh.K / 32; ++b) {
                quantize_block32_to_q8_0(wf.data() + size_t(r) * sh.K + size_t(b) * 32,
                                         wq.data() + size_t(r) * rb + size_t(b) * 34);
            }
        }
        std::vector<int8_t> xq;
        std::vector<__half2> xds;
        quantize_x_q8_1(xf.data(), sh.M, sh.K, xq, xds);

        uint8_t* d_w = nullptr;
        int8_t* d_xq = nullptr;
        __half2* d_xds = nullptr;
        float* d_y = nullptr;
        ck(cudaMalloc(&d_w, wq.size()), "mw");
        ck(cudaMalloc(&d_xq, xq.size()), "mxq");
        ck(cudaMalloc(&d_xds, xds.size() * sizeof(__half2)), "mxds");
        ck(cudaMalloc(&d_y, size_t(sh.M) * sh.N * sizeof(float)), "my");
        ck(cudaMemcpy(d_w, wq.data(), wq.size(), cudaMemcpyHostToDevice), "cw");
        ck(cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice), "cxq");
        ck(cudaMemcpy(d_xds, xds.data(), xds.size() * sizeof(__half2), cudaMemcpyHostToDevice), "cxds");

        q8_mma::launch_prefill(d_w, rb, d_xq, d_xds, d_y, sh.M, sh.N, sh.K, nullptr);
        ck(cudaDeviceSynchronize(), "sync prefill");
        std::vector<float> gy(size_t(sh.M) * sh.N);
        ck(cudaMemcpy(gy.data(), d_y, gy.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h prefill");

        float max_err = 0.0f;
        const int step_m = std::max(1, sh.M / 8);
        const int step_r = std::max(1, sh.N / 16);
        for (int m = 0; m < sh.M; m += step_m) {
            for (int r = 0; r < sh.N; r += step_r) {
                const float ref = ref_dot_q8_0_q8_1(wq.data() + size_t(r) * rb,
                                                    xq.data() + size_t(m) * sh.K,
                                                    xds.data() + size_t(m) * (sh.K / 32), sh.K);
                max_err = std::max(max_err, std::fabs(gy[size_t(m) * sh.N + r] - ref));
            }
        }
        std::printf("Q8 MMA prefill (%dx%dx%d): max_err=%.2e\n", sh.M, sh.N, sh.K, max_err);
        check(max_err < 1e-3f, "Q8 MMA prefill matches CPU Q8_0xQ8_1 ref");

        if (sh.M == 2048 && sh.N == 12288 && sh.K == 2048) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0");
            ck(cudaEventCreate(&e1), "e1");
            for (int i = 0; i < 10; ++i) q8_mma::launch_prefill(d_w, rb, d_xq, d_xds, d_y, sh.M, sh.N, sh.K, nullptr);
            ck(cudaDeviceSynchronize(), "warm");
            constexpr int ITERS = 50;
            ck(cudaEventRecord(e0), "r0");
            for (int i = 0; i < ITERS; ++i) q8_mma::launch_prefill(d_w, rb, d_xq, d_xds, d_y, sh.M, sh.N, sh.K, nullptr);
            ck(cudaEventRecord(e1), "r1");
            ck(cudaEventSynchronize(e1), "s1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            const double us = double(ms) * 1000.0 / ITERS;
            const double tops = (2.0 * double(sh.M) * double(sh.N) * double(sh.K)) / (us * 1e-6) / 1e12;
            std::printf("Q8 MMA prefill M=2048 12288x2048: %.2f us (%.1f TOPS)\n", us, tops);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(d_w); cudaFree(d_xq); cudaFree(d_xds); cudaFree(d_y);
    }

    std::printf("qwen4_q8_mma_gpu_test: OK\n");
    return 0;
}
