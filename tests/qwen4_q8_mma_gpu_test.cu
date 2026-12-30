// Real-GPU correctness & cold-DRAM throughput test for Q8_0 x Q8_1 INT8 Tensor Core MMA kernels
// (small-M split-K, 64x64/64x32 prefill, fused hc_down, fused hc_up_reduce+Q8, fused shexp_down).

#include "../src/qwen4/q8_mma_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static float host_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void quantize_q8_0_host(const float* src, int rows, int K, std::vector<uint8_t>& out, size_t& row_bytes) {
    const int nb = K / 32;
    row_bytes = size_t(nb) * 34;
    out.assign(size_t(rows) * row_bytes, 0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* x = src + size_t(r) * K + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            uint8_t* dst = out.data() + size_t(r) * row_bytes + size_t(b) * 34;
            const __half dh = __float2half(d);
            std::memcpy(dst, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(x[i] * id));
                q = std::max(-127, std::min(127, q));
                dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
}

static void quantize_q8_1_host(const float* src, int M, int K,
                               std::vector<int8_t>& xq, std::vector<__half2>& xds) {
    const int nb = K / 32;
    xq.resize(size_t(M) * K);
    xds.resize(size_t(M) * nb);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            const float* x = src + size_t(m) * K + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int qsum = 0;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(x[i] * id));
                q = std::max(-127, std::min(127, q));
                xq[size_t(m) * K + b * 32 + i] = static_cast<int8_t>(q);
                qsum += q;
            }
            xds[size_t(m) * nb + b] = __floats2half2_rn(d, d * float(qsum));
        }
    }
}

static void ref_q8_0_q8_1(const uint8_t* w, size_t row_bytes,
                          const int8_t* xq, const __half2* xds,
                          float* y, int M, int N, int K) {
    const int nb = K / 32;
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = w + size_t(r) * row_bytes + size_t(b) * 34;
                __half dh;
                std::memcpy(&dh, blk, 2);
                const float dw = __half2float(dh);
                const float dx = __low2float(xds[size_t(m) * nb + b]);
                int32_t dot = 0;
                const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2);
                const int8_t* xv = xq + size_t(m) * K + b * 32;
                for (int i = 0; i < 32; ++i) dot += int32_t(wq[i]) * int32_t(xv[i]);
                acc += (dw * dx) * float(dot);
            }
            y[size_t(m) * N + r] = acc;
        }
    }
}

static float deterministic_val(size_t idx) {
    uint64_t z = idx * 6364136223846793005ULL + 1442695040888963407ULL;
    z ^= z >> 33;
    z *= 0xff51afd7ed558ccdULL;
    z ^= z >> 33;
    return (static_cast<float>(static_cast<int32_t>(z & 0xffff) - 32768) / 32768.0f) * 0.5f;
}

static void run_case(int M, int N, int K, bool prefill, bool bench_cold = false) {
    std::vector<float> wf(size_t(N) * K);
    std::vector<float> xf(size_t(M) * K);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = deterministic_val(i + 17);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = deterministic_val(i + 99991);

    std::vector<uint8_t> wq;
    size_t row_bytes = 0;
    quantize_q8_0_host(wf.data(), N, K, wq, row_bytes);

    std::vector<int8_t> xq;
    std::vector<__half2> xds;
    quantize_q8_1_host(xf.data(), M, K, xq, xds);

    uint8_t* d_w = nullptr;
    int8_t* d_xq = nullptr;
    __half2* d_xds = nullptr;
    float* d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, wq.size()));
    CHECK_CUDA(cudaMalloc(&d_xq, xq.size()));
    CHECK_CUDA(cudaMalloc(&d_xds, xds.size() * sizeof(__half2)));
    CHECK_CUDA(cudaMalloc(&d_y, size_t(M) * N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xds, xds.data(), xds.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    if (prefill) {
        qwen4::q8_mma::launch_prefill(d_w, row_bytes, d_xq, d_xds, d_y, M, N, K, nullptr);
    } else {
        qwen4::q8_mma::launch_small(d_w, row_bytes, d_xq, d_xds, d_y, M, K, N, nullptr);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> hy(size_t(M) * N);
    CHECK_CUDA(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const int check_m = std::min(M, 8);
    const int check_n = std::min(N, 512);
    std::vector<float> ref(size_t(check_m) * check_n);
    ref_q8_0_q8_1(wq.data(), row_bytes, xq.data(), xds.data(), ref.data(), check_m, check_n, K);
    float max_err = 0.0f;
    for (int m = 0; m < check_m; ++m) {
        for (int r = 0; r < check_n; ++r) {
            max_err = std::max(max_err, std::fabs(hy[size_t(m) * N + r] - ref[size_t(m) * check_n + r]));
        }
    }
    std::printf("Q8 MMA %s (%dx%dx%d): max_err=%.2e\n", prefill ? "prefill" : "small", M, N, K, max_err);
    if (max_err > 1e-3f) {
        std::fprintf(stderr, "FAIL: max_err=%.6f\n", max_err);
        std::exit(1);
    }

    if (bench_cold) {
        // Cycle through >= 160 MiB of distinct weight buffers so every launch reads cold DRAM (evicts 96 MiB L2).
        const size_t ring_bytes = size_t(160) << 20;
        const int n_slots = std::max(1, static_cast<int>((ring_bytes + wq.size() - 1) / wq.size()));
        uint8_t* d_ring = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ring, size_t(n_slots) * wq.size()));
        for (int s = 0; s < n_slots; ++s) {
            CHECK_CUDA(cudaMemcpy(d_ring + size_t(s) * wq.size(), wq.data(), wq.size(), cudaMemcpyHostToDevice));
        }
        cudaEvent_t t0, t1;
        CHECK_CUDA(cudaEventCreate(&t0));
        CHECK_CUDA(cudaEventCreate(&t1));
        for (int i = 0; i < 4; ++i) {
            const uint8_t* wp = d_ring + size_t(i % n_slots) * wq.size();
            if (prefill) qwen4::q8_mma::launch_prefill(wp, row_bytes, d_xq, d_xds, d_y, M, N, K, nullptr);
            else qwen4::q8_mma::launch_small(wp, row_bytes, d_xq, d_xds, d_y, M, K, N, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const int iters = prefill ? 16 : 64;
        CHECK_CUDA(cudaEventRecord(t0));
        for (int i = 0; i < iters; ++i) {
            const uint8_t* wp = d_ring + size_t(i % n_slots) * wq.size();
            if (prefill) qwen4::q8_mma::launch_prefill(wp, row_bytes, d_xq, d_xds, d_y, M, N, K, nullptr);
            else qwen4::q8_mma::launch_small(wp, row_bytes, d_xq, d_xds, d_y, M, K, N, nullptr);
        }
        CHECK_CUDA(cudaEventRecord(t1));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        const double us = (ms * 1000.0) / iters;
        const double gb_s = (double(wq.size()) / 1e9) / (us * 1e-6);
        const double tops = (2.0 * double(M) * double(N) * double(K) / 1e12) / (us * 1e-6);
        if (prefill) {
            std::printf("  COLD-DRAM prefill M=%d %dx%d: %.2f us (%.1f TOPS, %.1f GB/s)\n", M, N, K, us, tops, gb_s);
        } else {
            std::printf("  COLD-DRAM small   M=%d %dx%d: %.2f us (%.1f GB/s)\n", M, N, K, us, gb_s);
        }
        CHECK_CUDA(cudaEventDestroy(t0));
        CHECK_CUDA(cudaEventDestroy(t1));
        CHECK_CUDA(cudaFree(d_ring));
    }

    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_xq));
    CHECK_CUDA(cudaFree(d_xds));
    CHECK_CUDA(cudaFree(d_y));
}

static void run_hc_up_test() {
    const int M = 8, rank = 256, streams = 4, width = 2048;
    std::vector<float> wf(size_t(streams) * width * rank);
    std::vector<float> low(size_t(M) * rank), norm(size_t(M) * streams * width);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = deterministic_val(i + 303);
    for (size_t i = 0; i < low.size(); ++i) low[i] = deterministic_val(i + 404);
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = deterministic_val(i + 505);
    std::vector<uint8_t> wq; size_t rb = 0;
    quantize_q8_0_host(wf.data(), streams * width, rank, wq, rb);
    std::vector<int8_t> lq; std::vector<__half2> lds;
    quantize_q8_1_host(low.data(), M, rank, lq, lds);
    std::vector<float> ref_gates(size_t(M) * streams * width);
    ref_q8_0_q8_1(wq.data(), rb, lq.data(), lds.data(), ref_gates.data(), M, streams * width, rank);

    uint8_t* d_w = nullptr; float *d_low = nullptr, *d_norm = nullptr, *d_hid = nullptr;
    int8_t* d_hq = nullptr; __half2* d_hds = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, wq.size()));
    CHECK_CUDA(cudaMalloc(&d_low, low.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm, norm.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hid, size_t(M) * width * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hq, size_t(M) * width));
    CHECK_CUDA(cudaMalloc(&d_hds, size_t(M) * (width / 32) * sizeof(__half2)));
    CHECK_CUDA(cudaMemcpy(d_w, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_low, low.data(), low.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_norm, norm.data(), norm.size() * sizeof(float), cudaMemcpyHostToDevice));

    qwen4::q8_mma::launch_hc_up_reduce_fused_small(d_w, rb, d_low, d_norm, d_hid, d_hq, d_hds, M, width, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_hid(size_t(M) * width);
    CHECK_CUDA(cudaMemcpy(h_hid.data(), d_hid, h_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < width; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < streams; ++s) {
                const float g = ref_gates[size_t(m) * streams * width + size_t(s) * width + i];
                acc += norm[(size_t(m) * streams + s) * width + i] * host_sigmoid(g);
            }
            max_err = std::max(max_err, std::fabs(h_hid[size_t(m) * width + i] - acc * 0.25f));
        }
    }
    std::printf("hc_up_reduce_q8_mma_fused (M=%d): max_err=%.2e\n", M, max_err);
    if (max_err > 1e-3f) { std::fprintf(stderr, "FAIL hc_up_reduce\n"); std::exit(1); }
    CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_low)); CHECK_CUDA(cudaFree(d_norm));
    CHECK_CUDA(cudaFree(d_hid)); CHECK_CUDA(cudaFree(d_hq)); CHECK_CUDA(cudaFree(d_hds));
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("Skipping INT8 mma.m16n8k32 test on sm_%d%d\n", prop.major, prop.minor);
        return 0;
    }

    run_case(2, 512, 2048, false);
    run_case(3, 2048, 512, false);
    run_case(5, 2048, 4096, false);
    run_case(7, 4096, 2048, false);
    run_case(8, 12288, 2048, false, true);
    run_case(8, 2048, 4096, false, true);
    run_case(8, 512, 2048, false, true);
    run_case(8, 260, 8192, false, true);

    run_case(17, 260, 2048, true);
    run_case(64, 2048, 4096, true);
    run_case(2048, 12288, 2048, true, true);

    run_hc_up_test();

    std::printf("qwen4_q8_mma_gpu_test: OK\n");
    return 0;
}
