// Real-GPU correctness & cold-DRAM throughput test for Blackwell sm_120a NVFP4 dense,
// Hyper-Connection, shared-expert, and 64x64 prefill kernels.

#include "../src/qwen4/nvfp4_dense_kernels.hpp"
#include "../src/qwen4/nvfp4_moe_kernels.cuh"
#include "../src/qwen4/dflash2.cuh"
#include "../src/qwen4/top20.cuh"
#include "../src/qwen4/head_proxy.cuh"
#include "../src/qwen4/q8_mma_kernels.cuh"

#include <cuda_bf16.h>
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

static float det_val(size_t idx) {
    uint64_t z = idx * 6364136223846793005ULL + 1442695040888963407ULL;
    z ^= z >> 33;
    z *= 0xff51afd7ed558ccdULL;
    z ^= z >> 33;
    return (static_cast<float>(static_cast<int32_t>(z & 0xffff) - 32768) / 32768.0f) * 0.5f;
}

static float host_sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

// Exact CPU W4A4 dot product matching GPU m16n8k64 (validates scale layout, swizzle, and tile tails to <1e-3!).
static float dot_nvfp4_w4a4_ref(const uint8_t* w_slab, int N, int K, int row,
                                const uint8_t* x_fp4_row, const uint8_t* x_sf_row, float x_outer) {
    const size_t fp4_rb = qwen4::nvfp4::fp4_row_bytes(K);
    const size_t sf_off = qwen4::nvfp4::sf_offset(N, K);
    const size_t sf_rb  = qwen4::nvfp4::sf_row_bytes(K);
    const float w_s2    = *reinterpret_cast<const float*>(w_slab + qwen4::nvfp4::meta_offset(N, K));
    const uint8_t* w_fp4 = w_slab + size_t(row) * fp4_rb;
    const uint8_t* w_sf  = w_slab + sf_off + size_t(row) * sf_rb;
    double acc = 0.0;
    const int nb = K >> 4;
    for (int b = 0; b < nb; ++b) {
        const uint8_t wsb = w_sf[b];
        const float ws = ((wsb & 0x7Fu) == 0x7Fu) ? 0.0f : qwen4::nvfp4::f8_e4m3_to_f32(wsb & 0x7Fu);
        const uint8_t xsb = x_sf_row[b];
        const float xs = ((xsb & 0x7Fu) == 0x7Fu) ? 0.0f : qwen4::nvfp4::f8_e4m3_to_f32(xsb & 0x7Fu);
        double blk_dot = 0.0;
        for (int j = 0; j < 8; ++j) {
            const uint8_t wb = w_fp4[(b << 3) + j];
            const uint8_t xb = x_fp4_row[(b << 3) + j];
            blk_dot += double(qwen4::nvfp4::e2m1_to_f32(wb & 0xFu)) * double(qwen4::nvfp4::e2m1_to_f32(xb & 0xFu));
            blk_dot += double(qwen4::nvfp4::e2m1_to_f32(wb >> 4)) * double(qwen4::nvfp4::e2m1_to_f32(xb >> 4));
        }
        acc += blk_dot * double(ws) * double(xs);
    }
    return static_cast<float>(acc * double(w_s2) * double(x_outer));
}

static void test_dense_case(int M, int N, int K, bool bench_cold) {
    std::vector<float> wf(size_t(N) * K), xf(size_t(M) * K);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = det_val(i + 13);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = det_val(i + 77777);

    const size_t eb = qwen4::nvfp4::expert_bytes(N, K);
    std::vector<uint8_t> w_slab(eb, 0);
    qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wf.data(), N, K, w_slab.data());

    uint8_t *d_w = nullptr, *d_xfp4 = nullptr, *d_xsf = nullptr;
    float *d_x = nullptr, *d_xout = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, eb));
    CHECK_CUDA(cudaMalloc(&d_x, xf.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xfp4, size_t(M) * (K >> 1)));
    CHECK_CUDA(cudaMalloc(&d_xsf, size_t(M) * (K >> 4)));
    CHECK_CUDA(cudaMalloc(&d_xout, size_t(M) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, size_t(M) * N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, w_slab.data(), eb, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (M == 1) {
        qwen4::nvfp4_dense::launch_gemv_nvfp4_m1(d_w, d_x, d_y, K, N, nullptr);
    } else if (M <= 8) {
        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_x, d_xfp4, d_xsf, d_xout, M, K, nullptr);
        qwen4::nvfp4_dense::launch_nvfp4_mma_small(d_w, d_xfp4, d_xsf, d_xout, d_y, M, K, N, nullptr);
    } else {
        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_x, d_xfp4, d_xsf, d_xout, M, K, nullptr);
        qwen4::nvfp4_dense::launch_nvfp4_mma_prefill(d_w, d_xfp4, d_xsf, d_xout, d_y, M, N, K, nullptr);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> hy(size_t(M) * N);
    CHECK_CUDA(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const int cm = std::min(M, 8), cn = std::min(N, 256);
    std::vector<float> got(size_t(cm) * cn), ref(size_t(cm) * cn);
    for (int m = 0; m < cm; ++m) {
        for (int r = 0; r < cn; ++r) {
            got[size_t(m) * cn + r] = hy[size_t(m) * N + r];
            ref[size_t(m) * cn + r] = qwen4::nvfp4::dot_nvfp4_f32_ref(w_slab.data(), N, K, r, xf.data() + size_t(m) * K);
        }
    }
    const double rl2 = rel_l2(got, ref);
    double rl2_w4a4 = 0.0;
    if (M > 1) {
        std::vector<uint8_t> hxf(size_t(M) * (K >> 1)), hxs(size_t(M) * (K >> 4));
        std::vector<float> hxo(M);
        CHECK_CUDA(cudaMemcpy(hxf.data(), d_xfp4, hxf.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hxs.data(), d_xsf, hxs.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hxo.data(), d_xout, hxo.size() * sizeof(float), cudaMemcpyDeviceToHost));
        // Spot-check first, middle, AND tail rows/tokens to catch any tile-boundary or swizzle bug!
        const int check_m[4] = {0, std::min(M - 1, 7), M / 2, M - 1};
        const int check_r[4] = {0, std::min(N - 1, 63), N / 2, N - 1};
        std::vector<float> g_ex, r_ex;
        for (int mi = 0; mi < 4; ++mi) {
            const int m = check_m[mi];
            for (int ri = 0; ri < 4; ++ri) {
                const int r = check_r[ri];
                g_ex.push_back(hy[size_t(m) * N + r]);
                r_ex.push_back(dot_nvfp4_w4a4_ref(
                    w_slab.data(), N, K, r,
                    hxf.data() + size_t(m) * (K >> 1),
                    hxs.data() + size_t(m) * (K >> 4), hxo[m]));
            }
        }
        rl2_w4a4 = rel_l2(g_ex, r_ex);
        if (rl2_w4a4 > 1e-3) {
            std::fprintf(stderr, "FAIL EXACT W4A4 (%dx%dx%d): rel_L2=%.6f > 1e-3\n", M, N, K, rl2_w4a4);
            std::exit(1);
        }
    }
    std::printf("NVFP4 dense (%dx%dx%d): rel_L2_f32=%.4f rel_L2_w4a4=%.2e\n", M, N, K, rl2, rl2_w4a4);
    const double tol = (M == 1) ? 0.01 : 0.14;
    if (rl2 > tol) {
        std::fprintf(stderr, "FAIL NVFP4 dense (%dx%dx%d): rel_L2=%.4f > %.4f\n", M, N, K, rl2, tol);
        std::exit(1);
    }

    if (bench_cold) {
        const size_t ring_bytes = size_t(160) << 20;
        const int n_slots = std::max(1, static_cast<int>((ring_bytes + eb - 1) / eb));
        uint8_t* d_ring = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ring, size_t(n_slots) * eb));
        for (int s = 0; s < n_slots; ++s) {
            CHECK_CUDA(cudaMemcpy(d_ring + size_t(s) * eb, w_slab.data(), eb, cudaMemcpyHostToDevice));
        }
        cudaEvent_t t0, t1;
        CHECK_CUDA(cudaEventCreate(&t0));
        CHECK_CUDA(cudaEventCreate(&t1));
        for (int i = 0; i < 4; ++i) {
            const uint8_t* wp = d_ring + size_t(i % n_slots) * eb;
            if (M == 1) qwen4::nvfp4_dense::launch_gemv_nvfp4_m1(wp, d_x, d_y, K, N, nullptr);
            else if (M <= 8) qwen4::nvfp4_dense::launch_nvfp4_mma_small(wp, d_xfp4, d_xsf, d_xout, d_y, M, K, N, nullptr);
            else qwen4::nvfp4_dense::launch_nvfp4_mma_prefill(wp, d_xfp4, d_xsf, d_xout, d_y, M, N, K, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const int iters = (M > 8) ? 20 : 64;
        CHECK_CUDA(cudaEventRecord(t0));
        for (int i = 0; i < iters; ++i) {
            const uint8_t* wp = d_ring + size_t(i % n_slots) * eb;
            if (M == 1) qwen4::nvfp4_dense::launch_gemv_nvfp4_m1(wp, d_x, d_y, K, N, nullptr);
            else if (M <= 8) qwen4::nvfp4_dense::launch_nvfp4_mma_small(wp, d_xfp4, d_xsf, d_xout, d_y, M, K, N, nullptr);
            else qwen4::nvfp4_dense::launch_nvfp4_mma_prefill(wp, d_xfp4, d_xsf, d_xout, d_y, M, N, K, nullptr);
        }
        CHECK_CUDA(cudaEventRecord(t1));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        const double us = (ms * 1000.0) / iters;
        const double gbs = (double(eb) / 1e9) / (us * 1e-6);
        const double tflops = (2.0 * double(M) * double(N) * double(K) / 1e12) / (us * 1e-6);
        if (M > 8) std::printf("  COLD-DRAM prefill M=%d %dx%d: %.2f us (%.1f TFLOPS)\n", M, N, K, us, tflops);
        else std::printf("  COLD-DRAM M=%d %dx%d: %.2f us (%.1f GB/s)\n", M, N, K, us, gbs);
        CHECK_CUDA(cudaEventDestroy(t0));
        CHECK_CUDA(cudaEventDestroy(t1));
        CHECK_CUDA(cudaFree(d_ring));
    }

    CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xfp4)); CHECK_CUDA(cudaFree(d_xsf));
    CHECK_CUDA(cudaFree(d_xout)); CHECK_CUDA(cudaFree(d_y));
}

static void test_hc_and_shexp() {
    const int width = 2048, streams = 4, rank = 256, down_rows = 260, K_down = 8192, ff = 512;
    // 1. hc_up_reduce M=1 & M=8
    {
        const int M = 8;
        std::vector<float> wf(size_t(streams) * width * rank), low(size_t(M) * rank), norm(size_t(M) * streams * width);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = det_val(i + 111);
        for (size_t i = 0; i < low.size(); ++i) low[i] = det_val(i + 222);
        for (size_t i = 0; i < norm.size(); ++i) norm[i] = det_val(i + 333);
        const size_t eb = qwen4::nvfp4::expert_bytes(streams * width, rank);
        std::vector<uint8_t> w_slab(eb, 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wf.data(), streams * width, rank, w_slab.data());

        uint8_t* d_w = nullptr; float *d_low = nullptr, *d_norm = nullptr, *d_hid = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, eb));
        CHECK_CUDA(cudaMalloc(&d_low, low.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_norm, norm.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_w, w_slab.data(), eb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_low, low.data(), low.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_norm, norm.data(), norm.size() * sizeof(float), cudaMemcpyHostToDevice));

        // M=1
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_m1(d_w, d_low, d_norm, d_hid, width, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h1(width), r1(width);
        CHECK_CUDA(cudaMemcpy(h1.data(), d_hid, width * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < width; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < streams; ++s) {
                float g = qwen4::nvfp4::dot_nvfp4_f32_ref(w_slab.data(), streams * width, rank, s * width + i, low.data());
                acc += norm[size_t(s) * width + i] * host_sig(g);
            }
            r1[i] = acc * 0.25f;
        }
        double e1 = rel_l2(h1, r1);
        std::printf("hc_up_reduce_nvfp4_m1: rel_L2=%.5f\n", e1);
        if (e1 > 0.01) { std::fprintf(stderr, "FAIL hc_up M=1\n"); std::exit(1); }

        // M=8
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small(d_w, d_low, d_norm, d_hid, M, width, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h8(size_t(M) * width), r8(size_t(M) * width);
        CHECK_CUDA(cudaMemcpy(h8.data(), d_hid, h8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < width; ++i) {
                float acc = 0.0f;
                for (int s = 0; s < streams; ++s) {
                    float g = qwen4::nvfp4::dot_nvfp4_f32_ref(w_slab.data(), streams * width, rank, s * width + i, low.data() + size_t(m) * rank);
                    acc += norm[(size_t(m) * streams + s) * width + i] * host_sig(g);
                }
                r8[size_t(m) * width + i] = acc * 0.25f;
            }
        }
        double e8 = rel_l2(h8, r8);
        std::printf("hc_up_reduce_nvfp4_mma (M=8): rel_L2=%.4f\n", e8);
        if (e8 > 0.05) { std::fprintf(stderr, "FAIL hc_up M=8\n"); std::exit(1); }

        // Prefill fused hc_up_reduce (M=64)
        {
            const int PM = 64;
            std::vector<float> plow(size_t(PM) * rank), pnorm(size_t(PM) * streams * width);
            for (size_t i = 0; i < plow.size(); ++i) plow[i] = det_val(i + 1234);
            for (size_t i = 0; i < pnorm.size(); ++i) pnorm[i] = det_val(i + 5678);
            uint8_t *d_lf = nullptr, *d_ls = nullptr;
            float *d_pl = nullptr, *d_lo = nullptr, *d_pn = nullptr, *d_ph = nullptr;
            CHECK_CUDA(cudaMalloc(&d_pl, plow.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_lf, size_t(PM) * (rank >> 1)));
            CHECK_CUDA(cudaMalloc(&d_ls, size_t(PM) * (rank >> 4)));
            CHECK_CUDA(cudaMalloc(&d_lo, size_t(PM) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_pn, pnorm.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ph, size_t(PM) * width * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_pl, plow.data(), plow.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pn, pnorm.data(), pnorm.size() * sizeof(float), cudaMemcpyHostToDevice));
            qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_pl, d_lf, d_ls, d_lo, PM, rank, nullptr);
            qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_prefill(d_w, d_lf, d_ls, d_lo, d_pn, d_ph, PM, width, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> hp(size_t(PM) * width), rp(size_t(8) * width);
            CHECK_CUDA(cudaMemcpy(hp.data(), d_ph, hp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> hp8(hp.begin(), hp.begin() + 8 * width);
            for (int m = 0; m < 8; ++m) {
                for (int i = 0; i < width; ++i) {
                    float acc = 0.0f;
                    for (int s = 0; s < streams; ++s) {
                        float g = qwen4::nvfp4::dot_nvfp4_f32_ref(w_slab.data(), streams * width, rank, s * width + i, plow.data() + size_t(m) * rank);
                        acc += pnorm[(size_t(m) * streams + s) * width + i] * host_sig(g);
                    }
                    rp[size_t(m) * width + i] = acc * 0.25f;
                }
            }
            double ep = rel_l2(hp8, rp);
            std::printf("hc_up_reduce_nvfp4_mma_prefill (M=64): rel_L2=%.4f\n", ep);
            if (ep > 0.05) { std::fprintf(stderr, "FAIL hc_up prefill\n"); std::exit(1); }
            CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_lf)); CHECK_CUDA(cudaFree(d_ls));
            CHECK_CUDA(cudaFree(d_lo)); CHECK_CUDA(cudaFree(d_pn)); CHECK_CUDA(cudaFree(d_ph));
        }

        CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_low));
        CHECK_CUDA(cudaFree(d_norm)); CHECK_CUDA(cudaFree(d_hid));
    }

    // 2. hc_down M=1 & M=8
    {
        const int M = 8;
        std::vector<float> wf(size_t(down_rows) * K_down), xf(size_t(M) * K_down);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = det_val(i + 444);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = det_val(i + 555);
        const size_t eb = qwen4::nvfp4::expert_bytes(down_rows, K_down);
        std::vector<uint8_t> w_slab(eb, 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wf.data(), down_rows, K_down, w_slab.data());

        uint8_t *d_w = nullptr, *d_xf = nullptr, *d_xs = nullptr;
        float *d_x = nullptr, *d_xo = nullptr, *d_tmp = nullptr, *d_low = nullptr, *d_sc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, eb));
        CHECK_CUDA(cudaMalloc(&d_x, xf.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf, size_t(M) * (K_down >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (K_down >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tmp, size_t(8) * size_t(M) * down_rows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_low, size_t(M) * rank * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc, size_t(M) * streams * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_w, w_slab.data(), eb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__half> xh1(K_down);
        for (int i = 0; i < K_down; ++i) xh1[i] = __float2half(xf[i]);
        __half2* d_xh2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_xh2, size_t(K_down) * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(d_xh2, xh1.data(), size_t(K_down) * sizeof(__half), cudaMemcpyHostToDevice));

        qwen4::nvfp4_dense::launch_hc_down_nvfp4_m1(d_w, d_x, d_xh2, d_low, d_sc, K_down, rank, streams, down_rows, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> hl1(rank), rl1(rank);
        CHECK_CUDA(cudaMemcpy(hl1.data(), d_low, rank * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rank; ++r) {
            float vm = qwen4::nvfp4::dot_nvfp4_f32_ref(w_slab.data(), down_rows, K_down, r, xf.data()) / float(streams);
            rl1[r] = vm * host_sig(vm);
        }
        double e1 = rel_l2(hl1, rl1);
        std::printf("hc_down_nvfp4_m1 (h2): rel_L2=%.5f\n", e1);
        if (e1 > 0.01) { std::fprintf(stderr, "FAIL hc_down M=1\n"); std::exit(1); }
        CHECK_CUDA(cudaFree(d_xh2));

        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_x, d_xf, d_xs, d_xo, M, K_down, nullptr);
        qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma(d_w, d_xf, d_xs, d_xo, d_tmp, d_low, d_sc, M, K_down, rank, streams, down_rows, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> hl8(size_t(M) * rank), rl8(size_t(M) * rank);
        CHECK_CUDA(cudaMemcpy(hl8.data(), d_low, hl8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < rank; ++r) {
                float vm = qwen4::nvfp4::dot_nvfp4_f32_ref(w_slab.data(), down_rows, K_down, r, xf.data() + size_t(m) * K_down) / float(streams);
                rl8[size_t(m) * rank + r] = vm * host_sig(vm);
            }
        }
        double e8 = rel_l2(hl8, rl8);
        std::printf("hc_down_nvfp4_mma (M=8): rel_L2=%.4f\n", e8);
        if (e8 > 0.14) { std::fprintf(stderr, "FAIL hc_down M=8\n"); std::exit(1); }

        CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_xf)); CHECK_CUDA(cudaFree(d_xs));
        CHECK_CUDA(cudaFree(d_xo)); CHECK_CUDA(cudaFree(d_tmp)); CHECK_CUDA(cudaFree(d_low)); CHECK_CUDA(cudaFree(d_sc));
    }

    // 3. shexp_fused_gate_up M=1 & M=8
    {
        const int M = 8;
        std::vector<float> wg(size_t(ff) * width), wu(size_t(ff) * width), xf(size_t(M) * width);
        for (size_t i = 0; i < wg.size(); ++i) wg[i] = det_val(i + 666);
        for (size_t i = 0; i < wu.size(); ++i) wu[i] = det_val(i + 777);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = det_val(i + 888);
        const size_t eb = qwen4::nvfp4::expert_bytes(ff, width);
        std::vector<uint8_t> sg(eb, 0), su(eb, 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wg.data(), ff, width, sg.data());
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wu.data(), ff, width, su.data());

        uint8_t *d_g = nullptr, *d_u = nullptr, *d_xf = nullptr, *d_xs = nullptr;
        float *d_x = nullptr, *d_xo = nullptr, *d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_g, eb)); CHECK_CUDA(cudaMalloc(&d_u, eb));
        CHECK_CUDA(cudaMalloc(&d_x, xf.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf, size_t(M) * (width >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (width >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out, size_t(M) * ff * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_g, sg.data(), eb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_u, su.data(), eb, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));

        qwen4::nvfp4_dense::launch_shexp_gate_up_nvfp4_m1(d_g, d_u, d_x, d_out, width, ff, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ho1(ff), ro1(ff);
        CHECK_CUDA(cudaMemcpy(ho1.data(), d_out, ff * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < ff; ++r) {
            float g = qwen4::nvfp4::dot_nvfp4_f32_ref(sg.data(), ff, width, r, xf.data());
            float u = qwen4::nvfp4::dot_nvfp4_f32_ref(su.data(), ff, width, r, xf.data());
            ro1[r] = (g * host_sig(g)) * u;
        }
        double e1 = rel_l2(ho1, ro1);
        std::printf("shexp_fused_gate_up_nvfp4_m1: rel_L2=%.5f\n", e1);
        if (e1 > 0.01) { std::fprintf(stderr, "FAIL shexp M=1\n"); std::exit(1); }

        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_x, d_xf, d_xs, d_xo, M, width, nullptr);
        qwen4::nvfp4_dense::launch_shexp_gate_up_nvfp4_mma_small(d_g, d_u, d_xf, d_xs, d_xo, d_out, M, width, ff, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ho8(size_t(M) * ff), ro8(size_t(M) * ff);
        CHECK_CUDA(cudaMemcpy(ho8.data(), d_out, ho8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < ff; ++r) {
                float g = qwen4::nvfp4::dot_nvfp4_f32_ref(sg.data(), ff, width, r, xf.data() + size_t(m) * width);
                float u = qwen4::nvfp4::dot_nvfp4_f32_ref(su.data(), ff, width, r, xf.data() + size_t(m) * width);
                ro8[size_t(m) * ff + r] = (g * host_sig(g)) * u;
            }
        }
        double e8 = rel_l2(ho8, ro8);
        std::printf("shexp_fused_gate_up_nvfp4_mma (M=8): rel_L2=%.4f\n", e8);
        if (e8 > 0.16) { std::fprintf(stderr, "FAIL shexp M=8\n"); std::exit(1); }

        // 4. Fused shexp_down_nvfp4_mma_small (M=8, 2048x512, SMEM activation quant!)
        {
            std::vector<float> wd(size_t(width) * ff), gx(size_t(M) * ff);
            for (size_t i = 0; i < wd.size(); ++i) wd[i] = det_val(i + 901);
            for (size_t i = 0; i < gx.size(); ++i) gx[i] = det_val(i + 902);
            const size_t deb = qwen4::nvfp4::expert_bytes(width, ff);
            std::vector<uint8_t> sd(deb, 0);
            qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wd.data(), width, ff, sd.data());
            uint8_t* d_wd = nullptr; float *d_gx = nullptr, *d_dy = nullptr;
            CHECK_CUDA(cudaMalloc(&d_wd, deb));
            CHECK_CUDA(cudaMalloc(&d_gx, gx.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_dy, size_t(M) * width * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_wd, sd.data(), deb, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_gx, gx.data(), gx.size() * sizeof(float), cudaMemcpyHostToDevice));
            qwen4::nvfp4_dense::launch_shexp_down_nvfp4_mma_small(d_wd, d_gx, d_dy, M, width, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> hdy(size_t(M) * width), rdy(size_t(M) * width);
            CHECK_CUDA(cudaMemcpy(hdy.data(), d_dy, hdy.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < width; ++r) {
                    rdy[size_t(m) * width + r] = qwen4::nvfp4::dot_nvfp4_f32_ref(sd.data(), width, ff, r, gx.data() + size_t(m) * ff);
                }
            }
            double ed = rel_l2(hdy, rdy);
            std::printf("shexp_down_nvfp4_mma_small (M=8): rel_L2=%.4f\n", ed);
            if (ed > 0.14) { std::fprintf(stderr, "FAIL shexp_down M=8\n"); std::exit(1); }
            CHECK_CUDA(cudaFree(d_wd)); CHECK_CUDA(cudaFree(d_gx)); CHECK_CUDA(cudaFree(d_dy));
        }

        CHECK_CUDA(cudaFree(d_g)); CHECK_CUDA(cudaFree(d_u)); CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_xf)); CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_xo)); CHECK_CUDA(cudaFree(d_out));
    }

    // 5. Fused hc_rmsnorm_nvfp4 + hc_down_nvfp4_mma_quant + hc_up_reduce_nvfp4_mma_small_fp4 & prefill_h2
    {
        const int M = 8;
        std::vector<float> res(size_t(M) * streams * width), gam(size_t(streams) * width);
        std::vector<float> bo(size_t(M) * width), sc_in(size_t(M) * streams);
        for (size_t i = 0; i < res.size(); ++i) res[i] = det_val(i + 1001);
        for (size_t i = 0; i < gam.size(); ++i) gam[i] = 0.8f + 0.4f * det_val(i + 1002);
        for (size_t i = 0; i < bo.size(); ++i) bo[i] = det_val(i + 1003);
        for (size_t i = 0; i < sc_in.size(); ++i) sc_in[i] = 0.5f + 0.25f * det_val(i + 1004);

        float *d_res = nullptr, *d_gam = nullptr, *d_bo = nullptr, *d_sc_in = nullptr, *d_xo = nullptr;
        __half2* d_nh2 = nullptr;
        uint8_t *d_xf = nullptr, *d_xs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_res, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gam, gam.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bo, bo.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc_in, sc_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nh2, size_t(M) * streams * width * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_xf, size_t(M) * (K_down >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (K_down >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_res, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gam, gam.data(), gam.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sc_in, sc_in.data(), sc_in.size() * sizeof(float), cudaMemcpyHostToDevice));

        qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(
            d_res, d_gam, d_bo, d_sc_in, d_nh2, d_xf, d_xs, d_xo, M, 1e-6f, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__half> h_nh(size_t(M) * K_down);
        CHECK_CUDA(cudaMemcpy(h_nh.data(), d_nh2, h_nh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> ref_norm(size_t(M) * K_down), got_norm(size_t(M) * K_down);
        for (int m = 0; m < M; ++m) {
            for (int st = 0; st < streams; ++st) {
                double sq = 0.0;
                const size_t base = (size_t(m) * streams + st) * width;
                for (int i = 0; i < width; ++i) {
                    const float x = res[base + i] + sc_in[m * streams + st] * bo[size_t(m) * width + i];
                    ref_norm[base + i] = x;
                    sq += double(x) * double(x);
                }
                const float inv = 1.0f / std::sqrt(float(sq / width) + 1e-6f);
                for (int i = 0; i < width; ++i) {
                    ref_norm[base + i] = ref_norm[base + i] * inv * gam[size_t(st) * width + i];
                    got_norm[base + i] = __half2float(h_nh[base + i]);
                }
            }
        }
        const double enorm = rel_l2(got_norm, ref_norm);
        std::printf("hc_rmsnorm_nvfp4 (M=8): norm_h2 rel_L2=%.5f\n", enorm);
        if (enorm > 2e-3) { std::fprintf(stderr, "FAIL hc_rmsnorm_nvfp4\n"); std::exit(1); }

        // Chain hc_down_nvfp4_mma_quant -> hc_up_reduce_nvfp4_mma_small_fp4!
        // Use realistic ~1/sqrt(K) weight scale so sigmoid(g) isn't saturated at +/-30,
        // AND compare fused chain directly against unfused hc_down + hc_up_reduce (must match to <2e-3!).
        std::vector<float> wdn(size_t(down_rows) * K_down), wup(size_t(streams) * width * rank);
        for (size_t i = 0; i < wdn.size(); ++i) wdn[i] = det_val(i + 2001) * 0.1f;
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = det_val(i + 2002) * 0.25f;
        std::vector<uint8_t> sdn(qwen4::nvfp4::expert_bytes(down_rows, K_down), 0);
        std::vector<uint8_t> sup(qwen4::nvfp4::expert_bytes(streams * width, rank), 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wdn.data(), down_rows, K_down, sdn.data());
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wup.data(), streams * width, rank, sup.data());

        uint8_t *d_wdn = nullptr, *d_wup = nullptr, *d_lf = nullptr, *d_ls = nullptr;
        float *d_tmp = nullptr, *d_lo = nullptr, *d_sc_out = nullptr, *d_hid = nullptr;
        float *d_low_ref = nullptr, *d_norm_f32 = nullptr, *d_hid_ref = nullptr;
        CHECK_CUDA(cudaMalloc(&d_wdn, sdn.size())); CHECK_CUDA(cudaMalloc(&d_wup, sup.size()));
        CHECK_CUDA(cudaMalloc(&d_tmp, size_t(8) * size_t(M) * down_rows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_lf, size_t(M) * (rank >> 1)));
        CHECK_CUDA(cudaMalloc(&d_ls, size_t(M) * (rank >> 4)));
        CHECK_CUDA(cudaMalloc(&d_lo, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc_out, size_t(M) * streams * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_low_ref, size_t(M) * rank * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_norm_f32, ref_norm.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid_ref, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_wdn, sdn.data(), sdn.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wup, sup.data(), sup.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_norm_f32, ref_norm.data(), ref_norm.size() * sizeof(float), cudaMemcpyHostToDevice));

        qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(
            d_wdn, d_xf, d_xs, d_xo, d_tmp, d_lf, d_ls, d_lo, d_sc_out, M, K_down, rank, streams, down_rows, nullptr);
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(
            d_wup, d_lf, d_ls, d_lo, reinterpret_cast<const __half*>(d_nh2), d_hid, M, width, nullptr);
        qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma(
            d_wdn, d_xf, d_xs, d_xo, d_tmp, d_low_ref, d_sc_out, M, K_down, rank, streams, down_rows, nullptr);
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small(
            d_wup, d_low_ref, d_norm_f32, d_hid_ref, M, width, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_hid(size_t(M) * width), h_hid_ref(size_t(M) * width), r_hid(size_t(M) * width);
        CHECK_CUDA(cudaMemcpy(h_hid.data(), d_hid, h_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_hid_ref.data(), d_hid_ref, h_hid_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            std::vector<float> low_r(rank);
            for (int r = 0; r < rank; ++r) {
                float vm = qwen4::nvfp4::dot_nvfp4_f32_ref(sdn.data(), down_rows, K_down, r, ref_norm.data() + size_t(m) * K_down) * 0.25f;
                low_r[r] = vm * host_sig(vm);
            }
            for (int i = 0; i < width; ++i) {
                float acc = 0.0f;
                for (int st = 0; st < streams; ++st) {
                    float g = qwen4::nvfp4::dot_nvfp4_f32_ref(sup.data(), streams * width, rank, st * width + i, low_r.data());
                    acc += ref_norm[(size_t(m) * streams + st) * width + i] * host_sig(g);
                }
                r_hid[size_t(m) * width + i] = acc * 0.25f;
            }
        }
        const double efused_vs_unfused = rel_l2(h_hid, h_hid_ref);
        const double ehc = rel_l2(h_hid, r_hid);
        std::printf("fused HC full chain (M=8): vs_unfused=%.5f vs_f32=%.4f\n", efused_vs_unfused, ehc);
        if (efused_vs_unfused > 2e-3 || ehc > 0.06) { std::fprintf(stderr, "FAIL fused HC chain\n"); std::exit(1); }

        CHECK_CUDA(cudaFree(d_low_ref)); CHECK_CUDA(cudaFree(d_norm_f32)); CHECK_CUDA(cudaFree(d_hid_ref));

        CHECK_CUDA(cudaFree(d_res)); CHECK_CUDA(cudaFree(d_gam)); CHECK_CUDA(cudaFree(d_bo)); CHECK_CUDA(cudaFree(d_sc_in));
        CHECK_CUDA(cudaFree(d_nh2)); CHECK_CUDA(cudaFree(d_xf)); CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_xo));
        CHECK_CUDA(cudaFree(d_wdn)); CHECK_CUDA(cudaFree(d_wup)); CHECK_CUDA(cudaFree(d_tmp));
        CHECK_CUDA(cudaFree(d_lf)); CHECK_CUDA(cudaFree(d_ls)); CHECK_CUDA(cudaFree(d_lo));
        CHECK_CUDA(cudaFree(d_sc_out)); CHECK_CUDA(cudaFree(d_hid));
    }
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (!qwen4::nvfp4_k::sm120a_fp4_mma_compiled()) {
        std::printf("Skipping sm_120a NVFP4 dense test (not compiled for sm_120a)\n");
        return 77;
    }

    // Test BF16 Tensor Core small-M GEMM (m16n8k16) + fused 1-row aux (MoE router + shexp_gate, ssm_ba, ple_proj)
    auto test_bf16_case = [](int M, int N, int K, bool with_aux) {
        std::vector<float> wf(size_t(N) * K), xf(size_t(M) * K), waux_f(with_aux ? K : 0);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = det_val(i + 501) * 0.5f;
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = det_val(i + 502) * 1.5f;
        for (size_t i = 0; i < waux_f.size(); ++i) waux_f[i] = det_val(i + 503) * 0.5f;
        std::vector<uint16_t> w_bf16(wf.size()), waux_bf16(waux_f.size());
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = uint32_t(b) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        for (size_t i = 0; i < wf.size(); ++i) w_bf16[i] = f32_to_bf16(wf[i]);
        for (size_t i = 0; i < waux_f.size(); ++i) waux_bf16[i] = f32_to_bf16(waux_f[i]);

        std::vector<float> y_ref(size_t(M) * N, 0.0f), yaux_ref(with_aux ? M : 0, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(bf16_to_f32(w_bf16[size_t(n) * K + k])) * double(bf16_to_f32(f32_to_bf16(xf[size_t(m) * K + k])));
                }
                y_ref[size_t(m) * N + n] = static_cast<float>(acc);
            }
            if (with_aux) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(bf16_to_f32(waux_bf16[k])) * double(xf[size_t(m) * K + k]);
                }
                yaux_ref[m] = static_cast<float>(acc);
            }
        }

        uint8_t *d_w = nullptr, *d_waux = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_yaux = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, w_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_x, xf.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, y_ref.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_w, w_bf16.data(), w_bf16.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (with_aux) {
            CHECK_CUDA(cudaMalloc(&d_waux, waux_bf16.size() * 2));
            CHECK_CUDA(cudaMalloc(&d_yaux, size_t(M) * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_waux, waux_bf16.data(), waux_bf16.size() * 2, cudaMemcpyHostToDevice));
            qwen4::nvfp4_dense::launch_bf16_mma_small_aux(d_w, size_t(K) * 2, d_waux, d_x, d_y, d_yaux, M, K, N, nullptr);
        } else {
            qwen4::nvfp4_dense::launch_bf16_mma_small(d_w, size_t(K) * 2, d_x, d_y, M, K, N, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> y_gpu(y_ref.size()), yaux_gpu(yaux_ref.size());
        CHECK_CUDA(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const double err = rel_l2(y_gpu, y_ref);
        double err_aux = 0.0;
        if (with_aux) {
            CHECK_CUDA(cudaMemcpy(yaux_gpu.data(), d_yaux, yaux_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
            err_aux = rel_l2(yaux_gpu, yaux_ref);
        }
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
        constexpr int ITERS = 200;
        CHECK_CUDA(cudaEventRecord(e0));
        for (int it = 0; it < ITERS; ++it) {
            if (with_aux) qwen4::nvfp4_dense::launch_bf16_mma_small_aux(d_w, size_t(K) * 2, d_waux, d_x, d_y, d_yaux, M, K, N, nullptr);
            else qwen4::nvfp4_dense::launch_bf16_mma_small(d_w, size_t(K) * 2, d_x, d_y, M, K, N, nullptr);
        }
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        const float us = ms * 1000.0f / ITERS;
        std::printf("BF16 MMA small (%d x %d x %d%s): rel_l2=%.6f aux=%.6f  %.2f us\n",
                    M, N, K, with_aux ? "+aux1" : "", err, err_aux, us);
        if (err > 1e-4 || err_aux > 1e-4) { std::fprintf(stderr, "FAIL BF16 MMA small\n"); std::exit(1); }
        CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
        CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y));
        if (with_aux) { CHECK_CUDA(cudaFree(d_waux)); CHECK_CUDA(cudaFree(d_yaux)); }
    };
    test_bf16_case(8, 256, 2048, true);
    test_bf16_case(8, 64, 2048, false);
    test_bf16_case(8, 512, 2048, false);
    test_bf16_case(8, 2048, 2048, false);
    test_bf16_case(5, 256, 2048, true);

    // On-GPU Q8_0 -> NVFP4 converter accuracy test (used by DFlash2 NVFP4 layers & draft head).
    {
        constexpr int M = 7, N = 2048, K = 2048;
        const size_t q8_rb = size_t(K >> 5) * 34;
        std::vector<float> wf(size_t(N) * K), xf(size_t(M) * K);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = det_val(i + 701) * 0.5f;
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = det_val(i + 702) * 1.2f;
        std::vector<uint8_t> q8_host(size_t(N) * q8_rb, 0);
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < (K >> 5); ++b) {
                const float* src = wf.data() + size_t(n) * K + size_t(b) * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
                const float d = amax / 127.0f;
                const __half dh = __float2half_rn(d);
                uint16_t dbits = 0;
                std::memcpy(&dbits, &dh, 2);
                uint8_t* dst = q8_host.data() + size_t(n) * q8_rb + size_t(b) * 34;
                dst[0] = static_cast<uint8_t>(dbits & 0xFFu);
                dst[1] = static_cast<uint8_t>(dbits >> 8);
                const float inv = (d > 0.0f) ? (1.0f / __half2float(dh)) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lrintf(src[i] * inv));
                    q = std::max(-127, std::min(127, q));
                    dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
        uint8_t *d_q8 = nullptr, *d_slab = nullptr, *d_xf = nullptr, *d_xs = nullptr;
        float *d_x = nullptr, *d_xo = nullptr, *d_y = nullptr;
        const size_t sb = qwen4::nvfp4::expert_bytes(N, K);
        CHECK_CUDA(cudaMalloc(&d_q8, q8_host.size()));
        CHECK_CUDA(cudaMalloc(&d_slab, sb));
        CHECK_CUDA(cudaMalloc(&d_x, xf.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, size_t(M) * N * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_q8, q8_host.data(), q8_host.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        qwen4::nvfp4_dense::launch_quantize_q8_0_to_nvfp4(d_q8, q8_rb, d_slab, N, K, nullptr);
        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_x, d_xf, d_xs, d_xo, M, K, nullptr);
        qwen4::nvfp4_dense::launch_nvfp4_mma_small(d_slab, d_xf, d_xs, d_xo, d_y, M, K, N, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> y_gpu(size_t(M) * N), y_ref(size_t(M) * N);
        CHECK_CUDA(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(wf[size_t(n) * K + k]) * double(xf[size_t(m) * K + k]);
                y_ref[size_t(m) * N + n] = static_cast<float>(acc);
            }
        }
        const double eq = rel_l2(y_gpu, y_ref);
        std::printf("Q8_0->NVFP4 GPU quant + MMA small (%d x %d x %d): rel_L2=%.4f\n", M, N, K, eq);
        if (eq > 0.18) { std::fprintf(stderr, "FAIL Q8_0->NVFP4 GPU quant\n"); std::exit(1); }
        CHECK_CUDA(cudaFree(d_q8)); CHECK_CUDA(cudaFree(d_slab)); CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_xf)); CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_xo)); CHECK_CUDA(cudaFree(d_y));
    }

    test_dense_case(1, 12288, 2048, true);
    test_dense_case(1, 2048, 4096, true);
    test_dense_case(8, 6144, 2048, true);
    test_dense_case(8, 12288, 2048, true);
    test_dense_case(7, 32768, 2048, true);
    test_dense_case(8, 2048, 4096, true);
    test_dense_case(8, 2048, 512, true);
    test_dense_case(8, 260, 8192, true);
    test_dense_case(2048, 12288, 2048, true);
    test_dense_case(2048, 260, 8192, true);
    test_hc_and_shexp();

    // 6. Block 5: Single-launch fused hc_down_nvfp4_mma_split_act_quant vs 2-kernel (bit-exact + timing)
    {
        constexpr int K = 8192, rank = 256, streams = 4, down_rows = 260;
        std::vector<float> w_f(size_t(down_rows) * K);
        for (size_t i = 0; i < w_f.size(); ++i) w_f[i] = det_val(i + 901) * 0.25f;
        const size_t eb = qwen4::nvfp4::expert_bytes(down_rows, K);
        std::vector<uint8_t> w_slab(eb, 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(w_f.data(), down_rows, K, w_slab.data());
        uint8_t* d_w = nullptr;
        int* d_done = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, w_slab.size()));
        CHECK_CUDA(cudaMalloc(&d_done, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_w, w_slab.data(), w_slab.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_done, 0, sizeof(int)));

        for (int M : {2, 3, 5, 8}) {
            std::vector<float> x_f(size_t(M) * K);
            for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = det_val(i + 902 + M * 13) * 0.8f;
            float *d_x = nullptr, *d_xo = nullptr, *d_tmp = nullptr;
            float *d_lo_ref = nullptr, *d_lo_fus = nullptr, *d_sc_ref = nullptr, *d_sc_fus = nullptr;
            uint8_t *d_xf = nullptr, *d_xs = nullptr;
            uint8_t *d_lf_ref = nullptr, *d_ls_ref = nullptr, *d_lf_fus = nullptr, *d_ls_fus = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, x_f.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xf, size_t(M) * (K >> 1)));
            CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (K >> 4)));
            CHECK_CUDA(cudaMalloc(&d_xo, size_t(M) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_tmp, size_t(8) * M * down_rows * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_lf_ref, size_t(M) * (rank >> 1)));
            CHECK_CUDA(cudaMalloc(&d_ls_ref, size_t(M) * (rank >> 4)));
            CHECK_CUDA(cudaMalloc(&d_lo_ref, size_t(M) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_sc_ref, size_t(M) * streams * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_lf_fus, size_t(M) * (rank >> 1)));
            CHECK_CUDA(cudaMalloc(&d_ls_fus, size_t(M) * (rank >> 4)));
            CHECK_CUDA(cudaMalloc(&d_lo_fus, size_t(M) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_sc_fus, size_t(M) * streams * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_x, x_f.data(), x_f.size() * sizeof(float), cudaMemcpyHostToDevice));
            qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_x, d_xf, d_xs, d_xo, M, K, nullptr);

            qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(
                d_w, d_xf, d_xs, d_xo, d_tmp, d_lf_ref, d_ls_ref, d_lo_ref, d_sc_ref,
                M, K, rank, streams, down_rows, nullptr, nullptr);
            // Run fused 3 times back-to-back to verify done_cnt self-reset!
            for (int rep = 0; rep < 3; ++rep) {
                qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(
                    d_w, d_xf, d_xs, d_xo, d_tmp, d_lf_fus, d_ls_fus, d_lo_fus, d_sc_fus,
                    M, K, rank, streams, down_rows, nullptr, d_done);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<uint8_t> lf_ref(size_t(M) * (rank >> 1)), lf_fus(size_t(M) * (rank >> 1));
            std::vector<uint8_t> ls_ref(size_t(M) * (rank >> 4)), ls_fus(size_t(M) * (rank >> 4));
            std::vector<float> lo_ref(M), lo_fus(M), sc_ref(M * streams), sc_fus(M * streams);
            int done_after = -1;
            CHECK_CUDA(cudaMemcpy(lf_ref.data(), d_lf_ref, lf_ref.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(lf_fus.data(), d_lf_fus, lf_fus.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ls_ref.data(), d_ls_ref, ls_ref.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ls_fus.data(), d_ls_fus, ls_fus.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(lo_ref.data(), d_lo_ref, lo_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(lo_fus.data(), d_lo_fus, lo_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sc_ref.data(), d_sc_ref, sc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sc_fus.data(), d_sc_fus, sc_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&done_after, d_done, sizeof(int), cudaMemcpyDeviceToHost));
            if (done_after != 0 || lf_ref != lf_fus || ls_ref != ls_fus ||
                rel_l2(lo_fus, lo_ref) > 1e-6 || rel_l2(sc_fus, sc_ref) > 1e-6) {
                std::fprintf(stderr, "FAIL fused hc_down_nvfp4_mma_quant M=%d done=%d\n", M, done_after);
                std::exit(1);
            }
            if (M == 8) {
                cudaEvent_t e0, e1;
                CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                constexpr int IT = 300;
                CHECK_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < IT; ++it) {
                    qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(
                        d_w, d_xf, d_xs, d_xo, d_tmp, d_lf_ref, d_ls_ref, d_lo_ref, d_sc_ref,
                        M, K, rank, streams, down_rows, nullptr, nullptr);
                }
                CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
                float ms2 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms2, e0, e1));
                CHECK_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < IT; ++it) {
                    qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(
                        d_w, d_xf, d_xs, d_xo, d_tmp, d_lf_fus, d_ls_fus, d_lo_fus, d_sc_fus,
                        M, K, rank, streams, down_rows, nullptr, d_done);
                }
                CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
                float ms1 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms1, e0, e1));
                std::printf("hc_down_nvfp4_mma_quant M=8 bit-exact: 2-kern=%.2f us  fused-1-kern=%.2f us\n",
                            ms2 * 1000.0f / IT, ms1 * 1000.0f / IT);
                CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
            }
            CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_xf)); CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_xo));
            CHECK_CUDA(cudaFree(d_tmp)); CHECK_CUDA(cudaFree(d_lf_ref)); CHECK_CUDA(cudaFree(d_ls_ref));
            CHECK_CUDA(cudaFree(d_lo_ref)); CHECK_CUDA(cudaFree(d_sc_ref));
            CHECK_CUDA(cudaFree(d_lf_fus)); CHECK_CUDA(cudaFree(d_ls_fus));
            CHECK_CUDA(cudaFree(d_lo_fus)); CHECK_CUDA(cudaFree(d_sc_fus));
        }
        CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_done));
    }

    // 7. Block 5: Fast warp-bitonic select_top20 vs cub::BlockRadixSort on full 248,320 vocab
    {
        constexpr int V = 248320;
        for (int M : {1, 3, 4, 7, 8}) {
            std::vector<float> logits(size_t(M) * V);
            for (size_t i = 0; i < logits.size(); ++i) logits[i] = det_val(i + 1101 + M * 17) * 15.0f;
            float* d_logits = nullptr;
            uint64_t *d_k0 = nullptr, *d_k1 = nullptr;
            qwen4::RankedLogit *d_out_cub = nullptr, *d_out_wave = nullptr;
            const size_t kb = qwen4::top20_scratch_bytes(M, V);
            CHECK_CUDA(cudaMalloc(&d_logits, logits.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_k0, kb));
            CHECK_CUDA(cudaMalloc(&d_k1, kb));
            CHECK_CUDA(cudaMalloc(&d_out_cub, size_t(M) * qwen4::shortlist * sizeof(qwen4::RankedLogit)));
            CHECK_CUDA(cudaMalloc(&d_out_wave, size_t(M) * qwen4::shortlist * sizeof(qwen4::RankedLogit)));
            CHECK_CUDA(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));

            qwen4::select_top20(d_logits, M, V, d_k0, d_k1, d_out_cub, nullptr, false);
            qwen4::select_top20(d_logits, M, V, d_k0, d_k1, d_out_wave, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<qwen4::RankedLogit> h_cub(M * qwen4::shortlist), h_wave(M * qwen4::shortlist);
            CHECK_CUDA(cudaMemcpy(h_cub.data(), d_out_cub, h_cub.size() * sizeof(qwen4::RankedLogit), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_wave.data(), d_out_wave, h_wave.size() * sizeof(qwen4::RankedLogit), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_cub.size(); ++i) {
                if (h_cub[i].id != h_wave[i].id || h_cub[i].score != h_wave[i].score) {
                    std::fprintf(stderr, "FAIL select_top20 wave32 M=%d idx=%zu cub=(%d,%.6f) wave=(%d,%.6f)\n",
                                 M, i, h_cub[i].id, h_cub[i].score, h_wave[i].id, h_wave[i].score);
                    std::exit(1);
                }
            }
            if (M == 4 || M == 7) {
                cudaEvent_t e0, e1;
                CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                constexpr int IT = 100;
                CHECK_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < IT; ++it) qwen4::select_top20(d_logits, M, V, d_k0, d_k1, d_out_cub, nullptr, false);
                CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
                float ms_c = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_c, e0, e1));
                CHECK_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < IT; ++it) qwen4::select_top20(d_logits, M, V, d_k0, d_k1, d_out_wave, nullptr, true);
                CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
                float ms_w = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_w, e0, e1));
                std::printf("select_top20 (M=%d, V=%d) bit-exact: cub=%.2f us  wave32=%.2f us\n",
                            M, V, ms_c * 1000.0f / IT, ms_w * 1000.0f / IT);
                CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
            }
            CHECK_CUDA(cudaFree(d_logits)); CHECK_CUDA(cudaFree(d_k0)); CHECK_CUDA(cudaFree(d_k1));
            CHECK_CUDA(cudaFree(d_out_cub)); CHECK_CUDA(cudaFree(d_out_wave));
        }
    }

    // 8. Block 5: Template-specialized 2-bit HeadProxy batched shortlist (B=3, 7) on 248,320 x 2048
    {
        constexpr int V = 248320, K = 2048, k_cand = 256;
        std::vector<float> slice_buf(size_t(4096) * K);
        for (size_t i = 0; i < slice_buf.size(); ++i) slice_buf[i] = det_val(i + 1301) * 0.25f;
        std::vector<float> hx(size_t(8) * K);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = det_val(i + 1309) * 1.0f;
        qwen4::HeadProxy proxy;
        proxy.init(2, K, V, k_cand, nullptr, [&](int row0, int rn, float* d_tmp, cudaStream_t s) {
            if (row0 == 0) {
                std::vector<float> first = slice_buf;
                // Plant strong matching row (10 + t) for each query t=0..7 to verify shortlist recall.
                for (int t = 0; t < 8; ++t) {
                    for (int k = 0; k < K; ++k) first[size_t(10 + t) * K + k] = hx[size_t(t) * K + k] * 2.0f;
                }
                CHECK_CUDA(cudaMemcpyAsync(d_tmp, first.data(), size_t(rn) * K * sizeof(float), cudaMemcpyHostToDevice, s));
            } else {
                CHECK_CUDA(cudaMemcpyAsync(d_tmp, slice_buf.data(), size_t(rn) * K * sizeof(float), cudaMemcpyHostToDevice, s));
            }
        });
        if (!proxy.ready()) { std::fprintf(stderr, "FAIL HeadProxy init\n"); std::exit(1); }
        float *d_x = nullptr, *d_scores = nullptr;
        uint32_t *d_aux = nullptr, *d_hist = nullptr;
        int* d_cids = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, size_t(8) * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scores, size_t(8) * V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_aux, size_t(8) * qwen4::head_proxy_detail::kAuxInts * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_hist, size_t(8) * qwen4::head_proxy_detail::kHistBins * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_cids, size_t(8) * k_cand * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int B : {3, 7}) {
            proxy.shortlist_batch_candidates(d_x, B, d_scores, d_aux, d_hist, d_cids, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<int> hcids(size_t(B) * k_cand);
            std::vector<uint32_t> haux(size_t(B) * qwen4::head_proxy_detail::kAuxInts);
            CHECK_CUDA(cudaMemcpy(hcids.data(), d_cids, hcids.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(haux.data(), d_aux, haux.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < B; ++t) {
                const int cnt = std::min<int>(haux[t * qwen4::head_proxy_detail::kAuxInts + qwen4::head_proxy_detail::kAuxOutCount], k_cand);
                bool found = false;
                for (int i = 0; i < cnt; ++i) if (hcids[size_t(t) * k_cand + i] == 10 + t) found = true;
                if (!found) {
                    std::fprintf(stderr, "FAIL HeadProxy batch shortlist recall B=%d t=%d cnt=%d\n", B, t, cnt);
                    std::exit(1);
                }
            }
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            constexpr int IT = 50;
            CHECK_CUDA(cudaEventRecord(e0));
            for (int it = 0; it < IT; ++it) {
                proxy.shortlist_batch_candidates(d_x, B, d_scores, d_aux, d_hist, d_cids, nullptr);
            }
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("HeadProxy 2-bit batch shortlist (B=%d, V=%d, K=%d, k=%d): %.2f us\n",
                        B, V, K, k_cand, ms * 1000.0f / IT);
            CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
        }
        CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_scores));
        CHECK_CUDA(cudaFree(d_aux)); CHECK_CUDA(cudaFree(d_hist)); CHECK_CUDA(cudaFree(d_cids));
    }

    // 9. Low-barrier hc_rmsnorm_nvfp4_fast_kernel vs baseline (bit-exact + timing)
    {
        constexpr int M = 8, streams = 4, width = 2048, K = streams * width;
        std::vector<float> res(size_t(M) * K), gam(K), bo(size_t(M) * width), sc(size_t(M) * streams);
        for (size_t i = 0; i < res.size(); ++i) res[i] = det_val(i + 1501);
        for (size_t i = 0; i < gam.size(); ++i) gam[i] = 0.8f + 0.4f * det_val(i + 1502);
        for (size_t i = 0; i < bo.size(); ++i) bo[i] = det_val(i + 1503);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = 0.5f + 0.25f * det_val(i + 1504);

        float *d_res0 = nullptr, *d_res1 = nullptr, *d_gam = nullptr, *d_bo = nullptr, *d_sc = nullptr;
        float *d_xo0 = nullptr, *d_xo1 = nullptr;
        __half2 *d_nh0 = nullptr, *d_nh1 = nullptr;
        uint8_t *d_xf0 = nullptr, *d_xs0 = nullptr, *d_xf1 = nullptr, *d_xs1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_res0, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_res1, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gam, gam.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bo, bo.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc, sc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nh0, size_t(M) * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_nh1, size_t(M) * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_xf0, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs0, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo0, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf1, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs1, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo1, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_res0, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res1, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gam, gam.data(), gam.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sc, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice));

        qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(d_res0, d_gam, d_bo, d_sc, d_nh0, d_xf0, d_xs0, d_xo0, M, 1e-6f, nullptr, false);
        qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(d_res1, d_gam, d_bo, d_sc, d_nh1, d_xf1, d_xs1, d_xo1, M, 1e-6f, nullptr, true);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> r0(res.size() * 4), r1(res.size() * 4);
        std::vector<uint8_t> nh0(size_t(M) * K * 2), nh1(size_t(M) * K * 2);
        std::vector<uint8_t> xf0(size_t(M) * (K >> 1)), xf1(size_t(M) * (K >> 1));
        std::vector<uint8_t> xs0(size_t(M) * (K >> 4)), xs1(size_t(M) * (K >> 4));
        std::vector<float> xo0(M), xo1(M);
        CHECK_CUDA(cudaMemcpy(r0.data(), d_res0, r0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(r1.data(), d_res1, r1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(nh0.data(), d_nh0, nh0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(nh1.data(), d_nh1, nh1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xf0.data(), d_xf0, xf0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xf1.data(), d_xf1, xf1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xs0.data(), d_xs0, xs0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xs1.data(), d_xs1, xs1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xo0.data(), d_xo0, xo0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xo1.data(), d_xo1, xo1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (r0 != r1 || nh0 != nh1 || xf0 != xf1 || xs0 != xs1 || xo0 != xo1) {
            std::fprintf(stderr, "FAIL hc_rmsnorm_nvfp4_fast bit-exact mismatch!\n");
            std::exit(1);
        }
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
        constexpr int IT = 500;
        CHECK_CUDA(cudaEventRecord(e0));
        for (int it = 0; it < IT; ++it)
            qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(d_res0, d_gam, d_bo, d_sc, d_nh0, d_xf0, d_xs0, d_xo0, M, 1e-6f, nullptr, false);
        CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
        float ms0 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms0, e0, e1));
        CHECK_CUDA(cudaEventRecord(e0));
        for (int it = 0; it < IT; ++it)
            qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(d_res1, d_gam, d_bo, d_sc, d_nh1, d_xf1, d_xs1, d_xo1, M, 1e-6f, nullptr, true);
        CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
        float ms1 = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms1, e0, e1));
        std::printf("hc_rmsnorm_nvfp4 (M=8) bit-exact: base=%.2f us  fast(2-sync)=%.2f us\n",
                    ms0 * 1000.0f / IT, ms1 * 1000.0f / IT);
        CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
        CHECK_CUDA(cudaFree(d_res0)); CHECK_CUDA(cudaFree(d_res1)); CHECK_CUDA(cudaFree(d_gam));
        CHECK_CUDA(cudaFree(d_bo)); CHECK_CUDA(cudaFree(d_sc));
        CHECK_CUDA(cudaFree(d_nh0)); CHECK_CUDA(cudaFree(d_nh1));
        CHECK_CUDA(cudaFree(d_xf0)); CHECK_CUDA(cudaFree(d_xs0)); CHECK_CUDA(cudaFree(d_xo0));
        CHECK_CUDA(cudaFree(d_xf1)); CHECK_CUDA(cudaFree(d_xs1)); CHECK_CUDA(cudaFree(d_xo1));
    }

    // 10. Phase A1: 1-bit HeadProxy INT8 Tensor Core MMA vs dp4a (B=3, 7 on 248,320 x 2048)
    {
        constexpr int V = 248320, K = 2048, k_cand = 256;
        std::vector<float> slice_buf(size_t(4096) * K);
        for (size_t i = 0; i < slice_buf.size(); ++i) slice_buf[i] = det_val(i + 2101) * 0.25f;
        std::vector<float> hx(size_t(8) * K);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = det_val(i + 2109) * 1.0f;
        qwen4::HeadProxy proxy;
        proxy.init(1, K, V, k_cand, nullptr, [&](int row0, int rn, float* d_tmp, cudaStream_t s) {
            if (row0 == 0) {
                std::vector<float> first = slice_buf;
                for (int t = 0; t < 8; ++t) {
                    for (int k = 0; k < K; ++k) first[size_t(10 + t) * K + k] = hx[size_t(t) * K + k] * 2.0f;
                }
                CHECK_CUDA(cudaMemcpyAsync(d_tmp, first.data(), size_t(rn) * K * sizeof(float), cudaMemcpyHostToDevice, s));
            } else {
                CHECK_CUDA(cudaMemcpyAsync(d_tmp, slice_buf.data(), size_t(rn) * K * sizeof(float), cudaMemcpyHostToDevice, s));
            }
        });
        if (!proxy.ready()) { std::fprintf(stderr, "FAIL 1-bit HeadProxy init\n"); std::exit(1); }
        float *d_x = nullptr, *d_scores0 = nullptr, *d_scores1 = nullptr;
        uint32_t *d_aux0 = nullptr, *d_aux1 = nullptr, *d_hist0 = nullptr, *d_hist1 = nullptr;
        int *d_cids0 = nullptr, *d_cids1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, size_t(8) * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scores0, size_t(8) * V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scores1, size_t(8) * V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_aux0, size_t(8) * qwen4::head_proxy_detail::kAuxInts * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_aux1, size_t(8) * qwen4::head_proxy_detail::kAuxInts * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_hist0, size_t(8) * qwen4::head_proxy_detail::kHistBins * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_hist1, size_t(8) * qwen4::head_proxy_detail::kHistBins * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_cids0, size_t(8) * k_cand * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_cids1, size_t(8) * k_cand * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int B : {3, 7}) {
            proxy.shortlist_batch_candidates(d_x, B, d_scores0, d_aux0, d_hist0, d_cids0, nullptr, 0);
            proxy.shortlist_batch_candidates(d_x, B, d_scores1, d_aux1, d_hist1, d_cids1, nullptr, 1);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> s0(size_t(B) * V), s1(size_t(B) * V);
            std::vector<int> c1(size_t(B) * k_cand);
            std::vector<uint32_t> a1(size_t(B) * qwen4::head_proxy_detail::kAuxInts);
            CHECK_CUDA(cudaMemcpy(s0.data(), d_scores0, s0.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s1.data(), d_scores1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(c1.data(), d_cids1, c1.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(a1.data(), d_aux1, a1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            float max_abs = 0.0f;
            for (size_t i = 0; i < s0.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(s0[i] - s1[i]));
            }
            if (!std::isfinite(max_abs) || max_abs > 1e-3f) {
                std::fprintf(stderr, "FAIL proxy_gemm_1bit_mma B=%d max_abs=%.6f > 1e-3\n", B, max_abs);
                std::exit(1);
            }
            for (int t = 0; t < B; ++t) {
                const int cnt = std::min<int>(a1[t * qwen4::head_proxy_detail::kAuxInts + qwen4::head_proxy_detail::kAuxOutCount], k_cand);
                bool found = false;
                for (int i = 0; i < cnt; ++i) if (c1[size_t(t) * k_cand + i] == 10 + t) found = true;
                if (!found) {
                    std::fprintf(stderr, "FAIL proxy_gemm_1bit_mma recall B=%d t=%d cnt=%d\n", B, t, cnt);
                    std::exit(1);
                }
            }
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            constexpr int IT = 60;
            CHECK_CUDA(cudaEventRecord(e0));
            for (int it = 0; it < IT; ++it)
                proxy.shortlist_batch_candidates(d_x, B, d_scores0, d_aux0, d_hist0, d_cids0, nullptr, 0);
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            float ms_dp = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_dp, e0, e1));
            CHECK_CUDA(cudaEventRecord(e0));
            for (int it = 0; it < IT; ++it)
                proxy.shortlist_batch_candidates(d_x, B, d_scores1, d_aux1, d_hist1, d_cids1, nullptr, 1);
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            float ms_mma = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_mma, e0, e1));
            std::printf("HeadProxy 1-bit (B=%d, V=%d, K=%d): max_abs=%.2e  dp4a=%.2f us  int8_mma=%.2f us\n",
                        B, V, K, max_abs, ms_dp * 1000.0f / IT, ms_mma * 1000.0f / IT);
            CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
        }
        CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_scores0)); CHECK_CUDA(cudaFree(d_scores1));
        CHECK_CUDA(cudaFree(d_aux0)); CHECK_CUDA(cudaFree(d_aux1)); CHECK_CUDA(cudaFree(d_hist0)); CHECK_CUDA(cudaFree(d_hist1));
        CHECK_CUDA(cudaFree(d_cids0)); CHECK_CUDA(cudaFree(d_cids1));
    }

    // 11. Phase A2: DFlash2 fused conv_add_rmsnorm & attn_gqa_reduce_nvfp4 parity
    {
        constexpr int B = 8, dim = 2048, K_conv = 4, G_conv = 64, n_groups = dim / G_conv;
        constexpr int heads = 16, n_splits = 8, q_dim = heads * 128;
        std::vector<float> hh(size_t(B) * dim), hdyn(size_t(B) * 2 * K_conv * n_groups);
        std::vector<float> hbase(size_t(2) * K_conv * dim), hx(size_t(B) * dim), hnw(dim);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = det_val(i + 2201);
        for (size_t i = 0; i < hdyn.size(); ++i) hdyn[i] = det_val(i + 2202) * 0.2f;
        for (size_t i = 0; i < hbase.size(); ++i) hbase[i] = det_val(i + 2203) * 0.5f;
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = det_val(i + 2204);
        for (size_t i = 0; i < hnw.size(); ++i) hnw[i] = 0.9f + 0.2f * det_val(i + 2205);

        float *d_h = nullptr, *d_dyn = nullptr, *d_base = nullptr, *d_x0 = nullptr, *d_x1 = nullptr;
        float *d_nw = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_h, hh.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dyn, hdyn.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_base, hbase.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_x0, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_x1, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nw, hnw.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out0, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out1, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dyn, hdyn.data(), hdyn.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_base, hbase.data(), hbase.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nw, hnw.data(), hnw.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (bool skip0 : {false, true}) {
            CHECK_CUDA(cudaMemcpy(d_x0, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x1, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
            qwen4::dflash2_k::dflash2_conv_add_kernel<<<dim3((dim + 255) / 256, B), 256>>>(
                d_h, d_dyn, d_base, d_x0, B, dim, K_conv, G_conv);
            if (skip0) {
                qwen4::dflash2_k::rmsnorm_rows_kernel<<<B - 1, 512>>>(d_x0 + dim, d_nw, d_out0, B - 1, dim, 1e-6f);
            } else {
                qwen4::dflash2_k::rmsnorm_rows_kernel<<<B, 512>>>(d_x0, d_nw, d_out0, B, dim, 1e-6f);
            }
            qwen4::dflash2_k::dflash2_conv_add_rmsnorm_kernel<<<B, 512>>>(
                d_h, d_dyn, d_base, d_x1, d_nw, d_out1, B, dim, K_conv, G_conv, 1e-6f, skip0);
            CHECK_CUDA(cudaDeviceSynchronize());
            const int rows = skip0 ? (B - 1) : B;
            std::vector<float> x0(hx.size()), x1(hx.size()), o0(size_t(rows) * dim), o1(size_t(rows) * dim);
            CHECK_CUDA(cudaMemcpy(x0.data(), d_x0, x0.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(x1.data(), d_x1, x1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o0.data(), d_out0, o0.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o1.data(), d_out1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (rel_l2(x1, x0) > 1e-6 || rel_l2(o1, o0) > 1e-5) {
                std::fprintf(stderr, "FAIL dflash2_conv_add_rmsnorm skip0=%d rx=%.2e ro=%.2e\n",
                             int(skip0), rel_l2(x1, x0), rel_l2(o1, o0));
                std::exit(1);
            }
        }
        std::printf("dflash2_conv_add_rmsnorm (B=%d, skip0=0/1): OK\n", B);
        CHECK_CUDA(cudaFree(d_h)); CHECK_CUDA(cudaFree(d_dyn)); CHECK_CUDA(cudaFree(d_base));
        CHECK_CUDA(cudaFree(d_x0)); CHECK_CUDA(cudaFree(d_x1)); CHECK_CUDA(cudaFree(d_nw));
        CHECK_CUDA(cudaFree(d_out0)); CHECK_CUDA(cudaFree(d_out1));

        // Test dflash2_attn_gqa_reduce_nvfp4_kernel vs 2-kernel path
        const size_t n_pm = size_t(B) * heads * n_splits;
        std::vector<float> pm(n_pm), pl(n_pm), po(n_pm * 128);
        for (size_t i = 0; i < n_pm; ++i) { pm[i] = det_val(i + 2301) * 4.0f; pl[i] = 0.5f + std::fabs(det_val(i + 2302)); }
        for (size_t i = 0; i < po.size(); ++i) po[i] = det_val(i + 2303);
        float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr, *d_ao = nullptr, *d_xo0 = nullptr, *d_xo1 = nullptr;
        uint8_t *d_xf0 = nullptr, *d_xs0 = nullptr, *d_xf1 = nullptr, *d_xs1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pm, pm.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pl, pl.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_po, po.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ao, size_t(B) * q_dim * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf0, size_t(B) * (q_dim >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs0, size_t(B) * (q_dim >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo0, size_t(B) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf1, size_t(B) * (q_dim >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs1, size_t(B) * (q_dim >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo1, size_t(B) * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_pm, pm.data(), pm.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pl, pl.data(), pl.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_po, po.data(), po.size() * sizeof(float), cudaMemcpyHostToDevice));
        qwen4::dflash2_k::dflash2_attn_gqa_reduce_kernel<<<dim3(heads, B), 128>>>(d_pm, d_pl, d_po, d_ao, B, heads, n_splits);
        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_ao, d_xf0, d_xs0, d_xo0, B, q_dim);
        qwen4::dflash2_k::dflash2_attn_gqa_reduce_nvfp4_kernel<<<B, 512>>>(d_pm, d_pl, d_po, d_xf1, d_xs1, d_xo1, B, heads, n_splits);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint8_t> xf0(size_t(B) * (q_dim >> 1)), xf1(size_t(B) * (q_dim >> 1));
        std::vector<uint8_t> xs0(size_t(B) * (q_dim >> 4)), xs1(size_t(B) * (q_dim >> 4));
        std::vector<float> xo0(B), xo1(B);
        CHECK_CUDA(cudaMemcpy(xf0.data(), d_xf0, xf0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xf1.data(), d_xf1, xf1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xs0.data(), d_xs0, xs0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xs1.data(), d_xs1, xs1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xo0.data(), d_xo0, xo0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xo1.data(), d_xo1, xo1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (rel_l2(xo1, xo0) > 1e-5 || xs0 != xs1 || xf0 != xf1) {
            std::fprintf(stderr, "FAIL dflash2_attn_gqa_reduce_nvfp4 mismatch (outer rel=%.2e)\n", rel_l2(xo1, xo0));
            std::exit(1);
        }
        std::printf("dflash2_attn_gqa_reduce_nvfp4 (B=%d, q_dim=%d): bit-exact OK\n", B, q_dim);
        CHECK_CUDA(cudaFree(d_pm)); CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_po)); CHECK_CUDA(cudaFree(d_ao));
        CHECK_CUDA(cudaFree(d_xf0)); CHECK_CUDA(cudaFree(d_xs0)); CHECK_CUDA(cudaFree(d_xo0));
        CHECK_CUDA(cudaFree(d_xf1)); CHECK_CUDA(cudaFree(d_xs1)); CHECK_CUDA(cudaFree(d_xo1));
    }

    // 12. Phase A3 + A4: Hardware Cluster DSMEM HC + PDL + CUDA Graph capture & replay
    {
        constexpr int M = 8, streams = 4, width = 2048, K = streams * width, rank = 256, down_rows = 260;
        std::vector<float> res(size_t(M) * K), gam(K), bo(size_t(M) * width), sc_in(size_t(M) * streams);
        std::vector<float> wd(size_t(down_rows) * K), wu(size_t(K) * rank);
        for (size_t i = 0; i < res.size(); ++i) res[i] = det_val(i + 2501);
        for (size_t i = 0; i < gam.size(); ++i) gam[i] = 0.8f + 0.4f * det_val(i + 2502);
        for (size_t i = 0; i < bo.size(); ++i) bo[i] = det_val(i + 2503);
        for (size_t i = 0; i < sc_in.size(); ++i) sc_in[i] = 0.5f + 0.25f * det_val(i + 2504);
        for (size_t i = 0; i < wd.size(); ++i) wd[i] = det_val(i + 2505) * 0.5f;
        for (size_t i = 0; i < wu.size(); ++i) wu[i] = det_val(i + 2506) * 0.5f;

        std::vector<uint8_t> sd(qwen4::nvfp4::expert_bytes(down_rows, K), 0);
        std::vector<uint8_t> su(qwen4::nvfp4::expert_bytes(K, rank), 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wd.data(), down_rows, K, sd.data());
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wu.data(), K, rank, su.data());

        float *d_res0 = nullptr, *d_res1 = nullptr, *d_gam = nullptr, *d_bo = nullptr, *d_sci = nullptr;
        float *d_xo0 = nullptr, *d_xo1 = nullptr, *d_tmp = nullptr, *d_low0 = nullptr, *d_low1 = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr, *d_lo0 = nullptr, *d_hid0 = nullptr, *d_hid1 = nullptr;
        __half2 *d_nh0 = nullptr, *d_nh1 = nullptr;
        uint8_t *d_wd = nullptr, *d_wu = nullptr, *d_xf0 = nullptr, *d_xs0 = nullptr, *d_xf1 = nullptr, *d_xs1 = nullptr;
        uint8_t *d_lf0 = nullptr, *d_ls0 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_res0, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_res1, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gam, gam.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bo, bo.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sci, sc_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nh0, size_t(M) * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_nh1, size_t(M) * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_xf0, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs0, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo0, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf1, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs1, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo1, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wd, sd.size()));
        CHECK_CUDA(cudaMalloc(&d_wu, su.size()));
        CHECK_CUDA(cudaMalloc(&d_tmp, size_t(8) * M * down_rows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_low0, size_t(M) * rank * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_low1, size_t(M) * rank * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc0, size_t(M) * streams * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc1, size_t(M) * streams * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_lf0, size_t(M) * (rank >> 1)));
        CHECK_CUDA(cudaMalloc(&d_ls0, size_t(M) * (rank >> 4)));
        CHECK_CUDA(cudaMalloc(&d_lo0, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid0, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid1, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_res0, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res1, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gam, gam.data(), gam.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sci, sc_in.data(), sc_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wd, sd.data(), sd.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wu, su.data(), su.size(), cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreate(&st));

        // Reference non-cluster 4-kernel chain
        qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(d_res0, d_gam, d_bo, d_sci, d_nh0, d_xf0, d_xs0, d_xo0, M, 1e-6f, st, true, false);
        qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma(d_wd, d_xf0, d_xs0, d_xo0, d_tmp, d_low0, d_sc0, M, K, rank, streams, down_rows, st, false);
        qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(d_wd, d_xf0, d_xs0, d_xo0, d_tmp, d_lf0, d_ls0, d_lo0, d_sc0, M, K, rank, streams, down_rows, st, nullptr, false);
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(d_wu, d_lf0, d_ls0, d_lo0, reinterpret_cast<const __half*>(d_nh0), d_hid0, M, width, st, false);

        // Cluster + PDL 3-kernel chain captured and replayed inside a CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4_cluster(d_res1, d_gam, d_bo, d_sci, d_nh1, d_xf1, d_xs1, d_xo1, M, 1e-6f, st, true));
        CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_down_nvfp4_cluster(d_wd, d_xf1, d_xs1, d_xo1, d_low1, d_sc1, M, K, rank, streams, down_rows, st, true));
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_h2(d_wu, d_low1, reinterpret_cast<const __half*>(d_nh1), d_hid1, M, width, st, true);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> nh0(size_t(M) * K * 2), nh1(size_t(M) * K * 2);
        std::vector<uint8_t> xf0(size_t(M) * (K >> 1)), xf1(size_t(M) * (K >> 1));
        std::vector<uint8_t> xs0(size_t(M) * (K >> 4)), xs1(size_t(M) * (K >> 4));
        std::vector<float> xo0(M), xo1(M), low0(size_t(M) * rank), low1(size_t(M) * rank);
        std::vector<float> sc0(size_t(M) * streams), sc1(size_t(M) * streams);
        std::vector<float> hid0(size_t(M) * width), hid1(size_t(M) * width);
        CHECK_CUDA(cudaMemcpy(nh0.data(), d_nh0, nh0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(nh1.data(), d_nh1, nh1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xf0.data(), d_xf0, xf0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xf1.data(), d_xf1, xf1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xs0.data(), d_xs0, xs0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xs1.data(), d_xs1, xs1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xo0.data(), d_xo0, xo0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(xo1.data(), d_xo1, xo1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(low0.data(), d_low0, low0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(low1.data(), d_low1, low1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hid0.data(), d_hid0, hid0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hid1.data(), d_hid1, hid1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> nh0_f(size_t(M) * K), nh1_f(size_t(M) * K);
        for (size_t i = 0; i < nh0_f.size(); ++i) {
            nh0_f[i] = __half2float(reinterpret_cast<const __half*>(nh0.data())[i]);
            nh1_f[i] = __half2float(reinterpret_cast<const __half*>(nh1.data())[i]);
        }
        const double e_nh = rel_l2(nh1_f, nh0_f);
        const double e_xo = rel_l2(xo1, xo0);
        const double e_low = rel_l2(low1, low0);
        const double e_sc = rel_l2(sc1, sc0);
        const double e_hid = rel_l2(hid1, hid0);
        if (e_nh > 1e-4 || xf0 != xf1 || xs0 != xs1 || e_xo > 1e-5 || e_low > 1e-5 || e_sc > 1e-5 || e_hid > 1e-4) {
            std::fprintf(stderr, "FAIL Cluster+PDL HC Graph: nh=%.2e xf=%d xs=%d xo=%.2e low=%.2e sc=%.2e hid=%.2e\n",
                         e_nh, int(xf0 == xf1), int(xs0 == xs1), e_xo, e_low, e_sc, e_hid);
            std::exit(1);
        }

        // Benchmark 81x HC subblocks in CUDA Graphs: old 4-kern (no PDL) vs old 4-kern (PDL) vs Cluster+PDL!
        auto bench_chain = [&](int mode) -> float {
            cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int rep = 0; rep < 81; ++rep) {
                if (mode == 0 || mode == 1) {
                    const bool pdl = (mode == 1);
                    qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4(d_res0, d_gam, nullptr, d_sci, d_nh0, d_xf0, d_xs0, d_xo0, M, 1e-6f, st, true, pdl);
                    qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(d_wd, d_xf0, d_xs0, d_xo0, d_tmp, d_lf0, d_ls0, d_lo0, d_sc0, M, K, rank, streams, down_rows, st, nullptr, pdl);
                    qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(d_wu, d_lf0, d_ls0, d_lo0, reinterpret_cast<const __half*>(d_nh0), d_hid0, M, width, st, pdl);
                } else {
                    const bool pdl = (mode == 3);
                    CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4_cluster(d_res1, d_gam, nullptr, d_sci, d_nh1, d_xf1, d_xs1, d_xo1, M, 1e-6f, st, pdl));
                    CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_down_nvfp4_cluster(d_wd, d_xf1, d_xs1, d_xo1, d_low1, d_sc1, M, K, rank, streams, down_rows, st, pdl));
                    qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_h2(d_wu, d_low1, reinterpret_cast<const __half*>(d_nh1), d_hid1, M, width, st, pdl);
                }
            }
            CHECK_CUDA(cudaStreamEndCapture(st, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(ex, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            cudaEvent_t t0, t1; CHECK_CUDA(cudaEventCreate(&t0)); CHECK_CUDA(cudaEventCreate(&t1));
            constexpr int IT = 30;
            CHECK_CUDA(cudaEventRecord(t0, st));
            for (int it = 0; it < IT; ++it) CHECK_CUDA(cudaGraphLaunch(ex, st));
            CHECK_CUDA(cudaEventRecord(t1, st));
            CHECK_CUDA(cudaEventSynchronize(t1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
            CHECK_CUDA(cudaEventDestroy(t0)); CHECK_CUDA(cudaEventDestroy(t1));
            CHECK_CUDA(cudaGraphExecDestroy(ex)); CHECK_CUDA(cudaGraphDestroy(g));
            return (ms * 1000.0f) / IT;
        };
        const float us_old = bench_chain(0);
        const float us_old_pdl = bench_chain(1);
        const float us_cl = bench_chain(2);
        const float us_cl_pdl = bench_chain(3);
        std::printf("81x HC Graph (M=8, L2-warm): old=%.1f us  old+PDL=%.1f us  cluster=%.1f us  cluster+PDL=%.1f us (hid_rel=%.2e)\n",
                    us_old, us_old_pdl, us_cl, us_cl_pdl, e_hid);

        CHECK_CUDA(cudaGraphExecDestroy(exec)); CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(st));
        CHECK_CUDA(cudaFree(d_res0)); CHECK_CUDA(cudaFree(d_res1)); CHECK_CUDA(cudaFree(d_gam));
        CHECK_CUDA(cudaFree(d_bo)); CHECK_CUDA(cudaFree(d_sci));
        CHECK_CUDA(cudaFree(d_nh0)); CHECK_CUDA(cudaFree(d_nh1));
        CHECK_CUDA(cudaFree(d_xf0)); CHECK_CUDA(cudaFree(d_xs0)); CHECK_CUDA(cudaFree(d_xo0));
        CHECK_CUDA(cudaFree(d_xf1)); CHECK_CUDA(cudaFree(d_xs1)); CHECK_CUDA(cudaFree(d_xo1));
        CHECK_CUDA(cudaFree(d_wd)); CHECK_CUDA(cudaFree(d_wu)); CHECK_CUDA(cudaFree(d_tmp));
        CHECK_CUDA(cudaFree(d_low0)); CHECK_CUDA(cudaFree(d_low1));
        CHECK_CUDA(cudaFree(d_sc0)); CHECK_CUDA(cudaFree(d_sc1));
        CHECK_CUDA(cudaFree(d_lf0)); CHECK_CUDA(cudaFree(d_ls0)); CHECK_CUDA(cudaFree(d_lo0));
        CHECK_CUDA(cudaFree(d_hid0)); CHECK_CUDA(cudaFree(d_hid1));
    }

    // 13. Phase B2: Zero-Quant HC Chain (Cluster4 hc_down_fp4 + hc_up_fp4 inline hid_fp4) in CUDA Graph!
    {
        constexpr int M = 8, streams = 4, width = 2048, K = streams * width, rank = 256, down_rows = 260;
        std::vector<float> res(size_t(M) * K), gam(K), bo(size_t(M) * width), sc_in(size_t(M) * streams);
        std::vector<float> wd(size_t(down_rows) * K), wu(size_t(K) * rank);
        for (size_t i = 0; i < res.size(); ++i) res[i] = det_val(i + 3501);
        for (size_t i = 0; i < gam.size(); ++i) gam[i] = 0.8f + 0.4f * det_val(i + 3502);
        for (size_t i = 0; i < bo.size(); ++i) bo[i] = det_val(i + 3503);
        for (size_t i = 0; i < sc_in.size(); ++i) sc_in[i] = 0.5f + 0.25f * det_val(i + 3504);
        for (size_t i = 0; i < wd.size(); ++i) wd[i] = det_val(i + 3505) * 0.5f;
        for (size_t i = 0; i < wu.size(); ++i) wu[i] = det_val(i + 3506) * 0.5f;

        std::vector<uint8_t> sd(qwen4::nvfp4::expert_bytes(down_rows, K), 0);
        std::vector<uint8_t> su(qwen4::nvfp4::expert_bytes(K, rank), 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wd.data(), down_rows, K, sd.data());
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(wu.data(), K, rank, su.data());

        float *d_res0 = nullptr, *d_res1 = nullptr, *d_gam = nullptr, *d_bo = nullptr, *d_sci = nullptr;
        float *d_xo0 = nullptr, *d_xo1 = nullptr, *d_tmp = nullptr, *d_sc0 = nullptr, *d_sc1 = nullptr;
        float *d_lo0 = nullptr, *d_lo1 = nullptr, *d_hid0 = nullptr, *d_hid1 = nullptr;
        float *d_ho0 = nullptr, *d_ho1 = nullptr;
        __half2 *d_nh0 = nullptr, *d_nh1 = nullptr;
        uint8_t *d_wd = nullptr, *d_wu = nullptr, *d_xf0 = nullptr, *d_xs0 = nullptr, *d_xf1 = nullptr, *d_xs1 = nullptr;
        uint8_t *d_lf0 = nullptr, *d_ls0 = nullptr, *d_lf1 = nullptr, *d_ls1 = nullptr;
        uint8_t *d_hf0 = nullptr, *d_hs0 = nullptr, *d_hf1 = nullptr, *d_hs1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_res0, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_res1, res.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gam, gam.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bo, bo.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sci, sc_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nh0, size_t(M) * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_nh1, size_t(M) * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_xf0, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs0, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo0, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf1, size_t(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs1, size_t(M) * (K >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo1, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wd, sd.size()));
        CHECK_CUDA(cudaMalloc(&d_wu, su.size()));
        CHECK_CUDA(cudaMalloc(&d_tmp, size_t(8) * M * down_rows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc0, size_t(M) * streams * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sc1, size_t(M) * streams * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_lf0, size_t(M) * (rank >> 1)));
        CHECK_CUDA(cudaMalloc(&d_ls0, size_t(M) * (rank >> 4)));
        CHECK_CUDA(cudaMalloc(&d_lo0, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_lf1, size_t(M) * (rank >> 1)));
        CHECK_CUDA(cudaMalloc(&d_ls1, size_t(M) * (rank >> 4)));
        CHECK_CUDA(cudaMalloc(&d_lo1, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid0, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hid1, size_t(M) * width * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hf0, size_t(M) * (width >> 1)));
        CHECK_CUDA(cudaMalloc(&d_hs0, size_t(M) * (width >> 4)));
        CHECK_CUDA(cudaMalloc(&d_ho0, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hf1, size_t(M) * (width >> 1)));
        CHECK_CUDA(cudaMalloc(&d_hs1, size_t(M) * (width >> 4)));
        CHECK_CUDA(cudaMalloc(&d_ho1, size_t(M) * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_res0, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res1, res.data(), res.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gam, gam.data(), gam.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sci, sc_in.data(), sc_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wd, sd.data(), sd.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wu, su.data(), su.size(), cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreate(&st));

        // Reference 5-kernel chain (including quantize_rows_nvfp4 on hidden)
        CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4_cluster(d_res0, d_gam, d_bo, d_sci, d_nh0, d_xf0, d_xs0, d_xo0, M, 1e-6f, st, true));
        qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(d_wd, d_xf0, d_xs0, d_xo0, d_tmp, d_lf0, d_ls0, d_lo0, d_sc0, M, K, rank, streams, down_rows, st, nullptr, true);
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(d_wu, d_lf0, d_ls0, d_lo0, reinterpret_cast<const __half*>(d_nh0), d_hid0, M, width, st, true);
        qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_hid0, d_hf0, d_hs0, d_ho0, M, width, st, true);

        // Phase B2 3-kernel zero-quant chain in CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4_cluster(d_res1, d_gam, d_bo, d_sci, d_nh1, d_xf1, d_xs1, d_xo1, M, 1e-6f, st, true));
        CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_down_nvfp4_cluster4_fp4(d_wd, d_xf1, d_xs1, d_xo1, d_lf1, d_ls1, d_lo1, d_sc1, M, K, rank, streams, down_rows, st, true));
        qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(d_wu, d_lf1, d_ls1, d_lo1, reinterpret_cast<const __half*>(d_nh1), d_hid1, M, width, st, true, d_hf1, d_hs1, d_ho1);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> sc0(size_t(M) * streams), sc1(size_t(M) * streams);
        std::vector<float> hid0(size_t(M) * width), hid1(size_t(M) * width);
        std::vector<uint8_t> hf1(size_t(M) * (width >> 1)), hs1(size_t(M) * (width >> 4));
        std::vector<float> ho1(M);
        CHECK_CUDA(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hid0.data(), d_hid0, hid0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hid1.data(), d_hid1, hid1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), d_hf1, hf1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), d_hs1, hs1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ho1.data(), d_ho1, ho1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<uint8_t> lf0(size_t(M) * (rank >> 1)), ls0(size_t(M) * (rank >> 4));
        std::vector<uint8_t> lf1(size_t(M) * (rank >> 1)), ls1(size_t(M) * (rank >> 4));
        std::vector<float> lo0(M), lo1(M);
        CHECK_CUDA(cudaMemcpy(lf0.data(), d_lf0, lf0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ls0.data(), d_ls0, ls0.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(lo0.data(), d_lo0, lo0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(lf1.data(), d_lf1, lf1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ls1.data(), d_ls1, ls1.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(lo1.data(), d_lo1, lo1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto deq_mat = [](const std::vector<uint8_t>& fp4, const std::vector<uint8_t>& sf,
                          const std::vector<float>& outer, int rows, int cols) {
            std::vector<float> out(size_t(rows) * cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < (cols >> 4); ++b) {
                    const uint8_t sfb = sf[size_t(r) * (cols >> 4) + b];
                    const float sc = (((sfb & 0x7Fu) == 0x7Fu) ? 0.0f : qwen4::nvfp4::f8_e4m3_to_f32(sfb & 0x7Fu)) * outer[r];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t byte = fp4[size_t(r) * (cols >> 1) + b * 8 + j];
                        out[size_t(r) * cols + b * 16 + 2 * j + 0] = qwen4::nvfp4::e2m1_to_f32(byte & 0xFu) * sc;
                        out[size_t(r) * cols + b * 16 + 2 * j + 1] = qwen4::nvfp4::e2m1_to_f32(byte >> 4) * sc;
                    }
                }
            }
            return out;
        };
        const auto low0_deq = deq_mat(lf0, ls0, lo0, M, rank);
        const auto low1_deq = deq_mat(lf1, ls1, lo1, M, rank);
        const auto hid1_deq = deq_mat(hf1, hs1, ho1, M, width);
        const double e_low = rel_l2(low1_deq, low0_deq);
        const double e_sc = rel_l2(sc1, sc0);
        const double e_hid = rel_l2(hid1, hid0);
        const double e_deq = rel_l2(hid1_deq, hid1);
        if (e_sc > 1e-4 || e_low > 0.12 || e_hid > 0.08 || e_deq > 0.14) {
            std::fprintf(stderr, "FAIL Phase B2 HC Cluster4+ZeroQuant: sc=%.2e low=%.4f hid=%.4f deq=%.4f\n",
                         e_sc, e_low, e_hid, e_deq);
            std::exit(1);
        }

        auto bench_b2 = [&](bool use_b2) -> float {
            cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int rep = 0; rep < 81; ++rep) {
                if (!use_b2) {
                    CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4_cluster(d_res0, d_gam, nullptr, d_sci, d_nh0, d_xf0, d_xs0, d_xo0, M, 1e-6f, st, true));
                    qwen4::nvfp4_dense::launch_hc_down_nvfp4_mma_quant(d_wd, d_xf0, d_xs0, d_xo0, d_tmp, d_lf0, d_ls0, d_lo0, d_sc0, M, K, rank, streams, down_rows, st, nullptr, true);
                    qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(d_wu, d_lf0, d_ls0, d_lo0, reinterpret_cast<const __half*>(d_nh0), d_hid0, M, width, st, true);
                    qwen4::nvfp4_k::launch_quantize_rows_nvfp4(d_hid0, d_hf0, d_hs0, d_ho0, M, width, st, true);
                } else {
                    CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_rmsnorm_nvfp4_cluster(d_res1, d_gam, nullptr, d_sci, d_nh1, d_xf1, d_xs1, d_xo1, M, 1e-6f, st, true));
                    CHECK_CUDA(qwen4::nvfp4_dense::launch_hc_down_nvfp4_cluster4_fp4(d_wd, d_xf1, d_xs1, d_xo1, d_lf1, d_ls1, d_lo1, d_sc1, M, K, rank, streams, down_rows, st, true));
                    qwen4::nvfp4_dense::launch_hc_up_reduce_nvfp4_mma_small_fp4(d_wu, d_lf1, d_ls1, d_lo1, reinterpret_cast<const __half*>(d_nh1), d_hid1, M, width, st, true, d_hf1, d_hs1, d_ho1);
                }
            }
            CHECK_CUDA(cudaStreamEndCapture(st, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(ex, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            cudaEvent_t t0, t1; CHECK_CUDA(cudaEventCreate(&t0)); CHECK_CUDA(cudaEventCreate(&t1));
            constexpr int IT = 30;
            CHECK_CUDA(cudaEventRecord(t0, st));
            for (int it = 0; it < IT; ++it) CHECK_CUDA(cudaGraphLaunch(ex, st));
            CHECK_CUDA(cudaEventRecord(t1, st));
            CHECK_CUDA(cudaEventSynchronize(t1));
            float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
            CHECK_CUDA(cudaEventDestroy(t0)); CHECK_CUDA(cudaEventDestroy(t1));
            CHECK_CUDA(cudaGraphExecDestroy(ex)); CHECK_CUDA(cudaGraphDestroy(g));
            return (ms * 1000.0f) / IT;
        };
        const float us_5k = bench_b2(false);
        const float us_b2 = bench_b2(true);
        std::printf("Phase B2 81x HC+Quant Graph (M=8): 5-kern+PDL=%.1f us vs B2_Cluster4_ZeroQuant=%.1f us (sc=%.2e hid=%.4f deq=%.4f)\n",
                    us_5k, us_b2, e_sc, e_hid, e_deq);

        CHECK_CUDA(cudaGraphExecDestroy(exec)); CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(st));
        CHECK_CUDA(cudaFree(d_res0)); CHECK_CUDA(cudaFree(d_res1)); CHECK_CUDA(cudaFree(d_gam));
        CHECK_CUDA(cudaFree(d_bo)); CHECK_CUDA(cudaFree(d_sci));
        CHECK_CUDA(cudaFree(d_nh0)); CHECK_CUDA(cudaFree(d_nh1));
        CHECK_CUDA(cudaFree(d_xf0)); CHECK_CUDA(cudaFree(d_xs0)); CHECK_CUDA(cudaFree(d_xo0));
        CHECK_CUDA(cudaFree(d_xf1)); CHECK_CUDA(cudaFree(d_xs1)); CHECK_CUDA(cudaFree(d_xo1));
        CHECK_CUDA(cudaFree(d_wd)); CHECK_CUDA(cudaFree(d_wu)); CHECK_CUDA(cudaFree(d_tmp));
        CHECK_CUDA(cudaFree(d_sc0)); CHECK_CUDA(cudaFree(d_sc1));
        CHECK_CUDA(cudaFree(d_lf0)); CHECK_CUDA(cudaFree(d_ls0)); CHECK_CUDA(cudaFree(d_lo0));
        CHECK_CUDA(cudaFree(d_lf1)); CHECK_CUDA(cudaFree(d_ls1)); CHECK_CUDA(cudaFree(d_lo1));
        CHECK_CUDA(cudaFree(d_hid0)); CHECK_CUDA(cudaFree(d_hid1));
        CHECK_CUDA(cudaFree(d_hf0)); CHECK_CUDA(cudaFree(d_hs0)); CHECK_CUDA(cudaFree(d_ho0));
        CHECK_CUDA(cudaFree(d_hf1)); CHECK_CUDA(cudaFree(d_hs1)); CHECK_CUDA(cudaFree(d_ho1));
    }

    // 14. Phase B1: Mega-Fused Cluster 1x4x1 GDN Verify + Per-Head Scaled ssm_out (in CUDA Graph!)
    {
        constexpr int M = 8, key_heads = 16, val_heads = 32, dim = 128;
        constexpr int key_w = key_heads * dim, val_w = val_heads * dim, ch = 2 * key_w + val_w;
        constexpr int qkv_stride = ch + val_w, z_stride = qkv_stride, ba_stride = 2 * val_heads, N_out = 2048;
        const float eps = 1e-6f;
        const int pos0 = 5;

        std::vector<float> qkv_gate(size_t(M) * qkv_stride), ba(size_t(M) * ba_stride);
        std::vector<float> conv_in(4 * size_t(ch)), conv_w(4 * size_t(ch));
        std::vector<float> dt(val_heads), ssm_a(val_heads), ssm_norm(dim);
        std::vector<float> state_in(size_t(val_heads) * dim * dim);
        std::vector<float> w_ssm_out(size_t(N_out) * val_w);

        for (size_t i = 0; i < qkv_gate.size(); ++i) qkv_gate[i] = det_val(i + 4101);
        for (size_t i = 0; i < ba.size(); ++i) ba[i] = det_val(i + 4102);
        for (size_t i = 0; i < conv_in.size(); ++i) conv_in[i] = det_val(i + 4103);
        for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = det_val(i + 4104);
        for (int h = 0; h < val_heads; ++h) {
            dt[h] = det_val(h + 4105);
            ssm_a[h] = -std::fabs(det_val(h + 4106)) - 0.1f;
        }
        for (int j = 0; j < dim; ++j) ssm_norm[j] = 0.8f + 0.3f * det_val(j + 4107);
        for (size_t i = 0; i < state_in.size(); ++i) state_in[i] = det_val(i + 4108) * 0.25f;
        for (size_t i = 0; i < w_ssm_out.size(); ++i) w_ssm_out[i] = det_val(i + 4109) * 0.5f;

        std::vector<uint8_t> s_out_slab(qwen4::nvfp4::expert_bytes(N_out, val_w), 0);
        qwen4::nvfp4::quantize_f32_to_nvfp4_expert(w_ssm_out.data(), N_out, val_w, s_out_slab.data());

        // Exact CPU reference
        std::vector<float> ref_conv = conv_in;
        std::vector<float> ref_snaps(size_t(M - 1) * 4 * ch, 0.0f);
        std::vector<float> ref_dst_qkv(size_t(M - 1) * ch, 0.0f);
        std::vector<float> ref_dst_ba(size_t(M - 1) * 2 * val_heads, 0.0f);
        std::vector<float> post_qkv(size_t(M) * ch, 0.0f);
        int cur = pos0 & 3;
        for (int m = 0; m < M; ++m) {
            const int next = (cur + 1) & 3;
            for (int c = 0; c < ch; ++c) {
                ref_conv[size_t(cur) * ch + c] = qkv_gate[size_t(m) * qkv_stride + c];
                float s = 0.0f;
                int sl = next;
                for (int t = 0; t < 4; ++t) {
                    s += ref_conv[size_t(sl) * ch + c] * conv_w[size_t(c) * 4 + t];
                    sl = (sl + 1) & 3;
                }
                post_qkv[size_t(m) * ch + c] = s * host_sig(s);
                if (m + 1 < M) {
                    for (int t = 0; t < 4; ++t) ref_snaps[(size_t(m) * 4 + t) * ch + c] = ref_conv[size_t(t) * ch + c];
                }
            }
            for (int h = 0; h < 2 * key_heads; ++h) {
                double sq = 0.0;
                for (int d = 0; d < dim; ++d) {
                    double v = post_qkv[size_t(m) * ch + h * dim + d];
                    sq += v * v;
                }
                const float sc = 1.0f / std::sqrt(float(sq) + eps);
                for (int d = 0; d < dim; ++d) post_qkv[size_t(m) * ch + h * dim + d] *= sc;
            }
            if (m + 1 < M) {
                std::memcpy(ref_dst_qkv.data() + size_t(m) * ch, post_qkv.data() + size_t(m) * ch, size_t(ch) * sizeof(float));
                for (int h = 0; h < val_heads; ++h) {
                    ref_dst_ba[size_t(m) * 2 * val_heads + h] = ba[size_t(m) * ba_stride + h];
                    ref_dst_ba[size_t(m) * 2 * val_heads + val_heads + h] = ba[size_t(m) * ba_stride + val_heads + h];
                }
            }
            cur = next;
        }
        std::vector<float> ref_state = state_in;
        std::vector<float> ref_gated(size_t(M) * val_w, 0.0f);
        const float q_scale = 1.0f / std::sqrt(float(dim));
        for (int h = 0; h < val_heads; ++h) {
            const int kh = h % key_heads;
            for (int m = 0; m < M; ++m) {
                const float bt = ba[size_t(m) * ba_stride + h];
                const float al = ba[size_t(m) * ba_stride + val_heads + h];
                const float sp = std::max(al + dt[h], 0.0f) + std::log1p(std::exp(-std::fabs(al + dt[h])));
                const float decay = std::exp(ssm_a[h] * sp);
                const float upd = host_sig(bt);
                const float* q = post_qkv.data() + size_t(m) * ch + kh * dim;
                const float* k = post_qkv.data() + size_t(m) * ch + key_w + kh * dim;
                const float* v = post_qkv.data() + size_t(m) * ch + 2 * key_w + h * dim;
                float out_h[dim];
                double sq = 0.0;
                for (int j = 0; j < dim; ++j) {
                    float* row = ref_state.data() + (size_t(h) * dim + j) * dim;
                    double pred = 0.0;
                    for (int i = 0; i < dim; ++i) { row[i] *= decay; pred += double(row[i]) * double(k[i]); }
                    const float delta = (v[j] - float(pred)) * upd;
                    double val = 0.0;
                    for (int i = 0; i < dim; ++i) { row[i] += delta * k[i]; val += double(row[i]) * double(q[i]); }
                    out_h[j] = float(val) * q_scale;
                    sq += double(out_h[j]) * double(out_h[j]);
                }
                const float inv_rms = 1.0f / std::sqrt(float(sq) / float(dim) + eps);
                const float* zm = qkv_gate.data() + size_t(m) * z_stride + ch + h * dim;
                for (int j = 0; j < dim; ++j) {
                    const float gate = zm[j] * host_sig(zm[j]);
                    ref_gated[size_t(m) * val_w + h * dim + j] = out_h[j] * inv_rms * ssm_norm[j] * gate;
                }
            }
        }

        float *d_qg = nullptr, *d_ba = nullptr, *d_cin = nullptr, *d_cout = nullptr, *d_cw = nullptr;
        float *d_dt = nullptr, *d_sa = nullptr, *d_sn = nullptr, *d_sin = nullptr, *d_sout = nullptr;
        float *d_snaps = nullptr, *d_dqkv = nullptr, *d_dba = nullptr, *d_xo_h = nullptr, *d_y = nullptr;
        uint8_t *d_xf = nullptr, *d_xs = nullptr, *d_wout = nullptr;
        int* d_pos_g = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qg, qkv_gate.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ba, ba.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cin, conv_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cout, conv_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cw, conv_w.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dt, dt.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sa, ssm_a.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sn, ssm_norm.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sin, state_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sout, state_in.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_snaps, ref_snaps.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dqkv, ref_dst_qkv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dba, ref_dst_ba.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xf, size_t(M) * (val_w >> 1)));
        CHECK_CUDA(cudaMalloc(&d_xs, size_t(M) * (val_w >> 4)));
        CHECK_CUDA(cudaMalloc(&d_xo_h, size_t(M) * val_heads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wout, s_out_slab.size()));
        CHECK_CUDA(cudaMalloc(&d_y, size_t(M) * N_out * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pos_g, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_qg, qkv_gate.data(), qkv_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ba, ba.data(), ba.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cin, conv_in.data(), conv_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cw, conv_w.data(), conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dt, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sa, ssm_a.data(), ssm_a.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sn, ssm_norm.data(), ssm_norm.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sin, state_in.data(), state_in.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wout, s_out_slab.data(), s_out_slab.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos_g, &pos0, sizeof(int), cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        CHECK_CUDA(cudaStreamCreate(&st));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        CHECK_CUDA(qwen4::nvfp4_dense::launch_recurrent_verify_gdn_mega_nvfp4(
            d_qg, qkv_stride, d_ba, ba_stride, d_ba + val_heads, ba_stride, d_qg + ch, z_stride,
            d_cin, d_cout, d_cw, d_pos_g, d_dt, d_sa, d_sn, d_sin, d_sout,
            d_snaps, d_dqkv, d_dba, d_xf, d_xs, d_xo_h,
            ch, key_heads, val_heads, M, eps, true, st, true));
        qwen4::nvfp4_dense::launch_nvfp4_mma_small_k128scale(
            d_wout, d_xf, d_xs, d_xo_h, d_y, M, val_w, N_out, st, true);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> got_conv(conv_in.size()), got_snaps(ref_snaps.size());
        std::vector<float> got_dqkv(ref_dst_qkv.size()), got_dba(ref_dst_ba.size()), got_state(state_in.size());
        std::vector<uint8_t> got_xf(size_t(M) * (val_w >> 1)), got_xs(size_t(M) * (val_w >> 4));
        std::vector<float> got_xo_h(size_t(M) * val_heads), got_y(size_t(M) * N_out);
        CHECK_CUDA(cudaMemcpy(got_conv.data(), d_cout, got_conv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_snaps.data(), d_snaps, got_snaps.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_dqkv.data(), d_dqkv, got_dqkv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_dba.data(), d_dba, got_dba.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_state.data(), d_sout, got_state.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_xf.data(), d_xf, got_xf.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_xs.data(), d_xs, got_xs.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_xo_h.data(), d_xo_h, got_xo_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Dequantize per-head NVFP4 output & compute exact W4A4 CPU ref for ssm_out_k128scale!
        std::vector<float> deq_gated(size_t(M) * val_w, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < val_heads; ++h) {
                const float outer = got_xo_h[size_t(m) * val_heads + h];
                for (int b = 0; b < 8; ++b) {
                    const int gb = h * 8 + b;
                    const uint8_t sfb = got_xs[size_t(m) * (val_w >> 4) + gb];
                    const float sc = (((sfb & 0x7Fu) == 0x7Fu) ? 0.0f : qwen4::nvfp4::f8_e4m3_to_f32(sfb & 0x7Fu)) * outer;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t byte = got_xf[size_t(m) * (val_w >> 1) + gb * 8 + j];
                        deq_gated[size_t(m) * val_w + gb * 16 + 2 * j + 0] = qwen4::nvfp4::e2m1_to_f32(byte & 0xFu) * sc;
                        deq_gated[size_t(m) * val_w + gb * 16 + 2 * j + 1] = qwen4::nvfp4::e2m1_to_f32(byte >> 4) * sc;
                    }
                }
            }
        }
        std::vector<float> ref_y(size_t(M) * N_out, 0.0f);
        const float w_s2_out = *reinterpret_cast<const float*>(s_out_slab.data() + qwen4::nvfp4::meta_offset(N_out, val_w));
        const size_t out_fp4_rb = qwen4::nvfp4::fp4_row_bytes(val_w);
        const size_t out_sf_off = qwen4::nvfp4::sf_offset(N_out, val_w);
        const size_t out_sf_rb  = qwen4::nvfp4::sf_row_bytes(val_w);
        for (int row = 0; row < N_out; ++row) {
            const uint8_t* wfp4 = s_out_slab.data() + size_t(row) * out_fp4_rb;
            const uint8_t* wsf  = s_out_slab.data() + out_sf_off + size_t(row) * out_sf_rb;
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int b = 0; b < (val_w >> 4); ++b) {
                    const uint8_t wsb = wsf[b];
                    const float ws = ((wsb & 0x7Fu) == 0x7Fu) ? 0.0f : qwen4::nvfp4::f8_e4m3_to_f32(wsb & 0x7Fu);
                    const uint8_t xsb = got_xs[size_t(m) * (val_w >> 4) + b];
                    const float xs = ((xsb & 0x7Fu) == 0x7Fu) ? 0.0f : qwen4::nvfp4::f8_e4m3_to_f32(xsb & 0x7Fu);
                    const float ho = got_xo_h[size_t(m) * val_heads + (b >> 3)];
                    double bd = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t wb = wfp4[b * 8 + j];
                        const uint8_t xb = got_xf[size_t(m) * (val_w >> 1) + b * 8 + j];
                        bd += double(qwen4::nvfp4::e2m1_to_f32(wb & 0xFu)) * double(qwen4::nvfp4::e2m1_to_f32(xb & 0xFu));
                        bd += double(qwen4::nvfp4::e2m1_to_f32(wb >> 4)) * double(qwen4::nvfp4::e2m1_to_f32(xb >> 4));
                    }
                    acc += bd * double(ws) * double(xs) * double(ho);
                }
                ref_y[size_t(m) * N_out + row] = static_cast<float>(acc * double(w_s2_out));
            }
        }

        const double e_conv  = rel_l2(got_conv, ref_conv);
        const double e_snaps = rel_l2(got_snaps, ref_snaps);
        const double e_dqkv  = rel_l2(got_dqkv, ref_dst_qkv);
        const double e_dba   = rel_l2(got_dba, ref_dst_ba);
        const double e_state = rel_l2(got_state, ref_state);
        const double e_deq   = rel_l2(deq_gated, ref_gated);
        const double e_y     = rel_l2(got_y, ref_y);
        if (e_conv > 1e-5 || e_snaps > 1e-5 || e_dqkv > 1e-5 || e_dba > 1e-6 || e_state > 1e-4 || e_deq > 0.14 || e_y > 1e-3) {
            std::fprintf(stderr, "FAIL Phase B1 Mega-GDN: conv=%.2e snaps=%.2e qkv=%.2e ba=%.2e state=%.2e deq=%.4f y=%.2e\n",
                         e_conv, e_snaps, e_dqkv, e_dba, e_state, e_deq, e_y);
            std::exit(1);
        }

        // Benchmark single Mega-GDN + ssm_out_k128scale graph
        for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        cudaEvent_t t0, t1; CHECK_CUDA(cudaEventCreate(&t0)); CHECK_CUDA(cudaEventCreate(&t1));
        constexpr int IT = 100;
        CHECK_CUDA(cudaEventRecord(t0, st));
        for (int it = 0; it < IT; ++it) CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaEventRecord(t1, st));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        std::printf("Phase B1 Mega-GDN+ssm_out_k128scale Graph (M=8): %.2f us/layer (state=%.2e y=%.2e deq=%.4f)\n",
                    (ms * 1000.0f) / IT, e_state, e_y, e_deq);
        CHECK_CUDA(cudaEventDestroy(t0)); CHECK_CUDA(cudaEventDestroy(t1));
        CHECK_CUDA(cudaGraphExecDestroy(exec)); CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(st));
        CHECK_CUDA(cudaFree(d_qg)); CHECK_CUDA(cudaFree(d_ba)); CHECK_CUDA(cudaFree(d_cin)); CHECK_CUDA(cudaFree(d_cout));
        CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_sa)); CHECK_CUDA(cudaFree(d_sn));
        CHECK_CUDA(cudaFree(d_sin)); CHECK_CUDA(cudaFree(d_sout)); CHECK_CUDA(cudaFree(d_snaps));
        CHECK_CUDA(cudaFree(d_dqkv)); CHECK_CUDA(cudaFree(d_dba)); CHECK_CUDA(cudaFree(d_xf)); CHECK_CUDA(cudaFree(d_xs));
        CHECK_CUDA(cudaFree(d_xo_h)); CHECK_CUDA(cudaFree(d_wout)); CHECK_CUDA(cudaFree(d_y)); CHECK_CUDA(cudaFree(d_pos_g));
    }

    // 15. Phase C3: Vectorized uint4 BF16 GEMV + aux with PDL vs FP32 reference
    {
        constexpr int K = 2048, N = 256;
        std::vector<uint16_t> w_bf16(size_t(N) * K), w_aux_bf16(K);
        std::vector<float> w_f(size_t(N) * K), w_aux_f(K);
        for (size_t i = 0; i < w_f.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16(det_val(i + 3101));
            std::memcpy(&w_bf16[i], &b, 2);
            w_f[i] = __bfloat162float(b);
        }
        for (int i = 0; i < K; ++i) {
            const __nv_bfloat16 b = __float2bfloat16(det_val(i + 3201));
            std::memcpy(&w_aux_bf16[i], &b, 2);
            w_aux_f[i] = __bfloat162float(b);
        }
        uint8_t *d_w = nullptr, *d_wa = nullptr;
        CHECK_CUDA(cudaMalloc(&d_w, w_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_wa, w_aux_bf16.size() * 2));
        CHECK_CUDA(cudaMemcpy(d_w, w_bf16.data(), w_bf16.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wa, w_aux_bf16.data(), w_aux_bf16.size() * 2, cudaMemcpyHostToDevice));

        for (int M : {1, 2, 5, 8}) {
            std::vector<float> x_f(size_t(M) * K);
            for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = det_val(i + 3301 + M * 7);
            std::vector<float> ref_y(size_t(M) * N, 0.0f), ref_ya(M, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += double(w_f[size_t(r) * K + k]) * double(x_f[size_t(m) * K + k]);
                    ref_y[size_t(m) * N + r] = static_cast<float>(acc);
                }
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(w_aux_f[k]) * double(x_f[size_t(m) * K + k]);
                ref_ya[m] = static_cast<float>(acc);
            }
            float *d_x = nullptr, *d_y = nullptr, *d_ya = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, x_f.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_y, ref_y.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ya, ref_ya.size() * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_x, x_f.data(), x_f.size() * sizeof(float), cudaMemcpyHostToDevice));

            qwen4::nvfp4_dense::launch_bf16_gemv_u4_pdl(
                d_w, size_t(K) * 2, d_wa, d_x, d_y, d_ya, M, K, N, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> got_y(ref_y.size()), got_ya(M);
            CHECK_CUDA(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_ya.data(), d_ya, got_ya.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const double ey = rel_l2(got_y, ref_y), ea = rel_l2(got_ya, ref_ya);
            if (ey > 1e-5 || ea > 1e-5) {
                std::fprintf(stderr, "FAIL Phase C3 BF16 u4+PDL M=%d ey=%.2e ea=%.2e\n", M, ey, ea);
                std::exit(1);
            }
            if (M == 8) {
                cudaEvent_t e0, e1; CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                constexpr int IT = 400;
                CHECK_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < IT; ++it) {
                    qwen4::nvfp4_dense::launch_bf16_gemv_u4_pdl(
                        d_w, size_t(K) * 2, d_wa, d_x, d_y, d_ya, M, K, N, nullptr, true);
                }
                CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                std::printf("Phase C3 BF16 u4+PDL router+aux (M=8, N=256+1, K=2048): %.2f us (ey=%.2e ea=%.2e)\n",
                            (ms * 1000.0f) / IT, ey, ea);
                CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
            }
            CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_y)); CHECK_CUDA(cudaFree(d_ya));
        }
        CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_wa));
    }

    // 16. Phase C2 + C4a: q8_mma dual KV + fused greedy head + fused top-20 head (CUDA Graph multi-replay!)
    {
        constexpr int K = 2048, Nb = K >> 5;
        const size_t rb = size_t(Nb) * 34;
        auto make_q8_matrix = [&](int rows, size_t seed) {
            std::vector<uint8_t> buf(size_t(rows) * rb, 0);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < Nb; ++b) {
                    uint8_t* blk = buf.data() + size_t(r) * rb + size_t(b) * 34;
                    const __half d = __float2half(0.02f + 0.01f * std::fabs(det_val(seed + size_t(r) * Nb + b)));
                    std::memcpy(blk, &d, 2);
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::max(-127, std::min(127, int(std::lrintf(det_val(seed + size_t(r) * K + b * 32 + j) * 200.0f))));
                        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    }
                }
            }
            return buf;
        };
        auto make_q8_act = [&](int M, size_t seed, std::vector<int8_t>& xq, std::vector<__half2>& xds) {
            xq.resize(size_t(M) * K);
            xds.resize(size_t(M) * Nb);
            for (int m = 0; m < M; ++m) {
                for (int b = 0; b < Nb; ++b) {
                    const float d = 0.03f + 0.01f * std::fabs(det_val(seed + size_t(m) * Nb + b));
                    int qsum = 0;
                    for (int j = 0; j < 32; ++j) {
                        const int q = std::max(-127, std::min(127, int(std::lrintf(det_val(seed + 999 + size_t(m) * K + b * 32 + j) * 180.0f))));
                        xq[size_t(m) * K + b * 32 + j] = static_cast<int8_t>(q);
                        qsum += q;
                    }
                    xds[size_t(m) * Nb + b] = __floats2half2_rn(d, d * float(qsum));
                }
            }
        };

        // C4a: Dual KV (Na=512, Nb=512, M=8) vs two launch_small calls
        {
            constexpr int Nkv = 512, M = 8;
            auto wk = make_q8_matrix(Nkv, 4101), wv = make_q8_matrix(Nkv, 4201);
            std::vector<int8_t> hxq; std::vector<__half2> hxds;
            make_q8_act(M, 4301, hxq, hxds);
            uint8_t *d_wk = nullptr, *d_wv = nullptr;
            int8_t* d_xq = nullptr; __half2* d_xds = nullptr;
            float *d_yk_ref = nullptr, *d_yv_ref = nullptr, *d_yk = nullptr, *d_yv = nullptr;
            CHECK_CUDA(cudaMalloc(&d_wk, wk.size())); CHECK_CUDA(cudaMalloc(&d_wv, wv.size()));
            CHECK_CUDA(cudaMalloc(&d_xq, hxq.size())); CHECK_CUDA(cudaMalloc(&d_xds, hxds.size() * sizeof(__half2)));
            CHECK_CUDA(cudaMalloc(&d_yk_ref, size_t(M) * Nkv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_yv_ref, size_t(M) * Nkv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_yk, size_t(M) * Nkv * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_yv, size_t(M) * Nkv * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_wk, wk.data(), wk.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_wv, wv.data(), wv.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xq, hxq.data(), hxq.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xds, hxds.data(), hxds.size() * sizeof(__half2), cudaMemcpyHostToDevice));

            qwen4::q8_mma::launch_small(d_wk, rb, d_xq, d_xds, d_yk_ref, M, K, Nkv, nullptr);
            qwen4::q8_mma::launch_small(d_wv, rb, d_xq, d_xds, d_yv_ref, M, K, Nkv, nullptr);
            qwen4::q8_mma::launch_small_dual(d_wk, rb, Nkv, d_wv, rb, Nkv, d_xq, d_xds, d_yk, d_yv, M, K, nullptr, true);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> yk_r(M * Nkv), yv_r(M * Nkv), yk_g(M * Nkv), yv_g(M * Nkv);
            CHECK_CUDA(cudaMemcpy(yk_r.data(), d_yk_ref, yk_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(yv_r.data(), d_yv_ref, yv_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(yk_g.data(), d_yk, yk_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(yv_g.data(), d_yv, yv_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const double ek = rel_l2(yk_g, yk_r), ev = rel_l2(yv_g, yv_r);
            if (ek > 1e-5 || ev > 1e-5) {
                std::fprintf(stderr, "FAIL Phase C4a q8_mma dual KV ek=%.2e ev=%.2e\n", ek, ev);
                std::exit(1);
            }
            cudaEvent_t e0, e1; CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            constexpr int IT = 300;
            CHECK_CUDA(cudaEventRecord(e0));
            for (int it = 0; it < IT; ++it) {
                qwen4::q8_mma::launch_small(d_wk, rb, d_xq, d_xds, d_yk_ref, M, K, Nkv, nullptr);
                qwen4::q8_mma::launch_small(d_wv, rb, d_xq, d_xds, d_yv_ref, M, K, Nkv, nullptr);
            }
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            float ms_old = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_old, e0, e1));
            CHECK_CUDA(cudaEventRecord(e0));
            for (int it = 0; it < IT; ++it) {
                qwen4::q8_mma::launch_small_dual(d_wk, rb, Nkv, d_wv, rb, Nkv, d_xq, d_xds, d_yk, d_yv, M, K, nullptr, true);
            }
            CHECK_CUDA(cudaEventRecord(e1)); CHECK_CUDA(cudaEventSynchronize(e1));
            float ms_new = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_new, e0, e1));
            std::printf("Phase C4a q8_mma dual KV (M=8, N=512+512): old=%.2f us  dual=%.2f us (ek=%.2e ev=%.2e)\n",
                        (ms_old * 1000.0f) / IT, (ms_new * 1000.0f) / IT, ek, ev);
            CHECK_CUDA(cudaEventDestroy(e0)); CHECK_CUDA(cudaEventDestroy(e1));
            CHECK_CUDA(cudaFree(d_wk)); CHECK_CUDA(cudaFree(d_wv)); CHECK_CUDA(cudaFree(d_xq)); CHECK_CUDA(cudaFree(d_xds));
            CHECK_CUDA(cudaFree(d_yk_ref)); CHECK_CUDA(cudaFree(d_yv_ref)); CHECK_CUDA(cudaFree(d_yk)); CHECK_CUDA(cudaFree(d_yv));
        }

        // C2: Fused q8_mma greedy + top-20 LM head (N=8192, K=2048) with 3x CUDA Graph replay!
        {
            constexpr int V = 8192;
            auto wh = make_q8_matrix(V, 4401);
            uint8_t* d_wh = nullptr;
            unsigned long long *d_best = nullptr, *d_parts = nullptr;
            int *d_ctr = nullptr, *d_tok = nullptr;
            float* d_sc = nullptr;
            CHECK_CUDA(cudaMalloc(&d_wh, wh.size()));
            CHECK_CUDA(cudaMalloc(&d_best, 8 * sizeof(unsigned long long)));
            CHECK_CUDA(cudaMalloc(&d_ctr, sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_parts, size_t(8) * qwen4::q8_mma::kHeadTopKBlocks * qwen4::q8_mma::kHeadMaxTopK * sizeof(unsigned long long)));
            CHECK_CUDA(cudaMalloc(&d_tok, 8 * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_sc, 8 * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_wh, wh.data(), wh.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemset(d_best, 0, 8 * sizeof(unsigned long long)));
            CHECK_CUDA(cudaMemset(d_ctr, 0, sizeof(int)));

            cudaStream_t st = nullptr;
            CHECK_CUDA(cudaStreamCreate(&st));
            for (int M : {5, 8}) {
                std::vector<int8_t> hxq; std::vector<__half2> hxds;
                make_q8_act(M, 4501 + M * 19, hxq, hxds);
                int8_t* d_xq = nullptr; __half2* d_xds = nullptr;
                float* d_logits = nullptr;
                uint64_t *d_k0 = nullptr, *d_k1 = nullptr;
                qwen4::RankedLogit *d_ref_top = nullptr, *d_got_top = nullptr;
                const size_t kb = qwen4::top20_scratch_bytes(M, V);
                CHECK_CUDA(cudaMalloc(&d_xq, hxq.size()));
                CHECK_CUDA(cudaMalloc(&d_xds, hxds.size() * sizeof(__half2)));
                CHECK_CUDA(cudaMalloc(&d_logits, size_t(M) * V * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_k0, kb)); CHECK_CUDA(cudaMalloc(&d_k1, kb));
                CHECK_CUDA(cudaMalloc(&d_ref_top, size_t(M) * qwen4::shortlist * sizeof(qwen4::RankedLogit)));
                CHECK_CUDA(cudaMalloc(&d_got_top, size_t(M) * qwen4::shortlist * sizeof(qwen4::RankedLogit)));
                CHECK_CUDA(cudaMemcpy(d_xq, hxq.data(), hxq.size(), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_xds, hxds.data(), hxds.size() * sizeof(__half2), cudaMemcpyHostToDevice));

                // Reference: launch_small -> select_top20
                qwen4::q8_mma::launch_small(d_wh, rb, d_xq, d_xds, d_logits, M, K, V, st);
                qwen4::select_top20(d_logits, M, V, d_k0, d_k1, d_ref_top, st, true);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<qwen4::RankedLogit> ref_top(size_t(M) * qwen4::shortlist);
                CHECK_CUDA(cudaMemcpy(ref_top.data(), d_ref_top, ref_top.size() * sizeof(qwen4::RankedLogit), cudaMemcpyDeviceToHost));

                // Capture BOTH greedy & top-20 into CUDA Graphs and replay 3 times!
                cudaGraph_t g_gr = nullptr, g_tk = nullptr;
                cudaGraphExec_t e_gr = nullptr, e_tk = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                qwen4::q8_mma::launch_small_head_greedy(d_wh, rb, d_xq, d_xds, d_best, d_tok, d_sc, M, K, V, st, true);
                CHECK_CUDA(cudaStreamEndCapture(st, &g_gr));
                CHECK_CUDA(cudaGraphInstantiate(&e_gr, g_gr, nullptr, nullptr, 0));

                CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                qwen4::q8_mma::launch_small_head_topk(d_wh, rb, d_xq, d_xds, d_ctr, d_parts, M, K, V, qwen4::shortlist, qwen4::shortlist, d_got_top, st, true);
                CHECK_CUDA(cudaStreamEndCapture(st, &g_tk));
                CHECK_CUDA(cudaGraphInstantiate(&e_tk, g_tk, nullptr, nullptr, 0));

                for (int rep = 0; rep < 3; ++rep) {
                    CHECK_CUDA(cudaGraphLaunch(e_gr, st));
                    CHECK_CUDA(cudaGraphLaunch(e_tk, st));
                    CHECK_CUDA(cudaStreamSynchronize(st));
                    std::vector<int> got_tok(M); std::vector<float> got_sc(M);
                    std::vector<qwen4::RankedLogit> got_top(size_t(M) * qwen4::shortlist);
                    CHECK_CUDA(cudaMemcpy(got_tok.data(), d_tok, M * sizeof(int), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_sc.data(), d_sc, M * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_top.data(), d_got_top, got_top.size() * sizeof(qwen4::RankedLogit), cudaMemcpyDeviceToHost));
                    for (int m = 0; m < M; ++m) {
                        const auto& r0 = ref_top[size_t(m) * qwen4::shortlist];
                        if (got_tok[m] != r0.id || std::fabs(got_sc[m] - r0.score) > 1e-4f) {
                            std::fprintf(stderr, "FAIL Phase C2 q8_head_greedy M=%d rep=%d m=%d got=(%d,%.5f) ref=(%d,%.5f)\n",
                                         M, rep, m, got_tok[m], got_sc[m], r0.id, r0.score);
                            std::exit(1);
                        }
                        for (int j = 0; j < qwen4::shortlist; ++j) {
                            const auto& rt = ref_top[size_t(m) * qwen4::shortlist + j];
                            const auto& gt = got_top[size_t(m) * qwen4::shortlist + j];
                            if (gt.id != rt.id || std::fabs(gt.score - rt.score) > 1e-4f) {
                                std::fprintf(stderr, "FAIL Phase C2 q8_head_topk M=%d rep=%d m=%d j=%d got=(%d,%.5f) ref=(%d,%.5f)\n",
                                             M, rep, m, j, gt.id, gt.score, rt.id, rt.score);
                                std::exit(1);
                            }
                        }
                    }
                }
                std::printf("Phase C2 q8_head greedy + top20 (M=%d, V=%d, 3x CUDA Graph replay): EXACT OK\n", M, V);
                CHECK_CUDA(cudaGraphExecDestroy(e_gr)); CHECK_CUDA(cudaGraphDestroy(g_gr));
                CHECK_CUDA(cudaGraphExecDestroy(e_tk)); CHECK_CUDA(cudaGraphDestroy(g_tk));
                CHECK_CUDA(cudaFree(d_xq)); CHECK_CUDA(cudaFree(d_xds)); CHECK_CUDA(cudaFree(d_logits));
                CHECK_CUDA(cudaFree(d_k0)); CHECK_CUDA(cudaFree(d_k1)); CHECK_CUDA(cudaFree(d_ref_top)); CHECK_CUDA(cudaFree(d_got_top));
            }
            CHECK_CUDA(cudaStreamDestroy(st));
            CHECK_CUDA(cudaFree(d_wh)); CHECK_CUDA(cudaFree(d_best)); CHECK_CUDA(cudaFree(d_ctr));
            CHECK_CUDA(cudaFree(d_parts)); CHECK_CUDA(cudaFree(d_tok)); CHECK_CUDA(cudaFree(d_sc));
        }
    }

    std::printf("qwen4_nvfp4_dense_gpu_test: OK\n");
    return 0;
}
