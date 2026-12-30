#include "qwen4/nvfp4_moe_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

static float silu_h(float x) {
    return x / (1.0f + std::exp(-x));
}

int main() {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    constexpr int K = 2048;
    constexpr int FF = 512;
    constexpr int E = 16;
    constexpr int K_USED = 8;
    const size_t g_eb = nvfp4::expert_bytes(FF, K);
    const size_t d_eb = nvfp4::expert_bytes(K, FF);

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    std::vector<uint8_t> h_gate(size_t(E) * g_eb), h_up(size_t(E) * g_eb), h_down(size_t(E) * d_eb);
    {
        std::vector<float> tmp_g(size_t(FF) * K), tmp_u(size_t(FF) * K), tmp_d(size_t(K) * FF);
        for (int e = 0; e < E; ++e) {
            for (float& v : tmp_g) v = nd(rng);
            for (float& v : tmp_u) v = nd(rng);
            for (float& v : tmp_d) v = nd(rng);
            nvfp4::quantize_f32_to_nvfp4_expert(tmp_g.data(), FF, K, h_gate.data() + size_t(e) * g_eb);
            nvfp4::quantize_f32_to_nvfp4_expert(tmp_u.data(), FF, K, h_up.data() + size_t(e) * g_eb);
            nvfp4::quantize_f32_to_nvfp4_expert(tmp_d.data(), K, FF, h_down.data() + size_t(e) * d_eb);
        }
    }

    // 1. Test M=1 fused gate+up+SwiGLU + down_reduce against exact CPU nvfp4::dot_nvfp4_f32_ref.
    std::vector<float> h_hidden(K), h_shexp(K), h_exp_w(K_USED);
    for (float& v : h_hidden) v = nd(rng) * 3.0f;
    for (float& v : h_shexp) v = nd(rng);
    float h_logit = 0.35f;
    std::vector<int> h_exp_ids = {0, 3, 5, 7, 9, 11, 13, 15};
    for (int s = 0; s < K_USED; ++s) h_exp_w[s] = 0.05f + 0.02f * s;

    std::vector<float> ref_mid(size_t(K_USED) * FF), ref_out(K, 0.0f);
    for (int s = 0; s < K_USED; ++s) {
        const int e = h_exp_ids[s];
        const uint8_t* gs = h_gate.data() + size_t(e) * g_eb;
        const uint8_t* us = h_up.data() + size_t(e) * g_eb;
        for (int r = 0; r < FF; ++r) {
            const float gv = nvfp4::dot_nvfp4_f32_ref(gs, FF, K, r, h_hidden.data());
            const float uv = nvfp4::dot_nvfp4_f32_ref(us, FF, K, r, h_hidden.data());
            ref_mid[size_t(s) * FF + r] = silu_h(gv) * uv;
        }
    }
    const float sh_gate = 1.0f / (1.0f + std::exp(-h_logit));
    for (int r = 0; r < K; ++r) {
        float acc = 0.0f;
        for (int s = 0; s < K_USED; ++s) {
            const uint8_t* ds = h_down.data() + size_t(h_exp_ids[s]) * d_eb;
            acc += nvfp4::dot_nvfp4_f32_ref(ds, K, FF, r, ref_mid.data() + size_t(s) * FF) * h_exp_w[s];
        }
        ref_out[r] = acc + h_shexp[r] * sh_gate;
    }

    uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
    float *d_hidden = nullptr, *d_mid = nullptr, *d_out = nullptr, *d_shexp = nullptr, *d_logit = nullptr, *d_exp_w = nullptr;
    int *d_exp_ids = nullptr;
    ck(cudaMalloc(&d_gate, h_gate.size()), "malloc gate");
    ck(cudaMalloc(&d_up, h_up.size()), "malloc up");
    ck(cudaMalloc(&d_down, h_down.size()), "malloc down");
    ck(cudaMalloc(&d_hidden, K * sizeof(float)), "malloc hidden");
    ck(cudaMalloc(&d_mid, size_t(K_USED) * FF * sizeof(float)), "malloc mid");
    ck(cudaMalloc(&d_out, K * sizeof(float)), "malloc out");
    ck(cudaMalloc(&d_shexp, K * sizeof(float)), "malloc shexp");
    ck(cudaMalloc(&d_logit, sizeof(float)), "malloc logit");
    ck(cudaMalloc(&d_exp_w, K_USED * sizeof(float)), "malloc exp_w");
    ck(cudaMalloc(&d_exp_ids, K_USED * sizeof(int)), "malloc exp_ids");

    ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice), "cpy gate");
    ck(cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice), "cpy up");
    ck(cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice), "cpy down");
    ck(cudaMemcpy(d_hidden, h_hidden.data(), K * sizeof(float), cudaMemcpyHostToDevice), "cpy hidden");
    ck(cudaMemcpy(d_shexp, h_shexp.data(), K * sizeof(float), cudaMemcpyHostToDevice), "cpy shexp");
    ck(cudaMemcpy(d_logit, &h_logit, sizeof(float), cudaMemcpyHostToDevice), "cpy logit");
    ck(cudaMemcpy(d_exp_w, h_exp_w.data(), K_USED * sizeof(float), cudaMemcpyHostToDevice), "cpy exp_w");
    ck(cudaMemcpy(d_exp_ids, h_exp_ids.data(), K_USED * sizeof(int), cudaMemcpyHostToDevice), "cpy exp_ids");

    nvfp4_k::moe_nvfp4_m1_gate_up_kernel<<<dim3((FF + 3) / 4, K_USED), dim3(32, 4)>>>(
        d_gate, g_eb, d_up, g_eb, d_hidden, d_exp_ids, d_mid, K, FF, nullptr);
    nvfp4_k::moe_nvfp4_m1_down_reduce_kernel<<<dim3((K + 3) / 4, 1), dim3(32, 4)>>>(
        d_down, d_eb, d_mid, d_exp_ids, d_exp_w, d_shexp, d_logit, d_out, FF, K, K_USED, nullptr);
    ck(cudaDeviceSynchronize(), "sync m1");

    std::vector<float> gpu_mid(ref_mid.size()), gpu_out(K);
    ck(cudaMemcpy(gpu_mid.data(), d_mid, gpu_mid.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mid");
    ck(cudaMemcpy(gpu_out.data(), d_out, K * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");

    float max_mid_err = 0.0f, max_out_err = 0.0f;
    for (size_t i = 0; i < ref_mid.size(); ++i) max_mid_err = std::max(max_mid_err, std::fabs(gpu_mid[i] - ref_mid[i]));
    for (int i = 0; i < K; ++i) max_out_err = std::max(max_out_err, std::fabs(gpu_out[i] - ref_out[i]));
    std::printf("M=1 parity: max_mid_err=%.2e max_out_err=%.2e\n", max_mid_err, max_out_err);
    check(max_mid_err < 1e-4f, "M=1 gate+up+SwiGLU matches CPU ref");
    check(max_out_err < 1e-4f, "M=1 down+reduce matches CPU ref");

    // 2. Test grouped M=8 (DFlash2 verify) with uneven bucket sizes (1, 2, 3, 5 tokens/expert).
    constexpr int M = 8;
    std::vector<float> h_hid_m(size_t(M) * K);
    for (float& v : h_hid_m) v = nd(rng) * 3.0f;
    // Build synthetic bucketed routing: experts 0(1 tok), 1(2 tok), 2(3 tok), 3(5 tok), 4(4 tok)
    std::vector<int> h_offsets(E + 1, 0);
    std::vector<int> h_btok = {0,  1, 2,  0, 3, 4,  1, 2, 5, 6, 7,  0, 2, 4, 6};
    const int counts[5] = {1, 2, 3, 5, 4};
    int cur = 0;
    for (int e = 0; e < E; ++e) {
        h_offsets[e] = cur;
        if (e < 5) cur += counts[e];
    }
    h_offsets[E] = cur;
    std::vector<int> h_act = {0, 1, 2, 3, 4};
    int h_nact = 5;
    const int pairs = cur;

    float *d_hid_m = nullptr, *d_mid_m = nullptr, *d_slot_m = nullptr;
    int *d_off = nullptr, *d_btok = nullptr, *d_act = nullptr, *d_nact = nullptr;
    ck(cudaMalloc(&d_hid_m, h_hid_m.size() * sizeof(float)), "m hid");
    ck(cudaMalloc(&d_mid_m, size_t(pairs) * FF * sizeof(float)), "m mid");
    ck(cudaMalloc(&d_slot_m, size_t(pairs) * K * sizeof(float)), "m slot");
    ck(cudaMalloc(&d_off, h_offsets.size() * sizeof(int)), "m off");
    ck(cudaMalloc(&d_btok, h_btok.size() * sizeof(int)), "m btok");
    ck(cudaMalloc(&d_act, h_act.size() * sizeof(int)), "m act");
    ck(cudaMalloc(&d_nact, sizeof(int)), "m nact");

    ck(cudaMemcpy(d_hid_m, h_hid_m.data(), h_hid_m.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy hid_m");
    ck(cudaMemcpy(d_off, h_offsets.data(), h_offsets.size() * sizeof(int), cudaMemcpyHostToDevice), "cpy off");
    ck(cudaMemcpy(d_btok, h_btok.data(), h_btok.size() * sizeof(int), cudaMemcpyHostToDevice), "cpy btok");
    ck(cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(int), cudaMemcpyHostToDevice), "cpy act");
    ck(cudaMemcpy(d_nact, &h_nact, sizeof(int), cudaMemcpyHostToDevice), "cpy nact");

    nvfp4_k::moe_nvfp4_grouped_gate_up_kernel<4><<<dim3((FF + 3) / 4, h_nact), dim3(32, 4)>>>(
        d_gate, g_eb, d_up, g_eb, d_hid_m, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
    nvfp4_k::moe_nvfp4_grouped_down_slot_kernel<4><<<dim3((K + 3) / 4, h_nact), dim3(32, 4)>>>(
        d_down, d_eb, d_mid_m, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
    ck(cudaDeviceSynchronize(), "sync grouped");

    std::vector<float> gpu_slot(size_t(pairs) * K);
    ck(cudaMemcpy(gpu_slot.data(), d_slot_m, gpu_slot.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h slot");

    float max_grp_err = 0.0f;
    for (int e = 0; e < 5; ++e) {
        const uint8_t* gs = h_gate.data() + size_t(e) * g_eb;
        const uint8_t* us = h_up.data() + size_t(e) * g_eb;
        const uint8_t* ds = h_down.data() + size_t(e) * d_eb;
        for (int t = h_offsets[e]; t < h_offsets[e + 1]; ++t) {
            const float* xp = h_hid_m.data() + size_t(h_btok[t]) * K;
            std::vector<float> mid(FF);
            for (int r = 0; r < FF; ++r) {
                mid[r] = silu_h(nvfp4::dot_nvfp4_f32_ref(gs, FF, K, r, xp)) *
                         nvfp4::dot_nvfp4_f32_ref(us, FF, K, r, xp);
            }
            for (int r = 0; r < K; ++r) {
                const float ref = nvfp4::dot_nvfp4_f32_ref(ds, K, FF, r, mid.data());
                max_grp_err = std::max(max_grp_err, std::fabs(gpu_slot[size_t(t) * K + r] - ref));
            }
        }
    }
    std::printf("Grouped M=8 parity: max_slot_err=%.2e\n", max_grp_err);
    check(max_grp_err < 1e-4f, "Grouped NVFP4 MoE matches CPU ref");

    // 2b. Test Blackwell sm_120a native FP4 Tensor Core MMA (m16n8k64) with pre-quantized activations!
    if (nvfp4_k::sm120a_fp4_mma_compiled()) {
        std::printf("sm_120a native FP4 MMA detected! Verifying pre-quantized m16n8k64 parity...\n");
        const size_t max_nv_elems = std::max(size_t(M) * K, size_t(pairs) * FF);
        uint8_t *d_xfp4 = nullptr, *d_xsf = nullptr;
        float* d_xouter = nullptr;
        ck(cudaMalloc(&d_xfp4, max_nv_elems >> 1), "m xfp4");
        ck(cudaMalloc(&d_xsf, max_nv_elems >> 4), "m xsf");
        ck(cudaMalloc(&d_xouter, (max_nv_elems >> 6) * sizeof(float)), "m xouter");

        ck(cudaMemset(d_mid_m, 0, size_t(pairs) * FF * sizeof(float)), "zero mid");
        ck(cudaMemset(d_slot_m, 0, size_t(pairs) * K * sizeof(float)), "zero slot");
        const int h_tiles = M * (K >> 6);
        const int m_tiles = pairs * (FF >> 6);
        nvfp4_k::quantize_rows_nvfp4_kernel<<<(h_tiles + 31) / 32, 128>>>(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
        nvfp4_k::moe_nvfp4_mma_gate_up_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
            d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
        nvfp4_k::quantize_rows_nvfp4_kernel<<<(m_tiles + 31) / 32, 128>>>(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
        nvfp4_k::moe_nvfp4_mma_down_slot_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
            d_down, d_eb, d_xfp4, d_xsf, d_xouter, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
        ck(cudaDeviceSynchronize(), "sync mma");
        std::vector<float> mma_slot(size_t(pairs) * K);
        ck(cudaMemcpy(mma_slot.data(), d_slot_m, mma_slot.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mma");
        double sq_ref = 0.0, sq_err = 0.0;
        for (size_t i = 0; i < mma_slot.size(); ++i) {
            sq_ref += double(gpu_slot[i]) * double(gpu_slot[i]);
            sq_err += double(mma_slot[i] - gpu_slot[i]) * double(mma_slot[i] - gpu_slot[i]);
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
        std::printf("sm_120a prequant m16n8k64 W4A4 vs W4A32 relative L2 diff: %.4f\n", rel_l2);
        // Two stacked FP4 activation quantizations (hidden->FP4->SwiGLU->FP4->down) compound to ~0.16 rel L2.
        check(rel_l2 < 0.22, "sm_120a m16n8k64 W4A4 matches W4A32 within stacked FP4 tolerance");

        // Microbenchmark W4A32 cvt.e2m1x2 vs pre-quantized sm_120a m16n8k64 FP4 Tensor Core on M=8 grouped MoE!
        cudaEvent_t me0, me1;
        ck(cudaEventCreate(&me0), "me0");
        ck(cudaEventCreate(&me1), "me1");
        constexpr int G_ITERS = 200;
        ck(cudaEventRecord(me0), "mrec0");
        for (int i = 0; i < G_ITERS; ++i) {
            nvfp4_k::moe_nvfp4_grouped_gate_up_kernel<4><<<dim3((FF + 3) / 4, h_nact), dim3(32, 4)>>>(
                d_gate, g_eb, d_up, g_eb, d_hid_m, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
            nvfp4_k::moe_nvfp4_grouped_down_slot_kernel<4><<<dim3((K + 3) / 4, h_nact), dim3(32, 4)>>>(
                d_down, d_eb, d_mid_m, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
        }
        ck(cudaEventRecord(me1), "mrec1");
        ck(cudaEventSynchronize(me1), "msync1");
        float ms_w4a32 = 0.0f;
        ck(cudaEventElapsedTime(&ms_w4a32, me0, me1), "melapsed0");

        ck(cudaEventRecord(me0), "mrec2");
        for (int i = 0; i < G_ITERS; ++i) {
            nvfp4_k::quantize_rows_nvfp4_kernel<<<(h_tiles + 31) / 32, 128>>>(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
            nvfp4_k::moe_nvfp4_mma_gate_up_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
                d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
            nvfp4_k::quantize_rows_nvfp4_kernel<<<(m_tiles + 31) / 32, 128>>>(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
            nvfp4_k::moe_nvfp4_mma_down_slot_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                d_down, d_eb, d_xfp4, d_xsf, d_xouter, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
        }
        ck(cudaEventRecord(me1), "mrec3");
        ck(cudaEventSynchronize(me1), "msync3");
        float ms_mma = 0.0f;
        ck(cudaEventElapsedTime(&ms_mma, me0, me1), "melapsed1");
        std::printf("Grouped 5-expert (15 pairs): W4A32_cvt=%.2f us vs prequant_sm120a_m16n8k64=%.2f us\n",
                    ms_w4a32 * 1000.0f / G_ITERS, ms_mma * 1000.0f / G_ITERS);
    } else {
        std::printf("sm_120a FP4 MMA not compiled in this binary (skipping m16n8k64 test)\n");
    }

    // 3. Quick microbenchmark of M=1 NVFP4 MoE latency (1 layer).
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    for (int i = 0; i < 20; ++i) {
        nvfp4_k::moe_nvfp4_m1_gate_up_kernel<<<dim3((FF + 3) / 4, K_USED), dim3(32, 4)>>>(
            d_gate, g_eb, d_up, g_eb, d_hidden, d_exp_ids, d_mid, K, FF, nullptr);
        nvfp4_k::moe_nvfp4_m1_down_reduce_kernel<<<dim3((K + 3) / 4, 1), dim3(32, 4)>>>(
            d_down, d_eb, d_mid, d_exp_ids, d_exp_w, d_shexp, d_logit, d_out, FF, K, K_USED, nullptr);
    }
    ck(cudaDeviceSynchronize(), "warm");
    constexpr int ITERS = 200;
    ck(cudaEventRecord(ev0), "rec0");
    for (int i = 0; i < ITERS; ++i) {
        nvfp4_k::moe_nvfp4_m1_gate_up_kernel<<<dim3((FF + 3) / 4, K_USED), dim3(32, 4)>>>(
            d_gate, g_eb, d_up, g_eb, d_hidden, d_exp_ids, d_mid, K, FF, nullptr);
    }
    ck(cudaEventRecord(ev1), "rec1");
    ck(cudaEventSynchronize(ev1), "sync1");
    float ms_gu = 0.0f;
    ck(cudaEventElapsedTime(&ms_gu, ev0, ev1), "elapsed gu");

    ck(cudaEventRecord(ev0), "rec0d");
    for (int i = 0; i < ITERS; ++i) {
        nvfp4_k::moe_nvfp4_m1_down_reduce_kernel<<<dim3((K + 3) / 4, 1), dim3(32, 4)>>>(
            d_down, d_eb, d_mid, d_exp_ids, d_exp_w, d_shexp, d_logit, d_out, FF, K, K_USED, nullptr);
    }
    ck(cudaEventRecord(ev1), "rec1d");
    ck(cudaEventSynchronize(ev1), "sync1d");
    float ms_dn = 0.0f;
    ck(cudaEventElapsedTime(&ms_dn, ev0, ev1), "elapsed dn");

    std::printf("M=1 1-layer NVFP4 MoE: gate_up=%.2f us, down=%.2f us, total=%.2f us\n",
                ms_gu * 1000.0f / ITERS, ms_dn * 1000.0f / ITERS, (ms_gu + ms_dn) * 1000.0f / ITERS);
    std::printf("qwen4_nvfp4_gpu_test: OK\n");
    return 0;
}
