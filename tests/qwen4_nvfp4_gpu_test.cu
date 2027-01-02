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
        nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
        nvfp4_k::moe_nvfp4_mma_gate_up_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
            d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
        nvfp4_k::launch_quantize_rows_nvfp4(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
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
            nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
            nvfp4_k::moe_nvfp4_mma_gate_up_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
                d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
            nvfp4_k::launch_quantize_rows_nvfp4(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
            nvfp4_k::moe_nvfp4_mma_down_slot_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                d_down, d_eb, d_xfp4, d_xsf, d_xouter, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
        }
        ck(cudaEventRecord(me1), "mrec3");
        ck(cudaEventSynchronize(me1), "msync3");
        float ms_mma = 0.0f;
        ck(cudaEventElapsedTime(&ms_mma, me0, me1), "melapsed1");
        std::printf("Grouped 5-expert (15 pairs): W4A32_cvt=%.2f us vs prequant_sm120a_m16n8k64=%.2f us\n",
                    ms_w4a32 * 1000.0f / G_ITERS, ms_mma * 1000.0f / G_ITERS);

        // 2b2. Bit-exactness & speed check for 2-stage cp.async double-buffered verify MoE kernels!
        {
            ck(cudaMemset(d_slot_m, 0, size_t(pairs) * K * sizeof(float)), "zero slot async");
            nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
            nvfp4_k::moe_nvfp4_mma_gate_up_async_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
                d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
            nvfp4_k::launch_quantize_rows_nvfp4(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
            nvfp4_k::moe_nvfp4_mma_down_slot_async_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                d_down, d_eb, d_xfp4, d_xsf, d_xouter, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
            ck(cudaDeviceSynchronize(), "sync mma async");
            std::vector<float> async_slot(size_t(pairs) * K);
            ck(cudaMemcpy(async_slot.data(), d_slot_m, async_slot.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h async");
            float max_abs = 0.0f;
            for (size_t i = 0; i < async_slot.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(async_slot[i] - mma_slot[i]));
            }
            ck(cudaEventRecord(me0), "mrec_a0");
            for (int i = 0; i < G_ITERS; ++i) {
                nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
                nvfp4_k::moe_nvfp4_mma_gate_up_async_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
                    d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
                nvfp4_k::launch_quantize_rows_nvfp4(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
                nvfp4_k::moe_nvfp4_mma_down_slot_async_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                    d_down, d_eb, d_xfp4, d_xsf, d_xouter, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
            }
            ck(cudaEventRecord(me1), "mrec_a1");
            ck(cudaEventSynchronize(me1), "msync_a1");
            float ms_async = 0.0f;
            ck(cudaEventElapsedTime(&ms_async, me0, me1), "melapsed_a");
            std::printf("sm_120a cp.async verify MoE vs direct: max_abs=%.3e  %.2f us (vs %.2f us direct)\n",
                        max_abs, ms_async * 1000.0f / G_ITERS, ms_mma * 1000.0f / G_ITERS);
            check(max_abs < 1e-5f, "cp.async verify MoE is bit-exact to direct m16n8k64");

            // 2b2. Verify direct weighted atomicAdd down_accum against mma_slot + host weighted sum!
            std::vector<float> h_bw(pairs), h_seed(size_t(M) * K);
            for (int p = 0; p < pairs; ++p) h_bw[p] = 0.05f + 0.02f * float(p % 7);
            for (size_t i = 0; i < h_seed.size(); ++i) h_seed[i] = 0.1f * float((int(i) % 13) - 6);
            float *d_bw = nullptr, *d_acc = nullptr;
            ck(cudaMalloc(&d_bw, h_bw.size() * sizeof(float)), "bw");
            ck(cudaMalloc(&d_acc, h_seed.size() * sizeof(float)), "acc");
            ck(cudaMemcpy(d_bw, h_bw.data(), h_bw.size() * sizeof(float), cudaMemcpyHostToDevice), "cp bw");
            ck(cudaMemcpy(d_acc, h_seed.data(), h_seed.size() * sizeof(float), cudaMemcpyHostToDevice), "cp seed");
            nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
            nvfp4_k::moe_nvfp4_mma_gate_up_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
                d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_mid_m, K, FF, nullptr, d_act, d_nact);
            nvfp4_k::launch_quantize_rows_nvfp4(d_mid_m, d_xfp4, d_xsf, d_xouter, pairs, FF);
            nvfp4_k::moe_nvfp4_mma_down_accum_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                d_down, d_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok, d_bw, d_acc, FF, K, nullptr, d_act, d_nact);
            ck(cudaDeviceSynchronize(), "sync down accum");
            std::vector<float> got_acc(h_seed.size()), ref_acc = h_seed;
            ck(cudaMemcpy(got_acc.data(), d_acc, got_acc.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h acc");
            for (int p = 0; p < pairs; ++p) {
                const int tok = h_btok[p];
                const float w = h_bw[p];
                for (int r = 0; r < K; ++r) ref_acc[size_t(tok) * K + r] += mma_slot[size_t(p) * K + r] * w;
            }
            float max_acc_err = 0.0f;
            for (size_t i = 0; i < got_acc.size(); ++i) max_acc_err = std::max(max_acc_err, std::fabs(got_acc[i] - ref_acc[i]));
            std::printf("sm_120a verify MoE down_accum (atomicAdd) vs slot+sum: max_abs=%.3e\n", max_acc_err);
            check(max_acc_err < 1e-3f, "verify MoE down_accum matches slot+sum");

            // 2b3. Phase B3a: Verify zero-quant gate_up_emit_fp4 + down_accum (zero mid FP32, zero quant launch!)
            {
                uint8_t *d_mfp4 = nullptr, *d_msf = nullptr;
                float* d_mouter = nullptr;
                ck(cudaMalloc(&d_mfp4, size_t(pairs) * (FF >> 1)), "b3 mfp4");
                ck(cudaMalloc(&d_msf, size_t(pairs) * (FF >> 4)), "b3 msf");
                ck(cudaMalloc(&d_mouter, size_t(pairs) * sizeof(float)), "b3 mouter");
                ck(cudaMemcpy(d_acc, h_seed.data(), h_seed.size() * sizeof(float), cudaMemcpyHostToDevice), "cp seed b3");
                nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
                nvfp4_k::moe_nvfp4_mma_gate_up_emit_fp4_kernel<<<dim3((FF + 31) / 32, h_nact), dim3(32, 4)>>>(
                    d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok,
                    d_mfp4, d_msf, d_mouter, K, FF, nullptr, d_act, d_nact, 0.25f);
                nvfp4_k::moe_nvfp4_mma_down_accum_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                    d_down, d_eb, d_mfp4, d_msf, d_mouter, d_off, d_btok, d_bw, d_acc, FF, K, nullptr, d_act, d_nact);
                ck(cudaDeviceSynchronize(), "sync b3 emit_fp4");
                std::vector<float> got_b3(h_seed.size());
                ck(cudaMemcpy(got_b3.data(), d_acc, got_b3.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h b3");
                double b3_ref = 0.0, b3_err = 0.0;
                for (size_t i = 0; i < got_b3.size(); ++i) {
                    b3_ref += double(ref_acc[i]) * double(ref_acc[i]);
                    b3_err += double(got_b3[i] - ref_acc[i]) * double(got_b3[i] - ref_acc[i]);
                }
                const double b3_rl2 = std::sqrt(b3_err / std::max(b3_ref, 1e-12));
                std::printf("Phase B3a zero-quant gate_up_emit_fp4+down_accum vs dynamic-quant W4A4 rel L2: %.4f\n", b3_rl2);
                check(b3_rl2 < 0.04, "Phase B3a zero-quant MoE matches dynamic-quant W4A4");
                cudaFree(d_mfp4); cudaFree(d_msf); cudaFree(d_mouter);
            }
            cudaFree(d_bw); cudaFree(d_acc);
        }

        // 2c. Test TN=4/2/1 prefill tiling (expert 0 = 45 tokens -> TN=4 + TN=2; expert 1 = 19 tokens -> TN=4).
        constexpr int PM = 64;
        std::vector<float> h_phid(size_t(PM) * K);
        for (float& v : h_phid) v = nd(rng) * 3.0f;
        std::vector<int> h_poff(E + 1, 0), h_pbtok;
        const int pcounts[3] = {45, 19, 10};
        int pcur = 0;
        for (int e = 0; e < E; ++e) {
            h_poff[e] = pcur;
            if (e < 3) {
                for (int k = 0; k < pcounts[e]; ++k) h_pbtok.push_back((k * 7 + e) % PM);
                pcur += pcounts[e];
            }
        }
        h_poff[E] = pcur;
        std::vector<int> h_pact = {0, 1, 2};
        int h_pnact = 3;
        const int ppairs = pcur;
        float *d_phid = nullptr, *d_pmid = nullptr, *d_pslot = nullptr, *d_pxo = nullptr;
        uint8_t *d_pxf = nullptr, *d_pxs = nullptr;
        int *d_poff = nullptr, *d_pbtok = nullptr, *d_pact = nullptr, *d_pnact = nullptr;
        const size_t p_max_e = std::max(size_t(PM) * K, size_t(ppairs) * FF);
        ck(cudaMalloc(&d_phid, h_phid.size() * sizeof(float)), "pm hid");
        ck(cudaMalloc(&d_pmid, size_t(ppairs) * FF * sizeof(float)), "pm mid");
        ck(cudaMalloc(&d_pslot, size_t(ppairs) * K * sizeof(float)), "pm slot");
        ck(cudaMalloc(&d_pxf, p_max_e >> 1), "pm xf");
        ck(cudaMalloc(&d_pxs, p_max_e >> 4), "pm xs");
        ck(cudaMalloc(&d_pxo, (p_max_e >> 6) * sizeof(float)), "pm xo");
        ck(cudaMalloc(&d_poff, h_poff.size() * sizeof(int)), "pm off");
        ck(cudaMalloc(&d_pbtok, h_pbtok.size() * sizeof(int)), "pm btok");
        ck(cudaMalloc(&d_pact, h_pact.size() * sizeof(int)), "pm act");
        ck(cudaMalloc(&d_pnact, sizeof(int)), "pm nact");
        ck(cudaMemcpy(d_phid, h_phid.data(), h_phid.size() * sizeof(float), cudaMemcpyHostToDevice), "cp phid");
        ck(cudaMemcpy(d_poff, h_poff.data(), h_poff.size() * sizeof(int), cudaMemcpyHostToDevice), "cp poff");
        ck(cudaMemcpy(d_pbtok, h_pbtok.data(), h_pbtok.size() * sizeof(int), cudaMemcpyHostToDevice), "cp pbtok");
        ck(cudaMemcpy(d_pact, h_pact.data(), h_pact.size() * sizeof(int), cudaMemcpyHostToDevice), "cp pact");
        ck(cudaMemcpy(d_pnact, &h_pnact, sizeof(int), cudaMemcpyHostToDevice), "cp pnact");

        nvfp4_k::moe_nvfp4_grouped_gate_up_kernel<8><<<dim3((FF + 3) / 4, h_pnact), dim3(32, 4)>>>(
            d_gate, g_eb, d_up, g_eb, d_phid, d_poff, d_pbtok, d_pmid, K, FF, nullptr, d_pact, d_pnact);
        nvfp4_k::moe_nvfp4_grouped_down_slot_kernel<8><<<dim3((K + 3) / 4, h_pnact), dim3(32, 4)>>>(
            d_down, d_eb, d_pmid, d_poff, d_pslot, FF, K, nullptr, d_pact, d_pnact);
        ck(cudaDeviceSynchronize(), "sync pref ref");
        std::vector<float> pref_ref(size_t(ppairs) * K), pref_mma(size_t(ppairs) * K);
        ck(cudaMemcpy(pref_ref.data(), d_pslot, pref_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h pref ref");

        nvfp4_k::launch_quantize_rows_nvfp4(d_phid, d_pxf, d_pxs, d_pxo, PM, K);
        nvfp4_k::moe_nvfp4_mma_gate_up_kernel<<<dim3((FF + 31) / 32, h_pnact), dim3(32, 4)>>>(
            d_gate, g_eb, d_up, g_eb, d_pxf, d_pxs, d_pxo, d_poff, d_pbtok, d_pmid, K, FF, nullptr, d_pact, d_pnact);
        nvfp4_k::launch_quantize_rows_nvfp4(d_pmid, d_pxf, d_pxs, d_pxo, ppairs, FF);
        nvfp4_k::moe_nvfp4_mma_down_slot_kernel<<<dim3((K + 63) / 64, h_pnact), dim3(32, 4)>>>(
            d_down, d_eb, d_pxf, d_pxs, d_pxo, d_poff, d_pslot, FF, K, nullptr, d_pact, d_pnact);
        ck(cudaDeviceSynchronize(), "sync pref mma");
        ck(cudaMemcpy(pref_mma.data(), d_pslot, pref_mma.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h pref mma");
        double psq_ref = 0.0, psq_err = 0.0;
        for (size_t i = 0; i < pref_mma.size(); ++i) {
            psq_ref += double(pref_ref[i]) * double(pref_ref[i]);
            psq_err += double(pref_mma[i] - pref_ref[i]) * double(pref_mma[i] - pref_ref[i]);
        }
        const double prel_l2 = std::sqrt(psq_err / std::max(psq_ref, 1e-12));
        std::printf("sm_120a TN=4/2/1 prefill (74 pairs) W4A4 vs W4A32 rel L2: %.4f\n", prel_l2);
        check(prel_l2 < 0.22, "sm_120a TN=4/2/1 prefill matches W4A32");

        // 2d. Test NEW fused verify gate_up_fp4 + down_slot_k64 (zero FP32 mid & zero quant launch!)
        {
            uint8_t *d_mfp4 = nullptr, *d_msf = nullptr;
            float* d_k64_xo = nullptr;
            ck(cudaMalloc(&d_mfp4, size_t(pairs) * (FF >> 1)), "v mfp4");
            ck(cudaMalloc(&d_msf, size_t(pairs) * (FF >> 4)), "v msf");
            ck(cudaMalloc(&d_k64_xo, size_t(pairs) * (FF >> 6) * sizeof(float)), "v k64_xo");
            ck(cudaMemset(d_slot_m, 0, size_t(pairs) * K * sizeof(float)), "zero slot v2");
            nvfp4_k::launch_quantize_rows_nvfp4(d_hid_m, d_xfp4, d_xsf, d_xouter, M, K);
            nvfp4_k::moe_nvfp4_mma_gate_up_fp4_kernel<<<dim3(FF / 64, h_nact), dim3(32, 8)>>>(
                d_gate, g_eb, d_up, g_eb, d_xfp4, d_xsf, d_xouter, d_off, d_btok,
                d_mfp4, d_msf, d_k64_xo, K, FF, nullptr, d_act, d_nact);
            nvfp4_k::moe_nvfp4_mma_down_slot_k64_kernel<<<dim3((K + 63) / 64, h_nact), dim3(32, 4)>>>(
                d_down, d_eb, d_mfp4, d_msf, d_k64_xo, d_off, d_slot_m, FF, K, nullptr, d_act, d_nact);
            ck(cudaDeviceSynchronize(), "sync verify fused fp4");
            std::vector<float> vf_slot(size_t(pairs) * K);
            ck(cudaMemcpy(vf_slot.data(), d_slot_m, vf_slot.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vf");
            double vref = 0.0, verr = 0.0;
            for (size_t i = 0; i < vf_slot.size(); ++i) {
                vref += double(gpu_slot[i]) * double(gpu_slot[i]);
                verr += double(vf_slot[i] - gpu_slot[i]) * double(vf_slot[i] - gpu_slot[i]);
            }
            const double vrl2 = std::sqrt(verr / std::max(vref, 1e-12));
            std::printf("sm_120a fused verify gate_up_fp4+down_k64 vs W4A32 rel L2: %.4f\n", vrl2);
            check(vrl2 < 0.20, "fused verify MoE matches W4A32");
            cudaFree(d_mfp4); cudaFree(d_msf); cudaFree(d_k64_xo);
        }

        // 2e. Test NEW load-balanced prefill MoE (build_moe_work_tiles + pack + 64x64 gate_up_fp4 + 128x64 down_k64!)
        // Include a hot expert with 95 tokens (splits across 2 work tiles: 64 + 31!).
        {
            constexpr int PM2 = 128;
            std::vector<float> h_phid2(size_t(PM2) * K);
            for (float& v : h_phid2) v = nd(rng) * 3.0f;
            std::vector<int> h_poff2(E + 1, 0), h_pbtok2;
            const int pcounts2[3] = {95, 37, 12};
            int pcur2 = 0;
            for (int e = 0; e < E; ++e) {
                h_poff2[e] = pcur2;
                if (e < 3) {
                    for (int k = 0; k < pcounts2[e]; ++k) h_pbtok2.push_back((k * 5 + e) % PM2);
                    pcur2 += pcounts2[e];
                }
            }
            h_poff2[E] = pcur2;
            const int pp2 = pcur2;
            const int max_tiles = E + (pp2 + 63) / 64;
            float *d_ph2 = nullptr, *d_pm2 = nullptr, *d_ps2 = nullptr;
            uint8_t *d_xf2 = nullptr, *d_xs2 = nullptr, *d_pxf2 = nullptr, *d_pxs2 = nullptr;
            uint8_t *d_mf2 = nullptr, *d_ms2 = nullptr;
            float *d_xo2 = nullptr, *d_pxo2 = nullptr, *d_mk2 = nullptr;
            int *d_po2 = nullptr, *d_pb2 = nullptr, *d_pa2 = nullptr, *d_pna2 = nullptr, *d_nt2 = nullptr;
            nvfp4_k::MoeWorkTile* d_wt2 = nullptr;
            std::vector<int> h_pa2 = {0, 1, 2};
            int h_pna2 = 3;
            ck(cudaMalloc(&d_ph2, h_phid2.size() * sizeof(float)), "p2 h");
            ck(cudaMalloc(&d_pm2, size_t(pp2) * FF * sizeof(float)), "p2 m");
            ck(cudaMalloc(&d_ps2, size_t(pp2) * K * sizeof(float)), "p2 s");
            ck(cudaMalloc(&d_xf2, size_t(PM2) * (K >> 1)), "p2 xf");
            ck(cudaMalloc(&d_xs2, size_t(PM2) * (K >> 4)), "p2 xs");
            ck(cudaMalloc(&d_xo2, size_t(PM2) * sizeof(float)), "p2 xo");
            ck(cudaMalloc(&d_pxf2, size_t(pp2) * (K >> 1)), "p2 pxf");
            ck(cudaMalloc(&d_pxs2, size_t(pp2) * (K >> 4)), "p2 pxs");
            ck(cudaMalloc(&d_pxo2, size_t(pp2) * sizeof(float)), "p2 pxo");
            ck(cudaMalloc(&d_mf2, size_t(pp2) * (FF >> 1)), "p2 mf");
            ck(cudaMalloc(&d_ms2, size_t(pp2) * (FF >> 4)), "p2 ms");
            ck(cudaMalloc(&d_mk2, size_t(pp2) * (FF >> 6) * sizeof(float)), "p2 mk");
            ck(cudaMalloc(&d_po2, h_poff2.size() * sizeof(int)), "p2 po");
            ck(cudaMalloc(&d_pb2, h_pbtok2.size() * sizeof(int)), "p2 pb");
            ck(cudaMalloc(&d_pa2, h_pa2.size() * sizeof(int)), "p2 pa");
            ck(cudaMalloc(&d_pna2, sizeof(int)), "p2 pna");
            ck(cudaMalloc(&d_wt2, size_t(max_tiles + 1) * sizeof(nvfp4_k::MoeWorkTile)), "p2 wt");
            ck(cudaMalloc(&d_nt2, sizeof(int)), "p2 nt");
            ck(cudaMemcpy(d_ph2, h_phid2.data(), h_phid2.size() * sizeof(float), cudaMemcpyHostToDevice), "cp ph2");
            ck(cudaMemcpy(d_po2, h_poff2.data(), h_poff2.size() * sizeof(int), cudaMemcpyHostToDevice), "cp po2");
            ck(cudaMemcpy(d_pb2, h_pbtok2.data(), h_pbtok2.size() * sizeof(int), cudaMemcpyHostToDevice), "cp pb2");
            ck(cudaMemcpy(d_pa2, h_pa2.data(), h_pa2.size() * sizeof(int), cudaMemcpyHostToDevice), "cp pa2");
            ck(cudaMemcpy(d_pna2, &h_pna2, sizeof(int), cudaMemcpyHostToDevice), "cp pna2");

            nvfp4_k::moe_nvfp4_grouped_gate_up_kernel<8><<<dim3((FF + 3) / 4, h_pna2), dim3(32, 4)>>>(
                d_gate, g_eb, d_up, g_eb, d_ph2, d_po2, d_pb2, d_pm2, K, FF, nullptr, d_pa2, d_pna2);
            nvfp4_k::moe_nvfp4_grouped_down_slot_kernel<8><<<dim3((K + 3) / 4, h_pna2), dim3(32, 4)>>>(
                d_down, d_eb, d_pm2, d_po2, d_ps2, FF, K, nullptr, d_pa2, d_pna2);
            ck(cudaDeviceSynchronize(), "sync p2 ref");
            std::vector<float> p2_ref(size_t(pp2) * K), p2_got(size_t(pp2) * K);
            ck(cudaMemcpy(p2_ref.data(), d_ps2, p2_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h p2 ref");

            ck(cudaMemset(d_ps2, 0, size_t(pp2) * K * sizeof(float)), "zero ps2");
            nvfp4_k::launch_quantize_rows_nvfp4(d_ph2, d_xf2, d_xs2, d_xo2, PM2, K);
            nvfp4_k::build_moe_work_tiles_kernel<<<1, 256>>>(d_po2, E, d_wt2, d_nt2);
            nvfp4_k::pack_moe_x_nvfp4_kernel<<<pp2, 256>>>(d_xf2, d_xs2, d_xo2, d_pb2, d_pxf2, d_pxs2, d_pxo2, pp2, K);
            nvfp4_k::moe_nvfp4_prefill_gate_up_fp4_kernel<<<dim3(FF / 64, max_tiles), dim3(32, 8)>>>(
                d_gate, g_eb, d_up, g_eb, d_pxf2, d_pxs2, d_pxo2, d_wt2, d_nt2,
                d_mf2, d_ms2, d_mk2, K, FF, nullptr);
            nvfp4_k::moe_nvfp4_prefill_down_k64_kernel<<<dim3((K + 127) / 128, max_tiles), dim3(32, 8)>>>(
                d_down, d_eb, d_mf2, d_ms2, d_mk2, d_wt2, d_nt2, d_ps2, FF, K, nullptr);
            ck(cudaDeviceSynchronize(), "sync p2 fused");
            ck(cudaMemcpy(p2_got.data(), d_ps2, p2_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h p2 got");
            double qref = 0.0, qerr = 0.0;
            for (size_t i = 0; i < p2_got.size(); ++i) {
                qref += double(p2_ref[i]) * double(p2_ref[i]);
                qerr += double(p2_got[i] - p2_ref[i]) * double(p2_got[i] - p2_ref[i]);
            }
            const double qrl2 = std::sqrt(qerr / std::max(qref, 1e-12));
            std::printf("sm_120a load-balanced prefill MoE (144 pairs, hot=95) vs W4A32 rel L2: %.4f\n", qrl2);
            check(qrl2 < 0.20, "load-balanced prefill MoE matches W4A32");

            // 2e2. Verify prefill MoE direct weighted atomicAdd against p2_got + host weighted sum!
            std::vector<float> h_pbw2(pp2), h_pseed2(size_t(PM2) * K, 0.25f);
            for (int p = 0; p < pp2; ++p) h_pbw2[p] = 0.05f + 0.01f * float(p % 9);
            float *d_pbw2 = nullptr, *d_pacc2 = nullptr;
            ck(cudaMalloc(&d_pbw2, h_pbw2.size() * sizeof(float)), "pbw2");
            ck(cudaMalloc(&d_pacc2, h_pseed2.size() * sizeof(float)), "pacc2");
            ck(cudaMemcpy(d_pbw2, h_pbw2.data(), h_pbw2.size() * sizeof(float), cudaMemcpyHostToDevice), "cp pbw2");
            ck(cudaMemcpy(d_pacc2, h_pseed2.data(), h_pseed2.size() * sizeof(float), cudaMemcpyHostToDevice), "cp pseed2");
            nvfp4_k::moe_nvfp4_prefill_down_k64_kernel<<<dim3((K + 127) / 128, max_tiles), dim3(32, 8)>>>(
                d_down, d_eb, d_mf2, d_ms2, d_mk2, d_wt2, d_nt2, d_pacc2, FF, K, nullptr, d_pb2, d_pbw2);
            ck(cudaDeviceSynchronize(), "sync p2 atomic");
            std::vector<float> p2_acc_got(h_pseed2.size()), p2_acc_ref = h_pseed2;
            ck(cudaMemcpy(p2_acc_got.data(), d_pacc2, p2_acc_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h p2 atomic");
            for (int p = 0; p < pp2; ++p) {
                const int tok = h_pbtok2[p];
                const float w = h_pbw2[p];
                for (int r = 0; r < K; ++r) p2_acc_ref[size_t(tok) * K + r] += p2_got[size_t(p) * K + r] * w;
            }
            float p2_acc_err = 0.0f;
            for (size_t i = 0; i < p2_acc_got.size(); ++i) p2_acc_err = std::max(p2_acc_err, std::fabs(p2_acc_got[i] - p2_acc_ref[i]));
            std::printf("sm_120a prefill MoE down_k64 (atomicAdd) vs slot+sum: max_abs=%.3e\n", p2_acc_err);
            check(p2_acc_err < 1e-3f, "prefill MoE down_k64 atomicAdd matches slot+sum");
            cudaFree(d_pbw2); cudaFree(d_pacc2);
            cudaFree(d_ph2); cudaFree(d_pm2); cudaFree(d_ps2);
            cudaFree(d_xf2); cudaFree(d_xs2); cudaFree(d_xo2);
            cudaFree(d_pxf2); cudaFree(d_pxs2); cudaFree(d_pxo2);
            cudaFree(d_mf2); cudaFree(d_ms2); cudaFree(d_mk2);
            cudaFree(d_po2); cudaFree(d_pb2); cudaFree(d_pa2); cudaFree(d_pna2);
            cudaFree(d_wt2); cudaFree(d_nt2);
        }

        cudaFree(d_phid); cudaFree(d_pmid); cudaFree(d_pslot); cudaFree(d_pxf); cudaFree(d_pxs); cudaFree(d_pxo);
        cudaFree(d_poff); cudaFree(d_pbtok); cudaFree(d_pact); cudaFree(d_pnact);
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
