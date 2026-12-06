// Unit tests for Inkling-2-Mini Patch 2:
//  1. Shared-arena GPU-served pick splitting, cross-pass loop reuse, scratch fallback,
//     and GPU-side cold-expert pruning with L2-RMS weight renormalization.
//  2. LUT4 2-bit / 1-bit LM-head shortlist proxy (including dynamic opt-in SMEM for K=3072/4096),
//     ik2::k::decode_rows_f32 + ik2::k::mv_candidates (planar Q8_0 and raw Q8_0) + softcap,
//     argmax_rescored, pack_rescored_candidates, and CUDA Graph capture/replay.

#include "ik2_head_proxy.cuh"
#include "ik2_kernels.cuh"
#include "ik2_served_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(call)                                                                           \
    do {                                                                                      \
        cudaError_t err__ = (call);                                                           \
        if (err__ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(err__));                                          \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

static bool test_served_arena_and_cold_prune(cudaStream_t stream) {
    constexpr int E = 16;
    constexpr int K = 8;
    constexpr size_t kSlotBytes = 256;   // 16 uint4s per expert
    constexpr int kArenaCap = 2;         // tiny arena to test both reuse and overflow

    // Cold host-mapped (simulated in device memory) expert blobs: byte pattern = (e + 1).
    uint8_t *d_cold = nullptr, *d_hot = nullptr, *d_pool = nullptr;
    const uint8_t** d_tab = nullptr;
    const uint8_t **d_hit = nullptr, **d_miss = nullptr, **d_all = nullptr;
    uint8_t** d_dst = nullptr;
    int *d_picks = nullptr, *d_arena_next = nullptr, *d_records = nullptr, *d_aslots = nullptr;
    float *d_rw = nullptr, *d_wt = nullptr;

    CHECK(cudaMalloc(&d_cold, size_t(E) * kSlotBytes));
    CHECK(cudaMalloc(&d_hot, size_t(2) * kSlotBytes));
    CHECK(cudaMalloc(&d_pool, size_t(K + kArenaCap) * kSlotBytes));
    CHECK(cudaMalloc(&d_tab, size_t(E) * sizeof(uint8_t*)));
    CHECK(cudaMalloc(&d_hit, size_t(K) * sizeof(uint8_t*)));
    CHECK(cudaMalloc(&d_miss, size_t(K) * sizeof(uint8_t*)));
    CHECK(cudaMalloc(&d_all, size_t(K) * sizeof(uint8_t*)));
    CHECK(cudaMalloc(&d_dst, size_t(K) * sizeof(uint8_t*)));
    CHECK(cudaMalloc(&d_picks, size_t(K) * sizeof(int)));
    CHECK(cudaMalloc(&d_arena_next, sizeof(int)));
    CHECK(cudaMalloc(&d_records, size_t(K) * sizeof(int)));
    CHECK(cudaMalloc(&d_aslots, size_t(K) * sizeof(int)));
    CHECK(cudaMalloc(&d_rw, size_t(K) * sizeof(float)));
    CHECK(cudaMalloc(&d_wt, size_t(K) * sizeof(float)));

    std::vector<uint8_t> h_cold(size_t(E) * kSlotBytes);
    for (int e = 0; e < E; ++e) std::memset(h_cold.data() + size_t(e) * kSlotBytes, e + 1, kSlotBytes);
    CHECK(cudaMemcpy(d_cold, h_cold.data(), h_cold.size(), cudaMemcpyHostToDevice));

    // Experts 0 and 1 are hot in d_hot; experts 2..15 are cold.
    std::vector<const uint8_t*> h_tab(E);
    for (int e = 0; e < E; ++e) h_tab[e] = d_cold + size_t(e) * kSlotBytes;
    h_tab[0] = d_hot;
    h_tab[1] = d_hot + kSlotBytes;
    CHECK(cudaMemcpy(d_tab, h_tab.data(), size_t(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    uint8_t* d_scratch = d_pool;
    uint8_t* d_arena = d_pool + size_t(K) * kSlotBytes;

    // --- Part A: Pass 0 (can_reuse=1) with 2 hits (0,1) and 3 misses (2,3,4) -> 2 in arena, 1 overflows to scratch ---
    int h_picks0[K] = {0, 1, 2, 3, 4, 0, 1, 5};  // 4 misses: 2->arena0, 3->arena1, 4->scratch[4], 5->scratch[7]
    float h_rw0[K] = {0.20f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.08f, 0.06f};
    CHECK(cudaMemcpy(d_picks, h_picks0, sizeof(h_picks0), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_rw, h_rw0, sizeof(h_rw0), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_wt, h_rw0, sizeof(h_rw0), cudaMemcpyHostToDevice));

    reset_served_arena<<<1, 1, 0, stream>>>(d_arena_next);
    split_served_picks_arena<<<1, 1, 0, stream>>>(
        K, d_picks, d_tab, d_cold, kSlotBytes, d_scratch, d_arena, kSlotBytes, kArenaCap,
        1, d_arena_next, d_records, d_aslots, d_dst, d_hit, d_miss, d_all, d_rw, d_wt, 0, 0, 0.0f);
    copy_served_records_arena<<<dim3(4, K), 64, 0, stream>>>(d_records, d_cold, d_dst, kSlotBytes);
    CHECK(cudaStreamSynchronize(stream));

    int h_rec[K], h_as[K];
    const uint8_t *h_hit[K], *h_miss[K], *h_all[K];
    CHECK(cudaMemcpy(h_rec, d_records, sizeof(h_rec), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_as, d_aslots, sizeof(h_as), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_hit, d_hit, sizeof(h_hit), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_miss, d_miss, sizeof(h_miss), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_all, d_all, sizeof(h_all), cudaMemcpyDeviceToHost));

    if (h_rec[0] != 0 || h_rec[1] != 1 || h_rec[2] != ~2 || h_rec[3] != ~3 || h_rec[4] != ~4 || h_rec[7] != ~5) {
        std::fprintf(stderr, "FAIL: arena pass0 records mismatch\n");
        return false;
    }
    if (h_as[2] != 0 || h_as[3] != 1 || h_as[4] != -1 || h_as[7] != -1) {
        std::fprintf(stderr, "FAIL: arena pass0 slot assignment mismatch (%d,%d,%d,%d)\n",
                     h_as[2], h_as[3], h_as[4], h_as[7]);
        return false;
    }
    if (h_miss[2] != d_arena || h_miss[3] != d_arena + kSlotBytes || h_miss[4] != d_scratch + 4 * kSlotBytes) {
        std::fprintf(stderr, "FAIL: arena pass0 destination pointer mismatch\n");
        return false;
    }
    // Verify blob copied into arena[0] has byte pattern (2 + 1) = 3.
    std::vector<uint8_t> h_check(kSlotBytes);
    CHECK(cudaMemcpy(h_check.data(), d_arena, kSlotBytes, cudaMemcpyDeviceToHost));
    if (h_check[0] != 3 || h_check[kSlotBytes - 1] != 3) {
        std::fprintf(stderr, "FAIL: arena[0] copied bytes mismatch (%u)\n", h_check[0]);
        return false;
    }

    // --- Part B: Pass 1 re-picks experts 2 and 3 -> must be VRAM HITS pointing into d_arena! ---
    int h_picks1[K] = {2, 3, 4, 0, 1, 6, 7, 8};
    CHECK(cudaMemcpy(d_picks, h_picks1, sizeof(h_picks1), cudaMemcpyHostToDevice));
    split_served_picks_arena<<<1, 1, 0, stream>>>(
        K, d_picks, d_tab, d_cold, kSlotBytes, d_scratch, d_arena, kSlotBytes, kArenaCap,
        0, d_arena_next, d_records, d_aslots, d_dst, d_hit, d_miss, d_all, d_rw, d_wt, 0, 0, 0.0f);
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(h_rec, d_records, sizeof(h_rec), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_hit, d_hit, sizeof(h_hit), cudaMemcpyDeviceToHost));
    if (h_rec[0] != 2 || h_rec[1] != 3 || h_hit[0] != d_arena || h_hit[1] != d_arena + kSlotBytes || h_rec[2] != ~4) {
        std::fprintf(stderr, "FAIL: pass1 loop reuse mismatch (rec=%d,%d,%d)\n", h_rec[0], h_rec[1], h_rec[2]);
        return false;
    }

    // --- Part C: Cold-expert pruning (cold_min=4) with L2-RMS weight renormalization ---
    // Reset table to initial (only 0,1 hot). Picks: 2 hits (0,1) + 6 misses (2..7).
    // With cold_min=4, cold_cap=0, cold_mass=0: keep hits (0,1) + top-2 misses by rw (slots 2,3 -> experts 2,3).
    // Prune slots 4,5,6,7 (experts 4,5,6,7).
    CHECK(cudaMemcpy(d_tab, h_tab.data(), size_t(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    int h_picks2[K] = {0, 1, 2, 3, 4, 5, 6, 7};
    float h_rw2[K] = {0.10f, 0.05f, 0.30f, 0.25f, 0.12f, 0.08f, 0.06f, 0.04f};
    float h_wt2[K] = {0.20f, 0.10f, 0.60f, 0.50f, 0.24f, 0.16f, 0.12f, 0.08f};
    CHECK(cudaMemcpy(d_picks, h_picks2, sizeof(h_picks2), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_rw, h_rw2, sizeof(h_rw2), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_wt, h_wt2, sizeof(h_wt2), cudaMemcpyHostToDevice));

    reset_served_arena<<<1, 1, 0, stream>>>(d_arena_next);
    split_served_picks_arena<<<1, 1, 0, stream>>>(
        K, d_picks, d_tab, d_cold, kSlotBytes, d_scratch, d_arena, kSlotBytes, kArenaCap,
        0, d_arena_next, d_records, d_aslots, d_dst, d_hit, d_miss, d_all, d_rw, d_wt, 4, 0, 0.0f);
    CHECK(cudaStreamSynchronize(stream));

    float h_wt_out[K];
    CHECK(cudaMemcpy(h_rec, d_records, sizeof(h_rec), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_wt_out, d_wt, sizeof(h_wt_out), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_all, d_all, sizeof(h_all), cudaMemcpyDeviceToHost));

    if (h_rec[0] != 0 || h_rec[1] != 1 || h_rec[2] != ~2 || h_rec[3] != ~3) {
        std::fprintf(stderr, "FAIL: cold prune kept wrong experts\n");
        return false;
    }
    for (int k = 4; k < K; ++k) {
        if (h_rec[k] != IK2_SERVED_PRUNED || h_all[k] != nullptr || h_wt_out[k] != 0.0f) {
            std::fprintf(stderr, "FAIL: cold prune slot %d not pruned cleanly\n", k);
            return false;
        }
    }
    double sq_in = 0.0, sq_out = 0.0;
    for (int k = 0; k < K; ++k) {
        sq_in += double(h_wt2[k]) * double(h_wt2[k]);
        sq_out += double(h_wt_out[k]) * double(h_wt_out[k]);
    }
    if (std::fabs(sq_in - sq_out) > 1e-5) {
        std::fprintf(stderr, "FAIL: L2-RMS renorm mismatch: in=%.6f out=%.6f\n", sq_in, sq_out);
        return false;
    }

    cudaFree(d_cold);
    cudaFree(d_hot);
    cudaFree(d_pool);
    cudaFree(d_tab);
    cudaFree(d_hit);
    cudaFree(d_miss);
    cudaFree(d_all);
    cudaFree(d_dst);
    cudaFree(d_picks);
    cudaFree(d_arena_next);
    cudaFree(d_records);
    cudaFree(d_aslots);
    cudaFree(d_rw);
    cudaFree(d_wt);
    std::printf("[PASS] served shared arena + loop reuse + scratch overflow + cold prune L2-RMS renorm\n");
    return true;
}

static bool test_head_proxy_q8p(int bits, int K, int vocab, int k_cand, float logit_cap, cudaStream_t stream) {
    std::mt19937 rng(12345 + bits * 100 + K);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const int n_blks = K / 32;
    std::vector<int8_t> h_q8(size_t(vocab) * K);
    std::vector<uint16_t> h_q8d(size_t(vocab) * n_blks);
    std::vector<float> h_w_ref(size_t(vocab) * K);

    for (int r = 0; r < vocab; ++r) {
        for (int b = 0; b < n_blks; ++b) {
            float amax = 0.0f;
            float vals[32];
            for (int j = 0; j < 32; ++j) {
                vals[j] = nd(rng);
                amax = std::max(amax, std::fabs(vals[j]));
            }
            const float d = amax / 127.0f;
            const __half dh = __float2half_rn(d);
            uint16_t dbits;
            std::memcpy(&dbits, &dh, 2);
            h_q8d[size_t(r) * n_blks + b] = dbits;
            const float df = __half2float(dh);
            const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = std::clamp(int(std::lrintf(vals[j] * inv)), -127, 127);
                h_q8[size_t(r) * K + b * 32 + j] = int8_t(q);
                h_w_ref[size_t(r) * K + b * 32 + j] = df * float(q);
            }
        }
    }

    int8_t* d_q8 = nullptr;
    uint16_t* d_q8d = nullptr;
    float* d_x = nullptr;
    int *d_argmax = nullptr, *d_cand_out = nullptr;
    constexpr int kCap = 4096;
    CHECK(cudaMalloc(&d_q8, h_q8.size()));
    CHECK(cudaMalloc(&d_q8d, h_q8d.size() * sizeof(uint16_t)));
    CHECK(cudaMalloc(&d_x, size_t(K) * sizeof(float)));
    CHECK(cudaMalloc(&d_argmax, sizeof(int)));
    CHECK(cudaMalloc(&d_cand_out, size_t(2 + 2 * kCap) * sizeof(int)));
    CHECK(cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_q8d, h_q8d.data(), h_q8d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    ik2::HeadProxy proxy;
    const bool ok = proxy.init(bits, K, vocab, k_cand, stream, [&](int r0, int rn, float* d_tmp, cudaStream_t s) {
        ik2::k::decode_rows_f32(ik2::k::kQ8_0, nullptr, d_q8, d_q8d, r0, rn, K, d_tmp, s);
    });
    if (!ok || !proxy.ready()) {
        std::fprintf(stderr, "FAIL: HeadProxy::init failed (bits=%d K=%d vocab=%d)\n", bits, K, vocab);
        return false;
    }

    // Build a realistic query aligned to one target row + noise so top-1 is clear.
    std::vector<float> h_x(K);
    const int target_row = vocab / 3;
    for (int j = 0; j < K; ++j) h_x[j] = h_w_ref[size_t(target_row) * K + j] * 0.4f + nd(rng) * 0.5f;
    CHECK(cudaMemcpy(d_x, h_x.data(), size_t(K) * sizeof(float), cudaMemcpyHostToDevice));

    // Reference exact logits on CPU.
    std::vector<float> ref_logits(vocab);
    int ref_argmax = 0;
    float ref_max = -INFINITY;
    for (int r = 0; r < vocab; ++r) {
        double acc = 0.0;
        const float* wr = h_w_ref.data() + size_t(r) * K;
        for (int j = 0; j < K; ++j) acc += double(wr[j]) * double(h_x[j]);
        float v = float(acc);
        if (logit_cap > 0.0f) v = logit_cap * std::tanh(v / logit_cap);
        ref_logits[r] = v;
        if (v > ref_max) {
            ref_max = v;
            ref_argmax = r;
        }
    }

    // Capture shortlist + mv_candidates + argmax + pack_candidates into a CUDA Graph and replay!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    proxy.shortlist_candidates(d_x, stream);
    ik2::k::mv_candidates(ik2::k::kQ8_0, nullptr, d_q8, d_q8d, K, d_x,
                          proxy.d_cand_ids, proxy.k_cand, logit_cap, proxy.d_cand_scores, stream);
    proxy.argmax_rescored(d_argmax, stream);
    proxy.pack_rescored_candidates(kCap, d_cand_out, stream);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));

    int got_argmax = -1;
    CHECK(cudaMemcpy(&got_argmax, d_argmax, sizeof(int), cudaMemcpyDeviceToHost));
    if (got_argmax != ref_argmax) {
        std::fprintf(stderr, "FAIL: HeadProxy argmax mismatch (bits=%d K=%d): got=%d ref=%d\n",
                     bits, K, got_argmax, ref_argmax);
        return false;
    }

    std::vector<int> h_cand(2 + 2 * kCap);
    CHECK(cudaMemcpy(h_cand.data(), d_cand_out, h_cand.size() * sizeof(int), cudaMemcpyDeviceToHost));
    if (h_cand[0] != std::min(k_cand, kCap)) {
        std::fprintf(stderr, "FAIL: HeadProxy pack count mismatch: got=%d exp=%d\n", h_cand[0], std::min(k_cand, kCap));
        return false;
    }
    const int* ids = h_cand.data() + 2;
    const float* vals = reinterpret_cast<const float*>(h_cand.data() + 2 + kCap);
    float max_err = 0.0f;
    bool found_top1 = false;
    for (int i = 0; i < h_cand[0]; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab) {
            std::fprintf(stderr, "FAIL: out-of-range cand id %d\n", ids[i]);
            return false;
        }
        max_err = std::max(max_err, std::fabs(vals[i] - ref_logits[ids[i]]));
        if (ids[i] == ref_argmax) found_top1 = true;
    }
    if (!found_top1 || max_err > 1e-3f) {
        std::fprintf(stderr, "FAIL: HeadProxy packed candidates err=%.6f found_top1=%d\n", max_err, int(found_top1));
        return false;
    }

    std::printf("[PASS] ik2 HeadProxy %d-bit%s (K=%d, vocab=%d, k=%d, cap=%.1f): argmax=%d exact, max_err=%.2e, graph OK\n",
                bits, proxy.use_lut4 ? " LUT4" : "", K, vocab, k_cand, logit_cap, got_argmax, max_err);
    proxy.free();
    cudaFree(d_q8);
    cudaFree(d_q8d);
    cudaFree(d_x);
    cudaFree(d_argmax);
    cudaFree(d_cand_out);
    return true;
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::fprintf(stderr, "ik2_patch2_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreate(&stream));

    bool ok = true;
    ok = ok && test_served_arena_and_cold_prune(stream);
    ok = ok && test_head_proxy_q8p(2, 2048, 32768, 2048, 30.0f, stream);
    ok = ok && test_head_proxy_q8p(2, 3072, 32768, 4096, 30.0f, stream);
    ok = ok && test_head_proxy_q8p(2, 4096, 32768, 4096, 0.0f, stream);
    ok = ok && test_head_proxy_q8p(1, 3072, 32768, 2048, 30.0f, stream);

    CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
