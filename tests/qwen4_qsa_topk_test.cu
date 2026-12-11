#include "../src/qwen4/qsa_topk.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace qwen4;

static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

// Helper: verify d_hist[0 .. M*4096) is completely zeroed after find_pivot_multi_kernel.
static bool verify_hist_zero(const uint32_t* d_hist, int M, const char* label) {
    std::vector<uint32_t> h(size_t(M) * 4096);
    check(cudaMemcpy(h.data(), d_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h.size(); ++i) {
        if (h[i] != 0u) {
            std::fprintf(stderr, "[%s] stale d_hist[%zu] = %u (expected 0)\n", label, i, h[i]);
            return false;
        }
    }
    return true;
}

// Helper: run histogram-based multi-token Top-K from pre-filled scores (builds 12-bit hist on host
// to test the selector kernels directly on pathological tie patterns) and compare bit-for-bit against
// qsa_topk_select_kernel.
static int test_selector_from_scores(const char* label,
                                     int M, int pos, int pool_size, int top_pools,
                                     const std::vector<float>& h_scores, int score_stride) {
    const int max_pools = (pos + M) / pool_size;
    const int selected_stride = (top_pools + 1) * pool_size;
    const int gt_stride = std::max(1, top_pools);
    const int eq_stride = std::max(1, max_pools + 2);

    // Build exact 12-bit histogram matching qsa_score_pools_*_hist_kernel (only for active rows).
    std::vector<uint32_t> h_hist(size_t(M) * 4096, 0u);
    for (int m = 0; m < M; ++m) {
        const int pools = (pos + m + 1) / pool_size;
        if (pools <= top_pools) continue;
        for (int p = 0; p < pools; ++p) {
            float f = h_scores[size_t(m) * score_stride + p];
            if (f == 0.0f) f = 0.0f;
            uint32_t bits = 0u;
            std::memcpy(&bits, &f, sizeof(bits));
            const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            h_hist[size_t(m) * 4096 + (ord >> 20)] += 1u;
        }
    }

    float* d_scores = nullptr;
    int* d_pos = nullptr;
    uint32_t *d_hist = nullptr, *d_pivot = nullptr, *d_eq_key = nullptr;
    int *d_gt_idx = nullptr, *d_eq_idx = nullptr;
    int *d_sel_ref = nullptr, *d_vis_ref = nullptr, *d_use_ref = nullptr;
    int *d_sel_got = nullptr, *d_vis_got = nullptr, *d_use_got = nullptr;

    check(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    check(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_pos, sizeof(int)));
    check(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));

    check(cudaMalloc(&d_hist, h_hist.size() * sizeof(uint32_t)));
    check(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_pivot, size_t(M) * 4 * sizeof(uint32_t)));
    check(cudaMalloc(&d_gt_idx, size_t(M) * gt_stride * sizeof(int)));
    check(cudaMalloc(&d_eq_idx, size_t(M) * eq_stride * sizeof(int)));
    check(cudaMalloc(&d_eq_key, size_t(M) * eq_stride * sizeof(uint32_t)));

    const size_t sel_elems = size_t(M) * selected_stride;
    check(cudaMalloc(&d_sel_ref, sel_elems * sizeof(int)));
    check(cudaMalloc(&d_vis_ref, size_t(M) * sizeof(int)));
    check(cudaMalloc(&d_use_ref, size_t(M) * sizeof(int)));
    check(cudaMalloc(&d_sel_got, sel_elems * sizeof(int)));
    check(cudaMalloc(&d_vis_got, size_t(M) * sizeof(int)));
    check(cudaMalloc(&d_use_got, size_t(M) * sizeof(int)));

    check(cudaMemset(d_sel_ref, 0xcd, sel_elems * sizeof(int)));
    check(cudaMemset(d_sel_got, 0xcd, sel_elems * sizeof(int)));

    // Reference baseline selector
    qsa_topk_select_kernel<<<M, 256>>>(
        d_scores, d_pos, 0, pool_size, top_pools,
        d_sel_ref, d_vis_ref, d_use_ref, score_stride, selected_stride);

    // Multi-token histogram selector
    qsa_topk_find_pivot_multi_kernel<<<M, 256>>>(
        d_hist, d_pivot, d_pos, pool_size, top_pools, d_vis_got, d_use_got);
    const int fgrid = std::clamp((max_pools + 255) / 256, 1, 48);
    qsa_topk_filter_multi_kernel<<<dim3(fgrid, M), 256>>>(
        d_scores, d_pivot, d_gt_idx, d_eq_idx, d_eq_key,
        d_pos, pool_size, top_pools, score_stride, gt_stride, eq_stride);
    qsa_topk_finalize_multi_kernel<<<M, 256>>>(
        d_pivot, d_gt_idx, d_eq_idx, d_eq_key,
        d_pos, pool_size, top_pools, gt_stride, eq_stride, selected_stride,
        d_sel_got, d_vis_got, d_use_got);
    check(cudaDeviceSynchronize());

    int rc = 0;
    if (!verify_hist_zero(d_hist, M, label)) rc = 1;

    std::vector<int> vis_ref(M), use_ref(M), vis_got(M), use_got(M);
    std::vector<int> sel_ref(sel_elems), sel_got(sel_elems);
    check(cudaMemcpy(vis_ref.data(), d_vis_ref, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(use_ref.data(), d_use_ref, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(vis_got.data(), d_vis_got, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(use_got.data(), d_use_got, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(sel_ref.data(), d_sel_ref, sel_elems * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(sel_got.data(), d_sel_got, sel_elems * sizeof(int), cudaMemcpyDeviceToHost));

    for (int m = 0; m < M && rc == 0; ++m) {
        if (vis_ref[m] != vis_got[m] || use_ref[m] != use_got[m]) {
            std::fprintf(stderr, "[%s] row %d meta mismatch: ref=(vis=%d,use=%d) got=(vis=%d,use=%d)\n",
                         label, m, vis_ref[m], use_ref[m], vis_got[m], use_got[m]);
            rc = 2;
            break;
        }
        if (use_ref[m]) {
            for (int i = 0; i < vis_ref[m]; ++i) {
                const int a = sel_ref[size_t(m) * selected_stride + i];
                const int b = sel_got[size_t(m) * selected_stride + i];
                if (a != b) {
                    std::fprintf(stderr, "[%s] row %d idx %d mismatch: ref=%d got=%d\n", label, m, i, a, b);
                    rc = 3;
                    break;
                }
            }
        }
    }

    cudaFree(d_scores);
    cudaFree(d_pos);
    cudaFree(d_hist);
    cudaFree(d_pivot);
    cudaFree(d_gt_idx);
    cudaFree(d_eq_idx);
    cudaFree(d_eq_key);
    cudaFree(d_sel_ref);
    cudaFree(d_vis_ref);
    cudaFree(d_use_ref);
    cudaFree(d_sel_got);
    cudaFree(d_vis_got);
    cudaFree(d_use_got);
    return rc;
}

// End-to-end GPU test of scorer + multi-token histogram Top-K vs qsa_score_pools_chunk_kernel + qsa_topk_select_kernel.
// Runs a sequence of positions on the SAME persistent d_hist buffer to verify zero stale state across crossings.
static int test_end_to_end_sequence(const char* label,
                                    int M, const std::vector<int>& positions,
                                    int pool_size, int top_pools,
                                    int index_heads, int dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    int max_pos = 0;
    for (int p : positions) max_pos = std::max(max_pos, p);
    const int max_pools = (max_pos + M) / pool_size;
    const int score_stride = std::max(1, max_pools + 2);
    const int selected_stride = (top_pools + 1) * pool_size;
    const int gt_stride = std::max(1, top_pools);
    const int eq_stride = std::max(1, max_pools + 2);

    std::vector<float> h_iq(size_t(M) * index_heads * dim);
    for (float& v : h_iq) v = dist(rng);
    std::vector<__half> h_pk(size_t(max_pools) * dim);
    for (__half& v : h_pk) v = __float2half(dist(rng));

    float* d_iq = nullptr;
    __half* d_pk = nullptr;
    float *d_sc_ref = nullptr, *d_sc_got = nullptr;
    int* d_pos = nullptr;
    uint32_t *d_hist = nullptr, *d_pivot = nullptr, *d_eq_key = nullptr;
    int *d_gt_idx = nullptr, *d_eq_idx = nullptr;
    int *d_sel_ref = nullptr, *d_vis_ref = nullptr, *d_use_ref = nullptr;
    int *d_sel_got = nullptr, *d_vis_got = nullptr, *d_use_got = nullptr;

    check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
    check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_pk, h_pk.size() * sizeof(__half)));
    check(cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(__half), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_sc_ref, size_t(M) * score_stride * sizeof(float)));
    check(cudaMalloc(&d_sc_got, size_t(M) * score_stride * sizeof(float)));
    check(cudaMalloc(&d_pos, sizeof(int)));

    // Persistent histogram buffer zeroed once at startup (just like Engine::init).
    check(cudaMalloc(&d_hist, size_t(M) * 4096 * sizeof(uint32_t)));
    check(cudaMemset(d_hist, 0, size_t(M) * 4096 * sizeof(uint32_t)));
    check(cudaMalloc(&d_pivot, size_t(M) * 4 * sizeof(uint32_t)));
    check(cudaMalloc(&d_gt_idx, size_t(M) * gt_stride * sizeof(int)));
    check(cudaMalloc(&d_eq_idx, size_t(M) * eq_stride * sizeof(int)));
    check(cudaMalloc(&d_eq_key, size_t(M) * eq_stride * sizeof(uint32_t)));

    const size_t sel_elems = size_t(M) * selected_stride;
    check(cudaMalloc(&d_sel_ref, sel_elems * sizeof(int)));
    check(cudaMalloc(&d_vis_ref, size_t(M) * sizeof(int)));
    check(cudaMalloc(&d_use_ref, size_t(M) * sizeof(int)));
    check(cudaMalloc(&d_sel_got, sel_elems * sizeof(int)));
    check(cudaMalloc(&d_vis_got, size_t(M) * sizeof(int)));
    check(cudaMalloc(&d_use_got, size_t(M) * sizeof(int)));

    int rc = 0;
    for (int pos : positions) {
        check(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemset(d_sc_ref, 0, size_t(M) * score_stride * sizeof(float)));
        check(cudaMemset(d_sc_got, 0, size_t(M) * score_stride * sizeof(float)));
        check(cudaMemset(d_sel_ref, 0xcd, sel_elems * sizeof(int)));
        check(cudaMemset(d_sel_got, 0xcd, sel_elems * sizeof(int)));

        const int pools_hi = (pos + M) / pool_size;
        // Baseline
        qsa_score_pools_chunk_kernel<<<dim3(std::clamp(pools_hi / 64, 1, 48), M), dim3(32, 4)>>>(
            d_iq, d_pk, d_sc_ref, d_pos, pool_size, top_pools, index_heads, dim, score_stride);
        qsa_topk_select_kernel<<<M, 256>>>(
            d_sc_ref, d_pos, 0, pool_size, top_pools,
            d_sel_ref, d_vis_ref, d_use_ref, score_stride, selected_stride);

        // Candidate
        if (M == 2) {
            qsa_score_pools_multi2_hist_kernel<<<std::clamp(pools_hi / 32, 1, 96), dim3(32, 8)>>>(
                d_iq, d_pk, d_sc_got, d_pos, pool_size, top_pools, index_heads, dim, score_stride, d_hist);
        } else {
            qsa_score_pools_chunk_hist_kernel<<<dim3(std::clamp(pools_hi / 64, 1, 48), M), dim3(32, 4)>>>(
                d_iq, d_pk, d_sc_got, d_pos, pool_size, top_pools, index_heads, dim, score_stride, d_hist);
        }
        qsa_topk_find_pivot_multi_kernel<<<M, 256>>>(
            d_hist, d_pivot, d_pos, pool_size, top_pools, d_vis_got, d_use_got);
        qsa_topk_filter_multi_kernel<<<dim3(std::clamp((pools_hi + 255) / 256, 1, 48), M), 256>>>(
            d_sc_got, d_pivot, d_gt_idx, d_eq_idx, d_eq_key,
            d_pos, pool_size, top_pools, score_stride, gt_stride, eq_stride);
        qsa_topk_finalize_multi_kernel<<<M, 256>>>(
            d_pivot, d_gt_idx, d_eq_idx, d_eq_key,
            d_pos, pool_size, top_pools, gt_stride, eq_stride, selected_stride,
            d_sel_got, d_vis_got, d_use_got);
        check(cudaDeviceSynchronize());

        if (!verify_hist_zero(d_hist, M, label)) {
            rc = 10;
            break;
        }

        std::vector<float> sc_ref(size_t(M) * score_stride), sc_got(size_t(M) * score_stride);
        std::vector<int> vis_ref(M), use_ref(M), vis_got(M), use_got(M);
        std::vector<int> sel_ref(sel_elems), sel_got(sel_elems);
        check(cudaMemcpy(sc_ref.data(), d_sc_ref, sc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sc_got.data(), d_sc_got, sc_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(vis_ref.data(), d_vis_ref, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(use_ref.data(), d_use_ref, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(vis_got.data(), d_vis_got, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(use_got.data(), d_use_got, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sel_ref.data(), d_sel_ref, sel_elems * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sel_got.data(), d_sel_got, sel_elems * sizeof(int), cudaMemcpyDeviceToHost));

        for (int m = 0; m < M && rc == 0; ++m) {
            const int pools = (pos + m + 1) / pool_size;
            if (pools > top_pools) {
                for (int p = 0; p < pools; ++p) {
                    const float a = sc_ref[size_t(m) * score_stride + p];
                    const float b = sc_got[size_t(m) * score_stride + p];
                    if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                        std::fprintf(stderr, "[%s] pos=%d row=%d pool=%d score bit mismatch: ref=%.9g got=%.9g\n",
                                     label, pos, m, p, a, b);
                        rc = 11;
                        break;
                    }
                }
            }
            if (vis_ref[m] != vis_got[m] || use_ref[m] != use_got[m]) {
                std::fprintf(stderr, "[%s] pos=%d row=%d meta mismatch: ref=(%d,%d) got=(%d,%d)\n",
                             label, pos, m, vis_ref[m], use_ref[m], vis_got[m], use_got[m]);
                rc = 12;
                break;
            }
            if (use_ref[m]) {
                for (int i = 0; i < vis_ref[m]; ++i) {
                    const int a = sel_ref[size_t(m) * selected_stride + i];
                    const int b = sel_got[size_t(m) * selected_stride + i];
                    if (a != b) {
                        std::fprintf(stderr, "[%s] pos=%d row=%d sel[%d] mismatch: ref=%d got=%d\n",
                                     label, pos, m, i, a, b);
                        rc = 13;
                        break;
                    }
                }
            }
        }
        if (rc != 0) break;
    }

    cudaFree(d_iq);
    cudaFree(d_pk);
    cudaFree(d_sc_ref);
    cudaFree(d_sc_got);
    cudaFree(d_pos);
    cudaFree(d_hist);
    cudaFree(d_pivot);
    cudaFree(d_gt_idx);
    cudaFree(d_eq_idx);
    cudaFree(d_eq_key);
    cudaFree(d_sel_ref);
    cudaFree(d_vis_ref);
    cudaFree(d_use_ref);
    cudaFree(d_sel_got);
    cudaFree(d_vis_got);
    cudaFree(d_use_got);
    return rc;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;

    // 1. M=2 crossing pools = top_pools -> top_pools + 1 between row 0 (inactive) and row 1 (active),
    //    plus preceding both-inactive step and succeeding both-active step on the same persistent d_hist.
    //    pool_size=16, top_pools=128:
    //      pos=2046 -> pools0=127 (inactive), pools1=128 (inactive)
    //      pos=2062 -> pools0=128 (inactive), pools1=129 (active!)  <-- exact crossing
    //      pos=2063 -> pools0=129 (active),   pools1=129 (active)   <-- verifies clean d_hist reuse
    //      pos=100000 -> pools0=6250, pools1=6250 (100K scale, non-zero tail)
    if (int rc = test_end_to_end_sequence("m2_crossing_and_100k", 2, {2046, 2062, 2063, 100000},
                                          16, 128, 4, 128, 2026)) {
        return rc;
    }

    // 2. M=4 crossing (rows 0,1 inactive; rows 2,3 active) for both fast (dim=128,h=4) and generic (dim=64,h=2).
    if (int rc = test_end_to_end_sequence("m4_crossing_fast", 4, {2060, 2062, 4096}, 16, 128, 4, 128, 3031)) {
        return rc;
    }
    if (int rc = test_end_to_end_sequence("m4_crossing_generic", 4, {1036, 1038, 4096}, 16, 64, 2, 64, 4042)) {
        return rc;
    }

    // 3. Pathological threshold tie-breaking tests (exact indices must match qsa_topk_select_kernel):
    // 3a. All scores equal 0.0f (smallest pool indices 0..top_pools-1 must win).
    {
        const int M = 2, pool_size = 16, top_pools = 128, pos = 100000;
        const int stride = (pos + M) / pool_size;
        std::vector<float> scores(size_t(M) * stride, 0.0f);
        // Mix -0.0f and +0.0f across pools to verify canonicalization.
        for (size_t i = 0; i < scores.size(); i += 3) scores[i] = -0.0f;
        if (int rc = test_selector_from_scores("tie_all_zero_signed", M, pos, pool_size, top_pools, scores, stride)) {
            return rc;
        }
    }

    // 3b. Partial exact ties straddling threshold (50 strictly above, 300 tied at threshold, rest below),
    //     both M=2 with top_pools=128 and M=2 with non-power-of-two top_pools=37, plus M=2 boundary crossing with ties.
    for (int top_pools : {128, 37}) {
        const int M = 2, pool_size = 16, pos = 100000;
        const int stride = (pos + M) / pool_size;
        std::vector<float> scores(size_t(M) * stride, 1.0f);
        std::mt19937 rng(7000 + top_pools);
        for (int m = 0; m < M; ++m) {
            const int pools = (pos + m + 1) / pool_size;
            std::vector<int> perm(pools);
            for (int p = 0; p < pools; ++p) perm[p] = p;
            std::shuffle(perm.begin(), perm.end(), rng);
            const int n_gt = top_pools / 3;
            const int n_tie = top_pools * 3;
            for (int i = 0; i < n_gt; ++i) scores[size_t(m) * stride + perm[i]] = 10.0f + 0.01f * i;
            for (int i = n_gt; i < n_gt + n_tie; ++i) scores[size_t(m) * stride + perm[i]] = 5.25f;
            for (int i = n_gt + n_tie; i < pools; ++i) scores[size_t(m) * stride + perm[i]] = 0.5f;
        }
        if (int rc = test_selector_from_scores("tie_straddle", M, pos, pool_size, top_pools, scores, stride)) {
            return rc;
        }
    }

    // 3c. M=2 crossing pools0=top_pools -> pools1=top_pools+1 with threshold tie on row 1.
    {
        const int M = 2, pool_size = 16, top_pools = 128, pos = 2062;
        const int stride = (pos + M) / pool_size; // 129
        std::vector<float> scores(size_t(M) * stride, 3.5f);
        // Row 1 has 129 pools: 100 strictly above, 29 tied at 3.5f -> must take 28 lowest-index tied pools.
        for (int p = 0; p < 100; ++p) scores[stride + p] = 9.0f;
        if (int rc = test_selector_from_scores("crossing_with_tie", M, pos, pool_size, top_pools, scores, stride)) {
            return rc;
        }
    }

    // 3d. 12-bit top-bucket collisions with distinct lower 20-bit mantissas + exact inner ties.
    {
        const int M = 2, pool_size = 16, top_pools = 128, pos = 65536;
        const int stride = (pos + M) / pool_size;
        std::vector<float> scores(size_t(M) * stride);
        std::mt19937 rng(9090);
        // Base float 4.0f (0x40800000): values in [4.0f, 4.0f + eps) all share top-12 bits (0x408)!
        uint32_t base_bits = 0x40800000u;
        for (int m = 0; m < M; ++m) {
            const int pools = (pos + m + 1) / pool_size;
            for (int p = 0; p < pools; ++p) {
                // Cluster into 32 distinct mantissa values inside the SAME 12-bit bucket so ties are guaranteed.
                uint32_t bits = base_bits | ((rng() % 32u) << 12);
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(v));
                scores[size_t(m) * stride + p] = v;
            }
        }
        if (int rc = test_selector_from_scores("tie_same_12bit_bucket", M, pos, pool_size, top_pools, scores, stride)) {
            return rc;
        }
    }

    // 3e. Large top_pools = 300 (exercises n_pow2 = 512 > 256 bitonic fallback branch).
    {
        const int M = 2, pool_size = 16, top_pools = 300, pos = 16384;
        const int stride = (pos + M) / pool_size;
        std::vector<float> scores(size_t(M) * stride);
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> d(0, 15);
        for (float& s : scores) s = float(d(rng));
        if (int rc = test_selector_from_scores("large_top_pools_300", M, pos, pool_size, top_pools, scores, stride)) {
            return rc;
        }
    }

    std::puts("qsa_topk multi-token crossing, tie-breaking, mantissa-collision and 100K parity tests passed");
    return 0;
}
