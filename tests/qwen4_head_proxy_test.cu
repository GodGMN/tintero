#include "../src/qwen4/head_proxy.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace qwen4;

static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

__global__ void exact_f32_candidates_kernel(const float* __restrict__ w,
                                            const float* __restrict__ x,
                                            const int* __restrict__ cand_ids,
                                            const uint32_t* __restrict__ aux,
                                            int k_cap, int K,
                                            float* __restrict__ cand_scores) {
    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int n_cand = min(static_cast<int>(aux[head_proxy_detail::kAuxOutCount]), k_cap);
    if (idx >= n_cand) return;
    const int row = cand_ids[idx];
    const float* wr = w + size_t(row) * K;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += 32) sum = fmaf(wr[i], x[i], sum);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (threadIdx.x == 0) cand_scores[idx] = sum;
}

#ifdef STRATA_USE_HIP
// Compare all scores and range metadata before histogram selection. Distinct
// query scales, including a zero row, catch cross-slot normalization mistakes.
template <int N>
static int test_group_screen(const HeadProxy& proxy, const float* queries) {
    using namespace head_proxy_detail;
    constexpr int width = 2048;
    constexpr size_t smem = (width / 32) * 10 * sizeof(uint32_t);
    const int vocab = proxy.vocab;
    float* scores;
    uint32_t* aux;
    check(cudaMalloc(&scores, N * vocab * sizeof(float)));
    check(cudaMalloc(&aux, N * kAuxInts * sizeof(uint32_t)));
    uint32_t* hist;
    check(cudaMalloc(&hist, N * kHistBins * sizeof(uint32_t)));
    check(cudaMemset(hist, 0xff, N * kHistBins * sizeof(uint32_t)));
    proxy_reset_aux_kernel<<<N, 256>>>(aux, hist);
    std::vector<uint32_t> bins(N * kHistBins);
    check(cudaMemcpy(bins.data(), hist, bins.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    check(cudaFree(hist));
    if (std::any_of(bins.begin(), bins.end(), [](uint32_t x) { return x != 0; })) return 22;
    proxy_gemv_dp4a_kernel<1, N><<<157, 256, N * smem>>>(
        proxy.d_codes, proxy.d_scales, nullptr, queries, scores, aux, width, vocab);
    std::vector<float> ref(vocab), got(vocab);
    uint32_t range[kAuxInts], expected[kAuxInts];
    int rc = 0;
    for (int i = 0; i < N; ++i) {
        proxy_reset_aux_kernel<<<1, 256>>>(proxy.d_aux, proxy.d_hist);
        proxy_gemv_dp4a_kernel<1><<<157, 256, smem>>>(
            proxy.d_codes, proxy.d_scales, nullptr, queries + i * width,
            proxy.d_proxy_scores, proxy.d_aux, width, vocab);
        check(cudaMemcpy(ref.data(), proxy.d_proxy_scores, vocab * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), scores + i * vocab, vocab * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(range, aux + i * kAuxInts, sizeof(range), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(expected, proxy.d_aux, sizeof(expected), cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), got.data(), vocab * sizeof(float)) ||
            range[kAuxMaxOrd] != expected[kAuxMaxOrd] || range[kAuxMinOrd] != expected[kAuxMinOrd] ||
            range[kAuxNonFinite] != expected[kAuxNonFinite]) {
            std::fprintf(stderr, "grouped MTP screen mismatch N=%d row=%d\n", N, i);
            rc = 21;
            break;
        }
    }
    check(cudaFree(aux));
    check(cudaFree(scores));
    return rc;
}
#endif

static int test_proxy_case(int bits, int vocab, int width, int k_cand, int n_queries, double min_top20_recall) {
    std::mt19937 rng(bits * 1000 + vocab + width);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> h_w(size_t(vocab) * width);
    for (float& v : h_w) v = dist(rng);

    float* d_w = nullptr;
    float* d_x = nullptr;
    int* d_arg = nullptr;
    uint64_t* d_keys0 = nullptr;
    uint64_t* d_keys1 = nullptr;
    RankedLogit* d_ranked = nullptr;
    check(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    check(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&d_x, size_t(width) * sizeof(float)));
    check(cudaMalloc(&d_arg, sizeof(int)));
    const size_t scratch = top20_scratch_bytes(1, k_cand);
    check(cudaMalloc(&d_keys0, scratch));
    check(cudaMalloc(&d_keys1, scratch));
    check(cudaMalloc(&d_ranked, shortlist * sizeof(RankedLogit)));

    HeadProxy proxy;
    proxy.init(bits, width, vocab, k_cand, nullptr, [&](int r0, int rn, float* d_tmp, cudaStream_t s) {
        check(cudaMemcpyAsync(d_tmp, d_w + size_t(r0) * width, size_t(rn) * width * sizeof(float),
                              cudaMemcpyDeviceToDevice, s));
    });
    if (!proxy.ready()) return 10;

#ifdef STRATA_USE_HIP
    if (proxy.use_dp4a && bits == 1 && width == 2048) {
        // Use the first four weight rows as independent inputs for the screen.
        std::vector<float> queries(h_w.begin(), h_w.begin() + 4 * width);
        for (int j = 0; j < 4 * width; ++j) queries[j] *= (j / width);
        float* d_queries;
        check(cudaMalloc(&d_queries, queries.size() * sizeof(float)));
        check(cudaMemcpy(d_queries, queries.data(), queries.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc = test_group_screen<2>(proxy, d_queries) || test_group_screen<3>(proxy, d_queries) ||
                       test_group_screen<4>(proxy, d_queries);
        check(cudaFree(d_queries));
        if (rc) return 21;
    }
#endif
    int top1_hits = 0;
    int top20_hits = 0;
    const int check_top = std::min(shortlist, vocab);

    for (int q = 0; q < n_queries; ++q) {
        std::vector<float> h_x(width);
        // Mix Gaussian query with a signal aligned to a chosen row so realistic peaks exist.
        const int signal_row = static_cast<int>(rng() % vocab);
        for (int j = 0; j < width; ++j) {
            h_x[j] = dist(rng) + 0.35f * h_w[size_t(signal_row) * width + j];
        }
        check(cudaMemcpy(d_x, h_x.data(), size_t(width) * sizeof(float), cudaMemcpyHostToDevice));

        // Exact reference on CPU
        std::vector<std::pair<float, int>> exact(vocab);
        for (int r = 0; r < vocab; ++r) {
            double s = 0.0;
            const float* wr = h_w.data() + size_t(r) * width;
            for (int j = 0; j < width; ++j) s += double(wr[j]) * double(h_x[j]);
            exact[r] = {static_cast<float>(s), r};
        }
        std::partial_sort(exact.begin(), exact.begin() + check_top, exact.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });

        proxy.shortlist_candidates(d_x, nullptr);
        exact_f32_candidates_kernel<<<(proxy.k_cand + 3) / 4, dim3(32, 4)>>>(
            d_w, d_x, proxy.d_cand_ids, proxy.d_aux, proxy.k_cand, width, proxy.d_cand_scores);
        proxy.argmax_candidates(d_arg, nullptr);
        proxy.top20_candidates(d_keys0, d_keys1, d_ranked, nullptr);

        int got_arg = -1;
        std::vector<RankedLogit> got_top(shortlist);
        check(cudaMemcpy(&got_arg, d_arg, sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_top.data(), d_ranked, shortlist * sizeof(RankedLogit), cudaMemcpyDeviceToHost));

        if (got_arg != got_top[0].id) {
            std::fprintf(stderr, "argmax (%d) != top20[0] (%d)\n", got_arg, got_top[0].id);
            return 20;
        }
        if (got_arg == exact[0].second) ++top1_hits;
        for (int i = 0; i < check_top; ++i) {
            for (int j = 0; j < check_top; ++j) {
                if (got_top[j].id == exact[i].second) {
                    ++top20_hits;
                    break;
                }
            }
        }
    }

    // Verify non-finite activation triggers invalid sentinel (-1).
    std::vector<float> bad_x(width, 0.0f);
    bad_x[7] = NAN;
    check(cudaMemcpy(d_x, bad_x.data(), size_t(width) * sizeof(float), cudaMemcpyHostToDevice));
    proxy.shortlist_candidates(d_x, nullptr);
    exact_f32_candidates_kernel<<<(proxy.k_cand + 3) / 4, dim3(32, 4)>>>(
        d_w, d_x, proxy.d_cand_ids, proxy.d_aux, proxy.k_cand, width, proxy.d_cand_scores);
    proxy.top20_candidates(d_keys0, d_keys1, d_ranked, nullptr);
    std::vector<RankedLogit> bad_top(shortlist);
    check(cudaMemcpy(bad_top.data(), d_ranked, shortlist * sizeof(RankedLogit), cudaMemcpyDeviceToHost));
    if (vocab > k_cand && bad_top[0].id != -1) {
        std::fprintf(stderr, "expected -1 sentinel on NaN input, got %d\n", bad_top[0].id);
        return 30;
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_arg);
    cudaFree(d_keys0);
    cudaFree(d_keys1);
    cudaFree(d_ranked);

    const double top1_rate = double(top1_hits) / double(n_queries);
    const double top20_rate = double(top20_hits) / double(n_queries * check_top);
    std::printf("head_proxy %d-bit (vocab=%d, width=%d, k=%d): top1=%.1f%%, top20=%.1f%%\n",
                bits, vocab, width, k_cand, 100.0 * top1_rate, 100.0 * top20_rate);
    if (top1_rate < 1.0) return 40;
    if (top20_rate < min_top20_recall) return 41;
    return 0;
}

static int test_find_cut_parallel_parity() {
    std::mt19937 rng(2026);
    uint32_t* d_hist = nullptr;
    uint32_t* d_aux_ref = nullptr;
    uint32_t* d_aux_got = nullptr;
    check(cudaMalloc(&d_hist, head_proxy_detail::kHistBins * sizeof(uint32_t)));
    check(cudaMalloc(&d_aux_ref, head_proxy_detail::kAuxInts * sizeof(uint32_t)));
    check(cudaMalloc(&d_aux_got, head_proxy_detail::kAuxInts * sizeof(uint32_t)));
    std::vector<uint32_t> h_hist(head_proxy_detail::kHistBins);
    uint32_t ref_aux[head_proxy_detail::kAuxInts], got_aux[head_proxy_detail::kAuxInts];
    const int ks[] = {1, 64, 512, 2048, 4096, 248320};
    for (int trial = 0; trial < 12; ++trial) {
        std::fill(h_hist.begin(), h_hist.end(), 0u);
        if (trial == 0) {
            h_hist[head_proxy_detail::kHistBins - 1] = 5000;
        } else if (trial == 1) {
            h_hist[0] = 5000;
        } else if (trial == 2) {
            h_hist[512] = 100; // total < k_cand edge case
        } else {
            for (int b = 0; b < head_proxy_detail::kHistBins; ++b) {
                h_hist[b] = (rng() % 5 == 0) ? (rng() % 400) : 0u;
            }
        }
        check(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        for (int k : ks) {
            check(cudaMemset(d_aux_ref, 0, sizeof(ref_aux)));
            check(cudaMemset(d_aux_got, 0, sizeof(got_aux)));
            head_proxy_detail::proxy_find_cut_kernel<<<1, 1>>>(d_hist, d_aux_ref, k);
            head_proxy_detail::proxy_find_cut_parallel_kernel<<<1, 256>>>(d_hist, d_aux_got, k);
            check(cudaMemcpy(ref_aux, d_aux_ref, sizeof(ref_aux), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(got_aux, d_aux_got, sizeof(got_aux), cudaMemcpyDeviceToHost));
            if (ref_aux[head_proxy_detail::kAuxCutBin] != got_aux[head_proxy_detail::kAuxCutBin] ||
                ref_aux[head_proxy_detail::kAuxEqBudget] != got_aux[head_proxy_detail::kAuxEqBudget]) {
                std::fprintf(stderr, "find_cut_parallel mismatch trial=%d k=%d ref=(%u,%u) got=(%u,%u)\n",
                             trial, k,
                             ref_aux[head_proxy_detail::kAuxCutBin], ref_aux[head_proxy_detail::kAuxEqBudget],
                             got_aux[head_proxy_detail::kAuxCutBin], got_aux[head_proxy_detail::kAuxEqBudget]);
                return 50;
            }
        }
    }
    cudaFree(d_hist);
    cudaFree(d_aux_ref);
    cudaFree(d_aux_got);
    std::puts("head_proxy parallel find_cut bit-exact parity passed");
    return 0;
}

// Replaying a captured screen must pick up both a replaced FIFO entry and a
// shorter live length. A stale high-scoring tail would win the last query.
static int test_mapped_screen(bool smem) {
    constexpr int width = 256, fixed = 127, capacity = 130, full = 512, k = 64;
    std::vector<int> ids(fixed);
    std::iota(ids.begin(), ids.end(), 180);
    std::reverse(ids.begin(), ids.end());
    std::vector<float> weights(full * width, 0.125f);
    const int best = ids[37];
    std::fill_n(weights.data() + best * width, width, 2.0f);
    std::fill_n(weights.data() + 499 * width, width, 4.0f);
    std::fill_n(weights.data() + 17 * width, width, 8.0f);

    cudaStream_t s = nullptr;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    float *d_full = nullptr, *d_row = nullptr;
    int* d_best = nullptr;
    check(cudaMalloc(&d_full, weights.size() * sizeof(float)));
    check(cudaMalloc(&d_row, width * sizeof(float)));
    check(cudaMalloc(&d_best, sizeof(int)));
    check(cudaMemcpyAsync(d_full, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    HeadProxy proxy;
    proxy.init(1, width, capacity, k, s, [&](int first, int count, float* dst, cudaStream_t stream) {
        for (int i = 0; i < count; ++i)
            check(cudaMemcpyAsync(dst + i * width, d_full + ids[first+i] * width, width * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
    }, ids.data(), fixed);
    if (smem) proxy.use_dp4a = false;
    const auto* x = d_full + best * width;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    proxy.shortlist_candidates(x, s);
    exact_f32_candidates_kernel<<<(k + 3) / 4, dim3(32, 4), 0, s>>>(
        d_full, x, proxy.d_cand_ids, proxy.d_aux, k, width, proxy.d_cand_scores);
    proxy.argmax_candidates(d_best, s);
    check(cudaStreamEndCapture(s, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphDestroy(graph));
    for (int tail : {-1, 499, 17, -1}) {
        if (tail >= 0) {
            check(cudaMemcpyAsync(proxy.d_row_ids + fixed, &tail, sizeof(int), cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(d_row, d_full + tail * width, width * sizeof(float), cudaMemcpyDeviceToDevice, s));
            head_proxy_detail::build_proxy_kernel<1><<<dim3(width / 32, 1), 32, 0, s>>>(
                d_row, proxy.d_codes, proxy.d_scales, width, fixed, 1);
        }
        const int rows = fixed + (tail >= 0);
        check(cudaMemcpyAsync(proxy.d_row_ids + capacity, &rows, sizeof(int), cudaMemcpyHostToDevice, s));
        check(cudaGraphLaunch(exec, s));
        int got = -1;
        check(cudaMemcpyAsync(&got, d_best, sizeof(int), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        if (got != (tail >= 0 ? tail : best)) {
            std::fprintf(stderr, "mapped proxy mismatch: tail=%d, got=%d\n", tail, got);
            return 60;
        }
    }
    check(cudaGraphExecDestroy(exec));
    cudaFree(d_full);
    cudaFree(d_row);
    cudaFree(d_best);
    check(cudaStreamDestroy(s));
    std::printf("mapped proxy (%s) graph replay and FIFO reset passed\n", proxy.use_dp4a ? "dp4a" : "smem");
    return 0;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    if (int rc = test_find_cut_parallel_parity()) return rc;
    if (int rc = test_mapped_screen(false)) return rc;
    if (int rc = test_mapped_screen(true)) return rc;
    if (int rc = test_proxy_case(1, 256, 256, 256, 4, 1.0)) return rc;
    if (int rc = test_proxy_case(1, 32768, 512, 2048, 8, 0.90)) return rc;
    if (int rc = test_proxy_case(1, 32768, 2048, 2048, 4, 0.90)) return rc;
    if (int rc = test_proxy_case(2, 65536, 512, 4096, 8, 0.95)) return rc;
    std::puts("head_proxy 1-bit and 2-bit shortlist + exact rescore tests passed");
    return 0;
}
