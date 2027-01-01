#include "../src/qwen4/moe_route.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// Baseline generic kernels from gpu_engine.cu for exact parity and --bench comparison.
static __global__ void baseline_route_topk_batch_kernel(const float* __restrict__ logits, int n_experts, int k_used,
                                                        int* __restrict__ out_ids, float* __restrict__ out_weights) {
    const int m = blockIdx.x;
    const float* row_logits = logits + size_t(m) * n_experts;
    int* dst_ids = out_ids + size_t(m) * k_used;
    float* dst_w = out_weights + size_t(m) * k_used;

    __shared__ float s_val[256];
    __shared__ float s_top[8];
    const int tid = threadIdx.x;
    if (tid < 256) s_val[tid] = tid < n_experts ? row_logits[tid] : -INFINITY;
    __syncthreads();
    if (tid < n_experts) {
        const float mine = s_val[tid];
        int rank = 0;
        for (int e = 0; e < n_experts; ++e) {
            const float other = s_val[e];
            rank += other > mine || (other == mine && e < tid);
        }
        if (rank < k_used) {
            dst_ids[rank] = tid;
            s_top[rank] = mine;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float max_l = s_top[0];
        float vals[8];
        float sum = 0.0f;
        for (int slot = 0; slot < k_used; ++slot) {
            vals[slot] = expf(s_top[slot] - max_l);
            sum += vals[slot];
        }
        for (int slot = 0; slot < k_used; ++slot) dst_w[slot] = vals[slot] / sum;
    }
}

static __global__ void baseline_bucket_tokens_kernel(const int* __restrict__ exp_ids, const float* __restrict__ exp_w,
                                                     int M, int k_used, int n_experts,
                                                     int* __restrict__ exp_offsets,
                                                     int* __restrict__ bucket_tok,
                                                     float* __restrict__ bucket_w,
                                                     int* __restrict__ bucket_pos,
                                                     int* __restrict__ active_experts,
                                                     int* __restrict__ n_active_out) {
    __shared__ int counts[256];
    __shared__ int cursor[256];
    const int tid = threadIdx.x;
    if (tid < n_experts) counts[tid] = 0;
    __syncthreads();

    const int total = M * k_used;
    for (int i = tid; i < total; i += blockDim.x) atomicAdd(&counts[exp_ids[i]], 1);
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int n_act = 0;
        for (int e = 0; e < n_experts; ++e) {
            exp_offsets[e] = acc;
            cursor[e] = acc;
            if (counts[e] > 0) active_experts[n_act++] = e;
            acc += counts[e];
        }
        exp_offsets[n_experts] = acc;
        *n_active_out = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        const int e = exp_ids[i];
        const int dst = atomicAdd(&cursor[e], 1);
        bucket_tok[dst] = i / k_used;
        bucket_w[dst] = exp_w[i];
        bucket_pos[i] = dst;
    }
}

template <class T>
static std::vector<T> download(const T* p, int n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, size_t(n) * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

static void test_case(int tokens, bool tied = false, bool with_jobs = false, bool fused = false) {
    const int pairs = tokens * 8;
    const auto require = [&](bool ok, const char* message) {
        if (!ok) {
            std::fprintf(stderr, "qwen4_moe_route_test failed at tokens=%d tied=%d jobs=%d: %s\n",
                         tokens, int(tied), int(with_jobs), message);
            std::exit(1);
        }
    };
    std::mt19937 rng(tokens * 31 + (tied ? 7 : 0));
    std::uniform_real_distribution<float> sample(-8.0f, 8.0f);
    std::vector<float> logits(size_t(tokens) * 256);
    std::vector<int> expected(pairs), offsets(257, 0), active;
    for (int m = 0; m < tokens; ++m) {
        float* row = logits.data() + size_t(m) * 256;
        int order[256];
        for (int e = 0; e < 256; ++e) {
            order[e] = e;
            if (tied) row[e] = (e % 2) ? 0.0f : -0.0f;
            else if (m % 4 == 0) row[e] = float(rng() % 5);
            else if (m % 4 == 1) row[e] = (e / 8 == m % 32) ? 1.0f : -INFINITY;
            else if (m % 4 == 2) row[e] = (e == 255) ? std::nextafter(1.0f, 2.0f) : 1.0f;
            else row[e] = sample(rng);
        }
        std::stable_sort(order, order + 256, [&](int a, int b) { return row[a] > row[b]; });
        for (int i = 0; i < 8; ++i) {
            expected[m * 8 + i] = order[i];
            ++offsets[order[i] + 1];
        }
    }
    for (int e = 0; e < 256; ++e) {
        if (offsets[e + 1]) active.push_back(e);
        offsets[e + 1] += offsets[e];
    }

    constexpr int guard = 4 * 8;
    int *ids, *ref_ids, *off, *tok, *pos, *experts, *count;
    float *x, *w, *ref_w, *bucket_w;
    check(cudaMalloc(&x, logits.size() * sizeof(float)));
    check(cudaMemcpy(x, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&ids, size_t(pairs + guard) * sizeof(int)));
    check(cudaMalloc(&w, size_t(pairs + guard) * sizeof(float)));
    check(cudaMalloc(&ref_ids, size_t(pairs) * sizeof(int)));
    check(cudaMalloc(&ref_w, size_t(pairs) * sizeof(float)));
    check(cudaMalloc(&off, 257 * sizeof(int)));
    check(cudaMalloc(&experts, 256 * sizeof(int)));
    check(cudaMalloc(&count, sizeof(int)));
    check(cudaMalloc(&tok, size_t(pairs) * sizeof(int)));
    check(cudaMalloc(&pos, size_t(pairs) * sizeof(int)));
    check(cudaMalloc(&bucket_w, size_t(pairs) * sizeof(float)));

    check(cudaMemset(ids, 0xff, size_t(pairs + guard) * sizeof(int)));
    check(cudaMemset(w, 0xff, size_t(pairs + guard) * sizeof(float)));

    baseline_route_topk_batch_kernel<<<tokens, 256>>>(x, 256, 8, ref_ids, ref_w);
#ifdef STRATA_USE_HIP
    if (fused) {
        qwen4::moe_route_bucket8_kernel<<<1, qwen4::route_bucket_threads(tokens)>>>(x, ids, w, tokens, off, tok, bucket_w, pos, experts, count);
    } else
#endif
    qwen4::launch_moe_route8(x, ids, w, tokens, nullptr);
    check(cudaGetLastError());

    const auto got_ids = download(ids, pairs + guard);
    const auto got_w = download(w, pairs + guard);
    const auto base_ids = download(ref_ids, pairs);
    const auto base_w = download(ref_w, pairs);

    require(std::equal(expected.begin(), expected.end(), got_ids.begin()), "expert order vs CPU");
    require(std::equal(base_ids.begin(), base_ids.end(), got_ids.begin()), "expert order vs baseline");
    require(std::memcmp(base_w.data(), got_w.data(), size_t(pairs) * sizeof(float)) == 0, "bit-exact weights");
    for (int i = pairs; i < pairs + guard; ++i)
        require(got_ids[i] == -1 && std::isnan(got_w[i]), "write past final token");

    int4* jobs = nullptr;
    const int capacity = 256 + pairs / 64;
    if (with_jobs) {
        check(cudaMalloc(&jobs, size_t(capacity + 1) * sizeof(int4)));
        check(cudaMemset(jobs, 0xff, size_t(capacity + 1) * sizeof(int4)));
    }
    if (!fused) qwen4::launch_moe_bucket8(ids, w, tokens, off, tok, bucket_w, pos, experts, count, nullptr, jobs);
    check(cudaGetLastError());

    require(download(off, 257) == offsets, "expert offsets");
    require(download(count, 1)[0] == int(active.size()), "active count");
    require(download(experts, int(active.size())) == active, "active list");

    const auto slots = download(pos, pairs);
    const auto rows = download(tok, pairs);
    const auto values = download(bucket_w, pairs);
    std::vector<bool> seen(pairs, false);
    for (int i = 0; i < pairs; ++i) {
        const int e = got_ids[i], dst = slots[i];
        require(dst >= offsets[e] && dst < offsets[e + 1], "slot outside expert");
        require(!seen[dst] && rows[dst] == i / 8 && values[dst] == got_w[i], "slot mapping");
        seen[dst] = true;
    }
    if (jobs) {
        const auto plan = download(jobs, capacity + 1);
        int next = 0;
        for (int e = 0; e < 256; ++e) {
            for (int start = offsets[e]; start < offsets[e + 1]; start += 64) {
                require(next < capacity, "tile count");
                const int4 job = plan[next++];
                require(job.x == e && job.y == start && job.z == std::min(64, offsets[e + 1] - start),
                        "expert tile");
            }
        }
        require(next == capacity || plan[next].z == 0, "sentinel tile");
        require(plan[capacity].x == -1 && plan[capacity].z == -1, "write past job buffer");
        check(cudaFree(jobs));
    }

    for (auto p : {ids, ref_ids, off, tok, pos, experts, count}) check(cudaFree(p));
    for (auto p : {x, w, ref_w, bucket_w}) check(cudaFree(p));
}

static void benchmark() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s\n", prop.name);
    std::printf("%6s | %9s %9s %7s | %9s %9s %7s | %9s %9s %7s\n",
                "M", "route_old", "route_new", "speedup",
                "bkt_old", "bkt_new", "speedup",
                "tot_old", "tot_new", "speedup");

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-4.0f, 4.0f);
    constexpr int max_m = 2048;
    std::vector<float> logits(size_t(max_m) * 256);
    for (float& v : logits) v = sample(rng);

    float *x, *w, *bw;
    int *ids, *off, *tok, *pos, *act, *nact;
    check(cudaMalloc(&x, logits.size() * sizeof(float)));
    check(cudaMemcpy(x, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMalloc(&ids, size_t(max_m) * 8 * sizeof(int)));
    check(cudaMalloc(&w, size_t(max_m) * 8 * sizeof(float)));
    check(cudaMalloc(&bw, size_t(max_m) * 8 * sizeof(float)));
    check(cudaMalloc(&off, 257 * sizeof(int)));
    check(cudaMalloc(&tok, size_t(max_m) * 8 * sizeof(int)));
    check(cudaMalloc(&pos, size_t(max_m) * 8 * sizeof(int)));
    check(cudaMalloc(&act, 256 * sizeof(int)));
    check(cudaMalloc(&nact, sizeof(int)));

    cudaEvent_t t0, t1;
    check(cudaEventCreate(&t0));
    check(cudaEventCreate(&t1));

    auto time_us = [&](auto fn, int iters) {
        for (int i = 0; i < 20; ++i) fn();
        check(cudaDeviceSynchronize());
        check(cudaEventRecord(t0));
        for (int i = 0; i < iters; ++i) fn();
        check(cudaEventRecord(t1));
        check(cudaEventSynchronize(t1));
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, t0, t1));
        return (ms * 1000.0f) / float(iters);
    };

    for (int m : {1, 2, 4, 8, 16, 32, 64, 128, 512, 1024, 2048}) {
        const int iters = m <= 64 ? 2000 : 500;
        const float r_old = time_us([&] { baseline_route_topk_batch_kernel<<<m, 256>>>(x, 256, 8, ids, w); }, iters);
        const float r_new = time_us([&] { qwen4::launch_moe_route8(x, ids, w, m, nullptr); }, iters);
        const float b_old = time_us([&] {
            baseline_bucket_tokens_kernel<<<1, 256>>>(ids, w, m, 8, 256, off, tok, bw, pos, act, nact);
        }, iters);
        const float b_new = time_us([&] {
            qwen4::launch_moe_bucket8(ids, w, m, off, tok, bw, pos, act, nact, nullptr);
        }, iters);
        const float tot_old = r_old + b_old;
        const float tot_new = r_new + b_new;
        std::printf("%6d | %7.2fus %7.2fus %6.2fx | %7.2fus %7.2fus %6.2fx | %7.2fus %7.2fus %6.2fx\n",
                    m, r_old, r_new, r_old / r_new,
                    b_old, b_new, b_old / b_new,
                    tot_old, tot_new, tot_old / tot_new);
    }

    check(cudaEventDestroy(t0));
    check(cudaEventDestroy(t1));
    for (auto p : {ids, off, tok, pos, act, nact}) check(cudaFree(p));
    for (auto p : {x, w, bw}) check(cudaFree(p));
}

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int n : {1, 2, 3, 4, 5, 8, 16, 17, 31, 32, 33, 64, 127, 128, 129, 159, 160, 161, 511, 512, 1023, 1024, 1025, 2047, 2048})
        test_case(n, false, n >= 160);
    for (int n : {1, 4, 16, 32, 33, 2048}) test_case(n, true, false);
#ifdef STRATA_USE_HIP
    for (int n = 1; n <= 16; ++n)
        for (bool tied : {false, true}) test_case(n, tied, false, true);
#endif
    std::puts("qwen4 wave router and packed expert bucketing parity passed");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) benchmark();
    return 0;
}
