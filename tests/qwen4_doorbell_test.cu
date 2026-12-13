#include "../src/qwen4/doorbell.cuh"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace qwen4;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) throw std::runtime_error(#expr);                                                        \
    } while (0)

struct Storage {
    int ids[kMaxMoePlanSlots], rows[512], hits[kMaxMoePlanSlots], logged[kMaxMoePlanSlots];
    MoeLayerPlan plan;
    DoorbellLayerSlot db;
    uint32_t seq;
};

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    Storage* p = nullptr;
    CHECK(cudaMallocManaged(&p, sizeof(Storage)) == cudaSuccess);
    std::mt19937 rng(31);
    std::vector<int> v(256);
    int tests = 0;
    // All misses, all hits, mixed traffic, identical routes, then a small hot set.
    for (int k : {1, 2, 4, 7, 8, 16})
        for (int m = 1; m <= kMaxVerifyTokens; ++m)
            for (int mode = 0; mode < 5; mode++) {
                const int n = k * m;
                std::fill(p->rows, p->rows + 512, -1);
                p->seq = 123;
                p->db.gpu_seq = 0;
                for (int i = 0; i < 256; ++i) {
                    v[i] = i;
                    if (mode == 1 || (mode > 1 && i % 3)) p->rows[i] = 256 - i;
                }
                std::vector<int> hit, miss;
                std::vector<int> slots[256];
                for (int t = 0; t < m; ++t) {
                    std::shuffle(v.begin(), v.begin() + (mode == 3 ? k : mode == 4 ? 25 : 256), rng);
                    for (int j = 0; j < k; ++j) {
                        int e = p->ids[t * k + j] = v[j];
                        if (slots[e].empty()) (p->rows[e] < 0 ? miss : hit).push_back(e);
                        slots[e].push_back(t * k + j);
                    }
                }
                moe_plan_hits_doorbell_kernel<<<1, doorbell_threads(n)>>>(p->ids, p->rows, p->hits, p->logged,
                                                                          &p->plan, &p->db, &p->seq, n);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                auto& pl = p->plan;
                CHECK(pl.n_unique_hits == hit.size() && pl.n_misses == miss.size() &&
                      pl.n_unique_misses == 0);
                CHECK(p->db.gpu_seq == (miss.empty() ? 0 : 123));
                for (int j = 0; j < n; ++j)
                    CHECK(p->hits[j] == p->rows[p->ids[j]] && p->logged[j] == p->ids[j] &&
                          (miss.empty() || p->db.all_experts[j] == p->ids[j]));
                for (int i = 0; i < hit.size(); ++i) {
                    int e = hit[i];
                    CHECK(pl.u_hit_row[i] == p->rows[e] && pl.u_hit_count[i] == slots[e].size());
                    for (int j = 0; j < slots[e].size(); ++j)
                        CHECK(pl.u_hit_slots[i * kMaxVerifyTokens + j] == slots[e][j]);
                }
                if (!miss.empty()) CHECK(p->db.all_count == n && p->db.n_misses == miss.size());
                p->db.n_updates = 0;
                for (int i = 0; i < miss.size(); ++i) {
                    int e = miss[i];
                    CHECK(p->db.miss_experts[i] == e);
                    p->db.miss_rows[i] = 300 + i;
                    // Every third reply uses a transient row outside the resident map.
                    if (i % 3 != 1) {
                        p->rows[256 + e] = 300 + i;
                        p->db.updates[p->db.n_updates++] = make_int2(256 + e, -1);
                        p->db.updates[p->db.n_updates++] = make_int2(e, 300 + i);
                    }
                }
                if (mode == 0) {
                    p->db.host_done = kDoorbellError;
                    moe_wait_miss_doorbell_kernel<<<1, 32>>>(p->rows, &p->plan, &p->db, &p->seq);
                    CHECK(cudaDeviceSynchronize() == cudaSuccess);
                    CHECK(pl.n_unique_misses == 0);
                    for (int e : miss) CHECK(p->rows[e] == -1);
                }
                p->db.host_done = 123;
                moe_wait_miss_doorbell_kernel<<<1, 32>>>(p->rows, &p->plan, &p->db, &p->seq);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(pl.n_unique_misses == miss.size());
                for (int i = 0; i < miss.size(); ++i) {
                    int e = miss[i];
                    CHECK(pl.u_miss_row[i] == 300 + i && pl.u_miss_count[i] == slots[e].size());
                    CHECK(p->rows[e] == (i % 3 == 1 ? -1 : 300 + i));
                    CHECK(p->rows[256 + e] == -1);
                    for (int j = 0; j < slots[e].size(); ++j)
                        CHECK(pl.u_miss_slots[i * kMaxVerifyTokens + j] == slots[e][j]);
                }
                ++tests;
            }
    printf("PASS %d routing cases, including cross-warp duplicates and bypass\n", tests);
    CHECK(cudaFree(p) == cudaSuccess);
}
