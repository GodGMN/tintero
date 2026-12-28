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
                p->db.n_cpu_slots = 0;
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
    // Verify hybrid CPU-solved miss compaction (miss_rows[i] == -1) and scatter kernel.
    {
        constexpr int kW = 256;
        constexpr int kN = 8;
        float* d_cpu_parts = nullptr;
        float* d_down_parts = nullptr;
        int* d_cpu_slots = nullptr;
        CHECK(cudaMallocManaged(&d_cpu_parts, size_t(kN) * kW * sizeof(float)) == cudaSuccess);
        CHECK(cudaMallocManaged(&d_down_parts, size_t(kN) * kW * sizeof(float)) == cudaSuccess);
        CHECK(cudaMallocManaged(&d_cpu_slots, size_t(kN) * sizeof(int)) == cudaSuccess);
        std::fill(p->rows, p->rows + 512, -1);
        p->rows[10] = 5;
        p->rows[11] = 6;
        int ids[kN] = {10, 20, 21, 11, 22, 20, 23, 22};
        std::copy(ids, ids + kN, p->ids);
        p->seq = 777;
        p->db.gpu_seq = 0;
        moe_plan_hits_doorbell_kernel<<<1, 32>>>(p->ids, p->rows, p->hits, p->logged, &p->plan, &p->db, &p->seq, kN);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(p->plan.n_misses == 4 && p->plan.n_cpu_slots == 0);
        // Mark misses 0 (exp 20) and 2 (exp 22) as CPU-solved (-1); misses 1 (21) and 3 (23) on GPU.
        p->db.n_updates = 0;
        p->db.miss_rows[0] = -1;
        p->db.miss_rows[1] = 101;
        p->db.miss_rows[2] = -1;
        p->db.miss_rows[3] = 103;
        p->db.n_cpu_slots = 4;
        d_cpu_slots[0] = 1; d_cpu_slots[1] = 5; d_cpu_slots[2] = 4; d_cpu_slots[3] = 7;
        std::fill(d_down_parts, d_down_parts + kN * kW, 0.0f);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < kW; ++c) d_cpu_parts[r * kW + c] = float(r + 1) * 10.0f + float(c);
        p->db.host_done = 777;
        moe_wait_miss_doorbell_kernel<<<1, 32>>>(p->rows, &p->plan, &p->db, &p->seq);
        moe_scatter_doorbell_cpu_kernel<<<dim3((kW / 4 + 255) / 256, kN), 256>>>(
            &p->plan, d_cpu_parts, d_cpu_slots, d_down_parts, kW);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(p->plan.n_unique_misses == 2);
        CHECK(p->plan.n_cpu_slots == 4);
        CHECK(p->plan.u_miss_row[0] == 101 && p->plan.u_miss_count[0] == 1 && p->plan.u_miss_slots[0] == 2);
        CHECK(p->plan.u_miss_row[1] == 103 && p->plan.u_miss_count[1] == 1 && p->plan.u_miss_slots[kMaxVerifyTokens] == 6);
        for (int r = 0; r < 4; ++r) {
            const int s = d_cpu_slots[r];
            for (int c = 0; c < kW; ++c) CHECK(d_down_parts[s * kW + c] == float(r + 1) * 10.0f + float(c));
        }
        CHECK(d_down_parts[0] == 0.0f && d_down_parts[2 * kW] == 0.0f);
        CHECK(cudaFree(d_cpu_parts) == cudaSuccess);
        CHECK(cudaFree(d_down_parts) == cudaSuccess);
        CHECK(cudaFree(d_cpu_slots) == cudaSuccess);
        printf("PASS hybrid CPU-solved doorbell miss compaction and scatter\n");
    }
    // Verify mixed CPU (-1), VRAM (>= 0), and zero-copy host slab (kDoorbellMissZeroCopy == -2) compaction.
    {
        constexpr int kN = 8;
        std::fill(p->rows, p->rows + 512, -1);
        p->rows[10] = 5;
        int ids[kN] = {10, 30, 31, 32, 30, 33, 32, 31};
        std::copy(ids, ids + kN, p->ids);
        p->seq = 888;
        p->db.gpu_seq = 0;
        moe_plan_hits_doorbell_kernel<<<1, 32>>>(p->ids, p->rows, p->hits, p->logged, &p->plan, &p->db, &p->seq, kN);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(p->plan.n_misses == 4);
        const auto* zc_a = reinterpret_cast<const uint8_t*>(uintptr_t(0x12340000ULL));
        const auto* zc_b = reinterpret_cast<const uint8_t*>(uintptr_t(0x56780000ULL));
        p->db.n_updates = 0;
        p->db.n_cpu_slots = 2;
        p->db.miss_rows[0] = -1;                      p->db.miss_slabs[0] = nullptr; // exp 30 -> CPU
        p->db.miss_rows[1] = kDoorbellMissZeroCopy;   p->db.miss_slabs[1] = zc_a;    // exp 31 -> ZC
        p->db.miss_rows[2] = 202;                     p->db.miss_slabs[2] = nullptr; // exp 32 -> VRAM
        p->db.miss_rows[3] = kDoorbellMissZeroCopy;   p->db.miss_slabs[3] = zc_b;    // exp 33 -> ZC
        p->db.host_done = 888;
        moe_wait_miss_doorbell_kernel<<<1, 32>>>(p->rows, &p->plan, &p->db, &p->seq);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(p->plan.n_unique_misses == 3);
        CHECK(p->plan.u_miss_row[0] == kDoorbellMissZeroCopy && p->plan.u_miss_slab[0] == zc_a &&
              p->plan.u_miss_count[0] == 2 && p->plan.u_miss_slots[0] == 2 && p->plan.u_miss_slots[1] == 7);
        CHECK(p->plan.u_miss_row[1] == 202 && p->plan.u_miss_slab[1] == nullptr &&
              p->plan.u_miss_count[1] == 2 && p->plan.u_miss_slots[kMaxVerifyTokens] == 3 &&
              p->plan.u_miss_slots[kMaxVerifyTokens + 1] == 6);
        CHECK(p->plan.u_miss_row[2] == kDoorbellMissZeroCopy && p->plan.u_miss_slab[2] == zc_b &&
              p->plan.u_miss_count[2] == 1 && p->plan.u_miss_slots[2 * kMaxVerifyTokens] == 5);
        printf("PASS doorbell zero-copy cold-miss bypass compaction\n");
    }
    CHECK(cudaFree(p) == cudaSuccess);
}
