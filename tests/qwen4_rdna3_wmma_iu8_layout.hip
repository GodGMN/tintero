// Hardware unit for the gfx11 INT8 WMMA path (src/qwen4/rdna3_wmma_iu8.cuh).
//
// Not registered in CMake on purpose: it needs a real gfx1100-gfx1103 card, and until the RDNA 3 fragment layout
// is known the IQ INT8 expert tiles stay on the emulated FP16 path (QWEN4_IQ_I8_TILES_PORTED = 0, see HIP.md).
// On the GPU host:
//
//   hipcc --offload-arch=gfx1100 -O2 -o /tmp/wmma_i8_layout tests/qwen4_rdna3_wmma_iu8_layout.hip
//   /tmp/wmma_i8_layout
//
// It does not assume a layout. Phase 1 asks the instruction itself which slot stands for which (row, k), (k, col)
// and (row, col) by feeding one-hot fragments; phase 2 packs dense signed random matrices through the discovered
// slots and compares the 16x16x16 product with a scalar host reference, which is the real check of the signed
// (neg_a/neg_b) semantics. A mapping that is incomplete, ambiguous or duplicated inconsistently fails here rather
// than corrupting a MoE layer. Exit 77: no gfx11 device.

#include "../src/qwen4/rdna3_wmma_iu8.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

using qwen4::rdna3::iu8_frag_a;
using qwen4::rdna3::iu8_frag_b;
using qwen4::rdna3::iu8_frag_d;
using qwen4::rdna3::wmma_iu8_16x16x16;

// Config blocks: 512 A-one-hot, 512 B-one-hot, 8192 A x (lane 0 B/16), 8192 (lane 0 A/16) x B.
constexpr int kGroupConfigs = 1024;
constexpr int kPairConfigs = 16384;

void check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}
#define CHECK(e) check((e), #e)

__device__ void fill_all_a(iu8_frag_a& a) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) qwen4::rdna3::bytes(a)[i] = 1;
}
__device__ void fill_all_b(iu8_frag_b& b) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) qwen4::rdna3::bytes(b)[i] = 1;
}

__global__ void discover_kernel(int* group_out, int* pair_out) {
    const int cfg = blockIdx.x;
    const int lane = threadIdx.x & 31;
    iu8_frag_a a;
    iu8_frag_b b;
    iu8_frag_d d;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { a.r[i] = 0; b.r[i] = 0; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.r[i] = 0;

    int local = -1;
    if (cfg < 512) {  // A one-hot in one lane, B all ones: the lit row
        const int l = cfg / 16, p = cfg % 16;
        fill_all_b(b);
        if (lane == l) qwen4::rdna3::bytes(a)[p] = 1;
        local = cfg;
    } else if (cfg < 1024) {  // B one-hot in one lane, A all ones: the lit column
        const int l = (cfg - 512) / 16, q = (cfg - 512) % 16;
        fill_all_a(a);
        if (lane == l) qwen4::rdna3::bytes(b)[q] = 1;
        local = cfg - 512;
    } else if (cfg < 1024 + 8192) {  // A one-hot in lane L, B one-hot byte q of lane 0: one lit entry
        const int c = cfg - 1024, l = c / 256, p = (c % 256) / 16, q = c % 16;
        if (lane == l) qwen4::rdna3::bytes(a)[p] = 1;
        if (lane == 0) qwen4::rdna3::bytes(b)[q] = 1;
        local = c;
    } else {  // A one-hot byte p of lane 0, B one-hot in lane M byte q: one lit entry
        const int c = cfg - 1024 - 8192, m = c / 256, q = (c % 256) / 16, p = c % 16;
        if (lane == 0) qwen4::rdna3::bytes(a)[p] = 1;
        if (lane == m) qwen4::rdna3::bytes(b)[q] = 1;
        local = c;
    }

    wmma_iu8_16x16x16(d, a, b);

    __shared__ int s[32][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[lane][i] = d.r[i];
    __syncthreads();
    if (threadIdx.x != 0) return;

    if (cfg < kGroupConfigs) {
        int n = 0;
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < 8; ++i)
                if (s[l][i] != 0) {
                    if (n < 16) group_out[local * 16 + n] = l * 8 + i;
                    ++n;
                }
        for (int j = std::min(n, 16); j < 16; ++j) group_out[local * 16 + j] = -1;
    } else {
        int n = 0, at = -1;
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < 8; ++i)
                if (s[l][i] != 0) {
                    ++n;
                    at = l * 8 + i;
                }
        pair_out[local] = (n == 1) ? at : (n == 0 ? -1 : -2);
    }
}

// Host-packed fragments go in, the lane's 8 int32 come out.
__global__ void dense_kernel(const int8_t* a_frag, const int8_t* b_frag, int* D) {
    const int lane = threadIdx.x & 31;
    iu8_frag_a a;
    iu8_frag_b b;
    iu8_frag_d d;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qwen4::rdna3::bytes(a)[i] = a_frag[lane * 16 + i];
        qwen4::rdna3::bytes(b)[i] = b_frag[lane * 16 + i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.r[i] = 0;
    wmma_iu8_16x16x16(d, a, b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) D[lane * 8 + i] = d.r[i];
}

int slot_of_group(std::vector<std::vector<int>> const& groups, std::vector<int> const& set) {
    for (int i = 0; i < int(groups.size()); ++i)
        if (groups[i] == set) return i;
    return -1;
}

int add_group(std::vector<std::vector<int>>& groups, std::vector<int> const& set) {
    const int found = slot_of_group(groups, set);
    if (found >= 0) return found;
    groups.push_back(set);
    return int(groups.size()) - 1;
}

}  // namespace

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::fprintf(stderr, "qwen4_rdna3_wmma_iu8_layout: no GPU device (SKIP)\n");
        return 77;
    }
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
    if (std::strncmp(prop.gcnArchName, "gfx11", 5) != 0) {
        std::fprintf(stderr, "qwen4_rdna3_wmma_iu8_layout: %s is not gfx11 (SKIP)\n", prop.gcnArchName);
        return 77;
    }

    const int total = kGroupConfigs + kPairConfigs;
    int* dev_group = nullptr;
    int* dev_pair = nullptr;
    CHECK(hipMalloc(&dev_group, kGroupConfigs * 16 * sizeof(int)));
    CHECK(hipMalloc(&dev_pair, kPairConfigs * sizeof(int)));
    CHECK(hipMemset(dev_group, 0xff, kGroupConfigs * 16 * sizeof(int)));
    CHECK(hipMemset(dev_pair, 0xff, kPairConfigs * sizeof(int)));
    discover_kernel<<<total, 32>>>(dev_group, dev_pair);
    CHECK(hipDeviceSynchronize());
    std::vector<int> group(kGroupConfigs * 16), pair(kPairConfigs);
    CHECK(hipMemcpy(group.data(), dev_group, group.size() * sizeof(int), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(pair.data(), dev_pair, pair.size() * sizeof(int), hipMemcpyDeviceToHost));
    CHECK(hipFree(dev_group));
    CHECK(hipFree(dev_pair));

    // ---- rows from the A-one-hot configs, columns from the B-one-hot configs -----------------------------
    std::vector<std::vector<int>> row_groups, col_groups;
    std::vector<int> a_row(32 * 16, -1), b_col(32 * 16, -1);
    int dead_a = 0, dead_b = 0;
    for (int l = 0; l < 32; ++l) {
        for (int p = 0; p < 16; ++p) {
            std::vector<int> set;
            for (int j = 0; j < 16; ++j) {
                const int v = group[(l * 16 + p) * 16 + j];
                if (v >= 0) set.push_back(v);
            }
            if (set.empty()) {
                ++dead_a;
                continue;
            }
            if (set.size() != 16) {
                std::fprintf(stderr, "FAIL: A lane %d byte %d lights %zu entries, expected 16\n", l, p,
                             set.size());
                return 1;
            }
            a_row[l * 16 + p] = add_group(row_groups, set);
        }
    }
    for (int l = 0; l < 32; ++l) {
        for (int q = 0; q < 16; ++q) {
            std::vector<int> set;
            for (int j = 0; j < 16; ++j) {
                const int v = group[512 * 16 + (l * 16 + q) * 16 + j];
                if (v >= 0) set.push_back(v);
            }
            if (set.empty()) {
                ++dead_b;
                continue;
            }
            if (set.size() != 16) {
                std::fprintf(stderr, "FAIL: B lane %d byte %d lights %zu entries, expected 16\n", l, q,
                             set.size());
                return 1;
            }
            b_col[l * 16 + q] = add_group(col_groups, set);
        }
    }
    std::printf("A: %d of 512 byte slots are dead, %zu distinct rows\n", dead_a, row_groups.size());
    std::printf("B: %d of 512 byte slots are dead, %zu distinct columns\n", dead_b, col_groups.size());
    if (row_groups.size() != 16 || col_groups.size() != 16) {
        std::fprintf(stderr, "FAIL: expected a 16x16 output tile, saw %zu rows and %zu columns\n",
                     row_groups.size(), col_groups.size());
        return 1;
    }

    // ---- k labels: anchors are lane 0's A bytes and lane 0's B bytes ------------------------------------
    // pair[(l*16+p)*16+q] with B fixed to lane 0 byte q.
    std::vector<int> a_k(32 * 16, -1), b_k(32 * 16, -1);
    for (int p = 0; p < 16; ++p) {  // k label of lane 0 B byte q == k label of the lane 0 A byte it fires with
        for (int q = 0; q < 16; ++q) {
            const int hit = pair[(0 * 16 + p) * 16 + q];
            if (hit >= 0) b_k[0 * 16 + q] = p;
        }
    }
    bool anchor_ok = true;
    for (int q = 0; q < 16; ++q)
        if (b_k[q] < 0) anchor_ok = false;
    if (!anchor_ok) {
        std::fprintf(stderr, "FAIL: lane 0 B bytes did not pair with lane 0 A bytes one-to-one\n");
        return 1;
    }
    for (int l = 0; l < 32; ++l)
        for (int p = 0; p < 16; ++p) {
            for (int q = 0; q < 16; ++q) {
                if (pair[(l * 16 + p) * 16 + q] < 0) continue;
                a_k[l * 16 + p] = b_k[q];
                break;
            }
        }
    // B bytes of every lane: pair[(m*16+q)*16+p] with A fixed to lane 0 byte p.
    for (int m = 0; m < 32; ++m)
        for (int q = 0; q < 16; ++q) {
            for (int p = 0; p < 16; ++p) {
                if (pair[8192 + (m * 16 + q) * 16 + p] < 0) continue;
                b_k[m * 16 + q] = p;
                break;
            }
        }

    // ---- D slot -> (row, col) ---------------------------------------------------------------------------
    std::vector<int> d_row(256, -1), d_col(256, -1);
    for (int r = 0; r < 16; ++r)
        for (int e : row_groups[r]) d_row[e] = r;
    for (int c = 0; c < 16; ++c)
        for (int e : col_groups[c]) d_col[e] = c;

    // ---- coverage: every (row, k), (k, col) and (row, col) reachable at least once ------------------------
    int fail = 0;
    for (int s = 0; s < 512; ++s) {
        if (a_row[s] >= 0 && a_k[s] < 0) {
            std::fprintf(stderr, "FAIL: A slot %d is lit but never paired a k\n", s);
            fail = 1;
        }
        if (b_col[s] >= 0 && b_k[s] < 0) {
            std::fprintf(stderr, "FAIL: B slot %d is lit but never paired a k\n", s);
            fail = 1;
        }
    }
    if (fail) return 1;
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < 16; ++k) {
            int n = 0;
            for (int s = 0; s < 512; ++s)
                if (a_row[s] == r && a_k[s] == k) ++n;
            if (n == 0) {
                std::fprintf(stderr, "FAIL: no A slot for (row %d, k %d)\n", r, k);
                fail = 1;
            }
        }
    }
    for (int k = 0; k < 16; ++k) {
        for (int c = 0; c < 16; ++c) {
            int n = 0;
            for (int s = 0; s < 512; ++s)
                if (b_col[s] == c && b_k[s] == k) ++n;
            if (n == 0) {
                std::fprintf(stderr, "FAIL: no B slot for (k %d, col %d)\n", k, c);
                fail = 1;
            }
        }
    }
    for (int e = 0; e < 256; ++e)
        if (d_row[e] < 0 || d_col[e] < 0) {
            std::fprintf(stderr, "FAIL: D slot %d has no (row, col)\n", e);
            fail = 1;
        }
    if (fail) return 1;

    // ---- dense signed product against the scalar reference ----------------------------------------------
    std::mt19937 rng(20261211);
    std::uniform_int_distribution<int> dist(-128, 127);
    int trials = 0, bad = 0;
    for (int trial = 0; trial < 4; ++trial) {
        std::vector<int8_t> A(256), B(256);
        for (auto& v : A) v = int8_t(dist(rng));
        for (auto& v : B) v = int8_t(dist(rng));
        std::vector<int8_t> a_frag(32 * 16, 0), b_frag(32 * 16, 0);
        for (int s = 0; s < 512; ++s) {
            if (a_row[s] >= 0) a_frag[s] = A[a_row[s] * 16 + a_k[s]];
            if (b_col[s] >= 0) b_frag[s] = B[b_k[s] * 16 + b_col[s]];
        }
        std::vector<int32_t> ref(256, 0);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) {
                int32_t sum = 0;
                for (int k = 0; k < 16; ++k) sum += int32_t(A[r * 16 + k]) * int32_t(B[k * 16 + c]);
                ref[r * 16 + c] = sum;
            }
        int8_t* dev_a = nullptr;
        int8_t* dev_b = nullptr;
        int* dev_d = nullptr;
        CHECK(hipMalloc(&dev_a, 32 * 16));
        CHECK(hipMalloc(&dev_b, 32 * 16));
        CHECK(hipMalloc(&dev_d, 32 * 8 * sizeof(int)));
        CHECK(hipMemcpy(dev_a, a_frag.data(), 32 * 16, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dev_b, b_frag.data(), 32 * 16, hipMemcpyHostToDevice));
        CHECK(hipMemset(dev_d, 0, 32 * 8 * sizeof(int)));
        dense_kernel<<<1, 32>>>(dev_a, dev_b, dev_d);
        CHECK(hipDeviceSynchronize());
        std::vector<int> D(32 * 8);
        CHECK(hipMemcpy(D.data(), dev_d, 32 * 8 * sizeof(int), hipMemcpyDeviceToHost));
        CHECK(hipFree(dev_a));
        CHECK(hipFree(dev_b));
        CHECK(hipFree(dev_d));
        for (int e = 0; e < 256; ++e) {
            const int want = ref[d_row[e] * 16 + d_col[e]];
            if (D[e] != want) {
                if (bad < 8)
                    std::fprintf(stderr, "FAIL: trial %d slot %d (row %d, col %d) = %d, want %d\n", trial, e,
                                 d_row[e], d_col[e], D[e], want);
                ++bad;
            }
        }
        ++trials;
    }
    if (bad) {
        std::fprintf(stderr, "FAIL: %d mismatching int32 outputs over %d dense signed trials\n", bad, trials);
        return 1;
    }

    std::printf("\nA slot table (lane, byte) -> (row, k):\n");
    for (int l = 0; l < 32; ++l) {
        std::printf("  lane %2d:", l);
        for (int p = 0; p < 16; ++p)
            if (a_row[l * 16 + p] >= 0) std::printf(" %d:%d,%d", p, a_row[l * 16 + p], a_k[l * 16 + p]);
        std::printf("\n");
    }
    std::printf("B slot table (lane, byte) -> (k, col):\n");
    for (int l = 0; l < 32; ++l) {
        std::printf("  lane %2d:", l);
        for (int q = 0; q < 16; ++q)
            if (b_col[l * 16 + q] >= 0) std::printf(" %d:%d,%d", q, b_k[l * 16 + q], b_col[l * 16 + q]);
        std::printf("\n");
    }
    std::printf("D slot table (lane, i) -> (row, col):\n");
    for (int l = 0; l < 32; ++l) {
        std::printf("  lane %2d:", l);
        for (int i = 0; i < 8; ++i) std::printf(" %d:%d,%d", i, d_row[l * 8 + i], d_col[l * 8 + i]);
        std::printf("\n");
    }
    std::printf("\nPASS: layout discovered and %d dense signed trials match the host reference exactly\n", trials);
    return 0;
}
