// Hardware unit for the gfx11 INT8 WMMA path (src/qwen4/rdna3_wmma_iu8.cuh).
//
// This standalone probe needs a gfx1100-gfx1103 card. The engine uses mma_emulation.cuh.
//
//   hipcc --offload-arch=gfx1100 -O2 -DSTRATA_USE_HIP -o /tmp/wmma_i8_layout tests/qwen4_rdna3_wmma_iu8_layout.hip
//   /tmp/wmma_i8_layout
//
// Replicate the input fragments across both halves of the wave. Discover the
// mapping of each logical input byte and each physical accumulator slot, then
// check dense signed products against a scalar reference. Exit 77 without a device.

#include "../src/qwen4/rdna3_wmma_iu8.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using qwen4::rdna3::iu8_frag_a;
using qwen4::rdna3::iu8_frag_b;
using qwen4::rdna3::iu8_frag_d;
using qwen4::rdna3::wmma_iu8_16x16x16;

constexpr int kSlots = 16 * 16;
constexpr int kGroupConfigs = 2 * kSlots;
constexpr int kPairConfigs = kGroupConfigs * 16;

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

    const int input_lane = lane & 15;
    if (cfg < kGroupConfigs) {
        const int slot = cfg % kSlots;
        if (cfg < kSlots) {
            fill_all_b(b);
            if (input_lane == slot / 16) qwen4::rdna3::bytes(a)[slot % 16] = 1;
        } else {
            fill_all_a(a);
            if (input_lane == slot / 16) qwen4::rdna3::bytes(b)[slot % 16] = 1;
        }
    } else {
        // Pair each slot with each byte in the opposite operand's first fragment.
        const int pair = cfg - kGroupConfigs;
        const int slot = (pair / 16) % kSlots;
        const int anchor = pair % 16;
        if (pair < kSlots * 16) {
            if (input_lane == slot / 16) qwen4::rdna3::bytes(a)[slot % 16] = 1;
            if (input_lane == 0) qwen4::rdna3::bytes(b)[anchor] = 1;
        } else {
            if (input_lane == 0) qwen4::rdna3::bytes(a)[anchor] = 1;
            if (input_lane == slot / 16) qwen4::rdna3::bytes(b)[slot % 16] = 1;
        }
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
                    if (n < 16) group_out[cfg * 16 + n] = l * 8 + i;
                    ++n;
                }
        if (n != 16) group_out[cfg * 16] = -1;
    } else {
        int n = 0, at = -1;
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < 8; ++i)
                if (s[l][i] != 0) {
                    ++n;
                    at = l * 8 + i;
                }
        pair_out[cfg - kGroupConfigs] = (n == 1) ? at : (n == 0 ? -1 : -2);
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
        qwen4::rdna3::bytes(a)[i] = a_frag[(lane & 15) * 16 + i];
        qwen4::rdna3::bytes(b)[i] = b_frag[(lane & 15) * 16 + i];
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

    std::vector<std::vector<int>> row_groups, col_groups;
    std::vector<int> a_row(kSlots), b_col(kSlots);
    for (int cfg = 0; cfg < kGroupConfigs; ++cfg) {
        const auto start = group.begin() + cfg * 16;
        if (*start < 0) {
            std::fprintf(stderr, "FAIL: group %d did not light exactly 16 slots\n", cfg);
            return 1;
        }
        const std::vector<int> slots(start, start + 16);
        if (cfg < kSlots) a_row[cfg] = add_group(row_groups, slots);
        else b_col[cfg - kSlots] = add_group(col_groups, slots);
    }
    if (row_groups.size() != 16 || col_groups.size() != 16) {
        std::fprintf(stderr, "FAIL: expected a 16x16 output tile, saw %zu rows and %zu columns\n",
                     row_groups.size(), col_groups.size());
        return 1;
    }

    // Number k by the byte position in the first B fragment. Each A byte
    // must match one such position. Use A's first fragment to label B in turn.
    std::vector<int> a_k(kSlots), b_k(kSlots);
    for (int cfg = 0; cfg < kGroupConfigs; ++cfg) {
        int match = -1;
        for (int j = 0; j < 16; ++j) {
            const int hit = pair[cfg * 16 + j];
            if (hit == -1) continue;
            if (hit < 0 || match >= 0) {
                std::fprintf(stderr, "FAIL: ambiguous pairing for group %d\n", cfg);
                return 1;
            }
            match = j;
        }
        if (match < 0) {
            std::fprintf(stderr, "FAIL: missing pairing for group %d\n", cfg);
            return 1;
        }
        if (cfg < kSlots) a_k[cfg] = match;
        else b_k[cfg - kSlots] = a_k[match];
    }

    // ---- D slot -> (row, col) ---------------------------------------------------------------------------
    std::vector<int> d_row(256, -1), d_col(256, -1);
    for (int r = 0; r < 16; ++r)
        for (int e : row_groups[r]) d_row[e] = r;
    for (int c = 0; c < 16; ++c)
        for (int e : col_groups[c]) d_col[e] = c;

    // The three maps must each cover a complete 16x16 tile exactly once.
    auto covers_tile = [](const std::vector<int>& rows, const std::vector<int>& cols) {
        bool seen[kSlots] = {};
        for (int s = 0; s < kSlots; ++s) {
            if (rows[s] < 0 || cols[s] < 0) return false;
            const int index = rows[s] * 16 + cols[s];
            if (seen[index]) return false;
            seen[index] = true;
        }
        return true;
    };
    if (!covers_tile(a_row, a_k) || !covers_tile(b_k, b_col) || !covers_tile(d_row, d_col)) {
        std::fprintf(stderr, "FAIL: incomplete or duplicate fragment mapping\n");
        return 1;
    }

    // ---- dense signed product against the scalar reference ----------------------------------------------
    std::mt19937 rng(20261211);
    std::uniform_int_distribution<int> dist(-128, 127);
    int trials = 0, bad = 0;
    for (int trial = 0; trial < 4; ++trial) {
        std::vector<int8_t> A(256), B(256);
        for (auto& v : A) v = int8_t(dist(rng));
        for (auto& v : B) v = int8_t(dist(rng));
        std::vector<int8_t> a_frag(kSlots, 0), b_frag(kSlots, 0);
        for (int s = 0; s < kSlots; ++s) {
            a_frag[s] = A[a_row[s] * 16 + a_k[s]];
            b_frag[s] = B[b_k[s] * 16 + b_col[s]];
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
        CHECK(hipMalloc(&dev_a, kSlots));
        CHECK(hipMalloc(&dev_b, kSlots));
        CHECK(hipMalloc(&dev_d, 32 * 8 * sizeof(int)));
        CHECK(hipMemcpy(dev_a, a_frag.data(), kSlots, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dev_b, b_frag.data(), kSlots, hipMemcpyHostToDevice));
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
    for (int l = 0; l < 16; ++l) {
        std::printf("  lane %2d:", l);
        for (int p = 0; p < 16; ++p)
            std::printf(" %d:%d,%d", p, a_row[l * 16 + p], a_k[l * 16 + p]);
        std::printf("\n");
    }
    std::printf("B slot table (lane, byte) -> (k, col):\n");
    for (int l = 0; l < 16; ++l) {
        std::printf("  lane %2d:", l);
        for (int q = 0; q < 16; ++q)
            std::printf(" %d:%d,%d", q, b_k[l * 16 + q], b_col[l * 16 + q]);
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
