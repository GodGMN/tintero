// Parity check for the RDNA 3 WMMA product the MoE expert tiles call directly
// (qwen4::mma_emu::wmma_product_16 in src/qwen4/mma_rdna3_wmma.cuh), plus the mma16816 emulation it
// replaces. Both are compared on the device against a dense reference computed on the host from the same
// half-rounded inputs, so a wrong wave32 layout shows up as a mismatch instead of agreement between two
// copies of one mistake.
//
// Two units, both scored against the same dense reference:
//   direct      the production call in the MoE tiles: lane & 15 is the A row and the B column, each 16
//               contiguous halves, D element i is A row 2 i + (lane >> 4) of column lane & 15.
//   emulation   the mma16816 emulation, still the generic path for recurrent, attention and decode, driven
//               through the PTX fragment layout so a wrong lane mapping shows up as a mismatch.
//
// A non-finite result is a failure even when it matches a non-finite reference: the tolerance below is a
// relative one, and NaN would otherwise compare false against every bound and slip through.
//
// Both chain several products into one accumulator with a non-zero initial value, and the inputs are signed
// and varied, so neither a sign slip nor a swapped row can cancel.
//
// The host decides by the opt-in CMake macro (-DTINTERO_QWEN4_RDNA3_WMMA) and the device's own gcnArchName;
// the architecture macros only exist in the device pass, so gating main on them silently skipped every run.
#include "../src/qwen4/mma_emulation.cuh"

#include <cuda_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kWarps = 2;      // two warps in one block: the lane mapping may not come from threadIdx.x
constexpr int kProducts = 3;   // chained products per accumulator
constexpr int kSide = 16;      // every tile is 16x16
constexpr int kTile = kSide * kSide;
constexpr int kATile = kTile, kBTile = 128, kDTile = 128;   // mma16816's A is 16x16, B and D are 16x8

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

__device__ uint32_t pack_half_pair(const __half* m, int i0, int i1) {
    return uint32_t(__half_as_ushort(m[i0])) | (uint32_t(__half_as_ushort(m[i1])) << 16);
}

// The production call: A row and B column straight out of memory, one hardware product per 16 tokens.
__global__ void direct_kernel(const __half* a, const __half* b, const float* d0, float* out, int products) {
    const int lane = threadIdx.x & 31, p = lane & 15, odd = lane >> 4;
    qwen4::mma_emu::WmmaFloat8 acc;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = d0[(2 * i + odd) * kSide + p];
    for (int r = 0; r < products; ++r) {
        qwen4::mma_emu::wmma_product_16(a + r * kATile + p * kSide, b + r * kATile + p * kSide, acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[(2 * i + odd) * kSide + p] = acc[i];
}

// mma16816's per-lane operand layout, fed to the emulation (and to the bridge implementation when built).
__global__ void bridge_kernel(const __half* a_all, const __half* b_all, const float* c_all, float* emu_all) {
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int g = lane >> 2, t = lane & 3;
    float emu[4];
    const float* c0 = c_all + warp * kDTile;
    emu[0] = c0[g * 8 + 2 * t];
    emu[1] = c0[g * 8 + 2 * t + 1];
    emu[2] = c0[(g + 8) * 8 + 2 * t];
    emu[3] = c0[(g + 8) * 8 + 2 * t + 1];
    for (int r = 0; r < kProducts; ++r) {
        const __half* A = a_all + (warp * kProducts + r) * kATile;
        const __half* B = b_all + (warp * kProducts + r) * kBTile;
        uint32_t a[4];
        a[0] = pack_half_pair(A, g * 16 + 2 * t, g * 16 + 2 * t + 1);
        a[1] = pack_half_pair(A, (g + 8) * 16 + 2 * t, (g + 8) * 16 + 2 * t + 1);
        a[2] = pack_half_pair(A, g * 16 + 2 * t + 8, g * 16 + 2 * t + 9);
        a[3] = pack_half_pair(A, (g + 8) * 16 + 2 * t + 8, (g + 8) * 16 + 2 * t + 9);
        const uint32_t b0 = pack_half_pair(B, (2 * t) * 8 + g, (2 * t + 1) * 8 + g);
        const uint32_t b1 = pack_half_pair(B, (2 * t + 8) * 8 + g, (2 * t + 9) * 8 + g);
        qwen4::mma_emu::mma16816(emu, a, b0, b1);
    }
    float* out = emu_all + warp * kDTile;
    out[g * 8 + 2 * t] = emu[0];
    out[g * 8 + 2 * t + 1] = emu[1];
    out[(g + 8) * 8 + 2 * t] = emu[2];
    out[(g + 8) * 8 + 2 * t + 1] = emu[3];
}

float half_round(float v) { return __half2float(__float2half_rn(v)); }

bool compare(const char* what, const std::vector<float>& got, const std::vector<float>& want) {
    float worst = 0.0f;
    int worst_i = -1;
    for (size_t i = 0; i < want.size(); ++i) {
        // A relative tolerance cannot see a non-finite result: NaN fails every comparison, so it would not
        // raise the worst error and the unit would report ok.
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "  %-26s FAIL non-finite result %g at [%d][%d] (reference %.9g)\n", what,
                         double(got[i]), int(i) / 8, int(i) % 8, double(want[i]));
            return false;
        }
        if (!std::isfinite(want[i])) {
            std::fprintf(stderr, "  %-26s FAIL non-finite reference %g at [%d][%d]\n", what, double(want[i]),
                         int(i) / 8, int(i) % 8);
            return false;
        }
        const float err = std::fabs(got[i] - want[i]) / (1.0f + std::fabs(want[i]));
        if (err > worst) {
            worst = err;
            worst_i = int(i);
        }
    }
    if (worst <= 2e-4f) {
        std::printf("  %-26s ok (worst %.3g relative)\n", what, double(worst));
        return true;
    }
    std::fprintf(stderr, "  %-26s FAIL worst %.3g at [%d][%d]: got %.9g want %.9g\n", what, double(worst),
                 worst_i / 8, worst_i % 8, double(got[worst_i]), double(want[worst_i]));
    return false;
}

}  // namespace

int main() {
#if !defined(QWEN4_MMA_RDNA3_WMMA)
    std::printf("qwen4_mma_wmma_parity_test: not built with -DTINTERO_QWEN4_RDNA3_WMMA, skipping\n");
    return 77;
#else
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::printf("qwen4_mma_wmma_parity_test: no device, skipping\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    const std::string arch(prop.gcnArchName);
    if (arch.rfind("gfx1100", 0) != 0 && arch.rfind("gfx1101", 0) != 0 && arch.rfind("gfx1102", 0) != 0) {
        std::printf("qwen4_mma_wmma_parity_test: %s has no WMMA instruction, skipping\n", arch.c_str());
        return 77;
    }

    // Signed, varied inputs across both half exponents; some entries are exact binary values and the rest are
    // rounded to halves so the host reference and the device read the same numbers.
    std::mt19937 gen(20261211);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    std::vector<float> da(kProducts * kATile), db(kProducts * kATile), dd(kTile);
    for (auto& v : da) v = std::fabs(dist(gen)) < 0.15f ? -0.0f : half_round(dist(gen));
    for (auto& v : db) v = std::fabs(dist(gen)) < 0.15f ? 0.0f : half_round(dist(gen));
    for (auto& v : dd) v = half_round(dist(gen));
    for (int i = 0; i < kProducts * kATile; i += 7) da[i] = half_round(0.125f * float(i % 97 + 1));
    for (int i = 0; i < kProducts * kATile; i += 5) db[i] = half_round(-0.0625f * float(i % 101 + 1));

    std::vector<__half> ha(da.size()), hb(db.size());
    for (size_t i = 0; i < da.size(); ++i) ha[i] = __float2half_rn(da[i]);
    for (size_t i = 0; i < db.size(); ++i) hb[i] = __float2half_rn(db[i]);

    // The same reference serves both units: ref[m][n] = D0[m][n] + sum over products and k of A[m][k] B[n][k].
    auto reference = [](const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& D0,
                        int rows, int cols) {
        std::vector<float> want(size_t(rows) * cols);
        for (int m = 0; m < rows; ++m)
            for (int n = 0; n < cols; ++n) {
                double acc = D0[size_t(m) * cols + n];
                for (int r = 0; r < kProducts; ++r)
                    for (int k = 0; k < kSide; ++k)
                        acc += double(A[r * kATile + m * kSide + k]) * double(B[r * kATile + n * kSide + k]);
                want[size_t(m) * cols + n] = float(acc);
            }
        return want;
    };

    std::printf("qwen4_mma_wmma_parity_test: %s, %d chained products\n", arch.c_str(), kProducts);
    bool ok = true;

    // direct: the production call, A row p and B column p from memory, 16x16 dense output.
    {
        __half *hda, *hdb;
        float *hdd, *hdout;
        check(cudaMalloc(&hda, ha.size() * sizeof(__half)), "direct a");
        check(cudaMalloc(&hdb, hb.size() * sizeof(__half)), "direct b");
        check(cudaMalloc(&hdd, dd.size() * sizeof(float)), "direct d0");
        check(cudaMalloc(&hdout, dd.size() * sizeof(float)), "direct out");
        check(cudaMemcpy(hda, ha.data(), ha.size() * sizeof(__half), cudaMemcpyHostToDevice), "copy a");
        check(cudaMemcpy(hdb, hb.data(), hb.size() * sizeof(__half), cudaMemcpyHostToDevice), "copy b");
        check(cudaMemcpy(hdd, dd.data(), dd.size() * sizeof(float), cudaMemcpyHostToDevice), "copy d0");
        direct_kernel<<<1, 32>>>(hda, hdb, hdd, hdout, kProducts);
        check(cudaGetLastError(), "direct_kernel");
        check(cudaDeviceSynchronize(), "sync direct");
        std::vector<float> got(dd.size());
        check(cudaMemcpy(got.data(), hdout, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out");
        ok &= compare("direct wmma vs reference", got, reference(da, db, dd, kSide, kSide));
    }

    // bridge: the mma16816 fragment layout through the generic emulation.
    {
        std::vector<float> a(kWarps * kProducts * kATile), b(kWarps * kProducts * kBTile), c(kWarps * kDTile);
        for (auto& v : a) v = half_round(dist(gen));
        for (auto& v : b) v = half_round(dist(gen));
        for (auto& v : c) v = half_round(dist(gen));
        __half *dab, *dbb;
        float *dcb, *demu;
        check(cudaMalloc(&dab, a.size() * sizeof(__half)), "bridge a");
        check(cudaMalloc(&dbb, b.size() * sizeof(__half)), "bridge b");
        check(cudaMalloc(&dcb, c.size() * sizeof(float)), "bridge c");
        check(cudaMalloc(&demu, c.size() * sizeof(float)), "bridge emu");
        std::vector<__half> ba(a.size()), bb(b.size());
        for (size_t i = 0; i < a.size(); ++i) ba[i] = __float2half_rn(a[i]);
        for (size_t i = 0; i < b.size(); ++i) bb[i] = __float2half_rn(b[i]);
        check(cudaMemcpy(dab, ba.data(), ba.size() * sizeof(__half), cudaMemcpyHostToDevice), "copy a");
        check(cudaMemcpy(dbb, bb.data(), bb.size() * sizeof(__half), cudaMemcpyHostToDevice), "copy b");
        check(cudaMemcpy(dcb, c.data(), c.size() * sizeof(float), cudaMemcpyHostToDevice), "copy c");
        bridge_kernel<<<1, dim3(32, kWarps)>>>(dab, dbb, dcb, demu);
        check(cudaGetLastError(), "bridge_kernel");
        check(cudaDeviceSynchronize(), "sync bridge");
        std::vector<float> emu(c.size());
        check(cudaMemcpy(emu.data(), demu, emu.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy emu");
        // The bridge reference needs B as a 16x8 tile per warp, so score it warp by warp.
        std::vector<float> want(emu.size());
        for (int w = 0; w < kWarps; ++w) {
            for (int m = 0; m < 16; ++m)
                for (int n = 0; n < 8; ++n) {
                    double acc = c[w * kDTile + m * 8 + n];
                    for (int r = 0; r < kProducts; ++r)
                        for (int k = 0; k < 16; ++k)
                            acc += double(a[(w * kProducts + r) * kATile + m * 16 + k]) *
                                   double(b[(w * kProducts + r) * kBTile + k * 8 + n]);
                    want[w * kDTile + m * 8 + n] = float(acc);
                }
        }
        ok &= compare("emulation vs reference", emu, want);
    }

    if (!ok) {
        std::fprintf(stderr, "qwen4_mma_wmma_parity_test: FAILED\n");
        return 1;
    }
    std::printf("qwen4_mma_wmma_parity_test: ok\n");
    return 0;
#endif
}
