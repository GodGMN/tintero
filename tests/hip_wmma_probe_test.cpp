// Host unit tests for src/hip_wmma_probe.cuh (no GPU required).

#include "hip_wmma_probe.cuh"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using namespace tintero::hip_wmma;

int g_failures = 0;

void expect(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define EXPECT(x) expect((x), #x, __LINE__)

void fill_rdna4_reference(std::array<float, kBasisCount * kWaveOutputs>& f16,
                          std::array<int32_t, kBasisCount * kWaveOutputs>& iu8) {
    f16.fill(0.0f);
    iu8.fill(0);
    for (int i = 0; i < kBasisCount; ++i) {
        const BasisCase& bc = kBasisCases[i];
        const int slot = i * kWaveOutputs + bc.expected_lane * kCompsPerLane + bc.expected_comp;
        f16[slot] = 1.0f;
        iu8[slot] = 1;
    }
}

void test_arch_detection() {
    EXPECT(is_rdna4_arch("gfx1200"));
    EXPECT(is_rdna4_arch("gfx1201"));
    EXPECT(is_rdna4_arch("gfx1201:sramecc-:xnack-"));
    EXPECT(!is_rdna4_arch("gfx1100"));
    EXPECT(!is_rdna4_arch("gfx1151"));
    EXPECT(!is_rdna4_arch("gfx1030"));
    EXPECT(!is_rdna4_arch(""));
    EXPECT(!is_rdna4_arch(nullptr));

    EXPECT(sanitize_arch_token("gfx1201:sramecc-:xnack-") == "gfx1201");
    EXPECT(sanitize_arch_token("gfx1200") == "gfx1200");
    EXPECT(sanitize_arch_token(nullptr) == "unknown");
}

void test_basis_mapping_geometry() {
    // Verify input/output mapping formulas match RDNA 4 Wave32 layout:
    //   output row = 8 * (lane >> 4) + comp, col = lane & 15
    for (int i = 0; i < kBasisCount; ++i) {
        const BasisCase& bc = kBasisCases[i];
        const int row = 8 * (bc.expected_lane >> 4) + bc.expected_comp;
        const int col = bc.expected_lane & 15;
        EXPECT(row == bc.r);
        EXPECT(col == bc.c);
        EXPECT(expected_input_lane(bc.r, bc.k) == (((bc.k >> 3) << 4) | bc.r));
        EXPECT(expected_input_lane(bc.c, bc.k) == (((bc.k >> 3) << 4) | bc.c));
        EXPECT(expected_input_elem(bc.k) == (bc.k & 7));
    }
}

void test_pass_case() {
    std::array<float, kBasisCount * kWaveOutputs> f16;
    std::array<int32_t, kBasisCount * kWaveOutputs> iu8;
    fill_rdna4_reference(f16, iu8);

    const ProbeReport rep = evaluate_probe_results("gfx1201:sramecc-:xnack-", true, f16.data(), iu8.data(), 0.25);
    EXPECT(rep.status == ProbeStatus::Pass);
    EXPECT(rep.ok());
    EXPECT(rep.arch == "gfx1201");
    EXPECT(rep.f16.passed == 6);
    EXPECT(rep.iu8.passed == 6);

    const std::string line = format_probe_line(rep);
    EXPECT(line.find("WMMA_PROBE status=pass backend=hip arch=gfx1201 f16=6/6 iu8=6/6") == 0);
    const std::string diag = format_startup_diagnostic(rep);
    EXPECT(diag.find("RDNA 4 WMMA probe PASS (gfx1201, f16=6/6, iu8=6/6") != std::string::npos);
}

void test_rdna3_interleaved_layout_fails_fast() {
    // Simulate RDNA 3 layout: row = 2 * comp + (lane >> 4), col = lane & 15.
    // For basis case (r=1, c=0, k=0), RDNA 3 places 1 at (lane=16, comp=0) instead of (lane=0, comp=1).
    std::array<float, kBasisCount * kWaveOutputs> f16{};
    std::array<int32_t, kBasisCount * kWaveOutputs> iu8{};
    for (int i = 0; i < kBasisCount; ++i) {
        const BasisCase& bc = kBasisCases[i];
        const int rdna3_lane = ((bc.r & 1) << 4) | bc.c;
        const int rdna3_comp = bc.r >> 1;
        const int slot = i * kWaveOutputs + rdna3_lane * kCompsPerLane + rdna3_comp;
        f16[slot] = 1.0f;
        iu8[slot] = 1;
    }
    const ProbeReport rep = evaluate_probe_results("gfx1201", true, f16.data(), iu8.data(), 0.4);
    EXPECT(rep.status == ProbeStatus::Fail);
    EXPECT(!rep.ok());
    EXPECT(rep.reason == "layout_mismatch");
    EXPECT(rep.f16.first_failed_case == 2);  // (r=1, c=0, k=0)
    EXPECT(rep.f16.observed_lane == 16);
    EXPECT(rep.f16.observed_comp == 0);
    EXPECT(rep.f16.detail.find("expected (lane=0,comp=1)=1, observed (lane=16,comp=0)=1") != std::string::npos);
    EXPECT(rep.iu8.first_failed_case == 2);
}

void test_transposed_ab_fails_fast() {
    // Swap (r, c) in output placement: basis case (r=0, c=1, k=0) lands at (lane=0, comp=1) instead of (lane=1, comp=0).
    std::array<float, kBasisCount * kWaveOutputs> f16{};
    std::array<int32_t, kBasisCount * kWaveOutputs> iu8{};
    for (int i = 0; i < kBasisCount; ++i) {
        const BasisCase& bc = kBasisCases[i];
        const int lane = expected_output_lane(bc.c, bc.r);
        const int comp = expected_output_comp(bc.c);
        const int slot = i * kWaveOutputs + lane * kCompsPerLane + comp;
        f16[slot] = 1.0f;
        iu8[slot] = 1;
    }
    const ProbeReport rep = evaluate_probe_results("gfx1200", true, f16.data(), iu8.data(), 0.1);
    EXPECT(!rep.ok());
    EXPECT(rep.f16.first_failed_case == 1);  // (r=0, c=1, k=0)
    EXPECT(rep.f16.observed_lane == 0);
    EXPECT(rep.f16.observed_comp == 1);
}

void test_duplicate_zero_and_wrong_value_failures() {
    std::array<float, kBasisCount * kWaveOutputs> f16;
    std::array<int32_t, kBasisCount * kWaveOutputs> iu8;

    // 1. Extra stray non-zero entry (broadcast/aliasing bug).
    fill_rdna4_reference(f16, iu8);
    f16[0 * kWaveOutputs + 17 * kCompsPerLane + 2] = 1.0f;
    ProbeReport rep = evaluate_probe_results("gfx1201", true, f16.data(), iu8.data(), 0.1);
    EXPECT(!rep.ok());
    EXPECT(rep.f16.first_failed_case == 0);
    EXPECT(rep.f16.nonzero_count == 2);
    EXPECT(rep.iu8.passed == 6);

    // 2. All zeros on high-k case (k=15 broken).
    fill_rdna4_reference(f16, iu8);
    const BasisCase& last = kBasisCases[5];
    iu8[5 * kWaveOutputs + last.expected_lane * kCompsPerLane + last.expected_comp] = 0;
    rep = evaluate_probe_results("gfx1201", true, f16.data(), iu8.data(), 0.1);
    EXPECT(!rep.ok());
    EXPECT(rep.f16.passed == 6);
    EXPECT(rep.iu8.first_failed_case == 5);
    EXPECT(rep.iu8.nonzero_count == 0);
    EXPECT(rep.iu8.detail.find("observed all zeros") != std::string::npos);

    // 3. Wrong scalar value (2 instead of 1).
    fill_rdna4_reference(f16, iu8);
    f16[3 * kWaveOutputs + kBasisCases[3].expected_lane * kCompsPerLane + kBasisCases[3].expected_comp] = 2.0f;
    rep = evaluate_probe_results("gfx1201", true, f16.data(), iu8.data(), 0.1);
    EXPECT(!rep.ok());
    EXPECT(rep.f16.first_failed_case == 3);

    // 4. Missing gfx12 device code.
    fill_rdna4_reference(f16, iu8);
    rep = evaluate_probe_results("gfx1201", false, f16.data(), iu8.data(), 0.1);
    EXPECT(!rep.ok());
    EXPECT(rep.reason == "binary_missing_gfx12_code");
}

void test_non_hip_host_fallback() {
    const ProbeReport rep = run_probe();
    EXPECT(rep.status == ProbeStatus::SkippedNonHip);
    EXPECT(rep.ok());
    EXPECT(format_probe_line(rep).find("WMMA_PROBE status=skip backend=cuda arch=non_hip") == 0);
}

}  // namespace

int main() {
    test_arch_detection();
    test_basis_mapping_geometry();
    test_pass_case();
    test_rdna3_interleaved_layout_fails_fast();
    test_transposed_ab_fails_fast();
    test_duplicate_zero_and_wrong_value_failures();
    test_non_hip_host_fallback();
    if (g_failures) {
        std::fprintf(stderr, "hip_wmma_probe_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("hip_wmma_probe_test: PASS\n");
    return 0;
}
