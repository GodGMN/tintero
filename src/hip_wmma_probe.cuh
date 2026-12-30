#pragma once

// Clean-room startup WMMA layout probe for AMD RDNA 4 (gfx12*) Wave32 targets.
//
// Verifies the hardware fragment-to-output mapping for both 16x16x16 WMMA ops used by Tintero on gfx12*:
//   - FP16 -> FP32: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
//   - INT8 -> INT32: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12
//
// Each probe executes 6 single-1 basis products A[r][k] * B[c][k] (all other entries 0) without loading any
// model weights, and confirms that the unique non-zero output lands at the expected RDNA 4 Wave32 slot:
//   input lane  = ((k >> 3) << 4) | idx, element = k & 7    (idx = r for A, idx = c for B)
//   output lane = ((r >> 3) << 4) | c,   comp    = r & 7

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef STRATA_USE_HIP
#include <hip/hip_runtime.h>
#endif

namespace tintero::hip_wmma {

constexpr int kWaveSize = 32;
constexpr int kCompsPerLane = 8;
constexpr int kWaveOutputs = kWaveSize * kCompsPerLane;  // 256 elements (16x16)
constexpr int kBasisCount = 6;

struct BasisCase {
    int r;
    int c;
    int k;
    int expected_lane;
    int expected_comp;
};

constexpr int expected_output_lane(int r, int c) {
    return ((r >> 3) << 4) | (c & 15);
}

constexpr int expected_output_comp(int r) {
    return r & 7;
}

constexpr int expected_input_lane(int idx, int k) {
    return ((k >> 3) << 4) | (idx & 15);
}

constexpr int expected_input_elem(int k) {
    return k & 7;
}

// Six orthogonal basis products covering origin, column bit, row-component stride (distinguishes
// gfx12 contiguous half-wave rows from gfx11 interleaved even/odd rows), upper half-wave row bit,
// upper low-half k boundary, and high-half k boundary.
constexpr std::array<BasisCase, kBasisCount> kBasisCases = {{
    {0, 0, 0, expected_output_lane(0, 0), expected_output_comp(0)},
    {0, 1, 0, expected_output_lane(0, 1), expected_output_comp(0)},
    {1, 0, 0, expected_output_lane(1, 0), expected_output_comp(1)},
    {8, 0, 0, expected_output_lane(8, 0), expected_output_comp(8)},
    {7, 15, 7, expected_output_lane(7, 15), expected_output_comp(7)},
    {15, 9, 15, expected_output_lane(15, 9), expected_output_comp(15)},
}};

enum class ProbeStatus {
    Pass,
    Fail,
    SkippedNonHip,
    SkippedNotRdna4,
    SkippedByEnv,
};

struct OpSummary {
    const char* name = "";
    int passed = 0;
    int total = kBasisCount;
    int first_failed_case = -1;
    int observed_lane = -1;
    int observed_comp = -1;
    int nonzero_count = 0;
    double observed_value = 0.0;
    std::string detail;
};

struct ProbeReport {
    ProbeStatus status = ProbeStatus::SkippedNonHip;
    std::string backend = "cuda";
    std::string arch = "none";
    std::string reason;
    OpSummary f16{"f16", 0, kBasisCount, -1, -1, -1, 0, 0.0, {}};
    OpSummary iu8{"iu8", 0, kBasisCount, -1, -1, -1, 0, 0.0, {}};
    double elapsed_ms = 0.0;

    bool ok() const { return status != ProbeStatus::Fail; }
};

inline bool is_rdna4_arch(const char* gcn_arch_name) {
    if (!gcn_arch_name) return false;
    return std::strncmp(gcn_arch_name, "gfx12", 5) == 0;
}

inline std::string sanitize_arch_token(const char* gcn_arch_name) {
    if (!gcn_arch_name || !*gcn_arch_name) return "unknown";
    std::string out;
    for (const char* p = gcn_arch_name; *p && out.size() < 48; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (ch == ':' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') break;
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
            ch == '_' || ch == '-') {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out.empty() ? "unknown" : out;
}

inline const char* status_name(ProbeStatus status) {
    switch (status) {
        case ProbeStatus::Pass: return "pass";
        case ProbeStatus::Fail: return "fail";
        case ProbeStatus::SkippedNonHip:
        case ProbeStatus::SkippedNotRdna4:
        case ProbeStatus::SkippedByEnv:
            return "skip";
    }
    return "fail";
}

// Host-side evaluator for a 6-case basis output grid [kBasisCount * kWaveOutputs],
// laid out as out[case_idx * 256 + lane * 8 + comp].
template <typename T>
inline OpSummary evaluate_basis_grid(const char* op_name, const T* out, double tol = 0.0) {
    OpSummary summary;
    summary.name = op_name;
    summary.total = kBasisCount;
    for (int idx = 0; idx < kBasisCount; ++idx) {
        const BasisCase& bc = kBasisCases[idx];
        const T* wave = out + idx * kWaveOutputs;
        int nonzero = 0;
        int first_nz_lane = -1;
        int first_nz_comp = -1;
        double first_nz_val = 0.0;
        int unexpected_lane = -1;
        int unexpected_comp = -1;
        double unexpected_val = 0.0;

        for (int lane = 0; lane < kWaveSize; ++lane) {
            for (int comp = 0; comp < kCompsPerLane; ++comp) {
                const double v = static_cast<double>(wave[lane * kCompsPerLane + comp]);
                const bool is_nz = !std::isfinite(v) || std::fabs(v) > tol;
                if (is_nz) {
                    ++nonzero;
                    if (first_nz_lane < 0) {
                        first_nz_lane = lane;
                        first_nz_comp = comp;
                        first_nz_val = v;
                    }
                    if ((lane != bc.expected_lane || comp != bc.expected_comp) && unexpected_lane < 0) {
                        unexpected_lane = lane;
                        unexpected_comp = comp;
                        unexpected_val = v;
                    }
                }
            }
        }

        const double expected_slot_val =
            static_cast<double>(wave[bc.expected_lane * kCompsPerLane + bc.expected_comp]);
        const bool slot_ok = std::isfinite(expected_slot_val) && std::fabs(expected_slot_val - 1.0) <= tol;
        if (slot_ok && nonzero == 1) {
            ++summary.passed;
        } else if (summary.first_failed_case < 0) {
            summary.first_failed_case = idx;
            summary.nonzero_count = nonzero;
            if (unexpected_lane >= 0) {
                summary.observed_lane = unexpected_lane;
                summary.observed_comp = unexpected_comp;
                summary.observed_value = unexpected_val;
            } else if (first_nz_lane >= 0) {
                summary.observed_lane = first_nz_lane;
                summary.observed_comp = first_nz_comp;
                summary.observed_value = first_nz_val;
            } else {
                summary.observed_lane = bc.expected_lane;
                summary.observed_comp = bc.expected_comp;
                summary.observed_value = expected_slot_val;
            }
            char buf[256];
            if (nonzero == 0) {
                std::snprintf(
                    buf, sizeof(buf),
                    "%s basis[%d] A[%d][%d]*B[%d][%d]: expected (lane=%d,comp=%d)=1, observed all zeros",
                    op_name, idx, bc.r, bc.k, bc.c, bc.k, bc.expected_lane, bc.expected_comp);
            } else if (nonzero == 1 && (summary.observed_lane != bc.expected_lane ||
                                        summary.observed_comp != bc.expected_comp)) {
                std::snprintf(
                    buf, sizeof(buf),
                    "%s basis[%d] A[%d][%d]*B[%d][%d]: expected (lane=%d,comp=%d)=1, observed (lane=%d,comp=%d)=%.4g",
                    op_name, idx, bc.r, bc.k, bc.c, bc.k, bc.expected_lane, bc.expected_comp,
                    summary.observed_lane, summary.observed_comp, summary.observed_value);
            } else {
                std::snprintf(
                    buf, sizeof(buf),
                    "%s basis[%d] A[%d][%d]*B[%d][%d]: expected unique (lane=%d,comp=%d)=1, "
                    "observed expected_slot=%.4g nonzero=%d first_unexpected=(lane=%d,comp=%d,val=%.4g)",
                    op_name, idx, bc.r, bc.k, bc.c, bc.k, bc.expected_lane, bc.expected_comp,
                    expected_slot_val, nonzero, summary.observed_lane, summary.observed_comp, summary.observed_value);
            }
            summary.detail = buf;
        }
    }
    return summary;
}

inline ProbeReport evaluate_probe_results(const char* gcn_arch_name,
                                          bool compiled_for_gfx12,
                                          const float* f16_grid,
                                          const int32_t* iu8_grid,
                                          double elapsed_ms) {
    ProbeReport report;
    report.backend = "hip";
    report.arch = sanitize_arch_token(gcn_arch_name);
    report.elapsed_ms = elapsed_ms;
    if (!compiled_for_gfx12) {
        report.status = ProbeStatus::Fail;
        report.reason = "binary_missing_gfx12_code";
        report.f16.detail = "HIP binary was not compiled with gfx12 device code; rebuild with -DCMAKE_HIP_ARCHITECTURES=gfx1201";
        report.iu8.detail = report.f16.detail;
        return report;
    }
    report.f16 = evaluate_basis_grid<float>("f16", f16_grid, 1e-6);
    report.iu8 = evaluate_basis_grid<int32_t>("iu8", iu8_grid, 0.0);
    if (report.f16.passed == kBasisCount && report.iu8.passed == kBasisCount) {
        report.status = ProbeStatus::Pass;
    } else {
        report.status = ProbeStatus::Fail;
        report.reason = "layout_mismatch";
    }
    return report;
}

inline std::string format_probe_line(const ProbeReport& report) {
    char head[256];
    std::snprintf(
        head, sizeof(head),
        "WMMA_PROBE status=%s backend=%s arch=%s f16=%d/%d iu8=%d/%d elapsed_ms=%.3f",
        status_name(report.status), report.backend.c_str(), report.arch.c_str(),
        report.f16.passed, report.f16.total, report.iu8.passed, report.iu8.total, report.elapsed_ms);
    std::string out(head);
    if (!report.reason.empty()) {
        out += " reason=";
        out += report.reason;
    }
    return out;
}

inline std::string format_startup_diagnostic(const ProbeReport& report) {
    if (report.status == ProbeStatus::Pass) {
        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "tintero: RDNA 4 WMMA probe PASS (%s, f16=%d/%d, iu8=%d/%d, %.2f ms)",
            report.arch.c_str(), report.f16.passed, report.f16.total,
            report.iu8.passed, report.iu8.total, report.elapsed_ms);
        return buf;
    }
    std::string msg = "tintero: RDNA 4 WMMA probe FAIL (" + report.arch;
    if (!report.reason.empty()) msg += ", reason=" + report.reason;
    msg += ")";
    if (!report.f16.detail.empty()) msg += "\n  " + report.f16.detail;
    if (!report.iu8.detail.empty() && report.iu8.detail != report.f16.detail) msg += "\n  " + report.iu8.detail;
    return msg;
}

#ifdef STRATA_USE_HIP

__global__ void rdna4_wmma_basis_probe_kernel(float* f16_out, int32_t* iu8_out, int32_t* compiled_gfx12) {
    const int idx = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (idx == 0 && lane == 0) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        *compiled_gfx12 = 1;
#else
        *compiled_gfx12 = 0;
#endif
    }
    if (idx >= kBasisCount) return;

#if defined(__gfx1200__) || defined(__gfx1201__)
    static constexpr int kR[kBasisCount] = {0, 0, 1, 8, 7, 15};
    static constexpr int kC[kBasisCount] = {0, 1, 0, 0, 15, 9};
    static constexpr int kK[kBasisCount] = {0, 0, 0, 0, 7, 15};

    const int r = kR[idx];
    const int c = kC[idx];
    const int k = kK[idx];
    const int a_lane = ((k >> 3) << 4) | r;
    const int b_lane = ((k >> 3) << 4) | c;
    const int k_elem = k & 7;

    {
        using Half8 = _Float16 __attribute__((ext_vector_type(8)));
        using Float8 = float __attribute__((ext_vector_type(8)));
        Half8 a{};
        Half8 b{};
        Float8 acc{};
        if (lane == a_lane) a[k_elem] = static_cast<_Float16>(1.0f);
        if (lane == b_lane) b[k_elem] = static_cast<_Float16>(1.0f);
        Float8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        float* dst = f16_out + idx * kWaveOutputs + lane * kCompsPerLane;
        #pragma unroll
        for (int i = 0; i < kCompsPerLane; ++i) dst[i] = d[i];
    }

    {
        using Int2 = int __attribute__((ext_vector_type(2)));
        using Int8 = int __attribute__((ext_vector_type(8)));
        int8_t a_bytes[8] = {};
        int8_t b_bytes[8] = {};
        if (lane == a_lane) a_bytes[k_elem] = 1;
        if (lane == b_lane) b_bytes[k_elem] = 1;
        Int2 a_vec{};
        Int2 b_vec{};
        __builtin_memcpy(&a_vec, a_bytes, sizeof(a_vec));
        __builtin_memcpy(&b_vec, b_bytes, sizeof(b_vec));
        Int8 d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_vec, true, b_vec, Int8{}, false);
        int32_t* dst = iu8_out + idx * kWaveOutputs + lane * kCompsPerLane;
        #pragma unroll
        for (int i = 0; i < kCompsPerLane; ++i) dst[i] = static_cast<int32_t>(d[i]);
    }
#else
    float* fdst = f16_out + idx * kWaveOutputs + lane * kCompsPerLane;
    int32_t* idst = iu8_out + idx * kWaveOutputs + lane * kCompsPerLane;
    #pragma unroll
    for (int i = 0; i < kCompsPerLane; ++i) {
        fdst[i] = 0.0f;
        idst[i] = 0;
    }
#endif
}

inline ProbeReport run_probe(int device = 0, bool honor_skip_env = false) {
    ProbeReport report;
    report.backend = "hip";

    int count = 0;
    const hipError_t cnt_err = hipGetDeviceCount(&count);
    if (cnt_err != hipSuccess || count <= 0) {
        report.status = ProbeStatus::Fail;
        report.arch = "none";
        report.reason = "no_hip_device";
        report.f16.detail = cnt_err != hipSuccess ? hipGetErrorString(cnt_err) : "no HIP device found";
        return report;
    }
    if (device < 0 || device >= count) device = 0;

    hipDeviceProp_t props{};
    const hipError_t prop_err = hipGetDeviceProperties(&props, device);
    if (prop_err != hipSuccess) {
        report.status = ProbeStatus::Fail;
        report.arch = "unknown";
        report.reason = "device_query_failed";
        report.f16.detail = hipGetErrorString(prop_err);
        return report;
    }
    report.arch = sanitize_arch_token(props.gcnArchName);

    if (!is_rdna4_arch(props.gcnArchName)) {
        report.status = ProbeStatus::SkippedNotRdna4;
        report.reason = "not_rdna4";
        return report;
    }

    if (honor_skip_env) {
        if (const char* skip = std::getenv("TINTERO_SKIP_WMMA_PROBE"); skip && std::atoi(skip) != 0) {
            report.status = ProbeStatus::SkippedByEnv;
            report.reason = "skipped_by_env";
            return report;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    float* d_f16 = nullptr;
    int32_t* d_iu8 = nullptr;
    int32_t* d_compiled = nullptr;
    const size_t f16_bytes = size_t(kBasisCount) * kWaveOutputs * sizeof(float);
    const size_t iu8_bytes = size_t(kBasisCount) * kWaveOutputs * sizeof(int32_t);

    auto cleanup = [&] {
        if (d_f16) (void)hipFree(d_f16);
        if (d_iu8) (void)hipFree(d_iu8);
        if (d_compiled) (void)hipFree(d_compiled);
    };
    auto fail_hip = [&](const char* what, hipError_t err) -> ProbeReport {
        cleanup();
        report.status = ProbeStatus::Fail;
        report.reason = "hip_runtime_error";
        report.f16.detail = std::string(what) + ": " + hipGetErrorString(err);
        report.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return report;
    };

    if (hipError_t e = hipSetDevice(device); e != hipSuccess) return fail_hip("hipSetDevice", e);
    if (hipError_t e = hipMalloc(&d_f16, f16_bytes); e != hipSuccess) return fail_hip("hipMalloc(f16)", e);
    if (hipError_t e = hipMalloc(&d_iu8, iu8_bytes); e != hipSuccess) return fail_hip("hipMalloc(iu8)", e);
    if (hipError_t e = hipMalloc(&d_compiled, sizeof(int32_t)); e != hipSuccess) return fail_hip("hipMalloc(flag)", e);
    if (hipError_t e = hipMemset(d_f16, 0, f16_bytes); e != hipSuccess) return fail_hip("hipMemset(f16)", e);
    if (hipError_t e = hipMemset(d_iu8, 0, iu8_bytes); e != hipSuccess) return fail_hip("hipMemset(iu8)", e);
    if (hipError_t e = hipMemset(d_compiled, 0, sizeof(int32_t)); e != hipSuccess) return fail_hip("hipMemset(flag)", e);

    hipLaunchKernelGGL(rdna4_wmma_basis_probe_kernel, dim3(kBasisCount), dim3(kWaveSize), 0, 0,
                       d_f16, d_iu8, d_compiled);
    if (hipError_t e = hipGetLastError(); e != hipSuccess) return fail_hip("kernel launch", e);
    if (hipError_t e = hipDeviceSynchronize(); e != hipSuccess) return fail_hip("hipDeviceSynchronize", e);

    std::array<float, kBasisCount * kWaveOutputs> h_f16{};
    std::array<int32_t, kBasisCount * kWaveOutputs> h_iu8{};
    int32_t h_compiled = 0;
    if (hipError_t e = hipMemcpy(h_f16.data(), d_f16, f16_bytes, hipMemcpyDeviceToHost); e != hipSuccess)
        return fail_hip("hipMemcpy(f16)", e);
    if (hipError_t e = hipMemcpy(h_iu8.data(), d_iu8, iu8_bytes, hipMemcpyDeviceToHost); e != hipSuccess)
        return fail_hip("hipMemcpy(iu8)", e);
    if (hipError_t e = hipMemcpy(&h_compiled, d_compiled, sizeof(int32_t), hipMemcpyDeviceToHost); e != hipSuccess)
        return fail_hip("hipMemcpy(flag)", e);

    cleanup();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return evaluate_probe_results(props.gcnArchName, h_compiled != 0, h_f16.data(), h_iu8.data(), elapsed_ms);
}

#else

inline ProbeReport run_probe(int = 0, bool = false) {
    ProbeReport report;
    report.status = ProbeStatus::SkippedNonHip;
    report.backend = "cuda";
    report.arch = "non_hip";
    report.reason = "non_hip_backend";
    return report;
}

#endif  // STRATA_USE_HIP

// CLI entry point for `tintero --wmma-probe` and `tintero-glimmer --wmma-probe`.
inline int run_cli_probe(int device = 0) {
    const ProbeReport report = run_probe(device, /*honor_skip_env=*/false);
    std::printf("%s\n", format_probe_line(report).c_str());
    std::fflush(stdout);
    if (!report.ok()) {
        std::fprintf(stderr, "%s\n", format_startup_diagnostic(report).c_str());
        std::fflush(stderr);
        return 1;
    }
    return 0;
}

}  // namespace tintero::hip_wmma
