// Isolated AMD HIP GPU test for Block-16 native f16->f32 WMMA GatedDeltaNet prefill
// with power-of-two tile scaling and FP32 -> (f16 hi, f16 lo) operand splitting.
//
// Validates qwen4::gdn_wmma::launch_prefill (src/qwen4/recurrent_wmma.cuh) directly on
// gfx1100 (RDNA 3) and gfx1201 (RDNA 4) against an exact FP64 sequential reference
// without requiring model weights. Exits with code 77 on unsupported devices.

#include "../src/qwen4/recurrent_wmma.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(STRATA_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int kDim = qwen4::gdn_wmma::kStateDim;
constexpr int kBT = qwen4::gdn_wmma::kBlockTokens;

void check_hip(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(status));
        std::exit(1);
    }
}

template <typename T>
T* upload(const std::vector<T>& data, const char* what) {
    T* ptr = nullptr;
    check_hip(hipMalloc(&ptr, data.size() * sizeof(T)), what);
    check_hip(hipMemcpy(ptr, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice), what);
    return ptr;
}

double host_sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double host_softplus(double x) {
    return std::fmax(x, 0.0) + std::log1p(std::exp(-std::fabs(x)));
}

void reference_gdn_fp64(const std::vector<float>& qkv, size_t qkv_stride,
                        const std::vector<float>& beta_buf, size_t ba_stride,
                        const std::vector<float>& alpha_buf, size_t alpha_stride,
                        const std::vector<float>& dt, const std::vector<float>& ssm_a,
                        const std::vector<float>& S0, int key_heads, int value_heads, int M,
                        std::vector<double>& O_ref, std::vector<double>& S_ref) {
    const int key_width = key_heads * kDim;
    const int val_width = value_heads * kDim;
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(kDim));

    S_ref.resize(S0.size());
    for (size_t i = 0; i < S0.size(); ++i) S_ref[i] = static_cast<double>(S0[i]);
    O_ref.assign(size_t(M) * val_width, 0.0);

    for (int h = 0; h < value_heads; ++h) {
        const int kh = h % key_heads;
        const double a_h = static_cast<double>(ssm_a[h]);
        const double dt_h = static_cast<double>(dt[h]);
        double* S_h = S_ref.data() + size_t(h) * kDim * kDim;
        for (int m = 0; m < M; ++m) {
            const float* row = qkv.data() + size_t(m) * qkv_stride;
            const float* q = row + kh * kDim;
            const float* k = row + key_width + kh * kDim;
            const float* v = row + 2 * key_width + h * kDim;
            const double al = static_cast<double>(alpha_buf[size_t(m) * alpha_stride + h]);
            const double bt = static_cast<double>(beta_buf[size_t(m) * ba_stride + h]);
            const double decay = std::exp(a_h * host_softplus(al + dt_h));
            const double upd = host_sigmoid(bt);
            for (int j = 0; j < kDim; ++j) {
                double* s_row = S_h + size_t(j) * kDim;
                double pred = 0.0;
                for (int i = 0; i < kDim; ++i) {
                    s_row[i] *= decay;
                    pred += s_row[i] * static_cast<double>(k[i]);
                }
                const double delta = (static_cast<double>(v[j]) - pred) * upd;
                double y = 0.0;
                for (int i = 0; i < kDim; ++i) {
                    s_row[i] += delta * static_cast<double>(k[i]);
                    y += s_row[i] * static_cast<double>(q[i]);
                }
                O_ref[size_t(m) * val_width + h * kDim + j] = y * q_scale;
            }
        }
    }
}

struct GpuCase {
    const char* name;
    int key_heads;
    int value_heads;
    int M;
    float s_scale;
    float v_scale;
    float a_lo;
    float a_hi;
    float alpha_lo;
    float alpha_hi;
    bool merged_layout;
    bool spike_decay;
    double tol_o;
    double tol_s;
};

void run_gpu_case(const GpuCase& cfg, std::mt19937& rng) {
    const int key_width = cfg.key_heads * kDim;
    const int val_width = cfg.value_heads * kDim;
    const int ssm_ch = 2 * key_width + val_width;
    const size_t qkv_stride = cfg.merged_layout ? size_t(ssm_ch + val_width) : size_t(ssm_ch);
    const size_t ba_stride = cfg.merged_layout ? size_t(2 * cfg.value_heads) : size_t(cfg.value_heads);

    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> dist_a(cfg.a_lo, cfg.a_hi);
    std::uniform_real_distribution<float> dist_al(cfg.alpha_lo, cfg.alpha_hi);
    std::uniform_real_distribution<float> dist_bt(-2.5f, 2.5f);
    std::uniform_real_distribution<float> dist_dt(-1.0f, 1.0f);

    std::vector<float> qkv(size_t(cfg.M) * qkv_stride, 0.0f);
    std::vector<float> beta_buf(size_t(cfg.M) * ba_stride, 0.0f);
    std::vector<float> alpha_buf(cfg.merged_layout ? 1 : size_t(cfg.M) * ba_stride, 0.0f);
    std::vector<float> dt(cfg.value_heads), ssm_a(cfg.value_heads);
    std::vector<float> S0(size_t(cfg.value_heads) * kDim * kDim);

    for (int h = 0; h < cfg.value_heads; ++h) {
        dt[h] = dist_dt(rng);
        ssm_a[h] = dist_a(rng);
    }
    for (float& x : S0) x = norm(rng) * cfg.s_scale;

    for (int m = 0; m < cfg.M; ++m) {
        float* row = qkv.data() + size_t(m) * qkv_stride;
        for (int kh = 0; kh < cfg.key_heads; ++kh) {
            double nq = 0.0, nk = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const float qv = norm(rng);
                const float kv = norm(rng);
                row[kh * kDim + d] = qv;
                row[key_width + kh * kDim + d] = kv;
                nq += double(qv) * double(qv);
                nk += double(kv) * double(kv);
            }
            const float iq = static_cast<float>(1.0 / std::sqrt(nq + 1e-6));
            const float ik = static_cast<float>(1.0 / std::sqrt(nk + 1e-6));
            for (int d = 0; d < kDim; ++d) {
                row[kh * kDim + d] *= iq;
                row[key_width + kh * kDim + d] *= ik;
            }
        }
        for (int i = 0; i < val_width; ++i) row[2 * key_width + i] = norm(rng) * cfg.v_scale;
        for (int h = 0; h < cfg.value_heads; ++h) {
            const float bt = dist_bt(rng);
            float al = dist_al(rng);
            if (cfg.spike_decay && (m % 16 == 0 || m == 8)) al = 60.0f;
            beta_buf[size_t(m) * ba_stride + h] = bt;
            if (cfg.merged_layout) {
                beta_buf[size_t(m) * ba_stride + cfg.value_heads + h] = al;
            } else {
                alpha_buf[size_t(m) * ba_stride + h] = al;
            }
        }
    }

    const std::vector<float>& alpha_ref_vec = cfg.merged_layout ? beta_buf : alpha_buf;
    const size_t alpha_off = cfg.merged_layout ? size_t(cfg.value_heads) : 0;

    std::vector<double> O_ref, S_ref;
    {
        std::vector<float> alpha_view(size_t(cfg.M) * ba_stride);
        for (int m = 0; m < cfg.M; ++m) {
            for (int h = 0; h < cfg.value_heads; ++h) {
                alpha_view[size_t(m) * ba_stride + h] = alpha_ref_vec[size_t(m) * ba_stride + alpha_off + h];
            }
        }
        reference_gdn_fp64(qkv, qkv_stride, beta_buf, ba_stride, alpha_view, ba_stride,
                           dt, ssm_a, S0, cfg.key_heads, cfg.value_heads, cfg.M, O_ref, S_ref);
    }

    const int n_chunks = (cfg.M + kBT - 1) / kBT;
    const size_t mat_elems = size_t(cfg.value_heads) * n_chunks * kBT * kDim;
    const size_t m_elems = size_t(cfg.value_heads) * n_chunks * kBT * kBT;
    const size_t out_padded = size_t(n_chunks * kBT + 2) * val_width;
    const float kSentinel = -321.5f;
    std::vector<float> out_init(out_padded, kSentinel);

    float* d_qkv = upload(qkv, "qkv");
    float* d_beta = upload(beta_buf, "beta");
    float* d_alpha = cfg.merged_layout ? (d_beta + cfg.value_heads) : upload(alpha_buf, "alpha");
    float* d_dt = upload(dt, "dt");
    float* d_a = upload(ssm_a, "ssm_a");
    float* d_state = upload(S0, "state");
    float* d_out = upload(out_init, "out");

    __half *d_W_hi = nullptr, *d_W_lo = nullptr, *d_M = nullptr;
    float* d_U = nullptr;
    qwen4::gdn_wmma::ChunkMeta* d_meta = nullptr;
    check_hip(hipMalloc(&d_W_hi, mat_elems * sizeof(__half)), "W_hi");
    check_hip(hipMalloc(&d_W_lo, mat_elems * sizeof(__half)), "W_lo");
    check_hip(hipMalloc(&d_U, mat_elems * sizeof(float)), "U");
    check_hip(hipMalloc(&d_M, 2 * m_elems * sizeof(__half)), "M");
    check_hip(hipMalloc(&d_meta, size_t(cfg.value_heads) * n_chunks * sizeof(qwen4::gdn_wmma::ChunkMeta)), "meta");

    qwen4::gdn_wmma::launch_prefill(
        d_qkv, qkv_stride, d_beta, ba_stride, d_alpha, ba_stride, d_dt, d_a,
        d_W_hi, d_W_lo, d_U, d_M, d_M + m_elems, d_meta, d_state, d_out,
        cfg.key_heads, cfg.value_heads, cfg.M, nullptr);
    check_hip(hipGetLastError(), "launch_prefill");
    check_hip(hipDeviceSynchronize(), "sync");

    std::vector<float> O_got(out_padded);
    std::vector<float> S_got(S0.size());
    check_hip(hipMemcpy(O_got.data(), d_out, out_padded * sizeof(float), hipMemcpyDeviceToHost), "copy out");
    check_hip(hipMemcpy(S_got.data(), d_state, S0.size() * sizeof(float), hipMemcpyDeviceToHost), "copy state");

    // Check sentinel guard rows beyond M for any out-of-bounds tail writes.
    for (size_t i = size_t(cfg.M) * val_width; i < out_padded; ++i) {
        if (O_got[i] != kSentinel) {
            std::fprintf(stderr, "%s: tail overwrite at index %zu (got %g)\n", cfg.name, i, double(O_got[i]));
            std::exit(1);
        }
    }

    double o_err2 = 0.0, o_ref2 = 0.0, s_err2 = 0.0, s_ref2 = 0.0;
    for (size_t i = 0; i < O_ref.size(); ++i) {
        if (!std::isfinite(O_got[i])) {
            std::fprintf(stderr, "%s: non-finite O[%zu]\n", cfg.name, i);
            std::exit(1);
        }
        const double diff = double(O_got[i]) - O_ref[i];
        o_err2 += diff * diff;
        o_ref2 += O_ref[i] * O_ref[i];
    }
    for (size_t i = 0; i < S_ref.size(); ++i) {
        if (!std::isfinite(S_got[i])) {
            std::fprintf(stderr, "%s: non-finite S[%zu]\n", cfg.name, i);
            std::exit(1);
        }
        const double diff = double(S_got[i]) - S_ref[i];
        s_err2 += diff * diff;
        s_ref2 += S_ref[i] * S_ref[i];
    }
    const double o_rel = std::sqrt(o_err2) / (std::sqrt(o_ref2) + 1e-35);
    const double s_rel = std::sqrt(s_err2) / (std::sqrt(s_ref2) + 1e-35);
    std::printf("  %-24s M=%4d H=%d/%d  O_rel=%.3e  S_rel=%.3e\n",
                cfg.name, cfg.M, cfg.key_heads, cfg.value_heads, o_rel, s_rel);
    if (o_rel > cfg.tol_o || s_rel > cfg.tol_s) {
        std::fprintf(stderr, "%s FAILED tolerance (tol_o=%.3e, tol_s=%.3e)\n", cfg.name, cfg.tol_o, cfg.tol_s);
        std::exit(1);
    }

    check_hip(hipFree(d_qkv), "free qkv");
    check_hip(hipFree(d_beta), "free beta");
    if (!cfg.merged_layout) check_hip(hipFree(d_alpha), "free alpha");
    check_hip(hipFree(d_dt), "free dt");
    check_hip(hipFree(d_a), "free a");
    check_hip(hipFree(d_state), "free state");
    check_hip(hipFree(d_out), "free out");
    check_hip(hipFree(d_W_hi), "free W_hi");
    check_hip(hipFree(d_W_lo), "free W_lo");
    check_hip(hipFree(d_U), "free U");
    check_hip(hipFree(d_M), "free M");
    check_hip(hipFree(d_meta), "free meta");
}

}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    if (!qwen4::gdn_wmma::available()) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            std::printf("qwen4_gdn_wmma_test: unsupported arch %s, skipping\n", prop.gcnArchName);
        }
        return 77;
    }

    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, 0), "device props");
    std::printf("qwen4_gdn_wmma_test: running on %s\n", prop.gcnArchName);

    std::mt19937 rng(20261221);
    const GpuCase cases[] = {
        {"len_1_unmerged", 2, 4, 1, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, false, false, 3e-6, 3e-6},
        {"len_7_merged", 2, 4, 7, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"len_15_merged", 2, 4, 15, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"len_16_exact", 2, 4, 16, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"len_17_tail", 2, 4, 17, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, false, false, 3e-6, 3e-6},
        {"len_31_tail", 2, 4, 31, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"len_65_multihead", 2, 4, 65, 0.5f, 1.0f, -0.5f, -0.05f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"zero_init_state", 2, 4, 33, 0.0f, 1.0f, -0.4f, -0.02f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"tiny_state_1e-8", 2, 4, 49, 1e-8f, 1e-8f, -0.3f, -0.01f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"tiny_state_1e-25", 2, 4, 35, 1e-25f, 1e-25f, -0.3f, -0.01f, -1.0f, 1.0f, false, false, 3e-6, 3e-6},
        {"large_state_1e4", 2, 4, 35, 1e4f, 1e4f, -0.3f, -0.01f, -1.0f, 1.0f, true, false, 3e-6, 3e-6},
        {"extreme_decay", 2, 4, 63, 1.0f, 1.0f, -4.0f, -1.5f, 2.0f, 6.0f, true, false, 3e-6, 3e-6},
        {"spike_decay", 2, 4, 53, 1.0f, 1.0f, -2.5f, -1.5f, -3.0f, -1.0f, true, true, 3e-6, 3e-6},
        {"pure_decay_v0", 2, 4, 35, 1.0f, 0.0f, -1.5f, -0.5f, 0.5f, 2.0f, true, false, 3e-6, 2e-5},
        {"slow_decay_2048", 1, 2, 2048, 0.25f, 1.0f, -1e-4f, -1e-5f, -2.0f, 0.5f, true, false, 1e-5, 1e-5},
    };
    for (const auto& cfg : cases) run_gpu_case(cfg, rng);

    std::printf("qwen4_gdn_wmma_test: all %zu GPU cases passed\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
#else
int main() {
    std::printf("qwen4_gdn_wmma_test: HIP backend not enabled, skipping\n");
    return 77;
}
#endif
