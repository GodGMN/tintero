// Host FP64 reference test for the clean-room Block-16 power-of-two scaled hi+lo WMMA
// GatedDeltaNet formulation in src/qwen4/recurrent_wmma.cuh.
// Runs on any host CPU (no GPU or model weights required).

#include "../src/qwen4/recurrent_wmma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using qwen4::gdn_wmma::Pow2Scale;
using qwen4::gdn_wmma::compute_pow2_scale;
using qwen4::gdn_wmma::host_block16_hilo_head;
using qwen4::gdn_wmma::host_split_hilo;
using qwen4::gdn_wmma::kStateDim;

void fail(const char* msg) {
    std::fprintf(stderr, "qwen4_gdn_wmma_host_test FAIL: %s\n", msg);
    std::exit(1);
}

void gdn_reference_fp64(const std::vector<float>& S0, const std::vector<float>& Q,
                        const std::vector<float>& K, const std::vector<float>& V,
                        const std::vector<float>& g, const std::vector<float>& beta,
                        int M, std::vector<double>& O_ref, std::vector<double>& S_ref) {
    constexpr int D = kStateDim;
    S_ref.assign(D * D, 0.0);
    for (int i = 0; i < D * D; ++i) S_ref[i] = static_cast<double>(S0[i]);
    O_ref.assign(size_t(M) * D, 0.0);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(D));

    for (int m = 0; m < M; ++m) {
        const double decay = std::exp(static_cast<double>(g[m]));
        const double upd = static_cast<double>(beta[m]);
        const float* qm = Q.data() + size_t(m) * D;
        const float* km = K.data() + size_t(m) * D;
        const float* vm = V.data() + size_t(m) * D;
        for (int j = 0; j < D; ++j) {
            double* row = S_ref.data() + size_t(j) * D;
            double pred = 0.0;
            for (int i = 0; i < D; ++i) {
                row[i] *= decay;
                pred += row[i] * static_cast<double>(km[i]);
            }
            const double delta = (static_cast<double>(vm[j]) - pred) * upd;
            double y = 0.0;
            for (int i = 0; i < D; ++i) {
                row[i] += delta * static_cast<double>(km[i]);
                y += row[i] * static_cast<double>(qm[i]);
            }
            O_ref[size_t(m) * D + j] = y * q_scale;
        }
    }
}

void test_pow2_scale_and_split() {
    // Zero stays unscaled.
    {
        const Pow2Scale s = compute_pow2_scale(0.0f);
        if (s.fwd != 1.0f || s.inv != 1.0f) fail("zero scale must be 1.0");
    }
    // Non-finite stays unscaled (no NaN/Inf bit synthesis).
    {
        const Pow2Scale s_inf = compute_pow2_scale(std::numeric_limits<float>::infinity());
        const Pow2Scale s_nan = compute_pow2_scale(std::numeric_limits<float>::quiet_NaN());
        if (s_inf.fwd != 1.0f || s_inf.inv != 1.0f || s_nan.fwd != 1.0f || s_nan.inv != 1.0f) {
            fail("non-finite scale must be 1.0");
        }
    }
    // Sweep magnitudes across the full IEEE-754 FP32 normal range and subnormals.
    const float mags[] = {1e-40f, 1e-37f, 1e-30f, 1e-20f, 1e-8f, 1e-4f, 1.0f, 17.3f, 1e4f, 1e18f, 1e34f};
    for (float m : mags) {
        const Pow2Scale s = compute_pow2_scale(m);
        if (!std::isfinite(s.fwd) || !std::isfinite(s.inv) || s.fwd <= 0.0f || s.inv <= 0.0f) {
            fail("scale must be positive finite");
        }
        if (std::fabs(s.fwd * s.inv - 1.0f) != 0.0f) {
            fail("fwd * inv must be exact 1.0");
        }
        const float scaled = m * s.fwd;
        if (!std::isfinite(scaled) || scaled > 4096.0f) {
            fail("scaled max exceeds safe FP16 ceiling");
        }
        if (m >= 1e-31f && m <= 1e37f) {
            if (scaled < 1024.0f || scaled >= 2048.0f) {
                std::fprintf(stderr, "m=%g scaled=%g\n", double(m), double(scaled));
                fail("normal-range magnitude did not land in [1024, 2048)");
            }
            // Check hi+lo reconstruction accuracy across values within 1e-3 of tile max.
            const float samples[] = {m, -m, m * 0.3712345f, -m * 0.0123456f, m * 1.234e-3f};
            for (float x : samples) {
                float hi = 0.0f, lo = 0.0f;
                host_split_hilo(x, s.fwd, hi, lo);
                const float recon = (hi + lo) * s.inv;
                const double rel = std::fabs(double(recon) - double(x)) / (std::fabs(double(x)) + 1e-38);
                if (rel > 1e-6) {
                    std::fprintf(stderr, "split error: x=%g recon=%g rel=%g\n", double(x), double(recon), rel);
                    fail("hi+lo split relative error exceeded 1e-6");
                }
            }
        }
    }
    std::printf("  pow2_scale + hi/lo split   ok\n");
}

struct CaseConfig {
    const char* name;
    int M;
    float s_scale;
    float v_scale;
    float g_lo;
    float g_hi;
    bool spike_decay;
    double tol_o;
    double tol_s;
};

void run_case(const CaseConfig& cfg, std::mt19937& rng) {
    constexpr int D = kStateDim;
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> dist_g(cfg.g_lo, cfg.g_hi);
    std::uniform_real_distribution<float> dist_b(0.05f, 0.95f);

    std::vector<float> S0(D * D);
    for (float& x : S0) x = norm(rng) * cfg.s_scale;

    std::vector<float> Q(size_t(cfg.M) * D), K(size_t(cfg.M) * D), V(size_t(cfg.M) * D);
    std::vector<float> g(cfg.M), beta(cfg.M);
    for (int m = 0; m < cfg.M; ++m) {
        double nq = 0.0, nk = 0.0;
        for (int d = 0; d < D; ++d) {
            const float qv = norm(rng);
            const float kv = norm(rng);
            Q[size_t(m) * D + d] = qv;
            K[size_t(m) * D + d] = kv;
            V[size_t(m) * D + d] = norm(rng) * cfg.v_scale;
            nq += double(qv) * double(qv);
            nk += double(kv) * double(kv);
        }
        const float iq = static_cast<float>(1.0 / std::sqrt(nq + 1e-6));
        const float ik = static_cast<float>(1.0 / std::sqrt(nk + 1e-6));
        for (int d = 0; d < D; ++d) {
            Q[size_t(m) * D + d] *= iq;
            K[size_t(m) * D + d] *= ik;
        }
        g[m] = dist_g(rng);
        beta[m] = dist_b(rng);
    }
    if (cfg.spike_decay) {
        for (int m = 0; m < cfg.M; m += 16) g[m] = -120.0f - float(m);
        if (cfg.M > 8) g[8] = -80.0f;
    }

    std::vector<double> O_ref, S_ref;
    gdn_reference_fp64(S0, Q, K, V, g, beta, cfg.M, O_ref, S_ref);

    std::vector<float> S_got = S0;
    std::vector<float> O_got(size_t(cfg.M) * D, -123.0f);
    host_block16_hilo_head(Q.data(), K.data(), V.data(), g.data(), beta.data(),
                           S_got.data(), O_got.data(), cfg.M);

    double o_err2 = 0.0, o_ref2 = 0.0, s_err2 = 0.0, s_ref2 = 0.0;
    for (size_t i = 0; i < O_got.size(); ++i) {
        if (!std::isfinite(O_got[i])) {
            std::fprintf(stderr, "%s: non-finite O[%zu]\n", cfg.name, i);
            fail("non-finite output");
        }
        const double diff = double(O_got[i]) - O_ref[i];
        o_err2 += diff * diff;
        o_ref2 += O_ref[i] * O_ref[i];
    }
    for (size_t i = 0; i < S_got.size(); ++i) {
        if (!std::isfinite(S_got[i])) {
            std::fprintf(stderr, "%s: non-finite S[%zu]\n", cfg.name, i);
            fail("non-finite state");
        }
        const double diff = double(S_got[i]) - S_ref[i];
        s_err2 += diff * diff;
        s_ref2 += S_ref[i] * S_ref[i];
    }
    const double o_rel = std::sqrt(o_err2) / (std::sqrt(o_ref2) + 1e-35);
    const double s_rel = std::sqrt(s_err2) / (std::sqrt(s_ref2) + 1e-35);
    std::printf("  %-24s M=%4d  O_rel=%.3e  S_rel=%.3e\n", cfg.name, cfg.M, o_rel, s_rel);
    if (o_rel > cfg.tol_o || s_rel > cfg.tol_s) {
        std::fprintf(stderr, "%s FAILED tolerance (tol_o=%.3e, tol_s=%.3e)\n", cfg.name, cfg.tol_o, cfg.tol_s);
        std::exit(1);
    }
}

}  // namespace

int main() {
    std::printf("qwen4_gdn_wmma_host_test: verifying Block-16 hi+lo GDN against FP64 reference\n");
    test_pow2_scale_and_split();

    std::mt19937 rng(20261221);
    const CaseConfig cases[] = {
        {"len_1", 1, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_7", 7, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_15", 15, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_16", 16, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_17", 17, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_31", 31, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_47", 47, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"len_65", 65, 0.5f, 1.0f, -0.4f, -0.01f, false, 2e-6, 2e-6},
        {"zero_init_state", 33, 0.0f, 1.0f, -0.3f, -0.02f, false, 2e-6, 2e-6},
        {"tiny_state_1e-8", 49, 1e-8f, 1e-8f, -0.25f, -0.01f, false, 2e-6, 2e-6},
        {"tiny_state_1e-25", 35, 1e-25f, 1e-25f, -0.25f, -0.01f, false, 2e-6, 2e-6},
        {"large_state_1e4", 35, 1e4f, 1e4f, -0.2f, -0.01f, false, 2e-6, 2e-6},
        {"extreme_decay", 63, 1.0f, 1.0f, -25.0f, -0.5f, false, 2e-6, 2e-6},
        {"spike_decay", 53, 1.0f, 1.0f, -0.05f, -0.005f, true, 2e-6, 2e-6},
        {"pure_decay_v0", 35, 1.0f, 0.0f, -3.0f, -0.5f, false, 2e-6, 2e-5},
        {"slow_decay_long", 2048, 0.25f, 1.0f, -1e-4f, -1e-6f, false, 5e-6, 5e-6},
    };
    for (const auto& cfg : cases) run_case(cfg, rng);

    std::printf("qwen4_gdn_wmma_host_test: all %zu cases passed\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
