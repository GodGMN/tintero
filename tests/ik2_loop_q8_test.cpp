#include "ik2_loop_q8.hpp"
#include "ik2_memory_plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ik2::loop_q8;

double rel_l2_error(const std::vector<float>& got, const std::vector<double>& ref) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

int test_layout_and_alignment() {
    // Exact Inkling-2-Mini geometry: 12 core layers, 4 modules/layer, C=2304, rank=64.
    constexpr int kCore = 12, kRank = 64, kC = 2304;
    const size_t f32_total = static_cast<size_t>(kCore) * layer_f32_bytes(kRank, kC);
    const size_t bf16_total = static_cast<size_t>(kCore) * layer_bf16_bytes(kRank, kC);
    const size_t q8_total = static_cast<size_t>(kCore) * layer_q8_bytes(kRank, kC);

    if (f32_total != size_t(108) << 20) {
        std::fprintf(stderr, "expected 108 MiB F32 controllers, got %zu\n", f32_total);
        return 1;
    }
    if (bf16_total != size_t(54) << 20) {
        std::fprintf(stderr, "expected 54 MiB BF16 controllers, got %zu\n", bf16_total);
        return 2;
    }
    // 12 * 4 * (64*4 + 64*4608 + 2*(2304*4 + 2304*64)) = 29,208,576 bytes (~27.86 MiB)
    constexpr size_t kWantQ8 = 29208576ULL;
    if (q8_total != kWantQ8) {
        std::fprintf(stderr, "expected %zu B Q8_ROW controllers, got %zu\n", kWantQ8, q8_total);
        return 3;
    }
    const size_t saved_vs_bf16 = (f32_total + bf16_total) - q8_total;
    if (saved_vs_bf16 < (size_t(134) << 20)) {
        std::fprintf(stderr, "expected >= 134 MiB saved vs F32+BF16, got %.2f MiB\n", saved_vs_bf16 / 1048576.0);
        return 4;
    }

    // Check arbitrary odd shapes for alignment and zero-padded header/tail bytes.
    const int shapes[][2] = {{1, 1}, {3, 13}, {5, 17}, {7, 65}, {64, 4608}, {2304, 64}};
    for (const auto& sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        const size_t doff = data_offset(rows);
        const size_t stride = row_stride(cols);
        if ((doff & 15u) != 0 || doff < static_cast<size_t>(rows) * sizeof(float)) {
            std::fprintf(stderr, "misaligned data_offset(%d) = %zu\n", rows, doff);
            return 5;
        }
        if ((stride & 7u) != 0 || stride < static_cast<size_t>(cols)) {
            std::fprintf(stderr, "misaligned row_stride(%d) = %zu\n", cols, stride);
            return 6;
        }
        std::vector<float> src(static_cast<size_t>(rows) * cols, 1.25f);
        std::vector<uint8_t> blob(matrix_bytes(rows, cols), 0xA5u);
        quantize_f32_to_q8_row(src.data(), rows, cols, blob.data());
        for (size_t b = static_cast<size_t>(rows) * sizeof(float); b < doff; ++b) {
            if (blob[b] != 0) {
                std::fprintf(stderr, "non-zero header padding at byte %zu for (%d,%d)\n", b, rows, cols);
                return 7;
            }
        }
        const int8_t* w = weights_ptr(blob.data(), rows);
        for (int r = 0; r < rows; ++r) {
            for (size_t c = static_cast<size_t>(cols); c < stride; ++c) {
                if (w[static_cast<size_t>(r) * stride + c] != 0) {
                    std::fprintf(stderr, "non-zero tail padding at (%d,%zu) for (%d,%d)\n", r, c, rows, cols);
                    return 8;
                }
            }
        }
    }
    return 0;
}

int test_quantize_edge_cases() {
    constexpr int rows = 7, cols = 64;
    std::vector<float> src(static_cast<size_t>(rows) * cols, 0.0f);

    // Row 0: all zeros
    // Row 1: constant positive
    for (int c = 0; c < cols; ++c) src[1 * cols + c] = 3.75f;
    // Row 2: constant negative
    for (int c = 0; c < cols; ++c) src[2 * cols + c] = -0.0125f;
    // Row 3: single large outlier + small background
    for (int c = 0; c < cols; ++c) src[3 * cols + c] = (c & 1) ? 0.5f : -0.5f;
    src[3 * cols + 17] = -127.0f;
    // Row 4: sub-threshold ultra-tiny values (treated cleanly as zero)
    for (int c = 0; c < cols; ++c) src[4 * cols + c] = 1e-38f;
    // Row 5: very small but representable values (1e-25)
    for (int c = 0; c < cols; ++c) src[5 * cols + c] = (c == 0) ? 1e-25f : -0.5e-25f;
    // Row 6: NaN and +-Inf mixed with finite values
    for (int c = 0; c < cols; ++c) src[6 * cols + c] = 2.0f;
    src[6 * cols + 3] = std::numeric_limits<float>::quiet_NaN();
    src[6 * cols + 7] = std::numeric_limits<float>::infinity();
    src[6 * cols + 11] = -std::numeric_limits<float>::infinity();

    const auto q8 = quantize_f32_to_q8_row(src, rows, cols);
    std::vector<float> deq(src.size(), -999.0f);
    dequantize_q8_row_to_f32(q8.data(), rows, cols, deq.data());

    const float* sc = scales_ptr(q8.data());
    const int8_t* w = weights_ptr(q8.data(), rows);
    const size_t stride = row_stride(cols);

    // Verify symmetric range [-127, 127] (never -128).
    for (int r = 0; r < rows; ++r) {
        if (!std::isfinite(sc[r]) || sc[r] < 0.0f) {
            std::fprintf(stderr, "invalid scale on row %d: %g\n", r, sc[r]);
            return 10;
        }
        for (int c = 0; c < cols; ++c) {
            const int q = w[static_cast<size_t>(r) * stride + c];
            if (q < -127 || q > 127) {
                std::fprintf(stderr, "out-of-range int8 %d at (%d,%d)\n", q, r, c);
                return 11;
            }
        }
    }

    // Row 0 & Row 4: exact zeros
    if (sc[0] != 0.0f || sc[4] != 0.0f) {
        std::fprintf(stderr, "expected zero scale for zero/sub-threshold rows\n");
        return 12;
    }
    for (int c = 0; c < cols; ++c) {
        if (deq[0 * cols + c] != 0.0f || deq[4 * cols + c] != 0.0f) {
            std::fprintf(stderr, "expected exact zero dequant on row 0/4\n");
            return 13;
        }
    }

    // Row 1 & Row 2: constant rows match to ~1 ULP
    for (int c = 0; c < cols; ++c) {
        if (w[1 * stride + c] != 127 || std::fabs(deq[1 * cols + c] - 3.75f) > 1e-5f) {
            std::fprintf(stderr, "constant positive row mismatch: q=%d deq=%g\n", (int)w[1 * stride + c], deq[1 * cols + c]);
            return 14;
        }
        if (w[2 * stride + c] != -127 || std::fabs(deq[2 * cols + c] + 0.0125f) > 1e-7f) {
            std::fprintf(stderr, "constant negative row mismatch: q=%d deq=%g\n", (int)w[2 * stride + c], deq[2 * cols + c]);
            return 15;
        }
    }

    // Row 3: outlier exact (-127.0f), background quantized cleanly
    if (w[3 * stride + 17] != -127 || std::fabs(deq[3 * cols + 17] + 127.0f) > 1e-4f) {
        std::fprintf(stderr, "outlier row mismatch: q=%d deq=%g\n", (int)w[3 * stride + 17], deq[3 * cols + 17]);
        return 16;
    }

    // Row 5: small positive scale 1e-25 preserved
    if (std::fabs(deq[5 * cols + 0] - 1e-25f) > 1e-30f) {
        std::fprintf(stderr, "tiny representable row mismatch: deq=%g\n", deq[5 * cols + 0]);
        return 17;
    }

    // Row 6: NaN/Inf sanitized to 0 while finite entries remain intact (~2.0f)
    if (deq[6 * cols + 3] != 0.0f || deq[6 * cols + 7] != 0.0f || deq[6 * cols + 11] != 0.0f ||
        std::fabs(deq[6 * cols + 0] - 2.0f) > 1e-5f) {
        std::fprintf(stderr, "non-finite sanitization mismatch on row 6\n");
        return 18;
    }

    // Dot product check on constant & zero rows
    std::vector<float> x(cols, 1.0f);
    if (dot_q8_row_f32(q8.data(), rows, cols, 0, x.data()) != 0.0f) return 19;
    const float dot1 = dot_q8_row_f32(q8.data(), rows, cols, 1, x.data());
    if (std::fabs(dot1 - 3.75f * cols) > 1e-3f) {
        std::fprintf(stderr, "dot_q8_row_f32 mismatch: got %g want %g\n", dot1, 3.75f * cols);
        return 20;
    }
    return 0;
}

int test_inkling2_mini_numerical_parity() {
    // Exact Inkling-2-Mini geometry: C = 2304, rank = 64, tested across T = 4 tokens.
    constexpr int C = 2304, R = 64, T = 4;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(20261216);
    std::normal_distribution<float> dist_act(0.0f, 1.0f);
    // Xavier-scaled loop-controller weights (matching Inkling-2-Mini rank=64, C=2304).
    std::normal_distribution<float> dist_d(0.0f, 1.0f / std::sqrt(static_cast<float>(2 * C)));
    std::normal_distribution<float> dist_fg(0.0f, 0.03f);

    std::vector<float> x(static_cast<size_t>(T) * C), m(static_cast<size_t>(T) * C);
    std::vector<float> D(static_cast<size_t>(R) * 2 * C);
    std::vector<float> F(static_cast<size_t>(C) * R), G(static_cast<size_t>(C) * R);
    for (float& v : x) v = dist_act(rng);
    for (float& v : m) v = dist_act(rng);
    for (float& v : D) v = dist_d(rng);
    for (float& v : F) v = dist_fg(rng);
    for (float& v : G) v = dist_fg(rng);

    const auto D_q8 = quantize_f32_to_q8_row(D, R, 2 * C);
    const auto F_q8 = quantize_f32_to_q8_row(F, C, R);
    const auto G_q8 = quantize_f32_to_q8_row(G, C, R);

    // 1. Standalone matvec precision vs FP64 reference.
    //    Theoretical per-row Q8 RMS noise is E[max|row|] / (127 * sqrt(12) * sigma):
    //    ~0.95% for 4608-wide Gaussian rows (D), ~0.60% for 64-wide Gaussian rows (F), ~0.39% for bounded uniform rows.
    {
        std::vector<float> cat(2 * C);
        std::copy(x.begin(), x.begin() + C, cat.begin());
        std::copy(m.begin(), m.begin() + C, cat.begin() + C);
        std::vector<float> got_d(R);
        std::vector<double> ref_d(R, 0.0);
        for (int r = 0; r < R; ++r) {
            got_d[r] = dot_q8_row_f32(D_q8.data(), R, 2 * C, r, cat.data());
            for (int c = 0; c < 2 * C; ++c) ref_d[r] += static_cast<double>(D[static_cast<size_t>(r) * 2 * C + c]) * cat[c];
        }
        const double err_d = rel_l2_error(got_d, ref_d);
        if (err_d >= 0.015) {
            std::fprintf(stderr, "D_q8 Gaussian matvec relative L2 error too high: %.6f\n", err_d);
            return 30;
        }

        std::vector<float> got_f(C);
        std::vector<double> ref_f(C, 0.0);
        for (int c = 0; c < C; ++c) {
            got_f[c] = dot_q8_row_f32(F_q8.data(), C, R, c, got_d.data());
            for (int r = 0; r < R; ++r) ref_f[c] += static_cast<double>(F[static_cast<size_t>(c) * R + r]) * got_d[r];
        }
        const double err_f = rel_l2_error(got_f, ref_f);
        if (err_f >= 0.008) {
            std::fprintf(stderr, "F_q8 Gaussian matvec relative L2 error too high: %.6f\n", err_f);
            return 31;
        }

        // Bounded uniform weights: verify strictly < 0.5% relative L2 on 4608-wide D.
        std::uniform_real_distribution<float> dist_u(-1.0f, 1.0f);
        std::vector<float> Du(static_cast<size_t>(R) * 2 * C);
        for (float& v : Du) v = dist_u(rng);
        const auto Du_q8 = quantize_f32_to_q8_row(Du, R, 2 * C);
        std::vector<float> got_du(R);
        std::vector<double> ref_du(R, 0.0);
        for (int r = 0; r < R; ++r) {
            got_du[r] = dot_q8_row_f32(Du_q8.data(), R, 2 * C, r, cat.data());
            for (int c = 0; c < 2 * C; ++c) ref_du[r] += static_cast<double>(Du[static_cast<size_t>(r) * 2 * C + c]) * cat[c];
        }
        const double err_du = rel_l2_error(got_du, ref_du);
        if (err_du >= 0.005) {
            std::fprintf(stderr, "D_q8 uniform matvec relative L2 error too high: %.6f\n", err_du);
            return 36;
        }
        std::printf("Inkling-2-Mini (C=2304, R=64) Q8_ROW matvec rel L2: D_gauss=%.4f%%, F_gauss=%.4f%%, D_unif=%.4f%%\n",
                    err_d * 100.0, err_f * 100.0, err_du * 100.0);
    }

    // 2. Full loop-gate parity vs FP64 reference (both decode FP32-g and prefill 2-limb DP4A): < 0.5% rel L2.
    std::vector<double> ref_y(static_cast<size_t>(T) * C, 0.0);
    std::vector<float> dec_y(static_cast<size_t>(T) * C, 0.0f);
    std::vector<float> pf_y(static_cast<size_t>(T) * C, 0.0f);
    loop_gate_f64_ref(x.data(), m.data(), D.data(), F.data(), G.data(), T, C, R, eps, ref_y.data());
    loop_gate_q8_cpu(x.data(), m.data(), D_q8.data(), F_q8.data(), G_q8.data(), T, C, R, eps, dec_y.data(), false);
    loop_gate_q8_cpu(x.data(), m.data(), D_q8.data(), F_q8.data(), G_q8.data(), T, C, R, eps, pf_y.data(), true);

    const double err_dec = rel_l2_error(dec_y, ref_y);
    const double err_pf = rel_l2_error(pf_y, ref_y);
    double max_dp4a_diff = 0.0;
    for (size_t i = 0; i < dec_y.size(); ++i) {
        max_dp4a_diff = std::max(max_dp4a_diff, std::fabs(static_cast<double>(dec_y[i]) - static_cast<double>(pf_y[i])));
    }
    std::printf("Inkling-2-Mini full loop gate rel L2: decode=%.4f%%, prefill-dp4a=%.4f%%, max|dec-pf|=%.2e\n",
                err_dec * 100.0, err_pf * 100.0, max_dp4a_diff);
    if (err_dec >= 0.005 || err_pf >= 0.005) {
        std::fprintf(stderr, "full loop gate relative L2 error >= 0.5%%: dec=%.6f pf=%.6f\n", err_dec, err_pf);
        return 32;
    }
    if (max_dp4a_diff > 5e-4) {
        std::fprintf(stderr, "2-limb DP4A deviated from FP32-g decode: max diff=%.6e\n", max_dp4a_diff);
        return 33;
    }

    // 3. 2-limb DP4A robustness under an extreme 1000x outlier in g[0].
    {
        std::vector<float> g_out(R);
        for (int r = 0; r < R; ++r) g_out[r] = dist_act(rng) * 0.1f;
        g_out[0] = 100.0f;
        std::vector<int8_t> q_hi(R), q_lo(R);
        float gs = 0.0f;
        quantize_two_limb_i8(g_out.data(), R, q_hi.data(), q_lo.data(), gs);
        std::vector<float> recon(R);
        std::vector<double> ref_g(R);
        for (int r = 0; r < R; ++r) {
            recon[r] = (static_cast<float>(q_hi[r]) + static_cast<float>(q_lo[r]) * (1.0f / 254.0f)) * gs;
            ref_g[r] = g_out[r];
        }
        const double err_out = rel_l2_error(recon, ref_g);
        if (err_out > 1e-4) {
            std::fprintf(stderr, "2-limb outlier reconstruction error too high: %.6e\n", err_out);
            return 34;
        }
    }

    // 4. Non-multiple-of-4 / odd shape check (C=17, R=13, T=3)
    {
        constexpr int C2 = 17, R2 = 13, T2 = 3;
        std::vector<float> x2(T2 * C2), m2(T2 * C2), D2(R2 * 2 * C2), F2(C2 * R2), G2(C2 * R2);
        for (float& v : x2) v = dist_act(rng);
        for (float& v : m2) v = dist_act(rng);
        for (float& v : D2) v = dist_d(rng);
        for (float& v : F2) v = dist_fg(rng);
        for (float& v : G2) v = dist_fg(rng);
        const auto D2_q8 = quantize_f32_to_q8_row(D2, R2, 2 * C2);
        const auto F2_q8 = quantize_f32_to_q8_row(F2, C2, R2);
        const auto G2_q8 = quantize_f32_to_q8_row(G2, C2, R2);
        std::vector<double> ref2(T2 * C2);
        std::vector<float> dec2(T2 * C2), pf2(T2 * C2);
        loop_gate_f64_ref(x2.data(), m2.data(), D2.data(), F2.data(), G2.data(), T2, C2, R2, eps, ref2.data());
        loop_gate_q8_cpu(x2.data(), m2.data(), D2_q8.data(), F2_q8.data(), G2_q8.data(), T2, C2, R2, eps, dec2.data(), false);
        loop_gate_q8_cpu(x2.data(), m2.data(), D2_q8.data(), F2_q8.data(), G2_q8.data(), T2, C2, R2, eps, pf2.data(), true);
        if (rel_l2_error(dec2, ref2) >= 0.005 || rel_l2_error(pf2, ref2) >= 0.005) {
            std::fprintf(stderr, "odd shape (C=17, R=13) loop gate error >= 0.5%%\n");
            return 35;
        }
    }
    return 0;
}

int test_memory_plan_q8_savings() {
    using namespace ik2::memplan;
    constexpr int kCore = 12, kRank = 64, kC = 2304;
    const size_t ctrl_bf16 = loop_controller_vram_bytes(kCore, kRank, kC, false, true);
    const size_t ctrl_f32 = loop_controller_vram_bytes(kCore, kRank, kC, false, false);
    const size_t ctrl_q8 = loop_controller_vram_bytes(kCore, kRank, kC, true, true);  // gate_q8 overrides gate_bf16
    if (ctrl_f32 != size_t(108) << 20 || ctrl_bf16 != size_t(162) << 20 || ctrl_q8 != 29208576ULL) {
        std::fprintf(stderr, "loop_controller_vram_bytes mismatch: f32=%zu bf16=%zu q8=%zu\n",
                     ctrl_f32, ctrl_bf16, ctrl_q8);
        return 40;
    }

    MemoryPlanInputs base{};
    base.n_layer = 24;
    base.n_visit = 48;
    base.n_pass = 3;
    base.core0 = 6;
    base.core1 = 18;
    base.rank = kRank;
    base.C = kC;
    base.H = 24;
    base.KV = 8;
    base.D = 128;
    base.E = 128;
    base.K = 8;
    base.F = 1152;
    base.window = 1024;
    base.d_rel = 16;
    base.extent = 1024;
    base.extent_swa = 1024;
    base.block = 6;
    base.n_vocab = 200058;
    base.n_rows = 201024;
    base.layers.resize(base.n_layer);
    for (int l = 0; l < base.n_layer; ++l) {
        base.layers[l].dev = 0;
        base.layers[l].sliding = (l % 6) != 5;
        base.layers[l].is_core = (l >= base.core0 && l < base.core1);
        base.layers[l].visits = base.layers[l].is_core ? base.n_pass : 1;
        base.layers[l].raw_slot_bytes = 5017ULL * 1024ULL;
    }
    base.ctx = 32768;
    base.user_ctx = 32768;
    base.chunk = 2048;
    base.kv_format = "fp4-global";
    base.kv_row_bytes_sliding = 1024;
    base.kv_row_bytes_global = 576;
    base.kv_vmm_enabled = true;
    base.byte_cache_global = true;
    base.dense_q8 = true;
    base.fast_want = true;
    base.flash_only = true;
    base.gpu_served = true;
    base.served_arena = true;
    base.served_stage = true;

    const size_t non_ctrl_dense = size_t(2000) << 20;
    MemoryPlanInputs bf16_in = base;
    bf16_in.gate_q8 = false;
    bf16_in.dense_vram_bytes = non_ctrl_dense + ctrl_bf16;

    MemoryPlanInputs q8_in = base;
    q8_in.gate_q8 = true;
    q8_in.dense_vram_bytes = non_ctrl_dense + ctrl_q8;

    DeviceMemoryInfo dev{size_t(12) << 30, size_t(12) << 30, false, false};
    const auto est_bf16 = estimate_memory_plan(bf16_in, dev);
    const auto est_q8 = estimate_memory_plan(q8_in, dev);

    const size_t dense_delta = est_bf16.vram_dense - est_q8.vram_dense;
    const size_t work_delta = est_bf16.vram_work - est_q8.vram_work;
    const size_t total_delta = est_bf16.vram_required - est_q8.vram_required;
    const size_t want_work_delta = (2 * size_t(2048) * kC - 2 * size_t(kRank) * kC) * sizeof(float);

    if (dense_delta != (ctrl_bf16 - ctrl_q8)) {
        std::fprintf(stderr, "dense VRAM savings mismatch: got %zu want %zu\n", dense_delta, ctrl_bf16 - ctrl_q8);
        return 41;
    }
    if (work_delta != want_work_delta) {
        std::fprintf(stderr, "work lp_f VRAM savings mismatch: got %zu want %zu\n", work_delta, want_work_delta);
        return 42;
    }
    if (total_delta != dense_delta + work_delta) {
        std::fprintf(stderr, "total VRAM savings mismatch: got %zu want %zu\n", total_delta, dense_delta + work_delta);
        return 43;
    }

    // Tight VRAM budget that fails with F32+BF16 (and hints IK2_GATE_Q8=1) but passes with IK2_GATE_Q8=1.
    DeviceMemoryInfo tight{est_q8.vram_required + (size_t(16) << 20), size_t(12) << 30, false, false};
    ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(24) << 30};
    const auto res_bf16 = check_memory_plan(bf16_in, tight, ram);
    const auto res_q8 = check_memory_plan(q8_in, tight, ram);
    if (res_bf16.ok || res_bf16.error.find("IK2_GATE_Q8=1") == std::string::npos) {
        std::fprintf(stderr, "expected tight BF16 plan to fail with IK2_GATE_Q8 hint, ok=%d err:\n%s\n",
                     (int)res_bf16.ok, res_bf16.error.c_str());
        return 44;
    }
    if (!res_q8.ok) {
        std::fprintf(stderr, "expected tight Q8 plan to pass, got error:\n%s\n", res_q8.error.c_str());
        return 45;
    }

    std::printf("Memory plan VRAM savings (IK2_GATE_Q8=1 vs IK2_GATE_BF16=1): dense=%.2f MiB + work=%.2f MiB = %.2f MiB\n",
                static_cast<double>(dense_delta) / 1048576.0, static_cast<double>(work_delta) / 1048576.0,
                static_cast<double>(total_delta) / 1048576.0);
    return 0;
}

}  // namespace

int main() {
    if (int rc = test_layout_and_alignment(); rc != 0) return rc;
    if (int rc = test_quantize_edge_cases(); rc != 0) return rc;
    if (int rc = test_inkling2_mini_numerical_parity(); rc != 0) return rc;
    if (int rc = test_memory_plan_q8_savings(); rc != 0) return rc;
    std::puts("Q8_ROW loop-controller quantization, parity, and memory plan tests passed");
    return 0;
}
