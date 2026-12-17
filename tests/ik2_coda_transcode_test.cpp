#include "ik2_coda_transcode.hpp"
#include "ik2_memory_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ik2::coda;

namespace {

void encode_q8_0(const float* src, size_t n_values, std::vector<uint8_t>& dst) {
    const size_t nb = n_values / kQ8BlockValues;
    dst.resize(nb * kQ8BlockBytes);
    for (size_t bi = 0; bi < nb; ++bi) {
        const float* x = src + bi * 32;
        uint8_t* b = dst.data() + bi * kQ8BlockBytes;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const uint16_t d16 = f32_to_f16_sat(d);
        const float d_act = f16_to_f32(d16);
        const float inv = d_act != 0.0f ? (1.0f / d_act) : 0.0f;
        b[0] = static_cast<uint8_t>(d16 & 0xFFu);
        b[1] = static_cast<uint8_t>(d16 >> 8);
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>(std::lrintf(x[j] * inv));
            b[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(q, -127, 127)));
        }
    }
}

struct ErrorMetrics {
    double cosine = 0.0;
    double rel_rmse = 0.0;
    double max_abs_err = 0.0;
};

ErrorMetrics compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrorMetrics m{};
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, sq_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        dot += a * b;
        n_ref += a * a;
        n_got += b * b;
        const double d = a - b;
        sq_err += d * d;
        m.max_abs_err = std::max(m.max_abs_err, std::fabs(d));
    }
    m.cosine = (n_ref > 0.0 && n_got > 0.0) ? (dot / (std::sqrt(n_ref) * std::sqrt(n_got))) : 1.0;
    m.rel_rmse = n_ref > 0.0 ? std::sqrt(sq_err / n_ref) : std::sqrt(sq_err);
    return m;
}

int test_mode_and_plan_detection() {
    if (parse_mode(nullptr) != Mode::Off || parse_mode("") != Mode::Off || parse_mode("off") != Mode::Off ||
        parse_mode("0") != Mode::Off || parse_mode("FALSE") != Mode::Off || parse_mode("none") != Mode::Off) {
        std::fprintf(stderr, "parse_mode failed for Off values\n");
        return 1;
    }
    if (parse_mode("auto") != Mode::Auto || parse_mode(" 1 ") != Mode::Auto || parse_mode("TRUE") != Mode::Auto) {
        std::fprintf(stderr, "parse_mode failed for Auto values\n");
        return 2;
    }
    if (parse_mode("nvfp4") != Mode::Nvfp4 || parse_mode("FP4") != Mode::Nvfp4) {
        std::fprintf(stderr, "parse_mode failed for Nvfp4 values\n");
        return 3;
    }
    if (parse_mode("iq4") != Mode::Iq4Nl || parse_mode("IQ4_NL") != Mode::Iq4Nl || parse_mode("iq4nl") != Mode::Iq4Nl) {
        std::fprintf(stderr, "parse_mode failed for Iq4Nl values\n");
        return 4;
    }
    if (parse_mode("q4_k") != Mode::Invalid || parse_mode("2") != Mode::Invalid) {
        std::fprintf(stderr, "parse_mode failed to reject invalid values\n");
        return 5;
    }

    constexpr int E = 128, C = 2304, F = 1152;
    const size_t rb4 = role_bytes_for_type(kTypeNVFP4, F, C);
    const size_t rb8 = role_bytes_for_type(kTypeQ8_0, F, C);
    if (rb4 != 1492992u || rb4 != role_bytes_for_type(kTypeIQ4_NL, F, C) || rb8 != 2820096u) {
        std::fprintf(stderr, "unexpected role byte sizes: rb4=%zu rb8=%zu\n", rb4, rb8);
        return 6;
    }

    // Inkling-2-Mini UD-Q4_K_XL (L0..19 NVFP4, L20..23 Q8_0).
    std::vector<LayerQuantSummary> nv_layers(24);
    for (int l = 0; l < 24; ++l) {
        const int ty = l < 20 ? kTypeNVFP4 : kTypeQ8_0;
        const size_t eb = l < 20 ? rb4 : rb8;
        nv_layers[l] = {{ty, ty, ty}, {eb, eb, eb}};
    }
    const auto nv_plan = detect_coda_plan(nv_layers, E, C, F, Mode::Auto);
    if (!nv_plan.eligible() || nv_plan.coda_start != 20 || nv_plan.n_coda_layers != 4 ||
        nv_plan.target_type != kTypeNVFP4 || nv_plan.target_slot_bytes != 4478976u ||
        nv_plan.savings_bytes != 2038431744ULL) {
        std::fprintf(stderr, "UD-Q4_K_XL coda detection mismatch: start=%d n=%d ty=%d slot=%zu save=%zu\n",
                     nv_plan.coda_start, nv_plan.n_coda_layers, nv_plan.target_type, nv_plan.target_slot_bytes,
                     nv_plan.savings_bytes);
        return 7;
    }

    // Inkling-2-Mini IQ4_NL (L0..19 IQ4_NL, L20..23 Q8_0).
    std::vector<LayerQuantSummary> iq_layers(24);
    for (int l = 0; l < 24; ++l) {
        const int ty = l < 20 ? kTypeIQ4_NL : kTypeQ8_0;
        const size_t eb = l < 20 ? rb4 : rb8;
        iq_layers[l] = {{ty, ty, ty}, {eb, eb, eb}};
    }
    const auto iq_plan = detect_coda_plan(iq_layers, E, C, F, Mode::Auto);
    if (!iq_plan.eligible() || iq_plan.coda_start != 20 || iq_plan.n_coda_layers != 4 ||
        iq_plan.target_type != kTypeIQ4_NL || iq_plan.target_slot_bytes != 4478976u ||
        iq_plan.savings_bytes != 2038431744ULL) {
        std::fprintf(stderr, "IQ4_NL coda detection mismatch\n");
        return 8;
    }

    // Forced override (nvfp4 on IQ4_NL model and iq4 on NVFP4 model).
    if (detect_coda_plan(iq_layers, E, C, F, Mode::Nvfp4).target_type != kTypeNVFP4 ||
        detect_coda_plan(nv_layers, E, C, F, Mode::Iq4Nl).target_type != kTypeIQ4_NL) {
        std::fprintf(stderr, "forced coda target override failed\n");
        return 9;
    }

    // All-Q8_0 model: auto must NOT touch it.
    std::vector<LayerQuantSummary> all_q8(24, {{kTypeQ8_0, kTypeQ8_0, kTypeQ8_0}, {rb8, rb8, rb8}});
    if (detect_coda_plan(all_q8, E, C, F, Mode::Auto).eligible()) {
        std::fprintf(stderr, "auto mode must not transcode an all-Q8_0 model\n");
        return 10;
    }

    // Misaligned dimensions rejected for NVFP4 (requires multiple of 64), accepted for IQ4_NL (multiple of 32).
    const auto bad_align = detect_coda_plan(nv_layers, E, 96, 96, Mode::Nvfp4);
    if (bad_align.eligible() || bad_align.error.empty()) {
        std::fprintf(stderr, "expected alignment error for NVFP4 with C=96\n");
        return 11;
    }
    if (!detect_coda_plan(iq_layers, E, 96, 96, Mode::Iq4Nl).eligible()) {
        std::fprintf(stderr, "expected IQ4_NL to accept C=96\n");
        return 12;
    }
    return 0;
}

int test_scalar_format_invariants() {
    // Verify UE4M3 / E4M3FN identity: e4m3fn_unsigned_to_f32(x) == 2 * ggml_ue4m3_to_f32(x) for all valid unsigned codes.
    for (int x = 0; x <= 0x7E; ++x) {
        const float e4 = e4m3fn_unsigned_to_f32(static_cast<uint8_t>(x));
        const float ue = ggml_ue4m3_to_f32(static_cast<uint8_t>(x));
        if (!std::isfinite(e4) || !std::isfinite(ue) || std::fabs(e4 - 2.0f * ue) > 1e-7f) {
            std::fprintf(stderr, "UE4M3/E4M3FN mismatch at 0x%02x: e4=%g ue=%g\n", x, e4, ue);
            return 20;
        }
        const uint8_t re = f32_to_e4m3fn_unsigned(e4);
        if (re != static_cast<uint8_t>(x)) {
            std::fprintf(stderr, "E4M3FN round-trip mismatch at 0x%02x (val=%g) -> 0x%02x\n", x, e4, re);
            return 21;
        }
    }
    if (ggml_ue4m3_to_f32(0x7Fu) != 0.0f || e4m3fn_unsigned_to_f32(0x7Fu) != 0.0f) {
        std::fprintf(stderr, "UE4M3 0x7F NaN sentinel must decode to 0\n");
        return 22;
    }
    if (f32_to_e4m3fn_unsigned(1e9f) != 0x7Eu || f32_to_e4m3fn_unsigned(-5.0f) != 0u ||
        f32_to_e4m3fn_unsigned(std::nanf("")) != 0u) {
        std::fprintf(stderr, "f32_to_e4m3fn_unsigned clamping failed\n");
        return 23;
    }

    // Verify FP16 RNE conversion & saturation.
    const float samples[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, -65504.0f, 1e-4f, 5.9604645e-8f};
    for (float s : samples) {
        const uint16_t h = f32_to_f16_sat(s);
        const float rt = f16_to_f32(h);
        if (!std::isfinite(rt) || (s != 0.0f && std::fabs(rt - s) / std::fabs(s) > 1e-3f)) {
            std::fprintf(stderr, "FP16 round-trip failed for %g -> 0x%04x -> %g\n", s, h, rt);
            return 24;
        }
    }
    if (f16_to_f32(f32_to_f16_sat(1e9f)) != 65504.0f || f16_to_f32(f32_to_f16_sat(-1e9f)) != -65504.0f ||
        f32_to_f16_sat(std::nanf("")) != 0u) {
        std::fprintf(stderr, "FP16 saturation failed\n");
        return 25;
    }
    return 0;
}

int test_nvfp4_roundtrip_and_edges() {
    // 1. Exact ggml nibble placement test on a 1x64 matrix with known representable E2M1 levels.
    {
        std::vector<float> ref(64, 0.0f);
        // Sub-block 0: distinct levels in 0..7 (positive) and 8..15 (negative) so low/high nibble swap would fail.
        const float pat[16] = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 0.0f,
                               -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f};
        for (int sb = 0; sb < 4; ++sb) {
            const float gain = (sb + 1) * 0.25f;
            for (int j = 0; j < 16; ++j) ref[sb * 16 + j] = pat[j] * gain;
        }
        std::vector<uint8_t> q8;
        encode_q8_0(ref.data(), ref.size(), q8);
        std::vector<float> q8_ref(64);
        decode_q8_0(q8.data(), 64, q8_ref.data());

        std::vector<uint8_t> nv(kNVFP4BlockBytes);
        const float outer = q8_0_to_nvfp4_matrix(q8.data(), nv.data(), 1, 64);
        std::vector<float> dec(64);
        decode_nvfp4(nv.data(), 64, outer, dec.data());

        const auto m = compare_vectors(q8_ref, dec);
        if (!(outer > 0.0f && std::isfinite(outer)) || m.cosine < 0.998 || m.rel_rmse > 0.06) {
            std::fprintf(stderr, "NVFP4 exact nibble layout failed: outer=%g cos=%.6f rel_rmse=%.6f\n",
                         outer, m.cosine, m.rel_rmse);
            return 30;
        }
    }

    // 2. Realistic Gaussian weight matrix [256, 512] (131,072 weights) with varying per-row scales.
    {
        constexpr int N = 256, K = 512;
        constexpr size_t total = static_cast<size_t>(N) * K;
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> weights(total);
        for (int r = 0; r < N; ++r) {
            const float row_std = (r % 16 == 0) ? 0.15f : 0.03f;
            for (int c = 0; c < K; ++c) weights[static_cast<size_t>(r) * K + c] = nd(rng) * row_std;
        }

        std::vector<uint8_t> q8;
        encode_q8_0(weights.data(), total, q8);
        std::vector<float> q8_dec(total);
        decode_q8_0(q8.data(), total, q8_dec.data());

        const size_t expected_bytes = (total / kNVFP4BlockValues) * kNVFP4BlockBytes;
        std::vector<uint8_t> nv(expected_bytes, 0xFFu);
        const float outer = q8_0_to_nvfp4_matrix(q8.data(), nv.data(), N, K);
        if (!(outer > 0.0f && std::isfinite(outer))) {
            std::fprintf(stderr, "NVFP4 invalid outer scale: %g\n", outer);
            return 31;
        }
        // Validate every UE4M3 scale byte is in [0x00, 0x7E].
        const size_t n_nv = total / kNVFP4BlockValues;
        for (size_t bi = 0; bi < n_nv; ++bi) {
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t sc = nv[bi * kNVFP4BlockBytes + sb];
                if (sc >= 0x7Fu) {
                    std::fprintf(stderr, "NVFP4 invalid UE4M3 scale byte 0x%02x at block %zu sb %d\n", sc, bi, sb);
                    return 32;
                }
            }
        }

        std::vector<float> nv_dec(total);
        decode_nvfp4(nv.data(), total, outer, nv_dec.data());
        const auto m = compare_vectors(q8_dec, nv_dec);
        std::printf("Q8_0 -> NVFP4 (%dx%d): outer=%.6g, cosine=%.6f, rel_rmse=%.5f\n",
                    N, K, outer, m.cosine, m.rel_rmse);
        if (m.cosine <= 0.99 || m.rel_rmse >= 0.14) {
            std::fprintf(stderr, "NVFP4 quality below threshold: cos=%.6f rel_rmse=%.5f\n", m.cosine, m.rel_rmse);
            return 33;
        }
    }

    // 3. Edge cases: zeros, subnormal scales, huge scales, negative Q8_0 scales, NaN/Inf Q8_0 scales.
    {
        // All zeros
        std::vector<uint8_t> q8_zero(2 * kQ8BlockBytes, 0u);
        std::vector<uint8_t> nv_zero(kNVFP4BlockBytes, 0xAAu);
        const float sc_zero = q8_0_to_nvfp4_matrix(q8_zero.data(), nv_zero.data(), 1, 64);
        std::vector<float> dec_zero(64, 1.0f);
        decode_nvfp4(nv_zero.data(), 64, sc_zero, dec_zero.data());
        if (sc_zero != 1.0f) return 34;
        for (float v : dec_zero) {
            if (v != 0.0f) return 35;
        }

        // Subnormal Q8_0 scale (0x0004 = 4 * 2^-24) + extreme huge scale (0x7BFF = 65504) + negative scale + NaN/Inf.
        std::vector<uint8_t> q8_edge(8 * kQ8BlockBytes, 0u);
        auto set_blk = [&](size_t bi, uint16_t d16, int8_t val) {
            uint8_t* b = q8_edge.data() + bi * kQ8BlockBytes;
            b[0] = static_cast<uint8_t>(d16 & 0xFFu);
            b[1] = static_cast<uint8_t>(d16 >> 8);
            for (int j = 0; j < 32; ++j) b[2 + j] = static_cast<uint8_t>((j & 1) ? val : static_cast<int8_t>(-val / 2));
        };
        set_blk(0, 0x0004u, 100);   // subnormal positive
        set_blk(1, 0x8004u, 100);   // subnormal negative
        set_blk(2, 0x3C00u, 64);    // 1.0
        set_blk(3, 0xBC00u, 64);    // -1.0
        set_blk(4, 0x7BFFu, 127);   // huge max FP16
        set_blk(5, 0xFBFFu, 127);   // huge min FP16
        set_blk(6, 0x7C00u, 100);   // +Inf -> must sanitize to 0
        set_blk(7, 0x7E00u, 100);   // NaN  -> must sanitize to 0

        std::vector<uint8_t> nv_edge(4 * kNVFP4BlockBytes);
        const float sc_edge = q8_0_to_nvfp4_matrix(q8_edge.data(), nv_edge.data(), 4, 64);
        std::vector<float> dec_edge(256);
        decode_nvfp4(nv_edge.data(), 256, sc_edge, dec_edge.data());
        if (!(sc_edge > 0.0f && std::isfinite(sc_edge))) return 36;
        for (size_t i = 0; i < 256; ++i) {
            if (!std::isfinite(dec_edge[i])) {
                std::fprintf(stderr, "NVFP4 edge case produced non-finite value at %zu\n", i);
                return 37;
            }
        }
        // Blocks 6 & 7 (indices 192..255) had Inf/NaN Q8 scales and must decode to 0.
        for (size_t i = 192; i < 256; ++i) {
            if (dec_edge[i] != 0.0f) return 38;
        }
        // Huge block 4 (indices 128..159) should remain accurate in magnitude and sign.
        std::vector<float> ref_huge(32);
        decode_q8_0(q8_edge.data() + 4 * kQ8BlockBytes, 32, ref_huge.data());
        std::vector<float> got_huge(dec_edge.begin() + 128, dec_edge.begin() + 160);
        if (compare_vectors(ref_huge, got_huge).cosine < 0.995) return 39;

        // Pure subnormal matrix (verifies subnormal scales survive when not dominated by huge blocks).
        std::vector<uint8_t> q8_sub(2 * kQ8BlockBytes, 0u);
        q8_sub[0] = 0x04u;
        q8_sub[1] = 0x00u;
        q8_sub[kQ8BlockBytes + 0] = 0x04u;
        q8_sub[kQ8BlockBytes + 1] = 0x80u;
        for (int j = 0; j < 32; ++j) {
            q8_sub[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j * 3 - 45));
            q8_sub[kQ8BlockBytes + 2 + j] = static_cast<uint8_t>(static_cast<int8_t>(45 - j * 3));
        }
        std::vector<float> ref_sub(64), got_sub(64);
        decode_q8_0(q8_sub.data(), 64, ref_sub.data());
        std::vector<uint8_t> nv_sub(kNVFP4BlockBytes);
        const float sc_sub = q8_0_to_nvfp4_matrix(q8_sub.data(), nv_sub.data(), 1, 64);
        decode_nvfp4(nv_sub.data(), 64, sc_sub, got_sub.data());
        if (!(sc_sub > 0.0f && std::isfinite(sc_sub)) || compare_vectors(ref_sub, got_sub).cosine < 0.99) {
            std::fprintf(stderr, "NVFP4 subnormal-only matrix failed: sc=%g cos=%.6f\n",
                         sc_sub, compare_vectors(ref_sub, got_sub).cosine);
            return 40;
        }
    }
    return 0;
}

int test_iq4_nl_roundtrip_and_edges() {
    // 1. Exact ggml nibble order & asymmetric positive/negative peak test.
    {
        std::vector<float> ref(64);
        // Block 0: positive peak (+1.27), smaller negatives -> exercises negative FP16 scale d!
        for (int i = 0; i < 16; ++i) ref[i] = 0.08f * static_cast<float>(i + 1);
        for (int i = 0; i < 16; ++i) ref[16 + i] = -0.05f * static_cast<float>(i + 1);
        // Block 1: negative peak (-1.27), smaller positives -> exercises positive FP16 scale d!
        for (int i = 0; i < 16; ++i) ref[32 + i] = -0.08f * static_cast<float>(i + 1);
        for (int i = 0; i < 16; ++i) ref[48 + i] = 0.05f * static_cast<float>(i + 1);

        std::vector<uint8_t> q8;
        encode_q8_0(ref.data(), 64, q8);
        std::vector<float> q8_dec(64);
        decode_q8_0(q8.data(), 64, q8_dec.data());

        std::vector<uint8_t> iq(2 * kIQ4BlockBytes);
        q8_0_to_iq4_nl_matrix(q8.data(), iq.data(), 1, 64);
        std::vector<float> iq_dec(64);
        decode_iq4_nl(iq.data(), 64, iq_dec.data());

        const auto m = compare_vectors(q8_dec, iq_dec);
        if (m.cosine < 0.995 || m.rel_rmse > 0.10) {
            std::fprintf(stderr, "IQ4_NL asymmetric nibble layout failed: cos=%.6f rel_rmse=%.5f\n",
                         m.cosine, m.rel_rmse);
            return 50;
        }
    }

    // 2. Realistic Gaussian weight matrix [256, 512] (131,072 weights).
    {
        constexpr int N = 256, K = 512;
        constexpr size_t total = static_cast<size_t>(N) * K;
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> weights(total);
        for (size_t i = 0; i < total; ++i) weights[i] = nd(rng);

        std::vector<uint8_t> q8;
        encode_q8_0(weights.data(), total, q8);
        std::vector<float> q8_dec(total);
        decode_q8_0(q8.data(), total, q8_dec.data());

        const size_t expected_bytes = (total / kIQ4BlockValues) * kIQ4BlockBytes;
        std::vector<uint8_t> iq(expected_bytes, 0xFFu);
        q8_0_to_iq4_nl_matrix(q8.data(), iq.data(), N, K);

        // Verify every FP16 scale is finite.
        const size_t nb = total / kIQ4BlockValues;
        for (size_t bi = 0; bi < nb; ++bi) {
            const uint8_t* b = iq.data() + bi * kIQ4BlockBytes;
            const float d = f16_to_f32(static_cast<uint16_t>(b[0] | (b[1] << 8)));
            if (!std::isfinite(d)) {
                std::fprintf(stderr, "IQ4_NL non-finite FP16 scale at block %zu\n", bi);
                return 51;
            }
        }

        std::vector<float> iq_dec(total);
        decode_iq4_nl(iq.data(), total, iq_dec.data());
        const auto m = compare_vectors(q8_dec, iq_dec);
        std::printf("Q8_0 -> IQ4_NL (%dx%d): cosine=%.6f, rel_rmse=%.5f\n", N, K, m.cosine, m.rel_rmse);
        if (m.cosine <= 0.99 || m.rel_rmse >= 0.14) {
            std::fprintf(stderr, "IQ4_NL quality below threshold: cos=%.6f rel_rmse=%.5f\n", m.cosine, m.rel_rmse);
            return 52;
        }
    }

    // 3. Edge cases: zeros, subnormals, huge values, negative Q8_0 scales, Inf/NaN Q8_0 scales.
    {
        std::vector<uint8_t> q8_edge(6 * kQ8BlockBytes, 0u);
        auto set_blk = [&](size_t bi, uint16_t d16, int8_t val) {
            uint8_t* b = q8_edge.data() + bi * kQ8BlockBytes;
            b[0] = static_cast<uint8_t>(d16 & 0xFFu);
            b[1] = static_cast<uint8_t>(d16 >> 8);
            for (int j = 0; j < 32; ++j) b[2 + j] = static_cast<uint8_t>((j & 1) ? val : static_cast<int8_t>(-val / 2));
        };
        set_blk(0, 0x0000u, 0);     // all zero
        set_blk(1, 0x0004u, 100);   // subnormal positive
        set_blk(2, 0xBC00u, 100);   // negative Q8 scale (-1.0)
        set_blk(3, 0x7BFFu, 127);   // huge positive
        set_blk(4, 0x7C00u, 100);   // +Inf -> zero
        set_blk(5, 0x7E00u, 100);   // NaN  -> zero

        std::vector<uint8_t> iq_edge(6 * kIQ4BlockBytes);
        q8_0_to_iq4_nl_blocks(q8_edge.data(), iq_edge.data(), 6);
        std::vector<float> dec_edge(192);
        decode_iq4_nl(iq_edge.data(), 192, dec_edge.data());
        for (size_t i = 0; i < 192; ++i) {
            if (!std::isfinite(dec_edge[i])) {
                std::fprintf(stderr, "IQ4_NL edge case produced non-finite value at %zu\n", i);
                return 53;
            }
        }
        // Block 0 (0..31) and blocks 4..5 (128..191) must decode to exact 0.0f.
        for (size_t i = 0; i < 32; ++i) {
            if (dec_edge[i] != 0.0f) return 54;
        }
        for (size_t i = 128; i < 192; ++i) {
            if (dec_edge[i] != 0.0f) return 55;
        }
        // Block 2 (negative Q8_0 scale, 64..95) must preserve sign & direction.
        std::vector<float> ref_neg(32);
        decode_q8_0(q8_edge.data() + 2 * kQ8BlockBytes, 32, ref_neg.data());
        std::vector<float> got_neg(dec_edge.begin() + 64, dec_edge.begin() + 96);
        if (compare_vectors(ref_neg, got_neg).cosine < 0.99) return 56;
    }
    return 0;
}

int test_memory_plan_16gb_and_12gb_coda_transcode() {
    using namespace ik2::memplan;

    // Realistic Inkling-2-Mini (24 physical layers, 48 visits, L0..19 4-bit 4.27 MiB, L20..23 Q8_0 8.07 MiB).
    auto make_real_mini = [](int body_type) {
        MemoryPlanInputs in{};
        in.n_layer = 24;
        in.n_visit = 48;
        in.n_pass = 3;
        in.core0 = 6;
        in.core1 = 18;
        in.rank = 64;
        in.C = 2304;
        in.H = 24;
        in.KV = 8;
        in.D = 128;
        in.E = 128;
        in.K = 8;
        in.F = 1152;
        in.window = 1024;
        in.d_rel = 16;
        in.extent = 1024;
        in.extent_swa = 1024;
        in.block = 6;
        in.n_vocab = 200058;
        in.n_rows = 201024;

        const size_t sb4 = expert_slot_bytes_for_type(body_type, in.C, in.F);
        const size_t sb8 = expert_slot_bytes_for_type(8, in.C, in.F);
        in.layers.resize(in.n_layer);
        for (int l = 0; l < in.n_layer; ++l) {
            auto& ly = in.layers[l];
            ly.dev = 0;
            ly.sliding = ((l % 6) != 5);
            ly.is_core = (l >= in.core0 && l < in.core1);
            ly.visits = ly.is_core ? in.n_pass : 1;
            ly.expert_type = (l < 20) ? body_type : 8;
            ly.raw_slot_bytes = (l < 20) ? sb4 : sb8;
        }

        in.n_gpu = 1;
        in.gpu_index = 0;
        // Realistic planar Q8 dense weights + output.weight + router + norms + loop gates (with BF16 copy): ~1.35 GiB.
        in.dense_vram_bytes = size_t(1380) << 20;
        in.embd_bytes = size_t(470) << 20;
        in.ctx = 32768;
        in.user_ctx = 32768;
        in.chunk = 512;
        in.batch_width = 1;
        in.batch_rows = 1;
        in.cache_slots = 1;
        in.kv_format = "fp4-global";
        in.kv_row_bytes_sliding = 1024;
        in.kv_row_bytes_global = 576;
        in.kv_vmm_enabled = true;
        in.kv_vmm_floor = 4096;
        in.byte_cache_global = true;
        in.dense_q8 = true;
        in.fast_want = true;
        in.flash_only = true;
        in.use_relb = true;
        in.host_mmap = true;
        in.use_fast_load = true;
        in.serve_mode = true;
        in.cand_scratch_ints = 4096;
        return in;
    };

    const DeviceMemoryInfo gpu16{size_t(15900) << 20, size_t(16384) << 20, false, false};
    const DeviceMemoryInfo gpu24{size_t(24000) << 20, size_t(24576) << 20, false, false};
    const DeviceMemoryInfo gpu12{size_t(10800) << 20, size_t(12288) << 20, true, false};
    const ik2::tier::HostRamInfo ram32{size_t(32) << 30, size_t(20) << 30};

    // 1. 16 GB GPU without transcode: 14.71 GiB experts cannot fit resident, error hints IK2_TRANSCODE_CODA=auto.
    {
        auto in = make_real_mini(40);
        in.fits_all_experts = true;
        const auto est = estimate_memory_plan(in, gpu16);
        if (est.uniform_expert_slots || est.total_expert_bytes != 15797846016ULL || can_fit_resident(in, gpu16)) {
            std::fprintf(stderr, "16 GB raw check unexpected: total=%zu uniform=%d can_fit=%d\n",
                         est.total_expert_bytes, (int)est.uniform_expert_slots, (int)can_fit_resident(in, gpu16));
            return 60;
        }
        const auto chk = check_memory_plan(in, gpu16, ram32);
        if (chk.ok || chk.error.find("IK2_TRANSCODE_CODA=auto") == std::string::npos) {
            std::fprintf(stderr, "expected 16 GB raw check to fail with IK2_TRANSCODE_CODA=auto hint, got:\n%s\n",
                         chk.error.c_str());
            return 61;
        }
    }

    // 2. 16 GB GPU with coda transcode (both NVFP4 and IQ4_NL): 12.81 GiB, uniform 4.27 MiB, 3,072/3,072 resident!
    for (int target : {40, 20}) {
        auto in = make_real_mini(target);
        const size_t saved = apply_coda_transcode(in, target);
        in.fits_all_experts = true;
        if (saved != 2038431744ULL) {
            std::fprintf(stderr, "unexpected savings for target %d: %zu\n", target, saved);
            return 62;
        }
        if (!can_fit_resident(in, gpu16)) {
            const auto chk = check_memory_plan(in, gpu16, ram32);
            std::fprintf(stderr, "expected 16 GB resident to fit with target %d, got:\n%s\n", target, chk.error.c_str());
            return 63;
        }
        const auto chk = check_memory_plan(in, gpu16, ram32);
        if (!chk.ok || !chk.estimate.uniform_expert_slots ||
            chk.estimate.max_expert_slot_bytes != 4478976ULL ||
            chk.estimate.total_expert_bytes != 13759414272ULL ||
            chk.summary.find("coda 4-bit: 4L") == std::string::npos) {
            std::fprintf(stderr, "16 GB resident post-transcode mismatch for target %d: ok=%d total=%zu max_sb=%zu\n",
                         target, (int)chk.ok, chk.estimate.total_expert_bytes, chk.estimate.max_expert_slot_bytes);
            return 64;
        }
    }

    // 3. 24 GB GPU fits raw Q8_0 without transcode (auto mode must stay lossless).
    {
        auto in = make_real_mini(20);
        if (!can_fit_resident(in, gpu24)) {
            std::fprintf(stderr, "expected 24 GB GPU to fit raw Q8_0 coda without transcoding\n");
            return 65;
        }
    }

    // 4. 12 GB GPU-served: transcode cuts pinned host RAM 14.71 -> 12.81 GiB and unifies all 24 layers to 4.27 MiB.
    {
        auto raw12 = make_real_mini(20);
        raw12.is_windows = true;
        raw12.fits_all_experts = false;
        raw12.gpu_served = true;
        raw12.host_mmap = false;
        raw12.chunk = 2048;

        auto tc12 = raw12;
        apply_coda_transcode(tc12, 20);

        const auto chk_raw = check_memory_plan(raw12, gpu12, ram32);
        const auto chk_tc = check_memory_plan(tc12, gpu12, ram32);
        if (!chk_tc.ok || !chk_tc.estimate.uniform_expert_slots ||
            chk_tc.estimate.max_expert_slot_bytes != 4478976ULL ||
            chk_tc.estimate.ram_pinned_experts != 13759414272ULL ||
            chk_tc.estimate.ram_pinned_experts >= chk_raw.estimate.ram_pinned_experts ||
            chk_tc.estimate.vram_expert_cache_min >= chk_raw.estimate.vram_expert_cache_min) {
            std::fprintf(stderr,
                         "12 GB GPU-served coda transcode check failed: raw_ram=%zu tc_ram=%zu raw_min=%zu tc_min=%zu\n",
                         chk_raw.estimate.ram_pinned_experts, chk_tc.estimate.ram_pinned_experts,
                         chk_raw.estimate.vram_expert_cache_min, chk_tc.estimate.vram_expert_cache_min);
            return 66;
        }
    }
    return 0;
}

}  // namespace

int main() {
    if (int rc = test_mode_and_plan_detection(); rc != 0) return rc;
    if (int rc = test_scalar_format_invariants(); rc != 0) return rc;
    if (int rc = test_nvfp4_roundtrip_and_edges(); rc != 0) return rc;
    if (int rc = test_iq4_nl_roundtrip_and_edges(); rc != 0) return rc;
    if (int rc = test_memory_plan_16gb_and_12gb_coda_transcode(); rc != 0) return rc;
    std::puts("coda transcode (Q8_0 -> NVFP4 / IQ4_NL) and 16 GB / 12 GB memory plan tests passed");
    return 0;
}
