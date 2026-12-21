// Unit tests for NemoChonk MXFP4_MOE dequantization, GEMV, and CPU expert evaluation
// verified against an independent FP64 reference.

#include "../src/ik2/gguf_reader.hpp"
#include "../src/nemochonk/cpu_experts.hpp"
#include "../src/nemochonk/mxfp4.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

void test_gguf_geometry() {
    int elems = 0, bytes = 0;
    require(strata::block_geometry(39, elems, bytes), "block_geometry(39) must succeed");
    require(elems == 32 && bytes == 17, "MXFP4 block geometry must be 32 elems / 17 bytes");
    require(std::string(strata::ggml_type_name(39)) == "MXFP4", "ggml_type_name(39) must be MXFP4");
    require(nemo::cpu::supported(39), "MXFP4 must be supported by CPU experts");
    require(nemo::cpu::row_bytes(39, 768) == 24 * 17, "row_bytes(39, 768) must be 408");
    require(nemo::cpu::row_bytes(39, 4096) == 128 * 17, "row_bytes(39, 4096) must be 2176");
}

void test_e8m0_and_e2m1_dequant() {
    // Verify all 255 finite E8M0 exponents including subnormal e=0 (2^-128) and e=1 (2^-127).
    for (int e = 0; e <= 254; ++e) {
        const float f = nemo::mxfp4::e8m0_to_fp32_half(static_cast<uint8_t>(e));
        const double d = nemo::mxfp4::e8m0_to_fp64_half(static_cast<uint8_t>(e));
        require(std::isfinite(f) && f > 0.0f, "e8m0_to_fp32_half must be finite positive");
        require(static_cast<double>(f) == d, "e8m0_to_fp32_half must match exact 2^(e-128)");
    }

    // Verify all 16 E2M1 codes in both low-nibble (0..15) and high-nibble (16..31) slots.
    uint8_t blk[17] = {};
    blk[0] = 129; // scale = 0.5 * 2^(129-127) = 2.0 (half-scale = 2^(129-128) = 2.0)
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(j);
        const uint8_t hi = static_cast<uint8_t>(15 - j);
        blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
    }
    float f32[32] = {};
    double f64[32] = {};
    nemo::mxfp4::dequantize_block_f32(blk, f32);
    nemo::mxfp4::dequantize_row_f64(blk, 32, f64);
    for (int i = 0; i < 32; ++i) {
        require(static_cast<double>(f32[i]) == f64[i], "dequantize_block_f32 must match f64");
    }
    // Check specific E2M1 values at e = 129 (full scale = 4.0, half-scale = 2.0):
    // nibble 0 -> 0.0, nibble 1 -> 0.5*4=2.0, nibble 7 -> 6.0*4=24.0, nibble 8 -> -0.0, nibble 15 -> -24.0.
    require(f32[0] == 0.0f && f32[1] == 2.0f && f32[7] == 24.0f, "positive E2M1 decode mismatch");
    require(f32[8] == 0.0f && f32[9] == -2.0f && f32[15] == -24.0f, "negative E2M1 decode mismatch");
    require(f32[16] == -24.0f && f32[23] == 0.0f && f32[31] == 0.0f, "high-nibble E2M1 decode mismatch");
}

void test_quantize_roundtrip() {
    // Exact representable E2M1 values with scale 1.0 (e = 127) must round-trip with zero error.
    constexpr float exact_vals[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float src[32], dst[32];
    for (int i = 0; i < 32; ++i) src[i] = exact_vals[i % 16];
    uint8_t blk[17] = {};
    nemo::mxfp4::quantize_row_mxfp4(src, 32, blk);
    nemo::mxfp4::dequantize_block_f32(blk, dst);
    for (int i = 0; i < 32; ++i) {
        require(dst[i] == src[i], "exact E2M1 round-trip failed");
    }
}

void test_mxfp4_matvec_against_fp64() {
    std::mt19937 rng(2026);
    for (int K : {256, 768, 4096}) {
        const int rows = 32;
        const size_t rb = nemo::mxfp4::row_bytes(K);
        std::vector<uint8_t> w(static_cast<size_t>(rows) * rb);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = w.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 17;
                blk[0] = static_cast<uint8_t>(120 + (rng() % 14)); // scales 2^-8 .. 2^5
                for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(rng());
            }
        }

        // Exact-Q8 input (every 32-element group has max 127 * scale, so Q8 introduces zero error).
        constexpr int kBatch = 8;
        std::vector<float> x(static_cast<size_t>(kBatch) * K);
        for (int t = 0; t < kBatch; ++t) {
            const float sc = 0.0625f * static_cast<float>(1 + (t % 4));
            for (int i = 0; i < K; ++i) {
                const int q = (i % 32 == 0) ? 127 : (static_cast<int>(rng() % 255) - 127);
                x[static_cast<size_t>(t) * K + i] = static_cast<float>(q) * sc;
            }
        }

        for (int nt : {1, 2, 3, 4, kBatch}) {
            std::vector<float> y_fp32(static_cast<size_t>(nt) * rows, 0.0f);
            std::vector<float> y_q8(static_cast<size_t>(nt) * rows, 0.0f);
            const float* xs[kBatch];
            float* ys_f[kBatch];
            float* ys_q[kBatch];
            for (int t = 0; t < nt; ++t) {
                xs[t] = x.data() + static_cast<size_t>(t) * K;
                ys_f[t] = y_fp32.data() + static_cast<size_t>(t) * rows;
                ys_q[t] = y_q8.data() + static_cast<size_t>(t) * rows;
            }
            nemo::cpu::matvec_rows_fp32(39, w.data(), rb, K, 0, rows, xs, nt, ys_f);
            nemo::cpu::matvec_rows_q8_host(39, w.data(), rb, K, 0, rows, xs, nt, ys_q);

            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* wrow = w.data() + static_cast<size_t>(r) * rb;
                    const double ref = nemo::mxfp4::dot_row_f64(wrow, xs[t], K);
                    std::vector<double> wref(static_cast<size_t>(K));
                    nemo::mxfp4::dequantize_row_f64(wrow, K, wref.data());
                    double l1 = 0.0;
                    for (int k = 0; k < K; ++k) l1 += std::fabs(wref[k] * static_cast<double>(xs[t][k]));
                    const double tol_f = 5e-6 * l1 + 1e-5;
                    const double tol_q = 1e-5 * l1 + 1e-4;
                    if (!(std::fabs(static_cast<double>(ys_f[t][r]) - ref) <= tol_f)) {
                        std::fprintf(stderr, "FP32 matvec mismatch K=%d nt=%d t=%d r=%d got=%g ref=%g l1=%g\n",
                                     K, nt, t, r, ys_f[t][r], ref, l1);
                        throw std::runtime_error("MXFP4 FP32 matvec disagrees with FP64 reference");
                    }
                    if (!(std::fabs(static_cast<double>(ys_q[t][r]) - ref) <= tol_q)) {
                        std::fprintf(stderr, "Q8 matvec mismatch K=%d nt=%d t=%d r=%d got=%g ref=%g l1=%g\n",
                                     K, nt, t, r, ys_q[t][r], ref, l1);
                        throw std::runtime_error("MXFP4 Q8 matvec disagrees with FP64 reference");
                    }
                }
            }
        }
    }
}

void test_all_expert_types_and_run_layer() {
    std::mt19937 rng(777);
    constexpr int L = 256;
    constexpr int H = 512;

    for (uint32_t type : {39u, 10u, 16u, 17u, 18u}) {
        require(nemo::cpu::supported(type), "expected supported NemoChonk expert type");
        const size_t up_rb = nemo::cpu::row_bytes(type, L);
        const size_t down_rb = nemo::cpu::row_bytes(type, H);
        std::vector<uint8_t> up_w(static_cast<size_t>(H) * up_rb);
        std::vector<uint8_t> down_w(static_cast<size_t>(L) * down_rb);
        for (auto& b : up_w) b = static_cast<uint8_t>(rng());
        for (auto& b : down_w) b = static_cast<uint8_t>(rng());

        auto set_finite_scales = [&](std::vector<uint8_t>& buf, size_t rb, int rows, int cols) {
            const int ge = (type == 39u) ? 32 : 256;
            const size_t bb = rb / static_cast<size_t>(cols / ge);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < cols / ge; ++b) {
                    uint8_t* blk = buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb;
                    if (type == 39u) {
                        blk[0] = 121;
                    } else if (type == 10u) {
                        blk[80] = 0; blk[81] = 0x10;
                        blk[82] = 0; blk[83] = 0x14;
                    } else {
                        blk[0] = 0; blk[1] = 0x10;
                    }
                }
            }
        };
        set_finite_scales(up_w, up_rb, H, L);
        set_finite_scales(down_w, down_rb, L, H);

        require(nemo::cpu::self_check(type, up_w.data(), up_rb, L, 32) < 1e-4, "self_check up failed");
        require(nemo::cpu::self_check(type, down_w.data(), down_rb, H, 32) < 1e-4, "self_check down failed");

        // Compare run_layer across thread counts and token counts against single-thread reference
        // and (for MXFP4) against an independent FP64 expert evaluation.
        const nemo::cpu::LayerDesc desc{type, type, up_rb, down_rb, L, H};
        constexpr int kTokens = 10;
        std::vector<float> comp(static_cast<size_t>(kTokens) * L);
        for (int t = 0; t < kTokens; ++t) {
            for (int i = 0; i < L; ++i) {
                const int q = (i % 32 == 0) ? 127 : (static_cast<int>(rng() % 255) - 127);
                comp[static_cast<size_t>(t) * L + i] = static_cast<float>(q) * 0.005f;
            }
        }

        std::vector<float> ref_single(static_cast<size_t>(kTokens) * L, 0.0f);
        nemo::cpu::ExpertJob job{};
        job.up = up_w.data();
        job.down = down_w.data();
        job.nt = 1;
        job.slot[0] = 0;
        for (int t = 0; t < kTokens; ++t) {
            job.token[0] = t;
            nemo::cpu::run_layer(desc, &job, 1, comp.data(), kTokens,
                                 ref_single.data() + static_cast<size_t>(t) * L, 1, 0);
        }

        // For MXFP4, also verify against independent FP64 up -> relu_squared_capped -> down.
        if (type == 39u) {
            std::vector<float> mid(H);
            for (int t = 0; t < kTokens; ++t) {
                const float* xt = comp.data() + static_cast<size_t>(t) * L;
                for (int r = 0; r < H; ++r) {
                    const double u = nemo::mxfp4::dot_row_f64(up_w.data() + static_cast<size_t>(r) * up_rb, xt, L);
                    mid[r] = nemo::cpu::relu_squared_capped(static_cast<float>(u));
                }
                double max_abs = 0.0, max_ref = 0.0;
                for (int r = 0; r < L; ++r) {
                    const double d = nemo::mxfp4::dot_row_f64(down_w.data() + static_cast<size_t>(r) * down_rb, mid.data(), H);
                    max_abs = std::max(max_abs, std::fabs(d - static_cast<double>(ref_single[static_cast<size_t>(t) * L + r])));
                    max_ref = std::max(max_ref, std::fabs(d));
                }
                require(max_abs / (max_ref + 1e-3) < 0.015, "MXFP4 run_layer deviates from FP64 reference");
            }
        }

        // Verify multi-threaded / multi-token slot placement determinism.
        std::vector<float> parts(static_cast<size_t>(kTokens) * L);
        for (int nt : {1, 2, 3, 4, kTokens}) {
            job.nt = nt;
            for (int t = 0; t < nt; ++t) {
                job.token[t] = t;
                job.slot[t] = nt - 1 - t;
            }
            for (int rep = 0; rep < 8; ++rep) {
                std::fill(parts.begin(), parts.end(), std::numeric_limits<float>::quiet_NaN());
                nemo::cpu::run_layer(desc, &job, 1, comp.data(), nt, parts.data(), 4, rep % 2 ? 1000 : 0);
                for (int t = 0; t < nt; ++t) {
                    const float* expected = ref_single.data() + static_cast<size_t>(t) * L;
                    const float* actual = parts.data() + static_cast<size_t>(job.slot[t]) * L;
                    for (int i = 0; i < L; ++i) {
                        if (!(std::fabs(actual[i] - expected[i]) <= 1e-5f * (std::fabs(expected[i]) + 1.0f))) {
                            throw std::runtime_error("threaded run_layer slot mismatch");
                        }
                    }
                }
            }
        }
    }
}

void test_benchmark_probe() {
    const double gbps = nemo::cpu::benchmark_gbps(39, 768, 512, 2);
    require(std::isfinite(gbps) && gbps > 0.0, "benchmark_gbps must return positive finite throughput");
}

} // namespace

int main() {
    test_gguf_geometry();
    test_e8m0_and_e2m1_dequant();
    test_quantize_roundtrip();
    test_mxfp4_matvec_against_fp64();
    test_all_expert_types_and_run_layer();
    test_benchmark_probe();
    std::printf("nemochonk_mxfp4_test: ok (simd=%d)\n", static_cast<int>(nemo::cpu::simd_level()));
    return 0;
}
