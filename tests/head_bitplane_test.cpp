// Exhaustive pure-C++20 unit tests for the exact 2-stage bit-plane LM head:
//   1. Lossless Q8_0 4-bit split-plane decomposition (hi4 + lo4 reconstructs every int8 bit-for-bit).
//   2. Sign-extension unpack_s4x4 across all 16 signed 4-bit nibbles and all 4 lanes.
//   3. FP16 round-toward-+infinity upper bound monotonicity (including subnormals & overflow).
//   4. Order-preserving float <-> uint32 and (val, ~row) tie-breaking (lowest index wins, -0.0 == +0.0).
//   5. Cauchy-Schwarz per-row interval bound verification across Q8_0 (split & attached), Q6_K, Q4_K, Q5_K.
//   6. Full Stage 1 + Seed + Stage 2 simulation across thousands of random, peaked, sparse, heavy-tailed,
//      tie, near-tie, padded-tail (n_vocab < n_rows), NaN/Inf, and adversarial vectors -> 0 bound
//      violations, 0 false negatives, 100% exact greedy argmax match, plus pruned-tile statistics.
//   7. VRAM footprint calculation (Q8_0 zero-extra-VRAM split-plane vs attached mode for Inkling-2 & Qwen4).

#include "head_bitplane_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace tintero::bitplane;

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

int test_q8_lossless_split_and_unpack() {
    // Exhaustively test every single int8_t value [-128..127] in every nibble position (0..3).
    for (int base = -128; base <= 127; ++base) {
        int8_t qs[4] = {
            static_cast<int8_t>(base),
            static_cast<int8_t>(((base + 37 + 128) & 255) - 128),
            static_cast<int8_t>(((base * 3 + 91 + 128) & 255) - 128),
            static_cast<int8_t>(-128 + ((base + 128) ^ 0x5A))
        };
        const uint16_t hi16 = pack_q8_hi4_host(qs, 0);
        const uint16_t lo16 = pack_q8_lo4_host(qs, 0);
        const uint32_t rec = combine_hi4_lo4_x4_host(hi16, lo16);
        const uint32_t s4 = unpack_s4x4_host(hi16);
        for (int j = 0; j < 4; ++j) {
            const int8_t got = static_cast<int8_t>((rec >> (8 * j)) & 0xFFu);
            if (got != qs[j]) {
                std::fprintf(stderr, "FAIL q8 split lossless: base=%d j=%d got=%d exp=%d\n",
                             base, j, static_cast<int>(got), static_cast<int>(qs[j]));
                return 1;
            }
            const int8_t hi_s = static_cast<int8_t>((s4 >> (8 * j)) & 0xFFu);
            const int exp_hi = static_cast<int>(qs[j] >> 4);
            const int lo_c = (static_cast<int>(qs[j]) & 15) - 8;
            if (static_cast<int>(hi_s) != exp_hi || hi_s < -8 || hi_s > 7) {
                std::fprintf(stderr, "FAIL unpack_s4x4: q=%d got_hi=%d exp_hi=%d\n",
                             static_cast<int>(qs[j]), static_cast<int>(hi_s), exp_hi);
                return 2;
            }
            if (16 * static_cast<int>(hi_s) + 8 + lo_c != static_cast<int>(qs[j])) {
                std::fprintf(stderr, "FAIL centered decomposition: q=%d\n", static_cast<int>(qs[j]));
                return 3;
            }
        }
    }
    return 0;
}

int test_f16_round_up_and_ordering() {
    // 1. FP16 round-toward-+infinity upper bound guarantee.
    const float edge_vals[] = {
        0.0f, 1e-30f, 1e-10f, 5.9604645e-8f, 6.0e-8f, 6.103515625e-5f,
        1e-4f, 0.1f, 0.33333334f, 1.0f, 1.0005f, 3.14159265f, 100.1234f,
        65503.9f, 65504.0f, 65504.1f, 70000.0f, std::numeric_limits<float>::infinity()
    };
    for (float v : edge_vals) {
        const uint16_t h = f32_to_f16_round_up_host(v);
        const float up = f16_to_f32_host(h);
        if (!(up >= v)) {
            std::fprintf(stderr, "FAIL f16_round_up: v=%g up=%g (h=0x%04x)\n", v, up, h);
            return 4;
        }
    }
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> ulog(-25.0f, 16.0f);
    for (int i = 0; i < 20000; ++i) {
        const float v = std::exp2(ulog(rng));
        const uint16_t h = f32_to_f16_round_up_host(v);
        const float up = f16_to_f32_host(h);
        if (!(up >= v)) {
            std::fprintf(stderr, "FAIL f16_round_up random: v=%.9g up=%.9g\n", v, up);
            return 5;
        }
        // Also ensure it is tight: decrementing h by 1 (when h > 0 and finite) must drop below v.
        if (h > 0 && h < 0x7C00u && f16_to_f32_host(static_cast<uint16_t>(h - 1)) >= v) {
            std::fprintf(stderr, "FAIL f16_round_up not tight: v=%.9g h=0x%04x prev=%.9g\n",
                         v, h, f16_to_f32_host(static_cast<uint16_t>(h - 1)));
            return 6;
        }
    }

    // 2. Order-preserving float <-> uint32 & tie-breaking.
    const float sorted_vals[] = {
        -std::numeric_limits<float>::infinity(), -1e38f, -1000.0f, -1.0f, -1e-20f,
        0.0f, 1e-20f, 1.0f, 1000.0f, 1e38f, std::numeric_limits<float>::infinity()
    };
    for (size_t i = 0; i + 1 < sizeof(sorted_vals) / sizeof(sorted_vals[0]); ++i) {
        const uint32_t oa = float_to_u32_ordered_host(sorted_vals[i]);
        const uint32_t ob = float_to_u32_ordered_host(sorted_vals[i + 1]);
        if (!(oa < ob)) {
            std::fprintf(stderr, "FAIL ordered float monotonicity at i=%zu\n", i);
            return 7;
        }
        const float back = u32_ordered_to_float_host(oa);
        if (back != sorted_vals[i]) {
            std::fprintf(stderr, "FAIL ordered float roundtrip at i=%zu\n", i);
            return 8;
        }
    }
    // Canonicalize -0.0f == +0.0f and verify lowest row wins ties.
    if (float_to_u32_ordered_host(-0.0f) != float_to_u32_ordered_host(+0.0f)) {
        std::fprintf(stderr, "FAIL -0.0f != +0.0f in ordered mapping\n");
        return 9;
    }
    const uint64_t p_row5 = pack_val_row_host(-0.0f, 5);
    const uint64_t p_row12 = pack_val_row_host(+0.0f, 12);
    if (!(p_row5 > p_row12) || unpack_row_host(p_row5) != 5 || unpack_row_host(p_row12) != 12) {
        std::fprintf(stderr, "FAIL tie-breaking on +/-0.0f\n");
        return 10;
    }
    return 0;
}

// Synthetic GGUF block generators for all 4 supported quant types.
std::vector<uint8_t> make_random_q8_0(int n_rows, int n_in, std::mt19937& rng) {
    const int nb = n_in / 32;
    std::vector<uint8_t> raw(static_cast<size_t>(n_rows) * nb * 34u);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.05f);
    std::uniform_int_distribution<int> q_dist(-128, 127);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            write_u16_le(blk, f32_to_f16_rn_host(d_dist(rng)));
            auto* qs = reinterpret_cast<int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) qs[j] = static_cast<int8_t>(q_dist(rng));
        }
    }
    return raw;
}

std::vector<uint8_t> make_random_q6_k(int n_rows, int n_in, std::mt19937& rng) {
    const int nsb = n_in / 256;
    std::vector<uint8_t> raw(static_cast<size_t>(n_rows) * nsb * 210u);
    std::uniform_real_distribution<float> d_dist(0.0002f, 0.02f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(-32, 31);
    for (int r = 0; r < n_rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nsb + sb) * 210u;
            for (int i = 0; i < 192; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
            for (int i = 0; i < 16; ++i) reinterpret_cast<int8_t*>(blk + 192)[i] = static_cast<int8_t>(sc_dist(rng));
            write_u16_le(blk + 208, f32_to_f16_rn_host(d_dist(rng)));
        }
    }
    return raw;
}

std::vector<uint8_t> make_random_q45_k(int ggml_type, int n_rows, int n_in, std::mt19937& rng) {
    const bool is_q5 = (ggml_type == kTypeQ5_K);
    const size_t blk_bytes = is_q5 ? 176u : 144u;
    const int nsb = n_in / 256;
    std::vector<uint8_t> raw(static_cast<size_t>(n_rows) * nsb * blk_bytes);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.03f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int r = 0; r < n_rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = raw.data() + (static_cast<size_t>(r) * nsb + sb) * blk_bytes;
            write_u16_le(blk, f32_to_f16_rn_host(d_dist(rng)));
            write_u16_le(blk + 2, f32_to_f16_rn_host(d_dist(rng)));
            for (size_t i = 4; i < blk_bytes; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
        }
    }
    return raw;
}

// Brute-force exact argmax (lowest index wins ties).
std::pair<int, float> brute_force_argmax(const CpuBitplaneIndex& idx, const float* x, int n_vocab) {
    float best_v = -std::numeric_limits<float>::infinity();
    int best_r = -1;
    for (int r = 0; r < n_vocab; ++r) {
        const float v = exact_dot_row_cpu(idx, r, x);
        if (v > best_v || (v == best_v && (best_r < 0 || r < best_r))) {
            best_v = v;
            best_r = r;
        }
    }
    return {best_r, best_v};
}

int verify_format_exhaustive(int ggml_type, bool split_q8, const char* label) {
    std::mt19937 rng(20260401u + static_cast<unsigned>(ggml_type) * 17u + (split_q8 ? 1u : 0u));
    const int n_in = 256;      // 8 blocks of 32 (1 block per rho group)
    const int n_rows = 263;    // Non-multiple of 16 to test partial tail tile
    const int n_vocab = 251;   // Strictly < n_rows (like Inkling-2-Mini 200058 < 201024)

    std::vector<uint8_t> raw;
    if (ggml_type == kTypeQ8_0) raw = make_random_q8_0(n_rows, n_in, rng);
    else if (ggml_type == kTypeQ6_K) raw = make_random_q6_k(n_rows, n_in, rng);
    else raw = make_random_q45_k(ggml_type, n_rows, n_in, rng);

    // Copy the highest-L2-norm row into BOTH row 19 and row 173 (different tiles) so x = w_19 is
    // mathematically guaranteed to tie for the global maximum between rows 19 and 173 (19 must win!).
    const size_t rb = type_row_bytes(ggml_type, n_in);
    {
        int max_norm_r = 0;
        double max_norm_sq = -1.0;
        std::vector<float> tmp_w(n_in);
        for (int r = 0; r < n_vocab; ++r) {
            decode_row_f32_host(ggml_type, raw.data() + static_cast<size_t>(r) * rb, n_in, tmp_w.data());
            double sq = 0.0;
            for (float v : tmp_w) sq += static_cast<double>(v) * static_cast<double>(v);
            if (sq > max_norm_sq) {
                max_norm_sq = sq;
                max_norm_r = r;
            }
        }
        std::vector<uint8_t> max_row_bytes(raw.begin() + static_cast<size_t>(max_norm_r) * rb,
                                           raw.begin() + static_cast<size_t>(max_norm_r + 1) * rb);
        // If max_norm_r < 19, replace it with row 0's copy (or row 1) so no row < 19 ties with 19!
        if (max_norm_r < 19) {
            std::memcpy(raw.data() + static_cast<size_t>(max_norm_r) * rb, raw.data() + 20u * rb, rb);
        }
        std::memcpy(raw.data() + 19u * rb, max_row_bytes.data(), rb);
        std::memcpy(raw.data() + 173u * rb, max_row_bytes.data(), rb);
    }

    // Plant a super-large padding row at index 255 (>= n_vocab) that MUST NEVER be picked!
    if (ggml_type == kTypeQ8_0) {
        uint8_t* pad_row = raw.data() + 255u * rb;
        for (int b = 0; b < n_in / 32; ++b) {
            write_u16_le(pad_row + b * 34u, f32_to_f16_rn_host(100.0f));
            std::memset(pad_row + b * 34u + 2, 127, 32);
        }
    }

    const CpuBitplaneIndex idx = build_cpu_bitplane(ggml_type, raw.data(), n_in, n_rows, split_q8);

    // For split Q8_0, verify bit-for-bit lossless reconstruction of every int8 weight & fp16 scale
    // from hi_tiled + lo_tiled + d_tiled, and dot-product parity against raw Q8_0 decode.
    if (split_q8) {
        for (int r = 0; r < n_rows; ++r) {
            const int tile = r >> 4;
            const int in_tile = r & 15;
            const int g = in_tile & 7;
            const bool hi_row = (in_tile >= 8);
            for (int b = 0; b < n_in / 32; ++b) {
                const uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 34u;
                const uint16_t exp_d = read_u16_le(blk);
                const uint16_t got_d = idx.d_tiled[(static_cast<size_t>(tile) * idx.nb32 + b) * 16u + in_tile];
                if (got_d != exp_d) {
                    std::fprintf(stderr, "FAIL %s split-plane scale mismatch row=%d b=%d got=0x%04x exp=0x%04x\n",
                                 label, r, b, got_d, exp_d);
                    return 11;
                }
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int half16 = 0; half16 < 2; ++half16) {
                    for (int tig = 0; tig < 4; ++tig) {
                        const int src_lane = (g << 2) | tig;
                        const size_t cell = (static_cast<size_t>(tile) * idx.nb32 + b) * 32u + src_lane;
                        const uint32_t hw = half16 ? idx.hi_tiled[cell].y : idx.hi_tiled[cell].x;
                        const uint32_t lw = half16 ? idx.lo_tiled[cell].y : idx.lo_tiled[cell].x;
                        const uint16_t hi16 = hi_row ? static_cast<uint16_t>(hw >> 16) : static_cast<uint16_t>(hw & 0xFFFFu);
                        const uint16_t lo16 = hi_row ? static_cast<uint16_t>(lw >> 16) : static_cast<uint16_t>(lw & 0xFFFFu);
                        const uint32_t w = combine_hi4_lo4_x4_host(hi16, lo16);
                        for (int j = 0; j < 4; ++j) {
                            const int8_t got_q = static_cast<int8_t>((w >> (8 * j)) & 0xFFu);
                            const int8_t exp_q = qs[half16 * 16 + tig * 4 + j];
                            if (got_q != exp_q) {
                                std::fprintf(stderr, "FAIL %s split-plane q mismatch row=%d b=%d k=%d got=%d exp=%d\n",
                                             label, r, b, half16 * 16 + tig * 4 + j,
                                             static_cast<int>(got_q), static_cast<int>(exp_q));
                                return 11;
                            }
                        }
                    }
                }
            }
        }
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(n_in);
        for (float& v : x) v = nd(rng);
        for (int r = 0; r < n_rows; ++r) {
            std::vector<float> w(n_in);
            decode_row_f32_host(kTypeQ8_0, raw.data() + static_cast<size_t>(r) * rb, n_in, w.data());
            double ref_d = 0.0;
            for (int k = 0; k < n_in; ++k) ref_d += static_cast<double>(w[k]) * static_cast<double>(x[k]);
            const float got = exact_dot_row_cpu(idx, r, x.data());
            const float ref = static_cast<float>(ref_d);
            if (std::fabs(got - ref) > 1e-5f * (1.0f + std::fabs(ref))) {
                std::fprintf(stderr, "FAIL %s split-plane dot mismatch row=%d got=%.9g ref=%.9g\n", label, r, got, ref);
                return 11;
            }
        }
    }

    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_int_distribution<int> row_pick(0, n_vocab - 1);
    std::vector<float> x(n_in);
    std::vector<float> w_target(n_in);

    int total_queries = 0;
    int total_violations = 0;
    long long total_tiles_all = 0;
    long long surviving_tiles_peaked = 0;
    long long total_tiles_peaked = 0;

    auto run_query = [&](const char* kind, bool track_pruning) -> int {
        const auto ref = brute_force_argmax(idx, x.data(), n_vocab);
        const auto sim = simulate_bitplane_argmax(idx, x.data(), n_vocab, true);
        ++total_queries;
        total_violations += sim.bound_violations;
        total_tiles_all += sim.total_tiles;
        if (track_pruning) {
            total_tiles_peaked += sim.total_tiles;
            surviving_tiles_peaked += sim.surviving_tiles;
        }
        if (sim.bound_violations != 0) {
            std::fprintf(stderr, "FAIL %s (%s): %d Cauchy-Schwarz bound violations!\n",
                         label, kind, sim.bound_violations);
            return 20;
        }
        if (sim.best_row != ref.first || sim.best_val != ref.second) {
            std::fprintf(stderr, "FAIL %s (%s): argmax mismatch got=(%d, %.9g) exp=(%d, %.9g)\n",
                         label, kind, sim.best_row, sim.best_val, ref.first, ref.second);
            return 21;
        }
        if (sim.best_row < 0 || sim.best_row >= n_vocab) {
            std::fprintf(stderr, "FAIL %s (%s): picked out-of-vocab row %d >= %d\n",
                         label, kind, sim.best_row, n_vocab);
            return 22;
        }
        return 0;
    };

    // A. 300 random Gaussian vectors
    for (int q = 0; q < 300; ++q) {
        for (float& v : x) v = gauss(rng);
        if (int rc = run_query("gaussian", false)) return rc;
    }

    // B. 300 realistic LLM-like peaked activations (aligned with a random vocab row + noise -> tests pruning!)
    for (int q = 0; q < 300; ++q) {
        const int target = row_pick(rng);
        decode_row_f32_host(ggml_type, raw.data() + static_cast<size_t>(target) * rb, n_in, w_target.data());
        for (int k = 0; k < n_in; ++k) x[k] = 4.0f * w_target[k] + 0.05f * gauss(rng);
        if (int rc = run_query("peaked", true)) return rc;
    }

    // C. 100 exact-tie queries targeting duplicate rows (19 and 173 -> MUST pick 19!)
    decode_row_f32_host(ggml_type, raw.data() + 19u * rb, n_in, w_target.data());
    for (int q = 0; q < 100; ++q) {
        const float scale = 0.5f + 0.1f * static_cast<float>(q);
        for (int k = 0; k < n_in; ++k) x[k] = scale * w_target[k];
        if (int rc = run_query("exact-tie", false)) return rc;
        const auto sim = simulate_bitplane_argmax(idx, x.data(), n_vocab, false);
        if (sim.best_row != 19) {
            std::fprintf(stderr, "FAIL %s (exact-tie): expected row 19 to beat duplicate row 173, got %d\n",
                         label, sim.best_row);
            return 23;
        }
    }

    // D. 100 adversarial residual-aligned vectors (x aligned with w_r - w_hat_r + negative noise to attack Cauchy-Schwarz!)
    for (int q = 0; q < 100; ++q) {
        const int target = row_pick(rng);
        decode_row_f32_host(ggml_type, raw.data() + static_cast<size_t>(target) * rb, n_in, w_target.data());
        // Construct x with extreme per-block spikes (1 huge outlier + small entries -> attacks FP32->Q8 x quantization!)
        for (int b = 0; b < n_in / 32; ++b) {
            x[b * 32 + (q & 31)] = (q & 1 ? 500.0f : -500.0f);
            for (int j = 0; j < 32; ++j) {
                if (j == (q & 31)) continue;
                x[b * 32 + j] = (w_target[b * 32 + j] >= 0.0f ? 2.5f : -2.5f);
            }
        }
        if (int rc = run_query("adversarial-spike", false)) return rc;
    }

    // E. 50 adversarial sparse / single-group / tiny-scale / all-negative / all-zero vectors
    for (int q = 0; q < 50; ++q) {
        std::fill(x.begin(), x.end(), 0.0f);
        if (q == 0) {
            // All-zero input -> every row scores 0.0f -> MUST return row 0!
        } else if (q == 1) {
            // All -0.0f input -> MUST return row 0!
            std::fill(x.begin(), x.end(), -0.0f);
        } else if (q < 10) {
            // Single active rho group only
            const int grp = q % kRhoGroups;
            for (int k = grp * 32; k < (grp + 1) * 32; ++k) x[k] = 10.0f * gauss(rng);
        } else if (q < 25) {
            // Tiny subnormal-adjacent magnitude (1e-5)
            for (float& v : x) v = 1e-5f * gauss(rng);
        } else {
            // Large magnitude (1e3)
            for (float& v : x) v = 1e3f * gauss(rng);
        }
        if (int rc = run_query("edge-scale", false)) return rc;
    }

    // F. Non-finite input detection (NaN / Inf)
    std::fill(x.begin(), x.end(), 1.0f);
    x[137] = std::numeric_limits<float>::quiet_NaN();
    const auto nf_sim = simulate_bitplane_argmax(idx, x.data(), n_vocab, false);
    if (!nf_sim.nonfinite || !std::isnan(nf_sim.best_val)) {
        std::fprintf(stderr, "FAIL %s: NaN input not flagged nonfinite\n", label);
        return 24;
    }

    const double pruned_pct =
        100.0 * (1.0 - static_cast<double>(surviving_tiles_peaked) / static_cast<double>(total_tiles_peaked));
    std::printf("  %-14s: %d queries, %d bound violations, 100%% exact argmax, %.1f%% tiles pruned (peaked)\n",
                label, total_queries, total_violations, pruned_pct);
    if (pruned_pct < 70.0) {
        std::fprintf(stderr, "FAIL %s: expected >= 70%% tile pruning on peaked queries, got %.1f%%\n",
                     label, pruned_pct);
        return 25;
    }
    return 0;
}

int test_large_vocab_pruning_and_memory() {
    // 1. Verify realistic large-vocab (4096 rows x 2304 K) Q8_0 split-plane pruning rate!
    std::mt19937 rng(77777u);
    const int n_in = 2304;
    const int n_rows = 4096;
    auto raw = make_random_q8_0(n_rows, n_in, rng);
    const CpuBitplaneIndex idx = build_cpu_bitplane(kTypeQ8_0, raw.data(), n_in, n_rows, true);

    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x(n_in), w_t(n_in);
    const size_t rb = type_row_bytes(kTypeQ8_0, n_in);
    long long tot_tiles = 0, surv_tiles = 0;
    for (int q = 0; q < 20; ++q) {
        const int target = (q * 197) % n_rows;
        decode_row_f32_host(kTypeQ8_0, raw.data() + static_cast<size_t>(target) * rb, n_in, w_t.data());
        for (int k = 0; k < n_in; ++k) x[k] = 5.0f * w_t[k] + 0.05f * gauss(rng);
        const auto sim = simulate_bitplane_argmax(idx, x.data(), n_rows, false);
        const auto ref = brute_force_argmax(idx, x.data(), n_rows);
        if (sim.best_row != ref.first || sim.best_val != ref.second) {
            std::fprintf(stderr, "FAIL large-vocab Q8_0 argmax mismatch q=%d\n", q);
            return 30;
        }
        tot_tiles += sim.total_tiles;
        surv_tiles += sim.surviving_tiles;
    }
    const double pruned_pct = 100.0 * (1.0 - static_cast<double>(surv_tiles) / static_cast<double>(tot_tiles));
    std::printf("  Q8_0 4096x2304: 20 peaked queries, 100%% exact argmax, %.2f%% tiles pruned (avg %.1f / %d surviving)\n",
                pruned_pct, static_cast<double>(surv_tiles) / 20.0, n_rows / 16);
    if (pruned_pct < 95.0) {
        std::fprintf(stderr, "FAIL large-vocab Q8_0 pruning too low: %.2f%%\n", pruned_pct);
        return 31;
    }

    // 2. Verify Inkling-2-Mini (201024 x 2304, Q8_0) VRAM footprint: split-plane vs attached.
    const auto ik2_split = estimate_bitplane_bytes(kTypeQ8_0, 2304, 201024, true);
    const auto ik2_attach = estimate_bitplane_bytes(kTypeQ8_0, 2304, 200058, false);
    const double split_net_mib = static_cast<double>(ik2_split.net_extra) / 1048576.0;
    const double attach_mib = static_cast<double>(ik2_attach.total) / 1048576.0;
    std::printf("  Inkling-2-Mini Q8_0 VRAM: split-plane=%.1f MiB total (+%.2f MiB net vs planar), attached=+%.1f MiB\n",
                static_cast<double>(ik2_split.total) / 1048576.0, split_net_mib, attach_mib);
    // Split-plane replaces planar Q8_0 (hi + lo + d == planar Q8_0 exactly), so net overhead is < 5 MiB!
    if (ik2_split.hi_tiled + ik2_split.lo_tiled + ik2_split.d_tiled != ik2_split.replaced_raw) {
        std::fprintf(stderr, "FAIL split-plane Q8_0 planes != replaced planar Q8_0 bytes (%zu vs %zu)\n",
                     ik2_split.hi_tiled + ik2_split.lo_tiled + ik2_split.d_tiled, ik2_split.replaced_raw);
        return 32;
    }
    if (split_net_mib > 5.0) {
        std::fprintf(stderr, "FAIL split-plane net overhead too high: %.2f MiB\n", split_net_mib);
        return 33;
    }

    // 3. Verify Qwen4 (248320 x 2048) Q6_K and Q4_K sizing.
    const auto q4_q6k = estimate_bitplane_bytes(kTypeQ6_K, 2048, 248320, false);
    const auto q4_q4k = estimate_bitplane_bytes(kTypeQ4_K, 2048, 248320, false);
    if (q4_q6k.m_tiled != 0 || q4_q4k.m_tiled != q4_q4k.d_tiled || q4_q6k.total == 0) {
        std::fprintf(stderr, "FAIL Qwen4 VRAM estimate mismatch\n");
        return 34;
    }
    std::printf("  Qwen4 248320x2048 VRAM: Q6_K attached=%.1f MiB, Q4_K attached=%.1f MiB\n",
                static_cast<double>(q4_q6k.total) / 1048576.0,
                static_cast<double>(q4_q4k.total) / 1048576.0);
    return 0;
}

}  // namespace

int main() {
    if (int rc = test_q8_lossless_split_and_unpack(); rc != 0) return rc;
    if (int rc = test_f16_round_up_and_ordering(); rc != 0) return rc;
    if (int rc = verify_format_exhaustive(kTypeQ8_0, true, "Q8_0 split"); rc != 0) return rc;
    if (int rc = verify_format_exhaustive(kTypeQ8_0, false, "Q8_0 attached"); rc != 0) return rc;
    if (int rc = verify_format_exhaustive(kTypeQ6_K, false, "Q6_K attached"); rc != 0) return rc;
    if (int rc = verify_format_exhaustive(kTypeQ4_K, false, "Q4_K attached"); rc != 0) return rc;
    if (int rc = verify_format_exhaustive(kTypeQ5_K, false, "Q5_K attached"); rc != 0) return rc;
    if (int rc = test_large_vocab_pruning_and_memory(); rc != 0) return rc;
    std::puts("exact 2-stage bit-plane LM head tests passed (0 bound violations, 0 false negatives)");
    return 0;
}
