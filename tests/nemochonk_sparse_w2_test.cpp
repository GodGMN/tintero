#include "../src/nemochonk/sparse_w2.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("nemochonk_sparse_w2_test: " + msg);
}

uint16_t float_to_half_exact_pow2(float f) {
    // Handles exact small powers of 2 and signed normal floats cleanly for synthetic GGUF blocks.
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = int((bits >> 23) & 0xffu) - 127;
    const uint32_t man = bits & 0x7fffffu;
    if (f == 0.0f) return static_cast<uint16_t>(sign);
    const int hexp = exp + 15;
    require(hexp > 0 && hexp < 31, "half exponent out of normal range");
    return static_cast<uint16_t>(sign | (uint32_t(hexp) << 10) | (man >> 13));
}

std::vector<uint8_t> make_synthetic_weights(int type, int rows, int cols, uint32_t seed) {
    const int blk_bytes = nemo::sparse_w2_detail::row_block_bytes(type);
    const int scale_off = (type == 10) ? 80 : 0;
    const size_t n_blk = size_t(cols / 256);
    const size_t row_stride = n_blk * size_t(blk_bytes);
    std::vector<uint8_t> data(size_t(rows) * row_stride);
    uint32_t state = seed;
    for (uint8_t& b : data) {
        state = 1664525u * state + 1013904223u;
        b = static_cast<uint8_t>(state >> 24);
    }
    const uint16_t d_bits = float_to_half_exact_pow2(1.0f / 1024.0f);
    const uint16_t dmin_bits = float_to_half_exact_pow2(1.0f / 512.0f);
    for (size_t j = 0; j < data.size(); j += size_t(blk_bytes)) {
        nemo::sparse_w2_detail::store_u16_le(data.data() + j + scale_off, d_bits);
        if (type == 10) nemo::sparse_w2_detail::store_u16_le(data.data() + j + scale_off + 2, dmin_bits);
    }
    return data;
}

void test_base6_lut() {
    constexpr int8_t kVals[6] = {-43, -25, -8, 8, 25, 43};
    for (int code = 0; code < 216; ++code) {
        const uint32_t entry = nemo::sparse_w2_detail::h_base6_lut[code];
        const int8_t v0 = static_cast<int8_t>(entry & 0xffu);
        const int8_t v1 = static_cast<int8_t>((entry >> 8) & 0xffu);
        const int8_t v2 = static_cast<int8_t>((entry >> 16) & 0xffu);
        require(v0 == kVals[code % 6], "base6 lut lane 0 mismatch");
        require(v1 == kVals[(code / 6) % 6], "base6 lut lane 1 mismatch");
        require(v2 == kVals[(code / 36) % 6], "base6 lut lane 2 mismatch");
    }
    for (int code = 216; code < 256; ++code)
        require(nemo::sparse_w2_detail::h_base6_lut[code] == 0u, "base6 lut unused tail non-zero");
}

void test_env_flag_parsing() {
    require(nemo::sparse_w2_parse_flag(nullptr), "nullptr should default enabled");
    require(nemo::sparse_w2_parse_flag(""), "empty should default enabled");
    require(nemo::sparse_w2_parse_flag("1"), "1 should enable");
    require(nemo::sparse_w2_parse_flag("true"), "true should enable");
    require(nemo::sparse_w2_parse_flag("ON"), "ON should enable");
    require(nemo::sparse_w2_parse_flag("yes"), "yes should enable");
    require(!nemo::sparse_w2_parse_flag("0"), "0 should disable");
    require(!nemo::sparse_w2_parse_flag("false"), "false should disable");
    require(!nemo::sparse_w2_parse_flag("OFF"), "OFF should disable");
    require(!nemo::sparse_w2_parse_flag("No"), "No should disable");
}

void test_layout_and_validation() {
    require(nemo::sparse_w2_supports(10), "Q2_K supported");
    require(nemo::sparse_w2_supports(16), "IQ2_XXS supported");
    require(nemo::sparse_w2_supports(17), "IQ2_XS supported");
    require(nemo::sparse_w2_supports(18), "IQ3_XXS supported");
    require(!nemo::sparse_w2_supports(8), "Q8_0 not routed expert format");
    require(!nemo::sparse_w2_supports(39), "MXFP4 not handled by sparse_w2 yet");

    // For NemoChonk's exact 768 x 4096 shape, Q2_K column-major has 0 bytes overhead.
    const auto q2k = nemo::sparse_w2_layout(10, nemo::latent, nemo::hidden);
    require(q2k.total_bytes == size_t(nemo::latent) * size_t(nemo::hidden / 256) * 84u,
            "Q2_K 768x4096 size should equal row-major size");
    require(q2k.d_off % 16 == 0 && q2k.sc_off % 16 == 0 && q2k.qs_off % 16 == 0, "Q2_K alignment");

    for (int type : {10, 16, 17, 18}) {
        const auto l = nemo::sparse_w2_layout(type, nemo::latent, nemo::hidden);
        require(l.d_blk_stride % 16 == 0 && l.sc_grp_stride % 16 == 0 && l.qs_col_stride % 16 == 0,
                "section strides must be 16-byte aligned");
        require(l.total_bytes % 16 == 0, "total bytes must be 16-byte aligned");
    }

    for (auto bad : std::array<std::array<int, 3>, 4>{{{8, 768, 4096}, {16, 0, 4096}, {16, 768, 0}, {16, 768, 300}}}) {
        bool threw = false;
        try {
            (void)nemo::sparse_w2_layout(bad[0], bad[1], bad[2]);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "invalid sparse W2 arguments must throw");
    }
}

// Golden dot products from ggml b13468 (same synthetic fixture as tests/nemochonk_cuda_test.cu).
void test_ggml_golden_parity(int type, std::array<double, 6> expected) {
    constexpr int rows = 2;
    constexpr int cols = 512;
    const auto raw = make_synthetic_weights(type, rows, cols, static_cast<uint32_t>(type));
    std::vector<uint8_t> col(nemo::sparse_w2_bytes(type, rows, cols));
    nemo::repack_w2_col_major(type, raw.data(), col.data(), rows, cols);

    std::vector<float> x(size_t(cols) * 3u);
    for (int t = 0; t < 3; ++t)
        for (int i = 0; i < cols; ++i)
            x[size_t(t * cols + i)] = float(i % 32 == 0 ? 127 : (i * 37 + 49 * t) % 255 - 127) * (0.5f * float(1 << t));

    for (int t = 0; t < 3; ++t) {
        double ref[rows] = {};
        float sparse[rows] = {};
        nemo::dense_w2_gemv_host_fp64(type, raw.data(), rows, cols, x.data() + t * cols, ref);
        nemo::sparse_w2_gemv_host(type, col.data(), rows, cols, x.data() + t * cols, sparse);
        for (int r = 0; r < rows; ++r) {
            const double exp = expected[size_t(t * rows + r)];
            require(std::abs(ref[r] - exp) < 1e-4, "FP64 row-major dequant mismatch vs ggml golden");
            require(std::abs(double(sparse[r]) - exp) < 1e-4, "sparse col-major mismatch vs ggml golden");
        }
    }
}

void test_elementwise_exact_repack() {
    for (int type : {10, 16, 17, 18}) {
        for (int rows : {1, 2, 3, 4, 5, 7, 33, 96}) {
            constexpr int cols = 512;
            const auto raw = make_synthetic_weights(type, rows, cols, uint32_t(type * 97 + rows));
            std::vector<uint8_t> col(nemo::sparse_w2_bytes(type, rows, cols));
            nemo::repack_w2_col_major(type, raw.data(), col.data(), rows, cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const double a = nemo::dequant_row_major_at(type, raw.data(), rows, cols, r, c);
                    const double b = nemo::dequant_col_major_at(type, col.data(), rows, cols, r, c);
                    require(a == b, "elementwise repacked weight is not bit-exact");
                }
            }
        }
    }
}

float relu_squared_host(float v) {
    const float f = 16.0f * std::tanh(std::max(v, 0.0f) / 16.0f);
    return f * f;
}

void test_sparse_84pct_and_edge_cases() {
    constexpr int rows = nemo::latent; // 768
    constexpr int cols = nemo::hidden; // 4096
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    std::uniform_real_distribution<float> act(0.05f, 3.0f);

    // 1. Realistic 84%-zero ReLU^2 activation vector.
    std::vector<float> x_sparse(cols, 0.0f);
    int zeros = 0;
    for (int c = 0; c < cols; ++c) {
        const float pre = (prob(rng) < 0.84f) ? -act(rng) : act(rng);
        x_sparse[size_t(c)] = relu_squared_host(pre);
        if (x_sparse[size_t(c)] == 0.0f) ++zeros;
    }
    const double zero_frac = double(zeros) / double(cols);
    require(zero_frac > 0.80 && zero_frac < 0.88, "expected ~84% exact zeros");

    // 2. All-zero vector (including negative zeros).
    std::vector<float> x_zero(cols, 0.0f);
    for (int c = 0; c < cols; c += 7) x_zero[size_t(c)] = -0.0f;

    // 3. Single active columns at boundary indices.
    std::vector<float> x_edges(cols, 0.0f);
    for (int c : {0, 15, 16, 31, 32, 255, 256, 2047, 4095}) x_edges[size_t(c)] = relu_squared_host(1.5f);

    // 4. 100% dense vector (prefill worst case).
    std::vector<float> x_dense(cols, 0.0f);
    for (int c = 0; c < cols; ++c) x_dense[size_t(c)] = relu_squared_host(act(rng) * 0.25f);

    for (int type : {10, 16, 17, 18}) {
        const auto raw = make_synthetic_weights(type, rows, cols, uint32_t(type * 1009 + 17));
        std::vector<uint8_t> col(nemo::sparse_w2_bytes(type, rows, cols));
        nemo::repack_w2_col_major(type, raw.data(), col.data(), rows, cols);

        auto check_vec = [&](const std::vector<float>& x, const char* label, bool expect_exact_zero) {
            std::vector<double> ref(rows);
            std::vector<float> got(rows);
            nemo::dense_w2_gemv_host_fp64(type, raw.data(), rows, cols, x.data(), ref.data());
            nemo::sparse_w2_gemv_host(type, col.data(), rows, cols, x.data(), got.data());
            double max_err = 0.0;
            for (int r = 0; r < rows; ++r) {
                if (expect_exact_zero) require(got[size_t(r)] == 0.0f, "expected exact zero output");
                max_err = std::max(max_err, std::abs(double(got[size_t(r)]) - ref[size_t(r)]));
            }
            if (!(max_err < 1e-4)) {
                std::cerr << "type=" << type << " case=" << label << " max_err=" << max_err << "\n";
                throw std::runtime_error("sparse W2 host parity exceeded 1e-4");
            }
        };

        check_vec(x_sparse, "sparse-84pct", false);
        check_vec(x_zero, "all-zero", true);
        check_vec(x_edges, "boundary-cols", false);
        check_vec(x_dense, "dense-100pct", false);
    }
}

// A decode step projects 10 experts and a verify window or prompt chunk many more, through different kernel splits.
// The same expert and activations must give the same bits in all of them.
void test_result_does_not_depend_on_batch_size() {
    require(nemo::sparse_w2_warps(nemo::selected, nemo::hidden / 256) == 16 &&
            nemo::sparse_w2_warps(8 * nemo::selected, nemo::hidden / 256) == 4, "expected two kernel splits");
    std::mt19937 rng(264);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f), act(0.05f, 3.0f);
    constexpr int rows = nemo::latent;
    for (int cols : {512, 1024, nemo::hidden, 2 * nemo::hidden}) {
        for (int type : {10, 16, 17, 18}) {
            const auto raw = make_synthetic_weights(type, rows, cols, uint32_t(type * 31 + cols));
            std::vector<uint8_t> col(nemo::sparse_w2_bytes(type, rows, cols));
            nemo::repack_w2_col_major(type, raw.data(), col.data(), rows, cols);
            for (float zeros : {0.0f, 0.84f, 0.995f, 1.0f}) {
                std::vector<float> x(static_cast<size_t>(cols));
                for (float& v : x) v = prob(rng) < zeros ? 0.0f : relu_squared_host(act(rng));
                std::vector<float> serial(static_cast<size_t>(rows)), wide(static_cast<size_t>(rows));
                nemo::sparse_w2_gemv_host(type, col.data(), rows, cols, x.data(), serial.data(), nemo::selected);
                for (int tokens : {1, 20, 32, 33, 40, 80, 5120}) {
                    nemo::sparse_w2_gemv_host(type, col.data(), rows, cols, x.data(), wide.data(), tokens);
                    require(!std::memcmp(serial.data(), wide.data(), serial.size() * sizeof(float)),
                            "result depends on the batch size");
                }
            }
        }
    }
}

} // namespace

int main() {
    test_base6_lut();
    test_env_flag_parsing();
    test_layout_and_validation();
    test_ggml_golden_parity(10, {-3.54736328125, 3.29638671875, 39.162109375, 4.125, 38.85546875, 53.6171875});
    test_ggml_golden_parity(16, {6.02301025390625, -59.4375, -36.9349365234375, 197.3260498046875, -97.747314453125, 253.58740234375});
    test_ggml_golden_parity(17, {-43.90032958984375, -60.9559326171875, -166.312744140625, -75.7705078125, -188.8916015625, 395.894287109375});
    test_ggml_golden_parity(18, {35.578857421875, -167.6884765625, 36.265625, 17.4365234375, -525.431640625, -226.208984375});
    test_elementwise_exact_repack();
    test_sparse_84pct_and_edge_cases();
    test_result_does_not_depend_on_batch_size();
    std::cout << "NemoChonk sparse W2 host tests passed\n";
    return 0;
}
