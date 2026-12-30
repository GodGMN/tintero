#include "qwen4/dense_quant.hpp"
#include "qwen4/nvfp4.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace qwen4::nvfp4;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    // 1. E2M1 roundtrip & tie-to-even checks.
    static constexpr float kE2M1Vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int i = 0; i < 8; ++i) {
        check(e2m1_to_f32(static_cast<uint8_t>(i)) == kE2M1Vals[i], "e2m1 pos decode");
        check(e2m1_to_f32(static_cast<uint8_t>(i | 8)) == -kE2M1Vals[i], "e2m1 neg decode");
        check(encode_e2m1_rn(kE2M1Vals[i]) == static_cast<uint8_t>(i), "e2m1 pos encode");
        if (i > 0) check(encode_e2m1_rn(-kE2M1Vals[i]) == static_cast<uint8_t>(i | 8), "e2m1 neg encode");
    }
    check(encode_e2m1_rn(0.25f) == 0, "e2m1 tie 0.25 -> 0.0");
    check(encode_e2m1_rn(0.75f) == 2, "e2m1 tie 0.75 -> 1.0");
    check(encode_e2m1_rn(1.25f) == 2, "e2m1 tie 1.25 -> 1.0");
    check(encode_e2m1_rn(1.75f) == 4, "e2m1 tie 1.75 -> 2.0");
    check(encode_e2m1_rn(2.50f) == 4, "e2m1 tie 2.50 -> 2.0");
    check(encode_e2m1_rn(3.50f) == 6, "e2m1 tie 3.50 -> 4.0");
    check(encode_e2m1_rn(5.00f) == 6, "e2m1 tie 5.00 -> 4.0");
    check(encode_e2m1_rn(100.0f) == 7, "e2m1 sat +6.0");
    check(encode_e2m1_rn(-100.0f) == 15, "e2m1 sat -6.0");

    // 2. Exhaustive OCP FP8 E4M3FN roundtrip for every non-NaN byte value.
    for (int b = 0; b < 256; ++b) {
        if (b == 0x7F || b == 0xFF) {
            check(f8_e4m3_to_f32(static_cast<uint8_t>(b)) == 0.0f, "e4m3 NaN -> 0");
            continue;
        }
        const float f = f8_e4m3_to_f32(static_cast<uint8_t>(b));
        const uint8_t rt = f32_to_f8_e4m3_rn(f);
        if (b == 0x80) {
            // -0.0 preserves sign bit
            check(rt == 0x80 || rt == 0x00, "e4m3 -0 roundtrip");
        } else {
            check(rt == static_cast<uint8_t>(b), "e4m3 exact roundtrip");
        }
    }
    check(f8_e4m3_to_f32(0x7E) == 448.0f, "e4m3 max = 448");
    check(f8_e4m3_to_f32(0xFE) == -448.0f, "e4m3 min = -448");
    check(f8_e4m3_to_f32(0x01) == (1.0f / 512.0f), "e4m3 min subnormal = 2^-9");
    check(f8_e4m3_to_f32(0x08) == (1.0f / 64.0f), "e4m3 min normal = 2^-6");
    check(f8_e4m3_to_f32(0x38) == 1.0f, "e4m3 1.0 = 0x38");
    check(f32_to_f8_e4m3_rn(1000.0f) == 0x7E, "e4m3 saturate +448");
    check(f32_to_f8_e4m3_rn(-1000.0f) == 0xFE, "e4m3 saturate -448");

    // 3. Planar slab geometry & 128-byte TMA alignment for Qwen4-35B-A3B expert shapes.
    check(expert_bytes(512, 2048) == 524288 + 65536 + 128, "gate/up slab bytes");
    check(expert_bytes(2048, 512) == 524288 + 65536 + 128, "down slab bytes");
    check((sf_offset(512, 2048) % 128) == 0, "gate/up sf 128B aligned");
    check((sf_offset(2048, 512) % 128) == 0, "down sf 128B aligned");
    check((expert_bytes(512, 2048) % 128) == 0, "gate/up slab 128B aligned");
    check((expert_bytes(2048, 512) % 128) == 0, "down slab 128B aligned");

    // 4. Quantize + pack + dot accuracy (W4A32 and W4A4 vs FP32 reference).
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    const int rows = 64, cols = 512;
    std::vector<float> W(size_t(rows) * cols);
    for (float& v : W) v = nd(rng);
    std::vector<float> x(cols);
    for (float& v : x) v = nd(rng) * 4.0f;

    std::vector<uint8_t> slab(expert_bytes(rows, cols));
    quantize_f32_to_nvfp4_expert(W.data(), rows, cols, slab.data(), 0.0025f);
    const Nvfp4Meta meta = read_meta(slab.data(), rows, cols);
    check(meta.weight_scale_2 > 0.0f && meta.input_scale == 0.0025f, "slab metadata");

    // Verify pack_nvfp4_expert reproduces identical slab.
    std::vector<uint8_t> slab2(expert_bytes(rows, cols));
    pack_nvfp4_expert(slab.data(), slab.data() + sf_offset(rows, cols),
                      meta.weight_scale_2, meta.input_scale, rows, cols, slab2.data());
    check(slab == slab2, "pack_nvfp4_expert bit-exact");

    // Verify unpack_elem and dot_nvfp4_f32_ref agree and stay tightly accurate vs FP32.
    std::vector<uint8_t> x_fp4(fp4_row_bytes(cols)), x_sf(sf_row_bytes(cols));
    const float x_s2 = quantize_vec_f32_to_nvfp4(x.data(), cols, x_fp4.data(), x_sf.data());

    double sq_ref = 0.0, sq_err_w4a32 = 0.0, sq_err_w4a4 = 0.0;
    for (int r = 0; r < rows; ++r) {
        double ref = 0.0, elem_dot = 0.0;
        for (int c = 0; c < cols; ++c) {
            ref += double(W[size_t(r) * cols + c]) * double(x[c]);
            elem_dot += double(unpack_elem(slab.data(), rows, cols, r, c)) * double(x[c]);
        }
        const float d_w4a32 = dot_nvfp4_f32_ref(slab.data(), rows, cols, r, x.data());
        const float d_w4a4 = dot_nvfp4_w4a4_ref(slab.data(), rows, cols, r, x_fp4.data(), x_sf.data(), x_s2);
        check(std::fabs(d_w4a32 - float(elem_dot)) < 1e-6f, "dot_nvfp4_f32_ref matches unpack_elem");
        sq_ref += ref * ref;
        sq_err_w4a32 += (ref - d_w4a32) * (ref - d_w4a32);
        sq_err_w4a4 += (ref - d_w4a4) * (ref - d_w4a4);
    }
    const double rel_w4a32 = std::sqrt(sq_err_w4a32 / sq_ref);
    const double rel_w4a4 = std::sqrt(sq_err_w4a4 / sq_ref);
    std::printf("qwen4_nvfp4_test: rel_err W4A32=%.4f W4A4=%.4f\n", rel_w4a32, rel_w4a4);
    check(rel_w4a32 < 0.11, "NVFP4 W4A32 relative L2 error < 11%");
    check(rel_w4a4 < 0.14, "NVFP4 W4A4 relative L2 error < 14%");

    // 5. Parallel BF16/F16 -> NVFP4 host quantizer matches quantize_f32_to_nvfp4_expert bit-for-bit.
    {
        const int pr = 256, pc = 512;
        std::vector<uint16_t> bf16_buf(size_t(pr) * pc);
        std::vector<float> f32_from_bf16(size_t(pr) * pc);
        for (size_t i = 0; i < bf16_buf.size(); ++i) {
            const float v = nd(rng);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            const uint16_t b = static_cast<uint16_t>(bits >> 16);
            bf16_buf[i] = b;
            f32_from_bf16[i] = qwen4::bf16_bits_to_f32(b);
        }
        std::vector<uint8_t> slab_ref(expert_bytes(pr, pc)), slab_p1, slab_p4;
        quantize_f32_to_nvfp4_expert(f32_from_bf16.data(), pr, pc, slab_ref.data());
        qwen4::quantize_bf16_f16_to_nvfp4_parallel(reinterpret_cast<const uint8_t*>(bf16_buf.data()),
                                                   qwen4::QUANT_BF16, pr, pc, slab_p1, 1);
        qwen4::quantize_bf16_f16_to_nvfp4_parallel(reinterpret_cast<const uint8_t*>(bf16_buf.data()),
                                                   qwen4::QUANT_BF16, pr, pc, slab_p4, 4);
        check(slab_p1 == slab_ref, "BF16 parallel NVFP4 (1 thread) bit-exact vs f32 reference");
        check(slab_p4 == slab_ref, "BF16 parallel NVFP4 (4 threads) bit-exact vs f32 reference");
    }

    std::printf("qwen4_nvfp4_test: ALL PASSED\n");
    return 0;
}
