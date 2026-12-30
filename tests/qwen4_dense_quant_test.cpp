#include "../src/qwen4/dense_quant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "qwen4_dense_quant_test FAILED: %s\n", msg);
        std::exit(1);
    }
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void test_classification() {
    using qwen4::DenseQuantClass;
    using qwen4::classify_dense_q8_tensor;

    // Hyper-connection projections (BF16 and F16).
    require(classify_dense_q8_tensor("blk.0.hc_attn_down_inject.weight", qwen4::QUANT_BF16, 260, 8192, 1) ==
            DenseQuantClass::HyperConnection, "hc_attn_down_inject BF16");
    require(classify_dense_q8_tensor("blk.12.hc_attn_up.weight", qwen4::QUANT_F16, 8192, 256, 1) ==
            DenseQuantClass::HyperConnection, "hc_attn_up F16");
    require(classify_dense_q8_tensor("blk.39.hc_ffn_down_inject.weight", qwen4::QUANT_BF16, 260, 8192, 1) ==
            DenseQuantClass::HyperConnection, "hc_ffn_down_inject BF16");
    require(classify_dense_q8_tensor("blk.39.hc_ffn_up.weight", qwen4::QUANT_BF16, 8192, 256, 1) ==
            DenseQuantClass::HyperConnection, "hc_ffn_up BF16");
    require(classify_dense_q8_tensor("output_hc_down.weight", qwen4::QUANT_BF16, 256, 8192, 1) ==
            DenseQuantClass::HyperConnection, "output_hc_down BF16");
    require(classify_dense_q8_tensor("output_hc_up.weight", qwen4::QUANT_BF16, 8192, 256, 1) ==
            DenseQuantClass::HyperConnection, "output_hc_up BF16");
    require(classify_dense_q8_tensor("blk.40.nextn.hc_head_down.weight", qwen4::QUANT_BF16, 256, 8192, 1) ==
            DenseQuantClass::HyperConnection, "nextn.hc_head_down BF16");

    // Attention K/V and dense projections.
    require(classify_dense_q8_tensor("blk.3.attn_k.weight", qwen4::QUANT_BF16, 512, 2048, 1) ==
            DenseQuantClass::AttnKv, "attn_k BF16");
    require(classify_dense_q8_tensor("blk.3.attn_v.weight", qwen4::QUANT_F16, 512, 2048, 1) ==
            DenseQuantClass::AttnKv, "attn_v F16");
    require(classify_dense_q8_tensor("blk.3.attn_q.weight", qwen4::QUANT_BF16, 8192, 2048, 1) ==
            DenseQuantClass::DenseProj, "attn_q BF16");
    require(classify_dense_q8_tensor("blk.3.attn_output.weight", qwen4::QUANT_BF16, 2048, 4096, 1) ==
            DenseQuantClass::DenseProj, "attn_output BF16");
    require(classify_dense_q8_tensor("blk.0.attn_qkv.weight", qwen4::QUANT_BF16, 8192, 2048, 1) ==
            DenseQuantClass::DenseProj, "attn_qkv BF16");
    require(classify_dense_q8_tensor("blk.0.ssm_out.weight", qwen4::QUANT_BF16, 2048, 4096, 1) ==
            DenseQuantClass::DenseProj, "ssm_out BF16");
    require(classify_dense_q8_tensor("blk.0.ffn_gate_shexp.weight", qwen4::QUANT_BF16, 512, 2048, 1) ==
            DenseQuantClass::DenseProj, "ffn_gate_shexp BF16");
    require(classify_dense_q8_tensor("blk.0.ffn_down_shexp.weight", qwen4::QUANT_BF16, 2048, 512, 1) ==
            DenseQuantClass::DenseProj, "ffn_down_shexp BF16");

    // Must NOT quantize sensitive, non-BF16/F16, tiny, 3D, or auxiliary tensors.
    require(classify_dense_q8_tensor("blk.0.ffn_gate_inp.weight", qwen4::QUANT_BF16, 256, 2048, 1) ==
            DenseQuantClass::None, "router gate excluded");
    require(classify_dense_q8_tensor("blk.0.ffn_gate_inp_shexp.weight", qwen4::QUANT_BF16, 1, 2048, 1) ==
            DenseQuantClass::None, "shexp gate excluded");
    require(classify_dense_q8_tensor("blk.0.hc_attn_inject.weight", qwen4::QUANT_BF16, 4, 8192, 1) ==
            DenseQuantClass::None, "tiny unmerged hc_inject excluded");
    require(classify_dense_q8_tensor("blk.0.ssm_alpha.weight", qwen4::QUANT_BF16, 32, 2048, 1) ==
            DenseQuantClass::None, "ssm_alpha excluded");
    require(classify_dense_q8_tensor("blk.3.indexer.k_proj.weight", qwen4::QUANT_BF16, 128, 2048, 1) ==
            DenseQuantClass::None, "indexer.k_proj excluded");
    require(classify_dense_q8_tensor("blk.1.ple_key.weight", qwen4::QUANT_BF16, 256, 2048, 1) ==
            DenseQuantClass::None, "ple_key excluded");
    require(classify_dense_q8_tensor("token_embd.weight", qwen4::QUANT_BF16, 248320, 2048, 1) ==
            DenseQuantClass::None, "token_embd excluded");
    require(classify_dense_q8_tensor("output.weight", qwen4::QUANT_BF16, 248320, 2048, 1) ==
            DenseQuantClass::None, "output.weight excluded");
    require(classify_dense_q8_tensor("dflash.blk.0.attn_q.weight", qwen4::QUANT_BF16, 2048, 2048, 1) ==
            DenseQuantClass::None, "dflash weights excluded");
    require(classify_dense_q8_tensor("blk.0.attn_q.weight", qwen4::QUANT_Q8_0, 2048, 2048, 1) ==
            DenseQuantClass::None, "already Q8_0 excluded");
    require(classify_dense_q8_tensor("blk.0.attn_q.weight", qwen4::QUANT_F32, 2048, 2048, 1) ==
            DenseQuantClass::None, "F32 excluded");
    require(classify_dense_q8_tensor("blk.0.ffn_gate_exps.weight", qwen4::QUANT_BF16, 512, 2048, 256) ==
            DenseQuantClass::None, "3D experts excluded");
}

void test_policy() {
    using qwen4::should_quant_dense_q8;

    // Auto ON for quantized production models (width >= 1024 + quantized experts).
    require(should_quant_dense_q8(2048, true, false, false, nullptr, nullptr, nullptr, nullptr),
            "auto ON for quantized 2048 model");
    // Auto OFF for full-precision BF16 checkpoints.
    require(!should_quant_dense_q8(2048, false, false, false, nullptr, nullptr, nullptr, nullptr),
            "auto OFF for full-precision BF16 model");
    // Auto OFF for tiny parity fixtures.
    require(!should_quant_dense_q8(256, true, false, false, nullptr, nullptr, nullptr, nullptr),
            "auto OFF for small synthetic fixture");
    // Auto OFF when LoRA, Hadamard, or parity reference env vars are active.
    require(!should_quant_dense_q8(2048, true, true, false, nullptr, nullptr, nullptr, nullptr),
            "auto OFF with LoRA");
    require(!should_quant_dense_q8(2048, true, false, true, nullptr, nullptr, nullptr, nullptr),
            "auto OFF with Hadamard");
    require(!should_quant_dense_q8(2048, true, false, false, nullptr, "1", nullptr, nullptr),
            "auto OFF with KEEP_BF16_KV_PROJ=1");
    require(!should_quant_dense_q8(2048, true, false, false, nullptr, nullptr, "1", nullptr),
            "auto OFF with FP32=1");
    require(!should_quant_dense_q8(2048, true, false, false, nullptr, nullptr, nullptr, "0"),
            "auto OFF with DENSE_Q8=0");
    // Explicit env overrides win.
    require(!should_quant_dense_q8(2048, true, false, false, "0", nullptr, nullptr, nullptr),
            "explicit QUANT_DENSE_Q8=0 disables");
    require(should_quant_dense_q8(256, false, false, false, "1", "1", "1", "0"),
            "explicit QUANT_DENSE_Q8=1 forces ON");
}

void test_fp16_conversion() {
    const float samples[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, -65504.0f,
        6.103515625e-5f, 5.9604644775e-8f, 0.000123456f, 1.234567f, -42.75f
    };
    for (float v : samples) {
        const uint16_t h = qwen4::f32_to_fp16_bits_rn(v);
        const float back = qwen4::fp16_bits_to_f32(h);
        if (v == 0.0f) {
            require(back == 0.0f && std::signbit(back) == std::signbit(v), "zero sign preserved");
        } else {
            const float rel = std::fabs(back - v) / std::max(std::fabs(v), 1e-7f);
            require(rel < 1e-3f || std::fabs(back - v) < 1e-7f, "fp16 round-trip accurate");
        }
    }
    require(qwen4::f32_to_fp16_bits_rn(1e6f) == 0x7C00u, "fp16 overflow -> +inf");
    require(qwen4::f32_to_fp16_bits_rn(-1e6f) == 0xFC00u, "fp16 overflow -> -inf");
}

void test_parallel_quantization(uint32_t src_type, const char* label) {
    constexpr int rows = 128;
    constexpr int width = 1024;
    std::mt19937 rng(src_type == qwen4::QUANT_BF16 ? 1337u : 4242u);
    std::normal_distribution<float> dist(0.0f, 0.15f);

    std::vector<float> ref_f32(size_t(rows) * width);
    std::vector<uint8_t> raw(size_t(rows) * width * 2);
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        const float v = (i % 97 == 0) ? 0.0f : dist(rng);
        const uint16_t bits = (src_type == qwen4::QUANT_BF16)
            ? f32_to_bf16_rn(v)
            : qwen4::f32_to_fp16_bits_rn(v);
        std::memcpy(raw.data() + i * 2, &bits, 2);
        ref_f32[i] = (src_type == qwen4::QUANT_BF16)
            ? qwen4::bf16_bits_to_f32(bits)
            : qwen4::fp16_bits_to_f32(bits);
    }

    std::vector<uint8_t> q_single, q_multi;
    qwen4::quantize_bf16_f16_to_q8_0_parallel(raw.data(), src_type, rows, width, q_single, 1);
    qwen4::quantize_bf16_f16_to_q8_0_parallel(raw.data(), src_type, rows, width, q_multi, 4);
    require(q_single.size() == size_t(rows) * size_t(width / 32) * 34u, "Q8_0 byte size exact");
    require(q_single == q_multi, "single-thread and multi-thread Q8_0 outputs bit-identical");

    // Check dequantized matrix-vector dot accuracy vs exact source precision.
    std::vector<float> x(width);
    for (float& v : x) v = dist(rng);

    double dot_ref_sq = 0.0, dot_q_sq = 0.0, dot_cross = 0.0;
    const size_t rb = size_t(width / 32) * 34u;
    for (int r = 0; r < rows; ++r) {
        double y_ref = 0.0, y_q = 0.0;
        const float* w_ref = ref_f32.data() + size_t(r) * width;
        const uint8_t* w_q = q_multi.data() + size_t(r) * rb;
        for (int b = 0; b < width / 32; ++b) {
            const uint8_t* blk = w_q + size_t(b) * 34u;
            uint16_t db = 0;
            std::memcpy(&db, blk, 2);
            const float d = qwen4::fp16_bits_to_f32(db);
            for (int j = 0; j < 32; ++j) {
                const int col = b * 32 + j;
                const float dq = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
                y_ref += double(w_ref[col]) * double(x[col]);
                y_q += double(dq) * double(x[col]);
            }
        }
        dot_ref_sq += y_ref * y_ref;
        dot_q_sq += y_q * y_q;
        dot_cross += y_ref * y_q;
    }
    const double cos_sim = dot_cross / std::sqrt(dot_ref_sq * dot_q_sq);
    if (cos_sim < 0.9999) {
        std::fprintf(stderr, "qwen4_dense_quant_test FAILED (%s): cosine similarity %.8f < 0.9999\n",
                     label, cos_sim);
        std::exit(1);
    }
}

} // namespace

int main() {
    test_classification();
    test_policy();
    test_fp16_conversion();
    test_parallel_quantization(qwen4::QUANT_BF16, "BF16->Q8_0");
    test_parallel_quantization(qwen4::QUANT_F16, "F16->Q8_0");
    std::printf("qwen4_dense_quant_test: OK\n");
    return 0;
}
