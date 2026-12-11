#include "ik2_lora.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
    uint32_t type = 0;   // 0 = F32, 1 = F16
    std::optional<uint64_t> offset = std::nullopt;
};

template <class T>
void write_val(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void write_str(std::ostream& out, const std::string& value) {
    write_val(out, uint64_t(value.size()));
    out.write(value.data(), value.size());
}

void pad32(std::ostream& out) {
    while (out.tellp() % 32 != 0) out.put('\0');
}

std::vector<uint8_t> f32_bytes(size_t count, float v = 1.0f) {
    std::vector<uint8_t> out(count * 4);
    for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 4, &v, 4);
    return out;
}

std::vector<uint8_t> f16_bytes(size_t count, uint16_t bits = 0x3c00) {
    std::vector<uint8_t> out(count * 2);
    for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 2, &bits, 2);
    return out;
}

void write_adapter(const fs::path& path, const std::vector<TensorSpec>& tensors, std::optional<float> alpha,
                   const char* arch = "inkling2_loop", const char* type = "lora") {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("GGUF", 4);
    write_val(out, uint32_t(3));
    write_val(out, uint64_t(tensors.size()));
    write_val(out, uint64_t(3 + alpha.has_value()));
    for (const auto& [key, value] : std::map<std::string, std::string>{
             {"general.type", "adapter"}, {"general.architecture", arch}, {"adapter.type", type}}) {
        write_str(out, key);
        write_val(out, uint32_t(strata::MetaType::STRING));
        write_str(out, value);
    }
    if (alpha) {
        write_str(out, "adapter.lora.alpha");
        write_val(out, uint32_t(strata::MetaType::F32));
        write_val(out, *alpha);
    }
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        write_str(out, t.name);
        write_val(out, uint32_t(t.shape.size()));
        for (auto dim : t.shape) write_val(out, dim);
        write_val(out, t.type);
        write_val(out, t.offset.value_or(offset));
        offset += (t.bytes.size() + 31) / 32 * 32;
    }
    pad32(out);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (i) pad32(out);
        out.write(reinterpret_cast<const char*>(tensors[i].bytes.data()), tensors[i].bytes.size());
    }
}

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct ScratchDir {
    fs::path dir = fs::temp_directory_path() / ("ik2-lora-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ScratchDir() { fs::create_directory(dir); }
    ~ScratchDir() { std::error_code ec; fs::remove_all(dir, ec); }
};

void test_specs_and_hex() {
    check(ik2::parse_lora_spec(R"(C:\models\my adapter.gguf)").path == R"(C:\models\my adapter.gguf)",
          "Windows absolute path");
    check(ik2::parse_lora_spec(R"(C:my adapter.gguf)").path == R"(C:my adapter.gguf)", "Windows relative path");
    const auto scaled = ik2::parse_lora_spec(R"(C:\models\my adapter.gguf:-2.5e-1)");
    check(scaled.path == R"(C:\models\my adapter.gguf)" && scaled.scale == -0.25f, "Windows scaled path");
    const auto plus = ik2::parse_lora_spec("a.gguf:+0.75");
    check(plus.path == "a.gguf" && plus.scale == 0.75f, "positive sign scale");
    const auto zero = ik2::parse_lora_spec("a.gguf:0");
    check(zero.path == "a.gguf" && zero.scale == 0.0f, "zero scale");

    const std::string raw = "/tmp/my adapter/a.gguf:0.5";
    std::string hex;
    static const char* kHex = "0123456789abcdef";
    for (unsigned char ch : raw) {
        hex.push_back(kHex[ch >> 4]);
        hex.push_back(kHex[ch & 15]);
    }
    check(ik2::decode_lora_spec_hex(hex) == raw, "hex roundtrip");

    for (const char* bad_hex : {"", "abc", "zz", "410042"}) {
        bool threw = false;
        try {
            (void) ik2::decode_lora_spec_hex(bad_hex);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "reject malformed hex");
    }
}

void test_stack_loading() {
    ScratchDir tmp;
    const ik2::LoraModelDims dims{8, 16, 4, 6, 3};   // C, HD, KD, F, E
    const auto first = (tmp.dir / "first adapter.gguf").string();
    const auto second = (tmp.dir / "second.gguf").string();
    const auto no_alpha = (tmp.dir / "no-alpha.gguf").string();
    const auto bad = (tmp.dir / "bad.gguf").string();

    const TensorSpec qa{"blk.0.attn_q.weight.lora_a", {8, 2}, f32_bytes(16), 0};
    const TensorSpec qb{"blk.0.attn_q.weight.lora_b", {2, 16}, f32_bytes(32), 0};
    const TensorSpec oa{"blk.0.attn_output.weight.lora_a", {16, 4}, f16_bytes(64), 1};
    const TensorSpec ob{"blk.0.attn_output.weight.lora_b", {4, 8}, f16_bytes(32), 1};
    const TensorSpec gua{"blk.1.ffn_gate_up_exps.weight.lora_a", {8, 2, 3}, f16_bytes(48), 1};
    const TensorSpec gub{"blk.1.ffn_gate_up_exps.weight.lora_b", {2, 12, 3}, f16_bytes(72), 1};
    const TensorSpec da{"blk.1.ffn_down_exps.weight.lora_a", {6, 2, 3}, f32_bytes(36), 0};
    const TensorSpec db{"blk.1.ffn_down_exps.weight.lora_b", {2, 8, 3}, f32_bytes(48), 0};

    write_adapter(first, {qa, qb, oa, ob, gua, gub}, 6.0f);
    write_adapter(second, {qa, qb, da, db}, 0.0f);
    write_adapter(no_alpha, {qa, qb}, std::nullopt);

    const auto stack = ik2::load_lora_stack({first + ":+0.5", second + ":-0.25", no_alpha + ":0.4"},
                                            "inkling2_loop", 2, dims);
    check(stack.size() == 3, "three stacked adapters loaded");
    // first: alpha=6, user_scale=0.5 -> rank 2 => 1.5, rank 4 => 0.75
    check(std::fabs(stack[0].layers[0].q.scale - 1.5f) < 1e-6f, "first q scale");
    check(std::fabs(stack[0].layers[0].o.scale - 0.75f) < 1e-6f && stack[0].layers[0].o.half, "first o F16 scale");
    check(stack[0].has_experts() && stack[0].layers[1].gate_up.half, "first expert F16");
    // second: alpha=0 -> direct user_scale = -0.25
    check(std::fabs(stack[1].layers[0].q.scale - (-0.25f)) < 1e-6f, "second q scale with zero alpha");
    check(stack[1].has_experts() && !stack[1].layers[1].down.half, "second expert F32");
    // no_alpha: missing alpha -> direct user_scale = 0.4
    check(std::fabs(stack[2].layers[0].q.scale - 0.4f) < 1e-6f, "missing alpha uses user scale");

    // Zero user scale still validates the file, yields scale=0 and has_experts()==false.
    const auto z = ik2::load_lora_stack({first + ":0"}, "inkling2_loop", 2, dims);
    check(z[0].layers[0].q.scale == 0.0f && !z[0].has_experts(), "zero scale suppresses experts");

#ifndef _WIN32
    const auto literal = second + ":0.5";
    fs::copy_file(second, literal);
    check(ik2::parse_lora_spec(literal).path == literal, "existing literal filename with numeric suffix");
#endif

    auto rejects = [&](const std::string& arg, const char* substr) {
        try {
            (void) ik2::load_lora_stack({first, arg}, "inkling2_loop", 2, dims);
        } catch (const std::runtime_error& e) {
            if (std::string_view(e.what()).find(substr) == std::string_view::npos)
                throw std::runtime_error(std::string("unexpected error for ") + arg + ": " + e.what());
            return;
        }
        throw std::runtime_error("should have rejected " + arg);
    };

    for (const char* sfx : {":NaN", ":-inf", ":1e100"}) rejects(first + sfx, "finite LoRA scale");
    rejects(first + ":1.0x", "invalid LoRA scale");

    write_adapter(bad, {qa}, 6.0f);
    rejects(bad + ":0", "missing or incompatible LoRA pair");
    write_adapter(bad, {}, 6.0f);
    rejects(bad, "no LoRA pairs");
    write_adapter(bad, {qa, qb}, 6.0f, "qwen4exp");
    rejects(bad, "expected general.architecture");
    write_adapter(bad, {qa, {qb.name, qb.shape, f16_bytes(32), 1}}, 6.0f);
    rejects(bad, "mismatched F32/F16");
    write_adapter(bad, {{"blk.0.attn_q.weight.lora_a", {8, 12}, f16_bytes(96), 1},
                        {"blk.0.attn_q.weight.lora_b", {12, 16}, f16_bytes(192), 1}}, 6.0f);
    rejects(bad, "F16 adapter needs rank <= 8");
    write_adapter(bad, {{"blk.1.ffn_down_exps.weight.lora_a", {6, 12, 3}, f32_bytes(216), 0},
                        {"blk.1.ffn_down_exps.weight.lora_b", {12, 8, 3}, f32_bytes(288), 0}}, 6.0f);
    rejects(bad, "expert LoRA rank 12 > 8");
    write_adapter(bad, {qa, {qb.name, qb.shape, qb.bytes, 0, 0}}, 6.0f);
    rejects(bad, "overlapping LoRA tensors");
}

int main() {
    try {
        test_specs_and_hex();
        test_stack_loading();
        std::cout << "Inkling LoRA GGUF validation and stacking tests passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
