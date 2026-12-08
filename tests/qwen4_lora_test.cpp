#include "../src/qwen4/lora.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <optional>

namespace fs = std::filesystem;
using Shape = std::vector<uint64_t>;

struct Tensor {
    std::string name;
    Shape shape;
    std::vector<float> values;
    uint32_t type = 0;
    std::optional<uint64_t> offset = std::nullopt;
};

template <class T>
void write(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void write_string(std::ostream& out, const std::string& value) {
    write(out, uint64_t(value.size()));
    out.write(value.data(), value.size());
}

void pad(std::ostream& out) {
    while (out.tellp() % 32 != 0) out.put('\0');
}

void write_adapter(const fs::path& path, const std::vector<Tensor>& tensors, std::optional<float> alpha,
                   const char* arch = "qwen4exp", const char* type = "lora") {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("GGUF", 4);
    write(out, uint32_t(3));
    write(out, uint64_t(tensors.size()));
    write(out, uint64_t(3 + alpha.has_value()));
    for (const auto& [key, value] : std::map<std::string, std::string>{
             {"general.type", "adapter"}, {"general.architecture", arch}, {"adapter.type", type}}) {
        write_string(out, key);
        write(out, uint32_t(strata::MetaType::STRING));
        write_string(out, value);
    }
    if (alpha) {
        write_string(out, "adapter.lora.alpha");
        write(out, uint32_t(strata::MetaType::F32));
        write(out, *alpha);
    }
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        write_string(out, t.name);
        write(out, uint32_t(t.shape.size()));
        for (auto dim : t.shape) write(out, dim);
        write(out, t.type);
        write(out, t.offset.value_or(offset));
        offset += (t.values.size() * sizeof(float) + 31) / 32 * 32;
    }
    pad(out);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (i) pad(out);
        for (float val : tensors[i].values) write(out, val);
    }
}

void check(bool pass, const char* name) {
    if (!pass) throw std::runtime_error(name);
}

struct Scratch {
    fs::path dir = fs::temp_directory_path() / ("qwen4-lora-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Scratch() { fs::create_directory(dir); }
    ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
};

void test_lora() {
    check(qwen4::parse_lora_spec(R"(C:\models\my adapter.gguf)").path == R"(C:\models\my adapter.gguf)",
          "Windows absolute path");
    check(qwen4::parse_lora_spec(R"(C:my adapter.gguf)").path == R"(C:my adapter.gguf)", "Windows relative path");
    const auto drive = qwen4::parse_lora_spec(R"(C:\models\my adapter.gguf:-2.5e-1)");
    check(drive.path == R"(C:\models\my adapter.gguf)" && drive.scale == -0.25f, "Windows scaled path");

    Scratch tmp;
    const auto first = (tmp.dir / "first adapter.gguf").string();
    const auto second = (tmp.dir / "second.gguf").string();
    const auto default_alpha = (tmp.dir / "default-alpha.gguf").string();
    const auto bad = (tmp.dir / "bad.gguf").string();
    const std::string dense = "blk.0.attn_output.weight";
    const std::string routed = "blk.1.ffn_down_exps.weight";
    const std::map<std::string, Shape> base{{dense, {3, 2}}, {routed, {3, 2, 3}}};
    const auto load = [&](const std::vector<std::string>& args) {
        return qwen4::load_lora_adapters(args, 2, [&](const std::string& key) -> const Shape* {
            auto it = base.find(key);
            return it == base.end() ? nullptr : &it->second;
        });
    };
    const Tensor a{dense + ".lora_a", {3, 2}, {1, 2, -1, -1, 0, 3}};
    const Tensor b{dense + ".lora_b", {2, 2}, {2, -1, -3, 4}};
    Tensor ea{routed + ".lora_a", {3, 2, 3}, {}}, eb{routed + ".lora_b", {2, 2, 3}, {}};
    for (int e = 0; e < 3; ++e) {
        for (float v : a.values) ea.values.push_back(v * (e + 1));
        for (float v : b.values) eb.values.push_back(v * (e + 2));
    }
    write_adapter(first, {b, ea, a, eb}, 6.0f);
    write_adapter(second, {{dense + ".lora_a", {3, 1}, {2, -1, 0}},
                           {dense + ".lora_b", {1, 2}, {1, -2}}}, 0.0f);

    const auto stack = load({first + ":+0.5", second + ":-0.25"});
    check(stack.dense_rank == 2 && stack.expert_rank == 2, "rank derived from factor dimensions");
    const auto project = [&](const std::string& name, int expert) {
        std::vector<float> result{1, -2};
        qwen4::add_lora_reference(stack.projections.at(name), {2, 1, -1}, result, expert,
                                 [](uint32_t type, const uint8_t* row, const std::vector<float>& x) {
            check(type == 0, "F32 reference fixture");
            float val = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                float w;
                std::memcpy(&w, row + i * sizeof(float), sizeof(float));
                val += w * x[i];
            }
            return val;
        });
        return result;
    };
    check(project(dense, -1) == std::vector<float>{22.75f, -53.0f}, "stack with alpha/rank and signed scales");
    check(project(routed, 2) == std::vector<float>{271, -632}, "route to expert 2");
    check(project(routed, 1) == std::vector<float>{136, -317}, "route to expert 1");

    check(load({first + ":0", second + ":-0"}).projections.empty(), "zero scale is a no-op");
    write_adapter(default_alpha, {a, b}, std::nullopt);
    check(load({default_alpha + ":0.5"}).projections.at(dense).front().scale == 0.5f,
          "missing alpha defaults to user scale");
#ifndef _WIN32
    const auto literal = second + ":0.5";
    fs::copy_file(second, literal);
    check(qwen4::parse_lora_spec(literal).path == literal, "existing literal path with a numeric suffix");
#endif

    const auto rejects = [&](const std::string& arg, const char* error) {
        try {
            load({first, arg});
        } catch (const std::runtime_error& e) {
            check(std::string_view(e.what()).find(error) != std::string_view::npos, e.what());
            return;
        }
        throw std::runtime_error("should reject " + arg);
    };
    for (const auto* suffix : {":NaN", ":-inf", ":1e100"}) rejects(first + suffix, "finite LoRA scale");
    rejects(first + ":1.0x", "invalid LoRA scale");
    rejects(bad, "cannot open");

    write_adapter(bad, {a}, 6.0f);
    rejects(bad + ":0", "missing LoRA factor");
    write_adapter(bad, {a, a, b}, 6.0f);
    rejects(bad, "duplicate tensor name");
    write_adapter(bad, {}, 6.0f);
    rejects(bad, "no LoRA pairs");
    write_adapter(bad, {a, b}, 6.0f, "inkling2");
    rejects(bad, "expected general.architecture");
    write_adapter(bad, {a, b}, 6.0f, "qwen4exp", "other");
    rejects(bad, "expected adapter.type");
    write_adapter(bad, {a, b}, std::numeric_limits<float>::infinity());
    rejects(bad, "expected a finite F32 adapter.lora.alpha");
    write_adapter(bad, {a, {b.name, {3, 2}, b.values}}, 6.0f);
    rejects(bad, "incompatible LoRA shape");
    write_adapter(bad, {ea, {eb.name, {2, 2, 2}, eb.values}}, 6.0f);
    rejects(bad, "incompatible LoRA shape");
    write_adapter(bad, {a, {b.name, b.shape, b.values, 12}}, 6.0f);
    rejects(bad, "expected F32, F16 or BF16");
    write_adapter(bad, {{a.name, a.shape, a.values}, {"blk.0.attn_k.weight.lora_b", b.shape, b.values}}, 6.0f);
    rejects(bad, "missing base tensor");
    write_adapter(bad, {a, b}, 6.0f);
    fs::resize_file(bad, fs::file_size(bad) - 1);
    rejects(bad, "truncated tensor");
    write_adapter(bad, {a, {b.name, b.shape, b.values, 0, 0}}, 6.0f);
    rejects(bad, "overlapping LoRA tensors");
    {
        std::fstream out(bad, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(24);   // GGUF v3's first metadata key length
        write(out, UINT64_MAX);
    }
    rejects(bad, "GGUF:");
}

int main() {
    try {
        test_lora();
        std::cout << "Qwen4 LoRA GGUF validation and reference math passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
