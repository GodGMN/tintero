#pragma once

#include "gguf_reader.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace ik2 {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

// Parse `path[:scale]` identically to Qwen4's parser: keep an existing literal filename, leave
// Windows drive separators intact (C:rel and C:\abs), and reject non-finite or malformed scales.
inline LoraSpec parse_lora_spec(const std::string& arg) {
    if (arg.empty()) throw std::runtime_error("expected a LoRA file path");
    const size_t colon = arg.rfind(':');
    if (colon == std::string::npos || colon == 1) return {arg};
    std::error_code ec;
    if (std::filesystem::exists(arg, ec)) return {arg};

    const std::string_view path(arg.data(), colon);
    const std::string_view suffix(arg.data() + colon + 1, arg.size() - colon - 1);
    auto number = suffix;
    if (number.starts_with('+') && !number.starts_with("+-")) number.remove_prefix(1);
    float scale = 0.0f;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), scale);
    if (!number.empty() && parsed.ptr == number.data() + number.size()) {
        if (parsed.ec != std::errc{} || !std::isfinite(scale) || path.empty())
            throw std::runtime_error("expected a file path and finite LoRA scale in " + arg);
        return {std::string(path), scale};
    }
    const bool gguf_prefix = path.ends_with(".gguf") || path.ends_with(".GGUF");
    if (gguf_prefix && suffix.find_first_of("/\\") == std::string_view::npos)
        throw std::runtime_error("invalid LoRA scale in " + arg);
    return {arg};
}

// Decode the hex-encoded UTF-8 `path:scale` spec carried by `LORA_LOAD <gen> <hex>`.
inline std::string decode_lora_spec_hex(std::string_view hex) {
    if (hex.empty() || (hex.size() & 1)) throw std::invalid_argument("invalid hex-encoded LoRA spec");
    auto nibble = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int hi = nibble(hex[i]), lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0) throw std::invalid_argument("invalid hex-encoded LoRA spec");
        const char byte = static_cast<char>((hi << 4) | lo);
        if (byte == '\0') throw std::invalid_argument("LoRA spec contains NUL byte");
        out.push_back(byte);
    }
    return out;
}

// One LoRA pair of a projection.  GGUF keeps A as [input, rank] and B as [rank, output], fastest
// dimension first, so A's rows are the rank vectors of the inputs and B's rows the ones of the
// outputs - the layout both GEMMs of an adapter take.  scale is user_scale * alpha / rank
// (or user_scale when alpha is absent or zero).
struct LoraPair {
    const strata::TensorInfo *a = nullptr, *b = nullptr;
    int rank = 0, in = 0, out = 0;
    float scale = 0;
    bool half = false;   // F16 on disk (llama.cpp's own adapter export), uploaded as F16
    bool present() const { return rank > 0; }
};

// A fused expert group (ffn_gate_up_exps / ffn_down_exps): A is [in, rank, experts] and B is
// [rank, out, experts], the expert axis outermost, so expert e's matrices are the two contiguous
// slabs A + e * rank * in and B + e * out * rank, each already in a GEMM's operand layout.
struct ExpertPair {
    const strata::TensorInfo *a = nullptr, *b = nullptr;
    int rank = 0, in = 0, out = 0, experts = 0;
    float scale = 0;
    bool half = false;
    bool present() const { return experts > 0; }
};

// The targets one layer's adapter may carry: the five attention projections and the two fused expert
// groups, each applied by the engine on every path that computes its base product.
struct LayerLora {
    LoraPair q, k, v, gate, o;
    ExpertPair gate_up, down;
    bool experts() const { return gate_up.present() || down.present(); }
};

// The base model's widths the adapter's tensors are checked against: the hidden size C, the
// attention output width HD, the K/V head width KD, the expert width F and the expert count E.
struct LoraModelDims {
    int C, HD, KD, F, E;
};

// Every pair of the adapter, layer by layer.  The file is taken whole: a tensor that is not one of
// the pairs below, a pair that is incomplete, or overlapping tensor byte ranges all throw, so a
// half-applied adapter can never reach the kernels.  Even when user_scale == 0 the entire file is
// validated before returning pairs with scale == 0.
inline std::vector<LayerLora> layer_lora_pairs(const strata::GgufFile& file, const std::string& architecture,
                                               int layers, const LoraModelDims& dims, float user_scale = 1.0f) {
    if (!std::isfinite(user_scale)) throw std::runtime_error("expected a finite LoRA scale");
    for (const auto& kv : std::map<std::string, std::string>{{"general.type", "adapter"}, {"adapter.type", "lora"},
                                                              {"general.architecture", architecture}}) {
        const auto* v = file.get(kv.first);
        if (!v || v->type != strata::MetaType::STRING || v->s != kv.second)
            throw std::runtime_error("expected " + kv.first + " = " + kv.second);
    }
    if (file.get("adapter.alora.invocation_tokens"))
        throw std::runtime_error("aLoRA invocation tokens are unsupported");
    const auto* alpha = file.get("adapter.lora.alpha");
    if (alpha && (alpha->type != strata::MetaType::F32 || !std::isfinite(alpha->f)))
        throw std::runtime_error("expected a finite F32 adapter.lora.alpha");

    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    auto checked = [&](const strata::TensorInfo& t) -> const strata::TensorInfo* {
        if (t.type != 0 && t.type != 1) throw std::runtime_error("expected F32 or F16 weights for " + t.name);
        const uint64_t bytes = t.type ? 2 : 4;
        if (file.data_start() > file.file_size() || t.offset > file.file_size() - file.data_start() ||
            t.elements() > (file.file_size() - file.data_start() - t.offset) / bytes)
            throw std::runtime_error("truncated tensor " + t.name);
        ranges.emplace_back(t.offset, t.offset + t.elements() * bytes);
        return &t;
    };
    auto scale_of = [&](const std::string& name, int rank) -> float {
        const double scaled = alpha && alpha->f != 0.0f ? double(user_scale) * alpha->f / rank : double(user_scale);
        if (!std::isfinite(scaled) || std::abs(scaled) > std::numeric_limits<float>::max())
            throw std::runtime_error("effective LoRA scale overflows for " + name);
        return static_cast<float>(scaled);
    };
    // a projection's pair: A [in, rank], B [rank, out]
    auto pair = [&](const std::string& name, int in, int out) -> LoraPair {
        const auto *a = file.find(name + ".lora_a"), *b = file.find(name + ".lora_b");
        if (!a && !b) return {};
        if (!a || !b || a->shape.size() != 2 || b->shape.size() != 2 || a->shape[0] != uint64_t(in) ||
            b->shape[0] != a->shape[1] || b->shape[1] != uint64_t(out) || !b->shape[0] ||
            b->shape[0] > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("missing or incompatible LoRA pair for " + name);
        checked(*a), checked(*b);
        if (a->type != b->type) throw std::runtime_error("mismatched F32/F16 factor types for " + name);
        const int rank = static_cast<int>(b->shape[0]);   // (llama.cpp takes the rank from B's fastest axis)
        // an F16 adapter stays F16 on the device: its delta rides the one-launch rank <= 8 kernel, not the GEMMs
        if (a->type == 1 && rank > 8)
            throw std::runtime_error(name + ": an F16 adapter needs rank <= 8 (the device delta)");
        return {a, b, rank, in, out, scale_of(name, rank), a->type == 1};
    };
    // a fused expert group: A [in, rank, experts], B [rank, out, experts]
    auto expert_pair = [&](const std::string& name, int in, int out) -> ExpertPair {
        const auto *a = file.find(name + ".lora_a"), *b = file.find(name + ".lora_b");
        if (!a && !b) return {};
        if (!a || !b || a->shape.size() != 3 || b->shape.size() != 3 || a->shape[0] != uint64_t(in) ||
            b->shape[0] != a->shape[1] || b->shape[1] != uint64_t(out) || a->shape[2] != uint64_t(dims.E) ||
            b->shape[2] != a->shape[2] || !b->shape[0] || b->shape[0] > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("missing or incompatible LoRA pair for " + name);
        checked(*a), checked(*b);
        if (a->type != b->type) throw std::runtime_error("mismatched F32/F16 factor types for " + name);
        const int rank = static_cast<int>(b->shape[0]);
        // the delta kernel keeps the rank-r intermediate in one warp's registers (llama.cpp's is a [r] F32 row)
        if (rank > 8) throw std::runtime_error(name + ": expert LoRA rank " + std::to_string(rank) + " > 8");
        return {a, b, rank, in, out, dims.E, scale_of(name, rank), a->type == 1};
    };
    std::vector<LayerLora> out(layers);
    for (int layer = 0; layer < layers; ++layer) {
        const std::string b = "blk." + std::to_string(layer) + ".";
        LayerLora& L = out[layer];
        L.q = pair(b + "attn_q.weight", dims.C, dims.HD);
        L.k = pair(b + "attn_k.weight", dims.C, dims.KD);
        L.v = pair(b + "attn_v.weight", dims.C, dims.KD);
        L.gate = pair(b + "attn_gate.weight", dims.C, dims.HD);
        L.o = pair(b + "attn_output.weight", dims.HD, dims.C);
        L.gate_up = expert_pair(b + "ffn_gate_up_exps.weight", dims.C, 2 * dims.F);   // B's rows: [gate; up]
        L.down = expert_pair(b + "ffn_down_exps.weight", dims.F, dims.C);
    }
    // every tensor of the file must have been consumed exactly once: nothing is silently ignored
    std::set<std::string> seen;
    for (const LayerLora& L : out) {
        for (const LoraPair* p : {&L.q, &L.k, &L.v, &L.gate, &L.o})
            if (p->present()) seen.insert(p->a->name), seen.insert(p->b->name);
        for (const ExpertPair* p : {&L.gate_up, &L.down})
            if (p->present()) seen.insert(p->a->name), seen.insert(p->b->name);
    }
    if (seen.empty()) throw std::runtime_error("no LoRA pairs");
    for (const auto& t : file.tensors())
        if (!seen.count(t.name)) throw std::runtime_error("unexpected tensor " + t.name);
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) throw std::runtime_error("overlapping LoRA tensors");
    return out;
}

struct ParsedLora {
    std::string arg;
    LoraSpec spec;
    std::unique_ptr<strata::GgufFile> file;
    std::vector<LayerLora> layers;
    bool has_experts() const {
        for (const LayerLora& L : layers) {
            if ((L.gate_up.present() && L.gate_up.scale != 0.0f) ||
                (L.down.present() && L.down.scale != 0.0f))
                return true;
        }
        return false;
    }
};

// Parse and validate every startup `--lora path[:scale]` argument before exposing any of them.
inline std::vector<ParsedLora> load_lora_stack(const std::vector<std::string>& args, const std::string& architecture,
                                               int layers, const LoraModelDims& dims) {
    std::vector<ParsedLora> stack;
    stack.reserve(args.size());
    for (const std::string& arg : args) {
        try {
            ParsedLora item;
            item.arg = arg;
            item.spec = parse_lora_spec(arg);
            item.file = std::make_unique<strata::GgufFile>(item.spec.path);
            item.layers = layer_lora_pairs(*item.file, architecture, layers, dims, item.spec.scale);
            stack.push_back(std::move(item));
        } catch (const std::exception& e) {
            throw std::runtime_error("--lora " + arg + ": " + e.what());
        }
    }
    return stack;
}

}  // namespace ik2
