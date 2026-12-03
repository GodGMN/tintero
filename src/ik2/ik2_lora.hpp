#pragma once

#include "gguf_reader.hpp"
#include <cmath>
#include <limits>
#include <set>

namespace ik2 {

// One LoRA pair of a projection.  GGUF keeps A as [input, rank] and B as [rank, output], fastest
// dimension first, so A's rows are the rank vectors of the inputs and B's rows the ones of the
// outputs - the layout both GEMMs of an adapter take.  scale is alpha / rank (1 without an alpha).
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
// the pairs below and a pair that is incomplete both throw, so a half-applied adapter can never reach
// the kernels.
inline std::vector<LayerLora> layer_lora_pairs(const strata::GgufFile& file, const std::string& architecture,
                                               int layers, const LoraModelDims& dims) {
    for (const auto& kv : std::map<std::string, std::string>{{"general.type", "adapter"}, {"adapter.type", "lora"},
                                                              {"general.architecture", architecture}}) {
        const auto* v = file.get(kv.first);
        if (!v || v->type != strata::MetaType::STRING || v->s != kv.second)
            throw std::runtime_error("expected " + kv.first + " = " + kv.second);
    }
    const auto* alpha = file.get("adapter.lora.alpha");
    if (alpha && (alpha->type != strata::MetaType::F32 || !std::isfinite(alpha->f)))
        throw std::runtime_error("expected a finite F32 adapter.lora.alpha");
    // F32 (the converted fixtures) or F16 (the trained adapters' own export): one type for the whole file,
    // and the bounds check every tensor of the file gets before a byte reaches a device
    uint32_t wtype = 0;
    auto checked = [&](const strata::TensorInfo& t) -> const strata::TensorInfo* {
        if (t.type != 0 && t.type != 1) throw std::runtime_error("expected F32 or F16 weights for " + t.name);
        if (!wtype) wtype = t.type + 1;
        else if (wtype != t.type + 1) throw std::runtime_error("mixed F32 and F16 tensors in " + t.name);        const uint64_t bytes = t.type ? 2 : 4;
        if (file.data_start() > file.file_size() || t.offset > file.file_size() - file.data_start() ||
            t.elements() > (file.file_size() - file.data_start() - t.offset) / bytes)
            throw std::runtime_error("truncated tensor " + t.name);
        return &t;
    };
    auto scale_of = [&](int rank) { return alpha && alpha->f ? static_cast<float>(alpha->f / rank) : 1.0f; };
    // a projection's pair: A [in, rank], B [rank, out]
    auto pair = [&](const std::string& name, int in, int out) -> LoraPair {
        const auto *a = file.find(name + ".lora_a"), *b = file.find(name + ".lora_b");
        if (!a && !b) return {};
        if (!a || !b || a->shape.size() != 2 || b->shape.size() != 2 || a->shape[0] != uint64_t(in) ||
            b->shape[0] != a->shape[1] || b->shape[1] != uint64_t(out) || !b->shape[0] ||
            b->shape[0] > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("missing or incompatible LoRA pair for " + name);
        checked(*a), checked(*b);
        const int rank = static_cast<int>(b->shape[0]);   // (llama.cpp takes the rank from B's fastest axis)
        // an F16 adapter stays F16 on the device: its delta rides the one-launch rank <= 8 kernel, not the GEMMs
        if (a->type == 1 && rank > 8)
            throw std::runtime_error(name + ": an F16 adapter needs rank <= 8 (the device delta)");
        return {a, b, rank, in, out, scale_of(rank), a->type == 1};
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
        const int rank = static_cast<int>(b->shape[0]);
        // the delta kernel keeps the rank-r intermediate in one warp's registers (llama.cpp's is a [r] F32 row)
        if (rank > 8) throw std::runtime_error(name + ": expert LoRA rank " + std::to_string(rank) + " > 8");
        return {a, b, rank, in, out, dims.E, scale_of(rank), a->type == 1};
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
    return out;
}

}  // namespace ik2
