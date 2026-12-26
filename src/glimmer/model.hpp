#pragma once

#include "../ik2/gguf_reader.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace glimmer {

constexpr int width = 6656, ffn = 19968, head = 128, queries = 4096, vocab = 202048;
constexpr int layers = 52, taps = 5, window = 2048, batch = 16, group = 16, rank = 256;
constexpr int prefill = 128, rdna2_prefill = 512;
// Evict complete prefill chunks. One chunk can be partially aged and
// another can be in flight, including uncommitted verification branches.
constexpr int recent = 4096, recent_ring = recent + 2 * prefill;
constexpr int recent_ring_for(int max_chunk) { return max_chunk > prefill ? recent + max_chunk + prefill : recent_ring; }
constexpr int q8_row_halves = 2 * (256 / 2 + 256 / 16);
#if defined(__CUDACC__) || defined(__HIP__)
__host__ __device__
#endif
constexpr int cold_rows(int pos) {
    return pos > recent ? (pos - recent) / prefill * prefill : 0;
}
constexpr int mask_token = 201818, eos = 200001, eot = 200008;
constexpr float epsilon = 1e-5f, theta = 500000.f;
constexpr int tap_layers[taps] = {2, 14, 26, 38, 50};

constexpr uint32_t kTypeQ4_0   = 2;
constexpr uint32_t kTypeQ4K    = 12;
constexpr uint32_t kTypeQ5K    = 13;
constexpr uint32_t kTypeQ6K    = 14;
constexpr uint32_t kTypeIQ2XXS = 16;
constexpr uint32_t kTypeIQ2XS  = 17;
constexpr uint32_t kTypeIQ3XXS = 18;
constexpr uint32_t kTypeIQ3S   = 21;
constexpr uint32_t kTypeIQ2S   = 22;
constexpr uint32_t kTypeIQ4XS  = 23;

inline constexpr bool is_supported_quant(uint32_t type) {
    switch (type) {
        case kTypeQ4_0:
        case kTypeQ4K:
        case kTypeQ5K:
        case kTypeQ6K:
        case kTypeIQ2XXS:
        case kTypeIQ2XS:
        case kTypeIQ3XXS:
        case kTypeIQ3S:
        case kTypeIQ2S:
        case kTypeIQ4XS:
            return true;
        default:
            return false;
    }
}

inline constexpr size_t quant_block_bytes(uint32_t type) {
    switch (type) {
        case kTypeQ4_0:   return 144; // 8 x 18 bytes (32 weights per Q4_0 block)
        case kTypeQ4K:    return 144;
        case kTypeQ5K:    return 176;
        case kTypeQ6K:    return 210;
        case kTypeIQ2XXS: return 66;
        case kTypeIQ2XS:  return 74;
        case kTypeIQ3XXS: return 98;
        case kTypeIQ3S:   return 110;
        case kTypeIQ2S:   return 82;
        case kTypeIQ4XS:  return 136;
        default:          return 0;
    }
}

struct Matrix {
    size_t offset;
    int cols, rows;
    uint32_t type = 0;
};

struct Layer {
    Matrix q, k, v, out, gate, up, down, attn_gate;
    Matrix attn_norm, q_norm, k_norm, ffn_norm, post_attn, post_ffn;
    Matrix attn_conv, attn_base, ffn_conv, ffn_base;
    bool local, ring;
    int capacity;
    size_t cache;
};

// Keep a contiguous range in VRAM. In Meta's file the embedding comes first,
// followed by the output matrix used by both the draft and the target.
struct WeightPlacement {
    size_t begin = 0, end = 0;

    size_t device_bytes() const { return end - begin; }
    bool resident(size_t offset) const { return begin <= offset && offset < end; }
    size_t host_offset(size_t offset) const { return offset < begin ? offset : offset - device_bytes(); }

    bool crosses(size_t offset, size_t size) const {
        return (offset < begin && size > begin - offset) || (offset < end && size > end - offset);
    }
};

struct Layout {
    std::vector<Layer> blocks;
    Matrix embedding, output, norm, fc, enc_norm, selector, predecessor, successor;
    size_t cache_size = 0;
    float scale = 1, cap = 0;
    bool mixed_quants = false;

    Layout(const strata::GgufFile& file, bool draft, int context, WeightPlacement placement = {}, bool q8 = false,
           int max_chunk = prefill) {
        const std::string arch = draft ? "dflash" : "muse-glimmer";
        auto meta = [&](const std::string& name) -> const strata::MetaValue& {
            auto* value = file.get(name);
            if (!value) throw std::runtime_error("missing " + name);
            return *value;
        };
        auto require = [&](const std::string& key, double value) {
            const auto& item = meta(key);
            if (!item.is_num() || item.num() != value) throw std::runtime_error("unsupported " + key);
        };
        if (meta("general.architecture").s != arch) throw std::runtime_error("expected " + arch);
        const auto key = arch + ".";
        const int count = draft ? taps : layers;
        const int kv = draft ? 1024 : 256;
        require(key + "block_count", count);
        require(key + "embedding_length", width);
        require(key + "feed_forward_length", ffn);
        require(key + "attention.head_count", queries / head);
        require(key + "attention.head_count_kv", kv / head);
        require(key + "attention.key_length", head);
        require(key + "attention.value_length", head);
        require(key + "attention.layer_norm_rms_epsilon", epsilon);
        require(key + "attention.sliding_window", window);
        require(key + "rope.freq_base", theta);
        require("tokenizer.ggml.eos_token_id", eos);
        require("tokenizer.ggml.eot_token_id", eot);
        const auto& pattern = meta(key + "attention.sliding_window_pattern");
        if (pattern.items.size() != size_t(count) || pattern.elem != strata::MetaType::BOOL)
            throw std::runtime_error("invalid sliding window pattern");
        auto tensor = [&](const std::string& name, int cols, int rows = 1, int type = 0, bool base = false) {
            const auto* t = file.find(name);
            std::vector<uint64_t> shape{uint64_t(cols)};
            if (base)
                shape.insert(shape.end(), {2, 2});
            else if (rows > 1)
                shape.push_back(rows);
            if (!t || t->shape != shape)
                throw std::runtime_error("unexpected tensor shape for " + name);
            const bool quant_ok = (type == 12 && is_supported_quant(t->type));
            if (!quant_ok && t->type != uint32_t(type))
                throw std::runtime_error("unsupported tensor type for " + name);
            if (quant_ok && t->type != kTypeQ4K) mixed_quants = true;
            const size_t size = quant_ok ? (t->elements() / 256 * quant_block_bytes(t->type))
                                         : (t->elements() * (t->type == 30 ? 2 : 4));
            const size_t bytes = file.file_size() - file.data_start();
            if ((file.data_start() + t->offset) % 4 || t->offset > bytes || size > bytes - t->offset)
                throw std::runtime_error("invalid tensor extent " + name);
            if (placement.crosses(t->offset, size))
                throw std::runtime_error("tensor crosses host/device split: " + name);
            return Matrix{t->offset, cols, rows, t->type};
        };
        norm = tensor("output_norm.weight", width);
        if (draft) {
            const auto& causal = meta("dflash.attention.causal");
            if (causal.type != strata::MetaType::BOOL || causal.u)
                throw std::runtime_error("expected non-causal draft attention");
            require("tokenizer.ggml.mask_token_id", mask_token);
            require("dflash.block_size", batch);
            require("dflash.conv_group_size", group);
            require("dflash.conv_kernel_size", 2);
            require("dflash.selector_rank", rank);
            require("dflash.selector_top_k", 16);
            const auto& ids = meta("dflash.target_layers").items;
            if (ids.size() != taps) throw std::runtime_error("wrong draft layer count");
            for (int i = 0; i < taps; ++i)
                if (ids[i].num() != tap_layers[i]) throw std::runtime_error("wrong draft target layer");
            fc = tensor("fc.weight", taps * width, width, 12);
            enc_norm = tensor("enc.output_norm.weight", width);
            selector = tensor("selector_hidden.weight", width, rank, 30);
            predecessor = tensor("selector_predecessor.weight", rank, vocab, 30);
            successor = tensor("selector_successor.weight", rank, vocab, 30);
        } else {
            if (file.get(key + "rope.freq_base_swa")) require(key + "rope.freq_base_swa", theta);
            if (file.get(key + "rope.dimension_count")) require(key + "rope.dimension_count", head);
            require(key + "vocab_size", vocab);
            scale = meta(key + "logit_scale").num();
            cap = meta(key + "final_logit_softcapping").num();
            if (!(scale > 0 && cap > 0 && std::isfinite(scale) && std::isfinite(cap)))
                throw std::runtime_error("invalid logit scaling");
            embedding = tensor("token_embd.weight", width, vocab, 12);
            output = tensor("output.weight", width, vocab, 12);
        }
        for (int i = 0; i < count; ++i) {
            const auto prefix = "blk." + std::to_string(i) + ".";
            Layer l{};
            l.local = pattern.items[i].u;
            if (l.local != (draft || i % 4 != 3)) throw std::runtime_error("unexpected " + prefix + "window");
            // Leave room for a full prompt chunk without evicting any committed prefix.
            l.ring = l.local || q8;
            l.capacity = l.local ? window + max_chunk : (q8 ? recent_ring_for(max_chunk) : context);
            l.cache = cache_size;
            cache_size += size_t(2) * kv * l.capacity;
            if (q8 && !l.local) cache_size += size_t(cold_rows(context)) * q8_row_halves;
            l.q = tensor(prefix + "attn_q.weight", width, queries, 12);
            l.k = tensor(prefix + "attn_k.weight", width, kv, 12);
            l.v = tensor(prefix + "attn_v.weight", width, kv, 12);
            l.out = tensor(prefix + "attn_output.weight", queries, width, 12);
            l.gate = tensor(prefix + "ffn_gate.weight", width, ffn, 12);
            l.up = tensor(prefix + "ffn_up.weight", width, ffn, 12);
            l.down = tensor(prefix + "ffn_down.weight", ffn, width, 12);
            l.attn_norm = tensor(prefix + "attn_norm.weight", width);
            l.q_norm = tensor(prefix + "attn_q_norm.weight", head);
            l.k_norm = tensor(prefix + "attn_k_norm.weight", head);
            l.ffn_norm = tensor(prefix + "ffn_norm.weight", width);
            if (draft) {
                l.attn_conv = tensor(prefix + "attn_conv_proj.weight", width, 4 * width / group, 30);
                l.ffn_conv = tensor(prefix + "ffn_conv_proj.weight", width, 4 * width / group, 30);
                l.attn_base = tensor(prefix + "attn_conv_base", width, 1, 0, true);
                l.ffn_base = tensor(prefix + "ffn_conv_base", width, 1, 0, true);
            } else {
                l.attn_gate = tensor(prefix + "attn_gate.weight", width, queries, 12);
                l.post_attn = tensor(prefix + "post_attention_norm.weight", width);
                l.post_ffn = tensor(prefix + "post_ffw_norm.weight", width);
            }
            blocks.push_back(l);
        }
    }
};

} // namespace glimmer
