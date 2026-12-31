#include "model.hpp"
#include "sparse_w2.cuh"

namespace nemo {
namespace {

[[noreturn]] void invalid(const std::string& field) {
    throw std::runtime_error("NemoChonk Nano: unsupported or missing " + field);
}

bool iq_weight(int type) {
    if (type == 16 || type == 17 || type == 18) return true;
#ifdef STRATA_USE_HIP
    return type == 19 || type == 21 || type == 22 || type == 29;
#else
    return false;
#endif
}

struct Layout {
    const strata::GgufFile& file;
    std::string prefix;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;

    const strata::MetaValue& meta(const std::string& key) const {
        const auto* v = file.get(key);
        if (!v) invalid(key);
        return *v;
    }

    void require(std::string key, int value) const {
        key = "nemochonk." + key;
        const auto& v = meta(key);
        if (!v.is_num() || v.num() != value) invalid(key);
    }

    int dimension(const std::string& key, int layer) const {
        const auto& v = meta("nemochonk." + key);
        if (v.items.size() != layers || !v.items[layer].is_num() || v.items[layer].u > 65536) invalid(key);
        return int(v.items[layer].u);
    }

    Weight get(std::string name, int cols, int rows = 1, int count = 1) {
        name = prefix + name;
        if (!name.ends_with(".bias")) name += ".weight";
        const auto* t = file.find(name);
        if (!t) invalid(name);
        const uint64_t dims[] = {uint64_t(cols), uint64_t(rows), uint64_t(count), 1};
        for (int i = 0; i < 4; ++i)
            if ((i < int(t->shape.size()) ? t->shape[i] : 1) != dims[i]) invalid(name + " shape");
        int group, bytes;
        if (!strata::block_geometry(t->type, group, bytes) || cols % group) invalid(name + " quantization");
        const size_t stride = size_t(cols / group) * bytes * rows;
        const size_t remaining = file.file_size() - file.data_start();
        if (t->offset > remaining || stride * count > remaining - t->offset ||
            (file.data_start() + t->offset) % 4) invalid(name + " range");
        ranges.emplace_back(t->offset, t->offset + stride * count);
        return {file.tensor_data(*t), int(t->type), cols, rows, count, stride, file.data_start() + t->offset};
    }

    Weight fp(std::string key, int cols, int rows = 1) {
        Weight w = get(key, cols, rows);
        if (w.type != 0) invalid(prefix + key + " (expected F32)");
        return w;
    }
    Weight dense(std::string key, int cols, int rows) {
        Weight w = get(key, cols, rows);
#ifdef STRATA_USE_HIP
        if (iq_weight(w.type) || (w.type == 0 && key == "indexer.proj")) return w;
#endif
        if (w.type != 8 && w.type != 14 && w.type != 30)
            invalid(prefix + key + " (expected Q8_0, Q6_K or BF16)");
        return w;
    }
    Residual residual(const std::string& part) {
        auto base = "hc_" + part;
        auto mix = get(base + "_mix", 3, 3);
        if (mix.type != 1 && mix.type != 30 && mix.type != 0) invalid(prefix + base + "_mix");
        return {fp(base + "_read", 3), mix, fp(base + "_write", 3), fp(part + "_norm", width)};
    }
};
}

Model::Model(const strata::GgufFile& file) {
    Layout l{file, {}, {}};
    if (l.meta("general.architecture").s != "nemochonk") invalid("architecture");
    l.require("block_count", layers);
    l.require("embedding_length", width);
    l.require("attention.head_count", 16);
    l.require("attention.key_length", 256);
    l.require("attention.value_length", 256);
    l.require("attention.indexer.head_count", 4);
    l.require("attention.indexer.key_length", 128);
    l.require("attention.indexer.top_k", index_limit);
    l.require("ssm.group_count", heads);
    l.require("ssm.state_size", 128);
    l.require("ssm.inner_size", 1536);
    l.require("ssm.conv_kernel", 4);
    l.require("hyper_connection.count", 3);
    l.require("expert_count", experts);
    l.require("expert_used_count", selected);
    l.require("expert_shared_count", 1);
    l.require("expert_gating_func", 2);
    l.require("moe_latent_size", latent);
    if (!l.meta("nemochonk.expert_weights_norm").u ||
        l.meta("nemochonk.router_bias_space").s != "score") invalid("routing");
    route_scale = float(l.meta("nemochonk.expert_weights_scale").num());
    if (!std::isfinite(route_scale) || route_scale <= 0) invalid("expert scale");
    auto ctx = l.meta("nemochonk.context_length").u;
    if (!ctx || ctx > 1048576) invalid("context length");
    max_context = int(ctx);
    input = l.get("token_embd", width, vocab);
#ifdef STRATA_USE_HIP
    if (input.type != 8 && input.type != 30) invalid("input embeddings");
#else
    if (input.type != 8) invalid("input embeddings");
#endif
    output = l.dense("output", width, vocab);
    norm = l.fp("output_norm", width);
    read = l.fp("hc_head_read", 3);
#ifndef STRATA_USE_HIP
    sparse_w2 = sparse_w2_enabled();
#endif
    int routed = 0, attention = 0;
    for (int i = 0; i < layers; ++i) {
        auto& b = block[i];
        l.prefix = "blk." + std::to_string(i) + ".";
        const int kv = l.dimension("attention.head_count_kv", i);
        const int ff = l.dimension("feed_forward_length", i);
        const int moe = l.dimension("expert_feed_forward_length", i);
        if (kv > 1 || (ff && ff != 12288) || (moe && (moe != hidden || ff))) invalid(l.prefix + "dimensions");
        b.attn = l.residual("attn");
        b.q = l.dense("attn_q", width, kv ? 4096 : width);
        b.k = l.dense("attn_k", width, kv ? 256 : 9216);
        b.v = l.dense("attn_v", width, kv ? 256 : 4608);
        b.out = l.dense("attn_output", kv ? 4096 : 1536, width);
        if (!kv) {
            b.gate = l.dense("attn_gate", width, 1536);
            b.conv = l.fp("ssm_conv1d", 4, channels);
            b.alpha = l.dense("ssm_alpha", width, heads);
            b.beta = l.dense("ssm_beta", width, heads * 3);
            b.dt = l.fp("ssm_dt.bias", heads);
            b.decay = l.fp("ssm_a", heads);
            b.norm = l.fp("ssm_norm", 1536);
        } else {
            ++attention;
            b.index_q = l.dense("indexer.attn_q_b", width, 512);
            b.index_k = l.dense("indexer.attn_k", width, 128);
            b.index_proj = l.dense("indexer.proj", width, 4);
            b.q_norm = l.fp("indexer.q_norm", width);
            b.q_bias = l.fp("indexer.q_norm.bias", width);
            b.k_norm = l.fp("indexer.k_norm", 128);
            b.k_bias = l.fp("indexer.k_norm.bias", 128);
        }
        if (!ff && !moe) continue;
        b.ffn = l.residual("ffn");
        b.up = l.get(moe ? "ffn_up_shexp" : "ffn_up", width, moe ? hidden : ff);
        b.down = l.get(moe ? "ffn_down_shexp" : "ffn_down", moe ? hidden : ff, width);
        for (int type : {b.up.type, b.down.type}) {
#ifdef STRATA_USE_HIP
            if (type != 8 && type != 14 && !iq_weight(type)) invalid(l.prefix + "ffn type");
#else
            if (type != 8 && type != 14 && type != 39) invalid(l.prefix + "ffn type");
#endif
        }
        if (!moe) continue;
        ++routed;
        b.read = l.fp("hc_moe_read", 3);
        b.pre_norm = l.fp("ffn_pre_exp_norm", width);
        b.router = l.fp("ffn_gate_inp", width, experts);
        b.bias = l.fp("exp_probs_b.bias", experts);
        b.compress = l.dense("ffn_latent_down", width, latent);
        b.expand = l.dense("ffn_latent_up", latent, width);
        b.routed_norm = l.fp("ffn_routed_norm", latent);
        b.up_exps = l.get("ffn_up_exps", latent, hidden, experts);
        b.down_exps = l.get("ffn_down_exps", hidden, latent, experts);
        for (int type : {b.up_exps.type, b.down_exps.type})
            if (!iq_weight(type) && type != 10 && type != 39)
                invalid(l.prefix + "expert type");
#ifdef STRATA_USE_HIP
        if (b.up_exps.type == 39 || b.down_exps.type == 39) invalid(l.prefix + "MXFP4 experts on HIP");
#endif
        if (sparse_w2 && sparse_w2_supports(b.down_exps.type))
            b.down_col_stride = sparse_w2_bytes(b.down_exps.type, b.down_exps.rows, b.down_exps.cols);
        expert_set_bytes += b.pair_size();
        host_expert_set_bytes += b.host_pair_size();
    }
    if (attention != 8 || routed != 28) invalid("hybrid layer layout");
    std::sort(l.ranges.begin(), l.ranges.end());
    for (size_t i = 1; i < l.ranges.size(); ++i)
        if (l.ranges[i].first < l.ranges[i - 1].second) invalid("overlapping tensors");
    visit_dense([&](Weight& w) { fixed_bytes += (w.bytes() + 255) & ~size_t(255); });
}
} // namespace nemo
