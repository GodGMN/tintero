#include "qwen4/safetensors_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace qwen4;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static uint16_t f32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

struct ShardBuilder {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;

    void add_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i) {
            uint16_t h = f32_to_bf16(vals[i]);
            std::memcpy(b.data() + i * 2, &h, 2);
        }
        entries.push_back({name, "BF16", std::move(shape), std::move(b)});
    }
    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> b(vals.size() * 4);
        std::memcpy(b.data(), vals.data(), b.size());
        entries.push_back({name, "F32", std::move(shape), std::move(b)});
    }
    void add_i64(const std::string& name, std::vector<int64_t> shape, const std::vector<int64_t>& vals) {
        std::vector<uint8_t> b(vals.size() * 8);
        std::memcpy(b.data(), vals.data(), b.size());
        entries.push_back({name, "I64", std::move(shape), std::move(b)});
    }
    void add_raw(const std::string& name, const std::string& dtype, std::vector<int64_t> shape, std::vector<uint8_t> b) {
        entries.push_back({name, dtype, std::move(shape), std::move(b)});
    }

    void write(const fs::path& path, std::vector<std::pair<std::string, std::string>>& weight_map,
               const std::string& shard_filename) const {
        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (i > 0) hdr += ",";
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t s = 0; s < e.shape.size(); ++s) {
                if (s > 0) hdr += ",";
                hdr += std::to_string(e.shape[s]);
            }
            const uint64_t end = off + e.bytes.size();
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            off = end;
            weight_map.push_back({e.name, shard_filename});
        }
        hdr += "}";
        const uint64_t hlen = hdr.size();
        std::ofstream f(path, std::ios::binary);
        check(bool(f), "open shard for write");
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& e : entries) {
            f.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
};

int main() {
    const fs::path dir = fs::temp_directory_path() / "tintero_st_nvfp4_test";
    fs::remove_all(dir);
    fs::create_directories(dir);

    // Tiny 2-layer Qwen4 NVFP4 model: layer 0 = linear_attention (kh=2, vh=4 -> v_per_k=2) + PLE, layer 1 = full_attention + QSA.
    const int hidden = 64, hc_count = 4, hc_rank = 16, n_exp = 2, moe_ff = 32, vocab = 32;
    const int ssm_dim = 16, ssm_kh = 2, ssm_vh = 4, ssm_ch = (2 * ssm_kh + ssm_vh) * ssm_dim, ssm_vw = ssm_vh * ssm_dim;
    const int n_heads = 2, n_kv = 1, head_dim = 32, idx_heads = 2, idx_dim = 16;

    {
        std::ofstream cfg(dir / "config.json");
        cfg << R"({
  "model_type": "qwen4_moe",
  "image_token_id": 248056,
  "text_config": {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "max_position_embeddings": 8192,
    "rms_norm_eps": 1e-6,
    "hc_count": 4,
    "hc_lowrank": 16,
    "num_experts": 2,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "indexer_compress_ratio": 4,
    "indexer_budget": 16,
    "indexer_n_heads": 2,
    "indexer_head_dim": 16,
    "partial_rotary_factor": 0.25,
    "rope_parameters": { "rope_theta": 10000000, "mrope_section": [2, 1, 1] },
    "ple_conv_kernel_size": 4,
    "heads_per_ngram": 2,
    "ngram_size": 3,
    "split_ngram_parts": 2,
    "eos_token_id": 11
  }
})";
    }

    ShardBuilder sh1, sh2;
    // Shard 1: contiguous 2-part PLE F8_E4M3 table + weight_scale.
    const int ple_dim = 16;
    std::vector<uint8_t> ple0(10 * ple_dim, nvfp4::f32_to_f8_e4m3_rn(1.5f));
    std::vector<uint8_t> ple1(10 * ple_dim, nvfp4::f32_to_f8_e4m3_rn(2.0f));
    sh1.add_raw("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", {10, ple_dim}, ple0);
    sh1.add_raw("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {10, ple_dim}, ple1);
    sh1.add_f32("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale", {1}, {0.25f});

    // Shard 2: trunk + experts.
    const std::string pfx = "model.language_model.";
    sh2.add_bf16(pfx + "embed_tokens.weight", {vocab, hidden}, std::vector<float>(vocab * hidden, 0.1f));
    sh2.add_bf16("lm_head.weight", {vocab, hidden}, std::vector<float>(vocab * hidden, 0.2f));
    sh2.add_bf16(pfx + "hyper_connection_mixer.hc_norm.weight", {hc_count * hidden}, std::vector<float>(hc_count * hidden, -0.25f));
    sh2.add_bf16(pfx + "hyper_connection_mixer.input_mix_weight_down.weight", {hc_rank, hc_count * hidden}, std::vector<float>(hc_rank * hc_count * hidden, 0.01f));
    sh2.add_bf16(pfx + "hyper_connection_mixer.input_mix_weight_up.weight", {hc_count * hidden, hc_rank}, std::vector<float>(hc_count * hidden * hc_rank, 0.01f));

    // Reference NVFP4 expert weight to verify exact packing.
    std::vector<float> ref_w(size_t(moe_ff) * hidden);
    for (size_t i = 0; i < ref_w.size(); ++i) ref_w[i] = 0.01f * float(int(i % 13) - 6);
    std::vector<uint8_t> ref_slab(nvfp4::expert_bytes(moe_ff, hidden));
    nvfp4::quantize_f32_to_nvfp4_expert(ref_w.data(), moe_ff, hidden, ref_slab.data(), 0.005f);
    const auto ref_meta = nvfp4::read_meta(ref_slab.data(), moe_ff, hidden);
    std::vector<uint8_t> ref_fp4(ref_slab.begin(), ref_slab.begin() + nvfp4::fp4_bytes(moe_ff, hidden));
    std::vector<uint8_t> ref_sf(ref_slab.begin() + nvfp4::sf_offset(moe_ff, hidden),
                                ref_slab.begin() + nvfp4::sf_offset(moe_ff, hidden) + nvfp4::sf_bytes(moe_ff, hidden));

    std::vector<uint8_t> dn_fp4(nvfp4::fp4_bytes(hidden, moe_ff), 0x21u);
    std::vector<uint8_t> dn_sf(nvfp4::sf_bytes(hidden, moe_ff), nvfp4::f32_to_f8_e4m3_rn(16.0f));

    for (int l = 0; l < 2; ++l) {
        const std::string lp = pfx + "layers." + std::to_string(l) + ".";
        for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
            sh2.add_bf16(lp + hc + "hc_norm.weight", {hc_count * hidden}, std::vector<float>(hc_count * hidden, 0.5f));
            sh2.add_bf16(lp + hc + "input_mix_weight_down.weight", {hc_rank, hc_count * hidden}, std::vector<float>(hc_rank * hc_count * hidden, 1.0f));
            sh2.add_bf16(lp + hc + "input_mix_weight_up.weight", {hc_count * hidden, hc_rank}, std::vector<float>(hc_count * hidden * hc_rank, 0.01f));
            sh2.add_bf16(lp + hc + "block_inject_weight.weight", {hc_count, hc_count * hidden}, std::vector<float>(hc_count * hc_count * hidden, 2.0f));
        }
        if (l == 0) {
            sh2.add_bf16(lp + "ple.key_proj.weight", {hc_count * hidden, hidden}, std::vector<float>(hc_count * hidden * hidden, 0.01f));
            sh2.add_bf16(lp + "ple.value_proj.weight", {hidden, hidden}, std::vector<float>(hidden * hidden, 0.01f));
            sh2.add_bf16(lp + "ple.norm_key.weight", {hc_count * hidden}, std::vector<float>(hc_count * hidden, -0.1f));
            sh2.add_bf16(lp + "ple.norm_query.weight", {hc_count * hidden}, std::vector<float>(hc_count * hidden, 0.1f));
            sh2.add_bf16(lp + "ple.norm_conv.weight", {hc_count * hidden}, std::vector<float>(hc_count * hidden, -0.2f));
            sh2.add_bf16(lp + "ple.conv1d.weight", {hc_count * hidden, 1, 4}, std::vector<float>(hc_count * hidden * 4, 0.05f));
            sh2.add_i64(lp + "ple.ple_embedding.layer_multipliers", {3}, {11, 23, 37});
            sh2.add_i64(lp + "ple.ple_embedding.ngram_heads_offsets", {4}, {0, 5, 10, 15});
            sh2.add_i64(lp + "ple.ple_embedding.ngram_heads_vocab_sizes", {4}, {5, 5, 5, 5});

            // Tag each HF value head h in {0,1,2,3} with distinct values to verify (kh=2, vpk=2)->(vpk=2, kh=2) permutation:
            // HF order [0, 1, 2, 3] must map to GGUF order [0, 2, 1, 3]!
            std::vector<float> qkv_w(ssm_ch * hidden, 0.5f);
            for (int h = 0; h < ssm_vh; ++h) {
                const int r0 = (2 * ssm_kh + h) * ssm_dim;
                for (int i = 0; i < ssm_dim * hidden; ++i) qkv_w[size_t(r0) * hidden + i] = float(10 + h);
            }
            std::vector<float> z_w(ssm_vw * hidden, 0.0f);
            for (int h = 0; h < ssm_vh; ++h) {
                for (int i = 0; i < ssm_dim * hidden; ++i) z_w[size_t(h) * ssm_dim * hidden + i] = float(20 + h);
            }
            std::vector<float> b_w(ssm_vh * hidden, 0.0f), a_w(ssm_vh * hidden, 0.0f);
            for (int h = 0; h < ssm_vh; ++h) {
                for (int c = 0; c < hidden; ++c) {
                    b_w[size_t(h) * hidden + c] = float(30 + h);
                    a_w[size_t(h) * hidden + c] = float(40 + h);
                }
            }
            std::vector<float> out_w(hidden * ssm_vw, 0.0f);
            for (int r = 0; r < hidden; ++r) {
                for (int h = 0; h < ssm_vh; ++h) {
                    for (int c = 0; c < ssm_dim; ++c) out_w[size_t(r) * ssm_vw + h * ssm_dim + c] = float(50 + h);
                }
            }
            std::vector<float> conv_w(ssm_ch * 4, 0.25f);
            for (int h = 0; h < ssm_vh; ++h) {
                const int c0 = (2 * ssm_kh + h) * ssm_dim;
                for (int i = 0; i < ssm_dim * 4; ++i) conv_w[size_t(c0) * 4 + i] = float(60 + h);
            }
            sh2.add_bf16(lp + "linear_attn.in_proj_qkv.weight", {ssm_ch, hidden}, qkv_w);
            sh2.add_bf16(lp + "linear_attn.in_proj_z.weight", {ssm_vw, hidden}, z_w);
            sh2.add_bf16(lp + "linear_attn.in_proj_b.weight", {ssm_vh, hidden}, b_w);
            sh2.add_bf16(lp + "linear_attn.in_proj_a.weight", {ssm_vh, hidden}, a_w);
            sh2.add_bf16(lp + "linear_attn.out_proj.weight", {hidden, ssm_vw}, out_w);
            sh2.add_bf16(lp + "linear_attn.conv1d.weight", {ssm_ch, 1, 4}, conv_w);
            sh2.add_bf16(lp + "linear_attn.dt_bias", {ssm_vh}, {1.0f, 2.0f, 3.0f, 4.0f});
            sh2.add_bf16(lp + "linear_attn.A_log", {ssm_vh}, {0.0f, 1.0f, 2.0f, 3.0f});
            sh2.add_bf16(lp + "linear_attn.norm.weight", {ssm_dim}, std::vector<float>(ssm_dim, 0.9f));
        } else {
            sh2.add_bf16(lp + "self_attn.q_proj.weight", {n_heads * head_dim * 2, hidden}, std::vector<float>(n_heads * head_dim * 2 * hidden, 0.01f));
            sh2.add_bf16(lp + "self_attn.k_proj.weight", {n_kv * head_dim, hidden}, std::vector<float>(n_kv * head_dim * hidden, 0.01f));
            sh2.add_bf16(lp + "self_attn.v_proj.weight", {n_kv * head_dim, hidden}, std::vector<float>(n_kv * head_dim * hidden, 0.01f));
            sh2.add_bf16(lp + "self_attn.o_proj.weight", {hidden, n_heads * head_dim}, std::vector<float>(hidden * n_heads * head_dim, 0.01f));
            sh2.add_bf16(lp + "self_attn.q_norm.weight", {head_dim}, std::vector<float>(head_dim, 0.25f));
            sh2.add_bf16(lp + "self_attn.k_norm.weight", {head_dim}, std::vector<float>(head_dim, 0.5f));
            std::vector<float> qk((idx_heads * idx_dim + idx_dim) * hidden, 0.0f);
            for (int i = 0; i < idx_heads * idx_dim * hidden; ++i) qk[i] = 1.0f;
            for (int i = idx_heads * idx_dim * hidden; i < int(qk.size()); ++i) qk[i] = 2.0f;
            sh2.add_bf16(lp + "self_attn.indexer.index_qk_proj.weight", {idx_heads * idx_dim + idx_dim, hidden}, qk);
            sh2.add_bf16(lp + "self_attn.indexer.q_layernorm.weight", {idx_dim}, std::vector<float>(idx_dim, 0.0f));
            sh2.add_bf16(lp + "self_attn.indexer.k_layernorm.weight", {idx_dim}, std::vector<float>(idx_dim, -0.5f));
        }

        sh2.add_bf16(lp + "mlp.gate.weight", {n_exp, hidden}, std::vector<float>(n_exp * hidden, 0.01f));
        sh2.add_bf16(lp + "mlp.shared_expert.gate_proj.weight", {moe_ff, hidden}, std::vector<float>(moe_ff * hidden, 0.01f));
        sh2.add_bf16(lp + "mlp.shared_expert.up_proj.weight", {moe_ff, hidden}, std::vector<float>(moe_ff * hidden, 0.01f));
        sh2.add_bf16(lp + "mlp.shared_expert.down_proj.weight", {hidden, moe_ff}, std::vector<float>(hidden * moe_ff, 0.01f));
        sh2.add_bf16(lp + "mlp.shared_expert_gate.weight", {1, hidden}, std::vector<float>(hidden, 0.01f));
        for (int e = 0; e < n_exp; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            sh2.add_raw(ep + "gate_proj.weight", "U8", {moe_ff, hidden / 2}, ref_fp4);
            sh2.add_raw(ep + "gate_proj.weight_scale", "F8_E4M3", {moe_ff, hidden / 16}, ref_sf);
            sh2.add_f32(ep + "gate_proj.weight_scale_2", {}, {ref_meta.weight_scale_2});
            sh2.add_f32(ep + "gate_proj.input_scale", {}, {0.005f});
            sh2.add_raw(ep + "up_proj.weight", "U8", {moe_ff, hidden / 2}, ref_fp4);
            sh2.add_raw(ep + "up_proj.weight_scale", "F8_E4M3", {moe_ff, hidden / 16}, ref_sf);
            sh2.add_f32(ep + "up_proj.weight_scale_2", {}, {ref_meta.weight_scale_2});
            sh2.add_f32(ep + "up_proj.input_scale", {}, {0.005f});
            sh2.add_raw(ep + "down_proj.weight", "U8", {hidden, moe_ff / 2}, dn_fp4);
            sh2.add_raw(ep + "down_proj.weight_scale", "F8_E4M3", {hidden, moe_ff / 16}, dn_sf);
            sh2.add_f32(ep + "down_proj.weight_scale_2", {}, {0.001f});
            sh2.add_f32(ep + "down_proj.input_scale", {}, {0.002f});
        }
    }

    std::vector<std::pair<std::string, std::string>> wm;
    sh1.write(dir / "model-00001-of-00002.safetensors", wm, "model-00001-of-00002.safetensors");
    sh2.write(dir / "model-00002-of-00002.safetensors", wm, "model-00002-of-00002.safetensors");
    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << "{\"metadata\":{},\"weight_map\":{";
        for (size_t i = 0; i < wm.size(); ++i) {
            if (i > 0) idx << ",";
            idx << "\"" << wm[i].first << "\":\"" << wm[i].second << "\"";
        }
        idx << "}}";
    }

    check(st::is_safetensors_model_path(dir.string()), "detect directory as safetensors model");
    auto m = st::load_qwen4_safetensors(dir.string());
    check(m->arch.name == "qwen4exp" && m->arch.hyper_connections && m->arch.moe && m->arch.ple && m->arch.qsa, "arch flags");
    check(m->meta.at("qwen4exp.block_count").u == 2, "block_count");
    check(m->meta.at("qwen4exp.ple.layers").items.at(0).u == 0, "ple.layers detected as 0");
    check(m->meta.at("qwen4exp.ple.layer_multipliers").items.size() == 3, "ple multipliers");

    // Verify zero-centered norms got +1.0f while ssm_norm stayed ~0.9f.
    auto read_f32 = [](const st::LoadedTensor& t, int i) {
        float v = 0.0f;
        std::memcpy(&v, t.data + size_t(i) * 4, 4);
        return v;
    };
    check(std::fabs(read_f32(m->tensors.at("output_hc_norm.weight"), 0) - 0.75f) < 1e-3f, "output_hc_norm +1");
    check(std::fabs(read_f32(m->tensors.at("blk.1.attn_q_norm.weight"), 0) - 1.25f) < 1e-3f, "attn_q_norm +1");
    check(std::fabs(read_f32(m->tensors.at("blk.1.indexer.k_norm.weight"), 0) - 0.5f) < 1e-3f, "indexer.k_norm +1");
    check(std::fabs(st::bf16_bytes_to_f32(m->tensors.at("blk.0.ssm_norm.weight").data) - 0.9f) < 0.02f, "ssm_norm unshifted");

    // Verify merged HC down+inject tensor ([hc_rank + hc_count, hc_count * hidden]).
    const auto& hc_di = m->tensors.at("blk.0.hc_attn_down_inject.weight");
    check(hc_di.shape1 == hc_rank + hc_count && hc_di.width == hc_count * hidden, "hc_attn_down_inject merged shape");
    check(std::fabs(st::bf16_bytes_to_f32(hc_di.data) - 1.0f) < 1e-3f, "hc_attn_down_inject down slice");
    check(std::fabs(st::bf16_bytes_to_f32(hc_di.data + size_t(hc_rank) * hc_di.row_bytes) - 2.0f) < 1e-3f, "hc_attn_down_inject inject slice");

    // Verify GatedDeltaNet value-head permutation (kh=2, vpk=2) -> (vpk=2, kh=2): expected HF head order [0, 2, 1, 3].
    const int exp_src[4] = {0, 2, 1, 3};
    const auto& ssm_dt = m->tensors.at("blk.0.ssm_dt.bias");
    const auto& ssm_a = m->tensors.at("blk.0.ssm_a");
    for (int dh = 0; dh < 4; ++dh) {
        const int sh = exp_src[dh];
        check(std::fabs(read_f32(ssm_dt, dh) - float(sh + 1)) < 1e-3f, "ssm_dt.bias head permutation");
        check(std::fabs(read_f32(ssm_a, dh) - (-std::exp(float(sh)))) < 0.05f, "ssm_a head permutation");
    }
    const auto& qkv_g = m->tensors.at("blk.0.attn_qkv_gate.weight");
    check(qkv_g.shape1 == 2 * ssm_kh * ssm_dim + 2 * ssm_vw && qkv_g.width == hidden, "attn_qkv_gate merged shape");
    check(std::fabs(st::bf16_bytes_to_f32(qkv_g.data) - 0.5f) < 1e-3f, "attn_qkv_gate Q/K slice");
    for (int dh = 0; dh < 4; ++dh) {
        const int sh = exp_src[dh];
        const size_t v_row = size_t(2 * ssm_kh + dh) * ssm_dim;
        const size_t z_row = size_t(2 * ssm_kh + ssm_vh + dh) * ssm_dim;
        check(std::fabs(st::bf16_bytes_to_f32(qkv_g.data + v_row * qkv_g.row_bytes) - float(10 + sh)) < 1e-3f, "attn_qkv_gate V perm");
        check(std::fabs(st::bf16_bytes_to_f32(qkv_g.data + z_row * qkv_g.row_bytes) - float(20 + sh)) < 1e-3f, "attn_qkv_gate Z perm");
    }
    const auto& ba = m->tensors.at("blk.0.ssm_beta_alpha.weight");
    check(ba.shape1 == 2 * ssm_vh && ba.width == hidden, "ssm_beta_alpha merged shape");
    for (int dh = 0; dh < 4; ++dh) {
        const int sh = exp_src[dh];
        check(std::fabs(st::bf16_bytes_to_f32(ba.data + size_t(dh) * ba.row_bytes) - float(30 + sh)) < 1e-3f, "ssm_beta perm");
        check(std::fabs(st::bf16_bytes_to_f32(ba.data + size_t(ssm_vh + dh) * ba.row_bytes) - float(40 + sh)) < 1e-3f, "ssm_alpha perm");
    }
    const auto& sout = m->tensors.at("blk.0.ssm_out.weight");
    check(sout.shape1 == hidden && sout.width == ssm_vw, "ssm_out shape");
    for (int dh = 0; dh < 4; ++dh) {
        const int sh = exp_src[dh];
        check(std::fabs(st::bf16_bytes_to_f32(sout.data + size_t(dh) * ssm_dim * 2) - float(50 + sh)) < 1e-3f, "ssm_out col perm");
    }
    const auto& sconv = m->tensors.at("blk.0.ssm_conv1d.weight");
    check(sconv.shape1 == ssm_ch && sconv.width == 4, "ssm_conv1d shape");
    check(std::fabs(st::bf16_bytes_to_f32(sconv.data) - 0.25f) < 1e-3f, "ssm_conv1d Q/K slice");
    for (int dh = 0; dh < 4; ++dh) {
        const int sh = exp_src[dh];
        const size_t c_row = size_t(2 * ssm_kh + dh) * ssm_dim;
        check(std::fabs(st::bf16_bytes_to_f32(sconv.data + c_row * sconv.row_bytes) - float(60 + sh)) < 1e-3f, "ssm_conv1d V perm");
    }

    // Verify indexer.index_qk_proj split (Q=1.0, K=2.0).
    const auto& iq = m->tensors.at("blk.1.indexer.q_proj.weight");
    const auto& ik = m->tensors.at("blk.1.indexer.k_proj.weight");
    check(iq.shape1 == idx_heads * idx_dim && ik.shape1 == idx_dim, "indexer split shapes");
    check(std::fabs(st::bf16_bytes_to_f32(iq.data) - 1.0f) < 1e-3f, "indexer q_proj data");
    check(std::fabs(st::bf16_bytes_to_f32(ik.data) - 2.0f) < 1e-3f, "indexer k_proj data");

    // Verify contiguous F8_E4M3 PLE table across 2 shards.
    const auto& ple_t = m->tensors.at("per_layer_token_embd.weight");
    check(ple_t.info->type == QUANT_F8_E4M3 && ple_t.width == ple_dim && ple_t.rows == 20, "PLE F8_E4M3 shape");
    check(nvfp4::f8_e4m3_to_f32(ple_t.data[0]) == 1.5f, "PLE shard 0 value");
    check(nvfp4::f8_e4m3_to_f32(ple_t.data[10 * ple_dim]) == 2.0f, "PLE shard 1 value");
    check(std::fabs(read_f32(m->tensors.at("per_layer_token_embd.scale"), 0) - 0.25f) < 1e-6f, "PLE scale");

    // Verify NVFP4 expert group packing is bit-exact with reference slab.
    const auto& gate_grp = m->nvfp4_groups.at("blk.0.ffn_gate_exps.weight");
    check(gate_grp.experts.size() == 2 && gate_grp.expert_bytes == ref_slab.size(), "NVFP4 group geometry");
    std::vector<uint8_t> packed(gate_grp.expert_bytes);
    gate_grp.pack_expert(0, packed.data());
    check(packed == ref_slab, "NVFP4 packed slab bit-exact");

    fs::remove_all(dir);
    std::printf("qwen4_safetensors_loader_test: ALL PASSED\n");
    return 0;
}
