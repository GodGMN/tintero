#pragma once

#include "../ik2/gguf_reader.hpp"

#include <array>
#include <cmath>
#include <utility>

namespace nemo {

constexpr int layers = 40, width = 3072, vocab = 262144;
constexpr int experts = 512, selected = 10, latent = 768, hidden = 4096;
constexpr int channels = 16896, heads = 24, state_size = heads * 64 * 128;
constexpr int index_limit = 2048;
constexpr int mtp_batch = 512;  // Maximum rows per worker frame, independent of target chunk size.

struct Weight {
    const uint8_t* data = nullptr;
    int type = 0, cols = 0, rows = 0, count = 0;
    size_t stride = 0;
    uint64_t file_offset = 0;
    size_t bytes() const { return stride * count; }
    const float* f32() const { return reinterpret_cast<const float*>(data); }
};

struct Residual {
    Weight read, mix, write, norm;
};

struct Layer {
    Residual attn, ffn;
    Weight q, k, v, out;
    Weight gate, conv, alpha, beta, dt, decay, norm;
    Weight index_q, index_k, index_proj, q_norm, q_bias, k_norm, k_bias;
    Weight up, down;
    Weight read, pre_norm, router, bias, compress, expand, routed_norm, up_exps, down_exps;
    size_t down_col_stride = 0;
    bool recurrent() const { return conv.data; }
    bool routed() const { return router.data; }
    size_t pair_size() const { return up_exps.stride + (down_col_stride ? down_col_stride : down_exps.stride); }
    size_t host_pair_size() const { return up_exps.stride + down_exps.stride; }
};

struct Model {
    Weight input, output, norm, read;
    std::array<Layer, layers> block;
    size_t fixed_bytes = 0, expert_set_bytes = 0, host_expert_set_bytes = 0;
    float route_scale = 0;
    int max_context = 0;
    bool sparse_w2 = false;

    // Called after the complete layout is validated, so a failed load never uploads partial weights.
    template<class F> void visit_dense(F&& f) {
        f(output); f(norm); f(read);
        for (auto& b : block) {
            for (auto* r : {&b.attn, &b.ffn}) {
                if (!r->read.data) continue;
                f(r->read); f(r->mix); f(r->write); f(r->norm);
            }
            for (auto* w : {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.conv, &b.alpha, &b.beta, &b.dt,
                            &b.decay, &b.norm, &b.index_q, &b.index_k, &b.index_proj, &b.q_norm, &b.q_bias,
                            &b.k_norm, &b.k_bias, &b.up, &b.down, &b.read, &b.pre_norm, &b.router, &b.bias,
                            &b.compress, &b.expand, &b.routed_norm})
                if (w->data) f(*w);
        }
    }

    explicit Model(const strata::GgufFile& file);
};

} // namespace nemo
