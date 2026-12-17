#include "model.hpp"

#include "attention.hpp"
#include "moe.hpp"
#include "ple.hpp"
#include "recurrent.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {

int positive_integer(Weights& weights, const std::string& key) {
    auto value = weights.integer(key);
    if (value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("invalid " + key);
    }
    return static_cast<int>(value);
}

void expect_matrix(Weights& weights, const std::string& name, int64_t columns, int64_t rows) {
    if (weights.dims(name) != std::vector<int64_t>{columns, rows}) {
        throw std::runtime_error("unexpected Qwen4 matrix dimensions for " + name);
    }
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

struct Mix {
    Vec hidden;
    Vec inject;
};

// Each stream has its own RMS normalization and gamma. The low-rank projection
// produces one gate per channel and, for block mixers, a residual weight per stream.
// A model without hyper-connections has one stream and no projection: the sublayer
// reads the normalized residual and its output is added back whole.
struct Mixer {
    Vec gamma;
    std::string down;
    std::string up;
    std::string inject;
    bool merged = false;
    bool plain = false;
    int width;
    int streams;
    int rank;
    float epsilon;

    Mixer(Weights& weights, const std::string& prefix, bool block, int width, int streams,
          int rank, float epsilon)
        : gamma(weights.tensor(prefix + "_norm.weight")),
          down(prefix + "_down.weight"), up(prefix + "_up.weight"),
          merged(block && weights.has(prefix + "_down_inject.weight")),
          width(width), streams(streams), rank(rank), epsilon(epsilon) {
        const int64_t channels = int64_t(width) * streams;
        if (gamma.size() != static_cast<size_t>(channels)) {
            throw std::runtime_error("unexpected norm width for " + prefix);
        }
        if (merged) {
            down = prefix + "_down_inject.weight";
        } else if (block) {
            inject = prefix + "_inject.weight";
            expect_matrix(weights, inject, channels, streams);
        }
        expect_matrix(weights, down, channels, int64_t(rank) + (merged ? streams : 0));
        expect_matrix(weights, up, rank, channels);
    }

    Mixer(Weights& weights, const std::string& norm, int width, float epsilon)
        : gamma(weights.tensor(norm)), plain(true), width(width), streams(1), rank(0), epsilon(epsilon) {
        if (gamma.size() != static_cast<size_t>(width)) {
            throw std::runtime_error("unexpected norm width for " + norm);
        }
    }

    Mix read(Weights& weights, const Vec& residual) const {
        Vec normalized(residual.size());
        for (int stream = 0; stream < streams; ++stream) {
            const size_t base = static_cast<size_t>(stream) * width;
            float squares = 0;
            for (int i = 0; i < width; ++i) {
                float value = residual[base + i];
                squares += value * value;
            }
            float scale = 1.0f / std::sqrt(squares / width + epsilon);
            for (int i = 0; i < width; ++i) {
                normalized[base + i] = residual[base + i] * scale * gamma[base + i];
            }
        }

        if (plain) return {std::move(normalized), Vec{1.0f}};

        const float mean = 1.0f / streams;
        Vec low = weights.mul(down, normalized);
        Vec scatter;
        if (merged) {
            scatter.assign(low.begin() + rank, low.end());
            low.resize(rank);
        } else if (!inject.empty()) {
            scatter = weights.mul(inject, normalized);
        }
        for (auto& value : scatter) {
            value = 2.0f * sigmoid(value * mean);
        }
        for (auto& value : low) {
            value *= mean;
            value *= sigmoid(value);
        }

        const Vec gate = weights.mul(up, low);
        Vec hidden(width, 0.0f);
        for (int stream = 0; stream < streams; ++stream) {
            const size_t base = static_cast<size_t>(stream) * width;
            for (int i = 0; i < width; ++i) {
                hidden[i] += normalized[base + i] * sigmoid(gate[base + i]);
            }
        }
        for (auto& value : hidden) {
            value *= mean;
        }
        return {std::move(hidden), std::move(scatter)};
    }
};

void combine(Vec& residual, const Vec& output, const Mix& mix) {
    if (output.size() != mix.hidden.size()) {
        throw std::runtime_error("unexpected Qwen4 block output width");
    }
    for (size_t stream = 0; stream < mix.inject.size(); ++stream) {
        float* dest = residual.data() + stream * output.size();
        for (size_t i = 0; i < output.size(); ++i) {
            dest[i] += mix.inject[stream] * output[i];
        }
    }
}

struct Layer {
    Mixer attention_mixer;
    Mixer ffn_mixer;
    bool is_recurrent;
    bool has_ple;
    RecurrentState recurrence;
    AttentionState kv;
    PleState ple_state;
};

} // namespace

struct Model::Impl {
    Weights& weights;
    int width;
    int streams;
    int context_length;
    int vocab;
    int position = 0;
    Mixer head;
    std::string output;
    std::vector<Layer> layers;

    static Mixer head_mixer(Weights& w, int width, int streams) {
        const float epsilon = w.number(w.key("attention.layer_norm_rms_epsilon"));
        if (!w.arch().hyper_connections) return Mixer(w, "output_norm.weight", width, epsilon);
        return Mixer(w, "output_hc", false, width, streams,
                     positive_integer(w, w.key("hyper_connection.low_rank")), epsilon);
    }

    explicit Impl(Weights& w)
        : weights(w),
          width(positive_integer(w, w.key("embedding_length"))),
          streams(w.arch().hyper_connections ? positive_integer(w, w.key("hyper_connection.count")) : 1),
          context_length(positive_integer(w, w.key("context_length"))),
          vocab(0),
          head(head_mixer(w, width, streams)),
          output(w.has("output.weight") ? "output.weight" : "token_embd.weight") {
        const auto embedding = w.dims("token_embd.weight");
        if (embedding.size() != 2 || embedding[0] != width || embedding[1] <= 0
            || embedding[1] > std::numeric_limits<int>::max()) {
            throw std::runtime_error("unexpected Qwen4 token embedding dimensions");
        }
        vocab = static_cast<int>(embedding[1]);
        expect_matrix(w, output, width, vocab);

        int n = positive_integer(w, w.key("block_count"));
        if (w.has(w.key("nextn_predict_layers"))) {
            auto drafts = w.integer(w.key("nextn_predict_layers"));
            if (drafts < 0 || drafts >= n) {
                throw std::runtime_error("invalid number of auxiliary prediction layers");
            }
            n -= static_cast<int>(drafts);
        }

        std::vector<int64_t> recurrent_layers;
        if (w.has(w.key("attention.recurrent_layers"))) {
            recurrent_layers = w.integers(w.key("attention.recurrent_layers"));
            if (recurrent_layers.size() < static_cast<size_t>(n)) {
                throw std::runtime_error("missing Qwen4 layer attention types");
            }
        } else {
            const int interval = w.has(w.key("full_attention_interval"))
                ? positive_integer(w, w.key("full_attention_interval")) : 4;
            for (int i = 0; i < n; ++i) {
                recurrent_layers.push_back((i + 1) % interval != 0);
            }
        }
        std::vector<int64_t> ple_layers;
        if (w.arch().ple) {
            ple_layers = w.integers(w.key("ple.layers"));
            if (ple_layers.size() > 1 || (!ple_layers.empty() && (ple_layers[0] < 0 || ple_layers[0] >= n))) {
                throw std::runtime_error("unsupported Qwen4 PLE layer configuration");
            }
        }

        layers.reserve(n);
        for (int i = 0; i < n; ++i) {
            const std::string block = "blk." + std::to_string(i) + ".";
            const bool hc = w.arch().hyper_connections;
            layers.push_back({
                hc ? Mixer(w, block + "hc_attn", true, width, streams, head.rank, head.epsilon)
                   : Mixer(w, block + "attn_norm.weight", width, head.epsilon),
                hc ? Mixer(w, block + "hc_ffn", true, width, streams, head.rank, head.epsilon)
                   : Mixer(w, block + "post_attention_norm.weight", width, head.epsilon),
                recurrent_layers[i] != 0, !ple_layers.empty() && ple_layers[0] == i,
                {}, {}, {}
            });
        }
    }

    // TINTERO_QWEN4_DUMP_DIR: the reference leaves there the states of its last token, one
    // <name>.f32 per state, for tools/loyal_parity.py to compare against another implementation.
    const char* dump_dir = std::getenv("TINTERO_QWEN4_DUMP_DIR");

    void dump(const std::string& name, const Vec& state) const {
        if (!dump_dir || !*dump_dir) return;
        std::ofstream out(std::string(dump_dir) + "/" + name + ".f32", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(state.data()),
                  static_cast<std::streamsize>(state.size() * sizeof(float)));
        if (!out) throw std::runtime_error("cannot write " + name + " to TINTERO_QWEN4_DUMP_DIR");
    }

    Vec step(int token, bool logits) {
        if (token < 0 || token >= vocab) {
            throw std::runtime_error("Qwen4 token ID outside vocabulary");
        }
        if (position >= context_length) {
            throw std::runtime_error("Qwen4 sequence exceeds model context length");
        }
        const Vec embed = weights.row("token_embd.weight", token);
        dump("embd", embed);
        Vec residual(static_cast<size_t>(streams) * width);
        for (int stream = 0; stream < streams; ++stream) {
            std::copy(embed.begin(), embed.end(), residual.data() + static_cast<size_t>(stream) * width);
        }

        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            Layer& layer = layers[i];
            if (layer.has_ple) {
                residual = ple(weights, i, residual, token, position, layer.ple_state);
            }
            const Mix mixer = layer.attention_mixer.read(weights, residual);
            const Vec attention_output = layer.is_recurrent
                ? recurrent(weights, i, mixer.hidden, layer.recurrence)
                : attention(weights, i, mixer.hidden, position, layer.kv);
            combine(residual, attention_output, mixer);

            const Mix ffn = layer.ffn_mixer.read(weights, residual);
            combine(residual, weights.arch().moe ? moe(weights, i, ffn.hidden)
                                                 : swiglu_ffn(weights, i, ffn.hidden), ffn);
            if (streams == 1) dump("blk." + std::to_string(i) + ".out", residual);
        }
        ++position;
        if (!logits) return {};
        const Vec normalized = head.read(weights, residual).hidden;
        dump("final_norm", normalized);
        return weights.mul(output, normalized);
    }
};

Model::Model(Weights& weights) : impl_(std::make_unique<Impl>(weights)) {}
Model::~Model() = default;
void Model::reset() {
    impl_->position = 0;
    for (auto& layer : impl_->layers) {
        layer.recurrence = {};
        layer.kv = {};
        layer.ple_state = {};
    }
}
Vec Model::step(int token, bool logits) { return impl_->step(token, logits); }

} // namespace qwen4
