#include "model.hpp"

#include "attention.hpp"
#include "moe.hpp"
#include "ple.hpp"
#include "recurrent.hpp"
#ifdef TINTERO_SYCL
#include "sycl/prompt_parallel.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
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
struct Mixer {
    Vec gamma;
    std::string down;
    std::string up;
    std::string inject;
    bool merged;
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

    void normalize(const Vec& residual, float* normalized) const {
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
    }

#ifdef TINTERO_SYCL
    std::vector<Mix> read_batch(Weights& weights, const std::vector<Vec>& residuals,
                                Vec& input, Vec& packed) const {
        std::vector<Mix> mixes(residuals.size());
        const size_t channels = size_t(width) * streams;
        input.resize(channels * residuals.size());
        tintero::intel::for_prompt_tokens(residuals.size(), [&](size_t t) {
            normalize(residuals[t], input.data() + t * channels);
        });
        if (merged && weights.mix_streams(down, up, input, width, residuals.size(), packed)) {
            auto it = packed.begin();
            for (auto& mix : mixes) {
                mix.hidden.assign(it, it + width);
                it += width;
                mix.inject.assign(it, it + streams);
                it += streams;
            }
        } else {
            for (size_t t = 0; t < residuals.size(); ++t) mixes[t] = read(weights, residuals[t]);
        }
        return mixes;
    }
#endif

    Mix read(Weights& weights, const Vec& residual) const {
        Vec normalized(residual.size());
        normalize(residual, normalized.data());
#ifdef TINTERO_SYCL
        Mix result;
        if (merged && weights.mix_streams(down, up, normalized, width, 1, result.hidden)) {
            result.inject.assign(result.hidden.begin() + width, result.hidden.end());
            result.hidden.resize(width);
            return result;
        }
#endif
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

template<class Output>
void combine(Vec& residual, const Output& output, const Mix& mix) {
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

    explicit Impl(Weights& w)
        : weights(w),
          width(positive_integer(w, "qwen4exp.embedding_length")),
          streams(positive_integer(w, "qwen4exp.hyper_connection.count")),
          context_length(positive_integer(w, "qwen4exp.context_length")),
          vocab(0),
          head(w, "output_hc", false, width, streams,
               positive_integer(w, "qwen4exp.hyper_connection.low_rank"),
               w.number("qwen4exp.attention.layer_norm_rms_epsilon")),
          output(w.has("output.weight") ? "output.weight" : "token_embd.weight") {
        const auto embedding = w.dims("token_embd.weight");
        if (embedding.size() != 2 || embedding[0] != width || embedding[1] <= 0
            || embedding[1] > std::numeric_limits<int>::max()) {
            throw std::runtime_error("unexpected Qwen4 token embedding dimensions");
        }
        vocab = static_cast<int>(embedding[1]);
        expect_matrix(w, output, width, vocab);

        int n = positive_integer(w, "qwen4exp.block_count");
        if (w.has("qwen4exp.nextn_predict_layers")) {
            auto drafts = w.integer("qwen4exp.nextn_predict_layers");
            if (drafts < 0 || drafts >= n) {
                throw std::runtime_error("invalid number of auxiliary prediction layers");
            }
            n -= static_cast<int>(drafts);
        }

        std::vector<int64_t> recurrent_layers;
        if (w.has("qwen4exp.attention.recurrent_layers")) {
            recurrent_layers = w.integers("qwen4exp.attention.recurrent_layers");
            if (recurrent_layers.size() < static_cast<size_t>(n)) {
                throw std::runtime_error("missing Qwen4 layer attention types");
            }
        } else {
            const int interval = w.has("qwen4exp.full_attention_interval")
                ? positive_integer(w, "qwen4exp.full_attention_interval") : 4;
            for (int i = 0; i < n; ++i) {
                recurrent_layers.push_back((i + 1) % interval != 0);
            }
        }
        std::vector<int64_t> ple_layers;
        if (w.has("qwen4exp.ple.layers")) {
            ple_layers = w.integers("qwen4exp.ple.layers");
            if (ple_layers.size() > 1 || (!ple_layers.empty() && (ple_layers[0] < 0 || ple_layers[0] >= n))) {
                throw std::runtime_error("unsupported Qwen4 PLE layer configuration");
            }
        }

        layers.reserve(n);
        for (int i = 0; i < n; ++i) {
            const std::string prefix = "blk." + std::to_string(i) + ".hc_";
            layers.push_back({
                Mixer(w, prefix + "attn", true, width, streams, head.rank, head.epsilon),
                Mixer(w, prefix + "ffn", true, width, streams, head.rank, head.epsilon),
                recurrent_layers[i] != 0, !ple_layers.empty() && ple_layers[0] == i,
                {}, {}, {}
            });
        }
    }

    Vec embed_token(int token) {
        if (token < 0 || token >= vocab) {
            throw std::runtime_error("Qwen4 token ID outside vocabulary");
        }
        if (position >= context_length) {
            throw std::runtime_error("Qwen4 sequence exceeds model context length");
        }
        const Vec embed = weights.row("token_embd.weight", token);
        Vec residual(static_cast<size_t>(streams) * width);
        for (int stream = 0; stream < streams; ++stream) {
            std::copy(embed.begin(), embed.end(), residual.data() + static_cast<size_t>(stream) * width);
        }

        return residual;
    }

    Vec advance(int token, bool read_head) {
        Vec residual = embed_token(token);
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
            combine(residual, moe(weights, i, ffn.hidden), ffn);
        }
        ++position;
        return read_head ? head.read(weights, residual).hidden : Vec{};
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
Vec Model::step(int token, bool logits) {
    auto hidden = impl_->advance(token, logits);
    return logits ? impl_->weights.mul(impl_->output, hidden) : Vec{};
}
#ifdef TINTERO_SYCL
size_t Model::prefill(std::span<const int> tokens) {
    if (tokens.empty()) return 0;
    // Use smaller kernels at the tail without padding KV or recurrent state.
    const size_t n = std::bit_floor(std::min(tokens.size(), Weights::prompt_batch));
    auto& m = *impl_;
    // Warm the cache and initialize layer state with a normal token first.
    if (!m.position || !Weights::is_prompt_batch(n) || !m.weights.can_batch()) {
        m.advance(tokens.front(), false);
        return 1;
    }
    if (size_t(m.context_length - m.position) < n)
        throw std::runtime_error("Qwen4 sequence exceeds model context length");
    // Reuse the two mixer buffers across all layers of this prompt chunk.
    Vec normalized, packed;
    std::vector<Vec> residuals(n);
    for (size_t t = 0; t < n; ++t) residuals[t] = m.embed_token(tokens[t]);
    // Cross-token dependencies are local to one layer. Keep each layer's
    // causal operations in token order, sharing its dense weights across n.
    for (int i = 0; i < static_cast<int>(m.layers.size()); ++i) {
        auto& layer = m.layers[i];
        if (layer.has_ple && !ple_batch(m.weights, i, residuals, tokens.first(n), m.position, layer.ple_state)) {
            for (size_t t = 0; t < n; ++t)
                residuals[t] = ple(m.weights, i, residuals[t], tokens[t], m.position + t, layer.ple_state);
        }
        auto mixes = layer.attention_mixer.read_batch(m.weights, residuals, normalized, packed);
        auto apply = [&](const std::vector<Mix>& batch, auto project, auto single) {
            Vec input;
            input.reserve(n * m.width);
            for (const auto& mix : batch) input.insert(input.end(), mix.hidden.begin(), mix.hidden.end());
            Vec outputs = project(input);
            for (size_t t = 0; t < n; ++t) {
                if (outputs.empty()) {
                    combine(residuals[t], single(batch[t].hidden, t), batch[t]);
                } else {
                    combine(residuals[t], std::span(outputs).subspan(t * m.width, m.width), batch[t]);
                }
            }
        };
        apply(mixes, [&](const Vec& x) {
            return layer.is_recurrent ? recurrent_batch(m.weights, i, x, layer.recurrence, n)
                                      : attention_batch(m.weights, i, x, m.position, layer.kv, n);
        }, [&](const Vec& x, size_t t) {
            return layer.is_recurrent ? recurrent(m.weights, i, x, layer.recurrence)
                                      : attention(m.weights, i, x, m.position + t, layer.kv);
        });
        apply(layer.ffn_mixer.read_batch(m.weights, residuals, normalized, packed),
              [&](const Vec& x) { return moe_batch(m.weights, i, x, n); },
              [&](const Vec& x, size_t) { return moe(m.weights, i, x); });
    }
    m.position += n;
    return n;
}

int Model::greedy_step(int token) {
    return impl_->weights.greedy(impl_->output, impl_->advance(token, true));
}
#endif

} // namespace qwen4
