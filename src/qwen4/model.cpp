#include "model.hpp"

#include "attention.hpp"
#include "moe.hpp"
#include "ple.hpp"
#include "recurrent.hpp"
#ifdef TINTERO_SYCL
#include "sycl/prompt_parallel.hpp"
#include <array>
#include <future>
#endif

#include <algorithm>
#include <bit>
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

    // The destination is separate mixer scratch, never the source residual.
    void normalize(const Vec& residual, float* __restrict normalized) const {
        auto apply = [&](size_t base, float squares) {
            const float scale = 1.0f / std::sqrt(squares / width + epsilon);
            for (int i = 0; i < width; ++i)
                normalized[base + i] = residual[base + i] * scale * gamma[base + i];
        };
#ifdef TINTERO_SYCL
        // Interleave independent RMS sums without reordering any stream.
        if (streams == 4 && width == 2048) {
            float squares[4]{};
            for (int i = 0; i < 2048; ++i) {
                for (int s = 0; s < 4; ++s) {
                    const float value = residual[s * 2048 + i];
                    squares[s] += value * value;
                }
            }
            for (int s = 0; s < 4; ++s) apply(s * 2048, squares[s]);
            return;
        }
#endif
        for (int stream = 0; stream < streams; ++stream) {
            const size_t base = static_cast<size_t>(stream) * width;
            float squares = 0;
            for (int i = 0; i < width; ++i) {
                const float value = residual[base + i];
                squares += value * value;
            }
            apply(base, squares);
        }
    }

#ifdef TINTERO_SYCL
    bool read_batch(Weights& weights, const std::vector<Vec>& residuals, Mix& result, bool keep_hidden,
                    Weights::PendingMix* pending = nullptr, std::span<float> input = {}) const {
        const size_t n = residuals.size(), channels = size_t(width) * streams;
        if (merged) {
            if (input.empty()) {
                input = weights.mixer_input(channels * n);
                tintero::intel::for_prompt_tokens(n, [&](size_t t) {
                    normalize(residuals[t], input.data() + t * channels);
                });
            } else if (input.size() != channels * n) {
                throw std::logic_error("Invalid prepared SYCL mixer input");
            }
            auto& output = keep_hidden ? result.inject : result.hidden;
            if (weights.mix_streams(down, up, input, width, n, output, keep_hidden, pending)) {
                if (keep_hidden) {
                    result.hidden.clear();
                    return true;
                }
                // All hidden vectors precede the per-stream injection factors.
                result.inject.assign(result.hidden.begin() + n * width, result.hidden.end());
                result.hidden.resize(n * width);
                return false;
            }
        }
        result.hidden.clear();
        result.inject.clear();
        for (const auto& residual : residuals) {
            auto mix = read(weights, residual);
            result.hidden.insert(result.hidden.end(), mix.hidden.begin(), mix.hidden.end());
            result.inject.insert(result.inject.end(), mix.inject.begin(), mix.inject.end());
        }
        return false;
    }
#endif

    void activate(Vec& low) const {
        const float mean = 1.0f / streams;
        for (auto& value : low) {
            value *= mean;
            value *= sigmoid(value);
        }
    }

    void fold(const float* normalized, const float* gate, float* hidden) const {
        for (int stream = 0; stream < streams; ++stream) {
            const size_t base = static_cast<size_t>(stream) * width;
            for (int i = 0; i < width; ++i)
                hidden[i] += normalized[base + i] * sigmoid(gate[base + i]);
        }
        const float mean = 1.0f / streams;
        for (int i = 0; i < width; ++i) hidden[i] *= mean;
    }

#ifdef TINTERO_SYCL
    // The target head only needs a hidden vector per verified row.
    // Share its two projections and keep the original stream order.
    bool read_head(Weights& weights, const std::vector<Vec>& residuals, Vec& hidden) const {
        const size_t n = residuals.size(), channels = size_t(width) * streams;
        if (plain || merged || !inject.empty() || n > Weights::draft_batch || streams != 4 || width != 2048)
            return false;
        Vec x(n * channels), low, gate;
        tintero::intel::for_prompt_tokens(n, [&](size_t i) {
            normalize(residuals[i], x.data() + i * channels);
        });
        if (!weights.mul_batch(down, x, low)) return false;
        activate(low);
        if (!weights.mul_batch(up, low, gate)) return false;
        hidden.assign(n * width, 0.0f);
        tintero::intel::for_prompt_tokens(n, [&](size_t i) {
            fold(x.data() + i * channels, gate.data() + i * channels, hidden.data() + i * width);
        });
        return true;
    }
#endif

    Mix read(Weights& weights, const Vec& residual) const {
#ifdef TINTERO_SYCL
        if (merged && !plain) {
            auto input = weights.mixer_input(residual.size());
            normalize(residual, input.data());
            Mix result;
            if (weights.mix_streams(down, up, input, width, 1, result.hidden)) {
                result.inject.assign(result.hidden.begin() + width, result.hidden.end());
                result.hidden.resize(width);
                return result;
            }
        }
#endif
        Vec normalized(residual.size());
        normalize(residual, normalized.data());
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
        activate(low);
        const Vec gate = weights.mul(up, low);
        Vec hidden(width, 0.0f);
        fold(normalized.data(), gate.data(), hidden.data());
        return {std::move(hidden), std::move(scatter)};
    }
};

template<class Output, class Factors>
void combine(Vec& residual, const Output& output, const Factors& factors) {
    if (output.size() * factors.size() != residual.size()) {
        throw std::runtime_error("unexpected Qwen4 block output width");
    }
    for (size_t stream = 0; stream < factors.size(); ++stream) {
        float* dest = residual.data() + stream * output.size();
        for (size_t i = 0; i < output.size(); ++i) {
            dest[i] += factors[stream] * output[i];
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

#ifdef TINTERO_SYCL
// The auxiliary layer takes the current token embedding and the previous
// target residual. Only consecutive proposals feed its own residual back.
struct Draft {
    int layer;
    Mixer attn, ffn, head;
    Vec enorm, hnorm;
    std::string projection;
    AttentionState kv;
    Vec previous;
    std::vector<std::array<Vec, Weights::verification_limit - 1>> target_pools;
    Weights::TargetTiles tiles;
    bool active = false;

    Draft(Weights& w, int index, const Mixer& target, const std::string& p)
        : layer(index),
          attn(w, p + "hc_attn", true, target.width, target.streams, target.rank, target.epsilon),
          ffn(w, p + "hc_ffn", true, target.width, target.streams, target.rank, target.epsilon),
          head(w, p + "nextn.hc_head", false, target.width, target.streams, target.rank, target.epsilon),
          enorm(w.tensor(p + "nextn.enorm.weight")), hnorm(w.tensor(p + "nextn.hnorm.weight")),
          projection(p + "nextn.eh_proj.weight"), previous(target.gamma.size()), target_pools(index) {
        if (head.streams != 4 || enorm.size() != size_t(head.width) || hnorm.size() != previous.size())
            throw std::runtime_error("Invalid four-stream SYCL MTP dimensions");
        expect_matrix(w, projection, 2LL * head.width, head.width);
    }

    void input(Weights& w, int token, const Vec& hidden, float* dst) const {
        const auto embedding = w.row("token_embd.weight", token);
        const size_t width = head.width;
        auto normalize = [&](const float* x, const float* gamma, float* y) {
            float energy = 0;
            for (size_t i = 0; i < width; ++i) energy += x[i] * x[i];
            const float scale = 1.0f / std::sqrt(energy / width + head.epsilon);
            for (size_t i = 0; i < width; ++i) y[i] = x[i] * scale * gamma[i];
        };
        normalize(embedding.data(), enorm.data(), dst);
        for (size_t i = 0; i < hidden.size(); i += width) {
            if (i) std::copy_n(dst, width, dst + 2 * i);
            normalize(hidden.data() + i, hnorm.data() + i, dst + 2 * i + width);
        }
    }

    // A prompt only needs this layer's KV history. Process all four
    // streams in the same projection, with one target residual of lag.
    void prime(Weights& w, std::span<const int> tokens, const std::vector<Vec>& residuals,
               bool seeded = false) {
        const size_t first_token = seeded ? 1 : 0;
        const size_t n = tokens.size() - first_token, channels = previous.size();
        // Four streams per input require a supported projection batch.
        // Replay three accepted inputs as two projections of eight and four.
        const size_t step = std::bit_floor(std::min(n, Weights::prompt_batch / head.streams));
        Vec inputs(2 * channels * step), projected;
        std::vector<Vec> rows(n);
        for (size_t start = 0; start < n; start += step) {
            const size_t count = std::min(step, n - start);
            inputs.resize(2 * channels * count);
            tintero::intel::for_prompt_tokens(count, [&](size_t i) {
                const size_t t = first_token + start + i;
                input(w, tokens[t], t ? residuals[t - 1] : previous, inputs.data() + 2 * channels * i);
            });
            if (!w.mul_batch(projection, inputs, projected)) throw std::runtime_error("SYCL MTP prompt projection");
            for (size_t i = 0; i < count; ++i) {
                const auto first = projected.begin() + i * channels;
                rows[start + i].assign(first, first + channels);
            }
        }
        Mix mixed;
        attn.read_batch(w, rows, mixed, false);
        prime_attention(w, layer, mixed.hidden, kv, n);
    }

    int advance(Weights& w, int token, const Vec& hidden, Vec& residual,
                const std::string& output = {}, const Weights::DraftVocabulary* draft = nullptr,
                float* tile_gap = nullptr) {
        Vec x(2 * hidden.size());
        input(w, token, hidden, x.data());
        if (!w.mul_batch(projection, x, residual)) throw std::runtime_error("SYCL MTP projection");
        auto mix = attn.read(w, residual);
        if (output.empty()) {
            prime_attention(w, layer, mix.hidden, kv, 1);
            return -1;
        }
        auto y = attention(w, layer, mix.hidden, kv.positions, kv);
        combine(residual, y, mix.inject);
        Vec inject, ff;
        if (ffn.merged) {
            auto normalized = w.mixer_input(residual.size());
            ffn.normalize(residual, normalized.data());
            ff = w.mix_moe(layer, ffn.down, ffn.up, normalized, ffn.width, inject);
        }
        if (ff.empty()) {
            mix = ffn.read(w, residual);
            ff = moe(w, layer, mix.hidden);
            inject = std::move(mix.inject);
        }
        combine(residual, ff, inject);
        return w.greedy(output, head.read(w, residual).hidden, draft, tile_gap);
    }
};
#endif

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
#ifdef TINTERO_SYCL
    PleState* ple_state = nullptr;
    std::unique_ptr<Draft> draft;
#endif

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
#ifdef TINTERO_SYCL
        if (!ple_layers.empty()) ple_state = &layers[ple_layers.front()].ple_state;
        if (w.mtp_enabled()) {
            if (!w.arch().moe || !w.arch().hyper_connections || !w.can_batch() ||
                w.integer(w.key("attention.key_length")) != 256)
                throw std::runtime_error("SYCL MTP requires a resident four-stream Qwen4 MoE with 256-wide attention");
            for (int i = 0; i < n; ++i) {
                if (!layers[i].is_recurrent) continue;
                const auto p = "blk." + std::to_string(i) + ".";
                if (!w.has(p + "attn_qkv_gate.weight") || !w.has(p + "ssm_beta_alpha.weight") ||
                    w.integer(w.key("ssm.state_size")) != 128 || w.integer(w.key("ssm.conv_kernel")) != 4)
                    throw std::runtime_error("SYCL MTP requires merged recurrent projections and four taps");
            }
            draft = std::make_unique<Draft>(w, n, head, "blk." + std::to_string(n) + ".");
        }
#endif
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

    Vec embed_token(int token) {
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

        return residual;
    }

    Vec advance(int token, bool read_head, bool drafted = false) {
        Vec residual = embed_token(token);
#ifdef TINTERO_SYCL
        // Start independent page reads while the GPU evaluates the earlier layers.
        if (ple_state && !drafted) prefetch_ple(weights, *ple_state, token);
#endif
        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            Layer& layer = layers[i];
            if (layer.has_ple) {
                residual = ple(weights, i, residual, token, position, layer.ple_state);
            }
#ifdef TINTERO_SYCL
            const auto& a = layer.attention_mixer;
            auto run_resident = [&] {
                if (!a.merged || !weights.can_batch() || (!layer.is_recurrent && !layer.kv.device)) return false;
                auto input = weights.mixer_input(residual.size());
                a.normalize(residual, input.data());
                Vec inject, output;
                Weights::PendingMix pending;
                if (layer.is_recurrent) {
                    output = weights.mix_recurrent(i, a.down, a.up, input, width, layer.recurrence, inject);
                } else {
                    if (!weights.mix_streams(a.down, a.up, input, width, 1, inject, true, &pending)) return false;
                    const Vec empty;
                    output = attention_batch(weights, i, Weights::PromptInput(empty, width), position, layer.kv, 1);
                }
                if (output.empty()) return false;
                combine(residual, output, pending.after_projection(inject));
                return true;
            };
            if (!run_resident())
#endif
            {
                const Mix mixer = layer.attention_mixer.read(weights, residual);
                const Vec attention_output = layer.is_recurrent
                    ? recurrent(weights, i, mixer.hidden, layer.recurrence)
                    : attention(weights, i, mixer.hidden, position, layer.kv);
                combine(residual, attention_output, mixer.inject);
            }

#ifdef TINTERO_SYCL
            const auto& f = layer.ffn_mixer;
            if (streams > 1 && f.merged && weights.arch().moe && weights.can_batch()) {
                auto normalized = weights.mixer_input(residual.size());
                f.normalize(residual, normalized.data());
                Vec inject;
                Vec output = weights.mix_moe(i, f.down, f.up, normalized, width, inject);
                if (!output.empty()) {
                    combine(residual, output, inject);
                    continue;
                }
            }
#endif
            const Mix ffn = layer.ffn_mixer.read(weights, residual);
            combine(residual, weights.arch().moe ? moe(weights, i, ffn.hidden)
                                                 : swiglu_ffn(weights, i, ffn.hidden), ffn.inject);
            if (streams == 1) dump("blk." + std::to_string(i) + ".out", residual);
        }
#ifdef TINTERO_SYCL
        if (draft && draft->active) {
            if (!drafted) {
                Vec ignored;
                draft->advance(weights, token, draft->previous, ignored);
            }
            draft->previous = residual;
        }
#endif
        ++position;
        if (!read_head) return {};
        const Vec normalized = head.read(weights, residual).hidden;
        dump("final_norm", normalized);
        return normalized;
    }
};

Model::Model(Weights& weights) : impl_(std::make_unique<Impl>(weights)) {}
Model::~Model() = default;
void Model::reset() {
    impl_->position = 0;
#ifdef TINTERO_SYCL
    stop_draft();
#endif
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
    return advance_batch(tokens, nullptr);
}

void Model::profile_sync() {
    impl_->weights.synchronize();
}

const Arch& Model::arch() const {
    return impl_->weights.arch();
}

size_t Model::host_layers() const {
    return impl_->weights.host_layers();
}

std::vector<std::string> Model::host_layer_list() const {
    return impl_->weights.host_layer_list();
}

size_t Model::host_calls() const {
    return impl_->weights.host_calls();
}

bool Model::allow_host_layers() const {
    return impl_->weights.allow_host_layers();
}

size_t Model::advance_batch(std::span<const int> tokens, std::vector<Vec>* verified) {
    if (tokens.empty()) return 0;
    // Use smaller kernels at the tail without padding KV or recurrent state.
    // Verification passes an exact candidate count, including three.
    const size_t n = verified ? tokens.size() : std::bit_floor(std::min(tokens.size(), Weights::prompt_batch));
    auto& m = *impl_;
    // Warm the cache and initialize layer state with a normal token first.
    if ((!verified && n < 4) || !m.position || !Weights::is_prompt_batch(n) || !m.weights.can_batch()) {
        if (verified) throw std::logic_error("SYCL verification requires a warmed batch");
        m.advance(tokens.front(), false);
        return 1;
    }
    if (size_t(m.context_length - m.position) < n)
        throw std::runtime_error("Qwen4 sequence exceeds model context length");
    // Reuse the packed mixer output across all layers of this chunk.
    Mix batch;
    std::vector<Vec> residuals(n);
    for (size_t t = 0; t < n; ++t) residuals[t] = m.embed_token(tokens[t]);
    const auto next_size = std::bit_floor(std::min(tokens.size() - n, Weights::prompt_batch));
    std::future<PleInputs> next_inputs;
    PleState* pending = nullptr;
    std::span<float> prepared;
    const size_t channels = size_t(m.width) * m.streams;
    // Cross-token dependencies are local to one layer. Keep each layer's
    // causal operations in token order, sharing its dense weights across n.
    for (int i = 0; i < static_cast<int>(m.layers.size()); ++i) {
        auto& layer = m.layers[i];
        if (layer.has_ple && !ple_batch(m.weights, i, residuals, tokens.first(n), m.position, layer.ple_state,
                                       verified != nullptr)) {
            if (verified) throw std::runtime_error("SYCL MTP requires batched PLE");
            for (size_t t = 0; t < n; ++t)
                residuals[t] = ple(m.weights, i, residuals[t], tokens[t], m.position + t, layer.ple_state);
        }
        // PLE hashes depend only on token history. Read the next chunk
        // while the remaining layers run, joining before the prompt can expire.
        if (layer.has_ple && next_size >= 16) {
            pending = &layer.ple_state;
            const auto next = tokens.subspan(n, next_size);
            next_inputs = std::async([&m, pending, next] {
                return prepare_ple(m.weights, *pending, next, true);
            });
        }
        auto apply = [&](const Mixer& mixer, const Mixer* next, auto project, auto single) {
            Weights::PendingMix pending_mix;
            const bool resident = mixer.read_batch(m.weights, residuals, batch, true,
                                                   verified ? &pending_mix : nullptr, prepared);
            prepared = {};
            Vec outputs = project(Weights::PromptInput(batch.hidden, resident ? n * m.width : 0));
            if (outputs.empty() && resident) m.weights.download_mixer(batch.hidden, n * m.width);
            const auto factors = pending_mix.after_projection(batch.inject);
            if (outputs.empty()) {
                // Scalar fallback updates the layer state in sequence order.
                for (size_t t = 0; t < n; ++t) {
                    const auto h = batch.hidden.begin() + t * m.width;
                    combine(residuals[t], single(Vec(h, h + m.width), t),
                            factors.subspan(t * m.streams, m.streams));
                }
                return;
            }
            // On short verification batches the same worker can normalize
            // the updated row for the next mixer in this parallel pass.
            if (verified && n <= Weights::draft_batch && next && next->merged)
                prepared = m.weights.mixer_input(n * channels);
            tintero::intel::for_prompt_tokens(n, [&](size_t t) {
                combine(residuals[t], std::span(outputs).subspan(t * m.width, m.width),
                        factors.subspan(t * m.streams, m.streams));
                if (!prepared.empty()) next->normalize(residuals[t], prepared.data() + t * channels);
            });
        };
        apply(layer.attention_mixer, &layer.ffn_mixer, [&](Weights::PromptInput x) {
            if (layer.is_recurrent)
                return recurrent_batch(m.weights, i, x, layer.recurrence, n, verified != nullptr);
            const auto pools = verified ? std::span<Vec>(m.draft->target_pools[i]).first(n - 1) : std::span<Vec>();
            return attention_batch(m.weights, i, x, m.position, layer.kv, n, pools);
        }, [&](const Vec& x, size_t t) {
            if (verified) throw std::runtime_error("SYCL MTP requires device attention and recurrence");
            return layer.is_recurrent ? recurrent(m.weights, i, x, layer.recurrence)
                                      : attention(m.weights, i, x, m.position + t, layer.kv);
        });
        // A PLE update changes the residual before the following mixer.
        const auto following = size_t(i) + 1;
        const Mixer* next = following < m.layers.size() && !m.layers[following].has_ple
            ? &m.layers[following].attention_mixer : nullptr;
        apply(layer.ffn_mixer, next,
              [&](Weights::PromptInput x) {
                  return m.weights.arch().moe ? m.weights.moe_batch(i, x, n)
                                              : m.weights.swiglu_ffn_batch(i, x, n);
              },
              [&](const Vec& x, size_t) {
                  return m.weights.arch().moe ? moe(m.weights, i, x)
                                              : swiglu_ffn(m.weights, i, x);
              });
    }
    if (pending) pending->prepared = next_inputs.get();
    if (verified) {
        *verified = std::move(residuals);
    } else if (m.draft && m.draft->active) {
        m.draft->prime(m.weights, tokens.first(n), residuals);
        m.draft->previous = std::move(residuals.back());
    }
    m.position += n;
    return n;
}

int Model::greedy_step(int token) {
    auto& d = impl_->draft;
    return impl_->weights.greedy(impl_->output, impl_->advance(token, true), nullptr, nullptr,
                                 d && d->active ? &d->tiles : nullptr);
}

void Model::start_draft() {
    if (!impl_->draft || impl_->position) throw std::logic_error("SYCL MTP must start before the prompt");
    auto& d = *impl_->draft;
    std::fill(d.previous.begin(), d.previous.end(), 0.0f);
    d.active = true;
}

void Model::stop_draft() {
    if (impl_->draft) {
        impl_->draft->active = false;
        impl_->draft->tiles = {};
        impl_->draft->kv = {};
    }
}

Model::Block Model::verified_step(int token, size_t draft_vocab, std::span<const int> continuation,
                                  std::span<const int> recent, size_t remaining) {
    auto& m = *impl_;
    const size_t n = continuation.empty() ? std::min(Weights::draft_batch, remaining) : continuation.size() + 1;
    if (!m.draft || !m.draft->active || m.draft->kv.positions != m.position ||
        n > remaining || (continuation.empty() && n < 4) ||
        !m.position || n > Weights::verification_limit || !Weights::is_prompt_batch(n) ||
        m.context_length - m.position < int(n))
        throw std::logic_error("Invalid SYCL MTP position");
    auto& d = *m.draft;
    auto& w = m.weights;
    std::array<int, Weights::verification_limit> storage{token};
    auto inputs = std::span(storage).first(n);
    auto prefetch = [&](size_t i) {
        if (m.ple_state) prefetch_ple(w, *m.ple_state, inputs[i], inputs.first(i));
    };
    Vec y;
    if (continuation.empty()) {
        const auto vocab = w.draft_vocabulary(m.output, draft_vocab, recent, d.tiles);
        auto propose = [&](size_t i, const Vec& hidden, Vec& residual, float* gap = nullptr) {
            prefetch(i);
            inputs[i + 1] = d.advance(w, inputs[i], hidden, residual, m.output, &vocab, gap);
        };
        float gap;
        propose(0, d.previous, y, &gap);
        // Adaptive gaps compare the best ID with the combined mass
        // of competitors. A weak proposal can have a negative gap.
        if (gap < (vocab.adaptive ? -0.5f : 3.5f))
            return {{w.greedy(m.output, m.advance(token, true, true), nullptr, nullptr, &d.tiles)}, 1, 0};
        if (gap < (vocab.adaptive ? 1.5f : 5.0f)) {
            inputs = inputs.first(2);
            prefetch(1);
        } else {
            // Only the seed has the correct preceding residual.
            Vec pool = d.kv.pool_sum, z;
            propose(1, y, z, &gap);
            if (gap < (vocab.adaptive ? 0.0f : 3.0f)) {
                inputs = inputs.first(2);
            } else if (vocab.adaptive && gap < 4.5f) {
                // Check two proposals when confidence in the second is
                // moderate. Leave the third for the next target state.
                inputs = inputs.first(3);
                prefetch(2);
            } else {
                const float second = gap;
                propose(2, z, y, &gap);
                // Do not pay for another target row when a late
                // proposal already loses to the competing mass.
                const float joint = gap + 0.5f * std::min(second, 18.0f);
                if (vocab.adaptive && gap < 0.0f) {
                    inputs = inputs.first(3);
                } else if (vocab.adaptive && n == 5 && joint >= 8.0f) {
                    propose(3, y, z, &gap);
                    if (gap < 0.0f) inputs = inputs.first(4);
                    else prefetch(4);
                } else {
                    inputs = inputs.first(4);
                    prefetch(3);
                }
            }
            d.kv.positions = m.position + 1;
            d.kv.pool_sum.swap(pool);
        }
    } else {
        std::copy(continuation.begin(), continuation.end(), inputs.begin() + 1);
        for (size_t i = 0; i < n; ++i) prefetch(i);
    }

    std::vector<Vec> residuals;
    advance_batch(inputs, &residuals);
    Vec folded;
    if (!m.head.read_head(w, residuals, folded)) {
        folded.reserve(inputs.size() * m.width);
        for (const auto& residual : residuals) {
            auto hidden = m.head.read(w, residual).hidden;
            folded.insert(folded.end(), hidden.begin(), hidden.end());
        }
    }
    Block result;
    w.greedy_batch(m.output, folded, std::span(result.ids).first(inputs.size()), d.tiles);
    size_t keep = 1;
    while (keep < inputs.size() && result.ids[keep - 1] == inputs[keep]) ++keep;
    d.tiles.last = keep - 1;
    const auto rejected = inputs.size() - keep;
    for (size_t i = 0; i < m.layers.size(); ++i) {
        auto& layer = m.layers[i];
        if (layer.has_ple) commit_ple(layer.ple_state, rejected);
        if (layer.is_recurrent) {
            commit_recurrent(layer.recurrence, keep);
        } else if (rejected) {
            layer.kv.positions -= int(rejected);
            if (layer.kv.pool_size) layer.kv.pool_sum.swap(d.target_pools[i][keep - 1]);
        }
    }
    m.position -= int(rejected);
    // Restore only accepted entries, using the true target states.
    // The draft already consumed its seed unless prompt lookup ran.
    const bool seeded = continuation.empty();
    const size_t replay = keep - size_t(seeded);
    if (Weights::is_prompt_batch(replay)) {
        d.prime(w, inputs.first(keep), residuals, seeded);
    } else {
        for (size_t i = seeded ? 1 : 0; i < keep; ++i)
            d.advance(w, inputs[i], i ? residuals[i - 1] : d.previous, y);
    }
    d.previous = std::move(residuals[keep - 1]);
    result.count = keep;
    result.offered = inputs.size() - 1;
    return result;
}
#endif

} // namespace qwen4
