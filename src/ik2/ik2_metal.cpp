// Inkling-2-Mini and Qwen4 on Apple Silicon, using libllama's graph and Metal kernels.
// Keep the token protocol used by serve/server.py's StrataEngine.
#include "ik2_metal_dispatch.h"
#include "ik2_draft_policy.h"

#include <ggml-metal.h>
#include <gguf.h>
#include <llama-cpp.h>
#ifdef TINTERO_METAL_DSPARK
#include <speculative.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr const char* usage =
    "usage: tintero --serve --model FIRST.gguf [--max-context 8192] [--chunk 128] [--threads N] [--cpu-moe]"
#ifdef TINTERO_METAL_DSPARK
    " [--lookup N | --dspark GGUF [--draft-max N] [--adaptive]]";
#else
    " [--lookup N]";
#endif

std::atomic_bool backend_error{false};

struct Options {
    std::string model;
    int context = 8192;
    int chunk = 128;
    int threads = 0;
    bool cpu_moe = false;
    int lookup = 0;
    std::string dspark;
    int draft_max = 0;
    bool adaptive = false;
};

template <typename Int = int>
Int integer(std::string_view text, std::string_view field, Int minimum = 0) {
    Int value = 0;
    if (!text.empty()) {
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        if (result.ec == std::errc{} && result.ptr == end && value >= minimum) return value;
    }
    throw std::runtime_error("invalid " + std::string(field));
}

float number(const std::string& text, const std::string& field) {
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (end != text.c_str() && end == text.c_str() + text.size() && std::isfinite(value)) return value;
    throw std::runtime_error("invalid " + field);
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool serve = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
#ifndef TINTERO_METAL_DSPARK
        if (flag == "--dspark" || flag == "--adaptive" || flag == "--draft-max")
            throw std::runtime_error("DSpark requires building with -DTINTERO_METAL_DSPARK=ON");
#endif
        if (flag == "--cpu-moe") {
            options.cpu_moe = true;
            continue;
        }
        if (flag == "--adaptive") {
            options.adaptive = true;
            continue;
        }
        if (flag == "--serve") {
            serve = true;
            continue;
        }
        if (flag != "--model" && flag != "--max-context" && flag != "--ctx" && flag != "--chunk" && flag != "--threads" &&
            flag != "--lookup" && flag != "--dspark" && flag != "--draft-max")
            throw std::runtime_error("unsupported Metal option: " + std::string(flag));
        if (++i == argc) throw std::runtime_error("missing value for " + std::string(flag));
        if (flag == "--model") options.model = argv[i];
        else if (flag == "--max-context" || flag == "--ctx") options.context = integer(argv[i], flag, 1);
        else if (flag == "--chunk") options.chunk = integer(argv[i], flag, 1);
        else if (flag == "--lookup") options.lookup = integer(argv[i], flag);
        else if (flag == "--dspark") options.dspark = argv[i];
        else if (flag == "--draft-max") options.draft_max = integer(argv[i], flag, 1);
        else if (flag == "--threads") options.threads = integer(argv[i], flag, 1);
    }
    if (options.adaptive && options.dspark.empty())
        throw std::runtime_error("--adaptive requires --dspark");
    if (options.draft_max && options.dspark.empty())
        throw std::runtime_error("--draft-max requires --dspark");
    if (!options.draft_max) options.draft_max = 3;
    if (!options.dspark.empty() && (options.lookup || options.draft_max > 7 ||
            options.draft_max + 1 >= std::min(options.chunk, options.context)))
        throw std::runtime_error("--dspark requires lookup off and 1-7 draft tokens with two slots to spare");
    // llama.cpp requires n_ubatch > n_keep_tail, which includes the seed token.
    if (options.lookup > 64 || (options.lookup && options.lookup + 1 >= std::min(options.chunk, options.context)))
        throw std::runtime_error("--lookup must be at most 64 and leave two slots in both chunk and context");
    if (!serve || options.model.empty()) throw std::runtime_error(usage);
    return options;
}

template <typename Visit>
void for_each_csv(std::string_view text, Visit visit) {
    for (;;) {
        const auto comma = text.find(',');
        visit(text.substr(0, comma));
        if (comma == std::string_view::npos) return;
        text.remove_prefix(comma + 1);
    }
}

struct Request {
    int max_new = 0;
    std::vector<llama_token> tokens, stops;
    float temperature = 0, top_p = 1, min_p = 0;
    float repeat = 1, frequency = 0, presence = 0;
    int top_k = 64, penalty_last_n = 64;
    uint32_t seed = LLAMA_DEFAULT_SEED;
};

llama_token token_id(std::string_view text, int vocab_size) {
    const auto token = integer<llama_token>(text, "token ID");
    if (token >= vocab_size) throw std::runtime_error("token ID is outside the model vocabulary");
    return token;
}

Request parse_request(const std::string& line, int context, int vocab_size) {
    std::istringstream in(line);
    std::string cmd, max_new;
    in >> cmd >> max_new;
    if (cmd == "GENI") throw std::runtime_error("the Metal backend currently accepts only text");
    if (cmd != "GEN") throw std::runtime_error("unknown engine command");
    Request request;
    request.max_new = integer(max_new, "max_tokens");
    std::string word;
    while (in >> word) {
        const auto equal = word.find('=');
        if (equal == std::string::npos) {
            for_each_csv(word, [&](auto text) { request.tokens.push_back(token_id(text, vocab_size)); });
            if (in >> word) throw std::runtime_error("unexpected field after prompt tokens");
            break;
        }
        const auto key = word.substr(0, equal);
        const auto value = word.substr(equal + 1);
        if (key == "temperature") request.temperature = number(value, key);
        else if (key == "top_p") request.top_p = number(value, key);
        else if (key == "min_p") request.min_p = number(value, key);
        else if (key == "top_k") request.top_k = integer(value, key);
        else if (key == "penalty_last_n") request.penalty_last_n = integer(value, key);
        else if (key == "penalty_repeat") request.repeat = number(value, key);
        else if (key == "penalty_freq") request.frequency = number(value, key);
        else if (key == "penalty_present") request.presence = number(value, key);
        else if (key == "seed") {
            const auto seed = integer<uint64_t>(value, key);
            request.seed = uint32_t(seed ^ (seed >> 32));
            if (request.seed == LLAMA_DEFAULT_SEED) --request.seed;
        } else if (key == "stop_token") {
            request.stops.push_back(token_id(value, vocab_size));
        }
    }
    if (request.tokens.empty()) throw std::runtime_error("an empty prompt");
    if (request.max_new > context || request.tokens.size() > size_t(context - request.max_new))
        throw std::runtime_error("the prompt and max_tokens pass the context (" + std::to_string(context) + ")");
    if (request.temperature < 0 || request.top_p < 0 || request.top_p > 1 ||
        request.min_p < 0 || request.min_p > 1 || request.repeat <= 0)
        throw std::runtime_error("invalid sampling parameters");
    return request;
}

llama_sampler_ptr make_sampler(const Request& request, int vocab_size) {
    llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    auto add = [&](llama_sampler* step) { llama_sampler_chain_add(sampler.get(), step); };
    if (request.penalty_last_n && (request.repeat != 1 || request.frequency != 0 || request.presence != 0)) {
        const int window = std::min(request.penalty_last_n, int(request.tokens.size()) + request.max_new);
        add(llama_sampler_init_penalties(vocab_size, window, request.repeat, request.frequency, request.presence));
        for (const auto token : std::span(request.tokens).last(std::min(size_t(window), request.tokens.size())))
            llama_sampler_accept(sampler.get(), token);
    }
    if (request.temperature > 0) {
        add(llama_sampler_init_top_k(request.top_k == 0 ? 64 : std::min(request.top_k, 64)));
        add(llama_sampler_init_temp(request.temperature));
        add(llama_sampler_init_top_p(request.top_p, 1));
        add(llama_sampler_init_min_p(request.min_p, 1));
        add(llama_sampler_init_dist(request.seed));
    } else {
        add(llama_sampler_init_greedy());
    }
    return sampler;
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool needs_qwen4_pre_override(const std::string& path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    if (!header) throw std::runtime_error("could not read GGUF: " + path);
    auto matches = [&](const char* key, std::string_view value) {
        const auto id = gguf_find_key(header.get(), key);
        return id >= 0 && gguf_get_kv_type(header.get(), id) == GGUF_TYPE_STRING &&
               gguf_get_val_str(header.get(), id) == value;
    };
    return matches("general.architecture", "qwen4exp") && matches("tokenizer.ggml.pre", "qwen4");
}

class Engine {
public:
    explicit Engine(const Options& options) : lookup_(options.lookup > 0), adaptive_(options.adaptive) {
        auto model_params = llama_model_default_params();
#ifdef TINTERO_TEST_LLAMA_CPU
        model_params.n_gpu_layers = 0;
#else
        const auto metal = ggml_backend_metal_reg();
        if (ggml_backend_reg_dev_count(metal) == 0)
            throw std::runtime_error("no Metal GPU available");
        ggml_backend_dev_t devices[] = {ggml_backend_reg_dev_get(metal, 0), nullptr};
        model_params.devices = devices;
        model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
        model_params.n_gpu_layers = -1;
#endif
        static const llama_model_tensor_buft_override experts[] = {
            {R"(^blk\.[0-9]+\.ffn_(gate_up|gate|up|down)_exps\.weight$)", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr},
        };
        if (options.cpu_moe) {
            model_params.tensor_buft_overrides = experts;
            model_params.use_extra_bufts = false;  // Keep experts mapped instead of repacking into RAM.
        }
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
        model_params.lazy_mode = LLAMA_LAZY_MODE_AUTO;
        // libllama v1.1.0 rejects the qwen4 pre-tokenizer name. Only the server
        // tokenizes text, using the original GGUF. The engine consumes IDs.
        static const llama_model_kv_override pre[] = {
            {LLAMA_KV_OVERRIDE_TYPE_STR, "tokenizer.ggml.pre", {.val_str = "qwen35"}}, {},
        };
        if (needs_qwen4_pre_override(options.model)) model_params.kv_overrides = pre;
        model_.reset(llama_model_load_from_file(options.model.c_str(), model_params));
        if (!model_) throw std::runtime_error("could not load GGUF: " + options.model);

        char arch[32]{};
        llama_model_meta_val_str(model_.get(), "general.architecture", arch, sizeof(arch));
        qwen4_ = std::string_view(arch) == "qwen4exp";
        if (!qwen4_ && std::string_view(arch) != "inkling2_loop" && std::string_view(arch) != "inkling2")
            throw std::runtime_error("expected an Inkling-2 or Qwen4 GGUF");
        if (qwen4_ && (options.lookup || !options.dspark.empty()))
            throw std::runtime_error("Metal drafting requires Inkling-2");
        if (options.cpu_moe && !qwen4_) throw std::runtime_error("--cpu-moe requires Qwen4");
        vocab_ = llama_model_get_vocab(model_.get());
        vocab_size_ = llama_vocab_n_tokens(vocab_);

        auto ctx_params = llama_context_default_params();
        ctx_params.n_ctx = options.context;
        ctx_params.n_batch = ctx_params.n_ubatch = std::min(options.chunk, options.context);
        // Size local attention caches to their window plus a batch. Global layers keep the full context.
        ctx_params.swa_full = false;
        ctx_params.n_rs_seq = options.dspark.empty() ? options.lookup : options.draft_max;
        if (options.threads) ctx_params.n_threads = ctx_params.n_threads_batch = options.threads;
        // Inkling attention adds a learned relative-position bias to the scores.
        ctx_params.flash_attn_type = qwen4_ ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx_.reset(llama_init_from_model(model_.get(), ctx_params));
        if (!ctx_) throw std::runtime_error("could not create a Metal inference context; try a smaller --max-context");
        draft_limit_ = llama_n_rs_seq(ctx_.get());
        if (draft_limit_ != int(ctx_params.n_rs_seq)) throw std::runtime_error("Metal drafting requires recurrent rollback support");
        memory_ = llama_get_memory(ctx_.get());
        context_ = int(std::min(uint32_t(options.context), llama_n_ctx_seq(ctx_.get())));
        chunk_ = std::min(ctx_params.n_batch, llama_n_batch(ctx_.get()));
#ifdef TINTERO_METAL_DSPARK
        if (!options.dspark.empty()) {
            dspark_batch_ = common_batch(ctx_.get());
            draft_model_.reset(llama_model_load_from_file(options.dspark.c_str(), model_params));
            if (!draft_model_ || llama_model_dflash_variant(draft_model_.get()) != LLAMA_DFLASH_VARIANT_DSPARK ||
                llama_model_n_embd(draft_model_.get()) != llama_model_n_embd(model_.get()) ||
                llama_vocab_n_tokens(llama_model_get_vocab(draft_model_.get())) != vocab_size_)
                throw std::runtime_error("expected an Inkling-2 DSpark GGUF");
            // The confidence heuristic reads rows 1..N after an unsampled anchor.
            char anchor[16]{};
            llama_model_meta_val_str(draft_model_.get(), "dflash.sample_from_anchor", anchor, sizeof(anchor));
            constexpr int32_t layers[] = {5, 23, 41, 48};
            if (std::string_view(anchor) != "false" ||
                llama_model_target_layer_ids_n(draft_model_.get()) != std::size(layers) ||
                !std::equal(std::begin(layers), std::end(layers), llama_model_target_layer_ids(draft_model_.get())))
                throw std::runtime_error("incompatible Inkling-2-Mini DSpark feature layout");
            auto params = llama_context_default_params();
            params.ctx_other = ctx_.get();
            params.n_ctx = context_;
            params.n_batch = params.n_ubatch = chunk_;
            params.n_outputs_max = params.n_outputs_max_per_seq = options.draft_max + 1;
            draft_ctx_.reset(llama_init_from_model(draft_model_.get(), params));
            if (!draft_ctx_) throw std::runtime_error("could not initialize DSpark context");
            common_params_speculative config;
            config.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK};
            config.draft.ctx_tgt = ctx_.get();
            config.draft.ctx_dft = draft_ctx_.get();
            config.draft.n_max = options.draft_max;
            config.draft.mparams.path = options.dspark;
            spec_.reset(common_speculative_init(config, 1));
            if (!spec_) throw std::runtime_error("could not initialize DSpark drafter");
        }
#endif
        if (options.dspark.empty()) batch_.reset(llama_batch_ext_init(ctx_.get()));
        history_.reserve(context_);
    }

    void ready() const {
        const char* identity = qwen4_ ? "engine=qwen4-metal engine_kind=qwen4 model=Qwen4"
                                      : "engine=ik2-metal engine_kind=ik2 model=Inkling-2";
#ifdef TINTERO_TEST_LLAMA_CPU
        constexpr auto backend = "cpu";
        constexpr int gpus = 0;
#else
        constexpr auto backend = "metal";
        constexpr int gpus = 1;
#endif
        std::printf("INFO %s backend=%s kv=f16 ctx=%d gpus=%d cache_slots=1\n"
                    "READY %d stop\n", identity, backend, context_, gpus, context_);
        std::fflush(stdout);
    }

    void respond(const std::string& line, const std::atomic_bool& stop) {
        try {
            generate(parse_request(line, context_, vocab_size_), stop);
        } catch (const std::exception& error) {
            std::printf("ERR %s\nDONE 0 0 0 0 cancel 0 0 0\n", error.what());
            std::fflush(stdout);
        }
    }

private:
    void clear_history() {
        llama_memory_clear(memory_, false);
#ifdef TINTERO_METAL_DSPARK
        if (draft_ctx_) llama_memory_clear(llama_get_memory(draft_ctx_.get()), false);
#endif
        history_.clear();
        logits_row_ = -1;
    }

    void discard_pending(int pending) {
        const auto pos = llama_pos(history_.size() - pending);
        bool ok = llama_memory_seq_rm(memory_, 0, pos, -1);
#ifdef TINTERO_METAL_DSPARK
        if (spec_) {
            ok = ok && llama_memory_seq_rm(llama_get_memory(draft_ctx_.get()), 0, pos, -1);
            // DSpark indexes its feature ring by absolute position. The next
            // draft reads pos - 1, and new injections overwrite discarded rows.
            if (ok) common_speculative_accept(spec_.get(), 0, logits_row_);
        }
#endif
        if (!ok) {
            clear_history();
            throw std::runtime_error("Metal draft rollback failed");
        }
        history_.resize(pos);
        // Keep logits_row_ at the last verified input. On an exact repeat,
        // row -1 would sample the discarded tail of the verification batch.
    }

    llama_batch_ext* prepare_batch(std::span<const llama_token> tokens, bool verify) {
#ifdef TINTERO_METAL_DSPARK
        if (spec_) {
            dspark_batch_.clear();
            for (size_t i = 0; i < tokens.size(); ++i)
                dspark_batch_.add(tokens[i], llama_pos(history_.size() + i), 0, verify || i + 1 == tokens.size());
            return dspark_batch_.get();
        }
#endif
        llama_batch_ext_clear(batch_.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto pos = llama_pos(history_.size() + i);
            const auto idx = llama_batch_ext_add_token(batch_.get(), 0, tokens[i]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch_.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch_.get(), idx, verify || i + 1 == tokens.size()))
                throw std::runtime_error("could not prepare a batch for Metal");
        }
        return batch_.get();
    }

    bool evaluate(std::span<const llama_token> tokens, bool verify = false) {
        const auto status = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, prepare_batch(tokens, verify));
        llama_synchronize(ctx_.get());
        bool ok = status == 0;
#ifdef TINTERO_METAL_DSPARK
        if (ok && spec_) ok = common_speculative_process(spec_.get(), dspark_batch_);
#endif
        if (!ok || backend_error.load()) {
            std::fprintf(stderr, "tintero Metal: inference failed (libllama status %d)\n", status);
            return false;
        }
        logits_row_ = verify ? 0 : -1;
        history_.insert(history_.end(), tokens.begin(), tokens.end());
        return true;
    }

    // Match the last three inputs plus the new token. Search only the prompt:
    // repeated fragments in newly generated code often have different continuations.
    void propose(std::span<const llama_token> prompt, std::vector<llama_token>& batch, int limit) const {
        constexpr size_t prefix = 3;
        if (limit <= 0 || prompt.size() < prefix + 2) return;
        const auto suffix = history_.end() - prefix;
        for (size_t end = prompt.size() - 1; end > prefix; --end) {
            if (prompt[end - 1] != batch.front() ||
                !std::equal(suffix, history_.end(), prompt.begin() + (end - 1 - prefix))) continue;
            const auto draft = prompt.subspan(end, std::min<size_t>(limit, prompt.size() - end));
            batch.insert(batch.end(), draft.begin(), draft.end());
            return;
        }
    }

#ifdef TINTERO_METAL_DSPARK
    void predict(std::vector<llama_token>& batch, int limit) {
        // llama.cpp builds the full noise block even for a shorter output limit.
        if (history_.size() + draft_limit_ + 1 > size_t(context_)) return;
        llama_tokens draft;
        const auto pos = llama_pos(history_.size());
        common_speculative_get_draft_params(spec_.get(), 0) = {
            .drafting = true, .n_max = limit, .pos0 = pos, .id_last = batch.front(),
            .prompt = &history_, .result = &draft,
        };
        common_speculative_draft(spec_.get());
        // Remove the noise block before injecting the verified target features.
        if (!llama_memory_seq_rm(llama_get_memory(draft_ctx_.get()), 0, pos, -1)) {
            clear_history();
            throw std::runtime_error("DSpark could not discard draft state");
        }
        // Inkling's DSpark has no confidence head. Use the top-10 logits from
        // the backend sampler, skipping row zero (the anchor), to trim uncertain tails.
        for (size_t i = 0; i < draft.size(); ++i) {
            const auto row = int(i + 1);
            const auto count = llama_get_sampled_logits_count_ith(draft_ctx_.get(), row);
            if (count > 1) {
                const float* logits = llama_get_sampled_logits_ith(draft_ctx_.get(), row);
                const float best = *std::max_element(logits, logits + count);
                float sum = 0;
                for (uint32_t j = 0; j < count; ++j) sum += std::exp(logits[j] - best);
                if (1.0f / sum < 0.65f) break;
            }
            batch.push_back(draft[i]);
        }
    }
#endif

    void generate(const Request& request, const std::atomic_bool& stop) {
        const std::span<const llama_token> prompt(request.tokens);
        // The recurrent short-conv state cannot rewind to an arbitrary prefix.
        if (history_.size() > prompt.size() || !std::equal(history_.begin(), history_.end(), prompt.begin()))
            clear_history();
        const auto reused = history_.size();
        const auto prefill_start = Clock::now();
        bool healthy = true;
        while (history_.size() < prompt.size() && !stop.load()) {
            const auto pos = history_.size();
            healthy = evaluate(prompt.subspan(pos, std::min(size_t(chunk_), prompt.size() - pos)));
            if (!healthy) break;
            const auto ms = elapsed_ms(prefill_start);
            std::printf("PP %zu %zu %.3f %.2f %zu\n", history_.size(), prompt.size(), ms,
                        1000.0 * (history_.size() - reused) / std::max(ms, 0.001), reused);
            std::fflush(stdout);
        }

        const auto prefill_ms = elapsed_ms(prefill_start);
        const auto decode_start = Clock::now();
        const char* finish = "length";
        int generated = 0, accepted = 0, offered = 0;
        int pending = 0;
        DraftPolicy policy;
        if (healthy && request.max_new && !stop.load()) {
#ifdef TINTERO_METAL_DSPARK
            if (spec_) common_speculative_begin(spec_.get(), 0, history_);
#endif
            auto sampler = make_sampler(request, vocab_size_);
            std::vector<llama_token> batch;
            batch.reserve(draft_limit_ + 1);
            int cooldown = 0;
            while (generated < request.max_new && !stop.load()) {
                const auto token = llama_sampler_sample(sampler.get(), ctx_.get(), logits_row_);
                ++generated;
                std::printf("T %d\n", token);
                std::fflush(stdout);
                if (llama_vocab_is_eog(vocab_, token) ||
                    std::find(request.stops.begin(), request.stops.end(), token) != request.stops.end()) {
                    finish = "stop";
                    break;
                }
                if (generated == request.max_new || stop.load()) break;
                if (pending) {
                    const auto pos = history_.size() - pending;
                    if (token == history_[pos]) {
                        ++accepted;
                        --pending;
                        ++logits_row_;
#ifdef TINTERO_METAL_DSPARK
                        if (!pending && spec_) {
                            common_speculative_accept(spec_.get(), 0, logits_row_);
                            if (adaptive_) policy.observe(logits_row_);
                        }
#endif
                        continue;
                    }
                    discard_pending(pending);
                    if (adaptive_) policy.observe(logits_row_);
                    if (lookup_ && logits_row_ < 2) cooldown = 8;
                    pending = 0;
                }
                batch.assign(1, token);
                if (cooldown > 0) --cooldown;
                else if (draft_limit_ && request.temperature == 0) {
                    const int limit = std::min(draft_limit_, request.max_new - generated - 1);
                    if (lookup_) propose(prompt, batch, limit);
#ifdef TINTERO_METAL_DSPARK
                    else if (limit > 0 && (!adaptive_ || !policy.skip())) {
                        predict(batch, limit);
                        if (adaptive_ && batch.size() == 1) policy.observe(0);
                    }
#endif
                }
                pending = int(batch.size()) - 1;
                offered += pending;
                healthy = evaluate(batch, pending > 0);
                if (!healthy) break;
            }
        }
        if (!healthy || (draft_limit_ && stop.load())) clear_history();
        else if (pending) discard_pending(pending);
        if (adaptive_ && policy.skipped())
            std::fprintf(stderr, "DSpark skipped %d draft calls in this request\n", policy.skipped());
        if (!healthy)
            std::puts("END a GPU's state is unknown after this request (Metal inference failed) - the engine ends (exit 3)");
        std::printf("DONE %d %zu %.3f %.3f %s %d %d %zu\n", generated, prompt.size(), prefill_ms,
                    elapsed_ms(decode_start), !healthy || stop.load() ? "cancel" : finish, accepted, offered, reused);
        std::fflush(stdout);
        if (!healthy) std::_Exit(3);  // the server starts a fresh GPU context on the next request
    }

    bool qwen4_ = false;
    bool lookup_, adaptive_;
    llama_model_ptr model_;
    llama_context_ptr ctx_;
    llama_batch_ext_ptr batch_;
#ifdef TINTERO_METAL_DSPARK
    common_batch dspark_batch_;
    llama_model_ptr draft_model_;
    llama_context_ptr draft_ctx_;
    common_speculative_ptr spec_;
#endif
    int logits_row_ = -1;
    llama_memory_t memory_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    int context_ = 0, chunk_ = 0, vocab_size_ = 0, draft_limit_ = 0;
    std::vector<llama_token> history_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts(usage);
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        llama_backend_init();
        {
            Engine engine(options);
            // Metal command-buffer failures during synchronization are reported only through the logger.
            llama_log_set([](ggml_log_level level, const char* text, void*) {
                if (level == GGML_LOG_LEVEL_ERROR) backend_error.store(true);
                std::fputs(text, stderr);
            }, nullptr);
            ik2_metal::serve(engine, std::cin);
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "tintero Metal: %s\n", error.what());
        return 1;
    }
}
