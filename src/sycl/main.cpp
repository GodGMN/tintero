#include "qwen4/model.hpp"
#include "sycl/prompt_lookup.hpp"
#include "sycl/prompt_parallel.hpp"
#include "sycl/score_engine.hpp"
#include "systemone/score_session.hpp"
#include "ik2/ik2_metal_dispatch.h"
#include "ik2/ik2_sampler.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;

int integer(std::string_view text) {
    int value;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("Invalid integer: " + std::string(text));
    return value;
}

std::vector<int> tokens(std::string_view csv) {
    std::vector<int> ids;
    for (;;) {
        const auto comma = csv.find(',');
        ids.push_back(integer(csv.substr(0, comma)));
        if (comma == csv.npos) return ids;
        csv.remove_prefix(comma + 1);
    }
}

struct Request {
    int limit = 1;
    std::vector<int> prompt, stops;
    ik2::engine::SampleCfg sampling;
    std::mt19937_64 rng{std::random_device{}()};
};

struct Session {
    qwen4::Model model;
    int context, eos;
    int vocab;
    bool gpu, mtp;
    bool decision;
    std::optional<size_t> draft_vocab;

    Session(qwen4::Weights& weights, int ctx, int eos_limit, bool gpu_enabled,
            bool mtp_enabled, bool decision_enabled, std::optional<size_t> draft)
        : model(weights), context(ctx), eos(eos_limit),
          vocab(static_cast<int>(weights.dims("token_embd.weight").at(1))),
          gpu(gpu_enabled), mtp(mtp_enabled), decision(decision_enabled),
          draft_vocab(draft) {}

    void ready() const {
        std::cout << "INFO engine=qwen4-sycl engine_kind=qwen4 model=Qwen4";
        if (model.arch().name == "qwen35") {
            std::string layers;
            for (const auto& name : model.host_layer_list()) {
                if (!layers.empty()) layers += ',';
                layers += name;
            }
            if (layers.empty()) layers = "none";
            std::cout << " arch=" << model.arch().name
                      << " host_layers=" << model.host_layers()
                      << " host_layer_list=" << layers
                      << " allow_host_layers=" << int(model.allow_host_layers());
        }
        std::cout << " gpus=" << int(gpu)
                  << " cache_slots=1 active_slots=1 image_input=off dflash=0 mtp=" << int(mtp)
                  << " ablate=0 live_lora=0 ctx="
                  << context;
        if (decision) {
            constexpr systemone::ScoreLimits limits{};
            std::cout << " decision=1 score_v=2 score_max_rows=" << limits.max_rows
                      << " score_max_slots=" << limits.max_slots
                      << " score_max_candidates=" << limits.max_candidates;
        }
        std::cout << "\nREADY " << context << " stop" << std::endl;
    }

    void generate(Request& req, const std::atomic_bool& stop, bool stream) {
        if (req.limit < 1 || req.prompt.empty() || req.prompt.size() > size_t(context) ||
            req.limit > context - int(req.prompt.size()) + 1)
            throw std::invalid_argument("Invalid prompt or generation length for context");
        std::ofstream dump;
        if (!stream) {
            if (const char* path = std::getenv("TINTERO_QWEN4_DUMP_LOGITS"); path && *path) {
                dump.exceptions(std::ios::badbit | std::ios::failbit);
                dump.open(path, std::ios::binary);
            }
        }
        model.reset();
        ik2::engine::PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        auto start = Clock::now();
        qwen4::Vec logits;
        const bool greedy = req.sampling.temp <= 0 && !req.sampling.penalizes() && !dump.is_open();
        bool drafting = mtp && greedy && req.limit >= 5 && !std::getenv("TINTERO_QWEN4_DUMP_DIR");
        if (drafting) model.start_draft();
        int id = -1;
        auto predict = [&](int token) {
            if (greedy) id = model.greedy_step(token);
            else logits = model.step(token);
        };
        auto progress = start;
        for (size_t i = 0; i < req.prompt.size() && !stop;) {
            if (i + 1 == req.prompt.size()) predict(req.prompt[i++]);
            else i += model.prefill(std::span(req.prompt).subspan(i, req.prompt.size() - i - 1));
            if (stream && Clock::now() - progress >= std::chrono::seconds(2)) {
                progress = Clock::now();
                const double ms = std::chrono::duration<double, std::milli>(progress - start).count();
                std::cout << "PP " << i << ' ' << req.prompt.size() << ' ' << ms << ' '
                          << i * 1000 / ms << " 0" << std::endl;
            }
        }
        auto prefilled = Clock::now();
        std::vector<int> out;
        const char* reason = "length";
        qwen4::Model::Block block;
        size_t next = 0, accepted = 0, offered = 0;
        tintero::intel::PromptLookup lookup;
        size_t draft_hits = 0, draft_checks = 0;
        for (int i = 0; i < req.limit && !stop; ++i) {
            if (i && drafting && next == block.count) {
                // A verification costs about two direct steps on the B50.
                // Leave low-acceptance requests on the direct path after warm-up.
                if (req.limit - i < 4 || (draft_checks >= 36 && draft_hits * 15 < 4 * draft_checks)) {
                    model.stop_draft();
                    drafting = false;
                } else {
                    const auto suffix = lookup.propose(req.prompt, out, req.limit - i);
                    // A fixed --mtp-vocab always selects the first N rows.
                    // Automatic proposals can also use recent prompt and output IDs.
                    std::array<int, 256> history;
                    size_t recent = 0;
                    if (!draft_vocab && suffix.empty()) {
                        const size_t generated = std::min(history.size(), out.size());
                        const size_t prompt = std::min(history.size() - generated, req.prompt.size());
                        std::copy_n(req.prompt.end() - prompt, prompt, history.begin());
                        std::copy_n(out.end() - generated, generated, history.begin() + prompt);
                        recent = prompt + generated;
                    }
                    block = model.verified_step(out.back(), draft_vocab.value_or(32768), suffix,
                                                std::span(history).first(recent), req.limit - i);
                    if (suffix.empty()) {
                        draft_checks += block.offered;
                        draft_hits += block.count - 1;
                    } else {
                        lookup.commit(block);
                    }
                    offered += block.offered;
                    next = 0;
                }
            }
            if (i && !drafting) predict(out.back());
            if (stop) break;
            if (i && drafting) {
                id = block.ids[next++];
                // The last ID is the target's correction or bonus token.
                if (next < block.count) ++accepted;
            }
            if (!greedy) {
                if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
                    throw std::runtime_error("Invalid Qwen4 logits");
                if (dump.is_open()) dump.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
                auto candidates = ik2::engine::logit_candidates(logits.data(), int(logits.size()), req.sampling, history);
                id = ik2::engine::pick_weighted(candidates, req.sampling, req.rng);
            }
            out.push_back(id);
            if (stream) std::cout << "T " << id << std::endl;
            if (std::find(req.stops.begin(), req.stops.end(), id) != req.stops.end()) {
                reason = "stop";
                break;
            }
            history.push(id);
        }
        using Ms = std::chrono::duration<double, std::milli>;
        const double prompt_ms = Ms(prefilled - start).count();
        const double decode_ms = Ms(Clock::now() - prefilled).count();
        if (stream) {
            std::cout << "DONE " << out.size() << ' ' << req.prompt.size() << ' ' << prompt_ms << ' '
                      << decode_ms << ' ' << (stop ? "cancel" : reason) << ' ' << accepted << ' '
                      << offered << " 0" << std::endl;
        } else {
            std::cout << "prompt_ms=" << prompt_ms << " decode_ms=" << decode_ms << "\ngenerated:";
            for (int id : out) std::cout << ' ' << id;
            std::cout << std::endl;
        }
    }

    void respond(const std::string& line, const std::atomic_bool& stop) try {
        if (line == "SCORE" || line.rfind("SCORE ", 0) == 0 ||
            line.rfind("SCORE\t", 0) == 0 || line.rfind("SCORE\r", 0) == 0) {
            if (!decision) {
                std::cout << systemone::format_serr_line(systemone::score_error_rid(line), "decision_disabled",
                                                         "SCORE requires --decision")
                          << std::endl;
                return;
            }
            try {
                constexpr systemone::ScoreLimits limits{};
                qwen4::SyclScoreEngine engine(model, vocab);
                systemone::handle_score_line(
                    line, vocab, context, limits, engine,
                    [](const std::string& text) { std::cout << text << std::endl; });
            } catch (const std::exception& e) {
                std::cout << systemone::format_serr_line(systemone::score_error_rid(line), "engine_error",
                                                         e.what())
                          << std::endl;
            } catch (...) {
                std::cout << systemone::format_serr_line(systemone::score_error_rid(line), "engine_error",
                                                         "unknown SCORE failure")
                          << std::endl;
            }
            return;
        }
        Request req;
        req.stops.push_back(eos);
        std::istringstream input(line);
        std::string command, word;
        if (!(input >> command >> req.limit) || command != "GEN")
            throw std::invalid_argument("Expected GEN with a generation limit");
        while (input >> word) {
            const auto eq = word.find('=');
            if (eq == word.npos) {
                req.prompt = tokens(word);
                if (input >> word) throw std::invalid_argument("Unexpected arguments after prompt");
                break;
            }
            auto key = word.substr(0, eq), value = word.substr(eq + 1);
            if (key == "stop_token") req.stops.push_back(integer(value));
            else if (key == "seed") req.rng.seed(std::stoull(value));
            else if (key == "ablate" && value != "0") throw std::invalid_argument("Ablation unavailable");
            else req.sampling.read_key(key == "temp" ? "temperature" : key, value.c_str());
        }
        generate(req, stop, true);
    } catch (const std::exception& e) {
        std::cout << "ERR " << e.what() << "\nDONE 0 0 0 0 cancel 0 0 0" << std::endl;
    }
};
} // namespace

int main(int argc, char** argv) try {
    std::string path;
    Request req;
    qwen4::Weights::SyclOptions options;
    bool serve = false;
    bool decision = false;
    int context = 0;
    std::optional<size_t> draft_vocab;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&]() {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + std::string(arg));
            return argv[i];
        };
        if (arg == "--model") path = next();
        else if (arg == "--tokens") req.prompt = tokens(next());
        else if (arg == "--gen") req.limit = integer(next());
        else if (arg == "--max-context") {
            context = integer(next());
            if (context < 1) throw std::invalid_argument("Invalid context");
        } else if (arg == "--cache-mib") {
            const int size = integer(next());
            if (size < 0) throw std::invalid_argument("Invalid cache size");
            options.cache_mib = size;
        } else if (arg == "--mtp-vocab") {
            const int size = integer(next());
            if (size < 0) throw std::invalid_argument("Invalid MTP vocabulary limit");
            draft_vocab = size;
            options.mtp = true;
        } else if (arg == "--mtp") options.mtp = true;
        else if (arg == "--host-vocab") options.host_vocab = true;
        else if (arg == "--allow-host-layers") options.allow_host_layers = true;
        else if (arg == "--cpu") options.cpu = true;
        else if (arg == "--preload-experts") options.preload_experts = true;
        else if (arg == "--preload-projections") options.preload_projections = true;
        else if (arg == "--xmx") options.xmx = true;
        else if (arg == "--scalar-reference") options.scalar_reference = true;
        else if (arg == "--decision") decision = true;
        else if (arg == "--serve") serve = true;
        else throw std::invalid_argument("Unknown argument: " + std::string(arg));
    }
    if (path.empty() || (serve && !req.prompt.empty()) || (!serve && req.prompt.empty()) ||
        ((options.cpu || options.preload_experts || options.preload_projections || options.xmx) && options.scalar_reference) ||
        (options.xmx && options.cpu))
        throw std::invalid_argument("Usage: tintero-qwen4-sycl --model FILE (--tokens IDS [--gen N] | --serve) "
                                    "[--cpu | --scalar-reference | --xmx] [--max-context N] [--cache-mib N] "
                                    "[--preload-experts] [--preload-projections] [--host-vocab] [--mtp] [--mtp-vocab N] "
                                    "[--allow-host-layers] [--decision]");
    options.max_context = context;
    qwen4::Weights weights(path, options);
    if (decision && weights.arch().name != "qwen35")
        throw std::invalid_argument("--decision is only supported for dense qwen35 models");
    const int64_t maximum = weights.integer(weights.key("context_length"));
    if (maximum < 1 || maximum > INT32_MAX || context > maximum)
        throw std::invalid_argument("Invalid Qwen4 context limit");
    Session session(weights, context ? context : int(maximum),
                    serve ? int(weights.integer("tokenizer.ggml.eos_token_id")) : -1,
                    !options.cpu && !options.scalar_reference, options.mtp, decision,
                    draft_vocab);
    if (serve) ik2_metal::serve(session, std::cin);
    else session.generate(req, std::atomic_bool{false}, false);
#ifdef TINTERO_SYCL_TBB
    tintero::intel::shutdown_prompt_parallel();
#endif
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Qwen4 SYCL: " << e.what() << '\n';
#ifdef TINTERO_SYCL_TBB
    tintero::intel::shutdown_prompt_parallel();
#endif
    return 1;
}
