#include "protocol.hpp"
#include "gpu_engine.hpp"
#include "model.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace qwen4 {
namespace {

using Clock = std::chrono::steady_clock;
using ik2::engine::PenaltyHistory;
using ik2::engine::SampleCfg;

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::string_view(v) != "0";
}

int parse_int(std::string_view text) {
    int value;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid integer in Qwen4 request");
    return value;
}

std::vector<int> token_ids(std::string_view csv) {
    std::vector<int> tokens;
    for (;;) {
        const auto comma = csv.find(',');
        tokens.push_back(parse_int(csv.substr(0, comma)));
        if (comma == std::string_view::npos) return tokens;
        csv.remove_prefix(comma + 1);
    }
}

struct Request {
    int limit = 0;
    std::vector<int> prompt, stops;
    SampleCfg sampling;
    int64_t seed = -1;
};

struct Session {
    Weights& weights;
    std::unique_ptr<GpuModel> gpu_model;
    std::unique_ptr<Model> cpu_model;
    int context;
    std::vector<int> eos;
    std::mt19937_64 rng{std::random_device{}()};

    std::vector<int> prefix;
    Vec prefix_logits;

    void ready() {
        std::printf("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=1 cache_slots=1 ctx=%d\n"
                    "READY %d stop\n", context, context);
        std::fflush(stdout);
    }

    void reset_model() {
        if (gpu_model) gpu_model->reset();
        else cpu_model->reset();
    }

    Vec step_model(int token, bool need_logits, CandidateRows* compact) {
        if (gpu_model) return gpu_model->step(token, need_logits, compact);
        return cpu_model->step(token, need_logits);
    }

    void generate(const Request& req, const std::atomic_bool& stop, bool stream) {
        if (req.prompt.empty() || req.limit < 0 ||
            req.prompt.size() + static_cast<size_t>(req.limit) > static_cast<size_t>(context))
            throw std::invalid_argument("invalid prompt or generation length for this context");
        const auto vocab = weights.dims("token_embd.weight").at(1);
        for (int id : req.prompt) {
            if (id < 0 || id >= vocab) throw std::invalid_argument("prompt token outside Qwen4 vocabulary");
        }
        const auto start = Clock::now();
        const bool cache = stream && gpu_model && env_flag("TINTERO_QWEN4_PREFIX");
        CandidateRows candidates;
        const bool use_top20 = gpu_model && env_flag("TINTERO_QWEN4_TOP20") &&
                               !req.sampling.penalizes() && (req.sampling.temp <= 0 ||
                               (req.sampling.top_k > 0 && req.sampling.top_k <= 20));
        auto* compact = use_top20 ? &candidates : nullptr;
        const char* dump_path = std::getenv("TINTERO_QWEN4_DUMP_LOGITS");
        // A checkpoint can be used later with different penalties. Keep its full last row.
        auto* prompt_candidates = cache || (dump_path && *dump_path) ? nullptr : compact;
        using Point = GpuModel::PrefixPoint;
        const size_t chunk_sz = gpu_model ? static_cast<size_t>(gpu_model->prefill_chunk_size()) : 1;
        size_t reused = 0;
        Vec logits;
        if (cache && !prefix.empty() && req.prompt.size() >= prefix.size() &&
            std::equal(prefix.begin(), prefix.end(), req.prompt.begin())) {
            const bool repeat = req.prompt.size() == prefix.size();
            if (repeat || prefix.size() % chunk_sz == 0) {
                reused = gpu_model->restore_prefix(Point::PromptEnd);
                if (repeat) logits = prefix_logits;
            } else {
                // A longer last chunk can select a different math kernel. Replay the
                // old partial chunk with the same shape as a cold prefill.
                if (prefix.size() >= chunk_sz) reused = gpu_model->restore_prefix(Point::ChunkBoundary);
                else reset_model();
                prefix.clear();  // Replaying the tail can overwrite this prompt's KV.
            }
        } else {
            prefix.clear();
            reset_model();
        }
        if (req.seed >= 0) rng.seed(static_cast<uint64_t>(req.seed));
        PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        size_t processed = reused;
        if (gpu_model) {
            const size_t total = req.prompt.size();
            const size_t boundary = total - total % chunk_sz;
            for (size_t off = reused; off < total && !stop; off += chunk_sz) {
                if (cache && off && off == boundary) gpu_model->save_prefix(Point::ChunkBoundary);
                const size_t n = std::min(chunk_sz, total - off);
                const bool is_last = (off + n == total);
                logits = gpu_model->prefill_chunk(req.prompt.data() + off, static_cast<int>(n),
                                                   is_last && (req.limit > 0 || cache), prompt_candidates);
                processed += n;
                if (stream) {
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    std::printf("PP %zu %zu %.3f %.1f %zu\n", processed, total, ms, 1000. * (processed - reused) / ms, reused);
                    std::fflush(stdout);
                }
            }
            if (reused && reused == total && stream) {
                std::printf("PP %zu %zu 0 0 %zu\n", total, total, reused);
                std::fflush(stdout);
            }
            if (cache && !stop && processed == total && reused < total) {
                // Invalidate before replacing either half of the checkpoint.
                prefix.clear();
                const auto bytes = gpu_model->save_prefix(Point::PromptEnd);
                prefix_logits = logits;
                prefix = req.prompt;
                std::fprintf(stderr, "qwen4 prefix: %zu device bytes, %zu tokens\n", bytes, total);
            }
        } else {
            for (size_t i = 0; i < req.prompt.size() && !stop; ++i) {
                ++processed;
                logits = cpu_model->step(req.prompt[i], i + 1 == req.prompt.size() && req.limit > 0);
                if (stream && ((i + 1) % 16 == 0 || i + 1 == req.prompt.size())) {
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    std::printf("PP %zu %zu %.3f %.1f 0\n", i + 1, req.prompt.size(), ms, 1000. * (i + 1) / ms);
                    std::fflush(stdout);
                }
            }
        }
        const auto prefilled = Clock::now();
        if (dump_path && dump_path[0] != '\0' && !logits.empty()) {
            std::ofstream out_f(dump_path, std::ios::binary);
            out_f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        std::vector<int> out;
        const char* reason = "length";
        const bool drafting = gpu_model && gpu_model->has_draft();
        int drafted = 0, accepted = 0;
        auto pick = [&](const float* row) {
            if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid Qwen4 output logits");
            auto candidates = ik2::engine::logit_candidates(row, static_cast<int>(vocab), req.sampling, history);
            return ik2::engine::pick_weighted(candidates, req.sampling, rng);
        };
        auto pick_row = [&](const Vec& full, int row) {
            if (!compact) return pick(full.data() + row * vocab);
            auto& available = candidates.at(row);
            if (available.empty()) throw std::runtime_error("invalid Qwen4 output logits");
            return ik2::engine::pick_weighted(available, req.sampling, rng);
        };
        // Returns false when the token ends the reply.
        auto emit = [&](int id) {
            out.push_back(id);
            if (stream) {
                std::printf("T %d\n", id);
                std::fflush(stdout);
            }
            if (std::find(req.stops.begin(), req.stops.end(), id) != req.stops.end()) {
                reason = "stop";
                return false;
            }
            history.push(id);
            return true;
        };
        const int limit = req.limit;
        int id = -1;
        if (limit > 0 && !stop) {
            if (prompt_candidates) id = pick_row(logits, 0);
            else {
                if (logits.size() != static_cast<size_t>(vocab)) throw std::runtime_error("invalid Qwen4 output logits");
                id = pick(logits.data());
            }
        }
        while (id >= 0 && !stop) {
            if (!emit(id) || static_cast<int>(out.size()) >= limit) break;
            if (!drafting) {
                logits = step_model(id, true, compact);
                id = pick_row(logits, 0);
                continue;
            }
            // The MTP head proposes the token after `id`. The model reads both, and the
            // proposal stands when it is what the model would have picked.
            const int pair[2] = {id, gpu_model->draft(id)};
            // A second token needs room in the context and in the reply.
            const size_t read = req.prompt.size() + out.size() - 1;
            const bool usable = pair[1] >= 0 && pair[1] < vocab && read + 2 <= static_cast<size_t>(context) &&
                                static_cast<int>(out.size()) + 1 < limit;
            const Vec rows = gpu_model->verify(pair, usable ? 2 : 1, compact);
            const int next = pick_row(rows, 0);
            if (!usable || next != pair[1]) {
                drafted += usable;
                gpu_model->keep(1);
                id = next;
                continue;
            }
            ++drafted;
            ++accepted;
            gpu_model->keep(2);
            if (!emit(next) || static_cast<int>(out.size()) >= limit) break;
            id = pick_row(rows, 1);
        }
        if (stop) reason = "cancel";
        const double prompt_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefilled).count();
        if (stream) {
            std::printf("DONE %zu %zu %.3f %.3f %s %d %d %zu\n", out.size(), processed, prompt_ms, decode_ms, reason,
                        accepted, drafted, reused);
        } else {
            const double pp_tps = prompt_ms > 0 ? 1000.0 * req.prompt.size() / prompt_ms : 0.0;
            const double dec_steps = out.size() > 1 ? static_cast<double>(out.size() - 1) : 0.0;
            const double dec_tps = (decode_ms > 0 && dec_steps > 0) ? 1000.0 * dec_steps / decode_ms : 0.0;
            std::printf("prompt: %zu tokens in %.3f s (%.1f tok/s)\n", req.prompt.size(), prompt_ms / 1000., pp_tps);
            if (out.size() > 1) {
                std::printf("decode: %zu tokens in %.3f s (%.1f tok/s)\n", out.size() - 1, decode_ms / 1000., dec_tps);
            }
            if (drafted) std::printf("draft: %d of %d accepted\n", accepted, drafted);
            std::printf("generated:");
            for (int id : out) std::printf(" %d", id);
            std::printf("\n");
        }
        std::fflush(stdout);
    }

    void respond(const std::string& line, const std::atomic_bool& stop) {
        try {
            std::istringstream input(line);
            std::string word, csv;
            Request req;
            if (!(input >> word) || word != "GEN" || !(input >> req.limit))
                throw std::invalid_argument("expected GEN with a generation limit");
            req.stops = eos;
            while (input >> word) {
                const auto eq = word.find('=');
                if (eq == std::string::npos) { csv = word; continue; }
                const auto key = word.substr(0, eq), value = word.substr(eq + 1);
                if (key == "stop_token") req.stops.push_back(parse_int(value));
                else if (key == "seed") req.seed = std::stoll(value);
                else req.sampling.read_key(key, value.c_str());
            }
            req.prompt = token_ids(csv);
            generate(req, stop, true);
        } catch (const std::exception& e) {
            prefix.clear();
            std::printf("ERR %s\nDONE 0 0 0 0 cancel 0 0 0\n", e.what());
            std::fflush(stdout);
        }
    }
};

} // namespace

int run(const std::string& path, const std::string& draft_path, const std::string& tokens, int generate,
        int context, bool serve, const std::vector<int>& eos) {
    try {
        Weights weights(path, draft_path);
        const int64_t trained_context = weights.integer("qwen4exp.context_length");
        if (context > trained_context) throw std::invalid_argument("requested context exceeds Qwen4 model context");
        const bool use_cpu_ref = env_flag("TINTERO_QWEN4_CPU_REF");
        std::unique_ptr<GpuModel> gpu_model;
        std::unique_ptr<Model> cpu_model;
        if (use_cpu_ref) {
            cpu_model = std::make_unique<Model>(weights);
        } else {
            gpu_model = std::make_unique<GpuModel>(weights, context);
        }
        Session session{weights, std::move(gpu_model), std::move(cpu_model), context, eos};
        std::fprintf(stderr, "tintero: native Qwen4 CUDA (%s), %lld transformer blocks, ctx=%d\n",
                     use_cpu_ref ? "cpu-ref" : "gpu-resident",
                     static_cast<long long>(weights.integer("qwen4exp.block_count")), context);
        if (serve) {
            if (session.eos.empty()) session.eos.push_back(static_cast<int>(weights.integer("tokenizer.ggml.eos_token_id")));
            ik2_metal::serve(session, std::cin);
        } else {
            Request req;
            req.prompt = token_ids(tokens);
            req.limit = generate;
            req.stops = eos;
            session.generate(req, std::atomic_bool{false}, false);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tintero: %s\n", e.what());
        return 1;
    }
}

} // namespace qwen4
