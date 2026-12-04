#include "protocol.hpp"
#include "model.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace qwen4 {
namespace {

using Clock = std::chrono::steady_clock;
using ik2::engine::PenaltyHistory;
using ik2::engine::SampleCfg;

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
    Model model;
    int context;
    std::vector<int> eos;
    std::mt19937_64 rng{std::random_device{}()};

    void ready() {
        std::printf("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=1 cache_slots=1 ctx=%d\n"
                    "READY %d stop\n", context, context);
        std::fflush(stdout);
    }

    void generate(const Request& req, const std::atomic_bool& stop, bool stream) {
        if (req.prompt.empty() || req.limit < 0 ||
            req.prompt.size() + static_cast<size_t>(req.limit) > static_cast<size_t>(context))
            throw std::invalid_argument("invalid prompt or generation length for this context");
        const auto vocab = weights.dims("token_embd.weight").at(1);
        for (int id : req.prompt) {
            if (id < 0 || id >= vocab) throw std::invalid_argument("prompt token outside Qwen4 vocabulary");
        }
        model.reset();
        if (req.seed >= 0) rng.seed(static_cast<uint64_t>(req.seed));
        PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        Vec logits;
        const auto start = Clock::now();
        for (size_t i = 0; i < req.prompt.size() && !stop; ++i) {
            logits = model.step(req.prompt[i], i + 1 == req.prompt.size() && req.limit > 0);
            if (stream && ((i + 1) % 16 == 0 || i + 1 == req.prompt.size())) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                std::printf("PP %zu %zu %.3f %.1f 0\n", i + 1, req.prompt.size(), ms, 1000. * (i + 1) / ms);
                std::fflush(stdout);
            }
        }
        const auto prefilled = Clock::now();
        std::vector<int> out;
        const char* reason = "length";
        for (int i = 0; i < req.limit && !stop; ++i) {
            if (logits.size() != static_cast<size_t>(vocab) ||
                !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid Qwen4 output logits");
            auto candidates = ik2::engine::logit_candidates(logits.data(), static_cast<int>(vocab), req.sampling, history);
            const int id = ik2::engine::pick_weighted(candidates, req.sampling, rng);
            out.push_back(id);
            if (stream) {
                std::printf("T %d\n", id);
                std::fflush(stdout);
            }
            if (std::find(req.stops.begin(), req.stops.end(), id) != req.stops.end()) {
                reason = "stop";
                break;
            }
            history.push(id);
            if (i + 1 < req.limit && !stop) logits = model.step(id);
        }
        if (stop) reason = "cancel";
        const double prompt_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefilled).count();
        if (stream) {
            std::printf("DONE %zu %zu %.3f %.3f %s 0 0 0\n", out.size(), req.prompt.size(), prompt_ms, decode_ms, reason);
        } else {
            std::printf("prompt: %zu tokens in %.3f s\ngenerated:", req.prompt.size(), prompt_ms / 1000.);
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
            std::printf("ERR %s\nDONE 0 0 0 0 cancel 0 0 0\n", e.what());
            std::fflush(stdout);
        }
    }
};

} // namespace

int run(const std::string& path, const std::string& tokens, int generate, int context,
        bool serve, const std::vector<int>& eos) {
    try {
        Weights weights(path);
        const int64_t trained_context = weights.integer("qwen4exp.context_length");
        if (context > trained_context) throw std::invalid_argument("requested context exceeds Qwen4 model context");
        Session session{weights, Model(weights), context, eos};
        std::fprintf(stderr, "tintero: native Qwen4 CUDA, %lld transformer blocks\n",
                     static_cast<long long>(weights.integer("qwen4exp.block_count")));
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
