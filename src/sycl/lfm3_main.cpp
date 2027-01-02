#include "lfm3.hpp"
#include "systemone/score_session.hpp"
#include "systemone/setscore_session.hpp"
#include "ik2/ik2_metal_dispatch.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

int integer(std::string_view text) {
    int value;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("Invalid integer: " + std::string(text));
    return value;
}

struct Session {
    std::optional<tintero::lfm3::Lfm3Engine> engine;
    int context;
    bool decision;

    Session(const std::string& path, int requested_context, bool decision_enabled)
        : context(0), decision(decision_enabled) {
        // Validate --max-context from the GGUF metadata before uploading any
        // weights, so an invalid request fails without touching the device.
        const int model_context = tintero::lfm3::Lfm3Engine::context_length_from_gguf(path);
        // Context ceiling: memory and latency have been validated on an Intel Arc
        // Pro B50 up to 16384 tokens; attention cost grows with T^2 and there is
        // no cancellation, so larger contexts are refused until measured.
        constexpr int kMaxMeasuredContext = 16384;
        const int limit = std::min(model_context, kMaxMeasuredContext);
        if (requested_context < 0 || requested_context > limit)
            throw std::invalid_argument("Invalid context limit (maximum " + std::to_string(limit) + ")");
        context = requested_context ? requested_context : limit;
        engine.emplace(path);
    }

    void ready() const {
        std::cout << "INFO engine=lfm3-sycl engine_kind=lfm3 model=LFM3 arch=lfm3 gpus=1 ctx="
                  << context;
        if (decision) {
            const systemone::SetLimits limits{};
            std::cout << " decision=1 setscore_v=1 attention=set"
                      << " setscore_max_questions=" << limits.max_questions
                      << " setscore_max_slots=" << limits.max_slots
                      << " setscore_max_candidates=" << limits.max_candidates
                      << " setscore_max_sets=" << limits.max_sets
                      << " setscore_max_tokens=" << std::min(limits.max_tokens, context);
        }
        std::cout << "\nREADY " << context << " stop" << std::endl;
    }

    void respond(const std::string& line, const std::atomic_bool&) try {
        if (line == "SETSCORE" || line.rfind("SETSCORE ", 0) == 0 ||
            line.rfind("SETSCORE\t", 0) == 0 || line.rfind("SETSCORE\r", 0) == 0) {
            if (!decision) {
                std::cout << systemone::format_serr_line(systemone::setscore_error_rid(line),
                                                         "decision_disabled",
                                                         "SETSCORE requires --decision")
                          << std::endl;
                return;
            }
            systemone::SetLimits limits{};
            limits.max_tokens = std::min(limits.max_tokens, context);
            systemone::handle_set_score_line(
                line, engine->vocab(), context, limits, *engine,
                [](const std::string& text) { std::cout << text << std::endl; });
            return;
        }
        if (line.rfind("SCORE ", 0) == 0 || line == "SCORE") {
            std::cout << systemone::format_serr_line(
                             systemone::score_error_rid(line),
                             decision ? "invalid_request" : "decision_disabled",
                             decision ? "SCORE is not supported by this engine"
                                      : "SCORE requires --decision")
                      << std::endl;
            return;
        }
        std::cout << "ERR unsupported command" << std::endl;
    } catch (const std::exception& e) {
        std::cout << "ERR " << e.what() << std::endl;
    }
};

} // namespace

int main(int argc, char** argv) try {
    std::string path;
    bool serve = false, decision = false;
    int max_context = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&]() {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + std::string(arg));
            return argv[i];
        };
        if (arg == "--model") path = next();
        else if (arg == "--max-context") {
            max_context = integer(next());
            if (max_context < 1) throw std::invalid_argument("Invalid context");
        } else if (arg == "--serve") serve = true;
        else if (arg == "--decision") decision = true;
        else if (arg == "--cpu" || arg == "--scalar-reference" || arg == "--xmx" ||
                 arg == "--allow-host-layers")
            throw std::invalid_argument("LFM3 SYCL has no CPU fallback: Intel GPU required");
        else throw std::invalid_argument("Unknown argument: " + std::string(arg));
    }
    if (path.empty() || !serve)
        throw std::invalid_argument("Usage: tintero-lfm3-sycl --model FILE --serve [--decision] [--max-context N]");
    Session session(path, max_context, decision);
    ik2_metal::serve(session, std::cin);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "LFM3 SYCL: " << e.what() << '\n';
    return 1;
}
