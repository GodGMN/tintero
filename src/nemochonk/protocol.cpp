#include "protocol.hpp"
#include "engine.hpp"
#include "vision.hpp"
#include "model.hpp"
#include "prefix_cache.hpp"
#include "suffix_draft.hpp"
#include "../spec_metrics.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

namespace nemo {
namespace {
using Clock = std::chrono::steady_clock;
using ik2::engine::SampleCfg;

int number(std::string_view word) {
    int value;
    auto end = word.data() + word.size();
    auto result = std::from_chars(word.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("invalid integer in NemoChonk request");
    return value;
}

std::vector<int> parse_ids(std::string_view s) {
    std::vector<int> result;
    for (;;) {
        auto comma = s.find(',');
        int id = number(s.substr(0, comma));
        if (id < 0 || id >= vocab) throw std::invalid_argument("prompt token outside NemoChonk vocabulary");
        result.push_back(id);
        if (comma == s.npos) return result;
        s.remove_prefix(comma + 1);
    }
}

uint64_t read_bytes() {
#ifdef __linux__
    std::ifstream io("/proc/self/io");
    std::string key;
    uint64_t bytes;
    while (io >> key >> bytes) if (key == "read_bytes:") return bytes;
#endif
    return 0;
}

PrefixOptions prefix_options() {
    PrefixOptions options{size_t(512) << 20, true};
    if (const char* value = std::getenv("TINTERO_NANO_PREFIX_MIB"); value && *value) {
        const std::string_view text(value);
        size_t mib = 0;
        auto parsed = std::from_chars(text.data(), text.data() + text.size(), mib);
        if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || mib > (SIZE_MAX >> 20))
            throw std::invalid_argument("invalid TINTERO_NANO_PREFIX_MIB");
        options.budget = mib << 20;
        // 0 is the engine as it was: one checkpoint, at the end of the last prompt.
        options.turns = mib > 0;
    }
    if (const char* value = std::getenv("TINTERO_NANO_PREFIX_TURN"); value && *value)
        options.turns = std::string_view(value) != "0";
    return options;
}

struct Request {
    int limit;
    std::vector<int> prompt, stops;
    std::string image_path;
    SampleCfg sampling{};
    int64_t seed = -1;
    int think_budget = 0, think_end = 35;
    std::vector<std::pair<int, float>> bias;

    void add_bias(const std::string& value) {
        std::istringstream pairs(value);
        std::string pair;
        while (std::getline(pairs, pair, ',')) {
            auto split = pair.find(':');
            if (split == pair.npos) throw std::invalid_argument("invalid logit bias");
            int id = number(pair.substr(0,split));
            size_t parsed = 0;
            float b = std::stof(pair.substr(split+1), &parsed);
            if (id < 0 || id >= vocab || parsed != pair.size()-split-1 || !std::isfinite(b) || std::abs(b)>100)
                throw std::invalid_argument("invalid NemoChonk token or bias");
            bias.emplace_back(id, b);
        }
    }
};

struct Session {
    Engine& gpu;
    std::vector<int> eos;
    PrefixCache& prefix;
    SpecController spec{};

    void ready() {
        const int lookup = gpu.verify_supported() && spec.config().enabled ? 1 : 0;
        std::printf("INFO engine=nemochonk-native engine_kind=nemochonk model=NemoChonk gpus=1 "
                    "cache_slots=1 active_slots=1 image_input=sve1 dflash=0 mtp=0 lookup=%d logit_bias=1 "
                    "experts_total=14336 expert_cache_mib=%zu prefix_ram_mib=%zu ctx=%d\n"
                    "READY %d stop\n", lookup, gpu.cache_bytes() >> 20,
                    prefix.budget() >> 20, gpu.capacity(), gpu.capacity());
        std::fflush(stdout);
    }

    void generate(Request req, const std::atomic_bool& stop, bool stream) {
        if (req.limit < 0 || req.prompt.empty() || req.prompt.size() + req.limit > size_t(gpu.capacity()))
            throw std::invalid_argument("invalid NemoChonk prompt or generation length");
        const auto images = load_images(req.image_path, req.prompt);
        // Identical placeholder IDs can describe different pixels. Never publish
        // image states to the text prefix cache or its persistent archive.
        PrefixCache transient({}, gpu.batch_size());
        if (!images.empty()) this->prefix.invalidate();
        auto& prefix = images.empty() ? this->prefix : transient;
        const auto start = Clock::now();
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
        const auto before = gpu.traffic();
        const auto io = read_bytes();
        const size_t reuse = prefix.begin(gpu, req.prompt);
        const double restore_ms = ms(start, Clock::now());
        size_t pos = reuse;
        std::vector<float> logits;
        if (pos == req.prompt.size()) logits = prefix.logits();
        while (pos < req.prompt.size() && !stop) {
            const auto ids = std::span<const int>(req.prompt).subspan(pos, prefix.next(req.prompt.size()));
            const bool last = pos+ids.size() == req.prompt.size();
            logits = images.empty() ? gpu.forward(ids, last) : gpu.prefill_images(ids, last, images);
            prefix.advance(gpu, ids, req.prompt);
            pos += ids.size();
            if (stream) {
                double elapsed = std::max(.001, ms(start, Clock::now()));
                std::printf("PP %zu %zu %.3f %.1f %zu\n", pos, req.prompt.size(), elapsed,
                            (pos-reuse)*1000.0/elapsed, reuse);
                std::fflush(stdout);
            }
        }
        if (stream && pos == req.prompt.size()) prefix.finish(gpu, logits);
        if (stream && prefix.enabled())
            std::fprintf(stderr, "NemoChonk prefix: source=%s reused=%zu/%zu restore_ms=%.1f marks=%zu ram_mib=%zu\n",
                         name(prefix.source()), reuse, req.prompt.size(), restore_ms, prefix.marks(), prefix.bytes() >> 20);
        auto prefilled = Clock::now();
        const auto pp = gpu.traffic();
        std::mt19937_64 rng(req.seed < 0 ? std::random_device{}() : uint64_t(req.seed));
        ik2::engine::PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        const bool spec_on = gpu.verify_supported() && spec.config().enabled;
        const bool spec_metrics_on = std::getenv("TINTERO_SPEC_METRICS") && std::atoi(std::getenv("TINTERO_SPEC_METRICS")) != 0;
        const bool stats_on = (std::getenv("TINTERO_NEMOCHONK_STATS") && std::atoi(std::getenv("TINTERO_NEMOCHONK_STATS")) != 0) ||
                              (std::getenv("IK2_STATS") && std::atoi(std::getenv("IK2_STATS")) != 0);
        if (spec_on) spec.start_request(req.prompt);
        tintero::SpecMetrics suffix_metrics;
        std::vector<int> output;
        const char* reason = "length";
        bool thinking = false;
        int thought = 0;

        std::vector<float> biased_row;
        auto pick_from_row = [&](const float* row) -> int {
            const float* src = row;
            if (!req.bias.empty()) {
                biased_row.assign(row, row + vocab);
                for (auto [token, bias] : req.bias) biased_row[token] += bias;
                src = biased_row.data();
            }
            if (thinking && req.think_budget > 0 && thought >= req.think_budget)
                return req.think_end;
            if (req.sampling.temp == 0 && !req.sampling.penalizes())
                return int(std::max_element(src, src + vocab) - src);
            auto candidates = ik2::engine::logit_candidates(src, vocab, req.sampling, history);
            return ik2::engine::pick_weighted(candidates, req.sampling, rng);
        };

        auto emit_token = [&](int id) -> bool {
            if (id == 34) thinking = true;
            else if (id == req.think_end) thinking = false;
            else if (thinking) ++thought;
            output.push_back(id);
            if (spec_on) spec.commit_token(id);
            if (stream) {
                std::printf("T %d\n", id);
                std::fflush(stdout);
            }
            if (std::find(req.stops.begin(), req.stops.end(), id) != req.stops.end()) {
                reason = "stop";
                return false;
            }
            history.push(id);
            return int(output.size()) < req.limit && !stop;
        };

        // Tell the cache which generated tokens the device holds, after any rollback.
        size_t read = 0;
        auto sync_prefix = [&] {
            while (req.prompt.size() + read < size_t(gpu.position())) prefix.decoded(output[read++]);
        };

        if (req.limit > 0 && !stop) {
            const int first_id = pick_from_row(logits.data());
            bool keep_going = emit_token(first_id);
            while (keep_going && int(output.size()) < req.limit && !stop) {
                const int anchor = output.back();
                const int rem = req.limit - int(output.size());
                const int ctx_room = gpu.capacity() - gpu.position();
                const int max_draft_room = std::min({rem - 1, ctx_room - 1, gpu.verify_max_tokens() - 1});
                if (spec_on && max_draft_room > 0) {
                    auto res = spec.run_verify_step(
                        anchor, max_draft_room, vocab,
                        [&](std::span<const int> window) { return gpu.verify(window); },
                        [&](int keep) { gpu.rollback_verify(keep); },
                        [&](int /*j*/, const float* row) { return pick_from_row(row); },
                        emit_token);
                    if (res.proposed > 0) {
                        sync_prefix();
                        if (spec_metrics_on) {
                            const tintero::SpecWindow win{res.proposed, res.accepted, res.rejected,
                                                          res.draft_ms, res.verify_ms};
                            suffix_metrics.record(win);
                            suffix_metrics.emit_prefix(win, res.keep);
                        }
                        if (res.stopped) break;
                        continue;
                    }
                }
                const auto ts0 = Clock::now();
                logits = gpu.forward(std::span(output).last(1));
                sync_prefix();
                const double serial_ms = ms(ts0, Clock::now());
                if (spec_on) spec.record_serial(serial_ms);
                keep_going = emit_token(pick_from_row(logits.data()));
            }
        }
        if (stop) reason = "cancel";
        double prompt_ms = ms(start,prefilled), decode_ms = ms(prefilled,Clock::now());
        auto after = gpu.traffic();
        size_t lookup = after.lookups - pp.lookups, hits = lookup - (after.uploads - pp.uploads);
        const auto& pst = spec.stats();
        if (spec_on && stats_on) {
            std::fprintf(stderr, "nemochonk spec: %llu verify (%llu/%llu suffix accepted), %llu serial; "
                         "pauses %llu (%llu tok, probes %llu/%llu); pace %.2f vs %.2f ms/tok\n",
                         (unsigned long long) pst.spec_passes,
                         (unsigned long long) pst.accepted, (unsigned long long) pst.drafted,
                         (unsigned long long) pst.serial_passes,
                         (unsigned long long) pst.pauses_triggered, (unsigned long long) pst.paused_tokens,
                         (unsigned long long) pst.probes_succeeded, (unsigned long long) pst.probes_started,
                         spec.pace().spec_ms_per_tok(), spec.pace().serial_ms_per_tok());
        }
        if (spec_metrics_on) {
            tintero::write_spec_metrics(stderr, "nemochonk", stream ? "serve" : "cli", output.size(),
                                        {{"suffix", &suffix_metrics}});
            if (spec_on) tintero::write_spec_pace_metrics(stderr, "nemochonk", stream ? "serve" : "cli", spec.pace());
        }
        if (stream) {
            auto disk = read_bytes();
            std::printf("DONE %zu %zu %.3f %.3f %s %llu %llu %zu %zu %zu %.1f %.1f\n", output.size(),
                        req.prompt.size(), prompt_ms, decode_ms, reason,
                        (unsigned long long) (spec_on ? pst.accepted : 0),
                        (unsigned long long) (spec_on ? pst.drafted : 0),
                        reuse, hits, lookup,
                        double(after.bytes-before.bytes)/(1<<20), double(disk > io ? disk-io : 0)/(1<<20));
        } else {
            std::printf("prompt: %zu tokens in %.3f s (%.1f tok/s)\n", req.prompt.size(), prompt_ms/1000,
                        req.prompt.size()*1000/prompt_ms);
            if (output.size()>1) std::printf("decode: %zu tokens in %.3f s (%.1f tok/s)\n",
                    output.size()-1, decode_ms/1000, (output.size()-1)*1000/decode_ms);
            if (spec_on && pst.spec_passes)
                std::printf("spec: %llu verify, %llu/%llu suffix accepted, %llu pauses (%llu tok)\n",
                            (unsigned long long) pst.spec_passes,
                            (unsigned long long) pst.accepted, (unsigned long long) pst.drafted,
                            (unsigned long long) pst.pauses_triggered, (unsigned long long) pst.paused_tokens);
            std::printf("generated:");
            for (int id : output) std::printf(" %d",id);
            std::putchar('\n');
        }
        std::fflush(stdout);
    }

    void respond(const std::string& line, const std::atomic_bool& stop) {
        try {
            std::istringstream in(line);
            std::string word;
            Request req{};
            if (!(in >> word >> req.limit) || (word != "GEN" && word != "GENI"))
                throw std::invalid_argument("expected GEN or GENI and limit");
            const bool image = word == "GENI";
            req.stops = eos;
            while (in >> word) {
                auto eq = word.find('=');
                if (eq == std::string::npos || (image && word.find_first_of("/\\") < eq)) {
                    if (image) req.image_path = image_path(in, word);
                    req.prompt = parse_ids(word);
                    if (in >> word) throw std::invalid_argument("unexpected data after prompt");
                    break;
                }
                auto key = word.substr(0,eq), value = word.substr(eq+1);
                if (key == "stop_token") req.stops.push_back(number(value));
                else if (key == "think_budget") req.think_budget = number(value);
                else if (key == "think_end") {
                    req.think_end = number(value);
                    if (req.think_end != 35) throw std::invalid_argument("expected NemoChonk [/THINK] token");
                }
                else if (key == "logit_bias") req.add_bias(value);
                else if (key == "seed") req.seed = std::stoll(value);
                else if (key == "cache_salt") {
                    if (!value.empty())
                        throw std::invalid_argument("cache_salt is not supported by NemoChonk");
                }
                else if (key.starts_with("mongrel_kv_"))
                    throw std::invalid_argument("mongrel_kv:unsupported_architecture: NemoChonk does not support MongrelKV");
                else req.sampling.read_key(key,value.c_str());
            }
            generate(std::move(req),stop,true);
        } catch (const std::exception& e) {
            prefix.invalidate();
            std::printf("ERR %s\nDONE 0 0 0 0 cancel 0 0 0\n",e.what());
            std::fflush(stdout);
        }
    }
};
}

int run(const std::string& path, const std::string& tokens, int generate, int context, bool serve,
        std::vector<int> eos, Limits limits) {
    try {
        Engine gpu(path, context, limits);
        if (eos.empty()) eos.push_back(2);
        const PrefixOptions options = serve ? prefix_options() : PrefixOptions{};
        tintero::PrefixArchive archive;
        if (serve)
            archive.open({path}, "nemochonk/1/" + std::to_string(gpu.batch_size()) + "/" +
                         std::to_string(options.turns) + "/" + gpu.arithmetic(), gpu.capacity(), gpu.state_bytes(), true);
        PrefixCache prefix(options, gpu.batch_size(), archive ? &archive : nullptr);
        Session session{gpu, std::move(eos), prefix, SpecController{}};
        if (serve) ik2_metal::serve(session, std::cin);
        else session.generate({generate, parse_ids(tokens),session.eos}, std::atomic_bool{false},false);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tintero: %s\n",e.what());
        return 1;
    }
}
} // namespace nemo
