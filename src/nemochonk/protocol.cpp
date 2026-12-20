#include "protocol.hpp"
#include "engine.hpp"
#include "model.hpp"
#include "mtp_client.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"

#include <charconv>
#include <chrono>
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

struct Request {
    int limit;
    std::vector<int> prompt, stops;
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
    std::vector<int> prefix;
    std::vector<float> prefix_logits;

    MtpClient* mtp;
    std::vector<float> prefix_state;

    void ready() {
        std::printf("INFO engine=nemochonk-native engine_kind=nemochonk model=NemoChonk gpus=%d "
                    "cache_slots=1 active_slots=1 image_input=off dflash=0 mtp=%d logit_bias=1 "
                    "experts_total=14336 expert_cache_mib=%zu ctx=%d\n"
                    "READY %d stop\n", mtp ? 2 : 1, mtp ? 1 : 0, gpu.cache_bytes() >> 20, gpu.capacity(), gpu.capacity());
        std::fflush(stdout);
    }

    void generate(Request req, const std::atomic_bool& stop, bool stream) {
        if (req.limit < 0 || req.prompt.empty() || req.prompt.size() + req.limit > size_t(gpu.capacity()))
            throw std::invalid_argument("invalid NemoChonk prompt or generation length");
        const auto start = Clock::now();
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
        const auto before = gpu.traffic();
        const auto io = read_bytes();
        const size_t reuse = !prefix.empty() && req.prompt.size() >= prefix.size() &&
            std::equal(prefix.begin(), prefix.end(), req.prompt.begin()) ? prefix.size() : 0;
        if (reuse) gpu.restore_prefix();
        else gpu.reset();
        prefix.clear();
        size_t pos = reuse;
        if (mtp && !reuse) prefix_state.assign(width, 0.f);
        std::vector<float> states;
        while (pos < req.prompt.size() && !stop) {
            const size_t count = std::min(size_t(gpu.batch_size()), req.prompt.size()-pos);
            auto ids = std::span(req.prompt).subspan(pos,count);
            if (mtp) {
                states.resize((count+1)*width);
                std::copy(prefix_state.begin(), prefix_state.end(), states.begin());
            }
            auto rows = mtp ? std::span(states).subspan(width) : std::span<float>{};
            prefix_logits = gpu.forward(ids, pos+count == req.prompt.size(), rows);
            if (mtp) {
                // At position p, MTP consumes token p and the target state at p-1.
                mtp->update(pos, ids, std::span(states).first(count*width), false, pos+count < req.prompt.size());
                prefix_state.assign(states.end()-width, states.end());
            }
            pos += count;
            if (stream) {
                double elapsed = std::max(.001, ms(start, Clock::now()));
                std::printf("PP %zu %zu %.3f %.1f %zu\n", pos, req.prompt.size(), elapsed,
                            (pos-reuse)*1000.0/elapsed, reuse);
                std::fflush(stdout);
            }
        }
        if (!stop && stream) {
            gpu.save_prefix();
            prefix = req.prompt;
        }
        auto logits = prefix_logits;
        auto prefilled = Clock::now();
        const auto pp = gpu.traffic();
        std::mt19937_64 rng(req.seed < 0 ? std::random_device{}() : uint64_t(req.seed));
        ik2::engine::PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        std::vector<int> output;
        const char* reason = "length";
        bool thinking = false;
        int thought = 0;
        auto previous = prefix_state;
        int accepted = 0, proposed = 0;
        std::vector<float> bonus;
        for (int i = 0; i < req.limit && !stop; ++i) {
            int draft = -1;
            if (!bonus.empty()) {
                logits = std::move(bonus);
                bonus.clear();
            } else if (i && mtp && i+1 < req.limit) {
                // After a hit, append the accepted token and the new anchor
                // together. Only the last row needs the draft LM head.
                int count = int(previous.size()/width);
                draft = mtp->update(gpu.position()+1-count, std::span(output).last(count), previous, true);
                ++proposed;
                states.resize(2*width);
                logits = gpu.verify(output.back(), draft, states);
            } else if (i) {
                logits = gpu.forward(std::span(output).last(1));
            }
            for (auto [token, bias] : req.bias) logits[token] += bias;
            int id;
            if (thinking && req.think_budget > 0 && thought >= req.think_budget) {
                id = req.think_end;
            } else if (req.sampling.temp == 0 && !req.sampling.penalizes()) {
                id = int(std::max_element(logits.begin(), logits.begin()+vocab) - logits.begin());
            } else {
                auto candidates = ik2::engine::logit_candidates(logits.data(), vocab, req.sampling, history);
                id = ik2::engine::pick_weighted(candidates, req.sampling, rng);
            }
            // Sample only from the target, exactly once per output. A hit makes
            // the second row available to the next iteration of this same loop.
            if (draft >= 0) {
                if (id == draft) {
                    ++accepted;
                    bonus.assign(logits.begin()+vocab, logits.end());
                    previous = states;
                } else {
                    gpu.reject_draft();
                    previous.assign(states.begin(), states.begin()+width);
                }
            }
            if (id == 34) thinking = true;
            else if (id == req.think_end) thinking = false;
            else if (thinking) ++thought;
            output.push_back(id);
            if (stream) {
                std::printf("T %d\n", id);
                std::fflush(stdout);
            }
            if (std::find(req.stops.begin(), req.stops.end(), id) != req.stops.end()) {
                reason = "stop";
                break;
            }
            history.push(id);
        }
        if (stop) reason = "cancel";
        double prompt_ms = ms(start,prefilled), decode_ms = ms(prefilled,Clock::now());
        auto after = gpu.traffic();
        size_t lookup = after.lookups - pp.lookups, hits = lookup - (after.uploads - pp.uploads);
        if (stream) {
            auto disk = read_bytes();
            std::printf("DONE %zu %zu %.3f %.3f %s %d %d %zu %zu %zu %.1f %.1f\n", output.size(),
                        req.prompt.size(), prompt_ms, decode_ms, reason, accepted, proposed, reuse, hits, lookup,
                        double(after.bytes-before.bytes)/(1<<20), double(disk > io ? disk-io : 0)/(1<<20));
        } else {
            std::printf("prompt: %zu tokens in %.3f s (%.1f tok/s)\n", req.prompt.size(), prompt_ms/1000,
                        req.prompt.size()*1000/prompt_ms);
            if (output.size()>1) std::printf("decode: %zu tokens in %.3f s (%.1f tok/s)\n",
                    output.size()-1, decode_ms/1000, (output.size()-1)*1000/decode_ms);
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
            if (!(in >> word >> req.limit) || word != "GEN") throw std::invalid_argument("expected GEN and limit");
            req.stops = eos;
            while (in >> word) {
                auto eq = word.find('=');
                if (eq == std::string::npos) {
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
                else req.sampling.read_key(key,value.c_str());
            }
            generate(std::move(req),stop,true);
        } catch (const std::exception& e) {
            prefix.clear();
            std::printf("ERR %s\nDONE 0 0 0 0 cancel 0 0 0\n",e.what());
            std::fflush(stdout);
        }
    }
};
}

int run(const std::string& path, const std::string& tokens, int generate, int context, bool serve,
        std::vector<int> eos, Limits limits) {
    try {
        MtpClient worker;
        const char* head = std::getenv("NEMO_MTP_B50");
        limits.mtp = head && *head;
        if (limits.mtp) {
            if (limits.batch < 2 || context < 2) throw std::invalid_argument("MTP requires chunk and context >= 2");
            worker.start(head, context);
        }
        Engine gpu(path, context, limits);
        if (eos.empty()) eos.push_back(2);
        Session session{gpu, std::move(eos), {}, {}, limits.mtp ? &worker : nullptr, {}};
        if (serve) ik2_metal::serve(session, std::cin);
        else session.generate({generate, parse_ids(tokens),session.eos}, std::atomic_bool{false},false);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tintero: %s\n",e.what());
        return 1;
    }
}
} // namespace nemo
