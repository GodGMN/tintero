#include "protocol.hpp"
#include "engine.hpp"
#include "vision.hpp"
#include "model.hpp"
#include "mtp_client.hpp"
#include "prefix_cache.hpp"
#include "suffix_draft.hpp"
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

    MtpClient* mtp;
    int steps;
    std::vector<float> prefix_state;

    SpecController spec;

    void ready() {
        std::printf("INFO engine=nemochonk-native engine_kind=nemochonk model=NemoChonk gpus=%d "
                    "cache_slots=1 active_slots=1 image_input=%s dflash=0 mtp=%d logit_bias=1 "
                    "experts_total=14336 expert_cache_mib=%zu prefix_ram_mib=%zu ctx=%d\n"
                    "READY %d stop\n", mtp && !mtp->local_gpu ? 2 : 1, mtp ? "off" : "sve1", steps, gpu.cache_bytes() >> 20,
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
        if (mtp && !reuse) prefix_state.assign(width, 0.f);
        auto progress = [&](size_t count) {
            pos += count;
            if (stream) {
                double elapsed = std::max(.001, ms(start, Clock::now()));
                std::printf("PP %zu %zu %.3f %.1f %zu\n", pos, req.prompt.size(), elapsed,
                            (pos-reuse)*1000.0/elapsed, reuse);
                std::fflush(stdout);
            }
        };
        if (mtp && pos < req.prompt.size()) {
            logits = gpu.prefill_mtp(std::span(req.prompt).subspan(pos), prefix_state, stop,
                [&](std::span<const int> ids, std::span<const float> rows) {
                    // Each state precedes its token. Keep the two spans in
                    // lockstep even when the target outgrows a worker frame.
                    for (size_t i = 0; i < ids.size(); i += mtp_batch) {
                        auto frame = ids.subspan(i, std::min<size_t>(mtp_batch, ids.size()-i));
                        mtp->update(pos+int(i), frame, rows.subspan(i*width, frame.size()*width), 0);
                    }
                    prefix.advance(gpu, ids, req.prompt);
                    progress(ids.size());
                });
            // Include the last KV update in prefill time and drain even on STOP.
            mtp->finish_prefill();
        } else {
            while (pos < req.prompt.size() && !stop) {
                const auto ids = std::span<const int>(req.prompt).subspan(pos, prefix.next(req.prompt.size()));
                const bool last = pos+ids.size() == req.prompt.size();
                logits = images.empty() ? gpu.forward(ids, last) : gpu.prefill_images(ids, last, images);
                prefix.advance(gpu, ids, req.prompt);
                progress(ids.size());
            }
        }
        if (stream && pos == req.prompt.size()) prefix.finish(gpu, logits);
        // The draft rows and the carried target state follow one prompt only. After STOP start over.
        else if (mtp) prefix.invalidate();
        if (stream && prefix.enabled())
            std::fprintf(stderr, "NemoChonk prefix: source=%s reused=%zu/%zu restore_ms=%.1f marks=%zu ram_mib=%zu\n",
                         name(prefix.source()), reuse, req.prompt.size(), restore_ms, prefix.marks(), prefix.bytes() >> 20);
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
        std::vector<float> states;
        int accepted = 0, proposed = 0;
        const bool greedy = req.sampling.temp == 0 && !req.sampling.penalizes() && req.bias.empty();
        std::array<int,hip_verify_rows> window{}, winners{}, next{};
        MtpOverlap overlap(mtp ? mtp->overlap : OverlapMode::off);
        MtpSelection selection(mtp ? mtp->policy : DraftPolicy::always);
        bool ahead = false, aligned = false, reuse_window = false;
        int launched = 0, reused = 0, skipped = 0;
        const bool track = greedy && spec.config().enabled && images.empty();
        const bool suffix = track && !mtp;
        const bool hybrid = track && mtp;
        if (track) spec.start_request(req.prompt);
        int row = 0, drafts = 0;
        for (int i = 0; i < req.limit && !stop && (i || !logits.empty()); ++i) {
            if (i && !drafts) {
                const auto action = mtp && i+1 < req.limit ? selection.next(req.limit-i)
                                                           : MtpSelection::Action::target;
                const auto started = Clock::now();
                if (suffix) drafts = spec.propose_next(req.limit-i-1, window.data()+1);
                if (drafts) {
                    window[0] = output.back();
                    proposed += drafts;
                    gpu.verify_greedy(std::span(window).first(1+drafts), {}, std::span(winners).first(1+drafts));
                    int matched = 0;
                    while (matched < drafts && winners[matched] == window[matched+1]) ++matched;
                    spec.record_verify(drafts, matched, ms(started, Clock::now()));
                } else if (action == MtpSelection::Action::draft) {
                    // Rebuild speculative KV entries from the accepted target
                    // states and append the new anchor in the same update.
                    drafts = std::min(steps, req.limit-i-1);
                    // A one-step window leaves time for a fresh three-token
                    // chain during verification, even on a lookahead hit.
                    bool eligible = (!reuse_window || steps == 1) && req.limit-i >= 2*(steps+1);
                    ahead = eligible && overlap.launch(gpu.position()+1+drafts, req.limit-i, steps);
                    if (eligible && !ahead) ++skipped;
                    aligned = true;
                    if (reuse_window) {
                        window = next;
                        ++reused;
                    }
                    if (!reuse_window || ahead) {
                        int count = int(previous.size()/width);
                        window[0] = output.back();
                        // An exact suffix match can replace a neural proposal.
                        // Still update the head KV with the new target states.
                        auto chain = std::span(window).subspan(1, std::min(hip_verify_rows-1, req.limit-i-1));
                        const int copied = hybrid ? spec.hybrid_copy(chain) : 0;
                        if (copied) drafts = copied;
                        mtp->update(gpu.position()+1-count, std::span(output).last(count), previous,
                                    copied ? 0 : ahead ? -drafts : drafts);
                        previous.clear();
                        if (!reuse_window && !copied) {
                            drafts = mtp->read_drafts(std::span(window).subspan(1,drafts));
                            if (hybrid) drafts += spec.extend_mtp(chain.first(drafts), chain.subspan(drafts));
                        }
                    }
                    proposed += drafts;
                    states.resize((1+drafts)*width);
                    auto input = std::span(window).first(1+drafts);
                    if (greedy) gpu.verify_greedy(input, states, std::span(winners).first(input.size()));
                    else logits = gpu.verify(input, states);
                    // Drain before a stop, cancellation or prefix replay can
                    // leave the second reply on the socket.
                    if (ahead) {
                        if (reuse_window) {
                            int fresh;
                            mtp->read_drafts(std::span(&fresh, 1));
                            aligned = fresh == window[1];
                        }
                        mtp->read_drafts(std::span(next).first(input.size()));
                        ++launched;
                    }
                } else {
                    // While paused, collect exactly the shifted target states
                    // needed to rebuild the missing draft KV range in one update.
                    std::span<float> state;
                    if (action == MtpSelection::Action::retain_state) {
                        previous.resize(previous.size()+width);
                        state = std::span(previous).last(width);
                    }
                    if (greedy) winners[0] = gpu.decode_greedy(output.back(), state);
                    else logits = gpu.forward(std::span(output).last(1), true, state);
                    if (suffix) spec.record_serial(ms(started, Clock::now()));
                    if (!mtp) prefix.decoded(output.back());
                }
            }
            // Only target rows are sampled. The row after the last accepted
            // draft also supplies the next anchor without another GPU pass.
            int id;
            if (thinking && req.think_budget > 0 && thought >= req.think_budget) {
                id = req.think_end;
            } else if (i && greedy) {
                id = winners[row];
            } else {
                auto scores = std::span(logits).subspan(row*vocab, vocab);
                for (auto [token, bias] : req.bias) scores[token] += bias;
                if (req.sampling.temp == 0 && !req.sampling.penalizes()) {
                    id = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
                } else {
                    auto candidates = ik2::engine::logit_candidates(scores.data(), vocab, req.sampling, history);
                    id = ik2::engine::pick_weighted(candidates, req.sampling, rng);
                }
            }
            if (drafts && suffix) {
                prefix.decoded(window[row]);
                if (row < drafts && id == window[row+1]) {
                    ++accepted;
                    ++row;
                } else {
                    if (row < drafts) gpu.reject_draft(row);
                    row = drafts = 0;
                }
            } else if (drafts) {
                if (row < drafts && id == window[row+1]) {
                    ++accepted;
                    ++row;
                } else {
                    if (row < drafts) gpu.reject_draft(row);
                    // Reuse only if the entire window and predicted anchor
                    // agree with the target. Retain all states since the
                    // last worker update for the next KV repair.
                    reuse_window = ahead && aligned && row == drafts && id == next[0];
                    overlap.observe(ahead, reuse_window, row == drafts);
                    if (selection.observe(row, drafts, gpu.position())) {
                        reuse_window = false;
                        overlap = MtpOverlap(mtp->overlap);
                    }
                    previous.insert(previous.end(), states.begin(), states.begin()+(row+1)*width);
                    row = drafts = 0;
                }
            }
            if (id == 34) thinking = true;
            else if (id == req.think_end) thinking = false;
            else if (thinking) ++thought;
            output.push_back(id);
            if (track) spec.commit_token(id);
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
        if (hybrid) mtp->finish_prefill();
        if (suffix && drafts) gpu.reject_draft(row-1);
        if (stop) reason = "cancel";
        double prompt_ms = ms(start,prefilled), decode_ms = ms(prefilled,Clock::now());
        if (mtp && mtp->overlap != OverlapMode::off && std::getenv("NEMO_MTP_STATS"))
            std::fprintf(stderr, "MTP lookahead reused=%d launched=%d skipped=%d\n", reused, launched, skipped);
        if (mtp && mtp->policy == DraftPolicy::adaptive && std::getenv("NEMO_MTP_STATS"))
            std::fprintf(stderr, "MTP policy pauses=%d skipped=%d retries=%d accepted=%d proposed=%d\n",
                         selection.pauses, selection.skipped, selection.retries, accepted, proposed);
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
            if (!(in >> word >> req.limit) || (word != "GEN" && word != "GENI"))
                throw std::invalid_argument("expected GEN or GENI and limit");
            const bool image = word == "GENI";
            if (image && mtp) throw std::invalid_argument("Pixtral requires MTP off");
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
        MtpClient worker;
        const char* head = std::getenv("NEMO_MTP_B50");
        if (const char* local = std::getenv("NEMO_MTP_HIP"); local && *local) {
            if (head && *head) throw std::invalid_argument("select only one NemoChonk MTP worker");
            worker.local_gpu = true;
            head = local;
        }
        if (head && *head) {
            auto depth = std::getenv("NEMO_MTP_STEPS");
            limits.mtp_steps = depth ? number(depth) : 1;
            if (limits.mtp_steps < 1 || limits.mtp_steps > 7)
                throw std::invalid_argument("NEMO_MTP_STEPS must be between 1 and 7");
            if (std::min(limits.batch, context) <= limits.mtp_steps)
                throw std::invalid_argument("MTP needs chunk and context larger than draft depth");
            if (auto flag = std::getenv("NEMO_MTP_OVERLAP")) worker.overlap = parse_overlap(flag);
            if (auto flag = std::getenv("NEMO_MTP_POLICY")) worker.policy = parse_draft_policy(flag);
            if (limits.mtp_steps > 3 && (!worker.local_gpu || worker.overlap != OverlapMode::off))
                throw std::invalid_argument("more than three MTP steps require serial HIP");
            worker.start(head, context, limits.mtp_steps);
        }
        auto cfg = SpecConfig::from_env();
        const bool serial_hip = worker.local_gpu && worker.overlap == OverlapMode::off;
        cfg.enabled = cfg.enabled && (!limits.mtp_steps || serial_hip) && std::min(context, limits.batch) > 1;
        if (cfg.enabled) {
            cfg.max_draft = std::min({cfg.max_draft, context-1, limits.batch-1});
            limits.suffix_steps = cfg.max_draft;
        }
        Engine gpu(path, context, limits);
        if (eos.empty()) eos.push_back(2);
        // The MTP worker keeps its own rows for one conversation, so it reuses the last prompt only.
        const bool reuse = serve && !limits.mtp_steps;
        const PrefixOptions options = reuse ? prefix_options() : PrefixOptions{};
        tintero::PrefixArchive archive;
        if (reuse)
            archive.open({path}, "nemochonk/1/" + std::to_string(gpu.batch_size()) + "/" +
                         std::to_string(options.turns), gpu.capacity(), gpu.state_bytes(), true);
        PrefixCache prefix(options, gpu.batch_size(), archive ? &archive : nullptr);
        Session session{gpu, std::move(eos), prefix, limits.mtp_steps ? &worker : nullptr, limits.mtp_steps, {}, SpecController(cfg)};
        if (serve) ik2_metal::serve(session, std::cin);
        else session.generate({generate, parse_ids(tokens),session.eos}, std::atomic_bool{false},false);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tintero: %s\n",e.what());
        return 1;
    }
}
} // namespace nemo
