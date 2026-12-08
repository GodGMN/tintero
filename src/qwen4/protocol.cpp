#include "protocol.hpp"
#include "gpu_engine.hpp"
#include "model.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace qwen4 {
namespace {

using Clock = std::chrono::steady_clock;
using ik2::engine::PenaltyHistory;
using ik2::engine::SampleCfg;

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::string_view(v) != "0";
}

bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !v || v[0] == '\0' || std::string_view(v) != "0";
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
    std::string image_file;
    int limit = 0;
    bool ablate = false;
    std::vector<int> prompt, stops;
    SampleCfg sampling;
    int64_t seed = -1;
};

// A picture as a prefix checkpoint tells it apart: where its rows go and a hash of them.
struct ImageKey {
    int first, count;
    size_t hash;
    bool operator==(const ImageKey& o) const { return first == o.first && count == o.count && hash == o.hash; }
};

ImageKey image_key(const ImageRows& image) {
    const std::string_view bytes(reinterpret_cast<const char*>(image.values.data()), image.values.size() * sizeof(float));
    return {image.first, image.count, std::hash<std::string_view>{}(bytes)};
}

struct Session {
    Weights& weights;
    std::unique_ptr<GpuModel> gpu_model;
    std::unique_ptr<Model> cpu_model;
    int context;
    std::vector<int> eos;
    std::mt19937_64 rng{std::random_device{}()};
    std::mt19937_64 draft_rng{std::random_device{}()};

    // TINTERO_QWEN4_PREFIX=1: the tokens of the last text prompt read in full. The model keeps
    // its state at the end of that prompt and at `prefix_boundary`, the last chunk boundary
    // before the end (0 when the prompt is a single chunk). Empty when nothing can be restored.
    std::vector<int> prefix;
    size_t prefix_boundary = 0;
    bool prefix_ablate = false;
    Vec prefix_logits;
    // What that prompt was read with besides its token IDs: rotary coordinates and a key per
    // picture (both empty for text).
    std::vector<std::array<int, 3>> prefix_positions;
    std::vector<ImageKey> prefix_images;

    // How many leading tokens of `prompt`, read with `plan`, give the model the same state as
    // the saved prompt, after the caller has checked its projection mode. Image pads are
    // one token ID for every picture, and a grid's shape moves the coordinates of the text
    // after it, so both are compared up to the first difference.
    size_t shared_prefix(const VisionPrompt& plan, const std::vector<ImageKey>& images,
                         const std::vector<int>& prompt) const {
        size_t shared = static_cast<size_t>(
            std::mismatch(prefix.begin(), prefix.end(), prompt.begin(), prompt.end()).first - prefix.begin());
        auto coordinates = [](const std::vector<std::array<int, 3>>& positions, size_t i) {
            const int at = static_cast<int>(i);
            return positions.empty() ? std::array<int, 3>{at, at, at} : positions[i];
        };
        for (size_t i = 0; i < shared; ++i) {
            if (coordinates(prefix_positions, i) != coordinates(plan.positions, i)) {
                shared = i;
                break;
            }
        }
        // Pictures are in prompt order, so the first one that differs ends the shared part.
        for (size_t k = 0; k < std::max(prefix_images.size(), images.size()); ++k) {
            const ImageKey* a = k < prefix_images.size() ? &prefix_images[k] : nullptr;
            const ImageKey* b = k < images.size() ? &images[k] : nullptr;
            const size_t first = std::min(a ? size_t(a->first) : shared, b ? size_t(b->first) : shared);
            if (first >= shared) break;
            if (!a || !b || !(*a == *b)) {
                shared = first;
                break;
            }
        }
        return shared;
    }

    bool image_input_enabled() const { return gpu_model && gpu_model->supports_images(); }

    void ready() {
        const int is_dflash = (gpu_model && gpu_model->has_dflash()) ? 1 : 0;
        const int is_mtp = (gpu_model && gpu_model->has_draft() && !is_dflash) ? 1 : 0;
        const int has_ablate = (gpu_model && gpu_model->supports_ablate()) ? 1 : 0;
        std::printf("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=1 cache_slots=1 "
                    "image_input=%s dflash=%d mtp=%d ablate=%d ablate_per_request=%d ctx=%d\nREADY %d stop\n",
                    image_input_enabled() ? "sve1" : "off", is_dflash, is_mtp, has_ablate, has_ablate, context, context);
        std::fflush(stdout);
    }

    void reset_model() {
        if (gpu_model) gpu_model->reset();
        else cpu_model->reset();
    }

    Vec step_model(int token, bool need_logits, CandidateRows* compact = nullptr) {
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
        if (!req.image_file.empty() && !image_input_enabled())
            throw std::invalid_argument("Qwen4 images require native 35B-A3B CUDA without MTP");
        if (req.ablate && (!gpu_model || !gpu_model->supports_ablate()))
            throw std::invalid_argument("Qwen4 ablate: no block direction loaded");
        const auto start = Clock::now();
        const size_t total = req.prompt.size();
        const size_t chunk_sz = gpu_model ? static_cast<size_t>(gpu_model->prefill_chunk_size()) : 1;
        const bool cache = stream && gpu_model && env_flag("TINTERO_QWEN4_PREFIX");
        // Read before the model changes, so a bad embeddings file leaves the checkpoint usable.
        VisionPrompt plan;
        if (!req.image_file.empty()) {
            std::ifstream in(req.image_file, std::ios::binary);
            if (!in) throw std::invalid_argument("cannot open image embeddings");
            plan = read_images(in, req.prompt, req.limit, static_cast<int>(weights.dims("token_embd.weight")[0]));
        }
        if (gpu_model) gpu_model->set_ablate(req.ablate);
        CandidateRows candidates;
        const bool use_top20 = gpu_model && env_flag_default_on("TINTERO_QWEN4_TOP20") &&
                               !req.sampling.penalizes() && (req.sampling.temp <= 0 ||
                               (req.sampling.top_k > 0 && req.sampling.top_k <= 20));
        auto* compact = use_top20 ? &candidates : nullptr;
        const char* dump_path = std::getenv("TINTERO_QWEN4_DUMP_LOGITS");
        // A checkpoint can be used later with different penalties. Keep its full last row.
        auto* prompt_candidates = cache || (dump_path && *dump_path) ? nullptr : compact;
        using Point = GpuModel::PrefixPoint;
        size_t reused = 0;
        Vec logits;
        std::vector<ImageKey> images;
        if (cache) {
            for (const ImageRows& image : plan.images) images.push_back(image_key(image));
        }
        const size_t shared = cache && prefix_ablate == req.ablate ? shared_prefix(plan, images, req.prompt) : 0;
        // The coordinates of a checkpoint saved by this request. The rows go to the model.
        std::vector<std::array<int, 3>> positions;
        if (cache && !images.empty()) positions.assign(plan.positions.begin(), plan.positions.begin() + total);
        if (cache && shared == total && prefix.size() == total) {
            reused = gpu_model->restore_prefix(Point::PromptEnd);
            logits = prefix_logits;
        } else {
            // A longer last chunk can select a different math kernel, so the model continues
            // only from a chunk boundary, where the remaining chunks match a cold prefill: the
            // end of the old prompt when it is one and the new prompt extends it, otherwise
            // the saved boundary when the prompts agree up to it. KV rows and finished index
            // pools below either point are still those of the shared tokens.
            const bool from_end = shared && shared == prefix.size() && shared % chunk_sz == 0;
            const bool from_boundary = !from_end && prefix_boundary && shared >= prefix_boundary && total > prefix_boundary;
            // Reading on overwrites KV rows and both saved states. Forget the old prompt first,
            // so a request that fails or is cancelled part-way leaves nothing to restore.
            prefix.clear();
            if (from_end) reused = gpu_model->restore_prefix(Point::PromptEnd);
            else if (from_boundary) reused = gpu_model->restore_prefix(Point::ChunkBoundary);
            else reset_model();
        }
        if (!plan.images.empty()) gpu_model->set_image_prompt(std::move(plan));
        if (req.seed >= 0) {
            rng.seed(static_cast<uint64_t>(req.seed));
            draft_rng.seed(static_cast<uint64_t>(req.seed) ^ 0x9e3779b97f4a7c15ULL);
        }
        PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        if (gpu_model) {
            // The last chunk boundary before the end of the prompt.
            const size_t boundary = (total - 1) / chunk_sz * chunk_sz;
            const size_t step_w = static_cast<size_t>(gpu_model->prefill_window_size());
            size_t read = reused;
            for (size_t off = reused; off < total && !stop; off += step_w) {
                if (cache && off && off == boundary) gpu_model->save_prefix(Point::ChunkBoundary);
                const size_t n = std::min(step_w, total - off);
                const bool is_last = (off + n == total);
                const int ckpt_at = (cache && boundary > off && boundary < off + n)
                    ? static_cast<int>(boundary - off) : -1;
                logits = gpu_model->prefill_chunk(req.prompt.data() + off, static_cast<int>(n),
                                                  is_last && (req.limit > 0 || cache), ckpt_at, prompt_candidates);
                read = off + n;
                if (stream) {
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    std::printf("PP %zu %zu %.3f %.1f %zu\n", read, total, ms, 1000. * (read - reused) / ms, reused);
                    std::fflush(stdout);
                }
            }
            if (stream && reused == total) {
                std::printf("PP %zu %zu 0 0 %zu\n", total, total, reused);
                std::fflush(stdout);
            }
            if (cache && reused < total && read == total && !stop) {
                const size_t bytes = gpu_model->save_prefix(Point::PromptEnd);
                prefix = req.prompt;
                prefix_ablate = req.ablate;
                prefix_positions = std::move(positions);
                prefix_images = std::move(images);
                prefix_boundary = boundary;
                prefix_logits = logits;
                std::fprintf(stderr, "qwen4 prefix: %zu tokens, %zu reused, %zu images, %zu device bytes\n", total, reused,
                             prefix_images.size(), bytes);
            }
        } else {
            for (size_t i = 0; i < req.prompt.size() && !stop; ++i) {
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
        const bool dflash_drafting = gpu_model && gpu_model->has_dflash();
        const int draft_steps = (drafting && !dflash_drafting) ? std::max(1, gpu_model->draft_steps()) : 0;
        int drafted = 0, accepted = 0;
        int spec_rounds = 0;
        int acc_hist[8] = {};
        double spec_draft_ms = 0.0, spec_verify_ms = 0.0, spec_keep_ms = 0.0;
        auto pick = [&](const float* row) {
            if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid Qwen4 output logits");
            auto cands = ik2::engine::logit_candidates(row, static_cast<int>(vocab), req.sampling, history);
            return ik2::engine::pick_weighted(cands, req.sampling, rng);
        };
        auto pick_row = [&](const Vec& full, int row) {
            if (!compact) return pick(full.data() + size_t(row) * vocab);
            auto& available = candidates.at(row);
            if (available.empty()) throw std::runtime_error("invalid Qwen4 output logits");
            return ik2::engine::pick_weighted(available, req.sampling, rng);
        };
        auto dist_row = [&](const Vec& full, int row) {
            if (!compact) {
                const float* ptr = full.data() + size_t(row) * vocab;
                if (!std::all_of(ptr, ptr + vocab, [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("invalid Qwen4 output logits");
                auto cands = ik2::engine::logit_candidates(ptr, static_cast<int>(vocab), req.sampling, history);
                return ik2::engine::sample_dist(cands, req.sampling);
            }
            auto available = candidates.at(row);
            if (available.empty()) throw std::runtime_error("invalid Qwen4 output logits");
            return ik2::engine::sample_dist(available, req.sampling);
        };
        auto sample_from_dist = [](const std::vector<std::pair<int, double>>& dist, std::mt19937_64& gen) {
            double total = 0.0;
            for (const auto& [tid, pr] : dist) if (pr > 0.0) total += pr;
            if (total <= 0.0) return dist.front().first;
            double draw = std::uniform_real_distribution<double>(0.0, total)(gen);
            for (const auto& [tid, pr] : dist) {
                if (pr <= 0.0) continue;
                draw -= pr;
                if (draw <= 0.0) return tid;
            }
            for (auto it = dist.rbegin(); it != dist.rend(); ++it) {
                if (it->second > 0.0) return it->first;
            }
            return dist.front().first;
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
            if (dflash_drafting) {
                const size_t read = req.prompt.size() + out.size() - 1;
                const int ctx_room = static_cast<int>(static_cast<size_t>(context) - read) - 1;
                const int lim_room = limit - static_cast<int>(out.size()) - 1;
                const bool draft_n_override = std::getenv("TINTERO_QWEN4_DRAFT_N") != nullptr;
                const int default_n = (!draft_n_override && req.sampling.temp > 0.0)
                    ? std::min(gpu_model->draft_max_tokens(), 5)
                    : gpu_model->draft_max_tokens();
                const int n_draft = std::min({default_n, ctx_room, lim_room});
                if (n_draft <= 0) {
                    const int one[1] = {id};
                    const Vec rows = gpu_model->verify(one, 1, compact);
                    gpu_model->keep(1);
                    id = pick_row(rows, 0);
                    continue;
                }
                const bool sample_draft = (req.sampling.temp > 0.0) && !env_flag("TINTERO_QWEN4_DFLASH_GREEDY");
                double uniforms[8] = {};
                if (sample_draft) {
                    std::uniform_real_distribution<double> udist(0.0, 1.0);
                    for (int k = 0; k < n_draft; ++k) uniforms[k] = udist(draft_rng);
                }
                const auto t_d0 = Clock::now();
                const DraftBatch batch = gpu_model->draft_block(
                    id, n_draft, sample_draft ? req.sampling.temp : 0.0, sample_draft ? uniforms : nullptr);
                const auto t_d1 = Clock::now();
                const int got = static_cast<int>(batch.steps.size());
                int seq[9];
                seq[0] = id;
                for (int k = 0; k < got; ++k) seq[k + 1] = batch.steps[k].token;
                const Vec rows = gpu_model->verify(seq, got + 1, compact);
                const auto t_v1 = Clock::now();

                int kept = 1;
                int next_id = -1;
                bool finished = false;
                int acc_this = 0;
                if (req.sampling.temp <= 0.0) {
                    for (int j = 0; j < got; ++j) {
                        const int target_tok = pick_row(rows, j);
                        ++drafted;
                        if (target_tok != seq[j + 1]) {
                            next_id = target_tok;
                            break;
                        }
                        ++accepted;
                        ++acc_this;
                        kept = j + 2;
                        if (!emit(target_tok) || static_cast<int>(out.size()) >= limit) {
                            finished = true;
                            break;
                        }
                    }
                    if (!finished && next_id < 0) next_id = pick_row(rows, got);
                } else {
                    for (int j = 0; j < got; ++j) {
                        auto p = dist_row(rows, j);
                        ++drafted;
                        const int d_tok = seq[j + 1];
                        double pd = 0.0;
                        for (const auto& [tid, pr] : p) {
                            if (tid == d_tok) { pd = pr; break; }
                        }
                        bool ok = false;
                        if (batch.probabilistic) {
                            const auto& st = batch.steps[j];
                            double qd = 0.0;
                            for (int k = 0; k < st.n_candidates; ++k) {
                                if (st.cand_ids[k] == d_tok) { qd = st.cand_probs[k]; break; }
                            }
                            if (qd > 0.0 && (pd >= qd || std::uniform_real_distribution<double>(0.0, 1.0)(rng) * qd < pd)) {
                                ok = true;
                            } else {
                                for (auto& [tid, pr] : p) {
                                    for (int k = 0; k < st.n_candidates; ++k) {
                                        if (st.cand_ids[k] == tid) {
                                            pr = std::max(0.0, pr - st.cand_probs[k]);
                                            break;
                                        }
                                    }
                                }
                                next_id = sample_from_dist(p, rng);
                            }
                        } else {
                            if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < pd) {
                                ok = true;
                            } else {
                                for (auto& [tid, pr] : p) {
                                    if (tid == d_tok) { pr = 0.0; break; }
                                }
                                next_id = sample_from_dist(p, rng);
                            }
                        }
                        if (!ok) break;
                        ++accepted;
                        ++acc_this;
                        kept = j + 2;
                        if (!emit(d_tok) || static_cast<int>(out.size()) >= limit) {
                            finished = true;
                            break;
                        }
                    }
                    if (!finished && next_id < 0) {
                        auto p_bonus = dist_row(rows, got);
                        next_id = sample_from_dist(p_bonus, rng);
                    }
                }
                const auto t_k0 = Clock::now();
                gpu_model->keep(kept);
                const auto t_k1 = Clock::now();
                ++spec_rounds;
                if (acc_this < 8) ++acc_hist[acc_this];
                spec_draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                spec_verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
                spec_keep_ms += std::chrono::duration<double, std::milli>(t_k1 - t_k0).count();
                if (finished) break;
                id = next_id;
                continue;
            }
            // The MTP head proposes up to `draft_steps` tokens after `id`. The model reads them
            // together, and every matching prefix stands.
            const size_t read = req.prompt.size() + out.size() - 1;
            const int max_ctx_drafts = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(draft_steps),
                (static_cast<size_t>(context) > read + 1) ? (static_cast<size_t>(context) - read - 1) : 0));
            const int max_lim_drafts = std::max(0, limit - static_cast<int>(out.size()) - 1);
            const int want_drafts = std::min(max_ctx_drafts, max_lim_drafts);
            const auto t_d0 = Clock::now();
            const std::vector<int> proposed = gpu_model->draft_multi(id, std::max(1, want_drafts));
            const auto t_d1 = Clock::now();
            int batch[4];
            batch[0] = id;
            int usable_drafts = 0;
            for (int j = 0; j < want_drafts && j < static_cast<int>(proposed.size()) && usable_drafts < 3; ++j) {
                const int d = proposed[j];
                if (d < 0 || d >= vocab) break;
                batch[1 + usable_drafts++] = d;
            }
            const Vec rows = gpu_model->verify(batch, 1 + usable_drafts, compact);
            const auto t_v1 = Clock::now();
            int acc = 0;
            int next = pick_row(rows, 0);
            bool stopped = false;
            while (acc < usable_drafts && next == batch[1 + acc]) {
                ++acc;
                if (!emit(next) || static_cast<int>(out.size()) >= limit) {
                    stopped = true;
                    break;
                }
                next = pick_row(rows, acc);
            }
            drafted += usable_drafts;
            accepted += acc;
            const auto t_k0 = Clock::now();
            gpu_model->keep(1 + acc);
            const auto t_k1 = Clock::now();
            ++spec_rounds;
            if (acc < 8) ++acc_hist[acc];
            spec_draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
            spec_verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
            spec_keep_ms += std::chrono::duration<double, std::milli>(t_k1 - t_k0).count();
            if (stopped) break;
            id = next;
        }
        if (stop) reason = "cancel";
        if (spec_rounds > 0 && (env_flag("TINTERO_QWEN4_SPEC_STATS") || env_flag("TINTERO_QWEN4_PROFILE"))) {
            std::fprintf(stderr,
                         "qwen4 spec: mode=%s rounds=%d drafted=%d accepted=%d acc_per_step=%.3f "
                         "t_draft_ms=%.3f t_verify_ms=%.3f t_keep_ms=%.3f hist=%d,%d,%d,%d,%d,%d,%d,%d\n",
                         dflash_drafting ? "dflash2" : "mtp", spec_rounds, drafted, accepted,
                         double(accepted) / double(spec_rounds),
                         spec_draft_ms / double(spec_rounds),
                         spec_verify_ms / double(spec_rounds),
                         spec_keep_ms / double(spec_rounds),
                         acc_hist[0], acc_hist[1], acc_hist[2], acc_hist[3],
                         acc_hist[4], acc_hist[5], acc_hist[6], acc_hist[7]);
            std::fflush(stderr);
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefilled).count();
        if (stream) {
            std::printf("DONE %zu %zu %.3f %.3f %s %d %d %zu\n", out.size(), req.prompt.size(), prompt_ms, decode_ms, reason,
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
            const auto end = line.find_last_not_of(" \t\r");
            const auto last = line.find_last_of(" \t", end);
            if (last == std::string::npos) throw std::invalid_argument("missing Qwen4 prompt");
            std::istringstream input(line.substr(0, last));
            std::string word;
            Request req;
            if (!(input >> word) || (word != "GEN" && word != "GENI") || !(input >> req.limit))
                throw std::invalid_argument("expected GEN or GENI with a generation limit");
            const bool image = word == "GENI";
            req.stops = eos;
            while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
                const auto offset = input.tellg();
                input >> word;
                const auto eq = word.find('=');
                if (eq == std::string::npos || word.find_first_of("/\\") < eq) {
                    if (!image) throw std::invalid_argument("unexpected argument in GEN");
                    input.seekg(offset);
                    std::getline(input, req.image_file);
                    break;
                }
                const auto key = word.substr(0, eq), value = word.substr(eq + 1);
                if (key == "stop_token") req.stops.push_back(parse_int(value));
                else if (key == "seed") req.seed = std::stoll(value);
                else if (key == "ablate") {
                    if (value != "0" && value != "1")
                        throw std::invalid_argument("Qwen4 ablate: expected 0 or 1");
                    req.ablate = value == "1";
                } else req.sampling.read_key(key, value.c_str());
            }
            if (image && req.image_file.empty()) throw std::invalid_argument("GENI requires an SVE1 file");
            req.prompt = token_ids(std::string_view(line).substr(last + 1, end - last));
            generate(req, stop, true);
        } catch (const std::exception& e) {
            prefix.clear();   // The model may have stopped anywhere.
            std::printf("ERR %s\nDONE 0 0 0 0 cancel 0 0 0\n", e.what());
            std::fflush(stdout);
        }
    }
};

} // namespace

int run(const std::string& path, const std::string& draft_path, const std::string& tokens, int generate,
        int context, bool serve, const std::vector<int>& eos, const std::vector<std::string>& lora_args) {
    try {
        Weights weights(path, draft_path, lora_args);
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
