#include "protocol.hpp"
#include "deep_spec.hpp"
#include "mtp_depth.hpp"
#include "draft_vocab.hpp"
#include "gpu_engine.hpp"
#include "model.hpp"
#include "suffix_draft.hpp"
#include "system_prefix.hpp"
#include "prefix_windows.hpp"
#include "../ik2/ik2_metal_dispatch.h"
#include "../ik2/ik2_sampler.hpp"
#include "../json_grammar.hpp"
#include "../spec_metrics.hpp"
#include "../prefix_store.hpp"
#include "../prefix_archive.hpp"
#include "../prefix_identity.hpp"
#include "../systemone/score_profile.hpp"
#include "../systemone/score_session.hpp"
#include "../utf8_path.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <coroutine>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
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

// Decoded rows and partial prompt tiles can have a different reduction
// order from a cold prefill. In split mode replay the unfinished chunk
// from its checkpoint unless the caller explicitly requests live turns.
bool prefix_turn_enabled(const GpuModel& gpu) {
    return gpu.split_prompt_gemm() ? env_flag("TINTERO_QWEN4_PREFIX_TURN")
                                   : env_flag_default_on("TINTERO_QWEN4_PREFIX_TURN");
}

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    return (end && *end == '\0') ? static_cast<int>(val) : fallback;
}

double dflash_min_p() {
    const char* value = std::getenv("TINTERO_QWEN4_DFLASH_MIN_P");
    if (!value) return 0.0;
    char* end = nullptr;
    const double p = std::strtod(value, &end);
    return end != value && *end == 0 && p > 0.0 && p <= 1.0 ? p : 0.0;
}

int parse_int(std::string_view text) {
    int value;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid integer in Qwen4 request");
    return value;
}

int env_int(const char* name, int fallback, int maximum) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    const int parsed = parse_int(value);
    if (parsed < 0 || parsed > maximum || (fallback > 0 && parsed == 0))
        throw std::invalid_argument(std::string("invalid value for ") + name);
    return parsed;
}

uint64_t parse_generation(std::string_view text) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid LoRA generation");
    return value;
}

std::string decode_lora_spec(std::string_view hex) {
    if (hex.empty() || hex.size() % 2) throw std::invalid_argument("invalid LoRA path encoding");
    std::string spec;
    for (size_t i = 0; i < hex.size(); i += 2) {
        unsigned value = 0;
        const auto* end = hex.data() + i + 2;
        const auto parsed = std::from_chars(end - 2, end, value, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value < 32)
            throw std::invalid_argument("invalid LoRA path encoding");
        spec.push_back(static_cast<char>(value));
    }
    return spec;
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

struct Request {
    bool ablate = false;
    uint64_t lora_generation = 0;
    std::string image_file;
    std::string system_hint;
    std::string cache_salt;
    std::string json_schema_hex;
    std::optional<tintero::json_grammar::CompiledSchema> compiled_schema;
    bool grammar_in_think = false;
    int grammar_think_start = -1;
    int grammar_think_end = -1;
    int limit = 0;
    std::vector<int> prompt, stops;
    SampleCfg sampling;
    int64_t seed = -1;
    VisionPrompt vision;
    std::vector<ImageKey> images;
#ifdef TINTERO_HAVE_MONGRELKV
    bool has_mongrel_kv = false;
    tintero::mongrelkv::LoadRequest mk_req;
    std::string mk_inline_b64;
#endif
};

constexpr int kMaxVerifyTokens = 16;
constexpr int kMaxMtpDrafts = kMaxVerifyTokens - 1;

struct BatchYield {
    enum class Kind { Prefill, Decode, Draft, Verify };
    Kind kind = Kind::Prefill;
    int slot = -1;
    uint64_t lora_generation = 0;
    int tokens[kMaxVerifyTokens] = {};
    int count = 0;
    Vec* logits = nullptr;
    CandidateRows* candidates = nullptr;
    bool greedy = false;

    GpuModel::DraftRow draft{};

    static BatchYield prefill(int slot, uint64_t lora_gen) {
        return {Kind::Prefill, slot, lora_gen, {}, 0, nullptr, nullptr, false};
    }
    static BatchYield decode(int slot, uint64_t lora_gen, int token, Vec* logits, CandidateRows* candidates,
                             bool greedy = false) {
        BatchYield y{Kind::Decode, slot, lora_gen, {}, 1, logits, candidates, greedy};
        y.tokens[0] = token;
        return y;
    }
    static BatchYield verify(int slot, uint64_t lora_gen, const int* toks, int count, Vec* logits,
                             CandidateRows* candidates, bool greedy = false) {
        BatchYield y{Kind::Verify, slot, lora_gen, {}, count, logits, candidates, greedy};
        std::copy_n(toks, count, y.tokens);
        return y;
    }
};

struct Generation {
    struct promise_type {
        BatchYield step;
        std::exception_ptr failure;
        Generation get_return_object() {
            return Generation{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(BatchYield next) noexcept {
            step = next;
            return {};
        }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { failure = std::current_exception(); }
    };
    using Handle = std::coroutine_handle<promise_type>;
    explicit Generation(Handle h) : task(h) {}
    Generation(Generation&& other) noexcept : task(std::exchange(other.task, {})) {}
    ~Generation() { if (task) task.destroy(); }

    void advance() {
        task.resume();
        if (task.promise().failure) std::rethrow_exception(task.promise().failure);
    }
    Handle task;
};

// System One SCORE engine adapter over the GPU model.  The prefix snapshot
// uses the per-sequence window state (recurrent/PLE state in host RAM) while
// keeping KV rows in the active sequence, so it never touches the two GEN
// prefix checkpoint slots (save_prefix/restore_prefix).  Full float32 logits
// come from the full output head: prefill_chunk(..., logits=true, compact=null)
// and download_last_logits_row() as a fallback.
class GpuScoreEngine final : public systemone::ScoreEngine {
public:
    GpuScoreEngine(GpuModel& gpu, int vocab, bool allow_snapshot = true)
        : gpu_(gpu), vocab_(vocab), allow_snapshot_(allow_snapshot) {}
    bool supports_snapshot() const override { return allow_snapshot_; }
    void reset() override {
        gpu_.reset();
        last_.clear();
    }
    void prefill(const int* tokens, int count, bool want_logits) override {
        if (count <= 0) return;
        const bool prof = systemone::profile::enabled();
        const double t0 = prof ? systemone::profile::now_us() : 0.0;
        Vec out = gpu_.prefill_chunk(tokens, count, want_logits, -1, nullptr, -1, 0);
        if (prof) {
            systemone::profile::log_line(
                "engine_phase req=%llu name=prefill_chunk tokens=%d want_logits=%d host_us=%.1f out=%zu vocab=%d",
                static_cast<unsigned long long>(systemone::profile::current_request_id()), count,
                want_logits ? 1 : 0, systemone::profile::now_us() - t0, out.size(), vocab_);
        }
        if (want_logits) {
            if (out.size() == static_cast<size_t>(vocab_)) {
                last_ = std::move(out);
            } else {
                const double d0 = prof ? systemone::profile::now_us() : 0.0;
                last_ = gpu_.download_last_logits_row(0);
                if (prof) {
                    systemone::profile::log_line(
                        "engine_phase req=%llu name=logits_download_fallback bytes=%zu us=%.1f",
                        static_cast<unsigned long long>(systemone::profile::current_request_id()),
                        last_.size() * sizeof(float), systemone::profile::now_us() - d0);
                }
            }
            if (last_.size() < static_cast<size_t>(vocab_))
                throw std::runtime_error("Qwen4 SCORE: full logits row is shorter than vocabulary");
        }
    }
    const std::vector<float>& read_logits() const override { return last_; }
    void save_state() override {
        const bool prof = systemone::profile::enabled();
        const double t0 = prof ? systemone::profile::now_us() : 0.0;
        saved_pos_ = gpu_.position();
        if (saved_pos_ > 0) saved_ = gpu_.save_window_state(saved_pos_);
        else saved_.clear();
        has_saved_ = true;
        if (prof) {
            systemone::profile::log_line(
                "engine_phase req=%llu name=save_state pos=%d bytes=%zu host_us=%.1f",
                static_cast<unsigned long long>(systemone::profile::current_request_id()), saved_pos_,
                saved_.size(), systemone::profile::now_us() - t0);
        }
    }
    void restore_state() override {
        if (!has_saved_) throw std::logic_error("Qwen4 SCORE: restore_state before save_state");
        const bool prof = systemone::profile::enabled();
        const double t0 = prof ? systemone::profile::now_us() : 0.0;
        if (saved_pos_ > 0) {
            gpu_.restore_window_state(saved_pos_, saved_);
        } else {
            gpu_.reset();
        }
        if (prof) {
            systemone::profile::log_line(
                "engine_phase req=%llu name=restore_state pos=%d bytes=%zu host_us=%.1f",
                static_cast<unsigned long long>(systemone::profile::current_request_id()), saved_pos_,
                saved_.size(), systemone::profile::now_us() - t0);
        }
    }
    void profile_sync() override { gpu_.profile_sync(); }

private:
    GpuModel& gpu_;
    int vocab_;
    bool allow_snapshot_ = true;
    std::vector<uint8_t> saved_;
    int saved_pos_ = 0;
    bool has_saved_ = false;
    std::vector<float> last_;
};

// System One SCORE engine adapter over the CPU reference model (no snapshots;
// ScoreSession recomputes each row from reset()).
class CpuScoreEngine final : public systemone::ScoreEngine {
public:
    CpuScoreEngine(Model& model, int vocab) : model_(model), vocab_(vocab) {}
    bool supports_snapshot() const override { return false; }
    void reset() override {
        model_.reset();
        last_.clear();
    }
    void prefill(const int* tokens, int count, bool want_logits) override {
        for (int i = 0; i < count; ++i) {
            const bool need = want_logits && i + 1 == count;
            Vec out = model_.step(tokens[i], need);
            if (need) {
                if (out.size() < static_cast<size_t>(vocab_))
                    throw std::runtime_error("Qwen4 SCORE: CPU reference logits row is shorter than vocabulary");
                last_ = std::move(out);
            }
        }
    }
    const std::vector<float>& read_logits() const override { return last_; }
    void save_state() override { throw std::logic_error("Qwen4 SCORE: CPU reference has no snapshots"); }
    void restore_state() override { throw std::logic_error("Qwen4 SCORE: CPU reference has no snapshots"); }

private:
    Model& model_;
    int vocab_;
    std::vector<float> last_;
};

std::mutex output_mutex;

void emit_output_line(const std::string& text) {
    std::lock_guard lock(output_mutex);
    std::printf("%s\n", text.c_str());
    std::fflush(stdout);
}

template<class... Args>
void write_line(const char* type, const std::string& rid, const char* format, Args... args) {
    std::lock_guard lock(output_mutex);
    std::printf("%s ", type);
    if (!rid.empty()) std::printf("%s ", rid.c_str());
    std::printf(format, args...);
    std::putchar('\n');
    std::fflush(stdout);
}

// Contract v2 §3: without --decision a SCORE line gets exactly this one line
// (rid 0 if the rid cannot be parsed), never ERR/DONE.
void emit_score_disabled(const std::string& line) {
    const std::string rid = systemone::score_error_rid(line);
    emit_output_line("SERR " + rid + " decision_disabled SCORE requires --decision");
}

void emit_score_engine_error(const std::string& line, const std::string& message) {
    emit_output_line(systemone::format_serr_line(systemone::score_error_rid(line), "engine_error", message));
}

// Saved GEN state around a SCORE request.  SCORE temporarily uses the active
// sequence's compute buffers but restores the live position, recurrent/PLE
// buffers, KV rows and (when toggled) LoRA/ablation selection and both device
// checkpoints before returning, so GEN conversations and their checkpoints
// are unaffected.  The prefix checkpoint store / archive is never touched.
struct GenGpuState {
    int live_pos = 0;
    std::vector<uint8_t> live_state;
    std::vector<uint8_t> live_kv;
    bool has_checkpoints = false;
    GpuModel::PrefixSnapshot checkpoints;
    bool toggled_ablate = false;
    bool toggled_lora = false;
    bool had_ablate = false;
    uint64_t saved_lora = 0;
};

struct Session {
    Weights& weights;
    GpuModel* gpu_model;
    Model* cpu_model;
    int context;
    std::vector<int> eos;
    int gpu_count = 1;
    int prefill_limit = env_int("TINTERO_QWEN4_MAX_PREFILL", 0, 2147483647);
    std::mt19937_64 rng{std::random_device{}()};
    std::mt19937_64 draft_rng{std::random_device{}()};

    // TINTERO_QWEN4_PREFIX=1: the tokens of the last text prompt read in full. The model keeps
    // its state at the end of that prompt and at a complete chunk before the end.
    struct Prefix {
        PrefixWindows windows;
        tintero::PrefixArchive::Source disk_source;
        std::vector<uint8_t> tail;
        size_t tail_at = 0;
        std::vector<int> tokens;
        std::vector<int> turn_reply;
        bool turn_live = false;
        size_t boundary = 0;
        Vec logits;
        std::vector<std::array<int, 3>> positions;
        std::vector<ImageKey> images;
        GpuModel::PrefixSnapshot snapshot;
        SystemPrefixKey system_key;

        size_t bytes() const {
            return sizeof(Prefix) + tail.capacity() + tokens.capacity() * sizeof(int) + logits.capacity() * sizeof(float) +
                   positions.capacity() * sizeof(positions[0]) + images.capacity() * sizeof(ImageKey) +
                   snapshot.data.capacity();
        }
    };
    Prefix prefix;
    tintero::PrefixArchive* persistent = nullptr;
    SystemPrefixCache systems;
    bool decision = false;
    bool score_snapshot = true;
    bool live_lora = false;
    bool current_ablate = false;
    size_t lora_cache_budget = 0;
    struct Variant {
        uint64_t generation;
        bool ablate;
        bool operator==(const Variant&) const = default;
    };
    bool prefix_ablate = false;
    uint64_t prefix_lora_generation = 0;
    std::list<std::pair<Variant, Prefix>> saved_prefixes;
    std::optional<Variant> resident_prefix;
    std::string active_cache_salt;
    uint64_t cpu_lora_generation = 0;
    mutable std::shared_ptr<const tintero::json_grammar::Vocab> grammar_vocab;
#ifdef TINTERO_HAVE_MONGRELKV
    tintero::mongrelkv::Policy mk_policy;
    bool live_mongrel_kv_isolated = false;
#endif

    const tintero::json_grammar::Vocab& ensure_grammar_vocab() const {
        if (!grammar_vocab) {
            const auto meta = weights.tokenizer_metadata();
            if (meta.tokens.empty())
                throw tintero::json_grammar::SchemaError("model GGUF is missing tokenizer.ggml.tokens");
            grammar_vocab = std::make_shared<tintero::json_grammar::Vocab>(
                tintero::json_grammar::Vocab::from_gguf(meta.tokens, meta.token_types, meta.model));
        }
        return *grammar_vocab;
    }

    size_t saved_prefix_bytes() const {
        size_t bytes = 0;
        for (const auto& entry : saved_prefixes) bytes += entry.second.bytes();
        return bytes;
    }

    void select_lora(uint64_t generation) {
        if (gpu_model) gpu_model->select_lora(generation);
        else {
            weights.select_lora(generation);
            cpu_lora_generation = generation;
        }
    }

    void lora_control(const std::string& line) {
        try {
            if (!live_lora) throw std::invalid_argument("live LoRA is disabled");
            std::istringstream input(line);
            std::string command, id, encoded, extra;
            input >> command >> id;
            const auto generation = parse_generation(id);
            if (!generation) throw std::invalid_argument("LoRA generation 0 is reserved");
            if (command == "LORA_LOAD") {
                if (!(input >> encoded) || (input >> extra)) throw std::invalid_argument("expected an encoded LoRA path");
                const auto spec = decode_lora_spec(encoded);
                if (gpu_model) gpu_model->load_lora(generation, spec);
                else weights.load_lora(generation, spec);
            } else {
                if (input >> extra) throw std::invalid_argument("unexpected LoRA unload argument");
                if (gpu_model) gpu_model->unload_lora(generation);
                else {
                    if (cpu_lora_generation == generation) select_lora(0);
                    weights.unload_lora(generation);
                }
                if (resident_prefix && resident_prefix->generation == generation) resident_prefix.reset();
                if (prefix_lora_generation == generation) prefix = {};
                systems.unload(generation);
                saved_prefixes.remove_if([&](const auto& entry) { return entry.first.generation == generation; });
            }
            {
                std::lock_guard lock(output_mutex);
                std::printf("LORA_OK %zu\n", saved_prefix_bytes());
                std::fflush(stdout);
            }
        } catch (const std::exception& e) {
            std::string message(e.what());
            std::replace(message.begin(), message.end(), '\n', ' ');
            std::replace(message.begin(), message.end(), '\r', ' ');
            std::lock_guard lock(output_mutex);
            std::printf("LORA_ERR %s\n", message.c_str());
            std::fflush(stdout);
        }
    }

    // How many leading tokens of `prompt`, read with `plan`, give the model the same state as
    // the saved prompt, after the caller has checked its projection mode. Image pads are
    // one token ID for every picture, and a grid's shape moves the coordinates of the text
    // after it, so both are compared up to the first difference.
    size_t shared_prefix(const VisionPrompt& plan, const std::vector<ImageKey>& images,
                         const std::vector<int>& prompt) const {
        size_t shared = static_cast<size_t>(
            std::mismatch(prefix.tokens.begin(), prefix.tokens.end(), prompt.begin(), prompt.end()).first - prefix.tokens.begin());
        auto coordinates = [](const std::vector<std::array<int, 3>>& positions, size_t i) {
            const int at = static_cast<int>(i);
            return positions.empty() ? std::array<int, 3>{at, at, at} : positions[i];
        };
        for (size_t i = 0; i < shared; ++i) {
            if (coordinates(prefix.positions, i) != coordinates(plan.positions, i)) {
                shared = i;
                break;
            }
        }
        // DFlash2 skips prompts with pictures, so its rows exist only in text-only checkpoints.
        // The MTP block reads every prompt, with picture rows overlaid, so its text rows agree.
        if (gpu_model && gpu_model->has_dflash() && prefix.images.empty() != images.empty()) return 0;
        // Pictures are in prompt order, so the first one that differs ends the shared part.
        for (size_t k = 0; k < std::max(prefix.images.size(), images.size()); ++k) {
            const ImageKey* a = k < prefix.images.size() ? &prefix.images[k] : nullptr;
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

    void ready(int active = 1, int cached = 1, int park_mib = 0, bool multi = false, int disk_mib = 0) const {
        const int is_dflash = (gpu_model && gpu_model->has_dflash()) ? 1 : 0;
        const int is_mtp = (gpu_model && gpu_model->has_draft() && !is_dflash) ? 1 : 0;
        const int has_ablate = gpu_model && gpu_model->supports_ablate();
        std::printf("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=%d cache_slots=%d active_slots=%d slot_park_mib=%d image_input=%s dflash=%d mtp=%d ablate=%d ablate_per_request=%d live_lora=%d json_grammar=1 ctx=%d system_prefix=%d suffix_limit=%d",
                    gpu_count, cached, active, park_mib, image_input_enabled() ? "sve1" : "off", is_dflash, is_mtp, has_ablate, has_ablate, int(live_lora), context,
                    systems.budget ? gpu_model->prefill_chunk_size() : 0,
                    is_mtp ? (multi ? 7 : gpu_model->suffix_limit()) : 0);
        if (is_mtp) std::printf(" mtp_verify=%s", gpu_model->strict_draft_verify() ? "exact" : "fast");
        if (prefill_limit) std::printf(" max_prefill=%d", prefill_limit);
        if (disk_mib) std::printf(" slot_disk_mib=%d", disk_mib);
        if (gpu_model) {
            if (gpu_model->adaptive_rdna4()) std::printf(" adaptive_rdna4=1");
            // Where the routed experts are at startup (GpuModel::expert_residency).
            const auto r = gpu_model->expert_residency();
            if (r.total) {
                std::printf(" experts_total=%d experts_vram=%d experts_ram=%d experts_disk=%d expert_cache_mib=%zu",
                            r.total, r.vram, r.ram, r.disk, r.cache_bytes >> 20);
                if (r.host_pool_bytes) std::printf(" host_pool_mib=%zu", r.host_pool_bytes >> 20);
            }
        }
        if (decision) {
            constexpr systemone::ScoreLimits limits{};
            std::printf(" decision=1 score_v=2 score_max_rows=%d score_max_slots=%d score_max_candidates=%d",
                        limits.max_rows, limits.max_slots, limits.max_candidates);
        }
        if (decision && !score_snapshot) std::printf(" score_snapshot=0");
        std::putchar('\n');
        std::printf("READY %d stop", context);
        if (multi) std::printf(" multi=%d", active);
#ifdef TINTERO_HAVE_MONGRELKV
        if (mk_policy.enabled() && !multi && gpu_model && gpu_count == 1 && !live_lora &&
            weights.arch().name == "qwen4exp" && !gpu_model->has_dflash() && !gpu_model->has_draft()) {
            const auto layout = gpu_model->mongrel_kv_layout();
            if (!layout.has_mtp && !layout.has_dflash && !layout.recent_kv &&
                (layout.kv_mode == 0 || layout.kv_mode == 1) && layout.ple_layer_count <= 1) {
                std::printf(" mongrel_kv");
            }
        }
#endif
        std::putchar('\n');
        std::fflush(stdout);
    }

    void reset_model() {
        if (gpu_model) gpu_model->reset();
        else cpu_model->reset();
    }

    bool gen_has_device_checkpoints(size_t& boundary) const {
        if (!prefix.tokens.empty()) {
            boundary = prefix.boundary;
            return true;
        }
        if (resident_prefix) {
            for (const auto& entry : saved_prefixes) {
                if (entry.first == *resident_prefix) {
                    if (!entry.second.tokens.empty()) {
                        boundary = entry.second.boundary;
                        return true;
                    }
                    break;
                }
            }
        }
        return false;
    }

    void invalidate_gen_reuse_after_failure(const std::string& why) {
        prefix = {};
        resident_prefix.reset();
        saved_prefixes.clear();
        prefix_ablate = false;
        prefix_lora_generation = 0;
        if (gpu_model) {
            try { gpu_model->set_ablate(false); } catch (...) {}
            try { gpu_model->forget_prefix(); } catch (...) {}
        }
        try { reset_model(); } catch (...) {}
        std::fprintf(stderr, "qwen4: SCORE restore failed: %s; invalidated GEN prompt reuse state\n",
                     why.c_str());
        std::fflush(stderr);
    }

    bool capture_gen_state(GenGpuState& st, std::string& err) {
        if (!gpu_model) {
            // CPU reference path: no device state or checkpoints, but a live
            // runtime adapter may still be bound in Weights.
            st.saved_lora = cpu_lora_generation;
            try {
                if (st.saved_lora != 0) {
                    select_lora(0);
                    st.toggled_lora = true;
                }
            } catch (const std::exception& e) {
                try {
                    if (st.toggled_lora) select_lora(st.saved_lora);
                } catch (...) {}
                err = std::string("SCORE cannot select base weights: ") + e.what();
                return false;
            }
            return true;
        }
        st.live_pos = gpu_model->position();
        size_t boundary = 0;
        st.has_checkpoints = gen_has_device_checkpoints(boundary);
        try {
            if (st.live_pos > 0) {
                try {
                    st.live_state = gpu_model->save_window_state(st.live_pos);
                } catch (const std::exception&) {
                    gpu_model->prepare_live_turn();
                    st.live_pos = gpu_model->position();
                    st.live_state = gpu_model->save_window_state(st.live_pos);
                }
                st.live_kv = gpu_model->download_rows(0, st.live_pos);
            }
            if (st.has_checkpoints)
                st.checkpoints = gpu_model->snapshot_prefix(static_cast<int>(boundary));
        } catch (const std::exception& e) {
            err = std::string("SCORE cannot preserve GEN state/checkpoints: ") + e.what();
            return false;
        }
        if (env_flag("TINTERO_QWEN4_SCORE_TRACE")) {
            const size_t cap = st.live_state.size() + st.live_kv.size() +
                               (st.has_checkpoints ? st.checkpoints.data.size() : 0);
            std::fprintf(stderr,
                         "qwen4 SCORE capture: live_pos=%d state=%zu kv=%zu checkpoints=%zu bytes=%zu\n",
                         st.live_pos, st.live_state.size(), st.live_kv.size(),
                         st.has_checkpoints ? st.checkpoints.data.size() : size_t(0), cap);
            std::fflush(stderr);
        }
        // Query the actual GPU state rather than trusting session bookkeeping:
        // a forgotten or parked batched slot may still have ablate=true.
        st.had_ablate = gpu_model->ablate_enabled();
        st.saved_lora = gpu_model->active_lora_generation();
        try {
            gpu_model->set_ablate(false);
            st.toggled_ablate = st.had_ablate;
            if (st.saved_lora != 0) {
                select_lora(0);
                st.toggled_lora = true;
            }
        } catch (const std::exception& e) {
            try {
                if (st.toggled_lora) select_lora(st.saved_lora);
                if (st.toggled_ablate) gpu_model->set_ablate(st.had_ablate);
                if (st.has_checkpoints) gpu_model->import_prefix(st.checkpoints);
            } catch (...) {
                invalidate_gen_reuse_after_failure(e.what());
            }
            err = std::string("SCORE cannot select base weights: ") + e.what();
            return false;
        }
        return true;
    }

    void restore_gen_state(const GenGpuState& st) {
        if (env_flag("TINTERO_QWEN4_SCORE_FAIL_RESTORE"))
            throw std::runtime_error("injected SCORE restore failure");
        if (!gpu_model) {
            if (st.toggled_lora) select_lora(st.saved_lora);
            return;
        }
        if (st.toggled_lora) select_lora(st.saved_lora);
        if (st.toggled_ablate) gpu_model->set_ablate(st.had_ablate);
        if (st.live_pos > 0) {
            GpuModel::PrefixSnapshot live;
            live.position = st.live_pos;
            live.boundary = 0;
            live.data.reserve(st.live_state.size() + st.live_kv.size());
            live.data.insert(live.data.end(), st.live_state.begin(), st.live_state.end());
            live.data.insert(live.data.end(), st.live_kv.begin(), st.live_kv.end());
            gpu_model->import_prefix(live);
            // Direct seek to the live position (no zero-token prefill padding),
            // restoring the live recurrent/PLE buffers at the same time.
            gpu_model->restore_prefix(GpuModel::PrefixPoint::PromptEnd);
            if (st.has_checkpoints) gpu_model->import_prefix(st.checkpoints);
            else gpu_model->forget_prefix();
        } else {
            if (st.has_checkpoints) gpu_model->import_prefix(st.checkpoints);
            else gpu_model->forget_prefix();
            gpu_model->reset();
        }
    }

    // Returns true when GEN state was restored.  On failure the GEN reuse
    // state is invalidated and logged; the caller still emits one SERR.
    bool finish_gen_state(const GenGpuState& gen, std::string& error) {
        try {
            restore_gen_state(gen);
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            invalidate_gen_reuse_after_failure(error);
            return false;
        } catch (...) {
            error = "unknown SCORE restore failure";
            invalidate_gen_reuse_after_failure(error);
            return false;
        }
    }

    void score_command(const std::string& line) {
        constexpr systemone::ScoreLimits limits{};
        auto emit = [](const std::string& text) { emit_output_line(text); };
        std::string rid = systemone::score_error_rid(line);
        systemone::ScoreRequest request;
        int vocab = 0;
        try {
            vocab = static_cast<int>(weights.dims("token_embd.weight").at(1));
            request = systemone::parse_score_line(line, vocab, context, limits, &rid);
        } catch (const systemone::ScoreError& e) {
            emit(systemone::format_serr_line(rid, e.code, e.message));
            return;
        } catch (const std::exception& e) {
            emit(systemone::format_serr_line(rid, "engine_error", e.what()));
            return;
        }
        GenGpuState gen;
        std::string guard_error;
        const bool score_prof = systemone::profile::enabled();
        if (score_prof) {
            systemone::profile::Range range("capture_gen_state");
            const double t0 = systemone::profile::now_us();
            const bool ok = capture_gen_state(gen, guard_error);
            systemone::profile::log_line("cmd_phase name=capture_gen_state ok=%d us=%.1f",
                                         ok ? 1 : 0, systemone::profile::now_us() - t0);
            if (!ok) {
                emit(systemone::format_serr_line(request.rid, "engine_error", guard_error));
                return;
            }
        } else if (!capture_gen_state(gen, guard_error)) {
            emit(systemone::format_serr_line(request.rid, "engine_error", guard_error));
            return;
        }
        systemone::ScoreResult result;
        std::string restore_error;
        const double score_start_us = score_prof ? systemone::profile::now_us() : 0.0;
        try {
            if (gpu_model) {
                GpuScoreEngine engine(*gpu_model, vocab, score_snapshot);
                result = systemone::run_score(request, engine, vocab, context);
            } else if (cpu_model) {
                CpuScoreEngine engine(*cpu_model, vocab);
                result = systemone::run_score(request, engine, vocab, context);
            } else {
                throw std::runtime_error("Qwen4 SCORE: no model loaded");
            }
        } catch (const systemone::ScoreError& e) {
            finish_gen_state(gen, restore_error);
            emit(systemone::format_serr_line(request.rid, e.code, e.message));
            return;
        } catch (const std::exception& e) {
            finish_gen_state(gen, restore_error);
            emit(systemone::format_serr_line(request.rid, "engine_error", e.what()));
            return;
        } catch (...) {
            finish_gen_state(gen, restore_error);
            emit(systemone::format_serr_line(request.rid, "engine_error", "unknown SCORE failure"));
            return;
        }
        const double score_done_us = score_prof ? systemone::profile::now_us() : 0.0;
        if (score_prof) {
            systemone::profile::log_line("cmd_phase name=run_score us=%.1f",
                                         score_done_us - score_start_us);
        }
        const double restore_start_us = score_prof ? systemone::profile::now_us() : 0.0;
        const bool restored = finish_gen_state(gen, restore_error);
        if (score_prof) {
            systemone::profile::log_line("cmd_phase name=restore_gen_state ok=%d us=%.1f",
                                         restored ? 1 : 0,
                                         systemone::profile::now_us() - restore_start_us);
        }
        if (!restored) {
            emit(systemone::format_serr_line(request.rid, "engine_error",
                                             "SCORE restore failed: " + restore_error));
            return;
        }
        // All logits are complete and GEN state is restored before the first SL line.
        const double emit_start_us = score_prof ? systemone::profile::now_us() : 0.0;
        for (size_t r = 0; r < result.logits.size(); ++r) {
            for (size_t s = 0; s < result.logits[r].size(); ++s) {
                emit(systemone::format_sl_line(request.rid, static_cast<int>(r), static_cast<int>(s),
                                               result.logits[r][s]));
            }
        }
        emit(systemone::format_sdone_line(request.rid, result));
        if (score_prof) {
            systemone::profile::log_line("cmd_phase name=emit_lines us=%.1f",
                                         systemone::profile::now_us() - emit_start_us);
        }
    }

    Vec step_model(int token, bool need_logits, CandidateRows* compact = nullptr, bool greedy = false) {
        if (gpu_model) return gpu_model->step(token, need_logits, compact, greedy);
        return cpu_model->step(token, need_logits);
    }

    void prepare(Request& req) const {
        if (req.prompt.empty() || req.limit < 0 ||
            req.prompt.size() + static_cast<size_t>(req.limit) > static_cast<size_t>(context))
            throw std::invalid_argument("invalid prompt or generation length for this context");
        const auto vocab = weights.dims("token_embd.weight").at(1);
        for (int id : req.prompt) {
            if (id < 0 || id >= vocab) throw std::invalid_argument("prompt token outside Qwen4 vocabulary");
        }
        if (req.ablate && (!gpu_model || !gpu_model->supports_ablate()))
            throw std::invalid_argument("Qwen4 ablate: no block direction loaded");
        if (!req.json_schema_hex.empty()) {
            const std::string schema_json = tintero::json_grammar::hex_decode_schema(req.json_schema_hex);
            req.compiled_schema = tintero::json_grammar::CompiledSchema::compile(schema_json, false);
            (void)ensure_grammar_vocab();
        }
        if (!req.image_file.empty()) {
            if (!image_input_enabled())
                throw std::invalid_argument("Qwen4 images require native 35B-A3B CUDA");
            std::ifstream in(tintero::utf8_path(req.image_file), std::ios::binary);
            if (!in) throw std::invalid_argument("cannot open image embeddings");
            req.vision = read_images(in, req.prompt, req.limit, static_cast<int>(weights.dims("token_embd.weight")[0]));
            for (const ImageRows& image : req.vision.images) req.images.push_back(image_key(image));
        }
    }

    Generation generate(Request req, const std::atomic_bool& stop, bool stream, std::string rid = {}, int slot = -1) {
        const auto vocab = weights.dims("token_embd.weight").at(1);
        const auto start = Clock::now();
        const GpuModel::ExpertCounters experts0 = gpu_model ? gpu_model->expert_counters() : GpuModel::ExpertCounters{};
        size_t total = req.prompt.size();
        const size_t compute_chunk = gpu_model ? static_cast<size_t>(gpu_model->prefill_chunk_size()) : 1;
#ifdef TINTERO_HAVE_MONGRELKV
        const bool mk_active = req.has_mongrel_kv;
        if (!mk_active && live_mongrel_kv_isolated) {
            if (gpu_model) gpu_model->forget_prefix();
            reset_model();
            prefix = {};
            resident_prefix.reset();
            saved_prefixes.clear();
            active_cache_salt.clear();
            live_mongrel_kv_isolated = false;
        }
        bool mk_hydrated = false;
        size_t mk_reused = 0;
        if (mk_active) {
            namespace mk = tintero::mongrelkv;
            auto mk_throw = [](mk::Status st, const std::string& msg) -> void {
                throw std::invalid_argument(std::string("mongrel_kv:") + mk::status_name(st) + ": " + msg);
            };
            if (!mk_policy.enabled())
                mk_throw(mk::Status::Disabled, "MongrelKV is disabled (start with --enable-mongrel-kv-dir)");
            if (!gpu_model || gpu_count != 1 || live_lora || !rid.empty())
                mk_throw(mk::Status::UnsupportedArchitecture, "MongrelKV requires single-GPU single-slot Qwen4 CUDA");
            if (weights.arch().name != "qwen4exp")
                mk_throw(mk::Status::UnsupportedArchitecture,
                         "MongrelKV MHSP requires Qwen4 (qwen4exp), not " + weights.arch().name);
            if (req.ablate || !req.image_file.empty() || req.compiled_schema)
                mk_throw(mk::Status::InvalidRequest, "MongrelKV cannot be combined with images, ablation, or grammar");
            mk::LoadedPage loaded;
            std::string err;
            if (req.mk_req.is_inline) {
                if (!req.mk_req.page_path.empty())
                    mk_throw(mk::Status::InvalidRequest, "specify only one of mongrel_kv_path or mongrel_kv_b64");
                if (!mk::base64_decode(req.mk_inline_b64, mk_policy.max_inline_bytes, req.mk_req.inline_bytes, err))
                    mk_throw(mk::Status::InvalidRequest, err);
            }
            const mk::Status lst = mk::load_and_verify(mk_policy, req.mk_req, loaded, err);
            if (lst != mk::Status::Ok) mk_throw(lst, err);
            if (loaded.format == mk::Format::Mkkv) {
                const mk::Status mst = mk::validate_mkkv_fail_closed(loaded.wire_bytes.data(), loaded.wire_bytes.size(), err);
                mk_throw(mst, err);
            }
            if (loaded.format == mk::Format::Chsp) {
                const mk::Status cst = mk::validate_chsp_fail_closed(
                    loaded.wire_bytes.data(), loaded.wire_bytes.size(), mk_policy, err);
                mk_throw(cst, err);
            }
            const auto layout = gpu_model->mongrel_kv_layout();
            if (layout.has_mtp || layout.has_dflash || layout.recent_kv || (layout.kv_mode != 0 && layout.kv_mode != 1)) {
                mk_throw(mk::Status::UnsupportedArchitecture,
                         "MongrelKV MHSP requires Qwen4 F16/Q8 KV without MTP/DFlash2/recent-KV (set TINTERO_QWEN4_MTP=0)");
            }
            if (layout.ple_layer_count > 1) {
                mk_throw(mk::Status::UnsupportedArchitecture,
                         "MongrelKV MHSP supports at most one PLE layer (model has " +
                             std::to_string(layout.ple_layer_count) + ")");
            }
            mk::Qwen4Geometry geom;
            geom.n_layers = static_cast<uint32_t>(layout.n_layers);
            geom.n_gdn = static_cast<uint32_t>(layout.n_gdn);
            geom.n_qsa = static_cast<uint32_t>(layout.n_qsa);
            geom.qsa_interval = layout.n_qsa > 0 ? static_cast<uint32_t>(layout.n_layers / layout.n_qsa) : 4u;
            geom.hidden = static_cast<uint32_t>(layout.width);
            geom.hc = static_cast<uint32_t>(layout.streams);
            geom.gdn_nk = static_cast<uint32_t>(layout.ssm_key_heads);
            geom.gdn_nv = static_cast<uint32_t>(layout.ssm_val_heads);
            geom.gdn_dk = static_cast<uint32_t>(layout.ssm_dim);
            geom.gdn_dv = static_cast<uint32_t>(layout.ssm_dim);
            geom.gdn_dconv = static_cast<uint32_t>(layout.ssm_taps);
            geom.n_kv_heads = static_cast<uint32_t>(layout.attn_kv_heads);
            geom.head_dim = static_cast<uint32_t>(layout.attn_head_dim);
            geom.idx_hd = static_cast<uint32_t>(layout.idx_dim);
            geom.idx_kpool = static_cast<uint32_t>(layout.pool_size);
            geom.ple_index = static_cast<uint32_t>(layout.ple_index);
            geom.ple_conv_k = static_cast<uint32_t>(layout.ple_kernel);
            geom.ple_ngram = static_cast<uint32_t>(layout.ple_dilation);
            geom.vocab = static_cast<uint32_t>(layout.vocab);
            geom.ple_eos = layout.ple_eos;

            mk::Qwen4MhspOptions opts;
            opts.has_ple = layout.has_any_ple;
            opts.has_mtp = layout.has_mtp;
            opts.has_dflash = layout.has_dflash;
            opts.verify_prefix_token_sha256 = true;
            opts.target_kv_mode = layout.kv_mode;
            opts.has_recent_kv_ring = layout.recent_kv;

            mk::HydratedCacheKey gpu_key;
            gpu_key.tenant_id = req.mk_req.tenant_id;
            gpu_key.sha256_hex = loaded.sha256_hex;
            gpu_key.crc32 = loaded.crc32;
            gpu_key.pos_offset = req.mk_req.pos_offset;
            gpu_key.captured_token_origin = static_cast<int64_t>(loaded.captured_token_origin);
            gpu_key.isolation_salt = loaded.isolation_salt;
            gpu_key.geometry_tag = gpu_model->prefix_device_key() + ":kv=" + std::to_string(layout.kv_mode);

            if (req.prompt.empty())
                mk_throw(mk::Status::InvalidRequest, "MHSP request requires at least 1 suffix token");
            if (prefill_limit && req.prompt.size() > static_cast<size_t>(prefill_limit)) {
                mk_throw(mk::Status::CapacityExceeded,
                         "Qwen4 MHSP suffix prompt exceeds TINTERO_QWEN4_MAX_PREFILL");
            }

            // Phase 1 (pure read-only / host validation before ANY GPU state mutation):
            // Check tenant-isolated GPU hydrated cache first; on miss, parse & validate the compact
            // raw MHSP wire plan completely on host (ZERO CPU FP32 GDN expansion, ZERO snap copy).
            int restored_n_pos = 0;
            std::vector<int32_t> restored_tok_hist;
            mk::Qwen4MhspRawPlan raw_plan;
            const bool likely_cache_hit = gpu_model->has_mongrel_kv_cache(gpu_key);
            uint32_t expected_n_pos = 0;
            if (likely_cache_hit) {
                mk::HybridHeaderSummary hdr_sum;
                const mk::Status hst0 = mk::validate_mhsp_headers(
                    loaded.wire_bytes.data(), loaded.wire_bytes.size(), hdr_sum, err, /*validate_numeric=*/false);
                if (hst0 != mk::Status::Ok) mk_throw(hst0, err);
                expected_n_pos = hdr_sum.n_pos;
            } else {
                const mk::Status hst = mk::parse_qwen4_mhsp_raw(
                    loaded.wire_bytes.data(), loaded.wire_bytes.size(), geom, opts,
                    req.mk_req.pos_offset, mk_policy, loaded.isolation_salt, raw_plan, err);
                if (hst != mk::Status::Ok) mk_throw(hst, err);
                expected_n_pos = raw_plan.n_pos;
            }
            if (static_cast<size_t>(expected_n_pos) > static_cast<size_t>(context) ||
                req.prompt.size() > static_cast<size_t>(context) - static_cast<size_t>(expected_n_pos) ||
                static_cast<size_t>(req.limit) >
                    static_cast<size_t>(context) - static_cast<size_t>(expected_n_pos) - req.prompt.size()) {
                mk_throw(mk::Status::CapacityExceeded,
                         "MHSP prefix + suffix prompt + generation limit exceeds Qwen4 context");
            }

            // Phase 2: atomic GPU commit with strict prefix-cache isolation and noexcept rollback.
            mk::Phase2RollbackGuard rollback_guard([&]() {
                if (gpu_model) gpu_model->rollback_mongrel_kv_phase2();
                prefix = {};
                resident_prefix.reset();
                saved_prefixes.clear();
                active_cache_salt.clear();
                live_mongrel_kv_isolated = false;
            });
            try {
                prefix = {};
                resident_prefix.reset();
                saved_prefixes.clear();
                active_cache_salt.clear();
                gpu_model->forget_prefix();
                reset_model();
                live_mongrel_kv_isolated = true;

                bool gpu_cache_hit = gpu_model->try_restore_mongrel_kv_cache(gpu_key, restored_n_pos, restored_tok_hist);
                if (!gpu_cache_hit) {
                    if (raw_plan.n_pos == 0u) {
                        const mk::Status hst = mk::parse_qwen4_mhsp_raw(
                            loaded.wire_bytes.data(), loaded.wire_bytes.size(), geom, opts,
                            req.mk_req.pos_offset, mk_policy, loaded.isolation_salt, raw_plan, err);
                        if (hst != mk::Status::Ok) {
                            rollback_guard.trigger_now();
                            mk_throw(hst, err);
                        }
                    }
                    restored_n_pos = gpu_model->hydrate_mongrel_kv_direct(
                        loaded.wire_bytes.data(), loaded.wire_bytes.size(), raw_plan, gpu_key);
                    if (static_cast<uint32_t>(restored_n_pos) != raw_plan.n_pos) {
                        rollback_guard.trigger_now();
                        mk_throw(mk::Status::InvalidRequest, "restored MHSP position mismatch");
                    }
                    restored_tok_hist = std::move(raw_plan.tok_hist);
                }
                mk_reused = static_cast<size_t>(restored_n_pos);
                rollback_guard.disarm();
            } catch (const std::invalid_argument&) {
                rollback_guard.trigger_now();
                throw;
            } catch (const std::exception& e) {
                rollback_guard.trigger_now();
                mk_throw(mk::Status::IoError, std::string("Phase-2 GPU hydration failed (rolled back): ") + e.what());
            } catch (...) {
                rollback_guard.trigger_now();
                mk_throw(mk::Status::IoError, "Phase-2 GPU hydration failed (rolled back: unknown error)");
            }
            std::vector<int> full_prompt;
            full_prompt.reserve(static_cast<size_t>(restored_n_pos) + req.prompt.size());
            for (int32_t tid : restored_tok_hist) full_prompt.push_back(static_cast<int>(tid));
            full_prompt.insert(full_prompt.end(), req.prompt.begin(), req.prompt.end());
            req.prompt = std::move(full_prompt);
            total = req.prompt.size();
            mk_hydrated = true;
        }
#else
        constexpr bool mk_active = false;
        constexpr bool mk_hydrated = false;
        constexpr size_t mk_reused = 0;
#endif
        if (!mk_active) {
            if (!req.cache_salt.empty() && !rid.empty())
                throw std::invalid_argument("cache_salt requires single-slot Qwen4 mode");
            if (req.cache_salt != active_cache_salt) {
                if (gpu_model) gpu_model->forget_prefix();
                reset_model();
                prefix = {};
                resident_prefix.reset();
                saved_prefixes.clear();
                active_cache_salt = req.cache_salt;
            }
        }
        const bool archive = !mk_active && rid.empty() && live_lora && lora_cache_budget > 0;
        const bool cache = !mk_active && stream && gpu_model &&
            (live_lora ? (lora_cache_budget > 0 || env_flag("TINTERO_QWEN4_PREFIX")) : env_flag("TINTERO_QWEN4_PREFIX"));
        auto& plan = req.vision;
        auto& images = req.images;
        if (gpu_model) {
            gpu_model->set_ablate(req.ablate);
            current_ablate = req.ablate;
        }
        if (live_lora) select_lora(req.lora_generation);
        const Variant variant{req.lora_generation, req.ablate};
        if (cache && archive) {
            const auto found = std::find_if(saved_prefixes.begin(), saved_prefixes.end(),
                                             [&](const auto& entry) { return entry.first == variant; });
            if (found != saved_prefixes.end()) {
                prefix = std::move(found->second);
                saved_prefixes.erase(found);
            }
        }
        std::optional<tintero::json_grammar::GrammarSession> grammar;
        if (req.compiled_schema) {
            const auto& gvocab = ensure_grammar_vocab();
            tintero::json_grammar::ThinkConfig tc;
            tc.think_start_id = req.grammar_think_start >= 0 ? req.grammar_think_start : gvocab.find_token_id("<think>");
            tc.think_end_id = req.grammar_think_end >= 0 ? req.grammar_think_end : gvocab.find_token_id("</think>");
            if (req.grammar_in_think) tc.mode = tintero::json_grammar::ThinkMode::InThink;
            else if (req.grammar_think_start >= 0 || req.grammar_think_end >= 0)
                tc.mode = tintero::json_grammar::ThinkMode::Optional;
            else tc.mode = tintero::json_grammar::ThinkMode::Disabled;
            grammar.emplace(*req.compiled_schema, gvocab, req.stops, tc);
        }
        const uint64_t grammar_seed = req.seed >= 0 ? static_cast<uint64_t>(req.seed) : 0x54494e5445524fULL;
        CandidateRows candidates;
        const bool use_top20 = gpu_model && env_flag_default_on("TINTERO_QWEN4_TOP20") &&
                               (!grammar || rid.empty()) &&
                               !req.sampling.penalizes() && (req.sampling.temp <= 0 ||
                               (req.sampling.top_k > 0 && req.sampling.top_k <= 20));
        auto* compact = use_top20 ? &candidates : nullptr;
        const bool greedy_only = use_top20 && req.sampling.temp <= 0;
        const char* dump_path = std::getenv("TINTERO_QWEN4_DUMP_LOGITS");
        // A checkpoint can be used later with different penalties. Keep its full last row.
        auto* prompt_candidates = cache || (dump_path && *dump_path) ? nullptr : compact;
        using Point = GpuModel::PrefixPoint;
        const bool fork_enabled = env_flag("TINTERO_QWEN4_PREFIX_FORK");
        // An unset window count permits a single fallback without scheduling extra prefill windows.
        const int requested_windows = cache && rid.empty() && !live_lora && images.empty() && !gpu_model->has_dflash()
            ? env_int("TINTERO_QWEN4_PREFIX_WINDOWS", fork_enabled ? 0 : -1, 16) : 0;
        const size_t window_limit = std::max(0, requested_windows);
        PrefixWindows windows;
        size_t reused = 0;
        size_t prior_boundary = 0;
        // Cold and cached prefill must use identical row counts. Only subdivide
        // the final incomplete chunk. Replay it in full once it becomes complete.
        const bool tiled = !mk_active && gpu_model && stream && rid.empty() && !live_lora && images.empty() &&
            !systems.budget && !gpu_model->has_dflash() && env_flag("TINTERO_QWEN4_APPEND_END") &&
            !fork_enabled && compute_chunk >= 64 && compute_chunk % 4 == 0;
        const bool turn_resume = cache && gpu_model && rid.empty() && !live_lora && !archive &&
            images.empty() && !gpu_model->has_dflash() && !env_flag("TINTERO_QWEN4_SERIAL_VERIFY") &&
            prefix_turn_enabled(*gpu_model);
        // In resident split prefill a 2048-row product is equivalent to two
        // 1024-row products. Only the last checkpoint needs the finer spacing.
        const bool adaptive = cache && gpu_model->split_prompt_gemm() && rid.empty() &&
            !live_lora && images.empty() && !gpu_model->has_dflash() && !systems.budget &&
            !window_limit && !tiled && !turn_resume && !fork_enabled &&
            env_flag_default_on("TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX") &&
            static_cast<size_t>(gpu_model->prefill_window_size()) == compute_chunk;
        const size_t chunk_sz = adaptive ? compute_chunk / 2 : compute_chunk;
        const size_t tile = tiled ? std::min<size_t>(128, chunk_sz / 4) : chunk_sz;
        const size_t tail_start = tiled ? total / chunk_sz * chunk_sz : total;
        const size_t tail_at = tail_start + (total - tail_start) / tile * tile;
        std::vector<uint8_t> tail;
        Vec logits;
        const auto system_key = cache && req.cache_salt.empty() && systems.budget && rid.empty() && images.empty()
            ? SystemPrefixKey::parse(req.system_hint, req.prompt, chunk_sz, req.lora_generation, req.ablate)
            : SystemPrefixKey{};
        size_t shared = cache &&
            (archive || (prefix_ablate == req.ablate && prefix_lora_generation == req.lora_generation))
            ? shared_prefix(plan, images, req.prompt) : 0;
        // A live checkpoint must respect the same template and system key
        // as a parked checkpoint, even when two templates emit identical IDs.
        if (shared && (prefix.system_key.position || system_key.position) &&
            (prefix.system_key != system_key || shared < system_key.tokens)) shared = 0;
        const bool persist_text = persistent && cache && req.cache_salt.empty() && !req.ablate && req.image_file.empty() && req.system_hint.empty();
        const auto kv_pieces = [&](size_t n) { return gpu_model->kv_pieces(int(n)); };
        // A saved start of this conversation, shorter than the prompt (the reading goes on from its
        // chunk boundary, so no logits are needed). It ends where a chunk ended.
        if (persist_text && shared < total) {
            auto hit = persistent->load(req.prompt, shared, kv_pieces);
            if (hit.length && hit.length % chunk_sz == 0) {
                gpu_model->import_prefix({std::move(hit.data), int(hit.length), 0});
                prefix = {};
                prefix.tokens.assign(req.prompt.begin(), req.prompt.begin() + hit.length);
                prefix.disk_source = std::move(hit.source);
                prefix_ablate = false;
                prefix_lora_generation = 0;
                shared = hit.length;
            }
        }
        const auto* system_hit = system_key.position ? systems.find(system_key, req.prompt) : nullptr;
        std::optional<SystemPrefixCache::Entry> staged_system;
        // For repeated edits, save the last complete chunk shared by both prompts.
        // Choose before clearing the previous prompt. Extensions still advance the checkpoint.
        const bool diverged = shared >= chunk_sz && shared < total && shared < prefix.tokens.size();
        const bool fork = diverged && fork_enabled;
        const size_t boundary = (fork ? shared : total - 1) / chunk_sz * chunk_sz;
        // The coordinates of a checkpoint saved by this request. The rows go to the model.
        std::vector<std::array<int, 3>> positions;
        if (cache && !images.empty()) positions.assign(plan.positions.begin(), plan.positions.begin() + total);
        size_t saved_boundary = 0;
        if (mk_hydrated) {
            reused = mk_reused;
        } else if (cache && shared == total && prefix.tokens.size() == total) {
            if (archive && resident_prefix != variant) gpu_model->import_prefix(prefix.snapshot);
            reused = gpu_model->restore_prefix(Point::PromptEnd);
            logits = prefix.logits;
            prefix.turn_reply.clear();
            prefix.turn_live = false;
        } else {
            const bool extension = shared && shared == prefix.tokens.size() && total > shared;
            const bool same_tail = tiled && extension && prefix.images.empty() && shared >= tail_start;
            size_t shared_turn = 0;
            if (turn_resume && prefix.turn_live && !prefix.turn_reply.empty() &&
                prefix.images.empty() && extension) {
                shared_turn = shared;
                const size_t max_r = std::min(prefix.turn_reply.size(), total - shared);
                while (shared_turn - shared < max_r &&
                       req.prompt[shared_turn] == prefix.turn_reply[shared_turn - shared]) {
                    ++shared_turn;
                }
            }
            const bool from_turn = turn_resume && prefix.turn_live && !prefix.turn_reply.empty() &&
                shared_turn == prefix.tokens.size() + prefix.turn_reply.size() &&
                total > shared_turn && gpu_model->position() == static_cast<int>(shared_turn);
            const bool from_end = !from_turn && (
                can_resume_prompt_end(shared, prefix.tokens.size(), total, chunk_sz,
                                      same_tail ? tile : chunk_sz) ||
                (turn_resume && extension && prefix.images.empty()));
            const bool from_tail = same_tail && !from_turn && !from_end && prefix.tail_at > tail_start &&
                prefix.tail_at <= shared && !prefix.tail.empty();
            const bool from_boundary = !from_turn && !from_end && prefix.boundary && shared >= prefix.boundary &&
                total > prefix.boundary;
            const size_t prev_boundary = prefix.boundary;
            if (tiled && extension) prior_boundary = prefix.boundary;
            const bool backup = requested_windows < 0 && prefix.images.empty();
            if (requested_windows != 0 && prefix.images.empty()) {
                windows = std::move(prefix.windows);
                trim_prefix_windows(windows, from_turn ? shared_turn : shared, total);
            }
            const bool from_window = !from_turn && !from_end && !windows.empty() &&
                                     (!from_boundary || windows.rbegin()->first > prefix.boundary);
            const size_t resident = from_turn ? shared_turn :
                                    (from_window ? windows.rbegin()->first :
                                    (from_end ? prefix.tokens.size() : (from_boundary ? prefix.boundary : 0)));
            const bool from_system = system_hit && system_key.position > resident;
            // Reading on overwrites KV rows and both saved states. Forget the old prompt first,
            // so a request that fails or is cancelled part-way leaves nothing to restore.
            if (archive && !from_system && (from_end || from_boundary) && resident_prefix != variant)
                gpu_model->import_prefix(prefix.snapshot);
            const size_t saved_tail = prefix.tail_at;
            if (from_tail) tail = std::move(prefix.tail);
            resident_prefix.reset();
            auto disk_source = std::move(prefix.disk_source);
            prefix = {};
            if (from_system) {
                const auto t0 = Clock::now();
                gpu_model->import_prefix(*system_hit);
                reused = gpu_model->restore_prefix(Point::PromptEnd);
                std::fprintf(stderr, "qwen4 system prefix: restored=%zu bytes=%zu load_ms=%.3f\n",
                             reused, system_hit->data.size(),
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            } else if (from_turn) reused = gpu_model->resume_live_turn(static_cast<int>(shared_turn));
            else if (from_end) reused = gpu_model->restore_prefix(Point::PromptEnd);
            else if (from_tail) reused = gpu_model->restore_window_state(static_cast<int>(saved_tail), tail);
            else if (from_window) {
                const auto& [position, data] = *windows.rbegin();
                reused = gpu_model->restore_window_state(static_cast<int>(position), data);
            } else if (from_boundary) reused = gpu_model->restore_prefix(Point::ChunkBoundary);
            else {
                if (!rid.empty()) gpu_model->forget_prefix();
                reset_model();
            }
            if (!from_system && disk_source && disk_source->length <= reused)
                prefix.disk_source = std::move(disk_source);
            const bool keep_device_boundary = !from_system && (
                same_tail || from_turn || from_end || (from_boundary && prev_boundary > boundary));
            if (keep_device_boundary) saved_boundary = prev_boundary;
            const size_t live_checkpoint = (cache && from_turn && !from_system)
                ? live_turn_checkpoint(saved_boundary, reused, boundary) : 0;
            const size_t next_boundary = live_checkpoint ? live_checkpoint : boundary;
            if (backup && !from_system) {
                backup_prefix_boundary(windows, prev_boundary, reused, next_boundary, [&](size_t position) {
                    return gpu_model->download_prompt_state(static_cast<int>(position), Point::ChunkBoundary);
                });
            }
            if (live_checkpoint) {
                if (window_limit && prev_boundary && prev_boundary < live_checkpoint &&
                    !windows.contains(prev_boundary) && env_flag("TINTERO_QWEN4_PREFIX_SPREAD")) {
                    try {
                        windows.emplace(prev_boundary, gpu_model->download_prompt_state(
                            static_cast<int>(prev_boundary), Point::ChunkBoundary));
                    } catch (const std::bad_alloc&) {
                        // Optional host copy; the live device checkpoint still advances.
                    }
                }
                gpu_model->save_prefix(Point::ChunkBoundary);
                saved_boundary = live_checkpoint;
            }
            if (cache && rid.empty() && !live_lora && env_flag("TINTERO_QWEN4_PREFIX_TRIM"))
                gpu_model->replace_prefix(static_cast<int>(total), keep_device_boundary);
        }
        // Only a restored checkpoint guarantees reuse. A shared token prefix
        // alone can still require replaying an entire incomplete chunk.
        if (prefill_limit && total - reused > size_t(prefill_limit))
            throw std::invalid_argument("Qwen4 uncached prompt exceeds TINTERO_QWEN4_MAX_PREFILL");
        const bool has_images = !images.empty();
        if (!plan.images.empty()) gpu_model->set_image_prompt(std::move(plan));
        if (req.seed >= 0) {
            rng.seed(static_cast<uint64_t>(req.seed));
            draft_rng.seed(static_cast<uint64_t>(req.seed) ^ 0x9e3779b97f4a7c15ULL);
        }
        PenaltyHistory history;
        history.reset(req.sampling, req.prompt);
        if (gpu_model) {
            const size_t step_w = static_cast<size_t>(gpu_model->prefill_window_size());
            const auto span = [&](size_t off) {
                if (adaptive) return next_prefix_span(off, total, boundary, compute_chunk);
                if (off < tail_start) return next_aligned_span(off, tail_start, chunk_sz, step_w);
                return std::min(total - off, tile);
            };
            const size_t system_bytes = !system_hit && system_key.position > reused
                ? gpu_model->checkpoint_bytes(static_cast<int>(system_key.position)) : 0;
            const size_t save_at = systems.fits(system_key, system_bytes) ? system_key.position : 0;
            std::vector<size_t> keep;
            if (window_limit && reused < total) {
                std::vector<size_t> boundaries;
                for (const auto& entry : windows) boundaries.push_back(entry.first);
                for (size_t off = reused; off < total; off += span(off)) {
                    if (off && off % chunk_sz == 0 && !windows.count(off)) boundaries.push_back(off);
                }
                // Spread may have left the last full window only on the device.
                const bool spread = env_flag("TINTERO_QWEN4_PREFIX_SPREAD");
                const bool promote = spread && prior_boundary < reused && prior_boundary && prior_boundary < boundary &&
                                     !windows.count(prior_boundary);
                if (promote) boundaries.insert(std::lower_bound(boundaries.begin(), boundaries.end(),
                                                               prior_boundary), prior_boundary);
                keep = prefix_window_plan(boundaries, window_limit, spread, boundary);
                std::erase_if(windows, [&](const auto& entry) {
                    return !std::binary_search(keep.begin(), keep.end(), entry.first);
                });
                if (promote && std::binary_search(keep.begin(), keep.end(), prior_boundary))
                    windows.emplace(prior_boundary, gpu_model->download_prompt_state(
                        static_cast<int>(prior_boundary), Point::ChunkBoundary));
            }
            // Save a repeated edit point in a spare host slot. Borrow PromptEnd
            // during prefill, leaving the last complete chunk available for appends.
            const size_t branch = diverged && !save_at && !fork && env_flag("TINTERO_QWEN4_PREFIX_BRANCH")
                ? prefix_edit_point(keep, window_limit, shared, chunk_sz, reused, boundary) : 0;
            const size_t point = branch ? branch : save_at;
            size_t read = reused;
            for (size_t off = reused; off < total && !stop; off += span(off)) {
                if (live_lora) select_lora(req.lora_generation);
                if (!keep.empty() && std::binary_search(keep.begin(), keep.end(), off) && !windows.count(off)) {
                    windows.emplace(off, gpu_model->save_window_state(static_cast<int>(off)));
                }
                if (cache && off && off == boundary) {
                    gpu_model->save_prefix(Point::ChunkBoundary);
                    saved_boundary = boundary;
                }
                if (cache && off == tail_at && off > tail_start && (off != reused || tail.empty()))
                    tail = gpu_model->save_window_state(static_cast<int>(off));
                const size_t n = span(off);
                const bool is_last = (off + n == total);
                const int ckpt_at = (cache && boundary > off && boundary < off + n)
                    ? static_cast<int>(boundary - off) : -1;
                const bool capture = save_at > off && save_at <= off + n;
                const int system_at = point > off && point < off + n ? static_cast<int>(point - off) : -1;
                logits = gpu_model->prefill_chunk(req.prompt.data() + off, static_cast<int>(n),
                                                  is_last && (req.limit > 0 || cache), ckpt_at, prompt_candidates, system_at,
                                                  static_cast<int>(total - off - n));
                if (ckpt_at > 0) saved_boundary = boundary;
                read = off + n;
                if (branch && !stop && branch > off && branch <= read) {
                    if (branch == read) windows.emplace(branch, gpu_model->save_window_state(static_cast<int>(branch)));
                    else windows.emplace(branch, gpu_model->download_prompt_state(static_cast<int>(branch)));
                }
                if (capture && !stop) {
                    const auto t0 = Clock::now();
                    if (save_at == read) gpu_model->save_prefix(Point::PromptEnd);
                    staged_system = systems.stage(system_key, req.prompt, system_bytes,
                                                  [&] { return gpu_model->snapshot_prefix(0); });
                    if (staged_system)
                        std::fprintf(stderr, "qwen4 system prefix: staged=%zu bytes=%zu save_ms=%.3f\n",
                                     save_at, system_bytes,
                                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                if (stream) {
                    const double ms = std::max(1e-3, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    write_line("PP", rid, "%zu %zu %.3f %.1f %zu", read, total, ms, 1000. * (read - reused) / ms, reused);
                }
                if (!rid.empty() && !is_last && !stop) co_yield BatchYield::prefill(slot, req.lora_generation);
            }
            if (stream && reused == total) write_line("PP", rid, "%zu %zu 0 0 %zu", total, total, reused);
            if (cache && reused < total && read == total && !stop) {
                const size_t bytes = gpu_model->save_prefix(Point::PromptEnd);
                prefix.windows = std::move(windows);
                if (tail_at > tail_start && tail_at < total) {
                    prefix.tail_at = tail_at;
                    prefix.tail = std::move(tail);
                }
                prefix.tokens = req.prompt;
                prefix.system_key = system_key;
                prefix_ablate = req.ablate;
                prefix_lora_generation = req.lora_generation;
                prefix.positions = std::move(positions);
                prefix.images = std::move(images);
                prefix.boundary = saved_boundary;
                prefix.logits = logits;
                // On disk: the rows up to the chunk boundary and the state saved there.
                if (persist_text && saved_boundary && saved_boundary % chunk_sz == 0) {
                    const auto capture_rows = [&](size_t from, size_t to, bool state) {
                        tintero::PrefixArchive::Rows rows;
                        if (state) rows.state = gpu_model->download_prompt_state(int(to), Point::ChunkBoundary);
                        rows.rows = gpu_model->download_rows(int(from), int(to));
                        return rows;
                    };
                    prefix.disk_source = persistent->save(prefix.tokens, saved_boundary, kv_pieces, capture_rows,
                                                          prefix.disk_source);
                }
                std::fprintf(stderr, "qwen4 prefix: %zu tokens, %zu reused, %zu images, %zu device bytes\n", total, reused,
                             prefix.images.size(), bytes);
            }
            if (cache && archive && !prefix.tokens.empty()) {
                const size_t snapshot = prefix.snapshot.data.empty() ? gpu_model->snapshot_bytes(prefix.boundary) : 0;
                const size_t bytes = prefix.bytes() + snapshot;
                if (bytes <= lora_cache_budget) {
                    size_t used = saved_prefix_bytes();
                    while (used > lora_cache_budget - bytes) {
                        used -= saved_prefixes.back().second.bytes();
                        saved_prefixes.pop_back();
                    }
                    try {
                        if (snapshot) prefix.snapshot = gpu_model->snapshot_prefix(prefix.boundary);
                        saved_prefixes.emplace_front(variant, std::move(prefix));
                        resident_prefix = variant;
                    } catch (const std::bad_alloc&) {
                        // This request can still decode from the live prompt.
                    }
                }
                prefix = {};
                std::fprintf(stderr, "qwen4 live prefix: %zu reused, %zu/%zu host bytes\n",
                             reused, saved_prefix_bytes(), lora_cache_budget);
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
        const bool dflash_drafting = gpu_model && gpu_model->has_dflash();
        const bool drafting = gpu_model && gpu_model->has_draft() && (!has_images || !dflash_drafting);
        const bool coupled = dflash_drafting && env_flag("TINTERO_QWEN4_DFLASH_COUPLED");
        const double draft_cutoff = coupled ? dflash_min_p() : 0.0;
        const bool serial_verify = env_flag("TINTERO_QWEN4_SERIAL_VERIFY");
        const bool fast_verify = drafting && !gpu_model->strict_draft_verify();
        if (serial_verify && (!drafting || dflash_drafting || !rid.empty()))
            throw std::invalid_argument("serial verification reference requires single-request text mode with MTP loaded");
        const int draft_steps = (drafting && !dflash_drafting) ? std::max(1, gpu_model->draft_steps()) : 0;
        std::optional<DraftFifo> fifo;
        int fifo_updates = 0, fifo_rows = 0;
        double fifo_setup_ms = 0, fifo_enqueue_ms = 0;
        if (draft_steps && gpu_model->draft_vocab().fifo) {
            const auto t0 = Clock::now();
            fifo.emplace(gpu_model->draft_vocab());
            if (env_flag("TINTERO_QWEN4_MTP_PROJECT")) fifo->seed_project(req.prompt);
            else for (int tok : req.prompt) fifo->push(tok);
            fifo_setup_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        // Use the full draft vocabulary while any of the last 32 input or emitted IDs
        // is outside the configured range. Target verification is unchanged.
        const int draft_limit = draft_steps ? gpu_model->draft_vocab_limit() : 0;
        constexpr size_t lookback = 32;
        size_t full_vocab_until = 0;
        if (draft_limit) {
            const size_t start = req.prompt.size() - std::min(req.prompt.size(), lookback);
            for (size_t i = start; i < req.prompt.size(); ++i) {
                if (req.prompt[i] >= draft_limit) full_vocab_until = i + 1 + lookback;
            }
        }
        const int suffix_min_prompt = std::max(0, env_int("TINTERO_QWEN4_SUFFIX_MIN_PROMPT", 256));
        const bool suffix_only = gpu_model && !gpu_model->has_draft() && rid.empty() && !has_images &&
                                 env_flag("TINTERO_QWEN4_SUFFIX_ONLY");
        const bool dflash_look_on = dflash_drafting && (req.sampling.temp <= 0.0 || coupled) &&
                                    env_flag("TINTERO_QWEN4_DFLASH_LOOK");
        const bool use_suffix = (suffix_only || (drafting && (!dflash_drafting || dflash_look_on) &&
                                                 env_flag_default_on("TINTERO_QWEN4_SUFFIX_DRAFT"))) &&
                                static_cast<int>(req.prompt.size()) >= suffix_min_prompt;
        const int suffix_min_confirm = std::max(4, env_int("TINTERO_QWEN4_SUFFIX_MIN_CONFIRM", 6));
        const int suffix_min_direct = env_int("TINTERO_QWEN4_SUFFIX_MIN_DIRECT", 7);
        const int suffix_limit = use_suffix && fast_verify && rid.empty() ? gpu_model->suffix_limit() : 7;
        const int suffix_max_extra = std::clamp(env_int("TINTERO_QWEN4_SUFFIX_MAX_EXTRA", 2), 1, suffix_limit - 1);
        const bool suffix_first = use_suffix && suffix_min_direct >= 4 &&
                                  (env_flag("TINTERO_QWEN4_SUFFIX_FIRST") || dflash_look_on);
        const bool deep_spec_on = dflash_drafting && (req.sampling.temp <= 0.0 || coupled) &&
                                  env_flag("TINTERO_QWEN4_DEEP_SPEC");
        const bool adaptive_dflash = dflash_drafting && req.sampling.temp <= 0.0 && !deep_spec_on &&
                                     env_flag("TINTERO_QWEN4_DFLASH_ADAPTIVE");
        const double confidence = adaptive_dflash ? dflash_min_p() : 0.0;
        DeepSpec deep_spec;
        SuffixDraft suffix;
        int suffix_confirm_wins = 0, suffix_direct_wins = 0, suffix_extra_proposed = 0, suffix_extra_accepted = 0;
        if (use_suffix) {
            suffix.reserve(req.prompt.size() + static_cast<size_t>(std::max(0, req.limit)));
            for (int tok : req.prompt) suffix.append(tok);
            if (suffix_first && (env_flag("TINTERO_QWEN4_SUFFIX_EDIT") || dflash_look_on))
                suffix.enable_edit_tracking();
        }
        int drafted = 0, accepted = 0;
        const bool adaptive_mtp = draft_steps > 1 && rid.empty() && env_flag("TINTERO_QWEN4_MTP_ADAPTIVE");
        const bool mtp_trace = draft_steps && rid.empty() && env_flag("TINTERO_QWEN4_MTP_TRACE");
        const bool depth_stats = draft_steps && env_flag("TINTERO_QWEN4_MTP_DEPTH_STATS");
        MtpDepth depth(draft_steps);
        int depth_changes = 0;
        int tried_at[kMaxVerifyTokens] = {}, matched_at[kMaxVerifyTokens] = {};
        struct DepthStats {
            int rounds = 0, offered = 0, accepted = 0;
            double draft_ms = 0, verify_ms = 0;
        } by_depth[kMaxVerifyTokens] = {};
        int mtp_chains = 0, mtp_short = 0;
        int spec_rounds = 0;
        const bool draft_trace = env_flag("TINTERO_QWEN4_DRAFT_TRACE");
        constexpr int kMaxDflashVerify = 16;
        int acc_hist[kMaxDflashVerify] = {};
        double spec_draft_ms = 0.0, spec_verify_ms = 0.0, spec_keep_ms = 0.0;
        const char* metrics_env = std::getenv("TINTERO_SPEC_METRICS");
        const bool spec_metrics_on = metrics_env && std::atoi(metrics_env) != 0;
        tintero::SpecMetrics metrics;
        tintero::PendingSpecEmission pending_metrics;
        auto record_window = [&](const tintero::SpecWindow& window, bool finished) {
            metrics.record(window);
            metrics.emit_prefix(window, window.accepted);
            if (!finished) pending_metrics.set(metrics, window, window.accepted);
        };
        auto pick_raw = [&](const float* row) {
            if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid Qwen4 output logits");
            auto cands = ik2::engine::logit_candidates(row, static_cast<int>(vocab), req.sampling, history);
            return ik2::engine::pick_weighted(cands, req.sampling, rng);
        };
        auto lazy_constrain = [&](int proposed, const Vec& full, int row) -> int {
            if (!grammar) return proposed;
            Vec lazy_buf;
            return tintero::json_grammar::lazy_check_and_redraw(
                *grammar, proposed, grammar_seed, static_cast<uint64_t>(out.size()),
                [&]() -> const float* {
                    if (full.size() >= size_t(row + 1) * static_cast<size_t>(vocab)) {
                        return full.data() + size_t(row) * static_cast<size_t>(vocab);
                    }
                    if (!gpu_model) throw std::runtime_error("lazy grammar logits unavailable");
                    lazy_buf = gpu_model->download_last_logits_row(row);
                    return lazy_buf.data();
                },
                [&](const float* masked, int vocab_size, std::mt19937_64& redraw_rng) -> int {
                    auto all_cands = ik2::engine::logit_candidates(masked, vocab_size, req.sampling, history);
                    std::vector<std::pair<float, int>> valid;
                    valid.reserve(all_cands.size());
                    for (const auto& entry : all_cands) {
                        if (std::isfinite(entry.first)) valid.push_back(entry);
                    }
                    if (valid.empty()) return proposed;
                    return ik2::engine::pick_weighted(valid, req.sampling, redraw_rng);
                });
        };
        auto pick = [&](const float* row) {
            const int tok = pick_raw(row);
            if (!grammar) return tok;
            return tintero::json_grammar::lazy_check_and_redraw(
                *grammar, tok, grammar_seed, static_cast<uint64_t>(out.size()),
                [&]() -> const float* { return row; },
                [&](const float* masked, int vocab_size, std::mt19937_64& redraw_rng) -> int {
                    auto all_cands = ik2::engine::logit_candidates(masked, vocab_size, req.sampling, history);
                    std::vector<std::pair<float, int>> valid;
                    valid.reserve(all_cands.size());
                    for (const auto& entry : all_cands) {
                        if (std::isfinite(entry.first)) valid.push_back(entry);
                    }
                    if (valid.empty()) return tok;
                    return ik2::engine::pick_weighted(valid, req.sampling, redraw_rng);
                });
        };
        auto pick_row = [&](const Vec& full, int row) {
            int tok = -1;
            if (!compact) tok = pick_raw(full.data() + size_t(row) * vocab);
            else {
                auto& available = candidates.at(row);
                if (available.empty()) throw std::runtime_error("invalid Qwen4 output logits");
                tok = ik2::engine::pick_weighted(available, req.sampling, rng);
            }
            return lazy_constrain(tok, full, row);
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
            if (grammar) grammar->accept_token(id);
            out.push_back(id);
            if (fifo) fifo->push(id);
            if (draft_limit && id >= draft_limit) full_vocab_until = req.prompt.size() + out.size() + lookback;
            if (use_suffix) suffix.append(id);
            if (stream) {
                write_line("T", rid, "%d", id);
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
        Vec verify_rows;
        while (id >= 0 && !stop) {
            if (spec_metrics_on) pending_metrics.emit();
            if (!emit(id) || static_cast<int>(out.size()) >= limit) break;
            if (serial_verify || (fast_verify && static_cast<int>(out.size()) + 1 == limit)) {
                // A one-row tail would switch to single-token math. prepare() reserves
                // room for the last output, so the discarded padding row always fits.
                if (turn_resume && !serial_verify && gpu_model->has_draft() && !dflash_drafting) {
                    gpu_model->advance_mtp(id);
                }
                const int rows[2] = {id, 0};
                const auto t_v0 = spec_metrics_on ? Clock::now() : Clock::time_point{};
                if (rid.empty()) verify_rows = gpu_model->verify(rows, 2, compact, greedy_only);
                else {
                    co_yield BatchYield::verify(slot, req.lora_generation, rows, 2, &verify_rows, compact, greedy_only);
                    if (stop) break;
                }
                if (spec_metrics_on && !serial_verify)
                    record_window({0, 0, false, 0.0,
                                   std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count()}, false);
                gpu_model->keep(1);
                id = pick_row(verify_rows, 0);
                continue;
            }
            int batch[kMaxVerifyTokens];
            batch[0] = id;
            int usable_drafts = 0;
            if (suffix_only && use_suffix && suffix_min_direct >= 4) {
                const int room = std::min({1 + suffix_max_extra, limit - int(out.size()) - 1,
                                           context - int(req.prompt.size() + out.size())});
                if (room > 0) usable_drafts = suffix.propose_direct(batch + 1, room, suffix_min_direct);
                if (usable_drafts > 0) {
                    ++suffix_direct_wins;
                    suffix_extra_proposed += usable_drafts;
                }
            }
            if (!drafting && !usable_drafts) {
                if (rid.empty()) logits = step_model(id, true, compact, greedy_only);
                else co_yield BatchYield::decode(slot, req.lora_generation, id, &logits, compact, greedy_only);
                if (stop) break;
                id = pick_row(logits, 0);
                continue;
            }
            if (dflash_drafting) {
                const size_t read = req.prompt.size() + out.size() - 1;
                const int ctx_room = static_cast<int>(static_cast<size_t>(context) - read) - 1;
                const int lim_room = limit - static_cast<int>(out.size()) - 1;
                const bool draft_n_override = std::getenv("TINTERO_QWEN4_DRAFT_N") != nullptr;
                static const int sampled_n = std::clamp(env_int("TINTERO_QWEN4_DRAFT_N_SAMPLED", 5), 1, 7);
                const int default_n = (!draft_n_override && req.sampling.temp > 0.0)
                    ? std::min(gpu_model->draft_max_tokens(), sampled_n)
                    : gpu_model->draft_max_tokens();
                const int n_draft = std::min({default_n, ctx_room, lim_room});
                if (n_draft <= 0) {
                    const int one[1] = {id};
                    const auto t_v0 = spec_metrics_on ? Clock::now() : Clock::time_point{};
                    if (rid.empty()) verify_rows = gpu_model->verify(one, 1, compact, greedy_only);
                    else {
                        co_yield BatchYield::verify(slot, req.lora_generation, one, 1, &verify_rows, compact, greedy_only);
                        if (stop) break;
                    }
                    if (spec_metrics_on)
                        record_window({0, 0, false, 0.0,
                                       std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count()}, false);
                    gpu_model->keep(1);
                    id = pick_row(verify_rows, 0);
                    continue;
                }
                const bool sample_draft = (req.sampling.temp > 0.0) && !env_flag("TINTERO_QWEN4_DFLASH_GREEDY");
                const int look_cap = std::min({gpu_model->suffix_limit(), kMaxDflashVerify - 1, ctx_room, lim_room});
                int seq[kMaxDflashVerify + 1];
                seq[0] = id;
                DraftBatch batch;
                int got = 0;
                int df2_n = 0;
                bool from_look = false;
                double pred_sum_df2 = 0.0;
                const auto t_d0 = Clock::now();
                const int direct = (dflash_look_on && use_suffix && suffix_first && look_cap > 1)
                    ? suffix.propose_direct(seq + 1, look_cap, suffix_min_direct) : 0;
                if (direct > 1) {
                    got = direct;
                    from_look = true;
                    ++suffix_direct_wins;
                    suffix_extra_proposed += direct - 1;
                } else {
                    double uniforms[kMaxDflashVerify] = {};
                    if (sample_draft) {
                        std::uniform_real_distribution<double> udist(0.0, 1.0);
                        if (coupled) {
                            // Preview the target draws. Only verified tokens advance the request RNG.
                            auto preview = rng;
                            for (int k = 0; k < n_draft; ++k) uniforms[k] = udist(preview);
                        } else {
                            for (int k = 0; k < n_draft; ++k) uniforms[k] = udist(draft_rng);
                        }
                    }
                    batch = gpu_model->draft_block(
                        id, n_draft, sample_draft ? req.sampling.temp : 0.0, sample_draft ? uniforms : nullptr);
                    got = adaptive_dflash ? batch.confident_prefix(confidence > 0.0 ? confidence : 0.35)
                                          : batch.verify_count(draft_cutoff);
                    df2_n = got;
                    for (int k = 0; k < got; ++k) seq[k + 1] = batch.steps[k].token;
                    if (dflash_look_on && use_suffix && got > 0 && got < look_cap) {
                        const int room = std::min(suffix_max_extra, look_cap - got);
                        int ext[kMaxDflashVerify];
                        const int extra = suffix.extend_after(seq + 1, got, ext, room, suffix_min_confirm);
                        int added = 0;
                        for (int j = 0; j < extra; ++j) {
                            if (ext[j] < 0 || ext[j] >= vocab) break;
                            seq[1 + got + added] = ext[j];
                            ++added;
                        }
                        if (added > 0) {
                            got += added;
                            ++suffix_confirm_wins;
                            suffix_extra_proposed += added;
                        }
                    }
                }
                const auto t_d1 = Clock::now();
                const double draft_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                if (deep_spec_on && !from_look && got > 1) {
                    double step_probs[kMaxDflashVerify] = {};
                    for (int k = 0; k < got; ++k) {
                        if (k < df2_n) {
                            double pk = deep_spec.acc_ema;
                            const auto& st = batch.steps[k];
                            for (int c = 0; c < st.n_candidates; ++c) {
                                if (st.cand_ids[c] == st.token) { pk = st.cand_probs[c]; break; }
                            }
                            step_probs[k] = std::clamp(pk, 0.05, 0.995);
                        } else {
                            step_probs[k] = 0.92;
                        }
                    }
                    const int chosen = deep_spec.choose_k(step_probs, got, df2_n, look_cap + 1, draft_ms);
                    if (chosen >= 1 && chosen < got) got = chosen;
                    double surv = 1.0;
                    for (int k = 0; k < std::min(got, df2_n); ++k) {
                        surv *= std::clamp(step_probs[k] * deep_spec.cal_df2, 0.0, 0.995);
                        pred_sum_df2 += surv;
                    }
                }
                if (rid.empty()) verify_rows = gpu_model->verify(seq, got + 1, compact, greedy_only);
                else {
                    co_yield BatchYield::verify(slot, req.lora_generation, seq, got + 1, &verify_rows, compact, greedy_only);
                    if (stop) break;
                }
                const auto t_v1 = Clock::now();

                int kept = 1;
                int next_id = -1;
                bool finished = false;
                int acc_this = 0;
                if (req.sampling.temp <= 0.0 || coupled) {
                    for (int j = 0; j < got; ++j) {
                        const int target_tok = pick_row(verify_rows, j);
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
                    if (!finished && next_id < 0) next_id = pick_row(verify_rows, got);
                } else {
                    for (int j = 0; j < got; ++j) {
                        ++drafted;
                        const int d_tok = seq[j + 1];
                        if (grammar && !grammar->is_token_allowed(d_tok)) {
                            next_id = lazy_constrain(d_tok, verify_rows, j);
                            break;
                        }
                        auto p = dist_row(verify_rows, j);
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
                                next_id = lazy_constrain(sample_from_dist(p, rng), verify_rows, j);
                            }
                        } else {
                            if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < pd) {
                                ok = true;
                            } else {
                                for (auto& [tid, pr] : p) {
                                    if (tid == d_tok) { pr = 0.0; break; }
                                }
                                next_id = lazy_constrain(sample_from_dist(p, rng), verify_rows, j);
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
                        auto p_bonus = dist_row(verify_rows, got);
                        next_id = lazy_constrain(sample_from_dist(p_bonus, rng), verify_rows, got);
                    }
                }
                const auto t_k0 = Clock::now();
                gpu_model->keep(kept);
                const auto t_k1 = Clock::now();
                ++spec_rounds;
                if (acc_this < kMaxDflashVerify) ++acc_hist[acc_this];
                const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
                if (from_look) suffix_extra_accepted += std::max(0, acc_this - 1);
                else if (got > df2_n) suffix_extra_accepted += std::max(0, acc_this - df2_n);
                if (deep_spec_on) {
                    if (!from_look) deep_spec.observe_draft(draft_ms);
                    deep_spec.observe_verify(got + 1, verify_ms);
                    deep_spec.observe_outcome(got, acc_this, from_look, pred_sum_df2, std::min(got, df2_n));
                }
                spec_draft_ms += draft_ms;
                spec_verify_ms += verify_ms;
                spec_keep_ms += std::chrono::duration<double, std::milli>(t_k1 - t_k0).count();
                if (spec_metrics_on)
                    record_window({got, acc_this, !finished && acc_this < got, draft_ms, verify_ms}, finished);
                if (finished) break;
                id = next_id;
                continue;
            }
            // The MTP head proposes up to `draft_steps` tokens after `id`. The model reads them
            // together, and every matching prefix stands. When suffix drafting is enabled, exact
            // n-gram continuations from prompt+output extend the batch up to width `kMaxVerifyTokens`.
            const size_t read = req.prompt.size() + out.size() - 1;
            int max_total_drafts = use_suffix
                ? std::min(kMaxMtpDrafts, std::max(draft_steps, 1 + suffix_max_extra))
                : std::min(kMaxMtpDrafts, draft_steps);
            if (drafting && !rid.empty())
                max_total_drafts = std::min(max_total_drafts, gpu_model->mtp_verify_snapshots());
            const int max_ctx_drafts = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(max_total_drafts),
                (static_cast<size_t>(context) > read + 1) ? (static_cast<size_t>(context) - read - 1) : 0));
            const int max_lim_drafts = std::max(0, limit - static_cast<int>(out.size()) - 1);
            const int want_total = std::min(max_ctx_drafts, max_lim_drafts);
            const int want_mtp = std::min(adaptive_mtp ? depth.depth() : draft_steps, want_total);
            const auto t_d0 = Clock::now();
            if (fifo) {
                const int uploaded = gpu_model->sync_draft_fifo(*fifo);
                if (uploaded >= 0) {
                    ++fifo_updates;
                    fifo_rows += uploaded;
                    fifo_enqueue_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
                }
            }
            const bool limit_vocab = draft_limit && read + 1 >= full_vocab_until;
            // Keep the MTP backlog current even when the prompt supplies the entire draft.
            const int direct = !suffix_only && suffix_first && want_total > 1
                ? suffix.propose_direct(batch + 1, want_total, suffix_min_direct) : 0;
            std::vector<int> proposed;
            if (!suffix_only) {
                const int count = direct ? 1 : std::max(1, want_mtp);
                if (!rid.empty() && !fifo && !limit_vocab && !req.lora_generation && !live_lora &&
                    gpu_model->can_group_drafts()) {
                    // Both vectors live in this suspended coroutine until the scheduler
                    // has filled proposals and resumed the slot for verification.
                    BatchYield y;
                    y.kind = BatchYield::Kind::Draft;
                    y.slot = slot;
                    y.draft = {slot, id, count, &out, &proposed};
                    co_yield y;
                    if (stop) break;
                } else {
                    proposed = gpu_model->draft_multi(id, count, limit_vocab, direct && fast_verify && rid.empty(), &out);
                }
                if (spec_metrics_on && count > 1) {
                    ++mtp_chains;
                    if (int(proposed.size()) < count) ++mtp_short;
                }
            }
            const auto t_d1 = Clock::now();
            if (!suffix_only) usable_drafts = direct;
            if (direct) ++suffix_direct_wins;
            for (int j = 0; !suffix_only && !direct && j < want_mtp && j < static_cast<int>(proposed.size()) && usable_drafts < kMaxMtpDrafts; ++j) {
                const int d = proposed[j];
                if (d < 0 || d >= vocab) break;
                batch[1 + usable_drafts++] = d;
            }
            int mtp_offered = direct || suffix_only ? 0 : usable_drafts;
            int suffix_extra = direct ? direct - 1 : 0;
            if (!suffix_only && use_suffix && usable_drafts == 1 && want_total > 1) {
                const int room = std::min(suffix_max_extra, want_total - 1);
                int ext[kMaxMtpDrafts];
                const int got = suffix.extend_confirmed(batch[1], ext, room, suffix_min_confirm);
                if (got > 0) {
                    for (int j = 0; j < got; ++j) {
                        if (ext[j] < 0 || ext[j] >= vocab) break;
                        batch[1 + usable_drafts++] = ext[j];
                        ++suffix_extra;
                    }
                    if (suffix_extra > 0) ++suffix_confirm_wins;
                } else if (!suffix_first && suffix_min_direct >= 4) {
                    const int droom = std::min(1 + suffix_max_extra, want_total);
                    const int dgot = suffix.propose_direct(ext, droom, suffix_min_direct);
                    if (dgot > 1) {
                        usable_drafts = 0;
                        for (int j = 0; j < dgot; ++j) {
                            if (ext[j] < 0 || ext[j] >= vocab) break;
                            batch[1 + usable_drafts++] = ext[j];
                        }
                        if (usable_drafts > 1) {
                            mtp_offered = 0;
                            suffix_extra = usable_drafts - 1;
                            ++suffix_direct_wins;
                        }
                    }
                }
            }
            suffix_extra_proposed += suffix_extra;
            if (rid.empty()) verify_rows = gpu_model->verify(batch, 1 + usable_drafts, compact, greedy_only);
            else {
                co_yield BatchYield::verify(slot, req.lora_generation, batch, 1 + usable_drafts, &verify_rows, compact, greedy_only);
                if (stop) break;
            }
            const auto t_v1 = Clock::now();
            int acc = 0;
            int next = pick_row(verify_rows, 0);
            bool stopped = false;
            while (acc < usable_drafts && next == batch[1 + acc]) {
                ++acc;
                if (!emit(next) || static_cast<int>(out.size()) >= limit) {
                    stopped = true;
                    break;
                }
                next = pick_row(verify_rows, acc);
            }
            if (suffix_only) suffix_extra_accepted += acc;
            else if (suffix_extra > 0) suffix_extra_accepted += std::max(0, acc - 1);
            drafted += usable_drafts;
            accepted += acc;
            if (draft_trace) {
                std::string ids;
                for (int j = 0; j < usable_drafts; ++j) ids += (j ? "," : "") + std::to_string(batch[1 + j]);
                std::fprintf(stderr, "qwen4 draft: read=%zu after=%d proposed=%s accepted=%d\n", read, id, ids.c_str(), acc);
            }
            const auto t_k0 = Clock::now();
            gpu_model->keep(1 + acc);
            const auto t_k1 = Clock::now();
            ++spec_rounds;
            if (acc < kMaxVerifyTokens) ++acc_hist[acc];
            const double draft_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
            const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
            const double keep_ms = std::chrono::duration<double, std::milli>(t_k1 - t_k0).count();
            if (mtp_trace && !stopped && mtp_offered && !suffix_extra && mtp_offered == draft_steps) {
                const auto& probs = gpu_model->mtp_confidences();
                if (int(probs.size()) == mtp_offered) {
                    std::fprintf(stderr, "MTP_TRACE %zu %d %.6f %.6f %.6f", read, acc, draft_ms, verify_ms, keep_ms);
                    for (float prob : probs) std::fprintf(stderr, " %.9g", prob);
                    std::fprintf(stderr, "\n");
                }
            }
            if (mtp_offered && depth_stats) {
                auto& row = by_depth[want_mtp];
                ++row.rounds;
                row.offered += mtp_offered;
                for (int j = 1; j <= mtp_offered && j <= acc + 1; ++j) {
                    if (stopped && j > acc) break;
                    ++tried_at[j];
                    if (j <= acc) ++matched_at[j];
                }
                row.accepted += std::min(acc, mtp_offered);
                row.draft_ms += draft_ms;
                row.verify_ms += verify_ms;
            }
            if (adaptive_mtp && mtp_offered && !stopped && want_mtp == depth.depth()) {
                depth.observe(acc, draft_ms + verify_ms + keep_ms);
                if (depth.depth() != want_mtp) ++depth_changes;
            }
            spec_draft_ms += draft_ms;
            spec_verify_ms += verify_ms;
            spec_keep_ms += keep_ms;
            if (spec_metrics_on)
                record_window({usable_drafts, acc, !stopped && acc < usable_drafts, draft_ms, verify_ms}, stopped);
            if (stopped) break;
            id = next;
        }
        if (stop) reason = "cancel";
        else {
            if (turn_resume && !out.empty() && !prefix.tokens.empty()) {
                const int live_pos = gpu_model->prepare_live_turn();
                if (live_pos > static_cast<int>(req.prompt.size()) &&
                    live_pos <= static_cast<int>(req.prompt.size() + out.size())) {
                    const size_t fed = static_cast<size_t>(live_pos) - req.prompt.size();
                    prefix.turn_reply.assign(out.begin(), out.begin() + fed);
                    prefix.turn_live = true;
                }
            }
            if (staged_system) {
                systems.publish(std::move(*staged_system));
                std::fprintf(stderr, "qwen4 system prefix: %zu/%zu host bytes\n", systems.bytes(), systems.budget);
            }
        }
        if (use_suffix && (env_flag("TINTERO_QWEN4_SPEC_STATS") || env_flag("TINTERO_QWEN4_PROFILE"))) {
            std::fprintf(stderr,
                         "qwen4 suffix: confirm_win=%d direct_win=%d extra_proposed=%d extra_accepted=%d\n",
                         suffix_confirm_wins, suffix_direct_wins, suffix_extra_proposed, suffix_extra_accepted);
            std::fflush(stderr);
        }
        if (depth_stats) {
            std::fprintf(stderr, "qwen4 MTP depth_changes=%d\n", depth_changes);
            for (int i = 1; i < kMaxVerifyTokens; ++i) {
                if (tried_at[i]) std::fprintf(stderr, "qwen4 MTP position: index=%d tried=%d matched=%d\n",
                                              i, tried_at[i], matched_at[i]);
                const auto& row = by_depth[i];
                if (row.rounds) std::fprintf(stderr,
                    "qwen4 MTP depth: requested=%d rounds=%d offered=%d accepted=%d draft_ms=%.6f verify_ms=%.6f\n",
                    i, row.rounds, row.offered, row.accepted, row.draft_ms, row.verify_ms);
            }
        }
        if (spec_rounds > 0 && (env_flag("TINTERO_QWEN4_SPEC_STATS") || env_flag("TINTERO_QWEN4_PROFILE"))) {
            if (fifo) {
                std::fprintf(stderr, "qwen4 draft fifo: updates=%d rows=%d setup_ms=%.3f enqueue_ms=%.3f\n",
                             fifo_updates, fifo_rows, fifo_setup_ms, fifo_enqueue_ms);
            }
            const int hist_n = std::clamp(dflash_drafting ? (gpu_model->draft_max_tokens() + 1) : suffix_max_extra + 2, 8, kMaxDflashVerify);
            std::fprintf(stderr,
                         "qwen4 spec: mode=%s rounds=%d drafted=%d accepted=%d acc_per_step=%.3f "
                         "t_draft_ms=%.3f t_verify_ms=%.3f t_keep_ms=%.3f hist=",
                         dflash_drafting ? "dflash2" : suffix_only ? "suffix" : "mtp", spec_rounds, drafted, accepted,
                         double(accepted) / double(spec_rounds),
                         spec_draft_ms / double(spec_rounds),
                         spec_verify_ms / double(spec_rounds),
                         spec_keep_ms / double(spec_rounds));
            for (int i = 0; i < hist_n; ++i) {
                std::fprintf(stderr, "%s%d", i ? "," : "", acc_hist[i]);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(prefilled - start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefilled).count();
        if (mtp_chains)
            std::fprintf(stderr, "qwen4 MTP chains: requested=%d shortened=%d\n", mtp_chains, mtp_short);
        if (spec_metrics_on)
            tintero::write_spec_metrics(stderr, "qwen4", stream ? "serve" : "cli", out.size(),
                                       {{dflash_drafting ? "dflash2" : suffix_only ? "suffix" : "mtp", &metrics}});
        if (stream) {
            // Fields 9-12: this request's expert-cache decode hits and lookups, and the MiB of experts it
            // uploaded to VRAM and read from disk. Field 13: the rounds the doorbell stall guard released
            // and repeated. With several slots the counters cover every slot's steps while this request ran.
            const auto experts1 = gpu_model ? gpu_model->expert_counters() : GpuModel::ExpertCounters{};
            write_line("DONE", rid, "%zu %zu %.3f %.3f %s %d %d %zu %ld %ld %.1f %.1f %ld", out.size(), req.prompt.size(),
                       prompt_ms, decode_ms, reason, accepted, drafted, reused,
                       experts1.decode_hits - experts0.decode_hits, experts1.decode_lookups - experts0.decode_lookups,
                       double(experts1.upload_bytes - experts0.upload_bytes) / double(1 << 20),
                       double(experts1.disk_bytes - experts0.disk_bytes) / double(1 << 20),
                       experts1.doorbell_stalls - experts0.doorbell_stalls);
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

    Request parse(const std::string& line) const {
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
            else if (key == "system_prefix") req.system_hint = value;
            else if (key == "json_schema") req.json_schema_hex = value;
            else if (key == "grammar_in_think") {
                if (value != "0" && value != "1")
                    throw std::invalid_argument("Qwen4 grammar_in_think: expected 0 or 1");
                req.grammar_in_think = value == "1";
            } else if (key == "grammar_think_start") req.grammar_think_start = parse_int(value);
            else if (key == "grammar_think_end") req.grammar_think_end = parse_int(value);
            else if (key == "lora_generation" && live_lora) req.lora_generation = parse_generation(value);
            else if (key == "ablate") {
                if (value != "0" && value != "1")
                    throw std::invalid_argument("Qwen4 ablate: expected 0 or 1");
                req.ablate = value == "1";
            } else if (key == "cache_salt") {
                req.cache_salt = value;
            } else if (key.starts_with("mongrel_kv_")) {
#ifdef TINTERO_HAVE_MONGRELKV
                req.has_mongrel_kv = true;
                if (key == "mongrel_kv_path") req.mk_req.page_path = value;
                else if (key == "mongrel_kv_b64") {
                    req.mk_req.is_inline = true;
                    req.mk_inline_b64 = value;
                }
                else if (key == "mongrel_kv_tenant") req.mk_req.tenant_id = value;
                else if (key == "mongrel_kv_sha256") req.mk_req.expected_sha256 = value;
                else if (key == "mongrel_kv_pos_offset") {
                    int64_t po = 0;
                    const auto res = std::from_chars(value.data(), value.data() + value.size(), po);
                    if (res.ec != std::errc{} || res.ptr != value.data() + value.size() || po < 0)
                        throw std::invalid_argument("mongrel_kv:invalid_request: invalid mongrel_kv_pos_offset");
                    req.mk_req.pos_offset = po;
                } else if (key == "mongrel_kv_crc32") {
                    uint32_t crc = 0;
                    const auto res = std::from_chars(value.data(), value.data() + value.size(), crc, 16);
                    if (res.ec != std::errc{} || res.ptr != value.data() + value.size())
                        throw std::invalid_argument("mongrel_kv:invalid_request: invalid mongrel_kv_crc32");
                    req.mk_req.check_crc32 = true;
                    req.mk_req.expected_crc32 = crc;
                } else {
                    throw std::invalid_argument("mongrel_kv:invalid_request: unknown key " + key);
                }
#else
                throw std::invalid_argument("mongrel_kv:disabled: built without MongrelKV support");
#endif
            } else req.sampling.read_key(key, value.c_str());
        }
        if (image && req.image_file.empty()) throw std::invalid_argument("GENI requires an SVE1 file");
#ifdef TINTERO_HAVE_MONGRELKV
        if (req.has_mongrel_kv && image)
            throw std::invalid_argument("mongrel_kv:invalid_request: multimodal GENI cannot be combined with MongrelKV");
        if (!req.has_mongrel_kv && !req.cache_salt.empty())
            req.cache_salt = tintero::mongrelkv::escape_standard_salt(req.cache_salt);
#else
        if (req.cache_salt.starts_with("mongrelkv:"))
            req.cache_salt = "standard:" + req.cache_salt;
#endif
        req.prompt = token_ids(std::string_view(line).substr(last + 1, end - last));
        return req;
    }

    void respond(const std::string& line, const std::atomic_bool& stop) {
        if (line.starts_with("LORA_LOAD ") || line.starts_with("LORA_UNLOAD ")) {
            lora_control(line);
            return;
        }
        if (line == "SCORE" || line.starts_with("SCORE ") || line.starts_with("SCORE\t") || line.starts_with("SCORE\r")) {
            if (!decision) {
                emit_score_disabled(line);
                return;
            }
            try {
                score_command(line);
            } catch (const std::exception& e) {
                emit_score_engine_error(line, e.what());
            } catch (...) {
                emit_score_engine_error(line, "unknown SCORE failure");
            }
            return;
        }
        try {
            auto req = parse(line);
            prepare(req);
            auto generation = generate(std::move(req), stop, true);
            generation.advance();
        } catch (const std::exception& e) {
            prefix = {};
            resident_prefix.reset();
            saved_prefixes.clear();
            active_cache_salt.clear();
            write_line("ERR", {}, "%s", e.what());
            write_line("DONE", {}, "0 0 0 0 cancel 0 0 0");
        }
    }

};

// The input thread handles STOP immediately. Only the scheduler touches CUDA and prefix slots.
void serve_batch(const Session& prototype, std::istream& input, int active, int cached, int park_mib, int disk_mib) {
    using Stop = std::shared_ptr<std::atomic_bool>;
    struct Command {
        std::string rid, line;
        Stop stop;
    };
    struct Slot {
        std::unique_ptr<Session> session;
        uint64_t used = 0;
    };
    struct Job {
        Command command;
        Generation generation;
        uint64_t lora_generation = 0;
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Command> pending;
    std::deque<std::string> control_pending;
    std::deque<std::string> score_pending;
    std::map<std::string, Stop> stops;
    bool closed = false;
    std::vector<Slot> resident(active);
    std::vector<Slot> parked;
    std::vector<std::optional<Job>> running(active);
    GpuModel& gpu = *prototype.gpu_model;
    tintero::PrefixStore store(cached - active, size_t(park_mib) << 20, size_t(disk_mib) << 20,
                               disk_mib ? tintero::prefix_directory() : std::filesystem::path{},
                               env_flag("TINTERO_QWEN4_BATCH_TRACE"));
    uint64_t clock = 0;
    auto forget = [&](int slot) {
        gpu.select_slot(slot);
        gpu.forget_prefix();
        resident[slot] = {};
    };
    auto park = [&](int slot) {
        gpu.select_slot(slot);
        auto& current = resident[slot];
        const size_t need = current.session && !current.session->prefix.tokens.empty() ? gpu.parked_prefix_bytes() : 0;
        if (store.prepare(need)) {
            // Each activation has a unique, monotonically increasing timestamp.
            try {
                store.put(current.used, gpu.park_prefix(), current.used);
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "qwen4 prefix: host allocation failed, dropping prefix\n");
            }
            std::erase_if(parked, [&](const Slot& s) { return !store.contains(s.used); });
            if (store.contains(current.used)) parked.push_back(std::move(current));
        }
        forget(slot);
    };
    auto bind = [&](const Request& req) {
        auto shared = [&](const Slot& slot) -> size_t {
            if (!slot.session || slot.session->prefix_ablate != req.ablate ||
                slot.session->prefix_lora_generation != req.lora_generation) return 0;
            const auto& prefix = slot.session->prefix;
            const size_t same = slot.session->shared_prefix(req.vision, req.images, req.prompt);
            if (same == prefix.tokens.size() && same == req.prompt.size()) return same;
            const size_t chunk = gpu.prefill_chunk_size();
            if (same && same == prefix.tokens.size() && same % chunk == 0) return same;
            return same >= slot.session->prefix.boundary ? slot.session->prefix.boundary : 0;
        };
        int target = -1;
        size_t best = 0;
        for (int i = 0; i < active; ++i) {
            if (running[i]) continue;
            const size_t match = shared(resident[i]);
            if (target < 0 || match > best || (match == best && resident[i].used < resident[target].used)) {
                target = i;
                best = match;
            }
        }
        auto restore = parked.end();
        for (auto it = parked.begin(); it != parked.end(); ++it) {
            const size_t match = shared(*it);
            if (match > best) {
                best = match;
                restore = it;
            }
        }
        try {
            if (restore != parked.end()) {
                Slot saved = std::move(*restore);
                parked.erase(restore);
                auto data = store.take(saved.used);
                park(target);
                if (!data.empty()) {
                    gpu.set_ablate(saved.session->prefix_ablate);
                    gpu.unpark_prefix(data);
                    if (env_flag("TINTERO_QWEN4_BATCH_TRACE"))
                        std::fprintf(stderr, "qwen4 prefix: restored_bytes=%zu total_parked_bytes=%zu\n",
                                     data.size(), store.ram_bytes());
                    resident[target] = std::move(saved);
                }
            } else if (!best) {
                park(target);
            }
            if (!resident[target].session) {
                resident[target].session = std::make_unique<Session>(
                    prototype.weights, prototype.gpu_model, nullptr, prototype.context, prototype.eos);
                resident[target].session->persistent = prototype.persistent;
                resident[target].session->live_lora = prototype.live_lora;
                resident[target].session->lora_cache_budget = prototype.lora_cache_budget;
                resident[target].session->grammar_vocab = prototype.grammar_vocab;
                resident[target].session->decision = prototype.decision;
                resident[target].session->score_snapshot = prototype.score_snapshot;
            }
            resident[target].used = ++clock;
            return target;
        } catch (...) {
            forget(target);
            throw;
        }
    };
    auto handle_lora_control = [&](const std::string& line) {
        try {
            if (!prototype.live_lora) throw std::invalid_argument("live LoRA is disabled");
            std::istringstream in(line);
            std::string command, id, encoded, extra;
            in >> command >> id;
            const auto generation = parse_generation(id);
            if (!generation) throw std::invalid_argument("LoRA generation 0 is reserved");
            if (command == "LORA_LOAD") {
                if (!(in >> encoded) || (in >> extra))
                    throw std::invalid_argument("expected an encoded LoRA path");
                const auto spec = decode_lora_spec(encoded);
                gpu.load_lora(generation, spec);
            } else {
                if (in >> extra) throw std::invalid_argument("unexpected LoRA unload argument");
                for (int s = 0; s < active; ++s) {
                    if (running[s] && running[s]->lora_generation == generation)
                        throw std::runtime_error("LoRA generation is in use by an active slot");
                }
                for (int s = 0; s < active; ++s) {
                    if (!running[s] && resident[s].session &&
                        resident[s].session->prefix_lora_generation == generation) {
                        forget(s);
                    }
                }
                for (auto it = parked.begin(); it != parked.end(); ) {
                    if (it->session && it->session->prefix_lora_generation == generation) {
                        store.erase(it->used);
                        it = parked.erase(it);
                    } else {
                        ++it;
                    }
                }
                gpu.unload_lora(generation);
            }
            {
                std::lock_guard lock(output_mutex);
                std::printf("LORA_OK %zu\n", store.ram_bytes());
                std::fflush(stdout);
            }
        } catch (const std::exception& e) {
            std::string message(e.what());
            std::replace(message.begin(), message.end(), '\n', ' ');
            std::replace(message.begin(), message.end(), '\r', ' ');
            std::lock_guard lock(output_mutex);
            std::printf("LORA_ERR %s\n", message.c_str());
            std::fflush(stdout);
        }
    };
    std::vector<GpuModel::DecodeRow> decode_rows;
    std::vector<GpuModel::VerifyRow> verify_rows;
    std::vector<GpuModel::DraftRow> draft_rows;
    draft_rows.reserve(active);
    decode_rows.reserve(active);
    verify_rows.reserve(active);
    prototype.ready(active, cached, park_mib, true, disk_mib);
    std::thread reader([&] {
        bool cancel = false;
        try {
            std::string line;
            while (std::getline(input, line)) {
                std::istringstream words(line);
                std::string op, rid, word;
                words >> op;
                std::lock_guard lock(mutex);
                if (op == "QUIT") {
                    cancel = true;
                    break;
                }
                if (op == "STOP") {
                    if (words >> rid) {
                        auto found = stops.find(rid);
                        if (found != stops.end()) found->second->store(true);
                    } else {
                        for (auto& [id, stop] : stops) stop->store(true);
                    }
                } else if (op == "LORA_LOAD" || op == "LORA_UNLOAD") {
                    control_pending.push_back(std::move(line));
                    changed.notify_one();
                } else if (op == "SCORE") {
                    if (!prototype.decision) {
                        // Answered immediately even while GEN jobs are active.
                        emit_score_disabled(line);
                    } else {
                        score_pending.push_back(std::move(line));
                        changed.notify_one();
                    }
                } else if (op == "GEN" || op == "GENI") {
                    words >> word;  // generation limit
                    while (words >> word && word.find('=') != std::string::npos && word.find_first_of("/\\") > word.find('=')) {
                        if (word.starts_with("rid=")) {
                            rid = word.substr(4);
                            const auto end = static_cast<size_t>(words.tellg());
                            if (end != std::string::npos) line.erase(end - word.size(), word.size() + 1);
                            break;
                        }
                    }
                    if (rid.empty() || rid.find_first_not_of("0123456789") != std::string::npos || stops.contains(rid)) {
                        std::fprintf(stderr, "qwen4: batched GEN requires a unique numeric rid\n");
                        continue;
                    }
                    auto stop = std::make_shared<std::atomic_bool>(false);
                    stops.emplace(rid, stop);
                    pending.push_back({std::move(rid), std::move(line), std::move(stop)});
                    changed.notify_one();
                }
            }
        } catch (...) {
            std::fprintf(stderr, "qwen4: batch input failed\n");
            cancel = true;
        }
        // getline also stops on a read error reported only through the stream
        // state (badbit); that is not EOF and must cancel like QUIT.
        if (!cancel && input.bad()) {
            std::fprintf(stderr, "qwen4: batch input failed\n");
            cancel = true;
        }
        std::lock_guard lock(mutex);
        closed = true;
        // EOF drains queued and in-flight requests; only QUIT/read errors cancel them.
        if (cancel)
            for (auto& [id, stop] : stops) stop->store(true);
        changed.notify_one();
    });

    auto release = [&](const std::string& rid) {
        std::lock_guard lock(mutex);
        stops.erase(rid);
    };
    auto handle_score = [&](const std::string& line) {
        try {
            if (!prototype.decision) {
                emit_score_disabled(line);
                return;
            }
            // Exclusive between scheduler turns: no GEN job is running, so SCORE
            // uses slot 0's sequence scratch and restores that slot's GEN state
            // (position, recurrent buffers, KV rows, checkpoints, LoRA/ablation)
            // before returning; other parked or resident slots are untouched.
            gpu.select_slot(0);
            if (resident[0].session) {
                resident[0].session->score_command(line);
            } else {
                Session temp(prototype.weights, prototype.gpu_model, nullptr, prototype.context, prototype.eos);
                temp.live_lora = prototype.live_lora;
                temp.lora_cache_budget = prototype.lora_cache_budget;
                temp.grammar_vocab = prototype.grammar_vocab;
                temp.decision = prototype.decision;
                temp.score_snapshot = prototype.score_snapshot;
                temp.score_command(line);
            }
        } catch (const std::exception& e) {
            emit_score_engine_error(line, e.what());
        } catch (...) {
            emit_score_engine_error(line, "unknown SCORE failure");
        }
    };
    int jobs = 0;
    int prefill_cursor = 0;
    for (;;) {
        bool score_ran = false;
        for (;;) {
            std::string ctrl, score_line;
            bool have_ctrl = false, have_score = false;
            {
                std::unique_lock lock(mutex);
                if (!jobs && pending.empty() && control_pending.empty() && score_pending.empty()) {
                    changed.wait(lock, [&] {
                        return closed || !pending.empty() || !control_pending.empty() || !score_pending.empty();
                    });
                }
                if (!control_pending.empty()) {
                    ctrl = std::move(control_pending.front());
                    control_pending.pop_front();
                    have_ctrl = true;
                } else if (!jobs && !score_ran && !score_pending.empty()) {
                    score_line = std::move(score_pending.front());
                    score_pending.pop_front();
                    have_score = true;
                }
            }
            if (have_ctrl) {
                handle_lora_control(ctrl);
                continue;
            }
            if (have_score) {
                score_ran = true;
                handle_score(score_line);
                break;  // at most one SCORE per outer iteration; admit GENs next
            }
            break;
        }
        while (jobs < active) {
            Command cmd;
            {
                std::unique_lock lock(mutex);
                // EOF closes input after setting closed, but queued GENs must
                // still be admitted and drained; only QUIT/read errors cancel.
                if (pending.empty()) break;
                // Do not admit new GENs ahead of a due SCORE; only after this
                // outer iteration already ran one SCORE do queued GENs get in.
                if (!score_pending.empty() && !score_ran) break;
                cmd = std::move(pending.front());
                pending.pop_front();
            }
            if (*cmd.stop) {
                write_line("DONE", cmd.rid, "0 0 0 0 cancel 0 0 0");
                release(cmd.rid);
                continue;
            }
            try {
                auto req = prototype.parse(cmd.line);
#ifdef TINTERO_HAVE_MONGRELKV
                if (req.has_mongrel_kv)
                    throw std::invalid_argument("mongrel_kv:unsupported_architecture: MongrelKV requires single-slot Qwen4 CUDA");
#endif
                if (!req.cache_salt.empty())
                    throw std::invalid_argument("cache_salt requires single-slot Qwen4 mode");
                prototype.prepare(req);
                const uint64_t lora_gen = req.lora_generation;
                const int slot = bind(req);
                auto generation = resident[slot].session->generate(std::move(req), *cmd.stop, true, cmd.rid, slot);
                running[slot].emplace(Job{std::move(cmd), std::move(generation), lora_gen});
                ++jobs;
            } catch (const std::exception& e) {
                write_line("ERR", cmd.rid, "%s", e.what());
                release(cmd.rid);
            }
        }
        if (!jobs) {
            std::lock_guard lock(mutex);
            if (closed && pending.empty() && control_pending.empty() && score_pending.empty()) break;
            continue;
        }
        gpu.set_batch_load(jobs);
        decode_rows.clear();
        verify_rows.clear();
        bool prefilled = false;
        draft_rows.clear();
        auto advance = [&](int slot) {
            auto& job = running[slot];
            if (!job) return;
            const auto before = job->generation.task.promise().step;
            if (before.kind == BatchYield::Kind::Prefill && prefilled && !*job->command.stop) return;
            try {
                gpu.select_slot(slot);
                if (prototype.live_lora) {
                    gpu.select_lora(job->lora_generation);
                }
                job->generation.advance();
                if (job->generation.task.done()) {
                    release(job->command.rid);
                    job.reset();
                    --jobs;
                } else {
                    if (before.kind == BatchYield::Kind::Prefill) prefilled = true;
                    const auto& step = job->generation.task.promise().step;
                    if (step.kind == BatchYield::Kind::Decode) {
                        decode_rows.push_back(GpuModel::DecodeRow{
                            step.slot, step.tokens[0], step.logits, step.candidates, step.lora_generation, step.greedy});
                    } else if (step.kind == BatchYield::Kind::Draft) {
                        draft_rows.push_back(step.draft);
                    } else if (step.kind == BatchYield::Kind::Verify) {
                        verify_rows.push_back(GpuModel::VerifyRow{
                            step.slot, step.tokens, step.count, step.logits, step.candidates, step.lora_generation, step.greedy});
                    }
                }
            } catch (const std::exception& e) {
                write_line("ERR", job->command.rid, "%s", e.what());
                release(job->command.rid);
                job.reset();
                forget(slot);
                --jobs;
            }
        };
        for (int offset = 0; offset < active; ++offset) advance((prefill_cursor + offset) % active);
        // Keep verification in this same scheduler turn. A draft can only
        // yield verification or finish before another draft is requested.
        if (!draft_rows.empty()) {
            try {
                gpu.draft_batch(draft_rows);
            } catch (const std::exception& e) {
                for (const auto& row : draft_rows) {
                    auto& job = running[row.slot];
                    write_line("ERR", job->command.rid, "%s", e.what());
                    release(job->command.rid);
                    job.reset();
                    forget(row.slot);
                    --jobs;
                }
                draft_rows.clear();
            }
            for (const auto& row : draft_rows) advance(row.slot);
        }
        prefill_cursor = (prefill_cursor + 1) % active;
        decode_rows.erase(std::remove_if(decode_rows.begin(), decode_rows.end(), [&](const auto& row) {
            return running[row.slot]->command.stop->load();
        }), decode_rows.end());
        verify_rows.erase(std::remove_if(verify_rows.begin(), verify_rows.end(), [&](const auto& row) {
            return running[row.slot]->command.stop->load();
        }), verify_rows.end());
        if (!decode_rows.empty()) {
            try {
                gpu.decode_batch(decode_rows);
            } catch (const std::exception& e) {
                // A failed layer can have advanced mutable state in any row of this step.
                for (const auto& row : decode_rows) {
                    auto& job = running[row.slot];
                    write_line("ERR", job->command.rid, "%s", e.what());
                    release(job->command.rid);
                    job.reset();
                    forget(row.slot);
                    --jobs;
                }
            }
        }
        if (!verify_rows.empty()) {
            try {
                gpu.verify_batch(verify_rows);
            } catch (const std::exception& e) {
                for (const auto& row : verify_rows) {
                    auto& job = running[row.slot];
                    write_line("ERR", job->command.rid, "%s", e.what());
                    release(job->command.rid);
                    job.reset();
                    forget(row.slot);
                    --jobs;
                }
            }
        }
    }
    reader.join();
}

} // namespace

int run(const std::string& path, const std::string& draft_path, const std::string& tokens, int generate,
        int context, bool serve, const std::vector<int>& eos, const std::vector<std::string>& lora_args, int gpus,
        bool decision
#ifdef TINTERO_HAVE_MONGRELKV
        , const tintero::mongrelkv::Policy* mk_policy
#endif
) {
    try {
        const bool live_lora = serve && env_flag("TINTERO_QWEN4_LIVE_LORA");
        if (live_lora && !lora_args.empty())
            throw std::invalid_argument("live LoRA requires a base model without startup --lora");
        // Contract §5.9: SCORE must use base weights.  A startup adapter is
        // loaded as Weights::startup_lora and selected by generation 0, so
        // there is no unadapted binding to select around scoring.
        if (decision && !lora_args.empty())
            throw std::invalid_argument("--decision requires a base model without startup --lora (use live LoRA instead)");
        size_t lora_cache_budget = size_t(256) << 20;
        if (live_lora) {
            if (const char* value = std::getenv("TINTERO_QWEN4_LORA_CACHE_MIB")) {
                const int mib = parse_int(value);
                if (mib < 0 || mib > 16384) throw std::invalid_argument("LoRA cache budget must be 0..16384 MiB");
                lora_cache_budget = size_t(mib) << 20;
            }
        }
        Weights weights(path, draft_path, lora_args);
        const int64_t trained_context = weights.integer(weights.key("context_length"));
        if (context > trained_context) throw std::invalid_argument("requested context exceeds Qwen4 model context");
        const int requested = env_int("TINTERO_QWEN4_BATCH", 1, GpuModel::kMaxActiveSlots);
        const int park_mib = env_int("TINTERO_QWEN4_SLOT_PARK_MIB", 0, 65536);
        const int disk_mib = env_int("TINTERO_QWEN4_SLOT_DISK_MIB", 0, 2147483647);
        const int slots = env_int("TINTERO_QWEN4_CACHE_SLOTS", requested, std::max(64, GpuModel::kMaxActiveSlots));
        const bool multi_requested = serve && (requested > 1 || ((park_mib || disk_mib) && slots > 1));
        const bool batch_enabled = multi_requested;
        const bool enable_mtp = gpus == 1 && (!draft_path.empty() || env_flag_default_on("TINTERO_QWEN4_MTP"));
        const bool use_cpu_ref = env_flag("TINTERO_QWEN4_CPU_REF");
        if (gpus == 2 && (!draft_path.empty() || !lora_args.empty() || live_lora || use_cpu_ref ||
                          requested != 1 || slots != 1 || park_mib || disk_mib))
            throw std::invalid_argument("Qwen4 --gpus 2 requires one GPU-backed text sequence without drafts or LoRA");
        std::unique_ptr<GpuModel> gpu_model;
        std::unique_ptr<Model> cpu_model;
        if (use_cpu_ref) {
            cpu_model = std::make_unique<Model>(weights);
        } else {
            gpu_model = std::make_unique<GpuModel>(weights, context, enable_mtp, gpus, serve ? requested : 1);
        }
        tintero::PrefixArchive persistent;
        Session session{weights, gpu_model.get(), cpu_model.get(), context, eos, gpus};
        session.decision = decision;
        // Test/benchmark-only knob read once at startup: force the recompute path on HIP.
        session.score_snapshot = !env_flag("TINTERO_SCORE_NO_SNAPSHOT");
#ifdef TINTERO_HAVE_MONGRELKV
        if (mk_policy) session.mk_policy = *mk_policy;
#endif
        if (serve && gpu_model && gpus == 1) {
            std::string layout = "qwen4/" + std::to_string(gpu_model->prefill_chunk_size()) + "/" +
                                 std::to_string(gpu_model->has_draft());
            // Older split snapshots may contain states continued from decode.
            if (gpu_model->split_prompt_gemm())
                layout += prefix_turn_enabled(*gpu_model) ? "/split1024" : "/split1024-replay";
            // The slot sizes are not in the fingerprint, but they choose between the two serving paths.
            if (batch_enabled) layout += "/batch";
            // Ablated requests are left out one by one.
            bool supported = env_flag("TINTERO_QWEN4_PREFIX") && !live_lora && lora_args.empty() &&
                             !gpu_model->has_dflash();
            if (supported && tintero::prefix_identity::scoped_disk()) {
                const auto device = gpu_model->prefix_device_key();
                if (device.empty()) supported = false;
                else layout += "/" + device;
            }
            persistent.open(weights.shard_paths(), layout, context, gpu_model->checkpoint_bytes(0), supported);
            if (persistent) session.persistent = &persistent;
        }
        session.live_lora = live_lora;
        session.lora_cache_budget = lora_cache_budget;
        if (serve && !batch_enabled && gpu_model && !gpu_model->has_dflash() && env_flag("TINTERO_QWEN4_PREFIX"))
            session.systems.budget = size_t(env_int("TINTERO_QWEN4_SYSTEM_PREFIX_MIB", 0, 16384)) << 20;
        std::fprintf(stderr, "tintero: native Qwen4 CUDA (%s), %lld transformer blocks, ctx=%d\n",
                     use_cpu_ref ? "cpu-ref" : "gpu-resident",
                     static_cast<long long>(weights.integer(weights.key("block_count"))), context);
        if (serve) {
            if (session.eos.empty()) session.eos.push_back(static_cast<int>(weights.integer("tokenizer.ggml.eos_token_id")));
            if (batch_enabled && gpu_model) {
                const int active = gpu_model->configure_slots(requested);
                const int effective_park_mib = park_mib ? park_mib
                    : (live_lora ? static_cast<int>(lora_cache_budget >> 20) : 0);
                const bool prefix_enabled = env_flag("TINTERO_QWEN4_PREFIX") || (live_lora && lora_cache_budget > 0);
                const int cached = (prefix_enabled && (effective_park_mib || disk_mib))
                    ? std::max(std::max(active, slots), live_lora ? active + 8 : active)
                    : active;
                std::fprintf(stderr, "qwen4: active_slots=%d requested=%d cache_slots=%d slot_park_mib=%d dflash=%d mtp=%d live_lora=%d\n",
                             active, requested, cached, cached > active ? effective_park_mib : 0,
                             int(gpu_model->has_dflash()), int(gpu_model->has_draft() && !gpu_model->has_dflash()), int(live_lora));
                serve_batch(session, std::cin, active, cached, cached > active ? effective_park_mib : 0,
                            cached > active ? disk_mib : 0);
            } else {
                if (multi_requested)
                    std::fprintf(stderr, "qwen4: active_slots=1; CPU reference uses serial generation\n");
                ik2_metal::serve(session, std::cin);
            }
        } else {
            Request req;
            req.prompt = token_ids(tokens);
            req.limit = generate;
            req.stops = eos;
            const std::atomic_bool stop{false};
            session.prepare(req);
            auto generation = session.generate(std::move(req), stop, false);
            generation.advance();
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tintero: %s\n", e.what());
        return 1;
    }
}

} // namespace qwen4
