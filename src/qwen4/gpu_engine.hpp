#pragma once

#include "weights.hpp"
#include "vision.hpp"
#include "verify_policy.hpp"
#ifdef TINTERO_HAVE_MONGRELKV
#include "../mongrelkv.hpp"
#endif

#include <memory>
#include <string_view>
#include <vector>

namespace qwen4 {

struct DraftVocab;
class DraftFifo;

using CandidateRows = std::vector<std::vector<std::pair<float, int>>>;

// The conditional WHILE graph can crash at the start of decode on WDDM (#245).
// Require an explicit opt-in there. The per-step MTP graphs remain independent.
constexpr bool mtp_cond_graph_enabled(bool windows_wddm, const char* setting) {
    const std::string_view value = setting ? setting : "";
    return windows_wddm ? value == "1" : value != "0";
}

struct DraftStep {
    static constexpr int kMaxCandidates = 16;
    int token = -1;
    int n_candidates = 0;
    int cand_ids[kMaxCandidates] = {};
    double cand_probs[kMaxCandidates] = {};
    float confidence = 1.0f;
};

struct DraftBatch {
    std::vector<DraftStep> steps;
    bool probabilistic = false;

    int confident_prefix(double threshold) const {
        double product = 1.0;
        for (int i = 0; i < static_cast<int>(steps.size()); ++i) {
            product *= steps[i].confidence;
            if (!(product >= threshold)) return i ? i : 1;
        }
        return static_cast<int>(steps.size());
    }

    // Always verify the first proposal. Stop before a low-probability
    // sampled token because later proposals depend on that token.
    int verify_count(double min_p) const {
        const int count = static_cast<int>(steps.size());
        if (probabilistic && min_p > 0.0) {
            for (int i = 1; i < count; ++i) {
                const auto& step = steps[i];
                for (int j = 0; j < step.n_candidates; ++j) {
                    if (step.cand_ids[j] == step.token && step.cand_probs[j] < min_p) return i;
                }
            }
        }
        return count;
    }
};

class GpuModel {
public:
    explicit GpuModel(Weights& weights, int max_context = 0, bool enable_mtp = true, int gpus = 1,
                      int requested_slots = 1);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    struct DecodeRow {
        int slot;
        int token;
        Vec* logits;
        CandidateRows* candidates;
        uint64_t lora_generation = 0;
        bool greedy = false;
    };
    struct DraftRow {
        int slot, token, count;
        const std::vector<int>* output;
        std::vector<int>* proposals;
    };
    bool can_group_drafts() const;
    void draft_batch(const std::vector<DraftRow>& rows);
    struct VerifyRow {
        int slot;
        const int* tokens;
        int count;
        Vec* logits;
        CandidateRows* candidates;
        uint64_t lora_generation = 0;
        bool greedy = false;
    };
    // Maximum concurrent active sequences admitted on one GPU, independent of the
    // per-sequence speculative verification window (16 tokens).
    static constexpr int kMaxActiveSlots = 64;
    int configure_slots(int requested);
    bool adaptive_rdna4() const;
    // Called before resuming any request in a scheduler turn.
    void set_batch_load(int jobs);
    void select_slot(int slot);
    void decode_batch(const std::vector<DecodeRow>& rows);
    void verify_batch(const std::vector<VerifyRow>& rows);
    size_t parked_prefix_bytes() const;
    std::vector<uint8_t> park_prefix();
    void unpark_prefix(const std::vector<uint8_t>& data);
    void forget_prefix();
    void replace_prefix(int prompt_tokens, bool extension);

    void reset();
    // Synchronize the score stream for TINTERO_SCORE_PROFILE only.
    void profile_sync();
    bool supports_ablate() const;
    // Actual per-sequence ablation flag (for callers that must preserve it).
    bool ablate_enabled() const;
    // Currently selected live LoRA generation (0 for base/startup weights).
    uint64_t active_lora_generation() const;
    // Set before preparing a prompt. A change invalidates both saved checkpoints.
    void set_ablate(bool enabled);
    // Checkpoints of a prompt: after its last token, and at a chunk boundary before it.
    // A later prompt that starts with the same tokens continues from one of them.
    enum class PrefixPoint { PromptEnd, ChunkBoundary };
    size_t save_prefix(PrefixPoint point);
    int restore_prefix(PrefixPoint point);
    // Flush any deferred combine/MTP backlog at turn end so the live GPU state
    // can be resumed directly by the next turn without a full checkpoint copy.
    int prepare_live_turn();
    int resume_live_turn(int position);
    void advance_mtp(int token);
    // Host checkpoints contain only the recurrent state. KV stays in the active sequence.
    std::vector<uint8_t> save_window_state(int position);
    std::vector<uint8_t> download_prompt_state(int position, PrefixPoint point = PrefixPoint::PromptEnd);
    int restore_window_state(int position, const std::vector<uint8_t>& data);
    struct PrefixSnapshot {
        std::vector<uint8_t> data;
        int position = 0;
        int boundary = 0;
    };
    size_t snapshot_bytes(int boundary);
    size_t checkpoint_bytes(int position);
    std::string prefix_device_key() const;
    PrefixSnapshot snapshot_prefix(int boundary);
    void import_prefix(const PrefixSnapshot& snapshot);
    // Bytes of each KV piece of a snapshot that holds rows [0, position), in snapshot order.
    std::vector<size_t> kv_pieces(int position);
    // Rows [from, to) of every KV piece, back to back: what a snapshot at `to` adds to one at `from`.
    std::vector<uint8_t> download_rows(int from, int to);
    void load_lora(uint64_t generation, const std::string& spec);
    void select_lora(uint64_t generation);
    void unload_lora(uint64_t generation);
    bool supports_images() const;
    void set_image_prompt(VisionPrompt prompt);
    Vec step(int token, bool logits = true, CandidateRows* top20 = nullptr, bool greedy = false);
    // following counts remaining contiguous prompt tokens for QSA scratch sizing
    // and advisory PLE reads. PLE looks ahead by at most two windows.
    Vec prefill_chunk(const int* tokens, int count, bool logits = true, int checkpoint_at = -1,
                      CandidateRows* top20 = nullptr, int system_at = -1, int following = 0);
    Vec prefill(const std::vector<int>& tokens, bool logits = true);

    // Drafting with the MTP head or DFlash2 drafter, when the weights include one.
    // Each generated token goes through draft() / draft_multi() / draft_block() and then
    // verify() with the proposals appended. keep() says how many of the verified tokens stand.
    bool has_draft() const;
    bool strict_draft_verify() const;
    int mtp_verify_snapshots() const;
    bool has_dflash() const;
    int draft_max_tokens() const;
    int draft_steps() const;
    int suffix_limit() const;
    int draft(int token);
    const DraftVocab& draft_vocab() const;
    int sync_draft_fifo(DraftFifo& fifo);
    int draft_vocab_limit() const;
    // state_only permits an empty result when the caller already has a direct suffix draft.
    // Optional emitted output ends in token and supplies the history for advisory PLE reads.
    const std::vector<float>& mtp_confidences() const;
    std::vector<int> draft_multi(int token, int count, bool limit_vocab = false, bool state_only = false,
                                 const std::vector<int>* output = nullptr);
    DraftBatch draft_block(int token, int max_draft, double temperature = 0.0, const double* uniforms = nullptr);
    Vec verify(const int* tokens, int count, CandidateRows* top20 = nullptr, bool greedy = false);
    void keep(int kept);
    // Cold-path lazy D2H sync for a single row of logits from the most recent
    // step()/verify()/prefill_chunk() call. Re-projects from d_hidden if a fast
    // head path (bitplane or head proxy) bypassed full d_logits.
    Vec download_last_logits_row(int row = 0);

    // Where the routed experts are, counted once per (layer, expert): VRAM (a resident layer or a
    // cache row), else pinned host RAM, else only in the model file. host_pool_bytes is 0 without
    // a pinned host store.
    struct ExpertResidency {
        int total = 0, vram = 0, ram = 0, disk = 0;
        size_t cache_bytes = 0, host_pool_bytes = 0;
    };
    ExpertResidency expert_residency() const;
    // Running expert-cache totals since load. Callers take differences around a request.
    // Lookups count only the layers that go through the cache, so resident layers add nothing.
    // doorbell_stalls counts the rounds the doorbell stall guard released and repeated.
    struct ExpertCounters {
        long decode_hits = 0, decode_lookups = 0;
        size_t upload_bytes = 0, disk_bytes = 0;
        long doorbell_stalls = 0;
    };
    ExpertCounters expert_counters() const;

    int max_context() const;
    int position() const;
    int prefill_chunk_size() const;
    bool split_prompt_gemm() const;
    int prefill_window_size() const;

    struct MongrelKvLayout {
        int n_layers = 0;
        int n_gdn = 0;
        int n_qsa = 0;
        int width = 0;
        int streams = 0;
        int vocab = 0;
        int ssm_dim = 0;
        int ssm_key_heads = 0;
        int ssm_val_heads = 0;
        int ssm_taps = 0;
        int attn_kv_heads = 0;
        int attn_head_dim = 0;
        int idx_dim = 0;
        int pool_size = 0;
        bool has_any_ple = false;
        int ple_layer_count = 0;
        int ple_index = 0;
        int ple_kernel = 0;
        int ple_dilation = 0;
        int64_t ple_eos = 0;
        bool has_mtp = false;
        bool has_dflash = false;
        bool recent_kv = false;
        int kv_mode = 0;  // 0=F16, 1=Q8, 2=Q4, 3=K8V4
    };
    MongrelKvLayout mongrel_kv_layout() const;
#ifdef TINTERO_HAVE_MONGRELKV
    // Non-mutating check whether a tenant-isolated GPU hydrated cache entry exists (for Phase-1 planning).
    bool has_mongrel_kv_cache(const tintero::mongrelkv::HydratedCacheKey& key) const;
    // Look up tenant-isolated GPU hydrated cache and restore directly via async D2D copy.
    bool try_restore_mongrel_kv_cache(const tintero::mongrelkv::HydratedCacheKey& key,
                                      int& out_n_pos,
                                      std::vector<int32_t>& out_tok_hist);
    // Stream compact MHSP raw plan directly into live GPU buffers via bounded pinned ring,
    // fuse GDN INT8_G32/BF16/FP32 dequant + GGUF head-tiling on device, and populate bounded
    // tenant-isolated GPU hydrated cache when VRAM headroom permits.
    int hydrate_mongrel_kv_direct(const uint8_t* wire,
                                  size_t wire_len,
                                  const tintero::mongrelkv::Qwen4MhspRawPlan& plan,
                                  const tintero::mongrelkv::HydratedCacheKey& cache_key);
    void clear_mongrel_kv_cache();
    // Noexcept Phase-2 CUDA/HIP error recovery: clears sticky error state, drains pinned ring,
    // clears GPU hydrated cache, forgets prefix, and scrubs live device buffers.
    void rollback_mongrel_kv_phase2() noexcept;
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
