#pragma once

#include "weights.hpp"
#include "vision.hpp"

#include <memory>
#include <vector>

namespace qwen4 {

using CandidateRows = std::vector<std::vector<std::pair<float, int>>>;

struct DraftStep {
    static constexpr int kMaxCandidates = 16;
    int token = -1;
    int n_candidates = 0;
    int cand_ids[kMaxCandidates] = {};
    double cand_probs[kMaxCandidates] = {};
};

struct DraftBatch {
    std::vector<DraftStep> steps;
    bool probabilistic = false;
};

class GpuModel {
public:
    explicit GpuModel(Weights& weights, int max_context = 0, bool enable_mtp = true);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    struct DecodeRow {
        int slot;
        int token;
        Vec* logits;
        CandidateRows* candidates;
        uint64_t lora_generation = 0;
    };
    struct VerifyRow {
        int slot;
        const int* tokens;
        int count;
        Vec* logits;
        CandidateRows* candidates;
        uint64_t lora_generation = 0;
    };
    int configure_slots(int requested);
    void select_slot(int slot);
    void decode_batch(const std::vector<DecodeRow>& rows);
    void verify_batch(const std::vector<VerifyRow>& rows);
    size_t parked_prefix_bytes() const;
    std::vector<uint8_t> park_prefix();
    void unpark_prefix(const std::vector<uint8_t>& data);
    void forget_prefix();

    void reset();
    bool supports_ablate() const;
    // Set before preparing a prompt. A change invalidates both saved checkpoints.
    void set_ablate(bool enabled);
    // Checkpoints of a prompt: after its last token, and at a chunk boundary before it.
    // A later prompt that starts with the same tokens continues from one of them.
    enum class PrefixPoint { PromptEnd, ChunkBoundary };
    size_t save_prefix(PrefixPoint point);
    int restore_prefix(PrefixPoint point);
    struct PrefixSnapshot {
        std::vector<uint8_t> data;
        int position = 0;
        int boundary = 0;
    };
    size_t snapshot_bytes(int boundary);
    PrefixSnapshot snapshot_prefix(int boundary);
    void import_prefix(const PrefixSnapshot& snapshot);
    void load_lora(uint64_t generation, const std::string& spec);
    void select_lora(uint64_t generation);
    void unload_lora(uint64_t generation);
    bool supports_images() const;
    void set_image_prompt(VisionPrompt prompt);
    Vec step(int token, bool logits = true, CandidateRows* top20 = nullptr);
    Vec prefill_chunk(const int* tokens, int count, bool logits = true, int checkpoint_at = -1, CandidateRows* top20 = nullptr);
    Vec prefill(const std::vector<int>& tokens, bool logits = true);

    // Drafting with the MTP head or DFlash2 drafter, when the weights include one.
    // Each generated token goes through draft() / draft_multi() / draft_block() and then
    // verify() with the proposals appended. keep() says how many of the verified tokens stand.
    bool has_draft() const;
    bool has_dflash() const;
    int draft_max_tokens() const;
    int draft_steps() const;
    int draft(int token);
    std::vector<int> draft_multi(int token, int count);
    DraftBatch draft_block(int token, int max_draft, double temperature = 0.0, const double* uniforms = nullptr);
    Vec verify(const int* tokens, int count, CandidateRows* top20 = nullptr);
    void keep(int kept);

    int max_context() const;
    int position() const;
    int prefill_chunk_size() const;
    int prefill_window_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
