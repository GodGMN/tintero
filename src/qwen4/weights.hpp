#pragma once

#include "arch.hpp"
#include "expert_placement.hpp"

#include <cstddef>
#include <span>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

using Vec = std::vector<float>;
struct LoraPair;
struct SyclDeltaState;
struct AttentionState;
class HadamardPlan;

// GGUF quant type IDs used by the Qwen4 weight decoders.
enum Quant : uint32_t {
    QUANT_F32     = 0,
    QUANT_F16     = 1,
    QUANT_Q5_0    = 6,
    QUANT_Q8_0    = 8,
    QUANT_Q2_K    = 10,
    QUANT_Q3_K    = 11,
    QUANT_Q4_K    = 12,
    QUANT_Q5_K    = 13,
    QUANT_Q6_K    = 14,
    QUANT_IQ2_XXS = 16,
    QUANT_IQ2_XS  = 17,
    QUANT_IQ3_XXS = 18,
    QUANT_IQ4_NL  = 20,
    QUANT_IQ3_S   = 21,
    QUANT_IQ2_S   = 22,
    QUANT_IQ4_XS  = 23,
    QUANT_IQ1_M   = 29,
    QUANT_BF16    = 30,
    QUANT_TQ1_0   = 34,
    // Internal Tintero tensor formats for native safetensors / Blackwell NVFP4 checkpoints.
    QUANT_F8_E4M3 = 100,
    QUANT_NVFP4   = 101,
};

struct TensorView {
    const uint8_t* data = nullptr; // Device pointer if on_gpu == true, else host mmap pointer
    const uint8_t* host = nullptr; // Always valid host mmap pointer
    uint32_t type = 0;
    int width = 0;                 // shape[0] (columns / K)
    int rows = 0;                  // shape[1] (rows / N) or 1 for 1D
    int experts = 1;               // shape[2] (E) if 3D, else 1
    size_t row_bytes = 0;          // bytes per row
    size_t expert_bytes = 0;       // rows * row_bytes
    size_t total_bytes = 0;        // experts * expert_bytes
    int file_idx = -1;             // index into Weights::shard_paths()
    uint64_t file_offset = 0;      // absolute byte offset inside shard_paths()[file_idx]
    bool on_gpu = false;
    const std::vector<LoraPair>* lora = nullptr;
    const void* nvfp4_group = nullptr; // qwen4::st::Nvfp4ExpertGroup* when type == QUANT_NVFP4
};

void pack_nvfp4_expert_group(const void* nvfp4_group, int expert, uint8_t* dst);

// GGUF dimensions are returned in file order. Dimension zero varies fastest.
// The card cannot hold the dense weights and one layer of routed experts beside the reserve.
struct GpuBudgetError : std::runtime_error {
    GpuBudgetError(size_t free_b, size_t total_b, size_t reserve_b, size_t dense_b, size_t layer_b, bool capped_)
        : std::runtime_error("Qwen4 GPU: not enough GPU memory for the dense weights and one layer of experts"),
          free_bytes(free_b), total_bytes(total_b), reserve_bytes(reserve_b), dense_bytes(dense_b),
          layer_bytes(layer_b), capped(capped_) {}
    size_t free_bytes;      // free VRAM at load, after TINTERO_QWEN4_VRAM_CAP_MIB
    size_t total_bytes;
    size_t reserve_bytes;   // smallest reserve candidate
    size_t dense_bytes;
    size_t layer_bytes;     // largest single layer of routed experts
    bool capped;            // free_bytes comes from TINTERO_QWEN4_VRAM_CAP_MIB
};

class Weights {
public:
#ifdef TINTERO_SYCL
    struct SyclOptions {
        bool cpu = false;
        bool scalar_reference = false;
        bool preload_experts = false;
        size_t cache_mib = 512;
        bool xmx = false;
        bool mtp = false;
        int max_context = 0;
        bool preload_projections = false;
        bool host_vocab = false;
        bool allow_host_layers = false;
    };
    Weights(const std::string& path, SyclOptions options);
    static constexpr size_t prompt_batch = 256;
    static constexpr size_t verification_limit = 128;
    static constexpr size_t draft_batch = 5; // One seed and up to four MTP proposals.
    static constexpr bool is_prompt_batch(size_t n) {
        return (n >= 2 && n <= draft_batch) || n == 8 || n == 16 || n == 32 || n == 64 ||
               n == 128 || n == prompt_batch;
    }
    bool can_batch() const;
    void synchronize();
    bool mtp_enabled() const;
    void append_kv(const std::string& prefix, const Vec& x, AttentionState& state, size_t batch);
    void prefetch_ple_row(int64_t index) const;
    struct DraftVocabulary {
        size_t rows;
        std::vector<int> pages;
        bool adaptive = false;
    };
    // A tile-major snapshot of the last full target search. last is
    // the accepted output row whose alternatives can guide the next block.
    struct TargetTiles {
        struct Winner { float score; int id; };
        std::vector<Winner> best;
        size_t rows = 0, last = 0;
    };
    DraftVocabulary draft_vocabulary(const std::string& name, size_t limit, std::span<const int> recent,
                                     const TargetTiles& previous) const;
    int greedy(const std::string& name, const Vec& x, const DraftVocabulary* draft = nullptr,
               float* tile_gap = nullptr, TargetTiles* target = nullptr);
    void greedy_batch(const std::string& name, const Vec& x, std::span<int> ids, TargetTiles& target);
    // A resident prompt input borrows the mixer's device output until
    // the next projection. A scalar fallback can still download it.
    struct PromptInput {
        const Vec& host;
        size_t resident = 0;
        PromptInput(const Vec& v, size_t count = 0) : host(v), resident(count) {}
        size_t size() const { return resident ? resident : host.size(); }
    };
    bool attention_block(const std::string& prefix, PromptInput x,
                         std::span<std::vector<int>> selections, AttentionState& state, Vec& output,
                         std::span<Vec> partial_pools = {});
    Vec mix_recurrent(int layer, const std::string& down, const std::string& up,
                      std::span<const float> normalized, size_t width, struct RecurrentState& state, Vec& inject);
    void download_mixer(Vec& hidden, size_t count);
    bool recurrent_block(const std::string& prefix, PromptInput x,
                         size_t key_heads, size_t heads, float eps,
                         std::shared_ptr<SyclDeltaState>& state, Vec& output, size_t batch = 1, bool verify = false);
    bool delta_step(std::shared_ptr<SyclDeltaState>& state, const Vec& qkv,
                    size_t key_heads, const Vec& decay, const Vec& update, Vec& output);
    std::span<float> mixer_input(size_t count);
    // The following projection or fallback download waits for the mixer
    // on the same queue. Its factors then remain valid until the next mix.
    class PendingMix {
        friend class Weights;
        Weights* owner = nullptr;
    public:
        PendingMix() = default;
        PendingMix(const PendingMix&) = delete;
        PendingMix& operator=(const PendingMix&) = delete;
        ~PendingMix();
        std::span<const float> after_projection(const Vec& fallback);
    };
    // With keep_hidden the following projection borrows the device input.
    // If pending is supplied, use pending->after_projection(result) to
    // access the factors. Otherwise the factors are returned in result.
    bool mix_streams(const std::string& down, const std::string& up,
                     std::span<const float> x, size_t width, size_t batch, Vec& result, bool keep_hidden = false,
                     PendingMix* pending = nullptr);
    bool mul_batch(const std::string& name, PromptInput x, Vec& result);
    Vec moe_batch(int layer, PromptInput hidden, size_t n);
    // Dense qwen35 feed-forward: one SwiGLU per block, all three
    // projections and the activation run on the in-order queue.
    Vec swiglu_ffn_batch(int layer, PromptInput hidden, size_t n);
    // Single-token dense feed-forward on the queue. Empty when the chain
    // does not fit; the caller then reports the host activation fallback.
    Vec dense_ffn(int layer, const Vec& hidden);
    // A qwen35 layer without a device path would run on the host. Refuse
    // that unless the caller explicitly allowed it, and count it for INFO.
    void note_host_layer(const std::string& description);
    size_t host_layers() const;
    std::vector<std::string> host_layer_list() const;
    size_t host_calls() const;
    bool allow_host_layers() const;
    Vec mix_moe(int layer, const std::string& down, const std::string& up,
                std::span<const float> normalized, size_t width, Vec& inject);
    enum class ExpertBatch { none, routed, complete };
    ExpertBatch expert_batch(const std::string& prefix, const Vec& x,
                             const std::vector<int>& ids, const Vec& scales, Vec& output) {
        return expert_batch(prefix, x, ids, scales, output, 1);
    }
#else
    // draft_path: the MTP head or DFlash2 drafter GGUF, or empty. An MTP head's block keeps its
    // name (blk.N after the main blocks) and its other tensors get the prefix "mtp.". A DFlash2
    // drafter's tensors all get the prefix "dflash.".
    explicit Weights(const std::string& path, const std::string& draft_path = "",
                     const std::vector<std::string>& lora_args = {});
#endif
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    const Arch& arch() const;
    // The weights stored folded with a Hadamard rotation and the transform each expects of its input.
    const HadamardPlan& hadamard() const;
    // The model's metadata key for a field: its architecture name, a dot and the field.
    std::string key(const std::string& field) const { return arch().key(field); }

    bool has(const std::string& name) const;
    std::vector<int64_t> dims(const std::string& name) const;
    int64_t integer(const std::string& key) const;
    float number(const std::string& key) const;
    std::vector<int64_t> integers(const std::string& key) const;

    void check_draft_tokenizer() const;
#ifndef TINTERO_SYCL
    struct TokenizerMetadata {
        std::string model;
        std::vector<std::string> tokens;
        std::vector<int32_t> token_types;
    };
    TokenizerMetadata tokenizer_metadata() const;
#endif
    bool has_dflash() const;
    bool draft_has(const std::string& key) const;
    int64_t draft_integer(const std::string& key) const;
    float draft_number(const std::string& key) const;
    bool draft_bool(const std::string& key, bool fallback = false) const;
    std::vector<int64_t> draft_integers(const std::string& key) const;

    // Host reference accessors (kept for CPU reference verification & metadata).
    Vec row(const std::string& name, int64_t index);
    Vec tensor(const std::string& name);
    // W·x for the weight as trained: the input of a folded weight is transformed first.
    Vec mul(const std::string& name, const Vec& x, int expert = -1);

    // GPU-resident engine accessors.
    // Uploads model weights to VRAM in priority order, leaving at least `reserve_bytes` free.
    // `resident_extra`: memory that must stay free beside fully resident routed experts (the elastic KV growth up to
    // the context limit); when it does not fit, the experts go to the VRAM expert cache, which can give memory back.
    // `reserve` holds one or more candidates, largest first, and `borrow` the room each one needs in the expert
    // cache above a single layer of experts. The first candidate that leaves room for the dense weights and that
    // cache is used, or the last one when none does. Returns its index. Throws GpuBudgetError when the experts
    // need the cache and not even one layer of them fits.
    int prepare_gpu(std::span<const size_t> reserve, std::span<const size_t> borrow, size_t resident_extra = 0,
                    bool skip_mtp = false, size_t secondary_budget = 0,
                    const RemotePlacementConfig* secondary_cost = nullptr);
    bool secondary_experts(int layer) const;
    // Returns descriptor for a tensor (data is a GPU pointer when on_gpu is true).
    TensorView view(const std::string& name) const;
    // Uploads a small tensor unpacked to FP32 on GPU (cached by name).
    const float* device_f32(const std::string& name);

    size_t gpu_bytes_used() const;
    void load_lora(uint64_t generation, const std::string& spec);
    void select_lora(uint64_t generation);
    size_t unload_lora(uint64_t generation);
    std::pair<int, int> lora_ranks(uint64_t generation) const;
    int dense_lora_rank() const;
    int expert_lora_rank() const;
    // Nonzero when the routed experts did not fit: the GPU memory left for a cache of them.
    size_t expert_cache_bytes() const;
    // True when no reserve candidate left the room a long prompt borrows from the expert cache.
    bool reserve_tight() const;
    int gpu_expert_layers() const;
    int total_expert_layers() const;
    const std::vector<std::string>& shard_paths() const;

private:
    struct Impl;
#ifdef TINTERO_SYCL
    void project_greedy(const std::string& name, const Vec& x, std::span<int> ids, const DraftVocabulary* draft,
                        float* tile_gap, TargetTiles* target);
    // The host can select routed experts while the shared expert
    // consumes the same mixed input on the in-order queue.
    struct Router {
        const std::string& prefix;
        Vec logits;
        const float* shared_logit = nullptr;
        const float* shared_output = nullptr;
        Impl* pending = nullptr;
        ~Router();
    };
    bool mix(const std::string& down, const std::string& up, std::span<const float> x,
             size_t width, size_t batch, Vec& result, bool keep_hidden, Router* router,
             float* deferred_factors = nullptr);
    bool mul_batch(const std::string& name, PromptInput x, Vec& result, Router* router);
    Vec routed(Router& router, PromptInput hidden, size_t n);
    // Batched or resident input has already been uploaded by the router.
    ExpertBatch expert_batch(const std::string& prefix, PromptInput x,
                             const std::vector<int>& ids, const Vec& scales, Vec& output, size_t batch,
                             const Router* router = nullptr);
#endif
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
