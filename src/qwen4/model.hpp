#pragma once

#include "weights.hpp"

#include <memory>
#ifdef TINTERO_SYCL
#include <array>
#include <span>
#endif

namespace qwen4 {

// One causal sequence. The weight store can be reused for a new sequence.
class Model {
public:
    explicit Model(Weights& weights);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Prompt tokens before the last one need only update the sequence state.
    Vec step(int token, bool logits = true);
#ifdef TINTERO_SYCL
    // Advance one bounded chunk, leaving logits and sampling to the caller.
    size_t prefill(std::span<const int> tokens);
    void profile_sync();
    int greedy_step(int token);
    const Arch& arch() const;
    size_t host_layers() const;
    std::vector<std::string> host_layer_list() const;
    size_t host_calls() const;
    bool allow_host_layers() const;
    // Available for greedy requests on a model with a resident MTP layer.
    void start_draft();
    void stop_draft();
    struct Block {
        std::array<int, Weights::verification_limit> ids{};
        size_t count = 0, offered = 0;
    };
    Block verified_step(int token, size_t draft_vocab, std::span<const int> continuation,
                        std::span<const int> recent, size_t remaining);
#endif
    void reset();

private:
#ifdef TINTERO_SYCL
    size_t advance_batch(std::span<const int> tokens, std::vector<Vec>* verified);
#endif
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
