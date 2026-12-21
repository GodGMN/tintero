#pragma once

#include "weights.hpp"

#include <memory>
#ifdef TINTERO_SYCL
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
    int greedy_step(int token);
#endif
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
