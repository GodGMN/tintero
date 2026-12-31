#pragma once

#include "systemone/setscore_session.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tintero::lfm3 {

// Native LFM3 (LiquidAI d1-2B) text backbone on HIP.
//
// Loads an `lfm3` GGUF (Q8_0 + F32 tensors; extra vision/mmproj tensors are
// ignored) and evaluates one packed set per call with set attention:
// positions 0..T-1, full-attention layers use the set mask, sliding-window
// layers are causal with the configured window, convolutions are causal with
// a zero left state.  Activations and accumulation are FP32 throughout; weights
// are dequantized in-kernel and no state or cache is shared between calls.
class Lfm3Engine final : public systemone::SetScoreEngine {
public:
    explicit Lfm3Engine(const std::string& model_path);
    ~Lfm3Engine() override;

    // Read lfm3.context_length from the GGUF metadata without uploading any
    // weights (used by the serve entry point to validate --max-context first).
    static int context_length_from_gguf(const std::string& model_path);
    Lfm3Engine(const Lfm3Engine&) = delete;
    Lfm3Engine& operator=(const Lfm3Engine&) = delete;

    int vocab() const;
    int context() const;
    int layers() const;
    int parameters_width() const;

    void score_set(const std::string& rid, int set_index,
                   const std::vector<int>& tokens, int state_len,
                   const std::vector<int>& q_lens,
                   const std::vector<int>& slots,
                   const std::vector<std::vector<int>>& candidate_ids,
                   int vocab,
                   std::vector<std::vector<float>>& logits_out) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tintero::lfm3
