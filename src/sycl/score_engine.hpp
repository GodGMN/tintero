#pragma once

#include "qwen4/model.hpp"
#include "systemone/score_session.hpp"

#include <vector>

namespace qwen4 {

// System One SCORE adapter over the SYCL qwen4 Model.
//
// Phase 1 recomputes every row from a clean Model::reset() state
// (supports_snapshot() == false): ScoreSession splits each full row at the
// requested slot boundaries and calls prefill(), which advances tokens through
// the normal SYCL prompt path and reads the full float32 output head at the
// last token of a segment.  No sampling, top-k/head proxy, MTP or draft path
// is involved.
class SyclScoreEngine final : public systemone::ScoreEngine {
public:
    SyclScoreEngine(Model& model, int vocab) : model_(model), vocab_(vocab) {}
    bool supports_snapshot() const override { return false; }
    void reset() override;
    void prefill(const int* tokens, int count, bool want_logits) override;
    const std::vector<float>& read_logits() const override { return last_; }
    void save_state() override;
    void restore_state() override;
    void profile_sync() override;

private:
    Model& model_;
    int vocab_;
    std::vector<float> last_;
};

} // namespace qwen4
