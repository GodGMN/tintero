#include "score_engine.hpp"

#include <span>
#include <stdexcept>

namespace qwen4 {

void SyclScoreEngine::reset() {
    model_.reset();
    last_.clear();
}

void SyclScoreEngine::prefill(const int* tokens, int count, bool want_logits) {
    if (count <= 0) return;
    if (want_logits) {
        // Match the CLI/serve prompt path: advance all prior tokens through
        // the batched prefill path, then evaluate the last token with the
        // full float32 output head.
        const int prior = count - 1;
        int off = 0;
        while (off < prior) {
            off += static_cast<int>(model_.prefill(std::span<const int>(tokens + off, prior - off)));
        }
        last_ = model_.step(tokens[count - 1], true);
        if (last_.size() < static_cast<size_t>(vocab_))
            throw std::runtime_error("Qwen4 SYCL SCORE: full logits row is shorter than vocabulary");
        return;
    }
    int off = 0;
    while (off < count) {
        off += static_cast<int>(model_.prefill(std::span<const int>(tokens + off, count - off)));
    }
}

void SyclScoreEngine::save_state() {
    throw std::logic_error("Qwen4 SYCL SCORE: phase 1 has no snapshots");
}

void SyclScoreEngine::restore_state() {
    throw std::logic_error("Qwen4 SYCL SCORE: phase 1 has no snapshots");
}

} // namespace qwen4
