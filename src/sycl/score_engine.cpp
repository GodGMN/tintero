#include "score_engine.hpp"
#include "../systemone/score_profile.hpp"

#include <span>
#include <stdexcept>

namespace qwen4 {

void SyclScoreEngine::reset() {
    model_.reset();
    last_.clear();
}

void SyclScoreEngine::prefill(const int* tokens, int count, bool want_logits) {
    if (count <= 0) return;
    const bool prof = systemone::profile::enabled();
    const uint64_t req = static_cast<unsigned long long>(systemone::profile::current_request_id());
    if (want_logits) {
        // Match the CLI/serve prompt path: advance all prior tokens through
        // the batched prefill path, then evaluate the last token with the
        // full float32 output head.
        const int prior = count - 1;
        int off = 0;
        while (off < prior) {
            const double t0 = prof ? systemone::profile::now_us() : 0.0;
            const size_t n = model_.prefill(std::span<const int>(tokens + off, prior - off));
            if (prof) {
                systemone::profile::log_line(
                    "sycl_phase req=%llu name=prefill_batch off=%d tokens=%zu us=%.1f",
                    static_cast<unsigned long long>(req), off, n, systemone::profile::now_us() - t0);
            }
            off += static_cast<int>(n);
        }
        const double t0 = prof ? systemone::profile::now_us() : 0.0;
        last_ = model_.step(tokens[count - 1], true);
        if (prof) {
            systemone::profile::log_line(
                "sycl_phase req=%llu name=logits_step tokens=1 bytes=%zu us=%.1f",
                static_cast<unsigned long long>(req), last_.size() * sizeof(float),
                systemone::profile::now_us() - t0);
        }
        if (last_.size() < static_cast<size_t>(vocab_))
            throw std::runtime_error("Qwen4 SYCL SCORE: full logits row is shorter than vocabulary");
        return;
    }
    int off = 0;
    while (off < count) {
        const double t0 = prof ? systemone::profile::now_us() : 0.0;
        const size_t n = model_.prefill(std::span<const int>(tokens + off, count - off));
        if (prof) {
            systemone::profile::log_line(
                "sycl_phase req=%llu name=prefill_batch off=%d tokens=%zu us=%.1f",
                static_cast<unsigned long long>(req), off, n, systemone::profile::now_us() - t0);
        }
        off += static_cast<int>(n);
    }
}

void SyclScoreEngine::save_state() {
    throw std::logic_error("Qwen4 SYCL SCORE: phase 1 has no snapshots");
}

void SyclScoreEngine::restore_state() {
    throw std::logic_error("Qwen4 SYCL SCORE: phase 1 has no snapshots");
}

void SyclScoreEngine::profile_sync() {
    if (systemone::profile::enabled()) model_.profile_sync();
}

} // namespace qwen4
