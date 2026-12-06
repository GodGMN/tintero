#pragma once

#include "weights.hpp"

#include <memory>
#include <vector>

namespace qwen4 {

class GpuModel {
public:
    explicit GpuModel(Weights& weights, int max_context = 0);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    void reset();
    enum class PrefixPoint { PromptEnd, ChunkBoundary };
    size_t save_prefix(PrefixPoint point);
    int restore_prefix(PrefixPoint point);
    Vec step(int token, bool logits = true);
    Vec prefill_chunk(const int* tokens, int count, bool logits = true);
    Vec prefill(const std::vector<int>& tokens, bool logits = true);

    // Drafting with the MTP head, when the weights include one. Each generated token goes
    // through draft() and then verify() with the draft appended. keep() says how many of the
    // verified tokens stand.
    bool has_draft() const;
    int draft(int token);
    Vec verify(const int* tokens, int count);
    void keep(int kept);

    int max_context() const;
    int position() const;
    int prefill_chunk_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
