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
    Vec step(int token, bool logits = true);
    Vec prefill_chunk(const int* tokens, int count, bool logits = true);
    Vec prefill(const std::vector<int>& tokens, bool logits = true);

    int max_context() const;
    int position() const;
    int prefill_chunk_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
