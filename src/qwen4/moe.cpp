#include "moe.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen4 {
namespace {

struct Expert {
    int id;
    float weight;
};

std::vector<Expert> route(const Vec& logits, int64_t count) {
    if (count < 1 || static_cast<uint64_t>(count) > logits.size()) {
        throw std::runtime_error("invalid Qwen4 active expert count");
    }
    std::vector<Expert> experts;
    experts.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("non-finite Qwen4 router logit");
        }
        experts.push_back({static_cast<int>(i), logits[i]});
    }
    std::partial_sort(experts.begin(), experts.begin() + count, experts.end(),
                      [](const Expert& a, const Expert& b) {
                          if (a.weight == b.weight) return a.id < b.id;
                          return a.weight > b.weight;
                      });
    experts.resize(count);

    // Softmax over the selected logits equals softmax over all experts followed
    // by renormalization over the selected experts.
    const float max_logit = experts.front().weight;
    float sum = 0.0f;
    for (Expert& e : experts) {
        e.weight = std::exp(e.weight - max_logit);
        sum += e.weight;
    }
    for (Expert& e : experts) e.weight /= sum;
    return experts;
}

void swiglu(Vec& gate, const Vec& up) {
    if (up.size() != gate.size()) {
        throw std::runtime_error("inconsistent Qwen4 expert gate and up widths");
    }
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    }
}

void add_scaled(Vec& sum, const Vec& output, float scale) {
    if (sum.size() != output.size()) {
        throw std::runtime_error("inconsistent Qwen4 expert output width");
    }
    for (size_t i = 0; i < sum.size(); ++i) sum[i] += output[i] * scale;
}

} // namespace

#ifdef TINTERO_SYCL
Vec moe_batch(Weights& weights, int layer, const Vec& hidden, size_t n) {
    const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
    const auto count = weights.integer(weights.key("expert_used_count"));
    Vec logits, scales, output;
    if (count > 8 || !weights.mul_batch(prefix + "gate_inp.weight", hidden, logits)) return {};
    std::vector<int> ids;
    const size_t experts = logits.size() / n;
    for (size_t t = 0; t < n; ++t) {
        auto first = logits.begin() + t * experts;
        for (auto e : route(Vec(first, first + experts), count)) {
            ids.push_back(e.id);
            scales.push_back(e.weight);
        }
    }
    if (weights.expert_batch(prefix, hidden, ids, scales, output, n) != Weights::ExpertBatch::complete)
        return {};
    return output;
}
#endif

Vec moe(Weights& weights, int layer, const Vec& hidden) {
    const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
    const Vec logits = weights.mul(prefix + "gate_inp.weight", hidden);
    const auto experts = route(logits, weights.integer(weights.key("expert_used_count")));
    Vec output(hidden.size(), 0.0f);
    const std::string fused_name = prefix + "gate_up_exps.weight";
    const bool fused = weights.has(fused_name);
#ifdef TINTERO_SYCL
    std::vector<int> ids;
    Vec scales;
    for (const auto& e : experts) {
        ids.push_back(e.id);
        scales.push_back(e.weight);
    }
    const auto batch = weights.expert_batch(prefix, hidden, ids, scales, output);
    if (batch == Weights::ExpertBatch::complete) return output;
    if (batch == Weights::ExpertBatch::none)
#endif
    for (const Expert& e : experts) {
        Vec gate, up;
        if (fused) {
            gate = weights.mul(fused_name, hidden, e.id);
            if (gate.size() % 2 != 0) {
                throw std::runtime_error("invalid Qwen4 fused expert projection width");
            }
            const auto middle = gate.begin() + gate.size() / 2;
            up.assign(middle, gate.end());
            gate.erase(middle, gate.end());
        } else {
            gate = weights.mul(prefix + "gate_exps.weight", hidden, e.id);
            up = weights.mul(prefix + "up_exps.weight", hidden, e.id);
        }
        swiglu(gate, up);
        add_scaled(output, weights.mul(prefix + "down_exps.weight", gate, e.id), e.weight);
    }

    Vec gate = weights.mul(prefix + "gate_shexp.weight", hidden);
    swiglu(gate, weights.mul(prefix + "up_shexp.weight", hidden));
    const float shared_logit = weights.mul(prefix + "gate_inp_shexp.weight", hidden).at(0);
    add_scaled(output, weights.mul(prefix + "down_shexp.weight", gate),
               1.0f / (1.0f + std::exp(-shared_logit)));
    return output;
}

Vec swiglu_ffn(Weights& weights, int layer, const Vec& hidden) {
    const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
    Vec gate = weights.mul(prefix + "gate.weight", hidden);
    swiglu(gate, weights.mul(prefix + "up.weight", hidden));
    return weights.mul(prefix + "down.weight", gate);
}

} // namespace qwen4
