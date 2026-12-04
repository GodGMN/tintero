#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ik2::engine {

inline constexpr int kCandK = 1000;

struct SampleCfg {
    double temp = 0, top_p = 1, min_p = 0;
    double repetition_penalty = 1, frequency_penalty = 0, presence_penalty = 0;
    int top_k = 0, penalty_last_n = 64;
    std::mt19937_64* rng = nullptr;

    bool penalizes() const {
        return penalty_last_n != 0 &&
               (repetition_penalty != 1 || frequency_penalty != 0 || presence_penalty != 0);
    }

    void read_key(std::string_view key, const char* value) {
        if (key == "temperature") temp = std::atof(value);
        else if (key == "top_p") top_p = std::atof(value);
        else if (key == "top_k") top_k = std::atoi(value);
        else if (key == "min_p") min_p = std::atof(value);
        else if (key == "penalty_repeat") repetition_penalty = std::atof(value);
        else if (key == "penalty_freq") frequency_penalty = std::atof(value);
        else if (key == "penalty_present") presence_penalty = std::atof(value);
        else if (key == "penalty_last_n") {
            penalty_last_n = static_cast<int>(std::clamp(std::atoll(value), -1LL,
                                                          static_cast<long long>(std::numeric_limits<int>::max())));
        }
    }
};

class PenaltyHistory {
    int window_ = 0;
    size_t oldest_ = 0;
    std::vector<int> recent_;
    std::unordered_map<int, int> counts_;

public:
    void reset(const SampleCfg& cfg, const std::vector<int>& prompt) {
        window_ = cfg.penalizes() ? cfg.penalty_last_n : 0;
        oldest_ = 0;
        recent_.clear();
        counts_.clear();
        if (window_ == 0) return;
        const size_t n = window_ < 0 ? prompt.size() : std::min(prompt.size(), size_t(window_));
        for (auto it = prompt.end() - n; it != prompt.end(); ++it) push(*it);
    }

    void push(int token) {
        if (window_ == 0) return;
        if (window_ > 0) {
            if (recent_.size() < size_t(window_)) {
                recent_.push_back(token);
            } else {
                auto old = counts_.find(recent_[oldest_]);
                if (--old->second == 0) counts_.erase(old);
                recent_[oldest_] = token;
                oldest_ = (oldest_ + 1) % recent_.size();
            }
        }
        ++counts_[token];
    }

    void apply(std::vector<std::pair<float, int>>& row, const SampleCfg& cfg) const {
        // Penalized requests supply the full row in token ID order.
        for (auto [token, count] : counts_) {
            float& logit = row[token].first;
            const double repeated = logit > 0 ? logit / cfg.repetition_penalty : logit * cfg.repetition_penalty;
            logit = static_cast<float>(repeated - cfg.frequency_penalty * count - cfg.presence_penalty);
        }
    }
};

inline std::vector<std::pair<float, int>> logit_candidates(const float* logits, int vocab,
                                                           const SampleCfg& cfg, const PenaltyHistory& history) {
    std::vector<std::pair<float, int>> row(vocab);
    for (int id = 0; id < vocab; ++id) row[id] = {logits[id], id};
    if (cfg.penalizes()) history.apply(row, cfg);
    return row;
}

inline bool better_logit(const std::pair<float, int>& a, const std::pair<float, int>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

struct SampleWeights {
    std::vector<std::pair<int, double>> entries;
    double total = 0;
};

inline SampleWeights sample_weights(std::vector<std::pair<float, int>>& candidates, const SampleCfg& cfg) {
    if (candidates.empty()) return {};
    if (cfg.temp <= 0) {
        const auto best = std::min_element(candidates.begin(), candidates.end(), better_logit);
        return {{{best->second, 1}}, 1};
    }
    const int k = cfg.top_k > 0 ? std::min(cfg.top_k, kCandK) : kCandK;
    const int n = std::min(static_cast<int>(candidates.size()), k);
    std::partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(), better_logit);
    SampleWeights weights;
    weights.entries.reserve(n);
    double total = 0;
    for (int i = 0; i < n; ++i) {
        const double weight = std::exp((candidates[i].first - candidates[0].first) / cfg.temp);
        weights.entries.emplace_back(candidates[i].second, weight);
        total += weight;
    }
    double mass = 0;
    size_t keep = 0;
    // Keep the shortest top-p prefix, then drop entries below min_p times the peak (weight 1).
    for (const auto& entry : weights.entries) {
        if (keep && entry.second < cfg.min_p) break;
        ++keep;
        weights.total += entry.second;
        mass += entry.second / total;
        if (mass >= cfg.top_p) break;
    }
    weights.entries.resize(keep);
    return weights;
}

inline std::vector<std::pair<int, double>> sample_dist(std::vector<std::pair<float, int>>& candidates,
                                                       const SampleCfg& cfg) {
    auto weights = sample_weights(candidates, cfg);
    for (auto& entry : weights.entries) entry.second /= weights.total;
    return weights.entries;
}

// The serial token loop has always drawn from unnormalized weights. Preserve its seeded arithmetic.
inline int pick_weighted(std::vector<std::pair<float, int>>& candidates, const SampleCfg& cfg,
                         std::mt19937_64& rng) {
    auto weights = sample_weights(candidates, cfg);
    if (cfg.temp <= 0) return weights.entries.front().first;
    double draw = std::uniform_real_distribution<double>(0, weights.total)(rng);
    for (const auto& [id, weight] : weights.entries) {
        draw -= weight;
        if (draw <= 0) return id;
    }
    return weights.entries.back().first;
}

}  // namespace ik2::engine
