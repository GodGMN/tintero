#include "ik2_sampler.hpp"

#include <iostream>

using namespace ik2::engine;

namespace {

using Candidates = std::vector<std::pair<float, int>>;

void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

SampleWeights original_weights(Candidates candidates, const SampleCfg& cfg) {
    const int k = std::min(int(candidates.size()), cfg.top_k > 0 ? std::min(cfg.top_k, 1000) : 1000);
    std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(), [](auto a, auto b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    std::vector<double> p(k);
    double z = 0;
    for (int j = 0; j < k; ++j) z += (p[j] = std::exp((candidates[j].first - candidates[0].first) / cfg.temp));
    double acc = 0;
    int keep = k;
    for (int j = 0; j < k; ++j) {
        acc += p[j] / z;
        if (acc >= cfg.top_p) {
            keep = j + 1;
            break;
        }
    }
    SampleWeights out;
    for (int j = 0; j < keep; ++j) out.total += p[j];
    for (int j = 0; j < keep; ++j) out.entries.emplace_back(candidates[j].second, p[j]);
    return out;
}

void default_parity() {
    Candidates logits;
    for (int token = 0; token < 1300; ++token) {
        logits.emplace_back(float(token % 109) / 8, token);
    }
    SampleCfg cfg;
    auto greedy = logits;
    std::mt19937_64 rng(52), original_rng(52);
    check(pick_weighted(greedy, cfg, rng) == 108 && rng == original_rng, "default greedy tie and RNG");
    for (double temp : {0.1, 0.8, 1.0}) {
        cfg.temp = temp;
        for (double top_p : {0.01, 0.5, 0.9, 1.0}) {
            cfg.top_p = top_p;
            for (int top_k : {0, 1, 40, 1000}) {
                cfg.top_k = top_k;
                const auto old = original_weights(logits, cfg);
                auto candidates = logits;
                auto dist = sample_dist(candidates, cfg);
                auto normalized = old.entries;
                for (auto& entry : normalized) entry.second /= old.total;
                check(dist == normalized, "default sampling distribution changed");
                for (int i = 0; i < 32; ++i) {
                    double draw = std::uniform_real_distribution<double>(0, old.total)(original_rng);
                    int expected = old.entries.back().first;
                    for (auto [id, weight] : old.entries) {
                        draw -= weight;
                        if (draw <= 0) {
                            expected = id;
                            break;
                        }
                    }
                    candidates = logits;
                    check(pick_weighted(candidates, cfg, rng) == expected, "default seeded serial draw changed");
                }
            }
        }
    }
}

void penalties() {
    const float logits[] = {2, 1.85f, -2};
    const std::vector<int> prompt = {1, 2, 0, 0};
    PenaltyHistory history;
    SampleCfg cfg;
    auto row = logit_candidates(logits, 3, cfg, history);
    check(sample_dist(row, cfg).front().first == 0, "plain argmax");
    cfg.temp = 1;
    row = logit_candidates(logits, 3, cfg, history);
    const double original_prob = sample_dist(row, cfg).front().second;

    cfg.read_key("penalty_repeat", "1.15");
    cfg.read_key("penalty_last_n", "3");
    history.reset(cfg, prompt);
    cfg.temp = 0;
    row = logit_candidates(logits, 3, cfg, history);
    check(row[2].first == -2.3f && sample_dist(row, cfg).front().first == 1, "loop guard flips greedy argmax");
    cfg.temp = 1;
    row = logit_candidates(logits, 3, cfg, history);
    const auto dist = sample_dist(row, cfg);
    check(dist[1].first == 0 && dist[1].second < original_prob, "loop guard lowers repeat probability");

    cfg.read_key("penalty_repeat", "1");
    cfg.read_key("penalty_freq", "0.5");
    cfg.read_key("penalty_present", "0.25");
    row = logit_candidates(logits, 3, cfg, history);
    check(row[0].first == 0.75f && row[1].first == logits[1] && row[2].first == -2.75f,
          "frequency counts repeats and presence subtracts once");
    history.push(1);
    row = logit_candidates(logits, 3, cfg, history);
    check(row[0].first == 0.75f && row[1].first == logits[1] - 0.75f && row[2].first == logits[2],
          "generation advances the window by one token");
    cfg.penalty_last_n = 0;
    history.reset(cfg, prompt);
    row = logit_candidates(logits, 3, cfg, history);
    check(row[0].first == logits[0], "a zero window disables penalties");

    // A seen token outside the raw top 1000 can enter after a negative penalty.
    std::vector<float> wide(1200, 1);
    wide.back() = 0;
    cfg.penalty_last_n = 64;
    cfg.frequency_penalty = -2;
    history.reset(cfg, {1199});
    auto full = logit_candidates(wide.data(), int(wide.size()), cfg, history);
    check(sample_dist(full, cfg).front().first == 1199, "penalties precede top-k");
}

void min_p() {
    SampleCfg cfg;
    cfg.temp = 0.5;
    cfg.read_key("min_p", "0.2");
    Candidates row = {{0, 0}, {-0.5, 1}, {-1, 2}};
    const auto dist = sample_dist(row, cfg);
    check(dist.size() == 2 && dist[0].first == 0 && dist[1].first == 1 &&
          std::abs(dist[1].second / dist[0].second - std::exp(-1.0)) < 1e-12,
          "min-p compares temperature-scaled weights to the peak");
    cfg.min_p = 1;
    row = {{0, 0}, {0, 1}, {-1, 2}};
    check(sample_dist(row, cfg).size() == 2, "min-p keeps equal maxima");
}

}  // namespace

int main() {
    default_parity();
    penalties();
    min_p();
}
