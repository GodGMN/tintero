#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace qwen4 {

inline constexpr int kDefaultRemoteTile = 512;
inline constexpr int kMaxRemoteTile = 1024;

inline int clamp_remote_tile(int requested) {
    if (requested <= 0) return kDefaultRemoteTile;
    return std::min(requested, kMaxRemoteTile);
}

// Inputs for estimating one decode step across GPU 0 (resident or cached routed experts)
// and GPU 1 (whole layers of resident routed experts accessed over P2P or pinned host staging).
struct RemotePlacementConfig {
    // Available VRAM budget on GPU 0 for routed experts (resident or expert cache), in bytes.
    size_t gpu0_expert_budget = 0;

    // Model dimensions that govern per-step weight reads and activation transfers.
    int hidden_width = 2048;
    int experts = 256;
    int active_experts = 8;

    // Transport between GPU 0 and GPU 1:
    // true  -> direct cudaMemcpyPeerAsync (P2P)
    // false -> pinned host memory staging (forced or lacking peer access)
    bool p2p = true;

    // Effective memory and link bandwidths in GB/s (1e9 bytes/s).
    double gpu0_bw_gbps = 500.0;
    double gpu1_bw_gbps = 500.0;
    double host_pcie_bw_gbps = 20.0;
    double p2p_bw_gbps = 20.0;
    double host_stage_bw_gbps = 10.0;

    // Fixed per-round-trip and per-miss latencies in microseconds.
    double p2p_roundtrip_us = 30.0;
    double host_stage_roundtrip_us = 90.0;
    double host_miss_overhead_us = 12.0;

    // Concave hit-rate exponent alpha in (0, 4] for GPU 0 cache overflow:
    //   hit_rate(f) = f^alpha,  f = clamp(gpu0_expert_budget / local_bytes, 0, 1).
    // Smaller values represent stronger hot-expert skew (higher hit rate at the same VRAM share).
    double cache_skew = 0.55;

    // Optional measured or expected GPU 0 baseline cache hit rate in [0, 1] when all layers stay
    // on GPU 0. Negative (default) derives hit rate from gpu0_expert_budget and cache_skew.
    // When set in [0, 1] under GPU 0 overflow, calibrates alpha so baseline hit rate equals
    // gpu0_hit_rate and rises smoothly to 1.0 as remaining local layers fit in GPU 0 VRAM.
    double gpu0_hit_rate = -1.0;

    // Minimum relative step-cost reduction required before offloading any layer to GPU 1.
    // Enforces the no-regression rule with a small guard margin against noise.
    double min_gain_fraction = 0.02;
};

struct RemotePlacementPlan {
    std::vector<bool> remote;
    size_t remote_layers = 0;
    size_t remote_bytes = 0;
    size_t local_bytes = 0;
    double baseline_step_us = 0.0;
    double estimated_step_us = 0.0;
    double baseline_hit_rate = 1.0;
    double estimated_hit_rate = 1.0;
};

namespace detail {

inline size_t saturating_add(size_t a, size_t b) {
    return (b > std::numeric_limits<size_t>::max() - a)
        ? std::numeric_limits<size_t>::max()
        : (a + b);
}

inline double sanitize_positive(double value, double fallback) {
    return (std::isfinite(value) && value > 0.0) ? value : fallback;
}

inline double sanitize_nonneg(double value, double fallback) {
    return (std::isfinite(value) && value >= 0.0) ? value : fallback;
}

inline double effective_cache_skew(double total_bytes, const RemotePlacementConfig& cfg) {
    const double default_skew = std::clamp(sanitize_positive(cfg.cache_skew, 0.55), 0.01, 4.0);
    if (!std::isfinite(cfg.gpu0_hit_rate) || cfg.gpu0_hit_rate < 0.0) return default_skew;
    const double h0 = std::clamp(cfg.gpu0_hit_rate, 0.0, 1.0);
    if (h0 >= 1.0) return 0.0;
    if (h0 <= 0.0) return std::numeric_limits<double>::infinity();
    const double gpu0_cap = static_cast<double>(cfg.gpu0_expert_budget);
    if (gpu0_cap <= 0.0 || total_bytes <= gpu0_cap) return default_skew;
    const double f0 = gpu0_cap / total_bytes;
    const double alpha = std::log(h0) / std::log(f0);
    if (!std::isfinite(alpha) || alpha <= 0.0) return default_skew;
    return std::clamp(alpha, 1e-4, 16.0);
}

inline double estimate_gpu0_hit_rate(double local_bytes, double skew, const RemotePlacementConfig& cfg) {
    const double gpu0_cap = static_cast<double>(cfg.gpu0_expert_budget);
    if (local_bytes <= 0.0 || local_bytes <= gpu0_cap) return 1.0;
    if (gpu0_cap <= 0.0) {
        if (std::isfinite(cfg.gpu0_hit_rate) && cfg.gpu0_hit_rate >= 0.0) {
            return std::clamp(cfg.gpu0_hit_rate, 0.0, 1.0);
        }
        return 0.0;
    }
    if (skew <= 0.0) return 1.0;
    if (std::isinf(skew)) return 0.0;
    const double f = std::clamp(gpu0_cap / local_bytes, 0.0, 1.0);
    return std::clamp(std::pow(f, skew), 0.0, 1.0);
}

inline double estimate_step_cost_us(double local_bytes, size_t local_layers,
                                    double remote_bytes, size_t remote_layers,
                                    double skew, const RemotePlacementConfig& cfg,
                                    double* out_hit_rate = nullptr) {
    const int n_experts = std::max(cfg.experts, 1);
    const int active_k = std::clamp(cfg.active_experts, 1, n_experts);
    const int hidden = std::max(cfg.hidden_width, 0);

    const double gpu0_bw = sanitize_positive(cfg.gpu0_bw_gbps, 500.0);
    const double gpu1_bw = sanitize_positive(cfg.gpu1_bw_gbps, 500.0);
    const double host_bw = sanitize_positive(cfg.host_pcie_bw_gbps, 20.0);
    const double link_bw = cfg.p2p
        ? sanitize_positive(cfg.p2p_bw_gbps, 20.0)
        : sanitize_positive(cfg.host_stage_bw_gbps, 10.0);
    const double link_lat_us = cfg.p2p
        ? sanitize_nonneg(cfg.p2p_roundtrip_us, 30.0)
        : sanitize_nonneg(cfg.host_stage_roundtrip_us, 90.0);
    const double miss_oh_us = sanitize_nonneg(cfg.host_miss_overhead_us, 12.0);

    const double active_frac = static_cast<double>(active_k) / static_cast<double>(n_experts);
    const double local_active_bytes = local_bytes * active_frac;
    const double remote_active_bytes = remote_bytes * active_frac;

    const double hit_rate = estimate_gpu0_hit_rate(local_bytes, skew, cfg);
    if (out_hit_rate) *out_hit_rate = hit_rate;
    const double miss_rate = 1.0 - hit_rate;

    // Bandwidth is in GB/s (1e9 bytes/s), so bytes / (bw_gbps * 1000) yields microseconds.
    const double local_vram_us = local_active_bytes / (gpu0_bw * 1000.0);
    const double local_miss_us = miss_rate * (
        local_active_bytes / (host_bw * 1000.0) +
        static_cast<double>(local_layers) * static_cast<double>(active_k) * miss_oh_us);

    // Each remote layer transfers hidden states both ways plus top-k route IDs and weights.
    const double rt_bytes = 2.0 * static_cast<double>(hidden + active_k) * 4.0;
    const double remote_link_us = static_cast<double>(remote_layers) * (
        link_lat_us + rt_bytes / (link_bw * 1000.0));
    const double remote_vram_us = remote_active_bytes / (gpu1_bw * 1000.0);

    return local_vram_us + local_miss_us + remote_link_us + remote_vram_us;
}

} // namespace detail

// Legacy size-only placement: a remote layer pays one round trip per step regardless of expert
// size, so pack the largest layers that fit inside `budget`.
inline std::vector<bool> place_remote_experts(std::span<const size_t> bytes, size_t budget) {
    std::vector<size_t> order(bytes.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return bytes[a] > bytes[b]; });
    std::vector<bool> remote(bytes.size());
    for (size_t layer : order) {
        if (!bytes[layer] || bytes[layer] > budget) continue;
        remote[layer] = true;
        budget -= bytes[layer];
    }
    return remote;
}

// Cost-aware whole-layer placement with an explicit no-regression rule.
//
// Evaluates candidate prefixes built by adding the unplaced layer that yields the lowest
// estimated decode step cost (tie-breaking by larger layer size, then lower index) within
// `budget`. Keeps all layers on GPU 0 whenever no feasible placement reduces estimated step
// cost below the GPU-0-only baseline by at least `cfg.min_gain_fraction`.
//
// Follow-up design note (future intra-layer Expert Parallelism on two heterogeneous GPUs):
//   Whole-layer placement treats every expert in layer l as a single unit. If Qwen4 later adds
//   intra-layer EP, let each expert e in layer l have size b_{l,e}, observed per-token routing
//   probability p_{l,e} (sum_e p_{l,e} = k), and assignment x_{l,e} in {0, 1} (0 = GPU 0, 1 = GPU 1).
//   Let S_0(l) = {e : x_{l,e} = 0} and S_1(l) = {e : x_{l,e} = 1}.
//   - Expected active bytes read per token:
//       W_0(l) = sum_{e in S_0(l)} p_{l,e} * b_{l,e},   W_1(l) = sum_{e in S_1(l)} p_{l,e} * b_{l,e}.
//     (For a tile of M tokens, weight touches scale with q_{l,e}(M) = 1 - (1 - p_{l,e})^M.)
//   - Probability that a token activates at least one remote expert in layer l:
//       P_rem(l) = 1 - prod_{e in S_1(l)} (1 - p_{l,e})   (or measured directly from routing logs),
//     giving expected link cost T_comm(l) = P_rem(l) * (L_link + X_rt / BW_link) where L_link and
//     BW_link reflect P2P vs pinned host staging.
//   - Because GPU 0 and GPU 1 execute S_0(l) and S_1(l) concurrently on independent streams,
//     expected layer time is the makespan:
//       T_EP(l) = max(T_gpu0(S_0(l)), T_comm(l) + W_1(l) / BW_1),
//     where T_gpu0(S_0(l)) = W_0(l) / BW_0 + sum_{e in S_0(l) \ resident_0} p_{l,e} * (b_{l,e} / BW_host + L_miss).
//   - Objective: minimize sum_l T_EP(l) subject to GPU 1 VRAM capacity (sum_{l,e} x_{l,e} b_{l,e} <= C_1)
//     and GPU 0 residency/cache budget C_0. Sorting experts by descending p_{l,e} keeps the hottest
//     experts resident on the faster GPU 0 (zero link latency), places warm overflow experts on GPU 1
//     to balance the makespan without triggering host misses, and leaves only the coldest tail
//     host-mapped if C_0 + C_1 still overflows. The same no-regression rule applies: keep x_{l,e} = 0
//     whenever sum_l T_EP(l) >= (1 - min_gain_fraction) * sum_l T_gpu0_only(l).
inline RemotePlacementPlan plan_remote_experts(std::span<const size_t> bytes, size_t budget,
                                               const RemotePlacementConfig& cfg) {
    RemotePlacementPlan plan;
    const size_t n = bytes.size();
    plan.remote.assign(n, false);

    size_t total_bytes_sat = 0;
    double total_bytes_d = 0.0;
    size_t nonzero_layers = 0;
    for (size_t b : bytes) {
        total_bytes_sat = detail::saturating_add(total_bytes_sat, b);
        total_bytes_d += static_cast<double>(b);
        if (b > 0) ++nonzero_layers;
    }

    const double skew = detail::effective_cache_skew(total_bytes_d, cfg);
    plan.local_bytes = total_bytes_sat;
    plan.baseline_step_us = detail::estimate_step_cost_us(
        total_bytes_d, nonzero_layers, 0.0, 0, skew, cfg, &plan.baseline_hit_rate);
    plan.estimated_step_us = plan.baseline_step_us;
    plan.estimated_hit_rate = plan.baseline_hit_rate;

    if (budget == 0 || nonzero_layers == 0 || plan.baseline_step_us <= 0.0) {
        return plan;
    }

    std::vector<uint8_t> used(n, 0);
    std::vector<size_t> picked;
    picked.reserve(n);

    size_t rem_budget = budget;
    double cur_remote_bytes = 0.0;
    size_t cur_remote_layers = 0;

    double best_cost = plan.baseline_step_us;
    double best_hit = plan.baseline_hit_rate;
    size_t best_prefix = 0;

    while (true) {
        size_t best_layer = n;
        double step_best_cost = std::numeric_limits<double>::infinity();
        double step_best_hit = 1.0;

        for (size_t l = 0; l < n; ++l) {
            if (used[l] || bytes[l] == 0 || bytes[l] > rem_budget) continue;
            const double next_remote_bytes = cur_remote_bytes + static_cast<double>(bytes[l]);
            const double next_local_bytes = std::max(0.0, total_bytes_d - next_remote_bytes);
            const size_t next_remote_layers = cur_remote_layers + 1;
            const size_t next_local_layers = nonzero_layers - next_remote_layers;

            double cand_hit = 1.0;
            const double cand_cost = detail::estimate_step_cost_us(
                next_local_bytes, next_local_layers,
                next_remote_bytes, next_remote_layers,
                skew, cfg, &cand_hit);

            bool better = false;
            if (best_layer == n) {
                better = true;
            } else {
                const double tol = 1e-12 * std::max(1.0, std::abs(step_best_cost));
                if (cand_cost + tol < step_best_cost) {
                    better = true;
                } else if (std::abs(cand_cost - step_best_cost) <= tol) {
                    better = (bytes[l] > bytes[best_layer]) ||
                             (bytes[l] == bytes[best_layer] && l < best_layer);
                }
            }
            if (better) {
                best_layer = l;
                step_best_cost = cand_cost;
                step_best_hit = cand_hit;
            }
        }

        if (best_layer == n) break;

        used[best_layer] = 1;
        picked.push_back(best_layer);
        rem_budget -= bytes[best_layer];
        cur_remote_bytes += static_cast<double>(bytes[best_layer]);
        ++cur_remote_layers;

        const double best_tol = 1e-12 * std::max(1.0, std::abs(best_cost));
        if (step_best_cost + best_tol < best_cost) {
            best_cost = step_best_cost;
            best_hit = step_best_hit;
            best_prefix = picked.size();
        }
    }

    const double min_gain = std::clamp(detail::sanitize_nonneg(cfg.min_gain_fraction, 0.02), 0.0, 1.0);
    const double required_cost = plan.baseline_step_us * (1.0 - min_gain);
    const double base_tol = 1e-12 * std::max(1.0, std::abs(plan.baseline_step_us));

    if (best_prefix > 0 && best_cost + base_tol < required_cost && best_cost + base_tol < plan.baseline_step_us) {
        size_t remote_sat = 0;
        size_t local_sat = 0;
        for (size_t i = 0; i < best_prefix; ++i) {
            plan.remote[picked[i]] = true;
        }
        for (size_t l = 0; l < n; ++l) {
            if (plan.remote[l]) remote_sat = detail::saturating_add(remote_sat, bytes[l]);
            else local_sat = detail::saturating_add(local_sat, bytes[l]);
        }
        plan.remote_layers = best_prefix;
        plan.remote_bytes = remote_sat;
        plan.local_bytes = local_sat;
        plan.estimated_step_us = best_cost;
        plan.estimated_hit_rate = best_hit;
    }

    return plan;
}

inline std::vector<bool> place_remote_experts(std::span<const size_t> bytes, size_t budget,
                                              const RemotePlacementConfig& cfg) {
    return plan_remote_experts(bytes, budget, cfg).remote;
}

} // namespace qwen4
