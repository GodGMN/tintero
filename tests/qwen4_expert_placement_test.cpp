#include "../src/qwen4/expert_placement.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kGiB = size_t(1) << 30;

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool check_invariants(std::span<const size_t> bytes, size_t budget, const qwen4::RemotePlacementConfig& cfg,
                      const qwen4::RemotePlacementPlan& plan) {
    if (plan.remote.size() != bytes.size()) return false;
    if (!std::isfinite(plan.baseline_step_us) || !std::isfinite(plan.estimated_step_us)) return false;
    if (!std::isfinite(plan.baseline_hit_rate) || !std::isfinite(plan.estimated_hit_rate)) return false;
    if (plan.baseline_hit_rate < 0.0 || plan.baseline_hit_rate > 1.0) return false;
    if (plan.estimated_hit_rate < 0.0 || plan.estimated_hit_rate > 1.0) return false;

    size_t count = 0;
    size_t used_budget = 0;
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (!plan.remote[i]) continue;
        if (bytes[i] == 0) return false;
        if (bytes[i] > budget - used_budget) return false;
        used_budget += bytes[i];
        ++count;
    }
    if (count != plan.remote_layers) return false;
    if (used_budget != plan.remote_bytes) return false;

    if (plan.remote_layers == 0) {
        if (plan.remote_bytes != 0) return false;
        if (plan.estimated_step_us != plan.baseline_step_us) return false;
    } else {
        const double min_gain = (std::isfinite(cfg.min_gain_fraction) && cfg.min_gain_fraction >= 0.0)
            ? std::clamp(cfg.min_gain_fraction, 0.0, 1.0)
            : 0.02;
        if (!(plan.estimated_step_us < plan.baseline_step_us)) return false;
        if (!(plan.estimated_step_us < plan.baseline_step_us * (1.0 - min_gain))) return false;
    }
    return true;
}

int test_legacy_size_placement() {
    const size_t layers[] = {4, 8, 8, 0, 3};
    auto check = [&](size_t budget, std::vector<bool> expected) {
        if (qwen4::place_remote_experts(layers, budget) == expected) return true;
        std::fprintf(stderr, "unexpected placement for budget %zu\n", budget);
        return false;
    };
    if (!check(0, {0, 0, 0, 0, 0}) || !check(2, {0, 0, 0, 0, 0}) || !check(8, {0, 1, 0, 0, 0}) ||
        !check(11, {0, 1, 0, 0, 1}) || !check(16, {0, 1, 1, 0, 0}) || !check(23, {1, 1, 1, 0, 1})) {
        return 1;
    }
    const size_t huge[] = {std::numeric_limits<size_t>::max(), 1};
    if (qwen4::place_remote_experts(huge, huge[0]) != std::vector<bool>{1, 0}) {
        return fail("legacy huge budget placement");
    }
    if (qwen4::clamp_remote_tile(0) != qwen4::kDefaultRemoteTile ||
        qwen4::clamp_remote_tile(-16) != qwen4::kDefaultRemoteTile ||
        qwen4::clamp_remote_tile(64) != 64 ||
        qwen4::clamp_remote_tile(512) != 512 ||
        qwen4::clamp_remote_tile(4096) != qwen4::kMaxRemoteTile) {
        return fail("unexpected remote tile clamping");
    }
    return 0;
}

int test_fits_on_gpu0_keeps_all_local() {
    std::vector<size_t> layers(40, 450 * kMiB); // ~18 GiB total
    qwen4::RemotePlacementConfig cfg;
    cfg.gpu0_expert_budget = 20 * kGiB; // All 40 layers fit resident on GPU 0.
    cfg.gpu0_bw_gbps = 900.0;
    cfg.gpu1_bw_gbps = 900.0;
    cfg.p2p = true;

    const auto plan = qwen4::plan_remote_experts(layers, 20 * kGiB, cfg);
    if (!check_invariants(layers, 20 * kGiB, cfg, plan)) return fail("fits-on-gpu0 invariants");
    if (plan.remote_layers != 0 || plan.baseline_hit_rate != 1.0) {
        return fail("model fitting resident on GPU 0 must not offload layers");
    }

    // Also verify non-P2P and slower GPU 1 keep everything on GPU 0.
    cfg.p2p = false;
    cfg.gpu1_bw_gbps = 300.0;
    const auto plan_host = qwen4::plan_remote_experts(layers, 20 * kGiB, cfg);
    if (!check_invariants(layers, 20 * kGiB, cfg, plan_host) || plan_host.remote_layers != 0) {
        return fail("model fitting on GPU 0 with slow host-staged GPU 1 must stay local");
    }
    return 0;
}

int test_symmetric_overflow_offloads_only_needed_layers() {
    // 40 layers * 450 MiB = 18,000 MiB total.
    // GPU 0 holds 20 layers (9,000 MiB). GPU 1 has room for 31 layers (14,000 MiB).
    // Cost heuristic should offload exactly 20 layers so the remaining 20 fit resident on GPU 0,
    // instead of filling all 31 slots on GPU 1.
    std::vector<size_t> layers(40, 450 * kMiB);
    qwen4::RemotePlacementConfig cfg;
    cfg.gpu0_expert_budget = 20 * 450 * kMiB;
    cfg.gpu0_bw_gbps = 500.0;
    cfg.gpu1_bw_gbps = 500.0;
    cfg.p2p = true;

    const size_t gpu1_budget = 31 * 450 * kMiB;
    const auto plan = qwen4::plan_remote_experts(layers, gpu1_budget, cfg);
    if (!check_invariants(layers, gpu1_budget, cfg, plan)) return fail("symmetric overflow invariants");
    if (plan.remote_layers != 20) {
        std::fprintf(stderr, "FAIL: symmetric overflow expected 20 remote layers, got %zu\n", plan.remote_layers);
        return 1;
    }
    if (plan.estimated_hit_rate != 1.0 || !(plan.estimated_step_us < plan.baseline_step_us * 0.25)) {
        return fail("symmetric overflow should reach resident GPU 0 and large step-cost drop");
    }
    if (qwen4::place_remote_experts(layers, gpu1_budget, cfg) != plan.remote) {
        return fail("place_remote_experts overload must match plan_remote_experts");
    }

    // With partial GPU 1 capacity (10 layers), offload all 10 layers to raise GPU 0 cache hit rate.
    const size_t partial_budget = 10 * 450 * kMiB;
    const auto partial = qwen4::plan_remote_experts(layers, partial_budget, cfg);
    if (!check_invariants(layers, partial_budget, cfg, partial)) return fail("symmetric partial invariants");
    if (partial.remote_layers != 10 || !(partial.estimated_hit_rate > partial.baseline_hit_rate)) {
        return fail("symmetric partial budget should offload 10 layers and raise GPU 0 hit rate");
    }
    return 0;
}

int test_p2p_vs_host_staging() {
    // 20 layers * 450 MiB, GPU 0 holds 18 layers with high baseline hit rate (99%).
    // P2P round-trip for 2 layers (~62 us) beats 1% miss cost (~160 us), while pinned host
    // staging (~183 us) is slower than GPU 0 alone and must trigger no-regression.
    std::vector<size_t> layers(20, 450 * kMiB);
    qwen4::RemotePlacementConfig p2p_cfg;
    p2p_cfg.gpu0_expert_budget = 18 * 450 * kMiB;
    p2p_cfg.gpu0_hit_rate = 0.99;
    p2p_cfg.gpu0_bw_gbps = 500.0;
    p2p_cfg.gpu1_bw_gbps = 500.0;
    p2p_cfg.p2p = true;

    qwen4::RemotePlacementConfig host_cfg = p2p_cfg;
    host_cfg.p2p = false;

    const size_t gpu1_budget = 10 * 450 * kMiB;
    const auto p2p_plan = qwen4::plan_remote_experts(layers, gpu1_budget, p2p_cfg);
    const auto host_plan = qwen4::plan_remote_experts(layers, gpu1_budget, host_cfg);
    if (!check_invariants(layers, gpu1_budget, p2p_cfg, p2p_plan)) return fail("p2p high-hit invariants");
    if (!check_invariants(layers, gpu1_budget, host_cfg, host_plan)) return fail("host high-hit invariants");
    if (p2p_plan.remote_layers != 2) {
        std::fprintf(stderr, "FAIL: P2P expected 2 remote layers, got %zu\n", p2p_plan.remote_layers);
        return 1;
    }
    if (host_plan.remote_layers != 0) {
        std::fprintf(stderr, "FAIL: host-staged expected 0 remote layers (no-regression), got %zu\n",
                     host_plan.remote_layers);
        return 1;
    }

    // Small synthetic model (4 layers ~2 MiB each, 4 MiB GPU 0 cache, default cache skew):
    // P2P offloads 2 layers to fit the remaining 2 on GPU 0; host-staged stays on GPU 0.
    const size_t mini_layers[] = {2039808, 2301952, 2039808, 2039808};
    qwen4::RemotePlacementConfig mini_p2p;
    mini_p2p.gpu0_expert_budget = 4 * kMiB;
    mini_p2p.hidden_width = 256;
    mini_p2p.experts = 16;
    mini_p2p.active_experts = 4;
    mini_p2p.p2p = true;

    qwen4::RemotePlacementConfig mini_host = mini_p2p;
    mini_host.p2p = false;

    const auto mp = qwen4::plan_remote_experts(mini_layers, 16 * kMiB, mini_p2p);
    const auto mh = qwen4::plan_remote_experts(mini_layers, 16 * kMiB, mini_host);
    if (!check_invariants(mini_layers, 16 * kMiB, mini_p2p, mp)) return fail("mini P2P invariants");
    if (!check_invariants(mini_layers, 16 * kMiB, mini_host, mh)) return fail("mini host invariants");
    if (mp.remote_layers != 2 || mh.remote_layers != 0) {
        std::fprintf(stderr, "FAIL: mini model expected P2P=2/host=0, got %zu/%zu\n",
                     mp.remote_layers, mh.remote_layers);
        return 1;
    }

    // Under severe GPU 0 overflow (50% of 18 GiB), even host-staged beats PCIe miss thrashing,
    // while P2P remains strictly faster than host-staged.
    std::vector<size_t> large_layers(40, 450 * kMiB);
    qwen4::RemotePlacementConfig thrash_p2p;
    thrash_p2p.gpu0_expert_budget = 20 * 450 * kMiB;
    thrash_p2p.p2p = true;
    qwen4::RemotePlacementConfig thrash_host = thrash_p2p;
    thrash_host.p2p = false;

    const auto tp = qwen4::plan_remote_experts(large_layers, 24 * 450 * kMiB, thrash_p2p);
    const auto th = qwen4::plan_remote_experts(large_layers, 24 * 450 * kMiB, thrash_host);
    if (tp.remote_layers != 20 || th.remote_layers != 20) {
        return fail("severe overflow should offload 20 layers on both P2P and host-staged");
    }
    if (!(tp.estimated_step_us < th.estimated_step_us && th.estimated_step_us < th.baseline_step_us)) {
        return fail("P2P step cost must be strictly lower than host-staged step cost");
    }
    return 0;
}

int test_asymmetric_slow_gpu1() {
    // 1) Extremely slow GPU 1 + host-staged cannot beat cached GPU 0 even at 50% VRAM coverage.
    std::vector<size_t> layers(40, 450 * kMiB);
    qwen4::RemotePlacementConfig very_slow;
    very_slow.gpu0_expert_budget = 20 * 450 * kMiB;
    very_slow.gpu0_bw_gbps = 1000.0;
    very_slow.gpu1_bw_gbps = 25.0;
    very_slow.p2p = false;

    const auto slow_plan = qwen4::plan_remote_experts(layers, 25 * 450 * kMiB, very_slow);
    if (!check_invariants(layers, 25 * 450 * kMiB, very_slow, slow_plan)) return fail("very slow GPU 1 invariants");
    if (slow_plan.remote_layers != 0) {
        std::fprintf(stderr, "FAIL: very slow GPU 1 expected 0 remote layers, got %zu\n", slow_plan.remote_layers);
        return 1;
    }

    // 2) High GPU 0 cache hit rate (98.5%) with moderate overflow:
    //    fast P2P GPU 1 wins, while slow host-staged GPU 1 regresses and stays at 0 layers.
    qwen4::RemotePlacementConfig fast_peer;
    fast_peer.gpu0_expert_budget = 34 * 450 * kMiB;
    fast_peer.gpu0_hit_rate = 0.985;
    fast_peer.gpu0_bw_gbps = 1000.0;
    fast_peer.gpu1_bw_gbps = 1000.0;
    fast_peer.p2p = true;

    qwen4::RemotePlacementConfig slow_host = fast_peer;
    slow_host.gpu1_bw_gbps = 150.0;
    slow_host.p2p = false;

    const auto fp = qwen4::plan_remote_experts(layers, 10 * 450 * kMiB, fast_peer);
    const auto sh = qwen4::plan_remote_experts(layers, 10 * 450 * kMiB, slow_host);
    if (fp.remote_layers == 0 || sh.remote_layers != 0) {
        std::fprintf(stderr, "FAIL: expected fast peer to offload (>0) and slow host to stay local (0), got %zu/%zu\n",
                     fp.remote_layers, sh.remote_layers);
        return 1;
    }

    // 3) Mixed layer sizes with small overflow (250 MiB):
    //    On a much slower GPU 1, moving the 250 MiB layer eliminates overflow with minimal slow-GPU compute,
    //    whereas on symmetric GPUs, tie-breaking prefers the largest layer (600 MiB).
    const size_t mixed[] = {600 * kMiB, 500 * kMiB, 250 * kMiB};
    qwen4::RemotePlacementConfig asym;
    asym.gpu0_expert_budget = 1100 * kMiB;
    asym.gpu0_hit_rate = 0.50;
    asym.gpu0_bw_gbps = 1000.0;
    asym.gpu1_bw_gbps = 120.0;
    asym.p2p = true;

    const auto asym_plan = qwen4::plan_remote_experts(mixed, 2 * kGiB, asym);
    if (!check_invariants(mixed, 2 * kGiB, asym, asym_plan)) return fail("mixed asymmetric invariants");
    if (asym_plan.remote != std::vector<bool>{0, 0, 1}) {
        return fail("slow GPU 1 with small overflow should offload the smallest sufficient layer");
    }

    qwen4::RemotePlacementConfig sym = asym;
    sym.gpu1_bw_gbps = 1000.0;
    const auto sym_plan = qwen4::plan_remote_experts(mixed, 2 * kGiB, sym);
    if (!check_invariants(mixed, 2 * kGiB, sym, sym_plan)) return fail("mixed symmetric invariants");
    if (sym_plan.remote != std::vector<bool>{1, 0, 0}) {
        return fail("symmetric GPUs with equal step cost should tie-break to the largest layer");
    }
    return 0;
}

int test_min_gain_and_edge_cases() {
    // No-regression gain guard: raising min_gain_fraction past the achieved speedup blocks offload.
    std::vector<size_t> layers(10, 400 * kMiB);
    qwen4::RemotePlacementConfig cfg;
    cfg.gpu0_expert_budget = 8 * 400 * kMiB;
    cfg.gpu0_hit_rate = 0.96;
    cfg.min_gain_fraction = 0.01;
    const auto low_guard = qwen4::plan_remote_experts(layers, 4 * 400 * kMiB, cfg);
    if (low_guard.remote_layers == 0) return fail("low gain guard should allow beneficial offload");

    cfg.min_gain_fraction = 0.95; // Impossible 95% speedup required.
    const auto high_guard = qwen4::plan_remote_experts(layers, 4 * 400 * kMiB, cfg);
    if (high_guard.remote_layers != 0 || high_guard.estimated_step_us != high_guard.baseline_step_us) {
        return fail("high min_gain_fraction must keep all layers on GPU 0");
    }

    // Empty, all-zero, zero-budget, overflow-safe huge sizes, and NaN/negative config sanitization.
    std::vector<size_t> empty;
    const auto empty_plan = qwen4::plan_remote_experts(empty, kGiB, cfg);
    if (!check_invariants(empty, kGiB, cfg, empty_plan) || empty_plan.remote_layers != 0) {
        return fail("empty layer list");
    }

    const size_t zeros[] = {0, 0, 0};
    const auto zero_plan = qwen4::plan_remote_experts(zeros, kGiB, cfg);
    if (!check_invariants(zeros, kGiB, cfg, zero_plan) || zero_plan.remote_layers != 0) {
        return fail("all-zero layers");
    }

    const size_t huge[] = {std::numeric_limits<size_t>::max(), 1};
    qwen4::RemotePlacementConfig huge_cfg;
    huge_cfg.gpu0_expert_budget = 0;
    const auto huge_plan = qwen4::plan_remote_experts(huge, huge[0], huge_cfg);
    if (!check_invariants(huge, huge[0], huge_cfg, huge_plan) || huge_plan.remote != std::vector<bool>{1, 0}) {
        return fail("overflow-safe huge layer placement");
    }

    qwen4::RemotePlacementConfig messy;
    messy.gpu0_expert_budget = 4 * 400 * kMiB;
    messy.gpu0_bw_gbps = std::numeric_limits<double>::quiet_NaN();
    messy.gpu1_bw_gbps = -10.0;
    messy.p2p_roundtrip_us = -5.0;
    messy.cache_skew = 0.0;
    messy.gpu0_hit_rate = std::numeric_limits<double>::quiet_NaN();
    messy.experts = 0;
    messy.active_experts = 999;
    const auto messy_plan = qwen4::plan_remote_experts(layers, 4 * 400 * kMiB, messy);
    if (!check_invariants(layers, 4 * 400 * kMiB, messy, messy_plan)) {
        return fail("sanitized NaN/negative config invariants");
    }

    // Broad sweep over budgets, transport modes, and GPU 1 speeds to confirm no-regression invariant.
    const size_t sweep_layers[] = {450 * kMiB, 520 * kMiB, 0, 450 * kMiB, 380 * kMiB, 450 * kMiB, 520 * kMiB, 450 * kMiB};
    for (bool p2p : {true, false}) {
        for (double bw1 : {30.0, 150.0, 500.0, 1000.0}) {
            for (size_t g0_mib : {size_t(0), size_t(1024), size_t(2500), size_t(4096)}) {
                for (size_t g1_mib : {size_t(0), size_t(600), size_t(2000), size_t(5000)}) {
                    qwen4::RemotePlacementConfig sc;
                    sc.gpu0_expert_budget = g0_mib * kMiB;
                    sc.gpu0_bw_gbps = 800.0;
                    sc.gpu1_bw_gbps = bw1;
                    sc.p2p = p2p;
                    const auto sp = qwen4::plan_remote_experts(sweep_layers, g1_mib * kMiB, sc);
                    if (!check_invariants(sweep_layers, g1_mib * kMiB, sc, sp)) {
                        return fail("parameter sweep invariant failed");
                    }
                }
            }
        }
    }
    return 0;
}

} // namespace

int main() {
    if (test_legacy_size_placement() != 0) return 1;
    if (test_fits_on_gpu0_keeps_all_local() != 0) return 1;
    if (test_symmetric_overflow_offloads_only_needed_layers() != 0) return 1;
    if (test_p2p_vs_host_staging() != 0) return 1;
    if (test_asymmetric_slow_gpu1() != 0) return 1;
    if (test_min_gain_and_edge_cases() != 0) return 1;
    return 0;
}
