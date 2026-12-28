#include "../src/qwen4/cache_decay.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using qwen4::PrefillRecencyConfig;
using qwen4::PrefillStageConfig;
using qwen4::PrefillStagingRing;
using qwen4::apply_chunk_recency_counts;
using qwen4::apply_prefill_recency_routes;
using qwen4::cache_decay_interval;
using qwen4::compute_dynamic_prefill_borrow;
using qwen4::default_selective_admit;
using qwen4::recency_chunk_mean_weight;
using qwen4::recency_decay_rate;
using qwen4::recency_token_weight;
using qwen4::seeded_resident_usage;
using qwen4::should_admit_vram;

static_assert(cache_decay_interval(nullptr, false) == 64);
static_assert(cache_decay_interval(nullptr, true) == 8);
static_assert(cache_decay_interval("", false) == 64);
static_assert(cache_decay_interval("0", true) == 8);
static_assert(cache_decay_interval("-1", false) == 64);
static_assert(cache_decay_interval("1", false) == 1);
static_assert(cache_decay_interval("12", true) == 12);
static_assert(cache_decay_interval("12x", true) == 8);
static_assert(cache_decay_interval("256", false) == 256);
static_assert(cache_decay_interval("257", false) == 64);
static_assert(cache_decay_interval("99999999999999999999", true) == 8);

// Selective EMA admission invariants:
static_assert(default_selective_admit(0.35).decay > 0.95f && default_selective_admit(0.35).decay < 0.97f);
static_assert(default_selective_admit(0.54).decay > 0.95f && default_selective_admit(0.54).decay < 0.97f);
static_assert(default_selective_admit(0.80).decay > 0.89f && default_selective_admit(0.80).decay < 0.91f);
static_assert(seeded_resident_usage(0, 100) == 1.5f);
static_assert(seeded_resident_usage(99, 100) == 0.5f);
static_assert(seeded_resident_usage(0, 1) == 1.5f);
// 1-shot cold miss (usage 1.0) must NOT evict a proven hot resident (usage >= 0.80).
static_assert(!should_admit_vram(1.0f, 0.80f, 0.5f, 0.25f));
static_assert(!should_admit_vram(1.0f, 1.50f, 0.5f, 0.25f));
// 1-shot miss DOES evict cold prefill rows (0.0) or cold idle tail (<= 0.75).
static_assert(should_admit_vram(1.0f, 0.0f, 0.5f, 0.25f));
static_assert(should_admit_vram(1.0f, 0.5f, 0.5f, 0.25f));
// 2nd sighting (usage >= 1.96) DOES evict even a top-seeded idle resident (usage 1.5).
static_assert(should_admit_vram(1.96f, 1.5f, 0.5f, 0.25f));
// Below fetch_min (e.g. decayed residual) is never admitted even against 0.0.
static_assert(!should_admit_vram(0.49f, 0.0f, 0.5f, 0.25f));

static int check(bool cond, const char* msg, int code) {
    if (!cond) {
        std::fprintf(stderr, "qwen4_cache_decay_test failed: %s\n", msg);
        return code;
    }
    return 0;
}

int main() {
    // 1. Dynamic prefill borrow sizing bounds, scaling, and opt-out.
    {
        PrefillStageConfig cfg{};
        // Opt-out disables borrowing completely.
        PrefillStageConfig off = cfg;
        off.dynamic_ring = false;
        if (int r = check(compute_dynamic_prefill_borrow(8, 200, 180, 512, 128, off) == 0,
                          "opt-out must borrow 0", 1)) return r;
        // Degenerate / single-token / zero-miss cases return 0.
        if (int r = check(compute_dynamic_prefill_borrow(8, 200, 180, 1, 128, cfg) == 0,
                          "decode M=1 must borrow 0", 2)) return r;
        if (int r = check(compute_dynamic_prefill_borrow(8, 200, 180, 512, 0, cfg) == 0,
                          "zero misses must borrow 0", 3)) return r;
        if (int r = check(compute_dynamic_prefill_borrow(16, 200, 180, 512, 12, cfg) == 0,
                          "misses <= base_staging must borrow 0", 4)) return r;
        // Respects max_borrow_frac (25% of 200 = 50), min_resident_keep, and available_borrowable.
        const int b_full = compute_dynamic_prefill_borrow(8, 200, 180, 512, 150, cfg);
        if (int r = check(b_full == 50, "full chunk borrow must equal 25% cap (50)", 5)) return r;
        const int b_avail = compute_dynamic_prefill_borrow(8, 200, 12, 512, 150, cfg);
        if (int r = check(b_avail == 12, "borrow must cap at available_borrowable", 6)) return r;
        const int b_keep = compute_dynamic_prefill_borrow(0, 10, 10, 512, 10, cfg);
        if (int r = check(b_keep <= 2, "borrow must preserve min_resident_keep=8", 7)) return r;
        // Monotonic scaling with chunk size (64 -> 128 -> 256).
        const int b64 = compute_dynamic_prefill_borrow(8, 200, 180, 64, 150, cfg);
        const int b128 = compute_dynamic_prefill_borrow(8, 200, 180, 128, 150, cfg);
        const int b256 = compute_dynamic_prefill_borrow(8, 200, 180, 256, 150, cfg);
        if (int r = check(b64 > 0 && b64 < b128 && b128 < b256 && b256 == 50,
                          "borrow must scale monotonically with chunk_tokens", 8)) return r;
    }

    // 2. PrefillStagingRing: zero-copy promotion, hysteresis, pinned hit protection, and clean restore.
    {
        constexpr int kBypass = 4;
        constexpr int kRes = 24;
        constexpr int kRows = kBypass + kRes;
        constexpr int kExperts = 64;

        std::vector<int> owner(kRows, -1);
        std::vector<uint16_t> score(kRows, 0);
        std::vector<uint32_t> stamp(kRows, 0);
        std::vector<float> row_usage(kRows, -1.0f);
        std::vector<int> row_of(kExperts, -1);
        std::vector<int> vram_weight(kRows, -1); // simulated weights: holds expert key written to each row

        // Seed 24 resident rows:
        // - Rows 4..7: pinned hits in current call (stamp == 7), score 256, usage 2.0
        // - Rows 8..13: hot residents (score 128, usage 1.20)
        // - Rows 14..19: moderate residents (score 64, usage 0.80)
        // - Rows 20..25: cold prefill rows (score 0, usage 0.0)
        // - Rows 26..27: empty rows (owner -1)
        const uint32_t cur_call = 7;
        for (int r = kBypass; r < kRows - 2; ++r) {
            const int key = r - kBypass;
            owner[r] = key;
            row_of[key] = r;
            vram_weight[r] = key;
            if (r < kBypass + 4) {
                score[r] = 256;
                stamp[r] = cur_call;
                row_usage[r] = 2.0f;
            } else if (r < kBypass + 10) {
                score[r] = 128;
                stamp[r] = 5;
                row_usage[r] = 1.20f;
            } else if (r < kBypass + 16) {
                score[r] = 64;
                stamp[r] = 3;
                row_usage[r] = 0.80f;
            } else {
                score[r] = 0;
                stamp[r] = 1;
                row_usage[r] = 0.0f;
            }
        }

        PrefillStageConfig cfg{};
        cfg.max_borrow_frac = 0.25f; // max 6 borrowed out of 24 residents
        cfg.min_resident_keep = 8;
        cfg.promote_min = 0.50f;
        cfg.promote_margin = 0.25f;

        // 12 misses: 4 very hot (heat 1.8), 4 borderline (heat 0.30 < promote_min), 4 cold 1-shot (heat 0.05).
        std::vector<PrefillStagingRing::MissInput> misses;
        for (int i = 0; i < 4; ++i) misses.push_back({30 + i, 30 + i, 1.80f});
        for (int i = 0; i < 4; ++i) misses.push_back({40 + i, 40 + i, 0.30f});
        for (int i = 0; i < 4; ++i) misses.push_back({50 + i, 50 + i, 0.05f});

        PrefillStagingRing::PoolSnapshot snap{};
        snap.bypass_rows = kBypass;
        snap.rows = kRows;
        snap.owner = owner.data();
        snap.score = score.data();
        snap.stamp = stamp.data();
        snap.row_usage = row_usage.data();
        snap.current_call = cur_call;

        PrefillStagingRing ring;
        ring.begin_chunk(0, snap, 256, misses, cfg);

        if (int r = check(static_cast<int>(ring.borrowed.size()) == 6,
                          "must borrow exactly 25% of 24 resident slots (6)", 10)) return r;
        if (int r = check(static_cast<int>(ring.bypass_used.size()) == 4,
                          "coldest 4 misses must land in bypass rows [0..4)", 11)) return r;
        if (int r = check(static_cast<int>(ring.overflow.size()) == 2,
                          "remaining 2 misses must go to overflow", 12)) return r;

        // Verify zero pinned hit rows were borrowed, and empty + cold rows were borrowed first.
        for (const auto& bs : ring.borrowed) {
            if (int r = check(bs.row >= kBypass + 4, "pinned hit row must never be borrowed", 13)) return r;
            if (int r = check(bs.orig_key < 0 || bs.orig_score == 0,
                              "coldest/empty rows must be borrowed before hot residents", 14)) return r;
        }
        // Verify coldest 4 misses (50..53) got the bypass rows.
        for (const auto& bp : ring.bypass_used) {
            if (int r = check(bp.staged_expert >= 50 && bp.staged_expert <= 53,
                              "coldest 1-shot misses must be routed to bypass rows", 15)) return r;
        }

        // Simulate DMA writes into assigned staging rows.
        for (const auto& a : ring.assignments) {
            vram_weight[a.row] = a.key;
            if (a.is_borrowed) {
                if (owner[a.row] >= 0) row_of[owner[a.row]] = -1;
                owner[a.row] = a.key;
                row_of[a.key] = a.row;
                score[a.row] = 0;
            }
        }

        std::vector<PrefillStagingRing::Promotion> promos;
        std::vector<PrefillStagingRing::Restore> restores;
        std::vector<PrefillStagingRing::BypassSlot> bp_clears;
        ring.finish_chunk(cfg, promos, restores, bp_clears);

        if (int r = check(!ring.active(), "ring must be inactive after finish_chunk (zero leaks)", 16)) return r;
        // 4 hot misses (heat 1.80) must zero-copy promote; 2 borderline misses (heat 0.30 < 0.50) must NOT promote.
        if (int r = check(promos.size() == 4, "exactly 4 hot misses must zero-copy promote", 17)) return r;
        if (int r = check(restores.size() == 2, "2 below-threshold misses must return cleanly", 18)) return r;
        for (const auto& rs : restores) {
            if (int r = check(rs.keep_staged && !rs.restore_weights,
                              "cold/free below-threshold rows must keep staged weights at score=0", 18)) return r;
        }
        if (int r = check(bp_clears.size() == 4, "all 4 bypass rows must be cleared", 19)) return r;
        for (const auto& pr : promos) {
            if (int r = check(vram_weight[pr.row] == pr.new_key && owner[pr.row] == pr.new_key,
                              "zero-copy promotion must keep already-staged weights without re-copy", 20)) return r;
        }
    }

    // 3. Hysteresis & hot-resident restoration test (no corruption of unpromoted hot residents).
    {
        constexpr int kBypass = 2;
        constexpr int kRes = 16;
        constexpr int kRows = kBypass + kRes;
        std::vector<int> owner(kRows, -1);
        std::vector<uint16_t> score(kRows, 0);
        std::vector<uint32_t> stamp(kRows, 0);
        std::vector<float> row_usage(kRows, -1.0f);
        std::vector<int> vram_weight(kRows, -1);
        // All 16 residents are hot (score 128, usage 1.00).
        for (int r = kBypass; r < kRows; ++r) {
            owner[r] = r - kBypass;
            score[r] = 128;
            stamp[r] = 1;
            row_usage[r] = 1.00f;
            vram_weight[r] = owner[r];
        }
        PrefillStageConfig cfg{};
        cfg.max_borrow_frac = 0.25f; // 4 slots
        cfg.min_resident_keep = 4;
        cfg.promote_min = 0.50f;
        cfg.promote_margin = 0.25f;

        // Miss 0: heat 1.24 (< 1.00 + 0.25 -> must FAIL hysteresis, trigger restore_weights = true)
        // Miss 1: heat 1.26 (>= 1.00 + 0.25 -> must PASS hysteresis, zero-copy promote)
        // Plus 6 cold misses so dynamic_ring borrows 4 slots.
        std::vector<PrefillStagingRing::MissInput> misses = {
            {20, 20, 1.26f}, {21, 21, 1.24f}, {22, 22, 0.90f}, {23, 23, 0.80f},
            {24, 24, 0.20f}, {25, 25, 0.10f}, {26, 26, 0.05f}, {27, 27, 0.01f},
        };
        PrefillStagingRing::PoolSnapshot snap{kBypass, kRows, owner.data(), score.data(),
                                              stamp.data(), row_usage.data(), 2, {}};
        PrefillStagingRing ring;
        ring.begin_chunk(0, snap, 256, misses, cfg);
        std::vector<PrefillStagingRing::Promotion> promos;
        std::vector<PrefillStagingRing::Restore> restores;
        std::vector<PrefillStagingRing::BypassSlot> bp_clears;
        ring.finish_chunk(cfg, promos, restores, bp_clears);

        if (int r = check(promos.size() == 1 && promos[0].new_key == 20,
                          "only miss beating resident by >= promote_margin must promote", 21)) return r;
        if (int r = check(restores.size() == 3,
                          "misses failing hysteresis must restore hot residents", 22)) return r;
        for (const auto& rs : restores) {
            if (int r = check(rs.restore_weights && rs.orig_score == 128 && rs.orig_key >= 0,
                              "unpromoted hot resident must request weight restore", 23)) return r;
        }

        // Opt-out zero_copy_promote = false: even heat 1.26 must NOT promote.
        PrefillStageConfig no_zc = cfg;
        no_zc.zero_copy_promote = false;
        ring.begin_chunk(0, snap, 256, misses, no_zc);
        ring.finish_chunk(no_zc, promos, restores, bp_clears);
        if (int r = check(promos.empty() && restores.size() == 4,
                          "zero_copy_promote=false must disable swaps and restore all borrowed hot rows", 24)) return r;
    }

    // 4. Multi-chunk randomized invariant stress test: bijection, free_rows, zero leaks, zero corruption.
    {
        constexpr int kBypass = 8;
        constexpr int kRes = 64;
        constexpr int kRows = kBypass + kRes;
        constexpr int kExperts = 256;

        std::vector<int> owner(kRows, -1);
        std::vector<uint16_t> score(kRows, 0);
        std::vector<uint32_t> stamp(kRows, 0);
        std::vector<float> row_usage(kRows, -1.0f);
        std::vector<int> row_of(kExperts, -1);
        std::vector<int> vram_weight(kRows, -1);
        int free_rows = kRes;

        // Seed half the pool initially.
        for (int i = 0; i < 32; ++i) {
            const int r = kBypass + i;
            owner[r] = i;
            row_of[i] = r;
            score[r] = static_cast<uint16_t>(64 + (i % 4) * 32);
            stamp[r] = 1;
            row_usage[r] = 0.5f + 0.03f * float(i);
            vram_weight[r] = i;
            --free_rows;
        }

        std::mt19937 rng(20261221u);
        PrefillStageConfig cfg{};
        PrefillStagingRing ring;
        int total_zc_promos = 0;
        int total_restores = 0;
        uint32_t call = 1;

        for (int step = 0; step < 50; ++step) {
            ++call;
            const int chunk_tokens = 32 * (1 + (step % 12));
            // Pick 12..60 distinct routed experts for this chunk.
            const int n_routed = 12 + int(rng() % 49);
            std::vector<uint8_t> picked(kExperts, 0);
            std::vector<PrefillStagingRing::MissInput> misses;
            for (int j = 0; j < n_routed; ++j) {
                const int e = int(rng() % kExperts);
                if (picked[e]) continue;
                picked[e] = 1;
                if (row_of[e] >= 0) {
                    stamp[row_of[e]] = call; // pin hit
                } else {
                    const float heat = float(rng() % 250) / 100.0f;
                    misses.push_back({e, e, heat});
                }
            }

            PrefillStagingRing::PoolSnapshot snap{kBypass, kRows, owner.data(), score.data(),
                                                  stamp.data(), row_usage.data(), call, {}};
            const bool is_final = (step % 3 == 2);
            ring.begin_chunk(0, snap, chunk_tokens, misses, cfg, is_final);

            // Simulate staging writes into assigned rows (borrowed + bypass).
            for (const auto& a : ring.assignments) {
                if (a.is_bypass) {
                    vram_weight[a.row] = a.key;
                } else {
                    if (owner[a.row] >= 0) {
                        row_of[owner[a.row]] = -1;
                    } else {
                        --free_rows;
                    }
                    owner[a.row] = a.key;
                    row_of[a.key] = a.row;
                    score[a.row] = 0;
                    stamp[a.row] = call;
                    row_usage[a.row] = 0.0f;
                    vram_weight[a.row] = a.key;
                }
            }

            // Verify every assigned miss has its exact weights in VRAM during compute.
            for (const auto& a : ring.assignments) {
                if (int r = check(vram_weight[a.row] == a.key,
                                  "stress: staged miss weight mismatch during compute", 30)) return r;
            }
            // Verify every pinned hit still has its exact weights untouched during compute.
            for (int e = 0; e < kExperts; ++e) {
                if (picked[e] && row_of[e] >= kBypass && stamp[row_of[e]] == call) {
                    if (int r = check(vram_weight[row_of[e]] == e,
                                      "stress: hit weight corrupted during compute", 31)) return r;
                }
            }

            std::vector<PrefillStagingRing::Promotion> promos;
            std::vector<PrefillStagingRing::Restore> restores;
            std::vector<PrefillStagingRing::BypassSlot> bp_clears;
            ring.finish_chunk(cfg, promos, restores, bp_clears, is_final);

            for (const auto& pr : promos) {
                score[pr.row] = pr.new_score;
                row_usage[pr.row] = pr.new_usage;
                ++total_zc_promos;
            }
            for (const auto& rs : restores) {
                if (rs.keep_staged) continue;
                if (rs.staged_key >= 0 && row_of[rs.staged_key] == rs.row) row_of[rs.staged_key] = -1;
                if (rs.restore_weights && rs.orig_key >= 0 && row_of[rs.orig_key] < 0) {
                    owner[rs.row] = rs.orig_key;
                    score[rs.row] = rs.orig_score;
                    stamp[rs.row] = rs.orig_stamp;
                    row_usage[rs.row] = rs.orig_usage;
                    row_of[rs.orig_key] = rs.row;
                    vram_weight[rs.row] = rs.orig_key;
                    ++total_restores;
                } else {
                    owner[rs.row] = -1;
                    score[rs.row] = 0;
                    stamp[rs.row] = 0;
                    row_usage[rs.row] = -1.0f;
                    vram_weight[rs.row] = -1;
                    ++free_rows;
                }
            }

            // Check strict post-chunk invariants.
            if (int r = check(!ring.active(), "stress: ring leaked active state", 32)) return r;
            int occ = 0;
            for (int r = kBypass; r < kRows; ++r) {
                if (owner[r] >= 0) {
                    ++occ;
                    if (int rc = check(row_of[owner[r]] == r, "stress: owner->row_of mismatch", 33)) return rc;
                    if (int rc = check(vram_weight[r] == owner[r], "stress: resident VRAM weight corruption", 34)) return rc;
                }
            }
            if (int r = check(occ + free_rows == kRes, "stress: slot leak (occ + free != kRes)", 35)) return r;
            for (int e = 0; e < kExperts; ++e) {
                if (row_of[e] >= 0) {
                    if (int rc = check(row_of[e] >= kBypass && row_of[e] < kRows && owner[row_of[e]] == e,
                                       "stress: row_of->owner bijection broken", 36)) return rc;
                }
            }
        }
        if (int r = check(total_zc_promos > 0 && total_restores > 0,
                          "stress: expected both zero-copy promotions and clean restores", 37)) return r;
    }

    // 5. End-of-prompt exponential recency weighting (~2,000 tokens, ~50% heat share).
    {
        PrefillRecencyConfig rec{};
        const double lam = recency_decay_rate(rec.window_tokens, rec.tail_heat_share);
        const double half = std::pow(lam, 2000.0);
        if (int r = check(std::fabs(half - 0.5) < 1e-5,
                          "lambda^2000 must equal 0.5 for default 50% tail heat share", 40)) return r;
        if (int r = check(std::fabs(recency_token_weight(1999, 2000, 2000, 0.50f) - 1.0f) < 1e-6f,
                          "final token weight must be 1.0", 41)) return r;
        if (int r = check(std::fabs(recency_token_weight(0, 2001, 2000, 0.50f) - 0.5f) < 1e-5f,
                          "token 2000 steps before end must have weight 0.5", 42)) return r;

        // Verify chunk-size invariance of the ~50% heat share for the last 2,000 tokens of a 16,000-token prompt.
        // Tokens 0..13999 route to expert 0; tokens 14000..15999 (last 2,000) route to expert 1.
        constexpr int kTotal = 16000;
        constexpr int kTail = 2000;
        for (int chunk_sz : {500, 1000, 2000, 4000, 16000}) {
            std::vector<float> heat(4, 0.0f);
            for (int off = 0; off < kTotal; off += chunk_sz) {
                const int len = std::min(chunk_sz, kTotal - off);
                const bool is_final = (off + len == kTotal);
                std::vector<int> routes(static_cast<std::size_t>(len), 0);
                for (int t = 0; t < len; ++t) {
                    routes[static_cast<std::size_t>(t)] = (off + t >= kTotal - kTail) ? 1 : 0;
                }
                apply_prefill_recency_routes(heat.data(), 4, routes.data(), len, 1, is_final, rec);
            }
            const float share_tail = heat[1] / (heat[0] + heat[1]);
            // Exact geometric ratio for N=16000, W=2000 is (1 - 0.5) / (1 - 0.5^8) = 0.50196.
            if (int r = check(share_tail > 0.49f && share_tail < 0.52f,
                              "last 2,000 tokens must receive ~50% heat share across all chunk sizes", 43)) return r;
            if (int r = check(heat[1] > heat[0],
                              "end-of-prompt topic expert must outscore early-prompt expert despite 7x fewer tokens", 44)) return r;
        }

        // Verify chunk-count path matches route path for non-final chunks + final chunk per-token recency.
        {
            std::vector<float> heat(4, 0.0f);
            const uint32_t early_cnt[4] = {2000, 0, 0, 0};
            for (int c = 0; c < 7; ++c) {
                apply_chunk_recency_counts(heat.data(), 4, early_cnt, 2000, rec);
            }
            // Final 2,000 tokens: first 1,000 hit expert 2, last 1,000 hit expert 3.
            std::vector<int> final_routes(2000, 2);
            for (int t = 1000; t < 2000; ++t) final_routes[static_cast<std::size_t>(t)] = 3;
            apply_prefill_recency_routes(heat.data(), 4, final_routes.data(), 2000, 1, true, rec);
            if (int r = check(heat[3] > heat[2] && (heat[2] + heat[3]) > heat[0],
                              "final chunk per-token decay must favor very end (exp 3 > exp 2) and tail over stale early", 45)) return r;
        }

        // Verify opt-out (enabled = false) reverts to flat cumulative counts.
        {
            PrefillRecencyConfig off{};
            off.enabled = false;
            std::vector<float> heat(4, 0.0f);
            std::vector<int> routes(16000, 0);
            for (int t = 14000; t < 16000; ++t) routes[static_cast<std::size_t>(t)] = 1;
            apply_prefill_recency_routes(heat.data(), 4, routes.data(), 16000, 1, true, off);
            if (int r = check(std::fabs(heat[0] - 14000.0f) < 1e-3f && std::fabs(heat[1] - 2000.0f) < 1e-3f,
                              "recency opt-out must fall back to flat counts", 46)) return r;
        }
    }

    // 6. Multi-layer cyclic Belady ordering & non-final chunk keep_staged invariant.
    {
        constexpr int kLayers = 8;
        constexpr int kExperts = 16;
        constexpr int kRows = 16; // 0 bypass, 16 resident rows shared across 8 layers
        std::vector<int> owner(kRows, -1);
        std::vector<uint16_t> score(kRows, 0);
        std::vector<uint32_t> stamp(kRows, 0);
        std::vector<float> row_usage(kRows, 0.0f);
        // Layer 6 (L+1, about to run next!) has OLDER stamp (10) than Layer 4 (L-1, just ran, stamp 17).
        // Cyclic Belady MUST borrow Layer 4 first and preserve Layer 6.
        for (int l = 0; l < kLayers; ++l) {
            owner[2 * l]     = l * kExperts + 0;
            owner[2 * l + 1] = l * kExperts + 1;
            // Layer 5 is current (stamp 20 -> pinned); Layer 4 ran at 19; Layer 6 ran at 12 (oldest!).
            const uint32_t st = (l == 5) ? 20u : (l <= 4 ? uint32_t(15 + l) : uint32_t(6 + l));
            stamp[2 * l] = st;
            stamp[2 * l + 1] = st;
        }
        PrefillStageConfig cfg{};
        cfg.max_borrow_frac = 0.25f; // 4 slots
        cfg.min_resident_keep = 4;
        std::vector<PrefillStagingRing::MissInput> misses = {
            {2, 5 * kExperts + 2, 2.0f}, {3, 5 * kExperts + 3, 1.8f},
            {4, 5 * kExperts + 4, 1.5f}, {5, 5 * kExperts + 5, 1.2f},
        };
        PrefillStagingRing::PoolSnapshot snap{0, kRows, owner.data(), score.data(),
                                              stamp.data(), row_usage.data(), 20u, {},
                                              /*cur_layer=*/5, kLayers, kExperts};
        PrefillStagingRing ring;
        ring.begin_chunk(0, snap, 256, misses, cfg, /*is_final_chunk=*/false);
        if (int r = check(ring.borrowed.size() == 4, "must borrow 4 cold rows", 47)) return r;
        // Borrowed rows must come from layers 4 and 3 (farthest in future), NEVER layer 6 (L+1).
        for (const auto& bs : ring.borrowed) {
            const int orig_layer = bs.orig_key / kExperts;
            if (int r = check(orig_layer == 4 || orig_layer == 3,
                              "cyclic Belady must borrow L-1/L-2 before L+1", 48)) return r;
        }
        std::vector<PrefillStagingRing::Promotion> promos;
        std::vector<PrefillStagingRing::Restore> restores;
        std::vector<PrefillStagingRing::BypassSlot> bp_clears;
        ring.finish_chunk(cfg, promos, restores, bp_clears, /*is_final_chunk=*/false);
        if (int r = check(promos.empty() && restores.size() == 4,
                          "non-final chunk must not lock early-prompt misses at decode-hot score", 49)) return r;
        for (const auto& rs : restores) {
            if (int r = check(rs.keep_staged && !rs.restore_weights,
                              "non-final cold rows must keep staged weights resident at score=0", 50)) return r;
        }
    }

    std::puts("qwen4_cache_decay_test: static checks, dynamic prefill staging ring, zero-copy promotion, hysteresis, and end-of-prompt recency passed");
    return 0;
}
