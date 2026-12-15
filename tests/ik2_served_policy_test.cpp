#include "ik2_served_policy.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    // Two hot slots and a spare pick on each of three visits.
    ik2::ServedSlots slots(5, 3);
    uint8_t cold[7]{}, cache[5]{};
    const uint8_t* table[10]{};
    slots.write_table(table, 7, cold, cache, 1);
    if (table[0] != cache || table[1] != cache + 1 || table[5] != cold + 5 ||
        table[7] != cache + 2 || table[9] != cache + 4) return 1;

    slots.owner[slots.reserve[0]] = 5;
    slots.owner[slots.reserve[2]] = 3;
    uint32_t frequency[]{4, 1, 0, 4, 0, 9, 0};
    slots.refill(frequency);
    slots.write_table(table, 7, cold, cache, 1);
    if (table[5] != cache + 2 || table[0] != cache || table[1] != cold + 1 ||
        table[3] != cold + 3 || slots.reserve != std::vector<int>{1, 3, 4}) return 1;

    // Profile-warmed initialization places the hottest experts in slots 0..hot-1.
    const uint64_t profile[]{10, 500, 20, 900, 500, 0, 1};
    const auto ranked = ik2::rank_hot_experts(profile, 7, 3);
    if (ranked != std::vector<int>{3, 1, 4}) return 2;
    ik2::ServedSlots warmed(6, 3, ranked);
    warmed.write_table(table, 7, cold, cache, 1);
    if (table[3] != cache || table[1] != cache + 1 || table[4] != cache + 2 ||
        table[0] != cold || table[2] != cold + 2 || table[7] != cache + 3) return 3;

    // With only reserves every address must revert to its mapped source between tokens.
    ik2::ServedSlots tiny(2, 2);
    tiny.owner = {3, 5};
    tiny.refill(frequency);
    tiny.write_table(table, 7, cold, cache, 1);
    if (table[3] != cold + 3 || table[5] != cold + 5 || table[7] != cache || table[8] != cache + 1) return 4;
    // Visit-weighted ROI allocation: looped layers (3 visits/token) must receive more hot slots than
    // single-visit layers under a constrained VRAM budget.
    {
        std::vector<std::size_t> sb = {4300000, 4300000, 8100000};
        std::vector<int> vis = {3, 1, 1};
        const auto hot = ik2::allocate_served_hot_slots(sb, vis, 128, 300ULL * 1024 * 1024);
        if (!(hot[0] > hot[1] && hot[1] >= hot[2] && hot[0] >= 40)) {
            std::fprintf(stderr, "visit-weighted hot allocation failed: [%d, %d, %d]\n", hot[0], hot[1], hot[2]);
            return 1;
        }
        std::size_t used = 0;
        for (int l = 0; l < 3; ++l) used += std::size_t(hot[l]) * sb[l];
        if (used > 300ULL * 1024 * 1024) {
            std::fprintf(stderr, "hot allocation exceeded budget\n");
            return 1;
        }
    }

    // Pinned layers keep every expert and take nothing from the budget.
    {
        std::vector<std::size_t> sb = {100, 100, 200};
        std::vector<int> vis = {1, 3, 1};
        const auto hot = ik2::allocate_served_hot_slots(sb, vis, 8, 1000, nullptr, {false, true, false});
        std::size_t used = std::size_t(hot[0]) * sb[0] + std::size_t(hot[2]) * sb[2];
        if (hot[1] != 8 || used > 1000 || hot[0] + hot[2] == 0) {
            std::fprintf(stderr, "pinned allocation failed: [%d, %d, %d]\n", hot[0], hot[1], hot[2]);
            return 5;
        }
    }

    // Decayed LFU: the profile seeds the order, then recent picks overtake it.
    {
        const uint64_t counts[]{100, 50, 0, 0};   // (one layer, four experts)
        ik2::ServedScores sc;
        sc.init(1, 4, counts);
        if (!(sc.layer(0)[0] == sc.cap && sc.layer(0)[1] == sc.cap / 2 && sc.layer(0)[2] == 0)) return 6;
        for (int t = 0; t < 40; ++t) {
            sc.next_token();
            sc.pick(0, 2);
            sc.pick(0, 2);   // (capped)
        }
        const float* v = sc.layer(0);
        if (!(v[2] > v[0] && v[0] > v[1] && v[2] <= sc.cap)) {
            std::fprintf(stderr, "decayed scores failed: %f %f %f\n", v[0], v[1], v[2]);
            return 7;
        }
        // A refill by these scores keeps expert 2 over the stale expert 0.
        ik2::ServedSlots one(2, 1, {0});
        one.owner[one.reserve[0]] = 2;
        one.refill(v);
        if (one.owner[0] != -1 || one.owner[1] != 2 || one.reserve != std::vector<int>{0}) return 8;
    }

    // Arena-backed ServedHotPool: zero per-visit reserves, selective promotions (D2D/H2D), elastic shrink/grow.
    {
        ik2::ServedHotPool pool;
        pool.init(4, 3, 8, {0, 1, 2});
        uint8_t cold[8]{}, cache[4]{};
        const uint8_t* tab[8]{};
        pool.write_table(tab, 8, cold, cache, 1);
        if (tab[0] != cache || tab[1] != cache + 1 || tab[2] != cache + 2 || tab[5] != cold + 5) return 9;

        // Misses: expert 5 (score 9, arena slot 12) and expert 3 (score 4, scratch -1), duplicate 5 with -1.
        // Resident scores: e0=4, e1=1, e2=6 -> e5 replaces e1 (D2D from arena 12); e3 ties e0 (4==4, 3>0 -> no evict).
        float scores[]{4.f, 1.f, 6.f, 4.f, 0.f, 9.f, 0.f, 0.f};
        auto promos = pool.plan_promotions({{5, -1}, {3, -1}, {5, 12}}, scores);
        if (promos.size() != 1 || promos[0].expert != 5 || promos[0].slot != 1 || promos[0].evicted != 1 ||
            promos[0].arena_slot != 12) {
            std::fprintf(stderr, "ServedHotPool promotion mismatch (n=%zu)\n", promos.size());
            return 10;
        }
        pool.write_table(tab, 8, cold, cache, 1);
        if (tab[5] != cache + 1 || tab[1] != cold + 1) return 11;

        // Elastic grow to 4 active slots -> slot 3 is empty and filled on next miss without evicting.
        pool.grow_to(4);
        auto promos2 = pool.plan_promotions({{6, -1}}, scores);
        if (promos2.size() != 1 || promos2[0].expert != 6 || promos2[0].slot != 3 || promos2[0].evicted != -1) return 12;

        // Elastic shrink from 4 down to 2: resident experts are [s0:e0(4), s1:e5(9), s2:e2(6), s3:e6(0)].
        // Keeping top 2 must move e2(6) from tail slot 2 into head slot 0 (evicting e0(4)), and evict e6(0).
        auto moves = pool.shrink_to(2, scores);
        if (pool.active != 2 || moves.size() != 1 || moves[0].src_slot != 2 || moves[0].dst_slot != 0 ||
            moves[0].expert != 2) {
            std::fprintf(stderr, "ServedHotPool shrink_to mismatch (active=%d, moves=%zu)\n", pool.active, moves.size());
            return 13;
        }
        if (pool.owner[0] != 2 || pool.owner[1] != 5 || pool.slot_of[0] != -1 || pool.slot_of[6] != -1 ||
            pool.slot_of[2] != 0 || pool.slot_of[5] != 1) {
            return 14;
        }
    }

    // ServedScores::observe_prefill: T=1 exact parity with next_token() + pick() across multi-pass visits.
    {
        const uint64_t counts[]{100, 80, 40, 20, 0, 0, 0, 0};
        ik2::ServedScores ref, got;
        ref.init(1, 8, counts);
        got.init(1, 8, counts);
        const int p0[]{2, 5};
        const int p1[]{5, 7};
        const int p2[]{0, 5};
        ref.next_token();
        for (int e : p0) ref.pick(0, e);
        for (int e : p1) ref.pick(0, e);
        for (int e : p2) ref.pick(0, e);

        got.observe_prefill(0, p0, 1, 2, true);
        got.observe_prefill(0, p1, 1, 2, false);
        got.observe_prefill(0, p2, 1, 2, false);
        for (int e = 0; e < 8; ++e) {
            if (std::fabs(ref.layer(0)[e] - got.layer(0)[e]) > 1e-6f) {
                std::fprintf(stderr, "observe_prefill T=1 parity failed at e=%d: ref=%f got=%f\n",
                             e, ref.layer(0)[e], got.layer(0)[e]);
                return 15;
            }
        }
    }

    // ServedScores::observe_prefill + ServedHotPool prefill warming: pe128 experts overtake stale profile
    // experts and get promoted into VRAM hot slots before decode token 1.
    {
        constexpr int E = 8, K = 2, T = 2048;
        const uint64_t counts[]{100, 90, 80, 70, 0, 0, 0, 0};
        ik2::ServedScores sc;
        sc.init(1, E, counts);
        ik2::ServedHotPool pool(4, E, {0, 1, 2, 3});

        std::vector<int> top(std::size_t(T) * K);
        for (int t = 0; t < T; ++t) {
            if (t < T - 128) {
                // Early prompt uses expert 4, which must not beat pe128 experts.
                top[std::size_t(t) * K + 0] = 0;
                top[std::size_t(t) * K + 1] = 4;
            } else {
                // Last 128 tokens (pe128) route heavily to cold experts 5, 6, 7 and hot expert 0.
                top[std::size_t(t) * K + 0] = 5 + (t % 3);
                top[std::size_t(t) * K + 1] = (t % 2 == 0) ? 0 : (5 + ((t + 1) % 3));
            }
        }
        sc.observe_prefill(0, top.data(), T, K, true);
        const float* v = sc.layer(0);
        if (!(v[5] > v[1] && v[6] > v[2] && v[7] > v[3] && v[5] > v[4] && v[0] > v[1])) {
            std::fprintf(stderr, "observe_prefill pe128 ranking failed: e0=%.3f e1=%.3f e4=%.3f e5=%.3f e6=%.3f e7=%.3f\n",
                         v[0], v[1], v[4], v[5], v[6], v[7]);
            return 16;
        }
        auto promos = pool.plan_promotions({{4, -1}, {5, -1}, {6, -1}, {7, -1}}, v);
        if (promos.size() != 3 || pool.slot_of[0] < 0 || pool.slot_of[5] < 0 ||
            pool.slot_of[6] < 0 || pool.slot_of[7] < 0 || pool.slot_of[4] >= 0) {
            std::fprintf(stderr, "prefill warming promotion failed (promos=%zu)\n", promos.size());
            return 17;
        }
    }

    // plan_prefill_moe: Inkling-2-Mini 12 GB tiered dimensions (C=2304, F=1152, E=128, K=8, T=2048)
    // must enable IK2_BATCH_PREFILL with n_miss > 0, place all resident hits first, and batch misses by kSB=8.
    {
        constexpr int C = 2304, F = 1152, E = 128, K = 8, T = 2048, S = T * K;
        std::vector<int> cnt(E, S / E);
        std::vector<int> hits, misses;
        for (int e = 0; e < E; ++e) {
            // Interleave misses starting at e=0 so naive ascending order would stall immediately on e=0.
            if (e % 3 == 0) misses.push_back(e);
            else hits.push_back(e);
        }
        const std::size_t lg_bytes = (std::size_t(64) << 20) * sizeof(float);   // 256 MiB
        const std::size_t gu32_bytes = std::size_t(S) * 2 * F * sizeof(float);  // 144 MiB
        const auto plan = ik2::plan_prefill_moe(cnt.data(), hits, misses, nullptr, 8, true,
                                                C, F, S, lg_bytes, gu32_bytes);
        const int expected_miss_batches = (int(misses.size()) + 7) / 8;
        if (!plan.use_batch || int(plan.groups.size()) != 1 + expected_miss_batches) {
            std::fprintf(stderr, "staged batch plan mismatch: use_batch=%d groups=%zu expected=%d\n",
                         int(plan.use_batch), plan.groups.size(), 1 + expected_miss_batches);
            return 18;
        }
        if (plan.groups[0].kind != ik2::PrefillMoeGroup::Kind::kResidentHits ||
            plan.groups[0].wait_batch != -1 || plan.groups[0].exps != hits ||
            plan.groups[0].row_start != 0 || plan.groups[0].row_count != int(hits.size()) * (S / E)) {
            std::fprintf(stderr, "staged batch group 0 must be all resident hits\n");
            return 19;
        }
        int cursor = plan.groups[0].row_count;
        for (int b = 0; b < expected_miss_batches; ++b) {
            const auto& g = plan.groups[std::size_t(1 + b)];
            if (g.kind != ik2::PrefillMoeGroup::Kind::kMissBatch || g.wait_batch != b ||
                g.row_start != cursor || g.exps.empty() || g.exps.size() > 8) {
                std::fprintf(stderr, "staged miss batch %d invalid\n", b);
                return 20;
            }
            cursor += g.row_count;
        }
        if (cursor != S || int(plan.row_order.size()) != E) {
            std::fprintf(stderr, "staged batch plan row coverage mismatch: cursor=%d S=%d order=%zu\n",
                         cursor, S, plan.row_order.size());
            return 21;
        }

        // Tight gu32 buffer that fits max_group_rows (< S) still allows batching; even tighter disables it.
        const std::size_t tight_gu = std::size_t(plan.max_group_rows) * 2 * F * sizeof(float);
        const auto plan_tight = ik2::plan_prefill_moe(cnt.data(), hits, misses, nullptr, 8, true,
                                                      C, F, S, lg_bytes, tight_gu);
        const auto plan_small = ik2::plan_prefill_moe(cnt.data(), hits, misses, nullptr, 8, true,
                                                      C, F, S, lg_bytes, tight_gu - 4);
        if (!plan_tight.use_batch || plan_small.use_batch) {
            std::fprintf(stderr, "gu32 boundary gating failed: tight=%d small=%d\n",
                         int(plan_tight.use_batch), int(plan_small.use_batch));
            return 22;
        }
    }

    // plan_prefill_moe partial-cache with prefetch batches: resident hits -> ascending pf batches -> miss batches.
    {
        const int cnt[]{10, 20, 30, 40, 50, 60};
        const std::vector<int> hits{0, 1, 3, 4};
        const std::vector<int> misses{2, 5};
        const int pf_batch[]{-1, 2, -1, 0, -1, -1};
        const auto plan = ik2::plan_prefill_moe(cnt, hits, misses, pf_batch, 24, true,
                                                64, 32, 210, 1ULL << 20, 1ULL << 20);
        if (!plan.use_batch || plan.groups.size() != 4 ||
            plan.groups[0].kind != ik2::PrefillMoeGroup::Kind::kResidentHits ||
            plan.groups[0].exps != std::vector<int>{0, 4} ||
            plan.groups[1].kind != ik2::PrefillMoeGroup::Kind::kPrefetchHits ||
            plan.groups[1].wait_batch != 0 || plan.groups[1].exps != std::vector<int>{3} ||
            plan.groups[2].kind != ik2::PrefillMoeGroup::Kind::kPrefetchHits ||
            plan.groups[2].wait_batch != 2 || plan.groups[2].exps != std::vector<int>{1} ||
            plan.groups[3].kind != ik2::PrefillMoeGroup::Kind::kMissBatch ||
            plan.groups[3].wait_batch != 0 || plan.groups[3].exps != std::vector<int>{2, 5}) {
            std::fprintf(stderr, "partial-cache prefetch schedule mismatch\n");
            return 23;
        }
    }

    // sort_token_rows_by_expert: hits-first batched combine matches ascending-expert scatter-add bit-for-bit in FP32.
    {
        constexpr int T = 64, K = 8, E = 32, C = 16, S = T * K;
        std::vector<int> top(S);
        std::vector<float> w(S);
        std::vector<int> cnt(E, 0);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                // Deliberately unsorted picks mixing hits and misses per token.
                const int e = (t * 7 + (K - 1 - k) * 3 + 5) % E;
                top[t * K + k] = e;
                w[t * K + k] = 0.07f * float(k + 1) + 0.0013f * float(t % 11);
                ++cnt[e];
            }
        }
        std::vector<int> hits, misses;
        for (int e = 0; e < E; ++e) {
            if (!cnt[e]) continue;
            if (e % 2 == 0) misses.push_back(e);
            else hits.push_back(e);
        }
        const auto plan = ik2::plan_prefill_moe(cnt.data(), hits, misses, nullptr, 8, true,
                                                C, C, S, 1ULL << 20, 1ULL << 20);
        if (!plan.use_batch) return 24;

        auto expert_val = [](int e, int t, int c) {
            return std::sin(float(e * 13 + t * 5 + c * 3 + 1)) * (1.0f + 0.1f * float(e % 7));
        };

        // Reference: ascending expert index scatter-add into zeroed out_ref[T][C].
        std::vector<float> out_ref(std::size_t(T) * C, 0.0f);
        for (int e = 0; e < E; ++e) {
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    if (top[t * K + k] != e) continue;
                    const float wt = w[t * K + k];
                    for (int c = 0; c < C; ++c)
                        out_ref[std::size_t(t) * C + c] += wt * expert_val(e, t, c);
                }
            }
        }

        // Batched hits-first packing + sort_token_rows_by_expert + combine_prefill_groups simulation.
        std::vector<int> start(E, 0), fill(E, 0);
        int cursor = 0;
        for (int e : plan.row_order) {
            start[e] = fill[e] = cursor;
            cursor += cnt[e];
        }
        std::vector<int> gidx(S), inv(S);
        std::vector<float> wtr(S), sorted_out(std::size_t(S) * C, 0.0f);
        for (int i = 0; i < S; ++i) {
            const int e = top[i], row = fill[e]++;
            const int t = i / K;
            gidx[row] = t;
            inv[i] = row;
            wtr[row] = w[i];
            for (int c = 0; c < C; ++c)
                sorted_out[std::size_t(row) * C + c] = expert_val(e, t, c);
        }
        ik2::sort_token_rows_by_expert(top.data(), inv.data(), T, K);
        std::vector<float> out_batch(std::size_t(T) * C, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const int row = inv[t * K + k];
                    sum += wtr[row] * sorted_out[std::size_t(row) * C + c];
                }
                out_batch[std::size_t(t) * C + c] = sum;
            }
        }
        if (std::memcmp(out_ref.data(), out_batch.data(), out_ref.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "batched hits-first combine did not match ascending scatter-add bit-for-bit\n");
            return 25;
        }
    }

    std::puts("served expert table, profile warming, visit-weighted and pinned allocation, LFU, arena pool, elastic shrink, and prefill hits-first batch schedule passed");
}
