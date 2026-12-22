#include "ik2_served_policy.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <type_traits>

static_assert(std::is_trivially_copyable_v<ik2::ServedLayerVictims>,
              "ServedLayerVictims must be trivially copyable for cudaMemcpy");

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

    // Short-prompt GPU-served grouped MoE planner: Direct, SingleWave, MultiWave, Fallback, and wave simulation.
    {
        constexpr int E = 128;
        constexpr int K = 8;
        constexpr int kGroupMax = 8;
        constexpr std::size_t kSlotBytes = 16;
        constexpr std::size_t kStageStride = 32;  // padded stride >= slot_bytes
        constexpr int kStageRing = 3;

        std::vector<uint8_t> cold(std::size_t(E) * kSlotBytes);
        for (int e = 0; e < E; ++e) {
            for (std::size_t b = 0; b < kSlotBytes; ++b) {
                cold[std::size_t(e) * kSlotBytes + b] = uint8_t((e * 7 + int(b)) & 0xff);
            }
        }
        // Hot experts: multiples of 4 (32 hot experts in VRAM cache, 96 cold experts in host RAM).
        std::vector<int> hot_ids;
        for (int e = 0; e < E; e += 4) hot_ids.push_back(e);
        std::vector<uint8_t> cache(hot_ids.size() * kSlotBytes);
        for (std::size_t s = 0; s < hot_ids.size(); ++s) {
            const int e = hot_ids[s];
            for (std::size_t b = 0; b < kSlotBytes; ++b) {
                cache[s * kSlotBytes + b] = cold[std::size_t(e) * kSlotBytes + b];
            }
        }
        ik2::ServedHotPool pool;
        pool.init(int(hot_ids.size()), int(hot_ids.size()), E, hot_ids);
        std::vector<const uint8_t*> tab(E, nullptr);
        pool.write_table(tab.data(), E, cold.data(), cache.data(), kSlotBytes);

        auto in_cold = [&](const uint8_t* p) {
            return p >= cold.data() && p < cold.data() + cold.size();
        };

        auto verify_plan_execution = [&](const std::vector<int>& top, const ik2::ServedShortPlan& plan,
                                         const std::vector<const uint8_t*>& gb, const std::vector<int>& gn,
                                         const std::vector<int>& gtok, const std::vector<int>& grow,
                                         std::vector<uint8_t>& stage, int stage_slots) -> int {
            const int S = int(top.size());
            const int max_groups = E + S / kGroupMax;
            if (plan.total_groups > max_groups) return 101;
            if (plan.hit_groups < 0 || plan.hit_groups > plan.total_groups) return 102;

            // Every group pointer must reside in VRAM (never cold host RAM).
            for (int g = 0; g < plan.total_groups; ++g) {
                if (!gb[g] || in_cold(gb[g])) return 103;
                if (gn[g] <= 0 || gn[g] > kGroupMax) return 104;
            }

            std::vector<int> seen_slot(S, 0);
            std::vector<uint8_t> out_byte(S, 0);
            auto eval_groups = [&](int g0, int g1) -> int {
                for (int g = g0; g < g1; ++g) {
                    for (int j = 0; j < gn[g]; ++j) {
                        const int tok = gtok[std::size_t(g) * kGroupMax + j];
                        const int row = grow[std::size_t(g) * kGroupMax + j];
                        if (row < 0 || row >= S || tok != row / K) return 105;
                        ++seen_slot[row];
                        out_byte[row] = gb[g][0];
                    }
                }
                return 0;
            };

            if (int err = eval_groups(0, plan.hit_groups)) return err;

            int prev_g = plan.hit_groups;
            for (const auto& wv : plan.waves) {
                if (wv.group_begin != prev_g || wv.group_end <= wv.group_begin) return 106;
                if (wv.miss_begin >= wv.miss_end) return 107;
                if (wv.ring_slot < 0 || wv.ring_slot >= kStageRing) return 108;
                // Simulate copying this wave's cold experts into VRAM staging slots.
                for (int m = wv.miss_begin; m < wv.miss_end; ++m) {
                    const int e = plan.miss_experts[m];
                    const int slot = plan.miss_dst_slots[m];
                    if (slot < 0 || slot >= stage_slots) return 109;
                    if (plan.mode == ik2::ServedShortMode::MultiWave) {
                        if (slot < wv.ring_slot * plan.wave_cap || slot >= (wv.ring_slot + 1) * plan.wave_cap) {
                            return 110;
                        }
                    }
                    uint8_t* dst = stage.data() + std::size_t(slot) * kStageStride;
                    for (std::size_t b = 0; b < kSlotBytes; ++b) {
                        dst[b] = cold[std::size_t(e) * kSlotBytes + b];
                    }
                }
                if (int err = eval_groups(wv.group_begin, wv.group_end)) return err;
                prev_g = wv.group_end;
            }
            if (prev_g != plan.total_groups) return 111;

            for (int i = 0; i < S; ++i) {
                if (seen_slot[i] != 1) return 112;
                if (out_byte[i] != cold[std::size_t(top[i]) * kSlotBytes]) return 113;
            }
            return 0;
        };

        // 1. All-hit prompt (n_miss == 0): Direct mode even with stage_base == nullptr.
        {
            std::vector<int> top;
            for (int t = 0; t < 4; ++t)
                for (int k = 0; k < K; ++k) top.push_back(((t + k) % 32) * 4);
            const int max_g = E + int(top.size()) / kGroupMax;
            std::vector<const uint8_t*> gb(max_g, nullptr);
            std::vector<int> gn(max_g, 0), gtok(max_g * kGroupMax, -1), grow(max_g * kGroupMax, -1);
            std::vector<uint8_t> empty_stage;
            const auto plan = ik2::plan_served_short_groups(
                top.data(), int(top.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                nullptr, 0, 0, kStageRing, false, gb.data(), gn.data(), gtok.data(), grow.data());
            if (plan.mode != ik2::ServedShortMode::Direct || plan.miss_expert_count != 0 || !plan.waves.empty() ||
                plan.hit_groups != plan.total_groups) {
                std::fprintf(stderr, "short-prompt Direct plan failed\n");
                return 15;
            }
            if (int err = verify_plan_execution(top, plan, gb, gn, gtok, grow, empty_stage, 0)) {
                std::fprintf(stderr, "short-prompt Direct verify failed (%d)\n", err);
                return 16;
            }
        }

        // 2. T == 1 off-graph with hits + misses: SingleWave stages cold picks into VRAM.
        {
            std::vector<int> top = {0, 1, 4, 5, 8, 9, 13, 17};  // 3 hot, 5 cold
            const int stage_slots = 24;
            std::vector<uint8_t> stage(std::size_t(stage_slots) * kStageStride, 0);
            const int max_g = E + int(top.size()) / kGroupMax;
            std::vector<const uint8_t*> gb(max_g, nullptr);
            std::vector<int> gn(max_g, 0), gtok(max_g * kGroupMax, -1), grow(max_g * kGroupMax, -1);
            const auto plan = ik2::plan_served_short_groups(
                top.data(), int(top.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                stage.data(), kStageStride, stage_slots, kStageRing, false,
                gb.data(), gn.data(), gtok.data(), grow.data());
            if (plan.mode != ik2::ServedShortMode::SingleWave || plan.hit_experts != 3 || plan.miss_expert_count != 5 ||
                plan.hit_groups != 3 || plan.total_groups != 8 || plan.waves.size() != 1) {
                std::fprintf(stderr, "T==1 off-graph SingleWave plan failed\n");
                return 17;
            }
            if (int err = verify_plan_execution(top, plan, gb, gn, gtok, grow, stage, stage_slots)) {
                std::fprintf(stderr, "T==1 off-graph SingleWave verify failed (%d)\n", err);
                return 18;
            }
        }

        // 3. SingleWave with cold expert picked > kGroupMax times (multi-group per expert) + LoRA enabled.
        {
            std::vector<int> top;
            for (int t = 0; t < 18; ++t) {
                top.push_back(1);           // cold expert 1 picked 18 times -> 3 groups (8, 8, 2), copied once
                top.push_back(0);           // hot expert 0 picked 18 times -> 3 hit groups
                for (int k = 2; k < K; ++k) top.push_back((t * 3 + k) % 32);
            }
            const int stage_slots = 24;  // <= 24 cold experts in [0..31]
            std::vector<uint8_t> stage(std::size_t(stage_slots) * kStageStride, 0);
            const int max_g = E + int(top.size()) / kGroupMax;
            std::vector<const uint8_t*> gb(max_g, nullptr);
            std::vector<int> gn(max_g, 0), gtok(max_g * kGroupMax, -1), grow(max_g * kGroupMax, -1);
            const auto plan = ik2::plan_served_short_groups(
                top.data(), int(top.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                stage.data(), kStageStride, stage_slots, kStageRing, /*has_lora=*/true,
                gb.data(), gn.data(), gtok.data(), grow.data());
            if (plan.mode != ik2::ServedShortMode::SingleWave || plan.miss_expert_count != 24 ||
                plan.waves.size() != 1) {
                std::fprintf(stderr, "SingleWave boundary + LoRA failed (mode=%d, miss=%d)\n",
                             int(plan.mode), plan.miss_expert_count);
                return 19;
            }
            if (int err = verify_plan_execution(top, plan, gb, gn, gtok, grow, stage, stage_slots)) {
                std::fprintf(stderr, "SingleWave boundary verify failed (%d)\n", err);
                return 20;
            }
        }

        // 4. MultiWave when n_miss > stage_slots (!has_lora): test both 24-slot and 56-slot (arena) pools,
        //    including cold experts with > kGroupMax occurrences staying inside a single wave.
        for (int stage_slots : {24, 56}) {
            std::vector<int> top;
            // 64 tokens * 8 picks = 512 slots; touches all 128 experts (32 hot, 96 cold) + heavy cold expert 3.
            for (int t = 0; t < 64; ++t) {
                top.push_back(3);  // cold expert 3 picked 64 times -> 8 groups in one wave, staged once!
                for (int k = 1; k < K; ++k) top.push_back((t * 7 + k * 13) % E);
            }
            std::vector<uint8_t> stage(std::size_t(stage_slots) * kStageStride, 0);
            const int max_g = E + int(top.size()) / kGroupMax;
            std::vector<const uint8_t*> gb(max_g, nullptr);
            std::vector<int> gn(max_g, 0), gtok(max_g * kGroupMax, -1), grow(max_g * kGroupMax, -1);
            const auto plan = ik2::plan_served_short_groups(
                top.data(), int(top.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                stage.data(), kStageStride, stage_slots, kStageRing, false,
                gb.data(), gn.data(), gtok.data(), grow.data());
            const int expected_cap = stage_slots / kStageRing;
            const int expected_waves = (plan.miss_expert_count + expected_cap - 1) / expected_cap;
            if (plan.mode != ik2::ServedShortMode::MultiWave || plan.wave_cap != expected_cap ||
                int(plan.waves.size()) != expected_waves || plan.miss_expert_count <= stage_slots) {
                std::fprintf(stderr, "MultiWave (%d slots) plan failed (mode=%d, cap=%d, waves=%zu, miss=%d)\n",
                             stage_slots, int(plan.mode), plan.wave_cap, plan.waves.size(), plan.miss_expert_count);
                return 21;
            }
            // Verify cold expert 3 (first miss) appears once in miss_experts and all 8 of its groups are in wave 0.
            if (plan.miss_experts[0] != 3) return 22;
            const uint8_t* exp3_ptr = stage.data() + std::size_t(plan.miss_dst_slots[0]) * kStageStride;
            int exp3_groups = 0;
            for (int g = plan.waves[0].group_begin; g < plan.waves[0].group_end; ++g) {
                if (gb[g] == exp3_ptr) ++exp3_groups;
            }
            if (exp3_groups < 8) return 23;
            if (int err = verify_plan_execution(top, plan, gb, gn, gtok, grow, stage, stage_slots)) {
                std::fprintf(stderr, "MultiWave (%d slots) verify failed (%d)\n", stage_slots, err);
                return 24;
            }
        }

        // 5. Fallback cases: (a) no staging buffer (IK2_SERVED_STAGE=0), (b) LoRA with n_miss > stage_slots,
        //    (c) all-miss SingleWave (hit_groups == 0).
        {
            std::vector<int> top;
            for (int t = 0; t < 10; ++t)
                for (int k = 0; k < K; ++k) top.push_back((t * 8 + k) % E);
            const int max_g = E + int(top.size()) / kGroupMax;
            std::vector<const uint8_t*> gb(max_g, nullptr);
            std::vector<int> gn(max_g, -1), gtok(max_g * kGroupMax, -1), grow(max_g * kGroupMax, -1);

            // (a) stage_base == nullptr -> Fallback, tables untouched.
            const auto fb_no_stage = ik2::plan_served_short_groups(
                top.data(), int(top.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                nullptr, 0, 0, kStageRing, false, gb.data(), gn.data(), gtok.data(), grow.data());
            if (fb_no_stage.mode != ik2::ServedShortMode::Fallback || gb[0] != nullptr || gn[0] != -1) {
                std::fprintf(stderr, "Fallback (no stage) failed\n");
                return 25;
            }

            // (b) has_lora == true with n_miss > stage_slots -> Fallback.
            std::vector<uint8_t> stage(24 * kStageStride, 0);
            const auto fb_lora = ik2::plan_served_short_groups(
                top.data(), int(top.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                stage.data(), kStageStride, 24, kStageRing, /*has_lora=*/true,
                gb.data(), gn.data(), gtok.data(), grow.data());
            if (fb_lora.mode != ik2::ServedShortMode::Fallback || gb[0] != nullptr || gn[0] != -1) {
                std::fprintf(stderr, "Fallback (LoRA overflow) failed\n");
                return 26;
            }

            // (c) All misses (0 hits): hit_groups == 0, wave 0 begins at 0.
            std::vector<int> all_cold = {1, 2, 3, 5, 6, 7, 9, 10};
            const auto all_miss = ik2::plan_served_short_groups(
                all_cold.data(), int(all_cold.size()), K, E, kGroupMax, tab.data(), cold.data(), kSlotBytes,
                stage.data(), kStageStride, 24, kStageRing, false,
                gb.data(), gn.data(), gtok.data(), grow.data());
            if (all_miss.mode != ik2::ServedShortMode::SingleWave || all_miss.hit_experts != 0 ||
                all_miss.hit_groups != 0 || all_miss.waves.size() != 1 || all_miss.waves[0].group_begin != 0) {
                std::fprintf(stderr, "All-miss SingleWave failed\n");
                return 27;
            }
            if (int err = verify_plan_execution(all_cold, all_miss, gb, gn, gtok, grow, stage, 24)) {
                std::fprintf(stderr, "All-miss verify failed (%d)\n", err);
                return 28;
            }
        }
    }

    // Direct fetch-admission slot encoding round-trip and disjointness from arena/scratch values.
    {
        if (ik2::is_served_direct_slot(-1) || ik2::is_served_direct_slot(0) || ik2::is_served_direct_slot(47)) {
            return 15;
        }
        for (int s = 0; s < 256; ++s) {
            const int enc = ik2::encode_served_direct_slot(s);
            if (!ik2::is_served_direct_slot(enc) || ik2::decode_served_direct_slot(enc) != s) return 16;
        }
    }

    // Direct fetch-admission: no same-visit collisions, active-victim protection (overlap-safe),
    // pruned-miss exclusion, and margin enforcement.
    {
        ik2::ServedHotPool pool;
        pool.init(4, 4, 16, {0, 1, 2, 3});
        // Resident scores: e0=0.2 (coldest), e1=0.5, e2=1.0, e3=3.5.
        // Miss candidates: e10=2.5 (cand=3.4), e11=0.8 (cand=1.768), e12=0.0 (cand=1.0), e13=3.0 (pruned).
        float sc[16]{};
        sc[0] = 0.2f;
        sc[1] = 0.5f;
        sc[2] = 1.0f;
        sc[3] = 3.5f;
        sc[10] = 2.5f;
        sc[11] = 0.8f;
        sc[12] = 0.0f;
        sc[13] = 3.0f;

        const auto victims = pool.build_victims(sc, 8);
        if (victims.active_slots != 4 || victims.count != 4) return 17;
        // Order must be ascending by score: s0(e0), s1(e1), s2(e2), s3(e3).
        if (victims.slot[0] != 0 || victims.expert[0] != 0 || victims.slot[1] != 1 || victims.expert[1] != 1 ||
            victims.slot[2] != 2 || victims.expert[2] != 2 || victims.slot[3] != 3 || victims.expert[3] != 3) {
            return 18;
        }

        // Visit picks: e0 (HIT — coldest resident, MUST be protected!), e12 (miss, low), e10 (miss, hot),
        // e13 (miss, pruned -> keep=false), e11 (miss, medium).
        const int exp_id[5] = {0, 12, 10, 13, 11};
        const bool is_miss[5] = {false, true, true, true, true};
        const bool keep[5] = {true, true, true, false, true};
        uint32_t used_mask = 0u;
        int dslot[5]{}, evict[5]{};
        ik2::plan_served_direct_admissions(5, 16, exp_id, is_miss, keep, &victims, sc, &used_mask,
                                           0.96f, 4.0f, 0.0f, dslot, evict);

        // e0 is hit -> protected (cannot be evicted).
        // Hottest kept miss e10 (cand=3.40) -> takes coldest unrouted victim s1(e1, vic=0.48).
        // Next kept miss e11 (cand=1.768) -> takes next victim s2(e2, vic=0.96).
        // Next kept miss e12 (cand=1.00) vs s3(e3, vic=3.36) -> rejected (dslot = -1).
        // Pruned miss e13 -> rejected (dslot = -1).
        if (dslot[0] != -1 || dslot[1] != -1 || dslot[2] != 1 || evict[2] != 1 ||
            dslot[3] != -1 || dslot[4] != 2 || evict[4] != 2) {
            std::fprintf(stderr, "direct admission mismatch: slots=[%d,%d,%d,%d,%d] evicts=[%d,%d,%d,%d,%d]\n",
                         dslot[0], dslot[1], dslot[2], dslot[3], dslot[4],
                         evict[0], evict[1], evict[2], evict[3], evict[4]);
            return 19;
        }
        // Verify positive margin blocks e11 (1.768 < 0.96 + 1.0) while still admitting e10 (3.40 >= 0.48 + 1.0).
        uint32_t used_margin = 0u;
        ik2::plan_served_direct_admissions(5, 16, exp_id, is_miss, keep, &victims, sc, &used_margin,
                                           0.96f, 4.0f, 1.0f, dslot, evict);
        if (dslot[2] != 1 || dslot[4] != -1 || dslot[1] != -1) {
            std::fprintf(stderr, "direct margin enforcement failed: [%d, %d, %d]\n", dslot[2], dslot[4], dslot[1]);
            return 20;
        }
    }

    // 3-pass looped core invariant: a slot claimed or hit in Pass 0 cannot be evicted in Pass 1/2,
    // an admitted miss in Pass 0 becomes an immediate hit in Pass 1, and an evicted expert in Pass 0
    // misses cleanly in Pass 1 with exact host-GPU parity after finish.
    {
        constexpr int E = 16;
        ik2::ServedHotPool pool;
        pool.init(4, 4, E, {0, 1, 2, 3});
        float sc[E]{};
        sc[0] = 0.1f;
        sc[1] = 0.2f;
        sc[2] = 0.3f;
        sc[3] = 0.4f;
        sc[8] = 2.0f;
        sc[9] = 1.5f;
        sc[10] = 1.2f;

        uint8_t cold[E]{}, cache[4]{};
        const uint8_t* tab[E]{};
        pool.write_table(tab, E, cold, cache, 1);
        const auto victims = pool.build_victims(sc, 16);
        uint32_t used_mask = 0u;

        // Pass 0: picks [0 (hit, coldest victim!), 8 (miss, hot)].
        // e0 must be protected across ALL passes; e8 claims slot 1 (evicting e1).
        {
            const int picks[2] = {0, 8};
            bool is_miss[2] = {tab[0] == cold + 0, tab[8] == cold + 8};
            const bool keep[2] = {true, true};
            int dslot[2]{}, evict[2]{};
            ik2::plan_served_direct_admissions(2, E, picks, is_miss, keep, &victims, sc, &used_mask,
                                               0.96f, 4.0f, 0.0f, dslot, evict);
            if (dslot[0] != -1 || dslot[1] != 1 || evict[1] != 1) return 21;
            tab[evict[1]] = cold + evict[1];
            tab[8] = cache + dslot[1];
            if (!pool.apply_direct_admission(8, dslot[1])) return 22;
        }

        // Pass 1: picks [8 (now HIT!), 1 (evicted in Pass 0 -> MISS!)].
        // Pass 1 MUST NOT touch slot 0 (e0 was hit in Pass 0!) or slot 1 (claimed in Pass 0!).
        // e1 (cand = 0.96*0.2 + 1.0 = 1.192) beats slot 2 (e2, vic = 0.288) -> takes slot 2!
        {
            const int picks[2] = {8, 1};
            bool is_miss[2] = {tab[8] == cold + 8, tab[1] == cold + 1};
            if (is_miss[0] || !is_miss[1]) return 23;
            const bool keep[2] = {true, true};
            int dslot[2]{}, evict[2]{};
            ik2::plan_served_direct_admissions(2, E, picks, is_miss, keep, &victims, sc, &used_mask,
                                               0.96f, 4.0f, 0.0f, dslot, evict);
            if (dslot[0] != -1 || dslot[1] != 2 || evict[1] != 2) {
                std::fprintf(stderr, "pass-1 core direct admission failed: slot=%d evict=%d\n", dslot[1], evict[1]);
                return 24;
            }
            tab[evict[1]] = cold + evict[1];
            tab[1] = cache + dslot[1];
            if (!pool.apply_direct_admission(1, dslot[1])) return 25;
        }

        // Pass 2: picks [9 (miss, hot), 10 (miss, hot)].
        // Only slot 3 (e3) remains unclaimed! So e9 gets slot 3 and e10 falls back to arena/scratch (-1).
        {
            const int picks[2] = {9, 10};
            bool is_miss[2] = {tab[9] == cold + 9, tab[10] == cold + 10};
            const bool keep[2] = {true, true};
            int dslot[2]{}, evict[2]{};
            ik2::plan_served_direct_admissions(2, E, picks, is_miss, keep, &victims, sc, &used_mask,
                                               0.96f, 4.0f, 0.0f, dslot, evict);
            if (dslot[0] != 3 || evict[0] != 3 || dslot[1] != -1) {
                std::fprintf(stderr, "pass-2 core direct admission failed: [%d,%d]\n", dslot[0], dslot[1]);
                return 26;
            }
            tab[evict[0]] = cold + evict[0];
            tab[9] = cache + dslot[0];
            if (!pool.apply_direct_admission(9, dslot[0])) return 27;
        }

        // Verify host table matches GPU table 100% (owner: s0=0, s1=8, s2=1, s3=9).
        const uint8_t* host_tab[E]{};
        pool.write_table(host_tab, E, cold, cache, 1);
        for (int e = 0; e < E; ++e) {
            if (host_tab[e] != tab[e]) {
                std::fprintf(stderr, "host-GPU table mismatch at expert %d\n", e);
                return 50;
            }
        }
    }

    // Multi-token decay matches repeated single-token decay.
    {
        const uint64_t counts[]{100, 50, 25, 0};
        ik2::ServedScores a, b;
        a.init(1, 4, counts);
        b.init(1, 4, counts);
        for (int t = 0; t < 5; ++t) a.next_token();
        b.next_tokens(5);
        for (int e = 0; e < 4; ++e) {
            if (std::fabs(a.layer(0)[e] - b.layer(0)[e]) > 1e-5f) {
                std::fprintf(stderr, "next_tokens mismatch at %d: %f vs %f\n", e, a.layer(0)[e], b.layer(0)[e]);
                return 30;
            }
        }
    }

    // Non-arena ServedSlots block-verify reserve fills: deduplicate, skip already-resident, respect reserve cap,
    // and only promote experts that beat the coldest resident slots.
    {
        ik2::ServedSlots slots(5, 2, {0, 1, 2});   // 3 hot slots [0,1,2], 2 reserve slots [3,4]
        float scores[]{5.f, 1.f, 8.f, 4.f, 9.f, 0.5f, 6.f};
        auto fills = slots.plan_reserve_fills({{0, -1}, {5, -1}, {4, -1}, {6, -1}, {4, -1}, {3, -1}}, scores);
        if (fills.size() != 2 || fills[0].first != 3 || fills[0].second != 4 ||
            fills[1].first != 4 || fills[1].second != 6) {
            std::fprintf(stderr, "plan_reserve_fills mismatch (n=%zu)\n", fills.size());
            return 31;
        }
        for (const auto& [slot, e] : fills) slots.owner[slot] = e;
        slots.refill(scores);
        bool has2 = false, has4 = false, has6 = false;
        int resident_count = 0;
        for (int e : slots.owner) {
            if (e >= 0) ++resident_count;
            if (e == 2) has2 = true;
            if (e == 4) has4 = true;
            if (e == 6) has6 = true;
        }
        if (resident_count != 3 || !has2 || !has4 || !has6 || slots.reserve.size() != 2) {
            std::fprintf(stderr, "plan_reserve_fills + refill state mismatch\n");
            return 32;
        }
        auto cold_only = slots.plan_reserve_fills({{5, -1}, {1, -1}}, scores);
        if (!cold_only.empty()) {
            std::fprintf(stderr, "expected no reserve fills for colder misses (got %zu)\n", cold_only.size());
            return 33;
        }
    }

    // Per-visit VRAM staging capacity and verify-block width policy for GPU-served decode.
    {
        constexpr std::size_t kLg256MiB = 256ULL << 20;
        const std::vector<std::size_t> nvfp4_layers(24, 4478976);
        if (ik2::served_aligned_slot_bytes(4478976) != 4478976 || ik2::served_aligned_slot_bytes(1) != 256) return 34;
        if (ik2::served_block_stage_capacity(kLg256MiB, 4478976, 8) != 67) return 35;
        if (ik2::served_max_block_tokens(nvfp4_layers, 128, 8, kLg256MiB, 8, 8) != 8) return 36;
        if (ik2::served_max_block_tokens(nvfp4_layers, 128, 8, kLg256MiB, 0, 8) != 7) return 37;

        const std::vector<std::size_t> mixed_layers = {4478976, 8460288, 4478976};
        const int max_q8 = ik2::served_max_block_tokens(mixed_layers, 128, 8, kLg256MiB, 8, 8);
        if (max_q8 != 4) {
            std::fprintf(stderr, "expected Q8 max block tokens 4, got %d\n", max_q8);
            return 38;
        }
        const auto clamped = ik2::plan_served_block(max_q8, /*batch_width=*/1, /*requested_wmax=*/5);
        if (!clamped.allow_batch || !clamped.allow_block || clamped.clamped_wmax != 4 || !clamped.wmax_clamped) return 39;

        const auto unclamped = ik2::plan_served_block(8, /*batch_width=*/1, /*requested_wmax=*/5);
        if (!unclamped.allow_batch || !unclamped.allow_block || unclamped.clamped_wmax != 5 || unclamped.wmax_clamped) return 40;

        const auto batched = ik2::plan_served_block(8, /*batch_width=*/2, /*requested_wmax=*/7);
        if (batched.allow_batch || batched.allow_block || batched.clamped_wmax != 1) return 41;

        const std::vector<std::size_t> huge_layers = {64ULL << 20};
        const int max_huge = ik2::served_max_block_tokens(huge_layers, 128, 8, kLg256MiB, 8, 8);
        if (max_huge != 1) return 42;
        const auto disabled = ik2::plan_served_block(max_huge, /*batch_width=*/1, /*requested_wmax=*/5);
        if (!disabled.allow_batch || disabled.allow_block || disabled.clamped_wmax != 1 || !disabled.wmax_clamped) return 43;

        if (ik2::served_max_block_tokens({1024 * 1024}, 32, 8, kLg256MiB, 0, 8) != 8) return 44;

        if (!ik2::served_allow_spec_at_pos(false, 4096, ik2::kServedDefaultSpecMaxCtx)) return 45;
        if (!ik2::served_allow_spec_at_pos(true, 2047, ik2::kServedDefaultSpecMaxCtx)) return 46;
        if (ik2::served_allow_spec_at_pos(true, 2048, ik2::kServedDefaultSpecMaxCtx)) return 47;
        if (!ik2::served_allow_spec_at_pos(true, 16384, 0)) return 48;
    }

    // VMM shrink_hot_vram / grow_hot_vram compatibility: victims stay strictly in [0, active),
    // out-of-range slots are rejected defensively, and grown empty slots are filled with 0 evictions.
    {
        constexpr int E = 12;
        ik2::ServedHotPool pool;
        pool.init(6, 6, E, {0, 1, 2, 3, 4, 5});
        float sc[E]{};
        for (int e = 0; e < 6; ++e) sc[e] = 0.5f * float(e + 1);
        sc[8] = 3.5f;
        sc[9] = 3.0f;

        // Shrink active from 6 down to 3.
        pool.shrink_to(3, sc);
        auto victims = pool.build_victims(sc, 16);
        if (victims.active_slots != 3 || victims.count != 3) return 29;
        for (int i = 0; i < victims.count; ++i) {
            if (victims.slot[i] < 0 || victims.slot[i] >= 3) return 30;
        }

        // Defensive check: inject an out-of-range slot >= active_slots; planner MUST ignore it.
        ik2::ServedLayerVictims poisoned = victims;
        poisoned.slot[0] = 5;   // unmapped VMM slot (>= active_slots=3)
        const int picks[1] = {8};
        const bool is_miss[1] = {true};
        const bool keep[1] = {true};
        uint32_t used_mask = 0u;
        int dslot[1]{}, evict[1]{};
        ik2::plan_served_direct_admissions(1, E, picks, is_miss, keep, &poisoned, sc, &used_mask,
                                           0.96f, 4.0f, 0.0f, dslot, evict);
        if (dslot[0] < 0 || dslot[0] >= 3) {
            std::fprintf(stderr, "VMM active_slots guard failed: chose slot %d (active=3)\n", dslot[0]);
            return 31;
        }
        if (pool.apply_direct_admission(8, 5)) return 32;   // out-of-active must be rejected

        // Grow active from 3 up to 5 -> slots 3 and 4 are empty and must be listed first with expert == -1.
        pool.grow_to(5);
        victims = pool.build_victims(sc, 16);
        if (victims.active_slots != 5 || victims.count != 5) return 33;
        if (victims.expert[0] != -1 || victims.slot[0] != 3 || victims.expert[1] != -1 || victims.slot[1] != 4) {
            return 34;
        }
        const int picks2[2] = {8, 9};
        const bool is_miss2[2] = {true, true};
        const bool keep2[2] = {true, true};
        used_mask = 0u;
        int dslot2[2]{}, evict2[2]{};
        ik2::plan_served_direct_admissions(2, E, picks2, is_miss2, keep2, &victims, sc, &used_mask,
                                           0.96f, 4.0f, 0.0f, dslot2, evict2);
        if (dslot2[0] != 3 || evict2[0] != -1 || dslot2[1] != 4 || evict2[1] != -1) {
            std::fprintf(stderr, "grown empty-slot direct admission failed: [%d/%d, %d/%d]\n",
                         dslot2[0], evict2[0], dslot2[1], evict2[1]);
            return 35;
        }
    }

    // End-to-end Zipf + topic-shift simulation (1 looped 3-pass core layer + 1 outer layer, E=128, K=8):
    // verifies zero overlap races, zero slot collisions, exact host-GPU parity, elimination of
    // D2D/H2D promotion copies via direct_promos, and hit-rate behavior across a topic shift.
    {
        constexpr int E = 128;
        constexpr int K = 8;
        constexpr int n_layers = 2;   // l=0: 3-pass core; l=1: 1-pass outer
        constexpr int n_tokens = 360;
        const int visits_per_layer[n_layers] = {3, 1};
        const int hot_cap[n_layers] = {28, 20};
        constexpr int arena_cap = 8;   // tight shared arena to also stress overflow & cross-pass reuse

        // Generate a deterministic Zipf trace with a sharp topic shift at token 180.
        std::mt19937 rng(20261216u);
        std::vector<double> w_a(E), w_b(E);
        for (int r = 0; r < E; ++r) {
            const double p = 1.0 / std::pow(double(r + 1), 1.15);
            w_a[r] = p;
            w_b[(r + 48) % E] = p;
        }
        std::discrete_distribution<int> dist_a(w_a.begin(), w_a.end());
        std::discrete_distribution<int> dist_b(w_b.begin(), w_b.end());

        struct VisitTrace {
            int layer;
            int pass;
            int picks[K];
        };
        std::vector<std::vector<VisitTrace>> trace(n_tokens);
        for (int t = 0; t < n_tokens; ++t) {
            auto& dist = (t < n_tokens / 2) ? dist_a : dist_b;
            // Core layer (3 passes with strong intra-token reuse across passes, as in looped Inkling).
            int core_base[K];
            for (int k = 0; k < K; ++k) {
                int e = 0;
                do {
                    e = dist(rng);
                } while (std::find(core_base, core_base + k, e) != core_base + k);
                core_base[k] = e;
            }
            for (int p = 0; p < 3; ++p) {
                VisitTrace vt{0, p, {}};
                for (int k = 0; k < K; ++k) {
                    int e = core_base[k];
                    if (p > 0 && (rng() % 100) < 35) {
                        do {
                            e = dist(rng);
                        } while (std::find(vt.picks, vt.picks + k, e) != vt.picks + k);
                    } else if (std::find(vt.picks, vt.picks + k, e) != vt.picks + k) {
                        do {
                            e = dist(rng);
                        } while (std::find(vt.picks, vt.picks + k, e) != vt.picks + k);
                    }
                    vt.picks[k] = e;
                }
                trace[t].push_back(vt);
            }
            // Outer layer (1 pass).
            VisitTrace ovt{1, 0, {}};
            for (int k = 0; k < K; ++k) {
                int e = 0;
                do {
                    e = dist(rng);
                } while (std::find(ovt.picks, ovt.picks + k, e) != ovt.picks + k);
                ovt.picks[k] = e;
            }
            trace[t].push_back(ovt);
        }

        struct SimResult {
            uint64_t hits = 0, misses = 0, direct_promos = 0, d2d_promos = 0, h2d_promos = 0, arena_used = 0;
            uint64_t outer_h2d_promos = 0;
        };

        auto run_sim = [&](bool direct_fetch) -> SimResult {
            SimResult res{};
            ik2::ServedScores sc;
            sc.init(n_layers, E, nullptr);
            ik2::ServedHotPool pools[n_layers];
            uint8_t cold[n_layers][E]{};
            uint8_t cache[n_layers][64]{};
            uint8_t arena[arena_cap]{};
            uint8_t scratch[K]{};
            const uint8_t* tab[n_layers][E]{};
            ik2::ServedLayerVictims victims[n_layers]{};
            float pre_scores[n_layers][E]{};

            for (int l = 0; l < n_layers; ++l) {
                for (int e = 0; e < E; ++e) cold[l][e] = uint8_t(e);
                pools[l].init(hot_cap[l], hot_cap[l], E);
                for (int s = 0; s < pools[l].active; ++s) {
                    if (pools[l].owner[s] >= 0) cache[l][s] = cold[l][pools[l].owner[s]];
                }
                pools[l].write_table(tab[l], E, cold[l], cache[l], 1);
                std::copy(sc.layer(l), sc.layer(l) + E, pre_scores[l]);
                victims[l] = pools[l].build_victims(pre_scores[l], std::min(ik2::kServedMaxVictims,
                                                                            std::max(2 * K, visits_per_layer[l] * K)));
            }

            for (int t = 0; t < n_tokens; ++t) {
                int arena_next = 0;
                uint32_t direct_used[n_layers] = {};
                std::vector<std::pair<int, int>> miss_list[n_layers];
                std::vector<std::pair<int, int>> direct_log[n_layers];
                bool dirty[n_layers] = {};

                for (const auto& vt : trace[t]) {
                    const int l = vt.layer;
                    const bool can_reuse = (l == 0 && vt.pass < 2);
                    bool is_miss[K]{};
                    bool keep[K]{};
                    for (int k = 0; k < K; ++k) {
                        is_miss[k] = (tab[l][vt.picks[k]] == cold[l] + vt.picks[k]);
                        keep[k] = true;
                    }
                    int dslot[K]{}, evict[K]{};
                    if (direct_fetch) {
                        ik2::plan_served_direct_admissions(K, E, vt.picks, is_miss, keep, &victims[l],
                                                           pre_scores[l], &direct_used[l],
                                                           sc.decay, sc.cap, 0.0f, dslot, evict);
                    } else {
                        for (int k = 0; k < K; ++k) dslot[k] = evict[k] = -1;
                    }

                    const uint8_t* hit_blob[K]{};
                    const uint8_t* all_blob[K]{};
                    uint8_t* dst_ptrs[K]{};
                    std::set<const uint8_t*> hit_ptrs;
                    std::set<uint8_t*> write_ptrs;

                    for (int k = 0; k < K; ++k) {
                        const int e = vt.picks[k];
                        if (!is_miss[k]) {
                            ++res.hits;
                            hit_blob[k] = tab[l][e];
                            all_blob[k] = tab[l][e];
                            hit_ptrs.insert(hit_blob[k]);
                        } else {
                            ++res.misses;
                            dirty[l] = true;
                            if (dslot[k] >= 0) {
                                uint8_t* dst = cache[l] + dslot[k];
                                if (evict[k] >= 0) tab[l][evict[k]] = cold[l] + evict[k];
                                tab[l][e] = dst;
                                dst_ptrs[k] = dst;
                                all_blob[k] = dst;
                                direct_log[l].push_back({e, dslot[k]});
                                ++res.direct_promos;
                            } else {
                                int aslot = -1;
                                uint8_t* dst = nullptr;
                                if (can_reuse && arena_next < arena_cap) {
                                    aslot = arena_next++;
                                    dst = arena + aslot;
                                    tab[l][e] = dst;
                                    ++res.arena_used;
                                } else {
                                    dst = scratch + k;
                                }
                                dst_ptrs[k] = dst;
                                all_blob[k] = dst;
                                miss_list[l].push_back({e, aslot});
                            }
                            if (!write_ptrs.insert(dst_ptrs[k]).second) {
                                std::fprintf(stderr, "sim destination collision at token %d layer %d\n", t, l);
                                std::exit(37);
                            }
                        }
                    }
                    // Overlap race-freedom invariant: NO dst_ptr may overlap ANY hit_blob pointer!
                    for (uint8_t* wp : write_ptrs) {
                        if (hit_ptrs.count(wp)) {
                            std::fprintf(stderr, "sim overlap data race at token %d layer %d\n", t, l);
                            std::exit(38);
                        }
                    }
                    // Simulate overlapped copy_served_records_arena on side stream, then verify
                    // bit-exact expert payload for every pick (hits and misses alike).
                    for (int k = 0; k < K; ++k) {
                        if (dst_ptrs[k]) *dst_ptrs[k] = cold[l][vt.picks[k]];
                    }
                    for (int k = 0; k < K; ++k) {
                        if (*all_blob[k] != uint8_t(vt.picks[k])) {
                            std::fprintf(stderr, "sim payload mismatch at token %d layer %d pass %d k %d: got %u want %d\n",
                                         t, l, vt.pass, k, unsigned(*all_blob[k]), vt.picks[k]);
                            std::exit(42);
                        }
                    }
                }

                // End-of-token finish (matches served.finish() order).
                sc.next_token();
                for (const auto& vt : trace[t]) {
                    for (int k = 0; k < K; ++k) sc.pick(vt.layer, vt.picks[k]);
                }
                for (int l = 0; l < n_layers; ++l) {
                    for (const auto& [e, hslot] : direct_log[l]) {
                        if (!pools[l].apply_direct_admission(e, hslot)) {
                            std::fprintf(stderr, "sim apply_direct_admission failed\n");
                            std::exit(36);
                        }
                    }
                    if (dirty[l]) {
                        const auto promos = pools[l].plan_promotions(miss_list[l], sc.layer(l));
                        for (const auto& pr : promos) {
                            if (pr.arena_slot >= 0) {
                                cache[l][pr.slot] = arena[pr.arena_slot];
                                ++res.d2d_promos;
                            } else {
                                cache[l][pr.slot] = cold[l][pr.expert];
                                ++res.h2d_promos;
                                if (l == 1) ++res.outer_h2d_promos;
                            }
                        }
                        pools[l].write_table(tab[l], E, cold[l], cache[l], 1);
                    }
                    // Verify strict bijection and payload invariant on host pool + GPU cache.
                    for (int s = 0; s < pools[l].active; ++s) {
                        const int e = pools[l].owner[s];
                        if (e >= 0 && (pools[l].slot_of[e] != s || cache[l][s] != uint8_t(e))) std::exit(39);
                    }
                    for (int e = 0; e < E; ++e) {
                        const int s = pools[l].slot_of[e];
                        if (s >= 0 && (s >= pools[l].active || pools[l].owner[s] != e)) std::exit(40);
                    }
                    if (direct_fetch) {
                        std::copy(sc.layer(l), sc.layer(l) + E, pre_scores[l]);
                        victims[l] = pools[l].build_victims(pre_scores[l],
                                                            std::min(ik2::kServedMaxVictims,
                                                                     std::max(2 * K, visits_per_layer[l] * K)));
                    }
                }
            }
            return res;
        };

        const auto base = run_sim(false);
        const auto df = run_sim(true);
        const double base_hr = 100.0 * double(base.hits) / double(base.hits + base.misses);
        const double df_hr = 100.0 * double(df.hits) / double(df.hits + df.misses);
        const uint64_t base_extra = base.d2d_promos + base.h2d_promos;
        const uint64_t df_extra = df.d2d_promos + df.h2d_promos;
        std::printf("direct-fetch Zipf+shift sim: baseline hit=%.1f%% (d2d=%llu h2d=%llu arena=%llu) -> "
                    "direct hit=%.1f%% (direct=%llu d2d=%llu h2d=%llu outer_h2d=%llu arena=%llu)\n",
                    base_hr, (unsigned long long)base.d2d_promos, (unsigned long long)base.h2d_promos,
                    (unsigned long long)base.arena_used, df_hr, (unsigned long long)df.direct_promos,
                    (unsigned long long)df.d2d_promos, (unsigned long long)df.h2d_promos,
                    (unsigned long long)df.outer_h2d_promos, (unsigned long long)df.arena_used);

        // Must perform substantial direct promotions, eliminate outer-layer double-H2D copies,
        // slash post-token D2D/H2D promotions, reduce arena pressure, and match or improve hit rate.
        if (df.direct_promos == 0 || df.outer_h2d_promos != 0 || df_extra >= base_extra / 2 ||
            df.arena_used >= base.arena_used || df_hr + 0.5 < base_hr) {
            std::fprintf(stderr, "direct-fetch simulation regression\n");
            return 41;
        }
    }

    // Dynamic prefill staging ring: borrowing bounds, scaling, and opt-out.
    {
        ik2::DynamicPrefillStageConfig cfg{};
        ik2::DynamicPrefillStageConfig off = cfg;
        off.dynamic_ring = false;
        if (ik2::compute_served_prefill_borrow(24, 64, 40, 512, 80, 12, off) != 0) {
            std::fprintf(stderr, "dynamic prefill staging opt-out must borrow 0\n");
            return 42;
        }
        if (ik2::compute_served_prefill_borrow(24, 64, 40, 1, 80, 12, cfg) != 0) {
            std::fprintf(stderr, "single-token decode must borrow 0\n");
            return 43;
        }
        const int b_full = ik2::compute_served_prefill_borrow(24, 64, 40, 512, 80, 4, cfg);
        if (b_full != 16) { // 25% of 64 = 16
            std::fprintf(stderr, "expected 25%% cap (16), got %d\n", b_full);
            return 44;
        }
        const int b_avail = ik2::compute_served_prefill_borrow(24, 64, 5, 512, 80, 12, cfg);
        if (b_avail != 5) {
            std::fprintf(stderr, "borrow must not exceed available non-hit slots\n");
            return 45;
        }
        const int b_keep = ik2::compute_served_prefill_borrow(24, 6, 6, 512, 80, 6, cfg);
        if (b_keep > 2) {
            std::fprintf(stderr, "borrow must respect min_resident_keep=4\n");
            return 46;
        }
        // Small chunk with few misses still borrows up to promotable count for zero-copy promotion.
        const int b_zc = ik2::compute_served_prefill_borrow(24, 64, 40, 64, 6, 3, cfg);
        if (b_zc != 3) {
            std::fprintf(stderr, "expected zero-copy promotion borrow=3, got %d\n", b_zc);
            return 47;
        }
        ik2::DynamicPrefillStageConfig no_zc = cfg;
        no_zc.zero_copy_promote = false;
        if (ik2::compute_served_prefill_borrow(24, 64, 40, 64, 6, 3, no_zc) != 0) {
            std::fprintf(stderr, "with zero_copy_promote=false and misses <= base, borrow must be 0\n");
            return 48;
        }
    }

    // Dynamic prefill staging ring + zero-copy promotion + hysteresis + weight-integrity simulation.
    {
        constexpr int kE = 128;
        constexpr int kHot = 48;
        constexpr int kBaseStage = 24;
        constexpr int kRing = 3;

        std::vector<int> init_hot(kHot);
        std::iota(init_hot.begin(), init_hot.end(), 0);
        ik2::ServedHotPool pool(kHot, kE, init_hot);
        std::vector<float> sc(kE, 0.0f);
        for (int e = 0; e < kHot; ++e) sc[e] = 1.0f + 0.02f * float(e); // 1.00 .. 1.94
        // Hits: experts 0..15 (MUST NEVER be borrowed even though 0..15 have the lowest scores!).
        std::vector<int> hits(16);
        std::iota(hits.begin(), hits.end(), 0);
        // Misses: 50 experts (48..97):
        // - 48..53: hot (score 2.50 -> easily beat coldest non-hit residents 16..27 with score 1.32..1.54 + 0.25)
        // - 54..57: borderline (score 1.45 -> fail hysteresis against residents >= 1.32 + 0.25 = 1.57)
        // - 58..97: cold (score 0.20)
        std::vector<int> misses;
        for (int e = 48; e < 98; ++e) misses.push_back(e);
        for (int e = 48; e < 54; ++e) sc[e] = 2.50f;
        for (int e = 54; e < 58; ++e) sc[e] = 1.45f;
        for (int e = 58; e < 98; ++e) sc[e] = 0.20f;

        ik2::DynamicPrefillStageConfig cfg{};
        cfg.max_borrow_frac = 0.25f; // 12 borrowed slots out of 48
        cfg.promote_margin = 0.25f;

        const auto plan = ik2::plan_served_prefill_staging(
            pool, sc.data(), hits, misses, kBaseStage, kRing, 512, /*allow_promote=*/true, cfg);

        if (plan.borrowed_slots != 12) {
            std::fprintf(stderr, "expected 12 borrowed slots, got %d\n", plan.borrowed_slots);
            return 49;
        }
        // Expanded staging ring batch_size: (24 + 12) / 3 = 12 (up from 8!).
        if (plan.batch_size != 12 || plan.ring_depth != 3) {
            std::fprintf(stderr, "expected expanded 3x12 staging ring, got %dx%d\n", plan.ring_depth, plan.batch_size);
            return 50;
        }
        if (plan.zero_copy_promos != 6) {
            std::fprintf(stderr, "expected 6 zero-copy promotions (experts 48..53), got %d\n", plan.zero_copy_promos);
            return 51;
        }
        if (plan.restore_count != 6) {
            std::fprintf(stderr, "expected 6 unpromoted borrowed slots marked for restore, got %d\n", plan.restore_count);
            return 52;
        }
        // Check miss_order is an exact permutation of misses.
        std::vector<int> sorted_in = misses, sorted_out = plan.miss_order;
        std::sort(sorted_in.begin(), sorted_in.end());
        std::sort(sorted_out.begin(), sorted_out.end());
        if (sorted_in != sorted_out) {
            std::fprintf(stderr, "miss_order is not an exact permutation of miss_exps\n");
            return 53;
        }
        // Check no hit slot was borrowed and no base slot index overflows kBaseStage.
        for (const auto& rs : plan.ring_slots) {
            if (rs.from_pool) {
                if (rs.index < 0 || rs.index >= pool.active) {
                    std::fprintf(stderr, "borrowed pool slot out of range\n");
                    return 54;
                }
                if (rs.orig_expert >= 0 && rs.orig_expert < 16) {
                    std::fprintf(stderr, "hit expert %d was erroneously borrowed!\n", rs.orig_expert);
                    return 55;
                }
            } else {
                if (rs.index < 0 || rs.index >= kBaseStage) {
                    std::fprintf(stderr, "base stage slot index %d out of [0, %d)\n", rs.index, kBaseStage);
                    return 56;
                }
            }
        }
        // Check d2d_promotions are disjoint from borrowed slots and hits.
        for (const auto& dp : plan.d2d_promotions) {
            for (const auto& rs : plan.ring_slots) {
                if (rs.from_pool && rs.index == dp.dst_slot) {
                    std::fprintf(stderr, "d2d promotion slot %d aliases borrowed staging slot\n", dp.dst_slot);
                    return 57;
                }
            }
        }

        // Full simulated VRAM execution verifying ZERO weight corruption across waves and after commit.
        std::vector<int> vram_hot(kHot);
        for (int s = 0; s < kHot; ++s) vram_hot[s] = pool.owner[s];
        std::vector<int> vram_stage(kBaseStage, -1);

        const int n_miss = int(plan.miss_order.size());
        const int n_waves = (n_miss + plan.batch_size - 1) / plan.batch_size;
        for (int b = 0; b < n_waves; ++b) {
            const int m0 = b * plan.batch_size;
            const int m1 = std::min(n_miss, m0 + plan.batch_size);
            // Stage wave b into ring slots.
            for (int m = m0; m < m1; ++m) {
                const int e = plan.miss_order[m];
                const auto& rs = plan.ring_slots[plan.miss_ring_slot[m]];
                if (rs.from_pool) vram_hot[rs.index] = e;
                else vram_stage[rs.index] = e;
            }
            // Verify compute reads exact weights for all misses in wave b AND all hits remain intact.
            for (int m = m0; m < m1; ++m) {
                const int e = plan.miss_order[m];
                const auto& rs = plan.ring_slots[plan.miss_ring_slot[m]];
                const int got = rs.from_pool ? vram_hot[rs.index] : vram_stage[rs.index];
                if (got != e) {
                    std::fprintf(stderr, "wave %d: staged weight mismatch (got %d expected %d)\n", b, got, e);
                    return 58;
                }
            }
            for (int h : hits) {
                const int hs = pool.slot_of[h];
                if (hs < 0 || vram_hot[hs] != h) {
                    std::fprintf(stderr, "wave %d: hit expert %d corrupted in VRAM\n", b, h);
                    return 59;
                }
            }
            // Execute any disjoint D2D promotions for wave b.
            for (int m = m0; m < m1; ++m) {
                const int e = plan.miss_order[m];
                const auto& rs = plan.ring_slots[plan.miss_ring_slot[m]];
                for (const auto& dp : plan.d2d_promotions) {
                    if (dp.expert == e) {
                        vram_hot[dp.dst_slot] = rs.from_pool ? vram_hot[rs.index] : vram_stage[rs.index];
                    }
                }
            }
        }

        // Commit zero-copy swaps + restore unpromoted borrowed slots.
        const int zc_swapped = ik2::apply_served_prefill_staging(pool, plan, true);
        if (zc_swapped != 6) {
            std::fprintf(stderr, "expected 6 applied zero-copy swaps, got %d\n", zc_swapped);
            return 60;
        }
        for (const auto& rs : plan.ring_slots) {
            if (rs.need_restore) vram_hot[rs.index] = rs.orig_expert;
        }
        // Verify exact pool bijection AND exact VRAM weight match for every single hot slot!
        for (int s = 0; s < pool.active; ++s) {
            const int oe = pool.owner[s];
            if (oe < 0 || pool.slot_of[oe] != s || vram_hot[s] != oe) {
                std::fprintf(stderr, "post-commit corruption at slot %d (owner=%d vram=%d)\n", s, oe, vram_hot[s]);
                return 61;
            }
        }
        for (int e = 48; e < 54; ++e) {
            if (pool.slot_of[e] < 0) {
                std::fprintf(stderr, "promoted expert %d missing from hot pool\n", e);
                return 62;
            }
        }
        for (int e = 54; e < 58; ++e) {
            if (pool.slot_of[e] >= 0) {
                std::fprintf(stderr, "borderline expert %d bypassed hysteresis!\n", e);
                return 63;
            }
        }
    }

    // Multi-chunk randomized stress test for dynamic prefill staging ring (zero leaks, zero corruption).
    {
        constexpr int kE = 128;
        constexpr int kHot = 40;
        constexpr int kBaseStage = 24;
        constexpr int kRing = 3;
        std::vector<int> init_hot(kHot);
        std::iota(init_hot.begin(), init_hot.end(), 0);
        ik2::ServedHotPool pool(kHot, kE, init_hot);
        std::vector<int> vram_hot(kHot);
        for (int s = 0; s < kHot; ++s) vram_hot[s] = pool.owner[s];
        std::vector<int> vram_stage(kBaseStage, -1);

        std::mt19937 rng(424242u);
        uint64_t total_zc = 0, total_d2d = 0, total_restores = 0;
        ik2::DynamicPrefillStageConfig cfg{};

        for (int step = 0; step < 40; ++step) {
            std::vector<float> sc(kE, 0.0f);
            for (int e = 0; e < kE; ++e) sc[e] = float(rng() % 400) / 100.0f;
            std::vector<int> hits, misses;
            const int n_active = 2 + int(rng() % 90);
            std::vector<uint8_t> chosen(kE, 0);
            for (int j = 0; j < n_active; ++j) {
                const int e = int(rng() % kE);
                if (chosen[e]) continue;
                chosen[e] = 1;
                if (pool.slot_of[e] >= 0) hits.push_back(e);
                else misses.push_back(e);
            }
            const int chunk_t = 32 * (1 + (step % 16));
            const bool allow_promo = (step % 3) != 0;
            const auto plan = ik2::plan_served_prefill_staging(
                pool, sc.data(), hits, misses, kBaseStage, kRing, chunk_t, allow_promo, cfg);

            const int nm = int(plan.miss_order.size());
            const int nw = nm > 0 ? (nm + plan.batch_size - 1) / plan.batch_size : 0;
            for (int b = 0; b < nw; ++b) {
                const int m0 = b * plan.batch_size;
                const int m1 = std::min(nm, m0 + plan.batch_size);
                for (int m = m0; m < m1; ++m) {
                    const int e = plan.miss_order[m];
                    const auto& rs = plan.ring_slots[plan.miss_ring_slot[m]];
                    if (rs.from_pool) vram_hot[rs.index] = e;
                    else vram_stage[rs.index] = e;
                }
                for (int m = m0; m < m1; ++m) {
                    const int e = plan.miss_order[m];
                    const auto& rs = plan.ring_slots[plan.miss_ring_slot[m]];
                    const int got = rs.from_pool ? vram_hot[rs.index] : vram_stage[rs.index];
                    if (got != e) {
                        std::fprintf(stderr, "stress step %d: staged weight corrupted\n", step);
                        return 64;
                    }
                    for (const auto& dp : plan.d2d_promotions) {
                        if (dp.expert == e) vram_hot[dp.dst_slot] = got;
                    }
                }
            }
            total_zc += uint64_t(ik2::apply_served_prefill_staging(pool, plan, true));
            total_d2d += uint64_t(plan.d2d_promotions.size());
            for (const auto& rs : plan.ring_slots) {
                if (rs.need_restore) {
                    vram_hot[rs.index] = rs.orig_expert;
                    ++total_restores;
                }
            }
            // Strict bijection + VRAM weight integrity check after every chunk.
            int occ = 0;
            for (int s = 0; s < pool.active; ++s) {
                if (pool.owner[s] >= 0) {
                    ++occ;
                    if (pool.slot_of[pool.owner[s]] != s || vram_hot[s] != pool.owner[s]) {
                        std::fprintf(stderr, "stress step %d: pool/VRAM mismatch at slot %d\n", step, s);
                        return 65;
                    }
                }
            }
            int mapped = 0;
            for (int e = 0; e < kE; ++e) {
                if (pool.slot_of[e] >= 0) {
                    ++mapped;
                    if (pool.slot_of[e] >= pool.active || pool.owner[pool.slot_of[e]] != e) {
                        std::fprintf(stderr, "stress step %d: slot_of->owner mismatch for expert %d\n", step, e);
                        return 66;
                    }
                }
            }
            if (occ != mapped || occ > pool.active) {
                std::fprintf(stderr, "stress step %d: slot count leak\n", step);
                return 67;
            }
        }
        if (total_zc == 0 || total_restores == 0 || total_zc + total_d2d == 0) {
            std::fprintf(stderr, "stress expected zero-copy swaps (%llu), d2d (%llu), and restores (%llu)\n",
                         (unsigned long long)total_zc, (unsigned long long)total_d2d, (unsigned long long)total_restores);
            return 68;
        }
    }

    // End-of-prompt exponential recency boost in ServedScores::observe_prefill_with_recency.
    {
        ik2::PrefillRecencyConfig rec{};
        const double lam = ik2::prefill_recency_decay_rate(rec.window_tokens, rec.tail_heat_share);
        if (std::fabs(std::pow(lam, 2000.0) - 0.5) > 1e-5) {
            std::fprintf(stderr, "ik2 recency decay half-life mismatch\n");
            return 69;
        }

        // 1) Opt-out (enabled = false) matches legacy observe_prefill exactly.
        ik2::ServedScores s_legacy, s_optout;
        s_legacy.init(1, 16, nullptr);
        s_optout.init(1, 16, nullptr);
        std::vector<int> chunk(512 * 2, 0);
        for (int t = 0; t < 512; ++t) {
            chunk[size_t(t) * 2] = t % 8;
            chunk[size_t(t) * 2 + 1] = 8 + (t % 8);
        }
        ik2::PrefillRecencyConfig off{};
        off.enabled = false;
        s_legacy.observe_prefill(0, chunk.data(), 512, 2, true);
        s_optout.observe_prefill_with_recency(0, chunk.data(), 512, 2, true, /*is_final_chunk=*/true, 1, off);
        for (int e = 0; e < 16; ++e) {
            if (std::fabs(s_legacy.layer(0)[e] - s_optout.layer(0)[e]) > 1e-6f) {
                std::fprintf(stderr, "recency opt-out diverged from legacy observe_prefill\n");
                return 70;
            }
        }

        // 2) Multi-chunk prompt with topic shift: early chunks saturate expert 0 (and shared expert 2);
        // final 2,000-token chunk shifts to expert 1 (and shared expert 2).
        ik2::ServedScores sc;
        sc.init(1, 16, nullptr);
        std::vector<int> early_tok(1024 * 2);
        for (int t = 0; t < 1024; ++t) {
            early_tok[size_t(t) * 2] = 0;
            early_tok[size_t(t) * 2 + 1] = 2;
        }
        for (int c = 0; c < 6; ++c) {
            sc.observe_prefill_with_recency(0, early_tok.data(), 1024, 2, true, /*is_final_chunk=*/false, 1, rec);
        }
        std::vector<int> final_tok(2000 * 2);
        for (int t = 0; t < 2000; ++t) {
            final_tok[size_t(t) * 2] = 1;
            final_tok[size_t(t) * 2 + 1] = 2;
        }
        sc.observe_prefill_with_recency(0, final_tok.data(), 2000, 2, true, /*is_final_chunk=*/true, 1, rec);
        const float* ls = sc.layer(0);
        // Shared expert 2 > recent topic expert 1 > stale early expert 0, with clean hysteresis (>= 0.25).
        if (!(ls[2] > ls[1] && ls[1] >= ls[0] + 0.25f)) {
            std::fprintf(stderr, "final-chunk recency ordering failed: e0=%.3f e1=%.3f e2=%.3f\n",
                         ls[0], ls[1], ls[2]);
            return 71;
        }

        // 3) Single 4,000-token final chunk: first 2,000 tokens route to expert 3, last 2,000 to expert 4.
        // Without flat cap saturation, expert 4 must beat expert 3 by ~2x.
        ik2::ServedScores sc_single;
        sc_single.init(1, 16, nullptr);
        std::vector<int> long_tok(4000, 3);
        for (int t = 2000; t < 4000; ++t) long_tok[size_t(t)] = 4;
        sc_single.observe_prefill_with_recency(0, long_tok.data(), 4000, 1, true, true, 1, rec);
        const float* lss = sc_single.layer(0);
        const float ratio = lss[4] / std::max(1e-6f, lss[3]);
        if (ratio < 1.9f || ratio > 2.1f) {
            std::fprintf(stderr, "expected ~2.0x recency ratio over 2,000-token half-life, got %.3f (e3=%.3f e4=%.3f)\n",
                         ratio, lss[3], lss[4]);
            return 72;
        }

        // 4) Looped core multi-pass (visits = 3) accumulates cleanly without exceeding cap or re-decaying.
        ik2::ServedScores sc_loop;
        sc_loop.init(1, 16, nullptr);
        std::vector<int> p0(512, 5), p1(512, 6), p2(512, 7);
        sc_loop.observe_prefill_with_recency(0, p0.data(), 512, 1, true, true, 3, rec);
        sc_loop.observe_prefill_with_recency(0, p1.data(), 512, 1, false, true, 3, rec);
        sc_loop.observe_prefill_with_recency(0, p2.data(), 512, 1, false, true, 3, rec);
        const float* lsl = sc_loop.layer(0);
        if (std::fabs(lsl[5] - lsl[6]) > 1e-4f || std::fabs(lsl[6] - lsl[7]) > 1e-4f ||
            lsl[5] <= 0.0f || lsl[5] > sc_loop.cap + 1e-5f) {
            std::fprintf(stderr, "looped core multi-pass recency mismatch: %.3f %.3f %.3f\n",
                         lsl[5], lsl[6], lsl[7]);
            return 73;
        }
    }

    std::puts("served expert table, profile warming, visit-weighted and pinned allocation, LFU, arena pool, elastic shrink, prefill hits-first batch, short-prompt, block staging, direct fetch-admission, dynamic prefill staging ring, zero-copy promotion and final-chunk recency passed");
}
