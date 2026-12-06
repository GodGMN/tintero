#include "ik2_served_policy.hpp"
#include <cstdio>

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

    std::puts("served expert table, profile warming, visit-weighted and pinned allocation, LFU, arena pool and elastic shrink passed");
}
