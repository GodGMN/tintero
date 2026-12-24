#include "ik2_host_store.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

static uint8_t pattern_byte(int l, int e, int r, size_t off) {
    return (uint8_t)(((uint64_t)l * 131u + (uint64_t)e * 17u + (uint64_t)r * 31u + off * 7u + 13u) & 0xFFu);
}

int main() {
    // 1. Verify host RAM detection returns sane nonzero numbers.
    const auto ram = ik2::tier::query_host_ram();
    if (ram.total == 0 || ram.avail == 0 || ram.avail > ram.total) {
        std::fprintf(stderr, "unexpected host RAM info: total=%zu avail=%zu\n", ram.total, ram.avail);
        return 1;
    }

    // 2. Build a synthetic shard with unaligned offsets across 4096-byte sector boundaries.
    const fs::path tmp = fs::temp_directory_path() / "ik2_host_store_test.bin";
    const int n_layers = 2, E = 8;
    const size_t eb_small[3] = {513, 513, 771};     // fused gate_up + down, deliberately unaligned
    const size_t eb_large[3] = {2111, 2111, 3007};  // larger size class spanning multiple sectors
    std::vector<uint8_t> file_bytes(37, 0xA5);      // unaligned header prefix
    std::vector<ik2::tier::DiskExpertLoc> locs((size_t)n_layers * E);

    for (int l = 0; l < n_layers; ++l) {
        const size_t* eb = (l == 0) ? eb_small : eb_large;
        for (int e = 0; e < E; ++e) {
            auto& d = locs[(size_t)l * E + e];
            // Write gate + up contiguously (like fused gate_up), then a small gap, then down.
            for (int r = 0; r < 2; ++r) {
                d.file_idx[r] = 0;
                d.off[r] = file_bytes.size();
                d.bytes[r] = eb[r];
                for (size_t i = 0; i < eb[r]; ++i) file_bytes.push_back(pattern_byte(l, e, r, i));
            }
            file_bytes.insert(file_bytes.end(), 19, 0x5A);
            d.file_idx[2] = 0;
            d.off[2] = file_bytes.size();
            d.bytes[2] = eb[2];
            for (size_t i = 0; i < eb[2]; ++i) file_bytes.push_back(pattern_byte(l, e, 2, i));
        }
    }
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file_bytes.data()), (std::streamsize)file_bytes.size());
        if (!out) return 2;
    }

    auto verify_expert = [&](int l, int e, const uint8_t* ptr, size_t bytes) -> bool {
        const size_t* eb = (l == 0) ? eb_small : eb_large;
        if (bytes != eb[0] + eb[1] + eb[2]) return false;
        size_t pos = 0;
        for (int r = 0; r < 3; ++r) {
            for (size_t i = 0; i < eb[r]; ++i) {
                if (ptr[pos + i] != pattern_byte(l, e, r, i)) return false;
            }
            pos += eb[r];
        }
        return true;
    };

    // 3. Exercise concurrent unaligned reads with both file opening policies.
    for (bool prefer_direct : {true, false}) {
        ik2::tier::DirectFile df;
        df.open(tmp.string(), prefer_direct);
        if (!prefer_direct && df.is_direct()) {
            std::fprintf(stderr, "DirectFile ignored the buffered read request\n");
            return 3;
        }
        ik2::tier::IoPool pool(4);
        std::atomic<int> bad{0};
        pool.parallel_for(n_layers * E, [&](int idx) {
            const int l = idx / E, e = idx % E;
            const auto& d = locs[idx];
            std::vector<uint8_t> buf(d.slot_bytes());
            df.pread_exact(d.off[0], d.bytes[0] + d.bytes[1], buf.data());
            df.pread_exact(d.off[2], d.bytes[2], buf.data() + d.bytes[0] + d.bytes[1]);
            if (!verify_expert(l, e, buf.data(), buf.size())) ++bad;
        });
        if (bad != 0) {
            std::fprintf(stderr, "DirectFile parallel unaligned read failed (%d bad)\n", bad.load());
            fs::remove(tmp);
            return 3;
        }
    }

    // 4. Test HostExpertStore tiered RAM cache (capacity = ~4 experts per layer) + disk eviction & stats.
    {
        ik2::tier::HostExpertStore store;
        const size_t sb0 = (eb_small[0] + eb_small[1] + eb_small[2] + 255) / 256 * 256;
        const size_t sb1 = (eb_large[0] + eb_large[1] + eb_large[2] + 255) / 256 * 256;
        const size_t ram_budget = 4 * sb0 + 4 * sb1;
        uint64_t waited_fence = 0;
        store.init({tmp.string()}, n_layers, E, locs, ram_budget, 4, true,
                   [](size_t n) { return static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n)); },
                   [](uint8_t* p) { ik2::tier::aligned_free_bytes(p); },
                   [&](uint64_t f) { waited_fence = std::max(waited_fence, f); }, 8);

        if (store.all_in_ram || store.total_ram_slots() != 8) {
            std::fprintf(stderr, "expected partial RAM cache with 8 slots, got all=%d slots=%d\n",
                         (int)store.all_in_ram, store.total_ram_slots());
            fs::remove(tmp);
            return 4;
        }

        // Warm RAM skipping experts 0,1 (pretending they are already in VRAM) using profile counts.
        std::vector<uint64_t> counts((size_t)n_layers * E, 1);
        counts[0 * E + 6] = 500;
        counts[0 * E + 7] = 400;
        counts[0 * E + 2] = 300;
        counts[0 * E + 5] = 200;
        store.warm_ram(counts, [](int, int e) { return e < 2; });
        if (!store.has_in_ram(0, 6) || !store.has_in_ram(0, 7) || !store.has_in_ram(0, 2) || !store.has_in_ram(0, 5) ||
            store.has_in_ram(0, 0) || store.has_in_ram(0, 3)) {
            std::fprintf(stderr, "warm_ram did not prioritize non-VRAM hot experts\n");
            fs::remove(tmp);
            return 5;
        }

        // Fetch a mixed batch: 2 RAM hits (6, 7) + 2 Disk misses (3, 4).
        ik2::tier::HostExpertStore::BatchItem batch[] = {{0, 6}, {0, 3}, {0, 7}, {0, 4}};
        int verified = 0;
        store.fetch_batch(batch, 4, 1, [&](int i, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(batch[i].l, batch[i].e, ptr, bytes)) ++verified;
        });
        if (verified != 4 || store.ram_hits != 2 || store.disk_hits != 2) {
            std::fprintf(stderr, "mixed batch failed: verified=%d ram=%llu disk=%llu\n", verified,
                         (unsigned long long)store.ram_hits, (unsigned long long)store.disk_hits);
            fs::remove(tmp);
            return 6;
        }

        // Fetch again: experts 3 and 4 should now be RAM hits!
        store.fetch_batch(batch, 4, 2, [&](int i, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(batch[i].l, batch[i].e, ptr, bytes)) ++verified;
        });
        if (verified != 8 || store.ram_hits != 6 || store.disk_hits != 2) {
            std::fprintf(stderr, "second batch should hit RAM: verified=%d ram=%llu disk=%llu\n", verified,
                         (unsigned long long)store.ram_hits, (unsigned long long)store.disk_hits);
            fs::remove(tmp);
            return 7;
        }

        // Force eviction of a fenced RAM slot by fetching remaining cold experts (0, 1, 2, 5).
        ik2::tier::HostExpertStore::BatchItem cold_batch[] = {{0, 0}, {0, 1}, {0, 2}, {0, 5}};
        store.fetch_batch(cold_batch, 4, 3, [&](int i, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(cold_batch[i].l, cold_batch[i].e, ptr, bytes)) ++verified;
        });
        if (verified != 12 || waited_fence < 2) {
            std::fprintf(stderr, "eviction/fence wait failed: verified=%d fence=%llu\n", verified,
                         (unsigned long long)waited_fence);
            fs::remove(tmp);
            return 8;
        }

        // Regression test: re-warming RAM after prior fetches must clear stale loc[] mappings so
        // previously cached experts do not read overwritten slots.
        auto wr = store.warm_ram(counts, [](int l, int e) { return l == 0 && (e == 0 || e == 1 || e == 2); });
        if (wr.loaded != 8 || store.has_in_ram(0, 0) || store.has_in_ram(0, 1) || store.has_in_ram(0, 2)) {
            std::fprintf(stderr, "re-warm_ram did not clear stale RAM mappings cleanly (loaded=%d)\n", wr.loaded);
            fs::remove(tmp);
            return 10;
        }
        int re_verified = 0;
        store.fetch_batch(cold_batch, 4, 4, [&](int i, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(cold_batch[i].l, cold_batch[i].e, ptr, bytes)) ++re_verified;
        });
        if (re_verified != 4) {
            std::fprintf(stderr, "re-fetch after re-warm_ram returned corrupted data (%d/4)\n", re_verified);
            fs::remove(tmp);
            return 11;
        }

        // Test stream_from_disk + surplus RAM backing (preserve_existing=true in warm_ram).
        ik2::tier::HostExpertStore store2;
        const size_t budget2 = 6 * sb0 + 6 * sb1; // 6 RAM slots per pool; 5 in VRAM -> 3 non-VRAM + 3 surplus!
        store2.init({tmp.string()}, n_layers, E, locs, budget2, 2, true,
                    [](size_t n) { return static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n)); },
                    [](uint8_t* p) { ik2::tier::aligned_free_bytes(p); }, nullptr);
        if (store2.surplus_ram_slots_for_layer(0, 5) != 3) {
            std::fprintf(stderr, "surplus_ram_slots_for_layer expected 3, got %d\n",
                         store2.surplus_ram_slots_for_layer(0, 5));
            fs::remove(tmp);
            return 12;
        }
        std::vector<std::pair<int, int>> stream_items = {{0, 4}, {0, 3}, {0, 2}, {0, 1}, {0, 0}};
        int stream_verified = 0, chunks = 0;
        store2.stream_from_disk(
            stream_items,
            [&](int i, const uint8_t* ptr, size_t bytes) {
                if (verify_expert(stream_items[i].first, stream_items[i].second, ptr, bytes)) ++stream_verified;
                if (i < 3) store2.insert_free_ram(stream_items[i].first, stream_items[i].second, ptr, 1);
            },
            [&]() { ++chunks; });
        auto wr2 = store2.warm_ram(counts, [](int l, int e) { return l == 0 && e < 5; }, true);
        // Layer 0 had 3 surplus backed + 3 non-VRAM loaded; layer 1 had 6 loaded -> 9 total loaded from disk.
        if (stream_verified != 5 || chunks != 1 || wr2.loaded != 9 || !store2.has_in_ram(0, 4) ||
            !store2.has_in_ram(0, 5) || !store2.has_in_ram(0, 6) || !store2.has_in_ram(0, 7)) {
            std::fprintf(stderr, "surplus RAM backing failed: sv=%d chunks=%d loaded=%d\n", stream_verified, chunks,
                         wr2.loaded);
            fs::remove(tmp);
            return 13;
        }
    }

    // 5. Test zero-RAM staging mode (ram_budget = 0 -> pure disk reads through staging buffers).
    {
        ik2::tier::HostExpertStore store;
        store.init({tmp.string()}, n_layers, E, locs, 0, 2, true,
                   [](size_t n) { return static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n)); },
                   [](uint8_t* p) { ik2::tier::aligned_free_bytes(p); }, nullptr, 4);
        ik2::tier::HostExpertStore::BatchItem batch[] = {{1, 0}, {1, 3}, {1, 7}};
        int verified = 0;
        const bool used_stage = store.fetch_batch(batch, 3, 1, [&](int i, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(batch[i].l, batch[i].e, ptr, bytes)) ++verified;
        });
        if (!used_stage || verified != 3 || store.ram_hits != 0 || store.disk_hits != 3) {
            std::fprintf(stderr, "zero-RAM staging failed: used_stage=%d verified=%d ram=%llu disk=%llu\n",
                         (int)used_stage, verified, (unsigned long long)store.ram_hits,
                         (unsigned long long)store.disk_hits);
            fs::remove(tmp);
            return 9;
        }
    }

    // 6. Test cooperative VRAM-aware RAM reclaim + transactional reserve/commit/abort demotion.
    {
        ik2::tier::HostExpertStore store;
        const size_t sb0 = (eb_small[0] + eb_small[1] + eb_small[2] + 255) / 256 * 256;
        const size_t sb1 = (eb_large[0] + eb_large[1] + eb_large[2] + 255) / 256 * 256;
        const size_t budget = 4 * sb0 + 4 * sb1; // 4 RAM slots per layer; 4 + 4 VRAM = all 8 experts!
        uint64_t waited_fence = 0;
        store.init({tmp.string()}, n_layers, E, locs, budget, 2, true,
                   [](size_t n) { return static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n)); },
                   [](uint8_t* p) { ik2::tier::aligned_free_bytes(p); },
                   [&](uint64_t seq) { waited_fence = std::max(waited_fence, seq); }, 8);

        // Fill all 4 RAM slots of layer 0 with experts {0, 1, 2, 3}.
        ik2::tier::HostExpertStore::BatchItem init_b[] = {{0, 0}, {0, 1}, {0, 2}, {0, 3}};
        store.fetch_batch(init_b, 4, 1, [](int, const uint8_t*, size_t) {});

        // Pretend experts 1 (score 64) and 2 (score 320, hot!) are resident in VRAM; 0 and 3 are RAM-only.
        auto vram_score = [](int l, int e) -> int {
            if (l != 0) return -1;
            if (e == 1) return 64;
            if (e == 2) return 320;
            return -1;
        };

        // Regression test: reserve_demote must NOT publish loc/owner before commit_demote.
        // Simulate an immediate cudaMemcpyAsync failure by scribbling poison bytes into dst and aborting.
        const uint64_t bt_fail = store.next_tick();
        auto r_fail = store.reserve_demote(0, 7, vram_score, 4, false, bt_fail);
        const size_t exp0_bytes = locs[0 * E + 7].slot_bytes();
        if (!r_fail.dst || r_fail.bytes != exp0_bytes || store.has_in_ram(0, 7) || store.has_in_ram(0, 2) ||
            !store.has_in_ram(0, 0) || !store.has_in_ram(0, 3) || waited_fence < 1) {
            std::fprintf(stderr, "reserve_demote failed pre-commit invariant (dst=%p has7=%d has2=%d fence=%llu)\n",
                         (void*)r_fail.dst, (int)store.has_in_ram(0, 7), (int)store.has_in_ram(0, 2),
                         (unsigned long long)waited_fence);
            fs::remove(tmp);
            return 14;
        }
        std::memset(r_fail.dst, 0xEE, r_fail.bytes); // simulate incomplete/corrupt buffer on copy error
        store.abort_demote(r_fail);
        if (store.has_in_ram(0, 7) || store.demotes != 0) {
            std::fprintf(stderr, "abort_demote left expert published or counted\n");
            fs::remove(tmp);
            return 15;
        }

        // Fetching expert 7 after the aborted demotion must miss RAM (disk_hits += 1, ram_hits unchanged)
        // and return exact verified bytes from disk (never the poisoned RAM slot).
        const uint64_t ram_before_retry = store.ram_hits;
        const uint64_t disk_before_retry = store.disk_hits;
        int ok7_retry = 0;
        ik2::tier::HostExpertStore::BatchItem hit7[] = {{0, 7}};
        store.fetch_batch(hit7, 1, 2, [&](int, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(0, 7, ptr, bytes)) ++ok7_retry;
        }, true, 0, 4, vram_score);
        if (ok7_retry != 1 || store.ram_hits != ram_before_retry || store.disk_hits != disk_before_retry + 1 ||
            !store.has_in_ram(0, 7)) {
            std::fprintf(stderr, "retry after aborted demotion read stale/corrupt RAM: ok=%d dram=%llu ddisk=%llu\n",
                         ok7_retry, (unsigned long long)(store.ram_hits - ram_before_retry),
                         (unsigned long long)(store.disk_hits - disk_before_retry));
            fs::remove(tmp);
            return 16;
        }

        // Multi-reservation same-batch test with mid-batch injected failure:
        // Reclaim expert 1 (VRAM-dup) + evict cold slot for a 2-item batch; 1st copy runs, 2nd throws ->
        // aborting both must leave neither published and slots cleanly recycled for a subsequent commit.
        auto vram_score_2 = [](int l, int e) -> int {
            if (l != 0) return -1;
            if (e == 1) return 256;
            if (e == 0) return 128;
            return -1;
        };
        const uint64_t bt_multi = store.next_tick();
        std::vector<ik2::tier::HostExpertStore::DemoteReservation> batch_res;
        bool threw = false;
        try {
            auto r1 = store.reserve_demote(0, 6, vram_score_2, 4, false, bt_multi);
            auto r2 = store.reserve_demote(0, 5, vram_score_2, 4, false, bt_multi);
            if (!r1.dst || !r2.dst || r1.slot == r2.slot) {
                std::fprintf(stderr, "same-batch reservations collided or failed (s1=%d s2=%d)\n", r1.slot, r2.slot);
                fs::remove(tmp);
                return 17;
            }
            batch_res.push_back(r1);
            batch_res.push_back(r2);
            // Copy 1 succeeds, copy 2 fails mid-batch.
            store.read_expert_from_disk(0, 6, r1.dst);
            std::memset(r2.dst, 0xCC, r2.bytes);
            throw std::runtime_error("injected D2H failure");
        } catch (const std::runtime_error&) {
            threw = true;
            for (const auto& r : batch_res) store.abort_demote(r);
            batch_res.clear();
        }
        if (!threw || store.has_in_ram(0, 6) || store.has_in_ram(0, 5) || store.demotes != 0) {
            std::fprintf(stderr, "mid-batch abort invariant violated (has6=%d has5=%d demotes=%llu)\n",
                         (int)store.has_in_ram(0, 6), (int)store.has_in_ram(0, 5),
                         (unsigned long long)store.demotes);
            fs::remove(tmp);
            return 18;
        }

        // Now complete a full reserve -> copy -> commit cycle on the recycled free slots and verify
        // zero extra disk reads on fetch + fence wait when the committed slot is later reclaimed.
        const uint64_t bt_ok = store.next_tick();
        auto rok1 = store.reserve_demote(0, 6, vram_score_2, 4, false, bt_ok);
        auto rok2 = store.reserve_demote(0, 5, vram_score_2, 4, false, bt_ok);
        if (!rok1.dst || !rok2.dst || rok1.slot == rok2.slot) {
            std::fprintf(stderr, "recycled slot reservation failed (s1=%d s2=%d)\n", rok1.slot, rok2.slot);
            fs::remove(tmp);
            return 19;
        }
        store.read_expert_from_disk(0, 6, rok1.dst);
        store.read_expert_from_disk(0, 5, rok2.dst);
        store.commit_demote(rok1, 7);
        store.commit_demote(rok2, 7);

        // Reserving an already-committed expert must be a no-op.
        auto r_noop = store.reserve_demote(0, 6, vram_score_2, 4, false, bt_ok);
        if (r_noop.dst != nullptr || store.demotes != 2 || !store.has_in_ram(0, 6) || !store.has_in_ram(0, 5)) {
            std::fprintf(stderr, "commit_demote state mismatch (demotes=%llu)\n", (unsigned long long)store.demotes);
            fs::remove(tmp);
            return 20;
        }

        const uint64_t disk_before_hit = store.disk_hits;
        int ok56 = 0;
        ik2::tier::HostExpertStore::BatchItem hit56[] = {{0, 6}, {0, 5}};
        store.fetch_batch(hit56, 2, 8, [&](int i, const uint8_t* ptr, size_t bytes) {
            if (verify_expert(hit56[i].l, hit56[i].e, ptr, bytes)) ++ok56;
        }, true, 0, 4, vram_score_2);
        if (ok56 != 2 || store.disk_hits != disk_before_hit) {
            std::fprintf(stderr, "committed demoted experts fetch failed: ok=%d ddisk=%llu\n",
                         ok56, (unsigned long long)(store.disk_hits - disk_before_hit));
            fs::remove(tmp);
            return 21;
        }

        // When no free or VRAM-dup slots remain, allow_non_vram_evict=false must refuse to evict RAM-only slots.
        auto vram_none = [](int, int) -> int { return -1; };
        auto r_refuse = store.reserve_demote(0, 4, vram_none, 4, false);
        if (r_refuse.dst != nullptr || !store.has_in_ram(0, 3) || !store.has_in_ram(0, 7) ||
            !store.has_in_ram(0, 6) || !store.has_in_ram(0, 5)) {
            std::fprintf(stderr, "reserve_demote vram_dup_only protection failed\n");
            fs::remove(tmp);
            return 22;
        }
    }

    // 7. Test prefill cooperative RAM reclaim: fetch_batch with allow_evict=false + vram_score
    //    must reclaim VRAM-duplicated RAM slots (growing VRAM U RAM) without evicting RAM-only slots.
    {
        ik2::tier::HostExpertStore store;
        const size_t sb0 = (eb_small[0] + eb_small[1] + eb_small[2] + 255) / 256 * 256;
        const size_t sb1 = (eb_large[0] + eb_large[1] + eb_large[2] + 255) / 256 * 256;
        const size_t budget = 4 * sb0 + 4 * sb1;
        store.init({tmp.string()}, n_layers, E, locs, budget, 2, true,
                   [](size_t n) { return static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n)); },
                   [](uint8_t* p) { ik2::tier::aligned_free_bytes(p); }, nullptr, 8, /*always_stage=*/true);

        // Fill layer 0 RAM slots with {0, 1, 2, 3}.
        ik2::tier::HostExpertStore::BatchItem init_b[] = {{0, 0}, {0, 1}, {0, 2}, {0, 3}};
        store.fetch_batch(init_b, 4, 1, [](int, const uint8_t*, size_t) {});

        // Only expert 1 is duplicated in VRAM (prefill score 0); {0, 2, 3} are RAM-only.
        auto vram_one = [](int l, int e) -> int { return (l == 0 && e == 1) ? 0 : -1; };
        ik2::tier::HostExpertStore::BatchItem prefill_miss[] = {{0, 6}, {0, 7}};
        int ok = 0;
        const bool used_stage = store.fetch_batch(
            prefill_miss, 2, 2,
            [&](int i, const uint8_t* ptr, size_t bytes) {
                if (verify_expert(prefill_miss[i].l, prefill_miss[i].e, ptr, bytes)) ++ok;
            },
            /*allow_evict=*/false, 0, 0, vram_one);
        // Expert 6 should reclaim VRAM-dup slot 1; expert 7 should spill to stage_buf without evicting {0, 2, 3}.
        if (ok != 2 || !used_stage || !store.has_in_ram(0, 6) || store.has_in_ram(0, 1) || store.has_in_ram(0, 7) ||
            !store.has_in_ram(0, 0) || !store.has_in_ram(0, 2) || !store.has_in_ram(0, 3)) {
            std::fprintf(stderr,
                         "prefill cooperative reclaim failed: ok=%d stage=%d has6=%d has1=%d has7=%d has023=%d%d%d\n",
                         ok, (int)used_stage, (int)store.has_in_ram(0, 6), (int)store.has_in_ram(0, 1),
                         (int)store.has_in_ram(0, 7), (int)store.has_in_ram(0, 0), (int)store.has_in_ram(0, 2),
                         (int)store.has_in_ram(0, 3));
            fs::remove(tmp);
            return 23;
        }
    }

    // 8. Test adaptive host RAM budget calculation across Linux, cgroup, and Windows scenarios.
    {
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t GiB = size_t(1) << 30;
        constexpr size_t kNoCg = std::numeric_limits<size_t>::max();
        const size_t stage_b = 80 * MiB;

        // 8a. 32 GiB Linux desktop with apps open: 13.5 GiB avail, 11.8 GiB model -> fits 100% without stretching.
        {
            ik2::tier::HostRamInfo ram{32 * GiB, 13500 * MiB};
            auto b = ik2::tier::compute_adaptive_host_ram_budget(ram, 0, kNoCg, 400 * MiB, 11800 * MiB, stage_b, false);
            if (b.budget != 11800 * MiB || b.stretched_to_fit) {
                std::fprintf(stderr, "adaptive budget 8a failed: budget=%zu stretched=%d\n", b.budget, (int)b.stretched_to_fit);
                fs::remove(tmp);
                return 24;
            }
        }
        // 8b. 32 GiB Linux desktop tighter: 12.9 GiB avail, 11.8 GiB model -> stretches into [1.0, 1.29] GiB band, keeps 1.1 GiB free.
        {
            ik2::tier::HostRamInfo ram{32 * GiB, 12900 * MiB};
            auto b = ik2::tier::compute_adaptive_host_ram_budget(ram, 0, kNoCg, 400 * MiB, 11800 * MiB, stage_b, false);
            if (b.budget != 11800 * MiB || !b.stretched_to_fit) {
                std::fprintf(stderr, "adaptive budget 8b failed: budget=%zu stretched=%d\n", b.budget, (int)b.stretched_to_fit);
                fs::remove(tmp);
                return 25;
            }
        }
        // 8c. 32 GiB Linux desktop too tight: 12.5 GiB avail, 11.8 GiB model -> refuses to breach 1.0 GiB floor, deducts stage_b.
        {
            ik2::tier::HostRamInfo ram{32 * GiB, 12500 * MiB};
            auto b = ik2::tier::compute_adaptive_host_ram_budget(ram, 0, kNoCg, 400 * MiB, 11800 * MiB, stage_b, false);
            if (b.budget >= 11800 * MiB || b.stretched_to_fit || (ram.avail - b.budget) < 1024 * MiB) {
                std::fprintf(stderr, "adaptive budget 8c failed: budget=%zu headroom=%zu\n", b.budget, ram.avail - b.budget);
                fs::remove(tmp);
                return 26;
            }
        }
        // 8d. 16 GiB Linux cgroup without vision (0.5 GiB used -> 15.5 GiB avail), 14.2 GiB model -> fits with 1.3 GiB room.
        {
            ik2::tier::HostRamInfo ram{64 * GiB, 40 * GiB};
            auto b = ik2::tier::compute_adaptive_host_ram_budget(ram, 16 * GiB, 15500 * MiB, 500 * MiB, 14200 * MiB, stage_b, false);
            if (b.budget != 14200 * MiB || !b.stretched_to_fit) {
                std::fprintf(stderr, "adaptive budget 8d failed: budget=%zu stretched=%d\n", b.budget, (int)b.stretched_to_fit);
                fs::remove(tmp);
                return 27;
            }
        }
        // 8e. 16 GiB Linux cgroup with heavy sibling (4.5 GiB used -> 11.5 GiB avail) -> caps below 11.5 GiB, never OOMs.
        {
            ik2::tier::HostRamInfo ram{64 * GiB, 40 * GiB};
            auto b = ik2::tier::compute_adaptive_host_ram_budget(ram, 16 * GiB, 11500 * MiB, 500 * MiB, 14000 * MiB, stage_b, false);
            if (b.budget > 10500 * MiB || (11500 * MiB - b.budget) < 768 * MiB) {
                std::fprintf(stderr, "adaptive budget 8e failed: budget=%zu\n", b.budget);
                fs::remove(tmp);
                return 28;
            }
        }
        // 8f. Windows desktop safety floor: 13.0 GiB avail, 11.8 GiB model -> keeps >= 1.5 GiB free (does not stretch).
        {
            ik2::tier::HostRamInfo ram{32 * GiB, 13000 * MiB};
            auto b = ik2::tier::compute_adaptive_host_ram_budget(ram, 0, kNoCg, 0, 11800 * MiB, stage_b, true);
            if (b.budget >= 11800 * MiB || (ram.avail - b.budget) < 1536 * MiB) {
                std::fprintf(stderr, "adaptive budget 8f failed: budget=%zu headroom=%zu\n", b.budget, ram.avail - b.budget);
                fs::remove(tmp);
                return 29;
            }
        }
    }

    // 9. Test chunked pinned pool allocations and Windows WDDM-style allocation limit backoff.
    {
        const size_t sb0 = (eb_small[0] + eb_small[1] + eb_small[2] + 255) / 256 * 256;
        const size_t sb1 = (eb_large[0] + eb_large[1] + eb_large[2] + 255) / 256 * 256;
        const size_t full_bytes = (size_t)E * (sb0 + sb1);

        // 9a. Multi-chunk pool: force <= 2 slots per chunk, verify full warm_ram + fetch_batch across chunks.
        {
            std::map<uint8_t*, size_t> live;
            size_t max_single_alloc = 0;
            auto alloc_cb = [&](size_t n) -> uint8_t* {
                max_single_alloc = std::max(max_single_alloc, n);
                auto* p = static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n));
                if (p) live[p] = n;
                return p;
            };
            auto free_cb = [&](uint8_t* p) {
                if (p) {
                    live.erase(p);
                    ik2::tier::aligned_free_bytes(p);
                }
            };
            {
                ik2::tier::HostExpertStore store;
                store.init({tmp.string()}, n_layers, E, locs, full_bytes, 2, true,
                           alloc_cb, free_cb, nullptr, 4, /*always_stage=*/true, /*max_chunk_bytes=*/2 * sb1);
                if (!store.all_in_ram || store.budget_backed_off || store.pools[1].chunks.size() != 4 ||
                    max_single_alloc > 2 * sb1) {
                    std::fprintf(stderr, "chunked pool 9a failed: all=%d backed=%d chunks=%zu max_alloc=%zu\n",
                                 (int)store.all_in_ram, (int)store.budget_backed_off,
                                 store.pools[1].chunks.size(), max_single_alloc);
                    fs::remove(tmp);
                    return 30;
                }
                auto wr = store.warm_ram({});
                if (wr.loaded != n_layers * E) {
                    std::fprintf(stderr, "chunked pool 9a warm_ram loaded %d != %d\n", wr.loaded, n_layers * E);
                    fs::remove(tmp);
                    return 31;
                }
                std::vector<ik2::tier::HostExpertStore::BatchItem> all_items;
                for (int l = 0; l < n_layers; ++l)
                    for (int e = 0; e < E; ++e) all_items.push_back({l, e});
                int ok = 0;
                store.fetch_batch(all_items.data(), (int)all_items.size(), 1, [&](int i, const uint8_t* ptr, size_t b) {
                    if (verify_expert(all_items[i].l, all_items[i].e, ptr, b)) ++ok;
                });
                if (ok != n_layers * E || store.disk_hits != 0) {
                    std::fprintf(stderr, "chunked pool 9a fetch failed: ok=%d disk=%llu\n",
                                 ok, (unsigned long long)store.disk_hits);
                    fs::remove(tmp);
                    return 32;
                }
            }
            if (!live.empty()) {
                std::fprintf(stderr, "chunked pool 9a leaked %zu allocations\n", live.size());
                fs::remove(tmp);
                return 33;
            }
        }

        // 9b. Per-allocation size cap (simulates Windows WDDM rejecting a single large cudaHostAlloc):
        //     pool 0 succeeds (8*sb0 <= single_cap), pool 1 fails (8*sb1 > single_cap) -> halves chunk size and keeps 100% all_in_ram.
        {
            std::map<uint8_t*, size_t> live;
            const size_t single_cap = std::max((size_t)E * sb0, 2 * sb1);
            auto alloc_cb = [&](size_t n) -> uint8_t* {
                if (n > single_cap) return nullptr;
                auto* p = static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n));
                if (p) live[p] = n;
                return p;
            };
            auto free_cb = [&](uint8_t* p) {
                if (p) {
                    live.erase(p);
                    ik2::tier::aligned_free_bytes(p);
                }
            };
            {
                ik2::tier::HostExpertStore store;
                store.init({tmp.string()}, n_layers, E, locs, full_bytes, 2, true,
                           alloc_cb, free_cb, nullptr, 4, /*always_stage=*/true, /*max_chunk_bytes=*/8 * sb1);
                if (!store.active || !store.all_in_ram || store.budget_backed_off) {
                    std::fprintf(stderr, "single-cap chunk halving 9b failed: active=%d all=%d backed=%d\n",
                                 (int)store.active, (int)store.all_in_ram, (int)store.budget_backed_off);
                    fs::remove(tmp);
                    return 34;
                }
            }
            if (!live.empty()) {
                std::fprintf(stderr, "single-cap 9b leaked %zu allocations\n", live.size());
                fs::remove(tmp);
                return 35;
            }
        }

        // 9c. Total pinned memory cap (simulates Windows WDDM global pinned quota):
        //     full budget exceeds quota -> frees partial attempt and backs off cleanly to a partial store.
        {
            std::map<uint8_t*, size_t> live;
            size_t live_bytes = 0;
            const size_t total_cap = (full_bytes * 85) / 100; // < full_bytes so all_in_ram fails, enough for partial + 4 stage bufs
            auto alloc_cb = [&](size_t n) -> uint8_t* {
                if (live_bytes + n > total_cap) return nullptr;
                auto* p = static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n));
                if (p) {
                    live[p] = n;
                    live_bytes += n;
                }
                return p;
            };
            auto free_cb = [&](uint8_t* p) {
                if (p) {
                    auto it = live.find(p);
                    if (it != live.end()) {
                        live_bytes -= it->second;
                        live.erase(it);
                    }
                    ik2::tier::aligned_free_bytes(p);
                }
            };
            {
                ik2::tier::HostExpertStore store;
                store.init({tmp.string()}, n_layers, E, locs, full_bytes, 2, true,
                           alloc_cb, free_cb, nullptr, 4, /*always_stage=*/true, /*max_chunk_bytes=*/2 * sb1);
                if (!store.active || store.all_in_ram || !store.budget_backed_off || store.total_ram_slots() <= 0 ||
                    store.total_ram_bytes() >= full_bytes || store.stage_bufs.size() != 4) {
                    std::fprintf(stderr, "total-cap backoff 9c failed: active=%d all=%d backed=%d slots=%d stage=%zu\n",
                                 (int)store.active, (int)store.all_in_ram, (int)store.budget_backed_off,
                                 store.total_ram_slots(), store.stage_bufs.size());
                    fs::remove(tmp);
                    return 36;
                }
                ik2::tier::HostExpertStore::BatchItem batch[] = {{0, 1}, {1, 2}, {1, 7}};
                int ok = 0;
                store.fetch_batch(batch, 3, 1, [&](int i, const uint8_t* ptr, size_t b) {
                    if (verify_expert(batch[i].l, batch[i].e, ptr, b)) ++ok;
                });
                if (ok != 3) {
                    std::fprintf(stderr, "total-cap backoff 9c fetch failed: ok=%d\n", ok);
                    fs::remove(tmp);
                    return 37;
                }
            }
            if (!live.empty() || live_bytes != 0) {
                std::fprintf(stderr, "total-cap backoff 9c leaked %zu allocations (%zu bytes)\n", live.size(), live_bytes);
                fs::remove(tmp);
                return 38;
            }
        }

        // 9d. Total allocation failure still throws std::bad_alloc cleanly with zero leaks.
        {
            bool threw = false;
            try {
                ik2::tier::HostExpertStore store;
                store.init({tmp.string()}, n_layers, E, locs, full_bytes, 2, true,
                           [](size_t) -> uint8_t* { return nullptr; },
                           [](uint8_t*) {}, nullptr, 4, /*always_stage=*/true, /*max_chunk_bytes=*/2 * sb1);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            if (!threw) {
                std::fprintf(stderr, "total allocation failure 9d did not throw std::bad_alloc\n");
                fs::remove(tmp);
                return 39;
            }
        }
    }

    // 10. Verify DXGI adapter selection (multi-GPU LUID matching, vendor fallback, software skip, strict vendor).
    {
        const uint8_t luid_igpu[8] = {1, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t luid_5060ti[8] = {0x12, 0x34, 0x56, 0x78, 0, 0, 0, 0};
        const uint8_t luid_3090[8] = {0x9a, 0xbc, 0xde, 0xf0, 0, 0, 0, 0};
        const uint8_t luid_sw[8] = {0xfe, 0, 0, 0, 0, 0, 0, 0};
        const uint8_t luid_zero[8] = {};
        const uint8_t luid_missing[8] = {0x55, 0x55, 0, 0, 0, 0, 0, 0};

        ik2::tier::DxgiAdapterCandidate cands[4]{};
        cands[0].vendor_id = 0x8086u;
        cands[0].dedicated_memory = 128ULL << 20;
        std::memcpy(cands[0].luid, luid_igpu, 8);
        cands[1].vendor_id = 0x10DEu;
        cands[1].dedicated_memory = 16ULL << 30;
        std::memcpy(cands[1].luid, luid_5060ti, 8);
        cands[2].vendor_id = 0x10DEu;
        cands[2].dedicated_memory = 24ULL << 30;
        std::memcpy(cands[2].luid, luid_3090, 8);
        cands[3].vendor_id = 0x1414u;
        cands[3].dedicated_memory = 64ULL << 30;
        cands[3].is_software = true;
        std::memcpy(cands[3].luid, luid_sw, 8);

        // Exact LUID picks the 16 GB NVIDIA GPU even when a larger 24 GB NVIDIA GPU is present.
        if (ik2::tier::select_dxgi_adapter_index(cands, 4, 0x10DEu, luid_5060ti, true) != 1) {
            std::fprintf(stderr, "DXGI LUID match failed to select 5060 Ti\n");
            fs::remove(tmp);
            return 40;
        }
        // All-zero or missing LUID falls back to largest matching vendor (24 GB NVIDIA).
        if (ik2::tier::select_dxgi_adapter_index(cands, 4, 0x10DEu, luid_zero, true) != 2 ||
            ik2::tier::select_dxgi_adapter_index(cands, 4, 0x10DEu, luid_missing, true) != 2) {
            std::fprintf(stderr, "DXGI vendor fallback failed\n");
            fs::remove(tmp);
            return 41;
        }
        // Software adapters are ignored even if their LUID matches.
        if (ik2::tier::select_dxgi_adapter_index(cands, 4, 0x10DEu, luid_sw, true) != 2) {
            std::fprintf(stderr, "DXGI software adapter was not skipped\n");
            fs::remove(tmp);
            return 42;
        }
        // Strict vendor requirement returns -1 instead of falling back to an unrelated vendor iGPU.
        if (ik2::tier::select_dxgi_adapter_index(cands, 4, 0x1002u, nullptr, true) != -1) {
            std::fprintf(stderr, "DXGI strict vendor failed to reject missing vendor\n");
            fs::remove(tmp);
            return 43;
        }
        // Non-strict mode preserves legacy fallback to the largest non-software adapter.
        if (ik2::tier::select_dxgi_adapter_index(cands, 4, 0x1002u, nullptr, false) != 2) {
            std::fprintf(stderr, "DXGI non-strict fallback failed\n");
            fs::remove(tmp);
            return 44;
        }
        if (ik2::tier::dxgi_node_index_from_mask(0u) != 0u ||
            ik2::tier::dxgi_node_index_from_mask(1u) != 0u ||
            ik2::tier::dxgi_node_index_from_mask(2u) != 1u ||
            ik2::tier::dxgi_node_index_from_mask(8u) != 3u) {
            std::fprintf(stderr, "DXGI node mask decoding failed\n");
            fs::remove(tmp);
            return 45;
        }
        // Non-Windows call remains a clean no-op without leaking Win32 symbols.
        ik2::tier::Win32DxgiVram dxgi_handle;
        ik2::tier::Win32DxgiVramInfo dxgi_info{};
        (void)dxgi_handle.open(0x10DEu, luid_5060ti, 1u, true);
        (void)dxgi_handle.query(dxgi_info);
        dxgi_handle.close();
    }

    // 11. Verify an exception thrown from wait_fence_fn during reserve_demote or fetch_batch
    //     leaves HostExpertStore slots and loc[] consistent without partial evictions or disk reads.
    {
        struct FenceAbort : std::runtime_error {
            using std::runtime_error::runtime_error;
        };
        ik2::tier::HostExpertStore store;
        const size_t sb0 = (eb_small[0] + eb_small[1] + eb_small[2] + 255) / 256 * 256;
        const size_t sb1 = (eb_large[0] + eb_large[1] + eb_large[2] + 255) / 256 * 256;
        const size_t ram_budget = 2 * sb0 + 2 * sb1;
        bool fail_wait = false;
        store.init({tmp.string()}, n_layers, E, locs, ram_budget, 2, true,
                   [](size_t n) { return static_cast<uint8_t*>(ik2::tier::aligned_alloc_bytes(64, n)); },
                   [](uint8_t* p) { ik2::tier::aligned_free_bytes(p); },
                   [&](uint64_t) {
                       if (fail_wait) throw FenceAbort("simulated doorbell stall in wait_fence");
                   },
                   4, /*always_stage=*/true);

        // Fill both slots of layer 0 with fenced experts 0 and 1.
        ik2::tier::HostExpertStore::BatchItem seed[] = {{0, 0}, {0, 1}};
        store.fetch_batch(seed, 2, /*fence_seq=*/7, [&](int, const uint8_t*, size_t) {});
        if (!store.has_in_ram(0, 0) || !store.has_in_ram(0, 1)) {
            std::fprintf(stderr, "fence abort test: seed failed\n");
            fs::remove(tmp);
            return 46;
        }

        // Case A: reserve_demote aborts inside wait_fence -> existing owners stay intact, no reserved leak.
        fail_wait = true;
        bool demote_threw = false;
        try {
            (void)store.reserve_demote(0, 2, [](int, int) { return 100; }, 4, true, store.next_tick());
        } catch (const FenceAbort&) {
            demote_threw = true;
        }
        if (!demote_threw || !store.has_in_ram(0, 0) || !store.has_in_ram(0, 1) || store.has_in_ram(0, 2)) {
            std::fprintf(stderr, "fence abort test: reserve_demote left inconsistent state\n");
            fs::remove(tmp);
            return 47;
        }

        // Case B: fetch_batch aborts inside wait_fence -> no disk read occurs and existing owners stay intact.
        const uint64_t disk_hits_before = store.disk_hits;
        bool fetch_threw = false;
        ik2::tier::HostExpertStore::BatchItem miss[] = {{0, 3}};
        try {
            store.fetch_batch(miss, 1, /*fence_seq=*/8, [&](int, const uint8_t*, size_t) {});
        } catch (const FenceAbort&) {
            fetch_threw = true;
        }
        if (!fetch_threw || store.disk_hits != disk_hits_before ||
            !store.has_in_ram(0, 0) || !store.has_in_ram(0, 1) || store.has_in_ram(0, 3)) {
            std::fprintf(stderr, "fence abort test: fetch_batch read disk or corrupted state\n");
            fs::remove(tmp);
            return 48;
        }
    }

    fs::remove(tmp);
    std::puts("direct I/O and 3-tier host expert store passed");
    return 0;
}
