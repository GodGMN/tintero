#include "ik2_expert_warmup.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using ik2::ExpertCachePolicy;
using ik2::ExpertCacheTrace;

ExpertCacheTrace read_trace(std::istream& in) {
    constexpr int max_cells = 1 << 20;
    constexpr uint64_t max_slot_bytes = UINT64_MAX / (max_cells * 32ull);
    ExpertCacheTrace trace;
    auto& cache = trace.initial;
    std::string format;
    int layers, visits, pools;
    if (!(in >> format >> cache.E >> layers >> visits >> trace.picks >> pools) ||
        format != ik2::kExpertTraceFormat || cache.E < 1 || cache.E > max_cells ||
        layers < 1 || layers > max_cells / cache.E || visits < 1 || visits > max_cells / cache.E ||
        trace.picks < 1 || trace.picks > std::min(64, cache.E) || pools < 1 || pools > 4)
        throw std::runtime_error("invalid trace header");

    cache.layer_pool.resize(layers);
    trace.copy_bytes.resize(layers);
    std::vector<int> pool_experts(pools, 0);
    for (int l = 0; l < layers; ++l) {
        int p;
        if (!(in >> p >> trace.copy_bytes[l]) || p < 0 || p >= pools ||
            trace.copy_bytes[l] == 0 || trace.copy_bytes[l] > max_slot_bytes)
            throw std::runtime_error("invalid layer mapping");
        cache.layer_pool[l] = p;
        pool_experts[p] += cache.E;
    }
    trace.visits.resize(visits);
    for (int& l : trace.visits)
        if (!(in >> l) || l < 0 || l >= layers) throw std::runtime_error("invalid layer visit");

    cache.loc.assign(layers * cache.E, -1);
    cache.pools.resize(pools);
    for (int p = 0; p < pools; ++p) {
        auto& pool = cache.pools[p];
        int prob, main;
        if (!(in >> pool.n_slots >> pool.slot_bytes >> pool.prob_cap >> pool.ghost_seq >> prob >> main) ||
            pool.n_slots < trace.picks || pool.n_slots > pool_experts[p] ||
            pool.slot_bytes == 0 || pool.slot_bytes > max_slot_bytes ||
            pool.prob_cap < 1 || pool.prob_cap > pool.n_slots || pool.ghost_seq == 0 ||
            pool.ghost_seq > UINT64_MAX - max_cells * 32ull ||
            prob < 0 || prob > pool.n_slots || main < 0 || main > pool.n_slots - prob)
            throw std::runtime_error("invalid pool");
        pool.n_active = pool.n_slots;
        pool.owner.assign(pool.n_slots, -1);
        pool.qid.assign(pool.n_slots, 0);
        pool.freq.assign(pool.n_slots, 0);
        pool.used.assign(pool.n_slots, 0);
        pool.sseq.assign(pool.n_slots, 0);
        pool.prev.assign(pool.n_slots, -1);
        pool.next.assign(pool.n_slots, -1);
        for (int s = 0; s < prob + main; ++s) {
            int idx, freq;
            if (!(in >> idx >> freq) || idx < 0 || idx >= int(cache.loc.size()) ||
                cache.layer_pool[idx / cache.E] != p || cache.loc[idx] >= 0 ||
                freq < 0 || freq > ExpertCachePolicy::kMaxFreq)
                throw std::runtime_error("invalid resident expert");
            pool.owner[s] = idx;
            pool.freq[s] = uint8_t(freq);
            cache.loc[idx] = s;
            cache.push_back(pool, s < prob ? 1 : 2, s);
        }
        cache.rebuild_free(pool);
    }
    for (int l = 0; l < layers; ++l)
        if (trace.copy_bytes[l] > cache.pools[cache.layer_pool[l]].slot_bytes)
            throw std::runtime_error("expert exceeds its slot size");
    cache.ghost_at.resize(cache.loc.size());
    trace.tail.resize(cache.loc.size());
    for (int idx = 0; idx < int(cache.loc.size()); ++idx) {
        const auto& pool = cache.pools[cache.layer_pool[idx / cache.E]];
        if (!(in >> cache.ghost_at[idx]) || cache.ghost_at[idx] >= pool.ghost_seq)
            throw std::runtime_error("invalid ghost entry");
    }
    for (unsigned& count : trace.tail)
        if (!(in >> count) || count > ik2::kExpertWarmupTail * unsigned(visits))
            throw std::runtime_error("invalid prefill count");

    for (size_t w = 0; w < trace.decode.size(); ++w) {
        auto& window = trace.decode[w];
        if (!(in >> window.steps) || window.steps < 0 || window.steps == 1 ||
            window.steps > ik2::kExpertTraceWindows[w] || (w == 0 && window.steps == 0) ||
            (w > 0 && window.steps > 0 && trace.decode[w - 1].steps != ik2::kExpertTraceWindows[w - 1]))
            throw std::runtime_error("invalid decode window");
        if (!window.steps) continue;
        window.counts.resize(visits * cache.E);
        for (int v = 0; v < visits; ++v) {
            int total = 0;
            for (int e = 0; e < cache.E; ++e) {
                unsigned& count = window.counts[size_t(v) * cache.E + e];
                if (!(in >> count) || count > unsigned(window.steps))
                    throw std::runtime_error("invalid decode count");
                total += int(count);
            }
            if (total != trace.picks * window.steps) throw std::runtime_error("invalid decode pick total");
        }
    }
    if ((in >> std::ws).peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing trace data");
    return trace;
}

struct Traffic {
    uint64_t hits = 0, misses = 0, copied = 0, evicted = 0;

    void access(ExpertCachePolicy& cache, int layer, int expert, size_t bytes) {
        const int idx = layer * cache.E + expert;
        auto& pool = cache.pools[cache.layer_pool[layer]];
        if (const int slot = cache.loc[idx]; slot >= 0) {
            ++hits;
            cache.hit(pool, slot, cache.tick);
            return;
        }
        auto busy = [](int) { return false; };
        const int slot = cache.try_slot(pool, cache.tick, busy);
        if (slot < 0) throw std::runtime_error("no slot available during replay");
        ++misses;
        copied += bytes;
        if (cache.insert(pool, slot, idx, cache.tick, true)) evicted += pool.slot_bytes;
    }

    void report(std::string_view label) const {
        std::cout << label << ": " << hits << " hits, " << misses << " misses, " << copied
                  << " copied bytes, " << evicted << " evicted slot bytes\n";
    }
};

void compare(const ExpertCacheTrace& trace, uint64_t budget) {
    auto baseline = trace.initial;
    auto warmed = baseline;
    uint64_t warm_bytes = 0, warm_evicted = 0;
    const auto copies = ik2::plan_expert_warmup(warmed, trace.tail, trace.copy_bytes, budget);
    for (auto copy : copies) {
        const int layer = copy.index / warmed.E;
        auto& pool = warmed.pools[warmed.layer_pool[layer]];
        if (ik2::install_expert_warmup(warmed, pool, copy)) warm_evicted += pool.slot_bytes;
        warm_bytes += trace.copy_bytes[layer];
    }
    std::cout << "preload: " << copies.size() << " copies, " << warm_bytes << " copied bytes, "
              << warm_evicted << " evicted slot bytes\n";

    std::vector<int> order(baseline.E);
    Traffic total_base, total_warm{0, 0, warm_bytes, warm_evicted};
    for (size_t w = 0; w < trace.decode.size(); ++w) {
        const auto& window = trace.decode[w];
        if (!window.steps) continue;
        auto remaining = window.counts;
        Traffic base, warm;
        for (int step = 0; step < window.steps; ++step) {
            for (size_t v = 0; v < trace.visits.size(); ++v) {
                const int layer = trace.visits[v];
                auto* counts = remaining.data() + v * baseline.E;
                std::iota(order.begin(), order.end(), 0);
                // Distribute each visit's histogram over distinct picks per step.
                std::partial_sort(order.begin(), order.begin() + trace.picks, order.end(), [&](int a, int b) {
                    return counts[a] == counts[b] ? a < b : counts[a] > counts[b];
                });
                std::sort(order.begin(), order.begin() + trace.picks);
                ++baseline.tick;
                ++warmed.tick;
                for (int i = 0; i < trace.picks; ++i) {
                    const int expert = order[i];
                    --counts[expert];
                    base.access(baseline, layer, expert, trace.copy_bytes[layer]);
                    warm.access(warmed, layer, expert, trace.copy_bytes[layer]);
                }
            }
        }
        std::cout << "window " << w + 1 << ": " << window.steps << " reconstructed decode steps\n";
        base.report("baseline");
        warm.report("warmed");
        total_base.copied += base.copied;
        total_base.evicted += base.evicted;
        total_base.hits += base.hits;
        total_base.misses += base.misses;
        total_warm.copied += warm.copied;
        total_warm.evicted += warm.evicted;
        total_warm.hits += warm.hits;
        total_warm.misses += warm.misses;
    }
    total_base.report("baseline total");
    total_warm.report("warmed total with preload");
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t budget = 0;
    if (argc != 3 || !ik2::parse_expert_budget(argv[2], budget)) {
        std::cerr << "usage: expert_cache_sim TRACE BUDGET_MIB\n";
        return 2;
    }
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error("cannot open trace");
        compare(read_trace(in), budget);
    } catch (const std::runtime_error& error) {
        std::cerr << "expert_cache_sim: " << error.what() << '\n';
        return 1;
    }
}
