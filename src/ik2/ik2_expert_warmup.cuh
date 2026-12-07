// Included by ik2_main.cu inside ik2::engine.

ExpertWarmupExperiment expert_warmup;

void ExpertWarmupExperiment::begin_prefill(const Model& model, int reused, int end, int max_new) {
    if ((!budget && trace_path.empty()) || reused >= end || max_new < 2) return;
    phase = Phase::Prefill;
    tail_start = std::max(reused, end - kExpertWarmupTail);
    trace.tail.assign(size_t(model.c.n_layer) * model.c.E, 0);
    for (const auto& layer : model.L)
        trace.copy_bytes.push_back(layer.host_contig ? layer.slot_bytes : layer.eb[0] + layer.eb[1] + layer.eb[2]);
}

void ExpertWarmupExperiment::routes(const Config& c, int visit, int layer, int pos, int rows, const int* experts) {
    if (phase == Phase::Prefill && pos + rows > tail_start) {
        auto* counts = trace.tail.data() + size_t(layer) * c.E;
        for (int i = std::max(0, tail_start - pos) * c.K; i < rows * c.K; ++i) ++counts[experts[i]];
    } else if (measuring && !trace_path.empty()) {
        auto& window = trace.decode[steps >= kExpertTraceWindows[0]];
        auto* counts = window.counts.data() + size_t(visit) * c.E;
        for (int i = 0; i < c.K; ++i) ++counts[experts[i]];
    }
}

bool ExpertWarmupExperiment::begin_decode(const Model& model, ExpertCache& cache) {
    if (phase == Phase::Ready) {
        for (const auto& pool : cache.pools) {
            if (pool.n_active != pool.n_slots ||
                std::any_of(pool.used.begin(), pool.used.end(), [&](uint64_t t) { return t > cache.tick; })) {
                finish();
                return false;
            }
        }
        if (!trace_path.empty()) {
            trace.initial = cache;
            trace.picks = model.c.K;
            for (const auto& visit : model.V) trace.visits.push_back(visit.l);
            for (auto& window : trace.decode) window.counts.assign(trace.visits.size() * model.c.E, 0);
        }
        if (budget) {
            const double start = now();
            const auto copies = plan_expert_warmup(cache, trace.tail, trace.copy_bytes, budget);
            const uint64_t before = cache.bytes_up;
            uint64_t evicted = 0;
            if (!copies.empty()) {
                // Both streams can still reference prefill slots. Publish warmed weights before decode.
                CU(cudaStreamSynchronize(g_s));
                CU(cudaStreamSynchronize(g_cs));
                for (auto copy : copies) {
                    const int layer = copy.index / cache.E;
                    auto& pool = cache.pools[cache.layer_pool[layer]];
                    if (install_expert_warmup(cache, pool, copy)) evicted += pool.slot_bytes;
                    auto* dst = pool.data + size_t(copy.slot) * pool.slot_bytes;
                    cache.copy_in(model.L[layer], layer, copy.index % cache.E, dst, g_cs);
                }
                CU(cudaStreamSynchronize(g_cs));
            }
            std::fprintf(stderr, "expert preload: %zu copies, %llu bytes, %llu evicted slot bytes, %.3f ms\n",
                         copies.size(), (unsigned long long)(cache.bytes_up - before), (unsigned long long)evicted,
                         (now() - start) * 1e3);
        }
        if (trace_path.empty()) trace = {};
        phase = Phase::Decode;
    }
    if (phase != Phase::Decode || steps >= kExpertTraceWindows[0] + kExpertTraceWindows[1]) return false;
    measuring = true;
    step_start = {cache.hits, cache.misses, cache.bytes_up, cache.evicted_bytes, now() * 1e3};
    return true;
}

void ExpertWarmupExperiment::end_decode(const ExpertCache& cache) {
    auto& stats = observed[steps > 0];
    stats.ms += now() * 1e3 - step_start.ms;
    stats.hits += cache.hits - step_start.hits;
    stats.misses += cache.misses - step_start.misses;
    stats.copied += cache.bytes_up - step_start.copied;
    stats.evicted += cache.evicted_bytes - step_start.evicted;
    if (!trace_path.empty()) ++trace.decode[steps >= kExpertTraceWindows[0]].steps;
    ++steps;
    measuring = false;
}

void ExpertWarmupExperiment::finish() {
    if (phase == Phase::Idle) return;
    for (int i = 0; i < std::min(steps, 2); ++i) {
        const auto& stats = observed[i];
        std::fprintf(stderr, "expert decode %s: %d steps, %.3f ms total, %llu hits, %llu misses, "
                             "%llu copied bytes, %llu evicted slot bytes\n",
                     i == 0 ? "first" : "following", i == 0 ? 1 : steps - 1, stats.ms,
                     (unsigned long long)stats.hits, (unsigned long long)stats.misses,
                     (unsigned long long)stats.copied, (unsigned long long)stats.evicted);
    }
    if (!trace_path.empty()) {
        if (trace.decode[0].steps < 2) {
            std::fprintf(stderr, "expert cache trace requires at least two decode steps\n");
        } else {
            std::ofstream out(trace_path);
            const bool written = write_expert_cache_trace(out, trace);
            out.close();
            if (!written || !out) std::fprintf(stderr, "could not write expert cache trace\n");
        }
    }
    trace = {};
    observed = {};
    step_start = {};
    steps = 0;
    tail_start = 0;
    measuring = false;
    phase = Phase::Idle;
}
