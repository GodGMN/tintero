// GPU-served expert tables shared by startup and token graph replay.
struct ServedLayer {
    ik2::ServedSlots slots;
    uint8_t *cold, *cache;
    size_t bytes;
    int offset;
};

struct ServedExperts {
    std::vector<ServedLayer> layers;
    const uint8_t **device, **host;
    int *records, *published;
    int entries = 0;
    uint64_t hits = 0, misses = 0, copies = 0, refills = 0, loop_reuses = 0, miss_bytes = 0;
    bool core_pinned = false, decayed = true;
    ik2::ServedScores scores;
    std::vector<uint64_t> layer_misses;
    // Prompt chunks copy the experts they miss through a ring of kStageRing batches of kStageBatch slots: a batch is
    // copied while the one before it computes, and a slot is reused only after its batch has run.
    static constexpr int kStageBatch = 8, kStageRing = 3;
    uint8_t* stage = nullptr;
    size_t stage_slot = 0;
    cudaEvent_t stage_copied[kStageRing], stage_done[kStageRing];
    uint64_t stage_hits = 0, stage_misses = 0, stage_bytes = 0;

    static size_t stage_bytes_for(const Model& m) {
        size_t largest = 0;
        for (const Layer& ly : m.L) largest = std::max(largest, (ly.slot_bytes + 255) / 256 * 256);
        return largest * kStageBatch * kStageRing;
    }
    int experts = 0;
    // IK2_SERVED_OVERLAP (on): a visit's experts in VRAM compute while its missed ones are copied on side
    bool overlap = true;
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    const uint8_t **hit_blob = nullptr, **miss_blob = nullptr;
    // (an expert's table entry points into mapped host memory: it is not in VRAM)
    bool is_cold(int l, const uint8_t* p) const {
        const auto& s = layers[l];
        return p >= s.cold && p < s.cold + size_t(experts) * s.bytes;
    }

    void build_table(Layer& ly, ServedLayer& s, int E) {
        auto tab = host + s.offset;
        s.slots.write_table(tab, E, s.cold, s.cache, s.bytes);
        ly.tab_h.assign(tab, tab + E);
    }

    void init(Model& m, size_t budget, const std::vector<uint64_t>& counts = {}, bool staged_prompts = false) {
        const auto& c = m.c;
        experts = c.E;
        if (staged_prompts) {
            const size_t sb = stage_bytes_for(m);
            if (budget < sb) die("--cache-gb cannot hold the prompt staging ring");
            stage = dalloc<uint8_t>(sb);
            stage_slot = sb / (kStageBatch * kStageRing);
            for (int i = 0; i < kStageRing; ++i) {
                CU(cudaEventCreateWithFlags(&stage_copied[i], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&stage_done[i], cudaEventDisableTiming));
            }
            budget -= sb;
            std::printf("GPU-served prompts: staging ring of %d x %d slots (%.2f GiB)\n", kStageRing, kStageBatch,
                        sb / 1073741824.0);
        }
        overlap = !(getenv("IK2_SERVED_OVERLAP") && !std::atoi(getenv("IK2_SERVED_OVERLAP")));
        if (overlap) {
            int lo = 0, hi = 0;
            CU(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CU(cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, hi));
            CU(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
            hit_blob = dalloc<const uint8_t*>(c.K);
            miss_blob = dalloc<const uint8_t*>(c.K);
        }
        entries = c.n_layer * c.E + c.n_visit * c.K;
        device = dalloc<const uint8_t*>(entries);
        CU(cudaMallocHost(&host, entries * sizeof(*host)));
        records = dalloc<int>(c.n_visit * c.K);
        CU(cudaMallocHost(&published, c.n_visit * c.K * sizeof(int)));
        std::vector<size_t> layer_sb(c.n_layer, 0);
        std::vector<int> layer_vis(c.n_layer, 0);
        for (auto& v : m.V) ++layer_vis[v.l];
        for (int l = 0; l < c.n_layer; ++l) layer_sb[l] = m.L[l].slot_bytes;
        // IK2_SERVED_CORE=1 (off): every expert of the looped core stays in VRAM, when it fits. Its visits then never
        // miss and need no reserves, and the rest of the budget goes to the layers outside the loop. (Measured slower
        // on a 10.5 GiB budget, 26.0 vs 32.5 tok/s: a copied core expert is already reused on the later passes.)
        auto is_core = [&](int l) { return c.n_pass > 1 && l >= c.core0 && l < c.core1; };
        size_t core_bytes = 0, outer_reserve_bytes = 0, all_reserve_bytes = 0;
        for (int l = 0; l < c.n_layer; ++l) {
            if (is_core(l)) core_bytes += size_t(c.E) * layer_sb[l];
            else outer_reserve_bytes += size_t(c.K) * layer_vis[l] * layer_sb[l];
            all_reserve_bytes += size_t(c.K) * layer_vis[l] * layer_sb[l];
        }
        const char* core_env = getenv("IK2_SERVED_CORE");
        const bool want_core = c.n_pass > 1 && core_env && std::atoi(core_env);
        core_pinned = want_core && budget >= core_bytes + outer_reserve_bytes;
        if (core_env && std::atoi(core_env) && !core_pinned)
            std::printf("GPU-served experts: the looped core (%.2f GiB) does not fit the %.2f GiB budget; not pinned\n",
                        core_bytes / 1073741824.0, budget / 1073741824.0);
        const char* decay_env = getenv("IK2_SERVED_DECAY");
        decayed = !decay_env || std::atof(decay_env) > 0;
        std::vector<bool> pinned(c.n_layer, false);
        size_t reserve_bytes = all_reserve_bytes, fixed_bytes = 0;
        if (core_pinned) {
            for (int l = 0; l < c.n_layer; ++l) pinned[l] = is_core(l);
            reserve_bytes = outer_reserve_bytes, fixed_bytes = core_bytes;
        }
        if (budget < reserve_bytes + fixed_bytes) die("--cache-gb cannot hold the per-visit expert reserves");
        const bool have_profile = counts.size() == (size_t)c.n_layer * c.E;
        scores.init(c.n_layer, c.E, have_profile ? counts.data() : nullptr);
        if (decay_env && decayed) scores.decay = float(std::atof(decay_env));
        const auto hot_per_layer = ik2::allocate_served_hot_slots(
            layer_sb, layer_vis, c.E, budget - reserve_bytes - fixed_bytes, have_profile ? counts.data() : nullptr, pinned);
        int offset = 0, hot_min = c.E, hot_max = 0, hot_total = 0;
        for (int l = 0; l < c.n_layer; ++l) {
            auto& ly = m.L[l];
            const int hot = hot_per_layer[l];
            hot_min = std::min(hot_min, hot);
            hot_max = std::max(hot_max, hot);
            hot_total += hot;
            const int reserve = pinned[l] ? 0 : c.K * layer_vis[l];
            int n = hot + reserve;
            void* cold_vp = nullptr;
            CU(cudaHostGetDevicePointer(&cold_vp, const_cast<uint8_t*>(ly.host[0]), 0));
            uint8_t* cold = static_cast<uint8_t*>(cold_vp);
            if (ly.slot_bytes % 16) die("GPU-served experts require 16-byte aligned expert blobs");
            const auto initial_hot = ik2::rank_hot_experts(have_profile ? counts.data() + (size_t)l * c.E : nullptr, c.E, hot);
            layers.push_back({ik2::ServedSlots(n, reserve, initial_hot), cold, dalloc<uint8_t>(n * ly.slot_bytes), ly.slot_bytes, offset});
            auto& s = layers.back();
            for (int slot = 0; slot < hot; ++slot) {
                const int e = initial_hot[slot];
                CU(cudaMemcpy(s.cache + (size_t)slot * s.bytes, ly.host[0] + (size_t)e * s.bytes, s.bytes,
                              cudaMemcpyHostToDevice));
            }
            build_table(ly, s, c.E);
            ly.tab_blob = device + offset;
            for (int r = 0; r < 3; ++r)
                if (!ly.scale[r].empty()) ly.tab_sc[r] = dev_f32(ly.scale[r]);
            offset += c.E + reserve;
        }
        CU(cudaMemcpy(device, host, entries * sizeof(*host), cudaMemcpyHostToDevice));
        size_t hot_bytes = 0;
        for (int l = 0; l < c.n_layer; ++l) hot_bytes += size_t(hot_per_layer[l]) * layer_sb[l];
        int n_reserve = 0;
        for (const auto& s : layers) n_reserve += int(s.slots.reserve.size());
        std::printf("GPU-served experts: %d hot slots (%d..%d per layer, %s, %.2f GiB), %d visit reserves (%.2f GiB)%s; %s\n",
                    hot_total, hot_min, hot_max, have_profile ? "warmed from profile" : "cold", hot_bytes / 1073741824.0,
                    n_reserve, reserve_bytes / 1073741824.0, core_pinned ? ", looped core pinned" : "",
                    decayed ? "decayed-LFU refill" : "cumulative-count refill");
    }

    void finish(Model& m, Work& w) {
        const auto& c = m.c;
        if (w.use.empty()) w.use.assign(c.n_layer * c.E, 0), w.use_tot.assign(c.n_layer, 0);
        if (layer_misses.empty()) layer_misses.assign(c.n_layer, 0);
        bool changed = false;
        std::vector<bool> dirty(c.n_layer);
        if (decayed) scores.next_token();
        for (int v = 0; v < c.n_visit; ++v) {
            int l = m.V[v].l;
            auto& slots = layers[l].slots;
            for (int k = 0; k < c.K; ++k) {
                int record = published[v * c.K + k];
                int e = record < 0 ? ~record : record;
                ++w.use[l * c.E + e];
                if (decayed) scores.pick(l, e);
                if (record >= 0) {
                    ++hits;
                    if (m.L[l].tab_h[e] == layers[l].cold + e * layers[l].bytes) ++loop_reuses;
                } else {
                    ++misses;
                    ++copies;
                    ++layer_misses[l];
                    miss_bytes += layers[l].bytes;
                    slots.owner[slots.reserve[m.V[v].pass * c.K + k]] = e;
                    dirty[l] = changed = true;
                }
            }
            w.use_tot[l] += c.K;
        }
        if (!changed) return;
        for (int l = 0; l < c.n_layer; ++l) {
            if (!dirty[l]) continue;
            auto& s = layers[l];
            for (int slot : s.slots.reserve) refills += s.slots.owner[slot] >= 0;
            if (decayed) s.slots.refill(scores.layer(l));
            else s.slots.refill(w.use.data() + l * c.E);
            build_table(m.L[l], s, c.E);
        }
        CU(cudaMemcpyAsync(device, host, entries * sizeof(*host), cudaMemcpyHostToDevice, g_s));
    }
};

extern ServedExperts served;
