// GPU-served expert tables shared by startup and token graph replay.
struct ServedLayer {
    ik2::ServedSlots slots;
    ik2::ServedHotPool pool;
    uint8_t *cold = nullptr, *cache = nullptr;
    size_t bytes = 0;
    int offset = 0;
    int visits = 1;
    bool is_core = false;
#ifndef STRATA_USE_HIP
    std::unique_ptr<qwen4::ElasticBuf> cache_vmm;
#endif
};

struct ServedExperts {
    std::vector<ServedLayer> layers;
    const uint8_t **device = nullptr, **host = nullptr;
    int *records = nullptr, *published = nullptr;
    int entries = 0;
    uint64_t hits = 0, misses = 0, copies = 0, refills = 0, loop_reuses = 0, miss_bytes = 0;
    int hot_slots = 0;           // experts placed in VRAM hot slots at startup
    size_t vram_bytes = 0;       // VRAM for the hot slots and the miss arena / visit reserves at startup
    uint64_t direct_promos = 0, d2d_promos = 0, h2d_promos = 0, pruned = 0;
    bool core_pinned = false, decayed = true;
    bool arena_mode = true;
    bool direct_fetch = false;
    bool vmm_enabled = false;
    float direct_margin = 0.0f;
    ik2::ServedScores scores;
    std::vector<uint64_t> layer_misses;

    // Prompt chunks copy the experts they miss through a ring of kStageRing batches of kStageBatch slots: a batch is
    // copied while the one before it computes, and a slot is reused only after its batch has run.
    // In arena_mode, `stage` aliases `arena_pool` so prefill staging costs zero extra VRAM.
    static constexpr int kStageBatch = 8, kStageRing = 3;
    uint8_t* stage = nullptr;
    size_t stage_slot = 0;
    int stage_slots = 0;
    cudaEvent_t stage_copied[kStageRing] = {}, stage_done[kStageRing] = {};
    uint64_t stage_hits = 0, stage_misses = 0, stage_bytes = 0;

    // Shared miss arena (for looped-core cross-pass reuse) + K-slot scratch (for outer layers,
    // final core pass, and arena overflow). Eliminates the ~1.88 GiB per-visit reserve tax.
    uint8_t* arena_pool = nullptr;
    uint8_t* arena_buf = nullptr;
    uint8_t* scratch_buf = nullptr;
    size_t arena_slot_stride = 0;
    int arena_cap = 0;
    int* arena_next = nullptr;
    int *arena_slots_d = nullptr, *arena_slots_h = nullptr;
    uint8_t** dst_ptrs_d = nullptr;

    // Direct fetch-admission tables uploaded at end of each token (a few KB total):
    // coldest resident candidates per layer, pre-token scores, and per-token claimed victim bitmasks.
    ik2::ServedLayerVictims *victims_d = nullptr, *victims_h = nullptr;
    float *scores_d = nullptr, *scores_h = nullptr;
    uint32_t* direct_used_d = nullptr;
    int top_k = 0;

    // Opt-in GPU-side cold-expert pruning with L2-RMS renormalization (default OFF: all 0).
    int cold_min = 0, cold_cap = 0, cold_first_layer = 0, cold_last_pad = 0;
    float cold_mass = 0.0f;

    // Coalesced VRAM staging metadata for multi-token verify blocks (fast_block_launches).
    const uint8_t** block_tab = nullptr;        // [E] effective per-visit blob table (device)
    int* block_records = nullptr;               // [n_visit * kBlockMax * K] per-pick hit/miss records (device)
    int* block_published = nullptr;             // [n_visit * kBlockMax * K] pinned host copy
    int* block_arena_slots_d = nullptr;         // [n_visit * kBlockMax * K] arena slot or -1 (device, arena_mode)
    int* block_arena_slots_h = nullptr;         // [n_visit * kBlockMax * K] pinned host copy (arena_mode)
    int* block_copy_e = nullptr;                // [kBlockMax * K] deduplicated cold expert ids to copy (device)
    uint8_t** block_copy_dst = nullptr;         // [kBlockMax * K] staging destinations for block_copy_e (device)
    int* block_copy_count = nullptr;            // [1] count of unique cold experts to copy on this visit (device)
    int max_block_tokens = 0;                   // max T in [0..kBlockMax] guaranteed to fit per-visit VRAM staging

    static size_t stage_bytes_for(const Model& m) {
        size_t largest = 0;
        for (const Layer& ly : m.L) largest = std::max(largest, (ly.slot_bytes + 255) / 256 * 256);
        return largest * kStageBatch * kStageRing;
    }
    int experts = 0;
    static bool overlap_enabled() {
        const char* value = getenv("IK2_SERVED_OVERLAP");
#ifdef STRATA_USE_HIP
        // Default to single-stream hipGraph capture.
        return value && std::atoi(value) != 0;
#else
        return !value || std::atoi(value) != 0;
#endif
    }

    // IK2_SERVED_OVERLAP: a visit's experts in VRAM compute while its missed ones are copied on side
    bool overlap = true;
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    const uint8_t **hit_blob = nullptr, **miss_blob = nullptr;

    bool block_ready() const {
        return max_block_tokens >= 2 && block_tab && block_records && block_published &&
               block_copy_e && block_copy_dst && block_copy_count &&
               (!arena_mode || (block_arena_slots_d && block_arena_slots_h));
    }

    int block_extra_stage_slots(int K) const {
        if (arena_mode) return scratch_buf ? K : 0;
        return stage ? (kStageBatch * kStageRing) : 0;
    }

    void init_block_staging(const Model& m, size_t lg_bytes) {
        const auto& c = m.c;
        std::vector<size_t> layer_sb(c.n_layer, 0);
        for (int l = 0; l < c.n_layer; ++l) layer_sb[l] = m.L[l].slot_bytes;
        max_block_tokens = ik2::served_max_block_tokens(
            layer_sb, c.E, c.K, lg_bytes, block_extra_stage_slots(c.K), kBlockMax);
        if (max_block_tokens < 2) return;
        const size_t max_picks = size_t(c.n_visit) * kBlockMax * c.K;
        const size_t max_visit_picks = size_t(kBlockMax) * c.K;
        block_tab = dalloc<const uint8_t*>(c.E);
        block_records = dalloc<int>(max_picks);
        CU(cudaMallocHost(&block_published, max_picks * sizeof(int)));
        if (arena_mode) {
            block_arena_slots_d = dalloc<int>(max_picks);
            CU(cudaMallocHost(&block_arena_slots_h, max_picks * sizeof(int)));
        }
        block_copy_e = dalloc<int>(max_visit_picks);
        block_copy_dst = dalloc<uint8_t*>(max_visit_picks);
        block_copy_count = dalloc<int>(1);
    }

    bool is_cold(int l, const uint8_t* p) const {
        const auto& s = layers[l];
        return p >= s.cold && p < s.cold + size_t(experts) * s.bytes;
    }

    bool cold_prune_for_layer(int l, int n_layer) const {
        if (cold_min <= 0 && cold_cap <= 0 && cold_mass <= 0.0f) return false;
        if (l < cold_first_layer || l >= n_layer - cold_last_pad) return false;
        return true;
    }

    void build_table(Layer& ly, ServedLayer& s, int E) {
        auto tab = host + s.offset;
        if (arena_mode) s.pool.write_table(tab, E, s.cold, s.cache, s.bytes);
        else s.slots.write_table(tab, E, s.cold, s.cache, s.bytes);
        ly.tab_h.assign(tab, tab + E);
    }

    float direct_score_decay() const { return decayed ? scores.decay : 1.0f; }
    float direct_score_cap() const { return decayed ? scores.cap : 1e30f; }

    // Rebuild per-layer victim candidate lists and upload them alongside current expert scores
    // so the CUDA-graph pick splitter can write hot misses straight into cold VRAM victim slots.
    void refresh_direct_meta(int n_layer, const std::vector<uint32_t>* use_counts, cudaStream_t stream) {
        if (!direct_fetch) return;
        const int E = experts;
        for (int l = 0; l < n_layer; ++l) {
            float* dst_sc = scores_h + size_t(l) * E;
            if (decayed) {
                const float* src_sc = scores.layer(l);
                std::copy(src_sc, src_sc + E, dst_sc);
            } else if (use_counts && use_counts->size() >= size_t(n_layer) * E) {
                const uint32_t* src_u = use_counts->data() + size_t(l) * E;
                for (int e = 0; e < E; ++e) dst_sc[e] = float(src_u[e]);
            }
            const auto& s = layers[l];
            const int max_v = std::min(ik2::kServedMaxVictims, std::max(2 * top_k, s.visits * top_k));
            victims_h[l] = s.pool.build_victims(dst_sc, max_v);
        }
        const size_t vbytes = size_t(n_layer) * sizeof(ik2::ServedLayerVictims);
        const size_t sbytes = size_t(n_layer) * size_t(E) * sizeof(float);
        if (stream) {
            CU(cudaMemcpyAsync(victims_d, victims_h, vbytes, cudaMemcpyHostToDevice, stream));
            CU(cudaMemcpyAsync(scores_d, scores_h, sbytes, cudaMemcpyHostToDevice, stream));
        } else {
            CU(cudaMemcpy(victims_d, victims_h, vbytes, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(scores_d, scores_h, sbytes, cudaMemcpyHostToDevice));
        }
    }

    void init(Model& m, size_t budget, const std::vector<uint64_t>& counts = {}, bool staged_prompts = false,
              bool enable_vmm = false) {
        const auto& c = m.c;
        experts = c.E;
        top_k = c.K;
        arena_mode = !(getenv("IK2_SERVED_ARENA") && !std::atoi(getenv("IK2_SERVED_ARENA")));
        const bool want_direct =
            !(getenv("IK2_SERVED_DIRECT_FETCH") && !std::atoi(getenv("IK2_SERVED_DIRECT_FETCH")));
        if (const char* v = getenv("IK2_SERVED_DIRECT_MARGIN")) {
            direct_margin = std::max(0.0f, float(std::atof(v)));
        }

        // Opt-in cold-expert pruning knobs (default OFF: lossless).
        if (const char* v = getenv("IK2_COLD_MIN")) cold_min = std::clamp(std::atoi(v), 0, c.K);
        if (const char* v = getenv("IK2_COLD_CAP")) cold_cap = std::clamp(std::atoi(v), 0, c.K);
        if (const char* v = getenv("IK2_COLD_MASS")) cold_mass = std::clamp(float(std::atof(v)), 0.0f, 1.0f);
        if (const char* v = getenv("IK2_COLD_FIRST_LAYER")) cold_first_layer = std::max(0, std::atoi(v));
        if (const char* v = getenv("IK2_COLD_LAST_PAD")) cold_last_pad = std::max(0, std::atoi(v));

        size_t largest = 0;
        for (const Layer& ly : m.L) largest = std::max(largest, (ly.slot_bytes + 255) / 256 * 256);

        std::vector<size_t> layer_sb(c.n_layer, 0);
        std::vector<int> layer_vis(c.n_layer, 0);
        for (auto& v : m.V) ++layer_vis[v.l];
        for (int l = 0; l < c.n_layer; ++l) layer_sb[l] = m.L[l].slot_bytes;
        auto is_core = [&](int l) { return c.n_pass > 1 && l >= c.core0 && l < c.core1; };

        if (arena_mode) {
            // Compute shared miss arena capacity: only looped-core passes 0..n_pass-2 can reuse a miss.
            int reusable_picks = 0;
            for (const auto& v : m.V) {
                if (is_core(v.l) && v.pass + 1 < c.n_pass) reusable_picks += c.K;
            }
            int default_arena = reusable_picks > 0 ? std::min(48, reusable_picks) : 0;
            if (const char* v = getenv("IK2_SERVED_ARENA_SLOTS")) {
                default_arena = std::clamp(std::atoi(v), 0, reusable_picks);
            }
            // Respect tight budgets: keep at least c.K scratch slots, scale arena down if needed.
            const int stage_min = staged_prompts ? (kStageBatch * kStageRing) : 0;
            const int min_pool_slots = std::max(c.K, stage_min);
            if (largest > 0 && budget < size_t(min_pool_slots) * largest) {
                die("--cache-gb cannot hold the shared expert scratch/staging pool");
            }
            // Leave at least 50% of budget for hot slots when possible.
            const int max_arena_by_budget = largest > 0
                ? std::max(0, int((budget / 2) / largest) - c.K)
                : default_arena;
            arena_cap = std::min(default_arena, max_arena_by_budget);
            const int total_pool_slots = std::max(c.K + arena_cap, stage_min);
            arena_slot_stride = largest;
            const size_t pool_bytes = size_t(total_pool_slots) * arena_slot_stride;
            arena_pool = dalloc<uint8_t>(pool_bytes);
            scratch_buf = arena_pool;
            arena_buf = arena_cap > 0 ? (arena_pool + size_t(c.K) * arena_slot_stride) : nullptr;
            arena_next = dalloc<int>(1);
            arena_slots_d = dalloc<int>(c.n_visit * c.K);
            CU(cudaMallocHost(&arena_slots_h, c.n_visit * c.K * sizeof(int)));
            dst_ptrs_d = dalloc<uint8_t*>(c.K);
            budget -= pool_bytes;
            if (staged_prompts) {
                stage = arena_pool;
                stage_slot = arena_slot_stride;
                stage_slots = total_pool_slots;
                for (int i = 0; i < kStageRing; ++i) {
                    CU(cudaEventCreateWithFlags(&stage_copied[i], cudaEventDisableTiming));
                    CU(cudaEventCreateWithFlags(&stage_done[i], cudaEventDisableTiming));
                }
            }
        } else if (staged_prompts) {
            const size_t sb = stage_bytes_for(m);
            if (budget < sb) die("--cache-gb cannot hold the prompt staging ring");
            stage = dalloc<uint8_t>(sb);
            stage_slot = sb / (kStageBatch * kStageRing);
            stage_slots = kStageBatch * kStageRing;
            for (int i = 0; i < kStageRing; ++i) {
                CU(cudaEventCreateWithFlags(&stage_copied[i], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&stage_done[i], cudaEventDisableTiming));
            }
            budget -= sb;
            std::printf("GPU-served prompts: staging ring of %d x %d slots (%.2f GiB)\n", kStageRing, kStageBatch,
                        sb / 1073741824.0);
        }

        overlap = overlap_enabled();
        if (overlap) {
            int lo = 0, hi = 0;
            CU(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CU(cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, hi));
            CU(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
            hit_blob = dalloc<const uint8_t*>(c.K);
            miss_blob = dalloc<const uint8_t*>(c.K);
        }

        entries = arena_mode ? (c.n_layer * c.E) : (c.n_layer * c.E + c.n_visit * c.K);
        device = dalloc<const uint8_t*>(entries);
        CU(cudaMallocHost(&host, entries * sizeof(*host)));
        records = dalloc<int>(c.n_visit * c.K);
        CU(cudaMallocHost(&published, c.n_visit * c.K * sizeof(int)));

        size_t core_bytes = 0, outer_reserve_bytes = 0, all_reserve_bytes = 0;
        for (int l = 0; l < c.n_layer; ++l) {
            if (is_core(l)) core_bytes += size_t(c.E) * layer_sb[l];
            else if (!arena_mode) outer_reserve_bytes += size_t(c.K) * layer_vis[l] * layer_sb[l];
            if (!arena_mode) all_reserve_bytes += size_t(c.K) * layer_vis[l] * layer_sb[l];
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

#ifndef STRATA_USE_HIP
        vmm_enabled = arena_mode && enable_vmm && qwen4::ElasticBuf::supported(0);
        const size_t vmm_gran = vmm_enabled ? qwen4::ElasticBuf::min_granularity(0) : 0;
        const size_t vmm_chunk = vmm_enabled ? std::max(vmm_gran, size_t(8) << 20) : 0;
#else
        (void)enable_vmm;
        vmm_enabled = false;
#endif

        layers.reserve(c.n_layer);
        int offset = 0, hot_min = c.E, hot_max = 0, hot_total = 0;
        for (int l = 0; l < c.n_layer; ++l) {
            auto& ly = m.L[l];
            const int hot = hot_per_layer[l];
            hot_min = std::min(hot_min, hot);
            hot_max = std::max(hot_max, hot);
            hot_total += hot;
            const int reserve = (arena_mode || pinned[l]) ? 0 : c.K * layer_vis[l];
            int n = hot + reserve;
            uint8_t* cold = ly.mapped_experts;
            if (ly.slot_bytes % 16) die("GPU-served experts require 16-byte aligned expert blobs");
            const auto initial_hot = ik2::rank_hot_experts(have_profile ? counts.data() + (size_t)l * c.E : nullptr, c.E, hot);

            ServedLayer sl;
            sl.cold = cold;
            sl.bytes = ly.slot_bytes;
            sl.offset = offset;
            sl.visits = layer_vis[l];
            sl.is_core = is_core(l);
            const size_t cache_bytes = size_t(n) * ly.slot_bytes;
#ifndef STRATA_USE_HIP
            if (vmm_enabled && cache_bytes > 0) {
                sl.cache_vmm = std::make_unique<qwen4::ElasticBuf>();
                sl.cache_vmm->reserve_vmm(cache_bytes, vmm_chunk, 0);
                if (!sl.cache_vmm->resize(cache_bytes)) die("GPU-served experts: out of VRAM mapping elastic hot pool");
                sl.cache = sl.cache_vmm->as<uint8_t>();
            } else
#endif
            {
                sl.cache = cache_bytes > 0 ? dalloc<uint8_t>(cache_bytes) : nullptr;
            }
            if (arena_mode) {
                sl.pool.init(hot, hot, c.E, initial_hot);
            } else {
                sl.slots = ik2::ServedSlots(n, reserve, initial_hot);
            }
            layers.push_back(std::move(sl));
            auto& s = layers.back();
            for (int slot = 0; slot < hot; ++slot) {
                const int e = initial_hot[slot];
                CU(cudaMemcpy(s.cache + (size_t)slot * s.bytes, ly.host[0] + (size_t)e * s.bytes, s.bytes,
                              cudaMemcpyHostToDevice));
            }
            build_table(ly, s, c.E);
            ly.tab_blob = device + offset;
            for (int r = 0; r < 3; ++r)
                if (!ly.tab_sc[r] && !ly.scale[r].empty()) ly.tab_sc[r] = dev_f32(ly.scale[r]);
            offset += c.E + reserve;
        }
        CU(cudaMemcpy(device, host, entries * sizeof(*host), cudaMemcpyHostToDevice));
        size_t hot_bytes = 0;
        for (int l = 0; l < c.n_layer; ++l) hot_bytes += size_t(hot_per_layer[l]) * layer_sb[l];
        hot_slots = hot_total;
        direct_fetch = arena_mode && want_direct && hot_total > 0;
        if (direct_fetch) {
            victims_d = dalloc<ik2::ServedLayerVictims>(c.n_layer);
            CU(cudaMallocHost(&victims_h, size_t(c.n_layer) * sizeof(ik2::ServedLayerVictims)));
            scores_d = dalloc<float>(size_t(c.n_layer) * c.E);
            CU(cudaMallocHost(&scores_h, size_t(c.n_layer) * c.E * sizeof(float)));
            std::fill(scores_h, scores_h + size_t(c.n_layer) * c.E, 0.0f);
            direct_used_d = dalloc<uint32_t>(c.n_layer);
            CU(cudaMemset(direct_used_d, 0, size_t(c.n_layer) * sizeof(uint32_t)));
            refresh_direct_meta(c.n_layer, nullptr, nullptr);
        }
        if (arena_mode) {
            const size_t pool_bytes = size_t(std::max(c.K + arena_cap, staged_prompts ? (kStageBatch * kStageRing) : 0)) *
                                      arena_slot_stride;
            vram_bytes = hot_bytes + pool_bytes;
            const double pool_gib = double(pool_bytes) / 1073741824.0;
            std::printf("GPU-served experts: %d hot slots (%d..%d/layer, %s, %.2f GiB), shared arena%s%s (%d arena + %d scratch, %.2f GiB%s); %s\n",
                        hot_total, hot_min, hot_max, have_profile ? "warmed from profile" : "cold",
                        hot_bytes / 1073741824.0, vmm_enabled ? " + VMM" : "",
                        direct_fetch ? " + direct-fetch" : "", arena_cap, c.K, pool_gib,
                        staged_prompts ? ", shared w/ prefill stage" : "",
                        decayed ? "decayed-LFU" : "cumulative-LFU");
            if (cold_min > 0 || cold_cap > 0 || cold_mass > 0.0f) {
                std::printf("GPU-served cold-expert pruning (L2-RMS renorm): min=%d, cap=%d, mass=%.2f, layers=%d..%d\n",
                            cold_min, cold_cap, cold_mass, cold_first_layer, c.n_layer - 1 - cold_last_pad);
            }
        } else {
            int n_reserve = 0;
            for (const auto& s : layers) n_reserve += int(s.slots.reserve.size());
            vram_bytes = hot_bytes + reserve_bytes;
            std::printf("GPU-served experts: %d hot slots (%d..%d per layer, %s, %.2f GiB), %d visit reserves (%.2f GiB)%s; %s\n",
                        hot_total, hot_min, hot_max, have_profile ? "warmed from profile" : "cold", hot_bytes / 1073741824.0,
                        n_reserve, reserve_bytes / 1073741824.0, core_pinned ? ", looped core pinned" : "",
                        decayed ? "decayed-LFU refill" : "cumulative-count refill");
        }
    }

    // Release hot-expert VRAM chunks via elastic VMM when KV cache grows past floor.
    size_t shrink_hot_vram(Model& m, size_t need_bytes) {
#ifndef STRATA_USE_HIP
        if (!vmm_enabled || !arena_mode || need_bytes == 0) return 0;
        CU(cudaStreamSynchronize(g_s));
        if (side) CU(cudaStreamSynchronize(side));
        const int E = m.c.E;
        size_t freed = 0;
        std::vector<bool> touched(layers.size(), false);
        // Prefer shrinking outer layers first, then lowest visit count, then largest active hot pool.
        while (freed < need_bytes) {
            int pick = -1;
            for (int l = 0; l < int(layers.size()); ++l) {
                const auto& s = layers[l];
                if (!s.cache_vmm || s.pool.active <= 2) continue;
                if (pick < 0) {
                    pick = l;
                } else {
                    const auto& p = layers[pick];
                    if (s.is_core != p.is_core) {
                        if (!s.is_core) pick = l;
                    } else if (s.visits != p.visits) {
                        if (s.visits < p.visits) pick = l;
                    } else if (s.pool.active > p.pool.active) {
                        pick = l;
                    }
                }
            }
            if (pick < 0) break;
            auto& s = layers[pick];
            const size_t prev_mapped = s.cache_vmm->mapped;
            const size_t chunk = s.cache_vmm->chunk;
            const int step_slots = std::max(1, int((chunk + s.bytes - 1) / s.bytes));
            const int target_active = std::max(0, s.pool.active - step_slots);
            auto moves = s.pool.shrink_to(target_active, scores.layer(pick));
            for (const auto& mv : moves) {
                CU(cudaMemcpyAsync(s.cache + size_t(mv.dst_slot) * s.bytes,
                                   s.cache + size_t(mv.src_slot) * s.bytes,
                                   s.bytes, cudaMemcpyDeviceToDevice, g_s));
            }
            if (!moves.empty()) CU(cudaStreamSynchronize(g_s));
            s.cache_vmm->resize(size_t(s.pool.active) * s.bytes);
            if (s.cache_vmm->mapped < prev_mapped) {
                freed += (prev_mapped - s.cache_vmm->mapped);
            }
            touched[pick] = true;
            if (s.pool.active == 0 && s.cache_vmm->mapped == prev_mapped) break;
        }
        bool any_touched = false;
        for (int l = 0; l < int(layers.size()); ++l) {
            if (!touched[l]) continue;
            any_touched = true;
            build_table(m.L[l], layers[l], E);
            CU(cudaMemcpyAsync(device + layers[l].offset, host + layers[l].offset,
                               size_t(E) * sizeof(*host), cudaMemcpyHostToDevice, g_s));
        }
        if (any_touched && direct_fetch) {
            refresh_direct_meta(int(layers.size()), nullptr, g_s);
        }
        if (any_touched) {
            CU(cudaStreamSynchronize(g_s));
        }
        if (freed > 0) {
            int tot_hot = 0;
            for (const auto& s : layers) tot_hot += s.pool.active;
            std::fprintf(stderr, "tintero: [served-vmm] shrank hot experts by %.0f MiB for KV growth (%d hot slots active)\n",
                         freed / 1048576.0, tot_hot);
        }
        return freed;
#else
        (void)m;
        (void)need_bytes;
        return 0;
#endif
    }

    // Reclaim freed VRAM back into hot expert pools after KV cache shrinks on reset.
    size_t grow_hot_vram(Model& m, size_t headroom_bytes) {
#ifndef STRATA_USE_HIP
        if (!vmm_enabled || !arena_mode) return 0;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= headroom_bytes) return 0;
        size_t avail = free_b - headroom_bytes;
        size_t gained = 0;
        // Prefer growing core layers first (highest visits/token), then smallest active ratio.
        while (avail > 0) {
            int pick = -1;
            for (int l = 0; l < int(layers.size()); ++l) {
                const auto& s = layers[l];
                if (!s.cache_vmm || s.pool.active >= s.pool.max_slots) continue;
                const size_t chunk = s.cache_vmm->chunk;
                if (avail < chunk) continue;
                if (pick < 0) {
                    pick = l;
                } else {
                    const auto& p = layers[pick];
                    if (s.is_core != p.is_core) {
                        if (s.is_core) pick = l;
                    } else if (s.visits != p.visits) {
                        if (s.visits > p.visits) pick = l;
                    } else if (s.pool.active < p.pool.active) {
                        pick = l;
                    }
                }
            }
            if (pick < 0) break;
            auto& s = layers[pick];
            const size_t prev_mapped = s.cache_vmm->mapped;
            const size_t target_bytes = std::min(size_t(s.pool.max_slots) * s.bytes,
                                                 prev_mapped + s.cache_vmm->chunk);
            if (!s.cache_vmm->ensure_mapped(target_bytes)) break;
            const int new_active = std::min(s.pool.max_slots, int(s.cache_vmm->mapped / s.bytes));
            s.pool.grow_to(new_active);
            const size_t added = s.cache_vmm->mapped - prev_mapped;
            gained += added;
            avail = avail > added ? (avail - added) : 0;
        }
        if (gained > 0) {
            if (direct_fetch) {
                refresh_direct_meta(int(layers.size()), nullptr, g_s);
                CU(cudaStreamSynchronize(g_s));
            }
            int tot_hot = 0;
            for (const auto& s : layers) tot_hot += s.pool.active;
            std::fprintf(stderr, "tintero: [served-vmm] grew hot experts by %.0f MiB after KV shrink (%d hot slots active)\n",
                         gained / 1048576.0, tot_hot);
        }
        (void)m;
        return gained;
#else
        (void)m;
        (void)headroom_bytes;
        return 0;
#endif
    }

    void finish(Model& m, Work& w) {
        const auto& c = m.c;
        if (w.use.empty()) w.use.assign(c.n_layer * c.E, 0), w.use_tot.assign(c.n_layer, 0);
        if (layer_misses.empty()) layer_misses.assign(c.n_layer, 0);
        bool changed = false;
        std::vector<bool> dirty(c.n_layer, false);
        std::vector<std::vector<std::pair<int, int>>> layer_miss_list;
        if (arena_mode) layer_miss_list.resize(c.n_layer);

        if (decayed) scores.next_token();
        for (int v = 0; v < c.n_visit; ++v) {
            int l = m.V[v].l;
            for (int k = 0; k < c.K; ++k) {
                const int idx = v * c.K + k;
                const int record = published[idx];
                if (arena_mode && record == ik2::kServedPruned) {
                    ++pruned;
                    continue;
                }
                const int e = record < 0 ? ~record : record;
                ++w.use[l * c.E + e];
                if (decayed) scores.pick(l, e);
                if (record >= 0) {
                    ++hits;
                    if (m.L[l].tab_h[e] == layers[l].cold + size_t(e) * layers[l].bytes) ++loop_reuses;
                } else {
                    ++misses;
                    ++copies;
                    ++layer_misses[l];
                    miss_bytes += layers[l].bytes;
                    if (arena_mode) {
                        const int aslot = arena_slots_h[idx];
                        if (ik2::is_served_direct_slot(aslot)) {
                            const int hot_slot = ik2::decode_served_direct_slot(aslot);
                            if (layers[l].pool.apply_direct_admission(e, hot_slot)) {
                                ++direct_promos;
                                ++refills;
                            }
                        } else {
                            layer_miss_list[l].push_back({e, aslot});
                        }
                    } else {
                        auto& slots = layers[l].slots;
                        slots.owner[slots.reserve[m.V[v].pass * c.K + k]] = e;
                    }
                    dirty[l] = changed = true;
                }
            }
            w.use_tot[l] += c.K;
        }
        if (arena_mode) {
            if (changed) {
                for (int l = 0; l < c.n_layer; ++l) {
                    if (!dirty[l]) continue;
                    auto& s = layers[l];
                    auto& ly = m.L[l];
                    const auto promos = decayed
                        ? s.pool.plan_promotions(layer_miss_list[l], scores.layer(l), direct_margin)
                        : s.pool.plan_promotions(layer_miss_list[l], w.use.data() + size_t(l) * c.E, direct_margin);
                    for (const auto& pr : promos) {
                        uint8_t* dst = s.cache + size_t(pr.slot) * s.bytes;
                        if (pr.arena_slot >= 0 && arena_buf) {
                            CU(cudaMemcpyAsync(dst, arena_buf + size_t(pr.arena_slot) * arena_slot_stride,
                                               s.bytes, cudaMemcpyDeviceToDevice, g_s));
                            ++d2d_promos;
                        } else {
                            CU(cudaMemcpyAsync(dst, ly.host[0] + size_t(pr.expert) * s.bytes,
                                               s.bytes, cudaMemcpyHostToDevice, g_s));
                            ++h2d_promos;
                        }
                        ++refills;
                    }
                    // Always rebuild and upload this layer's device pointer slice so host/device tables
                    // stay synchronized and any temporary arena pointers are cleared.
                    build_table(ly, s, c.E);
                    CU(cudaMemcpyAsync(device + s.offset, host + s.offset,
                                       size_t(c.E) * sizeof(*host), cudaMemcpyHostToDevice, g_s));
                }
            }
            if (direct_fetch) {
                refresh_direct_meta(c.n_layer, &w.use, g_s);
            }
            return;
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

    void finish_block(Model& m, Work& w, int T) {
        const auto& c = m.c;
        const int S = T * c.K;
        if (S <= 0) return;
        if (w.use.empty()) w.use.assign(c.n_layer * c.E, 0), w.use_tot.assign(c.n_layer, 0);
        if (layer_misses.empty()) layer_misses.assign(c.n_layer, 0);
        bool changed = false;
        std::vector<bool> dirty(c.n_layer, false);
        std::vector<std::vector<std::pair<int, int>>> layer_miss_list(c.n_layer);

        if (decayed) scores.next_tokens(T);
        for (int v = 0; v < c.n_visit; ++v) {
            const int l = m.V[v].l;
            for (int i = 0; i < S; ++i) {
                const int idx = v * S + i;
                const int record = block_published[idx];
                if (arena_mode && record == ik2::kServedPruned) {
                    ++pruned;
                    continue;
                }
                const int e = record < 0 ? ~record : record;
                ++w.use[l * c.E + e];
                if (decayed) scores.pick(l, e);
                if (record >= 0) {
                    ++hits;
                    if (m.L[l].tab_h[e] == layers[l].cold + size_t(e) * layers[l].bytes) ++loop_reuses;
                } else {
                    ++misses;
                    ++copies;
                    ++layer_misses[l];
                    miss_bytes += layers[l].bytes;
                    const int aslot = arena_mode ? block_arena_slots_h[idx] : -1;
                    layer_miss_list[l].push_back({e, aslot});
                    dirty[l] = changed = true;
                }
            }
            w.use_tot[l] += S;
        }
        if (arena_mode) {
            if (changed) {
                for (int l = 0; l < c.n_layer; ++l) {
                    if (!dirty[l]) continue;
                    auto& s = layers[l];
                    auto& ly = m.L[l];
                    const auto promos = decayed
                        ? s.pool.plan_promotions(layer_miss_list[l], scores.layer(l), direct_margin)
                        : s.pool.plan_promotions(layer_miss_list[l], w.use.data() + size_t(l) * c.E, direct_margin);
                    for (const auto& pr : promos) {
                        uint8_t* dst = s.cache + size_t(pr.slot) * s.bytes;
                        if (pr.arena_slot >= 0 && arena_buf) {
                            CU(cudaMemcpyAsync(dst, arena_buf + size_t(pr.arena_slot) * arena_slot_stride,
                                               s.bytes, cudaMemcpyDeviceToDevice, g_s));
                            ++d2d_promos;
                        } else {
                            CU(cudaMemcpyAsync(dst, ly.host[0] + size_t(pr.expert) * s.bytes,
                                               s.bytes, cudaMemcpyHostToDevice, g_s));
                            ++h2d_promos;
                        }
                        ++refills;
                    }
                    build_table(ly, s, c.E);
                    CU(cudaMemcpyAsync(device + s.offset, host + s.offset,
                                       size_t(c.E) * sizeof(*host), cudaMemcpyHostToDevice, g_s));
                }
            }
            if (direct_fetch) {
                refresh_direct_meta(c.n_layer, &w.use, g_s);
            }
            return;
        }
        if (!changed) return;

        for (int l = 0; l < c.n_layer; ++l) {
            if (!dirty[l]) continue;
            auto& s = layers[l];
            auto& ly = m.L[l];
            const auto promoted = decayed
                ? s.slots.plan_reserve_fills(layer_miss_list[l], scores.layer(l))
                : s.slots.plan_reserve_fills(layer_miss_list[l], w.use.data() + size_t(l) * c.E);
            for (const auto& [slot, e] : promoted) {
                CU(cudaMemcpyAsync(s.cache + size_t(slot) * s.bytes,
                                   ly.host[0] + size_t(e) * s.bytes,
                                   s.bytes, cudaMemcpyHostToDevice, g_s));
                s.slots.owner[slot] = e;
                ++refills;
            }
            if (!promoted.empty()) {
                if (decayed) s.slots.refill(scores.layer(l));
                else s.slots.refill(w.use.data() + size_t(l) * c.E);
            }
            build_table(ly, s, c.E);
        }
        CU(cudaMemcpyAsync(device, host, entries * sizeof(*host), cudaMemcpyHostToDevice, g_s));
    }
};

extern ServedExperts served;
