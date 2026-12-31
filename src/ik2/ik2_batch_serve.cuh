// Base seed for requests without their own `seed`: fresh each start, so a restart does not replay the same
// samples. IK2_SEED=N pins it for reproducible runs.
inline uint64_t serve_base_seed() {
    if (const char* env = getenv("IK2_SEED"); env && *env) return std::strtoull(env, nullptr, 10);
    std::random_device rd;
    return (uint64_t(rd()) << 32 ^ rd()) ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
}

// One line from the Maya frontend owns one slot until DONE. Only the scheduler touches GPU state.
struct BatchRequest {
    int rid = 0, limit = 0, generated = 0, pos = 0, token = 0;
    bool ablate = false;
    uint64_t generation = 0;
    uint64_t prefix_ticket = 0;
    int reused = 0;
    std::vector<int> ids, stops;
    std::string image_path;
    SampleCfg sampling;
    PenaltyHistory penalties;
    std::mt19937_64 rng;
    uint64_t grammar_seed = 0x54494e5445524fULL;
    std::unique_ptr<tintero::json_grammar::GrammarSession> grammar;
    double start = 0, decode_start = 0;
    bool ready = false, seeded = false;
    int draft_windows = 0, verified_tokens = 0;
    int drafts_offered = 0, drafts_accepted = 0;
    tintero::SpecMetrics solo_metrics, shared_metrics;

    int pick_raw(const float* logits, int vocab) {
        if (sampling.temp <= 0 && !sampling.penalizes()) return std::max_element(logits, logits + vocab) - logits;
        auto candidates = logit_candidates(logits, vocab, sampling, penalties);
        auto dist = sample_dist(candidates, sampling);
        return sampling.temp <= 0 ? dist.front().first : sample_from(dist, rng);
    }

    int constrain_from_logits(int proposed, const float* logits, int vocab) {
        if (!grammar) return proposed;
        return tintero::json_grammar::lazy_check_and_redraw(
            *grammar, proposed, grammar_seed, static_cast<uint64_t>(generated),
            [&]() -> const float* { return logits; },
            [&](const float* masked, int vocab_size, std::mt19937_64& redraw_rng) -> int {
                auto all_cands = logit_candidates(masked, vocab_size, sampling, penalties);
                std::vector<std::pair<float, int>> valid;
                valid.reserve(all_cands.size());
                for (const auto& entry : all_cands) {
                    if (std::isfinite(entry.first)) valid.push_back(entry);
                }
                if (valid.empty()) return proposed;
                return pick_weighted(valid, sampling, redraw_rng);
            });
    }

    int pick(const float* logits, int vocab) {
        const int tok = pick_raw(logits, vocab);
        return constrain_from_logits(tok, logits, vocab);
    }
};

struct BatchInbox {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::string> lines;
    bool eof = false;
};

struct BatchPrefixCache {
    struct Prefix {
        std::vector<int> ids;
        uint64_t generation;
        bool ablate;
        size_t bytes;
        uint8_t* data = nullptr;
        ~Prefix() { if (data) cudaFreeHost(data); }
    };
    size_t budget, used = 0;
    std::list<Prefix> entries;

    void invalidate(uint64_t generation) {
        entries.remove_if([&](const Prefix& p) {
            if (p.generation != generation) return false;
            used -= p.bytes;
            return true;
        });
    }

    void transfer(BatchRequest& r, Model& M, ik2::draft::Drafter* drafter, bool save) {
        if (!budget || !r.image_path.empty()) return;
        auto hit = entries.end();
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->generation != r.generation || it->ablate != r.ablate) continue;
            if (save && it->ids == r.ids) {
                entries.splice(entries.begin(), entries, it);
                return;
            }
            if (!save && it->ids.size() < r.ids.size() &&
                (hit == entries.end() || it->ids.size() > hit->ids.size()) &&
                std::equal(it->ids.begin(), it->ids.end(), r.ids.begin())) hit = it;
        }
        if (!save && hit == entries.end()) return;
        const size_t length = save ? r.ids.size() : hit->ids.size();
        SlotStorage spans;
        const size_t kd = M.c.KV * M.c.D;
        for (const auto& v : M.V) {
            const auto& layer = M.L[v.l];
            const size_t row = kv_row_bytes(kd, layer.sliding);
            for (auto ptr : {v.kc8 ? v.kc8 : (uint8_t*)v.kc, v.vc8 ? v.vc8 : (uint8_t*)v.vc})
                spans.add(ptr, v.kv_cap, row, layer.paged_kv ? 16 : 1);
            for (auto* ptr : {v.h_k, v.h_v}) spans.add(ptr, 1, 3 * kd * sizeof(float));
            for (auto* ptr : {v.h_attn, v.h_mlp}) spans.add(ptr, 1, 3 * M.c.C * sizeof(float));
        }
        if (drafter)
            for (const auto& span : ik2::draft::cache_spans(drafter)) spans.add(span.ptr, span.rows, span.row_bytes);
        if (save) {
            size_t bytes = 0;
            for (const auto& span : spans.regions) bytes += span.bytes(length);
            if (bytes > budget) return;
            while (used > budget - bytes) {
                used -= entries.back().bytes;
                entries.pop_back();
            }
            auto& p = entries.emplace_front();
            if (cudaHostAlloc(reinterpret_cast<void**>(&p.data), bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                entries.pop_front();
                return;
            }
            p.ids = r.ids;
            p.generation = r.generation;
            p.ablate = r.ablate;
            p.bytes = bytes;
            used += bytes;
        } else {
            entries.splice(entries.begin(), entries, hit);
            r.pos = r.reused = int(length);
        }
        auto* host = entries.front().data;
        for (const auto& span : spans.regions) {
            const size_t bytes = span.bytes(length);
            if (save) CU(cudaMemcpyAsync(host, span.active, bytes, cudaMemcpyDeviceToHost, g_s));
            else CU(cudaMemcpyAsync(span.active, host, bytes, cudaMemcpyHostToDevice, g_s));
            host += bytes;
        }
        CU(cudaStreamSynchronize(g_s));
    }
};

template<class Command, class Select, class Known, class GetGrammarVocab>
void serve_sequences(Model& M, int width, int ctx, int chunk, int image_token, std::vector<int> eos,
                     ik2::draft::Drafter* drafter, const uint16_t* draft_head,
                     size_t park_mib, BatchPages* pages, bool live_lora, Command command, Select select, Known known,
                     GetGrammarVocab get_grammar_vocab) {
    BatchPrefixCache prefixes{pages ? 0 : park_mib << 20};
    const Config& c = M.c;
    if (pages) {
        int globals = 0;
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) {
                if (v.kv_cap != batch_prefix::slab || !v.kc8 || !v.vc8) die("invalid local batch ring");
            } else {
                if (v.kv_slab_shift != batch_prefix::shift || !v.kc8_slabs_d || !v.vc8_slabs_d)
                    die("invalid global batch tables");
                ++globals;
            }
        }
        if (2 * globals != int(BatchPages::planes)) die("invalid Mini global batch profile");
    }
    Work& W = dev_work(0);
    if (!g_fast || gpu_served || g_managed_experts || host_plan.forced || !M.out_w.q8 ||
        !std::all_of(M.L.begin(), M.L.end(), [](const Layer& l) {
            return l.wo.q8 && (l.sliding ? l.wqkvrg.q8 != nullptr : l.wqrg.q8 && l.wk.q8 && l.wv.q8);
        })) die("IK2_BATCH requires resident experts and planar Q8 projections");
    auto base = M.V;
    const int KD = c.KV * c.D;
    auto bind_slot = [&](int slot, bool clear) {
        for (int i = 0; i < c.n_visit; ++i) {
            Visit& v = M.V[i] = sequence_visit(base[i], M.L[base[i].l], c, slot);
            if (clear) {
                for (float* h : {v.h_k, v.h_v}) CU(cudaMemsetAsync(h, 0, 3 * KD * sizeof(float), g_s));
                for (float* h : {v.h_attn, v.h_mlp}) CU(cudaMemsetAsync(h, 0, 3 * c.C * sizeof(float), g_s));
            }
        }
    };
    const int max_draft_width = drafter ? ik2::draft::max_block(drafter) : 1;
    const int draft_width = drafter ? std::clamp(getenv("IK2_DRAFT_WIDTH") ? atoi(getenv("IK2_DRAFT_WIDTH")) : 7,
                                                  2, max_draft_width) : 1;
    const int solo_wmax = drafter ? (getenv("IK2_DRAFT_WIDTH") ? draft_width : std::min(SpecCtl().wmax, max_draft_width)) : 1;
    const int max_rows = std::max(width * draft_width, solo_wmax);
    k::ConvRec* rollback = nullptr;
    if (drafter) {
        const int channels[] = {KD, KD, c.C, c.C};
        for (auto& v : base) {
            for (int i = 0; i < 4; ++i) {
                v.rec_old[i] = dalloc<float>(size_t(width) * 3 * channels[i]);
                v.rec_x[i] = dalloc<float>(size_t(width) * kBlockMax * channels[i]);
            }
        }
        std::vector<k::ConvRec> records;
        for (int slot = 0; slot < width; ++slot) {
            for (const Visit& visit : base) {
                const Visit v = sequence_visit(visit, M.L[visit.l], c, slot);
                float* histories[] = {v.h_k, v.h_v, v.h_attn, v.h_mlp};
                for (int i = 0; i < 4; ++i)
                    records.push_back({v.rec_old[i], v.rec_x[i], histories[i], channels[i]});
            }
        }
        rollback = dalloc<k::ConvRec>(records.size());
        CU(cudaMemcpy(rollback, records.data(), records.size() * sizeof(k::ConvRec), cudaMemcpyHostToDevice));
    }
    BlockBufs buf;
    buf.emb_h = W.emb_h; buf.pos_h = W.pos_h; buf.lp_msg = W.lp_msg_all;
    buf.blob = W.blob; buf.tok = W.tok; buf.inv = W.inv;
    buf.sg = W.sg; buf.su = W.su; buf.wt = W.wt;
    buf.row = W.batch_group_row;
    if (buf.row) buf.n = W.gidx;
    CU(cudaHostAlloc(&buf.logits_h, (size_t)max_rows * c.n_vocab * sizeof(float), cudaHostAllocPortable));
    const size_t candidate_ints = (size_t)max_rows * (2 + 2 * kCandCap);
    buf.cand_d = dalloc<int>(candidate_ints);
    CU(cudaHostAlloc(&buf.cand_h, candidate_ints * sizeof(int), cudaHostAllocPortable));
    const bool use_candidates = !getenv("IK2_CAND") || std::atoi(getenv("IK2_CAND"));
    SequenceRows rows;
#ifndef STRATA_USE_HIP
    rows.native_fp4 = drafter && k::use_blackwell_nvfp4();
#endif
    rows.device_slots = dalloc<int>(max_rows);
    std::vector<int> tokens(max_rows);
    std::vector<ik2::draft::DraftMass> mass(max_rows);
    std::vector<ik2::draft::Draws> draws(width);
    struct VerifyGraph {
        FastGraph graph;
        std::vector<int> slots, buckets;
        OutMode mode = OutMode::kNone;
    };
    VerifyGraph verify_graphs[kBlockMax + 1][3][2];  // lone-slot width, attention depth bucket, and ablation active
    auto inbox = std::make_shared<BatchInbox>();
    std::thread([inbox] {
        std::string line;
        while (std::getline(std::cin, line)) {
            const bool quit = line == "QUIT";
            std::lock_guard<std::mutex> lock(inbox->mutex);
            inbox->lines.push_back(std::move(line));
            inbox->changed.notify_one();
            if (quit) break;
        }
        std::lock_guard<std::mutex> lock(inbox->mutex);
        inbox->eof = true;
        inbox->changed.notify_one();
    }).detach();
    std::vector<std::unique_ptr<BatchRequest>> slots(width);
    std::deque<std::unique_ptr<BatchRequest>> waiting;
    std::vector<SpecCtl> solo_ctl(width);
    for (auto& ctl : solo_ctl) {
        ctl.wmax = solo_wmax;
        ctl.adapt = !getenv("IK2_DRAFT_ADAPT") || atoi(getenv("IK2_DRAFT_ADAPT"));
    }
    const bool stats = env_enabled("IK2_STATS");
    const bool spec_metrics_on = env_enabled("TINTERO_SPEC_METRICS");
    const bool dflash = ik2::draft::is_dflash2(drafter);
    auto done = [&](BatchRequest& r, const char* reason) {
        if (stats && r.draft_windows)
            std::fprintf(stderr, "draft request %d: %d tokens in %d windows\n", r.rid, r.verified_tokens, r.draft_windows);
        const double t = now(), start = r.ready ? r.decode_start : t;
        if (spec_metrics_on)
            tintero::write_spec_metrics(stderr, "ik2", "batch", r.generated,
                                       {{dflash ? "dflash2_solo" : "mtp_solo", &r.solo_metrics},
                                        {dflash ? "dflash2_shared" : "mtp_shared", &r.shared_metrics}});
        // Fields 6-7: the drafter's drafts accepted / offered. Field 8: reused prefix tokens.
        // Requests share every step here, so no per-request expert-cache fields.
        std::printf("DONE %d %d %zu %.1f %.1f %s %d %d %d\n", r.rid, r.generated, r.ids.size(),
                    (start - r.start) * 1e3, (t - start) * 1e3, reason, r.drafts_accepted, r.drafts_offered, r.reused);
    };
    auto finish = [&](int s, const char* reason) {
        // Keep this slot's measured kernel times. Acceptance and probe history belong to the request.
        auto& ctl = solo_ctl[s];
        ctl.reset_request();
        // Preserve the legacy reuse prior only for the time-calibrated policy.
        if (!ctl.deterministic) ctl.S = 1;
        if (pages) pages->finish(s, slots[s]->prefix_ticket);
        done(*slots[s], reason);
        slots[s].reset();
    };
    auto emit = [&](int s, int token) -> const char* {
        BatchRequest& r = *slots[s];
        if (r.grammar) r.grammar->accept_token(token);
        r.token = token;
        r.penalties.push(token);
        ++r.generated;
        std::printf("T %d %d\n", r.rid, token);
        if (std::find(r.stops.begin(), r.stops.end(), token) != r.stops.end()) return "stop";
        if (r.generated == r.limit) return "length";
        return nullptr;
    };
    std::mt19937_64 seeds(serve_base_seed());
    auto admit = [&](std::istringstream& in, bool image) {
        auto request = std::make_unique<BatchRequest>();
        BatchRequest& r = *request;
        r.stops = eos;
        r.rng.seed(seeds());
        in >> r.limit;
        std::string word, ids, json_schema_hex, grammar_err, unsupported_err;
        bool grammar_in_think = false;
        int grammar_think_start = -1, grammar_think_end = -1;
        bool ablate_ok = true, adapter_ok = true;
        while (in >> word) {
            const size_t eq = word.find('=');
            if (eq == std::string::npos) {
                if (image && r.image_path.empty()) r.image_path = word;
                else ids = word;
                continue;
            }
            const std::string key = word.substr(0, eq);
            const char* value = word.c_str() + eq + 1;
            if (key == "rid") r.rid = std::atoi(value);
            else if (key == "lora_generation") {
                const auto end = word.data() + word.size();
                const auto parsed = std::from_chars(value, end, r.generation);
                adapter_ok = live_lora && parsed.ec == std::errc{} && parsed.ptr == end && known(r.generation);
            }
            else if (key == "seed" && std::atoll(value) >= 0) {
                r.rng.seed(std::atoll(value));
                r.grammar_seed = static_cast<uint64_t>(std::atoll(value));
                r.seeded = true;
            }
            else if (key == "stop_token") r.stops.push_back(std::atoi(value));
            else if (key == "json_schema") json_schema_hex = value;
            else if (key == "grammar_in_think") {
                if (std::strcmp(value, "0") == 0) grammar_in_think = false;
                else if (std::strcmp(value, "1") == 0) grammar_in_think = true;
                else grammar_err = "grammar_in_think: expected 0 or 1";
            }
            else if (key == "grammar_think_start") grammar_think_start = std::atoi(value);
            else if (key == "grammar_think_end") grammar_think_end = std::atoi(value);
            else if (key == "ablate") {
                if (std::strcmp(value, "0") == 0) r.ablate = false;
                else if (std::strcmp(value, "1") == 0) r.ablate = true;
                else ablate_ok = false;
            } else if (key == "cache_salt") {
                if (value[0] != '\0') unsupported_err = "cache_salt is not supported by Inkling 2";
            } else if (key.starts_with("mongrel_kv_")) {
                unsupported_err = "mongrel_kv:unsupported_architecture: Inkling 2 does not support MongrelKV";
            } else r.sampling.read_key(key, value);
        }
        if (grammar_err.empty() && !json_schema_hex.empty()) {
            try {
                const std::string schema_json = tintero::json_grammar::hex_decode_schema(json_schema_hex);
                const auto compiled = tintero::json_grammar::CompiledSchema::compile(schema_json, false);
                const auto& gvocab = get_grammar_vocab();
                tintero::json_grammar::ThinkConfig tc;
                tc.think_start_id = grammar_think_start >= 0 ? grammar_think_start : gvocab.find_token_id("<think>");
                tc.think_end_id = grammar_think_end >= 0 ? grammar_think_end : gvocab.find_token_id("</think>");
                if (grammar_in_think) tc.mode = tintero::json_grammar::ThinkMode::InThink;
                else if (grammar_think_start >= 0 || grammar_think_end >= 0)
                    tc.mode = tintero::json_grammar::ThinkMode::Optional;
                else tc.mode = tintero::json_grammar::ThinkMode::Disabled;
                r.grammar = std::make_unique<tintero::json_grammar::GrammarSession>(compiled, gvocab, r.stops, tc);
            } catch (const std::exception& e) {
                grammar_err = e.what();
            }
        }
        bool valid = !ids.empty();
        for (const char* p = ids.c_str(); *p && valid;) {
            char* end = nullptr;
            const long token = std::strtol(p, &end, 10);
            valid = end != p && token >= 0 && token < c.n_vocab && (!*end || (*end == ',' && end[1]));
            if (valid) r.ids.push_back((int)token);
            p = *end ? end + 1 : end;
        }
        const auto free = std::find(slots.begin(), slots.end(), nullptr);
        if (!adapter_ok) {
            std::printf("ERR %d unknown LoRA generation\n", r.rid);
            return;
        }
        if (!ablate_ok) {
            std::printf("ERR %d IK2_ABLATE: expected ablate=0 or ablate=1\n", r.rid);
            return;
        }
        if (!unsupported_err.empty()) {
            std::printf("ERR %d %s\n", r.rid, unsupported_err.c_str());
            return;
        }
        if (!grammar_err.empty()) {
            std::printf("ERR %d %s\n", r.rid, grammar_err.c_str());
            return;
        }
        if (r.ablate && g_abl_r.empty()) {
            std::printf("ERR %d IK2_ABLATE: no refusal direction loaded\n", r.rid);
            return;
        }
        if (!valid || !r.rid || r.limit < 0 || r.ids.size() + r.limit > (size_t)ctx || (!drafter && free == slots.end())) {
            std::printf("ERR %d %s\n", r.rid, free == slots.end() ? "all slots busy" : "invalid prompt or context length");
            return;
        }
        if (pages && (image || r.ablate || std::any_of(slots.begin(), slots.end(),
                      [&](const auto& live) { return live && live->rid == r.rid; }))) {
            std::printf("ERR %d incompatible or duplicate batch prefix request\n", r.rid);
            return;
        }
        r.penalties.reset(r.sampling, r.ids);
        r.start = now();
        if (pages) r.prefix_ticket = pages->admit(int(free - slots.begin()), r.rid, r.ids);
        if (!waiting.empty() || free == slots.end()) waiting.push_back(std::move(request));
        else *free = std::move(request);
    };

    const int has_ablate = g_abl_r.empty() ? 0 : 1;
    const std::string prefix_info = pages ?
        std::string(" batch_prefix=") + getenv("IK2_BATCH_PREFIX") +
        " prefix_policy=lru" +
        " prefix_ttl=" + std::to_string(pages->options.ttl) +
        " prefix_device_mib=" + std::to_string(pages->reserved() >> 20) : "";
    std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=1 cache_slots=%d ablate=%d ablate_per_request=%d dflash=%d mtp=%d live_lora=%d json_grammar=1 slot_park_mib=%zu%s%s\n",
                kv_format_name(), ctx, width, has_ablate, has_ablate, drafter && dflash ? 1 : 0, drafter && !dflash ? 1 : 0,
                int(live_lora), park_mib, g_expert_info.c_str(), prefix_info.c_str());
    std::printf("READY %d stop multi=%d\n", ctx, width);
    std::fflush(stdout);
    int next_prefill = 0, next_decode = 0;
    double t_exp = 0;
    for (;;) {
        std::deque<std::string> lines;
        {
            std::unique_lock<std::mutex> lock(inbox->mutex);
            const bool idle = std::none_of(slots.begin(), slots.end(), [](const auto& r) { return bool(r); });
            if (idle && waiting.empty()) inbox->changed.wait(lock, [&] { return inbox->eof || !inbox->lines.empty(); });
            if (idle && waiting.empty() && inbox->eof && inbox->lines.empty()) break;
            lines.swap(inbox->lines);
        }
        for (const auto& line : lines) {
            std::istringstream in(line);
            std::string cmd;
            in >> cmd;
            if (cmd == "QUIT") return;
            if (cmd == "LORA_LOAD" || cmd == "LORA_UNLOAD") {
                command(cmd, in, [&](uint64_t generation) {
                    for (const auto& r : slots) if (r && r->generation == generation) return true;
                    for (const auto& r : waiting) if (r->generation == generation) return true;
                    prefixes.invalidate(generation);
                    return false;
                });
            }
            if (cmd == "GEN" || cmd == "GENI") admit(in, cmd == "GENI");
            if (cmd == "STOP") {
                int rid;
                const bool tagged = bool(in >> rid);
                for (auto it = waiting.begin(); it != waiting.end();) {
                    if (!tagged || (*it)->rid == rid) {
                        done(**it, "cancel");
                        it = waiting.erase(it);
                    } else ++it;
                }
                for (int s = 0; s < width; ++s)
                    if (slots[s] && (!tagged || slots[s]->rid == rid)) finish(s, "cancel");
            }
        }
        for (auto& slot : slots) {
            if (waiting.empty()) break;
            if (!slot) {
                slot = std::move(waiting.front());
                waiting.pop_front();
            }
        }
        // Work on at most one prefill chunk between decode steps. Its picture rows live only during prefill.
        for (int i = 0; i < width; ++i) {
            const int s = (next_prefill + i) % width;
            if (!slots[s] || slots[s]->ready) continue;
            if (pages && pages->defer(s, int(slots[s]->ids.size()) + slots[s]->limit)) continue;
            next_prefill = (s + 1) % width;
            BatchRequest& r = *slots[s];
            select(r.generation);
            bind_slot(s, r.pos == 0);
            if (!r.pos && pages) {
                int restored = pages->start(M, s, int(r.ids.size()) + r.limit);
                if (restored < 0) {
                    pages->finish(s, r.prefix_ticket);
                    std::printf("ERR %d not enough VRAM for batch prefix pages\n", r.rid);
                    slots[s].reset();
                    break;
                }
                r.reused = r.pos = restored;
            } else if (!r.pos && park_mib) {
                if (drafter) ik2::draft::select_slot(drafter, s);
                prefixes.transfer(r, M, drafter, false);
            }
            g_img.clear();
            if (!r.image_path.empty()) {
                std::vector<uint64_t> sig(r.ids.size(), 0);
                const std::string err = load_pictures(r.image_path, r.ids, image_token, c.C, g_img, sig);
                if (!err.empty()) {
                    std::printf("ERR %d %s\n", r.rid, err.c_str());
                    slots[s].reset();
                    break;
                }
            }
            const int n = std::min(chunk, (int)r.ids.size() - r.pos);
            const bool last = r.pos + n == (int)r.ids.size();
            std::vector<float> logits;
            // A one-token prefill must use this slot's addresses, including after a slot change.
            const bool graphs = g_graph;
            g_graph = false;
            g_abl_active = r.ablate;
            g_abl_use_srow = false;
            const double reading = pages ? now() : 0;
            forward(M, r.ids.data() + r.pos, n, r.pos, false, (last || (drafter && n == 1)) ? OutMode::kLogits : OutMode::kNone,
                    {}, logits, nullptr, t_exp);
            g_graph = graphs;
            if (drafter) {
                ik2::draft::select_slot(drafter, s);
                ik2::draft::prefill_context(drafter, g_taps, g_taps_ld, n, r.pos, r.ids.size());
                if (last) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
            }
            r.pos += n;
            if (pages) {
                if (pages->advance(M, s, r.prefix_ticket, r.pos, reading)) next_prefill = s;
            } else if (last) prefixes.transfer(r, M, drafter, true);
            const double ms = (now() - r.start) * 1e3;
            std::printf("PP %d %d %zu %.1f %.1f %d\n", r.rid, r.pos, r.ids.size(), ms, 1e3 * (r.pos - r.reused) / ms, r.reused);
            if (last) {
                r.decode_start = now();
                r.ready = true;
                if (r.limit == 0) finish(s, "length");
                else if (const char* reason = emit(s, r.pick(logits.data(), c.n_vocab))) finish(s, reason);
            }
            break;
        }
        std::fflush(stdout);
        rows.slots.clear();
        rows.buckets.clear();
        OutMode mode = OutMode::kArgmax;
        bool stochastic = false;
        // The output limit is applied by emit; only the KV capacity bounds speculative input.
        int B = draft_width;
        std::vector<int> active, positions;
        // A launch shares one set of adapter pointers. Rotate between generations each decode step.
        uint64_t generation = 0;
        if (live_lora) {
            for (int i = 0; i < width; ++i) {
                const int s = (next_decode + i) % width;
                if (!slots[s] || !slots[s]->ready) continue;
                generation = slots[s]->generation;
                next_decode = (s + 1) % width;
                break;
            }
            select(generation);
        }
        for (int s = 0; s < width; ++s) {
            if (!slots[s] || !slots[s]->ready || slots[s]->generation != generation) continue;
            active.push_back(s);
            positions.push_back(slots[s]->pos);
            B = std::min(B, ctx - slots[s]->pos);
        }
        if (active.empty()) continue;
        const bool solo = drafter && active.size() == 1;
        if (solo) {
            auto& r = *slots[active.front()];
            B = solo_ctl[active.front()].choose(std::min(ctx - r.pos, r.limit - r.generated));
        }
        const double step_start = solo ? now() : 0;
        rows.window = drafter ? B : 0;
        for (int s : active) {
            const auto& r = *slots[s];
            const size_t first = rows.slots.size();
            tokens[first] = r.token;
            for (int j = 0; j < B; ++j) {
                rows.slots.push_back(s);
                rows.buckets.push_back(decode_bucket(r.pos + j));
                W.pos_h[first + j] = r.pos + j;
            }
            stochastic |= r.sampling.temp > 0;
            if (r.sampling.penalizes()) mode = OutMode::kLogits;
            else if (r.sampling.temp > 0 && mode == OutMode::kArgmax)
                mode = use_candidates ? OutMode::kCand : OutMode::kLogits;
        }
        M.V = base;
        const int T = rows.slots.size();
        const size_t rb = (size_t)c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        const bool sample = B > 1 && stochastic && ik2::draft::probabilistic(drafter);
        const bool measure_window = spec_metrics_on && B > 1;
        const double draft_start = measure_window ? now() : 0.0;
        if (B > 1) {
            const int count = active.size();
            for (int i = 0; i < count; ++i)
                k::decode_host(M.embd_type, M.embd + size_t(tokens[i * B]) * rb, c.C, W.emb_h + i * c.C);
            CU(cudaMemcpyAsync(W.tmp, W.emb_h, size_t(count) * c.C * sizeof(float), cudaMemcpyHostToDevice, g_s));
            k::rms(W.tmp, M.embd_norm, count, c.C, c.eps, W.xq, g_s);
            if (sample) for (int i = 0; i < count; ++i) {
                auto& request = *slots[active[i]];
                if (request.sampling.temp <= 0) draws[i] = {};
                else if (request.seeded) {
                    // Preserve seeded token streams by peeking at the target uniforms.
                    auto rng = request.rng;
                    draws[i] = draft_draws(request.sampling.temp, B-1, rng);
                } else {
                    draws[i] = draft_draws(request.sampling.temp, B-1, request.rng);
                }
            }
            ik2::draft::propose_batch(drafter, count, active.data(), positions.data(), W.xq,
                                      draft_head, c.n_rows, c.n_vocab, B, tokens.data(), sample ? draws.data() : nullptr, sample ? mass.data() : nullptr);
        }
        const double verify_start = measure_window ? now() : 0.0;
        for (int t = 0; t < T; ++t)
            k::decode_host(M.embd_type, M.embd + (size_t)tokens[t] * rb, c.C, W.emb_h + (size_t)t * c.C);
        const bool single = T == 1;
        const bool solo_block = solo && rows.native_fp4 && !single;
        const int end = positions.front() + B;
        const int block_bucket = solo_block ? (end < 256 ? 0 : end < 1024 ? 1 : 2) : -1;
        if (single || solo_block) bind_slot(rows.slots.front(), false);
        auto launch = [&] {
            k::enable_grouped_tensor_products((drafter && B > 1) || allow_short_batch_products());
            if (single) fast_token_launches(M, W, mode, rows.buckets.front());
            else if (solo_block) fast_block_launches(M, W, T, mode, buf, nullptr, block_bucket);
            else fast_block_launches(M, W, T, mode, buf, &rows);
        };
        CU(cudaMemcpyAsync(rows.device_slots, rows.slots.data(), T * sizeof(int), cudaMemcpyHostToDevice, g_s));
        bool any_ablate = false;
        if (!g_abl_r.empty() && g_abl_decode && g_abl_srow && T <= kAblRows) {
            for (int t = 0; t < T; ++t) {
                const BatchRequest& r = *slots[rows.slots[t]];
                const bool on = r.ablate && (g_abl_tokens < 0 || W.pos_h[t] - (int) r.ids.size() < g_abl_tokens);
                g_abl_srow_h[t] = on ? 1.0f : 0.0f;
                any_ablate |= on;
            }
            if (any_ablate)
                CU(cudaMemcpyAsync(g_abl_srow, g_abl_srow_h, T * sizeof(float), cudaMemcpyHostToDevice, g_s));
        }
        g_abl_active = any_ablate;
        g_abl_use_srow = any_ablate;
        bool captured = false;
        if (g_graph && !generation) {
            auto& cached = verify_graphs[solo ? B : 0][std::max(0, block_bucket)][any_ablate ? 1 : 0];
            auto& graph = cached.graph;
            if (!graph.exec || cached.slots != rows.slots || cached.buckets != rows.buckets || cached.mode != mode) {
                if (graph.exec) {
                    CU(cudaGraphExecDestroy(graph.exec));
                    CU(cudaGraphDestroy(graph.graph));
                }
                captured = true;
                CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
                launch();
                CU(cudaStreamEndCapture(g_s, &graph.graph));
                CU(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
                cached.slots = rows.slots;
                cached.buckets = rows.buckets;
                cached.mode = mode;
            }
            CU(cudaGraphLaunch(graph.exec, g_s));
        } else launch();
        CU(cudaStreamSynchronize(g_s));
        const double verify_end = measure_window ? now() : 0.0;
        const double ms_per_slot = measure_window ? 1e3 / active.size() : 0.0;
        auto target_token = [&](BatchRequest& r, int t) {
            auto constrain_row = [&](int proposed) -> int {
                if (!r.grammar) return proposed;
                if (r.grammar->is_token_allowed(proposed)) return proposed;
                const float* row_logits = nullptr;
                std::vector<float> lazy_buf;
                if (mode == OutMode::kLogits) {
                    row_logits = single ? W.logits_h : buf.logits_h + (size_t)t * c.n_vocab;
                } else {
                    download_last_logits_row(M, t, T, mode == OutMode::kArgmax, lazy_buf);
                    row_logits = lazy_buf.data();
                }
                return r.constrain_from_logits(proposed, row_logits, c.n_vocab);
            };
            if (r.sampling.temp <= 0) {
                if (!r.sampling.penalizes()) return constrain_row(W.argmax_h[t]);
                return r.pick(single ? W.logits_h : buf.logits_h + (size_t)t * c.n_vocab, c.n_vocab);
            }
            auto pick = [&](std::vector<std::pair<float, int>>& candidates) {
                auto p = sample_dist(candidates, r.sampling);
                const int row = t % B;
                if (sample && !r.seeded && row+1 < B) {
                    if (r.grammar && !r.grammar->is_token_allowed(tokens[t + 1]))
                        return constrain_row(tokens[t + 1]);
                    return constrain_row(verify_draft(p, tokens[t+1], mass[(t/B)*(B-1)+row], r.rng));
                }
                return constrain_row(sample_from(p, r.rng));
            };
            std::vector<std::pair<float, int>> candidates;
            const float* logits;
            if (mode == OutMode::kCand) {
                if (block_cands(single ? W.cand_h : buf.cand_h, t, candidates))
                    return pick(candidates);
                CU(cudaMemcpy(W.logits_h, W.logits + (size_t)t * c.n_rows, c.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost));
                logits = W.logits_h;
            } else logits = single ? W.logits_h : buf.logits_h + (size_t)t * c.n_vocab;
            candidates = logit_candidates(logits, c.n_vocab, r.sampling, r.penalties);
            return pick(candidates);
        };
        std::vector<ik2::draft::ContextWindow> commits;
        for (int first = 0; first < T; first += B) {
            const int s = rows.slots[first];
            auto& r = *slots[s];
            const int start = r.pos;
            int kept = 0;
            bool matched = false;
            const char* reason = nullptr;
            if (B > 1 && stats) ++r.draft_windows;
            while (kept < B) {
                const int token = target_token(r, first + kept);
                ++kept;
                ++r.pos;
                if (B > 1 && stats) ++r.verified_tokens;
                reason = emit(s, token);
                matched = kept < B && token == tokens[first + kept];
                if (reason || !matched) break;
            }
            if (B > 1) {
                r.drafts_offered += B - 1;
                r.drafts_accepted += matched ? kept : kept - 1;
            }
            if (measure_window) {
                auto& metrics = solo ? r.solo_metrics : r.shared_metrics;
                const int accepted = matched ? kept : kept - 1;
                const tintero::SpecWindow window{B - 1, accepted, !matched && kept < B,
                                                 (verify_start - draft_start) * ms_per_slot,
                                                 (verify_end - verify_start) * ms_per_slot};
                metrics.record(window);
                metrics.emit_prefix(window, kept);
            }
            if (reason) finish(s, reason);
            else if (drafter) {
                if (kept < B) {
                    const int count = 4 * c.n_visit;
                    k::rollback_block(rollback + s * count, count, kept, g_s);
                }
                commits.push_back({s, first, kept, start});
            }
        }
        if (drafter) ik2::draft::commit_windows(drafter, g_taps, g_taps_ld, commits);
        if (solo && !commits.empty() && solo_ctl[active.front()].adapt) {
            CU(cudaStreamSynchronize(g_s));
            auto& ctl = solo_ctl[active.front()];
            if (single) ctl.took_plain(now() - step_start, captured);
            else ctl.took_spec(B, commits.front().count - 1, now() - step_start, nullptr, false, 0, false, captured);
        }
        std::fflush(stdout);
    }
}
