// Included from ik2_main.cu inside ik2::engine. Only the single scheduler
// mutates these objects. All copies and attention work are ordered on g_s.
struct BatchPages {
    struct Part {
        batch_prefix::Bytes storage;
        uint64_t serial;
    };
    using Directory = batch_prefix::Directory<Part>;
    using Page = Directory::Page;
    using Store = Directory::Store;
    using Mode = batch_prefix::Mode;
    static constexpr int chunk = batch_prefix::chunk, slab = batch_prefix::slab;
    static constexpr size_t row = 8 * 128, plane = row * chunk, planes = 2 * batch_prefix::global_visits;
    static constexpr size_t segment = planes * plane, page_bytes = 2 * segment;
    static constexpr size_t state_bytes = batch_prefix::local_visits * 2 * plane +
        batch_prefix::visits * 3 * 2 * (row + 2304) * sizeof(float);


    struct Slot {
        double admission = 0;
        size_t aliases = 0;
        bool waited = false;
        int rid = 0;
    };

    const batch_prefix::Options options;
    Store::Queue queue;
    batch_prefix::Pool pool;
    std::vector<Slot> slots;
    cudaEvent_t ready{};
    uint64_t created = 0, completed = 0;

    BatchPages(batch_prefix::Options opts, int width, std::istream& in, int capacity, int vocab)
        : options(opts), queue(in, capacity, vocab, width, opts.budget, segment, state_bytes, opts.ttl,
              opts.mode == Mode::Share ? batch_prefix::Mapping::ShareFullPages : batch_prefix::Mapping::Private),
          slots(width) {
        CU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }
    BatchPages(const BatchPages&) = delete;
    BatchPages& operator=(const BatchPages&) = delete;

    ~BatchPages() {
        fence(); // QUIT may interrupt a partially filled batch.
        for (size_t s = 0; s < slots.size(); ++s)
            if (queue.serial(s)) finish(int(s), queue.serial(s));
        CU(cudaEventDestroy(ready));
    }

    void fence() {
        CU(cudaEventRecord(ready, g_s));
        CU(cudaEventSynchronize(ready));
        ++completed;
    }

    size_t reserved() const { return options.pool_pages * page_bytes; }

    void reserve() {
        if (reserved())
            pool.init(batch_prefix::Bytes(dalloc<uint8_t>(reserved()), [](uint8_t* p) { CU(cudaFree(p)); }),
                      options.pool_pages, page_bytes);
    }

    // The device sees a stable array of addresses per slot and visit. No
    // graph captures an allocation whose lifetime ends with a request.
    static void tables(Visit& vi, int width) {
        vi.kv_slab_shift = batch_prefix::shift;
        vi.kv_slabs_max = vi.kv_cap / slab;
        vi.kv_slab_bytes = 2 * plane;
        const size_t count = size_t(width) * vi.kv_slabs_max;
        vi.kc8_slabs_d = dalloc<uint8_t*>(count);
        vi.vc8_slabs_d = dalloc<uint8_t*>(count);
        // Non-null byte-cache tags, never dereferenced. All supported FP8
        // readers and writers use global_slabs, including the short tail.
        vi.kc8 = reinterpret_cast<uint8_t*>(vi.kc8_slabs_d);
        vi.vc8 = reinterpret_cast<uint8_t*>(vi.vc8_slabs_d);
    }


    static Store::Buffer host(size_t bytes) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            return {nullptr, nullptr};
        }
        return {static_cast<uint8_t*>(p), [](uint8_t* b) { CU(cudaFreeHost(b)); }};
    }

    std::shared_ptr<Page> device() {
        batch_prefix::Bytes storage;
        if (reserved()) {
            storage = pool.take();
            if (!storage) return {};
        } else {
            void* p = nullptr;
            if (cudaMalloc(&p, page_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return {};
            }
            storage = batch_prefix::Bytes(static_cast<uint8_t*>(p), [](uint8_t* b) { CU(cudaFree(b)); });
        }
        const uint64_t id = ++created;
        return std::make_shared<Page>(Page{Part{storage, id},
            Part{batch_prefix::Bytes(storage, storage.get() + plane), id}});
    }

    // Exactly one window of local history and all four causal convolutions
    // per visit. Each local ring has two windows and pos is chunk-aligned.
    template<bool Save, class Byte>
    static void state(const Model& m, int pos, Byte* base) {
        auto* p = base;
        auto move = [&](void* data, size_t bytes) {
            if (bytes > state_bytes - size_t(p - base)) die("batch prefix state overflow");
            if constexpr (Save) CU(cudaMemcpyAsync(p, data, bytes, cudaMemcpyDeviceToHost, g_s));
            else CU(cudaMemcpyAsync(data, p, bytes, cudaMemcpyHostToDevice, g_s));
            p += bytes;
        };
        for (const Visit& v : m.V) {
            if (m.L[v.l].sliding) {
                size_t off = size_t((pos - chunk) % v.kv_cap) * row;
                move(v.kc8 + off, plane);
                move(v.vc8 + off, plane);
            }
            for (float* h : {v.h_k, v.h_v}) move(h, 3 * row * sizeof(float));
            for (float* h : {v.h_attn, v.h_mlp}) move(h, 3 * m.c.C * sizeof(float));
        }
        if (size_t(p - base) != state_bytes) die("invalid batch prefix state size");
    }

    // Diagnostic page IDs are serials. Never print pointers, tokens or grants.
    void report(const char* event, int s, int pos, size_t copied, size_t cow, double ms) const {
        if (!options.trace) return;
        std::set<uint64_t> unique;
        std::string ids;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (int(i) == s && event[0] == 'r') continue;
            const auto* b = queue.bound(i);
            if (!b) continue;
            for (size_t j = 0; j < b->size(); ++j) {
                const auto serial = b->page(j)[0].serial;
                unique.insert(serial);
                if (int(i) != s || event[0] != 'b') continue;
                if (!ids.empty()) ids += ',';
                ids += std::to_string(serial);
            }
        }
        const auto& slot = slots[s];
        auto st = queue.stats();
        std::fprintf(stderr,
            "ik2 batch prefix: event=%s rid=%d slot=%d serial=%llu pos=%d readers=%zu "
            "ms=%.4f copied=%zu cow=%zu host=%zu evictions=%zu expired=%zu "
            "device=%zu aliases=%zu pages=%s blocked=%d age_ms=%.4f fence=%llu\n",
            event, slot.rid, s, (unsigned long long)queue.serial(s), pos, st.readers,
            ms, copied, cow, st.payload, st.evictions, st.expirations,
            unique.size() * page_bytes, slot.aliases, ids.empty() ? "-" : ids.c_str(),
            int(slot.waited), (now() - slot.admission) * 1e3, (unsigned long long)completed);
    }

    uint64_t admit(int s, int rid, const std::vector<int>& ids) {
        const auto serial = queue.admit(s, ids);
        slots[s].rid = rid;
        slots[s].admission = now();
        report("admit", s, 0, 0, 0, 0);
        return serial;
    }

    bool defer(int s, int capacity) {
        bool wait = queue.defer(s, capacity, reserved() ? pool.available() : SIZE_MAX);
        slots[s].waited |= wait;
        return wait;
    }

    // Each callback has finished using its source and destination even if a
    // later allocation fails and drops the partially populated binding.
    int start(Model& m, int s, int capacity) {
        const double begin = now();
        size_t copied = 0, cow = 0, allocated = 0;
        auto pos = queue.start(s, capacity, [&] {
            ++allocated;
            return device();
        }, [&](Part& dst, Store::Bytes bytes) {
            CU(cudaMemcpy2DAsync(dst.storage.get(), 2 * plane, bytes.data(), plane,
                                 plane, planes, cudaMemcpyHostToDevice, g_s));
            fence();
            copied += segment;
            return true;
        }, [&](Part& dst, const Part& src) {
            CU(cudaMemcpy2DAsync(dst.storage.get(), 2 * plane, src.storage.get(), 2 * plane,
                                 plane, planes, cudaMemcpyDeviceToDevice, g_s));
            fence();
            cow += segment;
            return true;
        }, [&](size_t n, Store::Bytes bytes) {
            state<false>(m, int(n), bytes.data());
            fence();
            copied += state_bytes;
            return true;
        });
        if (!pos) return -1;
        const auto& binding = *queue.bound(s);
        slots[s].aliases = binding.size() - allocated;
        // Prepare the full pointer table before enqueueing any copies.
        std::array<std::vector<uint8_t*>, planes> table;
        std::array<uint8_t**, planes> targets{};
        size_t k = 0;
        for (const Visit& v : m.V) {
            if (m.L[v.l].sliding) continue;
            for (auto** dest : {v.kc8_slabs_d, v.vc8_slabs_d}) {
                if (k >= planes) die("batch prefix page overflow");
                targets[k] = dest;
                auto& ptrs = table[k];
                ptrs.resize(v.kv_slabs_max);
                for (size_t j = 0; j < binding.size(); ++j)
                    ptrs.at(j) = binding.page(j)[0].storage.get() + k * 2 * plane;
                ++k;
            }
        }
        if (k != planes) die("invalid global visit count");
        for (size_t i = 0; i < k; ++i)
            CU(cudaMemcpyAsync(targets[i], table[i].data(), table[i].size() * sizeof(uint8_t*),
                               cudaMemcpyHostToDevice, g_s));
        fence();
        report("bind", s, int(*pos), copied, cow, (now() - begin) * 1e3);
        return int(*pos);
    }

    bool advance(const Model& m, int s, uint64_t serial, int pos, double begin) {
        fence();
        size_t copied = 0;
        const bool saved = queue.advance(s, serial, pos, host,
            [&](std::span<const Store::Destination> missing, std::span<uint8_t> bytes) {
                const auto& binding = *queue.bound(s);
                for (const auto& dst : missing) {
                    auto* gpu = binding.page(dst.index / 2)[dst.index % 2].storage.get();
                    CU(cudaMemcpy2DAsync(dst.bytes.data(), plane, gpu, 2 * plane,
                                         plane, planes, cudaMemcpyDeviceToHost, g_s));
                }
                state<true>(m, pos, bytes.data());
                fence();
                copied = state_bytes + missing.size() * segment;
                return true;
            });
        if (saved) report("save", s, pos, copied, 0, (now() - begin) * 1e3);
        return saved && queue.leads_tail(s);
    }

    void finish(int s, uint64_t serial) {
        if (!serial || serial != queue.serial(s)) die("stale batch prefix release");
        fence();
        report(queue.bound(s) ? "release" : "cancel", s, int(queue.progress(s)), 0, 0, 0);
        queue.finish(s, serial);
        slots[s] = {};
    }
};
