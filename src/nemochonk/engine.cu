#include "engine.hpp"
#include "cache.hpp"
#include "cpu_experts.hpp"
#include "doorbell.cuh"
#include "kernels.cuh"
#include "suffix_draft.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace nemo {
namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("NemoChonk CUDA: ") + cudaGetErrorString(result));
}

struct Device {
    void* ptr = nullptr;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (ptr) cudaFree(ptr); }

    void allocate(size_t size) {
        if (size) check(cudaMalloc(&ptr, size));
    }
    template<class T> T* as() const { return static_cast<T*>(ptr); }
};

// The router sees the incoming streams, so device work on attention and the shared
// FFN can proceed while the CPU resolves cache misses and transfers expert pairs.
struct Transfers {
    cudaStream_t stream = nullptr;
    cudaEvent_t routed = nullptr, ready = nullptr;
    int* ids = nullptr;

    void init(int count) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&routed, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaMallocHost(&ids, count*sizeof(int)));
    }
    ~Transfers() {
        if (stream) cudaStreamSynchronize(stream);
        if (ids) cudaFreeHost(ids);
        if (routed) cudaEventDestroy(routed);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
};

// Saved prefixes live in ordinary memory and pass through one pinned buffer. HIP can keep a mapping
// for each pageable range it copies until the process exits, and CUDA copies those more slowly.
struct HostCopies {
    static constexpr size_t block = size_t(8) << 20;
    uint8_t* staging = nullptr;
    ~HostCopies() { if (staging) (void)cudaFreeHost(staging); }

    void init() { if (!staging) check(cudaMallocHost(&staging, block)); }
    void read(uint8_t* dst, const void* src, size_t bytes) {
        init();
        for (size_t at = 0; at < bytes; at += block) {
            const size_t n = std::min(block, bytes - at);
            check(cudaMemcpy(staging, static_cast<const uint8_t*>(src) + at, n, cudaMemcpyDeviceToHost));
            std::memcpy(dst + at, staging, n);
        }
    }
    void write(void* dst, const uint8_t* src, size_t bytes) {
        init();
        for (size_t at = 0; at < bytes; at += block) {
            const size_t n = std::min(block, bytes - at);
            std::memcpy(staging, src + at, n);
            check(cudaMemcpy(static_cast<uint8_t*>(dst) + at, staging, n, cudaMemcpyHostToDevice));
        }
    }
};

struct Arena {
    uint8_t* base = nullptr;
    size_t off = 0;
    template<class T> T* take(size_t n) {
        size_t start = off;
        off += (sizeof(T) * n + 255) & ~size_t(255);
        return base ? reinterpret_cast<T*>(base + start) : nullptr;
    }
};

struct Workspace {
    float3* streams;
    uint8_t* embeddings;
    float *x, *routed, *compressed, *q, *k, *v, *mixed, *out, *gate, *alpha, *beta, *ff, *extra;
    float *scores, *up, *down, *cpu_down, *weights, *logits;
    int *ids, *indices, *cpu_slots, *sparse_slots, *row_map;
    const uint8_t** pointers;
    mxfp4::GroupedTile *up_tiles, *down_tiles;
    MoeLayerPlan* plan;
    Projections mv;

    size_t layout(uint8_t* memory, int batch, int context) {
        Arena a{memory};
        auto rows = [&](size_t n) { return a.take<float>(batch*n); };
        streams = a.take<float3>(batch*width);
        embeddings = a.take<uint8_t>(batch*width/32*34);
        x = rows(width); routed = rows(width); compressed = rows(latent);
        q = rows(4096); k = rows(9216); v = rows(4608);
        mixed = rows(channels); out = rows(4096); gate = rows(1536);
        alpha = rows(heads); beta = rows(heads*3);
        ff = rows(12288); extra = rows(width);
        scores = rows(std::max(context, experts));
        up = rows(hidden * selected); down = rows(latent * selected);
        cpu_down = rows(latent * selected);
        weights = rows(selected);
        logits = a.take<float>(vocab);
        ids = a.take<int>(batch*selected);
        indices = a.take<int>(batch*index_limit);
        cpu_slots = a.take<int>(batch*selected);
        sparse_slots = a.take<int>(batch*selected);
        row_map = a.take<int>(layers*experts);
        pointers = a.take<const uint8_t*>(batch*selected*2);
        up_tiles = a.take<mxfp4::GroupedTile>(batch*selected);
        down_tiles = a.take<mxfp4::GroupedTile>(batch*selected);
        plan = a.take<MoeLayerPlan>(1);
        mv.q = a.take<int8_t>(batch*hidden*selected);
        mv.scales = a.take<half>(batch*hidden*selected/32);
        return a.off;
    }
};

enum class Toggle { Auto, Off, On };

Toggle parse_toggle(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return Toggle::Auto;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0)
        return Toggle::Off;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0)
        return Toggle::On;
    return Toggle::Auto;
}

struct HybridHost {
    HostDoorbell* db_host = nullptr;
    HostDoorbell* db_dev = nullptr;
    float* prefill_compressed = nullptr;
    float* prefill_cpu_out = nullptr;
    int* prefill_cpu_slots = nullptr;
    cudaEvent_t prefill_cpu_copied = nullptr;
    bool prefill_cpu_copy_pending = false;
    DoorbellService service;
    PrefillSplitConfig split_cfg{};
    uint32_t round_seq = 0;
    bool doorbell_enabled = false;
    bool prefill_split_enabled = false;
    bool row_map_dirty = true;
    int cpu_threads = 0;
    std::vector<int> routed_layers;
    std::vector<int> row_map_host;
    std::vector<int> sparse_slots_host;
    std::vector<const uint8_t*> sparse_ptrs_host;
    std::vector<mxfp4::GroupedTile> up_tiles_host, down_tiles_host;
    std::vector<cpu::ExpertJob> prefill_jobs_host;

    void init_buffers(int batch, bool want_doorbell, bool want_prefill_split) {
        row_map_host.assign(layers * experts, -1);
        up_tiles_host.reserve(size_t(batch) * selected);
        down_tiles_host.reserve(size_t(batch) * selected);
        sparse_slots_host.reserve(size_t(batch) * selected);
        sparse_ptrs_host.reserve(size_t(batch) * selected);
        prefill_jobs_host.reserve(experts);
        if (want_doorbell) {
            check(cudaHostAlloc(&db_host, sizeof(HostDoorbell), cudaHostAllocMapped));
            std::memset(db_host, 0, sizeof(HostDoorbell));
            check(cudaHostGetDevicePointer(&db_dev, db_host, 0));
        }
        if (want_prefill_split) {
            check(cudaMallocHost(&prefill_compressed, size_t(batch) * latent * sizeof(float)));
            check(cudaMallocHost(&prefill_cpu_out, size_t(batch) * selected * latent * sizeof(float)));
            check(cudaMallocHost(&prefill_cpu_slots, size_t(batch) * selected * sizeof(int)));
            check(cudaEventCreateWithFlags(&prefill_cpu_copied, cudaEventDisableTiming));
        }
    }

    ~HybridHost() {
        service.stop();
        if (prefill_cpu_copied) cudaEventDestroy(prefill_cpu_copied);
        if (prefill_cpu_slots) cudaFreeHost(prefill_cpu_slots);
        if (prefill_cpu_out) cudaFreeHost(prefill_cpu_out);
        if (prefill_compressed) cudaFreeHost(prefill_compressed);
        if (db_host) cudaFreeHost(db_host);
    }
};

struct State {
    float* recurrent = nullptr;
    float* history = nullptr;
    half* kv = nullptr;
    uint8_t* slots = nullptr;
    Cache cache;
    Cache host;
};

constexpr size_t recurrent_layers = 32;
constexpr size_t recurrent_bytes = recurrent_layers * size_t(state_size + channels * 3) * sizeof(float);
constexpr size_t verify_gdp_stride = size_t(kVerifyMaxTokens) * size_t(channels + heads + heads * 3);
constexpr size_t verify_gdp_bytes = recurrent_layers * verify_gdp_stride * sizeof(float);
constexpr size_t verify_logits_bytes = size_t(kVerifyMaxTokens) * size_t(vocab) * sizeof(float);
constexpr size_t kv_layers = 8, kv_width = 640;    // key, value and index key of one token
constexpr size_t MiB = 1u << 20;

void upload(void* dst, const void* src, size_t n) {
    check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice));
}

void read(const float3* streams, Weight selector, Weight gain, float* dst, int n) {
    read_streams<<<n,256>>>(streams, selector.f32(), gain.f32(), dst);
}

void write(float3* streams, const Residual& r, float* x, float* add, int n) {
    write_streams<<<n*width/256,256>>>(streams, r.mix.data, r.mix.type, r.write.f32(), x, add);
}

} // namespace

struct Engine::Impl {
    strata::GgufFile file;
    Model model;
    int context, batch, pos = 0, saved = -1;
    Device dense, workspace, rec, checkpoint, kv, slots, scratch, repack_stage;
    Device verify_rec, verify_gdp, verify_logits;
    bool verify_ready = false;
    int verify_pos0 = -1, verify_len = 0;
    std::unique_ptr<void, decltype(&cudaFreeHost)> host_dense{nullptr, cudaFreeHost};
    Workspace w;
    std::array<State, layers> states;
    std::vector<uint8_t> embeddings;
    Transfers copy;
    HostCopies host_copies;
    size_t slot_bytes = 0;
    int host_rows = experts, scratch_rows = 0;
    std::vector<int> rows;
    std::vector<const uint8_t*> pointers;
    Traffic stats;
    HybridHost hybrid;

    Impl(const std::string& path, int ctx, Limits limits) : file(path), model(file), context(ctx), batch(limits.batch) {
        if (ctx <= 0 || ctx > model.max_context || batch < 1 || batch > 512)
            throw std::invalid_argument("invalid NemoChonk context or batch");
        batch = std::min(batch, ctx);
        embeddings.resize(batch * width/32 * 34);
        rows.resize(batch*selected);
        pointers.resize(rows.size()*2);
        copy.init(batch*selected);
        size_t max_down_raw = 0;
        for (const auto& b : model.block)
            if (b.down_col_stride) max_down_raw = std::max(max_down_raw, b.down_exps.stride);
        const size_t kv_bytes = size_t(ctx)*kv_layers*kv_width*sizeof(half);
        const size_t work_bytes = w.layout(nullptr, batch, ctx);
        // The output projection is read once per sampled token, never for intermediate prompt rows.
        const char* mapped = std::getenv("TINTERO_NANO_HOST_OUTPUT");
        size_t requested = mapped && std::string(mapped) == "1" ? model.output.bytes() : 0;
        if (const char* value = std::getenv("TINTERO_NANO_HOST_MIB"); value && *value) {
            size_t mib = 0;
            const auto* end = value + std::strlen(value);
            auto parsed = std::from_chars(value, end, mib);
            if (parsed.ec != std::errc{} || parsed.ptr != end || mib > model.fixed_bytes/MiB)
                throw std::invalid_argument("invalid TINTERO_NANO_HOST_MIB");
            requested = mib*MiB;
        }
        // visit_dense starts with output. Stop at a weight boundary so no matrix spans devices.
        Arena layout{nullptr};
        model.visit_dense([&](Weight& weight) {
            if (layout.off < requested) layout.take<uint8_t>(weight.bytes());
        });
        const size_t host_bytes = layout.off, dense_bytes = model.fixed_bytes - host_bytes;
        const size_t required = dense_bytes + 2*recurrent_bytes + kv_bytes + work_bytes + max_down_raw;
        if (required > limits.vram) throw std::runtime_error("NemoChonk fixed weights and state exceed --vram-gb");
        host_rows = int(std::min<size_t>(experts, limits.ram / model.host_expert_set_bytes));
        dense.allocate(dense_bytes);
        Arena a{dense.as<uint8_t>()};
        Arena cpu{nullptr}, mapped_gpu{nullptr};
        if (host_bytes) {
            void* host;
            check(cudaHostAlloc(&host, host_bytes, cudaHostAllocMapped));
            host_dense.reset(host);
            void* device;
            check(cudaHostGetDevicePointer(&device, host, 0));
            cpu.base = static_cast<uint8_t*>(host);
            mapped_gpu.base = static_cast<uint8_t*>(device);
        }
        model.visit_dense([&](Weight& weight) {
            const size_t bytes = weight.bytes();
            if (cpu.off < host_bytes) {
                std::memcpy(cpu.take<uint8_t>(bytes), weight.data, bytes);
                weight.data = mapped_gpu.take<uint8_t>(bytes);
            } else {
                uint8_t* dst = a.take<uint8_t>(bytes);
                check(cudaMemcpy(dst, weight.data, bytes, cudaMemcpyHostToDevice));
                weight.data = dst;
            }
            file.release_pages(weight.file_offset, bytes);
        });
        rec.allocate(recurrent_bytes);
        checkpoint.allocate(recurrent_bytes);
        kv.allocate(kv_bytes);
        workspace.allocate(work_bytes);
        repack_stage.allocate(max_down_raw);
        w.layout(workspace.as<uint8_t>(), batch, ctx);

        size_t max_pair = 0, free = 0, total = 0;
        for (auto& b : model.block) max_pair = std::max(max_pair, b.pair_size());
        check(cudaMemGetInfo(&free, &total));
        const int max_unique = std::min(experts, batch*selected);
        constexpr size_t reserve = 384 * MiB;
        free = std::min(free, limits.vram-required);
        int capacity = int(std::min<size_t>(experts, limits.cache / model.expert_set_bytes));
        while (capacity > selected && size_t(capacity)*model.expert_set_bytes +
               size_t(std::max(0, max_unique-capacity))*max_pair + reserve > free) --capacity;
        std::fprintf(stderr, "NemoChonk: dense %.1f MiB, host dense %.1f MiB, KV %.1f MiB, available cache+scratch %.1f MiB\n",
                     double(dense_bytes)/MiB, double(host_bytes)/MiB, double(kv_bytes)/MiB, double(free)/MiB);
        if (capacity < selected || size_t(capacity)*model.expert_set_bytes + reserve > free)
            throw std::runtime_error("insufficient VRAM for NemoChonk expert cache");
        slot_bytes = capacity*model.expert_set_bytes;
        slots.allocate(slot_bytes);
        scratch_rows = int(std::min<size_t>(std::max(0, max_unique-capacity), (free-reserve-slot_bytes)/max_pair));
        const size_t scratch_bytes = size_t(scratch_rows) * max_pair;
        scratch.allocate(scratch_bytes);
        const size_t verify_bytes = recurrent_bytes + verify_gdp_bytes + verify_logits_bytes;
        size_t free_after = 0, total_after = 0;
        check(cudaMemGetInfo(&free_after, &total_after));
        const size_t used_vram = required + slot_bytes + scratch_bytes;
        if (SpecConfig::from_env().enabled && batch >= 2 && used_vram + verify_bytes <= limits.vram && free_after >= verify_bytes + 64 * MiB) {
            verify_rec.allocate(recurrent_bytes);
            verify_gdp.allocate(verify_gdp_bytes);
            verify_logits.allocate(verify_logits_bytes);
            verify_ready = true;
        }
        auto* current = slots.as<uint8_t>();
        auto* r = rec.as<float>();
        auto* keys = kv.as<half>();
        bool all_routed_cpu_ok = true;
        uint32_t sample_expert_type = 0;
        for (int l = 0; l < layers; ++l) {
            const Layer& b = model.block[l];
            auto& s = states[l];
            if (b.recurrent()) {
                s.recurrent = r;
                s.history = r + state_size;
                r += state_size + channels*3;
            } else {
                s.kv = keys;
                keys += size_t(ctx)*kv_width;
            }
            if (b.routed()) {
                s.cache = Cache(capacity);
                s.host = Cache(host_rows);
                s.slots = current;
                current += capacity*b.pair_size();
                hybrid.routed_layers.push_back(l);
                if (!sample_expert_type) sample_expert_type = uint32_t(b.up_exps.type);
                if (!cpu::supported(uint32_t(b.up_exps.type)) || !cpu::supported(uint32_t(b.down_exps.type))) {
                    all_routed_cpu_ok = false;
                }
            }
        }
        const Toggle db_toggle = parse_toggle("TINTERO_NEMOCHONK_CPU_DOORBELL");
        const Toggle pf_toggle = parse_toggle("TINTERO_NEMOCHONK_PREFILL_SPLIT");
        const bool cpu_ok = cpu::available() && all_routed_cpu_ok;
        const bool want_db = cpu_ok && (db_toggle == Toggle::On || (db_toggle == Toggle::Auto && capacity < experts));
        const bool want_pf = cpu_ok && batch > 1 &&
                             (pf_toggle == Toggle::On || (pf_toggle == Toggle::Auto && capacity < experts));
        if (want_db || want_pf) {
            hybrid.init_buffers(batch, want_db, want_pf);
            hybrid.split_cfg.pcie_gbps = measure_pcie_bandwidth_gbps(workspace.ptr, work_bytes, copy.stream);
            hybrid.split_cfg.cpu_gbps = cpu::benchmark_gbps(sample_expert_type, latent, hidden, hybrid.cpu_threads);
            hybrid.doorbell_enabled = want_db;
            hybrid.prefill_split_enabled = want_pf;
            if (want_db) {
                hybrid.service.start(hybrid.db_host, hybrid.routed_layers,
                                     [this](int layer, DoorbellLayerSlot& slot) { serve_doorbell_layer(layer, slot); });
            }
        }
        std::fprintf(stderr,
                     "NemoChonk Nano: ctx=%d batch=%d experts/layer=%d cache=%.1f MiB scratch_rows=%d"
                     " sparse_w2=%s spec_verify=%s doorbell=%s prefill_split=%s pcie=%.1fGB/s cpu=%.1fGB/s\n",
                     ctx, batch, capacity, double(slot_bytes)/MiB, scratch_rows,
                     model.sparse_w2 ? "on" : "off",
                     verify_ready ? "on" : "off",
                     hybrid.doorbell_enabled ? "on" : "off",
                     hybrid.prefill_split_enabled ? "on" : "off",
                     hybrid.split_cfg.pcie_gbps, hybrid.split_cfg.cpu_gbps);
        reset();
    }

    void reset() {
        check(cudaMemsetAsync(rec.ptr, 0, recurrent_bytes));
        pos = 0;
        saved = -1;
        verify_pos0 = -1;
        verify_len = 0;
    }

    float* verify_gdp_base(int rec_idx) const {
        return verify_gdp.as<float>() + size_t(rec_idx) * verify_gdp_stride;
    }

    void gdp(const Layer& b, State& s, int n, int rec_idx = -1, bool record_verify = false) {
        w.mv(b.gate, w.x, w.gate, n);
        w.mv(b.alpha, w.x, w.alpha, n);
        w.mv(b.beta, w.x, w.beta, n);
        if (record_verify && rec_idx >= 0) {
            float* dst = verify_gdp_base(rec_idx);
            float* rq = dst;
            float* rk = rq + size_t(kVerifyMaxTokens) * width;
            float* rv = rk + size_t(kVerifyMaxTokens) * 9216;
            float* ralpha = rv + size_t(kVerifyMaxTokens) * 4608;
            float* rbeta = ralpha + size_t(kVerifyMaxTokens) * heads;
            check(cudaMemcpyAsync(rq, w.q, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(rk, w.k, size_t(n) * 9216 * sizeof(float), cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(rv, w.v, size_t(n) * 4608 * sizeof(float), cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(ralpha, w.alpha, size_t(n) * heads * sizeof(float), cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(rbeta, w.beta, size_t(n) * heads * 3 * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        convolution<<<channels/256,256>>>(s.history, b.conv.f32(), w.q, w.k, w.v, w.mixed, n);
        l2_queries_keys<<<dim3(heads*4,n),128>>>(w.mixed);
        recurrent<<<dim3(heads,16), dim3(32,4)>>>(s.recurrent, w.mixed, w.alpha, w.beta, b.dt.f32(),
                                                  b.decay.f32(), w.gate, w.out, n);
        norm_heads<<<n*heads,64>>>(w.out, b.norm.f32());
    }

    void mqa(const Layer& b, State& s, int n) {
        w.mv(b.index_k, w.x, w.mixed, n);
        layer_norm<<<n,128>>>(w.mixed, b.k_norm.f32(), b.k_bias.f32(), 128);
        store_kv<<<n,256>>>(s.kv, w.k, w.v, w.mixed, pos);
        if (pos+n > index_limit) {
            w.mv(b.index_proj, w.x, w.alpha, n);
            layer_norm<<<n,256>>>(w.x, b.q_norm.f32(), b.q_bias.f32(), width);
            w.mv(b.index_q, w.x, w.mixed, n);
            index_scores<<<dim3((pos+n+7)/8,n),dim3(32,8)>>>(w.mixed, w.alpha, s.kv, w.scores, pos, context);
            index_keys<<<n,256>>>(w.scores, w.indices, pos, context);
        }
        attention<<<dim3(16,n),256>>>(w.q, s.kv, w.indices, pos, w.out);
    }

    void serve_doorbell_layer(int l, DoorbellLayerSlot& slot) {
        const Layer& b = model.block[l];
        State& s = states[l];
        const int nm = slot.n_misses;
        cpu::ExpertJob jobs[selected];
        for (int m = 0; m < nm; ++m) {
            const int id = slot.miss_experts[m];
            jobs[m].up = b.up_exps.data + static_cast<size_t>(id) * b.up_exps.stride;
            jobs[m].down = b.down_exps.data + static_cast<size_t>(id) * b.down_exps.stride;
            jobs[m].nt = 1;
            jobs[m].token[0] = 0;
            jobs[m].slot[0] = m;
        }
        const cpu::LayerDesc desc{
            uint32_t(b.up_exps.type), uint32_t(b.down_exps.type),
            b.up_exps.stride / hidden, b.down_exps.stride / latent,
            latent, hidden};
        cpu::run_layer(desc, jobs, nm, slot.compressed, 1, slot.cpu_out, hybrid.cpu_threads, 2000);
        if (host_rows < experts) {
            const size_t up = b.up_exps.stride, down = b.down_exps.stride;
            for (int m = 0; m < nm; ++m) {
                const int id = slot.miss_experts[m];
                auto discard = [&](int old) {
                    file.release_pages(b.up_exps.file_offset + old * up, up);
                    file.release_pages(b.down_exps.file_offset + old * down, down);
                };
                if (!host_rows) discard(id);
                else s.host.touch(id, discard);
            }
        }
    }

    void sync_row_map_to_device() {
        for (int l : hybrid.routed_layers) {
            const Cache& c = states[l].cache;
            int* dst = hybrid.row_map_host.data() + static_cast<size_t>(l) * experts;
            for (int e = 0; e < experts; ++e) dst[e] = c.lookup(e);
        }
        upload(w.row_map, hybrid.row_map_host.data(), hybrid.row_map_host.size() * sizeof(int));
        hybrid.row_map_dirty = false;
    }

    void route(int l, const Layer& b, const State& s, int n, bool use_doorbell) {
        route_logits<<<dim3(experts/4,n),dim3(32,4)>>>(w.routed, b.router.f32(), w.scores);
        choose<<<n,experts>>>(w.scores, b.bias.f32(), model.route_scale, w.ids, w.weights);
        w.mv(b.compress, w.routed, w.compressed, n);
        if (use_doorbell) {
            const size_t down_slot = b.down_col_stride ? b.down_col_stride : b.down_exps.stride;
            doorbell_plan_and_ring_kernel<<<1, 256>>>(
                w.ids, w.row_map + static_cast<size_t>(l) * experts, s.slots,
                b.up_exps.stride, down_slot, w.compressed, w.plan,
                &hybrid.db_dev->layers[l], hybrid.round_seq);
            return;
        }
        check(cudaMemcpyAsync(copy.ids, w.ids, n*selected*sizeof(int), cudaMemcpyDeviceToHost));
        if (n > 1 && hybrid.prefill_split_enabled) {
            check(cudaMemcpyAsync(hybrid.prefill_compressed, w.compressed,
                                  size_t(n) * latent * sizeof(float), cudaMemcpyDeviceToHost));
        }
        check(cudaEventRecord(copy.routed));
    }

    void stage(const Layer& b, State& s, std::span<const int> ids) {
        const int count = int(ids.size()), cap = s.cache.capacity();
        const size_t up = b.up_exps.stride, down_raw = b.down_exps.stride;
        const size_t down_slot = b.down_col_stride ? b.down_col_stride : down_raw;
        auto address = [&](int row) {
            return row < cap ? s.slots + row*(up+down_slot) : scratch.as<uint8_t>() + (row-cap)*(up+down_slot);
        };
        std::array<int, experts> misses;
        int nmiss = 0;
        s.cache.prepare(ids, {rows.data(), ids.size()}, scratch_rows,
                        [&](int id, int row) {
            auto* p = address(row);
            check(cudaMemcpyAsync(p, b.up_exps.data + up*id, up, cudaMemcpyHostToDevice, copy.stream));
            if (b.down_col_stride) {
                check(cudaMemcpyAsync(repack_stage.ptr, b.down_exps.data + down_raw*id, down_raw,
                                      cudaMemcpyHostToDevice, copy.stream));
                repack_w2_col_major_gpu(b.down_exps.type, repack_stage.as<uint8_t>(), p + up,
                                        b.down_exps.rows, b.down_exps.cols, copy.stream);
            } else {
                check(cudaMemcpyAsync(p + up, b.down_exps.data + down_raw*id, down_raw,
                                      cudaMemcpyHostToDevice, copy.stream));
            }
            misses[nmiss++] = id;
            ++stats.uploads;
            stats.bytes += up + down_raw;
        });
        if (nmiss) {
            hybrid.row_map_dirty = true;
            check(cudaEventRecord(copy.ready, copy.stream));
            check(cudaStreamWaitEvent(nullptr, copy.ready));
            if (host_rows < experts) {
                check(cudaEventSynchronize(copy.ready));
                for (int i = 0; i < nmiss; ++i) {
                    const int id = misses[i];
                    auto discard = [&](int old) {
                        file.release_pages(b.up_exps.file_offset + old*up, up);
                        file.release_pages(b.down_exps.file_offset + old*down_raw, down_raw);
                    };
                    if (!host_rows) discard(id);
                    else s.host.touch(id, discard);
                }
            }
        }
        stats.lookups += count;
        for (int i = 0; i < count; ++i) {
            pointers[i] = address(rows[i]);
            pointers[count+i] = pointers[i] + up;
        }
        upload(w.pointers, pointers.data(), 2*count*sizeof(const uint8_t*));
    }

    void moe_decode_doorbell(int l, const Layer& b) {
        quantize<<<latent / 256, 256>>>(w.compressed, w.mv.q, w.mv.scales, latent);
        launch_project_hits<false>(b.up_exps, w.plan, w.mv.q, w.mv.scales, w.up);
        relu_squared_hits_kernel<<<dim3(hidden / 256, selected), 256>>>(w.up, w.plan);
        if (b.down_col_stride) {
            sparse_w2_project(b.down_exps, w.up, w.down, selected,
                              w.plan->hit_down_ptrs, &w.plan->n_hits, w.plan->hit_slots);
        } else {
            quantize_hits_kernel<<<dim3(hidden / 256, selected), 256>>>(w.up, w.mv.q, w.mv.scales, w.plan);
            launch_project_hits<true>(b.down_exps, w.plan, w.mv.q, w.mv.scales, w.down);
        }
        doorbell_wait_kernel<<<1, 32>>>(w.plan, &hybrid.db_dev->layers[l], hybrid.round_seq);
        doorbell_scatter_kernel<<<dim3((latent / 4 + 255) / 256, selected), 256>>>(
            w.plan, &hybrid.db_dev->layers[l], w.down);
        combine<<<1, 256>>>(w.down, w.weights, b.routed_norm.f32(), w.x);
        w.mv(b.expand, w.x, w.extra, 1);
    }

    void moe_prefill_hybrid(const Layer& b, State& s, int n) {
        const int count = n * selected;
        const int cap = s.cache.capacity();
        const size_t up = b.up_exps.stride, down = b.down_exps.stride;
        const size_t down_slot = b.down_col_stride ? b.down_col_stride : down;
        auto address = [&](int row) {
            return row < cap ? s.slots + row * (up + down_slot) : scratch.as<uint8_t>() + (row - cap) * (up + down_slot);
        };
        check(cudaEventSynchronize(copy.routed));

        // Count occurrences per expert across the prefill chunk and collect cold misses.
        std::array<int, experts> counts{};
        std::array<int, experts> head{};
        head.fill(-1);
        std::vector<int> next_slot(static_cast<size_t>(count), -1);
        for (int slot = count; slot-- > 0;) {
            const int id = copy.ids[slot];
            ++counts[id];
            next_slot[slot] = head[id];
            head[id] = slot;
        }
        std::vector<ColdExpert> cold_misses;
        cold_misses.reserve(experts);
        for (int e = 0; e < experts; ++e) {
            if (counts[e] > 0 && s.cache.lookup(e) < 0) {
                cold_misses.push_back({e, counts[e]});
            }
        }
        const PrefillSplitDecision decision = plan_prefill_split(cold_misses, b.host_pair_size(), hybrid.split_cfg);
        std::array<uint8_t, experts> on_cpu{};
        for (int e : decision.cpu_experts) on_cpu[e] = 1;

        // Collect distinct GPU experts (VRAM hits + high-token PCIe misses).
        std::vector<int> gpu_experts;
        gpu_experts.reserve(experts);
        for (int e = 0; e < experts; ++e) {
            if (counts[e] > 0 && !on_cpu[e]) gpu_experts.push_back(e);
        }

        // Launch GPU uploads and grouped expert projections asynchronously BEFORE running CPU jobs.
        // Respect the cap + scratch_rows residency limit by splitting into sub-groups if needed.
        if (!gpu_experts.empty()) {
            const int max_gpu_unique = std::max(1, cap + scratch_rows);
            for (size_t g0 = 0; g0 < gpu_experts.size(); g0 += static_cast<size_t>(max_gpu_unique)) {
                if (g0 > 0) check(cudaStreamSynchronize(nullptr));
                const size_t g1 = std::min(gpu_experts.size(), g0 + static_cast<size_t>(max_gpu_unique));
                std::vector<int> sub_ids(gpu_experts.begin() + g0, gpu_experts.begin() + g1);
                std::vector<int> sub_rows(sub_ids.size());
                std::array<int, experts> pcie_misses;
                int nmiss = 0;
                s.cache.prepare(sub_ids, sub_rows, scratch_rows, [&](int id, int row) {
                    auto* p = address(row);
                    check(cudaMemcpyAsync(p, b.up_exps.data + up * id, up, cudaMemcpyHostToDevice, copy.stream));
                    if (b.down_col_stride) {
                        check(cudaMemcpyAsync(repack_stage.ptr, b.down_exps.data + down * id, down,
                                              cudaMemcpyHostToDevice, copy.stream));
                        repack_w2_col_major_gpu(b.down_exps.type, repack_stage.as<uint8_t>(), p + up,
                                                b.down_exps.rows, b.down_exps.cols, copy.stream);
                    } else {
                        check(cudaMemcpyAsync(p + up, b.down_exps.data + down * id, down,
                                              cudaMemcpyHostToDevice, copy.stream));
                    }
                    pcie_misses[nmiss++] = id;
                    ++stats.uploads;
                    stats.bytes += up + down;
                });
                if (nmiss) {
                    hybrid.row_map_dirty = true;
                    check(cudaEventRecord(copy.ready, copy.stream));
                    check(cudaStreamWaitEvent(nullptr, copy.ready));
                    if (host_rows < experts) {
                        check(cudaEventSynchronize(copy.ready));
                        for (int i = 0; i < nmiss; ++i) {
                            const int id = pcie_misses[i];
                            auto discard = [&](int old) {
                                file.release_pages(b.up_exps.file_offset + old * up, up);
                                file.release_pages(b.down_exps.file_offset + old * down, down);
                            };
                            if (!host_rows) discard(id);
                            else s.host.touch(id, discard);
                        }
                    }
                }

                // Group GPU slots by expert into tiles of up to 8 tokens sharing one weight matrix.
                hybrid.up_tiles_host.clear();
                hybrid.down_tiles_host.clear();
                hybrid.sparse_ptrs_host.clear();
                hybrid.sparse_slots_host.clear();
                int compact = 0;
                for (size_t k = 0; k < sub_ids.size(); ++k) {
                    const int e = sub_ids[k];
                    const uint8_t* w_base = address(sub_rows[k]);
                    int slot = head[e];
                    while (slot >= 0) {
                        mxfp4::GroupedTile ut{};
                        mxfp4::GroupedTile dt{};
                        ut.w = w_base;
                        dt.w = w_base + up;
                        while (slot >= 0 && ut.count < mxfp4::kGroupedTileTokens) {
                            const int cidx = compact++;
                            ut.in_idx[ut.count] = slot / selected;
                            ut.out_slot[ut.count] = cidx;
                            dt.in_idx[dt.count] = cidx;
                            dt.out_slot[dt.count] = slot;
                            if (b.down_col_stride) {
                                hybrid.sparse_ptrs_host.push_back(w_base + up);
                                hybrid.sparse_slots_host.push_back(slot);
                            }
                            ++ut.count;
                            ++dt.count;
                            slot = next_slot[slot];
                        }
                        hybrid.up_tiles_host.push_back(ut);
                        hybrid.down_tiles_host.push_back(dt);
                    }
                }
                const int n_tiles = static_cast<int>(hybrid.up_tiles_host.size());
                upload(w.up_tiles, hybrid.up_tiles_host.data(), static_cast<size_t>(n_tiles) * sizeof(mxfp4::GroupedTile));
                quantize<<<(n * latent) / 256, 256>>>(w.compressed, w.mv.q, w.mv.scales, n * latent);
                launch_project_grouped(b.up_exps, w.up_tiles, n_tiles, w.mv.q, w.mv.scales, w.up);
                relu_squared<<<(compact * hidden) / 256, 256>>>(w.up);
                if (b.down_col_stride) {
                    upload(w.pointers, hybrid.sparse_ptrs_host.data(), static_cast<size_t>(compact) * sizeof(const uint8_t*));
                    upload(w.sparse_slots, hybrid.sparse_slots_host.data(), static_cast<size_t>(compact) * sizeof(int));
                    sparse_w2_project(b.down_exps, w.up, w.down, compact, w.pointers, nullptr, w.sparse_slots);
                } else {
                    upload(w.down_tiles, hybrid.down_tiles_host.data(), static_cast<size_t>(n_tiles) * sizeof(mxfp4::GroupedTile));
                    quantize<<<(compact * hidden) / 256, 256>>>(w.up, w.mv.q, w.mv.scales, compact * hidden);
                    launch_project_grouped(b.down_exps, w.down_tiles, n_tiles, w.mv.q, w.mv.scales, w.down);
                }
            }
        }

        // Concurrently compute low-token cold experts on the CPU worker pool.
        if (!decision.cpu_experts.empty()) {
            if (hybrid.prefill_cpu_copy_pending) {
                check(cudaEventSynchronize(hybrid.prefill_cpu_copied));
                hybrid.prefill_cpu_copy_pending = false;
            }
            hybrid.prefill_jobs_host.clear();
            int n_cpu_slots = 0;
            for (int e : decision.cpu_experts) {
                cpu::ExpertJob job{};
                job.up = b.up_exps.data + static_cast<size_t>(e) * up;
                job.down = b.down_exps.data + static_cast<size_t>(e) * down;
                for (int slot = head[e]; slot >= 0; slot = next_slot[slot]) {
                    job.token[job.nt] = slot / selected;
                    job.slot[job.nt] = n_cpu_slots;
                    hybrid.prefill_cpu_slots[n_cpu_slots] = slot;
                    ++job.nt;
                    ++n_cpu_slots;
                }
                hybrid.prefill_jobs_host.push_back(job);
            }
            const cpu::LayerDesc desc{
                uint32_t(b.up_exps.type), uint32_t(b.down_exps.type),
                up / hidden, down / latent, latent, hidden};
            cpu::run_layer(desc, hybrid.prefill_jobs_host.data(),
                           static_cast<int>(hybrid.prefill_jobs_host.size()),
                           hybrid.prefill_compressed, n, hybrid.prefill_cpu_out,
                           hybrid.cpu_threads, 2000);
            if (host_rows < experts) {
                for (int e : decision.cpu_experts) {
                    auto discard = [&](int old) {
                        file.release_pages(b.up_exps.file_offset + old * up, up);
                        file.release_pages(b.down_exps.file_offset + old * down, down);
                    };
                    if (!host_rows) discard(e);
                    else s.host.touch(e, discard);
                }
            }
            upload(w.cpu_down, hybrid.prefill_cpu_out, static_cast<size_t>(n_cpu_slots) * latent * sizeof(float));
            upload(w.cpu_slots, hybrid.prefill_cpu_slots, static_cast<size_t>(n_cpu_slots) * sizeof(int));
            check(cudaEventRecord(hybrid.prefill_cpu_copied));
            hybrid.prefill_cpu_copy_pending = true;
            scatter_slots_kernel<<<dim3((latent / 4 + 255) / 256, n_cpu_slots), 256>>>(
                w.cpu_down, w.cpu_slots, n_cpu_slots, w.down);
        }

        stats.lookups += count;
        combine<<<n, 256>>>(w.down, w.weights, b.routed_norm.f32(), w.x);
        w.mv(b.expand, w.x, w.extra, n);
    }

    void moe(const Layer& b, State& s, int n) {
        check(cudaEventSynchronize(copy.routed));
        std::span<const int> ids(copy.ids, size_t(n)*selected);
        for (int first = 0; first < n;) {
            const int group = fitting_tokens(ids, s.cache.capacity()+scratch_rows);
            const int count = group*selected;
            // The copy stream may overwrite expert rows only after the previous group has consumed them.
            if (first) check(cudaStreamSynchronize(nullptr));
            stage(b, s, ids.first(count));
            w.mv(b.up_exps, w.compressed + first*latent, w.up, count, w.pointers, selected);
            relu_squared<<<count*hidden/256,256>>>(w.up);
            if (b.down_col_stride)
                sparse_w2_project(b.down_exps, w.up, w.down + first*selected*latent, count, w.pointers+count);
            else
                w.mv(b.down_exps, w.up, w.down + first*selected*latent, count, w.pointers+count);
            first += group;
            ids = ids.subspan(count);
        }
        combine<<<n,256>>>(w.down, w.weights, b.routed_norm.f32(), w.x);
        w.mv(b.expand, w.x, w.extra, n);
    }

    void chunk(std::span<const int> tokens, bool record_verify = false, std::span<const ImageRows> images = {}) {
        const int n = int(tokens.size());
        const bool use_doorbell = (n == 1 && hybrid.doorbell_enabled);
        if (use_doorbell) {
            if (hybrid.row_map_dirty) sync_row_map_to_device();
            if (++hybrid.round_seq == 0 || hybrid.round_seq == kDoorbellError) {
                check(cudaStreamSynchronize(nullptr));
                std::memset(hybrid.db_host, 0, sizeof(HostDoorbell));
                hybrid.round_seq = 1;
            }
            hybrid.service.begin_round(hybrid.round_seq);
        }
        const size_t stride = model.input.stride / vocab;
        for (int t = 0; t < n; ++t)
            std::memcpy(embeddings.data() + t*stride, model.input.data + tokens[t]*stride, stride);
        upload(w.embeddings, embeddings.data(), n*stride);
        embed<<<n,256>>>(w.embeddings, w.streams);
        overlay_images(images, pos, n, w.x, w.streams, nullptr);
        int rec_idx = 0;
        for (int l = 0; l < layers; ++l) {
            const Layer& b = model.block[l];
            State& s = states[l];
            read(w.streams, b.attn.read, b.attn.norm, w.x, n);
            if (b.routed()) {
                read(w.streams, b.read, b.pre_norm, w.routed, n);
                route(l, b, s, n, use_doorbell);
            }
            w.mv(b.q, w.x, w.q, n);
            w.mv(b.k, w.x, w.k, n);
            w.mv(b.v, w.x, w.v, n);
            if (b.recurrent()) gdp(b, s, n, rec_idx++, record_verify);
            else mqa(b, s, n);
            w.mv(b.out, w.out, w.x, n);
            write(w.streams, b.attn, w.x, nullptr, n);
            if (!b.ffn.read.data) continue;
            read(w.streams, b.ffn.read, b.ffn.norm, w.x, n);
            w.mv(b.up, w.x, w.ff, n);
            relu_squared<<<b.up.rows*n/256,256>>>(w.ff);
            w.mv(b.down, w.ff, w.out, n);
            if (b.routed()) {
                if (use_doorbell) moe_decode_doorbell(l, b);
                else if (n > 1 && hybrid.prefill_split_enabled) moe_prefill_hybrid(b, s, n);
                else moe(b, s, n);
            }
            write(w.streams, b.ffn, w.out, b.routed() ? w.extra : nullptr, n);
        }
        if (use_doorbell) {
            doorbell_finish_kernel<<<1, 1>>>(&hybrid.db_dev->finish_seq, hybrid.round_seq);
            const auto res = hybrid.service.end_round();
            stats.lookups += hybrid.routed_layers.size() * selected;
            if (res.error) std::rethrow_exception(res.error);
            if (res.tripped) {
                hybrid.doorbell_enabled = false;
                throw std::runtime_error("NemoChonk doorbell watchdog tripped");
            }
        }
        check(cudaGetLastError());
        pos += n;
    }

    std::vector<float> forward(std::span<const int> tokens, bool logits, std::span<const ImageRows> images = {}) {
        if (tokens.empty() || tokens.size() > size_t(context-pos))
            throw std::invalid_argument("NemoChonk context exceeded or empty input");
        for (int token : tokens)
            if (token < 0 || token >= vocab) throw std::invalid_argument("invalid NemoChonk token");
        verify_pos0 = -1;
        verify_len = 0;
        size_t n = 0;
        while (!tokens.empty()) {
            n = std::min(tokens.size(), size_t(batch));
            chunk(tokens.first(n), false, images);
            tokens = tokens.subspan(n);
        }
        if (!logits) return {};
        read(w.streams + (n-1)*width, model.read, model.norm, w.x, 1);
        w.mv(model.output, w.x, w.logits, 1);
        std::vector<float> result(vocab);
        check(cudaMemcpy(result.data(), w.logits, vocab*sizeof(float), cudaMemcpyDeviceToHost));
        return result;
    }

    // Speculative verification hook: snapshot recurrent state, run `tokens` in one chunk,
    // return logits for every position [0..n-1], and record per-layer GDP inputs for exact rollback.
    std::vector<float> verify(std::span<const int> tokens) {
        const int max_n = std::min(kVerifyMaxTokens, batch);
        if (!verify_ready)
            throw std::logic_error("NemoChonk speculative verify unavailable");
        if (tokens.empty() || int(tokens.size()) > max_n || tokens.size() > size_t(context - pos))
            throw std::invalid_argument("NemoChonk verify window out of range");
        for (int token : tokens)
            if (token < 0 || token >= vocab) throw std::invalid_argument("invalid NemoChonk token");
        check(cudaMemcpyAsync(verify_rec.ptr, rec.ptr, recurrent_bytes, cudaMemcpyDeviceToDevice));
        verify_pos0 = pos;
        verify_len = int(tokens.size());
        chunk(tokens, /*record_verify=*/true);
        const int n = verify_len;
        read(w.streams, model.read, model.norm, w.x, n);
        w.mv(model.output, w.x, verify_logits.as<float>(), n);
        std::vector<float> result(size_t(n) * vocab);
        check(cudaMemcpy(result.data(), verify_logits.ptr, size_t(n) * vocab * sizeof(float), cudaMemcpyDeviceToHost));
        return result;
    }

    // Restore recurrent and KV position state to the exact prefix of `keep` tokens from the last verify().
    void rollback_verify(int keep) {
        if (verify_len <= 0 || keep < 0 || keep > verify_len)
            throw std::logic_error("invalid NemoChonk verify rollback");
        if (keep == verify_len) {
            verify_pos0 = -1;
            verify_len = 0;
            return;
        }
        check(cudaMemcpyAsync(rec.ptr, verify_rec.ptr, recurrent_bytes, cudaMemcpyDeviceToDevice));
        if (keep > 0) {
            int rec_idx = 0;
            for (int l = 0; l < layers; ++l) {
                const Layer& b = model.block[l];
                if (!b.recurrent()) continue;
                State& s = states[l];
                float* base = verify_gdp_base(rec_idx++);
                float* rq = base;
                float* rk = rq + size_t(kVerifyMaxTokens) * width;
                float* rv = rk + size_t(kVerifyMaxTokens) * 9216;
                float* ralpha = rv + size_t(kVerifyMaxTokens) * 4608;
                float* rbeta = ralpha + size_t(kVerifyMaxTokens) * heads;
                convolution<<<channels/256,256>>>(s.history, b.conv.f32(), rq, rk, rv, w.mixed, keep);
                l2_queries_keys<<<dim3(heads*4, keep), 128>>>(w.mixed);
                recurrent<<<dim3(heads,16), dim3(32,4)>>>(s.recurrent, w.mixed, ralpha, rbeta,
                                                          b.dt.f32(), b.decay.f32(), w.gate, w.out, keep);
            }
        }
        pos = verify_pos0 + keep;
        verify_pos0 = -1;
        verify_len = 0;
        check(cudaGetLastError());
    }
};

Engine::Engine(const std::string& path, int ctx, Limits limits) : impl_(std::make_unique<Impl>(path, ctx, limits)) {}
Engine::~Engine() = default;
void Engine::reset() { impl_->reset(); }
int Engine::position() const { return impl_->pos; }
int Engine::capacity() const { return impl_->context; }
int Engine::batch_size() const { return impl_->batch; }
size_t Engine::cache_bytes() const { return impl_->slot_bytes; }
Traffic Engine::traffic() const { return impl_->stats; }
std::vector<float> Engine::prefill_images(std::span<const int> tokens, bool logits,
                                           std::span<const ImageRows> images) {
    return impl_->forward(tokens, logits, images);
}

std::vector<float> Engine::forward(std::span<const int> t, bool logits) { return impl_->forward(t, logits); }
bool Engine::verify_supported() const { return impl_->verify_ready; }
int Engine::verify_max_tokens() const { return impl_->verify_ready ? std::min(kVerifyMaxTokens, impl_->batch) : 1; }
std::vector<float> Engine::verify(std::span<const int> t) { return impl_->verify(t); }
void Engine::rollback_verify(int keep) { impl_->rollback_verify(keep); }

void Engine::save_prefix() {
    check(cudaMemcpyAsync(impl_->checkpoint.ptr, impl_->rec.ptr, recurrent_bytes, cudaMemcpyDeviceToDevice));
    impl_->saved = impl_->pos;
}

void Engine::restore_prefix() {
    if (impl_->saved < 0) throw std::logic_error("no saved NemoChonk prefix");
    check(cudaMemcpyAsync(impl_->rec.ptr, impl_->checkpoint.ptr, recurrent_bytes, cudaMemcpyDeviceToDevice));
    impl_->pos = impl_->saved;
    impl_->verify_pos0 = -1;
    impl_->verify_len = 0;
}

std::string Engine::arithmetic() const {
    return std::string("w2=") + (impl_->model.sparse_w2 ? "sparse" : "dense") +
           " doorbell=" + (impl_->hybrid.doorbell_enabled ? "1" : "0") +
           " split=" + (impl_->hybrid.prefill_split_enabled ? "1" : "0");
}

size_t Engine::state_bytes() const { return recurrent_bytes; }
size_t Engine::row_bytes() const { return kv_layers * kv_width * sizeof(half); }
size_t Engine::row_layers() const { return kv_layers; }

void Engine::read_state(std::span<uint8_t> dst, bool checkpoint) const {
    if (dst.size() != recurrent_bytes || (checkpoint && impl_->saved < 0))
        throw std::logic_error("invalid NemoChonk state copy");
    impl_->host_copies.read(dst.data(), checkpoint ? impl_->checkpoint.ptr : impl_->rec.ptr, recurrent_bytes);
}

void Engine::write_state(std::span<const uint8_t> src, size_t position) {
    if (src.size() != recurrent_bytes || position > size_t(impl_->context))
        throw std::logic_error("invalid NemoChonk state copy");
    impl_->host_copies.write(impl_->rec.ptr, src.data(), recurrent_bytes);
    impl_->pos = int(position);
    impl_->verify_pos0 = -1;
    impl_->verify_len = 0;
}

void Engine::read_rows(size_t from, size_t to, uint8_t* dst) const {
    if (from > to || to > size_t(impl_->context)) throw std::logic_error("invalid NemoChonk rows");
    const size_t bytes = (to-from)*kv_width*sizeof(half);
    for (size_t l = 0; bytes && l < kv_layers; ++l, dst += bytes)
        impl_->host_copies.read(dst, impl_->kv.as<half>() + (l*impl_->context + from)*kv_width, bytes);
}

void Engine::write_rows(size_t from, size_t to, const uint8_t* src) {
    if (from > to || to > size_t(impl_->context)) throw std::logic_error("invalid NemoChonk rows");
    const size_t bytes = (to-from)*kv_width*sizeof(half);
    for (size_t l = 0; bytes && l < kv_layers; ++l, src += bytes)
        impl_->host_copies.write(impl_->kv.as<half>() + (l*impl_->context + from)*kv_width, src, bytes);
}

} // namespace nemo
