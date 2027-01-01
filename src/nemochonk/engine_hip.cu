#include "engine.hpp"
#include "cache.hpp"
#include "kernels.cuh"
#ifdef STRATA_USE_HIP
#include "../ik2/ik2_kernels.cuh"
#endif

#include <cstdio>
#include <cstdlib>
#include <thread>

namespace nemo {
namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("NemoChonk GPU: ") + cudaGetErrorString(result));
}

struct Device {
    void* ptr = nullptr;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (ptr) (void)cudaFree(ptr); }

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
        if (stream) (void)cudaStreamSynchronize(stream);
        if (ids) (void)cudaFreeHost(ids);
        if (routed) (void)cudaEventDestroy(routed);
        if (ready) (void)cudaEventDestroy(ready);
        if (stream) (void)cudaStreamDestroy(stream);
    }
};

// A single pinned slot suffices. The next chunk can use the device
// workspace while the CPU sends the previous slot to the B50.
struct PrefillSlot {
    float* rows = nullptr;
    cudaEvent_t ready = nullptr;

    void init(int batch) {
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaMallocHost(&rows, (batch+1)*width*sizeof(float)));
    }
    ~PrefillSlot() {
        if (ready) (void)cudaEventSynchronize(ready);
        if (rows) (void)cudaFreeHost(rows);
        if (ready) (void)cudaEventDestroy(ready);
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
    float *x, *routed, *q, *k, *v, *mixed, *out, *gate, *alpha, *beta, *ff, *extra;
    float *scores, *up, *down, *weights, *logits;
    int score_capacity;
    int *ids, *indices;
    const uint8_t** pointers;
    Projections mv;

    size_t layout(uint8_t* memory, int batch, int context, int steps) {
        Arena a{memory};
        auto rows = [&](size_t n) { return a.take<float>(batch*n); };
        streams = a.take<float3>(batch*width);
        embeddings = a.take<uint8_t>(batch*width*2 + (steps+1)*sizeof(int));
        x = rows(width); routed = rows(width);
        q = rows(4096); k = rows(9216); v = rows(4608);
        mixed = rows(channels); out = rows(4096); gate = rows(1536);
        alpha = rows(heads); beta = rows(heads*3);
        ff = rows(12288); extra = rows(width);
        // Router scores and sparse key selection finish before the expert
        // expansion on the same stream. Even a one-token batch needs room
        // to score every visible key for one query.
        score_capacity = std::max(context, batch*hidden*selected);
        scores = up = a.take<float>(score_capacity);
        down = rows(latent * selected);
        weights = rows(selected);
        const size_t row_space = std::max<size_t>(vocab, sizeof(IndexScratch)/sizeof(float));
        logits = a.take<float>((steps+1)*row_space);
        ids = a.take<int>(batch*selected);
        indices = a.take<int>(batch*index_limit);
        pointers = a.take<const uint8_t*>(batch*selected*2);
        mv.q = a.take<int8_t>(batch*hidden*selected);
        mv.scales = a.take<half>(batch*hidden*selected/32);
#ifdef STRATA_USE_HIP
        mv.q_capacity = batch*hidden*selected;
        // Dense projections run outside the lifetimes of scores and routed
        // expert activations on this stream. Stage one Q6_K matrix at a time.
        mv.weight_scratch = reinterpret_cast<uint8_t*>(up);
        mv.weight_capacity = size_t(score_capacity)*sizeof(float);
#endif
        return a.off;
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

constexpr size_t recurrent_bytes = 32 * size_t(state_size + channels * 3) * sizeof(float);
constexpr size_t kv_layers = 8, kv_width = 640;    // key, value and index key of one token
constexpr size_t MiB = 1u << 20;

// HIP can retain mappings for pageable host transfers until the process exits.
// Reuse one pinned buffer so the OS can release model pages as we advance.
struct WeightLoader {
    const strata::GgufFile& file;
#ifdef STRATA_USE_HIP
    static constexpr size_t chunk = 64 * MiB;
    uint8_t* staging = nullptr;
    ~WeightLoader() { if (staging) (void)cudaFreeHost(staging); }
#endif

    Device scratch;

    static size_t dense_size(const Weight& w) {
        if (w.type != 18 && w.type != 21) return w.bytes();
        return size_t(w.cols/256)*w.rows*sizeof(PackedIQ3);
    }

    template<int Type>
    void pack(Arena& arena, Weight& w) {
        constexpr size_t batch = 65536;
        constexpr int block = expert_block<Type>;
        if (!scratch.ptr) scratch.allocate(batch*expert_block<21>);
        const size_t blocks = w.bytes()/block;
        auto* dst = arena.take<PackedIQ3>(blocks);
        for (size_t first = 0; first < blocks; first += batch) {
            const size_t count = std::min(blocks-first, batch);
            check(cudaMemcpy(scratch.ptr, w.data+first*block, count*block, cudaMemcpyHostToDevice));
            repack_iq3<Type><<<count,32>>>(scratch.as<uint8_t>(), dst+first);
        }
        check(cudaGetLastError());
        file.release_pages(w.file_offset, w.bytes());
        w.data = reinterpret_cast<const uint8_t*>(dst);
        w.stride = blocks*sizeof(PackedIQ3);
        w.type = Type == 21 ? packed_iq3_s : packed_iq3_xxs;
    }

    // Some GGUF routers are BF16 values widened to FP32. Keep the original
    // arena budget and narrow only if every input bit is recoverable.
    bool compact_router(uint8_t* dst, Weight& w, const Model& model) {
        if (w.type != 0 || w.cols != width || w.rows != experts || w.count != 1) return false;
        for (const auto& b : model.block) {
            if (&w != &b.router || b.compress.type != 8 || b.up.type == 8) continue;
            std::vector<uint16_t> compact(width*experts);
            for (size_t j = 0; j < compact.size(); ++j) {
                uint32_t bits;
                std::memcpy(&bits, w.data+j*sizeof(bits), sizeof(bits));
                if (bits & 0xffffu) return false;
                compact[j] = bits >> 16;
            }
            check(cudaMemcpy(dst, compact.data(), w.bytes()/2, cudaMemcpyHostToDevice));
            file.release_pages(w.file_offset, w.bytes());
            w.type = 30;
            w.stride /= 2;
            return true;
        }
        return false;
    }

    void load(uint8_t* dst, const Weight& w) {
#ifdef STRATA_USE_HIP
        if (!staging) check(cudaMallocHost(&staging, chunk));
        for (size_t offset = 0; offset < w.bytes(); offset += chunk) {
            const size_t bytes = std::min(chunk, w.bytes() - offset);
            if (bytes == chunk) {
                // Fault independent ranges concurrently to keep the NVMe busy.
                constexpr size_t stripe = chunk / 4;
                auto read = [&](size_t i) {
                    std::memcpy(staging + i*stripe, w.data + offset + i*stripe, stripe);
                };
                std::jthread a(read, 1), b(read, 2), c(read, 3);
                read(0);
            } else {
                std::memcpy(staging, w.data + offset, bytes);
            }
            check(cudaMemcpy(dst + offset, staging, bytes, cudaMemcpyHostToDevice));
        }
#else
        check(cudaMemcpy(dst, w.data, w.bytes(), cudaMemcpyHostToDevice));
#endif
        file.release_pages(w.file_offset, w.bytes());
    }
};

void upload(void* dst, const void* src, size_t n) {
    check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice));
}

void read(const float3* streams, Weight selector, Weight gain, float* dst, int n,
          cudaStream_t stream = nullptr) {
    read_streams<<<n,256, 0, stream>>>(streams, selector.f32(), gain.f32(), dst);
}

void write(float3* streams, const Residual& r, float* x, float* add, int n, cudaStream_t stream) {
    if (r.mix.type == 1)
        write_streams<<<n*width/256,256,0,stream>>>(streams, reinterpret_cast<const half*>(r.mix.data), r.write.f32(), x, add);
    else
        write_streams<<<n*width/256,256,0,stream>>>(streams, r.mix.data, r.mix.type, r.write.f32(), x, add);
}

#ifdef STRATA_USE_HIP
// Capture on a private stream, then replay on the engine's default stream
// after embedding upload. Verification includes the vocabulary projection.
struct DecodeGraphs {
    // Keep distinct graphs for each index selector, including the switch
    // to parallel selection above 32 Ki visible positions.
    static constexpr std::array limits{256, index_limit, 4096, 8192, 16384,
                                       IndexScratch::threshold, 65536, 131072, 262144, 524288, 786432, IndexScratch::limit};
    // Single-token greedy replay includes the head. Full-logit calls
    // and verification windows of up to hip_verify_rows keep their own graphs.
    cudaGraphExec_t exec[hip_verify_rows+1][limits.size()]{};
    cudaStream_t stream = nullptr;
    bool enabled = false;

    ~DecodeGraphs() {
        for (auto& width : exec)
            for (auto graph : width) if (graph) (void)cudaGraphExecDestroy(graph);
        if (stream) (void)cudaStreamDestroy(stream);
    }

    template<class F> bool replay(int visible, int rows, bool greedy, cudaStream_t& launch_stream, F capture) {
        if (!enabled || visible < 32 || visible > limits.back()) return false;
        // A window crossing the sparse threshold requires a mix of dense
        // and indexed rows. Launch it directly once at the transition.
        if (visible > index_limit && visible-rows < index_limit) return false;
        int slot = 0;
        while (visible > limits[slot]) ++slot;
        auto& executable = exec[greedy ? hip_verify_rows : rows-1][slot];
        if (!executable) {
            cudaGraph_t graph = nullptr;
            auto status = stream ? cudaSuccess : cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (status == cudaSuccess)
                status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (status == cudaSuccess) {
                launch_stream = stream;
                try {
                    capture(limits[slot]);
                } catch (...) {
                    launch_stream = nullptr;
                    (void)cudaStreamEndCapture(stream, &graph);
                    if (graph) (void)cudaGraphDestroy(graph);
                    throw;
                }
                launch_stream = nullptr;
                status = cudaStreamEndCapture(stream, &graph);
            }
            if (status == cudaSuccess) status = cudaGraphInstantiate(&executable, graph, 0);
            if (graph) (void)cudaGraphDestroy(graph);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "NemoChonk: disabling HIP graphs: %s\n", cudaGetErrorString(status));
                (void)cudaGetLastError();
                enabled = false;
                return false;
            }
            std::fprintf(stderr, "NemoChonk: captured HIP graph up to %d positions (rows=%d)%s\n",
                         limits[slot], rows, greedy ? " greedy" : "");
        }
        // Never retry after submission. Replaying a partial update would
        // advance the recurrent state twice.
        check(cudaGraphLaunch(executable, nullptr));
        return true;
    }
};
#endif

} // namespace

struct Engine::Impl {
    enum class Pass { forward, verify, greedy };
    strata::GgufFile file;
    Model model;
    int context, batch, pos = 0, saved = -1;
    Device dense, workspace, rec, checkpoint, kv, slots, scratch, anchor;
    Device prompt_weights;
    std::array<Layer, layers> prompt_blocks;
    int steps, pending = 0;
    Workspace w;
    std::array<State, layers> states;
    std::vector<uint8_t> embeddings;
    bool resident = false;
    int resident_lookups = 0;
    Transfers copy;
    HostCopies host_copies;
    PrefillSlot prefill;
    size_t slot_bytes = 0;
    int host_rows = experts;
    std::vector<int> rows;
    std::vector<const uint8_t*> pointers;
    Traffic stats;
#ifdef STRATA_USE_HIP
    DecodeGraphs graphs;
#endif

    // Keep decode in native IQ3. Prompt tiles reuse the expanded view
    // across token groups, but must never displace resident experts.
    void cache_prompt_weights(size_t budget) {
        Model packed = model;
        auto each = [&](auto visit) {
            packed.visit_dense([&](Weight& weight) {
                if (&weight != &packed.output && (weight.type == 18 || weight.type == 21)) visit(weight);
            });
        };
        Arena size;
        each([&](Weight& weight) { size.take<uint8_t>(WeightLoader::dense_size(weight)); });
        if (!size.off || size.off > budget) return;
        auto status = cudaMalloc(&prompt_weights.ptr, size.off);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            prompt_weights.ptr = nullptr;
            return;
        }
        check(status);
        Arena layout{prompt_weights.as<uint8_t>()};
        each([&](Weight& weight) {
            const size_t blocks = size_t(weight.cols/256)*weight.rows;
            auto* dst = layout.take<PackedIQ3>(blocks);
            if (weight.type == 18) repack_iq3<18><<<blocks,32>>>(weight.data, dst);
            else repack_iq3<21><<<blocks,32>>>(weight.data, dst);
            weight.type = weight.type == 18 ? packed_iq3_xxs : packed_iq3_s;
            weight.data = reinterpret_cast<const uint8_t*>(dst);
            weight.stride = blocks*sizeof(PackedIQ3);
        });
        check(cudaGetLastError());
        prompt_blocks = packed.block;
        std::fprintf(stderr, "Nano: cached %.1f MiB IQ3 for prefill\n", double(size.off)/MiB);
    }

    Impl(const std::string& path, int ctx, Limits limits)
        : file(path), model(file), context(ctx), batch(limits.batch), steps(std::max(limits.mtp_steps, limits.suffix_steps)) {
        if (ctx <= 0 || ctx > model.max_context || batch < 1 || batch > max_chunk)
            throw std::invalid_argument("invalid NemoChonk context or batch");
        if (steps < 0 || steps >= hip_verify_rows || steps >= std::min(ctx, batch))
            throw std::invalid_argument("invalid NemoChonk MTP depth for context or batch");
#ifdef STRATA_USE_HIP
        int device = 0;
        cudaDeviceProp props{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&props, device));
        const std::string arch(props.gcnArchName);
        const auto target = arch.substr(0, arch.find(':'));
        w.mv.shared_iq = target == "gfx1151";
        if (!w.mv.shared_iq) batch = std::min(batch, 512);
        w.mv.fast_decode = target == "gfx1201" || target == "gfx1151";
        if (limits.mtp_steps && !w.mv.fast_decode) throw std::invalid_argument("MTP requires gfx1201 or gfx1151");
#endif
        batch = std::min(batch, ctx);
        if (limits.mtp_steps) prefill.init(batch);
        embeddings.resize(batch * (model.input.stride/vocab));
        rows.resize(batch*selected);
        pointers.resize(rows.size()*2);
        const size_t kv_bytes = size_t(ctx)*kv_layers*kv_width*sizeof(half);
        const size_t work_bytes = w.layout(nullptr, batch, ctx, steps);
        size_t required = model.fixed_bytes + (2+steps)*recurrent_bytes + kv_bytes + work_bytes;
        if (required > limits.vram) throw std::runtime_error("NemoChonk fixed weights and state exceed --vram-gb");
        host_rows = int(std::min<size_t>(experts, limits.ram / model.expert_set_bytes));
        WeightLoader loader{file};
        size_t dense_bytes = model.fixed_bytes;
        if (w.mv.fast_decode && !w.mv.shared_iq) {
            Arena layout;
            model.visit_dense([&](Weight& weight) {
                layout.take<uint8_t>(WeightLoader::dense_size(weight));
            });
            if (layout.off - dense_bytes <= limits.vram - required) {
                required += layout.off - dense_bytes;
                dense_bytes = layout.off;
            }
        }
        dense.allocate(dense_bytes);
        Arena a{dense.as<uint8_t>()};
        model.visit_dense([&](Weight& weight) {
            if (dense_bytes != model.fixed_bytes && weight.type == 21) loader.pack<21>(a, weight);
            else if (dense_bytes != model.fixed_bytes && weight.type == 18) loader.pack<18>(a, weight);
            else {
                uint8_t* dst = a.take<uint8_t>(weight.bytes());
                if (!w.mv.shared_iq || !loader.compact_router(dst, weight, model))
                    loader.load(dst, weight);
                weight.data = dst;
            }
        });
        rec.allocate(recurrent_bytes);
        checkpoint.allocate(recurrent_bytes);
        anchor.allocate(steps*recurrent_bytes);
        kv.allocate(kv_bytes);
        workspace.allocate(work_bytes);
        w.layout(workspace.as<uint8_t>(), batch, ctx, steps);

        size_t max_pair = 0, free = 0, total = 0;
        for (auto& b : model.block) max_pair = std::max(max_pair, b.pair_size());
        check(cudaMemGetInfo(&free, &total));
        const int max_unique = std::min(experts, batch*selected);
        constexpr size_t reserve = 384 * MiB;
        free = std::min(free, limits.vram-required);
        int capacity = int(std::min<size_t>(experts, limits.cache / model.expert_set_bytes));
        while (capacity >= selected && size_t(capacity)*model.expert_set_bytes +
               size_t(std::max(0, max_unique-capacity))*max_pair + reserve > free) --capacity;
        if (capacity < selected) throw std::runtime_error("insufficient VRAM for NemoChonk expert cache");
        slot_bytes = capacity*model.expert_set_bytes;
        resident = capacity == experts;
#ifdef STRATA_USE_HIP
        const char* setting = std::getenv("NEMO_HIP_GRAPHS");
        graphs.enabled = resident && w.mv.fast_decode && (!setting || std::strcmp(setting, "0") != 0);
        if (graphs.enabled) embeddings.resize(embeddings.size() + (steps+1)*sizeof(int));
#endif
        if (!resident) copy.init(batch*selected);
        slots.allocate(slot_bytes);
        scratch.allocate(std::max(0, max_unique-capacity)*max_pair);
        if (resident && w.mv.shared_iq && batch >= 128)
            cache_prompt_weights(free-slot_bytes-reserve);
        auto* current = slots.as<uint8_t>();
        auto* r = rec.as<float>();
        auto* keys = kv.as<half>();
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
                if (resident) {
                    resident_lookups += selected;
                    // Keep the GGUF layout in the existing slot allocation.
                    for (const Weight* tensor : {&b.up_exps, &b.down_exps}) {
                        loader.load(current, *tensor);
                        current += tensor->bytes();
                    }
                } else {
                    current += capacity*b.pair_size();
                }
            }
        }
        std::fprintf(stderr, "NemoChonk Nano: ctx=%d batch=%d experts/layer=%d cache=%.1f MiB mode=%s\n",
                     ctx, batch, capacity, double(slot_bytes)/MiB, resident ? "resident" : "on-demand");
        reset();
    }

    void reset() {
        check(cudaMemsetAsync(rec.ptr, 0, recurrent_bytes));
        pos = 0;
        saved = -1;
        pending = 0;
    }

#ifdef STRATA_USE_HIP
    // The model loader validates the four input sizes and width output rows.
    template<int Cols>
    void project_residual(const Weight& weight, const Residual& residual, int n) {
        auto run = [&]<int N, int Type>() {
            project_dense_residual<Cols,N,Type><<<width/4,dim3(32,4),0,w.mv.stream>>>(weight.data, w.mv.q, w.mv.scales,
                w.streams, residual.mix.data, residual.mix.type, residual.write.f32(),
                Cols == latent ? w.out : nullptr);
        };
        dispatch_rows(n, [&]<int N>() {
            if (weight.type == 8) run.template operator()<N,8>();
            else run.template operator()<N,14>();
        });
    }
#endif

    void gdp(const Layer& b, State& s, int n, bool verify, bool fuse_gates) {
        float* snapshot = verify ? anchor.as<float>() + (s.recurrent - rec.as<float>()) : nullptr;
        // Match single-token decode and retain each possible rollback point.
        constexpr int stride = recurrent_bytes / sizeof(float);
#ifdef STRATA_USE_HIP
        const bool tiled = w.mv.shared_iq && !verify && n >= conv_tile;
        if (tiled) {
            prefill_conv<<<dim3(channels/128 + conv_tile, (n+conv_tile-1)/conv_tile),128,0,w.mv.stream>>>(
                s.history, b.conv.f32(), w.q, w.k, w.v, w.mixed, n, w.alpha, w.beta, b.dt.f32(), b.decay.f32());
        } else if (w.mv.fast_decode && (n == 1 || verify)) {
            // The samples for each rollback point are still in registers.
            RecurrentGates gates{reinterpret_cast<const uint16_t*>(b.alpha.data),
                reinterpret_cast<const uint16_t*>(b.beta.data), w.x, w.alpha, w.beta};
            const int blocks = channels/128 + (fuse_gates ? n*heads : 0);
            convolution<true><<<blocks,128,0,w.mv.stream>>>(s.history, b.conv.f32(), w.q, w.k, w.v,
                w.mixed, n, snapshot ? snapshot+state_size : nullptr, stride, gates);
        } else
#endif
        {
            for (int i = 0; i < (verify ? n : 1); ++i) {
                convolution<<<channels/256,256,0,w.mv.stream>>>(s.history, b.conv.f32(), w.q+i*width, w.k+i*9216,
                                                               w.v+i*4608, w.mixed+i*channels, verify ? 1 : n);
                if (verify && i+1 < n)
                    check(cudaMemcpyAsync(snapshot+i*stride+state_size, s.history, channels*3*sizeof(float),
                                          cudaMemcpyDeviceToDevice, w.mv.stream));
            }
            l2_queries_keys<<<dim3(heads*4,n),128, 0, w.mv.stream>>>(w.mixed);
        }
#ifdef STRATA_USE_HIP
        if (w.mv.shared_iq && n <= 8 && w.mv.decode_rows(n) && (b.out.type == 8 || b.out.type == 14)) {
            recurrent_quant<<<heads,1024,0,w.mv.stream>>>(s.recurrent, w.mixed, w.alpha, w.beta, b.dt.f32(),
                b.decay.f32(), w.gate, b.norm.f32(), w.mv.q, w.mv.scales, n, snapshot, stride);
            project_residual<1536>(b.out, b.attn, n);
            return;
        }
        if (tiled) {
            recurrent<true><<<dim3(heads,16), dim3(32,4), 0, w.mv.stream>>>(
                s.recurrent, w.mixed, w.alpha, w.beta, nullptr, nullptr, w.gate, w.out, n);
        } else
#endif
        {
            recurrent<<<dim3(heads,16), dim3(32,4), 0, w.mv.stream>>>(s.recurrent, w.mixed, w.alpha, w.beta,
                b.dt.f32(), b.decay.f32(), w.gate, w.out, n, snapshot, stride);
        }
#ifdef STRATA_USE_HIP
        if (w.mv.decode_rows(n) && (b.out.type == 8 || b.out.type == 14)) {
            norm_heads<true><<<n*heads,64,0,w.mv.stream>>>(w.out, b.norm.f32(), w.mv.q, w.mv.scales);
            project_residual<1536>(b.out, b.attn, n);
            return;
        }
#endif
        norm_heads<<<n*heads,64, 0, w.mv.stream>>>(w.out, b.norm.f32());
        w.mv(b.out, w.out, w.x, n);
        write(w.streams, b.attn, w.x, nullptr, n, w.mv.stream);
    }

    void mqa(const Layer& b, State& s, int n, int visible, const int* position, bool verify, bool grouped) {
#ifdef STRATA_USE_HIP
        if (grouped) {
            store_kv_decode<<<n,128,0,w.mv.stream>>>(s.kv, w.k, w.v, w.extra, b.k_norm.f32(), b.k_bias.f32(),
                                                     pos, position);
        } else
#endif
        {
            layer_norm<<<n,128, 0, w.mv.stream>>>(w.mixed, b.k_norm.f32(), b.k_bias.f32(), 128);
            store_kv<<<n,256, 0, w.mv.stream>>>(s.kv, w.k, w.v, w.mixed, pos, position);
            if (visible > index_limit) {
                layer_norm<<<n,256, 0, w.mv.stream>>>(w.x, b.q_norm.f32(), b.q_bias.f32(), width);
                // Layer normalization changed x, so index_q needs fresh scales.
                w.mv(b.index_q, w.x, w.mixed, n);
            }
        }
        if (visible > index_limit) {
            // Split queries only. Each still ranks its entire causal prefix.
            const int queries = w.score_capacity / visible;
            for (int first = 0; first < n; first += queries) {
                const int count = std::min(n-first, queries);
                int* indices = w.indices + first*index_limit;
                const float* q = w.mixed + first*512;
                const float* weights = w.alpha + first*4;
                const int* start = position ? position+first : nullptr;
#ifdef STRATA_USE_HIP
                if (w.mv.fast_decode && (n == 1 || verify) && count == n && visible > 16384) {
                    index_scores_decode<<<dim3(512,n),256,0,w.mv.stream>>>(q, weights, s.kv, w.scores, visible, start);
                    if (visible > IndexScratch::threshold && visible <= IndexScratch::limit) {
                        select_decode(w.scores, indices, reinterpret_cast<IndexScratch*>(w.logits),
                                      visible, w.mv.stream, start, n);
                    } else {
                        select_keys(w.scores, indices, pos, visible, n, w.mv.stream, start);
                    }
                    continue;
                }
                if (w.mv.fast_decode && !verify && count >= index_query_tile) {
                    score_index_tile(q, weights, s.kv, w.scores, pos+first, visible, count, w.mv.stream);
                } else
#endif
                    score_index_rows(q, weights, s.kv, w.scores, pos+first, visible, count, w.mv.stream, start);
#ifdef STRATA_USE_HIP
                if (w.mv.fast_decode) select_keys(w.scores, indices, pos+first, visible, count, w.mv.stream, start);
                else
#endif
                    index_keys<<<count,256, 0, w.mv.stream>>>(w.scores, indices, pos+first, visible);
            }
        }
#ifdef STRATA_USE_HIP
        if (w.mv.fast_decode && !verify && n >= 8 && (pos >= index_limit || w.mv.shared_iq)) {
            attention_prefill(w.q, s.kv, w.indices, pos, n, w.scores, w.out, w.mv.stream);
            return;
        }
        if (w.mv.fast_decode && (n == 1 || verify) && visible >= 32) {
            // Neither the expert expansion nor the final logits are live here.
            static_assert(hidden * selected >= 16 * index_limit);
            static_assert(vocab * sizeof(float) >= index_limit * 256 * sizeof(half));
            for (int i = 0; i < n; ++i) {
                int count = visible-n+i+1;
                split_kv_decode(w.q+i*4096, s.kv, w.indices+i*index_limit, count, w.up,
                                reinterpret_cast<half*>(w.logits), w.out+i*4096,
                                w.mv.stream, position && count <= index_limit ? position+i : nullptr);
            }
            return;
        }
#endif
        attention<<<dim3(16,n),256, 0, w.mv.stream>>>(w.q, s.kv, w.indices, pos, w.out);
    }

    void route(const Layer& b, const State& s, int n) {
#ifdef STRATA_USE_HIP
        if (b.router.type == 30) {
            if (n >= 8 && !w.mv.verifying)
                route_prefill(w.routed, reinterpret_cast<const uint16_t*>(b.router.data), w.scores,
                              w.score_capacity, n, w.mv.stream);
            else w.mv(b.router, w.routed, w.scores, n);
        } else if (w.mv.decode_rows(n)) {
            dispatch_rows(n, [&]<int N>() {
                route_decode<N><<<experts/4,dim3(32,4),0,w.mv.stream>>>(w.routed, b.router.f32(), w.scores);
            });
        } else if (w.mv.fast_decode && !w.mv.verifying && n >= 8)
            route_prefill(w.routed, b.router.f32(), w.scores, w.score_capacity, n, w.mv.stream);
        else
#endif
            route_logits<<<dim3(experts/4,n),dim3(32,4), 0, w.mv.stream>>>(w.routed, b.router.f32(), w.scores);
        choose<<<n,experts, 0, w.mv.stream>>>(w.scores, b.bias.f32(), model.route_scale, w.ids, w.weights);
        if (resident) {
            const int count = n*selected;
            resident_routes<<<(count+127)/128,128, 0, w.mv.stream>>>(w.ids, w.pointers, s.slots, b.up_exps.stride,
                                                      b.down_exps.stride, count);
            return;
        }
        check(cudaMemcpyAsync(copy.ids, w.ids, n*selected*sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaEventRecord(copy.routed));
    }

    void stage(const Layer& b, State& s, int n) {
        const int count = n*selected, cap = s.cache.capacity();
        const size_t up = b.up_exps.stride, down = b.down_exps.stride;
        auto address = [&](int row) {
            return row < cap ? s.slots + row*(up+down) : scratch.as<uint8_t>() + (row-cap)*(up+down);
        };
        check(cudaEventSynchronize(copy.routed));
        std::array<int, experts> misses;
        int nmiss = 0;
        s.cache.prepare({copy.ids, size_t(count)}, {rows.data(), size_t(count)}, std::max(0, experts-cap),
                        [&](int id, int row) {
            auto* p = address(row);
            check(cudaMemcpyAsync(p, b.up_exps.data + up*id, up, cudaMemcpyHostToDevice, copy.stream));
            check(cudaMemcpyAsync(p + up, b.down_exps.data + down*id, down, cudaMemcpyHostToDevice, copy.stream));
            misses[nmiss++] = id;
            ++stats.uploads;
            stats.bytes += up + down;
        });
        if (nmiss) {
            check(cudaEventRecord(copy.ready, copy.stream));
            check(cudaStreamWaitEvent(nullptr, copy.ready));
            if (host_rows < experts) {
                check(cudaEventSynchronize(copy.ready));
                for (int i = 0; i < nmiss; ++i) {
                    const int id = misses[i];
                    auto discard = [&](int old) {
                        file.release_pages(b.up_exps.file_offset + old*up, up);
                        file.release_pages(b.down_exps.file_offset + old*down, down);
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

    void down(const Weight& weight, float* input, float* output, int tokens,
              const uint8_t* const* routes = nullptr) {
        const int blocks = tokens*weight.cols/256;
#ifdef STRATA_USE_HIP
        if (w.mv.fast_decode) {
            relu_quantize<<<blocks,256,0,w.mv.stream>>>(input, w.mv.q, w.mv.scales);
            w.mv.apply(weight, output, tokens, routes, 1);
            return;
        }
#endif
        relu_squared<<<blocks,256,0,w.mv.stream>>>(input);
        w.mv(weight, input, output, tokens, routes);
    }

#ifdef STRATA_USE_HIP
    template<int Tile>
    void grouped_moe(const Layer& b, int n) {
        // Attention has finished with the index workspace. Share the
        // schedule between up and down, including the original slot IDs.
        static_assert(1 + selected*Tile <= index_limit);
        const int count = n*selected;
        if constexpr (Tile == 2) {
            if (w.mv.shared_iq && w.mv.verifying && (b.up_exps.type == 16 || b.up_exps.type == 17)) {
                // Use the unused FP32 up buffer for the projection input.
                // The activated output occupies the normal Q8 workspace.
                auto* x = reinterpret_cast<int8_t*>(w.up);
                auto* ds = reinterpret_cast<half*>(x + n*latent);
                group_routes<2, true><<<1+(n*latent+experts-1)/experts,experts,0,w.mv.stream>>>(
                    w.ids, count, w.indices, w.x, x, ds);
                auto up = [&]<int Type>() {
                    project_iq_up_quant<Type><<<dim3(hidden/32,count),dim3(8,32),0,w.mv.stream>>>(
                        w.indices, w.pointers, x, ds, w.mv.q, w.mv.scales);
                };
                if (b.up_exps.type == 16) up.template operator()<16>();
                else up.template operator()<17>();
                w.mv.project_routes<2, hidden>(b.down_exps.type, w.down, count, w.pointers+count, w.indices);
                return;
            }
        }
        group_routes<Tile><<<1,experts,0,w.mv.stream>>>(w.ids, count, w.indices);
        quantize<<<n*latent/256,256,0,w.mv.stream>>>(w.x, w.mv.q, w.mv.scales, n*latent);
        w.mv.project_routes<Tile, latent>(b.up_exps.type, w.up, count, w.pointers, w.indices);
        relu_quantize<<<count*hidden/256,256,0,w.mv.stream>>>(w.up, w.mv.q, w.mv.scales);
        w.mv.project_routes<Tile, hidden>(b.down_exps.type, w.down, count, w.pointers+count, w.indices);
    }
#endif

    void moe(const Layer& b, State& s, int n, bool compressed) {
        if (!compressed) w.mv(b.compress, w.routed, w.x, n);
#ifdef STRATA_USE_HIP
        if (w.mv.fast_decode && resident && w.mv.verifying) {
            grouped_moe<2>(b, n);
        } else if (w.mv.fast_decode && resident && n >= 32) {
            // IQ projections adapt to each expert's live routes inside
            // the 16-slot schedule. Q2_K layers retain fixed-size tiles.
            if (b.up_exps.type != 10 && b.down_exps.type != 10) grouped_moe<16>(b, n);
            else if (n <= 64) grouped_moe<2>(b, n);
            else if (n <= 256) grouped_moe<4>(b, n);
            else grouped_moe<8>(b, n);
        } else
#endif
        {
            if (!resident) stage(b, s, n);
            const int count = n*selected;
            w.mv(b.up_exps, w.x, w.up, count, w.pointers, selected);
            down(b.down_exps, w.up, w.down, count, w.pointers+count);
        }
#ifdef STRATA_USE_HIP
        if (w.mv.decode_rows(n) && (b.expand.type == 8 || b.expand.type == 14)) {
            combine_decode<<<n,256,0,w.mv.stream>>>(w.down, w.weights, b.routed_norm.f32(), w.mv.q, w.mv.scales);
            project_residual<latent>(b.expand, b.ffn, n);
            return;
        }
#endif
        combine<<<n,256, 0, w.mv.stream>>>(w.down, w.weights, b.routed_norm.f32(), w.x);
        w.mv(b.expand, w.x, w.extra, n);
        write(w.streams, b.ffn, w.out, w.extra, n, w.mv.stream);
    }

    void chunk(std::span<const int> tokens, Pass pass, std::span<const ImageRows> images = {}) {
        const int n = int(tokens.size());
        const size_t stride = model.input.stride / vocab;
        for (int t = 0; t < n; ++t)
            std::memcpy(embeddings.data() + t*stride, model.input.data + tokens[t]*stride, stride);
        size_t bytes = n*stride;
#ifdef STRATA_USE_HIP
        const bool verify = pass == Pass::verify;
        w.mv.verifying = verify;
        // Transfer per-row positions alongside the embeddings. The suffix and
        // the neural predictor can use different verification widths.
        const bool graph = images.empty() && graphs.enabled && (n == 1 || verify);
        if (graph) {
            for (int i = 0; i < n; ++i) {
                int position = pos+i;
                std::memcpy(embeddings.data()+bytes, &position, sizeof(position));
                bytes += sizeof(position);
            }
        }
#endif
        upload(w.embeddings, embeddings.data(), bytes);
        stats.lookups += resident_lookups * n;
#ifdef STRATA_USE_HIP
        auto capture = [&](int bound) {
            // Even a one-token workspace must fit one row at the captured stride.
            compute(n, std::min(bound, context), reinterpret_cast<const int*>(w.embeddings+n*stride), pass);
        };
        if (!graph || !graphs.replay(pos+n, n, pass == Pass::greedy, w.mv.stream, capture))
#endif
            compute(n, pos+n, nullptr, pass, images);
        pos += n;
    }

    // During capture visible bounds the grid. Kernels read the actual
    // zero-based position from the upload, including after prefix restore.
    void compute(int n, int visible, const int* position, Pass pass, std::span<const ImageRows> images = {}) {
        const bool verify = pass == Pass::verify;
        if (model.input.type == 30)
            embed_bf16<<<n,256,0,w.mv.stream>>>(reinterpret_cast<const uint16_t*>(w.embeddings), w.streams);
        else embed<<<n,256,0,w.mv.stream>>>(w.embeddings, w.streams);
        overlay_images(images, pos, n, w.x, w.streams, w.mv.stream);
        const auto& blocks = prompt_weights.ptr && !verify && n >= 128 ? prompt_blocks : model.block;
        for (int l = 0; l < layers; ++l) {
            const Layer& b = blocks[l];
            State& s = states[l];
            bool grouped = false, fuse_gates = false;
#ifdef STRATA_USE_HIP
            const bool sparse = !b.recurrent() && visible > index_limit;
            grouped = w.mv.can_group(b, n, sparse);
            fuse_gates = !grouped && b.recurrent() && w.mv.fast_decode && (n == 1 || verify) &&
                         b.alpha.type == 30 && b.beta.type == 30;
            if (grouped) {
                read_decode<true><<<dim3(b.routed() ? 2 : 1,n),256,0,w.mv.stream>>>(w.streams, b.attn.read.f32(),
                    b.attn.norm.f32(), nullptr, b.read.f32(), b.pre_norm.f32(), w.routed, w.mv.q, w.mv.scales,
                    sparse ? b.q_norm.f32() : nullptr, sparse ? b.q_bias.f32() : nullptr);
            } else if (w.mv.decode_rows(n)) {
                read_decode<<<dim3(b.routed() ? 2 : 1,n),256,0,w.mv.stream>>>(w.streams, b.attn.read.f32(),
                    b.attn.norm.f32(), w.x, b.read.f32(), b.pre_norm.f32(), w.routed);
            } else
#endif
            {
                read(w.streams, b.attn.read, b.attn.norm, w.x, n, w.mv.stream);
                if (b.routed()) read(w.streams, b.read, b.pre_norm, w.routed, n, w.mv.stream);
            }
            // Resident decode can defer routing until the shared FFN.
            // On-demand layers still start transfers before attention.
            bool deferred = false;
#ifdef STRATA_USE_HIP
            deferred = resident && w.mv.can_pair(b, n) && (b.down.type == 8 || b.down.type == 14);
#endif
            const bool late_router = resident && b.router.type == 30 && w.mv.decode_rows(n);
            if (b.routed() && !deferred && !late_router) route(b, s, n);
#ifdef STRATA_USE_HIP
            if (grouped) {
                // Keep index K in the idle FFN workspace so index Q can
                // write directly to the score kernel's input in this launch.
                auto project = [&]<int N>() {
                    w.mv.grouped_decode<N>(b, w.q, w.k, w.v, w.gate, b.recurrent() ? w.alpha : w.extra,
                                           b.recurrent() ? w.beta : (sparse ? w.alpha : nullptr), sparse ? w.mixed : nullptr);
                };
                dispatch_rows(n, project);
            } else
#endif
            {
                auto input = w.mv.prepare(w.x, width, n);
                input(b.q, w.q);
                input(b.k, w.k);
                input(b.v, w.v);
                if (b.recurrent()) {
                    input(b.gate, w.gate);
                    if (!fuse_gates) {
                        input(b.alpha, w.alpha);
                        input(b.beta, w.beta);
                    }
                } else {
                    input(b.index_k, w.mixed);
                    if (visible > index_limit) input(b.index_proj, w.alpha);
                }
            }
            if (b.recurrent()) {
                gdp(b, s, n, verify, fuse_gates);
            } else {
                mqa(b, s, n, visible, position, verify, grouped);
#ifdef STRATA_USE_HIP
                if (w.mv.decode_rows(n) && (b.out.type == 8 || b.out.type == 14)) {
                    quantize<<<n*hidden/256,256,0,w.mv.stream>>>(w.out, w.mv.q, w.mv.scales, n*hidden);
                    project_residual<hidden>(b.out, b.attn, n);
                } else
#endif
                {
                    w.mv(b.out, w.out, w.x, n);
                    write(w.streams, b.attn, w.x, nullptr, n, w.mv.stream);
                }
            }
            if (!b.ffn.read.data) continue;
#ifdef STRATA_USE_HIP
            if (w.mv.decode_rows(n) && !b.routed() && (b.down.type == 8 || b.down.type == 14)) {
                read_decode<true><<<dim3(1,n),256,0,w.mv.stream>>>(w.streams, b.ffn.read.f32(), b.ffn.norm.f32(),
                    nullptr, nullptr, nullptr, nullptr, w.mv.q, w.mv.scales);
                w.mv.apply(b.up, w.ff, n, nullptr, 1);
                relu_quantize<<<n*12288/256,256,0,w.mv.stream>>>(w.ff, w.mv.q, w.mv.scales);
                project_residual<12288>(b.down, b.ffn, n);
                continue;
            }
            if (w.mv.decode_rows(n))
                read_decode<<<dim3(1,n),256,0,w.mv.stream>>>(w.streams, b.ffn.read.f32(), b.ffn.norm.f32(),
                                                     w.x, nullptr, nullptr, nullptr);
            else
#endif
                read(w.streams, b.ffn.read, b.ffn.norm, w.x, n, w.mv.stream);
            bool compressed = false;
#ifdef STRATA_USE_HIP
            compressed = w.mv.paired_decode(b, n, w.x, w.routed, w.ff, deferred ? w.scores : nullptr);
#endif
            if (!compressed) w.mv(b.up, w.x, w.ff, n);
#ifdef STRATA_USE_HIP
            if (deferred) {
                relu_quantize<<<n*hidden/256,256,0,w.mv.stream>>>(w.ff, w.mv.q, w.mv.scales);
                DecodeRoutes routes{w.scores, b.bias.f32(), model.route_scale, w.ids, w.weights,
                                    w.pointers, s.slots, b.up_exps.stride, b.down_exps.stride};
                auto down_router = [&]<int N, int Type>() {
                    project_router_down<N,Type><<<N+width/4,dim3(32,4),0,w.mv.stream>>>(
                        b.down.data, w.mv.q, w.mv.scales, w.out, routes);
                };
                dispatch_rows(n, [&]<int N>() {
                    if (b.down.type == 8) down_router.template operator()<N,8>();
                    else down_router.template operator()<N,14>();
                });
            } else
#endif
                down(b.down, w.ff, w.out, n);
            if (late_router) {
                quantize<<<n*width/256,256,0,w.mv.stream>>>(w.routed, w.mv.q, w.mv.scales, n*width);
                dispatch_rows(n, [&]<int N>() {
                    router_compress<N><<<(experts+latent)/4,dim3(32,4),0,w.mv.stream>>>(
                        reinterpret_cast<const uint16_t*>(b.router.data), w.routed, w.scores,
                        b.compress.data, w.mv.q, w.mv.scales, w.x);
                    DecodeRoutes routes{w.scores, b.bias.f32(), model.route_scale, w.ids, w.weights,
                                        w.pointers, s.slots, b.up_exps.stride, b.down_exps.stride};
                    select_routes<N><<<N,dim3(32,4),0,w.mv.stream>>>(routes);
                });
                compressed = true;
            }
            if (b.routed()) moe(b, s, n, compressed);
            else write(w.streams, b.ffn, w.out, nullptr, n, w.mv.stream);
        }
#ifdef STRATA_USE_HIP
        if (pass == Pass::greedy && (model.output.type == 8 || model.output.type == 14)) {
            // After attention the aligned logits workspace is free. Reset
            // its first word on every replay, before any projection wave.
            auto* winner = reinterpret_cast<GreedyKey*>(w.logits);
            read_decode<true><<<1,256,0,w.mv.stream>>>(w.streams, model.read.f32(), model.norm.f32(),
                nullptr, nullptr, nullptr, nullptr, w.mv.q, w.mv.scales, nullptr, nullptr, winner);
            if (model.output.type == 8)
                project_dense_greedy<8><<<vocab/4,dim3(32,4),0,w.mv.stream>>>(model.output.data, w.mv.q, w.mv.scales, winner);
            else
                project_dense_greedy<14><<<vocab/4,dim3(32,4),0,w.mv.stream>>>(model.output.data, w.mv.q, w.mv.scales, winner);
        } else
#endif
        if (verify || pass == Pass::greedy) {
            read(w.streams, model.read, model.norm, w.x, n, w.mv.stream);
            w.mv(model.output, w.x, w.logits, n);
#ifdef STRATA_USE_HIP
            // Routing has finished. Use its ID buffer for the greedy winners
            // so that no full vocabulary rows need to cross PCIe in this mode.
            ik2::k::argmax_rows(w.logits, vocab, n, vocab, w.ids, w.mv.stream);
#endif
        }
        check(cudaGetLastError());
    }

    void validate(std::span<const int> tokens) const {
        if (tokens.empty() || tokens.size() > size_t(context-pos))
            throw std::invalid_argument("NemoChonk context exceeded or empty input");
        for (int token : tokens)
            if (token < 0 || token >= vocab) throw std::invalid_argument("invalid NemoChonk token");
    }

    std::vector<float> download_logits(int rows) {
        std::vector<float> result(rows*vocab);
        check(cudaMemcpy(result.data(), w.logits, result.size()*sizeof(float), cudaMemcpyDeviceToHost));
        return result;
    }

    std::vector<float> prefill_mtp(std::span<const int> tokens, std::span<float> previous,
                                   const std::atomic_bool& stop, const PrefillSink& sink) {
        if (!steps || previous.size() != width) throw std::invalid_argument("invalid MTP prefill state");
        validate(tokens);
        pending = 0;
        std::span<const int> queued;
        auto drain = [&] {
            if (queued.empty()) return;
            check(cudaEventSynchronize(prefill.ready));
            if (stop) return;
            // Token p consumes state p-1. Reserve row zero for the carry,
            // then save the last unshifted row for the next chunk or decode.
            const size_t count = queued.size()*width;
            std::copy_n(previous.data(), width, prefill.rows);
            sink(queued, {prefill.rows, count});
            std::copy_n(prefill.rows+count, width, previous.data());
        };
        while (!tokens.empty() && !stop) {
            const size_t n = std::min(tokens.size(), size_t(batch));
            chunk(tokens.first(n), Pass::forward);
            // Submit compute before waiting for the earlier D2H copy. The
            // default stream orders that copy before any reuse of w.x.
            drain();
            queued = tokens.first(n);
            tokens = tokens.subspan(n);
            read(w.streams, model.read, model.norm, w.x, n);
            check(cudaMemcpyAsync(prefill.rows+width, w.x, n*width*sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaEventRecord(prefill.ready));
            if (tokens.empty()) w.mv(model.output, w.x+(n-1)*width, w.logits, 1);
        }
        drain();
        return stop ? std::vector<float>{} : download_logits(1);
    }

    std::vector<float> forward(std::span<const int> tokens, bool logits, std::span<float> hidden_rows,
                               Pass pass = Pass::forward, std::span<const ImageRows> images = {}) {
        const bool verify = pass == Pass::verify;
        pending = 0;
        if (!hidden_rows.empty() && hidden_rows.size() != tokens.size()*width)
            throw std::invalid_argument("invalid target hidden state buffer");
        if (verify && (tokens.size() < 2 || tokens.size() > size_t(steps+1)))
            throw std::invalid_argument("invalid MTP window");
        validate(tokens);
        const bool got_states = !hidden_rows.empty();
        size_t n = 0;
        while (!tokens.empty()) {
            n = std::min(tokens.size(), size_t(batch));
            chunk(tokens.first(n), pass, images);
            if (!hidden_rows.empty()) {
                if (!verify) read(w.streams, model.read, model.norm, w.x, n);
                check(cudaMemcpy(hidden_rows.data(), w.x, n*width*sizeof(float), cudaMemcpyDeviceToHost));
                hidden_rows = hidden_rows.subspan(n*width);
            }
            tokens = tokens.subspan(n);
        }
        int rows = verify ? int(n) : 1;
        pending = rows-1;
        if (!logits) return {};
        if (!verify) {
            if (!got_states) read(w.streams + (n-1)*width, model.read, model.norm, w.x, 1);
            w.mv(model.output, got_states ? w.x + (n-1)*width : w.x, w.logits, 1);
        }
        return download_logits(rows);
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
    return impl_->forward(tokens, logits, {}, Impl::Pass::forward, images);
}

std::vector<float> Engine::forward(std::span<const int> t, bool logits, std::span<float> states) {
    return impl_->forward(t, logits, states);
}
std::vector<float> Engine::prefill_mtp(std::span<const int> tokens, std::span<float> previous,
                                       const std::atomic_bool& stop, const PrefillSink& sink) {
    return impl_->prefill_mtp(tokens, previous, stop, sink);
}

int Engine::decode_greedy(int token, std::span<float> state) {
    const std::span<const int> input(&token, 1);
#ifdef STRATA_USE_HIP
    if (impl_->w.mv.fast_decode) {
        impl_->forward(input, false, state, Impl::Pass::greedy);
        if (impl_->model.output.type != 8 && impl_->model.output.type != 14) {
            int id;
            check(cudaMemcpy(&id, impl_->w.ids, sizeof(id), cudaMemcpyDeviceToHost));
            if (id < 0 || id >= vocab) throw std::runtime_error("invalid greedy prediction");
            return id;
        }
        GreedyKey winner;
        check(cudaMemcpy(&winner, impl_->w.logits, sizeof(winner), cudaMemcpyDeviceToHost));
        const unsigned id = ~unsigned(winner);
        if (id >= vocab) throw std::runtime_error("invalid greedy prediction");
        return int(id);
    }
#endif
    const auto logits = forward(input, true, state);
    return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

std::vector<float> Engine::verify(std::span<const int> window, std::span<float> states) {
    return impl_->forward(window, true, states, Impl::Pass::verify);
}

void Engine::verify_greedy(std::span<const int> window, std::span<float> states, std::span<int> winners) {
#ifdef STRATA_USE_HIP
    if (winners.size() != window.size()) throw std::invalid_argument("invalid MTP winners buffer");
    impl_->forward(window, false, states, Impl::Pass::verify);
    check(cudaMemcpy(winners.data(), impl_->w.ids, winners.size_bytes(), cudaMemcpyDeviceToHost));
    for (int id : winners)
        if (id < 0 || id >= vocab) throw std::runtime_error("invalid target prediction");
#else
    throw std::logic_error("B50 MTP requires HIP");
#endif
}

void Engine::reject_draft(int accepted) {
    if (accepted < 0 || accepted >= impl_->pending) throw std::logic_error("invalid MTP rollback");
    auto* snapshot = impl_->anchor.as<uint8_t>() + accepted*recurrent_bytes;
    check(cudaMemcpyAsync(impl_->rec.ptr, snapshot, recurrent_bytes, cudaMemcpyDeviceToDevice));
    // The following steps overwrite the rejected KV suffix.
    impl_->pos -= impl_->pending-accepted;
    impl_->pending = 0;
}

void Engine::save_prefix() {
    check(cudaMemcpyAsync(impl_->checkpoint.ptr, impl_->rec.ptr, recurrent_bytes, cudaMemcpyDeviceToDevice));
    impl_->saved = impl_->pos;
}

void Engine::restore_prefix() {
    if (impl_->saved < 0) throw std::logic_error("no saved NemoChonk prefix");
    check(cudaMemcpyAsync(impl_->rec.ptr, impl_->checkpoint.ptr, recurrent_bytes, cudaMemcpyDeviceToDevice));
    impl_->pos = impl_->saved;
    impl_->pending = 0;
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
    impl_->pending = 0;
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
