#include "kernels.cuh"
#include "kv_store.hpp"
#include "mma.cuh"
#include "quant.cuh"
#include "prefix.hpp"
#include "rdna4_attention.cuh"
#include "../hip_wmma_probe.cuh"
#ifdef TINTERO_HAVE_MONGRELKV
#include "../mongrelkv.hpp"
#endif

#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#ifndef _WIN32
#include <poll.h>
#endif

namespace glimmer {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// The packed path needs mma.sync on NVIDIA (sm_80+). HIP uses native
// WMMA on gfx1201 and Wave32 emulation on other RDNA targets.
bool packed_path_supported() {
#ifdef STRATA_USE_HIP
    return true;
#else
    cudaFuncAttributes kernel{};
    check(cudaFuncGetAttributes(&kernel, projection<8>));
    return kernel.ptxVersion >= 80;
#endif
}

template <class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t size, bool optional = false) {
        if (!size) return;
        auto status = cudaMalloc(&p, size * sizeof(T));
        if (optional && status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            p = nullptr;
        } else check(status);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)cudaFree(p); }
};

WeightPlacement placement_for(const strata::GgufFile& file, bool draft) {
    const size_t bytes = file.file_size() - file.data_start();
    const char* value = std::getenv("TINTERO_GLIMMER_HOST_MIB");
    if (draft || !value || !*value) return {0, bytes};
    size_t mib = 0;
    const auto* end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, mib);
    if (result.ec != std::errc{} || result.ptr != end || mib > bytes / (1 << 20))
        throw std::runtime_error("invalid TINTERO_GLIMMER_HOST_MIB");
    if (!mib) return {0, bytes};
    const size_t host = mib << 20;
    const auto* output = file.find("output.weight");
    const size_t first = output && output->offset <= host ? output->offset : 0;
    size_t last = first;
    for (const auto& t : file.tensors())
        if (t.offset <= bytes - host + first) last = std::max(last, size_t(t.offset));
    // With less than one output matrix available, keep all target weights on the host.
    if (last == first && first) return {};
    if (last == first || first % alignof(PackedTile) || last % alignof(PackedTile))
        throw std::runtime_error("no aligned tensor boundary for TINTERO_GLIMMER_HOST_MIB");
    return {first, last};
}

struct Model {
    const WeightPlacement placement;
    Layout layout;
    std::unique_ptr<void, decltype(&cudaFreeHost)> host{nullptr, cudaFreeHost};
    uint8_t* mapped = nullptr;
    Buffer<uint8_t> weights;
    Buffer<half> cache;

    Model(const strata::GgufFile& file, bool draft, int context, bool q8 = false, int max_chunk = prefill)
        : placement(placement_for(file, draft)), layout(file, draft, context, placement, q8, max_chunk),
          weights(placement.device_bytes()), cache(layout.cache_size) {
        const auto& first = *file.find("output_norm.weight");
        const auto* start = file.tensor_data(first) - first.offset;
        const size_t bytes = file.file_size() - file.data_start();
        const size_t offload = bytes - placement.device_bytes();
        if (placement.device_bytes())
            check(cudaMemcpy(weights.p, start + placement.begin, placement.device_bytes(), cudaMemcpyHostToDevice));
        if (offload) {
            void* ptr;
            check(cudaHostAlloc(&ptr, offload, cudaHostAllocMapped));
            host.reset(ptr);
            void* device;
            check(cudaHostGetDevicePointer(&device, ptr, 0));
            mapped = static_cast<uint8_t*>(device);
            std::memcpy(ptr, start, placement.begin);
            std::memcpy(static_cast<uint8_t*>(ptr) + placement.begin, start + placement.end, bytes - placement.end);
            std::cerr << "glimmer: target weights " << (offload >> 20) << " MiB mapped host, "
                      << (placement.device_bytes() >> 20) << " MiB device\n";
        }
    }

    void pack(bool assistant) {
        if (layout.mixed_quants) return;
        // Repack one chunk at a time so the output head needs no second full copy.
        const size_t scratch = size_t(width) * (assistant ? taps * width : ffn) / 256 * 144;
        Buffer<PackedTile> tmp(scratch / sizeof(PackedTile));
        auto convert = [&](Matrix m) {
            if (m.type != kTypeQ4K) return;
            if (m.offset % alignof(PackedTile)) throw std::runtime_error("unaligned Q4_K matrix");
            const int blocks = m.cols / 256;
            const int per_chunk = int(scratch / (blocks * 144)) / 16 * 16;
            for (int i = 0; i < m.rows; i += per_chunk) {
                const int rows = std::min(per_chunk, m.rows - i);
                const size_t offset = m.offset + size_t(i) * blocks * 144;
                auto* data = address(offset);
                pack_weights<<<rows / 16 * blocks, 32>>>(reinterpret_cast<uint32_t*>(data), tmp.p, blocks);
                const size_t bytes = size_t(rows) * blocks * 144;
                if (placement.resident(offset)) {
                    check(cudaMemcpyAsync(data, tmp.p, bytes, cudaMemcpyDeviceToDevice));
                } else {
                    auto* dest = static_cast<uint8_t*>(host.get()) + placement.host_offset(offset);
                    check(cudaMemcpyAsync(dest, tmp.p, bytes, cudaMemcpyDeviceToHost));
                }
            }
        };
        convert(assistant ? layout.fc : layout.output);
        for (const auto& layer : layout.blocks) {
            for (auto m : {layer.q, layer.k, layer.v, layer.out, layer.gate, layer.up, layer.down}) convert(m);
            if (!assistant) convert(layer.attn_gate);
        }
        check(cudaDeviceSynchronize());
    }

    uint8_t* address(size_t offset) const {
        return placement.resident(offset) ? weights.p + (offset - placement.begin)
                                          : mapped + placement.host_offset(offset);
    }

    template <class T = float> const T* get(Matrix m) const { return reinterpret_cast<const T*>(address(m.offset)); }
};

struct Engine {
    const int capacity;
    const bool tensor_cores = packed_path_supported() && !std::getenv("TINTERO_GLIMMER_DP4A");
#ifdef STRATA_USE_HIP
    static bool enabled(const char* key) {
        const auto* value = std::getenv(key);
        return value && std::string(value) == "1";
    }

    const bool local_flash = enabled("TINTERO_GLIMMER_LOCAL_FLASH");
    const bool global_flash = enabled("TINTERO_GLIMMER_FLASH");
    static bool is_rdna4() {
        int device;
        cudaDeviceProp prop{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        return std::string(prop.gcnArchName).starts_with("gfx1201");
    }

    static bool is_rdna2() {
        int device;
        cudaDeviceProp prop{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        return std::string(prop.gcnArchName).starts_with("gfx103");
    }

    const bool rdna4 = (tensor_cores || local_flash || global_flash) && is_rdna4();
    const bool rdna2 = is_rdna2();
    const bool rdna2_flash = rdna2 && !enabled("TINTERO_GLIMMER_NO_RDNA2_FLASH");
    const bool tiled_kv = rdna4 && global_flash && capacity >= 16384 && !enabled("TINTERO_GLIMMER_LINEAR_KV");
#else
    static constexpr bool rdna4 = false, rdna2 = false, rdna2_flash = false, tiled_kv = false;
#endif

    const bool q8_kv = [this] {
        const auto* mode = std::getenv("TINTERO_GLIMMER_Q8_KV");
        if (!mode || std::string_view(mode) == "0") return false;
        if (std::string_view(mode) != "1" || (!tiled_kv && !(rdna2_flash && capacity >= 16384)))
            throw std::runtime_error("TINTERO_GLIMMER_Q8_KV=1 requires gfx1201 tiled flash or RDNA2 flash with context >= 16384");
        return true;
    }();

    // Uncompressed tiled KV needs the final tile even on an exact RAM hit.
    // The logical context limit and token counts stay unpadded.
    size_t cache_rows(size_t n) const { return tiled_kv && !q8_kv ? (n + 15) / 16 * 16 : n; }

    const int prefill_chunk = rdna2 ? rdna2_prefill : prefill;
    Model target;
    std::unique_ptr<Model> draft;
    Buffer<int> ids{size_t(prefill_chunk)}, winners{batch};
    static constexpr int max_slots = 4;
    static_assert(max_slots * batch <= prefill);
    Buffer<Transitions> lattice{max_slots};
    Buffer<Paths> paths{max_slots};
    CacheMap map;
    Buffer<float> x{size_t(prefill_chunk) * width}, norm{size_t(prefill_chunk) * width},
        tmp{size_t(prefill_chunk) * width}, conv{size_t(prefill_chunk) * width};
    Buffer<float> q{size_t(prefill_chunk) * queries}, k{size_t(prefill_chunk) * 1024}, v{size_t(prefill_chunk) * 1024},
        gate{size_t(prefill_chunk) * queries}, attention{size_t(prefill_chunk) * queries};
    Buffer<float> up{size_t(prefill_chunk) * ffn}, act{size_t(prefill_chunk) * ffn}, logits{batch * vocab},
        features{size_t(prefill_chunk) * taps * width};
    Buffer<float> dynamic{max_slots * batch * 4 * width / group}, hidden{batch * rank};
    Buffer<int8_t> quant{size_t(prefill_chunk) * taps * width};
    Buffer<float2> packed_scales{size_t(prefill_chunk) * taps * width / 32};
    Buffer<half2> scales{batch * taps * width / 32};
    // The Wave32 shortlist merges groups of 16 tiles into a second buffer.
    // Each group writes 20 keys, including the final partial group.
    static constexpr int vocab_tiles = (vocab + qwen4::top_tile - 1) / qwen4::top_tile;
    Buffer<uint64_t> keys{batch * vocab_tiles * qwen4::shortlist};
    Buffer<uint64_t> reduced{batch * ((vocab_tiles + 15) / 16) * qwen4::shortlist};
    Buffer<qwen4::RankedLogit> top{batch * qwen4::shortlist};
    // Persistent device-side per-layer SWA floor table read directly inside attention kernels
    // so CUDA/HIP graphs and flash-attention stay active across sparse MongrelKV requests.
    Buffer<int> device_swa_min_pos{layers};
    std::unique_ptr<int, decltype(&cudaFreeHost)> pinned_swa_min_pos{nullptr, cudaFreeHost};

    Engine(const char* path, int context, const char* assistant)
        : capacity(context), target(strata::GgufFile(path), false, int(cache_rows(context)), q8_kv, prefill_chunk) {
        for (int i = 0; i < layers; ++i) {
            map.offsets[i] = target.layout.blocks[i].cache;
            map.capacities[i] = target.layout.blocks[i].capacity;
            map.tiled[i] = tiled_kv && !target.layout.blocks[i].local;
        }
#ifdef STRATA_USE_HIP
        if (rdna4 && (local_flash || (context > 1024 && global_flash)))
            partial = std::make_unique<Buffer<float>>(size_t(prefill_chunk) * 32 *
                                                      std::max(32, global_splits(context, prefill_chunk)) *
                                                      partial_stride);
        else if (rdna2_flash)
            partial = std::make_unique<Buffer<float>>(size_t(prefill_chunk) * 32 * 8 * partial_stride);
#endif
        if (tensor_cores && !rdna2) target.pack(false);
        if (assistant) draft = std::make_unique<Model>(strata::GgufFile(assistant), true, context, false, prefill_chunk);
        if (draft && tensor_cores && !rdna2) draft->pack(true);
        check(cudaMemset(lattice.p, 0, max_slots * sizeof(Transitions)));
        check(cudaMemset(quant.p, 0, size_t(prefill_chunk) * taps * width));
        check(cudaMemset(packed_scales.p, 0, size_t(prefill_chunk) * taps * width / 32 * sizeof(float2)));
        check(cudaMemset(scales.p, 0, batch * taps * width / 32 * sizeof(half2)));
        check(cudaMemset(device_swa_min_pos.p, 0, size_t(layers) * sizeof(int)));
        void* swa_host = nullptr;
        if (cudaHostAlloc(&swa_host, size_t(layers) * sizeof(int), cudaHostAllocDefault) == cudaSuccess) {
            std::memset(swa_host, 0, size_t(layers) * sizeof(int));
            pinned_swa_min_pos.reset(static_cast<int*>(swa_host));
        } else {
            (void)cudaGetLastError();
        }
#ifdef TINTERO_HAVE_MONGRELKV
        configure_mk_gpu_cache();
#endif
    }

    struct Product {
        Matrix m;
        float* output;
    };

    cudaStream_t stream = nullptr;
    const int* position = nullptr;
#ifdef STRATA_USE_HIP
    const bool adaptive = enabled("TINTERO_GLIMMER_ADAPTIVE");
    const bool feedback = enabled("TINTERO_GLIMMER_FEEDBACK");

    // Round up to stable launch shapes for graph replay. For a fixed context
    // allow up to 4096 tiles for short prompts with a partial final chunk.
    int global_splits(int pos, int n) const {
        if (rdna2_flash) return n > batch ? prompt_splits(n, false) : decode_splits(pos);
        if (!global_flash || pos < 1024) return 0;
        int splits = 16;
        while (splits < max_splits && (splits * n < 2048 || splits * 512 < pos)) splits *= 2;
        return splits;
    }

    // Give short RDNA2 chunks enough blocks to occupy the GPU. The partial
    // buffer holds eight splits of a complete chunk.
    static int prompt_splits(int n, bool local) {
        int splits = local ? 2 : 4;
        while (splits < 16 && splits * n < 2 * rdna2_prefill) splits *= 2;
        return splits;
    }

    // Enough blocks to occupy the GPU even with a single token, and shorter
    // blocks as the history grows. The count does not depend on the batch, so
    // plain decoding and verification round their partial sums alike.
    static int decode_splits(int pos) {
        int splits = 32;
        for (int reach = 8192; reach <= pos && splits < max_splits; reach *= 8) splits *= 2;
        return splits;
    }

    struct Replay {
        int splits = -1;
        cudaGraphExec_t exec = nullptr;
        cudaStream_t capture = nullptr;
        ~Replay() {
            if (exec) (void)cudaGraphExecDestroy(exec);
            if (capture) (void)cudaStreamDestroy(capture);
        }
    } prompt_graph, decode_graph;
    std::unique_ptr<Buffer<float>> partial;
    Buffer<int> device_pos{1};
    const bool graphs = enabled("TINTERO_GLIMMER_GRAPHS");
#endif

    // Matrices stay in their GGUF layout and activations in Q8_1 groups.
    bool unpacked(const Model& model) const { return model.layout.mixed_quants || rdna2; }

    half2* q8_scales(int n) const { return n > batch ? reinterpret_cast<half2*>(packed_scales.p) : scales.p; }

    // Without `input`, quant.p already holds the quantized activations.
    void project(const Model& model, const float* input, int n, std::initializer_list<Product> products,
                 const float* swiglu_up = nullptr) {
        if (products.size() == 0 || products.size() > 4) throw std::logic_error("invalid projection group");
        const int cols = products.begin()->m.cols;
        const int blocks = n * cols / 32;
        if (unpacked(model)) {
            if (input)
                quantize_q8_1_swiglu_kernel<<<(blocks + 3) / 4, dim3(32, 4), 0, stream>>>(
                    input, swiglu_up, quant.p, q8_scales(n), blocks);
            MatmulJobs jobs;
            for (auto [m, output] : products) {
                if (m.cols != cols) throw std::logic_error("inconsistent projection input widths");
                jobs.part[jobs.count++] = {model.get<uint8_t>(m), output, m.rows, m.type};
            }
            launch_quant_matmul(jobs, quant.p, q8_scales(n), cols, n, stream);
            return;
        }
        if (tensor_cores) {
            Projections jobs{};
            int tiles = 0;
            for (auto [m, output] : products) {
                if (m.cols != cols) throw std::logic_error("inconsistent projection input widths");
                jobs.parts[jobs.count++] = {model.get<PackedTile>(m), output, m.rows};
                tiles += m.rows / 16;
            }
            auto multiply = [&]<int N>() {
                const int chunks = (n + N - 1) / N;
                Scale<N>* factors;
                if constexpr (N > 16)
                    factors = packed_scales.p;
                else
                    factors = scales.p;
#ifdef STRATA_USE_HIP
                if constexpr (N == 8 || N == 16) {
                    if (rdna4) {
                        pack_input<N, true><<<(blocks + 15) / 16, dim3(32, 4), 0, stream>>>(
                            input, quant.p, factors, cols / 32, n, swiglu_up);
                        using Schedule = ProjectionSchedule;
                        if (cols == queries || jobs.count == 4)
                            projection<N, Schedule::StreamStaged><<<tiles, dim3(32, 4), 0, stream>>>(
                                jobs, quant.p, factors, cols, 1);
                        else if (jobs.count == 3 || jobs.count == 2 || (N == 16 && cols == taps * width))
                            projection<N, Schedule::Stream><<<tiles, dim3(32, 4), 0, stream>>>(
                                jobs, quant.p, factors, cols, 1);
                        else if (jobs.parts[0].rows == vocab)
                            projection<N, Schedule::Vocabulary><<<tiles, dim3(32, 4), 0, stream>>>(
                                jobs, quant.p, factors, cols, 1);
                        else
                            projection<N><<<tiles, dim3(32, 4), 0, stream>>>(jobs, quant.p, factors, cols, 1);
                        return;
                    }
                }
#endif
                pack_input<N><<<(blocks + 3) / 4, dim3(32, 4), 0, stream>>>(input, quant.p, factors, cols / 32, n,
                                                                             swiglu_up);
                projection<N><<<tiles * chunks, dim3(32, 4), 0, stream>>>(jobs, quant.p, factors, cols, chunks);
            };
            if (n == 1)
                multiply.operator()<1>();
            else if (n <= 8)
                multiply.operator()<8>();
            else if (n <= 16)
                multiply.operator()<16>();
            // On gfx1201 use 64-token tiles whenever rounding up to 32
            // would process the same number of columns.
            else if (n <= 32 || (rdna4 && (n - 1) % 64 < 32))
                multiply.operator()<32>();
            else
                multiply.operator()<64>();
            return;
        }
        tintero::q4k::quantize_to_q8_1_kernel<float>
            <<<(blocks + 3) / 4, dim3(32, 4), 0, stream>>>(input, quant.p, scales.p, blocks);
        auto multiply = [&]<int N>() {
            for (auto [m, output] : products)
                tintero::q4k::gemv_q4k_q8_1_multi_rows_kernel<N><<<(m.rows + 7) / 8, dim3(32, 8), 0, stream>>>(
                    model.get<uint8_t>(m), m.cols / 256 * 144, quant.p, scales.p, output, m.cols, m.rows);
        };
        if (n == 1)
            multiply.operator()<1>();
        else if (n <= 4)
            multiply.operator()<4>();
        else if (n <= 8)
            multiply.operator()<8>();
        else
            multiply.operator()<16>();
    }

    void linear(const Model& model, Matrix m, const float* input, float* output, int n) {
        project(model, input, n, {{m, output}});
    }

    struct Group {
        half* cache;
        int pos, first, n;
        const Paths* tree;
    };

    // Called outside graph capture, after advancing the committed prefix.
    // A speculative branch never advances the compression boundary.
    void advance_kv(half* cache, int pos, int n) {
#ifdef STRATA_USE_HIP
        const int old_cold = cold_rows(pos), new_cold = cold_rows(pos + n);
        if (q8_kv && new_cold != old_cold)
            compress_history<<<dim3(2, (new_cold - old_cold) / 16, layers / 4), 256>>>(cache, map, old_cold);
#endif
    }

    void write_kv(Model& model, const Layer& l, const Group& group) {
        const auto [cache, pos, first, n, tree] = group;
        const int offset = first * l.k.rows;
        norm_rope<<<dim3(l.k.rows / head, n), head / 2, 0, stream>>>(
            k.p + offset, model.get(l.k_norm), pos, l.local, &model != &target,
            cache + l.cache, l.capacity, v.p + offset, tree, position, tiled_kv && !l.local);
    }

    void set_device_swa_min_pos(int min_pos, cudaStream_t s = nullptr) {
        if (min_pos <= 0) {
            check(cudaMemsetAsync(device_swa_min_pos.p, 0, size_t(layers) * sizeof(int), s));
            swa_min_pos = 0;
            return;
        }
        int stack_table[layers];
        int* tbl = pinned_swa_min_pos ? pinned_swa_min_pos.get() : stack_table;
        for (int i = 0; i < layers; ++i) {
            tbl[i] = target.layout.blocks[i].local ? min_pos : 0;
        }
        if (pinned_swa_min_pos) {
            check(cudaMemcpyAsync(device_swa_min_pos.p, tbl, size_t(layers) * sizeof(int),
                                  cudaMemcpyHostToDevice, s));
        } else {
            check(cudaMemcpy(device_swa_min_pos.p, tbl, size_t(layers) * sizeof(int),
                             cudaMemcpyHostToDevice));
        }
        swa_min_pos = min_pos;
    }

    void clear_device_swa_min_pos_noexcept(cudaStream_t s = nullptr) noexcept {
        (void)cudaMemsetAsync(device_swa_min_pos.p, 0, size_t(layers) * sizeof(int), s);
        swa_min_pos = 0;
    }

    void attend_group(Model& model, const Layer& l, int layer_idx, const Group& group) {
        const auto [cache, pos, first, n, tree] = group;
        const bool proposing = &model != &target;
        const int offset = first * queries;
        const int* swa_min_ptr = (!proposing && l.local) ? (device_swa_min_pos.p + layer_idx) : nullptr;
        if (rdna2) {
            const int kv_offset = first * l.k.rows, kv_heads = l.k.rows / head;
            norm_rope_pair<<<dim3(kv_heads + queries / head, n), head / 2, 0, stream>>>(
                k.p + kv_offset, model.get(l.k_norm), v.p + kv_offset, q.p + offset, model.get(l.q_norm), pos, l.local,
                proposing, cache + l.cache, l.capacity, kv_heads, tree, position);
        } else {
            write_kv(model, l, group);
            norm_rope<<<dim3(queries / head, n), head / 2, 0, stream>>>(q.p + offset, model.get(l.q_norm), pos, l.local,
                                                                        proposing, nullptr, 0, nullptr, tree, position);
        }
#ifdef STRATA_USE_HIP
        if (rdna2_flash && partial) {
            const bool prompt = n >= 16 && !tree && !proposing;
            // Every local history fits in the window, whatever its position.
            const int splits = prompt ? prompt_splits(n, l.local) : decode_splits(l.local ? 0 : pos);
            auto launch = [&]<bool Local, bool Q8, int Heads = 16>() {
                constexpr int tokens = 64 / Heads;
                attention_rdna2_prefill<Local, Q8, Heads>
                    <<<dim3(queries / head / Heads, (n + tokens - 1) / tokens, splits), dim3(32, 4), 0, stream>>>(
                        q.p + offset, cache + l.cache, partial->p, pos, l.capacity, n, tree, position,
                        Local ? swa_min_ptr : nullptr);
            };
            if (proposing) launch.template operator()<true, false, 4>();
            else if (l.local) launch.template operator()<true, false>();
            else if (q8_kv) launch.template operator()<false, true>();
            else launch.template operator()<false, false>();
            merge_tiles<<<32 * n, head, 0, stream>>>(partial->p, proposing ? nullptr : gate.p + offset,
                                                     attention.p + offset, splits);
            return;
        }
        // The local ring has at most 2048 entries. Its split count stays
        // independent of the total context, global graph buckets, and device_swa_min_pos.
        const int splits = l.local ? ((local_flash && !proposing && n > batch) ? 16 : 0) : global_splits(pos, n);
        if (partial && splits) {
            auto launch = [&]<bool Local, bool StageKeys = false>() {
                attention_tiles<Local, StageKeys><<<dim3(2, n, splits), 32, 0, stream>>>(
                    q.p + offset, cache + l.cache, partial->p, pos, l.capacity, tree, position,
                    Local ? swa_min_ptr : nullptr);
            };
            if (tiled_kv && !l.local) {
                auto tiled = [&]<KVLoad Load>() {
                    const int waves = Load == KVLoad::Q8Shared ? 8 : (n % 2 == 0 ? 2 : 1);
                    attention_tiles<false, false, Load><<<dim3(2, n / waves, splits), dim3(32, waves), 0, stream>>>(
                        q.p + offset, cache + l.cache, partial->p, pos, l.capacity, tree, position, nullptr);
                };
                if (!q8_kv) tiled.operator()<KVLoad::Tiled>();
                else if (n % 8 == 0) tiled.operator()<KVLoad::Q8Shared>();
                else tiled.operator()<KVLoad::Q8>();
            } else if (l.local) launch.operator()<true>();
            else if (tree) launch.operator()<false, true>();
            else launch.operator()<false>();
            merge_tiles<<<32 * n, head, 0, stream>>>(partial->p, gate.p + offset, attention.p + offset, splits);
        } else if (tiled_kv && !l.local) {
            // Before the first WMMA split, keep the short-context FP32 algorithm.
            attend<1, true><<<dim3(queries / head, n), dim3(32, 8), 0, stream>>>(
                q.p + offset, cache + l.cache, gate.p + offset, attention.p + offset, pos, l.capacity, l.k.rows,
                false, false, tree, position, 0, nullptr);
        } else if (rdna4 && l.local && n > 1 && n <= batch) {
            attend<2><<<dim3(queries / head / 2, n), dim3(32, 8), 0, stream>>>(
                q.p + offset, cache + l.cache, proposing ? nullptr : gate.p + offset, attention.p + offset, pos, l.capacity, l.k.rows,
                true, proposing, tree, position, 0, swa_min_ptr);
        } else
#endif
            attend<<<dim3(queries / head, n), dim3(32, 8), 0, stream>>>(
                q.p + offset, cache + l.cache, proposing ? nullptr : gate.p + offset, attention.p + offset, pos, l.capacity, l.k.rows,
                l.local, proposing, tree, position, 0, swa_min_ptr);
    }

    void inject(int pos, int n, int first = 0, half* cache = nullptr) {
        const auto& layout = draft->layout;
        linear(*draft, layout.fc, features.p + first * taps * width, tmp.p, n);
        rms<<<n, 256, 0, stream>>>(tmp.p, draft->get(layout.enc_norm), norm.p, epsilon);
        for (const auto& layer : layout.blocks) {
            project(*draft, norm.p, n, {{layer.k, k.p}, {layer.v, v.p}});
            write_kv(*draft, layer, {cache ? cache : draft->cache.p, pos, 0, n, nullptr});
        }
    }

    void bf16(Matrix m, const float* input, float* out, int n) {
        if (rdna2) {
            project_bf16_batch<<<dim3(m.rows / 32, (n + 15) / 16), dim3(32, 8), 0, stream>>>(
                draft->get<__nv_bfloat16>(m), input, out, m.rows, n);
            return;
        }
        project_bf16<<<dim3(m.rows / 4, (n + 7) / 8), dim3(32, 2), 0, stream>>>(draft->get<__nv_bfloat16>(m), input,
                                                                                out, m.rows, n);
    }

#ifdef STRATA_USE_HIP
    template <int N> void small_ffn(const Model& model, const Layer& l, const float* input, int n) {
        // Keep the packed input live while each block writes its down group.
        static_assert(width % 512 == 0 && width + ffn <= taps * width);
        auto* down = quant.p + batch * width;
        auto* factors = scales.p + batch * width / 32;
        pack_input<N, true><<<n * width / 512, dim3(32, 4), 0, stream>>>(input, quant.p, scales.p, width / 32, n);
        gate_up_pack<N><<<ffn / 32, dim3(32, 16), 0, stream>>>(
            model.get<PackedTile>(l.gate), model.get<PackedTile>(l.up), quant.p, scales.p, width, n, down, factors);
        // Both projections read their weights once. Keep the packed activations cached.
        Projections jobs{};
        jobs.count = 1;
        jobs.parts[0] = {model.get<PackedTile>(l.down), tmp.p, width};
        projection<N, ProjectionSchedule::Stream><<<width / 16, dim3(32, 4), 0, stream>>>(jobs, down, factors, ffn, 1);
    }
#endif

    void forward(Model& model, int pos, int n, int outputs, const Paths* tree = nullptr, half* cache = nullptr,
                 const ImageRows* images = nullptr) {
        const Group group{cache ? cache : model.cache.p, pos, 0, n, tree};
        forward_groups(model, n, outputs, {&group, 1}, images);
    }

    void overlay(const ImageRows& images, int pos, int n) {
        for (const auto& span : images.spans) {
            const int start = std::max(pos, span.pos), end = std::min(pos + n, span.pos + span.count);
            if (end <= start) continue;
            check(cudaMemcpyAsync(x.p + (start - pos) * width,
                                  images.data.data() + span.offset + (start - span.pos) * width,
                                  size_t(end - start) * width * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
    }

    // Image rows replace embeddings only while reading a single prompt.
    void forward_groups(Model& model, int n, int outputs, std::span<const Group> groups,
                        const ImageRows* images = nullptr) {
        const bool proposing = &model != &target;
        if (target.layout.embedding.type == kTypeQ4K)
            embed<<<dim3(width / 256, n), 256, 0, stream>>>(target.get<uint8_t>(target.layout.embedding), ids.p, x.p);
        else
            launch_embed_quant(target.layout.embedding.type, target.get<uint8_t>(target.layout.embedding), ids.p, x.p, n, stream);
        if (images) overlay(*images, groups.front().pos, n);
        if (!proposing) rms<<<n, 256, 0, stream>>>(x.p, nullptr, x.p, epsilon);
        // The unpacked target path joins the end of each residual block with the
        // normalization and quantization that start the next one.
        const bool joined = !proposing && unpacked(model);
        auto join = [&](const float* input, const float* post, Matrix next) {
            residual_norm_quantize_kernel<<<n, dim3(32, 8), 0, stream>>>(input, post, x.p, model.get(next), quant.p,
                                                                         q8_scales(n), 1e-8f, epsilon);
        };
        if (joined) join(nullptr, nullptr, model.layout.blocks.front().attn_norm);
        int tap = 0, i = 0;
        for (const Layer& l : model.layout.blocks) {
            if (!proposing && draft && tap < taps && i == tap_layers[tap]) {
                check(cudaMemcpy2DAsync(features.p + tap * width, taps * width * sizeof(float), x.p,
                                        width * sizeof(float), width * sizeof(float), n, cudaMemcpyDeviceToDevice,
                                        stream));
                ++tap;
            }
            ++i;
            const Matrix* next = i < int(model.layout.blocks.size()) ? &model.layout.blocks[i].attn_norm : nullptr;
            auto pre = [&](Matrix weight, Matrix proj, Matrix base) -> const float* {
                if (joined) return nullptr;
                rms<<<n, 256, 0, stream>>>(x.p, model.get(weight), norm.p, epsilon);
                if (!proposing) return norm.p;
                bf16(proj, norm.p, dynamic.p, n);
                convolve<<<dim3(width / 256, n), 256, 0, stream>>>(norm.p, dynamic.p, model.get(base), 0, conv.p,
                                                                   nullptr);
                return conv.p;
            };
            auto post = [&](Matrix weight, Matrix base, const Matrix* next) {
                if (joined && next)
                    join(tmp.p, model.get(weight), *next);
                else if (proposing)
                    convolve<<<dim3(width / 256, n), 256, 0, stream>>>(tmp.p, dynamic.p, model.get(base), 1, x.p, x.p);
                else rms<<<n, 256, 0, stream>>>(tmp.p, model.get(weight), x.p, 1e-8f, x.p);
            };
            const float* input = pre(l.attn_norm, l.attn_conv, l.attn_base);
            if (proposing)
                project(model, input, n, {{l.k, k.p}, {l.v, v.p}, {l.q, q.p}});
            else
                project(model, input, n, {{l.k, k.p}, {l.v, v.p}, {l.q, q.p}, {l.attn_gate, gate.p}});
            // Projection and FFN weights are shared. RoPE, attention and tree
            // visibility are local to each conversation, even at equal positions.
            for (const auto& group : groups) attend_group(model, l, i - 1, group);
            linear(model, l.out, attention.p, tmp.p, n);
            post(l.post_attn, l.attn_base, &l.ffn_norm);
            input = pre(l.ffn_norm, l.ffn_conv, l.ffn_base);
#ifdef STRATA_USE_HIP
            if (rdna4 && tensor_cores && !model.layout.mixed_quants && n <= batch) {
                if (n == 1) small_ffn<1>(model, l, input, n);
                else if (n <= 8) small_ffn<8>(model, l, input, n);
                else small_ffn<16>(model, l, input, n);
                post(l.post_ffn, l.ffn_base, next);
                continue;
            }
#endif
            project(model, input, n, {{l.gate, act.p}, {l.up, up.p}});
            if ((rdna4 && tensor_cores) || unpacked(model)) {
                // Consume gate and up directly while packing the down projection.
                project(model, act.p, n, {{l.down, tmp.p}}, up.p);
            } else {
                swiglu<<<n * ffn / 256, 256, 0, stream>>>(act.p, up.p);
                linear(model, l.down, act.p, tmp.p, n);
            }
            post(l.post_ffn, l.ffn_base, next);
        }
        check(cudaGetLastError());
        if (!outputs) return;
        rms<<<outputs, 256, 0, stream>>>(x.p + (n - outputs) * width, model.get(model.layout.norm), norm.p, epsilon);
        linear(target, target.layout.output, norm.p, logits.p, outputs);
        using namespace qwen4;
        // Only the first prediction can be exported as a full logit dump.
        // Verification can cap each logit directly in the first reduction.
        if (rdna4 && outputs > 1) {
            best_token<true, true><<<dim3(vocab_tiles, outputs), 256, 0, stream>>>(
                logits.p, keys.p, winners.p, target.layout.scale, target.layout.cap);
        } else {
            softcap<<<(outputs * vocab + 255) / 256, 256, 0, stream>>>(
                logits.p, target.layout.scale, target.layout.cap, outputs * vocab);
            best_token<true><<<dim3(vocab_tiles, outputs), 256, 0, stream>>>(logits.p, keys.p, winners.p);
        }
        best_token<false><<<dim3(1, outputs), 256, 0, stream>>>(nullptr, keys.p, winners.p);
        check(cudaGetLastError());
    }

    // Capture only recurring shapes. Tail batches and the last prompt chunk
    // have different output counts and use the ordinary launch path.
    void run_target(int pos, int n, int outputs, const Paths* tree, bool replay) {
#ifdef STRATA_USE_HIP
        if (graphs && replay) {
            Replay& graph = outputs ? decode_graph : prompt_graph;
            const int splits = partial ? global_splits(pos, n) : 0;
            if (graph.splits != splits) {
                if (graph.exec) {
                    check(cudaGraphExecDestroy(graph.exec));
                    graph.exec = nullptr;
                }
                if (!graph.capture) check(cudaStreamCreateWithFlags(&graph.capture, cudaStreamNonBlocking));
                stream = graph.capture;
                position = device_pos.p;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                forward(target, pos, n, outputs, tree);
                cudaGraph_t captured = nullptr;
                check(cudaStreamEndCapture(stream, &captured));
                stream = nullptr;
                position = nullptr;
                auto status = cudaGraphInstantiate(&graph.exec, captured, 0);
                check(cudaGraphDestroy(captured));
                check(status);
                graph.splits = splits;
            }
            check(cudaMemcpy(device_pos.p, &pos, sizeof(pos), cudaMemcpyHostToDevice));
            check(cudaGraphLaunch(graph.exec, nullptr));
            return;
        }
#endif
        forward(target, pos, n, outputs, tree);
    }

    std::vector<int> predict(int n) {
        std::vector<int> tokens(n);
        check(cudaMemcpy(tokens.data(), winners.p, n * sizeof(int), cudaMemcpyDeviceToHost));
        for (int id : tokens)
            if (id < 0) throw std::runtime_error("non-finite logits");
        return tokens;
    }

    // Append-only planes stay in place. Snapshot every ring that decode can overwrite.
    struct PromptCache : PromptKey {

        std::unique_ptr<Buffer<half>> rings;
        size_t ring_count = 0;

        bool prepare(Model& target, Model* draft) {
            if (!rings) {
                for (auto* model : {&target, draft})
                    if (model)
                        for (const auto& layer : model->layout.blocks)
                            if (layer.ring) ring_count += size_t(2) * layer.capacity * layer.k.rows;
                rings = std::make_unique<Buffer<half>>(ring_count, true);
            }
            return rings->p != nullptr;
        }

        void transfer(Model& target, Model* draft, bool restore) {
            half* snapshot = rings->p;
            for (auto* model : {&target, draft}) {
                if (!model) continue;
                for (const auto& layer : model->layout.blocks) {
                    if (!layer.ring) continue;
                    half* live = model->cache.p + layer.cache;
                    const size_t count = size_t(2) * layer.capacity * layer.k.rows;
                    check(cudaMemcpyAsync(restore ? live : snapshot, restore ? snapshot : live,
                                          count * sizeof(half), cudaMemcpyDeviceToDevice));
                    snapshot += count;
                }
            }
        }
    } saved;

    size_t max_prefill = 0;

    // Checkpoints of earlier prompts in host RAM and on disk. A block is one full prefill chunk,
    // so a restored prompt continues with the shapes and positions of a cold run.
    using Store = CheckpointStore;
    static_assert(Store::block == prefill && window % prefill == 0 && recent % prefill == 0);
    std::unique_ptr<Store> store;

    // Moves blocks between the caches and host memory in batches: one 2D copy per layer and plane
    // on the GPU and one transfer per batch. Two pinned buffers let the CPU copy one batch while
    // the other is in flight.
    struct Mover {
        struct Plane {
            bool draft;
            size_t offset, bytes;      // of block zero, and of each block
            int ring;                  // blocks before it wraps, zero if it never does
        };
        std::vector<Plane> planes[Store::parts];
        size_t bytes[Store::parts] = {};
        size_t capacity = 0;
        std::unique_ptr<Buffer<uint8_t>> device;
        uint8_t* pinned[2] = {};
        cudaEvent_t event[2] = {};
        int turn = 0;

        void add(Store::Part part, Plane plane) {
            planes[part].push_back(plane);
            bytes[part] += plane.bytes;
        }
        void allocate() {
            capacity = std::max({size_t(16) << 20, bytes[0], bytes[1], bytes[2]});
            device = std::make_unique<Buffer<uint8_t>>(capacity, true);
            for (int i = 0; i < 2; ++i) {
                check(cudaMallocHost(reinterpret_cast<void**>(&pinned[i]), capacity));
                check(cudaEventCreate(&event[i]));
            }
        }
        ~Mover() {
            for (int i = 0; i < 2; ++i) {
                if (pinned[i]) (void)cudaFreeHost(pinned[i]);
                if (event[i]) (void)cudaEventDestroy(event[i]);
            }
        }
    } mover;

    // Copy `count` consecutive blocks between the caches and the batch buffer on the GPU.
    void gather(Store::Part part, int first, int count, bool restore) {
        const size_t row = mover.bytes[part];
        uint8_t* packed = mover.device->p;
        for (const auto& plane : mover.planes[part]) {
            const int slot = plane.ring ? first % plane.ring : first;
            auto* live = reinterpret_cast<uint8_t*>((plane.draft ? *draft : target).cache.p) + plane.offset +
                         slot * plane.bytes;
            check(cudaMemcpy2DAsync(restore ? live : packed, restore ? plane.bytes : row, restore ? packed : live,
                                    restore ? row : plane.bytes, plane.bytes, count, cudaMemcpyDeviceToDevice));
            packed += plane.bytes;
        }
    }

    // How many blocks from `first` fit in a batch without wrapping any ring.
    int batch_blocks(Store::Part part, int first) const {
        int n = int(mover.capacity / mover.bytes[part]);
        for (const auto& plane : mover.planes[part])
            if (plane.ring) n = std::min(n, plane.ring - first % plane.ring);
        return n;
    }

    void capture(std::span<const Store::Piece> pieces) {
        std::span<const Store::Piece> flying[2];
        auto land = [&](int i) {
            if (flying[i].empty()) return;
            check(cudaEventSynchronize(mover.event[i]));
            const uint8_t* src = mover.pinned[i];
            for (const auto& piece : flying[i]) {
                std::memcpy(piece.data, src, mover.bytes[piece.part]);
                src += mover.bytes[piece.part];
            }
            flying[i] = {};
        };
        int i = 0;
        while (!pieces.empty()) {
            const auto part = pieces[0].part;
            const int first = pieces[0].index;
            const size_t most = std::min(pieces.size(), size_t(batch_blocks(part, first)));
            size_t n = 1;
            while (n < most && pieces[n].part == part && pieces[n].index == first + int(n)) ++n;
            land(i);
            gather(part, first, int(n), false);
            check(cudaMemcpyAsync(mover.pinned[i], mover.device->p, n * mover.bytes[part], cudaMemcpyDeviceToHost));
            check(cudaEventRecord(mover.event[i]));
            flying[i] = pieces.first(n);
            pieces = pieces.subspan(n);
            i ^= 1;
        }
        land(i);
        land(i ^ 1);
    }

    bool restore(const std::vector<int>& prompt, int length, int live) {
        Store::Part part{};
        int first = 0, count = 0, most = 0;
        auto send = [&] {
            if (!count) return;
            const int i = mover.turn;
            check(cudaMemcpyAsync(mover.device->p, mover.pinned[i], count * mover.bytes[part], cudaMemcpyHostToDevice));
            gather(part, first, count, true);
            check(cudaEventRecord(mover.event[i]));
            mover.turn ^= 1;
            count = 0;
        };
        const bool complete = store->restore(prompt, length, live, [&](Store::Part p, int index, const uint8_t* data) {
            if (count && (p != part || index != first + count || count == most)) send();
            if (!count) {
                part = p;
                first = index;
                most = batch_blocks(p, index);
                // An event that was never recorded counts as complete.
                check(cudaEventSynchronize(mover.event[mover.turn]));
            }
            std::memcpy(mover.pinned[mover.turn] + count++ * mover.bytes[p], data, mover.bytes[p]);
        });
        send();
        check(cudaStreamSynchronize(nullptr));
        return complete;
    }

    void open_store(const char* path, const char* assistant, size_t ram, int interval) {
        const char* dir = std::getenv("TINTERO_PREFIX_PERSIST_DIR");
        if (!(ram || (dir && *dir)) || !reuse_enabled() || !saved.prepare(target, draft.get())) return;
        for (auto* model : {&target, draft.get()}) {
            if (!model) continue;
            const bool assist = model != &target;
            for (const auto& layer : model->layout.blocks) {
                const size_t row = layer.k.rows * sizeof(half), base = layer.cache * sizeof(half);
                const size_t values = size_t(layer.capacity) * row;
                if (q8_kv && !layer.local)
                    mover.add(Store::Global, {assist, base + 2 * values, prefill * q8_row_halves * sizeof(half), 0});
                const auto part = layer.local ? Store::Local : q8_kv ? Store::Recent : Store::Global;
                for (size_t offset : {base, base + values})
                    mover.add(part, {assist, offset, prefill * row, layer.ring ? layer.capacity / prefill : 0});
            }
        }
        mover.allocate();
        if (!mover.device->p) {
            std::cerr << "glimmer kv: no GPU memory for checkpoints" << std::endl;
            return;
        }
        Store::Shape shape;
        std::copy_n(mover.bytes, Store::parts, shape.bytes.begin());
        shape.local = window / prefill;
        shape.recent = q8_kv ? recent / prefill : 0;
        store = std::make_unique<Store>(shape, Store::Options{ram, interval});

        std::vector<std::string> files{path};
        if (assistant) files.emplace_back(assistant);
        std::string layout = unpacked(target) ? "glimmer-v1-dp4a" : "glimmer-v1-packed";
        cudaDeviceProp prop{};
        int device;
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop, device));
        layout += std::string("/") + prop.name;
#ifdef STRATA_USE_HIP
        if (rdna2_flash) {
            layout += "/rdna2-flash";
            if (prefill_chunk != prefill) layout += "-chunk-" + std::to_string(prefill_chunk);
        } else {
            layout += global_flash ? "/flash" : "/plain";
        }
        if (tiled_kv) layout += "/tiles16";
        if (q8_kv) {
            layout += "/q8-16-recent-" + std::to_string(recent);
            const int ring_cap = recent_ring_for(prefill_chunk);
            if (ring_cap != recent_ring) layout += "-ring-" + std::to_string(ring_cap);
        }
        if (local_flash) layout += "/local";
        if (graphs) layout += "/graphs";
#endif
        if (!store->open_disk(files, layout, capacity) && !ram) store.reset();
    }

    // `earliest` is the first position the local rings still hold for this prompt. A block with a
    // row missing would be shared with checkpoints that do see it.
    void keep(const std::vector<int>& prompt, int length, int earliest, Store::Kind kind) {
        if (!store || length % prefill || earliest > std::max(0, length - window)) return;
        store->save(prompt, length, kind, [&](std::span<const Store::Piece> pieces) { capture(pieces); });
    }

    struct Reuse {
        int tokens = 0;
        const char* tier = "none";
        int fork = 0;                  // where this prompt leaves a stored one
        std::vector<int> stops;        // checkpoints to take on the way
    };

    // After each chunk. The stop at the end of the prompt waits until the first token is out.
    void keep_stop(const std::vector<int>& prompt, int pos, const Reuse& reuse) {
        if (!store || !std::binary_search(reuse.stops.begin(), reuse.stops.end(), pos)) return;
        keep(prompt, pos, std::max(reuse.tokens ? saved.earliest : 0, pos - (window + prefill)),
             pos == reuse.fork ? Store::Kind::Fork : Store::Kind::Periodic);
    }

    // The last chunk only adds rows, so the checkpoint before it is still intact. Decoding is not
    // that careful: call this first.
    void keep_end(const std::vector<int>& prompt) {
        keep(prompt, Store::end(prompt.size()), saved.earliest, Store::Kind::End);
    }

    Reuse select_prompt(const std::vector<int>& prompt, int chunk, bool use_store = true) {
        Reuse reuse;
        reuse.tokens = saved.match(prompt, chunk);
        if (reuse.tokens) reuse.tier = "gpu";
        auto match = (use_store && store) ? store->find(prompt) : Store::Match{};
        const auto too_long = [&](int n) { return max_prefill && prompt.size() - n > max_prefill; };
        if (too_long(std::max(reuse.tokens, match.length))) return {};
        while (use_store && store && match.length > reuse.tokens) {
            // Global rows this slot already holds stay in place. In Q8 only the compressed ones do.
            const int live = q8_kv ? std::min(saved.common(prompt), cold_rows(int(saved.ids.size()))) : saved.common(prompt);
            // Nothing in this slot is valid until the whole checkpoint is in.
            saved.ids.clear();
            saved.first = -1;
            reuse.tokens = 0;
            reuse.tier = "none";
            if (restore(prompt, match.length, live)) {
                saved.ids.assign(prompt.begin(), prompt.begin() + match.length);
                saved.earliest = std::max(0, match.length - window);
                saved.transfer(target, draft.get(), false);
                reuse.tokens = match.length;
                reuse.tier = match.ram ? "ram" : "disk";
                break;
            }
            match = store->find(prompt);
        }
        if (too_long(reuse.tokens)) return {};
        if (use_store && store) {
            reuse.fork = match.shared;
            reuse.stops = store->plan(prompt, reuse.tokens, match.shared);
        }
        return reuse;
    }

    bool serving = false;
    int swa_min_pos = 0;
    bool live_mongrel_kv_isolated = false;
    std::string active_cache_salt;
#ifdef TINTERO_HAVE_MONGRELKV
    tintero::mongrelkv::Policy mk_policy;

    // Bounded fixed-size reusable pinned staging ring (2 x 8 MiB = 16 MiB cap; never grows unboundedly).
    struct MkPinnedRing {
        static constexpr size_t kSlots = tintero::mongrelkv::kDefaultPinnedRingSlots;
        static constexpr size_t kSlotBytes = tintero::mongrelkv::kDefaultPinnedRingSlotBytes;
        uint8_t* slots[kSlots] = {};
        cudaEvent_t events[kSlots] = {};
        bool pending[kSlots] = {};
        size_t next_slot = 0;
        bool initialized = false;
        bool usable = false;

        ~MkPinnedRing() {
            drain_noexcept();
            for (size_t i = 0; i < kSlots; ++i) {
                if (events[i]) (void)cudaEventDestroy(events[i]);
                if (slots[i]) (void)cudaFreeHost(slots[i]);
            }
        }

        void ensure_init() {
            if (initialized) return;
            initialized = true;
            usable = true;
            for (size_t i = 0; i < kSlots; ++i) {
                void* ptr = nullptr;
                if (cudaHostAlloc(&ptr, kSlotBytes, cudaHostAllocDefault) != cudaSuccess ||
                    cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    usable = false;
                    for (size_t j = 0; j <= i; ++j) {
                        if (events[j]) { (void)cudaEventDestroy(events[j]); events[j] = nullptr; }
                        if (slots[j]) { (void)cudaFreeHost(slots[j]); slots[j] = nullptr; }
                    }
                    return;
                }
                slots[i] = static_cast<uint8_t*>(ptr);
            }
        }

        void upload_async(void* dst_dev, const void* src_host, size_t bytes, cudaStream_t s) {
            if (bytes == 0u) return;
            ensure_init();
            if (!usable) {
                check(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, s));
                return;
            }
            const auto chunks = tintero::mongrelkv::plan_pinned_ring_chunks(bytes, kSlotBytes, kSlots, next_slot);
            const auto* src_b = static_cast<const uint8_t*>(src_host);
            auto* dst_b = static_cast<uint8_t*>(dst_dev);
            for (const auto& c : chunks) {
                if (pending[c.slot]) {
                    check(cudaEventSynchronize(events[c.slot]));
                    pending[c.slot] = false;
                }
                std::memcpy(slots[c.slot], src_b + c.offset, c.bytes);
                check(cudaMemcpyAsync(dst_b + c.offset, slots[c.slot], c.bytes, cudaMemcpyHostToDevice, s));
                check(cudaEventRecord(events[c.slot], s));
                pending[c.slot] = true;
                next_slot = (c.slot + 1u) % kSlots;
            }
        }

        void drain_noexcept() noexcept {
            for (size_t i = 0; i < kSlots; ++i) {
                if (pending[i] && events[i]) {
                    (void)cudaEventSynchronize(events[i]);
                    pending[i] = false;
                }
            }
        }
    } mk_pinned_ring;

    // Bounded tenant-isolated GPU hydrated source cache (checked against live VRAM headroom).
    struct MkHydratedGpuEntry {
        uint32_t n_tokens = 0;
        int64_t swa_min_pos = 0;
        std::vector<uint16_t> layer_ids;
        size_t layer_plane_elems = 0; // n_tokens * 2 * head per plane (K or V)
        half* d_planes = nullptr;     // Contiguous [layer_ids.size() * 2 * layer_plane_elems]

        MkHydratedGpuEntry() = default;
        MkHydratedGpuEntry(MkHydratedGpuEntry&& o) noexcept
            : n_tokens(o.n_tokens), swa_min_pos(o.swa_min_pos), layer_ids(std::move(o.layer_ids)),
              layer_plane_elems(o.layer_plane_elems), d_planes(o.d_planes) {
            o.d_planes = nullptr;
        }
        MkHydratedGpuEntry& operator=(MkHydratedGpuEntry&& o) noexcept {
            if (this != &o) {
                if (d_planes) (void)cudaFree(d_planes);
                n_tokens = o.n_tokens;
                swa_min_pos = o.swa_min_pos;
                layer_ids = std::move(o.layer_ids);
                layer_plane_elems = o.layer_plane_elems;
                d_planes = o.d_planes;
                o.d_planes = nullptr;
            }
            return *this;
        }
        MkHydratedGpuEntry(const MkHydratedGpuEntry&) = delete;
        MkHydratedGpuEntry& operator=(const MkHydratedGpuEntry&) = delete;
        ~MkHydratedGpuEntry() {
            if (d_planes) (void)cudaFree(d_planes);
        }
    };
    tintero::mongrelkv::TenantHydratedCache<MkHydratedGpuEntry> mk_gpu_cache;

    void configure_mk_gpu_cache() {
        auto env_u64 = [](const char* name, size_t fallback) -> size_t {
            const char* v = std::getenv(name);
            if (!v || !*v) return fallback;
            size_t out = fallback;
            const auto res = std::from_chars(v, v + std::strlen(v), out);
            return (res.ec == std::errc{} && res.ptr == v + std::strlen(v)) ? out : fallback;
        };
        tintero::mongrelkv::HydratedCacheConfig cfg;
        cfg.max_entries = env_u64("TINTERO_MK_GPU_CACHE_ENTRIES", 8u);
        cfg.max_bytes = env_u64("TINTERO_MK_GPU_CACHE_MIB", 256u) << 20;
        cfg.min_free_vram_bytes = env_u64("TINTERO_MK_GPU_MIN_FREE_MIB", 512u) << 20;
        mk_gpu_cache.configure(cfg);
    }

    static size_t query_free_vram_bytes() noexcept {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0u;
        }
        return free_b;
    }

    // F2 P0 Rollback: zero-scrub ALL touched GPU KV/state slices, clear CUDA/HIP error state,
    // reset host isolation/prefix metadata cleanly without terminating the daemon.
    void rollback_mongrel_kv_phase2(bool clear_gpu_cache = true) noexcept {
        (void)cudaGetLastError();
        (void)cudaStreamSynchronize(stream);
        (void)cudaGetLastError();
        mk_pinned_ring.drain_noexcept();
        (void)cudaMemset(target.cache.p, 0, target.layout.cache_size * sizeof(half));
        if (draft) (void)cudaMemset(draft->cache.p, 0, draft->layout.cache_size * sizeof(half));
        (void)cudaMemset(device_swa_min_pos.p, 0, size_t(layers) * sizeof(int));
        (void)cudaDeviceSynchronize();
        (void)cudaGetLastError();
        swa_min_pos = 0;
        saved.ids.clear();
        saved.first = -1;
        saved.mongrel_kv_isolated = false;
        saved.isolation_tag = 0;
        live_mongrel_kv_isolated = false;
        active_cache_salt.clear();
        if (clear_gpu_cache) mk_gpu_cache.clear();
    }
#endif
    // Verified on HIP and CUDA (L4, sm_89); TINTERO_GLIMMER_NO_REUSE=1 opts out.
    static bool reuse_enabled() {
        const auto set = [](const char* key) {
            const char* value = std::getenv(key);
            return value && std::string(value) == "1";
        };
        return !set("TINTERO_GLIMMER_NO_REUSE");
    }
    bool stopped() const {
#ifndef _WIN32
        if (serving) {
            pollfd input{0, POLLIN, 0};
            return poll(&input, 1, 0) > 0;
        }
#endif
        return false;
    }

    void checkpoint(const std::vector<int>& prompt, int length, int reused) {
        saved.transfer(target, draft.get(), false);
        // Rewinding cannot recover local slots evicted by earlier requests.
        saved.earliest = std::max(reused ? saved.earliest : 0, length - (window + prefill));
        saved.ids.assign(prompt.begin(), prompt.begin() + length);
        saved.first = -1;
    }

    struct Decode {
        half* cache = nullptr;
        half* draft_cache = nullptr;
        int pos = 0, limit = 0;
        int offered = 0, accepted = 0, exploration_rounds = 0, penalty_rounds = 0;
        int shared_rounds = 0;
        long long rid = 0;
        VerificationFeedback history;
        std::vector<int> tokens;

        bool done(bool benchmark = false) const {
            return int(tokens.size()) >= limit || (!benchmark && (tokens.back() == eos || tokens.back() == eot));
        }
        void emit(int id, bool serving) {
            tokens.push_back(id);
            if (!serving) return;
            std::cout << "T ";
            if (rid) std::cout << rid << ' ';
            std::cout << id << std::endl;
        }
    };

    bool use_feedback() const {
#ifdef STRATA_USE_HIP
        return feedback && rdna4 && global_flash;
#else
        return false;
#endif
    }

    // Each non-causal draft sees its full block. Only the prefixes needed
    // by the verifier go through the shared vocabulary projection.
    void propose(std::span<Decode*> active, Tree* trees, int* sizes, int per_slot, bool benchmark) {
        const int count = int(active.size());
        struct Slice {
            int slot, first;
        };
        Slice slices[max_slots];
        Group groups[max_slots];
        int block[max_slots * batch], drafts = 0, rows = 0;
        std::fill_n(block, count * batch, mask_token);
        for (int i = 0; i < count; ++i) {
            const auto& state = *active[i];
            const int remaining = state.limit - int(state.tokens.size());
            sizes[i] = verification_size(per_slot, remaining, capacity - state.pos);
            trees[i].ids[0] = state.tokens.back();
            if (sizes[i] == 1) continue;
            block[drafts * batch] = state.tokens.back();
            groups[drafts] = {state.draft_cache, state.pos, drafts * batch, batch, nullptr};
            slices[drafts++] = {i, rows};
            rows += sizes[i];
        }
        if (!rows) return;
        const auto& d = draft->layout;
        check(cudaMemcpy(ids.p, block, drafts * batch * sizeof(int), cudaMemcpyHostToDevice));
        forward_groups(*draft, drafts * batch, 0, {groups, size_t(drafts)});
        for (int j = 0; j < drafts; ++j) {
            const auto [i, first] = slices[j];
            rms<<<sizes[i], 256>>>(x.p + groups[j].first * width, draft->get(d.norm), norm.p + first * width, epsilon);
        }
        linear(target, target.layout.output, norm.p, logits.p, rows);
        qwen4::select_top20(logits.p, rows, vocab, keys.p, reduced.p, top.p, nullptr, rdna4);
        bf16(d.selector, norm.p, hidden.p, rows);
        for (int j = 0; j < drafts; ++j) {
            const auto [i, first] = slices[j];
            score_transitions<<<dim3(sizes[i] - 1, candidates), dim3(32, candidates)>>>(
                top.p + first * qwen4::shortlist, hidden.p + first * rank,
                draft->get<__nv_bfloat16>(d.predecessor), draft->get<__nv_bfloat16>(d.successor),
                trees[i].ids[0], lattice.p + j);
        }
        Transitions scores[max_slots];
        check(cudaMemcpy(scores, lattice.p, drafts * sizeof(Transitions), cudaMemcpyDeviceToHost));
        for (int j = 0; j < drafts; ++j) {
            const int i = slices[j].slot;
            auto& state = *active[i];
            const int remaining = state.limit - int(state.tokens.size());
            float cost = 0;
#ifdef STRATA_USE_HIP
            if ((adaptive || feedback) && rdna4 && global_flash && partial) cost = state.history.cost(state.pos);
#endif
            const float temperature = state.history.temperature(state.pos);
            if (use_feedback() && benchmark) {
                state.exploration_rounds += temperature > 1.3f;
                state.penalty_rounds += cost > verification_cost(state.pos);
            }
            sizes[i] = trees[i].build(scores[j], state.tokens.back(), sizes[i], remaining - 1, cost, temperature);
        }
    }

    // One target pass for the active set. Each draft gets a slice of the
    // verifier's 16 rows and retains its own paths, history and KV address.
    void decode(std::span<Decode*> active, int proposals, bool benchmark = false) {
        Tree trees[max_slots];
        Group groups[max_slots];
        int block[batch], sizes[max_slots], rows = 0;
        const int count = int(active.size());
        const int per_slot = std::min(proposals, batch / count - 1);
        // DP4A projections are limited to 16 rows. Only the packed path
        // can process multiple complete draft blocks in a single pass.
        const int chunk = tensor_cores ? count : 1;
        for (int i = 0; i < count; i += chunk)
            propose(active.subspan(i, chunk), trees + i, sizes + i, per_slot, benchmark);
        for (int i = 0; i < count; ++i) {
            auto& state = *active[i];
            auto& tree = trees[i];
            const int n = sizes[i];
            std::copy_n(tree.ids, n, block + rows);
            if (n > 1) check(cudaMemcpy(paths.p + i, &tree.paths, sizeof(Paths), cudaMemcpyHostToDevice));
            groups[i] = {state.cache, state.pos, rows, n, n > 1 ? paths.p + i : nullptr};
            rows += n;
        }
        check(cudaMemcpy(ids.p, block, rows * sizeof(int), cudaMemcpyHostToDevice));
        if (count == 1 && !active.front()->rid)
            run_target(groups[0].pos, rows, rows, groups[0].tree, rows == 1 + proposals);
        else
            forward_groups(target, rows, rows, {groups, active.size()});
        const auto predictions = predict(rows);
        for (int i = 0; i < count; ++i) {
            auto& state = *active[i];
            const auto [cache, pos, first, n, tree] = groups[i];
            state.offered += n - 1;
            state.shared_rounds += count > 1;
            int committed = 0, node = 0;
            while (true) {
                const int id = predictions[first + node];
                state.emit(id, serving);
                ++committed;
                const int next = trees[i].child(node, id, n);
                if (next < 0) break;
                ++state.accepted;
                if (state.done(benchmark)) break;
                node = next;
            }
            if (draft && !state.done(benchmark)) {
                if (use_feedback()) state.history.observe(node, n - 1, committed - 1);
                if (node != committed - 1)
                    commit_path<<<layers + taps * width / 256, 256>>>(
                        tree, node, pos, map, cache, features.p + first * taps * width);
                inject(pos, committed, first, state.draft_cache);
            }
            advance_kv(cache, pos, committed);
            state.pos += committed;
        }
    }

    void request(const std::vector<int>& prompt, int limit, bool benchmark, int proposals, std::ostream* dump,
                 int prefix, const ImageRows& images, const std::string& cache_salt = {}) {
        using Clock = std::chrono::steady_clock;
        // If a prior request used isolated MongrelKV pages or a different cache_salt, scrub live GPU KV
        // and reset PromptCache before any standard text prefix lookup or execution.
        if (live_mongrel_kv_isolated || cache_salt != active_cache_salt) {
            check(cudaMemset(target.cache.p, 0, target.layout.cache_size * sizeof(half)));
            if (draft) check(cudaMemset(draft->cache.p, 0, draft->layout.cache_size * sizeof(half)));
            check(cudaDeviceSynchronize());
            saved.ids.clear();
            saved.first = -1;
            saved.mongrel_kv_isolated = false;
            saved.isolation_tag = 0;
            live_mongrel_kv_isolated = false;
            set_device_swa_min_pos(0, stream);
            active_cache_salt = cache_salt;
        }
        // Benchmark mode only. Measure a tail at a given position without
        // counting initialization or pretending the prefix was inferred.
        if (prefix) {
            check(cudaMemset(target.cache.p, 0, target.layout.cache_size * sizeof(half)));
            if (draft) check(cudaMemset(draft->cache.p, 0, draft->layout.cache_size * sizeof(half)));
            check(cudaDeviceSynchronize());
        }
        const auto begin = Clock::now();
        const bool cache = serving && !dump && reuse_enabled() && saved.prepare(target, draft.get());
        // Unsalted RAM/disk CheckpointStore is never shared with salted requests.
        const bool use_store = cache && cache_salt.empty();
        const int chunk = rdna2 ? prefill_chunk : (tensor_cores ? prefill : batch);
        const auto key = images.key(prompt);
        const Reuse reuse = cache ? select_prompt(key, prefill, use_store) : Reuse{};
        const int reused = reuse.tokens;
        const char* tier = reuse.tier;
        if (serving && max_prefill && prompt.size() - reused > max_prefill) {
            std::cout << "ERR Glimmer prefill limit exceeded" << std::endl;
            return;
        }
        const bool repeat = reused == int(prompt.size());
        if (reused) {
            saved.transfer(target, draft.get(), true);
            if (repeat) check(cudaStreamSynchronize(nullptr));
        }
        int pos = prefix + reused;
        const int end_prompt = prefix + int(prompt.size());
        while (pos < end_prompt) {
            if (stopped()) {
                // All earlier chunks are complete on the default stream.
                // Save them before the next request can overwrite global KV.
                if (cache && pos > reused) {
                    checkpoint(key, pos, reused);
                    if (use_store) keep(key, pos / prefill * prefill, saved.earliest, Store::Kind::End);
                }
                std::cout << "DONE 0 " << prompt.size() << " 0 0 cancel 0 0 " << reused << " tier=" << tier << std::endl;
                return;
            }
            int n = std::min(chunk, end_prompt - pos);
            check(cudaMemcpy(ids.p, prompt.data() + (pos - prefix), n * sizeof(int), cudaMemcpyHostToDevice));
            const bool last = pos + n == end_prompt;
            if (images.spans.empty()) run_target(pos, n, last, nullptr, !last);
            else forward(target, pos, n, last, nullptr, nullptr, &images);
            advance_kv(target.cache.p, pos, n);
            if (draft) inject(pos, n);
            pos += n;
            if (use_store) keep_stop(key, pos, reuse);
        }
        if (cache && !repeat) checkpoint(key, pos, reused);
        Decode state;
        auto& tokens = state.tokens;
        tokens = repeat ? std::vector<int>{saved.first} : predict(1);
        if (cache && !repeat) saved.first = tokens.front();
        if (serving) std::cout << "T " << tokens.front() << std::endl;
        if (use_store && !repeat) keep_end(key);
        if (dump) {
            std::vector<float> values(vocab);
            check(cudaMemcpy(values.data(), logits.p, vocab * sizeof(float), cudaMemcpyDeviceToHost));
            dump->write(reinterpret_cast<const char*>(values.data()), vocab * sizeof(float));
            if (!*dump) throw std::runtime_error("logit dump failed");
        }
        const auto ready = Clock::now();
        state.pos = pos;
        state.limit = limit;
        state.cache = target.cache.p;
        state.draft_cache = draft ? draft->cache.p : nullptr;
        Decode* one = &state;
        while (!state.done(benchmark) && !stopped()) decode({&one, 1}, proposals, benchmark);
        const int offered = state.offered, accepted = state.accepted;
        const auto end = Clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(ready - begin).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(end - ready).count();
        if (serving) {
            std::cout << "DONE " << tokens.size() << ' ' << prompt.size() << ' ' << prompt_ms << ' ' << decode_ms << ' '
                      << (!state.done()                                  ? "cancel"
                          : tokens.back() == eos || tokens.back() == eot ? "stop"
                                                                         : "length")
                      << ' ' << accepted << ' ' << offered << ' ' << reused << " tier=" << tier << std::endl;
            return;
        }
        std::cout << '{';
        if (prefix) std::cout << "\"zero_prefix\":" << prefix << ',';
        if (use_feedback() && draft && benchmark)
            std::cout << "\"exploration_rounds\":" << state.exploration_rounds << ",\"penalty_rounds\":" << state.penalty_rounds
                      << ',';
        std::cout << "\"tokens\":[";
        for (size_t j = 0; j < tokens.size(); ++j) std::cout << (j ? "," : "") << tokens[j];
        std::cout << "],\"prompt_ms\":" << prompt_ms << ",\"decode_ms\":" << decode_ms
                  << ",\"decode_tokens\":" << tokens.size() - 1 << ",\"accepted\":" << accepted
                  << ",\"offered\":" << offered << "}" << std::endl;
    }

#ifdef TINTERO_HAVE_MONGRELKV
    void request_mongrel_kv(const tintero::mongrelkv::LoadRequest& mk_req, const std::vector<int>& suffix_prompt,
                            int limit, int proposals, std::ostream* dump) {
        using Clock = std::chrono::steady_clock;
        namespace mk = tintero::mongrelkv;
        auto fail = [&](mk::Status st, const std::string& msg) {
            std::cout << "ERR mongrel_kv:" << mk::status_name(st) << ": " << msg << std::endl;
            std::cout << "DONE 0 " << suffix_prompt.size() << " 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
        };
        if (!mk_policy.enabled()) {
            fail(mk::Status::Disabled, "MongrelKV is disabled (pass --enable-mongrel-kv-dir)");
            return;
        }
        if (draft || proposals > 0) {
            fail(mk::Status::UnsupportedArchitecture, "MongrelKV requires Glimmer without speculative draft");
            return;
        }
        if (tiled_kv || q8_kv || dump != nullptr) {
            fail(mk::Status::UnsupportedArchitecture,
                 "MongrelKV requires Glimmer linear FP16 KV without logit dump");
            return;
        }
        if (suffix_prompt.empty() || limit < 1 || limit >= capacity) {
            fail(mk::Status::InvalidRequest, "invalid suffix prompt or generation limit");
            return;
        }
        if (mk_req.pos_offset != 0) {
            fail(mk::Status::InvalidRequest,
                 "tintero-glimmer requires mongrel_kv_pos_offset == 0 (global attention begins at position 0)");
            return;
        }

        // Phase 1: load, verify security/provenance, and decode/stage all global layers on host
        // BEFORE mutating any GPU buffer or PromptCache state.
        mk::LoadedPage loaded;
        std::string err;
        const mk::Status lst = mk::load_and_verify(mk_policy, mk_req, loaded, err);
        if (lst != mk::Status::Ok) {
            fail(lst, err);
            return;
        }
        if (loaded.format == mk::Format::Mhsp) {
            const mk::Status mst = mk::validate_mhsp_fail_closed(
                loaded.wire_bytes.data(), loaded.wire_bytes.size(), mk_policy, err);
            fail(mst, err);
            return;
        }
        if (loaded.format == mk::Format::Chsp) {
            const mk::Status cst = mk::validate_chsp_fail_closed(
                loaded.wire_bytes.data(), loaded.wire_bytes.size(), mk_policy, err);
            fail(cst, err);
            return;
        }
        mk::HydratedCacheKey cache_key;
        cache_key.tenant_id = mk_req.tenant_id;
        cache_key.sha256_hex = loaded.sha256_hex;
        cache_key.crc32 = loaded.crc32;
        cache_key.pos_offset = mk_req.pos_offset;
        cache_key.captured_token_origin = static_cast<int64_t>(loaded.captured_token_origin);
        cache_key.isolation_salt = loaded.isolation_salt;
        cache_key.geometry_tag = "glimmer:52L:kv2:h128";

        MkHydratedGpuEntry* cached_gpu = mk_gpu_cache.get(cache_key);
        mk::GlimmerMkkvHydration hyd;
        uint32_t hydrated_n_tokens = 0;
        int64_t hydrated_swa_min_pos = 0;
        if (cached_gpu != nullptr) {
            hydrated_n_tokens = cached_gpu->n_tokens;
            hydrated_swa_min_pos = cached_gpu->swa_min_pos;
        } else {
            const mk::Status hst = mk::hydrate_glimmer_mkkv_fp16(
                loaded.wire_bytes.data(), loaded.wire_bytes.size(),
                mk_req.pos_offset, static_cast<uint32_t>(layers), 2u, static_cast<uint32_t>(head),
                loaded.isolation_salt, hyd, err, static_cast<int64_t>(loaded.captured_token_origin));
            if (hst != mk::Status::Ok) {
                fail(hst, err);
                return;
            }
            hydrated_n_tokens = hyd.n_tokens;
            hydrated_swa_min_pos = hyd.swa_min_pos;
        }
        if (hydrated_swa_min_pos < 0 || hydrated_swa_min_pos > static_cast<int64_t>(capacity) ||
            suffix_prompt.size() > static_cast<size_t>(capacity) - static_cast<size_t>(hydrated_swa_min_pos) ||
            static_cast<size_t>(limit) >
                static_cast<size_t>(capacity) - static_cast<size_t>(hydrated_swa_min_pos) - suffix_prompt.size()) {
            fail(mk::Status::CapacityExceeded, "hydrated MKKV span + suffix + limit exceeds Glimmer context");
            return;
        }
        if (serving && max_prefill && suffix_prompt.size() > max_prefill) {
            fail(mk::Status::CapacityExceeded, "Glimmer suffix prefill limit exceeded");
            return;
        }
        if (cached_gpu == nullptr) {
            for (const auto& hl : hyd.global_layers) {
                if (hl.layer_id >= static_cast<uint16_t>(layers)) {
                    fail(mk::Status::UnsupportedArchitecture, "hydrated MKKV layer_id out of Glimmer range");
                    return;
                }
                const auto& blk = target.layout.blocks[hl.layer_id];
                if (blk.local || blk.k.rows != int(2 * head) ||
                    mk_req.pos_offset + int64_t(hyd.n_tokens) > int64_t(blk.capacity)) {
                    fail(mk::Status::UnsupportedArchitecture, "hydrated MKKV layer conflicts with Glimmer layout");
                    return;
                }
            }
        }

        // Phase 2: atomic GPU cache commit with full prior-tenant scrub, bounded pinned ring,
        // tenant-isolated GPU source cache, device-side SWA floor, and F2 noexcept rollback.
        const auto begin = Clock::now();
        size_t emitted_tokens = 0;
        const size_t total_prompt = static_cast<size_t>(hydrated_n_tokens) + suffix_prompt.size();
        mk::Phase2RollbackGuard rollback_guard([this]() { rollback_mongrel_kv_phase2(/*clear_gpu_cache=*/true); });
        try {
            saved.ids.clear();
            saved.first = -1;
            saved.mongrel_kv_isolated = true;
            saved.isolation_tag = loaded.isolation_tag;
            live_mongrel_kv_isolated = true;
            active_cache_salt.clear();

            check(cudaMemsetAsync(target.cache.p, 0, target.layout.cache_size * sizeof(half), stream));
            if (cached_gpu != nullptr) {
                const size_t plane_bytes = cached_gpu->layer_plane_elems * sizeof(half);
                for (size_t li = 0; li < cached_gpu->layer_ids.size(); ++li) {
                    const auto& blk = target.layout.blocks[cached_gpu->layer_ids[li]];
                    const size_t row_elems = static_cast<size_t>(blk.k.rows);
                    const size_t base_off = static_cast<size_t>(mk_req.pos_offset) * row_elems;
                    const size_t v_plane = static_cast<size_t>(blk.capacity) * row_elems;
                    const half* src_k = cached_gpu->d_planes + (li * 2u) * cached_gpu->layer_plane_elems;
                    const half* src_v = src_k + cached_gpu->layer_plane_elems;
                    check(cudaMemcpyAsync(target.cache.p + blk.cache + base_off,
                                          src_k, plane_bytes, cudaMemcpyDeviceToDevice, stream));
                    check(cudaMemcpyAsync(target.cache.p + blk.cache + v_plane + base_off,
                                          src_v, plane_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            } else {
                for (const auto& hl : hyd.global_layers) {
                    const auto& blk = target.layout.blocks[hl.layer_id];
                    const size_t row_elems = static_cast<size_t>(blk.k.rows);
                    const size_t base_off = static_cast<size_t>(mk_req.pos_offset) * row_elems;
                    const size_t v_plane = static_cast<size_t>(blk.capacity) * row_elems;
                    const size_t k_bytes = hl.k_f16.size() * sizeof(uint16_t);
                    const size_t v_bytes = hl.v_f16.size() * sizeof(uint16_t);
                    mk_pinned_ring.upload_async(target.cache.p + blk.cache + base_off,
                                                hl.k_f16.data(), k_bytes, stream);
                    mk_pinned_ring.upload_async(target.cache.p + blk.cache + v_plane + base_off,
                                                hl.v_f16.data(), v_bytes, stream);
                }
                check(cudaStreamSynchronize(stream));
                mk_pinned_ring.drain_noexcept();

                // Populate bounded tenant-isolated GPU source cache if VRAM headroom allows.
                if (!hyd.global_layers.empty()) {
                    const size_t plane_elems = hyd.global_layers[0].k_f16.size();
                    const size_t total_cache_elems = hyd.global_layers.size() * 2u * plane_elems;
                    const size_t total_cache_bytes = total_cache_elems * sizeof(half);
                    if (total_cache_bytes > 0u && mk_gpu_cache.prepare_insert(total_cache_bytes, query_free_vram_bytes)) {
                        half* d_planes = nullptr;
                        if (cudaMalloc(&d_planes, total_cache_bytes) == cudaSuccess) {
                            MkHydratedGpuEntry entry;
                            entry.n_tokens = hyd.n_tokens;
                            entry.swa_min_pos = hyd.swa_min_pos;
                            entry.layer_plane_elems = plane_elems;
                            entry.d_planes = d_planes;
                            entry.layer_ids.reserve(hyd.global_layers.size());
                            const size_t plane_bytes = plane_elems * sizeof(half);
                            bool copy_ok = true;
                            for (size_t li = 0; li < hyd.global_layers.size(); ++li) {
                                const auto& hl = hyd.global_layers[li];
                                entry.layer_ids.push_back(hl.layer_id);
                                const auto& blk = target.layout.blocks[hl.layer_id];
                                const size_t row_elems = static_cast<size_t>(blk.k.rows);
                                const size_t base_off = static_cast<size_t>(mk_req.pos_offset) * row_elems;
                                const size_t v_plane = static_cast<size_t>(blk.capacity) * row_elems;
                                half* dst_k = d_planes + (li * 2u) * plane_elems;
                                half* dst_v = dst_k + plane_elems;
                                if (cudaMemcpyAsync(dst_k, target.cache.p + blk.cache + base_off,
                                                    plane_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                                    cudaMemcpyAsync(dst_v, target.cache.p + blk.cache + v_plane + base_off,
                                                    plane_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                                    (void)cudaGetLastError();
                                    copy_ok = false;
                                    break;
                                }
                            }
                            if (copy_ok && cudaStreamSynchronize(stream) == cudaSuccess) {
                                mk_gpu_cache.put(cache_key, total_cache_bytes, std::move(entry));
                            } else {
                                (void)cudaGetLastError();
                            }
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                }
            }

            // Update persistent device-side per-layer SWA floor via async H2D memcpy so
            // prompt_graph, decode_graph, rdna2_flash, and local_flash all stay active!
            struct SwaGuard {
                Engine& eng;
                ~SwaGuard() noexcept { eng.clear_device_swa_min_pos_noexcept(eng.stream); }
            } swa_guard{*this};
            set_device_swa_min_pos(static_cast<int>(hydrated_swa_min_pos), stream);

            const int chunk = rdna2 ? prefill_chunk : (tensor_cores ? prefill : batch);
            int pos = swa_min_pos;
            const int end_prompt = swa_min_pos + static_cast<int>(suffix_prompt.size());
            while (pos < end_prompt) {
                if (stopped()) {
                    rollback_guard.disarm();
                    std::cout << "DONE 0 " << total_prompt << " 0 0 cancel 0 0 " << hydrated_n_tokens
                              << " tier=mongrelkv" << std::endl;
                    return;
                }
                const int n = std::min(chunk, end_prompt - pos);
                check(cudaMemcpy(ids.p, suffix_prompt.data() + (pos - swa_min_pos),
                                 size_t(n) * sizeof(int), cudaMemcpyHostToDevice));
                const bool last = pos + n == end_prompt;
                run_target(pos, n, last, nullptr, !last);
                advance_kv(target.cache.p, pos, n);
                pos += n;
            }
            Decode state;
            auto& tokens = state.tokens;
            tokens = predict(1);
            emitted_tokens = tokens.size();
            if (serving) std::cout << "T " << tokens.front() << std::endl;
            const auto ready = Clock::now();
            state.pos = pos;
            state.limit = limit;
            state.cache = target.cache.p;
            state.draft_cache = nullptr;
            Decode* one = &state;
            while (!state.done(false) && !stopped()) {
                decode({&one, 1}, 0, false);
                emitted_tokens = state.tokens.size();
            }
            const auto end = Clock::now();
            const double prompt_ms = std::chrono::duration<double, std::milli>(ready - begin).count();
            const double decode_ms = std::chrono::duration<double, std::milli>(end - ready).count();
            rollback_guard.disarm();
            std::cout << "DONE " << tokens.size() << ' ' << total_prompt << ' ' << prompt_ms << ' ' << decode_ms << ' '
                      << (!state.done()                                  ? "cancel"
                          : tokens.back() == eos || tokens.back() == eot ? "stop"
                                                                         : "length")
                      << " 0 0 " << hydrated_n_tokens << " tier=mongrelkv" << std::endl;
        } catch (const std::exception& e) {
            rollback_guard.trigger_now();
            std::cout << "ERR mongrel_kv:io_error: Phase-2 GPU hydration/execution failed (rolled back): "
                      << e.what() << std::endl;
            std::cout << "DONE " << emitted_tokens << ' ' << total_prompt << " 0 0 cancel 0 0 0 tier=mongrelkv"
                      << std::endl;
        } catch (...) {
            rollback_guard.trigger_now();
            std::cout << "ERR mongrel_kv:io_error: Phase-2 GPU hydration/execution failed (rolled back: unknown error)"
                      << std::endl;
            std::cout << "DONE " << emitted_tokens << ' ' << total_prompt << " 0 0 cancel 0 0 0 tier=mongrelkv"
                      << std::endl;
        }
    }
#endif
};

} // namespace glimmer

#include "scheduler.hpp"

int main(int argc, char** argv) try {
    using namespace glimmer;
    if (argc == 2 && std::string(argv[1]) == "--wmma-probe") {
        return tintero::hip_wmma::run_cli_probe(0);
    }
    bool serving = false;
#ifdef TINTERO_HAVE_MONGRELKV
    tintero::mongrelkv::Policy mk_policy;
    std::string mk_hmac_key_file;
#endif
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--serve") {
            serving = true;
#ifdef TINTERO_HAVE_MONGRELKV
        } else if (a == "--enable-mongrel-kv-dir") {
            mk_policy.allowed_dirs.push_back(next());
        } else if (a == "--mongrel-kv-allow-inline") {
            mk_policy.allow_inline_pages = true;
        } else if (a == "--mongrel-kv-max-inline-bytes") {
            mk_policy.max_inline_bytes = static_cast<size_t>(std::stoull(next()));
        } else if (a == "--mongrel-kv-max-page-bytes") {
            mk_policy.max_page_bytes = static_cast<size_t>(std::stoull(next()));
        } else if (a == "--mongrel-kv-hmac-key-file") {
            mk_hmac_key_file = next();
            mk_policy.require_hmac = true;
        } else if (a == "--mongrel-kv-require-hmac") {
            mk_policy.require_hmac = true;
        } else if (a == "--mongrel-kv-require-system-prompt-sha256") {
            mk_policy.require_system_prompt_sha256 = true;
        } else if (a == "--mongrel-kv-system-prompt-sha256") {
            mk_policy.expected_system_prompt_sha256 = next();
        } else if (a == "--mongrel-kv-require-base-fingerprint") {
            mk_policy.require_base_fingerprint = true;
        } else if (a == "--mongrel-kv-base-fingerprint") {
            mk_policy.expected_base_fingerprint = next();
        } else if (a == "--mongrel-kv-expect-oscar-rv-folded") {
            const std::string v = next();
            if (v != "0" && v != "1" && v != "false" && v != "true")
                throw std::runtime_error("invalid --mongrel-kv-expect-oscar-rv-folded");
            mk_policy.check_is_oscar_rv_folded = true;
            mk_policy.expected_is_oscar_rv_folded = (v == "1" || v == "true");
        } else if (a == "--mongrel-kv-model-fingerprint") {
            mk_policy.expected_model_fingerprint = next();
        } else if (a == "--mongrel-kv-tokenizer-fingerprint") {
            mk_policy.expected_tokenizer_fingerprint = next();
        } else if (a == "--mongrel-kv-adapter-fingerprint") {
            mk_policy.expected_adapter_fingerprint = next();
        } else if (a == "--mongrel-kv-immutable-page-cache") {
            mk_policy.immutable_page_cache = true;
#endif
        } else if (a.starts_with("--")) {
            throw std::runtime_error("unknown option: " + a);
        } else {
            positional.push_back(a);
        }
    }
    if (positional.size() != 2 && positional.size() != 4)
        throw std::runtime_error("usage: tintero-glimmer [--serve] [--enable-mongrel-kv-dir DIR ...] MODEL CONTEXT [DRAFT WIDTH]");
    const int context = std::stoi(positional[1]), proposals = positional.size() == 4 ? std::stoi(positional[3]) : 0;
    if (context < 1 || context > 1048576 || (positional.size() == 4 && proposals < 1) || proposals >= batch)
        throw std::runtime_error("invalid context or draft width");
#ifdef TINTERO_HAVE_MONGRELKV
    if (!mk_hmac_key_file.empty()) {
        std::string err;
        if (!tintero::mongrelkv::load_hmac_key_file(mk_hmac_key_file, mk_policy.hmac_key, err))
            throw std::runtime_error("MongrelKV HMAC key load failed: " + err);
    }
    if (mk_policy.enabled()) {
        std::string err;
        const std::filesystem::path model_parent = std::filesystem::path(positional[0]).parent_path();
        if (!model_parent.empty() &&
            tintero::mongrelkv::apply_model_dir_base_fingerprint(model_parent.string(), mk_policy, err) !=
                tintero::mongrelkv::Status::Ok) {
            throw std::runtime_error("MongrelKV model-dir base_fingerprint error: " + err);
        }
    }
#endif
#ifdef STRATA_USE_HIP
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            tintero::hip_wmma::is_rdna4_arch(prop.gcnArchName)) {
            const auto probe = tintero::hip_wmma::run_probe(dev, /*honor_skip_env=*/true);
            if (probe.status == tintero::hip_wmma::ProbeStatus::Pass) {
                std::fprintf(stderr, "%s\n", tintero::hip_wmma::format_startup_diagnostic(probe).c_str());
            } else if (probe.status == tintero::hip_wmma::ProbeStatus::SkippedByEnv) {
                std::fprintf(stderr, "tintero: RDNA 4 WMMA probe skipped by TINTERO_SKIP_WMMA_PROBE=1 (%s)\n",
                             probe.arch.c_str());
            } else if (!probe.ok()) {
                throw std::runtime_error(tintero::hip_wmma::format_startup_diagnostic(probe));
            }
        }
    }
#endif
    Engine engine(positional[0].c_str(), context, positional.size() == 4 ? positional[2].c_str() : nullptr);
    engine.serving = serving;
#ifdef TINTERO_HAVE_MONGRELKV
    engine.mk_policy = mk_policy;
#endif
    if (serving) {
        auto setting = [](const char* name, size_t limit, size_t fallback = 0) -> size_t {
            const char* value = std::getenv(name);
            if (!value) return fallback;
            const char* end = value + std::char_traits<char>::length(value);
            size_t n = 0;
            auto result = std::from_chars(value, end, n);
            if (result.ec != std::errc{} || result.ptr != end || n > limit)
                throw std::runtime_error(std::string("invalid ") + name);
            return n;
        };
        const size_t ram = setting("TINTERO_GLIMMER_ARCHIVE_MIB", SIZE_MAX >> 20) << 20;
        const size_t interval = setting("TINTERO_GLIMMER_CHECKPOINT_STEP", 1048576, 16384);
        if (interval % prefill) throw std::runtime_error("TINTERO_GLIMMER_CHECKPOINT_STEP must be a multiple of 128");
        engine.open_store(positional[0].c_str(), positional.size() == 4 ? positional[2].c_str() : nullptr, ram, int(interval));
        engine.max_prefill = setting("TINTERO_GLIMMER_MAX_PREFILL", 1048576);
        if (engine.max_prefill) std::cout << "INFO max_prefill=" << engine.max_prefill << '\n';
        const size_t slots = setting("TINTERO_GLIMMER_PARALLEL", Engine::max_slots);
        if (slots > 1) {
#ifdef _WIN32
            throw std::runtime_error("Glimmer parallel mode requires POSIX pipes");
#else
            if (std::getenv("TINTERO_GLIMMER_LOGITS")) throw std::runtime_error("multi cannot dump logits");
            Scheduler(engine, slots).run(proposals);
            return 0;
#endif
        }
        std::cout << "READY " << context;
#ifndef _WIN32
        std::cout << " stop";
#endif
#ifdef TINTERO_HAVE_MONGRELKV
        if (engine.mk_policy.enabled() && !engine.draft && !engine.tiled_kv && !engine.q8_kv) {
            std::cout << " mongrel_kv";
        }
#endif
        std::cout << std::endl;
    }
    std::ofstream dump;
    if (auto* path = std::getenv("TINTERO_GLIMMER_LOGITS")) {
        dump.open(path, std::ios::binary);
        if (!dump) throw std::runtime_error("cannot open logit dump");
    }
    for (std::string line; std::getline(std::cin, line);) {
        std::string image_path;
        std::string cache_salt;
#ifdef TINTERO_HAVE_MONGRELKV
        bool has_mongrel_kv = false;
        tintero::mongrelkv::LoadRequest mk_req;
        std::string mk_inline_b64;
        std::string mk_parse_err;
#endif
        if (serving) {
            if (line == "QUIT") break;
            if (line == "STOP") continue;
            std::istringstream request(line);
            std::string op, field, tokens;
            int length;
            if (!(request >> op >> length) || (op != "GEN" && op != "GENI"))
                throw std::runtime_error("expected GEN or GENI");
            while (request >> field) {
                if (field == "temperature=0") continue;
                const size_t eq = field.find('=');
                if (eq != std::string::npos) {
                    const std::string key = field.substr(0, eq);
                    const std::string val = field.substr(eq + 1);
                    if (key == "cache_salt") {
                        cache_salt = val;
                        continue;
                    }
#ifdef TINTERO_HAVE_MONGRELKV
                    if (key.starts_with("mongrel_kv_")) {
                        has_mongrel_kv = true;
                        if (key == "mongrel_kv_path") mk_req.page_path = val;
                        else if (key == "mongrel_kv_b64") {
                            mk_req.is_inline = true;
                            mk_inline_b64 = val;
                        }
                        else if (key == "mongrel_kv_tenant") mk_req.tenant_id = val;
                        else if (key == "mongrel_kv_sha256") mk_req.expected_sha256 = val;
                        else if (key == "mongrel_kv_pos_offset") {
                            int64_t po = 0;
                            const auto res = std::from_chars(val.data(), val.data() + val.size(), po);
                            if (res.ec != std::errc{} || res.ptr != val.data() + val.size() || po < 0) {
                                mk_parse_err = "invalid mongrel_kv_pos_offset";
                            } else {
                                mk_req.pos_offset = po;
                            }
                        } else if (key == "mongrel_kv_crc32") {
                            uint32_t crc = 0;
                            const auto res = std::from_chars(val.data(), val.data() + val.size(), crc, 16);
                            if (res.ec != std::errc{} || res.ptr != val.data() + val.size()) {
                                mk_parse_err = "invalid mongrel_kv_crc32";
                            } else {
                                mk_req.check_crc32 = true;
                                mk_req.expected_crc32 = crc;
                            }
                        } else {
                            mk_parse_err = "unknown MongrelKV option: " + key;
                        }
                        continue;
                    }
#endif
                    tokens.clear();
                    break;
                }
                if (op == "GENI" && image_path.empty()) image_path = field;
                else tokens = field;
            }
#ifdef TINTERO_HAVE_MONGRELKV
            if (has_mongrel_kv) {
                if (op == "GENI" || !image_path.empty()) {
                    std::cout << "ERR mongrel_kv:invalid_request: multimodal GENI cannot be combined with MongrelKV"
                              << std::endl;
                    std::cout << "DONE 0 0 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
                    continue;
                }
                if (!mk_parse_err.empty() || tokens.empty()) {
                    std::cout << "ERR mongrel_kv:invalid_request: "
                              << (mk_parse_err.empty() ? "missing suffix tokens" : mk_parse_err) << std::endl;
                    std::cout << "DONE 0 0 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
                    continue;
                }
                if (mk_req.is_inline) {
                    if (!mk_req.page_path.empty()) {
                        std::cout << "ERR mongrel_kv:invalid_request: specify only one of mongrel_kv_path or mongrel_kv_b64"
                                  << std::endl;
                        std::cout << "DONE 0 0 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
                        continue;
                    }
                    std::string b64_err;
                    if (!tintero::mongrelkv::base64_decode(
                            mk_inline_b64, engine.mk_policy.max_inline_bytes, mk_req.inline_bytes, b64_err)) {
                        std::cout << "ERR mongrel_kv:invalid_request: " << b64_err << std::endl;
                        std::cout << "DONE 0 0 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
                        continue;
                    }
                }
            }
#endif
            if (tokens.empty()) {
                std::cout << "ERR unsupported Glimmer generation options" << std::endl;
                continue;
            }
            std::replace(tokens.begin(), tokens.end(), ',', ' ');
            line = std::to_string(length) + " 0 " + tokens;
        }
        std::istringstream input(line);
        int limit, benchmark;
        if (!(input >> limit >> benchmark) || limit < 1 || limit >= context)
            throw std::runtime_error("invalid request");
        int prefix = 0;
        if (benchmark == 2 && (!(input >> prefix) || prefix < 0 || prefix >= context - limit))
            throw std::runtime_error("invalid synthetic prefix");
        std::vector<int> ids;
        while (input >> std::ws && !input.eof()) {
            int id;
            if (!(input >> id)) throw std::runtime_error("expected token IDs");
            if (id < 0 || id >= vocab || int(ids.size()) >= context - limit - prefix)
                throw std::runtime_error("invalid prompt");
            ids.push_back(id);
        }
        if (!input.eof() || ids.empty()) throw std::runtime_error("expected token IDs");
#ifdef TINTERO_HAVE_MONGRELKV
        if (has_mongrel_kv) {
            try {
                engine.request_mongrel_kv(mk_req, ids, limit, proposals, dump.is_open() ? &dump : nullptr);
            } catch (const std::exception& e) {
                engine.rollback_mongrel_kv_phase2(/*clear_gpu_cache=*/true);
                std::cout << "ERR mongrel_kv:io_error: " << e.what() << std::endl;
                std::cout << "DONE 0 " << ids.size() << " 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
            } catch (...) {
                engine.rollback_mongrel_kv_phase2(/*clear_gpu_cache=*/true);
                std::cout << "ERR mongrel_kv:io_error: unexpected MongrelKV failure" << std::endl;
                std::cout << "DONE 0 " << ids.size() << " 0 0 cancel 0 0 0 tier=mongrelkv" << std::endl;
            }
            continue;
        }
#endif
        ImageRows images;
        if (!image_path.empty() && !images.read(image_path, ids)) {
            std::cout << "ERR invalid Glimmer image embeddings" << std::endl;
            continue;
        }
#ifdef TINTERO_HAVE_MONGRELKV
        if (!cache_salt.empty()) cache_salt = tintero::mongrelkv::escape_standard_salt(cache_salt);
#else
        if (cache_salt.starts_with("mongrelkv:")) cache_salt = "standard:" + cache_salt;
#endif
        engine.request(ids, limit, benchmark, proposals, dump.is_open() ? &dump : nullptr, prefix, images, cache_salt);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "glimmer: " << e.what() << '\n';
    return 1;
}
