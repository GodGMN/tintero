#include "kernels.cuh"
#include "mma.cuh"
#include "rdna4_attention.cuh"
#include "../hip_wmma_probe.cuh"

#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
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

    Model(const strata::GgufFile& file, bool draft, int context)
        : placement(placement_for(file, draft)), layout(file, draft, context, placement),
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
        // Repack one chunk at a time so the output head needs no second full copy.
        const size_t scratch = size_t(width) * (assistant ? taps * width : ffn) / 256 * 144;
        Buffer<PackedTile> tmp(scratch / sizeof(PackedTile));
        auto convert = [&](Matrix m) {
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

struct ImageRows {
    static constexpr int patch = 200092;
    struct Span { int pos, count; size_t offset; };
    std::vector<Span> spans;
    std::vector<float> data;

    bool read(const std::string& path, const std::vector<int>& prompt) {
        std::ifstream file(path, std::ios::binary);
        if (!file) return false;
        for (int i = 0; i < int(prompt.size()); ++i) {
            if (prompt[i] != patch) continue;
            int32_t h[5];
            if (!file.read(reinterpret_cast<char*>(h), sizeof(h)) || h[0] != 0x31455653 ||
                h[1] <= 0 || h[1] > int(prompt.size()) - i || h[4] != width ||
                h[2] <= 0 || h[3] <= 0 || int64_t(h[2]) * h[3] != h[1]) return false;
            const int n = h[1];
            for (int j = 0; j < n; ++j) if (prompt[i + j] != patch) return false;
            const size_t offset = data.size(), count = size_t(n) * width;
            spans.push_back({i, n, offset});
            data.resize(offset + count);
            if (!file.read(reinterpret_cast<char*>(data.data() + offset), count * sizeof(float))) return false;
            i += n - 1;
        }
        return !spans.empty() && file.peek() == EOF;
    }

    void apply(float* x, int pos, int n, cudaStream_t stream) const {
        for (const auto& span : spans) {
            const int start = std::max(pos, span.pos), end = std::min(pos + n, span.pos + span.count);
            if (end <= start) continue;
            check(cudaMemcpyAsync(x + (start - pos) * width, data.data() + span.offset + (start - span.pos) * width,
                                  size_t(end - start) * width * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
    }
};

struct Engine {
    Model target;
    const int capacity;
    bool tensor_cores = false;
    bool rdna4 = false;
    std::unique_ptr<Model> draft;
    Buffer<int> ids{prefill}, winners{batch};
    Buffer<Transitions> lattice{1};
    Buffer<Paths> paths{1};
    CacheMap map;
    Buffer<float> x{prefill * width}, norm{prefill * width}, tmp{prefill * width}, conv{prefill * width};
    Buffer<float> q{prefill * queries}, k{prefill * 1024}, v{prefill * 1024}, gate{prefill * queries},
        attention{prefill * queries};
    Buffer<float> up{prefill * ffn}, act{prefill * ffn}, logits{batch * vocab}, features{prefill * taps * width};
    Buffer<float> dynamic{batch * 4 * width / group}, hidden{batch * rank};
    Buffer<int8_t> quant{prefill * taps * width};
    Buffer<float2> packed_scales{prefill * taps * width / 32};
    Buffer<half2> scales{batch * taps * width / 32};
    // The Wave32 shortlist merges groups of 16 tiles into a second buffer.
    // Each group writes 20 keys, including the final partial group.
    static constexpr int vocab_tiles = (vocab + qwen4::top_tile - 1) / qwen4::top_tile;
    Buffer<uint64_t> keys{batch * vocab_tiles * qwen4::shortlist};
    Buffer<uint64_t> reduced{batch * ((vocab_tiles + 15) / 16) * qwen4::shortlist};
    Buffer<qwen4::RankedLogit> top{batch * qwen4::shortlist};

    Engine(const char* path, int context, const char* assistant)
        : target(strata::GgufFile(path), false, context), capacity(context) {
        for (int i = 0; i < layers; ++i) {
            map.offsets[i] = target.layout.blocks[i].cache;
            map.capacities[i] = target.layout.blocks[i].capacity;
        }
        tensor_cores = packed_path_supported() && !std::getenv("TINTERO_GLIMMER_DP4A");
#ifdef STRATA_USE_HIP
        if (tensor_cores || local_flash || global_flash) {
            int device;
            cudaDeviceProp prop{};
            check(cudaGetDevice(&device));
            check(cudaGetDeviceProperties(&prop, device));
            rdna4 = std::string(prop.gcnArchName).starts_with("gfx1201");
            if (rdna4 && (local_flash || (context > 1024 && global_flash)))
                partial = std::make_unique<Buffer<float>>(prefill * 32 * std::max(32, global_splits(context, prefill)) *
                                                          partial_stride);
        }
#endif
        if (tensor_cores) target.pack(false);
        if (assistant) draft = std::make_unique<Model>(strata::GgufFile(assistant), true, context);
        if (draft && tensor_cores) draft->pack(true);
        check(cudaMemset(lattice.p, 0, sizeof(Transitions)));
        check(cudaMemset(quant.p, 0, prefill * taps * width));
        check(cudaMemset(packed_scales.p, 0, prefill * taps * width / 32 * sizeof(float2)));
        check(cudaMemset(scales.p, 0, batch * taps * width / 32 * sizeof(half2)));
    }

    struct Product {
        Matrix m;
        float* output;
    };

    cudaStream_t stream = nullptr;
    const int* position = nullptr;
#ifdef STRATA_USE_HIP
    static bool enabled(const char* key) {
        const auto* value = std::getenv(key);
        return value && std::string(value) == "1";
    }

    const bool local_flash = enabled("TINTERO_GLIMMER_LOCAL_FLASH");
    const bool global_flash = enabled("TINTERO_GLIMMER_FLASH");
    const bool adaptive = enabled("TINTERO_GLIMMER_ADAPTIVE");
    const bool feedback = enabled("TINTERO_GLIMMER_FEEDBACK");

    // Round up to stable launch shapes for graph replay. For a fixed context
    // allow up to 4096 tiles for short prompts with a partial final chunk.
    int global_splits(int pos, int n) const {
        if (!global_flash || pos < 1024) return 0;
        int splits = 16;
        while (splits < max_splits && (splits * n < 2048 || splits * 512 < pos)) splits *= 2;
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

    void project(const Model& model, const float* input, int n, std::initializer_list<Product> products,
                 const float* swiglu_up = nullptr) {
        if (products.size() == 0 || products.size() > 4) throw std::logic_error("invalid projection group");
        const int cols = products.begin()->m.cols;
        const int blocks = n * cols / 32;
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

    void project_attention(Model& model, const Layer& l, const float* input, int pos, int n,
                           const Paths* tree = nullptr, bool only_kv = false) {
        if (only_kv)
            project(model, input, n, {{l.k, k.p}, {l.v, v.p}});
        else if (&model == &target)
            project(model, input, n, {{l.k, k.p}, {l.v, v.p}, {l.q, q.p}, {l.attn_gate, gate.p}});
        else
            project(model, input, n, {{l.k, k.p}, {l.v, v.p}, {l.q, q.p}});
        norm_rope<<<dim3(l.k.rows / head, n), head / 2, 0, stream>>>(k.p, model.get(l.k_norm), pos, l.local,
                                                                     &model != &target, model.cache.p + l.cache,
                                                                     l.capacity, v.p, tree, position);
    }

    void inject(int pos, int n) {
        const auto& layout = draft->layout;
        linear(*draft, layout.fc, features.p, tmp.p, n);
        rms<<<n, 256, 0, stream>>>(tmp.p, draft->get(layout.enc_norm), norm.p, epsilon);
        for (const auto& layer : layout.blocks) project_attention(*draft, layer, norm.p, pos, n, nullptr, true);
    }

    void bf16(Matrix m, const float* input, float* out, int n) {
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

    void forward(Model& model, int pos, int n, int outputs, const Paths* tree = nullptr,
                 const ImageRows* images = nullptr) {
        const bool proposing = &model != &target;
        embed<<<dim3(width / 256, n), 256, 0, stream>>>(target.get<uint8_t>(target.layout.embedding), ids.p, x.p);
        if (images) images->apply(x.p, pos, n, stream);
        if (!proposing) rms<<<n, 256, 0, stream>>>(x.p, nullptr, x.p, epsilon);
        int tap = 0, i = 0;
        for (const Layer& l : model.layout.blocks) {
            if (!proposing && draft && tap < taps && i == tap_layers[tap]) {
                check(cudaMemcpy2DAsync(features.p + tap * width, taps * width * sizeof(float), x.p,
                                        width * sizeof(float), width * sizeof(float), n, cudaMemcpyDeviceToDevice,
                                        stream));
                ++tap;
            }
            ++i;
            auto pre = [&](Matrix weight, Matrix proj, Matrix base) {
                rms<<<n, 256, 0, stream>>>(x.p, model.get(weight), norm.p, epsilon);
                if (!proposing) return norm.p;
                bf16(proj, norm.p, dynamic.p, n);
                convolve<<<dim3(width / 256, n), 256, 0, stream>>>(norm.p, dynamic.p, model.get(base), 0, conv.p,
                                                                   nullptr);
                return conv.p;
            };
            auto post = [&](Matrix weight, Matrix base) {
                if (proposing)
                    convolve<<<dim3(width / 256, n), 256, 0, stream>>>(tmp.p, dynamic.p, model.get(base), 1, x.p, x.p);
                else rms<<<n, 256, 0, stream>>>(tmp.p, model.get(weight), x.p, 1e-8f, x.p);
            };
            const float* input = pre(l.attn_norm, l.attn_conv, l.attn_base);
            project_attention(model, l, input, pos, n, tree);
            norm_rope<<<dim3(queries / head, n), head / 2, 0, stream>>>(q.p, model.get(l.q_norm), pos, l.local,
                                                                        proposing, nullptr, 0, nullptr, tree, position);
#ifdef STRATA_USE_HIP
            // The local ring has at most 2048 entries. Its split count stays
            // independent of the total context and the global graph buckets.
            const int splits = l.local ? (local_flash && !proposing && n > batch ? 16 : 0) : global_splits(pos, n);
            if (partial && splits) {
                auto launch = [&]<bool Local, bool StageKeys = false>() {
                    attention_tiles<Local, StageKeys><<<dim3(2, n, splits), 32, 0, stream>>>(
                        q.p, model.cache.p + l.cache, partial->p, pos, l.capacity, tree, position);
                };
                if (l.local) launch.operator()<true>();
                else if (tree) launch.operator()<false, true>();
                else launch.operator()<false>();
                merge_tiles<<<32 * n, head, 0, stream>>>(partial->p, gate.p, attention.p, splits);
            } else if (rdna4 && l.local && n > 1 && n <= batch) {
                attend<2><<<dim3(queries / head / 2, n), dim3(32, 8), 0, stream>>>(
                    q.p, model.cache.p + l.cache, proposing ? nullptr : gate.p, attention.p, pos, l.capacity, l.k.rows,
                    true, proposing, tree, position);
            } else
#endif
                attend<<<dim3(queries / head, n), dim3(32, 8), 0, stream>>>(
                    q.p, model.cache.p + l.cache, proposing ? nullptr : gate.p, attention.p, pos, l.capacity, l.k.rows,
                    l.local, proposing, tree, position);
            linear(model, l.out, attention.p, tmp.p, n);
            post(l.post_attn, l.attn_base);
            input = pre(l.ffn_norm, l.ffn_conv, l.ffn_base);
#ifdef STRATA_USE_HIP
            if (rdna4 && tensor_cores && n <= batch) {
                if (n == 1) small_ffn<1>(model, l, input, n);
                else if (n <= 8) small_ffn<8>(model, l, input, n);
                else small_ffn<16>(model, l, input, n);
                post(l.post_ffn, l.ffn_base);
                continue;
            }
#endif
            project(model, input, n, {{l.gate, act.p}, {l.up, up.p}});
            if (rdna4 && tensor_cores) {
                // Consume gate and up directly while packing the down projection.
                project(model, act.p, n, {{l.down, tmp.p}}, up.p);
            } else {
                swiglu<<<n * ffn / 256, 256, 0, stream>>>(act.p, up.p);
                linear(model, l.down, act.p, tmp.p, n);
            }
            post(l.post_ffn, l.ffn_base);
        }
        check(cudaGetLastError());
        if (!outputs) return;
        rms<<<outputs, 256, 0, stream>>>(x.p + (n - outputs) * width, model.get(model.layout.norm), norm.p, epsilon);
        linear(target, target.layout.output, norm.p, logits.p, outputs);
        using namespace qwen4;
        if (proposing) {
            select_top20(logits.p, outputs, vocab, keys.p, reduced.p, top.p, nullptr, rdna4);
        } else {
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
        }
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

    // A single resident prompt. Decode appends to global KV, but overwrites
    // the local rings (including DFlash), so keep just those rings on device.
    struct PromptCache {
        std::vector<float> image_data;
        std::vector<int> ids;
        int first = -1;
        int earliest = 0;
        std::unique_ptr<Buffer<half>> rings;

        int match(const std::vector<int>& prompt, int chunk) const {
            auto mismatch = std::mismatch(ids.begin(), ids.end(), prompt.begin(), prompt.end());
            const int common = int(mismatch.first - ids.begin());
            if (first >= 0 && common == int(prompt.size()) && common == int(ids.size())) return common;
            // Keep the same prefill shapes and absolute positions as a cold run.
            // A shorter prompt needs its final block to produce a new prediction.
            const int aligned = std::min(common, int(prompt.size()) - 1) / chunk * chunk;
            return earliest <= std::max(0, aligned + 1 - window) ? aligned : 0;
        }

        bool prepare(Model& target, Model* draft) {
            if (!rings) {
                size_t count = 0;
                for (auto* model : {&target, draft})
                    if (model)
                        for (const auto& layer : model->layout.blocks)
                            if (layer.local) count += size_t(2) * layer.capacity * layer.k.rows;
                rings = std::make_unique<Buffer<half>>(count, true);
            }
            return rings->p != nullptr;
        }

        void transfer(Model& target, Model* draft, bool restore) {
            half* snapshot = rings->p;
            for (auto* model : {&target, draft}) {
                if (!model) continue;
                for (const auto& layer : model->layout.blocks) {
                    if (!layer.local) continue;
                    half* live = model->cache.p + layer.cache;
                    const size_t count = size_t(2) * layer.capacity * layer.k.rows;
                    check(cudaMemcpyAsync(restore ? live : snapshot, restore ? snapshot : live,
                                          count * sizeof(half), cudaMemcpyDeviceToDevice));
                    snapshot += count;
                }
            }
        }
    } saved;
    bool serving = false;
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

    void request(const std::vector<int>& prompt, int limit, bool benchmark, int proposals, std::ostream* dump,
                 int prefix, ImageRows& images) {
        using Clock = std::chrono::steady_clock;
        // Benchmark mode only. Measure a tail at a given position without
        // counting initialization or pretending the prefix was inferred.
        if (prefix) {
            check(cudaMemset(target.cache.p, 0, target.layout.cache_size * sizeof(half)));
            if (draft) check(cudaMemset(draft->cache.p, 0, draft->layout.cache_size * sizeof(half)));
            check(cudaDeviceSynchronize());
        }
        const auto begin = Clock::now();
        const bool cache = serving && !dump && reuse_enabled() && saved.prepare(target, draft.get());
        const int chunk = tensor_cores ? prefill : batch;
        // Identical patch IDs can refer to completely different pictures.
        if (cache && saved.image_data != images.data) {
            saved.ids.clear();
            saved.first = -1;
        }
        const int reused = cache ? saved.match(prompt, chunk) : 0;
        const bool repeat = reused == int(prompt.size());
        if (reused) {
            saved.transfer(target, draft.get(), true);
            if (repeat) check(cudaStreamSynchronize(nullptr));
        }
        auto checkpoint = [&](int length) {
            saved.transfer(target, draft.get(), false);
            // Shortening a prompt cannot recover slots already evicted by
            // an earlier, longer prompt. Carry this bound across rewinds.
            saved.earliest = std::max(reused ? saved.earliest : 0, length - (window + prefill));
            saved.ids.assign(prompt.begin(), prompt.begin() + length);
            saved.first = -1;
            saved.image_data = std::move(images.data);
        };
        int pos = prefix + reused;
        const int end_prompt = prefix + int(prompt.size());
        while (pos < end_prompt) {
            if (stopped()) {
                // All earlier chunks are complete on the default stream.
                // Save them before the next request can overwrite global KV.
                if (cache && pos > reused) checkpoint(pos);
                std::cout << "DONE 0 " << prompt.size() << " 0 0 cancel 0 0 " << reused << std::endl;
                return;
            }
            int n = std::min(chunk, end_prompt - pos);
            check(cudaMemcpy(ids.p, prompt.data() + (pos - prefix), n * sizeof(int), cudaMemcpyHostToDevice));
            const bool last = pos + n == end_prompt;
            if (images.spans.empty()) run_target(pos, n, last, nullptr, !last);
            else forward(target, pos, n, last, nullptr, &images);
            if (draft) inject(pos, n);
            pos += n;
        }
        if (cache && !repeat) checkpoint(pos);
        auto tokens = repeat ? std::vector<int>{saved.first} : predict(1);
        if (cache && !repeat) saved.first = tokens.front();
        if (serving) std::cout << "T " << tokens.front() << std::endl;
        if (dump) {
            std::vector<float> values(vocab);
            check(cudaMemcpy(values.data(), logits.p, vocab * sizeof(float), cudaMemcpyDeviceToHost));
            dump->write(reinterpret_cast<const char*>(values.data()), vocab * sizeof(float));
            if (!*dump) throw std::runtime_error("logit dump failed");
        }
        const auto ready = Clock::now();
        int offered = 0, accepted = 0;
        int exploration_rounds = 0, penalty_rounds = 0;
        VerificationFeedback history;
#ifdef STRATA_USE_HIP
        const bool use_feedback = feedback && rdna4 && global_flash;
        const bool use_context = (adaptive || feedback) && rdna4 && global_flash && partial;
#else
        constexpr bool use_feedback = false;
        constexpr bool use_context = false;
#endif
        auto done = [&] {
            return int(tokens.size()) >= limit || (!benchmark && (tokens.back() == eos || tokens.back() == eot));
        };
        while (!done() && !stopped()) {
            int block[batch];
            std::fill_n(block, batch, mask_token);
            block[0] = tokens.back();
            const int remaining = limit - int(tokens.size());
            int n = verification_size(proposals, remaining, capacity - pos);
            check(cudaMemcpy(ids.p, block, batch * sizeof(int), cudaMemcpyHostToDevice));
            Tree tree;
            if (n > 1) {
                // The non-causal draft sees all 15 masks even when the
                // verifier has fewer slots. Its local rings have prefill
                // slots of slack, and only committed positions survive.
                forward(*draft, pos, batch, batch);
                const auto& d = draft->layout;
                bf16(d.selector, norm.p, hidden.p, batch);
                score_transitions<<<dim3(n - 1, candidates), dim3(32, candidates)>>>(
                    top.p, hidden.p, draft->get<__nv_bfloat16>(d.predecessor), draft->get<__nv_bfloat16>(d.successor),
                    block[0], lattice.p);
                Transitions scores;
                check(cudaMemcpy(&scores, lattice.p, sizeof(scores), cudaMemcpyDeviceToHost));
                // Without feedback the history stays neutral for the entire request.
                const float cost = use_context ? history.cost(pos) : 0.f;
                const float temperature = history.temperature(pos);
                if (use_feedback && benchmark) {
                    exploration_rounds += temperature > 1.3f;
                    penalty_rounds += cost > verification_cost(pos);
                }
                n = tree.build(scores, block[0], n, remaining - 1, cost, temperature);
                check(cudaMemcpy(ids.p, tree.ids, n * sizeof(int), cudaMemcpyHostToDevice));
                check(cudaMemcpy(paths.p, &tree.paths, sizeof(Paths), cudaMemcpyHostToDevice));
            }
            run_target(pos, n, n, n > 1 ? paths.p : nullptr, n == 1 + proposals);
            auto predictions = predict(n);
            offered += n - 1;
            int committed = 0, node = 0;
            while (true) {
                const int id = predictions[node];
                tokens.push_back(id);
                if (serving) std::cout << "T " << id << std::endl;
                ++committed;
                const int next = tree.child(node, id, n);
                if (next < 0) break;
                ++accepted;
                if (done()) break;
                node = next;
            }
            if (draft && !done()) {
                if (use_feedback) history.observe(node, n - 1, committed - 1);
                if (node != committed - 1)
                    commit_path<<<layers + taps * width / 256, 256>>>(paths.p, node, pos, map, target.cache.p,
                                                                      features.p);
                inject(pos, committed);
            }
            pos += committed;
        }
        const auto end = Clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(ready - begin).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(end - ready).count();
        if (serving) {
            std::cout << "DONE " << tokens.size() << ' ' << prompt.size() << ' ' << prompt_ms << ' ' << decode_ms << ' '
                      << (!done()                                        ? "cancel"
                          : tokens.back() == eos || tokens.back() == eot ? "stop"
                                                                         : "length")
                      << ' ' << accepted << ' ' << offered << ' ' << reused << std::endl;
            return;
        }
        std::cout << '{';
        if (prefix) std::cout << "\"zero_prefix\":" << prefix << ',';
        if (use_feedback && draft && benchmark)
            std::cout << "\"exploration_rounds\":" << exploration_rounds << ",\"penalty_rounds\":" << penalty_rounds
                      << ',';
        std::cout << "\"tokens\":[";
        for (size_t j = 0; j < tokens.size(); ++j) std::cout << (j ? "," : "") << tokens[j];
        std::cout << "],\"prompt_ms\":" << prompt_ms << ",\"decode_ms\":" << decode_ms
                  << ",\"decode_tokens\":" << tokens.size() - 1 << ",\"accepted\":" << accepted
                  << ",\"offered\":" << offered << "}" << std::endl;
    }
};

} // namespace glimmer

int main(int argc, char** argv) try {
    using namespace glimmer;
    if (argc == 2 && std::string(argv[1]) == "--wmma-probe") {
        return tintero::hip_wmma::run_cli_probe(0);
    }
    const bool serving = argc > 1 && std::string(argv[1]) == "--serve";
    if (serving) {
        --argc;
        ++argv;
    }
    if (argc != 3 && argc != 5) throw std::runtime_error("usage: tintero-glimmer MODEL CONTEXT [DRAFT WIDTH]");
    const int context = std::stoi(argv[2]), proposals = argc == 5 ? std::stoi(argv[4]) : 0;
    if (context < 1 || context > 1048576 || (argc == 5 && proposals < 1) || proposals >= batch)
        throw std::runtime_error("invalid context or draft width");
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
    Engine engine(argv[1], context, argc == 5 ? argv[3] : nullptr);
    engine.serving = serving;
    if (serving) {
        std::cout << "READY " << context;
#ifndef _WIN32
        std::cout << " stop";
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
                if (field.find('=') != std::string::npos) {
                    tokens.clear();
                    break;
                }
                if (op == "GENI" && image_path.empty()) image_path = field;
                else tokens = field;
            }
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
        ImageRows images;
        if (!image_path.empty() && !images.read(image_path, ids)) {
            std::cout << "ERR invalid Glimmer image embeddings" << std::endl;
            continue;
        }
        engine.request(ids, limit, benchmark, proposals, dump.is_open() ? &dump : nullptr, prefix, images);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "glimmer: " << e.what() << '\n';
    return 1;
}
