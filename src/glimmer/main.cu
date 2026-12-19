#include "kernels.cuh"
#include "mma.cuh"

#include <chrono>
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

template <class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t size) { check(cudaMalloc(&p, size * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

struct Model {
    Layout layout;
    Buffer<uint8_t> weights;
    Buffer<half> cache;

    Model(const strata::GgufFile& file, bool draft, int context)
        : layout(file, draft, context), weights(file.file_size() - file.data_start()), cache(layout.cache_size) {
        const size_t bytes = file.file_size() - file.data_start();
        const auto& first = *file.find("output_norm.weight");
        const auto* start = file.tensor_data(first) - first.offset;
        check(cudaMemcpy(weights.p, start, bytes, cudaMemcpyHostToDevice));
    }

    template <class T = float> const T* get(Matrix m) const { return reinterpret_cast<const T*>(weights.p + m.offset); }
};

struct Engine {
    Model target;
    bool tensor_cores = false;
    std::unique_ptr<Model> draft;
    Buffer<int> ids{batch};
    Buffer<float> x{batch * width}, norm{batch * width}, tmp{batch * width}, conv{batch * width};
    Buffer<float> q{batch * queries}, k{batch * 1024}, v{batch * 1024}, gate{batch * queries},
        attention{batch * queries};
    Buffer<float> up{batch * ffn}, act{batch * ffn}, logits{batch * vocab}, features{batch * taps * width};
    Buffer<float> dynamic{batch * 4 * width / group}, hidden{batch * rank};
    Buffer<int8_t> quant{batch * taps * width};
    Buffer<half2> scales{batch * taps * width / 32};
    Buffer<uint64_t> keys{batch * 4096}, reduced{batch * 128};
    Buffer<qwen4::RankedLogit> top{batch * qwen4::shortlist};

    Engine(const char* path, int context, const char* assistant) : target(strata::GgufFile(path), false, context) {
        cudaFuncAttributes kernel{};
        check(cudaFuncGetAttributes(&kernel, projection<8>));
        tensor_cores = kernel.ptxVersion >= 80 && !std::getenv("TINTERO_GLIMMER_DP4A");
        if (assistant) draft = std::make_unique<Model>(strata::GgufFile(assistant), true, context);
    }

    void linear(const Model& model, Matrix m, const float* input, float* output, int n) {
        using namespace tintero::q4k;
        const int blocks = n * m.cols / 32;
        quantize_to_q8_1_kernel<float><<<(blocks + 3) / 4, dim3(32, 4)>>>(input, quant.p, scales.p, blocks);
        auto multiply = [&]<int N>() {
            if (n < N) {
                check(cudaMemsetAsync(quant.p + n * m.cols, 0, (N - n) * m.cols));
                check(cudaMemsetAsync(scales.p + blocks, 0, (N - n) * m.cols / 32 * sizeof(half2)));
            }
            if constexpr (N >= 8) {
                if (tensor_cores) {
                    projection<N><<<m.rows / 16, dim3(32, 4)>>>(model.get<uint8_t>(m), quant.p, scales.p, output,
                                                                m.cols, m.rows);
                    return;
                }
            }
            gemv_q4k_q8_1_multi_rows_kernel<N><<<(m.rows + 7) / 8, dim3(32, 8)>>>(
                model.get<uint8_t>(m), m.cols / 256 * 144, quant.p, scales.p, output, m.cols, m.rows);
        };
        if (tensor_cores && n == 1)
            single_projection<<<m.rows / 8, dim3(32, 8)>>>(model.get<uint8_t>(m), quant.p, scales.p, output, m.cols);
        else if (n == 1)
            multiply.operator()<1>();
        else if (n <= 4 && !tensor_cores)
            multiply.operator()<4>();
        else if (n <= 8)
            multiply.operator()<8>();
        else
            multiply.operator()<16>();
    }

    void write_kv(Model& model, const Layer& l, const float* input, int pos, int n) {
        linear(model, l.k, input, k.p, n);
        linear(model, l.v, input, v.p, n);
        norm_rope<<<dim3(l.k.rows / head, n), head / 2>>>(k.p, model.get(l.k_norm), pos, l.local, &model != &target,
                                                          model.cache.p + l.cache, l.capacity, v.p);
    }

    void inject(int pos, int n) {
        const auto& layout = draft->layout;
        linear(*draft, layout.fc, features.p, tmp.p, n);
        rms<<<n, 256>>>(tmp.p, draft->get(layout.enc_norm), norm.p, epsilon);
        for (const auto& layer : layout.blocks) write_kv(*draft, layer, norm.p, pos, n);
    }

    void bf16(Matrix m, const float* input, float* out, int n) {
        project_bf16<<<dim3(m.rows / 8, n), dim3(32, 8)>>>(draft->get<__nv_bfloat16>(m), input, out, m.rows);
    }

    void forward(Model& model, int pos, int n, int outputs) {
        const bool proposing = &model != &target;
        embed<<<dim3(width / 256, n), 256>>>(target.get<uint8_t>(target.layout.embedding), ids.p, x.p);
        if (!proposing) rms<<<n, 256>>>(x.p, nullptr, x.p, epsilon);
        int tap = 0, i = 0;
        for (const Layer& l : model.layout.blocks) {
            if (!proposing && draft && tap < taps && i == tap_layers[tap]) {
                check(cudaMemcpy2DAsync(features.p + tap * width, taps * width * sizeof(float), x.p,
                                        width * sizeof(float), width * sizeof(float), n, cudaMemcpyDeviceToDevice));
                ++tap;
            }
            ++i;
            auto pre = [&](Matrix weight, Matrix proj, Matrix base) {
                rms<<<n, 256>>>(x.p, model.get(weight), norm.p, epsilon);
                if (!proposing) return norm.p;
                bf16(proj, norm.p, dynamic.p, n);
                convolve<<<dim3(width / 256, n), 256>>>(norm.p, dynamic.p, model.get(base), 0, conv.p, nullptr);
                return conv.p;
            };
            auto post = [&](Matrix weight, Matrix base) {
                if (proposing)
                    convolve<<<dim3(width / 256, n), 256>>>(tmp.p, dynamic.p, model.get(base), 1, x.p, x.p);
                else
                    rms<<<n, 256>>>(tmp.p, model.get(weight), x.p, 1e-8f, x.p);
            };
            const float* input = pre(l.attn_norm, l.attn_conv, l.attn_base);
            write_kv(model, l, input, pos, n);
            linear(model, l.q, input, q.p, n);
            norm_rope<<<dim3(queries / head, n), head / 2>>>(q.p, model.get(l.q_norm), pos, l.local, proposing, nullptr,
                                                             0, nullptr);
            if (!proposing) linear(model, l.attn_gate, input, gate.p, n);
            attend<<<dim3(queries / head, n), dim3(32, 8)>>>(q.p, model.cache.p + l.cache, proposing ? nullptr : gate.p,
                                                             attention.p, pos, l.capacity, l.k.rows, l.local,
                                                             proposing);
            linear(model, l.out, attention.p, tmp.p, n);
            post(l.post_attn, l.attn_base);
            input = pre(l.ffn_norm, l.ffn_conv, l.ffn_base);
            linear(model, l.gate, input, act.p, n);
            linear(model, l.up, input, up.p, n);
            swiglu<<<n * ffn / 256, 256>>>(act.p, up.p);
            linear(model, l.down, act.p, tmp.p, n);
            post(l.post_ffn, l.ffn_base);
        }
        check(cudaGetLastError());
        if (!outputs) return;
        rms<<<outputs, 256>>>(x.p + (n - outputs) * width, model.get(model.layout.norm), norm.p, epsilon);
        linear(target, target.layout.output, norm.p, logits.p, outputs);
        if (!proposing)
            softcap<<<(outputs * vocab + 255) / 256, 256>>>(logits.p, target.layout.scale, target.layout.cap,
                                                            outputs * vocab);

        using namespace qwen4;
        constexpr int tiles = (vocab + top_tile - 1) / top_tile;
        constexpr int groups = (tiles * shortlist + top_tile - 1) / top_tile;
        reduce_top20<true><<<dim3(tiles, outputs), 128>>>(logits.p, nullptr, vocab, keys.p);
        reduce_top20<false><<<dim3(groups, outputs), 128>>>(nullptr, keys.p, tiles * shortlist, reduced.p);
        reduce_top20<false><<<dim3(1, outputs), 128>>>(nullptr, reduced.p, groups * shortlist, keys.p);
        gather_top20<<<outputs, shortlist>>>(logits.p, vocab, keys.p, top.p);
        check(cudaGetLastError());
    }

    std::vector<int> predict(int n) {
        std::vector<qwen4::RankedLogit> result(n * qwen4::shortlist);
        check(cudaMemcpy(result.data(), top.p, result.size() * sizeof(result[0]), cudaMemcpyDeviceToHost));
        std::vector<int> tokens;
        for (int i = 0; i < n; ++i) {
            int id = result[i * qwen4::shortlist].id;
            if (id < 0) throw std::runtime_error("non-finite logits");
            tokens.push_back(id);
        }
        return tokens;
    }

    bool serving = false;
    bool stopped() const {
#ifndef _WIN32
        if (serving) {
            pollfd input{0, POLLIN, 0};
            return poll(&input, 1, 0) > 0;
        }
#endif
        return false;
    }

    void request(const std::vector<int>& prompt, int limit, bool benchmark, int proposals, std::ostream* dump) {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        int pos = 0;
        while (pos < int(prompt.size())) {
            if (stopped()) {
                std::cout << "DONE 0 " << prompt.size() << " 0 0 cancel 0 0 0" << std::endl;
                return;
            }
            int n = std::min(batch, int(prompt.size()) - pos);
            check(cudaMemcpy(ids.p, prompt.data() + pos, n * sizeof(int), cudaMemcpyHostToDevice));
            forward(target, pos, n, pos + n == int(prompt.size()));
            if (draft) inject(pos, n);
            pos += n;
        }
        auto tokens = predict(1);
        if (serving) std::cout << "T " << tokens.front() << std::endl;
        if (dump) {
            std::vector<float> values(vocab);
            check(cudaMemcpy(values.data(), logits.p, vocab * sizeof(float), cudaMemcpyDeviceToHost));
            dump->write(reinterpret_cast<const char*>(values.data()), vocab * sizeof(float));
            if (!*dump) throw std::runtime_error("logit dump failed");
        }
        const auto ready = Clock::now();
        int offered = 0, accepted = 0;
        auto done = [&] {
            return int(tokens.size()) >= limit || (!benchmark && (tokens.back() == eos || tokens.back() == eot));
        };
        while (!done() && !stopped()) {
            int block[batch];
            std::fill_n(block, batch, mask_token);
            block[0] = tokens.back();
            int n = std::min(1 + proposals, limit - int(tokens.size()));
            check(cudaMemcpy(ids.p, block, batch * sizeof(int), cudaMemcpyHostToDevice));
            if (n > 1) {
                forward(*draft, pos, batch, batch);
                const auto& d = draft->layout;
                bf16(d.selector, norm.p, hidden.p, batch);
                select_draft<<<1, dim3(32, 16)>>>(top.p, hidden.p, draft->get<__nv_bfloat16>(d.predecessor),
                                                  draft->get<__nv_bfloat16>(d.successor), ids.p, n);
                check(cudaMemcpy(block, ids.p, n * sizeof(int), cudaMemcpyDeviceToHost));
                for (int j = 1; j < n; ++j)
                    if (block[j] < 0) throw std::runtime_error("non-finite draft logits");
            }
            forward(target, pos, n, n);
            auto predictions = predict(n);
            offered += n - 1;
            int committed = 0;
            for (int j = 0; j < n; ++j) {
                tokens.push_back(predictions[j]);
                if (serving) std::cout << "T " << predictions[j] << std::endl;
                ++committed;
                if (j + 1 == n || predictions[j] != block[j + 1]) break;
                ++accepted;
                if (done()) break;
            }
            if (draft && !done()) inject(pos, committed);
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
                      << ' ' << accepted << ' ' << offered << " 0" << std::endl;
            return;
        }
        std::cout << "{\"tokens\":[";
        for (size_t j = 0; j < tokens.size(); ++j) std::cout << (j ? "," : "") << tokens[j];
        std::cout << "],\"prompt_ms\":" << prompt_ms << ",\"decode_ms\":" << decode_ms
                  << ",\"decode_tokens\":" << tokens.size() - 1 << ",\"accepted\":" << accepted
                  << ",\"offered\":" << offered << "}" << std::endl;
    }
};

} // namespace glimmer

int main(int argc, char** argv) try {
    using namespace glimmer;
    const bool serving = argc > 1 && std::string(argv[1]) == "--serve";
    if (serving) {
        --argc;
        ++argv;
    }
    if (argc != 3 && argc != 5) throw std::runtime_error("usage: tintero-glimmer MODEL CONTEXT [DRAFT WIDTH]");
    const int context = std::stoi(argv[2]), proposals = argc == 5 ? std::stoi(argv[4]) : 0;
    if (context < 1 || context > 1048576 || (argc == 5 && proposals < 1) || proposals >= batch)
        throw std::runtime_error("invalid context or draft width");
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
        if (serving) {
            if (line == "QUIT") break;
            if (line == "STOP") continue;
            std::istringstream request(line);
            std::string op, field, tokens;
            int length;
            if (!(request >> op >> length) || op != "GEN") throw std::runtime_error("expected GEN");
            while (request >> field) {
                if (field == "temperature=0") continue;
                if (field.find('=') != std::string::npos) {
                    tokens.clear();
                    break;
                }
                tokens = field;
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
        std::vector<int> ids;
        while (input >> std::ws && !input.eof()) {
            int id;
            if (!(input >> id)) throw std::runtime_error("expected token IDs");
            if (id < 0 || id >= vocab || int(ids.size()) >= context - limit) throw std::runtime_error("invalid prompt");
            ids.push_back(id);
        }
        if (!input.eof() || ids.empty()) throw std::runtime_error("expected token IDs");
        engine.request(ids, limit, benchmark, proposals, dump.is_open() ? &dump : nullptr);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "glimmer: " << e.what() << '\n';
    return 1;
}
