// Build twice. The reference build links only to llama.cpp, the other only to Tintero.
// Each line of stdin is the prefix length, prefix IDs, and optional forced continuation IDs.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#ifdef NEMO_REFERENCE
#include "llama.h"
#else
#include "../../src/nemochonk/engine.hpp"
#endif

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: logits model.gguf output.f32 < cases.txt\n";
        return 2;
    }
    constexpr int vocab = 262144;
    std::ofstream output(argv[2], std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
#ifdef NEMO_REFERENCE
    if (const char* path = std::getenv("LLAMA_LIB")) ggml_backend_load_all_from_path(path);
    else ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) throw std::runtime_error("CPU backend missing. Set LLAMA_LIB to the llama.cpp library directory");
    llama_model_tensor_buft_override overrides[] = {
        {".*ffn_.*_exps.*", ggml_backend_dev_buffer_type(cpu)}, {nullptr, nullptr}};
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = overrides;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != vocab) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.n_batch = 512;
    cp.n_ubatch = 256;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 2;
    auto batch = llama_batch_ext_init(ctx);
    llama_pos pos = 0;
    auto reset = [&] { pos = 0; llama_memory_clear(llama_get_memory(ctx), true); };
    auto forward = [&](int* ids, int count) {
        while (count > 0) {
            int n = std::min(count, 512);
            llama_batch_ext_clear(batch);
            for (int j = 0; j < n; ++j) {
                int row = llama_batch_ext_add_token(batch, 0, ids[j]);
                if (row < 0 || !llama_batch_ext_set_pos(batch, row, &pos)) throw std::runtime_error("invalid token");
                ++pos;
            }
            llama_batch_ext_set_output_logits(batch, n-1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("reference decode failed");
            ids += n;
            count -= n;
        }
        auto logits = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(logits, logits + vocab);
    };
#else
    nemo::Engine engine(argv[1], 4096);
    auto reset = [&] { engine.reset(); };
    auto forward = [&](int* ids, int count) { return engine.forward({ids, size_t(count)}); };
#endif
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        int prefix, id;
        if (!(input >> prefix) || prefix < 1) return 2;
        std::vector<int> tokens;
        while (input >> id) {
            if (id < 0 || id >= vocab) return 2;
            tokens.push_back(id);
        }
        if (!input.eof() || tokens.size() < size_t(prefix) || tokens.size() > 4096) return 2;
        std::vector<std::vector<float>> rows;
        reset();
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        rows.emplace_back(forward(tokens.data(), prefix));
        auto decoded = Clock::now();
        for (size_t t = prefix; t < tokens.size(); ++t) rows.emplace_back(forward(&tokens[t], 1));
        auto end = Clock::now();
        std::cout << prefix << ' ' << tokens.size()-prefix << ' '
                  << std::chrono::duration<double>(decoded-start).count() << ' '
                  << std::chrono::duration<double>(end-decoded).count() << std::endl;
        for (const auto& row : rows) output.write(reinterpret_cast<const char*>(row.data()), vocab*sizeof(float));
    }
#ifdef NEMO_REFERENCE
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
#endif
}
