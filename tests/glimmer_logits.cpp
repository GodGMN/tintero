// CPU-side driver for the independent llama.cpp CUDA reference.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const auto n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        std::vector<llama_token> ids;
        for (int id; input >> id;) ids.push_back(id);
        if (ids.empty() || ids.size() > cp.n_ctx) return 2;
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t pos = 0; pos < ids.size(); pos += 512) {
            int count = std::min<size_t>(512, ids.size() - pos);
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + pos, count))) return 2;
        }
        if (std::fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n, stdout) != size_t(n)) return 3;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
