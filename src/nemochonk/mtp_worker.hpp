#pragma once

#include "model.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemo {

struct MtpWeights {
    strata::GgufFile file;
    float route_scale;
    const uint8_t* tensor(std::string name, int format, int cols, int rows = 1, int count = 1) {
        if (name != "output" && name != "token_embd") name = "blk.40." + name;
        if (!name.ends_with(".bias")) name += ".weight";
        auto t = file.find(name);
        size_t elements = size_t(cols) * rows * count;
        size_t size = format == 0 ? elements * 4 : elements / 32 * (format == 8 ? 34 : 17);
        auto available = file.file_size() - file.data_start();
        if (!t || t->type != unsigned(format) || t->offset > available || size > available - t->offset ||
            t->shape.empty() || t->shape.size() > 4)
            throw std::runtime_error("invalid MTP tensor " + name);
        int dims[] = {cols, rows, count, 1};
        for (size_t i = 0; i < 4; ++i)
            if ((i < t->shape.size() ? t->shape[i] : 1) != uint64_t(dims[i]))
                throw std::runtime_error("invalid MTP shape " + name);
        return file.tensor_data(*t);
    }

    explicit MtpWeights(const char* path) : file(path) {
        auto require = [&](std::string key, int value) {
            auto m = file.get("nemochonk." + key);
            if (!m || !m->is_num() || m->num() != value) throw std::runtime_error("invalid MTP " + key);
        };
        auto arch = file.get("general.architecture");
        if (!arch || arch->s != "nemochonk") throw std::runtime_error("expected NemoChonk MTP");
        require("nextn_predict_layers", 1);
        require("block_count", 41);
        require("embedding_length", width);
        require("attention.head_count", 16);
        require("attention.key_length", 256);
        require("attention.value_length", 256);
        require("attention.indexer.head_count", 4);
        require("attention.indexer.key_length", 128);
        require("moe_latent_size", latent);
        require("expert_gating_func", 2);
        require("expert_count", experts);
        require("expert_used_count", selected);
        require("attention.indexer.top_k", index_limit);
        auto bias_space = file.get("nemochonk.router_bias_space");
        auto normalized = file.get("nemochonk.expert_weights_norm");
        if (!bias_space || bias_space->s != "score" || !normalized || !normalized->u)
            throw std::runtime_error("unsupported MTP routing");
        auto scale = file.get("nemochonk.expert_weights_scale");
        if (!scale || !scale->is_num() || !(scale->num() > 0) || !std::isfinite(scale->num()))
            throw std::runtime_error("missing expert scale");
        route_scale = scale->num();
    }
};

template<class Head, int MaxDepth = 3>
int serve_mtp(int argc, char** argv) try {
    constexpr int batch = mtp_batch;
    if (argc != 3) throw std::runtime_error("expected MTP GGUF and context");
    int ctx = std::stoi(argv[2]);
    if (ctx < 1 || ctx > 1048576) throw std::runtime_error("invalid MTP context");
    Head head(argv[1], ctx);
    // Protocol -4 supports a second, asynchronous lookahead reply.
    // Protocol -5 extends only positive (serial) requests to seven drafts.
    static_assert(MaxDepth == 3 || MaxDepth == 7);
    int msg[3], end = 0;
    auto status = [](int code) {
        if (std::fwrite(&code, sizeof(int), 1, stdout) != 1 || std::fflush(stdout))
            throw std::runtime_error("cannot send MTP status");
    };
    status(MaxDepth > 3 ? -5 : -4);
    std::vector<int> ids(batch);
    std::vector<float> states(batch * width);
    while (std::fread(msg, sizeof(msg), 1, stdin) == 1) {
        auto [pos, n, request] = msg;
        if (request < -3 || request > MaxDepth) throw std::runtime_error("invalid MTP depth");
        bool ahead = request < 0;
        int depth = std::abs(request);
        if (n < 1 || n > batch || pos < 0 || pos > end || pos > ctx - n ||
            (ahead ? 2*depth+1 : depth) > ctx - pos - n ||
            std::fread(ids.data(), sizeof(int), n, stdin) != size_t(n) ||
            std::fread(states.data(), sizeof(float) * width, n, stdin) != size_t(n))
            throw std::runtime_error("invalid MTP update");
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= vocab) throw std::runtime_error("invalid MTP id");
        head.update(pos, n, ids.data(), states.data());
        if (depth) head.chain(pos, n, depth, ahead);
        else {
            head.finish();
            status(-1);
        }
        // Later requests replace every speculative KV entry with a target
        // state, starting at or before this boundary.
        end = pos + n;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "NemoChonk MTP: " << e.what() << '\n';
    return 1;
}

} // namespace nemo
