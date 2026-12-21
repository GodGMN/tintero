#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nemo {

struct Limits {
    size_t vram = SIZE_MAX, cache = SIZE_MAX, ram = SIZE_MAX;
    int batch = 128;
};

struct Traffic {
    uint64_t lookups = 0, uploads = 0, bytes = 0;
};

class Engine {
public:
    Engine(const std::string& path, int context, Limits limits = {});
    ~Engine();

    void reset();
    int position() const;
    int capacity() const;
    int batch_size() const;
    size_t cache_bytes() const;
    Traffic traffic() const;
    std::vector<float> forward(std::span<const int> tokens, bool logits = true);
    bool verify_supported() const;
    int verify_max_tokens() const;
    std::vector<float> verify(std::span<const int> tokens);
    void rollback_verify(int keep);
    void save_prefix();
    void restore_prefix();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nemo
