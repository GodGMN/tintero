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
    bool mtp = false;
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
    std::vector<float> forward(std::span<const int> tokens, bool logits = true,
                               std::span<float> states = {});
    // One target pass for the anchor and one draft. Reject restores the
    // recurrent state after the anchor without touching the prompt checkpoint.
    std::vector<float> verify(int anchor, int draft, std::span<float> states);
    void reject_draft();
    void save_prefix();
    void restore_prefix();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nemo
