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

    // Host copies of a prefix. Rows of all attention layers for tokens [from, to), one layer after
    // another, and the recurrent state now or at the last save_prefix. Rows only move data: the
    // position changes with write_state, once the rows before it are in place.
    size_t state_bytes() const;
    std::string arithmetic() const;    // the active code paths that can round differently
    size_t row_bytes() const;    // of one token, in all layers
    size_t row_layers() const;
    void read_state(std::span<uint8_t> dst, bool checkpoint) const;
    void write_state(std::span<const uint8_t> src, size_t position);
    void read_rows(size_t from, size_t to, uint8_t* dst) const;
    void write_rows(size_t from, size_t to, const uint8_t* src);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nemo
