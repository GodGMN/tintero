#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nemo {

struct ImageRows;

inline constexpr int hip_verify_rows = 16;
#ifdef STRATA_USE_HIP
inline constexpr int max_chunk = 2048;
#else
inline constexpr int max_chunk = 512;
#endif

struct Limits {
    size_t vram = SIZE_MAX, cache = SIZE_MAX, ram = SIZE_MAX;
    int batch = 128;
    int mtp_steps = 0;
    int suffix_steps = 0;
};

struct Traffic {
    uint64_t lookups = 0, uploads = 0, bytes = 0;
};

class Engine {
public:
    Engine(const std::string& path, int context, Limits limits = {});
    ~Engine();

    void reset();
    std::vector<float> prefill_images(std::span<const int> tokens, bool logits,
                                      std::span<const ImageRows> images);
    int position() const;
    int capacity() const;
    int batch_size() const;
    size_t cache_bytes() const;
    Traffic traffic() const;
#ifdef STRATA_USE_HIP
    std::vector<float> forward(std::span<const int> tokens, bool logits = true,
                               std::span<float> states = {});
    // The sink borrows one chunk of IDs and their preceding target states
    // until it returns. previous carries the last state across prefix reuse.
    using PrefillSink = std::function<void(std::span<const int>, std::span<const float>)>;
    std::vector<float> prefill_mtp(std::span<const int> tokens, std::span<float> previous,
                                   const std::atomic_bool& stop, const PrefillSink& sink);
    // Consume one token and return the first maximum of the unmodified logits.
    int decode_greedy(int token, std::span<float> state = {});
    // Window starts with the last emitted token. Keep the agreed prefix
    // and discard the speculative suffix on the first mismatch.
    std::vector<float> verify(std::span<const int> window, std::span<float> states);
    void verify_greedy(std::span<const int> window, std::span<float> states, std::span<int> winners);
    void reject_draft(int accepted);
#else
    std::vector<float> forward(std::span<const int> tokens, bool logits = true);
    bool verify_supported() const;
    int verify_max_tokens() const;
    std::vector<float> verify(std::span<const int> tokens);
    void rollback_verify(int keep);
#endif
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
