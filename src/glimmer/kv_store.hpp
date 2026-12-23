#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace glimmer {

// Prompt checkpoints in host RAM and on disk, stored as a tree of 128-token blocks.
//
// Glimmer has two kinds of KV. Global layers append rows that never change, so a block is kept
// once however many prompts and checkpoints share it. Local layers and the draft only see the last
// 2,047 positions, so they are kept just for the 16 blocks before a checkpoint. A checkpoint can
// therefore sit anywhere in a prompt at a fixed cost, on top of global rows stored once. With Q8,
// the FP16 tail of the global layers is a second window.
//
// This class knows nothing about the GPU. The engine copies blocks through the callbacks. All
// methods belong to the engine thread. A background thread performs every write and removal.
class CheckpointStore {
public:
    static constexpr int block = 128;
    enum Part { Global, Local, Recent, parts };
    enum class Kind { End, Periodic, Fork };

    struct Shape {
        std::array<size_t, parts> bytes{}; // of one block, zero if the part is unused
        int local = 16;                    // blocks before a checkpoint that need Local
        int recent = 0;                    // and Recent. Those have no Global data yet.
    };
    struct Options {
        size_t ram = 0;                    // bytes, zero keeps checkpoints only on disk
        int interval = 16384;              // tokens between checkpoints of a long prompt, zero for none
    };
    struct Piece {
        Part part;
        int index;                         // the block's position in the prompt
        uint8_t* data;
    };
    // Fill every piece from the live KV. Pieces come grouped by part in ascending order.
    using Capture = std::function<void(std::span<const Piece>)>;
    // Copy one block to the live KV. The data is valid only during the call.
    using Upload = std::function<void(Part, int index, const uint8_t*)>;

    struct Match {
        int length = 0;                    // tokens in the longest usable checkpoint
        int shared = 0;                    // tokens in common with any stored prompt, in whole blocks
        bool ram = false;                  // no disk reads needed
    };

    CheckpointStore(const Shape& shape, const Options& options);
    ~CheckpointStore();

    // Reads TINTERO_PREFIX_PERSIST_DIR, _MIB and _STEP. Returns whether the disk tier is active.
    bool open_disk(const std::vector<std::string>& models, const std::string& layout, int context);

    // Always leaves at least one token to read, so the engine can predict from it.
    Match find(std::span<const int> prompt) const;

    // Load the checkpoint `find` returned. The first `live` tokens of global KV are already on the
    // GPU. On failure the live KV is undefined and the checkpoint is gone, so call find again.
    bool restore(std::span<const int> prompt, int length, int live, const Upload& upload);

    // Positions inside (from, end) worth a checkpoint while reading `prompt`: regular intervals and
    // the point where it leaves a stored prompt. The end needs its own save.
    std::vector<int> plan(std::span<const int> prompt, int from, int shared) const;
    static int end(size_t prompt) { return prompt ? int((prompt - 1) / block * block) : 0; }

    // Checkpoint the first `length` tokens (whole blocks). Copies only what the store lacks.
    void save(std::span<const int> prompt, int length, Kind kind, const Capture& capture);

    // Wait until queued writes are on disk.
    void flush();

    struct Usage {
        size_t ram = 0, disk = 0;
        size_t checkpoints = 0, blocks = 0;
    };
    Usage usage() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace glimmer
