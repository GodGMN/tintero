#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tintero {

// Prompts the engine has read, kept on disk across restarts: one file per conversation. A later
// turn appends only its new KV rows and the recurrent state at their end, so the disk writes grow
// with what is read, not with the length of the conversation. Model-specific state is opaque here:
// the engine says how many bytes each KV piece holds for a number of rows (Pieces) and copies the
// rows and the state a segment needs (Capture).
class PrefixArchive {
public:
    using Bytes = std::vector<uint8_t>;
    // Bytes of each KV piece holding rows [0, position), in snapshot order.
    using Pieces = std::function<std::vector<size_t>(size_t position)>;
    struct Rows {
        Bytes state;  // the recurrent state at `to`, or empty
        Bytes rows;   // rows [from, to) of every piece, back to back
    };
    using Capture = std::function<Rows(size_t from, size_t to, bool state)>;
    // A session keeps this handle only while it retains all rows through length.
    // The archive compares handle identity, never just token IDs or a sample of KV.
    struct Checkpoint { size_t length; };
    using Source = std::shared_ptr<const Checkpoint>;
    // The state at `length`, then every piece's rows [0, length).
    struct Hit {
        size_t length = 0;
        Bytes data;
        Source source;
    };

    PrefixArchive();
    ~PrefixArchive();
    void open(const std::vector<std::string>& shards, const std::string& layout, size_t context,
              size_t state_bytes, bool supported, size_t default_step = 16384);
    explicit operator bool() const { return bool(impl); }

    // The longest saved start of `prompt` past `reused`, shorter than the prompt.
    Hit load(const std::vector<int>& prompt, size_t reused, const Pieces& pieces);
    // After reading `prompt`: the engine holds the recurrent state at `position` and the rows before
    // it. Pass the retained source to append and keep the returned handle for subsequent turns.
    Source save(const std::vector<int>& prompt, size_t position, const Pieces& pieces, const Capture& capture,
                Source source = {});
    // Until the last write is on disk (the destructor waits too).
    void wait();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace tintero
