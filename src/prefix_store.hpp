#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace tintero {

// The scheduler owns session identity and calls this store from one thread.
// Taking a prefix releases its slot before the outgoing prefix is parked.
class PrefixStore {
public:
    using Bytes = std::vector<uint8_t>;
    PrefixStore(size_t slots, size_t ram_bytes, size_t disk_bytes,
                std::filesystem::path directory = {}, bool trace = false);
    ~PrefixStore();

    bool fits(size_t bytes) const;
    bool prepare(size_t bytes);
    bool contains(uint64_t key) const;
    void put(uint64_t key, Bytes data, uint64_t used);
    Bytes take(uint64_t key);
    void erase(uint64_t key);
    size_t ram_bytes() const;
    size_t disk_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

std::filesystem::path prefix_directory();

} // namespace tintero
