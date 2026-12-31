#pragma once

#include "../../src/nemochonk/engine.hpp"

#include <random>
#include <stdexcept>

// Exercise the full index and KV address range without a long prefill.
// These rows have no language or retrieval semantics.
inline void fill_synthetic_kv(nemo::Engine& gpu) {
    constexpr int block = 4096;
    const int capacity = gpu.capacity();
    if (capacity % block) throw std::invalid_argument("expected complete KV blocks");
    std::vector<uint16_t> rows(block * gpu.row_bytes() / sizeof(uint16_t));
    std::mt19937 rng(173);
    for (auto& h : rows) h = (rng() & 0x8000) | (0x2800 + rng() % 0x1400);
    for (int i = 0; i < capacity; i += block) {
        // Vary the sign of the key components across repeated blocks.
        for (size_t j = 0; j < rows.size(); j += 64) rows[j] ^= (rng() & 0x8000);
        gpu.write_rows(i, i + block, reinterpret_cast<const uint8_t*>(rows.data()));
    }
}
