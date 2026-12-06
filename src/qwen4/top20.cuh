#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4 {

// A larger key wins. Equal scores prefer the smaller token id. Non-finite
// scores outrank every finite score so even an invalid tail entry reaches the host.
__device__ inline uint64_t rank_logit(float value, unsigned id) {
    if (!isfinite(value)) return UINT64_MAX;
    unsigned bits = value == 0 ? 0u : __float_as_uint(value);
    bits ^= (bits >> 31) ? ~0u : 0x80000000u;
    return (uint64_t(bits) << 32) | ~id;
}

constexpr int top_tile = 1024;
constexpr int shortlist = 20;

template<bool first>
__global__ void reduce_top20(const float* logits, const uint64_t* keys, int count, uint64_t* out) {
    using Sort = cub::BlockRadixSort<uint64_t, 128, 8>;
    __shared__ typename Sort::TempStorage storage;
    const size_t base = size_t(blockIdx.y) * count;
    uint64_t items[8];
    for (int i = 0; i < 8; ++i) {
        const int idx = blockIdx.x * top_tile + threadIdx.x + 128 * i;
        items[i] = idx >= count ? 0 : first ? rank_logit(logits[base + idx], idx) : keys[base + idx];
    }
    Sort(storage).SortDescendingBlockedToStriped(items);
    if (threadIdx.x < shortlist)
        out[(size_t(blockIdx.y) * gridDim.x + blockIdx.x) * shortlist + threadIdx.x] = items[0];
}

struct RankedLogit { int id; float score; };

__global__ void gather_top20(const float* logits, int vocab, const uint64_t* keys, RankedLogit* out) {
    const int i = blockIdx.x * shortlist + threadIdx.x;
    const uint64_t key = keys[i];
    const int id = key && key != UINT64_MAX ? int(~unsigned(key)) : -1;
    out[i] = {id, id >= 0 ? logits[size_t(blockIdx.x) * vocab + id] : 0.f};
}

inline size_t top20_scratch_bytes(int rows, int vocab) {
    return size_t(rows) * ((vocab + top_tile - 1) / top_tile) * shortlist * sizeof(uint64_t);
}

inline void select_top20(const float* logits, int rows, int vocab, uint64_t* keys, uint64_t* next,
                         RankedLogit* out, cudaStream_t stream) {
    int tiles = (vocab + top_tile - 1) / top_tile;
    reduce_top20<true><<<dim3(tiles, rows), 128, 0, stream>>>(logits, nullptr, vocab, keys);
    while (tiles > 1) {
        const int count = tiles * shortlist;
        tiles = (count + top_tile - 1) / top_tile;
        reduce_top20<false><<<dim3(tiles, rows), 128, 0, stream>>>(nullptr, keys, count, next);
        auto* tmp = keys;
        keys = next;
        next = tmp;
    }
    gather_top20<<<rows, shortlist, 0, stream>>>(logits, vocab, keys, out);
}

} // namespace qwen4
