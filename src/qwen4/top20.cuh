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

#ifdef STRATA_USE_HIP
// A Wave32 holds a descending list, one key per lane. The two halves
// of a bitonic split can be compared without exchanging data through LDS.
__device__ __forceinline__ uint64_t top20_merge_wave(uint64_t key, int lane) {
    #pragma unroll
    for (int gap = 16; gap; gap >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, key, gap);
        if ((key < other) != bool(lane & gap)) key = other;
    }
    return key;
}

__device__ __forceinline__ uint64_t top20_sort_wave(uint64_t key, int lane) {
    #pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
        #pragma unroll
        for (int gap = width / 2; gap; gap >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, key, gap);
            if ((key < other) != (bool(lane & gap) != bool(lane & width))) key = other;
        }
    }
    return key;
}

// Merge sorted lists in pairs. A key outside the best 32 of a pair
// cannot enter the final 20. The upper waves drop out of the next round.
template<int Waves>
__device__ __forceinline__ uint64_t top20_merge_block(uint64_t key, int lane, int wave) {
    __shared__ uint64_t scratch[Waves / 2][32];
    #pragma unroll
    for (int half = Waves / 2; half; half >>= 1) {
        if (wave >= half && wave < 2 * half) scratch[wave - half][31 - lane] = key;
        __syncthreads();
        if (wave < half) {
            const uint64_t other = scratch[wave][lane];
            key = top20_merge_wave(key > other ? key : other, lane);
        }
        if (half > 1) __syncthreads();
    }
    return key;
}

template<int Waves>
__global__ void top20_tiles_wave(const float* logits, int vocab, uint64_t* keys) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    uint64_t best = 0;
    #pragma unroll
    for (int i = 0; i < top_tile / (32 * Waves); ++i) {
        const int id = blockIdx.x * top_tile + threadIdx.x + i * 32 * Waves;
        uint64_t key = id < vocab ? rank_logit(logits[size_t(blockIdx.y) * vocab + id], id) : 0;
        key = top20_sort_wave(key, lane);
        if (i == 0) best = key;
        else {
            key = __shfl_xor_sync(0xffffffffu, key, 31);
            best = top20_merge_wave(best > key ? best : key, lane);
        }
    }
    best = top20_merge_block<Waves>(best, lane, wave);
    if (threadIdx.x < shortlist)
        keys[(size_t(blockIdx.y) * gridDim.x + blockIdx.x) * shortlist + lane] = best;
}

template<bool Final>
__global__ void gather_top20_wave(const float* logits, int vocab, const uint64_t* keys, int lists,
                                  uint64_t* next, RankedLogit* out) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int list = blockIdx.x * 16 + wave;
    uint64_t key = list < lists && lane < shortlist ?
        keys[(size_t(blockIdx.y) * lists + list) * shortlist + lane] : 0;
    key = top20_merge_block<16>(key, lane, wave);
    if (threadIdx.x < shortlist) {
        if constexpr (Final) {
            const int id = key && key != UINT64_MAX ? int(~unsigned(key)) : -1;
            out[blockIdx.y * shortlist + lane] = {id, id >= 0 ? logits[size_t(blockIdx.y) * vocab + id] : 0.f};
        } else {
            next[(size_t(blockIdx.y) * gridDim.x + blockIdx.x) * shortlist + lane] = key;
        }
    }
}
#endif

inline size_t top20_scratch_bytes(int rows, int vocab) {
    return size_t(rows) * ((vocab + top_tile - 1) / top_tile) * shortlist * sizeof(uint64_t);
}

inline void select_top20(const float* logits, int rows, int vocab, uint64_t* keys, uint64_t* next,
                         RankedLogit* out, cudaStream_t stream, bool wave32 = false) {
    int tiles = (vocab + top_tile - 1) / top_tile;
#ifdef STRATA_USE_HIP
    if (wave32 && tiles <= 256) {
        top20_tiles_wave<8><<<dim3(tiles, rows), 256, 0, stream>>>(logits, vocab, keys);
        if (tiles > 16) {
            const int groups = (tiles + 15) / 16;
            gather_top20_wave<false><<<dim3(groups, rows), 512, 0, stream>>>(logits, vocab, keys, tiles, next, nullptr);
            keys = next;
            tiles = groups;
        }
        gather_top20_wave<true><<<dim3(1, rows), 512, 0, stream>>>(logits, vocab, keys, tiles, nullptr, out);
        return;
    }
#endif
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
