#pragma once

#include "tree.hpp"
#include "../q4k.cuh"
#include "../qwen4/top20.cuh"

#include <cuda_bf16.h>
#include <cub/block/block_reduce.cuh>

namespace glimmer {

using tintero::q4k::load_half_u8;

__global__ void embed(const uint8_t* weights, const int* ids, float* x) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const auto* b = weights + (size_t(ids[blockIdx.y]) * (width / 256) + blockIdx.x) * 144;
    const auto* s = b + 4;
    const int j = threadIdx.x / 32;
    const int scale = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
    const int offset = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    const int q = (b[16 + (j / 2) * 32 + col % 32] >> (4 * (j % 2))) & 15;
    x[blockIdx.y * width + col] = load_half_u8(b) * scale * q - load_half_u8(b + 2) * offset;
}

__global__ void rms(const float* x, const float* w, float* y, float eps, const float* residual = nullptr) {
    using Sum = cub::BlockReduce<float, 256>;
    __shared__ typename Sum::TempStorage storage;
    __shared__ float factor;
    const int start = blockIdx.x * width;
    float sum = 0;
#if defined(STRATA_USE_HIP) && (defined(__gfx1201__) || defined(__GFX10__))
    // Two groups of 13 independent loads keep the 26-term sum in lane order.
#pragma unroll 13
#endif
    for (int j = threadIdx.x; j < width; j += 256) sum += x[start + j] * x[start + j];
    sum = Sum(storage).Sum(sum);
    if (!threadIdx.x) factor = rsqrtf(sum / width + eps);
    __syncthreads();
#if defined(STRATA_USE_HIP) && (defined(__gfx1201__) || defined(__GFX10__))
    // Both x and residual can alias y. Stage each lane's columns before
    // storing so in-place updates don't serialize the next column's loads.
    static_assert(width % 256 == 0);
    constexpr int cols = width / 256;
    float values[cols], weights[cols], skip[cols];
#pragma unroll
    for (int i = 0; i < cols; ++i) {
        const int j = threadIdx.x + i * 256;
        values[i] = x[start + j];
        weights[i] = w ? w[j] : 1.f;
        skip[i] = residual ? residual[start + j] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < cols; ++i) {
        // Keep the original rounding between the scale and the residual add.
#pragma clang fp contract(off)
        y[start + threadIdx.x + i * 256] = values[i] * factor * weights[i] + skip[i];
    }
#else
    for (int j = threadIdx.x; j < width; j += 256)
        y[start + j] = x[start + j] * factor * (w ? w[j] : 1.f) + (residual ? residual[start + j] : 0.f);
#endif
}

// A complete tile occupies the same 16 x 256 halves as sixteen ordinary rows.
// Each 16 x 16 matrix is stored as the two 16-lane WMMA fragments. K has
// eight adjacent channels per lane, V has eight adjacent positions per lane.
template <bool Value> __host__ __device__ inline int tile_index(int token, int channel) {
    const int base = (token & ~15) * 256 + (channel / 16) * 256;
    const int row = (Value ? channel : token) & 15;
    const int col = (Value ? token : channel) & 15;
    return base + (col / 8 * 16 + row) * 8 + col % 8;
}

__device__ __forceinline__ void norm_rope_head(float* x, const float* w, int pos, bool local, bool draft, half* cache,
                                               int capacity, const float* v, const Paths* paths, bool tiled, int h,
                                               int heads) {
    const int t = blockIdx.y, j = threadIdx.x;
    const int a = draft ? j : 2 * j, b = draft ? j + head / 2 : 2 * j + 1;
    const int stride = heads * head;
    const int start = t * stride + h * head;
    float u = x[start + a], z = x[start + b];
    using Sum = cub::BlockReduce<float, head / 2>;
    __shared__ typename Sum::TempStorage storage;
    __shared__ float factor;
    float sum = Sum(storage).Sum(u * u + z * z);
    if (!j) factor = rsqrtf(sum / head + epsilon);
    __syncthreads();
    u *= factor * w[a];
    z *= factor * w[b];
    if (local) {
        float s, c;
        sincosf((pos + (paths ? paths->depth[t] : t)) * powf(theta, -2.f * j / head), &s, &c);
        float temp = c * u - s * z;
        z = c * z + s * u;
        u = temp;
    }
    if (tiled) {
        const int col = h * head;
        const int row = (pos + t) % capacity;
        cache[tile_index<false>(row, col + a)] = u;
        cache[tile_index<false>(row, col + b)] = z;
        cache[capacity * stride + tile_index<true>(row, col + a)] = v[start + a];
        cache[capacity * stride + tile_index<true>(row, col + b)] = v[start + b];
    } else if (cache) {
        const int row = ((pos + t) % capacity) * stride + h * head;
        cache[row + a] = u;
        cache[row + b] = z;
        cache[row + a + capacity * stride] = v[start + a];
        cache[row + b + capacity * stride] = v[start + b];
    } else {
        x[start + a] = u;
        x[start + b] = z;
    }
}

__global__ void norm_rope(float* x, const float* w, int pos, bool local, bool draft, half* cache, int capacity,
                          const float* v, const Paths* paths = nullptr, const int* position = nullptr,
                          bool tiled = false) {
    if (position) pos = *position;
    norm_rope_head(x, w, pos, local, draft, cache, capacity, v, paths, tiled, blockIdx.x, gridDim.x);
}

// Keys and queries of one group in a single launch: the first `kv_heads` blocks
// of each token write K and V to the cache, the others normalize Q in place.
__global__ void norm_rope_pair(float* k, const float* k_norm, const float* v, float* q, const float* q_norm, int pos,
                               bool local, bool draft, half* cache, int capacity, int kv_heads, const Paths* paths,
                               const int* position) {
    if (position) pos = *position;
    const int h = blockIdx.x;
    const bool key = h < kv_heads;
    norm_rope_head(key ? k : q, key ? k_norm : q_norm, pos, local, draft, key ? cache : nullptr, capacity, v, paths,
                   false, key ? h : h - kv_heads, key ? kv_heads : int(gridDim.x) - kv_heads);
}

// Each warp accumulates one eighth of the sequence with its own online softmax.
// Adjacent query heads within a KV group can share each key and value load.
template <int Heads = 1, bool Tiled = false>
__global__ void attend(const float* q, const half* cache, const float* gate, float* y, int pos, int capacity, int kv,
                       bool local, bool draft, const Paths* paths = nullptr, const int* position = nullptr,
                       int swa_min_pos = 0, const int* swa_min_pos_ptr = nullptr) {
    if (position) pos = *position;
    if (local && swa_min_pos_ptr) swa_min_pos = *swa_min_pos_ptr;
    constexpr int warps = 8;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int start = (blockIdx.y * queries + blockIdx.x * Heads * head) + 4 * lane;
    const int col = (blockIdx.x * Heads) / (queries / kv) * head + 4 * lane;
    const int row = pos + (paths ? paths->depth[blockIdx.y] : blockIdx.y);
    const int end = draft ? pos + gridDim.y : row + 1;
    const int begin = local ? max(swa_min_pos, row + 1 - window) : 0;
    struct State {
        float maximum = -INFINITY, total = 0, acc[4] = {};
    } sums[Heads];
    // A window plus temporary siblings fits within one ring revolution.
    const int base = begin - begin % capacity;
    struct alignas(8) Vector {
        half v[4];
    };
    auto consume = [&](int slot) {
        const int offset = slot - base;
        Vector key, value;
        if constexpr (Tiled) {
            key = *reinterpret_cast<const Vector*>(cache + tile_index<false>(slot, col));
#pragma unroll
            for (int j = 0; j < 4; ++j)
                value.v[j] = cache[capacity * kv + tile_index<true>(slot, col + j)];
        } else {
            const half* k = cache + (offset < capacity ? offset : offset - capacity) * kv + col;
            key = *reinterpret_cast<const Vector*>(k);
            value = *reinterpret_cast<const Vector*>(k + capacity * kv);
        }
#pragma unroll
        for (int r = 0; r < Heads; ++r) {
            auto& [maximum, total, acc] = sums[r];
            float score = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) score += q[start + r * head + j] * __half2float(key.v[j]);
            for (int d = 16; d; d >>= 1) score += __shfl_xor_sync(0xffffffff, score, d);
            score *= rsqrtf(float(head));
            const float next = fmaxf(maximum, score);
            const float decay = __expf(maximum - next), weight = __expf(score - next);
            total = decay * total + weight;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
                // Preserve the original single-head rounding. Otherwise the
                // compiler can choose a different product to fuse per head.
                acc[j] = fmaf(decay, acc[j], weight * __half2float(value.v[j]));
#else
                acc[j] = decay * acc[j] + weight * __half2float(value.v[j]);
#endif
            }
            maximum = next;
        }
    };
    int p = begin + warp;
#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
    // History is contiguous in logical order. Keep tree lookups out of
    // these loads so a wave can fetch several KV pairs concurrently.
    const int history_end = paths ? pos : end;
    constexpr int steps = Heads == 2 ? 8 : 4;
    for (; p + (steps - 1) * warps < history_end; p += steps * warps) {
#pragma unroll
        for (int j = 0; j < steps; ++j) consume(p + j * warps);
    }
#else
#pragma unroll 4
#endif
    for (; p < end; p += warps)
        consume(paths && p >= pos ? pos + paths->slot[blockIdx.y][p - pos] : p);
    __shared__ float shared[Heads][warps][head + 2];
#pragma unroll
    for (int r = 0; r < Heads; ++r) {
        auto& parts = shared[r][warp];
        if (!lane) {
            parts[head] = sums[r].maximum;
            parts[head + 1] = sums[r].total;
        }
        for (int j = 0; j < 4; ++j) parts[4 * lane + j] = sums[r].acc[j];
    }
    __syncthreads();
    if (warp >= Heads) return;
    auto& parts = shared[warp];
    float maximum = parts[0][head], total = 0;
    for (int i = 1; i < warps; ++i) maximum = fmaxf(maximum, parts[i][head]);
    float out[4] = {};
    for (int i = 0; i < warps; ++i) {
        const float weight = __expf(parts[i][head] - maximum);
        total += weight * parts[i][head + 1];
        for (int j = 0; j < 4; ++j) out[j] += weight * parts[i][4 * lane + j];
    }
    const int dst = start + warp * head;
    for (int j = 0; j < 4; ++j) y[dst + j] = out[j] / total / (gate ? 1.f + __expf(-gate[dst + j]) : 1.f);
}

__device__ __forceinline__ float swiglu_value(float x, float up) {
    return x / (1.f + __expf(-x)) * up;
}

__global__ void swiglu(float* x, const float* up) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = swiglu_value(x[i], up[i]);
}

__device__ __forceinline__ float capped_logit(float value, float scale, float cap) {
    return cap * tanhf(value * (scale / cap));
}

__global__ void softcap(float* logits, float scale, float cap, int size) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < size) logits[i] = capped_logit(logits[i], scale, cap);
}

// Two output rows share each activation. Preserve the FP32 reduction order
// of one warp per row for the draft's dynamic convolutions and selector.
__global__ void project_bf16(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* y, int rows,
                             int n) {
    constexpr int tokens = 8;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int start = blockIdx.y * tokens;
    float sum[2][tokens] = {};
#pragma unroll 4
    for (int i = threadIdx.x; i < width; i += 32) {
        const float w0 = __bfloat162float(w[row * width + i]);
        const float w1 = __bfloat162float(w[(row + rows / 2) * width + i]);
#pragma unroll
        for (int j = 0; j < tokens; ++j) {
            const float activation = x[min(start + j, n - 1) * width + i];
            sum[0][j] += w0 * activation;
            sum[1][j] += w1 * activation;
        }
    }
#pragma unroll
    for (int j = 0; j < tokens; ++j) {
        for (int r = 0; r < 2; ++r) {
            const float val = tintero::q4k::warp_reduce_sum(sum[r][j]);
            if (threadIdx.x == 0 && start + j < n) y[(start + j) * rows + row + r * (rows / 2)] = val;
        }
    }
}

// Target verification only consumes the top token. Keep the same tie and
// invalid-value ordering as the draft's shortlist.
template <bool first, bool cap_logits = false>
__global__ void best_token(const float* logits, uint64_t* keys, int* out, float scale = 1.f, float cap = 1.f) {
    constexpr int tiles = (vocab + qwen4::top_tile - 1) / qwen4::top_tile;
    static_assert(tiles <= 256);
    using Max = cub::BlockReduce<uint64_t, 256>;
    __shared__ typename Max::TempStorage storage;
    const int t = blockIdx.y;
    uint64_t best = 0;
    if constexpr (first) {
        for (int j = threadIdx.x; j < qwen4::top_tile; j += 256) {
            int id = blockIdx.x * qwen4::top_tile + j;
            if (id < vocab) {
                float value = logits[t * vocab + id];
                if constexpr (cap_logits) value = capped_logit(value, scale, cap);
                uint64_t k = qwen4::rank_logit(value, id);
                if (k > best) best = k;
            }
        }
    } else if (threadIdx.x < tiles)
        best = keys[t * tiles + threadIdx.x];
    best = Max(storage).Reduce(best, [](uint64_t a, uint64_t b) { return a > b ? a : b; });
    if (threadIdx.x != 0) return;
    if constexpr (first)
        keys[t * tiles + blockIdx.x] = best;
    else
        out[t] = best == UINT64_MAX ? -1 : int(~unsigned(best));
}

__global__ void convolve(const float* x, const float* dynamic, const float* base, int side, float* y,
                         const float* residual) {
    constexpr int groups = width / group;
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, i = t * width + j;
    const int k = (t * 4 + side * 2) * groups + j / group;
    const int b = side * 2 * width + j;
    float value = x[i] * (base[b] + dynamic[k]);
    // The anchor of each DFlash block has no predecessor in this convolution.
    if (t % batch) value += x[i - width] * (base[b + width] + dynamic[k + groups]);
    y[i] = value + (residual ? residual[i] : 0.f);
}

// Each warp scores one possible transition between consecutive positions.
__global__ void score_transitions(const qwen4::RankedLogit* top, const float* hidden, const __nv_bfloat16* prev,
                                  const __nv_bfloat16* next, int anchor, Transitions* out) {
    const int lane = threadIdx.x, candidate = threadIdx.y;
    const int t = blockIdx.x + 1, pred = blockIdx.y;
    if (t == 1 && pred) return;
    const auto choice = top[t * qwen4::shortlist + candidate];
    const int previous = t == 1 ? anchor : top[(t - 1) * qwen4::shortlist + pred].id;
    float score = 0;
    if (previous >= 0 && choice.id >= 0) {
        for (int j = lane; j < rank; j += 32)
            score += __bfloat162float(prev[previous * rank + j]) * hidden[t * rank + j] *
                     __bfloat162float(next[choice.id * rank + j]);
    }
    score = tintero::q4k::warp_reduce_sum(score);
    if (!lane) {
        if (!pred) out->ids[t][candidate] = choice.id;
        out->scores[t][pred][candidate] = choice.id >= 0 ? score + choice.score : NAN;
    }
}

struct CacheMap {
    size_t offsets[layers];
    int capacities[layers];
    bool tiled[layers] = {};
};

// Parents always precede children, so moving a path to the left in order
// cannot overwrite a later source. Each thread owns one column throughout.
__global__ void commit_path(const Paths* paths, int node, int pos, const __grid_constant__ CacheMap map, half* cache,
                            float* features) {
    const int i = blockIdx.x;
    const int col = threadIdx.x;
    for (int t = 1; t <= paths->depth[node]; ++t) {
        const int from = paths->slot[node][t];
        if (from == t) continue;
        if (i < layers) {
            constexpr int kv = 256;
            const int capacity = map.capacities[i];
            if (map.tiled[i]) {
                half* k = cache + map.offsets[i];
                half* v = k + capacity * kv;
                const int src = (pos + from) % capacity, dst = (pos + t) % capacity;
                k[tile_index<false>(dst, col)] = k[tile_index<false>(src, col)];
                v[tile_index<true>(dst, col)] = v[tile_index<true>(src, col)];
                continue;
            }
            half* p = cache + map.offsets[i] + col;
            const int src = ((pos + from) % capacity) * kv;
            const int dst = ((pos + t) % capacity) * kv;
            p[dst] = p[src];
            p[dst + capacity * kv] = p[src + capacity * kv];
        } else {
            const int j = (i - layers) * 256 + col;
            features[t * taps * width + j] = features[from * taps * width + j];
        }
    }
}

} // namespace glimmer
