#pragma once

#ifdef STRATA_USE_HIP
namespace glimmer {

// A scale covers the two eight-element fragments of one WMMA row.
// K scales span channels, V scales span positions. Keep the two planes
// together so a cold prefix is a contiguous range in all cache tiers.
struct alignas(16) Q8Plane {
    uint8_t bytes[16 * 256];
    half scales[256];
};
struct Q8Tile {
    Q8Plane k, v;
};
static_assert(sizeof(Q8Tile) == 16 * q8_row_halves * sizeof(half));

__global__ void compress_history(half* cache, const __grid_constant__ CacheMap map, int first) {
    constexpr int kv = 256;
    const int layer = blockIdx.z * 4 + 3;
    const int pos = first + blockIdx.y * 16;
    half* ring = cache + map.offsets[layer];
    auto& tile = reinterpret_cast<Q8Tile*>(ring + 2 * recent_ring * kv)[pos / 16];
    auto& plane = blockIdx.x ? tile.v : tile.k;
    const half* src = ring + (blockIdx.x * recent_ring + pos % recent_ring) * kv;
    const int j = threadIdx.x;
    const int start = (j / 16) * 256 + (j % 16) * 8;
    float values[16], peak = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = __half2float(src[start + i / 8 * 128 + i % 8]);
        peak = fmaxf(peak, fabsf(values[i]));
    }
    const half scale = __float2half(peak / 127.f);
    plane.scales[j] = scale;
    const float inv = __half2float(scale) ? 1.f / __half2float(scale) : 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        plane.bytes[start + i / 8 * 128 + i % 8] = 128 + max(-127, min(127, __float2int_rn(values[i] * inv)));
}

#ifdef __gfx1201__
using Fragment = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ Fragment expand_q8(const Q8Plane& plane, int index) {
    // Interleave each byte with 0x64 to form FP16 values 1024 + byte.
    // Subtracting the bias is exact for every possible quantized value.
    uint32_t words[2];
    __builtin_memcpy(words, plane.bytes + index, sizeof(words));
    uint32_t packed[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        packed[2 * i] = __builtin_amdgcn_perm(0x64646464, words[i], 0x04010400);
        packed[2 * i + 1] = __builtin_amdgcn_perm(0x64646464, words[i], 0x04030402);
    }
    const _Float16 scale = __half2float(plane.scales[index / 256 * 16 + index / 8 % 16]);
    return (__builtin_bit_cast(Fragment, packed) - (_Float16)1152) * scale;
}
#endif

// One wave shares K and V across the 16 query heads of a target KV head.
// Partition the history so even one decode token can occupy the GPU.
constexpr int max_splits = 256;
constexpr int partial_stride = head + 2;
enum class KVLoad { Linear, Tiled, Q8, Q8Shared };
template <bool Local, bool StageKeys = false, KVLoad Load = KVLoad::Linear>
__global__ void attention_tiles(const float* q, const half* cache, float* partial, int pos, int capacity,
                                const Paths* paths, const int* position) {
#ifdef __gfx1201__
    using H = Fragment;
    using F = float __attribute__((ext_vector_type(8)));
    if (position) pos = *position;
    const int lane = threadIdx.x % 16, side = threadIdx.x / 16;
    constexpr bool Tiled = Load != KVLoad::Linear;
    constexpr bool Q8 = Load == KVLoad::Q8 || Load == KVLoad::Q8Shared;
    constexpr bool Share = Load == KVLoad::Q8Shared;
    static_assert(!Tiled || (!Local && !StageKeys));
    const int token = Tiled ? blockIdx.y * blockDim.y + threadIdx.y : blockIdx.y;
    const int h = blockIdx.x * 16 + lane;
    const int end = pos + (paths ? paths->depth[token] : token) + 1;
    const int begin = Local ? max(0, end - window) : 0;
    const int ring = Local ? begin - begin % capacity : 0;
    const int base = (token * 32 + h) * head;
    constexpr int kv = 2 * head;
    if constexpr (!Tiled) cache += blockIdx.x * head;
    // Load contiguous V fragments alongside K. One wave transposes each
    // tile in LDS, with padding to avoid aliasing consecutive rows.
    __shared__ H transposed[16][17];
    __shared__ H expanded[16][32];
    H query[8];
    F sum[8] = {};
#pragma unroll
    for (int d = 0; d < 8; ++d)
        for (int i = 0; i < 8; ++i) query[d][i] = q[base + d * 16 + side * 8 + i];
    float maximum = -INFINITY, total = 0;
    auto consume = [&]<bool Direct, bool Cold = false>(int p) {
        auto slot = [&](int j) {
            if (j >= end) return 0;
            const int slot = (paths && j >= pos ? pos + paths->slot[token][j - pos] : j) - ring;
            return Local && slot >= capacity ? slot - capacity : slot;
        };
        const int col = blockIdx.x * head;
        const Q8Tile* tile = nullptr;
        if constexpr (Cold) tile = reinterpret_cast<const Q8Tile*>(cache + 2 * recent_ring * kv) + p / 16;
        const half* key = cache;
        if constexpr (Tiled) {
            if constexpr (!Cold) {
                const int t = Direct ? p + lane : slot(p + lane);
                key = cache + tile_index<false>(Q8 ? t % recent_ring : t, col + side * 8);
            }
        } else {
            key = cache + slot(p + lane) * kv + side * 8;
        }
        const half* value = key + capacity * kv;
        H keys[8];
        if constexpr (!Tiled) {
            // Small verification batches have fewer waves to hide memory latency.
            // Issue the K loads alongside V before the transpose in LDS.
            if constexpr (StageKeys) {
#pragma unroll
                for (int d = 0; d < 8; ++d) __builtin_memcpy(&keys[d], key + d * 16, sizeof(H));
            }
            // Issue the next V loads before waiting to reuse the transpose buffer.
            // Only the LDS writes must wait for the previous iteration's reads.
            H v[8];
#pragma unroll
            for (int d = 0; d < 8; ++d) __builtin_memcpy(&v[d], value + d * 16, sizeof(H));
            __syncwarp();
#pragma unroll
            for (int d = 0; d < 8; ++d) transposed[lane][d * 2 + side] = v[d];
            __syncwarp();
        }
        if constexpr (Cold && Share) {
            // Eight query waves each unpack one K and V fragment for all
            // eight tokens. Only the common cold loop has block barriers.
            const int d = threadIdx.y;
            const int index = (col / 16 + d) * 256 + threadIdx.x * 8;
            H k = expand_q8(tile->k, index), v = expand_q8(tile->v, index);
            __syncthreads();
            expanded[d][threadIdx.x] = k;
            expanded[8 + d][threadIdx.x] = v;
            __syncthreads();
        }
        F scores{};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            H a;
            if constexpr (Cold && Share)
                a = expanded[d][threadIdx.x];
            else if constexpr (Cold)
                a = expand_q8(tile->k, (col / 16 + d) * 256 + threadIdx.x * 8);
            else if constexpr (StageKeys)
                a = keys[d];
            else
                __builtin_memcpy(&a, key + d * (Tiled ? 256 : 16), sizeof(a));
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, query[d], scores);
        }
        float next = maximum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            scores[i] = Direct || p + side * 8 + i < end ? scores[i] * rsqrtf(float(head)) : -INFINITY;
            next = fmaxf(next, scores[i]);
        }
        next = fmaxf(next, __shfl_xor(next, 16));
        const float decay = __expf(maximum - next);
        if constexpr (Direct) {
            // Most history tiles leave every running maximum unchanged.
            // Skip the 64 accumulator multiplies only for a unanimous wave.
            if (__any(maximum != next)) {
#pragma unroll
                for (int d = 0; d < 8; ++d) sum[d] *= decay;
            }
        }
        H weights;
        float subtotal = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float weight = __expf(scores[i] - next);
            subtotal += weight;
            weights[i] = weight;
        }
        total = total * decay + (subtotal + __shfl_xor(subtotal, 16));
        maximum = next;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            H values;
            if constexpr (Tiled) {
                if constexpr (Cold && Share) {
                    values = expanded[8 + d][threadIdx.x];
                } else if constexpr (Cold) {
                    values = expand_q8(tile->v, (col / 16 + d) * 256 + threadIdx.x * 8);
                } else if constexpr (Direct) {
                    __builtin_memcpy(&values, value + d * 256, sizeof(values));
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int t = slot(p + side * 8 + i);
                        const int j = tile_index<true>(Q8 ? t % recent_ring : t, col + d * 16 + lane);
                        values[i] = __half2float(cache[capacity * kv + j]);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    values[i] = transposed[side * 8 + i][d * 2 + lane / 8][lane % 8];
            }
            sum[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(values, weights, Direct ? sum[d] : sum[d] * decay);
        }
    };
    int p = begin + blockIdx.z * 16;
    if constexpr (Tiled) {
        // Keep the indirect tail out of the hot loop. Each complete history
        // tile supplies both WMMA operands directly, without an LDS transpose.
        if constexpr (Q8) {
            for (; p < cold_rows(pos); p += gridDim.z * 16) consume.template operator()<true, true>(p);
        }
        const int history_end = paths ? pos : end;
        for (; p + 16 <= history_end; p += gridDim.z * 16) consume.template operator()<true>(p);
    }
    for (; p < end; p += gridDim.z * 16) consume.template operator()<false>(p);
    // Keep each 128-float vector aligned and group the softmax statistics
    // at the end of the row. The total scratch size stays unchanged.
    float* row = partial + (token * 32 + h) * gridDim.z * partial_stride;
    float* out = row + blockIdx.z * head;
#pragma unroll
    for (int d = 0; d < 8; ++d)
        __builtin_memcpy(out + d * 16 + side * 8, &sum[d], sizeof(F));
    row[gridDim.z * head + blockIdx.z * 2 + side] = side ? total : maximum;
#endif
}

__global__ void merge_tiles(const float* partial, const float* gate, float* output, int splits) {
    const int row = blockIdx.x;
    const float* src = partial + row * splits * partial_stride;
    const float* stats = src + splits * head;
    float maximum = -INFINITY;
    // All columns use the same maximum. Divide that scan among the
    // lanes, then keep the weighted sums in their original FP32 order.
#pragma unroll 4
    for (int i = threadIdx.x % 32; i < splits; i += 32) maximum = fmaxf(maximum, stats[i * 2]);
#pragma unroll
    for (int d = 16; d; d >>= 1) maximum = fmaxf(maximum, __shfl_xor(maximum, d, 32));
    float sum = 0, total = 0;
#pragma unroll 16
    for (int i = 0; i < splits; ++i, src += head) {
        const float scale = __expf(stats[i * 2] - maximum);
        sum += scale * src[threadIdx.x];
        total += scale * stats[i * 2 + 1];
    }
    const int j = row * head + threadIdx.x;
    output[j] = sum / total / (1.f + __expf(-gate[j]));
}
} // namespace glimmer
#endif
