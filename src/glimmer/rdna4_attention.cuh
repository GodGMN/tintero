#pragma once

#include "quant.cuh"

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
    const int ring_cap = map.capacities[layer];
    half* ring = cache + map.offsets[layer];
    auto& tile = reinterpret_cast<Q8Tile*>(ring + size_t(2) * ring_cap * kv)[pos / 16];
    auto& plane = blockIdx.x ? tile.v : tile.k;
    const half* src = ring + (size_t(blockIdx.x) * ring_cap + pos % ring_cap) * kv;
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
                                const Paths* paths, const int* position, const int* swa_min_pos_ptr = nullptr) {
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
    const int smin = (Local && swa_min_pos_ptr) ? *swa_min_pos_ptr : 0;
    const int begin = Local ? max(smin, end - window) : 0;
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

__device__ __forceinline__ float fdot2_h2(half2 a, half2 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    using h2v = _Float16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2v, a), __builtin_bit_cast(h2v, b), c, false);
#else
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return c + fa.x * fb.x + fa.y * fb.y;
#endif
}

// Register-tiled FlashAttention-2 for RDNA 2 prefill, decode and tree verification.
// Grid: dim3(32 / Heads, ceil(n / (64 / Heads)), splits), Block: dim3(32, 4).
// Each block crosses 64 query rows with 32 KV positions at a time: 4 tokens x 16
// heads of one target KV head, or 16 tokens x 4 heads of one draft KV head.
// Tree branches occupy consecutive slots after `pos`. A token only sees its ancestors.
// Scores use 4 x 4 register tiles, outputs use
// 16 x 4 register tiles, and both only read operands staged in LDS, so the
// inner products need no cross-lane reduction. The softmax needs one running
// maximum per row and tile.
constexpr int prefill_tile = 32;
template <bool Local, bool Q8 = false, int Heads = 16>
__launch_bounds__(128)
__global__ void attention_rdna2_prefill(const float* __restrict__ q, const half* __restrict__ cache,
                                        float* __restrict__ partial, int pos, int capacity, int n,
                                        const Paths* paths = nullptr, const int* position = nullptr,
                                        const int* swa_min_pos_ptr = nullptr) {
    if (position) pos = *position;
    constexpr bool causal = Heads == 16; // the draft attends to its whole block
    constexpr int tokens = 64 / Heads, kv = 32 / Heads * head, tile = prefill_tile;
    static_assert(head == 128 && recent_ring % tile == 0 && prefill % tile == 0);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int kv_head = blockIdx.x;
    const int tok0 = blockIdx.y * tokens;
    const int tok_count = min(tokens, n - tok0);
    const int end = causal ? pos + tok0 + tok_count : pos + n;
    const int smin = (Local && swa_min_pos_ptr) ? *swa_min_pos_ptr : 0;
    const int begin = Local ? max(smin, pos + (paths ? 0 : tok0) + 1 - window) : 0;
    const int ring = Local ? begin - begin % capacity : 0;
    // Tiles and splits cover absolute positions. A token then adds up its history
    // in the same order whether it is decoded alone or verified in a batch.
    const int step = gridDim.z * tile, aligned = begin / tile * tile;
    int p = aligned / step * step + blockIdx.z * tile;
    if (p < aligned) p += step;
    const int cold_end = Q8 ? cold_rows(pos) : 0;
    const auto* q8_tiles = reinterpret_cast<const Q8Tile*>(cache + size_t(2) * capacity * kv);

    // Rows span 17 vectors where lanes read several rows at once. The odd
    // stride moves consecutive rows to different LDS banks.
    // K and V take turns in one buffer. V interleaves positions j and j + 8
    // so that one dot product consumes both.
    __shared__ uint4 s_q[64][17];
    __shared__ uint4 s_kv[tile * 17];
    __shared__ uint4 s_p[tile / 2][17];
    __shared__ uint4 s_decay[16];

    // Every lane stages eight adjacent channels of eight query heads.
    const int vec = lane % 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = warp * 16 + i * 2 + lane / 16;
        half2 out[4] = {};
        if (row / Heads < tok_count) {
            const float* src = q + size_t((tok0 + row / Heads) * 32 + kv_head * Heads + row % Heads) * head + vec * 8;
            const float scale = rsqrtf(float(head));
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = __floats2half2_rn(src[2 * j] * scale, src[2 * j + 1] * scale);
        }
        s_q[row][vec] = __builtin_bit_cast(uint4, out);
    }

    // Each lane loads eight channels at four positions: two V pairs.
    struct Rows {
        uint4 data[4];
        bool cold;
    };
    auto row_of = [&](int i) {
        const int pair = warp * 4 + lane / 16 * 2 + i / 2;
        return pair / 8 * 16 + pair % 8 + i % 2 * 8;
    };
    auto load = [&](int p, bool value) {
        Rows rows;
        rows.cold = Q8 && p < cold_end;
        if (rows.cold) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = row_of(i);
                const Q8Tile& t = q8_tiles[(p + r) / 16];
                const Q8Plane& plane = value ? t.v : t.k;
                const uint2 bytes = *reinterpret_cast<const uint2*>(plane.bytes + r % 16 * 256 + kv_head * head + vec * 8);
                rows.data[i] = make_uint4(bytes.x, bytes.y, reinterpret_cast<const uint16_t*>(plane.scales)[r % 16 * 16 + vec], 0);
            }
        } else {
            const int first = Local ? p - ring : (Q8 ? p % capacity : p);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = row_of(i);
                rows.data[i] = make_uint4(0, 0, 0, 0);
                if (p + r >= end || p + r < begin) continue;
                int slot = first + r;
                if (Local && slot >= capacity) slot -= capacity;
                const half* src = cache + size_t(slot + (value ? capacity : 0)) * kv + kv_head * head + vec * 8;
                rows.data[i] = *reinterpret_cast<const uint4*>(src);
            }
        }
        return rows;
    };
    // Conversion waits for the load, so delay it until the values are needed.
    auto expand = [&](const Rows& rows, int i) {
        uint4 x = rows.data[i];
#if defined(__HIP_DEVICE_COMPILE__)
        if (Q8 && rows.cold) {
            // Interleaving a byte with 0x64 gives the FP16 value 1024 + byte.
            using H2 = _Float16 __attribute__((ext_vector_type(2)));
            const _Float16 scale = __builtin_bit_cast(_Float16, uint16_t(x.z));
            auto decode = [&](uint32_t word, uint32_t selector) {
                const H2 biased = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64646464, word, selector));
                return __builtin_bit_cast(uint32_t, (biased - (_Float16)1152) * scale);
            };
            x = make_uint4(decode(x.x, 0x04010400), decode(x.x, 0x04030402),
                           decode(x.y, 0x04010400), decode(x.y, 0x04030402));
        }
#endif
        return x;
    };

    // Scores: four query rows by four KV positions per lane.
    const int group = warp * 4 + lane / 8, col = lane % 8;
    float maximum[4], total[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // A finite floor keeps fully masked tiles free of inf - inf.
        maximum[i] = -1e20f;
        total[i] = 0;
    }
    // Outputs: 16 query rows by four channels per lane.
    float acc[16][4] = {};

    Rows keys;
    if (p < end) keys = load(p, false);
    for (; p < end; p += step) {
        // Start the V loads before the scores to hide their latency.
        const Rows values = load(p, true);
#pragma unroll
        for (int i = 0; i < 4; ++i) s_kv[row_of(i) * 17 + vec] = expand(keys, i);
        sync_shared();

        float score[4][4] = {};
#pragma unroll 2
        for (int d = 0; d < head / 8; ++d) {
            uint4 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = s_q[i * 16 + group][d];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = s_kv[(j * 8 + col) * 17 + d];
            auto accumulate = [&](auto channel) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        score[i][j] = fdot2_h2(__builtin_bit_cast(half2, channel(a[i])),
                                               __builtin_bit_cast(half2, channel(b[j])), score[i][j]);
            };
            accumulate([](const uint4& x) { return x.x; });
            accumulate([](const uint4& x) { return x.y; });
            accumulate([](const uint4& x) { return x.z; });
            accumulate([](const uint4& x) { return x.w; });
        }

        if (p + tile > pos + (paths ? 0 : tok0 + 1) || (Local && p < max(end - window, begin))) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // Rows past the last token only need a valid tree index.
                const int t = tok0 + min((i * 16 + group) / Heads, tok_count - 1);
                const int next = pos + (paths ? paths->depth[t] : t) + 1;
                const int stop = causal ? pos + t + 1 : end;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k = p + j * 8 + col;
                    bool visible = k < stop && !(Local && (k < next - window || k < smin));
                    if (paths && visible && k >= pos) {
                        const int d = paths->depth[k - pos];
                        visible = d <= paths->depth[t] && paths->slot[t][d] == k - pos;
                    }
                    if (!visible) score[i][j] = -1e30f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float next = fmaxf(fmaxf(score[i][0], score[i][1]), fmaxf(score[i][2], score[i][3]));
            next = fmaxf(next, lane_xor<1>(next));
            next = fmaxf(next, lane_xor<2>(next));
            next = fmaxf(maximum[i], fmaxf(next, lane_xor<4>(next)));
            const float decay = __expf(maximum[i] - next);
            maximum[i] = next;
            total[i] *= decay;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const half2 w = __floats2half2_rn(__expf(score[i][2 * j] - next), __expf(score[i][2 * j + 1] - next));
                total[i] = fdot2_h2(w, __floats2half2_rn(1.f, 1.f), total[i]);
                reinterpret_cast<half2*>(s_p[j * 8 + col])[i * 16 + group] = w;
            }
            if (!col) reinterpret_cast<float*>(s_decay)[i * 16 + group] = decay;
        }
        if (p + step < end) keys = load(p + step, false);
        sync_shared();

#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const uint4 lo = expand(values, i), hi = expand(values, i + 1);
            const int dst = (warp * 4 + lane / 16 * 2 + i / 2) * 32 + vec * 2;
            auto low = [](uint32_t a, uint32_t b) { return (a & 0xffff) | (b << 16); };
            auto high = [](uint32_t a, uint32_t b) { return (a >> 16) | (b & 0xffff0000); };
            s_kv[dst] = make_uint4(low(lo.x, hi.x), high(lo.x, hi.x), low(lo.y, hi.y), high(lo.y, hi.y));
            s_kv[dst + 1] = make_uint4(low(lo.z, hi.z), high(lo.z, hi.z), low(lo.w, hi.w), high(lo.w, hi.w));
        }
        sync_shared();

        float decay[16];
        bool changed = false;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 x = s_decay[warp * 4 + i];
            __builtin_memcpy(&decay[i * 4], &x, sizeof(x));
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) changed |= decay[i] != 1.f;
        if (changed) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][c] *= decay[i];
        }
#pragma unroll 2
        for (int k = 0; k < tile / 2; ++k) {
            const uint4 v = s_kv[k * 32 + lane];
            half2 weight[16], value[4];
            __builtin_memcpy(value, &v, sizeof(v));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x = s_p[k][warp * 4 + i];
                __builtin_memcpy(&weight[i * 4], &x, sizeof(x));
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][c] = fdot2_h2(weight[i], value[c], acc[i][c]);
        }
        sync_shared();
    }

    auto output_row = [&](int row) {
        return partial + size_t((tok0 + row / Heads) * 32 + kv_head * Heads + row % Heads) * gridDim.z * partial_stride;
    };
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int row = warp * 16 + i;
        if (row / Heads < tok_count)
            *reinterpret_cast<float4*>(output_row(row) + blockIdx.z * head + 4 * lane) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float sum = total[i];
#pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_xor(sum, d, 32);
        if ((i * 16 + group) / Heads < tok_count && !col) {
            float* row = output_row(i * 16 + group);
            row[gridDim.z * head + blockIdx.z * 2 + 0] = maximum[i];
            row[gridDim.z * head + blockIdx.z * 2 + 1] = sum;
        }
    }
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
    output[j] = sum / total / (gate ? 1.f + __expf(-gate[j]) : 1.f);
}
} // namespace glimmer
#endif
