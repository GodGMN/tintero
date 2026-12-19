#pragma once

#include "kernels.cuh"
#include "../ik2/ik2_cuda_mma.cuh"
#include "../q4k.cuh"
// HIP targets without the native path use the Wave32 MMA emulation.
#ifdef STRATA_USE_HIP
#include "../qwen4/mma_emulation.cuh"
#endif

#if defined(STRATA_USE_HIP) && defined(__gfx1201__)
#define GLIMMER_RDNA4_WMMA
#endif

namespace glimmer {

// Reorder the GGUF bytes once at load time. Each MMA warp reads a
// 16-by-256 tile, with all four registers of an A fragment in one vector.
struct PackedTile {
    uint4 header[16];
    uint4 weights[4][32];
};
static_assert(sizeof(PackedTile) == 16 * 144);

__global__ void pack_weights(const uint32_t* src, PackedTile* dst, int blocks) {
#ifdef GLIMMER_RDNA4_WMMA
    // Each half-wave supplies eight bytes of each K16 fragment per row.
    const int lane = threadIdx.x, row = lane % 16;
    const auto* w = src + ((blockIdx.x / blocks * 16 + row) * blocks + blockIdx.x % blocks) * 36;
    auto& tile = dst[blockIdx.x];
    if (lane < 16) tile.header[row] = make_uint4(w[0], w[1], w[2], w[3]);
    for (int p = 0; p < 4; ++p) {
        const int j = 4 + p * 8 + lane / 16 * 2;
        tile.weights[p][lane] = make_uint4(w[j], w[j + 1], w[j + 4], w[j + 5]);
    }
#else
    const int lane = threadIdx.x, row = lane / 4;
    const int b = blockIdx.x % blocks;
    const auto* lo = src + ((blockIdx.x / blocks * 16 + row) * blocks + b) * 36;
    const auto* hi = lo + 8 * blocks * 36;
    auto& tile = dst[blockIdx.x];
    if (lane % 4 == 0) {
        tile.header[row] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        tile.header[row + 8] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
    for (int p = 0; p < 4; ++p) {
        const int j = 4 + p * 8 + lane % 4;
        tile.weights[p][lane] = make_uint4(lo[j], hi[j], lo[j + 4], hi[j + 4]);
    }
#endif
}

// Keep the Q8_1 rounding for every tile size. Large prompt tiles amortize
// conversion by expanding the rounded scales once when packing activations.
template <int N> using Scale = std::conditional_t<(N > 16), float2, half2>;

#ifdef GLIMMER_RDNA4_WMMA
// Eight lanes quantize one Q8_1 group. XOR distances below eight keep
// the four maxima and integer sums independent within a Wave32.
__device__ __forceinline__ void pack_four(const float* src, const float* up, int index, int8_t* q, half2* ds, int dst) {
    using Values = float __attribute__((ext_vector_type(4)));
    using Bytes = int8_t __attribute__((ext_vector_type(4)));
    Values v = *reinterpret_cast<const Values*>(src + index);
    if (up) {
        const Values u = *reinterpret_cast<const Values*>(up + index);
        for (int i = 0; i < 4; ++i) v[i] = swiglu_value(v[i], u[i]);
    }
    float amax = 0;
    for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
    for (int d = 4; d; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    const float inv = amax > 0 ? 127.f / amax : 0.f;
    Bytes bytes;
    int sum = 0;
    for (int i = 0; i < 4; ++i) {
        const int value = __float2int_rn(v[i] * inv);
        bytes[i] = value;
        sum += value;
    }
    const int lane = threadIdx.x % 8;
    reinterpret_cast<Bytes*>(q)[dst * 8 + lane] = bytes;
    for (int d = 4; d; d >>= 1) sum += __shfl_xor(sum, d);
    if (lane == 0) {
        const float scale = amax * (1.f / 127.f);
        ds[dst] = __floats2half2_rn(scale, scale * float(sum));
    }
}
#endif

// Only the live columns of each MMA result are consumed.
template <int N, bool Vectorize = false>
__global__ void pack_input(const float* src, int8_t* q, Scale<N>* ds, int groups, int n, const float* up = nullptr) {
    const int wave = blockIdx.x * blockDim.y + threadIdx.y;
#ifdef GLIMMER_RDNA4_WMMA
    const int g = Vectorize ? wave * 4 + threadIdx.x / 8 : wave;
#else
    const int g = wave;
#endif
    if (g >= groups * n) return;
    const int t = g / groups, j = g % groups;
#ifdef GLIMMER_RDNA4_WMMA
    // Interleave all WMMA fragments for the same K group within a tile.
    const int dst = (t / N * groups + j) * N + t % N;
    // Use only half of the float2 scratch space for wide tiles. Q8_1
    // already rounds to half, so expanding after the load is lossless.
    auto* scales = reinterpret_cast<half2*>(ds);
    // Put the two K16 halves consumed by one lane next to each other.
    const int col = Vectorize ? (threadIdx.x % 8) * 4 : threadIdx.x;
    const int i = (col & 7) + (col & 8) * 2 + (col >> 4) * 8;
    if constexpr (Vectorize) {
        pack_four(src, up, g * 32 + i, q, scales, dst);
        return;
    }
#else
    const int dst = (t / 8 * groups + j) * (N == 1 ? 1 : 8) + t % 8;
    // Pair the two words consumed by the same lane of mma.m16n8k32.
    const int lane = threadIdx.x;
    const int i = lane % 4 + lane / 8 * 4 + (lane / 4 % 2) * 16;
    auto* scales = ds;
#endif
    const int index = g * 32 + i;
    float value = src[index];
#ifdef GLIMMER_RDNA4_WMMA
    if (up) value = swiglu_value(value, up[index]);
#endif
    tintero::q4k::store_q8_1_value(value, dst, q, scales);
}

// Decode streams each packed weight once. Keep cache space
// for the activations shared across output rows.
__device__ __forceinline__ uint4 stream(const uint4* p) {
#ifdef GLIMMER_RDNA4_WMMA
    // Clang's non-temporal load takes a native vector.
    using Words = unsigned __attribute__((ext_vector_type(4)));
    return __builtin_bit_cast(uint4, __builtin_nontemporal_load(reinterpret_cast<const Words*>(p)));
#elif defined(STRATA_USE_HIP)
    return *p;
#else
    return __ldcs(p);
#endif
}

template <int J> __device__ __forceinline__ float2 factors(uint4 h) {
    const int lo = 8 * (J % 4);
    const int s = J < 4 ? (h.y >> lo) & 63 : ((h.w >> lo) & 15) | (((h.y >> lo) >> 6 & 3) << 4);
    const int m = J < 4 ? (h.z >> lo) & 63 : ((h.w >> (lo + 4)) & 15) | (((h.z >> lo) >> 6 & 3) << 4);
    return make_float2(__half2float(__ushort_as_half(h.x)) * s, __half2float(__ushort_as_half(h.x >> 16)) * m);
}

template <int N, int J>
__device__ __forceinline__ void accumulate(float (&sum)[N > 8 ? N / 8 : 1][4], uint4 words, uint4 low, uint4 high,
                                           const int8_t* x, const Scale<N>* ds, int k, int b, int lane) {
    constexpr int shift = (J % 2) * 4;
    constexpr uint32_t mask = 0x0f0f0f0f;
    const uint32_t a[] = {(words.x >> shift) & mask, (words.y >> shift) & mask, (words.z >> shift) & mask,
                          (words.w >> shift) & mask};
    const float2 s[] = {factors<J>(low), factors<J>(high)};
#pragma unroll
    for (int t = 0; t < (N > 8 ? N / 8 : 1); ++t) {
        const int idx = (t * (k / 32) + 8 * b + J) * (N == 1 ? 1 : 8);
        const auto input = reinterpret_cast<const uint2*>(x)[(idx + (N == 1 ? 0 : lane / 4)) * 4 + lane % 4];
        int32_t dot[4] = {};
        ik2::k::mma16832_s8(dot, a, input.x, input.y);
        struct alignas(2 * sizeof(Scale<N>)) Pair {
            Scale<N> values[2];
        };
        Pair scales;
        if constexpr (N == 1)
            scales.values[0] = ds[idx];
        else
            scales = reinterpret_cast<const Pair*>(ds + idx)[lane % 4];
#pragma unroll
        for (int c = 0; c < (N == 1 ? 1 : 2); ++c) {
            float2 d;
            if constexpr (N > 16)
                d = scales.values[c];
            else
                d = __half22float2(scales.values[c]);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                auto& acc = sum[t][2 * r + c];
                acc = fmaf(s[r].x * d.x, float(dot[2 * r + c]), fmaf(-s[r].y, d.y, acc));
            }
        }
    }
}

struct Projections {
    struct Part {
        const PackedTile* weights;
        float* output;
        int rows;
    } parts[4];
    int count;
};

enum class ProjectionSchedule { Default, Stream, StreamStaged, Vocabulary };

#ifdef GLIMMER_RDNA4_WMMA
// One wave accumulates one of the four K splits for 16 output rows.
template <int N, ProjectionSchedule Schedule>
__device__ __forceinline__ void project_split(const PackedTile* w, int tile_id, int warp, const int8_t* x,
                                              const half2* scales, int k, float* sum) {
    const int lane = threadIdx.x;
    constexpr bool stream_tile = Schedule == ProjectionSchedule::Stream || Schedule == ProjectionSchedule::StreamStaged;
    constexpr bool stage_weights = N >= 32 || Schedule == ProjectionSchedule::StreamStaged;
    // The wide vocabulary projection benefits from keeping fewer fragments live.
    constexpr bool late_input = N >= 32 || Schedule == ProjectionSchedule::Vocabulary;
    // For N < 16 both half-waves participate, but only the first stores results.
    using Bytes = int __attribute__((ext_vector_type(2)));
    using Sums = int __attribute__((ext_vector_type(8)));
    constexpr int stride = N < 16 ? N : 16;
    constexpr int count = N == 1 ? 1 : 8;
    // Reuse each weight fragment across all 16-token groups in the tile.
    constexpr int groups = N / stride;
    static_assert(groups * stride == N);
    const int row = lane % 16, half_wave = lane / 16;
    auto input_at = [&](int idx) {
        return reinterpret_cast<const Bytes*>(x) + (idx + row % stride) * 4 + half_wave * 2;
    };
    const int blocks = k / 256;
    for (int b = warp; b < blocks; b += 4) {
        const auto& tile = w[tile_id * blocks + b];
        const uint4 header = N == 1 || stream_tile ? stream(&tile.header[row]) : tile.header[row];
        uint4 weights[4];
        if constexpr (stage_weights) {
#pragma unroll
            for (int p = 0; p < 4; ++p)
                weights[p] = stream_tile ? stream(&tile.weights[p][lane]) : tile.weights[p][lane];
        }
        // Unpack all eight Q4_K scales and minima four bytes at a time.
        // The high two bits of each low-group byte belong to groups 4..7.
        const uint32_t scales_lo = header.y & 0x3f3f3f3f;
        const uint32_t minima_lo = header.z & 0x3f3f3f3f;
        const uint32_t scales_hi = (header.w & 0x0f0f0f0f) | ((header.y >> 2) & 0x30303030);
        const uint32_t minima_hi = ((header.w >> 4) & 0x0f0f0f0f) | ((header.z >> 2) & 0x30303030);
        struct Fragment {
            Bytes x[2];
            half2 ds[count];
        };
        auto add = [&]<int J>(uint4 words, const Fragment (&frags)[groups]) {
            constexpr int shift = J % 2 * 4;
            constexpr unsigned mask = 0x0f0f0f0f;
            const Bytes w0{int(words.x >> shift & mask), int(words.y >> shift & mask)};
            const Bytes w1{int(words.z >> shift & mask), int(words.w >> shift & mask)};
            constexpr int offset = (J % 4) * 8;
            const int scale = ((J < 4 ? scales_lo : scales_hi) >> offset) & 255;
            const int minimum = ((J < 4 ? minima_lo : minima_hi) >> offset) & 255;
            const float2 s = make_float2(__half2float(__ushort_as_half(header.x)) * scale,
                                         __half2float(__ushort_as_half(header.x >> 16)) * minimum);
#pragma unroll
            for (int g = 0; g < groups; ++g) {
                Bytes input[2];
                if constexpr (late_input && J % 2) {
                    // Load the high nibble's activations at use. Only the
                    // 64-token tile needs a scheduling barrier between nibbles.
                    const int idx = (8 * b + J) * N + g * stride;
                    __builtin_memcpy(input, input_at(idx), sizeof(input));
                } else {
                    __builtin_memcpy(input, frags[g].x, sizeof(input));
                }
                const auto& ds_tile = frags[g].ds;
                Sums dot{};
                if constexpr (N == 1) {
                    int d = __dp4a(w0[0], input[0][0], 0);
                    d = __dp4a(w0[1], input[0][1], d);
                    d = __dp4a(w1[0], input[1][0], d);
                    d = __dp4a(w1[1], input[1][1], d);
                    dot[0] = d + __shfl_xor(d, 16);
                } else {
                    // Activations on the left give consecutive output rows per token.
                    const Sums lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, input[0], true, w0, Sums{}, false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, input[1], true, w1, lo, false);
                }
#pragma unroll
                for (int i = 0; i < count; ++i) {
                    const float2 d = __half22float2(ds_tile[i]);
                    float& acc = sum[g * count + i];
                    acc = fmaf(s.x * d.x, float(dot[i]), fmaf(-s.y, d.y, acc));
                }
            }
        };
        auto pair = [&]<int P>() {
            // Stage both sets of Q8_1 scales. The compiler barriers limit
            // live fragments without synchronizing waves.
            if constexpr (N >= 32) __builtin_amdgcn_sched_barrier(0);
            uint4 words;
            if constexpr (stage_weights)
                words = weights[P];
            else if constexpr (N == 1 || stream_tile)
                words = stream(&tile.weights[P][lane]);
            else
                words = tile.weights[P][lane];
            Fragment frags[2][groups];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int g = 0; g < groups; ++g) {
                    auto& frag = frags[j][g];
                    const int group = 8 * b + P * 2 + j;
                    const int idx = group * N + g * stride;
                    if (!late_input || j == 0) __builtin_memcpy(frag.x, input_at(idx), sizeof(frag.x));
                    const int first = stride == 16 ? half_wave * 8 : 0;
                    __builtin_memcpy(frag.ds, scales + idx + first, sizeof(frag.ds));
                }
            }
            if constexpr (N >= 32) __builtin_amdgcn_sched_barrier(0);
            add.template operator()<2 * P>(words, frags[0]);
            if constexpr (N == 64) __builtin_amdgcn_sched_barrier(0);
            add.template operator()<2 * P + 1>(words, frags[1]);
        };
        pair.template operator()<0>();
        pair.template operator()<1>();
        pair.template operator()<2>();
        pair.template operator()<3>();
    }
}
#endif

#ifdef STRATA_USE_HIP
// Four 16-row tiles cover gate and up for one complete Q8_1 group.
// Each of the 16 waves first computes one tile and K split, then owns
// one token and quantizes all 32 SwiGLU results directly for down.
template <int N>
__global__ __launch_bounds__(512, 2) void gate_up_pack(const PackedTile* gate, const PackedTile* up,
                                                       const int8_t* x, const half2* scales, int k, int n,
                                                       int8_t* q_out, half2* ds_out) {
#ifdef GLIMMER_RDNA4_WMMA
    static_assert(N == 8 || N == 16);
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int tile = blockIdx.x * 2 + wave / 4 % 2;
    constexpr auto schedule = N == 8 ? ProjectionSchedule::Stream : ProjectionSchedule::Default;
    float sum[8] = {};
    project_split<N, schedule>(wave < 8 ? gate : up, tile, wave % 4, x, scales, k, sum);
    __shared__ float partial[16][8][32];
    for (int i = 0; i < 8; ++i) partial[wave][i][lane] = sum[i];
    __syncthreads();
    if (wave >= n) return;

    // Match pack_input's K16 interleave and projection's FP32 sum order.
    const int col = (lane & 7) + (lane & 8) * 2 + (lane >> 4) * 8;
    const int source = col % 16 + (wave / 8) * 16;
    float g = 0, u = 0;
    for (int split = 0; split < 4; ++split) {
        const int row = col / 16 * 4 + split;
        g += partial[row][wave % 8][source];
        u += partial[row + 8][wave % 8][source];
    }
    tintero::q4k::store_q8_1_value(swiglu_value(g, u), blockIdx.x * N + wave, q_out, ds_out);
#endif
}
#endif

// Every tile size uses the same four K splits and FP32 sum order so
// verification agrees with greedy decoding. Consecutive CTAs reuse the
// same weights across prompt chunks. Wider tiles need more registers.
// Streaming schedules use a single token tile. The packed matrix is read once,
// so keep the cache available for quantized activations and their scales.
template <int N, ProjectionSchedule Schedule = ProjectionSchedule::Default>
__global__ __launch_bounds__(128, (N > 32   ? 3
                                   : N > 16 ? 4
                                            : 8)) void projection(const __grid_constant__ Projections jobs,
                                                                  const int8_t* __restrict__ x,
                                                                  const Scale<N>* __restrict__ ds, int k, int chunks) {
    const int lane = threadIdx.x;
#ifdef GLIMMER_RDNA4_WMMA
    // The (32, 4) block assigns a whole wave to each K split. Keep its
    // index uniform so the compiler can use scalar registers for offsets.
    const int warp = N >= 32 ? __builtin_amdgcn_readfirstlane(threadIdx.y) : threadIdx.y;
#else
    const int warp = threadIdx.y;
#endif
    constexpr bool stream_tile = Schedule == ProjectionSchedule::Stream || Schedule == ProjectionSchedule::StreamStaged;
    const int chunk = stream_tile ? 0 : blockIdx.x % chunks;
    int tile_id = stream_tile ? blockIdx.x : blockIdx.x / chunks;
    int part = 0;
    while (part + 1 < jobs.count && tile_id >= jobs.parts[part].rows / 16) {
        tile_id -= jobs.parts[part].rows / 16;
        ++part;
    }
    const auto [w, output, rows] = jobs.parts[part];
    float* out = output + chunk * N * rows;
    x += chunk * N * k;
#ifdef GLIMMER_RDNA4_WMMA
    const auto* scales = reinterpret_cast<const half2*>(ds) + chunk * N * (k / 32);
    constexpr int stride = N < 16 ? N : 16;
    constexpr int count = N == 1 ? 1 : 8;
    constexpr int groups = N / stride;
    const int row = lane % 16, half_wave = lane / 16;
    // Let each lane transfer four adjacent token sums per LDS access
    // on prefill tiles. Each wave still reduces the four K splits in order.
    constexpr int pack = N >= 32 ? 4 : 1;
    __shared__ float partial[4][groups * count / pack][32][pack];
    float sum[groups * count] = {};
    project_split<N, Schedule>(w, tile_id, warp, x, scales, k, sum);
    for (int i = 0; i < count * groups; ++i) partial[warp][i / pack][lane][i % pack] = sum[i];
    __syncthreads();
    if (half_wave * 8 < stride) {
#pragma unroll
        for (int u = warp; u < count * groups / pack; u += 4) {
#pragma unroll
            for (int v = 0; v < pack; ++v) {
                const int i = u * pack + v;
                float total = 0;
                for (int j = 0; j < 4; ++j) total += partial[j][u][lane][v];
                out[(half_wave * 8 + (i / count) * stride + i % count) * rows + tile_id * 16 + row] = total;
            }
        }
    }
#else
    ds += chunk * N * (k / 32);
    constexpr int tiles = N > 8 ? N / 8 : 1;
    const int row = tile_id * 16 + lane / 4, col = lane % 4;
    const int blocks = k / 256;
    float sum[tiles][4] = {};
    for (int b = warp; b < blocks; b += 4) {
        const auto& tile = w[tile_id * blocks + b];
        const uint4 lo = stream(&tile.header[lane / 4]), hi = stream(&tile.header[lane / 4 + 8]);
        auto pair = [&]<int P>() {
            const uint4 words = stream(&tile.weights[P][lane]);
            accumulate<N, P * 2>(sum, words, lo, hi, x, ds, k, b, lane);
            accumulate<N, P * 2 + 1>(sum, words, lo, hi, x, ds, k, b, lane);
        };
        pair.template operator()<0>();
        pair.template operator()<1>();
        pair.template operator()<2>();
        pair.template operator()<3>();
    }
    __shared__ float partial[4][tiles][4][32];
    for (int t = 0; t < tiles; ++t)
        for (int i = 0; i < 4; ++i) partial[warp][t][i][lane] = sum[t][i];
    __syncthreads();
    if (N == 1 && (col || warp % 2)) return;
    for (int t = 0; t < tiles; ++t) {
        float total = 0;
        for (int i = 0; i < 4; ++i) total += partial[i][t][warp][lane];
        out[(8 * t + 2 * col + warp % 2) * rows + row + 8 * (warp / 2)] = total;
    }
#endif
}

} // namespace glimmer
