#pragma once

#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "model.hpp"
#include "mxfp4.cuh"
#include "../ik2/ik2_iq_tables.h"
#include "../qwen4/iq_lowbit.cuh"

namespace nemo {
#if defined(__gfx1201__) || defined(__gfx1151__)
using WmmaBytes = int __attribute__((ext_vector_type(2)));
using WmmaDots = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int wmma_token(int t, int half_wave) {
#if defined(__gfx1151__)
    return 2*t + half_wave;
#else
    return t + half_wave*8;
#endif
}

__device__ __forceinline__ WmmaDots wmma_product(WmmaBytes a, WmmaBytes b, int active_half = -1) {
#if defined(__gfx1151__)
    // RDNA 3 duplicates each K16 fragment in both halves of a wave.
    using Fragment = int __attribute__((ext_vector_type(4)));
    const int lane = threadIdx.x % 16;
    Fragment x, y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int from = lane + (i/2)*16;
        x[i] = active_half < 0 || i/2 == active_half ? __shfl(a[i%2], from, 32) : 0;
        y[i] = __shfl(b[i%2], from, 32);
    }
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x, true, y, WmmaDots{}, false);
#else
    if (active_half >= 0 && threadIdx.x/16 != active_half) a = WmmaBytes{};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, WmmaDots{}, false);
#endif
}
#endif
namespace iq = qwen4::iq_lowbit;
static __device__ const uint32_t grid3[256] = {IK2_IQ3XXS_GRID};

__device__ __forceinline__ float sum_warp(float x) {
    for (int j = 16; j; j >>= 1) x += __shfl_xor_sync(0xffffffff, x, j);
    return x;
}

__device__ __forceinline__ float max_warp(float x) {
    for (int j = 16; j; j >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, j));
    return x;
}

__device__ __forceinline__ void quantize_value(float f, int8_t* q, half* scales, int i) {
    const float a = max_warp(fabsf(f));
    q[i] = a == 0 ? 0 : __float2int_rn(f * (127.0f / a));
    if (!(i & 31)) scales[i / 32] = __float2half(a / 127);
}

__global__ void quantize(const float* x, int8_t* q, half* scales, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) quantize_value(x[i], q, scales, i);
}

__device__ __forceinline__ uint32_t load4(const uint8_t* p) {
    return iq::ld_u16_aligned2(p) | (iq::ld_u16_aligned2(p + 2) << 16);
}

__device__ __forceinline__ int dot4(int a, const int8_t* x, int acc = 0) {
    return __dp4a(a, *reinterpret_cast<const int*>(x), acc);
}

__device__ __forceinline__ int signed6(uint32_t q) {
    return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

__device__ __forceinline__ int q6_offset(int lane) {
    return (lane >> 4) * 128 + ((lane >> 3) & 1) * 32 + 4 * (lane & 7);
}

__device__ __forceinline__ void unpack_q6(const uint8_t* p, int lane, int offset,
                                           uint32_t& a, uint32_t& c, float& da, float& dc) {
    const int h = lane >> 4, sub = (lane >> 3) & 1, off = 4 * (lane & 7);
    const uint32_t lo = load4(p + 64 * h + 32 * sub + off);
    const uint32_t hi = load4(p + 128 + 32 * h + off) >> (2 * sub);
    a = signed6((lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4));
    c = signed6(((lo >> 4) & 0x0f0f0f0f) | (hi & 0x30303030));
    const float d = iq::ld_half_aligned2(p + 208);
    da = d * int8_t(p[192 + offset / 16]);
    dc = d * int8_t(p[196 + offset / 16]);
}

#ifdef STRATA_USE_HIP
// Overlap loads from four blocks without changing the order of the two
// products per lane, the accumulation across blocks or the Wave32 reduction.
// A verification pair shares unpacked weights, never accumulators.
template<int N>
__device__ __forceinline__ void q6_rows(const uint8_t* p, int cols, const int8_t* x, const half* scales,
                                         float (&sum)[N]) {
    const int lane = threadIdx.x, offset = q6_offset(lane);
    // Wider windows need more live accumulators per unpacked weight.
#if defined(__gfx1151__)
    // Beyond four rows the second unpack overlaps too many live dot products.
    constexpr int q6_unroll = N > 4 ? 1 : 2;
#else
    constexpr int q6_unroll = N > 2 ? 2 : 4;
#endif
    #pragma unroll q6_unroll
    for (int b = 0; b < cols; b += 256, p += 210) {
        uint32_t a, c;
        float da, dc;
        unpack_q6(p, lane, offset, a, c, da, dc);
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            const int i = t*cols + b + offset, j = i + 64;
            sum[t] += (da * __half2float(scales[i / 32])) * dot4(a, x + i);
            sum[t] += (dc * __half2float(scales[j / 32])) * dot4(c, x + j);
        }
    }
    #pragma unroll
    for (int t = 0; t < N; ++t) sum[t] = sum_warp(sum[t]);
}

__device__ __forceinline__ float q6_gemv(const uint8_t* p, int cols, const int8_t* x, const half* scales) {
    float sum[1] = {};
    q6_rows(p, cols, x, scales, sum);
    return sum[0];
}

// Preserve the two dot4 operations and the same lane reduction as project<8>.
template<int N, int Type>
__device__ __forceinline__ void dense_rows(const uint8_t* w, int row, int cols, const int8_t* x, const half* scales,
                                            float (&sum)[N]) {
    if constexpr (Type == 14) {
#if defined(__gfx1151__)
        row = __builtin_amdgcn_readfirstlane(row);
#endif
        q6_rows(w + row*(cols/256*210), cols, x, scales, sum);
    } else {
        static_assert(Type == 8);
        const int lane = threadIdx.x;
        const uint8_t* p = w + row*(cols/32*34) + (lane>>2)*34;
        constexpr int q8_unroll = N > 2 ? 2 : 4;
        #pragma unroll q8_unroll
        for (int i = lane*8; i < cols; i += 256, p += 272) {
            const uint8_t* bytes = p + 2 + (lane&3)*8;
            const auto a = load4(bytes), c = load4(bytes+4);
            const float d = iq::ld_half_aligned2(p);
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                const int j = t*cols + i;
                const int dot = dot4(c, x+j+4, dot4(a, x+j));
                sum[t] += __half2float(scales[j/32]) * (d * dot);
            }
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) sum[t] = sum_warp(sum[t]);
    }
}

template<int N, int Type>
__device__ __forceinline__ void dense_store(const uint8_t* w, int cols, const int8_t* x, const half* scales,
                                          float* y, int rows, int row) {
    float sum[N] = {};
    dense_rows<N,Type>(w, row, cols, x, scales, sum);
    #pragma unroll
    for (int t = 0; t < N; ++t)
        if (!threadIdx.x) y[t*rows + row] = sum[t];
}

template<class Run>
inline void dispatch_rows(int n, Run run) {
    switch (n) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
    default: throw std::invalid_argument("invalid verification width");
    }
}

template<int N, int Type>
__global__ void project_dense_decode(const uint8_t* w, int cols, const int8_t* x, const half* scales,
                                  float* y, int rows) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row < rows) dense_store<N,Type>(w, cols, x, scales, y, rows, row);
}

struct DecodeTarget {
    const uint8_t* weights;
    float* output;
    int rows;
};

// The small Q8_0 matrices share the projection input. Run them first so that
// their latency overlaps the much larger Q/K/V and gate projections.
template<int N, int Type>
__global__ void project_group(const int8_t* x, const half* scales,
                                 DecodeTarget q, DecodeTarget k, DecodeTarget v, DecodeTarget gate,
                                 DecodeTarget aux, DecodeTarget second, DecodeTarget index) {
    int row = blockIdx.x * 4 + threadIdx.y;
    // The sparse index query has its own layer-normalized input.
    if (row < index.rows) {
        aux = index;
        x += N*width;
        scales += N*width/32;
    } else {
        row -= index.rows;
    }
    if (row < aux.rows + second.rows) {
        const bool first = row < aux.rows;
        const auto target = first ? aux : second;
        if (!first) row -= aux.rows;
        dense_store<N,8>(target.weights, width, x, scales, target.output, target.rows, row);
        return;
    }
    row -= aux.rows + second.rows;
    DecodeTarget target;
    if (row < q.rows) {
        target = q;
    } else if (row < q.rows + k.rows) {
        row -= q.rows;
        target = k;
    } else if (row < q.rows + k.rows + v.rows) {
        row -= q.rows + k.rows;
        target = v;
    } else {
        row -= q.rows + k.rows + v.rows;
        target = gate;
    }
    dense_store<N,Type>(target.weights, width, x, scales, target.output, target.rows, row);
}

__device__ __forceinline__ float router_weight(float value) { return value; }
__device__ __forceinline__ float router_weight(uint16_t value) { return __uint_as_float(uint32_t(value) << 16); }

template<int N, class T>
__device__ __forceinline__ void router_rows(int row, const float* routed_input, const T* router, float* logits) {
    float sum[N] = {};
    #pragma unroll 16
    for (int k = threadIdx.x; k < width; k += 32) {
        const float weight = router_weight(router[row*width+k]);
        #pragma unroll
        for (int t = 0; t < N; ++t)
            sum[t] = fmaf(weight, routed_input[t*width+k], sum[t]);
    }
    #pragma unroll
    for (int t = 0; t < N; ++t) {
        const float value = sum_warp(sum[t]);
        if (!threadIdx.x) logits[t*experts+row] = value;
    }
}

template<int N>
__global__ void route_decode(const float* x, const float* w, float* logits) {
    router_rows<N>(blockIdx.x*4+threadIdx.y, x, w, logits);
}

// Shared FFN and latent compression use different inputs of equal width.
template<int N>
__global__ void quantize_pair(const float* shared, const float* routed, int8_t* q, half* scales) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    quantize_value(i < N*width ? shared[i] : routed[i-N*width], q, scales, i);
}

template<bool Router, int N, int Type>
__global__ void project_pair(const int8_t* x, const half* scales, DecodeTarget up, DecodeTarget compress,
                                const float* routed_input, const float* router, float* logits) {
    int row = blockIdx.x * 4 + threadIdx.y;
    if constexpr (Router) {
        // Start the longer FP32 dots first. Keep the 96 FMAs per lane
        // and the XOR reduction of route_logits, including the FP32 input.
        if (row < experts) {
            router_rows<N>(row, routed_input, router, logits);
            return;
        }
        row -= experts;
    }
    const bool routed = row >= up.rows;
    const auto target = routed ? compress : up;
    if (routed) row -= up.rows;
    const int offset = routed ? N*width : 0;
    dense_store<N,Type>(target.weights, width, x+offset, scales+offset/32, target.output, target.rows, row);
}
#endif

// Negative IDs are internal dense layouts, never GGUF tensor types.
constexpr int packed_iq3_xxs = -18, packed_iq3_s = -21;
struct PackedIQ3 {
    uint32_t values[32];
    float scale;
    uint32_t subscales;
};
static_assert(sizeof(PackedIQ3) == 136);

__device__ __forceinline__ float activation(float value) {
    const float f = 16.0f * tanhf(fmaxf(value, 0.0f) / 16.0f);
    return f * f;
}

template<int Type>
constexpr int expert_block =
    Type == packed_iq3_s || Type == packed_iq3_xxs ? sizeof(PackedIQ3) :
    Type == 10 ? 84 : Type == 16 ? 66 : Type == 17 ? 74 : Type == 18 ? 98 :
    Type == 19 ? 50 : Type == 21 ? 110 : Type == 22 ? 82 : Type == 29 ? 56 : 0;

// IQ1 grid values are -1, 0 or 1. Fold the signed 1/8 offset into
// each byte so both halves can use the same integer dot product as IQ2.
__device__ __forceinline__ uint32_t iq1_bytes(uint32_t grid, bool negative) {
    const unsigned biased = ((grid & 0x1f1f1f1fu) << 3) ^ 0x80808080u;
    return (negative ? biased - 0x01010101u : biased + 0x01010101u) ^ 0x80808080u;
}

template<int Type, bool Permute = false>
__device__ __forceinline__ void unpack_expert(const uint8_t* p, int lane, uint32_t& a, uint32_t& c,
                                               float& da, float& minus) {
#ifdef STRATA_USE_HIP
    if constexpr (Type == packed_iq3_xxs || Type == packed_iq3_s) {
        const auto& block = *reinterpret_cast<const PackedIQ3*>(p);
        const uint32_t v = block.values[lane];
        if constexpr (Type == packed_iq3_xxs) {
            // Eight negative and eight positive levels, from -62 to 62.
            auto decode = [](uint32_t x) {
                const uint32_t idx = x & 0x07070707u;
                const uint32_t neg = __builtin_amdgcn_perm(0xfcf4ece4u, 0xdcd4ccc2u, idx);
                const uint32_t pos = __builtin_amdgcn_perm(0x3e342c24u, 0x1c140c04u, idx);
                return __builtin_amdgcn_perm(pos, neg, 0x03020100u | ((x >> 1) & 0x04040404u));
            };
            a = decode(v);
            c = decode(v >> 4);
        } else {
            // Odd levels from -15 to 15.
            a = ((v & 0x0f0f0f0fu) * 2 + 0x71717171u) ^ 0x80808080u;
            c = (((v >> 4) & 0x0f0f0f0fu) * 2 + 0x71717171u) ^ 0x80808080u;
        }
        da = block.scale * (1 + 2*((block.subscales >> (lane & ~3)) & 15));
    } else
#endif
    if constexpr (Type == 10) {
        const auto* part = p + 16 + (lane >> 4) * 32 + (lane & 3) * 8;
        const int shift = 2 * ((lane >> 2) & 3);
        a = (load4(part) >> shift) & 0x03030303;
        c = (load4(part + 4) >> shift) & 0x03030303;
        const int sc = p[lane >> 1];
        da = iq::ld_half_aligned2(p + 80) * (sc & 15);
        minus = iq::ld_half_aligned2(p + 82) * (sc >> 4);
    } else if constexpr (Type == 19) {
        const unsigned high = iq::ld_u16_aligned2(p + 34 + 2*(lane/4));
        const int idx = p[2+lane] | (((high >> (3*(lane%4))) & 7) << 8);
        const uint64_t grid = __ldg(iq::d_iq1s_grid + idx);
        da = iq::ld_half_aligned2(p) * (2*((high >> 12) & 7)+1) * .125f;
        a = iq1_bytes(uint32_t(grid), high & 0x8000);
        c = iq1_bytes(uint32_t(grid >> 32), high & 0x8000);
    } else if constexpr (Type == 18) {
        const uint32_t aux = load4(p + 66 + (lane >> 2) * 4);
        const uint32_t signs = iq::signs8((aux >> ((lane & 3) * 7)) & 127);
        a = iq::sign_u8x4_i8<Permute>(grid3[p[2 + 2 * lane]], signs);
        c = iq::sign_u8x4_i8<Permute>(grid3[p[3 + 2 * lane]], signs >> 4);
        da = iq::ld_half_aligned2(p) * (.5f + float(aux >> 28)) * .5f;
    } else {
        int32_t lo, hi;
        float delta;
        iq::decode8_i8<Type, Permute>(p, lane, da, lo, hi, delta);
        if constexpr (Type == 29) {
            da *= .125f;
            a = iq1_bytes(lo, delta < 0);
            c = iq1_bytes(hi, delta < 0);
        } else {
            a = lo;
            c = hi;
        }
    }
}

#ifdef STRATA_USE_HIP
// Both IQ3 formats use 16 signed levels. Index them in ascending order
// and retain each original four-bit scale and a shared block multiplier.
template<int Type>
__global__ void repack_iq3(const uint8_t* src, PackedIQ3* dst) {
    const int lane = threadIdx.x;
    uint32_t a, c;
    float d, minus = 0;
    unpack_expert<Type>(src+blockIdx.x*expert_block<Type>, lane, a, c, d, minus);
    // Bias before adding to prevent carry between signed bytes.
    auto nibble = [](uint32_t v) {
        if constexpr (Type == 18) return (((v ^ 0x80808080u) - 0x40404040u) >> 3) & 0x0f0f0f0fu;
        return (((v ^ 0x80808080u) - 0x71717171u) >> 1) & 0x0f0f0f0fu;
    };
    auto& block = dst[blockIdx.x];
    block.values[lane] = nibble(a) | (nibble(c) << 4);
    if (!lane) {
        const auto* p = src + blockIdx.x*expert_block<Type>;
        uint32_t sc = 0;
        if constexpr (Type == 18) {
            for (int k = 0; k < 8; ++k) sc |= (load4(p+66+4*k) >> 28) << (4*k);
        } else sc = load4(p+106);
        block.scale = iq::ld_half_aligned2(p) * (Type == 18 ? .25f : 1.f);
        block.subscales = sc;
    }
}

// Each wave unpacks one dense row once for the full verification window.
template<int Type, int N>
__global__ void project_iq_dense(const uint8_t* w, int cols, const int8_t* x, const half* scales,
                                 float* y, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    auto* p = w + row * (cols/256 * expert_block<Type>);
    float sums[N] = {};
    #pragma unroll 2
    for (int b = 0; b < cols; b += 256, p += expert_block<Type>) {
        uint32_t a, c;
        float d, minus = 0;
        unpack_expert<Type, true>(p, threadIdx.x, a, c, d, minus);
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            const int i = t*cols + b + 8*threadIdx.x;
            const float value = d * dot4(c, x+i+4, dot4(a, x+i));
            sums[t] += __half2float(scales[i/32]) * value;
        }
    }
    #pragma unroll
    for (int t = 0; t < N; ++t) {
        const float sum = sum_warp(sums[t]);
        if (!threadIdx.x) y[t*rows + row] = sum;
    }
}

// On Strix Halo a block reuses the same quantized inputs for 16 rows.
// Each wave decodes two native IQ rows, preserving the per-row reduction.
template<int Type, int N>
__global__ void project_iq_shared(const uint8_t* w, const int8_t* x, const half* scales,
                                 float* y, int rows) {
    constexpr int cols = width;
    constexpr int R = 2;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y)*R;
    __shared__ uint4 local_x[N*width/16];
    __shared__ float local_s[N*width/32];
    const int tid = threadIdx.y*32 + threadIdx.x;
    for (int i = tid; i < N*cols/16; i += 256)
        local_x[i] = reinterpret_cast<const uint4*>(x)[i];
    for (int i = tid; i < N*cols/32; i += 256)
        local_s[i] = __half2float(scales[i]);
    __syncthreads();
    if (row >= rows) return;
    x = reinterpret_cast<const int8_t*>(local_x);
    const int stride = cols/256 * expert_block<Type>;
    auto* p = w + row * stride;
    float sums[R][N] = {};
    #pragma unroll 2
    for (int b = 0; b < cols; b += 256, p += expert_block<Type>) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t a, c;
            float d, minus = 0;
            unpack_expert<Type, true>(p+r*stride, threadIdx.x, a, c, d, minus);
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                const int i = t*cols + b + 8*threadIdx.x;
                const float value = d * dot4(c, x+i+4, dot4(a, x+i));
                sums[r][t] += local_s[i/32] * value;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            const float sum = sum_warp(sums[r][t]);
            if (!threadIdx.x) y[t*rows + row+r] = sum;
        }
    }
}

// Share weights across two tokens routed to the same expert. Keep each
// logical lane and each original route slot independent for exact rollback.
template<int Type, int Cols, int Count, bool Fuse = false>
__device__ __forceinline__ void iq_slots(int slot, int second, const uint8_t* const* routes, const int8_t* x,
                                         const half* scales, float* y, int8_t* q = nullptr, half* ds = nullptr) {
    static_assert(Count == 1 || Count == 2);
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr int parts = 4;
    constexpr int blocks_per_iteration = Cols == latent ? 3 : 2;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int start = Cols == latent ? (slot/selected)*Cols : slot*Cols;
    const int next = Cols == latent ? (second/selected)*Cols : second*Cols;
    const auto* p = routes[slot] + row * (Cols/256 * expert_block<Type>);
    float sums[Count][parts] = {};
    #pragma unroll blocks_per_iteration
    for (int b = 0; b < Cols; b += 256, p += expert_block<Type>) {
        #pragma unroll
        for (int j = 0; j < parts; ++j) {
            const int g = threadIdx.x * parts + j;
            uint32_t a, c;
            float d, minus = 0;
            unpack_expert<Type, true>(p, g, a, c, d, minus);
            const int i = start + b + 8*g;
            const float value = d * dot4(c, x+i+4, dot4(a, x+i));
            sums[0][j] += __half2float(scales[i/32]) * value;
            if constexpr (Count == 2) {
                const int k = next + b + 8*g;
                const float v = d * dot4(c, x+k+4, dot4(a, x+k));
                sums[1][j] += __half2float(scales[k/32]) * v;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < Count; ++k) {
        auto& sum = sums[k];
        // Keep the 16, 8, 4, 2, 1 XOR tree. The low bits of the original
        // lane number are now register indices, so the final adds are local.
        #pragma unroll
        for (int dist = 16/parts; dist; dist /= 2) {
            #pragma unroll
            for (int j = 0; j < parts; ++j)
                sum[j] += __shfl_xor_sync(0xffffffff, sum[j], dist);
        }
        #pragma unroll
        for (int dist = parts/2; dist; dist /= 2) {
            #pragma unroll
            for (int j = 0; j < dist; ++j) sum[j] += sum[j+dist];
        }
        if constexpr (!Fuse) {
            if (!threadIdx.x) y[(k ? second : slot)*rows + row] = sum[0];
        }
    }
    if constexpr (Fuse) {
        // Eight lanes own one row. Exchange leaders through LDS to form
        // a contiguous group of 32 for the exact activation scale.
        __shared__ float tile[Count][32];
        if (!threadIdx.x) {
            #pragma unroll
            for (int k = 0; k < Count; ++k) tile[k][threadIdx.y] = sums[k][0];
        }
        __syncthreads();
        const int t = threadIdx.y * 8 + threadIdx.x, k = t / 32, c = t % 32;
        if (k < Count) {
            const int i = (k ? second : slot)*rows + blockIdx.x*32 + c;
            quantize_value(activation(tile[k][c]), q, ds, i);
        }
    }
}

template<int Type, int Cols>
__global__ void project_iq_decode(const uint8_t* const* routes, const int8_t* x, const half* scales, float* y) {
    iq_slots<Type,Cols,1>(blockIdx.y, 0, routes, x, scales, y);
}

template<int Type>
__global__ void project_iq_up_quant(const int* groups, const uint8_t* const* routes, const int8_t* x,
                                    const half* scales, int8_t* q, half* ds) {
    if (blockIdx.y >= groups[0]) return;
    const int slot = groups[1+2*blockIdx.y], second = groups[2+2*blockIdx.y];
    if (second < 0) iq_slots<Type,latent,1,true>(slot, 0, routes, x, scales, nullptr, q, ds);
    else iq_slots<Type,latent,2,true>(slot, second, routes, x, scales, nullptr, q, ds);
}

template<int Type, int Cols>
__global__ void project_iq_pairs(const int* groups, const uint8_t* const* routes, const int8_t* x, const half* scales, float* y) {
    if (blockIdx.y >= groups[0]) return;
    const int slot = groups[1+2*blockIdx.y], second = groups[2+2*blockIdx.y];
    if (second < 0) iq_slots<Type,Cols,1>(slot, 0, routes, x, scales, y);
    else iq_slots<Type,Cols,2>(slot, second, routes, x, scales, y);
}

template<int Type, int Tile, int Cols>
__device__ __forceinline__ void project_expert_tile(const int* group, const uint8_t* const* routed,
                                                    const int8_t* x, const half* scales, float* y);

#if defined(__gfx1201__) || defined(__gfx1151__)
template<int Type, bool Routed, int Waves = 4>
__device__ __forceinline__ void iq_tile(const uint8_t* p, int cols, int rows, int row, int input,
                                        const int* slots, int tokens, const int8_t* x, const half* scales, float* y) {
    const int lane = threadIdx.x, wave = threadIdx.y, half_wave = lane/16;
    static_assert(Waves == 4 || Waves == 8);
    constexpr int groups = 16/Waves;
    float sum[groups][2][8] = {};
    #pragma unroll 1
    for (int b = 0; b < cols; b += 256, p += expert_block<Type>) {
        #pragma unroll
        for (int g = 0; g < groups; ++g) {
            const int k = wave*2 + half_wave + g*2*Waves;
            uint32_t a, c;
            float d, minus = 0;
            unpack_expert<Type, Waves == 8>(p, k, a, c, d, minus);
            WmmaBytes act;
            const int i = input + b + k*8;
            __builtin_memcpy(&act, x+i, 8);
            const float scale = __half2float(scales[i/32]);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const WmmaDots dots = wmma_product(act, WmmaBytes{int(a), int(c)}, r);
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    sum[g][r][t] += __shfl_sync(0xffffffff, scale, wmma_token(t, half_wave)) * (d * dots[t]);
            }
        }
    }

    // Keep the original XOR tree. Eight waves move the distance-8
    // addition into LDS and halve the live accumulator count per lane.
    __shared__ float part[Waves][2][8][32];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if constexpr (Waves == 8) part[wave][r][t][lane] = sum[0][r][t] + sum[1][r][t];
            else part[wave][r][t][lane] = (sum[0][r][t]+sum[2][r][t]) + (sum[1][r][t]+sum[3][r][t]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int t = wave; t < 8; t += Waves) {
        float z[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v[Waves];
            #pragma unroll
            for (int j = 0; j < Waves; ++j) v[j] = part[j][r][t][lane];
            #pragma unroll
            for (int delta = Waves/2; delta; delta >>= 1) {
                #pragma unroll
                for (int j = 0; j < delta; ++j) v[j] += v[j+delta];
            }
            z[r] = v[0];
        }
        const int token = wmma_token(t, half_wave);
        const int slot = Routed ? slots[token] : int(blockIdx.y)*16 + token;
        if (Routed ? slot >= 0 : slot < tokens) y[slot*rows+row] = z[0]+z[1];
    }
}
#endif

template<int Type>
__global__ void project_dense_iq_tile(const uint8_t* weights, int cols, int rows, int tokens,
                                       const int8_t* x, const half* scales, float* y) {
#if defined(__gfx1201__) || defined(__gfx1151__)
    const int row = blockIdx.x*16 + threadIdx.x%16;
    const auto* p = weights + row*(cols/256*expert_block<Type>);
    const int input = min(tokens-1, int(blockIdx.y)*16 + int(threadIdx.x)%16)*cols;
    iq_tile<Type,false>(p, cols, rows, row, input, nullptr, tokens, x, scales, y);
#endif
}

// Four or eight Wave32 groups cover sixteen rows and sixteen routes of one expert.
// Split K16 into two masked products so the original eight-element integer
// dots are scaled separately. All supported IQ formats share each weight
// scale across at least 16 consecutive values.
template<int Type, int Cols, int Waves = 4>
__global__ void project_iq_wmma(const int* groups, const uint8_t* const* routed,
                                const int8_t* x, const half* scales, float* y) {
#if defined(__gfx1201__) || defined(__gfx1151__)
    if (blockIdx.y >= groups[0]) return;
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr int fanout = Cols == latent ? selected : 1;
    constexpr int stride = Cols/256*expert_block<Type>;
    const int lane = threadIdx.x;
    const int row = blockIdx.x*16 + lane%16;
    const int* slots = groups + 1 + 16*blockIdx.y;
    // Each expert's last group has a contiguous -1 suffix. Choose the
    // smallest direct tile for short tails, uniformly across the block
    // before any WMMA barriers. Both paths write the original route slots.
    if (slots[4] < 0) {
        if (threadIdx.y >= 4) return;
        if (slots[1] < 0) project_expert_tile<Type, 1, Cols>(slots, routed, x, scales, y);
        else if (slots[2] < 0) project_expert_tile<Type, 2, Cols>(slots, routed, x, scales, y);
        else project_expert_tile<Type, 4, Cols>(slots, routed, x, scales, y);
        return;
    }
    const uint8_t* p = routed[slots[0]] + row*stride;
    const int input = max(0, slots[lane%16])/fanout*Cols;
    iq_tile<Type,true,Waves>(p, Cols, rows, row, input, slots, 0, x, scales, y);
#endif
}

// A wave shares four output rows across Tile routes to the same expert.
// Reuse each unpacked weight across routes and each activation across rows.
// Keep the original accumulator order within each (row, route).
template<int Type, int Tile, int Cols>
__device__ __forceinline__ void project_expert_tile(const int* group, const uint8_t* const* routed,
                                                    const int8_t* x, const half* scales, float* y) {
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr int fanout = Cols == latent ? selected : 1;
    constexpr int stride = Cols/256 * expert_block<Type>;
    const int lane = threadIdx.x, row = (blockIdx.x*4 + threadIdx.y)*4;
    int slots[Tile];
    #pragma unroll
    for (int t = 0; t < Tile; ++t) slots[t] = group[t];
    const uint8_t* p = routed[slots[0]] + row*stride;
    float sum[4][Tile] = {};
    #pragma unroll 1
    for (int b = 0; b < Cols; b += 256, p += expert_block<Type>) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t a, c;
            float da, minus = 0;
            unpack_expert<Type>(p + r*stride, lane, a, c, da, minus);
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                // Padded slots read a safe input and never store a result.
                const int i = max(0, slots[t])/fanout * Cols + b + lane*8;
                float value = da * dot4(c, x + i + 4, dot4(a, x + i));
                if constexpr (Type == 10)
                    value -= minus * dot4(0x01010101, x + i + 4, dot4(0x01010101, x + i));
                sum[r][t] += __half2float(scales[i/32]) * value;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (slots[t] < 0) continue;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = sum_warp(sum[r][t]);
            if (!lane) y[slots[t]*rows + row + r] = v;
        }
    }
}

template<int Type, int Tile, int Cols>
__global__ void project_expert(const int* groups, const uint8_t* const* routed,
                               const int8_t* x, const half* scales, float* y) {
    if (blockIdx.y >= groups[0]) return;
    project_expert_tile<Type, Tile, Cols>(groups + 1 + blockIdx.y*Tile, routed, x, scales, y);
}
#endif

template<int Type, int Tile>
__global__ void project(const uint8_t* w, int cols, int rows, size_t stride, const int8_t* x,
                        const half* scales, float* y, int tokens, const uint8_t* const* routed, int fanout) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
#if defined(__gfx1201__) || defined(__gfx1151__)
    if constexpr (Type == 14 && Tile == 1) {
        // Only a single, unrouted vector uses this specialization.
        const float value = q6_gemv(w + row * stride, cols, x, scales);
        if (!lane) y[row] = value;
        return;
    }
#endif
    const int first = blockIdx.y * Tile;
    const uint8_t* p = (routed ? routed[first] : w) + row * stride;
    float sum[Tile] = {};
    for (int b = 0; b < cols; b += 256) {
        uint32_t a, c;
        float da, dc, minus = 0;
        int i = b + lane * 8, j = i + 4;
        if constexpr (Type == 14) {
            const int offset = q6_offset(lane);
            unpack_q6(p, lane, offset, a, c, da, dc);
            i = b + offset;
            j = i + 64;
            p += 210;
        } else if constexpr (Type == 8) {
            const auto* part = p + (lane >> 2) * 34;
            a = load4(part + 2 + (lane & 3) * 8);
            c = load4(part + 6 + (lane & 3) * 8);
            da = dc = iq::ld_half_aligned2(part);
            p += 272;
        } else if constexpr (Type == 39) {
            const int blk = lane >> 2, sub = lane & 3;
            mxfp4::decode_sub4(p + blk * mxfp4::kBlockBytes, sub, a, c, da);
            dc = da;
            i = b + blk * 32 + sub * 4;
            j = i + 16;
            p += 8 * mxfp4::kBlockBytes;
        } else {
            unpack_expert<Type>(p, lane, a, c, da, minus);
            p += expert_block<Type>;
        }
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (first + t >= tokens) break;
            const int offset = ((first + t) / fanout) * cols;
            const int8_t* q = x + offset;
            const float d = __half2float(scales[(offset + i) / 32]);
            if constexpr (Type == 14) {
                sum[t] += (da * d) * dot4(a, q + i);
                sum[t] += (dc * __half2float(scales[(offset + j) / 32])) * dot4(c, q + j);
            } else {
                float value = da * dot4(c, q + j, dot4(a, q + i));
                if constexpr (Type == 10)
                    value -= minus * dot4(0x01010101, q + j, dot4(0x01010101, q + i));
                sum[t] += d * value;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (first + t >= tokens) break;
        float v = sum_warp(sum[t]);
        if (!lane) y[(first + t) * rows + row] = v;
    }
}

__global__ void project_float(const float* w, const float* x, float* y, int rows) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += 32)
        sum = fmaf(w[row*width+i], x[blockIdx.y*width+i], sum);
    sum = sum_warp(sum);
    if (!threadIdx.x) y[blockIdx.y*rows+row] = sum;
}

__global__ void route_logits(const float* x, const float* w, float* result) {
    int r = blockIdx.x * 4 + threadIdx.y, t = blockIdx.y;
    float f = 0;
    for (int k = threadIdx.x; k < width; k += 32)
        f = fmaf(w[r * width + k], x[t * width + k], f);
    f = sum_warp(f);
    if (!threadIdx.x) result[t * experts + r] = f;
}

#ifdef STRATA_USE_HIP
// Interleave four expert or token rows so a lane can load them at the
// same K with a single float4. Pad the final token tile with its last row.
template<class T>
__global__ void pack_router(const float* x, const T* w, float4* packed, int tokens) {
    const int k = blockIdx.x*256 + threadIdx.x, row = blockIdx.y*4;
    auto load = [&](int i) {
        return row < experts ? router_weight(w[(row+i)*width + k])
                             : x[min(row-experts+i, tokens-1)*width + k];
    };
    packed[blockIdx.y*width + k] = make_float4(load(0), load(1), load(2), load(3));
}

// Each Wave32 computes a token-by-expert tile. Preserve the lane's sequence
// of 96 FP32 FMAs and the XOR tree of route_logits for every output.
template<int Rows, int Tokens, bool Packed, class T>
__global__ void route_logits_tile(const float* __restrict__ x, const T* __restrict__ w,
                                  float* __restrict__ result, int tokens) {
    const int row = (blockIdx.x*4 + threadIdx.y)*Rows, first = blockIdx.y*Tokens;
    float sum[Tokens][Rows] = {};
    #pragma unroll 2
    for (int k = threadIdx.x; k < width; k += 32) {
        float a[Rows], b[Tokens];
        if constexpr (Packed) {
            static_assert(Rows%4 == 0 && Tokens%4 == 0);
            #pragma unroll
            for (int i = 0; i < Rows; i += 4)
                __builtin_memcpy(a+i, w + (row+i)*width + 4*k, sizeof(float4));
            #pragma unroll
            for (int i = 0; i < Tokens; i += 4)
                __builtin_memcpy(b+i, x + (first+i)*width + 4*k, sizeof(float4));
        } else {
            #pragma unroll
            for (int i = 0; i < Rows; ++i) a[i] = router_weight(w[(row+i)*width + k]);
            #pragma unroll
            for (int i = 0; i < Tokens; ++i) b[i] = x[min(first+i,tokens-1)*width + k];
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) sum[t][r] = fmaf(a[r], b[t], sum[t][r]);
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (first+t >= tokens) break;
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float value = sum_warp(sum[t][r]);
            if (!threadIdx.x) result[(first+t)*experts + row+r] = value;
        }
    }
}

template<class T>
inline void route_prefill(const float* x, const T* w, float* scores, int capacity, int tokens,
                          cudaStream_t stream) {
    // The part of the score workspace beyond the logits is free until
    // selection completes. A later projection can reuse it on this stream.
    const int padded = (tokens+7)/8*8;
    if (tokens >= 128 && tokens*experts + (experts+padded)*width <= capacity) {
        float* packed = scores + tokens*experts;
        pack_router<<<dim3(width/256,(experts+padded)/4),256,0,stream>>>(
            x, w, reinterpret_cast<float4*>(packed), tokens);
        route_logits_tile<8,8,true><<<dim3(experts/32,padded/8),dim3(32,4),0,stream>>>(
            packed + experts*width, packed, scores, tokens);
    } else if (tokens >= 32) {
        route_logits_tile<4,4,false><<<dim3(experts/16,(tokens+3)/4),dim3(32,4),0,stream>>>(
            x, w, scores, tokens);
    } else {
        route_logits_tile<2,4,false><<<dim3(experts/8,(tokens+3)/4),dim3(32,4),0,stream>>>(
            x, w, scores, tokens);
    }
}

// Transpose each group of 16 tokens into the native gfx1201 WMMA layout.
// Each half-wave supplies eight consecutive K bytes per token. Keep scales
// contiguous across tokens, repeating the last valid token for tail lanes.
__global__ void pack_q6_input(const int8_t* q, const half* scales, int8_t* packed, half* ds,
                              int cols, int tokens) {
    const int first = blockIdx.y*16, t = threadIdx.y;
    const int k = (blockIdx.x*32 + threadIdx.x)*8;
    const int i = min(first+t, tokens-1)*cols + k;
    const int j = first*(cols/8) + (k/16)*32 + (threadIdx.x%2)*16 + t;
    reinterpret_cast<uint2*>(packed)[j] = reinterpret_cast<const uint2*>(q)[i/8];
    if (threadIdx.x%4 == 0) ds[first*(cols/32) + (k/32)*16 + t] = scales[i/32];
}

// One tile per wave and K block. The two half-waves share 16 pairs of
// FP32 factors. Keep these separate from the signed bytes for vector loads.
__global__ void pack_q6_weights(const uint8_t* w, int stride, uint4* packed, float2* scales) {
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int row = blockIdx.y*16 + lane%16;
    const uint8_t* p = w + size_t(row)*stride + blockIdx.x*210;
    uint4 v;
    float2 factors;
    const int src = wave*4 + (lane/16)*2;
    unpack_q6(p, src, q6_offset(src), v.x, v.z, factors.x, factors.y);
    unpack_q6(p, src+1, q6_offset(src), v.y, v.w, factors.x, factors.y);
    const int tile = (blockIdx.y*gridDim.x + blockIdx.x)*8 + wave;
    packed[tile*32 + lane] = v;
    if (lane < 16) scales[tile*16 + lane] = factors;
}

#if defined(__gfx1201__) || defined(__gfx1151__)
// One unmasked K16 product would round differently when scaled. Isolate
// the four original dot4s and keep a separate FP32 accumulator for each.
// Mask the activation so all four instructions use the same weight fragment.
__device__ __forceinline__ void q6_wmma_step(WmmaBytes x, WmmaBytes w, float d, const half* scales,
                                              float (&sum)[4][8]) {
    float factors[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) factors[t] = d * __half2float(scales[wmma_token(t, threadIdx.x/16)]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const WmmaBytes masked = threadIdx.x/16 == r/2
            ? WmmaBytes{r%2 ? 0 : x[0], r%2 ? x[1] : 0} : WmmaBytes{};
        const WmmaDots dots = wmma_product(masked, w);
        #pragma unroll
        for (int t = 0; t < 8; ++t) sum[r][t] += factors[t] * dots[t];
    }
}
#endif

// Eight waves cover 16 rows by 16 tokens. Wave v owns the partial sums
// of lanes 4*v through 4*v+3 in project_q6_tile.
template<bool Packed>
__global__ void project_q6_wmma(const uint8_t* __restrict__ w, int cols, int rows, int stride,
                                const int8_t* __restrict__ x, const half* __restrict__ scales,
                                float* __restrict__ y, int tokens, const float2* __restrict__ factors) {
#if defined(__gfx1201__) || defined(__gfx1151__)
    const int lane = threadIdx.x, wave = threadIdx.y, half_wave = lane/16;
    // Within each stripe, consecutive blocks reuse a packed weight tile.
    // Limit the activation working set as the grid advances through rows.
    const int first = (Packed ? blockIdx.z*gridDim.x + blockIdx.x : blockIdx.y)*16;
    if (Packed && first >= tokens) return;
    const int row = (Packed ? blockIdx.y : blockIdx.x)*16 + lane%16;
    const int k = q6_offset(4*wave);
    float sum[4][8] = {};
    #pragma unroll 1
    for (int b = 0; b < cols; b += 256) {
        WmmaBytes a, c;
        float da, dc;
        if constexpr (Packed) {
            const int tile = (blockIdx.y*(cols/256) + b/256)*8 + wave;
            const uint4 v = reinterpret_cast<const uint4*>(w)[tile*32 + lane];
            a = WmmaBytes{int(v.x), int(v.y)};
            c = WmmaBytes{int(v.z), int(v.w)};
            const float2 f = factors[tile*16 + lane%16];
            da = f.x;
            dc = f.y;
        } else {
            const uint8_t* p = w + size_t(row)*stride + (b/256)*210;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t lo, hi;
                const int src = wave*4 + half_wave*2 + j;
                unpack_q6(p, src, q6_offset(src), lo, hi, da, dc);
                a[j] = lo;
                c[j] = hi;
            }
        }
        const int i = first*cols + (b+k)*16 + lane*8;
        WmmaBytes x0, x1;
        __builtin_memcpy(&x0, x+i, 8);
        __builtin_memcpy(&x1, x+i+64*16, 8);
        const half* ds = scales + first*(cols/32) + ((b+k)/32)*16;
        q6_wmma_step(x0, a, da, ds, sum);
        q6_wmma_step(x1, c, dc, ds+32, sum);
    }

    // Transpose from waves owning K slices to waves owning tokens.
    // Reproduce sum_warp's XOR tree at distances 16, 8, 4, 2 and 1.
    __shared__ float part[8][4][8][32];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) part[wave][r][t][lane] = sum[r][t];
    }
    __syncthreads();
    float dot[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float z[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) z[j] = part[j][r][wave][lane];
        #pragma unroll
        for (int delta = 4; delta; delta >>= 1) {
            #pragma unroll
            for (int j = 0; j < delta; ++j) z[j] += z[j+delta];
        }
        dot[r] = z[0];
    }
    const int token = first + wmma_token(wave, half_wave);
    if (token < tokens) y[token*rows + row] = (dot[0]+dot[2]) + (dot[1]+dot[3]);
#endif
}

// Reuse each activation across adjacent rows and each Q6_K block across
// eight tokens. Keep the two dot products per lane in GGUF block order.
__global__ void project_q6_tile(const uint8_t* __restrict__ w, int cols, int rows, int stride,
                                const int8_t* __restrict__ x, const half* __restrict__ scales,
                                float* __restrict__ y, int tokens) {
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * 4;
    const int first = blockIdx.y * 8, lane = threadIdx.x, offset = q6_offset(lane);
    const uint8_t* p = w + size_t(row) * stride;
    float sums[4][8] = {};
    #pragma unroll 1
    for (int b = 0; b < cols; b += 256, p += 210) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t a, c;
            float da, dc;
            unpack_q6(p + r*stride, lane, offset, a, c, da, dc);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                // Repeat the last valid input in unused tokens of the final tile.
                const int i = min(first+t, tokens-1)*cols + b + offset;
                sums[r][t] += (da * __half2float(scales[i/32])) * dot4(a, x+i);
                sums[r][t] += (dc * __half2float(scales[i/32+2])) * dot4(c, x+i+64);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float value = sum_warp(sums[r][t]);
            if (!lane && first+t < tokens) y[(first+t)*rows + row+r] = value;
        }
    }
}
#endif

template<int Tile>
__global__ void project_bf16(const uint16_t* w, int cols, int rows, const float* x, float* y, int tokens) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const int first = blockIdx.y * Tile;
    const uint16_t* wr = w + static_cast<size_t>(row) * cols;
    float sum[Tile] = {};
    constexpr int unroll = Tile == 1 ? 16 : 4;
    #pragma unroll unroll
    for (int k = threadIdx.x; k < cols; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wr[k]) << 16);
        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            const int t = Tile == 1 ? first : min(first+i, tokens-1);
            sum[i] = fmaf(wf, x[t*cols+k], sum[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Tile; ++i) {
        const float value = sum_warp(sum[i]);
        if (!threadIdx.x && first+i < tokens) y[(first+i)*rows+row] = value;
    }
}

struct Projections {
    int8_t* q;
    half* scales;
    cudaStream_t stream = nullptr;
#ifdef STRATA_USE_HIP
    bool fast_decode = false;
    bool shared_iq = false;
    bool verifying = false;
    size_t q_capacity = 0;  // q elements, with one scale per 32 elements
    uint8_t* weight_scratch = nullptr;
    size_t weight_capacity = 0;  // bytes

    // The device schedule contains at most one tile per route, with at
    // most Tile-1 padding slots per expert. Avoid a host read of its size.
    template<int Tile, int Cols>
    void project_routes(int type, float* y, int count, const uint8_t* const* routes, const int* groups) const {
        constexpr int rows = Cols == latent ? hidden : latent;
        const int tiles = std::min(count, (count + experts*(Tile-1))/Tile);
        auto launch = [&]<int Type>() {
            if constexpr (Tile == 2 && Type != 10) {
                if (verifying) {
                    project_iq_pairs<Type, Cols><<<dim3(rows/16,tiles),dim3(8,16),0,stream>>>(
                        groups, routes, q, scales, y);
                    return;
                }
            }
            if constexpr (Tile == 16 && Type != 10) {
                if constexpr (Type == 16 || Type == 17 || Type == 18) {
                    if (shared_iq) {
                        project_iq_wmma<Type, Cols, 8><<<dim3(rows/16,tiles),dim3(32,8),0,stream>>>(
                            groups, routes, q, scales, y);
                        return;
                    }
                }
                project_iq_wmma<Type, Cols><<<dim3(rows/16,tiles),dim3(32,4),0,stream>>>(
                    groups, routes, q, scales, y);
            } else {
                project_expert<Type, Tile, Cols><<<dim3(rows/16,tiles),dim3(32,4),0,stream>>>(
                    groups, routes, q, scales, y);
            }
        };
        switch (type) {
        case 10: launch.template operator()<10>(); break;
        case 16: launch.template operator()<16>(); break;
        case 17: launch.template operator()<17>(); break;
        case 18: launch.template operator()<18>(); break;
        case 19: launch.template operator()<19>(); break;
        case 21: launch.template operator()<21>(); break;
        case 22: launch.template operator()<22>(); break;
        case 29: launch.template operator()<29>(); break;
        default: throw std::invalid_argument("unsupported Nano expert");
        }
    }

    bool decode_rows(int n) const {
        return fast_decode && (n == 1 || (verifying && n >= 2 && n <= (shared_iq ? 8 : 4)));
    }

    bool can_group(const Layer& b, int tokens, bool sparse) const {
        if (!decode_rows(tokens) || (b.q.type != 8 && b.q.type != 14) || b.q.type != b.k.type || b.v.type != b.q.type) return false;
        if (b.recurrent()) return b.gate.type == b.q.type && b.alpha.type == 8 && b.beta.type == 8;
        return b.index_k.type == 8 && (!sparse ||
            (b.index_proj.type == 8 && b.index_q.type == 8 && q_capacity >= 2*width*size_t(tokens)));
    }

    // The optional normalized query follows all N attention inputs.
    // Model validation fixes every output size here at a multiple of four.
    template<int N = 1>
    void grouped_decode(const Layer& b, float* query, float* key, float* value, float* gate,
                        float* aux, float* second, float* index) const {
        const Weight& a = b.recurrent() ? b.alpha : b.index_k;
        const Weight& z = b.recurrent() ? b.beta : b.index_proj;
        const int rows = b.q.rows + b.k.rows + b.v.rows + b.gate.rows + a.rows +
                         (second ? z.rows : 0) + (index ? b.index_q.rows : 0);
        auto launch = [&]<int Type>() {
            project_group<N,Type><<<rows/4, dim3(32,4), 0, stream>>>(q, scales, DecodeTarget{b.q.data, query, b.q.rows},
                DecodeTarget{b.k.data, key, b.k.rows}, DecodeTarget{b.v.data, value, b.v.rows},
                DecodeTarget{b.gate.data, gate, b.gate.rows}, DecodeTarget{a.data, aux, a.rows},
                DecodeTarget{z.data, second, second ? z.rows : 0},
                DecodeTarget{b.index_q.data, index, index ? b.index_q.rows : 0});
        };
        if (b.q.type == 8) launch.template operator()<8>();
        else launch.template operator()<14>();
    }

    bool can_pair(const Layer& b, int tokens) const {
        return decode_rows(tokens) && b.routed() && (b.up.type == 8 || b.up.type == 14) && b.up.type == b.compress.type &&
               q_capacity >= 2*width*size_t(tokens);
    }

    bool paired_decode(const Layer& b, int tokens, float* x, const float* routed, float* ff,
                       float* logits = nullptr) const {
        if (!can_pair(b, tokens)) return false;
        auto run = [&]<int N, int Type>() {
            quantize_pair<N><<<2*N*width/256,256,0,stream>>>(x, routed, q, scales);
            // Both inputs are now in the quantization workspace. Reuse x for
            // the latent vector, which stays live through the shared down pass.
            const int rows = b.up.rows + b.compress.rows;
            const DecodeTarget up{b.up.data, ff, b.up.rows}, compress{b.compress.data, x, b.compress.rows};
            if (logits)
                project_pair<true,N,Type><<<(rows+experts)/4,dim3(32,4),0,stream>>>(
                    q, scales, up, compress, routed, b.router.f32(), logits);
            else
                project_pair<false,N,Type><<<rows/4,dim3(32,4),0,stream>>>(q, scales, up, compress, nullptr, nullptr, nullptr);
        };
        dispatch_rows(tokens, [&]<int N>() {
            if (b.up.type == 8) run.template operator()<N,8>();
            else run.template operator()<N,14>();
        });
        return true;
    }
#endif

    void operator()(Weight w, const float* x, float* y, int tokens,
                    const uint8_t* const* routes = nullptr, int fanout = 1) const {
        if (w.type == 30 && !routes) {
#ifdef STRATA_USE_HIP
            if (fast_decode && tokens >= 8) {
                project_bf16<8><<<dim3((w.rows+3)/4,(tokens+7)/8),dim3(32,4),0,stream>>>(
                    reinterpret_cast<const uint16_t*>(w.data), w.cols, w.rows, x, y, tokens);
                return;
            }
#endif
            project_bf16<1><<<dim3((w.rows + 3) / 4, tokens), dim3(32, 4), 0, stream>>>(
                reinterpret_cast<const uint16_t*>(w.data), w.cols, w.rows, x, y, tokens);
            return;
        }
        int n = tokens / fanout * w.cols;
        quantize<<<n / 256, 256, 0, stream>>>(x, q, scales, n);
        apply(w, y, tokens, routes, fanout);
    }

    // The returned view borrows the quantization workspace until the next input.
    // Quantization depends on the activation, not on the weight format.
    auto prepare(const float* x, int cols, int tokens) const {
        const int n = tokens * cols;
        quantize<<<n / 256, 256, 0, stream>>>(x, q, scales, n);
        return [this, x, cols, tokens, packed = false](const Weight& w, float* y) mutable {
            if (w.cols != cols) throw std::invalid_argument("mismatched shared projection width");
            if (w.type == 30) return (*this)(w, x, y, tokens);
            if (w.type == 0) {
                project_float<<<dim3((w.rows+3)/4,tokens),dim3(32,4),0,stream>>>(w.f32(), x, y, w.rows);
                return;
            }
            apply(w, y, tokens, nullptr, 1, &packed);
        };
    }

    // The caller has already filled q and scales on this stream.
    void apply(Weight w, float* y, int tokens, const uint8_t* const* routes, int fanout,
               bool* packed = nullptr) const {
        auto launch = [&]<int Type, int Tile>() {
#ifdef STRATA_USE_HIP
            if constexpr (Type == 16 || Type == 17 || Type == 18 || Type == 19 || Type == 21 || Type == 22 || Type == 29) {
                if (fast_decode && routes && (tokens == selected || (verifying && tokens <= 4*selected))) {
                    if (w.cols == latent && w.rows == hidden && fanout == selected) {
                        project_iq_decode<Type, latent><<<dim3(hidden/16,tokens),dim3(8,16),0,stream>>>(
                            routes, q, scales, y);
                        return;
                    }
                    if (w.cols == hidden && w.rows == latent && fanout == 1) {
                        project_iq_decode<Type, hidden><<<dim3(latent/16,tokens),dim3(8,16),0,stream>>>(
                            routes, q, scales, y);
                        return;
                    }
                }
            }
#endif
            project<Type, Tile><<<dim3((w.rows + 3) / 4, (tokens + Tile - 1) / Tile), dim3(32, 4), 0, stream>>>(
                w.data, w.cols, w.rows, w.stride / w.rows, q, scales, y, tokens, routes, fanout);
        };
        auto iq_projection = [&]<int Type>() {
#ifdef STRATA_USE_HIP
            if (fast_decode && !routes && tokens >= 16 && w.rows%16 == 0) {
                project_dense_iq_tile<Type><<<dim3(w.rows/16,(tokens+15)/16),dim3(32,4),0,stream>>>(
                    w.data, w.cols, w.rows, tokens, q, scales, y);
                return;
            }
            if (!routes && verifying && tokens == 8 && fast_decode && !shared_iq) {
                project_iq_dense<Type,8><<<(w.rows+3)/4,dim3(32,4),0,stream>>>(
                    w.data, w.cols, q, scales, y, w.rows);
                return;
            }
            if (!routes && decode_rows(tokens)) {
                dispatch_rows(tokens, [&]<int N>() {
                    if (shared_iq && w.cols == width && w.rows%2 == 0) {
                        project_iq_shared<Type,N><<<(w.rows+15)/16,dim3(32,8),0,stream>>>(
                            w.data, q, scales, y, w.rows);
                        return;
                    }
                    project_iq_dense<Type,N><<<(w.rows+3)/4,dim3(32,4),0,stream>>>(
                        w.data, w.cols, q, scales, y, w.rows);
                });
                return;
            }
            if (!routes && tokens > 1) {
                if (tokens == 2) launch.template operator()<Type, 2>();
                else if (tokens <= 4) launch.template operator()<Type, 4>();
                else launch.template operator()<Type, 8>();
                return;
            }
#endif
            launch.template operator()<Type, 1>();
        };
        switch (w.type) {
        case 8:
#ifdef STRATA_USE_HIP
            if (fast_decode && verifying && tokens == 8 && !routes && fanout == 1) {
                project_dense_decode<8,8><<<(w.rows+3)/4,dim3(32,4),0,stream>>>(w.data, w.cols, q, scales, y, w.rows);
                break;
            }
            if (decode_rows(tokens) && !routes && fanout == 1 && w.stride == size_t(w.rows)*(w.cols/32*34)) {
                dispatch_rows(tokens, [&]<int N>() {
                    project_dense_decode<N,8><<<(w.rows+3)/4,dim3(32,4),0,stream>>>(w.data, w.cols, q, scales, y, w.rows);
                });
                break;
            }
#endif
            if (tokens == 1) launch.template operator()<8, 1>();
#ifdef STRATA_USE_HIP
            else if (verifying && tokens == 2) launch.template operator()<8, 2>();
            else if (verifying) launch.template operator()<8, 4>();
#endif
            else launch.template operator()<8, 8>();
            break;
        case 14:
#ifdef STRATA_USE_HIP
            if (verifying && decode_rows(tokens) && !routes && fanout == 1 &&
                w.stride == size_t(w.rows)*(w.cols/256*210)) {
                dispatch_rows(tokens, [&]<int N>() {
                    project_dense_decode<N,14><<<(w.rows+3)/4,dim3(32,4),0,stream>>>(w.data, w.cols, q, scales, y, w.rows);
                });
                break;
            }
            if (fast_decode && tokens >= 8 && w.rows % 16 == 0 && !routes && fanout == 1) {
                // Keep the original layout for mixed Q8/Q6 projections.
                // The MoE workspace has room for a padded second view.
                const int tiles = (tokens+15)/16;
                const size_t n = size_t(tokens)*w.cols;
                if (n + size_t(tiles)*16*w.cols <= q_capacity) {
                    if (!packed || !*packed) {
                        pack_q6_input<<<dim3(w.cols/256,tiles),dim3(32,16),0,stream>>>(
                            q, scales, q+n, scales+n/32, w.cols, tokens);
                        if (packed) *packed = true;
                    }
                    // Amortize unpacking across long chunks only. One signed
                    // byte per weight plus two FP32 factors per 32 weights.
                    const size_t count = size_t(w.rows)*w.cols;
                    if (tokens >= 384 && weight_scratch && count + count/32*sizeof(float2) <= weight_capacity) {
                        auto* factors = reinterpret_cast<float2*>(weight_scratch + count);
                        pack_q6_weights<<<dim3(w.cols/256,w.rows/16),dim3(32,8),0,stream>>>(
                            w.data, w.stride/w.rows, reinterpret_cast<uint4*>(weight_scratch), factors);
                        const dim3 grid((tiles+1)/2, w.rows/16, 2);
                        project_q6_wmma<true><<<grid,dim3(32,8),0,stream>>>(
                            weight_scratch, w.cols, w.rows, 0, q+n, scales+n/32, y, tokens, factors);
                    } else {
                        project_q6_wmma<false><<<dim3(w.rows/16,tiles),dim3(32,8),0,stream>>>(
                            w.data, w.cols, w.rows, w.stride/w.rows, q+n, scales+n/32, y, tokens, nullptr);
                    }
                    break;
                }
                project_q6_tile<<<dim3(w.rows/16, (tokens+7)/8), dim3(32,4), 0, stream>>>(
                    w.data, w.cols, w.rows, w.stride/w.rows, q, scales, y, tokens);
                break;
            }
#endif
            if (tokens == 1) launch.template operator()<14, 1>();
#ifdef STRATA_USE_HIP
            else if (verifying && tokens == 2) launch.template operator()<14, 2>();
            else if (verifying) launch.template operator()<14, 4>();
#endif
            else launch.template operator()<14, 8>();
            break;
        case 10: launch.template operator()<10, 1>(); break;
        case 16: iq_projection.template operator()<16>(); break;
        case 17: iq_projection.template operator()<17>(); break;
        case 18: iq_projection.template operator()<18>(); break;
#ifdef STRATA_USE_HIP
        case packed_iq3_xxs: iq_projection.template operator()<packed_iq3_xxs>(); break;
        case packed_iq3_s: iq_projection.template operator()<packed_iq3_s>(); break;
        case 19: iq_projection.template operator()<19>(); break;
        case 21: iq_projection.template operator()<21>(); break;
        case 22: iq_projection.template operator()<22>(); break;
        case 29: iq_projection.template operator()<29>(); break;
#endif
        case 39:
            if (routes || tokens == 1) launch.template operator()<39, 1>();
            else launch.template operator()<39, 8>();
            break;
        default: throw std::invalid_argument("unsupported Nano projection");
        }
    }
};

} // namespace nemo
