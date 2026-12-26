#pragma once

#include "model.hpp"
#include "../q4k.cuh"
#include "../qwen4/iq_lowbit.cuh"
#include "../ik2/ik2_iq_tables.h"

#include <cuda_fp16.h>

namespace glimmer {

static __device__ const uint32_t d_glimmer_iq3xxs_grid[256] = {IK2_IQ3XXS_GRID};

__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
    return __dp4a(a, b, c);
}

// Barrier for data exchanged through shared memory only. In WGP mode a full
// __syncthreads also invalidates L0, which throws away activations and
// codebooks that other waves still need.
__device__ __forceinline__ void sync_shared() {
#if defined(__HIP_DEVICE_COMPILE__) && __clang_major__ >= 20 // fences by address space
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// One super-block of packed weights. RDNA adds a 32-bit lane offset to a scalar
// base for free, so kernels keep the block's row in `base` and the rest in `offset`.
struct WeightBlock {
    const uint8_t* base;
    uint32_t offset;

    __device__ __forceinline__ uint32_t u8(uint32_t i) const { return base[offset + i]; }
    // Super-blocks guarantee two-byte alignment at most. HSA allows unaligned
    // global loads, CUDA does not.
    __device__ __forceinline__ uint32_t u16(uint32_t i) const {
#if defined(__HIP_DEVICE_COMPILE__)
        uint16_t x;
        __builtin_memcpy(&x, base + (offset + i), sizeof(x));
        return x;
#else
        return u8(i) | (u8(i + 1) << 8);
#endif
    }
    __device__ __forceinline__ uint32_t u32(uint32_t i) const {
#if defined(__HIP_DEVICE_COMPILE__)
        uint32_t x;
        __builtin_memcpy(&x, base + (offset + i), sizeof(x));
        return x;
#else
        return u16(i) | (u16(i + 2) << 16);
#endif
    }
    // Consecutive words starting at `i`, fetched with a single instruction on HIP.
    template <int N> __device__ __forceinline__ void words(uint32_t i, uint32_t out[N]) const {
#if defined(__HIP_DEVICE_COMPILE__)
        using Vector = uint32_t __attribute__((ext_vector_type(N)));
        Vector v;
        __builtin_memcpy(&v, base + (offset + i), sizeof(v));
#pragma unroll
        for (int k = 0; k < N; ++k) out[k] = v[k];
#else
#pragma unroll
        for (int k = 0; k < N; ++k) out[k] = u32(i + 4 * k);
#endif
    }
    __device__ __forceinline__ float f16(uint32_t i) const {
        return qwen4::iq_lowbit::half_bits_to_float(uint16_t(u16(i)));
    }
};

// Subtract the same constant (at most 127) from four bytes below 128.
__device__ __forceinline__ int32_t bias_u8x4(uint32_t x, uint32_t bias) {
    return int32_t(((x | 0x80808080u) - bias) ^ 0x80808080u);
}

// Negate the grid bytes selected by the low four bits of `s`. Grid bytes are
// never zero, so 0x01010100 - g holds the four negated bytes without borrows.
__device__ __forceinline__ int32_t sign_grid(uint32_t g, uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = (((s & 15u) * 0x00810204u) & 0x04040404u) | 0x03020100u;
    return int32_t(__builtin_amdgcn_perm(0x01010100u - g, g, sel));
#else
    return qwen4::iq_lowbit::sign_u8x4_i8<false>(g, s);
#endif
}

// The IQ4_NL codebook for four nibbles, without memory lookups on HIP.
__device__ __forceinline__ int32_t iq4nl_x4(uint32_t q) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    // Selectors 8 to 11 replicate the sign of one half-word. Bit 3 of each nibble picks the half.
    const uint32_t mask = __builtin_amdgcn_perm(q << 12, q << 4, 0x090b080au);
    return int32_t((lo & ~mask) | (hi & mask));
#else
    return qwen4::iq_lowbit::pack_iq4nl_4(q);
#endif
}

// Extend four index bytes with a ninth bit each, from the low four bits of `high`.
__device__ __forceinline__ void indices9(uint32_t bytes, uint32_t high, uint32_t idx[4]) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t bits = ((high & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t a = __builtin_amdgcn_perm(bits, bytes, 0x05010400u);
    const uint32_t b = __builtin_amdgcn_perm(bits, bytes, 0x07030602u);
    idx[0] = a & 0xffffu;
    idx[1] = a >> 16;
    idx[2] = b & 0xffffu;
    idx[3] = b >> 16;
#else
#pragma unroll
    for (int k = 0; k < 4; ++k) idx[k] = ((bytes >> (8 * k)) & 255u) | ((high << (8 - k)) & 256u);
#endif
}

// Types whose 32-weight groups carry two scales, one per 16 weights.
constexpr bool split_scale(uint32_t type) { return type == kTypeIQ2XS || type == kTypeIQ2S || type == kTypeQ6K; }

// Codebook of each IQ type. Kernels can pass decode32_i8 a copy in shared
// memory, where scattered lookups are several times cheaper than in L0.
template <uint32_t Type> struct Codebook {
    using Entry = uint32_t;
    static constexpr int size = 0;
    static __device__ const Entry* table() { return nullptr; }
};
template <> struct Codebook<kTypeIQ3S> {
    using Entry = uint32_t;
    static constexpr int size = 512;
    static __device__ const Entry* table() { return qwen4::iq_lowbit::d_iq3s_grid; }
};
template <> struct Codebook<kTypeIQ3XXS> {
    using Entry = uint32_t;
    static constexpr int size = 256;
    static __device__ const Entry* table() { return d_glimmer_iq3xxs_grid; }
};
template <> struct Codebook<kTypeIQ2XXS> {
    using Entry = uint64_t;
    static constexpr int size = 256;
    static __device__ const Entry* table() { return qwen4::iq_lowbit::d_iq2xxs_grid; }
};
template <> struct Codebook<kTypeIQ2XS> {
    using Entry = uint64_t;
    static constexpr int size = 512;
    static __device__ const Entry* table() { return qwen4::iq_lowbit::d_iq2xs_grid; }
};
template <> struct Codebook<kTypeIQ2S> {
    using Entry = uint64_t;
    static constexpr int size = 1024;
    static __device__ const Entry* table() { return qwen4::iq_lowbit::d_iq2s_grid; }
};

// The words of one 32-weight group `g` (0..7) of a 256-weight super-block, as stored.
// Q4_K and Q5_K keep the scale and offset bytes of the group in `signs` and `offset`,
// and the byte with the upper groups' low bits of both in `extra`.
template <uint32_t Type> struct PackedGroup {
    static constexpr bool q4k = Type == kTypeQ4K, q5k = Type == kTypeQ5K, q6k = Type == kTypeQ6K;
    static constexpr int data_words = q4k || q5k || q6k ? 8 : Type == kTypeQ4_0 || Type == kTypeIQ4XS ? 4
                                                          : Type == kTypeIQ2S ? 1 : 2;
    static constexpr int high_words = q5k || q6k ? 8 : 0;
    uint32_t data[data_words], high[high_words + 1]; // indices or low bits, high bits
    uint32_t scale, offset, extra, signs;

    __device__ __forceinline__ void load(const WeightBlock blk, uint32_t g) {
        auto words8 = [&](uint32_t i, uint32_t* out) {
            blk.words<4>(i, out);
            blk.words<4>(i + 16, out + 4);
        };
        if constexpr (Type == kTypeQ4_0) {
            scale = blk.u16(g * 18);
            blk.words<4>(g * 18 + 2, data);
        } else if constexpr (q4k || q5k) {
            // One load brings the whole header. Shifts select this group's three scale bytes.
            uint32_t head[4];
            blk.words<4>(0, head);
            const uint32_t shift = 8 * (g & 3u);
            scale = head[0];
            signs = (head[1] >> shift) & 255u;
            offset = (head[2] >> shift) & 255u;
            extra = (head[3] >> shift) & 255u;
            words8((q5k ? 48u : 16u) + (g >> 1) * 32u, data);
            if constexpr (q5k) words8(16, high);
        } else if constexpr (q6k) {
            scale = blk.u16(208);
            extra = blk.u16(192 + 2 * g);
            words8((g >> 2) * 64 + (g & 1u) * 32, data);
            words8(128 + (g >> 2) * 32, high);
        } else if constexpr (Type == kTypeIQ4XS) {
            scale = blk.u32(0);
            extra = blk.u8(4 + (g >> 1));
            blk.words<4>(8 + 16 * g, data);
        } else if constexpr (Type == kTypeIQ2S) {
            scale = blk.u16(0);
            data[0] = blk.u32(2 + 4 * g);
            signs = blk.u32(34 + 4 * g);
            high[0] = blk.u8(66 + g);
            extra = blk.u8(74 + g);
        } else {
            scale = blk.u16(0);
            blk.words<2>(2 + 8 * g, data);
            if constexpr (Type == kTypeIQ3S) {
                high[0] = blk.u8(66 + g);
                signs = blk.u32(74 + 4 * g);
                extra = blk.u8(106 + (g >> 1));
            } else if constexpr (Type == kTypeIQ3XXS) {
                signs = blk.u32(66 + 4 * g);
            } else if constexpr (Type == kTypeIQ2XS) {
                extra = blk.u8(66 + g);
            }
        }
    }
};

// Decode a group into 8 packed int8x4 words `w[0..7]` plus scales `db0` (for w[0..3]),
// `db1` (for w[4..7]) and optional offset `dm` (subtracts `dm * sum_y` for Q4_K / Q5_K).
template <uint32_t Type>
__device__ __forceinline__ void decode32_i8(const PackedGroup<Type>& x, uint32_t g, int32_t w[8], float& db0,
                                            float& db1, float& dm,
                                            const typename Codebook<Type>::Entry* book = Codebook<Type>::table()) {
    using namespace qwen4::iq_lowbit;
    const float d = half_bits_to_float(uint16_t(x.scale));
    dm = 0.0f;
    if constexpr (Type == kTypeQ4_0) {
        db0 = db1 = d;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k + 0] = bias_u8x4(x.data[k] & 0x0f0f0f0fu, 0x08080808u);
            w[k + 4] = bias_u8x4((x.data[k] >> 4) & 0x0f0f0f0fu, 0x08080808u);
        }
    } else if constexpr (Type == kTypeQ4K || Type == kTypeQ5K) {
        // Six-bit scales and offsets. Groups 4..7 keep their top bits above those of 0..3.
        const uint32_t sc = x.signs, m = x.offset;
        const uint32_t sc_high = (x.extra & 15u) | ((sc >> 6) << 4), m_high = (x.extra >> 4) | ((m >> 6) << 4);
        db0 = db1 = d * float(g & 4u ? sc_high : sc & 63u);
        dm = half_bits_to_float(uint16_t(x.scale >> 16)) * float(g & 4u ? m_high : m & 63u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t q = (x.data[k] >> ((g & 1u) * 4u)) & 0x0f0f0f0fu;
            if constexpr (Type == kTypeQ5K) q |= ((x.high[k] >> g) & 0x01010101u) << 4;
            w[k] = int32_t(q);
        }
    } else if constexpr (Type == kTypeQ6K) {
        db0 = d * float(int8_t(x.extra & 255u));
        db1 = d * float(int8_t(x.extra >> 8));
        const uint32_t lo_shift = (g & 2u) * 2, hi_shift = (g & 3u) * 2;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            w[k] = bias_u8x4(((x.data[k] >> lo_shift) & 0x0f0f0f0fu) | (((x.high[k] >> hi_shift) & 0x03030303u) << 4),
                             0x20202020u);
    } else if constexpr (Type == kTypeIQ3S) {
        db0 = db1 = d * float(1u + 2u * ((x.extra >> (4 * (g & 1u))) & 15u));
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            uint32_t idx[4];
            indices9(x.data[l], x.high[0] >> (4 * l), idx);
#pragma unroll
            for (int k = 0; k < 4; ++k) w[4 * l + k] = sign_grid(book[idx[k]], x.signs >> (16 * l + 4 * k));
        }
    } else if constexpr (Type == kTypeIQ2XS) {
        db0 = d * 0.25f * (0.5f + float(x.extra & 15u));
        db1 = d * 0.25f * (0.5f + float(x.extra >> 4));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (x.data[l >> 1] >> (16 * (l & 1))) & 0xffffu;
            const uint32_t s8 = signs8(q >> 9);
            const uint64_t e = book[q & 511u];
            w[2 * l + 0] = sign_grid(uint32_t(e), s8);
            w[2 * l + 1] = sign_grid(uint32_t(e >> 32), s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ2S) {
        db0 = d * 0.25f * (0.5f + float(x.extra & 15u));
        db1 = d * 0.25f * (0.5f + float(x.extra >> 4));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t e = book[((x.data[0] >> (8 * l)) & 255u) | ((x.high[0] << (8 - 2 * l)) & 0x300u)];
            w[2 * l + 0] = sign_grid(uint32_t(e), x.signs >> (8 * l));
            w[2 * l + 1] = sign_grid(uint32_t(e >> 32), x.signs >> (8 * l + 4));
        }
    } else if constexpr (Type == kTypeIQ2XXS) {
        db0 = db1 = d * 0.25f * (0.5f + float(x.data[1] >> 28));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s8 = signs8((x.data[1] >> (7 * l)) & 127u);
            const uint64_t e = book[(x.data[0] >> (8 * l)) & 255u];
            w[2 * l + 0] = sign_grid(uint32_t(e), s8);
            w[2 * l + 1] = sign_grid(uint32_t(e >> 32), s8 >> 4);
        }
    } else if constexpr (Type == kTypeIQ3XXS) {
        db0 = db1 = d * 0.5f * (0.5f + float(x.signs >> 28));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t s8 = signs8((x.signs >> (7 * (k >> 1))) & 127u);
            w[k] = sign_grid(book[(x.data[k >> 2] >> (8 * (k & 3))) & 255u], s8 >> (4 * (k & 1)));
        }
    } else if constexpr (Type == kTypeIQ4XS) {
        const uint32_t ls = ((x.extra >> (4 * (g & 1u))) & 15u) | (((x.scale >> (16 + 2 * g)) & 3u) << 4);
        db0 = db1 = d * float(int(ls) - 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k + 0] = iq4nl_x4(x.data[k] & 0x0f0f0f0fu);
            w[k + 4] = iq4nl_x4((x.data[k] >> 4) & 0x0f0f0f0fu);
        }
    }
}

template <uint32_t Type>
__device__ __forceinline__ void decode32_i8(const WeightBlock blk, uint32_t g, int32_t w[8], float& db0, float& db1,
                                            float& dm,
                                            const typename Codebook<Type>::Entry* book = Codebook<Type>::table()) {
    PackedGroup<Type> group;
    group.load(blk, g);
    decode32_i8<Type>(group, g, w, db0, db1, dm, book);
}

// acc += (32 weights) . (32 activations). `ds` holds the activation scale and scale * sum.
template <uint32_t Type>
__device__ __forceinline__ float dot32(const int32_t w[8], float db0, float db1, float dm, const int4& y0,
                                       const int4& y1, float2 ds, float acc) {
    int32_t s0 = dp4a_i8(w[0], y0.x, 0);
    s0 = dp4a_i8(w[1], y0.y, s0);
    s0 = dp4a_i8(w[2], y0.z, s0);
    s0 = dp4a_i8(w[3], y0.w, s0);
    int32_t s1 = split_scale(Type) ? 0 : s0;
    s1 = dp4a_i8(w[4], y1.x, s1);
    s1 = dp4a_i8(w[5], y1.y, s1);
    s1 = dp4a_i8(w[6], y1.z, s1);
    s1 = dp4a_i8(w[7], y1.w, s1);
    if constexpr (Type == kTypeQ4K || Type == kTypeQ5K)
        return acc + ds.x * db0 * float(s1) - dm * ds.y;
    else if constexpr (split_scale(Type))
        return acc + ds.x * (db0 * float(s0) + db1 * float(s1));
    else
        return acc + ds.x * db0 * float(s1);
}

// Group `g` of activation column `col`, with 32-bit byte offsets from the scalar bases.
__device__ __forceinline__ void load_activations(const int8_t* yq, const half2* yds, uint32_t cols, uint32_t col,
                                                 uint32_t g, int4 y[2], float2& ds) {
    const int8_t* values = yq + size_t(col) * cols;
    const auto* scales = reinterpret_cast<const uint8_t*>(yds) + size_t(col) * (cols / 32) * sizeof(half2);
    y[0] = *reinterpret_cast<const int4*>(values + g * 32u);
    y[1] = *reinterpret_cast<const int4*>(values + (g * 32u + 16u));
    ds = __half22float2(*reinterpret_cast<const half2*>(scales + g * uint32_t(sizeof(half2))));
}

// Read `x` from lane ^ Mask without going through LDS on HIP. DPP8 is no
// alternative for small masks: LLVM sinks it below later EXEC changes.
template <int Mask> __device__ __forceinline__ float lane_xor(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr auto selector = [](int first) {
        uint32_t sel = 0;
        for (int i = 0; i < 8; ++i) sel |= uint32_t((first + i) ^ (Mask & 15)) << (4 * i);
        return sel;
    };
    constexpr uint32_t lo = selector(0), hi = selector(8);
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if constexpr (Mask == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, lo, hi, false, false));
    else return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, lo, hi, false, false));
#else
    return __shfl_xor_sync(0xFFFFFFFFu, x, Mask);
#endif
}

// Sum `Count` values over the 32 lanes. While the count is even, each half of
// the wave keeps half of the sums, so the work shrinks with every step.
// On return a lane owns sums [first, first + remaining) in v[0..remaining).
template <int Count, int Gap = 16>
__device__ __forceinline__ int reduce_lanes(float* v, int lane, int first = 0) {
    if constexpr (Gap == 0) {
        return first;
    } else if constexpr (Count % 2 == 0) {
        const bool upper = lane & Gap;
#pragma unroll
        for (int i = 0; i < Count / 2; ++i) {
            const float keep = upper ? v[i + Count / 2] : v[i], give = upper ? v[i] : v[i + Count / 2];
            v[i] = keep + lane_xor<Gap>(give);
        }
        return reduce_lanes<Count / 2, Gap / 2>(v, lane, first + (upper ? Count / 2 : 0));
    } else {
#pragma unroll
        for (int i = 0; i < Count; ++i) v[i] += lane_xor<Gap>(v[i]);
        return reduce_lanes<Count, Gap / 2>(v, lane, first);
    }
}
constexpr int remaining_sums(int count) {
    for (int gap = 16; gap && count % 2 == 0; gap /= 2) count /= 2;
    return count;
}

// Quantize [n, cols] FP32 activations (with optional fused SwiGLU) to Q8_1 (32-element groups).
__global__ void quantize_q8_1_swiglu_kernel(const float* __restrict__ src, const float* __restrict__ up,
                                            int8_t* __restrict__ q, half2* __restrict__ ds, int groups) {
    const int g = blockIdx.x * blockDim.y + threadIdx.y;
    if (g >= groups) return;
    const int lane = threadIdx.x;
    const int idx = g * 32 + lane;
    float v = src[idx];
    if (up) {
        const float s = v / (1.0f + expf(-v));
        v = s * up[idx];
    }
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int qi = __float2int_rn(v * inv);
    q[idx] = static_cast<int8_t>(qi);
    int sum = qi;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
    if (lane == 0) ds[g] = __floats2half2_rn(scale, scale * float(sum));
}

// Finish one residual block and start the next: y = x * |x|^-1 * post + skip replaces
// `skip`, then its own normalization by `pre` goes straight to Q8_1. Without `x`,
// `skip` is only normalized and quantized. Grid: tokens, block: dim3(32, 8).
__global__ void residual_norm_quantize_kernel(const float* __restrict__ x, const float* __restrict__ post,
                                              float* __restrict__ skip, const float* __restrict__ pre,
                                              int8_t* __restrict__ q, half2* __restrict__ ds, float post_eps,
                                              float pre_eps) {
    static_assert(width % 256 == 0);
    constexpr int cols = width / 256, waves = 8;
    const int lane = threadIdx.x, wave = threadIdx.y, first = wave * 32 + lane;
    const size_t start = size_t(blockIdx.x) * width;
    __shared__ float s_sum[waves];
    // Sum over the block. Every wave adds the eight wave sums in the same order.
    auto total = [&](float v) {
        v += lane_xor<16>(v);
        v += lane_xor<8>(v);
        v += lane_xor<4>(v);
        v += lane_xor<2>(v);
        v += lane_xor<1>(v);
        if (lane == 0) s_sum[wave] = v;
        sync_shared();
        float sum = 0;
#pragma unroll
        for (int i = 0; i < waves; ++i) sum += s_sum[i];
        sync_shared();
        return sum;
    };
    float value[cols], weight[cols];
#pragma unroll
    for (int i = 0; i < cols; ++i) value[i] = skip[start + first + i * 256];
    if (x) {
        float in[cols], sum = 0;
#pragma unroll
        for (int i = 0; i < cols; ++i) {
            in[i] = x[start + first + i * 256];
            weight[i] = post[first + i * 256];
        }
#pragma unroll
        for (int i = 0; i < cols; ++i) sum += in[i] * in[i];
        const float factor = rsqrtf(total(sum) / width + post_eps);
#pragma unroll
        for (int i = 0; i < cols; ++i) {
            value[i] += in[i] * factor * weight[i];
            skip[start + first + i * 256] = value[i];
        }
    }
    float sum = 0;
#pragma unroll
    for (int i = 0; i < cols; ++i) {
        weight[i] = pre[first + i * 256];
        sum += value[i] * value[i];
    }
    const float factor = rsqrtf(total(sum) / width + pre_eps);
    float peak[cols];
#pragma unroll
    for (int i = 0; i < cols; ++i) {
        value[i] *= factor * weight[i];
        float m = fabsf(value[i]);
        m = fmaxf(m, lane_xor<16>(m));
        m = fmaxf(m, lane_xor<8>(m));
        m = fmaxf(m, lane_xor<4>(m));
        m = fmaxf(m, lane_xor<2>(m));
        peak[i] = fmaxf(m, lane_xor<1>(m));
    }
#pragma unroll
    for (int i = 0; i < cols; ++i) {
        const size_t idx = start + first + i * 256;
        const float scale = peak[i] * (1.0f / 127.0f), inv = peak[i] > 0.0f ? 127.0f / peak[i] : 0.0f;
        const int qi = __float2int_rn(value[i] * inv);
        q[idx] = static_cast<int8_t>(qi);
        float s = float(qi); // exact: at most 32 * 127
        s += lane_xor<16>(s);
        s += lane_xor<8>(s);
        s += lane_xor<4>(s);
        s += lane_xor<2>(s);
        s += lane_xor<1>(s);
        if (lane == 0) ds[idx / 32] = __floats2half2_rn(scale, scale * s);
    }
}

// The draft's BF16 projections for up to 16 tokens per block. As in the
// quantized batch kernel, the waves fetch the activations once and share them.
// Grid: dim3(rows / 32, ceil(n / 16)), block: dim3(32, 8).
__launch_bounds__(256)
__global__ void project_bf16_batch(const __nv_bfloat16* __restrict__ w, const float* __restrict__ x,
                                   float* __restrict__ y, int rows, int n) {
    constexpr int tokens = 16, waves = 8, own = tokens / waves, height = 4;
    static_assert(width % 128 == 0);
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int block_row = blockIdx.x * waves * height, first_token = blockIdx.y * tokens;
    __shared__ float4 s_x[tokens][32];
    const auto* weights = reinterpret_cast<const uint8_t*>(w + size_t(block_row) * width);
    float acc[height * tokens] = {};
    for (uint32_t i = 0; i < width; i += 128) {
#pragma unroll
        for (int k = 0; k < own; ++k) {
            const int j = wave + k * waves;
            s_x[j][lane] = *reinterpret_cast<const float4*>(x + size_t(min(first_token + j, n - 1)) * width + i + 4 * lane);
        }
        float value[height][4];
#pragma unroll
        for (int r = 0; r < height; ++r) {
            const uint32_t offset = (wave * height * width + i + 4 * lane) * 2;
            const uint2 pair = *reinterpret_cast<const uint2*>(weights + size_t(r) * width * 2 + offset);
            // A BF16 value is the upper half of its FP32 representation.
            value[r][0] = __uint_as_float(pair.x << 16);
            value[r][1] = __uint_as_float(pair.x & 0xffff0000u);
            value[r][2] = __uint_as_float(pair.y << 16);
            value[r][3] = __uint_as_float(pair.y & 0xffff0000u);
        }
        sync_shared();
#pragma unroll
        for (int j = 0; j < tokens; ++j) {
            const float4 a = s_x[j][lane];
#pragma unroll
            for (int r = 0; r < height; ++r) {
                float& sum = acc[r * tokens + j];
                sum = fmaf(value[r][0], a.x, sum);
                sum = fmaf(value[r][1], a.y, sum);
                sum = fmaf(value[r][2], a.z, sum);
                sum = fmaf(value[r][3], a.w, sum);
            }
        }
        sync_shared();
    }
    constexpr int remaining = remaining_sums(height * tokens);
    const int first = reduce_lanes<height * tokens>(acc, lane);
#pragma unroll
    for (int i = 0; i < remaining; ++i) {
        const int j = first_token + (first + i) % tokens, row = block_row + wave * height + (first + i) / tokens;
        if (j < n && row < rows) y[size_t(j) * rows + row] = acc[i];
    }
}

// Generic embedding lookup for any supported 256-weight quantized type.
// Grid: dim3(width / 256, n), Block: 32 (one warp decodes all 8 groups of 32 weights).
template <uint32_t Type>
__global__ void embed_quant_kernel(const uint8_t* __restrict__ weights, const int* __restrict__ ids,
                                   float* __restrict__ out) {
    constexpr size_t bbytes = quant_block_bytes(Type);
    const int tok = blockIdx.y;
    const int blk_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t row_bytes = size_t(width / 256) * bbytes;
    const WeightBlock blk{weights + size_t(ids[tok]) * row_bytes + size_t(blk_idx) * bbytes, 0};
    // 8 lanes each decode one ib32 group; write 32 floats per group.
    if (lane < 8) {
        int32_t w[8];
        float db0, db1, dm;
        decode32_i8<Type>(blk, lane, w, db0, db1, dm);
        float* dst = out + tok * width + blk_idx * 256 + lane * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float db = (k < 4) ? db0 : db1;
            const uint32_t u = static_cast<uint32_t>(w[k]);
            dst[k * 4 + 0] = float(int8_t(u & 0xFFu)) * db - dm;
            dst[k * 4 + 1] = float(int8_t((u >> 8) & 0xFFu)) * db - dm;
            dst[k * 4 + 2] = float(int8_t((u >> 16) & 0xFFu)) * db - dm;
            dst[k * 4 + 3] = float(int8_t((u >> 24) & 0xFFu)) * db - dm;
        }
    }
}

// Matrices that share one input run in a single launch, whatever their types.
struct MatmulJob {
    const uint8_t* weights;
    float* out;
    int rows;
    uint32_t type;
};
struct MatmulJobs {
    MatmulJob part[4];
    int count = 0;
};

// Type 0 stands for a kernel that picks the decoder of each job at run time.
constexpr uint32_t kAnyType = 0;
template <uint32_t Type>
constexpr int codebook_bytes = Codebook<Type>::size * int(sizeof(typename Codebook<Type>::Entry));
template <> constexpr int codebook_bytes<kAnyType> = codebook_bytes<kTypeIQ2S>; // the largest one

template <uint32_t Type> __device__ __forceinline__ const typename Codebook<Type>::Entry* stage_codebook(uint8_t* shared) {
    using Book = Codebook<Type>;
    if constexpr (Book::size == 0) {
        return nullptr;
    } else {
        auto* book = reinterpret_cast<typename Book::Entry*>(shared);
        for (int i = threadIdx.y * 32 + threadIdx.x; i < Book::size; i += blockDim.y * 32) book[i] = Book::table()[i];
        sync_shared();
        return book;
    }
}

template <int N, int Rows>
__device__ __forceinline__ void write_sums(float* acc, float* out, int row0, int rows, int n) {
    constexpr int remaining = remaining_sums(Rows * N);
    constexpr int owners = 32 * remaining / (Rows * N) > 1 ? 32 * remaining / (Rows * N) : 1;
    const int first = reduce_lanes<Rows * N>(acc, threadIdx.x);
    if (threadIdx.x % owners) return;
#pragma unroll
    for (int i = 0; i < remaining; ++i) {
        const int j = (first + i) % N, row = row0 + (first + i) / N;
        if (j < n && row < rows) out[size_t(j) * rows + row] = acc[i];
    }
}

// Plain decoding. The 32 lanes of a wave walk the cols/32 groups: each lane handles
// group lane & 7 of super-block (lane >> 3) + 4 * step for `Rows` output rows.
template <uint32_t Type, int Rows>
__device__ __forceinline__ void multiply_vector(uint8_t* s_book, const MatmulJob& job, int block, const int8_t* yq,
                                                const half2* yds, int cols) {
    constexpr uint32_t bbytes = quant_block_bytes(Type);
    const int lane = threadIdx.x;
    const auto* book = stage_codebook<Type>(s_book);
    const int block_row = block * blockDim.y * Rows, row0 = block_row + threadIdx.y * Rows;
    const uint32_t row_stride = uint32_t(cols / 256) * bbytes;
    float acc[Rows] = {};
    // Every height is a multiple of the 8 rows in a block.
    uint32_t offset = threadIdx.y * Rows * row_stride + (lane >> 3) * bbytes;
    for (uint32_t g = lane; g < uint32_t(cols / 32); g += 32, offset += 4 * bbytes) {
        int4 y[2];
        float2 ds;
        load_activations(yq, yds, cols, 0, g, y, ds);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int32_t w[8];
            float db0, db1, dm;
            decode32_i8<Type>({job.weights + size_t(block_row + r) * row_stride, offset}, lane & 7, w, db0, db1, dm, book);
            acc[r] = dot32<Type>(w, db0, db1, dm, y[0], y[1], ds, acc[r]);
        }
    }
    write_sums<1, Rows>(acc, job.out, row0, job.rows, 1);
}

// Small batches. The waves of a block fetch the activations of one 32-group step
// together and share them in LDS, so the caches deliver them once per block.
// Each wave decodes its own rows into registers.
template <uint32_t Type, int N, int Waves, int Rows, int Columns>
__device__ __forceinline__ void multiply_batch(uint8_t* s_book, int4 (*s_y)[64], float2 (*s_ds)[32],
                                               const MatmulJob& job, int block, const int8_t* yq, const half2* yds,
                                               int cols, int n) {
    constexpr uint32_t bbytes = quant_block_bytes(Type);
    const int lane = threadIdx.x, wave = threadIdx.y;
    const auto* book = stage_codebook<Type>(s_book);
    const int block_row = block * Waves * Rows, row0 = block_row + wave * Rows;
    const uint32_t row_stride = uint32_t(cols / 256) * bbytes;
    const uint32_t y_groups = cols / 32;
    // Rows past the end of the matrix repeat the last ones and drop the result.
    const uint32_t first_row = min(row0, job.rows - Rows) - block_row;
    float acc[Rows * N] = {};
    for (uint32_t start = 0; start < y_groups; start += 32) {
        // Lanes past the last group repeat a valid one with a zero activation scale.
        const bool active = start + lane < y_groups;
        const uint32_t g = active ? start + lane : lane & 7;
#pragma unroll
        for (int j = wave; j < Columns; j += Waves) {
            int4 y[2];
            float2 ds;
            load_activations(yq, yds, cols, j < n ? j : 0, g, y, ds);
            s_y[j][2 * lane] = y[0];
            s_y[j][2 * lane + 1] = y[1];
            s_ds[j][lane] = active ? ds : make_float2(0.f, 0.f);
        }
        int32_t w[Rows][8];
        float db0[Rows], db1[Rows], dm[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            decode32_i8<Type>({job.weights + size_t(block_row + r) * row_stride, first_row * row_stride + (g >> 3) * bbytes},
                              lane & 7, w[r], db0[r], db1[r], dm[r], book);
        sync_shared();
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 y0 = s_y[j][2 * lane], y1 = s_y[j][2 * lane + 1];
            const float2 ds = s_ds[j][lane];
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                acc[r * N + j] = dot32<Type>(w[r], db0[r], db1[r], dm[r], y0, y1, ds, acc[r * N + j]);
        }
        sync_shared();
    }
    write_sums<N, Rows>(acc, job.out, row0, job.rows, n);
}

template <class Body> __host__ __device__ __forceinline__ void dispatch_type(uint32_t type, const Body body) {
    switch (type) {
        case kTypeQ4_0:   body.template operator()<kTypeQ4_0>(); break;
        case kTypeQ4K:    body.template operator()<kTypeQ4K>(); break;
        case kTypeQ5K:    body.template operator()<kTypeQ5K>(); break;
        case kTypeQ6K:    body.template operator()<kTypeQ6K>(); break;
        case kTypeIQ2XXS: body.template operator()<kTypeIQ2XXS>(); break;
        case kTypeIQ2XS:  body.template operator()<kTypeIQ2XS>(); break;
        case kTypeIQ3XXS: body.template operator()<kTypeIQ3XXS>(); break;
        case kTypeIQ3S:   body.template operator()<kTypeIQ3S>(); break;
        case kTypeIQ2S:   body.template operator()<kTypeIQ2S>(); break;
        case kTypeIQ4XS:  body.template operator()<kTypeIQ4XS>(); break;
    }
}

// Turn a block index over all jobs into one within its own job.
__device__ __forceinline__ MatmulJob select_job(const MatmulJobs& jobs, int rows_per_block, int& block) {
    MatmulJob job = jobs.part[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        const int blocks = (job.rows + rows_per_block - 1) / rows_per_block;
        if (i >= jobs.count || block < blocks) break;
        block -= blocks;
        job = jobs.part[i];
    }
    return job;
}

constexpr int vector_waves = 4, vector_rows = 2, batch_waves = 8, batch_rows = 4;

__launch_bounds__(32 * vector_waves)
__global__ void multiply_vector_kernel(const __grid_constant__ MatmulJobs jobs, const int8_t* __restrict__ yq,
                                       const half2* __restrict__ yds, int cols) {
    __shared__ alignas(16) uint8_t s_book[codebook_bytes<kAnyType>];
    int block = blockIdx.x;
    const MatmulJob job = select_job(jobs, vector_waves * vector_rows, block);
    dispatch_type(job.type, [&]<uint32_t Type>() {
        multiply_vector<Type, vector_rows>(s_book, job, block, yq, yds, cols);
    });
}

// A single type needs fewer registers and less shared memory, which matters for large matrices.
template <int N, uint32_t Only = kAnyType>
__launch_bounds__(32 * batch_waves)
__global__ void multiply_batch_kernel(const __grid_constant__ MatmulJobs jobs, const int8_t* __restrict__ yq,
                                      const half2* __restrict__ yds, int cols, int n) {
    // Rounding up to whole waves gives every wave the same number of columns to fetch.
    constexpr int columns = (N + batch_waves - 1) / batch_waves * batch_waves;
    __shared__ alignas(16) uint8_t s_book[codebook_bytes<Only> + 1];
    __shared__ int4 s_y[columns][64];
    __shared__ float2 s_ds[columns][32];
    int block = blockIdx.x;
    const MatmulJob job = select_job(jobs, batch_waves * batch_rows, block);
    if constexpr (Only != kAnyType)
        multiply_batch<Only, N, batch_waves, batch_rows, columns>(s_book, s_y, s_ds, job, block, yq, yds, cols, n);
    else
        dispatch_type(job.type, [=]<uint32_t Type>() {
            multiply_batch<Type, N, batch_waves, batch_rows, columns>(s_book, s_y, s_ds, job, block, yq, yds, cols, n);
        });
}

// LDS-tiled dp4a prefill GEMM for mixed-quant weights (no Wave32 MMA emulation, 0 spills on RDNA 2).
// Block: 256 threads (8 warps), Tile: 128 rows x 64 tokens, K step: 64 (2 Q8_1 groups per barrier).
// Each thread computes a 4x8 micro-tile (32 accumulators) using int4 (ds_read_b128) LDS loads
// with bank-conflict-free [3] padding (10.7 dp4a instructions per ds_read_b128).
template <uint32_t Type>
__launch_bounds__(256)
__global__ void gemm_quant_q8_1_prefill_kernel(const uint8_t* __restrict__ weights,
                                               const int8_t* __restrict__ yq, const half2* __restrict__ yds,
                                               float* __restrict__ out, int cols, int rows, int n) {
    constexpr size_t bbytes = quant_block_bytes(Type);
    const int row0 = blockIdx.x * 128;
    const int col0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_blocks = cols / 256;
    const size_t row_stride = size_t(n_blocks) * bbytes;
    const int y_groups = cols / 32;

    // [3] int4 padding gives 48-byte (12-bank) row stride -> 0 bank conflicts on int4 reads.
    __shared__ int4   s_w[2][128][3];
    __shared__ float  s_db0[2][128];
    __shared__ float  s_db1[2][128];
    __shared__ float  s_dm[2][128];
    __shared__ int4   s_y[2][64][3];
    __shared__ float2 s_ds[2][64];

    // 8 warps cover 128x64 as 4x2 warps of 32x32.
    // Within each 32-lane warp (32 rows x 32 cols):
    //   r_lane = lane & 7  -> 4 rows: m_warp + r_lane + 8*{0,1,2,3}
    //   c_lane = lane >> 3 -> 8 cols: n_warp + c_lane + 4*{0..7}
    const int m_warp = (warp >> 1) * 32;
    const int n_warp = (warp & 1) * 32;
    const int r_base = m_warp + (lane & 7);
    const int c_base = n_warp + (lane >> 3);

    const int load_r = tid >> 1;   // 0..127
    const int load_sub = tid & 1;  // 0..1

    float acc[4][8] = {};

    using Book = Codebook<Type>;
    __shared__ typename Book::Entry book[Book::size + 1];
    if constexpr (Book::size > 0) {
        for (int i = tid; i < Book::size; i += 256) book[i] = Book::table()[i];
        sync_shared();
    }

    for (int g0 = 0; g0 < y_groups; g0 += 2) {
        const int g = g0 + load_sub;
        const int b = g >> 3;
        const int ib32 = g & 7;

        const int row = row0 + load_r;
        if (row < rows) {
            int32_t w[8];
            float db0, db1, dm;
            decode32_i8<Type>({weights + size_t(row) * row_stride + size_t(b) * bbytes, 0}, ib32, w, db0, db1, dm,
                              Book::size ? book : nullptr);
            s_w[load_sub][load_r][0] = make_int4(w[0], w[1], w[2], w[3]);
            s_w[load_sub][load_r][1] = make_int4(w[4], w[5], w[6], w[7]);
            s_db0[load_sub][load_r] = db0;
            s_db1[load_sub][load_r] = db1;
            s_dm[load_sub][load_r] = dm;
        }

        if (tid < 128) {
            const int tc = tid >> 1;   // 0..63
            const int sub = tid & 1;   // 0..1
            const int col = col0 + tc;
            if (col < n) {
                const int yg = col * y_groups + (g0 + sub);
                const int4* yp = reinterpret_cast<const int4*>(yq + size_t(yg) * 32);
                s_y[sub][tc][0] = yp[0];
                s_y[sub][tc][1] = yp[1];
                s_ds[sub][tc] = __half22float2(yds[yg]);
            }
        }
        sync_shared();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int4 w0[4], w1[4];
            float db0[4], db1[4], dm[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r = r_base + ri * 8;
                w0[ri] = s_w[sub][r][0];
                w1[ri] = s_w[sub][r][1];
                db0[ri] = s_db0[sub][r];
                db1[ri] = s_db1[sub][r];
                dm[ri]  = s_dm[sub][r];
            }
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int c = c_base + ci * 4;
                const int4 y0 = s_y[sub][c][0];
                const int4 y1 = s_y[sub][c][1];
                const float2 ds = s_ds[sub][c];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int32_t s0 = 0, s1 = 0;
                    s0 = dp4a_i8(w0[ri].x, y0.x, s0);
                    s0 = dp4a_i8(w0[ri].y, y0.y, s0);
                    s0 = dp4a_i8(w0[ri].z, y0.z, s0);
                    s0 = dp4a_i8(w0[ri].w, y0.w, s0);
                    s1 = dp4a_i8(w1[ri].x, y1.x, s1);
                    s1 = dp4a_i8(w1[ri].y, y1.y, s1);
                    s1 = dp4a_i8(w1[ri].z, y1.z, s1);
                    s1 = dp4a_i8(w1[ri].w, y1.w, s1);
                    if constexpr (Type == kTypeQ4K || Type == kTypeQ5K) {
                        acc[ri][ci] += ds.x * db0[ri] * float(s0 + s1) - dm[ri] * ds.y;
                    } else if constexpr (Type == kTypeIQ2XS || Type == kTypeIQ2S || Type == kTypeQ6K) {
                        acc[ri][ci] += ds.x * (db0[ri] * float(s0) + db1[ri] * float(s1));
                    } else {
                        acc[ri][ci] += ds.x * db0[ri] * float(s0 + s1);
                    }
                }
            }
        }
        sync_shared();
    }

#pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        const int col = col0 + c_base + ci * 4;
        if (col >= n) continue;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row0 + r_base + ri * 8;
            if (row < rows) out[size_t(col) * rows + row] = acc[ri][ci];
        }
    }
}

// Multiply every job by the same `n` quantized activation vectors.
inline void launch_quant_matmul(const MatmulJobs& jobs, const int8_t* yq, const half2* yds, int cols, int n,
                                cudaStream_t stream) {
    auto blocks = [&](int rows_per_block) {
        int sum = 0;
        for (int i = 0; i < jobs.count; ++i) sum += (jobs.part[i].rows + rows_per_block - 1) / rows_per_block;
        return sum;
    };
    if (n == 1) {
        multiply_vector_kernel<<<blocks(vector_waves * vector_rows), dim3(32, vector_waves), 0, stream>>>(jobs, yq, yds,
                                                                                                          cols);
    } else if (n <= 16) {
        auto launch = [&]<int N>() {
            const dim3 grid(blocks(batch_waves * batch_rows)), block(32, batch_waves);
            bool same = true;
            for (int i = 1; i < jobs.count; ++i) same &= jobs.part[i].type == jobs.part[0].type;
            if (!same)
                multiply_batch_kernel<N><<<grid, block, 0, stream>>>(jobs, yq, yds, cols, n);
            else
                dispatch_type(jobs.part[0].type, [&]<uint32_t Type>() {
                    multiply_batch_kernel<N, Type><<<grid, block, 0, stream>>>(jobs, yq, yds, cols, n);
                });
        };
        if (n <= 4) launch.template operator()<4>();
        else if (n <= 6) launch.template operator()<6>();
        else if (n <= 8) launch.template operator()<8>();
        else if (n <= 12) launch.template operator()<12>();
        else launch.template operator()<16>();
    } else {
        for (int i = 0; i < jobs.count; ++i) {
            const auto& job = jobs.part[i];
            const dim3 grid((job.rows + 127) / 128, (n + 63) / 64);
            dispatch_type(job.type, [&]<uint32_t Type>() {
                gemm_quant_q8_1_prefill_kernel<Type><<<grid, 256, 0, stream>>>(job.weights, yq, yds, job.out, cols,
                                                                               job.rows, n);
            });
        }
    }
}

inline void launch_quant_matmul(uint32_t type, const uint8_t* weights, const int8_t* yq, const half2* yds,
                                float* out, int cols, int rows, int n, cudaStream_t stream) {
    MatmulJobs jobs;
    jobs.count = 1;
    jobs.part[0] = {weights, out, rows, type};
    launch_quant_matmul(jobs, yq, yds, cols, n, stream);
}

inline void launch_embed_quant(uint32_t type, const uint8_t* weights, const int* ids,
                               float* out, int n, cudaStream_t stream) {
    const dim3 grid(width / 256, n);
    switch (type) {
        case kTypeQ4_0:   embed_quant_kernel<kTypeQ4_0>  <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeQ4K:    embed_quant_kernel<kTypeQ4K>   <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeQ5K:    embed_quant_kernel<kTypeQ5K>   <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeQ6K:    embed_quant_kernel<kTypeQ6K>   <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ2XXS: embed_quant_kernel<kTypeIQ2XXS><<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ2XS:  embed_quant_kernel<kTypeIQ2XS> <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ3XXS: embed_quant_kernel<kTypeIQ3XXS><<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ3S:   embed_quant_kernel<kTypeIQ3S>  <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ2S:   embed_quant_kernel<kTypeIQ2S>  <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        case kTypeIQ4XS:  embed_quant_kernel<kTypeIQ4XS> <<<grid, 32, 0, stream>>>(weights, ids, out); break;
        default: break;
    }
}

} // namespace glimmer
