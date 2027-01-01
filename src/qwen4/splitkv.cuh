#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "nvfp4.cuh"
#include "pdl.cuh"

namespace qwen4 {

constexpr int kAttnSplitKVMax = 48;

// Full Q8 history plus a per-sequence FP16 ring. A whole chunk is written
// before its first query runs, so reserve that much extra space.
constexpr int kRecentKvRows = 4096;
constexpr int kRecentKvCapacity = kRecentKvRows + 2048;
constexpr int kRecentKvWidth = 2 * 256;
constexpr size_t kRecentKvBytes = size_t(kRecentKvCapacity) * 2 * kRecentKvWidth * sizeof(__half);

__host__ __device__ inline int recent_kv_offset(int pos, bool value, int col) {
    return ((pos % kRecentKvCapacity) * 2 + int(value)) * kRecentKvWidth + col;
}

#ifdef STRATA_USE_HIP
struct RecentKV {
    const __half* ring;
    const int8_t* k;
    const int8_t* v;
    const __half* ks;
    const __half* vs;
    const int* position;

    // QSA indexes absolute positions. Each packed vector lies within one scale group.
    template<bool Value, typename Packed>
    __device__ __forceinline__ Packed load(int pos, int col, int query) const {
        Packed result;
        if (pos > query - kRecentKvRows) {
            __builtin_memcpy(&result, ring + recent_kv_offset(pos, Value, col), sizeof(result));
        } else {
            const size_t off = size_t(pos) * kRecentKvWidth + col;
            const float scale = __half2float((Value ? vs : ks)[off / 32]);
            __half data[sizeof(Packed) / sizeof(__half)];
            #pragma unroll
            for (int i = 0; i < int(sizeof(data) / sizeof(__half)); ++i)
                data[i] = __float2half_rn(float((Value ? v : k)[off + i]) * scale);
            __builtin_memcpy(&result, data, sizeof(result));
        }
        return result;
    }
};


// Each Wave32 owns one query head and stages one KV position per tile.
// Keep the cache format in LDS. One eight-position tile occupies 8 KiB.
template<bool DoubleBuffer, bool Mixed = false>
static __global__ void attn_splitkv_decode_fp16_kernel(
        const float* __restrict__ qg, const __half* __restrict__ k_cache,
        const __half* __restrict__ v_cache, const int* __restrict__ selected,
        const int* __restrict__ visible, const int* __restrict__ use_selected,
        float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
        int selected_stride, int splits, RecentKV recent) {
    constexpr int heads = 16, kv_heads = 2, per_kv = heads / kv_heads;
    const int kv_head = blockIdx.x, row = blockIdx.y, split = blockIdx.z;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int begin = visible[row] * split / splits;
    const int end = visible[row] * (split + 1) / splits;
    const size_t head = size_t(row) * heads + kv_head * per_kv + wave;
    const size_t slot = head * splits + split;
    if (begin >= end) {
        if (lane == 0) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }
    const int* sel = use_selected[row] ? selected + size_t(row) * selected_stride : nullptr;
    const float4* query = reinterpret_cast<const float4*>(qg + head * 512);
    float4 q0 = query[lane], q1 = query[32 + lane];
    const float scale = rsqrtf(256.0f);
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
    float4 acc0 = {}, acc1 = {};
    float m_val = -INFINITY, l_val = 0.0f;

    auto unpack = [](uint2 v) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        return make_float4(a.x, a.y, b.x, b.y);
    };
    constexpr int buffers = DoubleBuffer ? 2 : 1;
    __shared__ uint2 keys[buffers][8][64];
    __shared__ uint2 values[buffers][8][64];
    int buffer = 0;
    for (int j0 = begin; j0 < end; j0 += 8) {
        auto& s_k = keys[buffer];
        auto& s_v = values[buffer];
        const int j = j0 + wave;
        if (j < end) {
            const size_t pos = sel ? sel[j] : j;
            if constexpr (Mixed) {
                const int col = kv_head * 256 + lane * 4;
                const int qpos = *recent.position + row;
                s_k[wave][lane] = recent.load<false, uint2>(pos, col, qpos);
                s_k[wave][32 + lane] = recent.load<false, uint2>(pos, col + 128, qpos);
                s_v[wave][lane] = recent.load<true, uint2>(pos, col, qpos);
                s_v[wave][32 + lane] = recent.load<true, uint2>(pos, col + 128, qpos);
            } else {
                const size_t off = (pos * kv_heads + kv_head) * 256;
                const auto* kp = reinterpret_cast<const uint2*>(k_cache + off);
                const auto* vp = reinterpret_cast<const uint2*>(v_cache + off);
                s_k[wave][lane] = kp[lane];
                s_k[wave][32 + lane] = kp[32 + lane];
                s_v[wave][lane] = vp[lane];
                s_v[wave][32 + lane] = vp[32 + lane];
            }
        }
        __syncthreads();

        auto process = [&](int tile_n) {
            float scores[8];
            float rmax = m_val;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile_n) {
                    const float4 kv0 = unpack(s_k[k][lane]);
                    const float4 kv1 = unpack(s_k[k][32 + lane]);
                    float d = fmaf(q0.x, kv0.x, fmaf(q0.y, kv0.y, fmaf(q0.z, kv0.z, q0.w * kv0.w)));
                    d = fmaf(q1.x, kv1.x, fmaf(q1.y, kv1.y, fmaf(q1.z, kv1.z, fmaf(q1.w, kv1.w, d))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffff, d, off);
                    scores[k] = d;
                    rmax = fmaxf(rmax, d);
                }
            }
            const float alpha = (l_val > 0.0f) ? expf(m_val - rmax) : 0.0f;
            acc0.x *= alpha; acc0.y *= alpha; acc0.z *= alpha; acc0.w *= alpha;
            acc1.x *= alpha; acc1.y *= alpha; acc1.z *= alpha; acc1.w *= alpha;
            l_val *= alpha;
#if defined(STRATA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
            // The original generic kernel rounds this product before adding
            // the first probability. Prevent contraction in the tiled loop.
            asm("" : "+v"(l_val));
#endif
            m_val = rmax;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile_n) {
                    const float p = expf(scores[k] - m_val);
                    l_val += p;
                    const float4 vv0 = unpack(s_v[k][lane]);
                    const float4 vv1 = unpack(s_v[k][32 + lane]);
                    acc0.x = fmaf(p, vv0.x, acc0.x);
                    acc0.y = fmaf(p, vv0.y, acc0.y);
                    acc0.z = fmaf(p, vv0.z, acc0.z);
                    acc0.w = fmaf(p, vv0.w, acc0.w);
                    acc1.x = fmaf(p, vv1.x, acc1.x);
                    acc1.y = fmaf(p, vv1.y, acc1.y);
                    acc1.z = fmaf(p, vv1.z, acc1.z);
                    acc1.w = fmaf(p, vv1.w, acc1.w);
                }
            }
        };
        if (DoubleBuffer && j0 + 8 <= end) process(8);
        else process(min(8, end - j0));
        // With two tiles the next barrier also protects the previous reads.
        if constexpr (DoubleBuffer) buffer ^= 1;
        else __syncthreads();
    }
    if (lane == 0) {
        part_m[slot] = m_val;
        part_l[slot] = l_val;
    }
    auto* out = reinterpret_cast<float4*>(part_o + slot * 256);
    out[lane] = acc0;
    out[32 + lane] = acc1;
}

// One Wave32 computes the softmax weights for a 256-channel head.
// Broadcast each term in split order to preserve the serial FP32 FMA chain.
template<int Splits>
__device__ __forceinline__ float splitkv_sum_wave(const float* part_m, const float* part_l,
                                                  const float* part_o, int d) {
    static_assert(Splits == 24 || Splits == 48);
    constexpr int groups = (Splits + 31) / 32;
    __shared__ float weight[Splits];
    __shared__ int dense;
    if (d < 32) {
        float length[groups] = {}, maximum[groups] = {}, factor[groups];
        float gm = -INFINITY;
        #pragma unroll
        for (int i = 0; i < groups; ++i) {
            const int s = 32 * i + d;
            if (s < Splits && part_l[s] > 0.0f) {
                length[i] = part_l[s];
                maximum[i] = part_m[s];
                gm = fmaxf(gm, maximum[i]);
            }
        }
        #pragma unroll
        for (int gap = 16; gap; gap >>= 1)
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, gap));
        #pragma unroll
        for (int i = 0; i < groups; ++i)
            factor[i] = length[i] > 0.0f ? expf(maximum[i] - gm) : 0.0f;

        float den = 0.0f;
        #pragma unroll
        for (int s = 0; s < Splits; ++s) {
            const float l = __shfl_sync(0xffffffffu, length[s / 32], s % 32);
            const float f = __shfl_sync(0xffffffffu, factor[s / 32], s % 32);
            den = fmaf(l, f, den);
        }
        const float inv = den > 0.0f ? 1.0f / den : 0.0f;
        bool nonzero = true;
        #pragma unroll
        for (int i = 0; i < groups; ++i) {
            const int s = 32 * i + d;
            if (s < Splits) {
                const float w = factor[i] * inv;
                weight[s] = w;
                nonzero &= w != 0.0f;
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
        if (d == 0) dense = mask == 0xffffffffu;
    }
    __syncthreads();

    float acc = 0.0f;
    if (dense) {
        #pragma unroll
        for (int s = 0; s < Splits; ++s)
            acc = fmaf(weight[s], part_o[s * 256 + d], acc);
    } else {
        // Empty splits leave part_o unwritten. Skip underflowed weights too.
        #pragma unroll 4
        for (int s = 0; s < Splits; ++s)
            if (weight[s] != 0.0f) acc = fmaf(weight[s], part_o[s * 256 + d], acc);
    }
    return acc;
}
#endif

__device__ __forceinline__ float splitkv_sum_serial(const float* part_m, const float* part_l,
                                                    const float* part_o, int d, int n_splits) {
    __shared__ float s_m[kAttnSplitKVMax];
    __shared__ float s_l[kAttnSplitKVMax];
    __shared__ float s_w[kAttnSplitKVMax];

    if (d < n_splits) {
        s_m[d] = part_m[d];
        s_l[d] = part_l[d];
    }
    __syncthreads();

    if (d == 0) {
        float gm = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            if (s_l[s] > 0.0f) gm = fmaxf(gm, s_m[s]);
        }
        float den = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            if (s_l[s] > 0.0f) {
                const float f = expf(s_m[s] - gm);
                s_w[s] = f;
                den = fmaf(s_l[s], f, den);
            } else {
                s_w[s] = 0.0f;
            }
        }
        const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
        for (int s = 0; s < n_splits; ++s) s_w[s] *= inv;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) acc = fmaf(w, part_o[s * 256 + d], acc);
    }
    return acc;
}

template<int Splits = 0>
static __global__ void attn_splitkv_reduce_kernel(const float* __restrict__ part_m,
                                           const float* __restrict__ part_l,
                                           const float* __restrict__ part_o,
                                           const float* __restrict__ qg,
                                           float* __restrict__ out,
                                           int heads, int n_splits,
                                           int8_t* __restrict__ q_out = nullptr,
                                           __half2* __restrict__ ds_out = nullptr,
                                           uint8_t* __restrict__ fp4_out = nullptr,
                                           uint8_t* __restrict__ sf_out = nullptr,
                                           float* __restrict__ outer_out = nullptr,
                                           float fixed_outer = 0.125f) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = (size_t(m) * heads + head) * (Splits ? Splits : n_splits);

    float acc;
#ifdef STRATA_USE_HIP
    if constexpr (Splits != 0)
        acc = splitkv_sum_wave<Splits>(part_m + base, part_l + base, part_o + base * 256, d);
    else
#endif
        acc = splitkv_sum_serial(part_m + base, part_l + base, part_o + base * 256, d, n_splits);
    const float gate = qg[(size_t(m) * heads + head) * 512 + 256 + d];
    const size_t out_base = (size_t(m) * heads + head) * 256;
    const float val = acc * (1.0f / (1.0f + expf(-gate)));
    out[out_base + d] = val;
#ifndef STRATA_USE_HIP
    if (fp4_out && sf_out && outer_out && blockDim.x == 256) {
        const int loc = d & 15;
        const int blk16 = head * 16 + (d >> 4);
        const size_t row_w = size_t(heads) * 256;
        float bm = fabsf(val);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        uint8_t sf_byte = 0;
        const float inv_6_outer = 1.0f / (6.0f * fixed_outer);
        if (bm > 0.0f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
            uint16_t enc = 0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(enc) : "f"(bm * inv_6_outer));
            sf_byte = static_cast<uint8_t>(enc & 0x7Fu);
#else
            sf_byte = nvfp4::f32_to_f8_e4m3_rn(bm * inv_6_outer);
#endif
        }
        if (loc == 0) {
            sf_out[size_t(m) * (row_w >> 4) + blk16] = sf_byte;
            if (head == 0 && d == 0) outer_out[m] = fixed_outer;
        }
        const float sf_f32 = nvfp4::f8_e4m3_to_f32(sf_byte);
        const float inv = (sf_f32 > 0.0f) ? (1.0f / (sf_f32 * fixed_outer)) : 0.0f;
        const float qv0 = val * inv;
        const float qv1 = __shfl_down_sync(0xffffffffu, qv0, 1);
        if ((loc & 1) == 0) {
            uint8_t packed;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
            uint16_t pair = 0;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
                : "=h"(pair) : "f"(qv0), "f"(qv1));
            packed = static_cast<uint8_t>(pair & 0xFFu);
#else
            packed = static_cast<uint8_t>(nvfp4::encode_e2m1_rn(qv0) | (nvfp4::encode_e2m1_rn(qv1) << 4));
#endif
            fp4_out[size_t(m) * (row_w >> 1) + blk16 * 8 + (loc >> 1)] = packed;
        }
        __syncthreads();
        pdl_trigger();
    } else
#else
    (void)fp4_out; (void)sf_out; (void)outer_out; (void)fixed_outer;
#endif
    if (q_out && ds_out && blockDim.x == 256) {
        const int lane = d & 31;
        const int warp = d >> 5;
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = amax * (1.0f / 127.0f);
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * inv_s);
        q_out[out_base + d] = static_cast<int8_t>(q);
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) ds_out[(out_base >> 5) + warp] = __floats2half2_rn(scale, scale * float(qsum));
    }
}

} // namespace qwen4
