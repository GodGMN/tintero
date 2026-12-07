#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qwen4 {
namespace {

enum class KvMode : int {
    F16 = 0,
    Q8 = 1,
    Q4 = 2,
};

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <bool SkipIdentityRescale>
__device__ __forceinline__ bool keep_attention_scale(float old_max, float new_max) {
    // Equal infinities do not give an identity scale.
    return SkipIdentityRescale && old_max == new_max && isfinite(old_max);
}

// Fused Split-KV FlashDecoding for GQA (head_dim == 256, per_kv <= 8, M >= 1).
// Grid: (kv_heads, M, n_splits), Block: 256 threads (8 warps = up to 8 query heads sharing K/V).
// All 8 warps cooperatively stage 8 keys and 8 values via 100%-coalesced vectorized loads
// (uint32_t for Q8_0 KV, uint2 for FP16 KV) into zero-bank-conflict float4 shared memory,
// then each active head warp runs tiled online softmax in registers.
constexpr int kAttnSplitKVMax = 48;

template <KvMode KV, bool SkipIdentityRescale>
__global__ void attn_splitkv_decode_kernel(const float* __restrict__ qg,
                                           const void* __restrict__ k_cache_v,
                                           const void* __restrict__ v_cache_v,
                                           const void* __restrict__ k_scales_v,
                                           const void* __restrict__ v_scales_v,
                                           const int* __restrict__ selected,
                                           const int* __restrict__ visible,
                                           const int* __restrict__ use_selected,
                                           float* __restrict__ part_m,
                                           float* __restrict__ part_l,
                                           float* __restrict__ part_o,
                                           int heads, int kv_heads, int selected_stride, int n_splits) {
    const int kv_head = blockIdx.x;
    const int m = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int count = visible[m];
    const int per_kv = heads / kv_heads;

    const int j_start = (count * split_idx) / n_splits;
    const int j_end = (count * (split_idx + 1)) / n_splits;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (j_start >= j_end) {
        if (warp < per_kv && lane == 0) {
            const size_t slot = (size_t(m) * heads + kv_head * per_kv + warp) * n_splits + split_idx;
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    const int* sel = use_selected[m] ? (selected + size_t(m) * selected_stride) : nullptr;
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * 128) : (size_t(kv_heads) * 256);
    const size_t kv_head_off = (KV == KvMode::Q4) ? (size_t(kv_head) * 128) : (size_t(kv_head) * 256);
    const size_t sc_stride = size_t(kv_heads) * 8;
    const size_t sc_head_off = size_t(kv_head) * 8;
    const float scale = rsqrtf(256.0f);

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp < per_kv) {
        const float* q_ptr = qg + (size_t(m) * heads + kv_head * per_kv + warp) * 512;
        q0 = reinterpret_cast<const float4*>(q_ptr)[lane];
        q1 = reinterpret_cast<const float4*>(q_ptr)[32 + lane];
        q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
        q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
    }

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    __shared__ float4 s_k[8][64];
    __shared__ float4 s_v[8][64];

    const int g0 = lane >> 3;
    const int g1 = 4 + g0;

    for (int j0 = j_start; j0 < j_end; j0 += 8) {
        const int jw = j0 + warp;
        if (jw < j_end) {
            const size_t pos = size_t(sel ? sel[jw] : jw);
            const size_t kv_off = pos * kv_stride + kv_head_off;
            if constexpr (KV == KvMode::Q8) {
                const int8_t* kp = static_cast<const int8_t*>(k_cache_v) + kv_off;
                const int8_t* vp = static_cast<const int8_t*>(v_cache_v) + kv_off;
                const __half* k_scales = static_cast<const __half*>(k_scales_v);
                const __half* v_scales = static_cast<const __half*>(v_scales_v);
                const size_t sc_off = pos * sc_stride + sc_head_off;
                const uint32_t kr0 = reinterpret_cast<const uint32_t*>(kp)[lane];
                const uint32_t kr1 = reinterpret_cast<const uint32_t*>(kp + 128)[lane];
                const uint32_t vr0 = reinterpret_cast<const uint32_t*>(vp)[lane];
                const uint32_t vr1 = reinterpret_cast<const uint32_t*>(vp + 128)[lane];
                const float ks0 = __half2float(k_scales[sc_off + g0]);
                const float ks1 = __half2float(k_scales[sc_off + g1]);
                const float vs0 = __half2float(v_scales[sc_off + g0]);
                const float vs1 = __half2float(v_scales[sc_off + g1]);
                s_k[warp][lane] = make_float4(
                    float(static_cast<int8_t>(kr0)) * ks0,
                    float(static_cast<int8_t>(kr0 >> 8)) * ks0,
                    float(static_cast<int8_t>(kr0 >> 16)) * ks0,
                    float(static_cast<int8_t>(kr0 >> 24)) * ks0);
                s_k[warp][32 + lane] = make_float4(
                    float(static_cast<int8_t>(kr1)) * ks1,
                    float(static_cast<int8_t>(kr1 >> 8)) * ks1,
                    float(static_cast<int8_t>(kr1 >> 16)) * ks1,
                    float(static_cast<int8_t>(kr1 >> 24)) * ks1);
                s_v[warp][lane] = make_float4(
                    float(static_cast<int8_t>(vr0)) * vs0,
                    float(static_cast<int8_t>(vr0 >> 8)) * vs0,
                    float(static_cast<int8_t>(vr0 >> 16)) * vs0,
                    float(static_cast<int8_t>(vr0 >> 24)) * vs0);
                s_v[warp][32 + lane] = make_float4(
                    float(static_cast<int8_t>(vr1)) * vs1,
                    float(static_cast<int8_t>(vr1 >> 8)) * vs1,
                    float(static_cast<int8_t>(vr1 >> 16)) * vs1,
                    float(static_cast<int8_t>(vr1 >> 24)) * vs1);
            } else if constexpr (KV == KvMode::Q4) {
                const uint8_t* kp = static_cast<const uint8_t*>(k_cache_v) + kv_off;
                const uint8_t* vp = static_cast<const uint8_t*>(v_cache_v) + kv_off;
                const __half2* k_scales = static_cast<const __half2*>(k_scales_v);
                const __half2* v_scales = static_cast<const __half2*>(v_scales_v);
                const size_t sc_off = pos * sc_stride + sc_head_off;
                const uint16_t kr0 = reinterpret_cast<const uint16_t*>(kp)[lane];
                const uint16_t kr1 = reinterpret_cast<const uint16_t*>(kp + 64)[lane];
                const uint16_t vr0 = reinterpret_cast<const uint16_t*>(vp)[lane];
                const uint16_t vr1 = reinterpret_cast<const uint16_t*>(vp + 64)[lane];
                const __half2 ksm0 = k_scales[sc_off + g0];
                const __half2 ksm1 = k_scales[sc_off + g1];
                const __half2 vsm0 = v_scales[sc_off + g0];
                const __half2 vsm1 = v_scales[sc_off + g1];
                const float ks0 = __low2float(ksm0), km0 = __high2float(ksm0);
                const float ks1 = __low2float(ksm1), km1 = __high2float(ksm1);
                const float vs0 = __low2float(vsm0), vm0 = __high2float(vsm0);
                const float vs1 = __low2float(vsm1), vm1 = __high2float(vsm1);
                s_k[warp][lane] = make_float4(
                    fmaf(float(kr0 & 15), ks0, km0),
                    fmaf(float((kr0 >> 4) & 15), ks0, km0),
                    fmaf(float((kr0 >> 8) & 15), ks0, km0),
                    fmaf(float(kr0 >> 12), ks0, km0));
                s_k[warp][32 + lane] = make_float4(
                    fmaf(float(kr1 & 15), ks1, km1),
                    fmaf(float((kr1 >> 4) & 15), ks1, km1),
                    fmaf(float((kr1 >> 8) & 15), ks1, km1),
                    fmaf(float(kr1 >> 12), ks1, km1));
                s_v[warp][lane] = make_float4(
                    fmaf(float(vr0 & 15), vs0, vm0),
                    fmaf(float((vr0 >> 4) & 15), vs0, vm0),
                    fmaf(float((vr0 >> 8) & 15), vs0, vm0),
                    fmaf(float(vr0 >> 12), vs0, vm0));
                s_v[warp][32 + lane] = make_float4(
                    fmaf(float(vr1 & 15), vs1, vm1),
                    fmaf(float((vr1 >> 4) & 15), vs1, vm1),
                    fmaf(float((vr1 >> 8) & 15), vs1, vm1),
                    fmaf(float(vr1 >> 12), vs1, vm1));
            } else {
                const __half* kp = static_cast<const __half*>(k_cache_v) + kv_off;
                const __half* vp = static_cast<const __half*>(v_cache_v) + kv_off;
                const uint2 kr0 = reinterpret_cast<const uint2*>(kp)[lane];
                const uint2 kr1 = reinterpret_cast<const uint2*>(kp + 128)[lane];
                const uint2 vr0 = reinterpret_cast<const uint2*>(vp)[lane];
                const uint2 vr1 = reinterpret_cast<const uint2*>(vp + 128)[lane];
                const float2 kf0a = __half22float2(*reinterpret_cast<const __half2*>(&kr0.x));
                const float2 kf0b = __half22float2(*reinterpret_cast<const __half2*>(&kr0.y));
                const float2 kf1a = __half22float2(*reinterpret_cast<const __half2*>(&kr1.x));
                const float2 kf1b = __half22float2(*reinterpret_cast<const __half2*>(&kr1.y));
                const float2 vf0a = __half22float2(*reinterpret_cast<const __half2*>(&vr0.x));
                const float2 vf0b = __half22float2(*reinterpret_cast<const __half2*>(&vr0.y));
                const float2 vf1a = __half22float2(*reinterpret_cast<const __half2*>(&vr1.x));
                const float2 vf1b = __half22float2(*reinterpret_cast<const __half2*>(&vr1.y));
                s_k[warp][lane] = make_float4(kf0a.x, kf0a.y, kf0b.x, kf0b.y);
                s_k[warp][32 + lane] = make_float4(kf1a.x, kf1a.y, kf1b.x, kf1b.y);
                s_v[warp][lane] = make_float4(vf0a.x, vf0a.y, vf0b.x, vf0b.y);
                s_v[warp][32 + lane] = make_float4(vf1a.x, vf1a.y, vf1b.x, vf1b.y);
            }
        }
        __syncthreads();

        if (warp < per_kv) {
            const int tile_n = min(8, j_end - j0);
            float scores[8];
            float rmax = m_val;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile_n) {
                    const float4 kv0 = s_k[k][lane];
                    const float4 kv1 = s_k[k][32 + lane];
                    float d = fmaf(q0.x, kv0.x, fmaf(q0.y, kv0.y, fmaf(q0.z, kv0.z, q0.w * kv0.w)));
                    d = fmaf(q1.x, kv1.x, fmaf(q1.y, kv1.y, fmaf(q1.z, kv1.z, fmaf(q1.w, kv1.w, d))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffff, d, off);
                    scores[k] = d;
                    rmax = fmaxf(rmax, d);
                }
            }
            if (!(keep_attention_scale<SkipIdentityRescale>(m_val, rmax) && l_val > 0.0f)) {
                const float alpha = (l_val > 0.0f) ? expf(m_val - rmax) : 0.0f;
                acc0.x *= alpha; acc0.y *= alpha; acc0.z *= alpha; acc0.w *= alpha;
                acc1.x *= alpha; acc1.y *= alpha; acc1.z *= alpha; acc1.w *= alpha;
                l_val *= alpha;
            }
            m_val = rmax;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile_n) {
                    const float p = expf(scores[k] - m_val);
                    l_val += p;
                    const float4 vv0 = s_v[k][lane];
                    const float4 vv1 = s_v[k][32 + lane];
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
        }
        __syncthreads();
    }

    if (warp < per_kv) {
        const size_t slot = (size_t(m) * heads + kv_head * per_kv + warp) * n_splits + split_idx;
        if (lane == 0) {
            part_m[slot] = m_val;
            part_l[slot] = l_val;
        }
        reinterpret_cast<float4*>(part_o + slot * 256)[lane] = acc0;
        reinterpret_cast<float4*>(part_o + slot * 256)[32 + lane] = acc1;
    }
}

__global__ void attn_splitkv_reduce_kernel(const float* __restrict__ part_m,
                                           const float* __restrict__ part_l,
                                           const float* __restrict__ part_o,
                                           const float* __restrict__ qg,
                                           float* __restrict__ out,
                                           int heads, int n_splits) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = (size_t(m) * heads + head) * n_splits;

    __shared__ float s_m[kAttnSplitKVMax];
    __shared__ float s_l[kAttnSplitKVMax];
    __shared__ float s_w[kAttnSplitKVMax];

    if (d < n_splits) {
        s_m[d] = part_m[base + d];
        s_l[d] = part_l[base + d];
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
        if (w != 0.0f) acc = fmaf(w, part_o[(base + s) * 256 + d], acc);
    }
    const float gate = qg[(size_t(m) * heads + head) * 512 + 256 + d];
    out[(size_t(m) * heads + head) * 256 + d] = acc * d_sigmoid(gate);
}

} // namespace
} // namespace qwen4
