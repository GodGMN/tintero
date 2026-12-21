#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "model.hpp"
#include "mxfp4.cuh"
#include "../ik2/ik2_iq_tables.h"
#include "../qwen4/iq_lowbit.cuh"

namespace nemo {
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

__global__ void quantize(const float* x, int8_t* q, half* scales, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float f = x[i], a = max_warp(fabsf(f));
    q[i] = a == 0 ? 0 : __float2int_rn(f * (127.0f / a));
    if (!(i & 31)) scales[i / 32] = __float2half(a / 127);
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

template<int Type, int Tile>
__global__ void project(const uint8_t* w, int cols, int rows, size_t stride, const int8_t* x,
                        const half* scales, float* y, int tokens, const uint8_t* const* routed, int fanout) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const int first = blockIdx.y * Tile;
    const uint8_t* p = (routed ? routed[first] : w) + row * stride;
    float sum[Tile] = {};
    for (int b = 0; b < cols; b += 256) {
        uint32_t a, c;
        float da, dc, minus = 0;
        int i = b + lane * 8, j = i + 4;
        if constexpr (Type == 14) {
            const int h = lane >> 4, sub = (lane >> 3) & 1, off = 4 * (lane & 7);
            const uint32_t lo = load4(p + 64 * h + 32 * sub + off);
            const uint32_t hi = load4(p + 128 + 32 * h + off) >> (2 * sub);
            a = signed6((lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4));
            c = signed6(((lo >> 4) & 0x0f0f0f0f) | (hi & 0x30303030));
            const float d = iq::ld_half_aligned2(p + 208);
            i = b + h * 128 + sub * 32 + off;
            j = i + 64;
            da = d * int8_t(p[192 + (i % 256) / 16]);
            dc = d * int8_t(p[192 + (j % 256) / 16]);
            p += 210;
        } else if constexpr (Type == 8) {
            const auto* part = p + (lane >> 2) * 34;
            a = load4(part + 2 + (lane & 3) * 8);
            c = load4(part + 6 + (lane & 3) * 8);
            da = dc = iq::ld_half_aligned2(part);
            p += 272;
        } else if constexpr (Type == 10) {
            const auto* part = p + 16 + (lane >> 4) * 32 + (lane & 3) * 8;
            const int shift = 2 * ((lane >> 2) & 3);
            a = (load4(part) >> shift) & 0x03030303;
            c = (load4(part + 4) >> shift) & 0x03030303;
            const int sc = p[lane >> 1];
            da = dc = iq::ld_half_aligned2(p + 80) * (sc & 15);
            minus = iq::ld_half_aligned2(p + 82) * (sc >> 4);
            p += 84;
        } else if constexpr (Type == 18) {
            const uint32_t aux = load4(p + 66 + (lane >> 2) * 4);
            const uint32_t signs = iq::signs8((aux >> ((lane & 3) * 7)) & 127);
            a = iq::sign_u8x4_i8(grid3[p[2 + 2 * lane]], signs);
            c = iq::sign_u8x4_i8(grid3[p[3 + 2 * lane]], signs >> 4);
            da = dc = iq::ld_half_aligned2(p) * (.5f + float(aux >> 28)) * .5f;
            p += 98;
        } else if constexpr (Type == 39) {
            const int blk = lane >> 2, sub = lane & 3;
            mxfp4::decode_sub4(p + blk * mxfp4::kBlockBytes, sub, a, c, da);
            dc = da;
            i = b + blk * 32 + sub * 4;
            j = i + 16;
            p += 8 * mxfp4::kBlockBytes;
        } else {
            int32_t lo, hi;
            float delta;
            iq::decode8_i8<Type>(p, lane, da, lo, hi, delta);
            a = lo;
            c = hi;
            dc = da;
            p += Type == 16 ? 66 : 74;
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

__global__ void route_logits(const float* x, const float* w, float* result) {
    int r = blockIdx.x * 4 + threadIdx.y, t = blockIdx.y;
    float f = 0;
    for (int k = threadIdx.x; k < width; k += 32)
        f = fmaf(w[r * width + k], x[t * width + k], f);
    f = sum_warp(f);
    if (!threadIdx.x) result[t * experts + r] = f;
}

__global__ void project_bf16(const uint16_t* w, int cols, int rows, const float* x, float* y, int tokens) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int t = blockIdx.y;
    if (row >= rows || t >= tokens) return;
    const uint16_t* wr = w + static_cast<size_t>(row) * cols;
    const float* xt = x + static_cast<size_t>(t) * cols;
    float sum = 0.0f;
    for (int k = threadIdx.x; k < cols; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wr[k]) << 16);
        sum = fmaf(wf, xt[k], sum);
    }
    sum = sum_warp(sum);
    if (!threadIdx.x) y[static_cast<size_t>(t) * rows + row] = sum;
}

struct Projections {
    int8_t* q;
    half* scales;

    void operator()(Weight w, const float* x, float* y, int tokens,
                    const uint8_t* const* routes = nullptr, int fanout = 1) const {
        if (w.type == 30 && !routes) {
            project_bf16<<<dim3((w.rows + 3) / 4, tokens), dim3(32, 4)>>>(
                reinterpret_cast<const uint16_t*>(w.data), w.cols, w.rows, x, y, tokens);
            return;
        }
        int n = tokens / fanout * w.cols;
        quantize<<<n / 256, 256>>>(x, q, scales, n);
        auto launch = [&]<int Type, int Tile>() {
            project<Type, Tile><<<dim3((w.rows + 3) / 4, (tokens + Tile - 1) / Tile), dim3(32, 4)>>>(
                w.data, w.cols, w.rows, w.stride / w.rows, q, scales, y, tokens, routes, fanout);
        };
        switch (w.type) {
        case 8:
            if (tokens == 1) launch.template operator()<8, 1>();
            else launch.template operator()<8, 8>();
            break;
        case 14:
            if (tokens == 1) launch.template operator()<14, 1>();
            else launch.template operator()<14, 8>();
            break;
        case 10: launch.template operator()<10, 1>(); break;
        case 16: launch.template operator()<16, 1>(); break;
        case 17: launch.template operator()<17, 1>(); break;
        case 18: launch.template operator()<18, 1>(); break;
        case 39:
            if (routes || tokens == 1) launch.template operator()<39, 1>();
            else launch.template operator()<39, 8>();
            break;
        default: throw std::invalid_argument("unsupported Nano projection");
        }
    }
};

} // namespace nemo
