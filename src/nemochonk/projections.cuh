#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "model.hpp"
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
__device__ __forceinline__ float q6_gemv(const uint8_t* p, int cols, const int8_t* x, const half* scales) {
    const int lane = threadIdx.x, offset = q6_offset(lane);
    float sum = 0;
    #pragma unroll 4
    for (int b = 0; b < cols; b += 256, p += 210) {
        uint32_t a, c;
        float da, dc;
        unpack_q6(p, lane, offset, a, c, da, dc);
        const int i = b + offset, j = i + 64;
        sum += (da * __half2float(scales[i / 32])) * dot4(a, x + i);
        sum += (dc * __half2float(scales[j / 32])) * dot4(c, x + j);
    }
    return sum_warp(sum);
}

struct Q6Target {
    const uint8_t* weights;
    float* output;
    int rows;
};

// All matrices use the same quantized input and row stride. Scheduling their
// rows together avoids draining the GPU between short projections.
__global__ void project_q6_group(const int8_t* x, const half* scales,
                                 Q6Target q, Q6Target k, Q6Target v, Q6Target gate) {
    int row = blockIdx.x * 4 + threadIdx.y;
    Q6Target target;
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
    constexpr int stride = width/256 * 210;
    const float value = q6_gemv(target.weights + row*stride, width, x, scales);
    if (!threadIdx.x) target.output[row] = value;
}
#endif

template<int Type, int Tile>
__global__ void project(const uint8_t* w, int cols, int rows, size_t stride, const int8_t* x,
                        const half* scales, float* y, int tokens, const uint8_t* const* routed, int fanout) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
#if defined(__gfx1201__)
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

#ifdef STRATA_USE_HIP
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

struct Projections {
    int8_t* q;
    half* scales;
    cudaStream_t stream = nullptr;
#ifdef STRATA_USE_HIP
    bool gfx1201 = false;

    // Called after prepare(). Model validation fixes every input width at
    // 3072 and every output size here is a multiple of four.
    bool grouped_decode(const Layer& b, int tokens, float* query, float* key, float* value, float* gate) const {
        if (!gfx1201 || tokens != 1 || b.q.type != 14 || b.k.type != 14 || b.v.type != 14 ||
            (b.recurrent() && b.gate.type != 14)) return false;
        const int rows = b.q.rows + b.k.rows + b.v.rows + b.gate.rows;
        project_q6_group<<<rows/4, dim3(32,4), 0, stream>>>(q, scales, Q6Target{b.q.data, query, b.q.rows},
            Q6Target{b.k.data, key, b.k.rows}, Q6Target{b.v.data, value, b.v.rows},
            Q6Target{b.gate.data, gate, b.gate.rows});
        return true;
    }
#endif

    void operator()(Weight w, const float* x, float* y, int tokens,
                    const uint8_t* const* routes = nullptr, int fanout = 1) const {
        int n = tokens / fanout * w.cols;
        quantize<<<n / 256, 256, 0, stream>>>(x, q, scales, n);
        apply(w, y, tokens, routes, fanout);
    }

    // The returned view borrows the quantization workspace until the next input.
    // Quantization depends on the activation, not on the weight format.
    auto prepare(const float* x, int cols, int tokens) const {
        const int n = tokens * cols;
        quantize<<<n / 256, 256, 0, stream>>>(x, q, scales, n);
        return [this, cols, tokens](const Weight& w, float* y) {
            if (w.cols != cols) throw std::invalid_argument("mismatched shared projection width");
            apply(w, y, tokens, nullptr, 1);
        };
    }

    // The caller has already filled q and scales on this stream.
    void apply(Weight w, float* y, int tokens, const uint8_t* const* routes, int fanout) const {
        auto launch = [&]<int Type, int Tile>() {
            project<Type, Tile><<<dim3((w.rows + 3) / 4, (tokens + Tile - 1) / Tile), dim3(32, 4), 0, stream>>>(
                w.data, w.cols, w.rows, w.stride / w.rows, q, scales, y, tokens, routes, fanout);
        };
        switch (w.type) {
        case 8:
            if (tokens == 1) launch.template operator()<8, 1>();
            else launch.template operator()<8, 8>();
            break;
        case 14:
#ifdef STRATA_USE_HIP
            if (gfx1201 && tokens >= 8 && w.rows % 16 == 0 && !routes && fanout == 1) {
                project_q6_tile<<<dim3(w.rows/16, (tokens+7)/8), dim3(32,4), 0, stream>>>(
                    w.data, w.cols, w.rows, w.stride/w.rows, q, scales, y, tokens);
                break;
            }
#endif
            if (tokens == 1) launch.template operator()<14, 1>();
            else launch.template operator()<14, 8>();
            break;
        case 10: launch.template operator()<10, 1>(); break;
        case 16: launch.template operator()<16, 1>(); break;
        case 17: launch.template operator()<17, 1>(); break;
        case 18: launch.template operator()<18, 1>(); break;
        default: throw std::invalid_argument("unsupported Nano projection");
        }
    }
};

} // namespace nemo
