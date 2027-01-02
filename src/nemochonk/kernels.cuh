#pragma once

#include "projections.cuh"
#include "vision.hpp"
#include <algorithm>
#include <cmath>
#ifndef STRATA_USE_HIP
#include "sparse_w2.cuh"
#endif

namespace nemo {

__device__ float sum_block(float x) {
    __shared__ float part[32];
    int i = threadIdx.x;
    x = sum_warp(x);
    if (!(i & 31)) part[i / 32] = x;
    __syncthreads();
    float result = sum_warp((i & 31) < blockDim.x / 32 ? part[i & 31] : 0);
    __syncthreads();
    return result;
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void embed(const uint8_t* rows, float3* streams) {
    int t = blockIdx.x;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const auto* p = rows + ((t * width + j) / 32) * 34;
        float x = iq::ld_half_aligned2(p) * int8_t(p[2 + j % 32]);
        streams[t * width + j] = make_float3(x, x, x);
    }
}

__global__ void embed_bf16(const uint16_t* rows, float3* streams) {
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int i = blockIdx.x * width + j;
        const float x = __uint_as_float(uint32_t(rows[i]) << 16);
        streams[i] = make_float3(x, x, x);
    }
}

__global__ void embed_image(const float* rows, float3* streams) {
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int i = blockIdx.x * width + j;
        const float x = rows[i];
        streams[i] = make_float3(x, x, x);
    }
}

// Reuse the activation workspace before layer zero. A picture may cross chunks.
inline void overlay_images(std::span<const ImageRows> images, size_t pos, size_t n,
                           float* scratch, float3* streams, cudaStream_t stream) {
    for (const auto& image : images) {
        const size_t first = std::max(pos, image.first);
        const size_t end = std::min(pos+n, image.first + image.values.size()/width);
        if (first >= end) continue;
        const auto src = image.values.data() + (first-image.first)*width;
        if (cudaMemcpyAsync(scratch, src, (end-first)*width*sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            throw std::runtime_error("Pixtral embedding upload failed");
        embed_image<<<end-first,256,0,stream>>>(scratch, streams + (first-pos)*width);
    }
}

__global__ void read_streams(const float3* streams, const float* read, const float* gain, float* dst) {
    const int base = blockIdx.x * width;
    float ss = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float3 v = streams[base + j];
        float f = v.x * read[0] + v.y * read[1] + v.z * read[2];
        dst[base + j] = f;
        ss += f * f;
    }
    const float r = rsqrtf(sum_block(ss) / width + 1e-5f);
    for (int j = threadIdx.x; j < width; j += blockDim.x) dst[base + j] *= r * gain[j];
}

#ifdef STRATA_USE_HIP
using GreedyKey = unsigned long long;

// Decode one or both normalized reads of the same stream state. Each block
// retains its 12 values per lane across the original 256-thread reduction.
template<bool Quantize = false>
__global__ void read_decode(const float3* streams, const float* read, const float* gain, float* dst,
                            const float* read2, const float* gain2, float* dst2,
                            int8_t* q = nullptr, half* scales = nullptr,
                            const float* norm = nullptr, const float* bias = nullptr,
                            GreedyKey* winner = nullptr) {
    if (winner && !blockIdx.x && !threadIdx.x) *winner = 0;
    if (blockIdx.x) {
        read = read2;
        gain = gain2;
        dst = dst2;
    }
    const int base = blockIdx.y*width;
    streams += base;
    constexpr int items = width/256;
    float values[items], ss = 0;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const float3 v = streams[threadIdx.x + 256*i];
        // Match the gfx1201 read_streams contraction. Unrolling alone can
        // make the compiler round the x product first in some iterations.
        const float f = fmaf(v.z, read[2], fmaf(v.x, read[0], v.y * read[1]));
        values[i] = f;
        // Keep the first square rounded before adding the second.
        ss = fmaf(f, f, ss);
    }
    const float r = rsqrtf(sum_block(ss) / width + 1e-5f);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = threadIdx.x + 256*i;
        values[i] *= r * gain[j];
        if (Quantize && !blockIdx.x) quantize_value(values[i], q, scales, base+j);
        else dst[base+j] = values[i];
    }
    if constexpr (Quantize) {
        // Only the attention read feeds the mixed projection. The router
        // still consumes the second read in FP32. Match layer_norm's two
        // 256-thread reductions before quantizing the sparse query input.
        if (blockIdx.x || !norm) return;
        float s = 0;
        for (float f : values) s += f;
        const float mean = sum_block(s) / width;
        s = 0;
        for (float& f : values) {
            f -= mean;
            s += f*f;
        }
        const float inv = rsqrtf(sum_block(s) / width + 1e-6f);
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int j = threadIdx.x + 256*i;
            quantize_value(values[i] * inv * norm[j] + bias[j], q, scales, gridDim.y*width+base+j);
        }
    }
}
#endif

__device__ __forceinline__ float3 mix_streams(float3 v, const half* mix, const float* write, float u) {
    float y[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        y[k] = v.x * __half2float(mix[3*k]) + v.y * __half2float(mix[3*k+1]) +
               v.z * __half2float(mix[3*k+2]) + u * write[k];
    return make_float3(y[0], y[1], y[2]);
}

__device__ __forceinline__ float load_mix(const uint8_t* p, int type, int idx) {
    if (type == 0) return reinterpret_cast<const float*>(p)[idx];
    if (type == 30) return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p)[idx]) << 16);
    return __half2float(reinterpret_cast<const half*>(p)[idx]);
}

__device__ __forceinline__ float3 mix_streams(float3 v, const uint8_t* mix, int mix_type, const float* write, float u) {
    float y[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        y[k] = v.x * load_mix(mix, mix_type, 3*k) + v.y * load_mix(mix, mix_type, 3*k+1) +
               v.z * load_mix(mix, mix_type, 3*k+2) + u * write[k];
    return make_float3(y[0], y[1], y[2]);
}

__global__ void write_streams(float3* streams, const uint8_t* mix, int mix_type, const float* write,
                              const float* x, const float* add) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const float u = x[j] + (add ? add[j] : 0.0f);
    const float3 v = streams[j];
    streams[j] = mix_streams(v, mix, mix_type, write, u);
}

__global__ void write_streams(float3* streams, const half* mix, const float* write, const float* x,
                              const float* add) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    streams[j] = mix_streams(streams[j], mix, write, x[j] + (add ? add[j] : 0.0f));
}

#ifdef STRATA_USE_HIP
// Each output row owns one stream triplet. Only the latent expansion
// adds the shared FFN output, in the same order as write_streams.
template<int Cols, int N, int Type>
__global__ void project_dense_residual(const uint8_t* w, const int8_t* x, const half* scales,
                                    float3* streams, const uint8_t* mix, int mix_type, const float* write, const float* shared) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    float values[N] = {};
    dense_rows<N,Type>(w, row, Cols, x, scales, values);
    #pragma unroll
    for (int t = 0; t < N; ++t) {
        if (!threadIdx.x) {
            const int j = t*width + row;
            const float u = Cols == latent ? shared[j] + values[t] : values[t] + 0.0f;
            streams[j] = mix_streams(streams[j], mix, mix_type, write, u);
        }
    }
}
#endif

#ifdef STRATA_USE_HIP
__global__ void relu_quantize(const float* values, int8_t* q, half* scales) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    quantize_value(activation(values[i]), q, scales, i);
}
#endif

__global__ void relu_squared(float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    values[i] = activation(values[i]);
}

__global__ void choose(const float* logits, const float* bias, float scale, int* ids, float* weights) {
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ float scores[experts], wg[selected], best[16];
    const float prob = sigmoid(logits[t * experts + i]);
    scores[i] = prob + bias[i];
    __syncthreads();
    for (int k = 0; k < selected; ++k) {
        float s = max_warp(scores[i]);
        if (!(i & 31)) best[i / 32] = s;
        __syncthreads();
        s = max_warp((i & 31) < 16 ? best[i & 31] : -INFINITY);
        const int id = __syncthreads_count(scores[i] == s);
        if (id == 1) {
            if (scores[i] == s) {
                ids[t * selected + k] = i;
                wg[k] = prob;
                scores[i] = -INFINITY;
            }
        } else if (i == 0) {
            for (int j = 0; j < experts; ++j) {
                if (scores[j] == s) {
                    ids[t * selected + k] = j;
                    wg[k] = sigmoid(logits[t * experts + j]);
                    scores[j] = -INFINITY;
                    break;
                }
            }
        }
        __syncthreads();
    }
    if (i < selected) {
        float total = 0;
        for (int j = 0; j < selected; ++j) total += wg[j];
        weights[t * selected + i] = scale * wg[i] / fmaxf(total, 6.103515625e-5f);
    }
}

// Full layers keep each GGUF projection contiguous. Resolve both addresses
// on the GPU so routing needs no host synchronization or pointer upload.
__global__ void resident_routes(const int* ids, const uint8_t** pointers, const uint8_t* base,
                                size_t up, size_t down, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int id = ids[i];
    pointers[i] = base + id * up;
    pointers[count+i] = base + experts * up + id * down;
}

#ifdef STRATA_USE_HIP
struct DecodeRoutes {
    const float *logits, *bias;
    float scale;
    int* ids;
    float* weights;
    const uint8_t** pointers;
    const uint8_t* base;
    size_t up, down;
};

// Four consecutive experts per lane. Resolve ties in increasing wave,
// lane and slot order without a serial search over all 512 experts.
template<int N>
__device__ void choose_decode(DecodeRoutes routes, const uint8_t* down = nullptr) {
    // Up pointers for all tokens precede all down pointers.
    routes.logits += blockIdx.x*experts;
    routes.ids += blockIdx.x*selected;
    routes.weights += blockIdx.x*selected;
    routes.pointers += blockIdx.x*selected;
    static_assert(experts == 4*32*4);
    const int wave = threadIdx.y, lane = threadIdx.x, tid = wave*32+lane;
    __shared__ float peaks[4], wg[selected];
    __shared__ int ids[selected];
    float prob[4], score[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        prob[j] = sigmoid(routes.logits[tid*4+j]);
        score[j] = prob[j] + routes.bias[tid*4+j];
    }
    for (int k = 0; k < selected; ++k) {
        float local = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
        float peak = max_warp(local);
        const int first = __ffs(__ballot_sync(0xffffffff, local == peak))-1;
        if (!lane) peaks[wave] = peak;
        __syncthreads();
        int winner = 0;
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            if (peaks[j] > peaks[winner]) winner = j;
        if (wave == winner && lane == first) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (score[j] == peak) {
                    const int id = tid*4+j;
                    ids[k] = id;
                    wg[k] = prob[j];
                    score[j] = -INFINITY;
                    break;
                }
            }
        }
        __syncthreads();
    }
    if (tid < selected) {
        float total = 0;
        for (int j = 0; j < selected; ++j) total += wg[j];
        routes.weights[tid] = routes.scale * wg[tid] / fmaxf(total, 6.103515625e-5f);
        const int id = ids[tid];
        routes.ids[tid] = id;
        routes.pointers[tid] = routes.base + id*routes.up;
        routes.pointers[N*selected+tid] = (down ? down : routes.base + experts*routes.up) + id*routes.down;
    }
}

// Once the shared FFN is done, its input scratch can hold the compressed
// routed activations. Schedule the longer router dots in the same grid.
template<int N, class T>
__global__ void router_compress(const T* router, const float* routed, float* scores,
                                const uint8_t* w, const int8_t* q, const half* scales, float* compressed) {
    const int row = blockIdx.x*4 + threadIdx.y;
    if (row >= experts) {
        dense_store<N,8>(w, width, q, scales, compressed, latent, row-experts);
        return;
    }
    router_rows<N>(row, routed, router, scores);
}

template<int N>
__global__ void select_routes(DecodeRoutes routes) {
    choose_decode<N>(routes);
}

// The shared FFN is independent of the router. Its down projection can
// run alongside selection, before the next dispatch reads expert pointers.
template<int N = 1, int Type = 14>
__global__ void project_router_down(const uint8_t* w, const int8_t* x, const half* scales,
                                    float* output, DecodeRoutes routes) {
    if (blockIdx.x < N) {
        choose_decode<N>(routes);
        return;
    }
    const int row = (blockIdx.x-N)*4 + threadIdx.y;
    dense_store<N,Type>(w, hidden, x, scales, output, width, row);
}
#endif

__global__ void combine(const float* x, const float* weights, const float* norm, float* y) {
    int t = blockIdx.x;
    float ss = 0;
    for (int j = threadIdx.x; j < latent; j += blockDim.x) {
        float f = 0;
        for (int e = t * selected; e < (t+1) * selected; ++e) f += x[e * latent + j] * weights[e];
        y[t * latent + j] = f;
        ss += f * f;
    }
    float r = rsqrtf(sum_block(ss) / latent + 1e-5f);
    for (int j = threadIdx.x; j < latent; j += blockDim.x) {
        const int i = t * latent + j;
        y[i] *= r * norm[j];
    }
}

#ifdef STRATA_USE_HIP
// Each lane owns the same three coordinates as combine. Interleave
// independent coordinates, preserving both the expert and square order.
__global__ void combine_decode(const float* x, const float* weights, const float* norm, int8_t* q, half* scales) {
    x += blockIdx.x*selected*latent;
    weights += blockIdx.x*selected;
    q += blockIdx.x*latent;
    scales += blockIdx.x*(latent/32);
    constexpr int items = latent/256;
    float sums[items] = {};
    #pragma unroll
    for (int e = 0; e < selected; ++e) {
        #pragma unroll
        for (int i = 0; i < items; ++i)
            sums[i] = fmaf(x[e*latent + threadIdx.x + 256*i], weights[e], sums[i]);
    }
    float ss = 0;
    #pragma unroll
    for (int i = 0; i < items; ++i) ss = fmaf(sums[i], sums[i], ss);
    const float r = rsqrtf(sum_block(ss) / latent + 1e-5f);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = threadIdx.x + 256*i;
        quantize_value(sums[i] * (r * norm[j]), q, scales, j);
    }
}
#endif

struct RecurrentGates {
    const uint16_t *alpha, *beta;
    const float* input;
    float *a, *b;
};

// Three previous unfiltered samples per channel persist between chunks.
template<bool Normalize = false>
__global__ void convolution(float* history, const float* filter, const float* q, const float* k,
                            const float* v, float* mixed, int tokens, float* snapshots = nullptr, int stride = 0,
                            RecurrentGates gates = {}) {
    // BF16 decay and update projections consume the same input as Q/K/V.
    // Schedule them alongside the history update, one wave per scalar.
    if constexpr (Normalize) {
        if (blockIdx.x >= channels/128) {
            const int wave = (blockIdx.x - channels/128)*4 + threadIdx.x/32;
            const int t = wave/(4*heads), row = wave%(4*heads);
            const int lane = threadIdx.x%32;
            const auto* w = row < heads ? gates.alpha + row*width : gates.beta + (row-heads)*width;
            float dot = 0;
            #pragma unroll 16
            for (int i = lane; i < width; i += 32)
                dot = fmaf(__uint_as_float(uint32_t(w[i]) << 16), gates.input[t*width+i], dot);
            dot = sum_warp(dot);
            if (!lane) {
                if (row < heads) gates.a[t*heads+row] = dot;
                else gates.b[t*3*heads+row-heads] = dot;
            }
            return;
        }
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float a = history[c], b = history[channels+c], d = history[2*channels+c];
    const float4 w = reinterpret_cast<const float4*>(filter)[c];
#ifdef STRATA_USE_HIP
    // Keep the contraction order identical at every rollback point.
    #pragma unroll 1
#endif
    for (int t = 0; t < tokens; ++t) {
        float f = c < width ? q[t*width+c] :
                  c < 4*width ? k[t*9216+c-width] : v[t*4608+c-4*width];
        float s = w.x * a + w.y * b + w.z * d + w.w * f;
        float value = s * sigmoid(s);
        if constexpr (Normalize) {
            // One 128-channel Q/K head per block, just like l2_queries_keys.
            if (c < 4*width) value *= rsqrtf(sum_block(value*value) + 1e-6f);
        }
        mixed[t*channels+c] = value;
        a = b; b = d; d = f;
        if constexpr (Normalize) {
            if (snapshots && t+1 < tokens) {
                auto* saved = snapshots + t*stride;
                saved[c] = a;
                saved[channels+c] = b;
                saved[2*channels+c] = d;
            }
        }
    }
    history[c] = a; history[channels+c] = b; history[2*channels+c] = d;
}

__global__ void l2_queries_keys(float* mixed) {
    int start = blockIdx.y * channels + blockIdx.x * 128;
    float f = mixed[start + threadIdx.x];
    mixed[start + threadIdx.x] = f * rsqrtf(sum_block(f*f) + 1e-6f);
}

#ifdef STRATA_USE_HIP
// Neighbouring tiles overlap by the three raw samples to the left.
// Only tile zero touches persistent history, so no workgroup waits for
// another tile to finish. The extra blocks prepare each scalar gate once
// for all 64 state columns, reusing the projection buffers in place.
constexpr int conv_tile = 8;
__global__ void prefill_conv(float* history, const float* filter, const float* q, const float* k,
                             const float* v, float* mixed, int tokens, float* alpha, float* beta,
                             const float* bias, const float* decay) {
    const int first = blockIdx.y * conv_tile;
    if (blockIdx.x >= channels/128) {
        const int t = first + blockIdx.x - channels/128;
        const int j = threadIdx.x;
        if (t >= tokens) return;
        if (j < heads) {
            const float a = alpha[t*heads + j] + bias[j];
            alpha[t*heads + j] = expf(decay[j] * (fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)))));
        }
        if (j < 3*heads) {
            const int i = t*3*heads + j;
            beta[i] = sigmoid(beta[i]);
        }
        return;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int stride = c < width ? width : c < 4*width ? 9216 : 4608;
    const float* x = c < width ? q+c : c < 4*width ? k+(c-width) : v+(c-4*width);
    float a = first ? x[(first-3)*stride] : history[c];
    float b = first ? x[(first-2)*stride] : history[channels+c];
    float d = first ? x[(first-1)*stride] : history[2*channels+c];
    const float4 w = reinterpret_cast<const float4*>(filter)[c];
    #pragma unroll 1
    for (int t = first; t < min(first+conv_tile, tokens); ++t) {
        const float f = x[t*stride];
        const float s = w.x * a + w.y * b + w.z * d + w.w * f;
        float value = s * sigmoid(s);
        if (c < 4*width) value *= rsqrtf(sum_block(value*value) + 1e-6f);
        mixed[t*channels+c] = value;
        a = b; b = d; d = f;
    }
    if (!first) {
        history[c] = x[(tokens-3)*stride];
        history[channels+c] = x[(tokens-2)*stride];
        history[2*channels+c] = x[(tokens-1)*stride];
    }
}
#endif

template<bool Prepared>
__device__ __forceinline__ float recurrent_sum(float x) {
#if defined(__gfx1151__)
    if constexpr (Prepared) {
        // Preserve sum_warp's XOR order with immediate lane offsets.
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (16 << 10)));
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (8 << 10)));
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 31 | (4 << 10)));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
        x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
        return x;
    }
#endif
    return sum_warp(x);
}

template<bool Prepared = false>
__global__ void recurrent(float* state, const float* mixed, const float* alpha, const float* beta,
                          const float* bias, const float* decay, const float* gate, float* out, int tokens,
                          float* anchor = nullptr, int snapshot_stride = 0) {
    const int lane = threadIdx.x, h = blockIdx.x, col = blockIdx.y * 4 + threadIdx.y;
    const int idx = h * 64 + col;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state[idx * 128 + i * 32 + lane];
    for (int t = 0; t < tokens; ++t) {
        const float* q = mixed + t * channels + h * 128;
        float g = alpha[t * heads + h];
        if constexpr (!Prepared) {
            const float a = g + bias[h];
            g = expf(decay[h] * (fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)))));
        }
        // GDP uses three ordered updates, applying decay once and reading only the last state.
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const float* k = q + (step + 1) * width;
            float dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot += s[i] * k[i * 32 + lane];
            const float v = mixed[t * channels + 4 * width + step * 1536 + idx];
            const float factor = step == 0 ? g : 1.0f;
            const float rate = beta[(3*t + step) * heads + h];
            const float delta = (v - factor * recurrent_sum<Prepared>(dot)) * (Prepared ? rate : sigmoid(rate));
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = factor * s[i] + delta * k[i * 32 + lane];
        }
        if (anchor && t+1 < tokens) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) anchor[t*snapshot_stride + idx * 128 + i * 32 + lane] = s[i];
        }
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += s[i] * q[i * 32 + lane];
        const float value = recurrent_sum<Prepared>(dot) * 0.08838834764831845f;
        if (!lane) {
            const float z = gate[t * 1536 + idx];
            out[t * 1536 + idx] = value * z * sigmoid(z);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) state[idx * 128 + i * 32 + lane] = s[i];
}

#ifdef STRATA_USE_HIP
// One workgroup owns a full GDP head. Each wave updates two columns and
// saves every rollback point before reusing its state for the next row.
// Only gated values cross waves, so the RMS and Q8 epilogue need no global
// intermediate. The two 32-lane partial sums match norm_heads below.
__global__ void recurrent_quant(float* state, const float* mixed, const float* alpha, const float* beta,
                                const float* bias, const float* decay, const float* gate, const float* weight,
                                int8_t* out, half* scales, int tokens, float* anchor, int stride) {
    constexpr int Waves = 32, Rows = 2;
    const int tid = threadIdx.x, h = blockIdx.x, lane = tid % 32, wave = tid / 32;
    const int base = h * 64;
    __shared__ float raw[8][64], partial[8][2];
    float s[Rows][4];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int idx = base + wave + r * Waves;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[r][i] = state[idx * 128 + i * 32 + lane];
    }
    for (int t = 0; t < tokens; ++t) {
        const float* q = mixed + t * channels + h * 128;
        const float a = alpha[t * heads + h] + bias[h];
        const float g = expf(decay[h] * (fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)))));
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const float* k = q + (step + 1) * width;
            const float factor = step == 0 ? g : 1.0f;
            const float rate = sigmoid(beta[(3 * t + step) * heads + h]);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int idx = base + wave + r * Waves;
                float dot = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) dot += s[r][i] * k[i * 32 + lane];
                const float v = mixed[t * channels + 4 * width + step * 1536 + idx];
                const float delta = (v - factor * sum_warp(dot)) * rate;
                #pragma unroll
                for (int i = 0; i < 4; ++i) s[r][i] = factor * s[r][i] + delta * k[i * 32 + lane];
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int j = wave + r * Waves, idx = base + j;
            if (anchor && t + 1 < tokens) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) anchor[t * stride + idx * 128 + i * 32 + lane] = s[r][i];
            }
            float dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot += s[r][i] * q[i * 32 + lane];
            const float value = sum_warp(dot) * 0.08838834764831845f;
            if (!lane) {
                const float z = gate[t * 1536 + idx];
                raw[t][j] = value * z * sigmoid(z);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int idx = base + wave + r * Waves;
        #pragma unroll
        for (int i = 0; i < 4; ++i) state[idx * 128 + i * 32 + lane] = s[r][i];
    }
    __syncthreads();
    const int t = tid / 64, c = tid % 64;
    if (t < tokens) {
        const float f = raw[t][c];
        const float sum = sum_warp(f * f);
        if (!lane) partial[t][c / 32] = sum;
    }
    __syncthreads();
    if (t < tokens) {
        const float sum = partial[t][0] + partial[t][1];
        const float value = raw[t][c] * rsqrtf(sum / 64 + 1e-5f) * weight[base + c];
        quantize_value(value, out, scales, t * 1536 + base + c);
    }
}
#endif

template<bool Quantize = false>
__global__ void norm_heads(float* x, const float* weight, int8_t* q = nullptr, half* scales = nullptr) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    float f = x[i];
    const float value = f * rsqrtf(sum_block(f*f) / 64 + 1e-5f) * weight[i % 1536];
    if constexpr (Quantize) quantize_value(value, q, scales, i);
    else x[i] = value;
}

__device__ __forceinline__ void normalize_layer(float* x, const float* w, const float* b, int n) {
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    float mean = sum_block(s) / n;
    s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float f = x[i] - mean;
        s += f * f;
    }
    float r = rsqrtf(sum_block(s) / n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = (x[i] - mean) * r * w[i] + b[i];
}

__global__ void layer_norm(float* x, const float* w, const float* b, int n) {
    normalize_layer(x + blockIdx.x*n, w, b, n);
}

#ifdef STRATA_USE_HIP
// The grouped query projection uses a separate output so the key can
// stay live until this block writes the normalized index into the cache.
__global__ void store_kv_decode(half* kv, const float* k, const float* v, float* index,
                                const float* norm, const float* bias, int pos, const int* position) {
    const int t = blockIdx.x;
    half* dst = kv + (position ? position[t] : pos+t) * 640;
    k += t*256;
    v += t*256;
    index += t*128;
    const int j = threadIdx.x;
    for (int i = j; i < 256; i += 128) {
        dst[i] = __float2half(k[i]);
        dst[256+i] = __float2half(v[i]);
    }
    normalize_layer(index, norm, bias, 128);
    dst[512+j] = __float2half(index[j]);
}
#endif

__global__ void store_kv(half* kv, const float* k, const float* v, const float* index, int pos,
                         const int* position = nullptr) {
    if (position) pos = *position;
    int t = blockIdx.x, j = threadIdx.x;
    half* dst = kv + (pos + t) * 640;
    dst[j] = __float2half(k[256*t+j]);
    dst[j+256] = __float2half(v[256*t+j]);
    if (j < 128) dst[j+512] = __float2half(index[128*t+j]);
}

__global__ void index_scores(const float* q, const float* weights, const half* kv,
                             float* scores, int pos, int stride, const int* position = nullptr) {
    if (position) pos = *position;
    const int t = blockIdx.y;
    for (int p = blockIdx.x*8 + threadIdx.y; p <= pos+t; p += gridDim.x*8) {
        float sum = 0;
        for (int h = 0; h < 4; ++h) {
            float dot = 0;
            for (int i = threadIdx.x; i < 128; i += 32)
                dot += q[(t*4+h)*128+i] * __half2float(kv[p*640+512+i]);
            sum += fmaxf(0.0f, sum_warp(dot)) * weights[t*4+h];
        }
        if (!threadIdx.x) scores[t*stride+p] = sum;
    }
}

inline void score_index_rows(const float* q, const float* weights, const half* kv, float* scores,
                             int pos, int stride, int tokens, cudaStream_t stream, const int* position) {
    // A replay can start anywhere in the long bucket. Bound the fixed grid
    // and let each wave score more keys as the live prefix grows.
    const int keys = position ? std::min(stride, 16384) : stride;
    index_scores<<<dim3((keys+7)/8,tokens),dim3(32,8),0,stream>>>(
        q, weights, kv, scores, pos, stride, position);
}

__device__ unsigned ordered(float f) {
    unsigned bits = __float_as_uint(f);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

#ifdef STRATA_USE_HIP
// Match the left-to-right max_element scan. Equal logits (including
// signed zeros) prefer the lowest token ID. A NaN in row zero stays
// first, while later NaNs never replace the running maximum.
__device__ __forceinline__ GreedyKey greedy_key(float score, unsigned row) {
    const unsigned rank = isnan(score) ? (row == 0 ? ~0u : 0u) : ordered(score == 0.f ? 0.f : score);
    return (GreedyKey(rank) << 32) | ~row;
}

template<int Type>
__global__ void project_dense_greedy(const uint8_t* weights, const int8_t* x, const half* scales,
                                  GreedyKey* winner) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    float score[1] = {};
    dense_rows<1,Type>(weights, row, width, x, scales, score);
    if (!threadIdx.x) atomicMax(winner, greedy_key(score[0], row));
}
#endif

// Exclusive rank and total within a 256-thread block, in position order.
__device__ int rank_selected(bool selected_row, int& total) {
    __shared__ int counts[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffff, selected_row);
    if (!lane) counts[warp] = __popc(mask);
    __syncthreads();
    int rank = __popc(mask & ((1u << lane) - 1));
    total = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < warp) rank += counts[i];
        total += counts[i];
    }
    __syncthreads();
    return rank;
}

// Radix selection of the exact 2048th score. Ties are resolved by position.
__global__ void index_keys(const float* scores, int* output, int pos, int stride) {
    int n = pos + blockIdx.x + 1;
    if (n <= index_limit) return;
    scores += blockIdx.x * stride;
    output += blockIdx.x * index_limit;
    unsigned prefix = 0;
    for (unsigned bit = 1u << 31; bit; bit >>= 1) {
        int count = 0;
        for (int j = threadIdx.x; j < n; j += blockDim.x)
            count += ordered(scores[j]) >= (prefix | bit);
        if (sum_block(float(count)) >= index_limit) prefix |= bit;
    }
    int greater = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) greater += ordered(scores[j]) > prefix;
    int ties = index_limit - int(sum_block(float(greater)));
    int used = 0;
    for (int base = 0; base < n && used < index_limit; base += 256) {
        const int j = base + threadIdx.x;
        const unsigned score = j < n ? ordered(scores[j]) : 0;
        int equal, count;
        const int order = rank_selected(j < n && score == prefix, equal);
        const bool keep = j < n && (score > prefix || (score == prefix && order < ties));
        const int offset = rank_selected(keep, count);
        if (keep) output[used + offset] = j;
        used += count;
        ties -= equal;
    }
}

#ifdef STRATA_USE_HIP
// Count preceding entries across a block of whole Wave32 groups.
__device__ int exclusive_count(int count) {
    __shared__ int totals[32];
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    int inclusive = count;
    for (int step = 1; step < 32; step *= 2) {
        int prior = __shfl_up_sync(0xffffffff, inclusive, step);
        if (lane >= step) inclusive += prior;
    }
    if (lane == 31) totals[wave] = inclusive;
    __syncthreads();
    int offset = int(sum_warp(lane < wave ? totals[lane] : 0));
    __syncthreads();
    return offset + inclusive - count;
}

// Bin the original (token, top-k rank) slots into single-expert tiles.
// The atomic order only assigns work to lanes. Projection results go back
// to the original slots, preserving combine's summation order.
template<int Tile, bool Quantize = false>
__global__ void group_routes(const int* ids, int count, int* groups, const float* input = nullptr,
                             int8_t* q = nullptr, half* scales = nullptr) {
    if constexpr (Quantize) {
        // Only block zero accesses the group schedule. Other blocks prepare
        // independent 32-value groups of the compressed expert input.
        if (blockIdx.x) {
            const int i = (blockIdx.x - 1) * experts + threadIdx.x;
            if (i < (count / selected) * latent) quantize_value(input[i], q, scales, i);
            return;
        }
    }
    __shared__ int counts[experts], starts[experts];
    const int e = threadIdx.x;
    counts[e] = 0;
    __syncthreads();
    for (int i = e; i < count; i += experts) atomicAdd(&counts[ids[i]], 1);
    __syncthreads();

    const int tiles = (counts[e]+Tile-1)/Tile;
    const int first = exclusive_count(tiles);
    if (e == experts-1) groups[0] = first + tiles;
    starts[e] = first*Tile;
    for (int i = counts[e]; i < tiles*Tile; ++i) groups[1+first*Tile+i] = -1;
    __syncthreads();
    for (int i = e; i < count; i += experts)
        groups[1 + atomicAdd(&starts[ids[i]], 1)] = i;
}

// Each thread keeps a consecutive slice of the ordered keys in registers
// through all 32 radix decisions. Two scans preserve ties and position order.
template<int Items>
__global__ void index_keys_cached(const float* scores, int* output, int pos, int stride,
                                  const int* position = nullptr) {
    if (position) pos = *position;
    const int n = pos + blockIdx.x + 1;
    if (n <= index_limit) return;
    const int base = threadIdx.x * Items;
    scores += blockIdx.x * stride;
    output += blockIdx.x * index_limit;
    // Padding sorts last, even if a real key is zero, because earlier
    // positions win ties and n > index_limit.
    unsigned keys[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        keys[i] = base+i < n ? ordered(scores[base+i]) : 0;

    unsigned prefix = 0;
    for (unsigned bit = 1u << 31; bit; bit >>= 1) {
        int count = 0;
        #pragma unroll
        for (int i = 0; i < Items; ++i) count += keys[i] >= (prefix | bit);
        if (sum_block(float(count)) >= index_limit) prefix |= bit;
    }

    int greater = 0, equal = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        greater += keys[i] > prefix;
        equal += keys[i] == prefix;
    }
    const int ties = index_limit - int(sum_block(float(greater)));
    int rank = exclusive_count(equal);
    unsigned mask = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        if (keys[i] > prefix || (keys[i] == prefix && rank < ties)) mask |= 1u << i;
        rank += keys[i] == prefix;
    }
    int dst = exclusive_count(__popc(mask));
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        if (mask & (1u << i)) output[dst++] = base+i;
}

// One thread owns one key. All threads read the same query elements,
// and reuse their key across the four heads and adjacent queries.
template<int Tile>
__global__ void index_scores_tile(const float* __restrict__ q, const float* __restrict__ weights,
                                  const half* __restrict__ kv, float* __restrict__ scores,
                                  int pos, int stride, int queries) {
    const int first = blockIdx.y * Tile;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pos + min(first + Tile, queries)) return;
    float key[128];
    #pragma unroll
    for (int j = 0; j < 128; ++j) key[j] = __half2float(kv[p*640 + 512 + j]);

    float sum[Tile] = {};
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            const int i = min(first+t, queries-1)*4+h;
            // Recreate the 32 lane accumulators, then the original XOR
            // tree at distances 16, 8, 4, 2 and 1 without lane shuffles.
            float dot[32] = {};
            #pragma unroll
            for (int j = 0; j < 128; ++j)
                dot[j%32] = fmaf(q[i*128+j], key[j], dot[j%32]);
            #pragma unroll
            for (int d = 16; d; d >>= 1)
                for (int j = 0; j < d; ++j) dot[j] += dot[j+d];
            sum[t] += fmaxf(0.0f, dot[0]) * weights[i];
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t)
        if (first+t < queries && p <= pos+first+t) scores[(first+t)*stride+p] = sum[t];
}

constexpr int index_query_tile = 6;
inline void score_index_tile(const float* q, const float* weights, const half* kv, float* scores,
                             int pos, int stride, int queries, cudaStream_t stream) {
    constexpr int tile = index_query_tile, threads = 64;
    const dim3 grid((pos+queries+threads-1)/threads, (queries+tile-1)/tile);
    index_scores_tile<tile><<<grid,threads,0,stream>>>(q, weights, kv, scores, pos, stride, queries);
}

// Direct dispatch ends at the last row. A graph may cover a much
// larger bucket, so read each query's actual causal bound on replay.
__device__ __forceinline__ int index_length(int stride, const int* position) {
    return position ? position[blockIdx.y]+1 : stride - int(gridDim.y) + int(blockIdx.y) + 1;
}

// For one or two long queries, cooperating lanes
// reproduce the original 32 lane dot products and XOR reduction tree.
__global__ void index_scores_decode(const float* __restrict__ q, const float* __restrict__ weights,
                                    const half* __restrict__ kv, float* scores, int n, const int* position) {
    scores += blockIdx.y*n;
    q += blockIdx.y*512;
    weights += blockIdx.y*4;
    n = index_length(n, position);
    constexpr int Lanes = 8;
    const int lane = threadIdx.x % Lanes;
    constexpr int parts = 32/Lanes;
    for (int p = (blockIdx.x*blockDim.x+threadIdx.x)/Lanes; p < n; p += gridDim.x*blockDim.x/Lanes) {
        float key[128/Lanes];
        #pragma unroll
        for (int i = 0; i < 128/Lanes; ++i) key[i] = __half2float(kv[p*640+512+i*Lanes+lane]);
        float sum = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot[parts] = {};
            #pragma unroll
            for (int i = 0; i < 128/Lanes; ++i)
                dot[i%parts] = fmaf(q[h*128+i*Lanes+lane], key[i], dot[i%parts]);
            #pragma unroll
            for (int d = parts/2; d; d >>= 1)
                for (int i = 0; i < d; ++i) dot[i] += dot[i+d];
            float value = dot[0];
            #pragma unroll
            for (int d = Lanes/2; d; d >>= 1) value += __shfl_xor_sync(0xffffffff, value, d);
            sum += fmaxf(0.f, value)*weights[h];
        }
        if (!lane) scores[p] = sum;
    }
}

// One histogram per 4096 positions. Reuse the idle vocabulary buffer
// until split-KV starts, including when a graph replays a shorter prefix.
struct IndexScratch {
    static constexpr int threshold = 32768, limit = 1048576;
    int bins[(limit+4095)/4096][2048];
    unsigned prefix;
    int rank;
    int greater[(limit+1023)/1024], equal[(limit+1023)/1024];
};
static_assert(sizeof(IndexScratch) % sizeof(float) == 0);

template<int Shift>
__global__ void index_histogram(const float* scores, IndexScratch* scratch, int n, const int* position) {
    scores += blockIdx.y*n;
    scratch += blockIdx.y;
    n = index_length(n, position);
    const int start = blockIdx.x*4096;
    if (start >= n) return;
    constexpr int size = Shift == 0 ? 1024 : 2048;
    constexpr unsigned mask = Shift == 21 ? 0u : ~((unsigned(size) << Shift)-1u);
    const unsigned prefix = Shift == 21 ? 0u : scratch->prefix;
    __shared__ int bins[size];
    for (int i = threadIdx.x; i < size; i += blockDim.x) bins[i] = 0;
    __syncthreads();
    for (int i = start+threadIdx.x; i < min(n,start+4096); i += blockDim.x) {
        unsigned key = ordered(scores[i]);
        if ((key & mask) == prefix) atomicAdd(&bins[(key>>Shift)&(size-1)], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < size; i += blockDim.x) scratch->bins[blockIdx.x][i] = bins[i];
}

// Refine the exact 2048th ordered FP32 key, then retain the number of
// ties to take at the cutoff. Each thread handles two descending bins.
template<int Shift>
__global__ void index_cutoff(IndexScratch* scratch, int n, const int* position) {
    scratch += blockIdx.y;
    n = index_length(n, position);
    const int rank = Shift == 21 ? index_limit : scratch->rank;
    const int hi = (Shift == 0 ? 1023 : 2047)-2*threadIdx.x;
    int a = 0, b = 0;
    #pragma unroll 4
    for (int i = 0; i < (n+4095)/4096; ++i) {
        a += scratch->bins[i][hi];
        b += scratch->bins[i][hi-1];
    }
    const int left = rank-exclusive_count(a+b);
    __syncthreads(); // All waves must read rank before the winner updates it.
    if (left > 0 && left <= a+b) {
        const unsigned digit = hi-(left > a);
        scratch->prefix = (Shift == 21 ? 0u : scratch->prefix) | (digit<<Shift);
        scratch->rank = left > a ? left-a : left;
    }
}

template<bool Emit>
__global__ void index_compact(const float* scores, int* output, IndexScratch* scratch,
                              int n, const int* position) {
    output += blockIdx.y*index_limit;
    scores += blockIdx.y*n;
    scratch += blockIdx.y;
    n = index_length(n, position);
    const int block = blockIdx.x, first = block*1024+threadIdx.x*4;
    if (block*1024 >= n) return;
    unsigned gt = 0, eq = 0;
    const unsigned cutoff = scratch->prefix;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (first+i < n) {
            unsigned key = ordered(scores[first+i]);
            if (key > cutoff) gt |= 1u<<i;
            if (key == cutoff) eq |= 1u<<i;
        }
    }
    int greater = exclusive_count(__popc(gt)), equal = exclusive_count(__popc(eq));
    if constexpr (!Emit) {
        if (threadIdx.x == 255) {
            scratch->greater[block] = greater+__popc(gt);
            scratch->equal[block] = equal+__popc(eq);
        }
    } else {
        // Prefix counts, not block completion order, determine each output slot.
        int g = 0, e = 0;
        for (int i = threadIdx.x & 31; i < block; i += 32) {
            g += scratch->greater[i];
            e += scratch->equal[i];
        }
        greater += int(sum_warp(float(g)));
        equal += int(sum_warp(float(e)));
        const int ties = scratch->rank;
        int dst = greater+min(equal,ties);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool tied = eq & (1u<<i);
            if ((gt & (1u<<i)) || (tied && equal < ties)) output[dst++] = first+i;
            equal += tied;
        }
    }
}

inline void select_decode(const float* scores, int* output, IndexScratch* scratch,
                          int n, cudaStream_t stream, const int* position, int rows = 1) {
    auto pass = [&]<int Shift>() {
        index_histogram<Shift><<<dim3((n+4095)/4096,rows),256,0,stream>>>(scores, scratch, n, position);
        index_cutoff<Shift><<<dim3(1,rows),Shift == 0 ? 512 : 1024,0,stream>>>(scratch, n, position);
    };
    pass.template operator()<21>();
    pass.template operator()<10>();
    pass.template operator()<0>();
    index_compact<false><<<dim3((n+1023)/1024,rows),256,0,stream>>>(scores, output, scratch, n, position);
    index_compact<true><<<dim3((n+1023)/1024,rows),256,0,stream>>>(scores, output, scratch, n, position);
}

// Select the exact cutoff a byte at a time without retaining every key
// in registers. Rank the final ties in increasing position order.
__global__ void index_keys_long(const float* scores, int* output, int pos, int stride,
                                const int* position = nullptr) {
    if (position) pos = *position;
    constexpr int threads = 1024, items = 16;
    const int n = pos + blockIdx.x + 1, tid = threadIdx.x;
    scores += blockIdx.x*stride;
    output += blockIdx.x*index_limit;
    __shared__ int bins[256], rank, used;
    __shared__ unsigned prefix;
    if (!tid) {
        prefix = 0;
        rank = index_limit;
        used = 0;
    }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) bins[tid] = 0;
        __syncthreads();
        const unsigned target = prefix;
        const int remaining = rank;
        for (int j = tid; j < n; j += threads) {
            unsigned key = ordered(scores[j]);
            if ((key & mask) == target) atomicAdd(&bins[(key>>shift)&255], 1);
        }
        __syncthreads();
        const int count = tid < 256 ? bins[255-tid] : 0;
        const int before = exclusive_count(count);
        if (before < remaining && before+count >= remaining) {
            prefix = target | (unsigned(255-tid)<<shift);
            rank = remaining-before;
        }
        mask |= 255u<<shift;
        __syncthreads();
    }
    const unsigned cutoff = prefix;
    for (int base = 0; base < n; base += threads*items) {
        const int start = base + tid*items;
        unsigned greater = 0, equal = 0;
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            if (start+j < n) {
                const unsigned key = ordered(scores[start+j]);
                if (key > cutoff) greater |= 1u<<j;
                if (key == cutoff) equal |= 1u<<j;
            }
        }
        const int ties = rank, offset = used;
        const int ties_here = __popc(equal);
        const int preceding = exclusive_count(ties_here);
        const int take = min(items, max(0, ties-preceding));
        unsigned keep = greater;
        for (int j = 0; j < take && equal; ++j) {
            keep |= equal & -equal;
            equal &= equal-1;
        }
        const int dst = offset + exclusive_count(__popc(keep));
        if (tid == threads-1) {
            rank = max(0, ties - preceding - ties_here);
            used = dst + __popc(keep);
        }
        for (int j = dst; keep; ++j) {
            output[j] = start + __ffs(keep)-1;
            keep &= keep-1;
        }
        __syncthreads();
        if (used == index_limit) break;
    }
}

inline void select_keys(const float* scores, int* output, int pos, int stride, int tokens,
                        cudaStream_t stream = nullptr, const int* position = nullptr) {
    // Choose a kernel large enough for every replay, including when the
    // first slice of a verification window starts below the bucket boundary.
    const int n = position ? stride : pos + tokens;
    // More waves shorten a single query. In prefill many queries run in parallel.
    if (tokens == 1 && n <= 8192) {
        index_keys_cached<8><<<tokens, n <= 4096 ? 512 : 1024, 0, stream>>>(scores, output, pos, stride, position);
    } else if (n <= 16384) {
        index_keys_cached<16><<<tokens, n <= 4096 ? 256 : n <= 8192 ? 512 : 1024, 0, stream>>>(scores, output, pos, stride, position);
    } else {
        index_keys_long<<<tokens,1024, 0, stream>>>(scores, output, pos, stride, position);
    }
}
#endif

__global__ void attention(const float* q, const half* kv, const int* indices, int pos, float* out) {
    __shared__ float scores[index_limit], peaks[8];
    const int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
    const int n = pos + t + 1, limit = min(n, index_limit);
    const int* list = indices + t * index_limit;
    q += (t*16+h)*256;
    float peak = -INFINITY;
    for (int k = j / 32; k < limit; k += 8) {
        int row = n > index_limit ? list[k] : k;
        float dot = 0;
        for (int i = j & 31; i < 256; i += 32) dot += q[i] * __half2float(kv[row*640+i]);
        dot = sum_warp(dot) * .0625f;
        if (!(j & 31)) scores[k] = dot;
        peak = fmaxf(peak, dot);
    }
    if (!(j & 31)) peaks[j/32] = peak;
    __syncthreads();
    peak = max_warp((j & 31) < 8 ? peaks[j & 31] : -INFINITY);
    float total = 0;
    for (int k = j; k < limit; k += 256) {
        scores[k] = expf(scores[k] - peak);
        total += scores[k];
    }
    total = sum_block(total);
    float f = 0;
    for (int k = 0; k < limit; ++k) {
        int row = n > index_limit ? list[k] : k;
        f += scores[k] * __half2float(kv[row*640+256+j]);
    }
    out[(t*16+h)*256+j] = f / total;
}

#ifdef STRATA_USE_HIP
// Share a causal prefix or selected KV list across all 16 heads. Each
// eight-lane group loads a key once and computes four heads' dot products.
template<bool Sparse>
__global__ void attention_prefill_scores(const float* __restrict__ q, const half* __restrict__ kv,
                                         const int* __restrict__ indices, float* __restrict__ weights,
                                         float* __restrict__ totals, int pos) {
    constexpr int tile = 4;
    __shared__ float scores[tile][index_limit], peaks[tile][8];
    const int t = blockIdx.y, h = t*16 + blockIdx.x*tile;
    const int j = threadIdx.x, lane = j&7;
    const int limit = Sparse ? index_limit : pos+t+1;
    float peak[tile];
    for (int a = 0; a < tile; ++a) peak[a] = -INFINITY;
    for (int k = j/8; k < limit; k += 32) {
        const half* row = kv + (Sparse ? indices[t*index_limit+k] : k)*640;
        float key[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) key[i] = __half2float(row[i*8+lane]);
        #pragma unroll
        for (int a = 0; a < tile; ++a) {
            // Recover the Wave32 reduction tree. Lanes separated by 16
            // and 8 are now registers of the same thread.
            float dot[4] = {};
            #pragma unroll
            for (int i = 0; i < 32; ++i)
                dot[i%4] = fmaf(q[(h+a)*256+i*8+lane], key[i], dot[i%4]);
            float s = (dot[0]+dot[2]) + (dot[1]+dot[3]);
#if defined(__gfx1201__)
            // XOR distances 4, 2 and 1 within each eight-lane group.
            s += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(s), 31 | (4 << 10)));
            s += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(s), 0x4e, 15, 15, false));
            s += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(s), 0xb1, 15, 15, false));
#else
            for (int d = 4; d; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
#endif
            s *= .0625f;
            if (!lane) scores[a][k] = s;
            peak[a] = fmaxf(peak[a], s);
        }
    }
    #pragma unroll
    for (int a = 0; a < tile; ++a) {
        float m = max_warp(peak[a]);
        if (!(j&31)) peaks[a][j/32] = m;
    }
    __syncthreads();
    #pragma unroll
    for (int a = 0; a < tile; ++a) {
        float m = max_warp((j&31) < 8 ? peaks[a][j&31] : -INFINITY);
        float total = 0;
        for (int k = j; k < limit; k += 256) {
            float e = expf(scores[a][k]-m);
            weights[(h+a)*index_limit+k] = e;
            total += e;
        }
        total = sum_block(total);
        if (!j) totals[h+a] = total;
    }
}

// Read each value once for all heads. Keep the 2,048 FMAs per output
// channel in position order and divide only after the last accumulation.
template<bool Sparse>
__global__ void attention_prefill_values(const half* __restrict__ kv, const int* __restrict__ indices,
                                         const float* __restrict__ weights, const float* __restrict__ totals,
                                         float* __restrict__ out, int pos) {
    const int t = blockIdx.x, j = threadIdx.x;
    const int limit = Sparse ? index_limit : pos+t+1;
    float sum[16] = {};
    #pragma unroll 8
    for (int k = 0; k < limit; ++k) {
        float v = __half2float(kv[(Sparse ? indices[t*index_limit+k] : k)*640+256+j]);
        #pragma unroll
        for (int h = 0; h < 16; ++h) sum[h] = fmaf(weights[(t*16+h)*index_limit+k], v, sum[h]);
    }
    for (int h = 0; h < 16; ++h) out[(t*16+h)*256+j] = sum[h] / totals[t*16+h];
}

inline void attention_prefill(const float* q, const half* kv, const int* indices, int pos, int n,
                              float* scratch, float* out, cudaStream_t stream) {
    // Split once at the dense boundary. An index list exists only for
    // queries beyond it. Both launches reuse the same score workspace.
    static_assert(16*(index_limit+1) <= hidden*selected);
    float* totals = scratch + n*16*index_limit;
    const int dense = std::clamp(index_limit-pos, 0, n);
    if (dense) {
        attention_prefill_scores<false><<<dim3(4,dense),256,0,stream>>>(q, kv, nullptr, scratch, totals, pos);
        attention_prefill_values<false><<<dense,256,0,stream>>>(kv, nullptr, scratch, totals, out, pos);
    }
    if (dense < n) {
        indices += dense*index_limit;
        constexpr int channels = 16*256;
        attention_prefill_scores<true><<<dim3(4,n-dense),256,0,stream>>>(
            q+dense*channels, kv, indices, scratch, totals, 0);
        attention_prefill_values<true><<<n-dense,256,0,stream>>>(kv, indices, scratch, totals, out+dense*channels, 0);
    }
}

// Decode only. Each block handles eight KV positions for one query head.
// Keep raw scores and values in position order instead of merging rounded
// partial outputs. All 16 heads share the same K/V and sparse selection.
__global__ void split_kv(const float* __restrict__ q, const half* __restrict__ kv,
                         const int* indices, int count, float* __restrict__ dots,
                         half* __restrict__ values, const int* position) {
    if (position) count = *position + 1;
    const int h = blockIdx.y, k = blockIdx.x * 8 + threadIdx.y, lane = threadIdx.x;
    if (k >= count) return;
    const half* row = kv + (indices ? indices[k] : k) * 640;
    float dot = 0;
    for (int i = lane; i < 256; i += 32) dot += q[h*256+i] * __half2float(row[i]);
    dot = sum_warp(dot) * .0625f;
    if (!lane) dots[h*index_limit+k] = dot;

    // Heads 0..7 each pack 32 channels once. The merge reads eight
    // consecutive positions per channel with one 16-byte load.
    if (h < 8) {
        const int j = h*32 + lane;
        values[(k/8*256+j)*8+k%8] = row[256+j];
    }
}

__global__ void split_kv_merge(const float* __restrict__ dots, const half* __restrict__ values,
                               int count, float* out, const int* position) {
    if (position) count = *position + 1;
    __shared__ float scores[index_limit], peaks[8];
    const int h = blockIdx.x, j = threadIdx.x;
    float peak = -INFINITY;
    for (int k = j; k < count; k += 256) {
        scores[k] = dots[h*index_limit+k];
        peak = fmaxf(peak, scores[k]);
    }
    peak = max_warp(peak);
    if (!(j & 31)) peaks[j/32] = peak;
    __syncthreads();
    peak = max_warp((j & 31) < 8 ? peaks[j & 31] : -INFINITY);

    // Match attention's 256-thread softmax tree and serial FP32 accumulation.
    float total = 0;
    for (int k = j; k < count; k += 256) {
        scores[k] = expf(scores[k] - peak);
        total += scores[k];
    }
    total = sum_block(total);
    float f = 0;
    int k = 0;
    #pragma unroll 8
    for (; k+8 <= count; k += 8) {
        half tile[8];
        __builtin_memcpy(tile, values + k*256 + j*8, sizeof(tile));
        #pragma unroll
        for (int i = 0; i < 8; ++i) f += scores[k+i] * __half2float(tile[i]);
    }
    for (; k < count; ++k)
        f += scores[k] * __half2float(values[(k/8*256+j)*8+k%8]);
    out[h*256+j] = f / total;
}

inline void split_kv_decode(const float* q, const half* kv, const int* indices, int visible,
                            float* dots, half* values, float* out,
                            cudaStream_t stream = nullptr, const int* position = nullptr) {
    const int count = std::min(visible, index_limit);
    split_kv<<<dim3((count+7)/8,16),dim3(32,8), 0, stream>>>(
        q, kv, visible > index_limit ? indices : nullptr, count, dots, values, position);
    split_kv_merge<<<16,256, 0, stream>>>(dots, values, count, out, position);
}
#endif

} // namespace nemo
