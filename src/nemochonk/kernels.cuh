#pragma once

#include "projections.cuh"
#include "sparse_w2.cuh"
#ifndef STRATA_USE_HIP
#include <math_constants.h>
#else
#ifndef CUDART_INF_F
#define CUDART_INF_F (__builtin_huge_valf())
#endif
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

__device__ __forceinline__ float load_mix(const uint8_t* p, int type, int idx) {
    if (type == 0) return reinterpret_cast<const float*>(p)[idx];
    if (type == 30) return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p)[idx]) << 16);
    return __half2float(reinterpret_cast<const half*>(p)[idx]);
}

__global__ void write_streams(float3* streams, const uint8_t* mix, int mix_type, const float* write,
                              const float* x, const float* add) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const float u = x[j] + (add ? add[j] : 0.0f);
    const float3 v = streams[j];
    float y[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        y[k] = v.x * load_mix(mix, mix_type, 3*k) + v.y * load_mix(mix, mix_type, 3*k+1) +
               v.z * load_mix(mix, mix_type, 3*k+2) + u * write[k];
    streams[j] = make_float3(y[0], y[1], y[2]);
}

__global__ void relu_squared(float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float f = 16.0f * tanhf(fmaxf(values[i], 0.0f) / 16.0f);
    values[i] = f * f;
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
        s = max_warp((i & 31) < 16 ? best[i & 31] : -CUDART_INF_F);
        const int id = __syncthreads_count(scores[i] == s);
        if (id == 1) {
            if (scores[i] == s) {
                ids[t * selected + k] = i;
                wg[k] = prob;
                scores[i] = -CUDART_INF_F;
            }
        } else if (i == 0) {
            for (int j = 0; j < experts; ++j) {
                if (scores[j] == s) {
                    ids[t * selected + k] = j;
                    wg[k] = sigmoid(logits[t * experts + j]);
                    scores[j] = -CUDART_INF_F;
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
    for (int j = threadIdx.x; j < latent; j += blockDim.x) y[t * latent + j] *= r * norm[j];
}

// Three previous unfiltered samples per channel persist between chunks.
__global__ void convolution(float* history, const float* filter, const float* q, const float* k,
                            const float* v, float* mixed, int tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float a = history[c], b = history[channels+c], d = history[2*channels+c];
    const float4 w = reinterpret_cast<const float4*>(filter)[c];
    for (int t = 0; t < tokens; ++t) {
        float f = c < width ? q[t*width+c] :
                  c < 4*width ? k[t*9216+c-width] : v[t*4608+c-4*width];
        float s = w.x * a + w.y * b + w.z * d + w.w * f;
        mixed[t*channels+c] = s * sigmoid(s);
        a = b; b = d; d = f;
    }
    history[c] = a; history[channels+c] = b; history[2*channels+c] = d;
}

__global__ void l2_queries_keys(float* mixed) {
    int start = blockIdx.y * channels + blockIdx.x * 128;
    float f = mixed[start + threadIdx.x];
    mixed[start + threadIdx.x] = f * rsqrtf(sum_block(f*f) + 1e-6f);
}

__global__ void recurrent(float* state, const float* mixed, const float* alpha, const float* beta,
                          const float* bias, const float* decay, const float* gate, float* out, int tokens) {
    const int lane = threadIdx.x, h = blockIdx.x, col = blockIdx.y * 4 + threadIdx.y;
    const int idx = h * 64 + col;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state[idx * 128 + i * 32 + lane];
    for (int t = 0; t < tokens; ++t) {
        const float* q = mixed + t * channels + h * 128;
        const float a = alpha[t * heads + h] + bias[h];
        const float g = expf(decay[h] * (fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)))));
        // GDP uses three ordered updates, applying decay once and reading only the last state.
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const float* k = q + (step + 1) * width;
            float dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot += s[i] * k[i * 32 + lane];
            const float v = mixed[t * channels + 4 * width + step * 1536 + idx];
            const float factor = step == 0 ? g : 1.0f;
            float delta = (v - factor * sum_warp(dot)) * sigmoid(beta[(3*t + step) * heads + h]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = factor * s[i] + delta * k[i * 32 + lane];
        }
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += s[i] * q[i * 32 + lane];
        const float value = sum_warp(dot) * 0.08838834764831845f;
        if (!lane) {
            const float z = gate[t * 1536 + idx];
            out[t * 1536 + idx] = value * z * sigmoid(z);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) state[idx * 128 + i * 32 + lane] = s[i];
}

__global__ void norm_heads(float* x, const float* weight) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    float f = x[i];
    x[i] = f * rsqrtf(sum_block(f*f) / 64 + 1e-5f) * weight[i % 1536];
}

__global__ void layer_norm(float* x, const float* w, const float* b, int n) {
    x += blockIdx.x * n;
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

__global__ void store_kv(half* kv, const float* k, const float* v, const float* index, int pos) {
    int t = blockIdx.x, j = threadIdx.x;
    half* dst = kv + (pos + t) * 640;
    dst[j] = __float2half(k[256*t+j]);
    dst[j+256] = __float2half(v[256*t+j]);
    if (j < 128) dst[j+512] = __float2half(index[128*t+j]);
}

__global__ void index_scores(const float* q, const float* weights, const half* kv,
                             float* scores, int pos, int stride) {
    const int t = blockIdx.y, p = blockIdx.x * 8 + threadIdx.y;
    if (p > pos+t) return;
    float sum = 0;
    for (int h = 0; h < 4; ++h) {
        float dot = 0;
        for (int i = threadIdx.x; i < 128; i += 32)
            dot += q[(t*4+h)*128+i] * __half2float(kv[p*640+512+i]);
        sum += fmaxf(0.0f, sum_warp(dot)) * weights[t*4+h];
    }
    if (!threadIdx.x) scores[t*stride+p] = sum;
}

__device__ unsigned ordered(float f) {
    unsigned bits = __float_as_uint(f);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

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

__global__ void attention(const float* q, const half* kv, const int* indices, int pos, float* out) {
    __shared__ float scores[index_limit], peaks[8];
    const int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
    const int n = pos + t + 1, limit = min(n, index_limit);
    const int* list = indices + t * index_limit;
    q += (t*16+h)*256;
    float peak = -CUDART_INF_F;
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
    peak = max_warp((j & 31) < 8 ? peaks[j & 31] : -CUDART_INF_F);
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

} // namespace nemo
