#pragma once

#include "model.hpp"
#include "../q4k.cuh"
#include "../qwen4/top20.cuh"

#include <cuda_bf16.h>
#include <cub/block/block_reduce.cuh>

namespace glimmer {

using tintero::q4k::load_half_u8;

__global__ void embed(const uint8_t* weights, const int* ids, float* x) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const auto* b = weights + (size_t(ids[blockIdx.y]) * (width / 256) + blockIdx.x) * 144;
    const auto* s = b + 4;
    const int j = threadIdx.x / 32;
    const int scale = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
    const int offset = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    const int q = (b[16 + (j / 2) * 32 + col % 32] >> (4 * (j % 2))) & 15;
    x[blockIdx.y * width + col] = load_half_u8(b) * scale * q - load_half_u8(b + 2) * offset;
}

__global__ void rms(const float* x, const float* w, float* y, float eps, const float* residual = nullptr) {
    using Sum = cub::BlockReduce<float, 256>;
    __shared__ typename Sum::TempStorage storage;
    __shared__ float factor;
    const int start = blockIdx.x * width;
    float sum = 0;
    for (int j = threadIdx.x; j < width; j += 256) sum += x[start + j] * x[start + j];
    sum = Sum(storage).Sum(sum);
    if (!threadIdx.x) factor = rsqrtf(sum / width + eps);
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += 256)
        y[start + j] = x[start + j] * factor * (w ? w[j] : 1.f) + (residual ? residual[start + j] : 0.f);
}

__global__ void norm_rope(float* x, const float* w, int pos, bool local, bool draft, half* cache, int capacity,
                          const float* v) {
    const int t = blockIdx.y, j = threadIdx.x;
    const int a = draft ? j : 2 * j, b = draft ? j + head / 2 : 2 * j + 1;
    const int stride = gridDim.x * head;
    const int start = t * stride + blockIdx.x * head;
    float u = x[start + a], z = x[start + b];
    using Sum = cub::BlockReduce<float, head / 2>;
    __shared__ typename Sum::TempStorage storage;
    __shared__ float factor;
    float sum = Sum(storage).Sum(u * u + z * z);
    if (!j) factor = rsqrtf(sum / head + epsilon);
    __syncthreads();
    u *= factor * w[a];
    z *= factor * w[b];
    if (local) {
        float s, c;
        sincosf((pos + t) * powf(theta, -2.f * j / head), &s, &c);
        float temp = c * u - s * z;
        z = c * z + s * u;
        u = temp;
    }
    if (cache) {
        const int row = ((pos + t) % capacity) * stride + blockIdx.x * head;
        cache[row + a] = u;
        cache[row + b] = z;
        cache[row + a + capacity * stride] = v[start + a];
        cache[row + b + capacity * stride] = v[start + b];
    } else {
        x[start + a] = u;
        x[start + b] = z;
    }
}

// Each warp accumulates one eighth of the sequence with its own online softmax.
__global__ void attend(const float* q, const half* cache, const float* gate, float* y, int pos, int capacity, int kv,
                       bool local, bool draft) {
    constexpr int warps = 8;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int start = (blockIdx.y * queries + blockIdx.x * head) + 4 * lane;
    const int col = blockIdx.x / (queries / kv) * head + 4 * lane;
    const int row = pos + blockIdx.y;
    const int end = draft ? pos + gridDim.y : row + 1;
    const int begin = local ? max(0, row + 1 - window) : 0;
    float maximum = -INFINITY, total = 0, acc[4] = {};
    for (int p = begin + warp; p < end; p += warps) {
        const half* k = cache + (p % capacity) * kv + col;
        float score = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) score += q[start + j] * __half2float(k[j]);
        for (int d = 16; d; d >>= 1) score += __shfl_xor_sync(0xffffffff, score, d);
        score *= rsqrtf(float(head));
        const float next = fmaxf(maximum, score);
        const float decay = __expf(maximum - next), weight = __expf(score - next);
        total = decay * total + weight;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = decay * acc[j] + weight * __half2float(k[capacity * kv + j]);
        maximum = next;
    }
    __shared__ float parts[warps][head + 2];
    if (!lane) {
        parts[warp][head] = maximum;
        parts[warp][head + 1] = total;
    }
    for (int j = 0; j < 4; ++j) parts[warp][4 * lane + j] = acc[j];
    __syncthreads();
    if (warp != 0) return;
    for (int i = 1; i < warps; ++i) maximum = fmaxf(maximum, parts[i][head]);
    total = 0;
    float out[4] = {};
    for (int i = 0; i < warps; ++i) {
        const float weight = __expf(parts[i][head] - maximum);
        total += weight * parts[i][head + 1];
        for (int j = 0; j < 4; ++j) out[j] += weight * parts[i][4 * lane + j];
    }
    for (int j = 0; j < 4; ++j) y[start + j] = out[j] / total / (gate ? 1.f + __expf(-gate[start + j]) : 1.f);
}

__global__ void swiglu(float* x, const float* up) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = x[i] / (1.f + __expf(-x[i])) * up[i];
}

__global__ void softcap(float* logits, float scale, float cap, int size) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < size) logits[i] = cap * tanhf(logits[i] * (scale / cap));
}

__global__ void project_bf16(const __nv_bfloat16* w, const float* x, float* y, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += 32)
        sum += __bfloat162float(w[row * width + i]) * x[blockIdx.y * width + i];
    sum = tintero::q4k::warp_reduce_sum(sum);
    if (threadIdx.x == 0) y[blockIdx.y * rows + row] = sum;
}

__global__ void convolve(const float* x, const float* dynamic, const float* base, int side, float* y,
                         const float* residual) {
    constexpr int groups = width / group;
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, i = t * width + j;
    const int k = (t * 4 + side * 2) * groups + j / group;
    const int b = side * 2 * width + j;
    float value = x[i] * (base[b] + dynamic[k]);
    if (t) value += x[i - width] * (base[b + width] + dynamic[k + groups]);
    y[i] = value + (residual ? residual[i] : 0.f);
}

__global__ void select_draft(const qwen4::RankedLogit* top, const float* hidden, const __nv_bfloat16* prev,
                             const __nv_bfloat16* next, int* ids, int n) {
    const int lane = threadIdx.x, candidate = threadIdx.y;
    __shared__ float scores[16];
    for (int t = 1; t < n; ++t) {
        const auto choice = top[t * qwen4::shortlist + candidate];
        const int previous = ids[t - 1];
        float score = 0;
        if (previous >= 0 && choice.id >= 0) {
            for (int j = lane; j < rank; j += 32)
                score += __bfloat162float(prev[previous * rank + j]) * hidden[t * rank + j] *
                         __bfloat162float(next[choice.id * rank + j]);
        }
        score = tintero::q4k::warp_reduce_sum(score);
        if (!lane) scores[candidate] = score + choice.score;
        __syncthreads();
        if (!lane && !candidate) {
            int best = 0;
            for (int i = 1; i < 16; ++i)
                if (scores[i] > scores[best]) best = i;
            ids[t] = top[t * qwen4::shortlist + best].id;
        }
        __syncthreads();
    }
}

} // namespace glimmer
