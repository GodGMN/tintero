#pragma once

#include <cuda_runtime.h>

namespace qwen4 {

// Return the first maximum and, when requested, its softmax probability.
__global__ void mtp_argmax_kernel(const float* __restrict__ logits, int n, int* __restrict__ result, float* __restrict__ prob) {
    float best = -INFINITY;
    int at = n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (logits[i] > best) {
            best = logits[i];
            at = i;
        }
    }
    __shared__ float s_best[1024];
    __shared__ int s_at[1024];
    s_best[threadIdx.x] = best;
    s_at[threadIdx.x] = at;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            const float other = s_best[threadIdx.x + step];
            const int other_at = s_at[threadIdx.x + step];
            if (other > s_best[threadIdx.x] || (other == s_best[threadIdx.x] && other_at < s_at[threadIdx.x])) {
                s_best[threadIdx.x] = other;
                s_at[threadIdx.x] = other_at;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = s_at[0];
    if (!prob) return;

    // Normalize over the full vocabulary. Keep the winning logit in s_best[0]
    // until every thread has finished reading it.
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        sum += expf(logits[i] - s_best[0]);
    __syncthreads();
    s_best[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) s_best[threadIdx.x] += s_best[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) *prob = 1.0f / s_best[0];
}

} // namespace qwen4
