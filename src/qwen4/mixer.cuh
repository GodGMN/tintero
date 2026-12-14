#pragma once

#ifdef STRATA_USE_HIP
#include "prefill_fp16.cuh"

namespace qwen4 {

// Grouping all four streams lets each lane reuse the same eight
// block outputs for four residual updates. Keep the one-stream
// schedule for chunks where the extra live vectors cost more.
template<int Streams>
static __global__ void mixer_rmsnorm_fp16_kernel(
        float4* __restrict__ residual, const float4* __restrict__ gamma, __half* __restrict__ norm,
        float eps, const float4* __restrict__ block, const float* __restrict__ scatter) {
    static_assert(Streams == 1 || Streams == 4);
    const int row = blockIdx.x * Streams;
    const int token = row / 4;
    const int tid = threadIdx.x;
    const int base = row * 512;
    float4 v[Streams][2], g[Streams][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = tid + j * 256;
        const float4 o = block[token * 512 + col];
        #pragma unroll
        for (int st = 0; st < Streams; ++st) {
            const int i = st * 512 + col;
            const float weight = scatter[row + st];
            if constexpr (Streams == 4) g[st][j] = gamma[i];
            using Vec = float __attribute__((ext_vector_type(4)));
            const Vec x = __builtin_nontemporal_load(reinterpret_cast<const Vec*>(residual + base + i));
            v[st][j] = make_float4(fmaf(weight, o.x, x[0]), fmaf(weight, o.y, x[1]),
                                   fmaf(weight, o.z, x[2]), fmaf(weight, o.w, x[3]));
            if constexpr (Streams == 1) residual[base + i] = v[st][j];
        }
    }

    // Preserve each stream's reduction tree and share one barrier.
    __shared__ float partial[Streams][8];
    #pragma unroll
    for (int st = 0; st < Streams; ++st) {
        const float4 a = v[st][0], b = v[st][1];
        float sum = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
                  + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        #pragma unroll
        for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d);
        if (tid % 32 == 0) partial[st][tid / 32] = sum;
    }
    __syncthreads();

    #pragma unroll
    for (int st = 0; st < Streams; ++st) {
        float sum = partial[st][tid % 8];
        #pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_xor(sum, d);
        const float scale = rsqrtf(sum * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = base + st * 512 + tid + j * 256;
            const float4 x = v[st][j];
            if constexpr (Streams == 4) residual[i] = x;
            else g[st][j] = gamma[(row % 4) * 512 + tid + j * 256];
            const float4 w = g[st][j];
            const __half h[4] = {activation_to_fp16(x.x * scale * w.x), activation_to_fp16(x.y * scale * w.y),
                                 activation_to_fp16(x.z * scale * w.z), activation_to_fp16(x.w * scale * w.w)};
            __builtin_memcpy(norm + i * 4, h, sizeof(h));
        }
    }
}

inline void launch_mixer_rmsnorm_fp16(float4* residual, const float4* gamma, __half* norm,
                                       float eps, const float4* block, const float* scatter,
                                       int tokens, hipStream_t stream) {
    if (tokens >= 512 && tokens <= 1024) {
        mixer_rmsnorm_fp16_kernel<4><<<tokens, 256, 0, stream>>>(residual, gamma, norm, eps, block, scatter);
    } else {
        mixer_rmsnorm_fp16_kernel<1><<<4 * tokens, 256, 0, stream>>>(residual, gamma, norm, eps, block, scatter);
    }
}

// Compute two adjacent columns per lane. The next projection can consume
// the cached FP16 rows without rereading the FP32 hidden state.
static __global__ void mixer_reduce_fp16_kernel(
        const __half* __restrict__ norm, const __half* __restrict__ gate,
        float* __restrict__ hidden, __half* __restrict__ cached) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int base = (i / 2048) * 8192 + i % 2048;
    float sum[2] = {};
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int offset = base + st * 2048;
        __half n[2], g[2];
        __builtin_memcpy(n, norm + offset, sizeof(n));
        __builtin_memcpy(g, gate + offset, sizeof(g));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float sigmoid = 1.0f / (1.0f + expf(-__half2float(g[j])));
            sum[j] = fmaf(__half2float(n[j]), sigmoid, sum[j]);
        }
    }
    const float2 result = make_float2(sum[0] * 0.25f, sum[1] * 0.25f);
    const __half2 packed = __floats2half2_rn(result.x, result.y);
    __builtin_memcpy(hidden + i, &result, sizeof(result));
    __builtin_memcpy(cached + i, &packed, sizeof(packed));
}

} // namespace qwen4
#endif
