#pragma once

#ifdef STRATA_USE_HIP
#include "prefill_fp16.cuh"

namespace qwen4 {

// Keep the XOR reduction tree, using immediate lane offsets on gfx1201.
// Within a quad the DPP permutations swap pairs (2) or neighbours (1).
template<int Offset>
__device__ __forceinline__ float mixer_wave_sum(float value) {
#if defined(__gfx1201__) || defined(__gfx1100__)
    int bits = __float_as_int(value);
    if constexpr (Offset < 4)
        bits = __builtin_amdgcn_mov_dpp(bits, Offset == 2 ? 0x4e : 0xb1, 0xf, 0xf, false);
    else
        bits = __builtin_amdgcn_ds_swizzle(bits, 31 | (Offset << 10));
    value += __int_as_float(bits);
#else
    value += __shfl_xor(value, Offset);
#endif
    if constexpr (Offset > 1) return mixer_wave_sum<Offset / 2>(value);
    return value;
}

// One Wave32 processes 256 Q8_0 weights per iteration. Keep the FP32
// products in lane order and apply each scale after eight products.
template<int Groups>
__device__ __forceinline__ float mixer_q8_dot(const uint8_t* row, const float* x, int first) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < Groups; ++j) {
        const int group = first + j * 8;
        const uint8_t* block = row + (group * 8 + lane / 4) * 34;
        __half scale;
        int8_t q[8];
        __builtin_memcpy(&scale, block, sizeof(scale));
        __builtin_memcpy(q, block + 2 + (lane % 4) * 8, sizeof(q));
        const float4* v = reinterpret_cast<const float4*>(x + group * 256 + lane * 8);
        float acc = fmaf(float(q[0]), v[0].x, 0.0f);
        acc = fmaf(float(q[1]), v[0].y, acc);
        acc = fmaf(float(q[2]), v[0].z, acc);
        acc = fmaf(float(q[3]), v[0].w, acc);
        acc = fmaf(float(q[4]), v[1].x, acc);
        acc = fmaf(float(q[5]), v[1].y, acc);
        acc = fmaf(float(q[6]), v[1].z, acc);
        acc = fmaf(float(q[7]), v[1].w, acc);
        sum = fmaf(__half2float(scale), acc, sum);
    }
    return mixer_wave_sum<16>(sum);
}

// Four 2,048-wide streams, rank 256. The eight waves split the input
// exactly as in hc_down_kernel, including the final serial sum.
static __global__ void mixer_down_q8_decode_kernel(
        const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ norm,
        float* __restrict__ low, float* __restrict__ scatter, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float v = mixer_q8_dot<4>(w + size_t(row) * row_bytes, norm, threadIdx.y);
    __shared__ float partial[8];
    if (threadIdx.x == 0) partial[threadIdx.y] = v;
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += partial[i];
        sum *= 0.25f;
        const float gate = 1.0f / (1.0f + expf(-sum));
        if (row < 256) low[row] = sum * gate;
        else scatter[row - 256] = 2.0f * gate;
    }
}

static __global__ void mixer_up_q8_decode_kernel(
        const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ hidden) {
    const int i = blockIdx.x * 4 + threadIdx.y;
    if (i >= 2048) return;
    float sum = 0.0f;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int row = st * 2048 + i;
        const float v = mixer_q8_dot<1>(w + size_t(row) * row_bytes, low, 0);
        if (threadIdx.x == 0) sum = fmaf(norm[row], 1.0f / (1.0f + expf(-v)), sum);
    }
    if (threadIdx.x == 0) hidden[i] = sum * 0.25f;
}

// A block shares gamma across tokens and each block output across
// streams. Adjacent blocks cover the remaining streams of the same tile.
template<int Streams, int Tokens = 1, bool Reverse = false>
static __global__ void mixer_rmsnorm_fp16_kernel(
        float4* __restrict__ residual, const float4* __restrict__ gamma, __half* __restrict__ norm,
        float eps, const float4* __restrict__ block, const float* __restrict__ scatter) {
    static_assert((Tokens == 1 && (Streams == 1 || Streams == 4)) || (Tokens == 4 && Streams == 2));
    constexpr int rows = Streams * Tokens;
    // At 2,048 tokens visit the end of the block output first, leaving
    // the first normalized rows for the first 1,024-row down GEMM.
    const int tile = Reverse ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    // With four tokens, each pair of blocks starts at stream 0 or 2.
    const int row = Tokens == 1 ? tile * Streams : (tile / 2) * 16 + (tile % 2) * 2;
    const int token = row / 4;
    const int tid = threadIdx.x;
    const int base = row * 512;
    float4 v[rows][2], g[Streams][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = tid + j * 256;
        if constexpr (Tokens > 1) {
            #pragma unroll
            for (int st = 0; st < Streams; ++st) g[st][j] = gamma[(row % 4 + st) * 512 + col];
        }
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int t = token + r / Streams;
            const int st = (r / Streams) * 4 + r % Streams;
            const float4 o = block[t * 512 + col];
            const int i = st * 512 + col;
            const float weight = scatter[row + st];
            if constexpr (Streams == 4) g[r][j] = gamma[i];
            using Vec = float __attribute__((ext_vector_type(4)));
            const Vec x = __builtin_nontemporal_load(reinterpret_cast<const Vec*>(residual + base + i));
            v[r][j] = make_float4(fmaf(weight, o.x, x[0]), fmaf(weight, o.y, x[1]),
                                   fmaf(weight, o.z, x[2]), fmaf(weight, o.w, x[3]));
            if constexpr (Streams == 1) residual[base + i] = v[r][j];
        }
    }

    // Preserve each stream's reduction tree and share one barrier.
    __shared__ float partial[rows][8];
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        const float4 a = v[r][0], b = v[r][1];
        float sum = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
                  + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        if constexpr (Tokens > 1) {
            sum = mixer_wave_sum<16>(sum);
        } else {
            #pragma unroll
            for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d);
        }
        if (tid % 32 == 0) partial[r][tid / 32] = sum;
    }
#if (defined(__gfx1201__) || defined(__gfx1100__)) && defined(__CLK_LOCAL_MEM_FENCE)
    // Only the partial sums pass between waves.
    if constexpr (Tokens > 1) __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    else __syncthreads();
#else
    __syncthreads();
#endif

    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        float sum = partial[r][tid % 8];
        if constexpr (Tokens > 1) {
            sum = mixer_wave_sum<4>(sum);
        } else {
            #pragma unroll
            for (int d = 4; d; d >>= 1) sum += __shfl_xor(sum, d);
        }
        const float scale = rsqrtf(sum * (1.0f / 2048.0f) + eps);
        const int st = (r / Streams) * 4 + r % Streams;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = base + st * 512 + tid + j * 256;
            const float4 x = v[r][j];
            if constexpr (Streams > 1) residual[i] = x;
            else g[0][j] = gamma[(row % 4) * 512 + tid + j * 256];
            const float4 w = g[r % Streams][j];
            const __half h[4] = {activation_to_fp16(x.x * scale * w.x), activation_to_fp16(x.y * scale * w.y),
                                 activation_to_fp16(x.z * scale * w.z), activation_to_fp16(x.w * scale * w.w)};
            __builtin_memcpy(norm + i * 4, h, sizeof(h));
        }
    }
}

inline void launch_mixer_rmsnorm_fp16(float4* residual, const float4* gamma, __half* norm,
                                       float eps, const float4* block, const float* scatter,
                                       int tokens, hipStream_t stream) {
    // Four-token tiles hurt the following GEMM on large chunks.
    if (tokens >= 256 && tokens < 512 && tokens % 4 == 0) {
        mixer_rmsnorm_fp16_kernel<2, 4><<<tokens / 2, 256, 0, stream>>>(residual, gamma, norm, eps, block, scatter);
    } else if (tokens == 2048) {
        mixer_rmsnorm_fp16_kernel<4, 1, true><<<tokens, 256, 0, stream>>>(residual, gamma, norm, eps, block, scatter);
    } else if (tokens >= 512 && tokens <= 1024) {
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
