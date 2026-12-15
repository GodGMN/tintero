#pragma once

#include <cuda_runtime.h>

namespace qwen4 {

__device__ __forceinline__ float ple_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ple_wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

// Both paths launch 256 threads. With the 35B shape, unroll the eight
// columns per lane without changing the order of either reduction.
template<bool Fixed>
__global__ void ple_gate_norm_chunk_kernel(const float* __restrict__ residual,
                                           const float* __restrict__ key,
                                           const float* __restrict__ value,
                                           const float* __restrict__ norm_key,
                                           const float* __restrict__ norm_query,
                                           const float* __restrict__ norm_conv,
                                           float* __restrict__ out_norm,
                                           float* __restrict__ out_gates,
                                           int model_width, int model_streams, float eps) {
    const int width = Fixed ? 2048 : model_width;
    const int streams = Fixed ? 4 : model_streams;
    const int st = blockIdx.x;
    const int m = blockIdx.y;
    const size_t ch = size_t(streams) * width;
    const int start = st * width;
    const float* res_m = residual + size_t(m) * ch + start;
    const float* key_m = key + size_t(m) * ch + start;
    const float* val_m = value + size_t(m) * width;
    float* norm_m = out_norm + size_t(m) * ch + start;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int threads = Fixed ? 256 : blockDim.x;
    const int nwarps = threads >> 5;
    constexpr int unroll_factor = Fixed ? 8 : 1;

    __shared__ float smem_k[8], smem_q[8], smem_dot[8], smem_v[8];
    __shared__ float s_kn, s_qn, s_gate, s_vn;

    float ksq = 0.0f, qsq = 0.0f;
    #pragma unroll unroll_factor
    for (int i = tid; i < width; i += threads) {
        float kv = key_m[i], qv = res_m[i];
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    ksq = ple_wave_sum(ksq);
    qsq = ple_wave_sum(qsq);
    if (lane == 0) { smem_k[warp] = ksq; smem_q[warp] = qsq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < nwarps; ++w) { tk += smem_k[w]; tq += smem_q[w]; }
        s_kn = rsqrtf(tk / float(width) + eps);
        s_qn = rsqrtf(tq / float(width) + eps);
    }
    __syncthreads();

    float dot = 0.0f;
    const float kn = s_kn, qn = s_qn;
    #pragma unroll unroll_factor
    for (int i = tid; i < width; i += threads) {
        dot = fmaf(key_m[i] * kn * norm_key[start + i], res_m[i] * qn * norm_query[start + i], dot);
    }
    dot = ple_wave_sum(dot);
    if (lane == 0) smem_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int w = 0; w < nwarps; ++w) td += smem_dot[w];
        td *= rsqrtf(float(width));
        float sr = (td == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(td), 1e-6f)), td);
        s_gate = ple_sigmoid(sr);
        out_gates[size_t(m) * streams + st] = s_gate;
    }
    __syncthreads();

    const float gate = s_gate;
    float vsq = 0.0f;
    #pragma unroll unroll_factor
    for (int i = tid; i < width; i += threads) {
        float gv = val_m[i] * gate;
        vsq = fmaf(gv, gv, vsq);
    }
    vsq = ple_wave_sum(vsq);
    if (lane == 0) smem_v[warp] = vsq;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int w = 0; w < nwarps; ++w) tv += smem_v[w];
        s_vn = rsqrtf(tv / float(width) + eps);
    }
    __syncthreads();

    const float vn = s_vn;
    #pragma unroll unroll_factor
    for (int i = tid; i < width; i += threads) {
        norm_m[i] = (val_m[i] * gate) * vn * norm_conv[start + i];
    }
}

static __global__ void ple_conv_add_chunk_kernel(
        float* __restrict__ residual, const float* __restrict__ value, const float* __restrict__ norm_buf,
        const float* __restrict__ gates, const float* __restrict__ conv_w, const float* __restrict__ hist_buf,
        int width, int streams, int kernel_sz, int dilation, int hist_cap, const int* __restrict__ d_pos, int M) {
    const int ch = streams * width;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(M) * ch) return;
    const int m = static_cast<int>(idx / ch);
    const int gidx = static_cast<int>(idx - size_t(m) * ch);
    const int st = gidx / width;
    const int i = gidx - st * width;
    const int start_pos = *d_pos;
    const int pos = start_pos + m;
    float cval = 0.0f;
    for (int k = 0; k < kernel_sz; ++k) {
        const int back = (kernel_sz - 1 - k) * dilation;
        if (back <= pos) {
            float h;
            if (m >= back) {
                h = norm_buf[size_t(m - back) * ch + gidx];
            } else {
                const int slot = (pos - back) % hist_cap;
                h = hist_buf[size_t(slot) * ch + gidx];
            }
            cval = fmaf(conv_w[gidx * kernel_sz + k], h, cval);
        }
    }
    const float gv = value[size_t(m) * width + i] * gates[size_t(m) * streams + st];
    residual[idx] += gv + cval * ple_sigmoid(cval);
}

#ifdef STRATA_USE_HIP
// Each lane follows one channel for eight tokens spaced three apart.
// The three blocks per tile cover the three dilation phases. Eleven
// samples suffice for eight four-tap convolutions, including the halo.
static __global__ void ple_conv_add_gfx1201_kernel(
        float* __restrict__ residual, const float* __restrict__ value, const float* __restrict__ norm,
        const float* __restrict__ gates, const float* __restrict__ weights, const float* __restrict__ hist,
        const int* __restrict__ d_pos, int M) {
    constexpr int width = 2048, ch = 4 * width, tokens = 8;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = (blockIdx.y / 3) * (tokens * 3) + blockIdx.y % 3;
    const int pos = *d_pos;
    float x[tokens + 3];
    #pragma unroll
    for (int j = 0; j < tokens + 3; ++j) {
        const int row = first + (j - 3) * 3;
        if (row >= 0) {
            x[j] = row < M ? norm[row * ch + col] : 0.0f;
        } else {
            x[j] = pos + row >= 0 ? hist[((pos + row) % 10) * ch + col] : 0.0f;
        }
    }
    float4 w;
    __builtin_memcpy(&w, weights + col * 4, sizeof(w));
    #pragma unroll
    for (int j = 0; j < tokens; ++j) {
        const int m = first + j * 3;
        if (m >= M) break;
        // Skip unavailable taps, preserving the original FP32 accumulation order.
        float cval = 0.0f;
        if (pos + m >= 9) cval = fmaf(w.x, x[j], cval);
        if (pos + m >= 6) cval = fmaf(w.y, x[j + 1], cval);
        if (pos + m >= 3) cval = fmaf(w.z, x[j + 2], cval);
        cval = fmaf(w.w, x[j + 3], cval);
        const float gv = value[m * width + col % width] * gates[m * 4 + col / width];
        residual[m * ch + col] += gv + cval * ple_sigmoid(cval);
    }
}
#endif

inline void launch_ple_prefill(float* residual, const float* key, const float* value,
                               const float* norm_key, const float* norm_query, const float* norm_conv,
                               float* norm, float* gates, const float* conv_w, const float* hist,
                               int width, int streams, int kernel_sz, int dilation, int hist_cap,
                               const int* pos, int M, float eps, bool gfx1201, cudaStream_t stream) {
    const dim3 grid(streams, M);
    const size_t count = size_t(M) * streams * width;
#ifdef STRATA_USE_HIP
    if (gfx1201 && width == 2048 && streams == 4 && kernel_sz == 4 && dilation == 3 && hist_cap == 10) {
        ple_gate_norm_chunk_kernel<true><<<grid, 256, 0, stream>>>(
            residual, key, value, norm_key, norm_query, norm_conv, norm, gates, width, streams, eps);
        const dim3 tiles(8192 / 256, ((M + 23) / 24) * 3);
        ple_conv_add_gfx1201_kernel<<<tiles, 256, 0, stream>>>(
            residual, value, norm, gates, conv_w, hist, pos, M);
        return;
    }
#endif
    ple_gate_norm_chunk_kernel<false><<<grid, 256, 0, stream>>>(
        residual, key, value, norm_key, norm_query, norm_conv, norm, gates, width, streams, eps);
    ple_conv_add_chunk_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        residual, value, norm, gates, conv_w, hist, width, streams, kernel_sz, dilation, hist_cap, pos, M);
}

} // namespace qwen4
