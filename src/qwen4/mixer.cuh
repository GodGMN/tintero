#pragma once

#ifdef STRATA_USE_HIP
#include "prefill_fp16.cuh"
#include "dense_rdna3_wmma.cuh"

namespace qwen4 {

#if defined(QWEN4_MMA_RDNA3_WMMA)
// Each wave owns 16 rank rows and reuses their weights for two 16-token
// tiles. Wave zero of the last group also writes the four injection gates.
static __global__ void halo_hc_down_kernel(const __half* __restrict__ w, const __half* __restrict__ x,
                                           __half* __restrict__ low, float* __restrict__ scatter, int M) {
#if defined(__gfx1151__)
    constexpr int K = 8192, step = 64, pitch = step + 8;
    __shared__ __align__(16) __half weights[68][pitch], tokens[32][pitch];
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const int r0 = 64 * blockIdx.x, t0 = 32 * blockIdx.y;
    const int row = tid / 4, col = (tid % 4) * 16;
    const int p = lane & 15, rank = wave * 16 + p;
    const bool inject = blockIdx.x == 3 && wave == 0;
    mma_emu::WmmaFloat8 acc[2] = {}, gates[2] = {};
    #pragma unroll 1
    for (int k = 0; k < K; k += step) {
        const __half* in = t0 + row < M ? x + (t0 + row) * K : nullptr;
        dense_wmma::stage_16(w + (r0 + row) * K, k + col, &weights[row][col]);
        dense_wmma::stage_16(w + (r0 + row + 32) * K, k + col, &weights[row + 32][col]);
        dense_wmma::stage_16(in, k + col, &tokens[row][col]);
        if (blockIdx.x == 3 && row < 4)
            dense_wmma::stage_16(w + (256 + row) * K, k + col, &weights[64 + row][col]);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < step; j += 16) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __half* v = &tokens[u * 16 + p][j];
                mma_emu::wmma_product_16(v, &weights[rank][j], acc[u]);
                if (inject) mma_emu::wmma_product_16(v, &weights[64 + (p & 3)][j], gates[u]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = t0 + u * 16 + 2 * i + lane / 16;
            if (t >= M) continue;
            const float v = acc[u][i] * 0.25f;
            low[t * 256 + r0 + rank] = activation_to_fp16(v * (1.0f / (1.0f + expf(-v))));
            if (inject && p < 4)
                scatter[t * 4 + p] = 2.0f * (1.0f / (1.0f + expf(-gates[u][i] * 0.25f)));
        }
    }
#endif
}

inline void launch_halo_hc_down(const __half* w, const __half* x, __half* low, float* scatter,
                                int tokens, hipStream_t stream) {
    halo_hc_down_kernel<<<dim3(4, (tokens + 31) / 32), 128, 0, stream>>>(w, x, low, scatter, tokens);
}

#endif

// Keep the XOR reduction tree, using immediate lane offsets on supported RDNA targets.
// Within a quad the DPP permutations swap pairs (2) or neighbours (1).
template<int Offset>
__device__ __forceinline__ float mixer_wave_sum(float value) {
#if defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1151__)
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

// Bit-exact FP32 Q8_0 hc_down for M in [2..8], K == 8192, rank == 256, streams == 4.
// Each block processes 2 output rows, sharing each token's float4 norm loads across both rows
// and eliminating the xs[NT] pointer array. Preserves exact per-block and warp-serial sum order.
template<int NT>
static __global__ void mixer_down_q8_verify_kernel(
        const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ norm,
        float* __restrict__ low, float* __restrict__ scatter, int rows) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= rows) return;
    const bool has1 = (row0 + 1) < rows;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const uint8_t* r0 = w + size_t(row0) * row_bytes;
    const uint8_t* r1 = has1 ? (r0 + row_bytes) : r0;

    float sum0[NT], sum1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int group = warp + j * 8;
        const size_t blk_off = size_t(group * 8 + (lane >> 2)) * 34;
        const int q_off = 2 + (lane & 3) * 8;
        __half s0_h, s1_h;
        int8_t q0[8], q1[8];
        __builtin_memcpy(&s0_h, r0 + blk_off, sizeof(s0_h));
        __builtin_memcpy(q0, r0 + blk_off + q_off, sizeof(q0));
        const float d0 = __half2float(s0_h);
        float d1 = 0.0f;
        if (has1) {
            __builtin_memcpy(&s1_h, r1 + blk_off, sizeof(s1_h));
            __builtin_memcpy(q1, r1 + blk_off + q_off, sizeof(q1));
            d1 = __half2float(s1_h);
        }
        const int x_base = group * 256 + lane * 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* v = reinterpret_cast<const float4*>(norm + size_t(t) * 8192 + x_base);
            const float4 v0 = v[0], v1 = v[1];
            float a0 = fmaf(float(q0[0]), v0.x, 0.0f);
            a0 = fmaf(float(q0[1]), v0.y, a0);
            a0 = fmaf(float(q0[2]), v0.z, a0);
            a0 = fmaf(float(q0[3]), v0.w, a0);
            a0 = fmaf(float(q0[4]), v1.x, a0);
            a0 = fmaf(float(q0[5]), v1.y, a0);
            a0 = fmaf(float(q0[6]), v1.z, a0);
            a0 = fmaf(float(q0[7]), v1.w, a0);
            sum0[t] = fmaf(d0, a0, sum0[t]);
            if (has1) {
                float a1 = fmaf(float(q1[0]), v0.x, 0.0f);
                a1 = fmaf(float(q1[1]), v0.y, a1);
                a1 = fmaf(float(q1[2]), v0.z, a1);
                a1 = fmaf(float(q1[3]), v0.w, a1);
                a1 = fmaf(float(q1[4]), v1.x, a1);
                a1 = fmaf(float(q1[5]), v1.y, a1);
                a1 = fmaf(float(q1[6]), v1.z, a1);
                a1 = fmaf(float(q1[7]), v1.w, a1);
                sum1[t] = fmaf(d1, a1, sum1[t]);
            }
        }
    }

    __shared__ float sm[2][8][NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float r0v = mixer_wave_sum<16>(sum0[t]);
        if (lane == 0) sm[0][warp][t] = r0v;
        if (has1) {
            const float r1v = mixer_wave_sum<16>(sum1[t]);
            if (lane == 0) sm[1][warp][t] = r1v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        const int m = lane;
        float v0 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v0 += sm[0][i][m];
        v0 *= 0.25f;
        const float g0 = 1.0f / (1.0f + expf(-v0));
        if (row0 < 256) low[m * 256 + row0] = v0 * g0;
        else scatter[m * 4 + (row0 - 256)] = 2.0f * g0;
        if (has1) {
            float v1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v1 += sm[1][i][m];
            v1 *= 0.25f;
            const float g1 = 1.0f / (1.0f + expf(-v1));
            const int row1 = row0 + 1;
            if (row1 < 256) low[m * 256 + row1] = v1 * g1;
            else scatter[m * 4 + (row1 - 256)] = 2.0f * g1;
        }
    }
}

// Bit-exact FP32 Q8_0 hc_up_reduce for M in [2..8], rank == 256, width == 2048, streams == 4.
// Stages d_low[NT][256] once into LDS shared by 8 Wave32s (zero global reads inside stream loop).
template<int NT>
static __global__ void mixer_up_q8_verify_kernel(
        const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ hidden) {
    __shared__ float4 s_low[NT][64];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const float4* low4 = reinterpret_cast<const float4*>(low);
    constexpr int n_vec4 = NT * 64;
    #pragma unroll
    for (int idx = tid; idx < n_vec4; idx += 256) {
        s_low[idx >> 6][idx & 63] = low4[idx];
    }
    __syncthreads();

    const int i = blockIdx.x * 8 + warp;
    if (i >= 2048) return;
    const size_t blk_off = size_t(lane >> 2) * 34;
    const int q_off = 2 + (lane & 3) * 8;
    const int x4_idx = lane * 2;

    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const uint8_t* blk = w + size_t(st * 2048 + i) * row_bytes + blk_off;
        __half s_h;
        int8_t q[8];
        __builtin_memcpy(&s_h, blk, sizeof(s_h));
        __builtin_memcpy(q, blk + q_off, sizeof(q));
        const float d = __half2float(s_h);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 v0 = s_low[t][x4_idx];
            const float4 v1 = s_low[t][x4_idx + 1];
            float acc = fmaf(float(q[0]), v0.x, 0.0f);
            acc = fmaf(float(q[1]), v0.y, acc);
            acc = fmaf(float(q[2]), v0.z, acc);
            acc = fmaf(float(q[3]), v0.w, acc);
            acc = fmaf(float(q[4]), v1.x, acc);
            acc = fmaf(float(q[5]), v1.y, acc);
            acc = fmaf(float(q[6]), v1.z, acc);
            acc = fmaf(float(q[7]), v1.w, acc);
            const float g = mixer_wave_sum<16>(fmaf(d, acc, 0.0f));
            if (lane == 0) {
                sum[t] = fmaf(norm[(size_t(t) * 4 + st) * 2048 + i], 1.0f / (1.0f + expf(-g)), sum[t]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) hidden[size_t(t) * 2048 + i] = sum[t] * 0.25f;
    }
}

// Bit-exact FP32 Q8_0 fused shared-expert gate+up+SwiGLU for M in [2..8], K == 2048, N == 512.
// Each block processes 1 output row with 4 waves splitting K=2048 (2 groups/wave), loading float4 x
// once per token across both gate and up weights with zero xs[NT] pointer array and DPP reduction.
template<int NT>
static __global__ void shexp_q8_gate_up_verify_kernel(
        const uint8_t* __restrict__ wg, size_t g_rb,
        const uint8_t* __restrict__ wu, size_t u_rb,
        const float* __restrict__ x, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= 512) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const uint8_t* gr = wg + size_t(row) * g_rb;
    const uint8_t* ur = wu + size_t(row) * u_rb;

    float sg[NT], su[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { sg[t] = 0.0f; su[t] = 0.0f; }

    #pragma unroll 1
    for (int j = 0; j < 2; ++j) {
        const int group = warp + j * 4;
        const size_t blk_off = size_t(group * 8 + (lane >> 2)) * 34;
        const int q_off = 2 + (lane & 3) * 8;
        __half gs_h, us_h;
        int8_t gq[8], uq[8];
        __builtin_memcpy(&gs_h, gr + blk_off, sizeof(gs_h));
        __builtin_memcpy(gq, gr + blk_off + q_off, sizeof(gq));
        __builtin_memcpy(&us_h, ur + blk_off, sizeof(us_h));
        __builtin_memcpy(uq, ur + blk_off + q_off, sizeof(uq));
        const float dg = __half2float(gs_h);
        const float du = __half2float(us_h);
        const int x_base = group * 256 + lane * 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* v = reinterpret_cast<const float4*>(x + size_t(t) * 2048 + x_base);
            const float4 v0 = v[0], v1 = v[1];
            float ag = fmaf(float(gq[0]), v0.x, 0.0f);
            ag = fmaf(float(gq[1]), v0.y, ag);
            ag = fmaf(float(gq[2]), v0.z, ag);
            ag = fmaf(float(gq[3]), v0.w, ag);
            ag = fmaf(float(gq[4]), v1.x, ag);
            ag = fmaf(float(gq[5]), v1.y, ag);
            ag = fmaf(float(gq[6]), v1.z, ag);
            ag = fmaf(float(gq[7]), v1.w, ag);
            sg[t] = fmaf(dg, ag, sg[t]);

            float au = fmaf(float(uq[0]), v0.x, 0.0f);
            au = fmaf(float(uq[1]), v0.y, au);
            au = fmaf(float(uq[2]), v0.z, au);
            au = fmaf(float(uq[3]), v0.w, au);
            au = fmaf(float(uq[4]), v1.x, au);
            au = fmaf(float(uq[5]), v1.y, au);
            au = fmaf(float(uq[6]), v1.z, au);
            au = fmaf(float(uq[7]), v1.w, au);
            su[t] = fmaf(du, au, su[t]);
        }
    }

    __shared__ float smg[4][NT], smu[4][NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float vg = mixer_wave_sum<16>(sg[t]);
        const float vu = mixer_wave_sum<16>(su[t]);
        if (lane == 0) { smg[warp][t] = vg; smu[warp][t] = vu; }
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        float g = 0.0f, u = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { g += smg[i][lane]; u += smu[i][lane]; }
        out[size_t(lane) * 512 + row] = (g * (1.0f / (1.0f + expf(-g)))) * u;
    }
}

// Bit-exact FP32 Q8_0 shared-expert down projection for M in [2..8], K == 512, N == 2048.
// Each wave processes 2 output rows with zero barriers, sharing float4 x loads across both rows.
template<int NT>
static __global__ void shexp_q8_down_verify_kernel(
        const uint8_t* __restrict__ w, size_t row_bytes,
        const float* __restrict__ x, float* __restrict__ y) {
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    if (row0 >= 2048) return;
    const int lane = threadIdx.x;
    const uint8_t* r0 = w + size_t(row0) * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;

    float s0[NT], s1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }

    #pragma unroll 1
    for (int group = 0; group < 2; ++group) {
        const size_t blk_off = size_t(group * 8 + (lane >> 2)) * 34;
        const int q_off = 2 + (lane & 3) * 8;
        __half d0_h, d1_h;
        int8_t q0[8], q1[8];
        __builtin_memcpy(&d0_h, r0 + blk_off, sizeof(d0_h));
        __builtin_memcpy(q0, r0 + blk_off + q_off, sizeof(q0));
        __builtin_memcpy(&d1_h, r1 + blk_off, sizeof(d1_h));
        __builtin_memcpy(q1, r1 + blk_off + q_off, sizeof(q1));
        const float d0 = __half2float(d0_h);
        const float d1 = __half2float(d1_h);
        const int x_base = group * 256 + lane * 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* v = reinterpret_cast<const float4*>(x + size_t(t) * 512 + x_base);
            const float4 v0 = v[0], v1 = v[1];
            float a0 = fmaf(float(q0[0]), v0.x, 0.0f);
            a0 = fmaf(float(q0[1]), v0.y, a0);
            a0 = fmaf(float(q0[2]), v0.z, a0);
            a0 = fmaf(float(q0[3]), v0.w, a0);
            a0 = fmaf(float(q0[4]), v1.x, a0);
            a0 = fmaf(float(q0[5]), v1.y, a0);
            a0 = fmaf(float(q0[6]), v1.z, a0);
            a0 = fmaf(float(q0[7]), v1.w, a0);
            s0[t] = fmaf(d0, a0, s0[t]);

            float a1 = fmaf(float(q1[0]), v0.x, 0.0f);
            a1 = fmaf(float(q1[1]), v0.y, a1);
            a1 = fmaf(float(q1[2]), v0.z, a1);
            a1 = fmaf(float(q1[3]), v0.w, a1);
            a1 = fmaf(float(q1[4]), v1.x, a1);
            a1 = fmaf(float(q1[5]), v1.y, a1);
            a1 = fmaf(float(q1[6]), v1.z, a1);
            a1 = fmaf(float(q1[7]), v1.w, a1);
            s1[t] = fmaf(d1, a1, s1[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v0 = mixer_wave_sum<16>(s0[t]);
        const float v1 = mixer_wave_sum<16>(s1[t]);
        if (lane == 0) {
            y[size_t(t) * 2048 + row0] = v0;
            y[size_t(t) * 2048 + row0 + 1] = v1;
        }
    }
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
    } else if (tokens == 2048 || tokens == 4096) {
        mixer_rmsnorm_fp16_kernel<4, 1, true><<<tokens, 256, 0, stream>>>(residual, gamma, norm, eps, block, scatter);
    } else if (tokens >= 512) {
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
