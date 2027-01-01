#pragma once

#ifdef STRATA_USE_HIP
#include <type_traits>
#include "mma_emulation.cuh"
#include "mma_rdna3_wmma.cuh"
#include "prefill_fp16.cuh"
#include "recurrent_wmma.cuh"

namespace qwen4 {

// One workgroup owns an entire value head, so the recurrence can pass its
// output to the RMS/gate reduction in LDS. Each wave keeps several state
// rows in registers while the tokens are consumed in causal order.
template<int MaxTokens>
static __global__ void halo_verify_delta_gate_kernel(
        const float* __restrict__ qkv, size_t stride, const float* beta, const float* alpha,
        size_t ba_stride, const float* dt, const float* a, float* __restrict__ state,
        float* __restrict__ out, int keys, int heads, int tokens, float* __restrict__ saved,
        const float* z, size_t z_stride, const float* norm, float eps, bool silu) {
    static_assert(MaxTokens == 4 || MaxTokens == 8);
    constexpr int Waves = MaxTokens * 4, Rows = 128 / Waves;
    auto sum32 = [](float x) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) x += __shfl_down(x, d);
        return x;
    };
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kh = h % keys;
    __shared__ float raw[MaxTokens][128], partial[MaxTokens][4], decay[MaxTokens], update[MaxTokens];
    if (tid < tokens) {
        const float t = alpha[tid * ba_stride + h] + dt[h];
        decay[tid] = expf(a[h] * (fmaxf(t, 0.0f) + log1pf(expf(-fabsf(t)))));
        update[tid] = 1.0f / (1.0f + expf(-beta[tid * ba_stride + h]));
    }
    const int idx = (h * 128 + wave) * 32 + lane;
    float4 rv[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int offset = idx + r * Waves * 32;
        rv[r] = reinterpret_cast<const float4*>(state)[offset];
        reinterpret_cast<float4*>(saved)[offset] = rv[r];
    }
    __syncthreads();
    for (int m = 0; m < tokens; ++m) {
        const float* row = qkv + m * stride;
        const float4 q = reinterpret_cast<const float4*>(row + kh * 128)[lane];
        const float4 k = reinterpret_cast<const float4*>(row + (keys + kh) * 128)[lane];
        const float* v = row + (2 * keys + h) * 128;
        const float d = decay[m], u = update[m];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int j = wave + r * Waves;
            float4& s = rv[r];
            s.x *= d; s.y *= d; s.z *= d; s.w *= d;
            float pred = s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w;
            pred = __shfl(sum32(pred), 0);
            const float delta = (v[j] - pred) * u;
            s.x = fmaf(delta, k.x, s.x);
            s.y = fmaf(delta, k.y, s.y);
            s.z = fmaf(delta, k.z, s.z);
            s.w = fmaf(delta, k.w, s.w);
            const float val = sum32(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
            if (lane == 0) raw[m][j] = val * rsqrtf(128.0f);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r)
        reinterpret_cast<float4*>(state)[idx + r * Waves * 32] = rv[r];
    __syncthreads();
    const int m = tid / 128, j = tid % 128;
    const float x = m < tokens ? raw[m][j] : 0.0f;
    if (m < tokens) {
        const float sum = sum32(fmaf(x, x, 0.0f));
        if (!lane) partial[m][j / 32] = sum;
    }
    __syncthreads();
    // Materialize the inverse once, matching the separate RMS kernel.
    if (m < tokens && j == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) total += partial[m][w];
        partial[m][0] = rsqrtf(total / 128.0f + eps);
    }
    __syncthreads();
    if (m < tokens) {
        const float v = z[m * z_stride + h * 128 + j];
        const float gate = 1.0f / (1.0f + expf(-v));
        out[(m * heads + h) * 128 + j] = x * partial[m][0] * norm[j] * (silu ? v * gate : gate);
    }
}

// One Wave32 owns a whole 128-channel head. Read the other three
// ring slots and commit the unfiltered input before overwriting QKV.
static __global__ void recurrent_conv4_decode_kernel(float* __restrict__ qkv,
                                                      float* __restrict__ state,
                                                      const float* __restrict__ weights,
                                                      int channels, const int* __restrict__ pos,
                                                      int qk_channels, float eps) {
    const int base = blockIdx.x * 128;
    const int lane = threadIdx.x;
    const int slot = *pos & 3;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = base + lane + j * 32;
        float4 w;
        __builtin_memcpy(&w, weights + c * 4, sizeof(w));
        const float x = qkv[c];
        float y = fmaf(state[((slot + 1) & 3) * channels + c], w.x, 0.0f);
        y = fmaf(state[((slot + 2) & 3) * channels + c], w.y, y);
        y = fmaf(state[((slot + 3) & 3) * channels + c], w.z, y);
        y = fmaf(x, w.w, y);
        state[slot * channels + c] = x;
        v[j] = y * (1.0f / (1.0f + expf(-y)));
    }
    if (base < qk_channels) {
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sq = fmaf(v[j], v[j], sq);
        #pragma unroll
        for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d);
        const float scale = rsqrtf(__shfl(sq, 0) + eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= scale;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) qkv[base + lane + j * 32] = v[j];
}

// A wave owns one head across all verification rows. Read the original
// inputs before overwriting QKV and keep each prefix's physical ring
// layout for rollback. The optional gate after each QKV row is untouched.
template<int Rows>
static __device__ __forceinline__ void verify_conv4(
        float* __restrict__ qkv, size_t stride, float* __restrict__ state,
        const float* __restrict__ weights, int channels, const int* __restrict__ pos,
        int qk_channels, float eps, float* __restrict__ snapshots,
        float* __restrict__ saved_qkv, const float* beta, const float* alpha,
        size_t ba_stride, int heads, float* __restrict__ saved_ba) {
    static_assert(Rows >= 2 && Rows <= 8);
    const int base = blockIdx.x * 128;
    const int lane = threadIdx.x;
    const int slot = *pos & 3;
    float v[Rows][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = base + lane + j * 32;
        float4 w;
        __builtin_memcpy(&w, weights + c * 4, sizeof(w));
        float x[Rows + 3];
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            x[i] = state[((slot + 1 + i) & 3) * channels + c];
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            x[m + 3] = qkv[m * stride + c];
            float y = fmaf(x[m], w.x, 0.0f);
            y = fmaf(x[m + 1], w.y, y);
            y = fmaf(x[m + 2], w.z, y);
            y = fmaf(x[m + 3], w.w, y);
            v[m][j] = y * (1.0f / (1.0f + expf(-y)));
            state[((slot + m) & 3) * channels + c] = x[m + 3];
            if (m + 1 < Rows) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int ring = (slot + m + 1 + t) & 3;
                    snapshots[(m * 4 + ring) * channels + c] = x[m + t];
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        if (base < qk_channels) {
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sq = fmaf(v[m][j], v[m][j], sq);
            #pragma unroll
            for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d);
            const float scale = rsqrtf(__shfl(sq, 0) + eps);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[m][j] *= scale;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = base + lane + j * 32;
            qkv[m * stride + c] = v[m][j];
            if (m + 1 < Rows) saved_qkv[m * channels + c] = v[m][j];
        }
        const int h = blockIdx.x * 32 + lane;
        if (m + 1 < Rows && h < heads) {
            saved_ba[2 * m * heads + h] = beta[m * ba_stride + h];
            saved_ba[(2 * m + 1) * heads + h] = alpha[m * ba_stride + h];
        }
    }
}

template<int Rows>
static __global__ void recurrent_verify_conv4_kernel(
        float* __restrict__ qkv, size_t stride, float* __restrict__ state,
        const float* __restrict__ weights, int channels, const int* __restrict__ pos,
        int qk_channels, float eps, float* __restrict__ snapshots,
        float* __restrict__ saved_qkv, const float* beta, const float* alpha,
        size_t ba_stride, int heads, float* __restrict__ saved_ba) {
    verify_conv4<Rows>(qkv, stride, state, weights, channels, pos, qk_channels, eps,
                       snapshots, saved_qkv, beta, alpha, ba_stride, heads, saved_ba);
}

// Kernel arguments capture the pointers for this layer before the host
// switches slots again. Only the projected inputs and output are contiguous.
struct VerifyRecurrentBatch {
    struct Slot {
        int offset, count;
        float *conv, *snapshots, *saved_qkv, *saved_ba, *state, *saved_state;
    } slots[4];
};

static __global__ void verify_batch_conv4_kernel(VerifyRecurrentBatch batch, float* qkv, int stride,
                                                 const float* weights, int channels, const int* positions,
                                                 int qk_channels, float eps, const float* ba, int heads) {
    const auto& s = batch.slots[blockIdx.y];
    const auto* beta = ba + s.offset * (2 * heads);
    auto run = [&](auto rows) {
        verify_conv4<decltype(rows)::value>(qkv + s.offset * stride, stride, s.conv, weights, channels,
            positions + blockIdx.y, qk_channels, eps, s.snapshots, s.saved_qkv, beta, beta + heads,
            2 * heads, heads, s.saved_ba);
    };
    if (s.count == 2) run(std::integral_constant<int, 2>{});
    else if (s.count == 3) run(std::integral_constant<int, 3>{});
    else run(std::integral_constant<int, 4>{});
}

// One Wave32 handles four consecutive tokens of one 128-channel head.
// Only the first tile reads the ring. Later tiles reuse the previous
// three input rows, so the state update still runs after all readers.
static __global__ void conv4_norm_kernel(const float* __restrict__ input, size_t stride,
                                         float* __restrict__ output, const float* __restrict__ state,
                                         const float* __restrict__ weights, int channels, int pos, int M,
                                         int qk_channels, float eps) {
    constexpr int Tokens = 4;
    const int first = blockIdx.y * Tokens;
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 128;
    if (base >= channels) return;
    const int lane = threadIdx.x % 32;
    float v[Tokens][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = base + lane + j * 32;
        float4 w;
        __builtin_memcpy(&w, weights + c * 4, sizeof(w));
        float x[Tokens + 3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            x[i] = first ? input[size_t(first + i - 3) * stride + c]
                         : state[((pos + i + 1) & 3) * channels + c];
        }
        #pragma unroll
        for (int i = 0; i < Tokens; ++i)
            x[i + 3] = first + i < M ? input[size_t(first + i) * stride + c] : 0.0f;
        #pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            float y = fmaf(x[i], w.x, 0.0f);
            y = fmaf(x[i + 1], w.y, y);
            y = fmaf(x[i + 2], w.z, y);
            y = fmaf(x[i + 3], w.w, y);
            v[i][j] = y * (1.0f / (1.0f + expf(-y)));
        }
    }
    #pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        if (first + i >= M) return;
        if (base < qk_channels) {
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) sq = fmaf(v[i][j], v[i][j], sq);
            #pragma unroll
            for (int d = 16; d; d >>= 1) sq += __shfl_xor(sq, d);
            const float scale = rsqrtf(sq + eps);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] *= scale;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) output[size_t(first + i) * channels + base + lane + j * 32] = v[i][j];
    }
}

// One lane per column of (I + A)^-1. Earlier entries in the column
// stay in registers. The structural zeros above the diagonal let every
// lane visit k in the same order and broadcast A[i][k] from LDS.
__device__ __forceinline__ void wy_solve_32(const float a[32][33], __half t[32][40], int lane) {
    float column[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float sum = lane == i ? 1.0f : 0.0f;
        #pragma unroll
        for (int k = 0; k < i; ++k)
            sum = fmaf(-a[i][k], column[k], sum);
        column[i] = sum;
        // The original LDS store rounded the final FMA to FP32 first.
        t[i][lane] = activation_to_fp16(sum);
    }
}

// Match the emulated mma16816 reduction. Each group of 16 starts at
// zero and alternates pairs from its low and high halves.
struct alignas(16) WyTile16 {
    uint32_t pair[8];
};

__device__ __forceinline__ WyTile16 wy_load16(const __half* p) {
    WyTile16 tile;
    __builtin_memcpy(&tile, p, sizeof(tile));
    return tile;
}

__device__ __forceinline__ float wy_dot16(const WyTile16& a, const WyTile16& b) {
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sum = mma_emu::dot2_f16(a.pair[j], b.pair[j], sum);
        sum = mma_emu::dot2_f16(a.pair[j + 4], b.pair[j + 4], sum);
    }
    return sum;
}

// Full WY preparation tiles use the same dot order as the scan. Keep
// the MMA output layout so the causal masks and decay stay identical.
__device__ __forceinline__ void wy_gram_rdna4(float (&acc)[4][4], const __half lhs[32][136],
                                              const __half keys[32][136], int r0, int tig) {
    #pragma unroll 1
    for (int k = 0; k < 128; k += 16) {
        const auto a0 = wy_load16(&lhs[r0][k]);
        const auto a1 = wy_load16(&lhs[r0 + 8][k]);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto b = wy_load16(&keys[g * 8 + 2 * tig + i][k]);
                acc[g][i] += wy_dot16(a0, b);
                acc[g][i + 2] += wy_dot16(a1, b);
            }
        }
    }
}

// Each wave computes eight rows of W and U. Reuse four adjacent
// columns of the right operand across all eight rows in a lane.
__device__ __forceinline__ void wy_transform_rdna4(const __half t[32][40], const __half bk[32][136],
                                                   const __half bv[32][136], __half* w, __half* u) {
    const int r0 = (threadIdx.x >> 5) * 8, col = (threadIdx.x & 31) * 4;
    for (int pass = 0; pass < 2; ++pass) {
        const __half (*rhs)[136] = pass == 0 ? bk : bv;
        __half* dst = pass == 0 ? w : u;
        float acc[8][4] = {};
        // Keep one K16 slice live at a time to avoid scratch spills on gfx1201.
        #pragma unroll 1
        for (int k = 0; k < 32; k += 16) {
            WyTile16 b[4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 pair = __halves2half2(rhs[k + 2 * j][col + i], rhs[k + 2 * j + 1][col + i]);
                    __builtin_memcpy(&b[i].pair[j], &pair, sizeof(pair));
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const auto a = wy_load16(&t[r0 + r][k]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[r][i] += wy_dot16(a, b[i]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[(r0 + r) * 128 + col + i] = __float2half_rn(acc[r][i]);
        }
    }
}

#if defined(STRATA_USE_HIP) && defined(QWEN4_MMA_RDNA3_WMMA) && (defined(__gfx1151__) || defined(__gfx1100__))
// Every wave owns a 16x64 FP32 state tile. Two waves share a 16-row strip of S
// and produce disjoint 16-token halves of V and O. Keep S in the native WMMA
// accumulator layout between chunks, rounding only the inputs to S*W and S*Q.
__device__ __forceinline__ void recurrent_wy_scan_gfx1151(
        const __half* __restrict__ W, const __half* __restrict__ U,
        const __half* __restrict__ Q, const __half* __restrict__ K,
        const __half* __restrict__ mask, const float* __restrict__ decay,
        float* __restrict__ state_mem, float* __restrict__ raw_out,
        int heads, int M, int chunks) {
    using qwen4::mma_emu::WmmaFloat8;
    using qwen4::mma_emu::wmma_product_16;
    constexpr int D = 128, B = 32;
    const int head = blockIdx.x, row = blockIdx.y * B, tid = threadIdx.x;
    const int wave = tid >> 5, p = tid & 15, parity = (tid >> 4) & 1;
    const int r = (wave >> 1) * 16, col = (wave & 1) * 64, tok = (wave & 1) * 16 + p;
    const float scale = rsqrtf(float(D));
    float* state = state_mem + (size_t(head) * D + row) * D;
    __shared__ __align__(16) __half sh[B][136], v[B][40], kt[D][40];
    WmmaFloat8 s[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            s[g][i] = state[(r + 2 * i + parity) * D + col + 16 * g + p];
    }
    for (int c = 0; c < chunks; ++c) {
        const size_t chunk = size_t(head) * chunks + c;
        const size_t off = chunk * B * D;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                sh[r + 2 * i + parity][col + 16 * g + p] = __float2half_rn(s[g][i]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = tid / 16 + 8 * j;
            __half keys[8];
            __builtin_memcpy(keys, K + off + t * D + 8 * p, sizeof(keys));
            #pragma unroll
            for (int i = 0; i < 8; ++i) kt[8 * p + i][t] = keys[i];
        }
        __syncthreads();
        WmmaFloat8 pred = {}, out = {};
        #pragma unroll 2
        for (int k = 0; k < D; k += 16) {
            wmma_product_16(&sh[r + p][k], W + off + tok * D + k, pred);
            wmma_product_16(&sh[r + p][k], Q + off + tok * D + k, out);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = r + i * 2 + parity;
            v[j][tok] = __float2half_rn(__half2float(U[off + tok * D + row + j]) - pred[i]);
        }
        __syncthreads();
        const float factor = decay[chunk];
        #pragma unroll
        for (int g = 0; g < 4; ++g) s[g] *= factor;
        #pragma unroll
        for (int k = 0; k < B; k += 16) {
            wmma_product_16(&v[r + p][k], mask + chunk * B * B + tok * B + k, out);
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                wmma_product_16(&v[r + p][k], &kt[col + 16 * g + p][k], s[g]);
        }
        const int m = c * B + tok;
        if (m < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                raw_out[(size_t(m) * heads + head) * D + row + r + 2 * i + parity] = scale * out[i];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            state[(r + 2 * i + parity) * D + col + 16 * g + p] = s[g][i];
    }
}
#endif

// One 128-thread block owns 32 value rows of a 128-wide state.
// Read full K16 operands from LDS instead of shuffling MMA fragments.
__device__ __forceinline__ void recurrent_wy_scan_rdna4(
        const __half* __restrict__ wy_W, const __half* __restrict__ wy_U,
        const __half* __restrict__ wy_Qs, const __half* __restrict__ wy_Ks,
        const __half* __restrict__ wy_M, const float* __restrict__ wy_g_end,
        float* __restrict__ state_mem, float* __restrict__ raw_out,
        int value_heads, int M, int n_chunks) {
    constexpr int BT = 32, D = 128;
    const int head = blockIdx.x, row = blockIdx.y * 32, tid = threadIdx.x;
    const int j = tid / 16, t = tid % 16;
    float* state = state_mem + size_t(head) * D * D + row * D;
    const float scale = rsqrtf(float(D));

    // The W and Q reads finish before the transposed K overwrites them.
    union Workspace {
        struct { __half w[BT][136], q[BT][136]; } input;
        __half kt[D][40];
    };
    __shared__ __align__(16) Workspace tile;
    __shared__ __align__(16) __half sh[32][136], v[32][40], mat[BT][40];

    float s[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[i][r] = state[(j + 8 * i) * D + t + 16 * r];
    }

    for (int c = 0; c < n_chunks; ++c) {
        const size_t chunk = size_t(head) * n_chunks + c;
        const size_t off = chunk * BT * D;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) sh[j + 8 * i][t + 16 * r] = __float2half_rn(s[i][r]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int z = j + 8 * i;
            __builtin_memcpy(&tile.input.w[z][8 * t], wy_W + off + z * D + 8 * t, 16);
            __builtin_memcpy(&tile.input.q[z][8 * t], wy_Qs + off + z * D + 8 * t, 16);
        }
        __builtin_memcpy(&mat[tid / 4][8 * (tid % 4)], wy_M + chunk * BT * BT + tid * 8, 16);
        __syncthreads();

        // Four consecutive value rows and two tokens per lane. Reuse
        // each half-state vector for both S @ W^T and S @ Qs^T.
        float pred[4][2] = {}, out[4][2] = {};
        #pragma unroll 1
        for (int k = 0; k < D; k += 16) {
            WyTile16 a[4], w[2], q[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = wy_load16(&sh[4 * j + i][k]);
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                w[b] = wy_load16(&tile.input.w[t + 16 * b][k]);
                q[b] = wy_load16(&tile.input.q[t + 16 * b][k]);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    pred[i][b] += wy_dot16(a[i], w[b]);
                    out[i][b] += wy_dot16(a[i], q[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int tok = t + 16 * b;
            __half u[4];
            __builtin_memcpy(u, wy_U + off + tok * D + row + 4 * j, sizeof(u));
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[4 * j + i][tok] = __float2half_rn(__half2float(u[i]) - pred[i][b]);
        }
        __syncthreads();

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int tok = tid % 32, col = (tid / 32 + 4 * n) * 8;
            __half ks[8];
            __builtin_memcpy(ks, wy_Ks + off + tok * D + col, sizeof(ks));
            #pragma unroll
            for (int e = 0; e < 8; ++e) tile.kt[col + e][tok] = ks[e];
        }
        __syncthreads();

        // Complete the output with V @ M^T.
        #pragma unroll 1
        for (int k = 0; k < BT; k += 16) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto a = wy_load16(&v[4 * j + i][k]);
                #pragma unroll
                for (int b = 0; b < 2; ++b) out[i][b] += wy_dot16(a, wy_load16(&mat[t + 16 * b][k]));
            }
        }
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int m = c * BT + t + 16 * b;
            if (m >= M) continue;
            float y[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) y[i] = out[i][b] * scale;
            __builtin_memcpy(raw_out + (size_t(m) * value_heads + head) * D + row + 4 * j, y, sizeof(y));
        }

        // Only the first K16 update contracts with the state decay.
        const float decay = wy_g_end[chunk];
        #pragma unroll 1
        for (int k = 0; k < BT; k += 16) {
            WyTile16 a[4], keys[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = wy_load16(&v[j + 8 * i][k]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) keys[r] = wy_load16(&tile.kt[t + 16 * r][k]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float delta = wy_dot16(a[i], keys[r]);
                    s[i][r] = k == 0 ? fmaf(s[i][r], decay, delta) : s[i][r] + delta;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) state[(j + 8 * i) * D + t + 16 * r] = s[i][r];
    }
}

} // namespace qwen4
#endif
