#include "ik2_kernel_common.cuh"
#include "ik2_loop_q8.hpp"

namespace ik2::k {
namespace {

template <bool WRITE_F16, bool WRITE_F32>
__global__ void rms_impl_kernel(const float* x, const float* w, int D, float eps, uint16_t* y16, float* y32) {
    __shared__ float sh[kBlk];
    const float* xr = x + (size_t) blockIdx.x * D;
    uint16_t* y16r = WRITE_F16 ? y16 + (size_t) blockIdx.x * D : nullptr;
    float* y32r = WRITE_F32 ? y32 + (size_t) blockIdx.x * D : nullptr;
    const bool vec4 = (((uintptr_t) xr & 15) == 0) && (!w || ((uintptr_t) w & 15) == 0) &&
                      (!WRITE_F32 || ((uintptr_t) y32r & 15) == 0) &&
                      (!WRITE_F16 || ((uintptr_t) y16r & 7) == 0) && ((D & 3) == 0);
    float a = 0.0f;
    if (vec4) {
        const int n4 = D >> 2;
        const float4* x4 = (const float4*) xr;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        float4* y32_4 = (float4*) y32r;
        uint2* y16_4 = (uint2*) y16r;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            const float4 ww = w4 ? __ldg(w4 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float r0 = v.x * rs * ww.x, r1 = v.y * rs * ww.y, r2 = v.z * rs * ww.z, r3 = v.w * rs * ww.w;
            if (WRITE_F32) y32_4[d4] = make_float4(r0, r1, r2, r3);
            if (WRITE_F16) y16_4[d4] = make_uint2(f2_to_u32(r0, r1), f2_to_u32(r2, r3));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += kBlk) a += xr[d] * xr[d];
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        for (int d = threadIdx.x; d < D; d += kBlk) {
            const float r = xr[d] * rs * (w ? w[d] : 1.0f);
            if (WRITE_F32) y32r[d] = r;
            if (WRITE_F16) y16r[d] = f2h(r);
        }
    }
}
// rms of up to three vectors, each with its own weights, in one launch (a block a vector; rms_impl_kernel's sums)
__global__ void rms_multi_kernel(RmsJobs jobs, int D, float eps) {
    __shared__ float sh[kBlk];
    const float* xr = jobs.x[blockIdx.x];
    const float* w = jobs.w[blockIdx.x];
    float* y32r = jobs.y[blockIdx.x];
    const bool vec4 = (((uintptr_t) xr & 15) == 0) && (!w || ((uintptr_t) w & 15) == 0) &&
                      (((uintptr_t) y32r & 15) == 0) && ((D & 3) == 0);
    float a = 0.0f;
    if (vec4) {
        const int n4 = D >> 2;
        const float4* x4 = (const float4*) xr;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        float4* y32_4 = (float4*) y32r;
        for (int d4 = threadIdx.x; d4 < n4; d4 += kBlk) {
            const float4 v = __ldg(x4 + d4);
            const float4 ww = w4 ? __ldg(w4 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float r0 = v.x * rs * ww.x, r1 = v.y * rs * ww.y, r2 = v.z * rs * ww.z, r3 = v.w * rs * ww.w;
            y32_4[d4] = make_float4(r0, r1, r2, r3);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += kBlk) a += xr[d] * xr[d];
        const float rs = rsqrtf(bsum(a, sh) / (float) D + eps);
        for (int d = threadIdx.x; d < D; d += kBlk) y32r[d] = xr[d] * rs * (w ? w[d] : 1.0f);
    }
}


constexpr int kConvFusedMaxT = 16;
constexpr int kConvTileT = 16;

// Single-launch channel-mapped conv4 for small T (T <= kConvFusedMaxT): y must not alias x.
__global__ void conv4_fused_kernel(const float* x, float* hist, const float* w, const float* dyn, int heads, int T,
                                   int C, const float* residual, float* y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* dc_base = nullptr;
    int d_stride = 0;
    if (dyn) {
        const int head = c / (C / heads);
        dc_base = dyn + (size_t) head * 4;
        d_stride = heads * 4;
    }
    for (int t = 0; t < T; ++t) {
        const size_t tc = (size_t) t * C + c;
        const float x_new = x[tc];
        float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_new;
        if (dc_base) {
            const float* dc = dc_base + (size_t) t * d_stride;
            a += dc[0] * x_new + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (residual) a += residual[tc];
        y[tc] = a;
        h0 = h1;
        h1 = h2;
        h2 = x_new;
    }
    hist[c] = h0;
    hist[(size_t) C + c] = h1;
    hist[(size_t) 2 * C + c] = h2;
}

// Channel-mapped tiled conv4 for large T (prefill): reads w and head once per tile, no hist writes.
__global__ void conv4_tiled_kernel(const float* x, const float* hist, const float* w, const float* dyn, int heads,
                                   int T, int C, const float* residual, float* y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t0 = blockIdx.y * kConvTileT;
    const int t1 = min(T, t0 + kConvTileT);
    auto xp_at = [&](int r) -> float { return r < 3 ? hist[(size_t) r * C + c] : x[(size_t) (r - 3) * C + c]; };
    float h0 = xp_at(t0), h1 = xp_at(t0 + 1), h2 = xp_at(t0 + 2);
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* dc_base = nullptr;
    int d_stride = 0;
    if (dyn) {
        const int head = c / (C / heads);
        dc_base = dyn + (size_t) head * 4;
        d_stride = heads * 4;
    }
    for (int t = t0; t < t1; ++t) {
        const size_t tc = (size_t) t * C + c;
        const float x_new = x[tc];
        float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_new;
        if (dc_base) {
            const float* dc = dc_base + (size_t) t * d_stride;
            a += dc[0] * x_new + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (residual) a += residual[tc];
        y[tc] = a;
        h0 = h1;
        h1 = h2;
        h2 = x_new;
    }
}

__global__ void conv4_hist_kernel(const float* x, float* hist, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < 3; ++j) {   // (row T + j of xp; in place: it reads rows past the ones written)
        const int r = T + j;
        hist[(size_t) j * C + c] = r < 3 ? hist[(size_t) r * C + c] : x[(size_t) (r - 3) * C + c];
    }
}

__global__ void add_kernel(const float* a, const float* b, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void to_f16_kernel(const float* x, size_t n, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2h(x[i]);
}

__global__ void to_f16_limbs_kernel(const float* x, size_t n, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t hi = f2h(x[i]);
    y[i] = hi, y[n + i] = f2h(x[i] - h2f(hi));
}
__global__ void softcap_kernel(float* x, size_t n, float cap) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// The loop's message gates, up to three (a layer's q, k and v inputs) in two launches that spread over the SMs.
// sc [n][T][2 R + 2]: per gate and token, the two halves of each g before the norms (D's x columns . x, its m columns
// . m), then the two sums of squares.
struct LoopGateArgs {
    const float *x[3], *m[3];
    const void *D[3], *F[3], *G[3];
    float* y[3];
};
constexpr int kLoopRankMax = 128;
template <bool Compact> __device__ __forceinline__ float gate_weight(const void* p, size_t i) {
    if constexpr (Compact)
        return __uint_as_float((uint32_t)((const uint16_t*)p)[i] << 16);
    else
        return ((const float*)p)[i];
}

// (1) a block a rank (128 threads): its two dots; rank 0's block also stores the sums of squares
template <bool Compact> __global__ void loop_gate_dots_kernel(LoopGateArgs a, int T, int C, int R, float* sc) {
    __shared__ float sh[4][4];
    const int r = blockIdx.x, j = blockIdx.y, t = blockIdx.z, tid = threadIdx.x, warp = tid >> 5;
    const float* xr = a.x[j] + (size_t) t * C;
    const float* mr = a.m[j] + (size_t) t * C;
    const size_t row = (size_t)r * 2 * C;
    float ax = 0.0f, am = 0.0f, sx = 0.0f, sm = 0.0f;
    for (int c = tid; c < C; c += 128) {
        const float xv = xr[c], mv = mr[c];
        ax += gate_weight<Compact>(a.D[j], row + c) * xv, am += gate_weight<Compact>(a.D[j], row + C + c) * mv;
        sx += xv * xv, sm += mv * mv;
    }
    ax = wsum(ax), am = wsum(am), sx = wsum(sx), sm = wsum(sm);
    if ((tid & 31) == 0) sh[warp][0] = ax, sh[warp][1] = am, sh[warp][2] = sx, sh[warp][3] = sm;
    __syncthreads();
    if (tid == 0) {
        float* o = sc + ((size_t) j * T + t) * (2 * R + 2);
        o[2 * r] = sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0];
        o[2 * r + 1] = sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1];
        if (r == 0) {
            o[2 * R] = sh[0][2] + sh[1][2] + sh[2][2] + sh[3][2];
            o[2 * R + 1] = sh[0][3] + sh[1][3] + sh[2][3] + sh[3][3];
        }
    }
}
// (2) y = (1 - tanh(F g)) x + tanh(G g) m: a block is kBlk channels of a token, a thread a channel; F and G by rank
// ([R][C]), so that a warp's threads read side by side.  y may be x (x's sums were taken in (1)).
template <int Rank, bool Compact>
__global__ void loop_gate_apply_kernel(LoopGateArgs a, int T, int C, int R, float eps, const float* __restrict__ sc) {
    __shared__ float sh_g[kLoopRankMax];
    const int j = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const float* o = sc + ((size_t) j * T + t) * (2 * R + 2);
    for (int i = tid; i < R; i += blockDim.x) {
        const float rx = rsqrtf(o[2 * R] / (float) C + eps), rm = rsqrtf(o[2 * R + 1] / (float) C + eps);
        sh_g[i] = rx * o[2 * i] + rm * o[2 * i + 1];
    }
    __syncthreads();
    const int c = (int)blockIdx.x * blockDim.x + tid;
    if (c >= C) return;

    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < (Rank ? Rank : R); ++r) {
        const float gv = sh_g[r];
        f += gate_weight<Compact>(a.F[j], (size_t)r * C + c) * gv,
            gn += gate_weight<Compact>(a.G[j], (size_t)r * C + c) * gv;
    }
    const size_t i = (size_t) t * C + c;
    a.y[j][i] = (1.0f - tanhf(f)) * a.x[j][i] + tanhf(gn) * a.m[j][i];
}
#ifdef STRATA_USE_HIP
#include "ik2_loop_rdna3.cuh"
#endif

// ---- Q8_ROW loop-controller kernels (4x less bandwidth than F32, 2x less than BF16, 100% CUDA/HIP Graph safe)

__device__ __forceinline__ int clamp_i8_sym(int v) {
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

__global__ void __launch_bounds__(256) f32_to_q8_row_kernel(
    const float* __restrict__ src, uint8_t* __restrict__ dst, int rows, int cols, size_t data_off, size_t stride) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (r == 0) {
        const size_t sc_bytes = (size_t) rows * sizeof(float);
        for (size_t b = sc_bytes + (size_t) tid; b < data_off; b += 256) dst[b] = 0;
    }

    const float* sr = src + (size_t) r * (size_t) cols;
    int8_t* dr = (int8_t*) (dst + data_off) + (size_t) r * stride;

    __shared__ float sh_max[8];
    __shared__ float s_inv;
    float am = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = sr[c];
        if (isfinite(v)) am = fmaxf(am, fabsf(v));
    }
    am = wmax(am);
    if (lane == 0) sh_max[warp] = am;
    __syncthreads();
    if (tid == 0) {
        float g = sh_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) g = fmaxf(g, sh_max[i]);
        const bool nonzero = g > ik2::loop_q8::kMinScaleAmax;
        ((float*) dst)[r] = nonzero ? (g * (1.0f / 127.0f)) : 0.0f;
        s_inv = nonzero ? (127.0f / g) : 0.0f;
    }
    __syncthreads();
    const float inv = s_inv;
    for (int c = tid; c < cols; c += 256) {
        const float v = sr[c];
        const float vf = isfinite(v) ? v : 0.0f;
        dr[c] = (int8_t) clamp_i8_sym(__float2int_rn(vf * inv));
    }
    for (size_t c = (size_t) cols + (size_t) tid; c < stride; c += 256) dr[c] = 0;
}

__global__ void __launch_bounds__(256) q8_row_to_f32_vec4_kernel(
    const uint8_t* __restrict__ src, float* __restrict__ dst, int rows, int cols, size_t data_off, size_t stride) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int cols4 = cols >> 2;
    if (r >= rows || i >= cols4) return;
    const float sc = ((const float*) src)[r];
    const uint32_t pk = ((const uint32_t*) (src + data_off + (size_t) r * stride))[i];
    const float v0 = (float) (int8_t) (pk & 0xFFu) * sc;
    const float v1 = (float) (int8_t) ((pk >> 8) & 0xFFu) * sc;
    const float v2 = (float) (int8_t) ((pk >> 16) & 0xFFu) * sc;
    const float v3 = (float) (int8_t) ((pk >> 24) & 0xFFu) * sc;
    ((float4*) (dst + (size_t) r * (size_t) cols))[i] = make_float4(v0, v1, v2, v3);
}

__global__ void __launch_bounds__(256) q8_row_to_f32_scalar_kernel(
    const uint8_t* __restrict__ src, float* __restrict__ dst, int rows, int cols, size_t data_off, size_t stride) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || c >= cols) return;
    const float sc = ((const float*) src)[r];
    const int8_t q = ((const int8_t*) (src + data_off) + (size_t) r * stride)[c];
    dst[(size_t) r * (size_t) cols + c] = (float) q * sc;
}

// Q8_ROW loop-gate down projection for small M (T = 1..8): reads D_q8 ONCE across all T tokens.
// Grid: dim3(R, n), Block: 128 (4 warps). Writes sc[((j * T + t) * (2*R + 2))].
template <int TFixed>
__global__ void __launch_bounds__(128) loop_gate_dots_q8_small_kernel(
    LoopGateArgs a, int C, int R, size_t d_off, size_t d_stride, float* __restrict__ sc) {
    const int r = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* D_q8 = (const uint8_t*) a.D[j];
    const float wsc = ((const float*) D_q8)[r];
    const int8_t* dx_row = (const int8_t*) (D_q8 + d_off) + (size_t) r * d_stride;
    const int8_t* dm_row = dx_row + C;
    const float* x = a.x[j];
    const float* m = a.m[j];
    const bool vec4 = ((C & 3) == 0) && ((((uintptr_t) x | (uintptr_t) m) & 15) == 0);

    float ax[TFixed] = {};
    float am[TFixed] = {};
    if (vec4) {
        const int C4 = C >> 2;
        const uint32_t* dx4 = (const uint32_t*) dx_row;
        const uint32_t* dm4 = (const uint32_t*) dm_row;
        const float4* x4 = (const float4*) x;
        const float4* m4 = (const float4*) m;
        for (int i = tid; i < C4; i += 128) {
            const uint32_t pkx = dx4[i];
            const uint32_t pkm = dm4[i];
            const float wx0 = (float) (int8_t) (pkx & 0xFFu);
            const float wx1 = (float) (int8_t) ((pkx >> 8) & 0xFFu);
            const float wx2 = (float) (int8_t) ((pkx >> 16) & 0xFFu);
            const float wx3 = (float) (int8_t) ((pkx >> 24) & 0xFFu);
            const float wm0 = (float) (int8_t) (pkm & 0xFFu);
            const float wm1 = (float) (int8_t) ((pkm >> 8) & 0xFFu);
            const float wm2 = (float) (int8_t) ((pkm >> 16) & 0xFFu);
            const float wm3 = (float) (int8_t) ((pkm >> 24) & 0xFFu);
#pragma unroll
            for (int t = 0; t < TFixed; ++t) {
                const float4 xv = __ldg(x4 + (size_t) t * C4 + i);
                const float4 mv = __ldg(m4 + (size_t) t * C4 + i);
                ax[t] = fmaf(wx0, xv.x, fmaf(wx1, xv.y, fmaf(wx2, xv.z, fmaf(wx3, xv.w, ax[t]))));
                am[t] = fmaf(wm0, mv.x, fmaf(wm1, mv.y, fmaf(wm2, mv.z, fmaf(wm3, mv.w, am[t]))));
            }
        }
    } else {
        for (int c = tid; c < C; c += 128) {
            const float wx = (float) dx_row[c];
            const float wm = (float) dm_row[c];
#pragma unroll
            for (int t = 0; t < TFixed; ++t) {
                ax[t] = fmaf(wx, x[(size_t) t * C + c], ax[t]);
                am[t] = fmaf(wm, m[(size_t) t * C + c], am[t]);
            }
        }
    }

    __shared__ float sh[4][2];
#pragma unroll
    for (int t = 0; t < TFixed; ++t) {
        const float vx = wsum(ax[t]);
        const float vm = wsum(am[t]);
        if (lane == 0) sh[warp][0] = vx, sh[warp][1] = vm;
        __syncthreads();
        if (tid == 0) {
            float* o = sc + ((size_t) j * TFixed + t) * (2 * R + 2);
            o[2 * r] = (sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0]) * wsc;
            o[2 * r + 1] = (sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1]) * wsc;
        }
        __syncthreads();
    }

    if (r == 0) {
        float sx[TFixed] = {};
        float sm[TFixed] = {};
        if (vec4) {
            const int C4 = C >> 2;
            const float4* x4 = (const float4*) x;
            const float4* m4 = (const float4*) m;
            for (int i = tid; i < C4; i += 128) {
#pragma unroll
                for (int t = 0; t < TFixed; ++t) {
                    const float4 xv = __ldg(x4 + (size_t) t * C4 + i);
                    const float4 mv = __ldg(m4 + (size_t) t * C4 + i);
                    sx[t] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                    sm[t] += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
                }
            }
        } else {
            for (int c = tid; c < C; c += 128) {
#pragma unroll
                for (int t = 0; t < TFixed; ++t) {
                    const float xv = x[(size_t) t * C + c];
                    const float mv = m[(size_t) t * C + c];
                    sx[t] += xv * xv;
                    sm[t] += mv * mv;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TFixed; ++t) {
            const float vx = wsum(sx[t]);
            const float vm = wsum(sm[t]);
            if (lane == 0) sh[warp][0] = vx, sh[warp][1] = vm;
            __syncthreads();
            if (tid == 0) {
                float* o = sc + ((size_t) j * TFixed + t) * (2 * R + 2);
                o[2 * R] = sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0];
                o[2 * R + 1] = sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1];
            }
            __syncthreads();
        }
    }
}

// Tiled Q8_ROW loop-gate down projection for T > 8 (8 tokens per tile along blockIdx.z).
__global__ void __launch_bounds__(128) loop_gate_dots_q8_tile_kernel(
    LoopGateArgs a, int T, int C, int R, size_t d_off, size_t d_stride, float* __restrict__ sc) {
    constexpr int kTile = 8;
    const int r = blockIdx.x;
    const int j = blockIdx.y;
    const int t0 = blockIdx.z * kTile;
    const int nt = min(kTile, T - t0);
    if (nt <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* D_q8 = (const uint8_t*) a.D[j];
    const float wsc = ((const float*) D_q8)[r];
    const int8_t* dx_row = (const int8_t*) (D_q8 + d_off) + (size_t) r * d_stride;
    const int8_t* dm_row = dx_row + C;
    const float* x = a.x[j] + (size_t) t0 * C;
    const float* m = a.m[j] + (size_t) t0 * C;
    const bool vec4 = ((C & 3) == 0) && ((((uintptr_t) x | (uintptr_t) m) & 15) == 0);

    float ax[kTile] = {};
    float am[kTile] = {};
    if (vec4) {
        const int C4 = C >> 2;
        const uint32_t* dx4 = (const uint32_t*) dx_row;
        const uint32_t* dm4 = (const uint32_t*) dm_row;
        const float4* x4 = (const float4*) x;
        const float4* m4 = (const float4*) m;
        for (int i = tid; i < C4; i += 128) {
            const uint32_t pkx = dx4[i];
            const uint32_t pkm = dm4[i];
            const float wx0 = (float) (int8_t) (pkx & 0xFFu);
            const float wx1 = (float) (int8_t) ((pkx >> 8) & 0xFFu);
            const float wx2 = (float) (int8_t) ((pkx >> 16) & 0xFFu);
            const float wx3 = (float) (int8_t) ((pkx >> 24) & 0xFFu);
            const float wm0 = (float) (int8_t) (pkm & 0xFFu);
            const float wm1 = (float) (int8_t) ((pkm >> 8) & 0xFFu);
            const float wm2 = (float) (int8_t) ((pkm >> 16) & 0xFFu);
            const float wm3 = (float) (int8_t) ((pkm >> 24) & 0xFFu);
            for (int t = 0; t < nt; ++t) {
                const float4 xv = __ldg(x4 + (size_t) t * C4 + i);
                const float4 mv = __ldg(m4 + (size_t) t * C4 + i);
                ax[t] = fmaf(wx0, xv.x, fmaf(wx1, xv.y, fmaf(wx2, xv.z, fmaf(wx3, xv.w, ax[t]))));
                am[t] = fmaf(wm0, mv.x, fmaf(wm1, mv.y, fmaf(wm2, mv.z, fmaf(wm3, mv.w, am[t]))));
            }
        }
    } else {
        for (int c = tid; c < C; c += 128) {
            const float wx = (float) dx_row[c];
            const float wm = (float) dm_row[c];
            for (int t = 0; t < nt; ++t) {
                ax[t] = fmaf(wx, x[(size_t) t * C + c], ax[t]);
                am[t] = fmaf(wm, m[(size_t) t * C + c], am[t]);
            }
        }
    }

    __shared__ float sh[4][2];
    for (int t = 0; t < nt; ++t) {
        const float vx = wsum(ax[t]);
        const float vm = wsum(am[t]);
        if (lane == 0) sh[warp][0] = vx, sh[warp][1] = vm;
        __syncthreads();
        if (tid == 0) {
            float* o = sc + ((size_t) j * T + (t0 + t)) * (2 * R + 2);
            o[2 * r] = (sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0]) * wsc;
            o[2 * r + 1] = (sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1]) * wsc;
        }
        __syncthreads();
    }

    if (r == 0) {
        float sx[kTile] = {};
        float sm[kTile] = {};
        for (int c = tid; c < C; c += 128) {
            for (int t = 0; t < nt; ++t) {
                const float xv = x[(size_t) t * C + c];
                const float mv = m[(size_t) t * C + c];
                sx[t] += xv * xv;
                sm[t] += mv * mv;
            }
        }
        for (int t = 0; t < nt; ++t) {
            const float vx = wsum(sx[t]);
            const float vm = wsum(sm[t]);
            if (lane == 0) sh[warp][0] = vx, sh[warp][1] = vm;
            __syncthreads();
            if (tid == 0) {
                float* o = sc + ((size_t) j * T + (t0 + t)) * (2 * R + 2);
                o[2 * R] = sh[0][0] + sh[1][0] + sh[2][0] + sh[3][0];
                o[2 * R + 1] = sh[0][1] + sh[1][1] + sh[2][1] + sh[3][1];
            }
            __syncthreads();
        }
    }
}

// Q8_ROW loop-gate apply+blend for small M (T = 1..8): F_q8 and G_q8 are [C, R] Q8_ROW.
// Grid: dim3((C + 15) / 16, n), Block: 256 (16 sub-warps of 16 threads = 16 channels/block).
// Every 32-lane warp reads 2 contiguous channels (128B) coalesced and executes uniform full-warp shuffles.
template <int TFixed, int RankFixed>
__global__ void __launch_bounds__(256) loop_gate_apply_q8_small_kernel(
    LoopGateArgs a, int C, int R, float eps, size_t fg_off, size_t fg_stride, const float* __restrict__ sc) {
    alignas(16) __shared__ float s_g[TFixed][kLoopRankMax];
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int R4 = RankFixed ? RankFixed : ((R + 3) & ~3);

    for (int idx = tid; idx < TFixed * R4; idx += 256) {
        const int t = idx / R4;
        const int r = idx % R4;
        if (r < R) {
            const float* o = sc + ((size_t) j * TFixed + t) * (2 * R + 2);
            const float rx = rsqrtf(o[2 * R] / (float) C + eps);
            const float rm = rsqrtf(o[2 * R + 1] / (float) C + eps);
            s_g[t][r] = rx * o[2 * r] + rm * o[2 * r + 1];
        } else {
            s_g[t][r] = 0.0f;
        }
    }
    __syncthreads();

    const int sub = tid >> 4;  // 0..15 (channel within tile)
    const int lg = tid & 15;   // 0..15 (4 rank elements per thread)
    const int c = blockIdx.x * 16 + sub;
    const bool valid = c < C;

    const uint8_t* F_q8 = (const uint8_t*) a.F[j];
    const uint8_t* G_q8 = (const uint8_t*) a.G[j];
    const float scf = valid ? ((const float*) F_q8)[c] : 0.0f;
    const float scg = valid ? ((const float*) G_q8)[c] : 0.0f;
    const uint32_t* f4 = valid ? (const uint32_t*) (F_q8 + fg_off + (size_t) c * fg_stride) : nullptr;
    const uint32_t* g4 = valid ? (const uint32_t*) (G_q8 + fg_off + (size_t) c * fg_stride) : nullptr;

    if constexpr (RankFixed == 64) {
        const uint32_t pkf = valid ? f4[lg] : 0u;
        const uint32_t pkg = valid ? g4[lg] : 0u;
        const float f0 = (float) (int8_t) (pkf & 0xFFu);
        const float f1 = (float) (int8_t) ((pkf >> 8) & 0xFFu);
        const float f2 = (float) (int8_t) ((pkf >> 16) & 0xFFu);
        const float f3 = (float) (int8_t) ((pkf >> 24) & 0xFFu);
        const float g0 = (float) (int8_t) (pkg & 0xFFu);
        const float g1 = (float) (int8_t) ((pkg >> 8) & 0xFFu);
        const float g2 = (float) (int8_t) ((pkg >> 16) & 0xFFu);
        const float g3 = (float) (int8_t) ((pkg >> 24) & 0xFFu);
#pragma unroll
        for (int t = 0; t < TFixed; ++t) {
            const float4 gv = ((const float4*) s_g[t])[lg];
            float af = fmaf(f0, gv.x, fmaf(f1, gv.y, fmaf(f2, gv.z, f3 * gv.w)));
            float ag = fmaf(g0, gv.x, fmaf(g1, gv.y, fmaf(g2, gv.z, g3 * gv.w)));
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                af += __shfl_xor_sync(0xffffffffu, af, o);
                ag += __shfl_xor_sync(0xffffffffu, ag, o);
            }
            if (valid && lg == 0) {
                const size_t idx = (size_t) t * C + c;
                a.y[j][idx] = (1.0f - tanhf(af * scf)) * a.x[j][idx] + tanhf(ag * scg) * a.m[j][idx];
            }
        }
    } else {
        const int n4 = R4 >> 2;
        float af[TFixed] = {};
        float ag[TFixed] = {};
        for (int k = lg; k < n4; k += 16) {
            const uint32_t pkf = valid ? f4[k] : 0u;
            const uint32_t pkg = valid ? g4[k] : 0u;
            const float f0 = (float) (int8_t) (pkf & 0xFFu);
            const float f1 = (float) (int8_t) ((pkf >> 8) & 0xFFu);
            const float f2 = (float) (int8_t) ((pkf >> 16) & 0xFFu);
            const float f3 = (float) (int8_t) ((pkf >> 24) & 0xFFu);
            const float g0 = (float) (int8_t) (pkg & 0xFFu);
            const float g1 = (float) (int8_t) ((pkg >> 8) & 0xFFu);
            const float g2 = (float) (int8_t) ((pkg >> 16) & 0xFFu);
            const float g3 = (float) (int8_t) ((pkg >> 24) & 0xFFu);
#pragma unroll
            for (int t = 0; t < TFixed; ++t) {
                const float4 gv = ((const float4*) s_g[t])[k];
                af[t] = fmaf(f0, gv.x, fmaf(f1, gv.y, fmaf(f2, gv.z, fmaf(f3, gv.w, af[t]))));
                ag[t] = fmaf(g0, gv.x, fmaf(g1, gv.y, fmaf(g2, gv.z, fmaf(g3, gv.w, ag[t]))));
            }
        }
#pragma unroll
        for (int t = 0; t < TFixed; ++t) {
            float vf = af[t], vg = ag[t];
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                vf += __shfl_xor_sync(0xffffffffu, vf, o);
                vg += __shfl_xor_sync(0xffffffffu, vg, o);
            }
            if (valid && lg == 0) {
                const size_t idx = (size_t) t * C + c;
                a.y[j][idx] = (1.0f - tanhf(vf * scf)) * a.x[j][idx] + tanhf(vg * scg) * a.m[j][idx];
            }
        }
    }
}

// Tiled Q8_ROW loop-gate apply+blend for T > 8 inside k::loop_gates (8 tokens per tile along blockIdx.z).
__global__ void __launch_bounds__(256) loop_gate_apply_q8_tile_kernel(
    LoopGateArgs a, int T, int C, int R, float eps, size_t fg_off, size_t fg_stride, const float* __restrict__ sc) {
    constexpr int kTile = 8;
    alignas(16) __shared__ float s_g[kTile][kLoopRankMax];
    const int j = blockIdx.y;
    const int t0 = blockIdx.z * kTile;
    const int nt = min(kTile, T - t0);
    if (nt <= 0) return;
    const int tid = threadIdx.x;
    const int R4 = (R + 3) & ~3;

    for (int idx = tid; idx < nt * R4; idx += 256) {
        const int t = idx / R4;
        const int r = idx % R4;
        if (r < R) {
            const float* o = sc + ((size_t) j * T + (t0 + t)) * (2 * R + 2);
            const float rx = rsqrtf(o[2 * R] / (float) C + eps);
            const float rm = rsqrtf(o[2 * R + 1] / (float) C + eps);
            s_g[t][r] = rx * o[2 * r] + rm * o[2 * r + 1];
        } else {
            s_g[t][r] = 0.0f;
        }
    }
    __syncthreads();

    const int sub = tid >> 4;
    const int lg = tid & 15;
    const int c = blockIdx.x * 16 + sub;
    const bool valid = c < C;

    const uint8_t* F_q8 = (const uint8_t*) a.F[j];
    const uint8_t* G_q8 = (const uint8_t*) a.G[j];
    const float scf = valid ? ((const float*) F_q8)[c] : 0.0f;
    const float scg = valid ? ((const float*) G_q8)[c] : 0.0f;
    const uint32_t* f4 = valid ? (const uint32_t*) (F_q8 + fg_off + (size_t) c * fg_stride) : nullptr;
    const uint32_t* g4 = valid ? (const uint32_t*) (G_q8 + fg_off + (size_t) c * fg_stride) : nullptr;

    const int n4 = R4 >> 2;
    float af[kTile] = {};
    float ag[kTile] = {};
    for (int k = lg; k < n4; k += 16) {
        const uint32_t pkf = valid ? f4[k] : 0u;
        const uint32_t pkg = valid ? g4[k] : 0u;
        const float f0 = (float) (int8_t) (pkf & 0xFFu);
        const float f1 = (float) (int8_t) ((pkf >> 8) & 0xFFu);
        const float f2 = (float) (int8_t) ((pkf >> 16) & 0xFFu);
        const float f3 = (float) (int8_t) ((pkf >> 24) & 0xFFu);
        const float g0 = (float) (int8_t) (pkg & 0xFFu);
        const float g1 = (float) (int8_t) ((pkg >> 8) & 0xFFu);
        const float g2 = (float) (int8_t) ((pkg >> 16) & 0xFFu);
        const float g3 = (float) (int8_t) ((pkg >> 24) & 0xFFu);
        for (int t = 0; t < nt; ++t) {
            const float4 gv = ((const float4*) s_g[t])[k];
            af[t] = fmaf(f0, gv.x, fmaf(f1, gv.y, fmaf(f2, gv.z, fmaf(f3, gv.w, af[t]))));
            ag[t] = fmaf(g0, gv.x, fmaf(g1, gv.y, fmaf(g2, gv.z, fmaf(g3, gv.w, ag[t]))));
        }
    }
    for (int t = 0; t < nt; ++t) {
        float vf = af[t], vg = ag[t];
#pragma unroll
        for (int o = 8; o >= 1; o >>= 1) {
            vf += __shfl_xor_sync(0xffffffffu, vf, o);
            vg += __shfl_xor_sync(0xffffffffu, vg, o);
        }
        if (valid && lg == 0) {
            const size_t idx = (size_t) (t0 + t) * C + c;
            a.y[j][idx] = (1.0f - tanhf(vf * scf)) * a.x[j][idx] + tanhf(vg * scg) * a.m[j][idx];
        }
    }
}

// Fused prefill Q8_ROW loop-gate apply+blend using 2-limb INT8 DP4A (zero f/gn DRAM materialization).
// Grid: dim3((C + 31) / 32, (T + 7) / 8), Block: 256 (8 warps = 8 tokens, 32 lanes = 32 contiguous channels).
template <int MaxR>
__global__ void __launch_bounds__(256) loop_gate_apply_q8_dp4a_kernel(
    const float* __restrict__ x, const float* __restrict__ m_in, const float* __restrict__ g,
    const uint8_t* __restrict__ F_q8, const uint8_t* __restrict__ G_q8,
    int T, int C, int R, size_t fg_off, size_t fg_stride, float* __restrict__ y) {
    constexpr int kSmemStride = MaxR + 4;  // odd int32 stride (17 or 33 words) -> zero SMEM bank conflicts
    alignas(16) __shared__ int8_t s_wf[32][kSmemStride];
    alignas(16) __shared__ int8_t s_wg[32][kSmemStride];
    __shared__ float s_scf[32];
    __shared__ float s_scg[32];
    alignas(16) __shared__ int8_t s_gq_hi[8][MaxR];
    alignas(16) __shared__ int8_t s_gq_lo[8][MaxR];
    __shared__ float s_gsc[8];

    const int d0 = blockIdx.x * 32;
    const int t0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* f_data = F_q8 + fg_off;
    const uint8_t* g_data = G_q8 + fg_off;

    // 1. Cooperatively load 32 channel rows of F_q8 and G_q8 into SMEM.
    if (R == 64 && MaxR == 64) {
        const int wr_row = tid >> 3;        // 0..31
        const int wr_col = (tid & 7) * 8;   // 0, 8, ..., 56
        const int g_d = d0 + wr_row;
        const uint2 vf = g_d < C ? *(const uint2*) (f_data + (size_t) g_d * fg_stride + wr_col) : make_uint2(0u, 0u);
        const uint2 vg = g_d < C ? *(const uint2*) (g_data + (size_t) g_d * fg_stride + wr_col) : make_uint2(0u, 0u);
        int32_t* df = reinterpret_cast<int32_t*>(&s_wf[wr_row][wr_col]);
        int32_t* dg = reinterpret_cast<int32_t*>(&s_wg[wr_row][wr_col]);
        df[0] = (int32_t) vf.x;
        df[1] = (int32_t) vf.y;
        dg[0] = (int32_t) vg.x;
        dg[1] = (int32_t) vg.y;
    } else {
        constexpr int kWords = MaxR / 4;
        const int r_words = (int) (fg_stride >> 2);
        for (int idx = tid; idx < 32 * kWords; idx += 256) {
            const int wr_row = idx / kWords;
            const int w_col = idx % kWords;
            const int g_d = d0 + wr_row;
            int32_t vf = 0, vg = 0;
            if (g_d < C && w_col < r_words) {
                vf = ((const int32_t*) (f_data + (size_t) g_d * fg_stride))[w_col];
                vg = ((const int32_t*) (g_data + (size_t) g_d * fg_stride))[w_col];
            }
            ((int32_t*) s_wf[wr_row])[w_col] = vf;
            ((int32_t*) s_wg[wr_row])[w_col] = vg;
        }
    }
    if (tid < 32) {
        const int g_d = d0 + tid;
        s_scf[tid] = g_d < C ? ((const float*) F_q8)[g_d] : 0.0f;
        s_scg[tid] = g_d < C ? ((const float*) G_q8)[g_d] : 0.0f;
    }

    // 2. Each warp (uniform over all 32 lanes) quantizes its token's g[0..R-1] into 2 signed INT8 limbs.
    const int tok = t0 + warp;
    if (tok < T) {
        const float* gp = g + (size_t) tok * (size_t) R;
        constexpr int kPerLane = MaxR / 32;
        float vals[kPerLane];
        float am = 0.0f;
#pragma unroll
        for (int e = 0; e < kPerLane; ++e) {
            const int r = e * 32 + lane;
            const float v = r < R ? gp[r] : 0.0f;
            vals[e] = isfinite(v) ? v : 0.0f;
            am = fmaxf(am, fabsf(vals[e]));
        }
        am = wmax(am);
        const bool nonzero = am > ik2::loop_q8::kMinScaleAmax;
        const float gsc = nonzero ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv_hi = nonzero ? (127.0f / am) : 0.0f;
#pragma unroll
        for (int e = 0; e < kPerLane; ++e) {
            const int r = e * 32 + lane;
            const float qf = vals[e] * inv_hi;
            const int hi = clamp_i8_sym(__float2int_rn(qf));
            const int lo = clamp_i8_sym(__float2int_rn((qf - (float) hi) * 254.0f));
            s_gq_hi[warp][r] = (int8_t) hi;
            s_gq_lo[warp][r] = (int8_t) lo;
        }
        if (lane == 0) s_gsc[warp] = gsc;
    }
    __syncthreads();

    // 3. 2-limb DP4A dot products from SMEM + coalesced blend write.
    const int d = d0 + lane;
    if (tok >= T || d >= C) return;

    const int32_t* wf4 = reinterpret_cast<const int32_t*>(s_wf[lane]);
    const int32_t* wg4 = reinterpret_cast<const int32_t*>(s_wg[lane]);
    const int32_t* gq_hi4 = reinterpret_cast<const int32_t*>(s_gq_hi[warp]);
    const int32_t* gq_lo4 = reinterpret_cast<const int32_t*>(s_gq_lo[warp]);
    int32_t af_hi = 0, af_lo = 0, ag_hi = 0, ag_lo = 0;
    const int k_iters = (R + 3) >> 2;
#pragma unroll
    for (int k = 0; k < MaxR / 4; ++k) {
        if (k < k_iters) {
            const int32_t wfv = wf4[k];
            const int32_t wgv = wg4[k];
            const int32_t ghi = gq_hi4[k];
            const int32_t glo = gq_lo4[k];
            af_hi = __dp4a(wfv, ghi, af_hi);
            af_lo = __dp4a(wfv, glo, af_lo);
            ag_hi = __dp4a(wgv, ghi, ag_hi);
            ag_lo = __dp4a(wgv, glo, ag_lo);
        }
    }
    const float gs = s_gsc[warp];
    constexpr float kInvLo = 1.0f / 254.0f;
    const float f_val = ((float) af_hi + (float) af_lo * kInvLo) * (s_scf[lane] * gs);
    const float g_val = ((float) ag_hi + (float) ag_lo * kInvLo) * (s_scg[lane] * gs);
    const size_t idx = (size_t) tok * C + d;
    y[idx] = (1.0f - tanhf(f_val)) * x[idx] + tanhf(g_val) * m_in[idx];
}

// The gates of a chunk of tokens: their two products (g = D [rms(x); rms(m)], then F g and G g) are matrix products
// taken outside, and these are what is left.  (1) g [T][R] = a1 / rms(x) + a2 / rms(m), a1 = x D_x^T and
// a2 = m D_m^T; a block a token.
__global__ void loop_gate_mix_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ a1, const float* __restrict__ a2, int C, int R, float eps,
                                     float* __restrict__ g) {
    __shared__ float sh[kBlk];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) t * C;
    const float* mr = m + (size_t) t * C;
    float sx = 0.0f, sm = 0.0f;
    for (int c = tid; c < C; c += kBlk) {
        const float xv = xr[c], mv = mr[c];
        sx += xv * xv, sm += mv * mv;
    }
    sx = bsum(sx, sh), sm = bsum(sm, sh);
    if (tid < R) {
        const float rx = rsqrtf(sx / (float) C + eps), rm = rsqrtf(sm / (float) C + eps);
        g[(size_t) t * R + tid] = rx * a1[(size_t) t * R + tid] + rm * a2[(size_t) t * R + tid];
    }
}
// (2) y = (1 - tanh f) x + tanh(gn) m, f = g F and gn = g G; y may be x
__global__ void loop_gate_blend_kernel(const float* x, const float* m, const float* __restrict__ f,
                                       const float* __restrict__ gn, size_t n, float* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (1.0f - tanhf(f[i])) * x[i] + tanhf(gn[i]) * m[i];
}

// ---- speculative decoding

__global__ void conv_hist_after_kernel(const float* old, const float* x, int T, int C, float* hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; ++j) {
        const int r = T + j;   // row r of [old; x]
        v[j] = r < 3 ? old[(size_t) r * C + c] : x[(size_t) (r - 3) * C + c];
    }
    for (int j = 0; j < 3; ++j) hist[(size_t) j * C + c] = v[j];
}

__global__ void to_bf16_kernel(const float* x, size_t n, uint16_t* y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f2bf_rn(x[i]);
}

// a few tokens' short conv (conv4_fused_kernel's arithmetic) with row strides; the history before and the inputs
// kept for a rollback (rec_old [3][C], rec_x [T][C]: conv_hist_after's) when given
template<bool MultiSlot>
__global__ void conv_block_kernel(const float* __restrict__ x, int x_ld, float* hist, const float* __restrict__ w,
                                  const float* __restrict__ dyn, int d_ld, int heads, int T, int C,
                                  const float* __restrict__ res, int res_ld, float* y, int y_ld, float* rec_old,
                                  float* rec_x, const int* slots, int record_stride) {
    if constexpr (MultiSlot) {
        const int first = blockIdx.y * T, slot = slots[first];
        x += (size_t)first * x_ld;
        if (dyn) dyn += (size_t)first * d_ld;
        if (res) res += (size_t)first * res_ld;
        y += (size_t)first * y_ld;
        hist += (size_t)slot * 3 * C;
        rec_old += (size_t)slot * 3 * C;
        rec_x += (size_t)slot * record_stride * C;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    if (rec_old) rec_old[c] = h0, rec_old[(size_t) C + c] = h1, rec_old[(size_t) 2 * C + c] = h2;
    const float* wc = w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float* dc_base = dyn ? dyn + (size_t) (c / (C / heads)) * 4 : nullptr;
    for (int t = 0; t < T; ++t) {
        const float xn = x[(size_t) t * x_ld + c];
        if (rec_x) rec_x[(size_t) t * C + c] = xn;
        float a = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xn;
        if (dc_base) {
            const float* dc = dc_base + (size_t) t * d_ld;
            a += dc[0] * xn + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (res) a += res[(size_t) t * res_ld + c];
        y[(size_t) t * y_ld + c] = a;
        h0 = h1, h1 = h2, h2 = xn;
    }
    hist[c] = h0, hist[(size_t) C + c] = h1, hist[(size_t) 2 * C + c] = h2;
}

// every short conv's history as after the first n of a window's tokens, all the layers' convs in one launch
__global__ void rollback_block_kernel(const ConvRec* __restrict__ recs, int n) {
    const ConvRec rc = recs[blockIdx.y];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < rc.C; c += gridDim.x * blockDim.x) {
        float v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int r = n + j;
            v[j] = r < 3 ? rc.old[(size_t) r * rc.C + c] : rc.x[(size_t) (r - 3) * rc.C + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) rc.hist[(size_t) j * rc.C + c] = v[j];
    }
}

template <int TFixed>
void launch_loop_gates_q8_small(const LoopGateArgs& a, int n, int C, int R, float eps, size_t d_off, size_t d_stride,
                                size_t fg_off, size_t fg_stride, float* sc, cudaStream_t s) {
    const dim3 dg((unsigned) R, (unsigned) n);
    const dim3 ag((unsigned) ((C + 15) / 16), (unsigned) n);
    loop_gate_dots_q8_small_kernel<TFixed><<<dg, 128, 0, s>>>(a, C, R, d_off, d_stride, sc);
    check("loop_gates_q8 (dots)");
    if (R == 64)
        loop_gate_apply_q8_small_kernel<TFixed, 64><<<ag, 256, 0, s>>>(a, C, R, eps, fg_off, fg_stride, sc);
    else
        loop_gate_apply_q8_small_kernel<TFixed, 0><<<ag, 256, 0, s>>>(a, C, R, eps, fg_off, fg_stride, sc);
    check("loop_gates_q8 (apply)");
}

}  // namespace

__global__ void project_out_kernel(float* __restrict__ y, const float* __restrict__ r, float s, float c, int D,
                                   const float* __restrict__ srow, bool keep_norm) {
    if (srow && srow[blockIdx.x] == 0.0f) return;
    float* row = y + (size_t) blockIdx.x * D;
    __shared__ float part[256], part2[256];
    float d = 0.0f, n2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d += row[i] * r[i], n2 += row[i] * row[i];
    part[threadIdx.x] = d;
    part2[threadIdx.x] = n2;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w], part2[threadIdx.x] += part2[threadIdx.x + w];
        __syncthreads();
    }
    const float k = (srow ? srow[blockIdx.x] * s : s) * (part[0] - c);
    float g = 1.0f;   // |y|^2 after: |y|^2 - 2 k (r . y) + k^2 (r unit)
    if (keep_norm) {
        const float after = part2[0] - 2.0f * k * part[0] + k * k;
        g = after > 1e-30f ? sqrtf(part2[0] / after) : 1.0f;
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) row[i] = (row[i] - k * r[i]) * g;
}
void project_out(float* y, const float* r, float s, float c, int T, int D, cudaStream_t st, const float* srow,
                 bool keep_norm) {
    if (T <= 0) return;
    project_out_kernel<<<T, 256, 0, st>>>(y, r, s, c, D, srow, keep_norm);
    check("project_out");
}
void rms(const float* x, const float* w, int rows, int D, float eps, float* y, cudaStream_t s) {
    if (rows <= 0) return;
    rms_impl_kernel<false, true><<<rows, kBlk, 0, s>>>(x, w, D, eps, nullptr, y);
    check("rms");
}
void rms_multi(const RmsJobs& jobs, int n, int D, float eps, cudaStream_t s) {
    if (n <= 0) return;
    if (n > 3) {
        std::fprintf(stderr, "ik2::k::rms_multi: %d vectors\n", n);
        std::abort();
    }
    rms_multi_kernel<<<(unsigned) n, kBlk, 0, s>>>(jobs, D, eps);
    check("rms_multi");
}
void rms_f16(const float* x, const float* w, int rows, int D, float eps, uint16_t* y16, float* y32, cudaStream_t s) {
    if (rows <= 0) return;
    if (y16 && y32) rms_impl_kernel<true, true><<<rows, kBlk, 0, s>>>(x, w, D, eps, y16, y32);
    else if (y16) rms_impl_kernel<true, false><<<rows, kBlk, 0, s>>>(x, w, D, eps, y16, nullptr);
    else if (y32) rms_impl_kernel<false, true><<<rows, kBlk, 0, s>>>(x, w, D, eps, nullptr, y32);
    check("rms_f16");
}

void conv4_res(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C,
               const float* residual, float* y, cudaStream_t s) {
    if (T <= 0) return;
    if (T <= kConvFusedMaxT) {
        conv4_fused_kernel<<<(unsigned) ((C + 127) / 128), 128, 0, s>>>(x, hist, w, dyn, heads, T, C, residual, y);
        check("conv4_res");
        return;
    }
    const dim3 g((unsigned) ((C + 127) / 128), (unsigned) ((T + kConvTileT - 1) / kConvTileT));
    conv4_tiled_kernel<<<g, 128, 0, s>>>(x, hist, w, dyn, heads, T, C, residual, y);
    check("conv4_res");
    conv4_hist_kernel<<<grid(C), kBlk, 0, s>>>(x, hist, T, C);
    check("conv4_hist");
}

void conv4(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C, float* y,
           cudaStream_t s) {
    conv4_res(x, hist, w, dyn, heads, T, C, nullptr, y, s);
}

void add(const float* a, const float* b, size_t n, float* y, cudaStream_t s) {
    if (!n) return;
    add_kernel<<<grid(n), kBlk, 0, s>>>(a, b, n, y);
    check("add");
}
void to_f16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    to_f16_kernel<<<grid(n), kBlk, 0, s>>>(x, n, y);
    check("to_f16");
}

void to_f16_limbs(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    to_f16_limbs_kernel<<<grid(n), kBlk, 0, s>>>(x, n, y);
    check("to_f16_limbs");
}
void softcap(float* x, size_t n, float cap, cudaStream_t s) {
    if (!n) return;
    softcap_kernel<<<grid(n), kBlk, 0, s>>>(x, n, cap);
    check("softcap");
}

void loop_gates(const LoopGate* gt, int n, int T, int C, int R, float eps, float* sc, cudaStream_t s, bool sequences) {
    if (T <= 0 || n <= 0) return;
    if (n > 3 || R > kLoopRankMax || T > 65535) {
        std::fprintf(stderr, "ik2::k::loop_gates: %d gates, rank %d, %d tokens\n", n, R, T);
        std::abort();
    }
    bool use_q8 = true;
    for (int j = 0; j < n; ++j) use_q8 = use_q8 && gt[j].q8[0] && gt[j].q8[1] && gt[j].q8[2];
    if (use_q8) {
        LoopGateArgs a{};
        for (int j = 0; j < n; ++j) {
            a.x[j] = gt[j].x;
            a.m[j] = gt[j].m;
            a.y[j] = gt[j].y;
            a.D[j] = gt[j].q8[0];
            a.F[j] = gt[j].q8[1];
            a.G[j] = gt[j].q8[2];
        }
        const size_t d_off = ik2::loop_q8::data_offset(R);
        const size_t d_stride = ik2::loop_q8::row_stride(2 * C);
        const size_t fg_off = ik2::loop_q8::data_offset(C);
        const size_t fg_stride = ik2::loop_q8::row_stride(R);
        if (T <= 8) {
            switch (T) {
                case 1: launch_loop_gates_q8_small<1>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 2: launch_loop_gates_q8_small<2>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 3: launch_loop_gates_q8_small<3>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 4: launch_loop_gates_q8_small<4>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 5: launch_loop_gates_q8_small<5>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 6: launch_loop_gates_q8_small<6>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 7: launch_loop_gates_q8_small<7>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
                case 8: launch_loop_gates_q8_small<8>(a, n, C, R, eps, d_off, d_stride, fg_off, fg_stride, sc, s); break;
            }
            return;
        }
        const unsigned t_tiles = (unsigned) ((T + 7) / 8);
        loop_gate_dots_q8_tile_kernel<<<dim3((unsigned) R, (unsigned) n, t_tiles), 128, 0, s>>>(
            a, T, C, R, d_off, d_stride, sc);
        check("loop_gates_q8 (dots tile)");
        loop_gate_apply_q8_tile_kernel<<<dim3((unsigned) ((C + 15) / 16), (unsigned) n, t_tiles), 256, 0, s>>>(
            a, T, C, R, eps, fg_off, fg_stride, sc);
        check("loop_gates_q8 (apply tile)");
        return;
    }
    bool compact = true;
    for (int j = 0; j < n; ++j)
        compact = compact && gt[j].compact[0] && gt[j].compact[1] && gt[j].compact[2];
    LoopGateArgs a{};
    for (int j = 0; j < n; ++j) {
        a.x[j] = gt[j].x;
        a.m[j] = gt[j].m;
        a.y[j] = gt[j].y;
        a.D[j] = compact ? (const void*)gt[j].compact[0] : gt[j].D;
        a.F[j] = compact ? (const void*)gt[j].compact[1] : gt[j].F;
        a.G[j] = compact ? (const void*)gt[j].compact[2] : gt[j].G;
    }
    static const int tile = getenv("IK2_GATE_TILE") ? atoi(getenv("IK2_GATE_TILE")) : 0;
#ifdef STRATA_USE_HIP
    bool aligned = true;
    for (int j = 0; j < n; ++j) {
        aligned &= !(((uintptr_t)a.x[j] | (uintptr_t)a.m[j]) & 15) && !((uintptr_t)a.D[j] & 7);
    }
    if (tile == 256 && (T == 1 || sequences) && R == 64 && C % 64 == 0 && compact && aligned) {
        rdna3_gate_dots<<<dim3(R, n, T), 128, 0, s>>>(a, C, sc);
        check("rdna3_gate_dots");
        rdna3_gate_apply<<<dim3(C / 64, n, T), 256, 0, s>>>(a, C, eps, sc);
        check("rdna3_gate_apply");
        return;
    }
    if ((tile == 256 || tile == 0) && T >= 2 && T <= 8 && R == 64 && C % 64 == 0 && compact && aligned) {
        const dim3 dg(R, n), ag(C / 64, n);
        switch (T) {
            case 2: rdna3_gate_dots_block<2><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<2><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
            case 3: rdna3_gate_dots_block<3><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<3><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
            case 4: rdna3_gate_dots_block<4><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<4><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
            case 5: rdna3_gate_dots_block<5><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<5><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
            case 6: rdna3_gate_dots_block<6><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<6><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
            case 7: rdna3_gate_dots_block<7><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<7><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
            case 8: rdna3_gate_dots_block<8><<<dg, 128, 0, s>>>(a, n, C, sc); rdna3_gate_apply_block<8><<<ag, 256, 0, s>>>(a, n, C, eps, sc); break;
        }
        check("rdna3_gate_block");
        return;
    }
#endif
    const dim3 dots(R, n, T);
    if (compact)
        loop_gate_dots_kernel<true><<<dots, 128, 0, s>>>(a, T, C, R, sc);
    else
        loop_gate_dots_kernel<false><<<dots, 128, 0, s>>>(a, T, C, R, sc);
    check("loop_gates (dots)");
    const bool fixed = T == 1 && R == 64 && (tile == 32 || tile == 64 || tile == 128);
    const int threads = fixed ? tile : kBlk;
    const dim3 apply((C + threads - 1) / threads, n, T);
    if (fixed && compact)
        loop_gate_apply_kernel<64, true><<<apply, threads, 0, s>>>(a, T, C, R, eps, sc);
    else if (fixed)
        loop_gate_apply_kernel<64, false><<<apply, threads, 0, s>>>(a, T, C, R, eps, sc);
    else if (compact)
        loop_gate_apply_kernel<0, true><<<apply, threads, 0, s>>>(a, T, C, R, eps, sc);
    else
        loop_gate_apply_kernel<0, false><<<apply, threads, 0, s>>>(a, T, C, R, eps, sc);
    check("loop_gates (apply)");
}
void loop_gate(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
               float eps, float* sc, float* y, cudaStream_t s) {
    const LoopGate g{x, m, D, F, G, y};
    loop_gates(&g, 1, T, C, R, eps, sc, s);
}

void f32_to_q8_row(const float* src, int rows, int cols, uint8_t* dst, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    const size_t data_off = ik2::loop_q8::data_offset(rows);
    const size_t stride = ik2::loop_q8::row_stride(cols);
    f32_to_q8_row_kernel<<<(unsigned) rows, 256, 0, s>>>(src, dst, rows, cols, data_off, stride);
    check("f32_to_q8_row");
}

void q8_row_to_f32(const uint8_t* src, int rows, int cols, float* dst, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    const size_t data_off = ik2::loop_q8::data_offset(rows);
    const size_t stride = ik2::loop_q8::row_stride(cols);
    if ((cols & 3) == 0 && (((uintptr_t) dst & 15) == 0)) {
        const unsigned gx = (unsigned) (((cols >> 2) + 255) / 256);
        q8_row_to_f32_vec4_kernel<<<dim3(gx, (unsigned) rows), 256, 0, s>>>(src, dst, rows, cols, data_off, stride);
    } else {
        const unsigned gx = (unsigned) ((cols + 255) / 256);
        q8_row_to_f32_scalar_kernel<<<dim3(gx, (unsigned) rows), 256, 0, s>>>(src, dst, rows, cols, data_off, stride);
    }
    check("q8_row_to_f32");
}

void loop_gate_apply_q8_dp4a(const float* x, const float* m, const float* g, const uint8_t* F_q8, const uint8_t* G_q8,
                             int T, int C, int R, float* y, cudaStream_t s) {
    if (T <= 0 || C <= 0) return;
    if (R <= 0 || R > kLoopRankMax) {
        std::fprintf(stderr, "ik2::k::loop_gate_apply_q8_dp4a: rank %d\n", R);
        std::abort();
    }
    const size_t fg_off = ik2::loop_q8::data_offset(C);
    const size_t fg_stride = ik2::loop_q8::row_stride(R);
    const dim3 gr((unsigned) ((C + 31) / 32), (unsigned) ((T + 7) / 8));
    if (R <= 64) {
        loop_gate_apply_q8_dp4a_kernel<64><<<gr, 256, 0, s>>>(x, m, g, F_q8, G_q8, T, C, R, fg_off, fg_stride, y);
    } else {
        loop_gate_apply_q8_dp4a_kernel<128><<<gr, 256, 0, s>>>(x, m, g, F_q8, G_q8, T, C, R, fg_off, fg_stride, y);
    }
    check("loop_gate_apply_q8_dp4a");
}

void loop_gate_mix(const float* x, const float* m, const float* a1, const float* a2, int T, int C, int R, float eps,
                   float* g, cudaStream_t s) {
    if (T <= 0) return;
    if (R > kBlk) {
        std::fprintf(stderr, "ik2::k::loop_gate_mix: rank %d\n", R);
        std::abort();
    }
    loop_gate_mix_kernel<<<(unsigned) T, kBlk, 0, s>>>(x, m, a1, a2, C, R, eps, g);
    check("loop_gate_mix");
}
void loop_gate_blend(const float* x, const float* m, const float* f, const float* gn, size_t n, float* y,
                     cudaStream_t s) {
    if (!n) return;
    loop_gate_blend_kernel<<<grid(n), kBlk, 0, s>>>(x, m, f, gn, n, y);
    check("loop_gate_blend");
}

void conv_hist_after(const float* old, const float* x, int T, int C, float* hist, cudaStream_t s) {
    conv_hist_after_kernel<<<grid(C), kBlk, 0, s>>>(old, x, T, C, hist);
    check("conv_hist_after");
}
void to_bf16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    to_bf16_kernel<<<grid(n), kBlk, 0, s>>>(x, n, y);
    check("to_bf16");
}

void conv_block(const float* x, int x_ld, float* hist, const float* w, const float* dyn, int d_ld, int heads, int T,
                int C, const float* res, int res_ld, float* y, int y_ld, float* rec_old, float* rec_x,
                cudaStream_t s) {
    if (T <= 0) return;
    conv_block_kernel<false><<<(unsigned) ((C + 127) / 128), 128, 0, s>>>(x, x_ld, hist, w, dyn, d_ld, heads > 0 ? heads : 1,
                                                                   T, C, res, res_ld, y, y_ld, rec_old, rec_x, nullptr, 0);
    check("conv_block");
}
void conv_windows(const int* slots, int rows, int window, int record_stride, const float* x, int ldx,
                  MvConv cv, float* old, float* inputs, cudaStream_t s) {
    conv_block_kernel<true><<<dim3((cv.n + 127) / 128, rows / window), 128, 0, s>>>(
        x, ldx, cv.hist, cv.w, cv.dyn, cv.heads * 4, cv.heads, window, cv.n, cv.res, cv.n,
        cv.y, cv.n, old, inputs, slots, record_stride);
    check("conv_windows");
}
void rollback_block(const ConvRec* recs, int n_recs, int n, cudaStream_t s) {
    if (n_recs <= 0) return;
    rollback_block_kernel<<<dim3(8, (unsigned) n_recs), 256, 0, s>>>(recs, n);
    check("rollback_block");
}

}  // namespace ik2::k
