// Private gfx1201 prefill variants. All measurements use the packed K16
// operands of q6_unroll<4> and preserve its order of FP32 accumulation.
#pragma once

namespace nemo::tiles {

// Each wave computes X adjacent token tiles and Y adjacent row tiles.
// Only complete wave tiles are dispatched. Flip changes the grid traversal.
template<int X, int Y, int Unroll, bool Flip, int FixedCols, int Step>
__global__ void k16_shape(const uint8_t* __restrict__ w, int cols, int rows,
                          const int8_t* __restrict__ x, const half* __restrict__ scales,
                          float* __restrict__ y, int tokens, const float2* __restrict__ factors) {
#if defined(__gfx1201__)
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int first = (2*(Flip ? blockIdx.y : blockIdx.x) + wave/2)*X;
    const int row = (2*(Flip ? blockIdx.x : blockIdx.y) + wave%2)*Y;
    if (16*first >= tokens || 16*row >= rows) return;
    const int K = FixedCols ? FixedCols : cols;
    float sum[X][Y][8] = {};
    #pragma unroll 1
    for (int b = 0; b < K; b += Step) {
        #pragma unroll Unroll
        for (int s = 0; s < Step/32; ++s) {
            uint4 v[Y];
            float2 f[Y];
            #pragma unroll
            for (int j = 0; j < Y; ++j) {
                const int tile = (row+j)*(K/32)+b/32+s;
                v[j] = reinterpret_cast<const uint4*>(w)[tile*32+lane];
                f[j] = factors[tile*16+lane%16];
            }
            #pragma unroll
            for (int i = 0; i < X; ++i) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int token = (first+i)*16;
                    const int k = b + q6_offset(4*s) + 64*h;
                    WmmaBytes act;
                    __builtin_memcpy(&act, x+token*K+k*16+lane*8, 8);
                    const half* ds = scales + token*(K/32) + k/32*16 + lane/16*8;
                    #pragma unroll
                    for (int j = 0; j < Y; ++j) {
                        const WmmaBytes weight = h ? WmmaBytes{int(v[j].z), int(v[j].w)}
                                                   : WmmaBytes{int(v[j].x), int(v[j].y)};
                        const WmmaDots dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, act, true, weight, WmmaDots{}, false);
                        const float d = h ? f[j].y : f[j].x;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t)
                            sum[i][j][t] = fmaf(d * __half2float(ds[t]), float(dot[t]), sum[i][j][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < X; ++i)
        #pragma unroll
        for (int j = 0; j < Y; ++j)
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                y[((first+i)*16 + lane/16*8 + t)*rows + (row+j)*16 + lane%16] = sum[i][j][t];
#endif
}

// Transpose groups of 32 keys into 128 component-major rows. The
// non-transposed case just removes the 512 unrelated KV elements.
template<bool Transpose>
__global__ void keys_view(const half* kv, half* view, int n) {
    const int p = blockIdx.x*32 + threadIdx.y;
    const int c = threadIdx.x;
    if constexpr (Transpose) {
        __shared__ float tile[32][33];
        #pragma unroll
        for (int i = 0; i < 32; i += 8)
            tile[threadIdx.y+i][c] = p+i < n ?
                __half2float(kv[(p+i)*640+512+blockIdx.y*32+c]) : 0.f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 32; i += 8)
            view[blockIdx.x*4096 + (blockIdx.y*32+threadIdx.y+i)*32+c] =
                __float2half(tile[c][threadIdx.y+i]);
    } else {
        for (int i = 0; i < 32; i += 8) if (p+i < n)
            view[(p+i)*128+blockIdx.y*32+c] = kv[(p+i)*640+512+blockIdx.y*32+c];
    }
}

// One thread per key. A compact, transposed or native layout is chosen at
// compile time. Retain the native 32 accumulators and XOR reduction tree.
template<int Tile, int Layout>
__global__ void index_tile(const float* __restrict__ q, const float* __restrict__ weights,
                           const half* __restrict__ keys, float* __restrict__ scores,
                           int pos, int stride, int queries) {
    const int first = blockIdx.y*Tile, p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= pos+min(first+Tile,queries)) return;
    float key[128];
    #pragma unroll
    for (int j = 0; j < 128; ++j) {
        const int offset = Layout==0 ? p*640+512+j : Layout==1 ? p*128+j : p/32*4096+j*32+p%32;
        key[j] = __half2float(keys[offset]);
    }
    float sum[Tile] = {};
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            const int i = min(first+t, queries-1)*4+h;
            float dot[32] = {};
            #pragma unroll
            for (int j = 0; j < 128; ++j)
                dot[j%32] = fmaf(q[i*128+j],key[j],dot[j%32]);
            #pragma unroll
            for (int d = 16; d; d >>= 1)
                for (int j = 0; j < d; ++j) dot[j] += dot[j+d];
            sum[t] += fmaxf(0.f,dot[0])*weights[i];
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; ++t)
        if (first+t < queries && p <= pos+first+t) scores[(first+t)*stride+p] = sum[t];
}

// Three most-significant-digit passes over ordered float bits. Replicate
// the first histogram to reduce contention on sign and exponent bits.
template<int Replicas>
__global__ void index_radix(const float* scores, int* output, int pos, int stride) {
    constexpr int threads = 1024, items = 16;
    const int n = pos + blockIdx.x + 1, tid = threadIdx.x;
    scores += blockIdx.x*stride;
    output += blockIdx.x*index_limit;
    __shared__ int bins[Replicas][2048], rank, used;
    __shared__ unsigned prefix;
    if (!tid) {
        prefix = 0;
        rank = index_limit;
        used = 0;
    }
    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass==0 ? 21 : pass==1 ? 10 : 0;
        const unsigned mask = pass==0 ? 0u : pass==1 ? ~((1u<<21)-1) : ~1023u;
        const unsigned digit = pass==2 ? 1023u : 2047u;
        const int copies = pass==0 ? Replicas : 1;
        for (int b = 0; b < copies; ++b) bins[b][tid] = bins[b][tid+1024] = 0;
        __syncthreads();
        const unsigned target = prefix;
        const int remaining = rank;
        for (int j = tid; j < n; j += threads) {
            const unsigned key = ordered(scores[j]);
            if ((key & mask) == target)
                atomicAdd(&bins[(tid/32)%copies][(key>>shift)&digit], 1);
        }
        __syncthreads();
        const int hi = 2047-2*tid;
        int a = 0, b = 0;
        for (int r = 0; r < copies; ++r) {
            a += bins[r][hi];
            b += bins[r][hi-1];
        }
        const int before = exclusive_count(a+b);
        if (before < remaining && before+a+b >= remaining) {
            const bool lower = before+a < remaining;
            prefix = target | (unsigned(hi-lower)<<shift);
            rank = remaining-before-(lower ? a : 0);
        }
        __syncthreads();
    }
    // Same tie selection and increasing position order as index_keys_long.
#include "tiles_compact.inc"
}
} // namespace nemo::tiles
