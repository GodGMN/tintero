// Research only. A complete K16 integer dot changes FP32 rounding. This
// variant deliberately cannot be selected by the inference engine.
#include "src/nemochonk/projections.cuh"

namespace nemo {
// Use pack_q6_input / pack_q6_weights unchanged, rows divisible by 16.
// Block (32,4), grid (ceil(tokens/64),ceil(rows/64)). Four 32x32 wave
// tiles. Reuse each fragment in two products, keep the full K in a wave.
__global__ void q6_k16(const uint8_t* __restrict__ w, int cols, int rows,
                       const int8_t* __restrict__ x, const half* __restrict__ scales,
                       float* __restrict__ y, int tokens, const float2* __restrict__ factors) {
#if defined(__gfx1201__)
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int token0 = blockIdx.x * 64 + (wave / 2) * 32;
    const int row0 = blockIdx.y * 64 + (wave % 2) * 32;
    if (token0 >= tokens || row0 >= rows) return;
    float sum[2][2][8] = {};
    #pragma unroll 1
    for (int b = 0; b < cols; b += 256) {
        #pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            uint4 v[2];
            float2 f[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int rb = min(row0 / 16 + j, rows / 16 - 1);
                const int tile = (rb * (cols / 256) + b / 256) * 8 + s;
                v[j] = reinterpret_cast<const uint4*>(w)[tile * 32 + lane];
                f[j] = factors[tile * 16 + lane % 16];
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int first = min(token0 / 16 + i, (tokens - 1) / 16) * 16;
                #pragma unroll
                for (int half_k = 0; half_k < 2; ++half_k) {
                    const int k = b + q6_offset(4*s) + 64*half_k;
                    const int off = first * cols + k * 16 + lane * 8;
                    WmmaBytes act;
                    __builtin_memcpy(&act, x + off, 8);
                    const half* ds = scales + first*(cols/32) + (k/32)*16 + (lane/16)*8;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const WmmaBytes weight = half_k ? WmmaBytes{int(v[j].z), int(v[j].w)}
                                                       : WmmaBytes{int(v[j].x), int(v[j].y)};
                        const WmmaDots dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, act, true, weight, WmmaDots{}, false);
                        const float d = half_k ? f[j].y : f[j].x;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t)
                            sum[i][j][t] = fmaf(d * __half2float(ds[t]), float(dot[t]), sum[i][j][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = row0 + 16*j + lane%16;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int token = token0 + 16*i + (lane/16)*8 + t;
                if (token < tokens && row < rows) y[token*rows+row] = sum[i][j][t];
            }
        }
    }
#endif
}
} // namespace nemo
