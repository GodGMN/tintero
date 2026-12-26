// Device-only experiment for the packed 16 x 16 tile. No host code or launch.
// See README for the offline compilation command and the required block sizes.
#include "src/nemochonk/projections.cuh"

namespace nemo {
template __global__ void project_q6_wmma<true>(
    const uint8_t*, int, int, int, const int8_t*, const half*, float*, int, const float2*);

// Same packed inputs, grid and output as project_q6_wmma<true>. Block (32,4).
__global__ void q6_paired(const uint8_t* __restrict__ w, int cols, int rows, int /*stride*/,
                          const int8_t* __restrict__ x, const half* __restrict__ scales,
                          float* __restrict__ y, int tokens, const float2* __restrict__ factors) {
#if defined(__gfx1201__)
    const int first = (blockIdx.z * gridDim.x + blockIdx.x) * 16;
    if (first >= tokens) return;
    const int lane = threadIdx.x, wave = threadIdx.y, half_wave = lane / 16;
    const int row = blockIdx.y * 16 + lane % 16;
    // Keep both K slices independent until the first XOR reduction at distance 16.
    float sum[2][4][8] = {};
    // INTERLEAVE reproduces the first variant with both slices live inside the K loop.
#ifdef INTERLEAVE
    #pragma unroll 1
    for (int b = 0; b < cols; b += 256) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
#else
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        #pragma unroll 1
        for (int b = 0; b < cols; b += 256) {
#endif
            const int slice = wave + 4 * s;
            const int tile = (blockIdx.y * (cols / 256) + b / 256) * 8 + slice;
            const uint4 v = reinterpret_cast<const uint4*>(w)[tile * 32 + lane];
            const float2 f = factors[tile * 16 + lane % 16];
            const int k = q6_offset(4 * slice);
            const int i = first * cols + (b + k) * 16 + lane * 8;
            WmmaBytes x0, x1;
            __builtin_memcpy(&x0, x + i, 8);
            __builtin_memcpy(&x1, x + i + 64 * 16, 8);
            const half* ds = scales + first * (cols / 32) + ((b + k) / 32) * 16 + half_wave * 8;
            q6_wmma_step(x0, WmmaBytes{int(v.x), int(v.y)}, f.x, ds, sum[s]);
            q6_wmma_step(x1, WmmaBytes{int(v.z), int(v.w)}, f.y, ds + 32, sum[s]);
        }
    }

    __shared__ float part[4][4][8][32];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) part[wave][r][t][lane] = sum[0][r][t] + sum[1][r][t];
    }
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < 8; t += 4) {
        float dot[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float a = part[0][r][wave+t][lane] + part[2][r][wave+t][lane];
            const float b = part[1][r][wave+t][lane] + part[3][r][wave+t][lane];
            dot[r] = a + b;
        }
        const int token = first + half_wave * 8 + wave + t;
        if (token < tokens) y[token * rows + row] = (dot[0]+dot[2]) + (dot[1]+dot[3]);
    }
#endif
}
} // namespace nemo
