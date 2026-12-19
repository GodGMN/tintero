#pragma once

#include "../ik2/ik2_cuda_mma.cuh"
#include "../q4k.cuh"

namespace glimmer {

// Match the tensor-core reduction order for one token. A lane owns one
// 32-column dot, and each set of eight lanes walks one of the four K splits.
__global__ void single_projection(const uint8_t* w, const int8_t* x, const half2* ds, float* out, int k) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x, j = lane % 8;
    const int blocks = k / 256;
    float sum = 0;
    for (int start = 0; start < blocks; start += 4) {
        const int b = start + lane / 8;
        const int idx = min(b, blocks - 1);
        const auto* block = w + (size_t(row) * blocks + idx) * 144;
        const auto* s = block + 4;
        const auto* packed = reinterpret_cast<const uint32_t*>(block + 16 + (j / 2) * 32);
        const auto* input = reinterpret_cast<const int*>(x + idx * 256 + j * 32);
        int dot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = __dp4a(int((packed[i] >> ((j % 2) * 4)) & 0x0f0f0f0f), input[i], dot);
        const float2 d = __half22float2(ds[idx * 8 + j]);
        float scale =
            tintero::q4k::load_half_u8(block) * (j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
        float bias =
            tintero::q4k::load_half_u8(block + 2) * (j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dx = __shfl_sync(0xffffffff, scale * d.x, i, 8);
            const float m = __shfl_sync(0xffffffff, bias, i, 8);
            const float sy = __shfl_sync(0xffffffff, d.y, i, 8);
            const float val = __shfl_sync(0xffffffff, float(dot), i, 8);
            if (b < blocks) sum = fmaf(dx, val, fmaf(-m, sy, sum));
        }
    }
    float total = 0;
    for (int i = 0; i < 4; ++i) total += __shfl_sync(0xffffffff, sum, 8 * i);
    if (!lane) out[row] = total;
}

// Four warps share the K dimension. Each warp covers 16 rows and 8 or 16
// tokens, with one signed INT8 tensor-core operation per 32-column group.
template <int N>
__global__ void projection(const uint8_t* w, const int8_t* x, const half2* ds, float* out, int k, int rows) {
    constexpr int tiles = N / 8;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = blockIdx.x * 16 + lane / 4, col = lane % 4;
    const int blocks = k / 256;
    float sum[tiles][4] = {};
    for (int b = warp; b < blocks; b += 4) {
        const auto* lo = w + (size_t(row) * blocks + b) * 144;
        const auto* hi = lo + 8 * blocks * 144;
        const float delta[2] = {tintero::q4k::load_half_u8(lo), tintero::q4k::load_half_u8(hi)};
        const float offset[2] = {tintero::q4k::load_half_u8(lo + 2), tintero::q4k::load_half_u8(hi + 2)};
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int index = 4 + 8 * pair + col;
            const auto* first = reinterpret_cast<const uint32_t*>(lo) + index;
            const auto* second = reinterpret_cast<const uint32_t*>(hi) + index;
            const uint32_t words[4] = {first[0], second[0], first[4], second[4]};
#pragma unroll
            for (int high = 0; high < 2; ++high) {
                const int j = pair * 2 + high;
                uint32_t a[4];
                for (int r = 0; r < 4; ++r) a[r] = (words[r] >> (high * 4)) & 0x0f0f0f0f;
                float scale[2], bias[2];
                for (int r = 0; r < 2; ++r) {
                    const auto* s = (r ? hi : lo) + 4;
                    scale[r] = delta[r] * (j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
                    bias[r] = offset[r] * (j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4));
                }
#pragma unroll
                for (int t = 0; t < tiles; ++t) {
                    const auto* input =
                        reinterpret_cast<const uint32_t*>(x + (8 * t + lane / 4) * k + 256 * b + 32 * j) + col;
                    int32_t dot[4] = {};
                    ik2::k::mma16832_s8(dot, a, input[0], input[4]);
                    for (int c = 0; c < 2; ++c) {
                        float2 d = __half22float2(ds[(8 * t + 2 * col + c) * (k / 32) + 8 * b + j]);
                        for (int r = 0; r < 2; ++r) {
                            auto& acc = sum[t][2 * r + c];
                            acc = fmaf(scale[r] * d.x, float(dot[2 * r + c]), fmaf(-bias[r], d.y, acc));
                        }
                    }
                }
            }
        }
    }
    __shared__ float partial[4][tiles][4][32];
    for (int t = 0; t < tiles; ++t)
        for (int i = 0; i < 4; ++i) partial[warp][t][i][lane] = sum[t][i];
    __syncthreads();
    for (int t = 0; t < tiles; ++t) {
        float total = 0;
        for (int i = 0; i < 4; ++i) total += partial[i][t][warp][lane];
        out[(8 * t + 2 * col + warp % 2) * rows + row + 8 * (warp / 2)] = total;
    }
}

} // namespace glimmer
