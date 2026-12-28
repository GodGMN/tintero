#pragma once

#ifdef STRATA_USE_HIP
#include "../q4k.cuh"

namespace qwen4::q6_head {

// One lane consumes the same two int8x4 words in the same order as
// dot_q6k_q8_1_rows. The two FP32 scales are exact expansions of Q8_1
// half scales for activations, or block scale times int8 for weights.
struct alignas(16) Pair {
    int lo, hi;
    float dl, dh;
};

__device__ __forceinline__ Pair decode(const uint8_t* block, int lane) {
    const int half = lane >> 4;
    const int sub = (lane >> 3) & 1;
    const int at = (lane & 7) * 4;
    const auto* low = reinterpret_cast<const uint16_t*>(block + 64 * half + 32 * sub + at);
    const auto* high = reinterpret_cast<const uint16_t*>(block + 128 + 32 * half + at);
    const uint32_t bits = uint32_t(low[0]) | (uint32_t(low[1]) << 16);
    const uint32_t tops = uint32_t(high[0]) | (uint32_t(high[1]) << 16);
    const uint32_t a = (bits & 0x0f0f0f0fu) | (((tops >> (2 * sub)) & 0x03030303u) << 4);
    const uint32_t b = ((bits >> 4) & 0x0f0f0f0fu) | (((tops >> (2 * sub + 4)) & 0x03030303u) << 4);
    // Offset each byte before subtracting 32 to avoid cross-byte borrows.
    const int lo = int(((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    const int hi = int(((b | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    const int scale = 8 * half + 2 * sub + (at >> 4);
    const auto* sc = reinterpret_cast<const int8_t*>(block + 192);
    const float d = __half2float(*reinterpret_cast<const __half*>(block + 208));
    return {lo, hi, d * sc[scale], d * sc[scale + 4]};
}

// Pack each mixer group's Q8_1 output before the next group overwrites it.
static __global__ void pack(const int8_t* q, const __half2* ds, Pair* packed,
                            int offset, int tokens, int stride) {
    const int b = blockIdx.x, t = threadIdx.y, lane = threadIdx.x;
    const int i = (t < tokens ? t : 0) * 64 + b * 8 + 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int* words = reinterpret_cast<const int*>(q + 32 * i) + (lane & 7);
    packed[(b * stride + offset + t) * 32 + lane] = t < tokens
        ? Pair{words[0], words[16], __low2float(ds[i]), __low2float(ds[i + 2])} : Pair{};
}

// Four Wave32s share two output rows. Each wave decodes two of eight
// weight blocks into LDS and accumulates its own three or four tokens.
// No cross-wave FP32 reduction or split of the K accumulation.
template<int Tokens>
static __global__ void project(const uint8_t* __restrict__ weights, size_t row_bytes,
                               const Pair* __restrict__ packed, float* __restrict__ logits,
                               int vocab, int count) {
    static_assert(Tokens == 3 || Tokens == 4);
    const int lane = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int row = blockIdx.x * 2;
    const int first = wave * Tokens;
    __shared__ Pair tile[2][8][32];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b = wave + 4 * i;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            tile[j][b][lane] = decode(weights + size_t(row + j) * row_bytes + 210 * b, lane);
    }
    __syncthreads();
    float sums[2][Tokens] = {};
    #pragma unroll 2
    for (int b = 0; b < 8; ++b) {
        const Pair w[2] = {tile[0][b][lane], tile[1][b][lane]};
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Pair x = packed[(b * Tokens * 4 + first + t) * 32 + lane];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                sums[j][t] = fmaf(w[j].dl * x.dl, float(__dp4a(w[j].lo, x.lo, 0)), sums[j][t]);
                sums[j][t] = fmaf(w[j].dh * x.dh, float(__dp4a(w[j].hi, x.hi, 0)), sums[j][t]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float v = tintero::q4k::warp_reduce_sum(sums[j][t]);
            if (lane == 0 && first + t < count) logits[(first + t) * vocab + row + j] = v;
        }
    }
}

} // namespace qwen4::q6_head
#endif
