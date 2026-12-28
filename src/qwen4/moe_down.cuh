#pragma once

#ifdef STRATA_USE_HIP
#include <hip/hip_runtime.h>

namespace qwen4 {

// On gfx1201 the full 1,024-token slot matrix is 64 MiB. Consume a
// stripe before the next projection reuses its storage. Shorter prompts
// already fit in cache and save launches at full width.
inline int moe_down_columns(int tokens) {
    return tokens >= 1792 ? 512 : tokens >= 704 ? 1024 : 2048;
}

// Slots are packed by expert within this stripe. The shared and final
// matrices retain the full 2,048-column stride and point at its first column.
// Preserve routing order, including the final shared-expert FMA.
template<int Columns>
static __global__ void moe_sum8_kernel(const float* __restrict__ slots, const int* __restrict__ positions,
                                      const float* __restrict__ weights, const float* __restrict__ shared,
                                      const float* __restrict__ logit, float* __restrict__ out) {
    static_assert(Columns == 512 || Columns == 1024 || Columns == 2048);
    constexpr int row_pairs = Columns / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = idx / row_pairs, c = idx % row_pairs;
    float2 sum = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int pair = m * 8 + s;
        const float2 v = reinterpret_cast<const float2*>(slots)[size_t(positions[pair]) * row_pairs + c];
        sum.x = fmaf(v.x, weights[pair], sum.x);
        sum.y = fmaf(v.y, weights[pair], sum.y);
    }
    const float sw = 1.0f / (1.0f + expf(-logit[m]));
    const int dest = m * (2048 / 2) + c;
    const float2 sv = reinterpret_cast<const float2*>(shared)[dest];
    reinterpret_cast<float2*>(out)[dest] = make_float2(fmaf(sv.x, sw, sum.x), fmaf(sv.y, sw, sum.y));
}

// During graph verification the next mixer can consume the eight routed
// slots directly. Each residual stream repeats the sum in routing order.
// Shapes are fixed: width 2048 (512 float4) and k = 8, as checked by
// verify2048 in run_moe, the only caller that defers the sum.
struct HcSlots {
    const float* slots;
    const int* positions;
    const float* weights;
    const float* shared;
    const float* logit;

    __device__ __forceinline__ float4 load(int m, int col) const {
        float4 v = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pair = m * 8 + i;
            const float4 x = reinterpret_cast<const float4*>(slots)[positions[pair] * 512 + col];
            const float w = weights[pair];
            v.x = fmaf(x.x, w, v.x); v.y = fmaf(x.y, w, v.y);
            v.z = fmaf(x.z, w, v.z); v.w = fmaf(x.w, w, v.w);
        }
        const float4 x = reinterpret_cast<const float4*>(shared)[m * 512 + col];
        const float w = 1.0f / (1.0f + expf(-logit[m]));
        return make_float4(fmaf(x.x, w, v.x), fmaf(x.y, w, v.y),
                           fmaf(x.z, w, v.z), fmaf(x.w, w, v.w));
    }
};

} // namespace qwen4
#endif
