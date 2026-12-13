#pragma once

#ifdef STRATA_USE_HIP
#include <hip/hip_runtime.h>

namespace ik2 {
using WmmaHalf16 = _Float16 __attribute__((ext_vector_type(16)));
using WmmaFloat8 = float __attribute__((ext_vector_type(8)));

// GEMMs can store native rows directly. Attention and single-token kernels
// rely on the gfx11 layout (even/odd rows in the two half-waves).
__device__ __forceinline__ int wmma_gemm_row(int lane, int i) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

template <bool NativeRows = false>
__device__ __forceinline__ WmmaFloat8 wmma_f16(WmmaHalf16 a, WmmaHalf16 b, WmmaFloat8 acc) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    // RDNA 2 has no hardware WMMA; emulate the gfx11 16x16x16 FP16->FP32 layout using ds_bpermute + v_dot2_f32_f16.
    using Half2 = _Float16 __attribute__((ext_vector_type(2)));
    const int hi = __lane_id() >> 4;
    uint32_t aw[8], bw[8];
    __builtin_memcpy(aw, &a, sizeof(aw));
    __builtin_memcpy(bw, &b, sizeof(bw));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int src = (2 * i + hi) << 2;
        float sum = acc[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ap = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(src, static_cast<int>(aw[k])));
            sum = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, ap), __builtin_bit_cast(Half2, bw[k]), sum, false);
        }
        acc[i] = sum;
    }
    return acc;
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    const int lane = __lane_id();
    Half8 x = lane < 16 ? a.lo : a.hi;
    const Half8 y = lane < 16 ? b.lo : b.hi;
    if constexpr (!NativeRows) {
        // Permute A once per fragment to preserve the gfx11 accumulator order.
        using Words = unsigned __attribute__((ext_vector_type(4)));
        const int row = lane & 15;
        const int src = 2 * (row & 7) + (row >> 3);
        Words packed = __builtin_bit_cast(Words, x);
#pragma unroll
        for (int i = 0; i < 4; ++i) packed[i] = __shfl(packed[i], src, 16);
        x = __builtin_bit_cast(Half8, packed);
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, acc);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#endif
}
} // namespace ik2
#endif
