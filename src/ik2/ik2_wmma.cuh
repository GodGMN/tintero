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
#if defined(__gfx1200__) || defined(__gfx1201__)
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
