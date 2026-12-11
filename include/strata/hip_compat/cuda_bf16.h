#pragma once
// HIP's bfloat16 header defines its own __shfl_*_sync overloads, which the shim's macros would rename: keep them
// out of the way while it is parsed.
#pragma push_macro("__shfl_sync")
#pragma push_macro("__shfl_xor_sync")
#pragma push_macro("__shfl_up_sync")
#pragma push_macro("__shfl_down_sync")
#undef __shfl_sync
#undef __shfl_xor_sync
#undef __shfl_up_sync
#undef __shfl_down_sync
#include <hip/hip_bf16.h>
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_sync")

typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

// HIP converts float to bfloat16 with round-to-nearest-even but names only the unsuffixed form.
namespace strata::hip_compat {
__host__ __device__ inline __hip_bfloat16 float2bfloat16_rn(float value) { return __float2bfloat16(value); }
__host__ __device__ inline __hip_bfloat162 floats2bfloat162_rn(float low, float high) {
    return __hip_bfloat162{__float2bfloat16(low), __float2bfloat16(high)};
}
}  // namespace strata::hip_compat
#define __float2bfloat16_rn(value) (::strata::hip_compat::float2bfloat16_rn(value))
#define __floats2bfloat162_rn(low, high) (::strata::hip_compat::floats2bfloat162_rn((low), (high)))
