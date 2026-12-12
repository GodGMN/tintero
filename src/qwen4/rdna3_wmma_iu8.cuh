#pragma once

// RDNA 3 (gfx1100-gfx1103) signed INT8 matrix product on the real WMMA hardware: v_wmma_i32_16x16x16_iu8.
//
// The IQ INT8 expert tiles in gpu_engine.cu issue mma.sync.aligned.m16n8k16 s8 PTX, which HIP cannot express.
// gfx11 does have an INT8 tensor instruction, but with a different shape (16x16x16, not 16x8x16), a wider
// accumulator (8 int32 per lane, not 4) and a 16-byte A/B fragment per lane. Signed semantics come from the
// instruction's neg_a/neg_b bits, which make the hardware read both operands as two's complement; both must be
// compile-time constants (a runtime bool is rejected: "must be a constant integer").
//
// This header is NOT included by gpu_engine.cu and nothing selects it, so no launch can hit a no-op and
// QWEN4_IQ_I8_TILES_PORTED stays 0 for HIP in device_arch.cuh. It exists so the one hardware question the port
// still needs answered - how the 16 A bytes, 16 B bytes and 8 D ints of a lane map onto rows, k and columns - is
// asked of the GPU by tests/qwen4_rdna3_wmma_iu8_layout.hip before any kernel body is rewritten.
//
// Compile proof (ROCm 7.0.0, hipcc --offload-arch=gfx1100 -O3 -S), this wrapper with both neg flags set:
//   v_wmma_i32_16x16x16_iu8 v[0:7], v[8:11], v[12:15], v[0:7] neg_lo:[1,1,0]
// D is 8 vgprs, A and B 4 vgprs each, neg_lo carries [neg_a, neg_b, clamp].

#include <cstdint>

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace qwen4::rdna3 {

struct iu8_frag_a {
    int32_t r[4];  // 16 int8
};

struct iu8_frag_b {
    int32_t r[4];  // 16 int8
};

struct iu8_frag_d {
    int32_t r[8];  // 8 int32: the 16x16 output tile, 8 entries per lane
};

__host__ __device__ __forceinline__ int8_t* bytes(iu8_frag_a& f) {
    return reinterpret_cast<int8_t*>(f.r);
}
__host__ __device__ __forceinline__ int8_t* bytes(iu8_frag_b& f) {
    return reinterpret_cast<int8_t*>(f.r);
}

// One warp-wide 16x16x16 signed int8 product, D += A * B, no saturate. Both operands read as signed.
//
// It must not degrade into a no-op: on a HIP device pass that is not gfx11 the build fails instead of returning
// an unchanged D, so a wrong dispatch is a compile error rather than silently zeroed MoE output.
__device__ __forceinline__ void wmma_iu8_16x16x16(iu8_frag_d& d, const iu8_frag_a& a, const iu8_frag_b& b) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx11_generic__)
    using i32x4 = int __attribute__((ext_vector_type(4)));
    using i32x8 = int __attribute__((ext_vector_type(8)));
    const int neg_a = 1, neg_b = 1, clamp = 0;
    i32x4 av, bv;
    i32x8 dv;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        av[i] = a.r[i];
        bv[i] = b.r[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dv[i] = d.r[i];
    dv = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(neg_a, av, neg_b, bv, dv, clamp);
    #pragma unroll
    for (int i = 0; i < 8; ++i) d.r[i] = dv[i];
#else
    #error "qwen4::rdna3::wmma_iu8_16x16x16 needs gfx11 (RDNA 3); it has no software fallback on purpose"
#endif
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

}  // namespace qwen4::rdna3
