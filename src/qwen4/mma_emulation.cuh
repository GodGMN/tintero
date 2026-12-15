#pragma once

// Warp-level emulation of the two PTX tensor-core products the Qwen4 kernels use, for GPUs without them
// (the HIP build on RDNA 3). Each lane receives exactly the outputs the PTX instruction would leave in its
// registers, so the kernels keep their fragment code unchanged:
//
//   mma16816     D(16x8, f32) += A(16x16, f16, row) * B(16x8, f16, col)
//   mma16832_s8  D(16x8, s32) += A(16x32, s8, row)  * B(32x8, s8, col)
//
// Lane l = 4g + t holds the A rows g and g + 8, the B column g and the D entries (g, 2t), (g, 2t + 1),
// (g + 8, 2t), (g + 8, 2t + 1). A lane needs the whole of its two A rows, which live in its own group of four
// lanes (a quad broadcast), and the whole of the B columns 2t and 2t + 1, which live in lanes 8t..8t + 7
// (a cross-lane read). Every lane of the warp must call it together, as with mma.sync.
//
// The same code compiles under CUDA (with __shfl_sync) so tests/qwen4_mma_emulation_test.cu can check it
// against the real instructions on NVIDIA hardware.

#include <cstdint>

// The MoE expert tiles hand their staged rows straight to the RDNA 3 matrix core through this header; their
// kernels keep the emulation below on every other target. HIP only: the CUDA build never includes it.
#if defined(STRATA_USE_HIP)
#include "mma_rdna3_wmma.cuh"
#endif

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace qwen4::mma_emu {

__device__ __forceinline__ int lane_id() {
#if defined(STRATA_USE_HIP)
    return static_cast<int>(__lane_id());
#else
    unsigned lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    return static_cast<int>(lane);
#endif
}

// The value of v held by lane 4 * (lane / 4) + J.
template <int J>
__device__ __forceinline__ uint32_t quad_lane(uint32_t v) {
#if defined(STRATA_USE_HIP)
    // DPP quad_perm [J, J, J, J]: a VALU move, no LDS round trip.
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), J * 0x55, 0xf, 0xf, false));
#else
    return __shfl_sync(0xffffffffu, v, (lane_id() & ~3) | J);
#endif
}

// The value of v held by lane src (0..31).
__device__ __forceinline__ uint32_t read_lane(uint32_t v, int src) {
#if defined(STRATA_USE_HIP)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(src << 2, static_cast<int>(v)));
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}

// acc + a.lo * b.lo + a.hi * b.hi for two packed f16 pairs.
__device__ __forceinline__ float dot2_f16(uint32_t a, uint32_t b, float acc) {
#if defined(STRATA_USE_HIP)
    typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2_t, a), __builtin_bit_cast(half2_t, b), acc, false);
#else
    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
    return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, acc));
#endif
}

template <int J>
__device__ __forceinline__ void mma16816_step(float (&s)[4], const uint32_t* a, uint32_t b0, uint32_t b1,
                                              int col0_lane) {
    // Quad lane J holds k = 2J, 2J + 1 (registers 0 and 1) and k = 2J + 8, 2J + 9 (registers 2 and 3).
    const uint32_t r0_lo = quad_lane<J>(a[0]), r0_hi = quad_lane<J>(a[2]);
    const uint32_t r1_lo = quad_lane<J>(a[1]), r1_hi = quad_lane<J>(a[3]);
    // Lane 8t + J holds column 2t at the same k, lane 8t + 4 + J column 2t + 1.
    const uint32_t c0_lo = read_lane(b0, col0_lane + J), c0_hi = read_lane(b1, col0_lane + J);
    const uint32_t c1_lo = read_lane(b0, col0_lane + 4 + J), c1_hi = read_lane(b1, col0_lane + 4 + J);
    s[0] = dot2_f16(r0_hi, c0_hi, dot2_f16(r0_lo, c0_lo, s[0]));
    s[1] = dot2_f16(r0_hi, c1_hi, dot2_f16(r0_lo, c1_lo, s[1]));
    s[2] = dot2_f16(r1_hi, c0_hi, dot2_f16(r1_lo, c0_lo, s[2]));
    s[3] = dot2_f16(r1_hi, c1_hi, dot2_f16(r1_lo, c1_lo, s[3]));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    const int col0_lane = (lane_id() & 3) * 8;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma16816_step<0>(s, a, b0, b1, col0_lane);
    mma16816_step<1>(s, a, b0, b1, col0_lane);
    mma16816_step<2>(s, a, b0, b1, col0_lane);
    mma16816_step<3>(s, a, b0, b1, col0_lane);
    c[0] += s[0];
    c[1] += s[1];
    c[2] += s[2];
    c[3] += s[3];
}

template <int J>
__device__ __forceinline__ void mma16832_s8_step(int32_t (&s)[4], const uint32_t* a, uint32_t b0, uint32_t b1,
                                                 int col0_lane) {
    // Quad lane J holds k = 4J..4J + 3 (registers 0 and 1) and k = 4J + 16..4J + 19 (registers 2 and 3).
    const int r0_lo = static_cast<int>(quad_lane<J>(a[0])), r0_hi = static_cast<int>(quad_lane<J>(a[2]));
    const int r1_lo = static_cast<int>(quad_lane<J>(a[1])), r1_hi = static_cast<int>(quad_lane<J>(a[3]));
    const int c0_lo = static_cast<int>(read_lane(b0, col0_lane + J));
    const int c0_hi = static_cast<int>(read_lane(b1, col0_lane + J));
    const int c1_lo = static_cast<int>(read_lane(b0, col0_lane + 4 + J));
    const int c1_hi = static_cast<int>(read_lane(b1, col0_lane + 4 + J));
    s[0] = __dp4a(r0_hi, c0_hi, __dp4a(r0_lo, c0_lo, s[0]));
    s[1] = __dp4a(r0_hi, c1_hi, __dp4a(r0_lo, c1_lo, s[1]));
    s[2] = __dp4a(r1_hi, c0_hi, __dp4a(r1_lo, c0_lo, s[2]));
    s[3] = __dp4a(r1_hi, c1_hi, __dp4a(r1_lo, c1_lo, s[3]));
}

__device__ __forceinline__ void mma16832_s8(int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    const int col0_lane = (lane_id() & 3) * 8;
    int32_t s[4] = {d[0], d[1], d[2], d[3]};
    mma16832_s8_step<0>(s, a, b0, b1, col0_lane);
    mma16832_s8_step<1>(s, a, b0, b1, col0_lane);
    mma16832_s8_step<2>(s, a, b0, b1, col0_lane);
    mma16832_s8_step<3>(s, a, b0, b1, col0_lane);
    d[0] = s[0];
    d[1] = s[1];
    d[2] = s[2];
    d[3] = s[3];
}

template <int J>
__device__ __forceinline__ void mma16816_s8_step(int32_t (&s)[4], uint32_t a0, uint32_t a1, uint32_t b0,
                                                 int col0_lane) {
    // A K16 fragment is the low half of K32, with the same lane and row mapping: quad lane J holds k = 4J..4J + 3.
    const int r0 = static_cast<int>(quad_lane<J>(a0)), r1 = static_cast<int>(quad_lane<J>(a1));
    const int c0 = static_cast<int>(read_lane(b0, col0_lane + J));
    const int c1 = static_cast<int>(read_lane(b0, col0_lane + 4 + J));
    s[0] = __dp4a(r0, c0, s[0]);
    s[1] = __dp4a(r0, c1, s[1]);
    s[2] = __dp4a(r1, c0, s[2]);
    s[3] = __dp4a(r1, c1, s[3]);
}

__device__ __forceinline__ void mma16816_s8(int32_t* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    const int col0_lane = (lane_id() & 3) * 8;
    int32_t s[4] = {d[0], d[1], d[2], d[3]};
    mma16816_s8_step<0>(s, a0, a1, b0, col0_lane);
    mma16816_s8_step<1>(s, a0, a1, b0, col0_lane);
    mma16816_s8_step<2>(s, a0, a1, b0, col0_lane);
    mma16816_s8_step<3>(s, a0, a1, b0, col0_lane);
    d[0] = s[0];
    d[1] = s[1];
    d[2] = s[2];
    d[3] = s[3];
}

}  // namespace qwen4::mma_emu

#if defined(STRATA_USE_HIP)
// The Qwen4 kernels call the PTX helpers of ik2_cuda_mma.cuh, which the HIP build compiles out.
namespace ik2::k {
namespace {
__device__ __forceinline__ void mma16816_s8(int32_t* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    qwen4::mma_emu::mma16816_s8(d, a0, a1, b0);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    qwen4::mma_emu::mma16816(c, a, b0, b1);
}
__device__ __forceinline__ void mma16832_s8(int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    qwen4::mma_emu::mma16832_s8(d, a, b0, b1);
}
}  // namespace
}  // namespace ik2::k
#elif defined(QWEN4_EMULATE_MMA)
// Check build on NVIDIA (-DQWEN4_EMULATE_MMA): the engine's ik2::k::mma calls, which follow this header,
// run the emulation the HIP build uses instead of the PTX instructions.
namespace ik2::k {
namespace {
__device__ __forceinline__ void mma16816_s8_emulated(int32_t* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    qwen4::mma_emu::mma16816_s8(d, a0, a1, b0);
}
__device__ __forceinline__ void mma16816_emulated(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    qwen4::mma_emu::mma16816(c, a, b0, b1);
}
__device__ __forceinline__ void mma16832_s8_emulated(int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    qwen4::mma_emu::mma16832_s8(d, a, b0, b1);
}
}  // namespace
}  // namespace ik2::k
#define mma16816 mma16816_emulated
#define mma16832_s8 mma16832_s8_emulated
#define mma16816_s8 mma16816_s8_emulated
#endif
