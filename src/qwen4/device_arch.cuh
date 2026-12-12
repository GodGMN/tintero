#pragma once

// Device-pass predicates shared by the CUDA and HIP builds of the Qwen4 kernels. HIP's device pass does not
// define __CUDA_ARCH__; the RDNA 3 targets it builds for have the bfloat16 conversions and the INT8 products
// (mma_emulation.cuh) that the sm_80 paths use.
#if defined(__CUDA_ARCH__)
#define QWEN4_DEVICE_PASS 1
#define QWEN4_DEVICE_SM80 (__CUDA_ARCH__ >= 800)
#elif defined(__HIP_DEVICE_COMPILE__)
#define QWEN4_DEVICE_PASS 1
#define QWEN4_DEVICE_SM80 1
#else
#define QWEN4_DEVICE_PASS 0
#define QWEN4_DEVICE_SM80 0
#endif

// Host-side counterpart for kernels that are still PTX only. The IQ INT8 expert tiles
// (moe_tile_gate_up_iq_q8_kernel / moe_tile_down_iq_q8_kernel) issue mma.sync.aligned.m16n8k16 s8 fragments that
// mma_emulation.cuh does not yet reproduce: on HIP their bodies compile away, so a launch would be a no-op that
// silently zeroes the MoE output. Until they are ported, the HIP backend must select the FP16 tile kernels for the
// low-bit IQ formats instead of the INT8 ones.
//
// gfx11 has an INT8 tensor instruction (v_wmma_i32_16x16x16_iu8, signed through its neg_a/neg_b bits), so the
// port is possible; it is not a drop-in for m16n8k16 and needs the fragment layout first. See
// src/qwen4/rdna3_wmma_iu8.cuh, tests/qwen4_rdna3_wmma_iu8_layout.hip and docs/qwen4/HIP.md.
#if defined(STRATA_USE_HIP)
#define QWEN4_IQ_I8_TILES_PORTED 0
#else
#define QWEN4_IQ_I8_TILES_PORTED 1
#endif
