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

// Host-side predicate for the IQ INT8 expert tiles (IQ2_XXS/XS/S, IQ3_S/XXS, IQ4_XS). They quantize the chunk's
// activations to INT8 and multiply through mma16832_s8; on HIP that product is emulated with v_dot4_i32_iu8,
// which measured 2.1x slower than the FP16 tile kernels it replaces on gfx1100 -- 2,651 -> 1,245 tok/s for an
// 8,192-token prompt and 2,595 -> 1,228 at 32,672, identical greedy IDs, interleaved A/B in one window. The HIP
// backend therefore keeps the FP16 tiles for those formats, which decode the same blocks through iq_lowbit.cuh
// and the native wave32 WMMA FP16 product. TINTERO_QWEN4_IQ_I8=1 selects the INT8 tiles for an A/B.
#if defined(STRATA_USE_HIP)
#define QWEN4_IQ_I8_TILES_PORTED 0
#else
#define QWEN4_IQ_I8_TILES_PORTED 1
#endif
