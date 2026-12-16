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

// RDNA 2 (gfx1030..gfx1036) device pass: no matrix cores, so the INT8 MoE tiles use v_dot4_i32_i8 from LDS
// instead of the emulated mma.sync. Define QWEN4_NO_RDNA2_SDOT4 to build the emulated path for comparison.
#if defined(STRATA_USE_HIP) && !defined(QWEN4_NO_RDNA2_SDOT4) &&                                          \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) ||      \
     defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
#define QWEN4_DEVICE_RDNA2_SDOT4 1
#else
#define QWEN4_DEVICE_RDNA2_SDOT4 0
#endif

// The R9700 IQ tiles consume the staged INT8 rows directly in the native Wave32 layout.
// Define QWEN4_NO_RDNA4_WMMA to compare against the original emulation on the same GPU.
#if defined(STRATA_USE_HIP) && defined(__gfx1201__) && !defined(QWEN4_NO_RDNA4_WMMA)
#define QWEN4_DEVICE_RDNA4_WMMA 1
#else
#define QWEN4_DEVICE_RDNA4_WMMA 0
#endif

// Launch bounds that only RDNA 2 states. Without one the 1024-thread default caps a kernel at 128 VGPRs,
// and the INT8/FP16 MoE tiles spill; other targets keep the register budget they had.
#if QWEN4_DEVICE_RDNA2_SDOT4
#define QWEN4_RDNA2_LAUNCH_BOUNDS(threads) __launch_bounds__(threads)
#else
#define QWEN4_RDNA2_LAUNCH_BOUNDS(threads)
#endif

// Full-unroll hint that only RDNA 2 states, for loops whose runtime bound would otherwise put an indexed
// accumulator array in private memory.
#if QWEN4_DEVICE_RDNA2_SDOT4
#define QWEN4_RDNA2_UNROLL _Pragma("unroll")
#else
#define QWEN4_RDNA2_UNROLL
#endif
