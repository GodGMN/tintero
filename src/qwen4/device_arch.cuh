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
