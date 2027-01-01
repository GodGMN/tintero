#pragma once

// Safe explicit Programmatic Dependent Launch (PDL) and Hardware Thread Block Cluster
// launch helpers for Hopper/Blackwell (SM90+ / CUDA 12+).
// On SM < 90, CUDA < 12, or HIP these compile to clean no-ops / standard <<<...>>> launches.

#include <cuda_runtime.h>
#include <cstddef>
#include <utility>

namespace qwen4 {

__device__ __forceinline__ void pdl_wait() {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(bool use_pdl, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       KernelFn kernel, Args&&... args) {
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_cluster_pdl(bool use_pdl, dim3 cluster_dim, dim3 grid, dim3 block,
                                      size_t smem, cudaStream_t stream,
                                      KernelFn kernel, Args&&... args) {
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = cluster_dim.x;
    attrs[0].val.clusterDim.y = cluster_dim.y;
    attrs[0].val.clusterDim.z = cluster_dim.z;
    cfg.numAttrs = 1;
    if (use_pdl) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    cfg.attrs = attrs;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
#else
    (void)use_pdl; (void)cluster_dim;
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
    return cudaGetLastError();
#endif
}

} // namespace qwen4
