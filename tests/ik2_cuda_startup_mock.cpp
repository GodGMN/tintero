#ifndef STRATA_USE_HIP
#include <cuda_runtime_api.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>

namespace {
std::mutex mapping_lock;
std::unordered_set<void*> registered, allocated;
bool mapping_failed = false;

cudaError_t mapping_status(const char* operation, int& calls, cudaError_t injected) {
    ++calls;
    const char* fault = std::getenv("IK2_TEST_MAPPING_FAULT");
    const char* at = std::getenv("IK2_TEST_FAIL_AT");
    if (fault && std::strcmp(fault, operation) == 0 && calls == (at ? std::atoi(at) : 1)) {
        mapping_failed = true;
        if (const char* status = std::getenv("IK2_TEST_CUDA_STATUS"))
            injected = static_cast<cudaError_t>(std::atoi(status));
        std::fprintf(stderr, "mock CUDA %s #%d -> %d\n", operation, calls, int(injected));
        return injected;
    }
    std::fprintf(stderr, "mock CUDA %s #%d -> success\n", operation, calls);
    return cudaSuccess;
}
}

extern "C" {

cudaError_t cudaHostRegister(void* ptr, size_t, unsigned flags) {
    if (!(flags & cudaHostRegisterMapped)) return cudaSuccess;
    std::lock_guard lock(mapping_lock);
    static int calls = 0;
    const auto status = mapping_status("cudaHostRegister", calls, cudaErrorMemoryAllocation);
    if (status == cudaSuccess && !registered.insert(ptr).second) std::abort();
    return status;
}

cudaError_t cudaHostUnregister(void* ptr) {
    std::lock_guard lock(mapping_lock);
    if (registered.erase(ptr)) std::fprintf(stderr, "mock CUDA unregistered one mapped layer\n");
    return cudaSuccess;
}

cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned flags) {
    std::lock_guard lock(mapping_lock);
    if (flags & cudaHostAllocMapped) {
        static int calls = 0;
        const auto status = mapping_status("cudaHostAlloc", calls, cudaErrorMemoryAllocation);
        if (status != cudaSuccess) return status;
    }
    *ptr = std::malloc(bytes);
    if (!*ptr) return cudaErrorMemoryAllocation;
    if (flags & cudaHostAllocMapped) allocated.insert(*ptr);
    return cudaSuccess;
}

cudaError_t cudaFreeHost(void* ptr) {
    std::lock_guard lock(mapping_lock);
    if (allocated.erase(ptr)) std::fprintf(stderr, "mock CUDA freed one mapped layer\n");
    std::free(ptr);
    return cudaSuccess;
}

cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned) {
    std::lock_guard lock(mapping_lock);
    if (!registered.count(host) && !allocated.count(host)) std::abort();
    static int calls = 0;
    const auto status = mapping_status("cudaHostGetDevicePointer", calls, cudaErrorInvalidValue);
    if (status == cudaSuccess) *device = host;
    return status;
}

cudaError_t cudaMalloc(void** ptr, size_t bytes) {
    std::lock_guard lock(mapping_lock);
    if (mapping_failed && (!registered.empty() || !allocated.empty())) std::abort();
    if (mapping_failed && std::getenv("IK2_TEST_FAIL_FALLBACK")) {
        std::fprintf(stderr, "mock CUDA cudaMalloc failed during mmap startup\n");
        return cudaErrorMemoryAllocation;
    }
    *ptr = std::malloc(bytes);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaMallocHost(void** ptr, size_t bytes) { return cudaHostAlloc(ptr, bytes, 0); }
cudaError_t cudaFree(void* ptr) { std::free(ptr); return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
    size_t tot_bytes = size_t{16} << 30;
    if (const char* v = std::getenv("IK2_TEST_VRAM_TOTAL_MIB"); v && *v)
        tot_bytes = static_cast<size_t>(std::strtoull(v, nullptr, 10)) << 20;
    size_t free_bytes = tot_bytes;
    if (const char* v = std::getenv("IK2_TEST_VRAM_FREE_MIB"); v && *v)
        free_bytes = static_cast<size_t>(std::strtoull(v, nullptr, 10)) << 20;
    *free = free_bytes;
    *total = tot_bytes;
    return cudaSuccess;
}
cudaError_t cudaGetDeviceCount(int* count) { *count = 1; return cudaSuccess; }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void*) {
    *attr = {};
    attr->ptxVersion = 80;
    return cudaSuccess;
}
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaStreamCreate(cudaStream_t* stream) { *stream = nullptr; return cudaSuccess; }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned, int) { return cudaStreamCreate(stream); }
cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) { *least = *greatest = 0; return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned) { *event = nullptr; return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(dst, src, bytes, kind);
}
cudaError_t cudaMemset(void* ptr, int value, size_t bytes) { std::memset(ptr, value, bytes); return cudaSuccess; }
// Startup may launch weight conversions. The fixture never submits an inference request.
cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
#if CUDART_VERSION >= 13000
cudaError_t __cudaGetKernel(cudaKernel_t* kernel, const void*) { *kernel = nullptr; return cudaSuccess; }
cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
#endif
cublasStatus_t cublasCreate(cublasHandle_t* handle) { *handle = nullptr; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) { return CUBLAS_STATUS_SUCCESS; }

}
#endif
