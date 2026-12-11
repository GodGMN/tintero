#pragma once
// The CUDA driver's virtual memory management calls used by the Qwen4 elastic buffers (src/qwen4/elastic_vmm.hpp),
// mapped to HIP's hipMem* equivalents. CUdeviceptr stays an integer so address arithmetic is unchanged.
#include <hip/hip_runtime.h>

#include <cstdint>

using CUresult = hipError_t;
using CUdevice = hipDevice_t;
using CUdeviceptr = uintptr_t;
using CUmemGenericAllocationHandle = hipMemGenericAllocationHandle_t;
using CUmemAllocationProp = hipMemAllocationProp;
using CUmemAccessDesc = hipMemAccessDesc;

#define CUDA_SUCCESS hipSuccess
#define CUDA_ERROR_NOT_INITIALIZED hipErrorNotInitialized
#define CU_MEM_ALLOCATION_TYPE_PINNED hipMemAllocationTypePinned
#define CU_MEM_LOCATION_TYPE_DEVICE hipMemLocationTypeDevice
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE hipMemAccessFlagsProtReadWrite
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM hipMemAllocationGranularityMinimum
#define CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED hipDeviceAttributeVirtualMemoryManagementSupported

inline CUresult cuInit(unsigned flags) { return hipInit(flags); }
inline CUresult cuDeviceGet(CUdevice* device, int ordinal) { return hipDeviceGet(device, ordinal); }
inline CUresult cuDeviceGetAttribute(int* value, hipDeviceAttribute_t attribute, CUdevice device) {
    return hipDeviceGetAttribute(value, attribute, device);
}
inline CUresult cuGetErrorString(CUresult result, const char** message) {
    *message = hipGetErrorString(result);
    return hipSuccess;
}
inline CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                              hipMemAllocationGranularity_flags option) {
    return hipMemGetAllocationGranularity(granularity, prop, option);
}
inline CUresult cuMemAddressReserve(CUdeviceptr* address, size_t size, size_t alignment, CUdeviceptr start,
                                    unsigned long long flags) {
    void* reserved = nullptr;
    const hipError_t result =
        hipMemAddressReserve(&reserved, size, alignment, reinterpret_cast<void*>(start), flags);
    *address = reinterpret_cast<CUdeviceptr>(reserved);
    return result;
}
inline CUresult cuMemAddressFree(CUdeviceptr address, size_t size) {
    return hipMemAddressFree(reinterpret_cast<void*>(address), size);
}
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                            unsigned long long flags) {
    return hipMemCreate(handle, size, prop, flags);
}
inline CUresult cuMemRelease(CUmemGenericAllocationHandle handle) { return hipMemRelease(handle); }
inline CUresult cuMemMap(CUdeviceptr address, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                         unsigned long long flags) {
    return hipMemMap(reinterpret_cast<void*>(address), size, offset, handle, flags);
}
inline CUresult cuMemUnmap(CUdeviceptr address, size_t size) {
    return hipMemUnmap(reinterpret_cast<void*>(address), size);
}
inline CUresult cuMemSetAccess(CUdeviceptr address, size_t size, const CUmemAccessDesc* desc, size_t count) {
    return hipMemSetAccess(reinterpret_cast<void*>(address), size, desc, count);
}
