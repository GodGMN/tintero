#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace qwen4 {

struct GpuAllocationFailure : std::runtime_error {
    explicit GpuAllocationFailure(size_t n)
        : std::runtime_error(std::string("Qwen4 GPU: cudaMalloc: ") + cudaGetErrorString(cudaErrorMemoryAllocation)),
          requested(n) {}
    size_t requested;
};

// Only retry idempotent buffer growth at points where no expert row is in use.
template<class Allocate, class Available, class Shrink>
void allocate_with_reclaim(Allocate allocate, Available available, Shrink shrink, size_t headroom) {
    try {
        allocate();
    } catch (const GpuAllocationFailure& failure) {
        const size_t before = available();
        if (!before) throw;
        cudaGetLastError();
        const size_t request = std::min(before, failure.requested);
        shrink(request + std::min(before - request, headroom));
        if (available() >= before) throw;
        allocate();
    }
}

} // namespace qwen4
