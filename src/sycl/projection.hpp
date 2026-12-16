#pragma once

#include "qwen4/weights.hpp"
#include <sycl/sycl.hpp>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <span>
#include <utility>

namespace tintero::intel {

// Owned device-only USM. The caller waits for submissions before reuse or destruction.
template<class T>
class DeviceBuffer {
    sycl::context context_;
    size_t size_;
    T* data_;
public:
    DeviceBuffer(sycl::queue& queue, size_t count)
        : context_(queue.get_context()), size_(count), data_(sycl::malloc_device<T>(count, queue)) {
        if (!data_) throw std::runtime_error("SYCL device allocation failed. Try a smaller --cache-mib.");
    }
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : context_(std::move(other.context_)), size_(other.size_), data_(std::exchange(other.data_, nullptr)) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data_) sycl::free(data_, context_); }
    T* data() const { return data_; }
    size_t size() const { return size_; }
};

// Pass the routing decision as kernel arguments, avoiding another PCIe transfer.
struct Routes {
    static constexpr size_t max_active = 8;
    static constexpr size_t capacity = max_active * qwen4::Weights::prompt_batch;
    std::array<int, capacity> ids{};
    size_t count = 1;
    bool separate_inputs = false;
    bool subgroup32 = false;
    size_t tokens = 1;    // Contiguous groups of routes, one per input token.
    bool prompt = false;  // Dense projection shared across a full input batch.
};

// One row-major matrix per expert. The default selects a single dense matrix.
sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    DeviceBuffer<float>& output, size_t rows, Routes routes = {});

} // namespace tintero::intel
