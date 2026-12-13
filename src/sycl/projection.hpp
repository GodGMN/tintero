#pragma once

#include <sycl/sycl.hpp>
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

// One dense GGUF matrix, row-major. Use the same queue for copies and projection.
sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    DeviceBuffer<float>& output, size_t rows);

} // namespace tintero::intel
