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

// A single token passes its expert IDs as kernel arguments. A prompt
// can share one device table between the gate, up and down projections.
struct Routes {
    static constexpr size_t max_active = 8;
    static constexpr size_t capacity = max_active * qwen4::Weights::prompt_batch;
    std::array<int, capacity> ids{};
    size_t count = 1;
    bool separate_inputs = false;
    bool subgroup32 = false;
    size_t tokens = 1;    // Contiguous groups of routes, one per input token.
    bool prompt = false;  // Dense projection shared across a full input batch.
    std::span<const uint64_t> grouped{};
};

// One byte for the expert and eight seven-bit route indices. Slot zero
// can only occur first, so later zeroes signal the end of the group.
// Keep this host storage alive until the in-order queue finishes the copy.
struct ExpertGroups {
    std::array<uint64_t, Routes::capacity> words{};

    void upload(sycl::queue& queue, Routes& routes, DeviceBuffer<uint64_t>& buffer) {
        static_assert(Routes::capacity <= 128);
        if (routes.count > words.size() || buffer.size() < routes.count)
            throw std::invalid_argument("Invalid SYCL route capacity");
        std::array<uint8_t, 256> pending{}, used{};
        size_t jobs = 0;
        for (size_t i = 0; i < routes.count; ++i) {
            const int id = routes.ids[i];
            if (id < 0 || id >= 256) throw std::invalid_argument("Invalid grouped expert ID");
            if (!used[id]) {
                pending[id] = uint8_t(jobs);
                words[jobs++] = uint64_t(id);
            }
            words[pending[id]] |= uint64_t(i) << (8 + 7 * used[id]);
            used[id] = (used[id] + 1) % 8;
        }
        queue.copy(words.data(), buffer.data(), jobs);
        routes.grouped = {buffer.data(), jobs};
    }
};

// One row-major matrix per expert. The default selects a single dense matrix.
sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    DeviceBuffer<float>& output, size_t rows, Routes routes = {});

} // namespace tintero::intel
