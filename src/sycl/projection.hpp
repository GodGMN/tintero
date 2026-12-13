#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>

namespace tintero::intel {

// One dense GGUF matrix, row-major. Buffers can stay resident between submissions.
sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    sycl::buffer<uint8_t>& weights, sycl::buffer<float>& input,
                    sycl::buffer<float>& output);

} // namespace tintero::intel
