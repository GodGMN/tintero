// Standalone streaming-read calibration for SYCL decode. See docs/INTEL.md.
#include "sycl/intel_device.hpp"
#include "sycl/projection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Vec = sycl::uint4;
constexpr size_t lanes = 32;
constexpr size_t mib = 1u << 20;

// Use non-repeating data and check the same word sequence on the host.
uint32_t word(uint32_t i) {
    uint32_t x = i + 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

template<size_t vectors>
void measure(sycl::queue& queue, const Vec* data, uint32_t* checks, size_t bytes, uint32_t expected) {
    const size_t n = bytes / (sizeof(Vec) * vectors);
    auto read = [&] {
        queue.parallel_for(sycl::nd_range<1>(n, lanes), [=](sycl::nd_item<1> item)
                           [[sycl::reqd_sub_group_size(32)]] {
            const size_t group = item.get_group(0), lane = item.get_local_id(0);
            Vec v(0);
#pragma unroll
            for (size_t j = 0; j < vectors; ++j) v ^= data[(group * vectors + j) * lanes + lane];
            const auto sum = sycl::reduce_over_group(item.get_sub_group(), v[0] ^ v[1] ^ v[2] ^ v[3],
                                                     sycl::bit_xor<uint32_t>());
            if (!lane) checks[group] = sum;
        });
    };
    read();
    std::vector<uint32_t> result(n / lanes);
    queue.copy(checks, result.data(), result.size()).wait_and_throw();
    if (std::accumulate(result.begin(), result.end(), 0u, std::bit_xor<uint32_t>()) != expected)
        throw std::runtime_error("Device read checksum differs from host reference");

    // Each sample reads 4 GiB. Keep allocations, initialization, compilation
    // and the host checksum outside the timed section.
    const size_t repeats = (uint64_t{4} << 30) / bytes;
    std::array<double, 9> samples;
    for (double& speed : samples) {
        const auto start = Clock::now();
        for (size_t i = 0; i < repeats; ++i) read();
        queue.wait_and_throw();
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        speed = double(bytes) * repeats / seconds / 1e9;
    }
    std::sort(samples.begin(), samples.end());
    std::cout << std::setw(3) << bytes / mib << " MiB  " << std::setw(2) << vectors
              << " vectors/lane  " << std::fixed << std::setprecision(2) << samples[samples.size() / 2]
              << " GB/s  [" << samples.front() << ", " << samples.back() << "]\n";
}
} // namespace

int main() try {
    auto queue = tintero::intel::make_queue(false);
    const auto device = queue.get_device();
    if (!tintero::intel::supports_subgroup32(device))
        throw std::runtime_error("The read benchmark requires subgroups of 32");
    std::cout << device.get_info<sycl::info::device::name>() << '\n';
    using tintero::intel::DeviceBuffer;
    DeviceBuffer<Vec> input(queue, 512 * mib / sizeof(Vec));
    DeviceBuffer<uint32_t> checks(queue, input.size() / lanes);
    auto* data = input.data();
    queue.parallel_for(sycl::range<1>(input.size()), [=](sycl::id<1> id) {
        const auto i = uint32_t(id[0] * 4);
        data[id] = Vec(word(i), word(i + 1), word(i + 2), word(i + 3));
    }).wait_and_throw();
    for (size_t bytes : {16 * mib, 128 * mib, 512 * mib}) {
        uint32_t expected = 0;
        for (uint32_t i = 0; i < bytes / sizeof(uint32_t); ++i) expected ^= word(i);
        measure<1>(queue, data, checks.data(), bytes, expected);
        measure<2>(queue, data, checks.data(), bytes, expected);
        measure<4>(queue, data, checks.data(), bytes, expected);
        measure<8>(queue, data, checks.data(), bytes, expected);
        measure<16>(queue, data, checks.data(), bytes, expected);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
