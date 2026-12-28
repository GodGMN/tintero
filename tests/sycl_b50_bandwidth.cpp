// Standalone streaming-read calibration for SYCL decode. See docs/INTEL.md.
#include "sycl/intel_device.hpp"
#include "sycl/projection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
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
void measure(sycl::queue& queue, const Vec* data, uint32_t* checks, size_t bytes, uint32_t expected,
             std::span<const size_t> chunks) {
    const size_t n = bytes / (sizeof(Vec) * vectors);
    auto submit = [&](size_t offset, size_t count) {
        const auto* src = data + offset / sizeof(Vec);
        auto* dst = checks + offset / (sizeof(Vec) * vectors * lanes);
        queue.parallel_for(sycl::nd_range<1>(count / (sizeof(Vec) * vectors), lanes), [=](sycl::nd_item<1> item)
                           [[sycl::reqd_sub_group_size(32)]] {
            const size_t group = item.get_group(0), lane = item.get_local_id(0);
            Vec v(0);
#pragma unroll
            for (size_t j = 0; j < vectors; ++j) v ^= src[(group * vectors + j) * lanes + lane];
            const auto sum = sycl::reduce_over_group(item.get_sub_group(), v[0] ^ v[1] ^ v[2] ^ v[3],
                                                     sycl::bit_xor<uint32_t>());
            if (!lane) dst[group] = sum;
        });
    };
    auto read = [&] {
        if (chunks.empty()) return submit(0, bytes);
        size_t offset = 0;
        for (auto count : chunks) {
            submit(offset, count);
            offset += count;
        }
    };
    read();
    std::vector<uint32_t> result(n / lanes);
    queue.copy(checks, result.data(), result.size()).wait_and_throw();
    if (std::accumulate(result.begin(), result.end(), 0u, std::bit_xor<uint32_t>()) != expected)
        throw std::runtime_error("Device read checksum differs from host reference");

    // Each sample reads up to 4 GiB. Keep allocation, initialization, compilation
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
    if (!chunks.empty()) std::cout << chunks.size() << " submissions  ";
    std::cout << std::setw(3) << bytes / mib << " MiB  " << std::setw(2) << vectors
              << " vectors/lane  " << std::fixed << std::setprecision(2) << samples[samples.size() / 2]
              << " GB/s  [" << samples.front() << ", " << samples.back() << "]\n";
}

// Use the same byte range with one submission or a sequence of
// disjoint reads. Round each size up to a whole 16-vector work-group.
std::vector<size_t> load_sizes(const char* file) {
    constexpr size_t alignment = lanes * sizeof(Vec) * 16;
    constexpr size_t limit = 4096 * mib;
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Cannot open read sizes");
    std::vector<size_t> chunks;
    size_t bytes = 0, requested = 0;
    while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
        int64_t n;
        if (!(input >> n) || n <= 0 || uint64_t(n) > limit - bytes)
            throw std::invalid_argument("Expected positive byte counts totalling up to 4 GiB after padding");
        const auto size = (size_t(n) + alignment - 1) / alignment * alignment;
        chunks.push_back(size);
        requested += n;
        bytes += size;
    }
    if (!input.eof() || bytes < 16 * mib)
        throw std::invalid_argument("Expected at least 16 MiB of reads after padding");
    std::cout << "Requested " << requested << " bytes, padded to " << bytes << " bytes\n";
    return chunks;
}
} // namespace

int main(int argc, char** argv) try {
    std::vector<size_t> chunks;
    if (argc == 3 && std::string_view(argv[1]) == "--sizes") chunks = load_sizes(argv[2]);
    else if (argc != 1) throw std::invalid_argument("Usage: b50-read [--sizes FILE]");
    const size_t total = chunks.empty() ? 512 * mib : std::accumulate(chunks.begin(), chunks.end(), size_t{});
    auto queue = tintero::intel::make_queue(false);
    const auto device = queue.get_device();
    if (!tintero::intel::supports_subgroup32(device))
        throw std::runtime_error("The read benchmark requires subgroups of 32");
    std::cout << device.get_info<sycl::info::device::name>() << '\n';
    using tintero::intel::DeviceBuffer;
    DeviceBuffer<Vec> input(queue, total / sizeof(Vec));
    DeviceBuffer<uint32_t> checks(queue, input.size() / lanes);
    auto* data = input.data();
    queue.parallel_for(sycl::range<1>(input.size()), [=](sycl::id<1> id) {
        const auto i = uint32_t(id[0] * 4);
        data[id] = Vec(word(i), word(i + 1), word(i + 2), word(i + 3));
    }).wait_and_throw();
    auto sweep = [&](size_t bytes) {
        uint32_t expected = 0;
        for (uint32_t i = 0; i < bytes / sizeof(uint32_t); ++i) expected ^= word(i);
        auto run = [&](std::span<const size_t> sizes) {
            measure<1>(queue, data, checks.data(), bytes, expected, sizes);
            measure<2>(queue, data, checks.data(), bytes, expected, sizes);
            measure<4>(queue, data, checks.data(), bytes, expected, sizes);
            measure<8>(queue, data, checks.data(), bytes, expected, sizes);
            measure<16>(queue, data, checks.data(), bytes, expected, sizes);
        };
        run({});
        if (!chunks.empty()) run(chunks);
    };
    if (chunks.empty()) {
        for (size_t bytes : {16 * mib, 128 * mib, 512 * mib}) sweep(bytes);
    } else sweep(total);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
