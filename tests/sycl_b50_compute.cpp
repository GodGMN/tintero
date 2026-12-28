// Standalone register-resident arithmetic calibration. See docs/INTEL.md.
#include "sycl/intel_device.hpp"
#include "sycl/projection.hpp"
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mx = sycl::ext::oneapi::experimental::matrix;
using tintero::intel::DeviceBuffer;
using Clock = std::chrono::steady_clock;

constexpr size_t groups = 4096, patterns = 64, iterations = 2048;
static_assert(groups % patterns == 0);

// Use several launches per sample, including the completion wait. Calibrate
// the number of launches after JIT compilation and first-use allocation.
template<class Submit>
void measure(sycl::queue& queue, const std::string& label, double operations, Submit submit) {
    auto seconds = [&](int launches) {
        const auto start = Clock::now();
        for (int i = 0; i < launches; ++i) submit();
        queue.wait_and_throw();
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    seconds(2);
    const int count = std::clamp(int(4 * 0.04 / std::max(1e-6, seconds(4))), 1, 256);
    seconds(count);
    std::array<double, 9> rates{};
    for (double& rate : rates) rate = operations * count / seconds(count) / 1e12;
    std::sort(rates.begin(), rates.end());
    std::cout << std::left << std::setw(29) << label << std::right << std::fixed << std::setprecision(2)
              << std::setw(7) << rates[4] << " TOP/s  [" << rates.front() << ", " << rates.back() << "]";
}

template<class T>
auto global_ptr(T* ptr) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(ptr);
}

template<class T>
void check(sycl::queue& queue, DeviceBuffer<T>& output, const std::vector<T>& expected) {
    std::vector<T> host(output.size());
    queue.copy(output.data(), host.data(), host.size()).wait_and_throw();
    for (size_t i = 0; i < host.size(); ++i)
        if (host[i] != expected[i % expected.size()])
            throw std::runtime_error("Mismatched result at element " + std::to_string(i) +
                                     ", got " + std::to_string(host[i]) +
                                     ", expected " + std::to_string(expected[i % expected.size()]));
    std::cout << " PASS" << std::endl;
}

template<class T>
void fill(sycl::queue& queue, DeviceBuffer<T>& dst, std::vector<T>& src, std::mt19937& rng) {
    // All products and partial sums fit exactly even for FP32 accumulation.
    for (auto& v : src) v = T(int(rng() % 9) - 4);
    queue.copy(src.data(), dst.data(), src.size()).wait_and_throw();
}

template<size_t M, size_t K, size_t chains, class T, class Acc>
void matrix(sycl::queue& queue, const char* type, size_t subgroups) {
    // Give every input pattern the same aligned starts for all tile heights.
    constexpr size_t N = 16, left = 8 * K, right = K * N, tile = M * N;
    std::mt19937 rng(521);
    std::vector<T> a(patterns * left), b(patterns * chains * right);
    std::vector<Acc> expected(patterns * chains * tile);
    DeviceBuffer<T> lhs(queue, a.size()), rhs(queue, b.size());
    DeviceBuffer<Acc> result(queue, groups * chains * tile);
    fill(queue, lhs, a, rng);
    fill(queue, rhs, b, rng);
    const auto* x = lhs.data();
    const auto* y = rhs.data();
    auto* out = result.data();
    auto submit = [&] {
        queue.parallel_for(sycl::nd_range<1>(groups * N, N * subgroups),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t group = it.get_global_id(0) / N, idx = group % patterns;
            auto sg = it.get_sub_group();
            using SG = sycl::sub_group;
            mx::joint_matrix<SG, T, mx::use::a, M, K, mx::layout::row_major> am;
            mx::joint_matrix<SG, T, mx::use::b, K, N, mx::layout::row_major> bm[chains];
            mx::joint_matrix<SG, Acc, mx::use::accumulator, M, N> cm[chains];
            mx::joint_matrix_load(sg, am, global_ptr(x + idx * left), K);
#pragma unroll
            for (size_t i = 0; i < chains; ++i) {
                mx::joint_matrix_load(sg, bm[i], global_ptr(y + (idx * chains + i) * right), N);
                mx::joint_matrix_fill(sg, cm[i], Acc(0));
            }
#pragma unroll 8
            for (size_t r = 0; r < iterations; ++r) {
#pragma unroll
                for (size_t i = 0; i < chains; ++i) mx::joint_matrix_mad(sg, cm[i], am, bm[i], cm[i]);
            }
#pragma unroll
            for (size_t i = 0; i < chains; ++i)
                mx::joint_matrix_store(sg, cm[i], global_ptr(out + (group * chains + i) * tile),
                                       N, mx::layout::row_major);
        });
    };
    for (size_t i = 0; i < patterns * chains; ++i) {
        for (size_t r = 0; r < M; ++r) {
            for (size_t c = 0; c < N; ++c) {
                Acc sum = 0;
                for (size_t k = 0; k < K; ++k)
                    sum += Acc(a[i / chains * left + r * K + k]) * Acc(b[i * right + k * N + c]);
                expected[i * tile + r * N + c] = sum * Acc(iterations);
            }
        }
    }
    const std::string label = std::string(type) + " " + std::to_string(M) + "x16x" + std::to_string(K)
                            + " chains=" + std::to_string(chains);
    measure(queue, label, 2.0 * groups * chains * tile * K * iterations, submit);
    check(queue, result, expected);
}

template<size_t chains>
void vector_fma(sycl::queue& queue, size_t subgroups = 1) {
    constexpr size_t lanes = 32, size = patterns * lanes;
    std::mt19937 rng(227);
    std::vector<float> a(size), b(size * chains), expected(b.size());
    DeviceBuffer<float> lhs(queue, a.size()), rhs(queue, b.size()), result(queue, groups * lanes * chains);
    fill(queue, lhs, a, rng);
    fill(queue, rhs, b, rng);
    const auto* x = lhs.data();
    const auto* y = rhs.data();
    auto* out = result.data();
    auto submit = [&] {
        queue.parallel_for(sycl::nd_range<1>(groups * lanes, lanes * subgroups),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t id = it.get_global_id(0), idx = id % size;
            const float v = x[idx];
            float w[chains], sum[chains]{};
#pragma unroll
            for (size_t j = 0; j < chains; ++j) w[j] = y[idx * chains + j];
#pragma unroll 16
            for (size_t r = 0; r < iterations; ++r) {
#pragma unroll
                for (size_t j = 0; j < chains; ++j) sum[j] = sycl::fma(v, w[j], sum[j]);
            }
#pragma unroll
            for (size_t j = 0; j < chains; ++j) out[id * chains + j] = sum[j];
        });
    };
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = a[i / chains] * b[i] * iterations;
    measure(queue, "FP32 vector chains=" + std::to_string(chains),
            2.0 * groups * lanes * chains * iterations, submit);
    check(queue, result, expected);
}
template<size_t M, size_t chains>
void xmx(sycl::queue& queue, size_t subgroups) {
    matrix<M, 16, chains, sycl::half, float>(queue, "FP16", subgroups);
    matrix<M, 32, chains, int8_t, int32_t>(queue, "INT8", subgroups);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--sweep"))
        throw std::invalid_argument("Usage: b50-compute [--sweep]");
    auto queue = tintero::intel::make_queue(false);
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
    if (argc == 2) {
        // Keep 4,096 independent subgroups and their inputs constant.
        // Only the number of subgroups sharing a work-group changes.
        const auto limit = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
        for (size_t n = 1; n <= 32 && 32 * n <= limit; n *= 2) {
            std::cout << "Subgroups per work-group " << n << std::endl;
            vector_fma<8>(queue, n);
            auto run = [&]<size_t M>() {
                xmx<M, 2>(queue, n);
                xmx<M, 4>(queue, n);
            };
            run.template operator()<1>();
            run.template operator()<2>();
            run.template operator()<4>();
            run.template operator()<8>();
        }
        return 0;
    }
    vector_fma<1>(queue);
    vector_fma<4>(queue);
    vector_fma<8>(queue);
    auto run = [&]<size_t M>() {
        xmx<M, 1>(queue, 1);
        xmx<M, 4>(queue, 1);
    };
    run.template operator()<1>();
    run.template operator()<4>();
    run.template operator()<8>();
} catch (const std::exception& e) {
    std::cerr << "B50 arithmetic check failed, " << e.what() << '\n';
    return 1;
}
