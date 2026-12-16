// Standalone Arc Pro B50 joint_matrix check. See docs/INTEL.md.
#include "sycl/intel_device.hpp"
#include "sycl/projection.hpp"
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
namespace mx = sycl::ext::oneapi::experimental::matrix;

template<class T>
auto global_ptr(T* ptr) {
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(ptr);
}

template<int M, int K, class T, class Acc>
void check(sycl::queue& queue, const char* type) {
    constexpr int N = 16;
    std::array<T, M * K> a;
    std::array<T, K * N> b;
    std::array<Acc, M * N> c;
    // Small integers keep the reference and every partial sum exact in FP32.
    for (int i = 0; i < M * K; ++i) a[i] = T((i * 3 + 1) % 11 - 5);
    for (int i = 0; i < K * N; ++i) b[i] = T((i * 5 + 2) % 13 - 6);

    using tintero::intel::DeviceBuffer;
    DeviceBuffer<T> lhs(queue, a.size()), rhs(queue, b.size());
    DeviceBuffer<Acc> result(queue, c.size());
    auto pa = lhs.data();
    auto pb = rhs.data();
    auto pc = result.data();
    queue.copy(a.data(), pa, a.size()).wait_and_throw();
    queue.copy(b.data(), pb, b.size()).wait_and_throw();
    queue.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> item)
                       [[sycl::reqd_sub_group_size(16)]] {
        auto group = item.get_sub_group();
        using SG = sycl::sub_group;
        mx::joint_matrix<SG, T, mx::use::a, M, K, mx::layout::row_major> am;
        mx::joint_matrix<SG, T, mx::use::b, K, N, mx::layout::row_major> bm;
        mx::joint_matrix<SG, Acc, mx::use::accumulator, M, N> cm;
        mx::joint_matrix_fill(group, cm, Acc(0));
        mx::joint_matrix_load(group, am, global_ptr(pa), K);
        mx::joint_matrix_load(group, bm, global_ptr(pb), N);
        mx::joint_matrix_mad(group, cm, am, bm, cm);
        mx::joint_matrix_store(group, cm, global_ptr(pc), N, mx::layout::row_major);
    }).wait_and_throw();
    queue.copy(pc, c.data(), c.size()).wait_and_throw();

    std::cout << type << ' ' << M << 'x' << N << 'x' << K;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            Acc ref = 0;
            for (int k = 0; k < K; ++k)
                ref += Acc(a[i * K + k]) * Acc(b[k * N + j]);
            if (ref != c[i * N + j]) {
                std::cerr << " mismatch at (" << i << ", " << j << ")\n";
                throw std::runtime_error("joint_matrix result differs from host reference");
            }
        }
    }
    std::cout << " PASS\n";
}
} // namespace

int main() try {
    auto queue = tintero::intel::make_queue(false);
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << '\n';
    check<1, 16, sycl::half, float>(queue, "FP16");
    check<8, 16, sycl::half, float>(queue, "FP16");
    check<1, 32, int8_t, int32_t>(queue, "INT8");
    check<8, 32, int8_t, int32_t>(queue, "INT8");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
