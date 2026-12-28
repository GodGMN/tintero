// Standalone Arc Pro B50 joint_matrix check. See docs/INTEL.md.
#include "sycl/attention_block.hpp"
#include "sycl/intel_device.hpp"
#include "sycl/projection.hpp"
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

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

// Each query selects different pools, including tails of length 1, 2, 3
// and 0. Check the strip writer and the XMX reader together against
// direct indexed reads from the same cache.
void check_sparse_values(sycl::queue& queue, size_t full, size_t batch) {
    using tintero::intel::DeviceBuffer;
    constexpr size_t heads = 16, kv_heads = 2, dim = qwen4::SyclAttentionState::dim;
    constexpr size_t width = kv_heads * dim, hidden = heads * dim;
    const size_t first = full * 4, pitch = full + 3;
    qwen4::AttentionState state;
    state.heads = heads;
    state.kv_heads = kv_heads;
    state.pool_size = 4;
    state.top_pools = full / state.pool_size;
    state.q_norm.assign(dim, 1.0f);
    state.k_norm.assign(dim, 1.0f);
    state.epsilon = 1e-6f;
    qwen4::SyclAttentionState device(queue, state);
    device.reserve(queue, state, batch * pitch, first + batch);
    DeviceBuffer<float> qg(queue, 2 * batch * hidden), k(queue, batch * width), v(queue, batch * width);
    DeviceBuffer<float> work(queue, batch * hidden), scores(queue, batch * heads * pitch);
    DeviceBuffer<sycl::half> split(queue, 2 * batch * heads * full), strips(queue, batch * width * full);
    std::mt19937 rng(823);
    std::uniform_real_distribution<float> random(-1, 1);
    auto fill = [&](auto& buffer) {
        std::vector<std::remove_pointer_t<decltype(buffer.data())>> values(buffer.size());
        for (auto& x : values) x = random(rng);
        queue.copy(values.data(), buffer.data(), values.size()).wait_and_throw();
    };
    fill(*device.cache);
    fill(qg);
    fill(k);
    fill(v);
    std::vector<int> selected(batch * pitch);
    for (size_t t = 0; t < batch; ++t) {
        for (size_t j = 0; j < full; ++j)
            selected[t * pitch + j] = (3 * (j / 4) + t) * 4 + j % 4;
        for (size_t j = 0; j < (t + 1) % 4; ++j) selected[t * pitch + full + j] = first + j;
    }
    for (bool xmx8 : {false, true}) {
        auto run = [&](sycl::half* packed, const int* usm = nullptr) {
            device.attend(queue, state, first, batch, pitch, usm ? usm : selected.data(),
                          qg.data(), k.data(), v.data(), work.data(), scores.data(), split.data(),
                          full, packed, true, xmx8, usm != nullptr);
            std::vector<float> result(work.size());
            queue.copy(work.data(), result.data(), result.size()).wait_and_throw();
            return result;
        };
        const auto expected = run(nullptr);
        if (expected != run(strips.data())) throw std::runtime_error("Mismatched sparse XMX strips");
        if (full == 2048 && queue.get_device().has(sycl::aspect::usm_host_allocations)) {
            DeviceBuffer<int> pinned(queue, selected.size(), sycl::usm::alloc::host);
            std::copy(selected.begin(), selected.end(), pinned.data());
            // Stale indices from the previous call cannot satisfy this check.
            queue.fill(device.positions->data(), 0, selected.size());
            if (expected != run(strips.data(), pinned.data()))
                throw std::runtime_error("Mismatched staged XMX positions");
        }
    }
    if (full == 2048 && tintero::intel::supports_bmg_tiles(queue.get_device())) {
        // Check the physical strip too. A matching mistake in the
        // gather and the matrix load could hide behind equal outputs.
        std::vector<sycl::half> cache(device.cache->size()), packed(strips.size());
        queue.copy(device.cache->data(), cache.data(), cache.size());
        queue.copy(strips.data(), packed.data(), packed.size()).wait_and_throw();
        constexpr size_t tile = tintero::intel::xmx_tile;
        for (size_t t = 0; t < batch; ++t) {
            for (size_t row = 0; row < full; ++row) {
                const size_t pos = selected[t * pitch + row];
                for (size_t c = 0; c < width; ++c) {
                    const size_t strip = (t * width + c / tile * tile) * full;
                    const size_t i = strip + (row / 2 * tile + c % tile) * 2 + row % 2;
                    if (packed[i] != cache[(2 * pos + 1) * width + c])
                        throw std::runtime_error("Mismatched packed XMX value");
                }
            }
        }
    }
    std::cout << "Sparse XMX " << batch << " x " << full << " PASS\n";
}
} // namespace

int main() try {
    auto queue = tintero::intel::make_queue(false);
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << '\n';
    check<1, 16, sycl::half, float>(queue, "FP16");
    check<8, 16, sycl::half, float>(queue, "FP16");
    check<1, 32, int8_t, int32_t>(queue, "INT8");
    check<8, 32, int8_t, int32_t>(queue, "INT8");
    check_sparse_values(queue, 256, 4);
    for (size_t batch : {1, 2, 3, 4, 5}) check_sparse_values(queue, 2048, batch);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
