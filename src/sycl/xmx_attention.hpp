#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace tintero::intel {
inline constexpr size_t xmx_heads = 4;
inline constexpr size_t xmx_tile = 16;
namespace mx = sycl::ext::oneapi::experimental::matrix;

inline bool supports_xmx_attention(const sycl::device& device) {
    if (!device.is_gpu() || !device.has(sycl::aspect::fp16)) return false;
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), 16) == sizes.end()) return false;
    using Type = mx::matrix_type;
    using Shapes = sycl::ext::oneapi::experimental::info::device::matrix_combinations;
    for (const auto& c : device.get_info<Shapes>()) {
        if (c.atype == Type::fp16 && c.btype == Type::fp16 &&
            c.ctype == Type::fp32 && c.dtype == Type::fp32 &&
            (c.msize == xmx_heads || (!c.msize && c.max_msize >= xmx_heads)) &&
            c.nsize == xmx_tile && c.ksize == xmx_tile)
            return true;
    }
    return false;
}

// Dense P * V for one token. Each subgroup reuses one value tile across
// four query heads sharing a KV head.
// K and V are interleaved by position, with all KV heads in each row.
inline void xmx_attention_values(sycl::queue& q, size_t heads, size_t kv_heads, size_t dim,
                                 size_t full, const sycl::half* kv, const sycl::half* split,
                                 float* work) {
    constexpr size_t tile = xmx_tile;
    const size_t width = kv_heads * dim;
    q.parallel_for(sycl::nd_range<1>(heads * dim / xmx_heads, tile), [=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        using SG = sycl::sub_group;
        auto sg = it.get_sub_group();
        const size_t h = it.get_group(0) / (dim / tile) * xmx_heads;
        const size_t col = it.get_group(0) % (dim / tile) * tile;
        const auto* prob = split + 2 * h * full;
        const auto* values = kv + width + h / (heads / kv_heads) * dim + col;
        mx::joint_matrix<SG, sycl::half, mx::use::a, xmx_heads, tile, mx::layout::row_major> a;
        mx::joint_matrix<SG, sycl::half, mx::use::b, tile, tile, mx::layout::row_major> b;
        mx::joint_matrix<SG, float, mx::use::accumulator, xmx_heads, tile> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);
        for (size_t j = 0; j < full; j += tile) {
            const auto v = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(values + 2 * width * j);
            mx::joint_matrix_load(sg, b, v, 2 * width);
            for (size_t part = 0; part < 2; ++part) {
                const auto p = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::no>(prob + part * full + j);
                mx::joint_matrix_load(sg, a, p, 2 * full);
                mx::joint_matrix_mad(sg, acc, a, b, acc);
            }
        }
        auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::no>(work + h * dim + col);
        mx::joint_matrix_store(sg, acc, dst, dim, mx::layout::row_major);
    });
}

} // namespace tintero::intel
