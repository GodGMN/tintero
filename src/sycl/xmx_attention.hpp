#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <type_traits>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace tintero::intel {
inline constexpr size_t xmx_heads = 4;
inline constexpr size_t xmx_tile = 16;
namespace mx = sycl::ext::oneapi::experimental::matrix;

inline bool supports_xmx_attention(const sycl::device& device, size_t m = xmx_heads) {
    if (!device.is_gpu() || !device.has(sycl::aspect::fp16)) return false;
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), 16) == sizes.end()) return false;
    using Type = mx::matrix_type;
    using Shapes = sycl::ext::oneapi::experimental::info::device::matrix_combinations;
    for (const auto& c : device.get_info<Shapes>()) {
        if (c.atype == Type::fp16 && c.btype == Type::fp16 &&
            c.ctype == Type::fp32 && c.dtype == Type::fp32 &&
            (c.msize == m || (!c.msize && c.max_msize >= m)) &&
            c.nsize == xmx_tile && c.ksize == xmx_tile)
            return true;
    }
    return false;
}

// P * V for one causal batch. Each subgroup reuses one value tile across
// four or eight query heads sharing a KV head.
// Large sparse batches load selected rows directly into matrix B. Dense
// attention and the compact single-query buffer use a regular strided load.
// Short sparse batches use [token, strip, key, column within strip].
// Each 16-column strip is a contiguous full x 16 matrix. For the
// B50 packed path each column holds two consecutive FP16 keys.
template<size_t M, bool indexed, bool strips = false, bool fixed = false, bool packed = false>
inline void xmx_attention_values(sycl::queue& q, size_t n_heads, size_t n_kv, size_t head_dim,
                                 size_t n_keys, const sycl::half* rows, size_t row_stride,
                                 const sycl::half* split, float* work, size_t batch,
                                 const int* ids, size_t pitch) {
    // The short B50 strip path has at most five queries. Its offsets
    // fit in 32 bits and the full-key loop always visits 128 tiles.
    static_assert(!fixed || (strips && !indexed));
    static_assert(!packed || fixed);
    using Index = std::conditional_t<fixed, unsigned, size_t>;
    constexpr Index tile = xmx_tile;
    const Index heads = fixed ? 16 : n_heads, kv_heads = fixed ? 2 : n_kv, dim = fixed ? 256 : head_dim;
    const Index full = fixed ? 2048 : n_keys, stride = fixed ? tile : row_stride;
    q.parallel_for(sycl::nd_range<2>({batch, heads * dim / M}, {1, tile}),
                   [=](sycl::nd_item<2> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        using SG = sycl::sub_group;
        auto sg = it.get_sub_group();
        const Index token = it.get_group(0);
        const Index h = it.get_group(1) / (dim / tile) * M;
        const Index col = it.get_group(1) % (dim / tile) * tile;
        const auto* prob = split + 2 * (token * heads + h) * full;
        const Index channel = h / (heads / kv_heads) * dim + col;
        const auto* values = rows + (strips ? (token * kv_heads * dim + channel) * full : channel);
        mx::joint_matrix<SG, sycl::half, mx::use::a, M, tile, mx::layout::row_major> a;
        constexpr auto layout = packed ? mx::layout::ext_intel_packed : mx::layout::row_major;
        mx::joint_matrix<SG, sycl::half, mx::use::b, tile, tile, layout> b;
        mx::joint_matrix<SG, float, mx::use::accumulator, M, tile> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);
        constexpr unsigned steps = fixed ? 4 : 1;
#pragma unroll steps
        for (Index j = 0; j < full; j += tile) {
            if constexpr (indexed) {
                mx::joint_matrix_fill(sg, b, sycl::half(0));
                sycl::ext::intel::experimental::matrix::joint_matrix_apply(
                    sg, b, [=](sycl::half& value, size_t r, size_t c) {
                        const size_t pos = ids[token * pitch + j + r];
                        value = values[pos * stride + c];
                    });
            } else {
                const auto v = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::no>(values + stride * j);
                mx::joint_matrix_load(sg, b, v, packed ? 2 * stride : stride);
            }
#pragma unroll
            for (Index part = 0; part < 2; ++part) {
                const auto p = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::no>(prob + part * full + j);
                mx::joint_matrix_load(sg, a, p, 2 * full);
                mx::joint_matrix_mad(sg, acc, a, b, acc);
            }
        }
        auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                           sycl::access::decorated::no>(work + (token * heads + h) * dim + col);
        mx::joint_matrix_store(sg, acc, dst, dim, mx::layout::row_major);
    });
}

} // namespace tintero::intel
