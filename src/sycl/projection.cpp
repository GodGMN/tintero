#include "projection.hpp"
#include "qwen4/weight_codec.hpp"
#include "ik2/gguf_reader.hpp"
#include <stdexcept>

namespace tintero::intel {
namespace {

// Decode binary16 scales without requiring native half arithmetic on the test CPU.
float scale(const uint8_t* p) {
    const unsigned bits = p[0] | (p[1] << 8);
    const unsigned exp = (bits >> 10) & 31;
    const unsigned frac = bits & 1023;
    const float value = exp == 0 ? float(frac) * 0x1p-24f
        : sycl::bit_cast<float>(((exp == 31 ? 255u : exp + 112) << 23) | (frac << 13));
    return bits & 0x8000 ? -value : value;
}

template<bool q4>
float block_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    constexpr size_t block = q4 ? 256 : 32;
    constexpr size_t bytes = q4 ? 144 : 34;
    float sum = 0;
    for (size_t b = 0; b < width / block; ++b) {
        const auto* p = data + b * bytes;
        const float d = scale(p);
        if constexpr (!q4) {
            sum += d * static_cast<int8_t>(p[2 + lane]) * x[b * block + lane];
        } else {
            const float m = scale(p + 2);
            const auto* s = p + 4;
            for (int g = 0; g < 8; ++g) {
                // Q4_K stores the high two bits of groups 4..7 in groups 0..3.
                const int a = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
                const int z = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
                const int q = (p[16 + (g / 2) * 32 + lane] >> (4 * (g % 2))) & 15;
                sum += (d * a * q - m * z) * x[b * block + g * 32 + lane];
            }
        }
    }
    return sum;
}

} // namespace

sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    DeviceBuffer<float>& output, size_t rows, Routes routes) {
    int block, bytes;
    if (!strata::block_geometry(type, block, bytes) || !rows || rows > INT32_MAX ||
        !width || width > INT32_MAX || width % block ||
        !routes.count || routes.count > routes.ids.size() ||
        input.size() < width * (routes.separate_inputs ? routes.count : 1) ||
        output.size() < rows * routes.count || input.data() == output.data())
        throw std::invalid_argument("Invalid SYCL matrix format or dimensions");
    const size_t stride = width / block * bytes;
    if (weights.size() % stride || (weights.size() / stride) % rows)
        throw std::invalid_argument("Invalid SYCL matrix length");
    const size_t matrices = weights.size() / stride / rows;
    for (size_t i = 0; i < routes.count; ++i)
        if (routes.ids[i] < 0 || size_t(routes.ids[i]) >= matrices)
            throw std::invalid_argument("Invalid SYCL expert index");
    const auto* data = weights.data();
    const float* inputs = input.data();
    float* y = output.data();
    sycl::event done;
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto quant = decltype(format)::value;
        constexpr size_t lanes = 32;
        done = queue.parallel_for(sycl::nd_range<2>({rows * lanes, routes.count}, {lanes, 1}),
                                  [=](sycl::nd_item<2> item) {
            const size_t row = item.get_group(0);
            const size_t lane = item.get_local_id(0);
            const size_t slot = item.get_group(1);
            const auto* p = data + (size_t(routes.ids[slot]) * rows + row) * stride;
            const auto* x = inputs + (routes.separate_inputs ? slot * width : 0);
            float sum = 0;
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q8_0) {
                sum = block_dot<quant == qwen4::QUANT_Q4_K>(p, x, width, lane);
            } else {
                for (size_t i = lane; i < width; i += lanes)
                    sum += qwen4::unpack<quant>(p, int(i)) * x[i];
            }
            const float dot = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            if (lane == 0) y[slot * rows + row] = dot;
        });
    });
    return done;
}

} // namespace tintero::intel
