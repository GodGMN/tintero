#include "projection.hpp"
#include "qwen4/weights.hpp"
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
sycl::event launch(sycl::queue& queue, size_t width, sycl::buffer<uint8_t>& weights,
                   sycl::buffer<float>& input, sycl::buffer<float>& output) {
    constexpr size_t block = q4 ? 256 : 32;
    constexpr size_t bytes = q4 ? 144 : 34;
    constexpr size_t lanes = 32;
    const size_t rows = output.size();
    if (!rows || !width || width % block || input.size() != width ||
        weights.size() % rows || weights.size() / rows % bytes ||
        weights.size() / rows / bytes != width / block || input == output)
        throw std::invalid_argument("Invalid SYCL projection dimensions or aliased buffers");

    return queue.submit([&](sycl::handler& h) {
        sycl::accessor w(weights, h, sycl::read_only);
        sycl::accessor x(input, h, sycl::read_only);
        sycl::accessor y(output, h, sycl::write_only, sycl::no_init);
        h.parallel_for(sycl::nd_range<1>(rows * lanes, lanes), [=](sycl::nd_item<1> item) {
            const size_t row = item.get_group(0);
            const size_t lane = item.get_local_id(0);
            const auto* data = w.get_multi_ptr<sycl::access::decorated::no>().get();
            float sum = 0;
            for (size_t b = 0; b < width / block; ++b) {
                const auto* p = data + (row * (width / block) + b) * bytes;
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
            const float dot = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            if (lane == 0) y[row] = dot;
        });
    });
}

} // namespace

sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    sycl::buffer<uint8_t>& weights, sycl::buffer<float>& input,
                    sycl::buffer<float>& output) {
    switch (type) {
    case qwen4::QUANT_Q8_0: return launch<false>(queue, width, weights, input, output);
    case qwen4::QUANT_Q4_K: return launch<true>(queue, width, weights, input, output);
    default: throw std::invalid_argument("Expected Q8_0 or Q4_K weights");
    }
}

} // namespace tintero::intel
