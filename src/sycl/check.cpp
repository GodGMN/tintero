#include "projection.hpp"
#include "ik2/gguf_reader.hpp"
#include "qwen4/weights.hpp"
#include <bit>
#include <cmath>
#include <iostream>
#include <string_view>

namespace {

sycl::device select_device(bool cpu) {
    if (cpu) return sycl::device(sycl::cpu_selector_v);
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_info<sycl::info::device::vendor_id>() == 0x8086) return d;
    }
    throw std::runtime_error("No Intel GPU visible to SYCL. Check sycl-ls or use --cpu for validation.");
}

float half_value(const uint8_t* p) {
    return static_cast<float>(std::bit_cast<sycl::half>(uint16_t(p[0] | p[1] << 8)));
}

// Scalar host reference. Expand the eight scale/min pairs before reading the nibbles.
double reference(uint32_t type, const uint8_t* p, const std::vector<float>& x) {
    double sum = 0;
    if (type == qwen4::QUANT_Q8_0) {
        for (size_t i = 0; i < x.size(); i += 32, p += 34)
            for (int j = 0; j < 32; ++j)
                sum += double(half_value(p)) * int8_t(p[2+j]) * x[i+j];
        return sum;
    }
    for (size_t i = 0; i < x.size(); i += 256, p += 144) {
        double d[8], m[8];
        for (int j = 0; j < 4; ++j) {
            d[j] = half_value(p) * (p[4+j] % 64);
            m[j] = half_value(p+2) * (p[8+j] % 64);
            d[j+4] = half_value(p) * (p[12+j] % 16 + 16 * (p[4+j] / 64));
            m[j+4] = half_value(p+2) * (p[12+j] / 16 + 16 * (p[8+j] / 64));
        }
        for (int j = 0; j < 128; ++j) {
            const int g = 2 * (j / 32);
            const size_t k = i + g * 32 + j % 32;
            sum += (d[g] * (p[16+j] % 16) - m[g]) * x[k];
            sum += (d[g+1] * (p[16+j] / 16) - m[g+1]) * x[k+32];
        }
    }
    return sum;
}

void check(sycl::queue& queue, uint32_t type, size_t width, size_t rows,
           const uint8_t* data, size_t stride) {
    std::vector<float> x(width);
    for (size_t i = 0; i < width; ++i) x[i] = std::sin(float(i+1) * 0.37f);
    sycl::buffer<uint8_t> weights(data, sycl::range<1>(rows * stride));
    sycl::buffer<float> input(static_cast<const float*>(x.data()), sycl::range<1>(width));
    sycl::buffer<float> result{sycl::range<1>(rows)};
    tintero::intel::project(queue, type, width, weights, input, result).wait_and_throw();
    sycl::host_accessor actual(result, sycl::read_only);
    double max_error = 0;
    for (size_t r = 0; r < rows; ++r) {
        const double expected = reference(type, data + r * stride, x);
        const double error = std::abs(actual[r] - expected);
        if (!std::isfinite(error) || error > 1e-4 * (1 + std::abs(expected)))
            throw std::runtime_error("Projection mismatch at row " + std::to_string(r) +
                ": got " + std::to_string(actual[r]) + ", expected " + std::to_string(expected));
        max_error = std::max(max_error, error);
    }
    std::cout << strata::ggml_type_name(type) << " " << rows << "x" << width
              << " max_abs_error=" << max_error << " PASS\n";
}

void fixture(sycl::queue& queue, uint32_t type) {
    int elems, bytes;
    if (!strata::block_geometry(type, elems, bytes)) throw std::logic_error("Unknown block");
    constexpr size_t rows = 37, blocks = 3;
    std::vector<uint8_t> data(rows * blocks * bytes);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 83 + i / 13);
    for (size_t b = 0; b < rows * blocks; ++b) {
        auto* p = data.data() + b * bytes;
        p[0] = 17;
        p[1] = b % 3 == 0 ? 0x00 : (b % 3 == 1 ? 0x9c : 0x1b);
        if (type == qwen4::QUANT_Q4_K) {
            p[2] = 51;
            p[3] = 0x24;
        }
    }
    check(queue, type, blocks * elems, rows, data.data(), blocks * bytes);
}

void check_file(sycl::queue& queue, const char* path, const char* name) {
    strata::GgufFile file(path);
    const auto* t = file.find(name);
    if (!t || t->shape.size() != 2 || !t->shape[0] || !t->shape[1] ||
        (t->type != qwen4::QUANT_Q8_0 && t->type != qwen4::QUANT_Q4_K))
        throw std::invalid_argument("Expected a named 2D Q8_0 or Q4_K tensor");
    int elems, bytes;
    if (!strata::block_geometry(t->type, elems, bytes) || t->shape[0] % elems ||
        t->shape[0] > (1u << 20))
        throw std::invalid_argument("Invalid or oversized projection width");
    const size_t stride = t->shape[0] / elems * bytes;
    const auto available = file.file_size() - file.data_start();
    if (t->offset > available || t->shape[1] > (available - t->offset) / stride)
        throw std::invalid_argument("Tensor extends past end of GGUF");
    check(queue, t->type, t->shape[0], std::min<uint64_t>(64, t->shape[1]), file.tensor_data(*t), stride);
}

} // namespace

int main(int argc, char** argv) try {
    const bool cpu = argc > 1 && std::string_view(argv[1]) == "--cpu";
    const int first = cpu ? 2 : 1;
    if (argc != first && argc != first + 2)
        throw std::invalid_argument("Usage: tintero-sycl-check [--cpu] [model.gguf tensor_name]");
    const auto device = select_device(cpu);
    std::cout << (cpu ? "CPU " : "Intel GPU ") << device.get_info<sycl::info::device::name>()
              << " memory_bytes=" << device.get_info<sycl::info::device::global_mem_size>() << '\n';
    sycl::queue queue(device, [](sycl::exception_list errors) {
        for (auto e : errors) std::rethrow_exception(e);
    });
    if (argc == first) {
        fixture(queue, qwen4::QUANT_Q8_0);
        fixture(queue, qwen4::QUANT_Q4_K);
    } else {
        check_file(queue, argv[first], argv[first+1]);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SYCL check failed: " << e.what() << '\n';
    return 1;
}
