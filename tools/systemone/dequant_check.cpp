// Test hook: stream Tintero's dedequantized weights for every tensor in a
// GGUF, for scalar reference and SYCL device decode paths.  Not a production
// target; compile ad hoc with icpx -fsycl -DTINTERO_SYCL=1 -I src.
#include "sycl/projection.cpp"
#include "ik2/gguf_reader.hpp"
#include "sycl/intel_device.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace tintero::intel;

namespace {

constexpr size_t kChunkFloats = 4u << 20;

template <qwen4::Quant Q, bool packed>
void decode_k_values_kernel(sycl::queue& queue, const uint8_t* raw, float* out,
                            size_t rows, size_t width, size_t row_bytes) {
    const size_t blocks = width / 256;
    const size_t work = rows * blocks * 32;
    queue.parallel_for(sycl::range<1>(work), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const size_t lane = i % 32;
        const size_t blk = i / 32;
        const size_t block = blk % blocks;
        const size_t row = blk / blocks;
        const auto* p = raw + row * row_bytes + block * (Q == qwen4::QUANT_Q6_K ? 210 : 144);
        const auto w = k_values<Q, packed>(p, lane);
        float* dst = out + (row * blocks + block) * 256;
#pragma unroll
        for (size_t g = 0; g < 8; ++g) dst[g * 32 + lane] = w[g];
    });
}

void decode_q6_block_kernel(sycl::queue& queue, const uint8_t* raw, const float* pattern,
                            float* out, size_t rows, size_t width, size_t row_bytes) {
    const size_t blocks = width / 256;
    const size_t work = rows * blocks * 32;
    queue.parallel_for(sycl::range<1>(work), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const size_t lane = i % 32;
        const size_t blk = i / 32;
        const size_t block = blk % blocks;
        const size_t row = blk / blocks;
        const auto* p = raw + row * row_bytes + block * 210;
        Dots<8> sums;
        q6_block<8>(p, pattern, 256, lane, sums);
        float* dst = out + (row * blocks + block) * 256;
#pragma unroll
        for (size_t g = 0; g < 8; ++g) dst[g * 32 + lane] = sums.sums[g];
    });
}

template <typename T>
void write_all(const T& value) {
    if (std::fwrite(&value, sizeof(value), 1, stdout) != 1)
        throw std::runtime_error("stdout write failed");
}

void write_bytes(const void* p, size_t bytes) {
    if (bytes && std::fwrite(p, 1, bytes, stdout) != bytes)
        throw std::runtime_error("stdout write failed");
}

std::vector<float> scalar_decode(const uint8_t* raw, size_t rows, size_t width,
                                 size_t row_bytes, uint32_t type) {
    std::vector<float> out(rows * width);
    if (type == qwen4::QUANT_F32) {
        for (size_t r = 0; r < rows; ++r)
            std::memcpy(out.data() + r * width, raw + r * row_bytes, width * sizeof(float));
        return out;
    }
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto Q = decltype(format)::value;
        for (size_t r = 0; r < rows; ++r) {
            const auto* p = raw + r * row_bytes;
            for (size_t i = 0; i < width; ++i)
                out[r * width + i] = qwen4::unpack<Q>(p, int(i));
        }
    });
    return out;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [TYPE]\n", argv[0]);
        return 2;
    }
    const std::string only = argc == 3 ? argv[2] : std::string();
    std::setvbuf(stdout, nullptr, _IOFBF, 1u << 20);
    strata::GgufFile file(argv[1]);
    sycl::queue queue = make_queue(false);
    DeviceBuffer<float> pattern_dev(queue, 8 * 256);
    {
        std::vector<float> pattern(8 * 256, 0.0f);
        for (size_t t = 0; t < 8; ++t)
            for (size_t g = 0; g < 8; ++g)
                for (size_t lane = 0; lane < 32; ++lane)
                    pattern[t * 256 + g * 32 + lane] = (t == g) ? 1.0f : 0.0f;
        queue.memcpy(pattern_dev.data(), pattern.data(), pattern.size() * sizeof(float)).wait_and_throw();
    }
    const auto tensors = file.tensors();
    for (const auto& t : tensors) {
        if (t.type != qwen4::QUANT_F32 && t.type != qwen4::QUANT_Q4_K && t.type != qwen4::QUANT_Q6_K)
            continue;
        if (!only.empty() && only != t.type_name()) continue;
        if (t.type == qwen4::QUANT_F32) {
            const size_t elements = t.elements();
            write_all<uint32_t>(uint32_t(t.name.size()));
            write_bytes(t.name.data(), t.name.size());
            write_all<uint32_t>(t.type);
            write_all<uint32_t>(1);
            write_all<uint32_t>(uint32_t(elements));
            write_all<uint32_t>(1);
            write_bytes(file.tensor_data(t), elements * sizeof(float));
            std::fflush(stdout);
            continue;
        }
        if (t.shape.size() != 2) continue;
        const size_t width = size_t(t.shape[0]);
        const size_t rows = size_t(t.shape[1]);
        if (width % 256 != 0) continue;
        const size_t row_bytes = t.type == qwen4::QUANT_F32 ? width * 4
                               : t.type == qwen4::QUANT_Q4_K ? width / 256 * 144
                               : width / 256 * 210;
        const uint8_t* raw = file.tensor_data(t);
        std::vector<std::string> modes;
        if (t.type == qwen4::QUANT_F32) modes = {"scalar"};
        else if (t.type == qwen4::QUANT_Q4_K) modes = {"scalar", "sycl_unpacked", "sycl_packed"};
        else modes = {"scalar", "sycl_kvalues", "sycl_q6block"};

        write_all<uint32_t>(uint32_t(t.name.size()));
        write_bytes(t.name.data(), t.name.size());
        write_all<uint32_t>(t.type);
        write_all<uint32_t>(uint32_t(rows));
        write_all<uint32_t>(uint32_t(width));
        write_all<uint32_t>(uint32_t(modes.size()));

        const size_t chunk_rows = std::min(rows, std::max<size_t>(1, kChunkFloats / width));
        std::fprintf(stderr, "tensor %s type=%s rows=%zu width=%zu modes=%zu\n",
                     t.name.c_str(), t.type_name(), rows, width, modes.size());
        for (size_t start = 0; start < rows; start += chunk_rows) {
            const size_t n = std::min(chunk_rows, rows - start);
            const size_t elems = n * width;
            const uint8_t* raw_chunk = raw + start * row_bytes;
            const auto scalar = scalar_decode(raw_chunk, n, width, row_bytes, t.type);
            write_bytes(scalar.data(), elems * sizeof(float));
            if (t.type == qwen4::QUANT_F32) continue;
            if (t.type == qwen4::QUANT_Q4_K) {
                DeviceBuffer<uint8_t> raw_dev(queue, n * row_bytes);
                DeviceBuffer<uint8_t> packed_dev(queue, n * row_bytes);
                DeviceBuffer<float> out_unpacked(queue, elems);
                DeviceBuffer<float> out_packed(queue, elems);
                queue.memcpy(raw_dev.data(), raw_chunk, n * row_bytes).wait_and_throw();
                queue.memcpy(packed_dev.data(), raw_chunk, n * row_bytes).wait_and_throw();
                pack_dense(queue, packed_dev, qwen4::QUANT_Q4_K);
                decode_k_values_kernel<qwen4::QUANT_Q4_K, false>(
                    queue, raw_dev.data(), out_unpacked.data(), n, width, row_bytes);
                decode_k_values_kernel<qwen4::QUANT_Q4_K, true>(
                    queue, packed_dev.data(), out_packed.data(), n, width, row_bytes);
                std::vector<float> host_unpacked(elems), host_packed(elems);
                queue.copy(out_unpacked.data(), host_unpacked.data(), elems);
                queue.copy(out_packed.data(), host_packed.data(), elems);
                queue.wait_and_throw();
                write_bytes(host_unpacked.data(), elems * sizeof(float));
                write_bytes(host_packed.data(), elems * sizeof(float));
            } else {
                DeviceBuffer<uint8_t> raw_dev(queue, n * row_bytes);
                DeviceBuffer<float> out_kv(queue, elems);
                DeviceBuffer<float> out_qb(queue, elems);
                queue.memcpy(raw_dev.data(), raw_chunk, n * row_bytes).wait_and_throw();
                decode_k_values_kernel<qwen4::QUANT_Q6_K, false>(
                    queue, raw_dev.data(), out_kv.data(), n, width, row_bytes);
                decode_q6_block_kernel(queue, raw_dev.data(), pattern_dev.data(),
                                       out_qb.data(), n, width, row_bytes);
                std::vector<float> host_kv(elems), host_qb(elems);
                queue.copy(out_kv.data(), host_kv.data(), elems);
                queue.copy(out_qb.data(), host_qb.data(), elems);
                queue.wait_and_throw();
                write_bytes(host_kv.data(), elems * sizeof(float));
                write_bytes(host_qb.data(), elems * sizeof(float));
            }
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "dequant_check: %s\n", e.what());
    return 1;
}
