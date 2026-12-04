#include "weights.hpp"
#include "../ik2/gguf_reader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace qwen4 {
namespace {

// GGUF types used by the Q4_K_M release. The PLE lookup table uses Q5_0.
enum Quant : uint32_t { F32 = 0, F16 = 1, Q5_0 = 6, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30 };

__host__ __device__ float half_at(const uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] | p[1] << 8)));
}

template <Quant type>
__host__ __device__ float unpack(const uint8_t* row, int i) {
    if constexpr (type == F32) {
        float value;
        memcpy(&value, row + size_t(i) * sizeof(float), sizeof(value));
        return value;
    } else if constexpr (type == F16) {
        return half_at(row + size_t(i) * 2);
    } else if constexpr (type == BF16) {
        const auto* p = row + size_t(i) * 2;
        uint32_t bits = uint32_t(p[0] | p[1] << 8) << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        return value;
    } else if constexpr (type == Q8_0) {
        const auto* block = row + size_t(i / 32) * 34;
        return half_at(block) * static_cast<int8_t>(block[2 + i % 32]);
    } else if constexpr (type == Q5_0) {
        const auto* block = row + size_t(i / 32) * 22;
        const int j = i % 32;
        const int low = block[6 + j % 16] >> (4 * (j / 16)) & 15;
        const int high = block[2 + j / 8] >> (j % 8) & 1;
        return half_at(block) * ((low | high << 4) - 16);
    } else if constexpr (type == Q4_K || type == Q5_K) {
        constexpr int block_bytes = type == Q4_K ? 144 : 176;
        constexpr int quant_offset = type == Q4_K ? 16 : 48;
        const auto* block = row + size_t(i / 256) * block_bytes;
        const auto* scales = block + 4;
        const int group = i % 256 / 32;
        const int lane = i % 32;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        int q = block[quant_offset + 32 * (group / 2) + lane] >> (4 * (group % 2)) & 15;
        if constexpr (type == Q5_K) q |= ((block[16 + lane] >> group) & 1) << 4;
        return half_at(block) * scale * q - half_at(block + 2) * minimum;
    } else {
        static_assert(type == Q6_K);
        const auto* block = row + size_t(i / 256) * 210;
        const int group = i % 256 / 32;
        const int lane = i % 32;
        const int packed = block[64 * (group / 4) + 32 * (group % 2) + lane];
        const int low = (packed >> (4 * (group % 4 / 2))) & 15;
        const int high = (block[128 + 32 * (group / 4) + lane] >> (2 * (group % 4))) & 3;
        const auto scale = static_cast<int8_t>(block[192 + 2 * group + lane / 16]);
        return half_at(block + 208) * scale * ((low | high << 4) - 32);
    }
}

template <Quant type>
__global__ void matvec(const uint8_t* weights, size_t row_bytes, const float* x, float* y,
                       int columns, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const auto* data = weights + size_t(row) * row_bytes;
    float sum = 0;
    for (int i = threadIdx.x; i < columns; i += 32) {
        sum = fmaf(unpack<type>(data, i), x[i], sum);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (!threadIdx.x) y[row] = sum;
}

template <Quant type> struct Format { static constexpr Quant value = type; };

template <typename F> void dispatch(uint32_t type, F&& f) {
    switch (type) {
        case F32: return f(Format<F32>{});
        case F16: return f(Format<F16>{});
        case BF16: return f(Format<BF16>{});
        case Q5_0: return f(Format<Q5_0>{});
        case Q8_0: return f(Format<Q8_0>{});
        case Q4_K: return f(Format<Q4_K>{});
        case Q5_K: return f(Format<Q5_K>{});
        case Q6_K: return f(Format<Q6_K>{});
        default: throw std::runtime_error("Qwen4: unsupported GGUF weight type " + std::to_string(type));
    }
}

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4: ") + op + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); }
    void reserve(size_t n) {
        if (n <= size_) return;
        if (data) {
            check(cudaFree(data), "free workspace");
            data = nullptr;
            size_ = 0;
        }
        check(cudaMalloc(&data, n), "allocate GPU weights or workspace");
        size_ = n;
    }
    void* data = nullptr;
private:
    size_t size_ = 0;
};

size_t product(size_t a, uint64_t b, const std::string& name) {
    if (b == 0 || a > std::numeric_limits<size_t>::max() / b) {
        throw std::runtime_error("Qwen4: invalid tensor dimensions for " + name);
    }
    return a * b;
}

struct Tensor {
    const strata::TensorInfo* info;
    const uint8_t* data;
    int width;
    size_t rows;
    size_t row_bytes;
};

int64_t as_integer(const strata::MetaValue& v, const std::string& key) {
    using M = strata::MetaType;
    if (!v.is_num() || v.type == M::F32 || v.type == M::F64 ||
        (v.type == M::U64 && v.u > uint64_t(INT64_MAX))) {
        throw std::runtime_error("Qwen4: expected integer metadata for " + key);
    }
    return static_cast<int64_t>(v.u);
}

void unpack_rows(const Tensor& t, size_t start, size_t count, Vec& values) {
    const auto* data = t.data + start * t.row_bytes;
    if (t.info->type == F32) {
        std::memcpy(values.data(), data, values.size() * sizeof(float));
        return;
    }
    dispatch(t.info->type, [&](auto format) {
        for (size_t r = 0; r < count; ++r) {
            for (int i = 0; i < t.width; ++i) {
                values[r * t.width + i] = unpack<decltype(format)::value>(data + r * t.row_bytes, i);
            }
        }
    });
}

} // namespace

struct Weights::Impl {
    explicit Impl(const std::string& path) : file(path) {
        const auto* arch = file.get("general.architecture");
        if (!arch || arch->s != "qwen4exp") throw std::runtime_error("Qwen4: expected qwen4exp GGUF");
        cudaFuncAttributes attributes{};
        check(cudaFuncGetAttributes(&attributes, matvec<F32>), "load native CUDA kernel for this GPU");
        for (const auto& t : file.tensors()) {
            int block_elems = 0, block_bytes = 0;
            if (!strata::block_geometry(t.type, block_elems, block_bytes)) {
                throw std::runtime_error("Qwen4: unsupported type for " + t.name + ": " + t.type_name());
            }
            const auto width = t.shape.front();
            if (!width || width > uint64_t(INT32_MAX) || width % block_elems != 0) {
                throw std::runtime_error("Qwen4: invalid row width for " + t.name);
            }
            const auto row_bytes = product(width / block_elems, block_bytes, t.name);
            size_t rows = 1;
            for (size_t i = 1; i < t.shape.size(); ++i) rows = product(rows, t.shape[i], t.name);
            const auto bytes = product(row_bytes, rows, t.name);
            const size_t available = file.file_size() - file.data_start();
            if (t.offset > available || bytes > available - t.offset) {
                throw std::runtime_error("Qwen4: tensor extends past end of GGUF: " + t.name);
            }
            tensors.emplace(t.name, Tensor{&t, file.tensor_data(t), static_cast<int>(width), rows, row_bytes});
        }
    }

    const Tensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Qwen4: missing tensor " + name);
        return it->second;
    }
    const strata::MetaValue& metadata(const std::string& key) const {
        const auto* value = file.get(key);
        if (!value) throw std::runtime_error("Qwen4: missing metadata " + key);
        return *value;
    }

    const uint8_t* on_device(const Tensor& t, const uint8_t* host, size_t bytes, bool dense) {
        if (!initialized) {
            size_t free, total;
            check(cudaMemGetInfo(&free, &total), "query available GPU memory");
            // Leave room for the staging buffer and the rest of the model state.
            cache_left = std::min<size_t>(free / 2, size_t(4) << 30);
            initialized = true;
        }
        const auto found = dense_buffers.find(t.info);
        if (found != dense_buffers.end()) return static_cast<const uint8_t*>(found->second->data);
        DeviceBuffer* dest = &staging;
        if (dense && bytes <= cache_left) {
            auto buffer = std::make_unique<DeviceBuffer>();
            buffer->reserve(bytes);
            check(cudaMemcpy(buffer->data, host, bytes, cudaMemcpyHostToDevice), "cache dense matrix");
            dest = buffer.get();
            dense_buffers.emplace(t.info, std::move(buffer));
            cache_left -= bytes;
        } else {
            dest->reserve(bytes);
            check(cudaMemcpy(dest->data, host, bytes, cudaMemcpyHostToDevice), "stage matrix");
        }
        return static_cast<const uint8_t*>(dest->data);
    }

    strata::GgufFile file;
    std::unordered_map<std::string, Tensor> tensors;
    std::unordered_map<const strata::TensorInfo*, std::unique_ptr<DeviceBuffer>> dense_buffers;
    DeviceBuffer staging, input, output;
    bool initialized = false;
    size_t cache_left = 0;
};

Weights::Weights(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
Weights::~Weights() = default;

bool Weights::has(const std::string& name) const {
    return impl_->tensors.count(name) != 0 || impl_->file.get(name) != nullptr;
}

std::vector<int64_t> Weights::dims(const std::string& name) const {
    const auto& shape = impl_->get(name).info->shape;
    return {shape.begin(), shape.end()};
}

int64_t Weights::integer(const std::string& key) const {
    return as_integer(impl_->metadata(key), key);
}

float Weights::number(const std::string& key) const {
    const auto& value = impl_->metadata(key);
    if (!value.is_num()) throw std::runtime_error("Qwen4: expected number for " + key);
    if (value.type == strata::MetaType::F32 || value.type == strata::MetaType::F64) return value.f;
    return static_cast<float>(as_integer(value, key));
}

std::vector<int64_t> Weights::integers(const std::string& key) const {
    const auto& meta = impl_->metadata(key);
    if (meta.type != strata::MetaType::ARRAY) throw std::runtime_error("Qwen4: expected array for " + key);
    strata::MetaValue full;
    const auto* array = &meta;
    if (meta.items.size() != meta.count) {
        impl_->file.get_full(key, full);
        array = &full;
    }
    std::vector<int64_t> out;
    out.reserve(array->items.size());
    for (const auto& item : array->items) out.push_back(as_integer(item, key));
    return out;
}

Vec Weights::row(const std::string& name, int64_t index) {
    const auto& t = impl_->get(name);
    if (index < 0 || uint64_t(index) >= t.rows) throw std::out_of_range("Qwen4: row outside " + name);
    Vec result(t.width);
    unpack_rows(t, index, 1, result);
    return result;
}

Vec Weights::tensor(const std::string& name) {
    const auto& t = impl_->get(name);
    const auto elements = product(t.width, t.rows, name);
    // Full host reads are for normalization, convolution and bias. Embeddings,
    // projections and experts have slice and matvec accessors.
    if (elements > 16 * 1024 * 1024) throw std::runtime_error("Qwen4: host tensor too large: " + name);
    Vec result(elements);
    unpack_rows(t, 0, t.rows, result);
    return result;
}

Vec Weights::mul(const std::string& name, const Vec& x, int expert) {
    const auto& t = impl_->get(name);
    const auto& shape = t.info->shape;
    if (x.size() != size_t(t.width)) throw std::runtime_error("Qwen4: input width mismatch for " + name);
    if ((expert == -1 && shape.size() > 2) ||
        (expert != -1 && (expert < 0 || shape.size() != 3 || uint64_t(expert) >= shape[2]))) {
        throw std::runtime_error("Qwen4: invalid expert selection for " + name);
    }
    const auto rows = shape.size() > 1 ? shape[1] : 1;
    if (rows > uint64_t(INT32_MAX)) throw std::runtime_error("Qwen4: too many output rows for " + name);
    const size_t bytes = rows * t.row_bytes;
    const auto* host = t.data + (expert < 0 ? 0 : size_t(expert) * bytes);
    const auto* device = impl_->on_device(t, host, bytes, expert == -1);
    Vec result(rows);
    impl_->input.reserve(x.size() * sizeof(float));
    impl_->output.reserve(rows * sizeof(float));
    auto* dx = static_cast<float*>(impl_->input.data);
    auto* dy = static_cast<float*>(impl_->output.data);
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy matvec input");
    dispatch(t.info->type, [&](auto format) {
        matvec<decltype(format)::value><<<(rows + 3) / 4, dim3(32, 4)>>>(
            device, t.row_bytes, dx, dy, t.width, static_cast<int>(rows));
    });
    check(cudaGetLastError(), "launch matvec");
    check(cudaMemcpy(result.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost), "read matvec output");
    return result;
}

} // namespace qwen4
