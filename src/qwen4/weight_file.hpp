#pragma once

#include "weight_codec.hpp"
#include "../ik2/gguf_reader.hpp"
#include <limits>
#include <regex>

namespace qwen4 {
namespace {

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
    int shape1;
    int shape2;
    size_t total_bytes;
    int file_idx = -1;
    uint64_t file_offset = 0;
    const uint8_t* gpu_data = nullptr;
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
    if (t.info->type == QUANT_F32) {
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

// Discover split GGUF paths when given *-00001-of-NNNNN.gguf or split.count > 1.
std::vector<std::string> resolve_shard_paths(const std::string& first_path, const strata::GgufFile& first_file) {
    std::vector<std::string> out;
    const auto* split_cnt = first_file.get("split.count");
    if (!split_cnt || !split_cnt->is_num() || split_cnt->u <= 1) {
        return out;
    }
    const int total = static_cast<int>(split_cnt->u);
    static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (!std::regex_match(first_path, m, split_re)) {
        throw std::runtime_error("Qwen4: split GGUF metadata present but filename does not match *-00001-of-NNNNN.gguf: " + first_path);
    }
    const std::string prefix = m[1].str();
    const int idx0 = std::stoi(m[2].str());
    const int of_n = std::stoi(m[3].str());
    if (idx0 != 1 || of_n != total) {
        throw std::runtime_error("Qwen4: pass the first shard (-00001-of-NNNNN.gguf) for split GGUF models");
    }
    for (int i = 2; i <= total; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
        out.push_back(prefix + buf);
    }
    return out;
}

} // namespace
} // namespace qwen4
