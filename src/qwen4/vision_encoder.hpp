#pragma once

#include "vision_preproc.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

struct VisionEncodeResult {
    int tokens = 0;
    int nx = 0;
    int ny = 0;
    int width = 2048;
    std::vector<float> rows;  // [tokens][width]
    double ms = 0;
};

class VisionEncoder {
public:
    explicit VisionEncoder(const std::string& mmproj, int max_tokens = 0);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    int projection_dim() const;
    int max_tokens() const;
    size_t weight_bytes() const;
    size_t work_bytes() const;

    VisionEncodeResult encode_file(const std::string& path);
    void write_sve1(const std::string& path, const VisionEncodeResult& result) const;
    void warmup();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
