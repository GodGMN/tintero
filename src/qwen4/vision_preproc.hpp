#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct VisionImage {
    int width = 0;
    int height = 0;
    std::vector<float> chw;  // planar RGB, already normalized
};

struct VisionPrepConfig {
    int patch_size = 16;
    int merge = 2;
    int min_tokens = 8;
    int max_tokens = 4096;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

// Qwen3-VL still-image size: nearest multiple of patch*merge, then clamp to the
// token budget. Matches llama.cpp mtmd dyn_size with round-half-even.
void vision_target_size(int width, int height, const VisionPrepConfig& cfg, int& out_w, int& out_h);

// Decode a still image, resize with the Pillow bicubic kernel, convert to planar
// RGB and apply (x/255 - mean) / std.
VisionImage vision_preprocess_file(const std::string& path, const VisionPrepConfig& cfg);

}  // namespace qwen4
