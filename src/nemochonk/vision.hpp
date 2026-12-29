#pragma once

#include "model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <istream>
#include <string>
#include <span>
#include <stdexcept>
#include <vector>

namespace nemo {

struct ImageRows {
    size_t first;
    std::vector<float> values;
};

// Pixtral's projector already interleaves learned row breaks. Only IMG_END
// comes from the language model. Each projected vector occupies one position.
inline std::vector<ImageRows> read_images(std::istream& in, std::span<const int> ids) {
    constexpr int image = 10, end = 13;
    std::vector<ImageRows> result;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image) continue;
        std::array<int32_t, 5> h{};
        if (!in.read(reinterpret_cast<char*>(h.data()), sizeof(h)) || h[0] != 0x31455653 ||
            h[1] <= 0 || h[2] != h[1] || h[3] != 1 || h[4] != width)
            throw std::invalid_argument("invalid Pixtral SVE1 header");
        const size_t count = h[1];
        if (count >= ids.size() - i || ids[i + count] != end ||
            !std::all_of(ids.begin()+i, ids.begin()+i+count, [](int id) { return id == image; }))
            throw std::invalid_argument("Pixtral image length does not match prompt");
        auto& rows = result.emplace_back(ImageRows{i, std::vector<float>(count * width)}).values;
        if (!in.read(reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(float)) ||
            !std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("invalid Pixtral image embeddings");
        i += count;
    }
    if (result.empty() || in.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("Pixtral image count does not match prompt");
    return result;
}

inline std::vector<ImageRows> load_images(const std::string& path, std::span<const int> ids) {
    if (path.empty()) return {};
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::invalid_argument("cannot read Pixtral embeddings");
    return read_images(input, ids);
}

// GENI puts the unquoted filename between the sampling options and the ID list.
inline std::string image_path(std::istream& in, std::string& word) {
    std::string tail;
    std::getline(in, tail);
    const auto split = tail.find_last_of(" \t");
    if (split == std::string::npos) throw std::invalid_argument("missing Pixtral prompt");
    std::string path = word + tail.substr(0, split);
    word = tail.substr(split+1);
    return path;
}

} // namespace nemo
