#include "../src/qwen4/vision.hpp"

#include <iostream>
#include <limits>
#include <sstream>

namespace {
constexpr int start = 248053, end = 248054, pad = 248056;

std::string record(int nx, int ny, std::vector<float> rows) {
    std::array<int32_t, 5> header{0x31455653, nx * ny, nx, ny, 1};
    std::string bytes(reinterpret_cast<const char*>(header.data()), sizeof(header));
    bytes.append(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(float));
    return bytes;
}

qwen4::VisionPrompt parse(const std::string& bytes, const std::vector<int>& ids) {
    std::istringstream input(bytes);
    return qwen4::read_images(input, ids, 2, 1);
}
}

int main() {
    const auto first = record(3, 2, {1, 2, 3, 4, 5, 6});
    const auto second = record(1, 2, {7, 8});
    const std::vector<int> ids{7, start, pad, pad, pad, pad, pad, pad, end, start, pad, pad, end};
    const auto prompt = parse(first + second, ids);
    const std::vector<std::array<int, 3>> expected{
        {0,0,0}, {1,1,1}, {2,2,2}, {2,2,3}, {2,2,4}, {2,3,2}, {2,3,3}, {2,3,4},
        {5,5,5}, {6,6,6}, {7,7,7}, {7,8,7}, {9,9,9}, {10,10,10}, {11,11,11}
    };
    if (prompt.positions != expected || prompt.images.size() != 2 || prompt.images[0].first != 2 ||
        prompt.images[1].first != 10 || prompt.images[1].values != std::vector<float>{7, 8}) return 1;

    const auto nan = record(1, 2, {7, std::numeric_limits<float>::quiet_NaN()});
    const auto invalid = {first, first + second.substr(0, second.size()-1), first + nan,
                          first + second + second, second + first};
    for (const auto& data : invalid) {
        try {
            parse(data, ids);
            std::cerr << "accepted invalid image record\n";
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    for (size_t boundary : {1, 8, 9, 12}) {
        auto wrong = ids;
        wrong[boundary] = 4;
        try {
            parse(first + second, wrong);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    return 0;
}
