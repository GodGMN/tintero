#include "../src/nemochonk/vision.hpp"

#include <limits>
#include <sstream>

using namespace nemo;

std::string record(int n, int dim = width, float value = 0.5f) {
    std::array<int32_t, 5> header{0x31455653, n, n, 1, dim};
    std::string bytes(reinterpret_cast<const char*>(header.data()), sizeof(header));
    std::vector<float> rows(n*dim, value);
    bytes.append(reinterpret_cast<const char*>(rows.data()), rows.size()*sizeof(float));
    return bytes;
}

int main() {
    const std::vector<int> ids{1, 10, 10, 13, 42, 10, 13};
    const auto data = record(2) + record(1, width, -1.f);
    std::istringstream input(data);
    auto images = read_images(input, ids);
    if (images.size() != 2 || images[0].first != 1 || images[0].values.size() != 2*width ||
        images[1].first != 5 || images[1].values.back() != -1.f) return 1;
    auto rejects = [](std::string data, const std::vector<int>& prompt) {
        std::istringstream in(data);
        try { read_images(in, prompt); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    if (!rejects(data + record(1), ids) || !rejects(data.substr(0, data.size()-1), ids) ||
        !rejects(record(1), ids) || !rejects(record(2, 2048), ids) ||
        !rejects(record(2, width, std::numeric_limits<float>::infinity()), {10,10,13}) ||
        !rejects(record(1), {10,12}) || !rejects(record(2), {10,42,13}) ||
        !rejects(record(1), {1,2}) || !rejects("", {10,13})) return 1;
}
