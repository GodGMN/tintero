#include "../src/qwen4/block_projection.hpp"

#include <cstdio>
#include <limits>
#include <numeric>

int main(int argc, char** argv) {
    if (argc != 2) throw std::invalid_argument("pass a path for the temporary fixture");
    const char* path = argv[1];
    using qwen4::BlockProjection;
    constexpr int width = BlockProjection::width, layers = 3;
    std::vector<float> fixture(layers * BlockProjection::rank * width);
    for (int layer = 0; layer < layers; ++layer) {
        float* u0 = fixture.data() + layer * BlockProjection::rank * width;
        float* u1 = u0 + width;
        u0[layer] = 3;
        u0[layer + 64] = 4;
        u1[layer] = 6;
        u1[layer + 64] = 8;
        u1[layer + 128] = 2;
    }

    auto write = [&](size_t count) {
        std::ofstream file(path, std::ios::binary);
        if (!file.write(reinterpret_cast<const char*>(fixture.data()), count * sizeof(float)))
            throw std::runtime_error("could not write fixture");
    };
    auto reject = [&](int model_width, std::string_view range, std::string_view scale) {
        try {
            BlockProjection::load(path, model_width, layers, range, scale);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid projection fixture was accepted");
    };
    write(fixture.size());
    const auto loaded = BlockProjection::load(path, width, layers, "1:3", "1.55");
    if (loaded.first_layer != 1 || loaded.end_layer != 3 || loaded.scale != 1.55f)
        throw std::runtime_error("projection settings were lost");
    for (int layer = 0; layer < layers; ++layer) {
        const float* u0 = loaded.directions.data() + layer * BlockProjection::rank * width;
        const float* u1 = u0 + width;
        if (std::abs(std::inner_product(u0, u0 + width, u0, 0.0) - 1) > 1e-6 ||
            std::abs(std::inner_product(u1, u1 + width, u1, 0.0) - 1) > 1e-6 ||
            std::abs(std::inner_product(u0, u0 + width, u1, 0.0)) > 1e-6 ||
            std::abs(u0[layer] - 0.6f) > 1e-6f || std::abs(u1[layer + 128] - 1.0f) > 1e-6f)
            throw std::runtime_error("layer directions were not orthonormalized");
    }
    reject(256, "1:3", "1.55");
    reject(width, "1:4", "1.55");
    reject(width, "1:1", "1.55");
    reject(width, "1:3x", "1.55");
    reject(width, "1:3", "nan");
    reject(width, "1:3", "0");
    write(fixture.size() - 1);
    reject(width, "1:3", "1.55");
    fixture.push_back(0);
    write(fixture.size());
    reject(width, "1:3", "1.55");
    fixture.pop_back();
    fixture[width + 128] = 0;
    write(fixture.size());
    reject(width, "1:3", "1.55");
    fixture[width + 128] = 2;
    fixture[width + 129] = std::numeric_limits<float>::infinity();
    write(fixture.size());
    reject(width, "1:3", "1.55");
    std::remove(path);
    reject(width, "1:3", "1.55");
    if (std::ifstream bundled("tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32", std::ios::binary); bundled) {
        bundled.close();
        const auto ship = BlockProjection::load(
            "tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32", width, 40, "8:36", "1.55");
        if (ship.first_layer != 8 || ship.end_layer != 36 || std::abs(ship.scale - 1.55f) > 1e-6f)
            throw std::runtime_error("bundled Qwen4 direction metadata mismatch");
        for (int layer = 0; layer < 40; ++layer) {
            const float* u0 = ship.directions.data() + size_t(layer) * BlockProjection::rank * width;
            const float* u1 = u0 + width;
            if (std::abs(std::inner_product(u0, u0 + width, u0, 0.0) - 1) > 1e-5 ||
                std::abs(std::inner_product(u1, u1 + width, u1, 0.0) - 1) > 1e-5 ||
                std::abs(std::inner_product(u0, u0 + width, u1, 0.0)) > 1e-5)
                throw std::runtime_error("bundled Qwen4 direction layer is not orthonormal");
        }
    }
    std::puts("layer directions, Gram-Schmidt and invalid fixtures passed");
}
