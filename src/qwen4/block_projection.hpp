#pragma once

#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace qwen4 {

struct BlockProjection {
    static constexpr int width = 2048;
    static constexpr int rank = 2;

    int first_layer = 0;
    int end_layer = 0;
    float scale = 0;
    std::vector<float> directions;

    static BlockProjection load(const char* path, int model_width, int layers,
                                std::string_view range, std::string_view strength) {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
                      std::numeric_limits<float>::is_iec559);
        if (model_width != width)
            throw std::invalid_argument("Qwen4 ablate: block projection requires a 2048-wide model");

        BlockProjection out;
        const auto sep = range.find(':');
        if (sep == range.npos || !parse_number(range.substr(0, sep), out.first_layer) ||
            !parse_number(range.substr(sep + 1), out.end_layer) ||
            out.first_layer < 0 || out.end_layer <= out.first_layer || out.end_layer > layers)
            throw std::invalid_argument("Qwen4 ablate: QWEN4_ABLATE_LAYERS must be a nonempty LO:HI within the model");
        if (!parse_number(strength, out.scale) || !std::isfinite(out.scale) || out.scale <= 0)
            throw std::invalid_argument("Qwen4 ablate: QWEN4_ABLATE_SCALE must be finite and positive");

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("Qwen4 ablate: cannot open QWEN4_ABLATE_VEC");
        const size_t count = size_t(layers) * rank * width;
        const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
        if (file.tellg() != bytes)
            throw std::invalid_argument("Qwen4 ablate: expected two float32 directions per model layer");
        file.seekg(0);
        out.directions.resize(count);
        if (!file.read(reinterpret_cast<char*>(out.directions.data()), bytes))
            throw std::invalid_argument("Qwen4 ablate: cannot read QWEN4_ABLATE_VEC");

        for (size_t i = 0; i < count; i += rank * width) {
            float* first = out.directions.data() + i;
            float* second = first + width;
            normalize(first, 0.0);
            const double original = dot(second, second);
            const double overlap = dot(first, second);
            for (int j = 0; j < width; ++j) {
                const double residual = double(second[j]) - overlap * first[j];
                if (!std::isfinite(residual) || std::abs(residual) > std::numeric_limits<float>::max())
                    throw std::invalid_argument("Qwen4 ablate: invalid second direction after orthogonalization");
                second[j] = float(residual);
            }
            normalize(second, original * 1e-12);
        }
        return out;
    }

private:
    template <class T>
    static bool parse_number(std::string_view text, T& out) {
        if (text.empty()) return false;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, out);
        return parsed.ec == std::errc{} && parsed.ptr == end;
    }

    static double dot(const float* a, const float* b) {
        double sum = 0;
        for (int i = 0; i < width; ++i) sum += double(a[i]) * b[i];
        return sum;
    }

    static void normalize(float* values, double min_norm_sq) {
        const double norm_sq = dot(values, values);
        if (!std::isfinite(norm_sq) || norm_sq <= min_norm_sq)
            throw std::invalid_argument("Qwen4 ablate: directions must be finite and linearly independent");
        const double inv = 1.0 / std::sqrt(norm_sq);
        if (inv <= std::numeric_limits<float>::max()) {
            const float inv_f = float(inv);
            for (int i = 0; i < width; ++i) values[i] *= inv_f;
        } else {
            for (int i = 0; i < width; ++i) values[i] = float(double(values[i]) * inv);
        }
    }
};

} // namespace qwen4
