#include "vision_preproc.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#include "../../third_party/stb/stb_image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace qwen4 {
namespace {

int round_half_even_factor(int length, int factor) {
    const double q = static_cast<double>(length) / factor;
    return static_cast<int>(std::nearbyint(q)) * factor;
}

void calc_size_preserved_ratio(int width, int height, int align, int min_pixels, int max_pixels,
                               int& out_w, int& out_h) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("image has an empty size");
    int w_bar = std::max(align, round_half_even_factor(width, align));
    int h_bar = std::max(align, round_half_even_factor(height, align));
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * width / max_pixels);
        auto floor_by = [align](float x) { return static_cast<int>(std::floor(x / align)) * align; };
        h_bar = std::max(align, floor_by(height / beta));
        w_bar = std::max(align, floor_by(width / beta));
    } else if (min_pixels > 0 && h_bar * w_bar < min_pixels) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(height) * width));
        auto ceil_by = [align](float x) { return static_cast<int>(std::ceil(x / align)) * align; };
        h_bar = ceil_by(height * beta);
        w_bar = ceil_by(width * beta);
    }
    out_w = w_bar;
    out_h = h_bar;
}

double bicubic(double x) {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

uint8_t clip8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

int precompute_bicubic(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights) {
    constexpr int precision_bits = 32 - 8 - 2;
    double filterscale = static_cast<double>(in_size) / out_size;
    const double scale = filterscale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 2.0 * filterscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    std::vector<double> pre((size_t)out_size * ksize);
    bounds.resize((size_t)out_size * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        for (int x = 0; x < xmax; ++x) {
            const double w = bicubic((x + xmin - center + 0.5) * ss);
            pre[(size_t)xx * ksize + x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x)
            if (ww != 0.0) pre[(size_t)xx * ksize + x] /= ww;
        for (int x = xmax; x < ksize; ++x) pre[(size_t)xx * ksize + x] = 0.0;
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    weights.resize((size_t)out_size * ksize);
    const double fxp = std::ldexp(1.0, precision_bits);
    for (size_t i = 0; i < pre.size(); ++i) {
        const double rounded = pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5);
        weights[i] = static_cast<int32_t>(rounded);
    }
    return ksize;
}

std::vector<uint8_t> resample_horizontal(const uint8_t* src, int in_nx, int in_ny, int out_nx,
                                         int ksize, const std::vector<int>& bounds,
                                         const std::vector<int32_t>& weights) {
    constexpr int precision_bits = 22;
    std::vector<uint8_t> out((size_t)out_nx * in_ny * 3);
    for (int yy = 0; yy < in_ny; ++yy) {
        const uint8_t* src_row = src + (size_t)yy * in_nx * 3;
        uint8_t* dst_row = out.data() + (size_t)yy * out_nx * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int xmin = bounds[xx * 2 + 0];
            const int xcnt = bounds[xx * 2 + 1];
            const int32_t* k = &weights[xx * ksize];
            const uint8_t* p = src_row + (size_t)xmin * 3;
            int32_t ss0 = 1 << (precision_bits - 1);
            int32_t ss1 = ss0, ss2 = ss0;
            for (int x = 0; x < xcnt; ++x) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[xx * 3 + 0] = clip8(ss0 >> precision_bits);
            dst_row[xx * 3 + 1] = clip8(ss1 >> precision_bits);
            dst_row[xx * 3 + 2] = clip8(ss2 >> precision_bits);
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t* src, int in_nx, int out_ny, int ksize,
                                       const std::vector<int>& bounds, const std::vector<int32_t>& weights) {
    constexpr int precision_bits = 22;
    const size_t row = (size_t)in_nx * 3;
    std::vector<uint8_t> out(row * out_ny);
    std::vector<int32_t> acc(row);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int ymin = bounds[yy * 2 + 0];
        const int ycnt = bounds[yy * 2 + 1];
        const int32_t* k = &weights[yy * ksize];
        std::fill(acc.begin(), acc.end(), 1 << (precision_bits - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t* src_row = src + (size_t)(ymin + y) * row;
            const int32_t w = k[y];
            for (size_t i = 0; i < row; ++i) acc[i] += src_row[i] * w;
        }
        uint8_t* dst = out.data() + (size_t)yy * row;
        for (size_t i = 0; i < row; ++i) dst[i] = clip8(acc[i] >> precision_bits);
    }
    return out;
}

std::vector<uint8_t> resize_bicubic(const uint8_t* src, int sw, int sh, int dw, int dh) {
    if (sw == dw && sh == dh) return std::vector<uint8_t>(src, src + (size_t)sw * sh * 3);
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    const bool horiz = dw != sw, vert = dh != sh;
    int kh = 0, kv = 0;
    if (horiz) kh = precompute_bicubic(sw, dw, bh, wh);
    if (vert) kv = precompute_bicubic(sh, dh, bv, wv);
    if (horiz && vert) {
        auto tmp = resample_horizontal(src, sw, sh, dw, kh, bh, wh);
        return resample_vertical(tmp.data(), dw, dh, kv, bv, wv);
    }
    if (horiz) return resample_horizontal(src, sw, sh, dw, kh, bh, wh);
    return resample_vertical(src, sw, dh, kv, bv, wv);
}

}  // namespace

void vision_target_size(int width, int height, const VisionPrepConfig& cfg, int& out_w, int& out_h) {
    const int align = cfg.patch_size * cfg.merge;
    const int patch_area = cfg.patch_size * cfg.patch_size * cfg.merge * cfg.merge;
    calc_size_preserved_ratio(width, height, align, cfg.min_tokens * patch_area, cfg.max_tokens * patch_area,
                              out_w, out_h);
}

VisionImage vision_preprocess_file(const std::string& path, const VisionPrepConfig& cfg) {
    int w = 0, h = 0, c = 0;
    unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!pixels) throw std::runtime_error(std::string("cannot read image ") + path);
    int tw = 0, th = 0;
    vision_target_size(w, h, cfg, tw, th);
    auto resized = resize_bicubic(pixels, w, h, tw, th);
    stbi_image_free(pixels);

    VisionImage out;
    out.width = tw;
    out.height = th;
    const int n = tw * th;
    out.chw.resize((size_t)n * 3);
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            const size_t src = 3 * ((size_t)y * tw + x);
            const size_t dst = (size_t)y * tw + x;
            for (int ch = 0; ch < 3; ++ch) {
                const float v = resized[src + ch] / 255.0f;
                out.chw[ch * n + dst] = (v - cfg.mean[ch]) / cfg.std[ch];
            }
        }
    }
    return out;
}

}  // namespace qwen4
