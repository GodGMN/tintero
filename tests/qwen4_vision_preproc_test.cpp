#include "../src/qwen4/vision_preproc.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
// Minimal PNG writer is not vendored; the size tests do not need a file.

namespace {

int fail(const char* msg) {
    std::cerr << msg << "\n";
    return 1;
}

}  // namespace

int main() {
    qwen4::VisionPrepConfig cfg;
    int w = 0, h = 0;

    qwen4::vision_target_size(256, 192, cfg, w, h);
    if (w != 256 || h != 192) return fail("256x192 should stay aligned");

    qwen4::vision_target_size(100, 100, cfg, w, h);
    if (w % 32 || h % 32) return fail("size must be a multiple of 32");
    if (w * h < 8 * 16 * 16 * 4) return fail("small image should grow to the min token budget");

    qwen4::vision_target_size(4096, 4096, cfg, w, h);
    const int tokens = (w / 32) * (h / 32);
    if (tokens > 4096) return fail("large image exceeded the token cap");
    if (w % 32 || h % 32) return fail("capped size must stay aligned");

    qwen4::vision_target_size(1920, 1080, cfg, w, h);
    if (w % 32 || h % 32) return fail("1080p size must be aligned");
    if ((w / 32) * (h / 32) > 4096) return fail("1080p exceeded the token cap");

    // Round-half-even: 48/32 = 1.5 -> 2 * 32 = 64 when already considering min pixels separately.
    qwen4::VisionPrepConfig loose = cfg;
    loose.min_tokens = 1;
    qwen4::vision_target_size(48, 48, loose, w, h);
    if (w != 64 || h != 64) return fail("48 should round half even up to 64");

    return 0;
}
