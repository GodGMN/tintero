#include "qwen4/vision_encoder.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    std::string mmproj, image, out;
    int max_tokens = 0;
    bool measure = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--image") image = next();
        else if (a == "--out") out = next();
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--measure") measure = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (mmproj.empty() || (!measure && (image.empty() || out.empty()))) {
        std::fprintf(stderr, "usage: qwen4_vision_encode --mmproj FILE [--image IMG --out SVE] [--max-tokens N] [--measure]\n");
        return 2;
    }
    try {
        qwen4::VisionEncoder encoder(mmproj, max_tokens);
        encoder.warmup();
        if (measure) {
            std::printf("MEM %zu %zu\n", encoder.weight_bytes(), encoder.work_bytes());
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(5));
            return 0;
        }
        const auto result = encoder.encode_file(image);
        encoder.write_sve1(out, result);
        std::printf("OK %d %d %d %.0f\n", result.tokens, result.nx, result.ny, result.ms);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERR %s\n", e.what());
        return 1;
    }
}
