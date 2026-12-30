#pragma once

#include <cstdint>
#include <cstring>

namespace trial {
static float fp16(const uint8_t* src) {
    _Float16 x;
    std::memcpy(&x, src, 2);
    return float(x);
}

// Q6_K stores the lower 4 bits and upper 2 bits in separate planes.
static int q6(const uint8_t* block, int k) {
    const int h = k/128, sub = k%128/32, i = k%32;
    const int lo = (block[h*64 + (sub%2)*32+i] >> (4*(sub/2))) & 15;
    const int hi = (block[128+h*32+i] >> (2*sub)) & 3;
    return lo + 16*hi - 32;
}

} // namespace trial
