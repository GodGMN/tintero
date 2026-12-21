#include "../src/qwen4/expert_placement.hpp"
#include <cstdio>
#include <limits>

int main() {
    const size_t layers[] = {4, 8, 8, 0, 3};
    auto check = [&](size_t budget, std::vector<bool> expected) {
        if (qwen4::place_remote_experts(layers, budget) == expected) return true;
        std::fprintf(stderr, "unexpected placement for budget %zu\n", budget);
        return false;
    };
    if (!check(0, {0,0,0,0,0}) || !check(2, {0,0,0,0,0}) || !check(8, {0,1,0,0,0}) ||
        !check(11, {0,1,0,0,1}) || !check(16, {0,1,1,0,0}) || !check(23, {1,1,1,0,1})) return 1;
    const size_t huge[] = {std::numeric_limits<size_t>::max(), 1};
    if (qwen4::place_remote_experts(huge, huge[0]) != std::vector<bool>{1,0}) return 1;
    if (qwen4::clamp_remote_tile(0) != qwen4::kDefaultRemoteTile ||
        qwen4::clamp_remote_tile(-16) != qwen4::kDefaultRemoteTile ||
        qwen4::clamp_remote_tile(64) != 64 ||
        qwen4::clamp_remote_tile(512) != 512 ||
        qwen4::clamp_remote_tile(4096) != qwen4::kMaxRemoteTile) {
        std::fprintf(stderr, "unexpected remote tile clamping\n");
        return 1;
    }
    return 0;
}
