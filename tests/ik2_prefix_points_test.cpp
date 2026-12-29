#include "../src/ik2/ik2_prefix_points.hpp"

#include <climits>
#include <stdexcept>

using namespace ik2::engine;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

int main() {
    for (auto s : {"", "0"}) CHECK(prefix_step(s, 256, 16384) == 0);
    CHECK(prefix_step(nullptr, 256, 16384) == 0);
    CHECK(prefix_step("4096", 0, 16384) == -1);
    for (auto s : {"-256", "4097", "4096tokens", " 4096", "16384", "4294967296"})
        CHECK(prefix_step(s, 256, 16384) == -1);
    CHECK(prefix_step("4096", 256, 16384) == 4096);

    CHECK(prefix_points(8192, 0, 0, 8).empty());
    CHECK(prefix_points(8192, 0, 2048, 1).empty());
    CHECK(prefix_points(2048, 0, 2048, 8).empty());
    CHECK(prefix_points(8192, 0, 2048, 8) == std::vector<int>({2048,4096,6144}));
    CHECK(prefix_points(8193, 4096, 2048, 8) == std::vector<int>({6144,8192}));
    CHECK(prefix_points(8193, 0, 2048, 2) == std::vector<int>({8192}));
    CHECK(prefix_points(15331, 0, 1024, 8) == std::vector<int>({2048,4096,6144,8192,10240,12288,14336}));
    CHECK(prefix_points(15331, 14336, 1024, 2).empty());
    CHECK(prefix_points(INT_MAX, 0, 1, 8).back() == INT_MAX - 1);
    for (int length : {16384, 131070, INT_MAX}) {
        for (int slots = 2; slots <= 8; ++slots) {
            const auto v = prefix_points(length, 0, 256, slots);
            CHECK(int(v.size()) == slots - 1 && v.back() == (length - 1) / 256 * 256);
            int prev = 0;
            for (int x : v) {
                CHECK(x > prev && x < length && x % 256 == 0);
                prev = x;
            }
        }
    }

    struct Snap { int pos; std::vector<float> logits; };
    std::vector<Snap> snaps{{4096, {}}, {-1, {}}, {2048, {}}, {5111, {1}}, {6144, {2}}};
    CHECK(prefix_checkpoint(snaps, 2047, 8192, 256) == -1);
    CHECK(prefix_checkpoint(snaps, 2048, 8192, 256) == 2);
    CHECK(prefix_checkpoint(snaps, 4095, 8192, 256) == 2);
    CHECK(prefix_checkpoint(snaps, 4096, 8192, 256) == 0);
    CHECK(prefix_checkpoint(snaps, 4097, 8192, 256) == 0);
    CHECK(prefix_checkpoint(snaps, 4096, 4096, 256) == 2);
    CHECK(prefix_checkpoint(snaps, 5111, 5111, 256) == 3);
    CHECK(prefix_checkpoint(snaps, 5111, 5200, 256) == 0);
    CHECK(prefix_checkpoint(snaps, 5111, 5200, 1) == 3);
    CHECK(prefix_checkpoint(snaps, 6144, 6180, 256) == 4);
    CHECK(prefix_needs_fork(snaps, 4096, 6144));     // real branch
    CHECK(prefix_needs_fork(snaps, 5111, 5111));     // preserve later history
    CHECK(!prefix_needs_fork(snaps, 6144, 6144));    // latest prompt, including generated tails
    snaps[4].logits.clear();
    CHECK(prefix_needs_fork(snaps, 5111, 5111));     // a later interior point is useful too
    snaps[4].pos = -1;
    CHECK(!prefix_needs_fork(snaps, 5111, 5111));    // ignore invalidated positions
    CHECK(prefix_checkpoint(snaps, 6144, 6180, 256) == 0);
}
