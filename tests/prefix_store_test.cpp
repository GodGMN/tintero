#include "../src/ik2/ik2_slot_rows.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>
#ifdef __linux__
#include <unistd.h>
#endif

using tintero::PrefixStore;
using Bytes = PrefixStore::Bytes;
namespace fs = std::filesystem;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

void tiers(const fs::path& dir) {
    PrefixStore ram(2, 8, 0, dir);
    ram.put(1, Bytes(6, 1), 1);
    CHECK(ram.prepare(5) && ram.ram_bytes() == 0);
    ram.put(2, Bytes(5, 2), 2);
    CHECK(!ram.contains(1) && ram.take(2) == Bytes(5, 2));
    CHECK(!ram.fits(9) && !ram.fits(0));

    PrefixStore disabled(0, 0, 0, dir);
    CHECK(!disabled.prepare(1));
    PrefixStore store(3, 10, 16, dir);
    store.put(1, Bytes(8, 1), 1);
    store.put(2, Bytes(8, 2), 2);
    store.put(3, Bytes(8, 3), 3);
    CHECK(store.ram_bytes() == 8 && store.disk_bytes() == 16);
    CHECK(store.take(1) == Bytes(8, 1));
    CHECK(store.take(1).empty());
    store.put(1, Bytes(9, 4), 4);
    store.put(4, Bytes(8, 5), 5);
    CHECK(!store.contains(2) && !store.contains(3));
    CHECK(store.take(1) == Bytes(9, 4));
    CHECK(store.take(4) == Bytes(8, 5));
    CHECK(!store.ram_bytes() && !store.disk_bytes());

    // A large entry can bypass RAM. Its replacement must invalidate the old copy.
    store.put(7, Bytes(15, 1), 6);
    CHECK(store.ram_bytes() == 0 && store.disk_bytes() == 15);
    store.put(7, Bytes(16, 2), 7);
    CHECK(store.take(7) == Bytes(16, 2));
    store.put(7, Bytes(16, 3), 8);
    store.erase(7);
    CHECK(store.take(7).empty() && !store.disk_bytes());
    store.put(8, Bytes(17), 9);
    CHECK(!store.contains(8));

    PrefixStore limited(2, 0, 100, dir);
    limited.put(7, Bytes(8), 3);
    limited.put(8, Bytes(8), 1);
    limited.put(9, Bytes(8), 2);
    CHECK(!limited.contains(8) && limited.contains(7) && limited.contains(9));
    std::puts("PASS RAM, disk-only, demotion, slot and byte LRU, replacement and invalidation");
}

void failures(const fs::path& dir) {
    PrefixStore bad(2, 0, 4096, dir / "missing");
    bad.put(1, Bytes(128), 1);
    CHECK(bad.take(1).empty() && !bad.disk_bytes());
#ifdef __linux__
    for (bool truncate : {false, true}) {
        PrefixStore store(2, 0, 4096, dir);
        store.put(1, Bytes(2048, 1), 1);
        // Starting another write waits for the first to finish.
        store.put(2, Bytes(512, 2), 2);
        CHECK(store.take(2) == Bytes(512, 2));
        bool found = false;
        for (auto& f : fs::directory_iterator("/proc/self/fd")) {
            if (fs::read_symlink(f.path()).string().find("tintero-prefix-") == std::string::npos) continue;
            const int fd = std::stoi(f.path().filename().string());
            if (truncate) CHECK(ftruncate(fd, 100) == 0);
            else CHECK(pwrite(fd, "x", 1, 101) == 1);
            found = true;
        }
        CHECK(found && store.take(1).empty() && !store.contains(1));
    }
    std::puts("PASS truncated and corrupted file rejected");
#endif
    std::puts("PASS missing directory falls back to prefill");
}

void inkling(const fs::path& dir) {
    Bytes kv(96, 7), conv(16, 9), window(24, 5);
    std::vector<ik2::engine::SlotRegion> rows{
        {kv.data(), 32, 3, 16}, {conv.data(), 1, 16, 1}, {window.data(), 8, 3, 1}};
    size_t downloaded = 0;
    auto down = [&](uint8_t* d, const uint8_t* s, size_t n) { downloaded += n; std::memcpy(d, s, n); };
    auto up = [](uint8_t* d, const uint8_t* s, size_t n) { std::memcpy(d, s, n); };
    auto zero = [](uint8_t* d, size_t n) { std::memset(d, 0, n); };
    auto sync = [] {};
    ik2::engine::PackedSlots slots(rows, 3, 0, 224, dir, false);
    CHECK(!slots.exchange(0, 1, 10, 0, down, up, zero, sync));
    CHECK(slots.kept(0) && conv == Bytes(16, 0) && downloaded == 48 + 16 + 24);
    std::fill(kv.begin(), kv.end(), 3);
    std::fill(window.begin(), window.end(), 4);
    std::fill(conv.begin(), conv.end(), 6);
    CHECK(slots.exchange(1, 0, 17, 10, down, up, zero, sync));
    CHECK(conv == Bytes(16, 9) && window == Bytes(24, 5));
    CHECK(kv[0] == 7 && kv[47] == 7 && kv[48] == 3);
    CHECK(slots.kept(1) && !slots.kept(0));
    slots.save(0, 10, down, sync);
    CHECK(slots.kept(0) && slots.kept(1));
    CHECK(slots.exchange(2, 1, 0, 17, down, up, zero, sync));
    CHECK(kv == Bytes(96, 3) && window == Bytes(24, 4) && conv == Bytes(16, 6));
    CHECK(!slots.exchange(1, 0, 17, 17, down, up, zero, sync));
    CHECK(conv == Bytes(16, 0));
    // On a checkpoint miss, discard the victim but retain the outgoing
    // conversation. No state from the evicted history should be uploaded.
    CHECK(slots.kept(1));
    slots.discard(1);
    CHECK(!slots.kept(1));
    std::fill(conv.begin(), conv.end(), 8);
    auto unexpected = [](uint8_t*, const uint8_t*, size_t) { throw std::runtime_error("cold upload"); };
    CHECK(!slots.exchange(0, 1, 10, 0, down, unexpected, zero, sync));
    CHECK(slots.kept(0) && conv == Bytes(16, 0));
    CHECK(slots.exchange(1, 0, 0, 10, down, up, zero, sync));
    CHECK(conv == Bytes(16, 8));
    std::puts("PASS Inkling live rows, page rounding, sliding window, convolution, fork and bad length");
}

int main() {
    const auto dir = fs::temp_directory_path() / ("slot-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(dir));
    tiers(dir);
    failures(dir);
    inkling(dir);
    {
        constexpr size_t n = 64u << 20;
        PrefixStore store(2, 0, n * 2, dir, true);
        Bytes a(n);
        for (size_t i = 0; i < n; ++i) a[i] = uint8_t(i * 31 + i / 1024);
        PrefixStore control(2, n, 0, dir);
        control.put(1, a, 1);
        CHECK(control.prepare(n));
        control.put(2, Bytes(n, 2), 2);
        CHECK(control.take(1).empty());
        std::puts("PASS A/B/C/A with 64 MiB retained RAM and no disk evicts A");
        control.erase(2);
        store.put(1, a, 1);
        CHECK(store.prepare(n));
        store.put(2, Bytes(n, 2), 2);
        CHECK(store.take(1) == a);
        store.put(3, Bytes(n, 3), 3);
    }
    CHECK(fs::is_empty(dir) && fs::remove(dir));
    std::puts("PASS A/B/C/A 64 MiB payload byte parity and cleanup with pending I/O");
}
