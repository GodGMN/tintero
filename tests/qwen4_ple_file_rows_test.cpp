#include "../src/qwen4/ple_file_rows.hpp"
#include "../src/ik2/ik2_host_store.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    const size_t width = 72;
    qwen4::PleRowCache cache;
    ik2::tier::IoPool pool{3};
    ik2::tier::DirectFile file;
    std::atomic<int> reads{0};
    std::vector<uint8_t> data;
    std::filesystem::path path;

    Fixture() : data(width * 512), path(std::filesystem::temp_directory_path() /
        ("tintero-ple-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 13 + i / width);
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
        file.open(path.string(), false);
    }
    ~Fixture() {
        file.close();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    void gather(const std::vector<int64_t>& ids, int fail_row = -1) {
        std::vector<uint8_t> result(ids.size() * width);
        qwen4::read_ple_rows(ids.data(), ids.size(), width, cache,
            [&](int n, auto&& fn) { pool.parallel_for(n, fn); },
            [&](int64_t row, size_t size, uint8_t* dst) {
                ++reads;
                if (row == fail_row) throw std::runtime_error("injected read failure");
                file.pread_exact(row * width, size, dst);
            },
            [&](size_t slot, const uint8_t* bytes) {
                std::memcpy(result.data() + slot * width, bytes, width);
            });
        for (size_t i = 0; i < ids.size(); ++i) {
            require(!std::memcmp(result.data() + i * width, data.data() + ids[i] * width, width),
                    "wrong packed bytes or output slot");
        }
    }
};

void test_file_cache() {
    Fixture f;
    const std::vector<int64_t> rows{510, 3, 0, 3, 241, 1};
    f.gather(rows);
    f.gather(rows);
    require(f.reads == 6, "disabled cache or 16 KiB grouping");
    f.cache.init(f.width, 8 * f.width); // A single set, to force collisions.
    f.gather(rows);
    f.gather(rows);
    require(f.reads == 9, "warm repeated rows read from disk");
    f.gather({5, 6, 7, 8, 9});
    f.gather({0});  // Oldest entry was evicted.
    require(f.reads == 11, "round-robin eviction failed");
    f.cache.init(f.width, 8 * f.width);
    bool failed = false;
    try {
        f.gather(rows, 241);
    } catch (const std::runtime_error& e) {
        failed = std::string(e.what()) == "injected read failure";
    }
    require(failed && !f.cache.find(0) && !f.cache.find(510), "partially published failed read");
    f.gather(rows);
    int cold = f.reads;
    f.gather(rows);
    require(f.reads == cold, "retry did not populate cache");
    f.cache.init(f.width, f.width - 1);
    require(!f.cache.enabled(), "small budget exceeded");
    f.gather({});
}

void test_device_rows() {
    using Rows = qwen4::PleDeviceRows;
    // Include a completely cold chunk, alignment and the scatter map.
    constexpr size_t tail = 16 * (72 + sizeof(int32_t)) + 3;
    constexpr size_t budget = tail + 8 * 72;
    constexpr size_t ram = 1u << 20;
    require(Rows::capacity(budget, ram, 0, ram, 72, 512, 16) == 8, "wrong packed capacity");
    require(Rows::capacity(budget - 1, ram, 0, ram, 72, 512, 16) == 4, "partial set");
    require(Rows::capacity(budget, 128 + 2 * budget, 128, ram, 72, 512, 16) == 8, "VRAM growth reserve");
    require(!Rows::capacity(budget, 128, 128, ram, 72, 512, 16), "VRAM exhausted");
    require(!Rows::capacity(budget, ram, 0, 0, 72, 512, 16), "RAM exhausted");
    require(!Rows::capacity(tail, ram, 0, ram, 72, 512, 16), "no room for data");
    require(!Rows::capacity(budget, ram, 0, ram, 0, 512, 16), "zero stride");
    require(Rows::capacity(ram, ram, 0, ram, 72, 6, 16) == 4, "table limit");

    Fixture f;
    f.cache.init(f.width, 16 * f.width);
    Rows index;
    index.init(8);
    std::vector<uint8_t> device(index.size() * f.width);
    std::vector<int64_t> misses;
    auto gather = [&](std::vector<int64_t> rows, bool fail = false) {
        const auto expected = rows;
        index.lookup(rows.data(), rows.size(), misses);
        std::vector<uint8_t> tail_data(misses.size() * f.width);
        qwen4::read_ple_rows(misses.data(), misses.size(), f.width, f.cache,
            [&](int n, auto&& fn) { f.pool.parallel_for(n, fn); },
            [&](int64_t row, size_t size, uint8_t* dst) {
                if (fail) throw std::runtime_error("device miss read failed");
                f.file.pread_exact(row * f.width, size, dst);
            },
            [&](size_t i, const uint8_t* src) { std::memcpy(tail_data.data() + i * f.width, src, f.width); });
        std::vector<int32_t> dst(misses.size());
        index.admit(misses, dst.data());
        // Emulate stream order. An old hit may be a victim of this very batch.
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t slot = size_t(rows[i]);
            const auto* src = slot < index.size() ? device.data() + slot * f.width
                                                 : tail_data.data() + (slot - index.size()) * f.width;
            require(!std::memcmp(src, f.data.data() + expected[i] * f.width, f.width), "stale VRAM hit");
        }
        std::vector<bool> written(index.size());
        for (size_t i = 0; i < dst.size(); ++i) {
            if (dst[i] < 0) continue;
            require(size_t(dst[i]) < index.size() && !written[dst[i]], "conflicting scatter");
            require(index.find(misses[i]) == dst[i], "wrong directory entry");
            written[dst[i]] = true;
            std::memcpy(device.data() + dst[i] * f.width, tail_data.data() + i * f.width, f.width);
        }
    };
    gather({0, 0, 2, 4, 6, 8, 1});
    require(index.find(8) < 0 && index.find(6) >= 0, "duplicate admission or excess collision");
    gather({1, 0, 2, 4, 6});
    require(misses.empty(), "warm batch uploaded again");
    try {
        gather({0, 510}, true);
        require(false, "file failure swallowed");
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "device miss read failed", "unexpected error");
    }
    require(index.find(0) >= 0 && index.find(510) < 0, "failed read published");
    gather({510, 0, 510, 0});
    require(index.find(0) < 0 && index.find(510) >= 0, "retry or eviction failed");
    std::mt19937 rng(31);
    for (int i = 0; i < 256; ++i) {
        std::vector<int64_t> rows(1 + rng() % 16);
        for (auto& row : rows) row = rng() % 19;
        gather(rows);
    }
    index.init(0);
    require(!index.size() && index.find(510) < 0, "disabled directory");
}

void test_ahead() {
    Fixture f;
    f.cache.init(f.width);
    qwen4::PlePrefetchHash hash{{3, 5, 7}, {0, 48}, {47, 53}, 1, 0};
    const int tokens[]{12, 0, 7, 8, 9};
    // At token 7 the previous EOS masks both older tokens.
    require(hash.valid(512) && !hash.valid(50), "head bounds");
    const auto first = hash.rows(tokens, 0, 3);
    const auto tail = hash.rows(tokens, 3, 5);
    require(first == std::vector<int64_t>{21, 69}, "EOS reset or unknown window history");
    require(tail == std::vector<int64_t>{12, 54, 4, 50}, "cross-chunk hash");
    const int64_t previous[]{13, 14};
    int64_t demand[2]{};
    qwen4::ple_chunk_hash(tokens, 0, previous, hash.mults.data(), hash.offsets.data(), hash.vocabs.data(),
                          3, 1, 0, demand);
    require(demand[0] == ((36 ^ 65) % 47) && demand[1] == 48 + ((36 ^ 65 ^ 98) % 53),
            "restored history at window boundary");

    int completed = 0;
    {
        qwen4::PleReadAhead ahead;
        ahead.end = 5;
        ahead.chunk = 3;
        ahead.read = [&](int begin, int end) { f.gather(hash.rows(tokens, begin, end)); ++completed; };
        ahead.start_next();
        ahead.wait();
        const int before = f.reads;
        f.gather(first);
        require(f.reads == before, "prefetched rows reread");
        ahead.start_next(); // Destruction joins the short final chunk.
    }
    require(completed == 2, "read outlived its window");
    int before = f.reads;
    f.gather(tail);
    require(f.reads == before, "tail rows reread");

    std::vector<std::pair<int, int>> ranges;
    {
        qwen4::PleReadAhead reader;
        reader.end = 5;
        reader.chunk = 3;
        reader.following = 4;
        reader.read = [&](int begin, int end) { ranges.emplace_back(begin, end); };
        for (int i = 0; i < 4; ++i) {
            reader.start_next();
            reader.wait();
        }
    }
    require(ranges == std::vector<std::pair<int, int>>{{0, 3}, {3, 5}, {5, 9}},
            "expected one following window after the final short chunk");

    // A resident GPU consumes one chunk per window. Demand handles the
    // current chunk and only the following (possibly short) tail is fetched.
    f.cache.init(f.width);
    {
        qwen4::PleReadAhead reader;
        reader.next = reader.end = reader.chunk = 3;
        reader.following = 2;
        reader.read = [&](int begin, int end) {
            f.gather(hash.rows(tokens, begin, end));
        };
        reader.wait();
        f.gather(first);
        reader.start_next();
    }
    before = f.reads;
    f.gather(tail);
    require(f.reads == before, "next-window-only prefetch missed the short tail");

    qwen4::PleReadAhead ahead;
    ahead.end = 2;
    ahead.chunk = 1;
    ahead.read = [&](int, int) { f.gather({500}, 500); };
    ahead.start_next();
    ahead.wait();
    require(!ahead.read && !f.cache.find(500), "failed prefetch published or remained active");
    f.gather({500});
}
} // namespace

int main() {
    try {
        test_file_cache();
        test_device_rows();
        test_ahead();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
