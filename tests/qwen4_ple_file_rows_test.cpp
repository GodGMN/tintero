#include "../src/qwen4/ple_file_rows.hpp"
#include "../src/ik2/ik2_host_store.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>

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
        test_ahead();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
