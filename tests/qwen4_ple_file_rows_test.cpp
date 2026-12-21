#include "../src/qwen4/ple_file_rows.hpp"
#include "../src/ik2/ik2_host_store.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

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

    void gather(const std::vector<int64_t>& ids, int fail_row = -1,
                const qwen4::PlePageHints* pages = nullptr) {
        std::vector<uint8_t> result(ids.size() * width);
        qwen4::read_ple_rows(ids.data(), ids.size(), width, cache,
            [&](int n, auto&& fn) { pool.parallel_for(n, fn); },
            [&](int64_t row, size_t size, uint8_t* dst) {
                ++reads;
                if (row == fail_row) throw std::runtime_error("injected read failure");
                file.pread_exact(row * width, size, dst, !pages);
            },
            [&](size_t slot, const uint8_t* bytes) {
                std::memcpy(result.data() + slot * width, bytes, width);
            }, nullptr, pages);
        for (size_t i = 0; i < ids.size(); ++i) {
            require(!std::memcmp(result.data() + i * width, data.data() + ids[i] * width, width),
                    "wrong packed bytes or output slot");
        }
    }
};

void test_page_reads() {
    Fixture f;
    f.cache.init(f.width);
    using Range = std::pair<int64_t, size_t>;
    std::mutex mutex;
    std::vector<Range> hints;
    // At this tensor offset row 0 straddles pages 0 and 1, so it can share
    // a read with row 58 on page 2. Page 3 has no useful bytes.
    qwen4::PlePageHints pages{4096 - 36, 4096, 2, [&](int64_t row, size_t bytes) {
        std::lock_guard<std::mutex> guard(mutex);
        hints.emplace_back(row, bytes);
    }};
    const std::vector<int64_t> ids{500, 180, 0, 340, 58, 176, 58};
    const std::vector<Range> expected{{0, 59 * f.width}, {176, 5 * f.width}, {340, f.width}, {500, f.width}};
    f.gather(ids, -1, &pages);
    std::sort(hints.begin(), hints.end());
    require(hints == expected && f.reads == 4, "page gap, duplicate or sliding queue");
    hints.clear();
    f.gather(ids, -1, &pages);
    f.gather({42}, -1, &pages);
    require(hints.empty() && f.reads == 5, "hinted a cache hit or small demand");

    f.cache.init(f.width);
    bool failed = false;
    try {
        f.gather(ids, 340, &pages);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed && !f.cache.find(0) && !f.cache.find(500), "hint suppressed an exact read error");
    std::atomic<bool> stop{false};
    auto extra = ids;
    hints.clear();
    require(pages.warm(extra, f.width, stop) == expected.size() && hints == expected, "extra window grouping");
    hints.clear();
    pages.hint = [&](int64_t row, size_t size) {
        hints.emplace_back(row, size);
        stop = true;
    };
    require(pages.warm(extra, f.width, stop) == 1 && hints.front() == expected.front(), "late hint after stop");
    require(pages.warm(extra, f.width, stop) == 0, "expired extra window");

    // The owner interrupts speculative work and joins even on early return.
    std::atomic<bool> done{false};
    {
        qwen4::PleReadAhead ahead;
        ahead.end = ahead.chunk = 1;
        ahead.read = [&](int, int) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!ahead.stop_extra.load() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            done = ahead.stop_extra.load();
        };
        ahead.start_next();
    }
    require(done, "worker outlived prompt");
}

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
    f.gather({0});  // Least-recently-used entries were evicted.
    require(f.reads == 11, "LRU eviction failed");

    // Verify true LRU retention: touching the oldest entry spares it while the untouched next-oldest is evicted.
    f.cache.init(f.width, 8 * f.width);
    f.gather({10, 11, 12, 13, 14, 15, 16, 17});
    const int after_fill = f.reads;
    require(f.cache.find(10) != nullptr, "touched oldest entry missing");
    // Const lookup must not perturb LRU order.
    const auto& const_cache = f.cache;
    require(const_cache.find(11) != nullptr, "const peek failed");
    f.gather({18});
    require(f.reads == after_fill + 1, "new row did not miss");
    require(const_cache.find(10) != nullptr, "recently touched entry was evicted");
    require(const_cache.find(11) == nullptr, "least-recently-used entry survived");
    // Inserting an already-present key promotes it without creating duplicate slots.
    f.cache.insert(12, f.data.data() + 12 * f.width);
    f.gather({19});
    require(const_cache.find(12) != nullptr && const_cache.find(13) == nullptr,
            "duplicate insert polluted cache ways");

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

void test_draft_hints() {
    Fixture f;
    f.cache.init(f.width);
    qwen4::PleDeviceRows device;
    device.init(8);
    qwen4::PlePrefetchHash hash{{3, 5, 7}, {0, 48}, {47, 53}, 1, 0};
    std::vector<int64_t> rows;
    qwen4::PlePageHints pages{0, 4096, 2, [&](int64_t row, size_t bytes) {
        require(bytes == f.width, "wrong draft hint size");
        rows.push_back(row);
    }};
    qwen4::PleDraftHints hints;
    auto issue = [&] { return hints.issue(hash, pages, f.width, device, f.cache); };
    hints.begin({12, 0}, hash.mults.size());
    require(issue() == 0 && rows.empty(), "draft hint used missing history");
    hints.tail.push_back(7);
    require(issue() == 2 && rows == std::vector<int64_t>{21, 69}, "EOS in draft history");
    rows.clear();
    hints.tail.push_back(8);
    require(issue() == 2 && rows == std::vector<int64_t>{12, 54}, "chained draft hint");
    require(!f.cache.find(12) && device.find(54) < 0, "hint admitted an unread row");

    // Discard the speculative 8. The next round has a different accepted tail.
    const std::vector<int> output{12, 0, 7, 9};
    hints.begin(output, hash.mults.size());
    const auto expected = hash.rows(output.data(), 3, 4);
    rows.clear();
    pages.depth = 1;
    require(issue() == 1 && rows == std::vector<int64_t>{expected[0]}, "rollback or depth limit");
    rows.clear();
    f.gather({expected[0]});
    require(issue() == 1 && rows == std::vector<int64_t>{expected[1]}, "host hit consumed hint budget");
    rows.clear();
    int32_t dst;
    device.admit({expected[1]}, &dst);
    require(issue() == 0 && rows.empty(), "hinted a resident draft row");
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
        test_page_reads();
        test_device_rows();
        test_draft_hints();
        test_ahead();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
