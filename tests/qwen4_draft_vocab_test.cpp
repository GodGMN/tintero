#include "../src/qwen4/draft_vocab.hpp"

#include <cstdio>
#include <random>
#include <set>

using namespace qwen4;

static void require(bool ok) {
    if (!ok) throw std::runtime_error("draft vocabulary invariant failed");
}

template<class Fn>
static void rejects(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid vocabulary accepted");
}

static void test_file(const std::string& path) {
    std::vector<int> valid;
    for (int i = 0; i < 256; ++i) valid.push_back(i);
    for (int i = 248044; i <= 248076; ++i) valid.push_back(i);
    valid.push_back(93342);
    auto write = [&](const std::vector<int>& rows) {
        std::ofstream out(path, std::ios::binary);
        for (uint32_t id : rows)
            for (int k = 0; k < 4; ++k) out.put(static_cast<char>(id >> (8 * k)));
        require(out.good());
    };
    auto load = [&](int fifo = 1, int k = 64) { return DraftVocab::load(path, fifo, k); };
    write(valid);
    const auto table = load();
    require(table.ids == valid && table.fifo == 1);
    rejects([&] { load(0, static_cast<int>(valid.size())); });
    rejects([&] { load(8193); });
    for (auto [pos, value] : std::vector<std::pair<int, int>>{{0, 257}, {256, 257}, {288, 0}, {289, 248320}, {289, -1}}) {
        auto bad = valid;
        bad[pos] = value;
        write(bad);
        rejects([&] { load(); });
    }
    write({});
    rejects([&] { load(); });
    std::ofstream(path, std::ios::binary).put('x');
    rejects([&] { load(); });
    std::remove(path.c_str());
    for (auto arg : {"-1", "1.5", "bad", "8193", "7 ", "99999999999"})
        rejects([&] { DraftVocab::parse_fifo(arg); });
    require(DraftVocab::parse_fifo("8192") == 8192 && DraftVocab::parse_fifo("") == 0);
}

static void test_fifo() {
    // Two interleaved requests share one simulated device buffer. Compare to
    // an independent ordered-set FIFO including wraps and repeated IDs.
    const DraftVocab table{{0, 1, 2, 93342}, 7};
    DraftFifo queues[] = {DraftFifo(table), DraftFifo(table)};
    std::vector<int> expected[2];
    std::vector<int> device(7, -1);
    std::mt19937 rng(131);
    int last = -1;
    for (int i = 0; i < 5000; ++i) {
        const int slot = rng() % 2;
        auto& fifo = queues[slot];
        auto& ref = expected[slot];
        int changes = 0;
        const int n = i == 0 ? 0 : rng() % 20;
        for (int j = 0; j < n; ++j) {
            const int id = rng() % 23;
            fifo.push(id);
            if (id < 3 || std::find(ref.begin(), ref.end(), id) != ref.end()) continue;
            if (ref.size() == 7) ref.erase(ref.begin());
            ref.push_back(id);
            ++changes;
        }
        size_t writes = 0;
        auto upload = [&](size_t start, const int* ids, size_t count) {
            require(count && start + count <= device.size());
            std::copy_n(ids, count, device.begin() + start);
            writes += count;
        };
        const bool changed = fifo.flush(slot != last, upload);
        require(changed == (slot != last || changes > 0));
        require(writes == (slot != last ? ref.size() : size_t(std::min(changes, 7))));
        require(fifo.size() == ref.size());
        require(std::set<int>(device.begin(), device.begin() + fifo.size()) == std::set<int>(ref.begin(), ref.end()));
        require(!fifo.flush(false, upload));
        last = slot;
    }
    DraftFifo next(table);
    next.push(93342);
    require(next.flush(false, [](auto...) { throw std::runtime_error("copied previous request"); }));
    require(next.size() == 0);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const auto shipped = DraftVocab::load(argv[i], DraftVocab::max_fifo, 2048);
        require(shipped.ids.size() == (i == 1 ? 40960 : 81920));
    }
    const std::string path = "qwen4-draft-vocab-test-" + std::to_string(std::random_device{}()) + ".u32";
    test_file(path);
    test_fifo();
    DraftFifo seeded(DraftVocab{{1}, 3});
    seeded.seed_project({1, 7, 7, 7, 6, 6, 4, 5, -1, DraftVocab::tokens});
    std::vector<int> live;
    auto read = [&](size_t, const int* ids, size_t count) { live.assign(ids, ids + count); };
    require(seeded.flush(true, read) && live == std::vector<int>({5, 6, 7}));
    seeded.push(8);
    require(seeded.flush(true, read) && live == std::vector<int>({8, 6, 7}));
    std::puts("Qwen4 draft vocabulary validation and interleaved FIFO passed");
}
