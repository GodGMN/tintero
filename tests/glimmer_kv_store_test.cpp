#include "../src/glimmer/kv_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;
using Store = glimmer::CheckpointStore;
using Tokens = std::vector<int>;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " (line " + std::to_string(__LINE__) + ")"); } while (false)

namespace {
constexpr int B = Store::block;
void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) unsetenv(name);
    else setenv(name, value.c_str(), 1);
#endif
}

Tokens tokens(int n, int seed) {
    std::mt19937 rng(seed);
    Tokens t(n);
    for (int& id : t) id = int(rng() % 200000);
    return t;
}
Tokens join(Tokens a, const Tokens& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
Tokens head(const Tokens& t, int n) { return Tokens(t.begin(), t.begin() + n); }

// A fake GPU. A row's bytes depend on every token up to it, as real KV does. The windowed parts
// live in rings, so reading a block that was overwritten gives another block's bytes.
struct Gpu {
    Store::Shape shape;
    int rings[Store::parts] = {1 << 20, 17, 34};
    std::map<std::pair<int, int>, uint64_t> live{};   // (part, slot) -> value of the block there
    size_t copied = 0, uploaded = 0;
    int read = 0;

    static uint64_t value(const Tokens& t, int index, int part) {
        uint64_t h = 1469598103934665603ull + part;
        for (int i = 0; i < (index + 1) * B; ++i) h = (h ^ uint64_t(t[i])) * 1099511628211ull;
        return h;
    }
    void fill(uint8_t* p, size_t n, uint64_t v) const {
        for (size_t i = 0; i < n; ++i) p[i] = uint8_t(v >> (8 * (i % 8)));
    }
    Store::Capture capture() {
        return [this](std::span<const Store::Piece> pieces) {
            int part = 0, index = -1;
            for (const auto& piece : pieces) {
                CHECK(piece.part > part || (piece.part == part && piece.index > index));
                part = piece.part;
                index = piece.index;
                fill(piece.data, shape.bytes[part], live.at({part, index % rings[part]}));
                copied += shape.bytes[part];
            }
        };
    }
    Store::Upload upload() {
        return [this](Store::Part part, int index, const uint8_t* p) {
            uint64_t v;
            std::memcpy(&v, p, 8);
            std::vector<uint8_t> all(shape.bytes[part]);
            fill(all.data(), all.size(), v);
            CHECK(!std::memcmp(all.data(), p, all.size()));
            live[{part, index % rings[part]}] = v;
            uploaded += shape.bytes[part];
        };
    }
    void step(const Tokens& t, int index) {
        for (int p = 0; p < Store::parts; ++p) {
            if (!shape.bytes[p]) continue;
            // With Q8, a block reaches the global part once it leaves the FP16 window.
            const int at = p == Store::Global ? index - shape.recent : index;
            if (at >= 0) live[{p, at % rings[p]}] = value(t, at, p);
        }
        read += B;
    }
    void check(const Tokens& t, int length) const {
        const int n = length / B;
        for (int i = 0; i < n; ++i) {
            if (i < n - shape.recent) CHECK(live.at({Store::Global, i}) == value(t, i, Store::Global));
            if (i >= n - shape.local) CHECK(live.at({Store::Local, i % 17}) == value(t, i, Store::Local));
            if (shape.recent && i >= n - shape.recent)
                CHECK(live.at({Store::Recent, i % 34}) == value(t, i, Store::Recent));
        }
    }
};

struct Turn { int reused; bool ram; };
// What the engine does for a prompt, without its own resident checkpoint.
Turn run(Store& store, Gpu& gpu, const Tokens& prompt, int live = 0) {
    auto match = store.find(prompt);
    CHECK(match.length < int(prompt.size()) && match.length <= match.shared);
    if (match.length) {
        if (!store.restore(prompt, match.length, live, gpu.upload())) {
            match = store.find(prompt);
            if (match.length) CHECK(store.restore(prompt, match.length, 0, gpu.upload()));
        }
        gpu.check(prompt, match.length);
    }
    const auto plan = store.plan(prompt, match.length, match.shared);
    CHECK(std::is_sorted(plan.begin(), plan.end()));
    const int end = Store::end(prompt.size());
    for (int pos = match.length; pos < end; pos += B) {
        gpu.step(prompt, pos / B);
        if (std::find(plan.begin(), plan.end(), pos + B) != plan.end())
            store.save(prompt, pos + B, pos + B == match.shared ? Store::Kind::Fork : Store::Kind::Periodic, gpu.capture());
    }
    store.save(prompt, end, Store::Kind::End, gpu.capture());
    return {match.length, match.ram};
}

struct Directory {
    fs::path dir = fs::temp_directory_path() / ("glimmer-kv-test-" + std::to_string(std::random_device{}()));
    fs::path model = dir.string() + "-model";
    Directory() {
        fs::create_directory(dir);
#ifndef _WIN32
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace);
#endif
        std::ofstream(model) << "fixture";
        set_env("TINTERO_PREFIX_PERSIST_DIR", dir.string());
        set_env("TINTERO_PREFIX_PERSIST_MIB", "64");
        set_env("TINTERO_PREFIX_PERSIST_STEP", "2048");
    }
    ~Directory() {
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::remove(model, ec);
        set_env("TINTERO_PREFIX_PERSIST_DIR", "");
    }
    std::vector<fs::path> files(char kind = 0) const {
        std::vector<fs::path> found;
        for (auto& f : fs::directory_iterator(dir))
            if (f.path().extension() != ".lock" &&           // Windows keeps one while a store is open
                (!kind || f.path().extension() == std::string(".") + kind)) found.push_back(f.path());
        return found;
    }
    size_t bytes() const {
        size_t n = 0;
        for (auto& f : files()) n += fs::file_size(f);
        return n;
    }
};

const Store::Shape fp16{{1664, 7616, 0}, 16, 0}, q8{{936, 7616, 1664}, 16, 32};
size_t full(const Store::Shape& s, int blocks) {
    const int recent = std::min(blocks, s.recent);
    return (blocks - recent) * s.bytes[0] + std::min(blocks, s.local) * s.bytes[1] + recent * s.bytes[2];
}

void sharing(const Store::Shape& shape) {
    Store store(shape, {size_t(1) << 30, 8192});
    Gpu gpu{shape};
    const auto system = tokens(6000, 1), a = join(system, tokens(20000, 2)), b = join(system, tokens(9000, 3));
    CHECK(run(store, gpu, a).reused == 0);
    CHECK(store.usage().checkpoints == 3);                          // 8192, 16384 and the end. 24576 is too close.
    const size_t one = store.usage().ram;
    CHECK(run(store, gpu, a).reused == Store::end(a.size()));       // a repeat
    CHECK(store.usage().ram == one);
    CHECK(run(store, gpu, join(a, tokens(300, 4))).reused == Store::end(a.size()));
    // The first prompt to leave another at the system prompt reads it and marks the fork.
    gpu.read = 0;
    CHECK(run(store, gpu, b).reused == 0);
    CHECK(run(store, gpu, join(system, tokens(3000, 5))).reused == 6000 / B * B);
    // Global rows of the system prompt are stored once.
    const auto u = store.usage();
    CHECK(u.ram < 4 * one);
    // An edit resumes at the last interval before it.
    auto edited = a;
    edited[17000] ^= 1;
    const auto live = store.find(edited);
    CHECK(live.length == 16384 && live.shared == 17000 / B * B);
    // Global KV that is already on the GPU is not copied again.
    CHECK(run(store, gpu, a).reused == Store::end(a.size()));
    gpu.uploaded = 0;
    CHECK(run(store, gpu, edited, 17000 / B * B - shape.recent * B).reused == 16384);
    CHECK(gpu.uploaded <= full(shape, 128) - (128 - shape.recent) * shape.bytes[0] + 0u);
}

void budget(const Store::Shape& shape) {
    const auto old = tokens(30000, 10), current = tokens(30000, 11);
    const size_t limit = full(shape, 234) * 5 / 2;                   // two conversations and little else
    Store store(shape, {limit, 8192});
    Gpu gpu{shape};
    run(store, gpu, old);
    run(store, gpu, current);
    CHECK(store.usage().ram <= limit);
    CHECK(store.find(join(current, {1})).length == Store::end(current.size()));
    // Both can continue. The space came from checkpoints inside them.
    CHECK(store.find(join(old, {1})).length == Store::end(old.size()));
    CHECK(store.usage().checkpoints < 8);
    // With no more of those to give, the conversation unused for longest goes.
    run(store, gpu, current);
    const auto third = tokens(30000, 14);
    run(store, gpu, third);
    CHECK(store.find(join(third, {1})).length == Store::end(third.size()));
    CHECK(store.find(join(current, {1})).length == Store::end(current.size()));
    CHECK(store.find(join(old, {1})).length < Store::end(old.size()));
    // Too large for the budget: nothing else is evicted for it.
    const auto before = store.usage();
    Store small(shape, {full(shape, 20), 0});
    run(small, gpu, tokens(2000, 12));
    run(small, gpu, tokens(9000, 13));
    CHECK(small.find(join(tokens(2000, 12), {1})).length == 1920);
    CHECK(small.usage().ram <= full(shape, 20));
    CHECK(store.usage().ram == before.ram);
}

void disk(const Store::Shape& shape) {
    Directory d;
    const auto a = tokens(20000, 20), b = tokens(12000, 21);
    const std::vector<std::string> models{d.model.string()};
    {
        Store store(shape, {full(shape, 170), 8192});               // room for about one conversation
        CHECK(store.open_disk(models, "test", 65536));
        Store busy(shape, {0, 8192});
        CHECK(!busy.open_disk(models, "test", 65536));
        Gpu gpu{shape};
        run(store, gpu, a);
        run(store, gpu, b);
        const auto turn = run(store, gpu, a);                       // evicted to disk, then back
        CHECK(turn.reused == Store::end(a.size()) && !turn.ram);
        CHECK(run(store, gpu, a).ram);
        store.flush();
        CHECK(store.usage().disk <= d.bytes());
    }
    CHECK(d.files('c').size() >= 3);
    {
        // A new process. RAM starts empty and only the disk has the prompts.
        Store store(shape, {0, 8192});
        CHECK(store.open_disk(models, "test", 65536));
        Gpu gpu{shape};
        CHECK(run(store, gpu, a).reused == Store::end(a.size()));
        CHECK(run(store, gpu, b).reused == Store::end(b.size()));
        CHECK(store.usage().ram == 0);
        // Appends write only new blocks.
        store.flush();
        const size_t before = d.bytes();
        run(store, gpu, join(a, tokens(4096, 22)));
        store.flush();
        CHECK(d.bytes() - before < full(shape, 32) + 100 * 4096);
    }
    // Damage one block in the middle: an earlier checkpoint still works and the rest is dropped.
    {
        Store probe(shape, {0, 8192});
        CHECK(probe.open_disk(models, "test", 65536));
        CHECK(probe.find(join(a, {1})).length == Store::end(a.size()));
        for (const auto& f : d.files('g')) {
            std::fstream file(f, std::ios::binary | std::ios::in | std::ios::out);
            uint32_t index = 0;
            file.seekg(32);
            file.read(reinterpret_cast<char*>(&index), 4);
            if (index != 100) continue;
            file.seekp(4096 + 11);
            file.put(char(0x5a));
        }
        Gpu gpu{shape};
        CHECK(run(probe, gpu, a).reused == 8192);
        CHECK(run(probe, gpu, a).reused == Store::end(a.size()));
    }
    // A torn or missing file hides only the checkpoints that need it, and orphans go.
    for (const auto& f : d.files('l')) fs::resize_file(f, fs::file_size(f) - 1);
    std::ofstream(d.dir / "tintero-glimmer-v1-x.pending") << "x";
    {
        Store store(shape, {0, 8192});
        CHECK(store.open_disk(models, "test", 65536));
        CHECK(store.usage().checkpoints == 0 && d.files().empty());
        Gpu gpu{shape};
        CHECK(run(store, gpu, a).reused == 0);
    }
    {
        // Another layout cannot read these files, which count towards its budget and go first.
        CHECK(!d.files().empty());
        set_env("TINTERO_PREFIX_PERSIST_MIB", "1");
        Store store(shape, {0, 8192});
        CHECK(store.open_disk(models, "other", 65536));
        CHECK(!store.find(join(a, {1})).length && d.bytes() <= 1 << 20);
        Gpu gpu{shape};
        for (int i = 0; i < 4; ++i) run(store, gpu, tokens(12000, 30 + i));
        store.flush();
        CHECK(store.usage().disk <= 1 << 20 && d.bytes() <= (1 << 20) + d.files('c').size() * 4096);
        CHECK(run(store, gpu, tokens(12000, 33)).reused > 0);
    }
}

void recent_disk() {
    Directory d;
    const auto a = tokens(20000, 99);
    Gpu gpu{q8};
    set_env("TINTERO_PREFIX_SCOPE", "first");
    {
        Store store(q8, {0, 8192});
        CHECK(store.open_disk({d.model.string()}, "test", 65536));
        CHECK(!run(store, gpu, a).reused);
    }
    set_env("TINTERO_PREFIX_SCOPE", "second");
    {
        Store store(q8, {0, 8192});
        CHECK(store.open_disk({d.model.string()}, "test", 65536));
        CHECK(!store.find(a).length);
    }
    set_env("TINTERO_PREFIX_SCOPE", "first");
    {
        Store store(q8, {0, 8192});
        CHECK(store.open_disk({d.model.string()}, "test", 65536));
        const int end = Store::end(a.size());
        CHECK(store.find(a).length == end);
        // Change just the last FP16 block of the Q8 tail, preserving its size.
        bool damaged = false;
        for (const auto& f : d.files('r')) {
            std::fstream file(f, std::ios::binary | std::ios::in | std::ios::out);
            uint32_t index = 0;
            file.seekg(32);
            file.read(reinterpret_cast<char*>(&index), 4);
            if (index != uint32_t(end / B - 1)) continue;
            file.seekg(-1, std::ios::end);
            const int byte = file.get();
            file.seekp(-1, std::ios::end);
            file.put(char(byte ^ 1));
            CHECK(file.good());
            damaged = true;
        }
        CHECK(damaged);
        CHECK(run(store, gpu, a).reused == 16384);
        CHECK(run(store, gpu, a).reused == end);
    }
    set_env("TINTERO_PREFIX_SCOPE", "");
}

void write_failure() {
#ifndef _WIN32
    if (!geteuid()) return;                                          // root ignores permissions
    Directory d;
    Store store(fp16, {size_t(1) << 30, 8192});
    CHECK(store.open_disk({d.model.string()}, "test", 65536));
    fs::permissions(d.dir, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
    Gpu gpu{fp16};
    const auto a = tokens(12000, 40);
    run(store, gpu, a);
    store.flush();
    CHECK(store.usage().disk == 0 && run(store, gpu, a).ram);
    fs::permissions(d.dir, fs::perms::owner_all, fs::perm_options::replace);
#endif
}

// The writer fails after find() chose a checkpoint that only the disk has.
void write_failure_before_restore() {
#ifndef _WIN32
    Directory d;
    Store store(fp16, {0, 8192});
    CHECK(store.open_disk({d.model.string()}, "test", 65536));
    const auto away = fs::path(d.dir.string() + "-away");
    fs::rename(d.dir, away);
    Gpu gpu{fp16};
    const auto a = tokens(4000, 41);
    run(store, gpu, a);
    // Let the writes fail without collecting their results.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto match = store.find(a);
    CHECK(match.length == Store::end(a.size()));
    if (store.restore(a, match.length, 0, gpu.upload())) gpu.check(a, match.length);
    store.flush();
    CHECK(!store.find(a).length && store.usage().disk == 0);
    CHECK(run(store, gpu, a).reused == 0);
    fs::rename(away, d.dir);
#endif
}

// Making room in RAM can push another conversation to a full disk. The checkpoint being restored
// must not be the one that leaves.
void restore_with_both_tiers_full() {
    Directory d;
    const Store::Shape shape{{16384, 49152, 0}, 16, 0};
    const auto a = tokens(6100, 42), b = tokens(6000, 43);
    set_env("TINTERO_PREFIX_PERSIST_MIB", "2");                      // room for one conversation
    const std::vector<std::string> models{d.model.string()};
    {
        Store store(shape, {0, 0});
        CHECK(store.open_disk(models, "test", 65536));
        Gpu gpu{shape};
        run(store, gpu, a);
    }
    set_env("TINTERO_PREFIX_PERSIST_STEP", "16384");                 // b stays in RAM until evicted
    Store store(shape, {full(shape, 47), 0});
    CHECK(store.open_disk(models, "test", 65536));
    Gpu gpu{shape};
    run(store, gpu, b);
    CHECK(store.find(join(b, {1})).ram);
    CHECK(run(store, gpu, a).reused == Store::end(a.size()));
    store.flush();
    Store::Match kept = store.find(join(a, {1}));
    CHECK(kept.length == Store::end(a.size()) && kept.ram);
    CHECK(d.files('c').size() == 1);
}

// Random conversations that grow, branch, repeat and restart, with little RAM and disk.
void random_traffic(const Store::Shape& shape, unsigned seed) {
    Directory d;
    set_env("TINTERO_PREFIX_PERSIST_MIB", "3");
    std::mt19937 rng(seed);
    std::vector<Tokens> history{tokens(3000, 50)};
    Gpu gpu{shape};
    long reused = 0, total = 0;
    for (int restart = 0; restart < 4; ++restart) {
        Store store(shape, {restart == 2 ? 0 : size_t(1500000), restart % 2 ? 0 : 4096});
        CHECK(store.open_disk({d.model.string()}, "test", 1 << 20));
        for (int i = 0; i < 40; ++i) {
            const auto& from = history[rng() % history.size()];
            auto next = join(head(from, 1 + int(rng() % from.size())), tokens(int(rng() % 5000), int(rng())));
            if (rng() % 3) next = join(from, tokens(int(rng() % 2000), int(rng())));
            if (next.size() > 40000) next.resize(9000);
            reused += run(store, gpu, next).reused;                  // checks every restored block
            total += long(next.size());
            history.push_back(std::move(next));
            CHECK(store.usage().ram <= 1500000 && store.usage().disk <= 3u << 20);
        }
        store.flush();
        gpu.live.clear();
    }
    CHECK(reused > total / 4);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::strcmp(argv[1], "--quick") == 0;
    if (argc != 1 && !quick) {
        std::fputs("usage: glimmer_kv_store_test [--quick]\n", stderr);
        return 2;
    }
    try {
        set_env("TINTERO_PREFIX_PERSIST_DIR", "");
        for (const auto& shape : {fp16, q8}) {
            sharing(shape);
            std::puts("PASS shared blocks, forks, intervals, edits and live global KV");
            budget(shape);
            std::puts("PASS RAM budget drops inner checkpoints, then the oldest conversation");
            disk(shape);
            std::puts("PASS eviction to disk, restart, damaged files and disk budget");
        }
        recent_disk();
        std::puts("PASS scope isolation and recovery from damaged Q8 recent KV");
        write_failure();
        write_failure_before_restore();
        std::puts("PASS failed writes leave the RAM tier working and drop what only the disk had");
        restore_with_both_tiers_full();
        std::puts("PASS a restore keeps its checkpoint while making room");
        const unsigned seeds = quick ? 2 : 6;
        for (unsigned seed = 0; seed < seeds; ++seed) {
            std::printf("Random traffic %s seed %u\n", seed % 2 ? "Q8" : "FP16", seed);
            std::fflush(stdout);
            random_traffic(seed % 2 ? q8 : fp16, seed);
        }
        std::puts("PASS random traffic");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
