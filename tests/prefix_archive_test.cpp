#include "../src/prefix_archive.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;
using Archive = tintero::PrefixArchive;
using Bytes = Archive::Bytes;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " (line " + std::to_string(__LINE__) + ")"); } while (false)

namespace {
void set_env(const char* name, const std::optional<std::string>& value) {
#ifdef _WIN32
    CHECK(_putenv_s(name, value ? value->c_str() : "") == 0);
#else
    if (value) CHECK(setenv(name, value->c_str(), 1) == 0);
    else CHECK(unsetenv(name) == 0);
#endif
}

// A fake engine: three pieces (two that grow by row, one by whole groups of four rows) and a
// small state. Its bytes depend on the reading each row came from: the same tokens read again give
// other bytes from where the new reading started.
constexpr size_t state_bytes = 48;
std::vector<size_t> pieces(size_t n) { return {n * 6, n * 2, n / 4 * 3}; }
size_t rows(size_t a, size_t b) { return (b - a) * 8 + (b / 4 - a / 4) * 3; }
struct Engine {
    std::vector<std::pair<size_t, int>> readings{{0, 1}};    // (first token, reading)
    size_t captured = 0, largest = 0, fail_from = SIZE_MAX;
    int reading(size_t token) const {
        int r = 0;
        for (const auto& [from, id] : readings) if (token >= from) r = id;
        return r;
    }
    void read_again(size_t from, int id) {
        std::erase_if(readings, [&](const auto& r) { return r.first >= from; });
        readings.push_back({from, id});
    }
    uint8_t byte(size_t piece, size_t at) const {
        const size_t token = piece == 0 ? at / 6 : piece == 1 ? at / 2 : at / 3 * 4;
        return uint8_t(reading(token) * 31 + piece * 17 + at * 7 + at / 251);
    }
    Bytes state(size_t n) const { return Bytes(state_bytes, uint8_t(n * 13 + reading(n - 1))); }
    // What the engine would import: the state at `n`, then every piece's rows [0, n).
    Bytes expected(size_t n) const {
        Bytes data = state(n);
        const auto p = pieces(n);
        for (size_t i = 0; i < p.size(); ++i)
            for (size_t at = 0; at < p[i]; ++at) data.push_back(byte(i, at));
        return data;
    }
    Archive::Capture capture() {
        return [this](size_t from, size_t to, bool with_state) {
            if (from == fail_from) throw std::runtime_error("the engine failed");
            Archive::Rows r;
            if (with_state) r.state = state(to);
            const auto a = pieces(from), b = pieces(to);
            for (size_t i = 0; i < a.size(); ++i)
                for (size_t at = a[i]; at < b[i]; ++at) r.rows.push_back(byte(i, at));
            captured += r.rows.size();
            largest = std::max(largest, to - from);
            return r;
        };
    }
};
std::vector<int> tokens(size_t n, int start = 1) {
    std::vector<int> t(n);
    std::iota(t.begin(), t.end(), start);
    return t;
}
std::vector<int> join(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
} // namespace

int main() {
    try {
        const fs::path dir = fs::temp_directory_path() /
            ("tintero-archive-test-" + std::to_string(std::random_device{}()));
        fs::create_directory(dir);
#ifndef _WIN32
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace);
#endif
        struct Cleanup {
            fs::path dir;
            ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
        } cleanup{dir};
        const auto model = dir.parent_path() / (dir.filename().string() + "-model");
        std::ofstream(model) << "fixture";
        struct Gone { fs::path p; ~Gone() { std::error_code ec; fs::remove(p, ec); } } gone{model};
        const std::vector<std::string> shards{model.string()};
        std::vector<Archive*> live;
        auto open = [&](Archive& a, const std::string& layout = "test", size_t context = 4096) {
            a.open(shards, layout, context, state_bytes, true);
            if (a) live = {&a};
        };
        auto files = [&] {
            for (Archive* a : live) a->wait();
            std::vector<fs::path> found;
            for (auto& f : fs::directory_iterator(dir))
                if (f.path().extension() == ".bin") found.push_back(f.path());
            return found;
        };

        set_env("TINTERO_PREFIX_SCOPE", std::nullopt);
        set_env("TINTERO_PREFIX_PERSIST_DIR", std::nullopt);
        Archive off;
        open(off);
        CHECK(!off);
        set_env("TINTERO_PREFIX_PERSIST_DIR", dir.string());
        set_env("TINTERO_PREFIX_PERSIST_MIB", "-1");
        open(off);
        CHECK(!off);
        set_env("TINTERO_PREFIX_PERSIST_MIB", "1");
        set_env("TINTERO_PREFIX_PERSIST_STEP", "8");
        off.open(shards, "test", 4096, state_bytes, false);
        CHECK(!off);
        std::puts("PASS opt-in, invalid budget and unsupported configurations");

        Engine engine;
        const auto first = tokens(40);
        const auto second = join(first, tokens(20, 500));
        {
            Archive a;
            open(a);
            CHECK(a);
            Archive busy;
            open(busy);
            CHECK(!busy);
            a.save(first, 7, pieces, engine.capture());              // shorter than a step: nothing
            CHECK(files().empty());
            auto source = a.save(first, 32, pieces, engine.capture());
            CHECK(engine.largest == 8);                                // in segments of a step
            auto hit = a.load(join(first, {99}), 0, pieces);
            CHECK(hit.length == 32 && hit.data == engine.expected(32));
            CHECK(!a.load(tokens(32), 0, pieces).length);             // never the whole prompt
            CHECK(!a.load(join(first, {99}), 32, pieces).length);     // nothing past what the engine has
            CHECK(!a.load(tokens(40, 2), 0, pieces).length);
            // The live session appends without downloading any old rows.
            engine.captured = 0;
            a.save(second, 56, pieces, engine.capture(), source);
            CHECK(engine.captured == rows(32, 56));
            CHECK(files().size() == 1);
            hit = a.load(join(second, {7}), 0, pieces);
            CHECK(hit.length == 56 && hit.data == engine.expected(56));
            hit = a.load(join(first, tokens(9, 700)), 0, pieces);      // a turn that went another way
            CHECK(hit.length == 32 && hit.data == engine.expected(32));
            // Less than a step more: not worth a state.
            engine.captured = 0;
            a.save(join(second, tokens(5, 900)), 61, pieces, engine.capture());
            CHECK(!engine.captured);
        }
        std::puts("PASS a file per conversation, segments of a step, appends, the longest start and exclusive access");

        {
            Archive a;
            open(a);
            // A new engine that holds the same rows (it loaded them) goes on in the same file.
            const auto third = join(second, tokens(20, 800));
            engine.captured = 0;
            auto restored = a.load(third, 0, pieces);
            CHECK(restored.source && restored.source->length == 56);
            a.save(third, 72, pieces, engine.capture(), restored.source);
            CHECK(engine.captured == rows(56, 72));
            CHECK(files().size() == 1);
            CHECK(a.load(third, 0, pieces).data == engine.expected(72));
            // The engine read the same tokens again (other bytes): a new file, never mixed, and the
            // older copy goes once the new one is on disk.
            engine.read_again(0, 2);
            const auto fourth = join(third, tokens(30, 1200));
            a.save(fourth, 96, pieces, engine.capture());
            CHECK(files().size() == 1);
            auto hit = a.load(fourth, 0, pieces);
            CHECK(hit.length == 96 && hit.data == engine.expected(96));
            // A replay differs in the middle but converges in the last segment. Sampling
            // only that segment would append to the wrong rows.
            engine.read_again(60, 3);
            engine.read_again(88, 2);
            engine.captured = 0;
            a.save(fourth, 104, pieces, engine.capture());
            CHECK(files().size() == 1);
            CHECK(engine.captured == rows(0, 104));
            hit = a.load(fourth, 0, pieces);
            CHECK(hit.length == 104 && hit.data == engine.expected(104));
            // A near-end edit replaces the old file only after publication.
            auto edited = fourth;
            edited[100] = -5;
            engine.read_again(100, 4);
            engine.fail_from = 104;
            a.save(edited, 108, pieces, engine.capture());
            CHECK(a.load(fourth, 0, pieces).data == hit.data);
            CHECK(files().size() == 1);
            engine.fail_from = SIZE_MAX;
            a.save(edited, 108, pieces, engine.capture());
            CHECK(files().size() == 1);
            hit = a.load(edited, 0, pieces);
            CHECK(hit.length == 108 && hit.data == engine.expected(108));
            CHECK(!a.load(fourth, 0, pieces).length);                 // (the old state at 104 is gone)
            // Another conversation with the same start: a file of its own, the first one stays.
            auto other = std::vector<int>(fourth.begin(), fourth.begin() + 60);
            other = join(other, tokens(50, 5000));
            engine.read_again(60, 5);
            a.save(other, 96, pieces, engine.capture());
            CHECK(files().size() == 2);
            hit = a.load(other, 0, pieces);
            CHECK(hit.length == 96 && hit.data == engine.expected(96));
            CHECK(a.load(edited, 0, pieces).length == 108);
            // A write that fails half way: nothing half-written stays, the older copy neither goes.
            engine.read_again(0, 6);
            engine.fail_from = 24;
            a.save(join(other, {1}), 104, pieces, engine.capture());
            engine.fail_from = SIZE_MAX;
            CHECK(files().size() == 2);
            for (const auto& f : fs::directory_iterator(dir)) CHECK(f.path().extension() != ".pending");
            CHECK(a.load(other, 0, pieces).length == 96);
        }
        std::puts("PASS a new engine, prompts read again, changed messages, shared starts and failed writes");

        // Leftovers of a killed engine: a half-written new file and a torn last segment.
        const auto probe = tokens(48, 3000);
        auto fresh_file = [&] {
            live.clear();
            for (const auto& f : files()) fs::remove(f);
            Archive a;
            open(a);
            a.save(probe, 40, pieces, engine.capture());
            CHECK(files().size() == 1);
            return files().front();
        };
        auto file = fresh_file();
        const auto size = fs::file_size(file);
        std::ofstream(dir / "tintero-archive-v1-0123456789abcdef.bin.pending") << "unfinished";
        { std::ofstream(file, std::ios::app | std::ios::binary) << "torn segment"; }
        {
            Archive a;
            open(a);
            CHECK(!fs::exists(dir / "tintero-archive-v1-0123456789abcdef.bin.pending"));
            CHECK(fs::file_size(file) == size);
            auto hit = a.load(probe, 0, pieces);
            CHECK(hit.length == 40 && hit.data == engine.expected(40));
        }
        // A changed byte in the rows: the conversation is read again and the bad part goes.
        {
            std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(-1, std::ios::end);
            f.put('X');
        }
        {
            Archive a;
            open(a);
            CHECK(!a.load(probe, 0, pieces).length);
            CHECK(!fs::exists(file));
            CHECK(!a.load(probe, 0, pieces).length);
        }
        std::puts("PASS unfinished files, torn and corrupt segments");

        // Another layout, context, setting or model: nothing matches.
        file = fresh_file();
        live.clear();
        {
            Archive a;
            open(a, "other");
            CHECK(a && !a.load(probe, 0, pieces).length);
        }
        {
            Archive a;
            open(a, "test", 4095);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        set_env("TINTERO_QWEN4_FIXTURE", "1");
        {
            Archive a;
            open(a);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        set_env("TINTERO_QWEN4_FIXTURE", std::nullopt);
        // Two workers write the same IDs with different bytes. Neither can
        // replace the other's checkpoint or adopt the unscoped entry.
        Engine scoped;
        scoped.read_again(0, 7);
        CHECK(scoped.expected(40) != engine.expected(40));
#ifndef _WIN32
        // Exercise a present but empty math setting even in a clean environment.
        const bool seed_empty = !std::getenv("CUBLAS_WORKSPACE_CONFIG");
        if (seed_empty) set_env("CUBLAS_WORKSPACE_CONFIG", "");
#endif
        set_env("TINTERO_PREFIX_SCOPE", "one");
        {
            Archive a;
            open(a);
            CHECK(a && !a.load(probe, 0, pieces).length);
            a.save(probe, 40, pieces, scoped.capture());
        }
        set_env("TINTERO_PREFIX_SCOPE", "two");
        {
            Archive a;
            open(a);
            CHECK(a && !a.load(probe, 0, pieces).length);
            a.save(probe, 40, pieces, engine.capture());
        }
        set_env("TINTERO_PREFIX_SCOPE", "one");
        for (auto name : {"ROCBLAS_USE_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT_BATCHED",
                          "ROCBLAS_DEFAULT_ATOMICS_MODE", "HIPBLASLT_TUNING_OVERRIDE_FILE",
                          "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE"}) {
            const char* old = std::getenv(name);
            const auto before = old ? std::optional<std::string>(old) : std::nullopt;
            set_env(name, before.value_or("") + "-changed");
            Archive a;
            open(a);
            CHECK(a && !a.load(probe, 0, pieces).length);
            set_env(name, before);
        }
        {
            Archive a;
            open(a);
            CHECK(a.load(probe, 0, pieces).data == scoped.expected(40));
        }
#ifndef _WIN32
        if (seed_empty) {
            set_env("CUBLAS_WORKSPACE_CONFIG", std::nullopt);
            Archive a;
            open(a);
            CHECK(a && !a.load(probe, 0, pieces).length);
        }
#endif
        set_env("TINTERO_PREFIX_SCOPE", std::nullopt);
        {
            Archive a;
            open(a);
            CHECK(a.load(probe, 0, pieces).data == engine.expected(40));
        }
        std::puts("PASS scoped checkpoints, arithmetic settings and unscoped restart");
        // Settings that size caches or print diagnostics keep the saved conversations.
        for (const char* name : {"TINTERO_QWEN4_VRAM_RESERVE_MIB", "TINTERO_QWEN4_HOST_CACHE_MIB",
                                 "TINTERO_QWEN4_SLOT_PARK_MIB", "TINTERO_QWEN4_SLOT_DISK_MIB",
                                 "TINTERO_QWEN4_CACHE_SLOTS", "TINTERO_QWEN4_BATCH_TRACE"}) {
            set_env(name, "1");
            {
                Archive a;
                open(a);
                CHECK(a.load(probe, 0, pieces).length == 40);
            }
            // A longer name is another setting.
            set_env(name, std::nullopt);
            set_env((std::string(name) + "_X").c_str(), "1");
            {
                Archive a;
                open(a);
                CHECK(a && !a.load(probe, 0, pieces).length);
            }
            set_env((std::string(name) + "_X").c_str(), std::nullopt);
        }
        // Replace a shard without changing path, size or modification time.
        const auto mtime = fs::last_write_time(model);
        const auto replacement = dir / "replacement";
        std::ofstream(replacement) << "another";
        fs::last_write_time(replacement, mtime);
        CHECK(fs::file_size(replacement) == fs::file_size(model));
        fs::rename(replacement, model);
        CHECK(fs::last_write_time(model) == mtime);
        {
            Archive a;
            open(a);
            CHECK(a && !a.load(probe, 0, pieces).length);
            a.save(probe, 40, pieces, engine.capture());
        }
        std::ofstream(model, std::ios::app) << "changed";
        {
            Archive a;
            open(a);
            CHECK(!a.load(probe, 0, pieces).length);
        }
        live.clear();
        std::puts("PASS layout, context, settings and model identity");

        // The budget: the least recently used conversations go.
        for (const auto& f : files()) fs::remove(f);
        set_env("TINTERO_PREFIX_PERSIST_STEP", "64");
        {
            Archive a;
            open(a);
            for (int c = 0; c < 70; ++c) a.save(tokens(80, 10000 * (c + 1)), 64, pieces, engine.capture());
            CHECK(files().size() == 64);
            CHECK(a.load(join(tokens(64, 700000), {1}), 0, pieces).length == 64);
            CHECK(!a.load(join(tokens(64, 10000), {1}), 0, pieces).length);
        }
        live.clear();
        set_env("TINTERO_PREFIX_PERSIST_STEP", "1024");
        {
            Archive a;
            open(a, "test", 262144);
            for (int c = 1; c <= 3; ++c) a.save(tokens(50001, 100000 * c), 50000, pieces, engine.capture());
            uint64_t total = 0;
            for (const auto& f : files()) total += fs::file_size(f);
            CHECK(total <= (1u << 20));
            CHECK(a.load(tokens(50001, 300000), 0, pieces).length == 50000);
            CHECK(!a.load(tokens(50001, 100000), 0, pieces).length);
            // A conversation bigger than the whole budget: nothing written, nothing evicted.
            const auto kept = files();
            a.save(tokens(150001, 900000), 150000, pieces, engine.capture());
            CHECK(files() == kept);
            for (const auto& f : fs::directory_iterator(dir)) CHECK(f.path().extension() != ".pending");
            CHECK(a.load(tokens(50001, 300000), 0, pieces).length == 50000);
        }
        live.clear();
        // A reduced budget applies before the first load, even without any new saves.
        set_env("TINTERO_PREFIX_PERSIST_MIB", "2");
        const auto large = tokens(124929, 850000);
        {
            Archive a;
            open(a, "test", 262144);
            a.save(large, 124928, pieces, engine.capture());
            CHECK(a.load(large, 0, pieces).length == 124928);
            // The replacement and its predecessor cannot both fit. Keep the original.
            auto edit = large;
            edit[124000] = 0;
            a.save(edit, 124928, pieces, engine.capture());
            CHECK(a.load(large, 0, pieces).length == 124928);
            CHECK(!a.load(edit, 0, pieces).length);
        }
        set_env("TINTERO_PREFIX_PERSIST_MIB", "1");
        {
            Archive a;
            open(a, "test", 262144);
            CHECK(a && !a.load(large, 0, pieces).length);
            uint64_t total = 0;
            for (const auto& f : files()) total += fs::file_size(f);
            CHECK(total <= (1u << 20));
        }
        live.clear();
        for (const auto& f : files()) fs::remove(f);
        std::puts("PASS reduced budget on restart");

        // A state every step, copied and written in segments of at most 4096 tokens.
        set_env("TINTERO_PREFIX_PERSIST_STEP", "8192");
        {
            Archive a;
            open(a, "test", 65536);
            const auto c = tokens(30001, 2000000);
            engine.largest = 0;
            auto source = a.save(c, 20000, pieces, engine.capture());
            CHECK(engine.largest == 4096);
            const auto path = files().front();
            const auto committed = fs::file_size(path);
            engine.fail_from = 28192;
            source = a.save(c, 30000, pieces, engine.capture(), source);
            CHECK(fs::file_size(path) == committed);
            CHECK(a.load(c, 0, pieces).length == 20000);
            engine.fail_from = SIZE_MAX;
            engine.captured = 0;
            a.save(c, 30000, pieces, engine.capture(), source);
            CHECK(engine.captured == rows(20000, 30000));
            auto hit = a.load(c, 0, pieces);
            CHECK(hit.length == 30000 && hit.data == engine.expected(30000));
            CHECK(a.load(std::vector<int>(c.begin(), c.begin() + 25000), 0, pieces).length == 20000);
        }
        live.clear();
        // Kill during the final state-bearing segment. Complete row-only segments
        // preceding the torn write must not inhibit a retry of the same turn.
        const auto c = tokens(30001, 2000000);
        const auto path = files().front();
        fs::resize_file(path, fs::file_size(path) - 1);
        {
            Archive a;
            open(a, "test", 65536);
            auto hit = a.load(c, 0, pieces);
            CHECK(hit.length == 20000 && hit.source);
            engine.captured = 0;
            a.save(c, 30000, pieces, engine.capture(), hit.source);
            CHECK(engine.captured == rows(20000, 30000));
            CHECK(a.load(c, 0, pieces).data == engine.expected(30000));
        }
        live.clear();
        std::puts("PASS retry after interrupted append and torn final checkpoint");
        // Files unused for a week go.
        for (const auto& f : files())
            fs::last_write_time(f, fs::file_time_type::clock::now() - std::chrono::hours(24 * 8));
        {
            Archive a;
            open(a);
            CHECK(files().empty());
        }
        std::puts("PASS budget, file count and expiry");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
