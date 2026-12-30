#include "../src/persistent_prefix.hpp"
#include "../src/ik2/ik2_coda_transcode.hpp"
#include "../src/ik2/ik2_prefix_archive.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
using Archive = tintero::PersistentPrefixes;
using Bytes = Archive::Bytes;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

int main() {
    char name[] = "/tmp/tintero-persist-test-XXXXXX";
    CHECK(mkdtemp(name));
    const fs::path dir(name);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{dir};
    const auto model = dir / "model";
    const auto shard = dir / "second";
    std::ofstream(model) << "fixture";
    std::ofstream(shard) << "fixture";
    const std::vector<std::string> paths{model.string(), shard.string()};
    auto open = [&](Archive& store) { store.open(paths, "test", 65536, 3, true); };
    const std::vector<float> logits{1, 2, 3};
    auto save = [&](Archive& store, std::vector<int> tokens, size_t bytes = 400000) {
        store.save(tokens, 1, logits, bytes, [&] { return Bytes(bytes, tokens.back()); });
    };
    auto layout = [](size_t, size_t boundary) { return boundary == 1 ? 400000u : 0u; };
    auto files = [&] {
        std::vector<fs::path> result;
        for (auto& f : fs::directory_iterator(dir))
            if (f.path().filename().string().starts_with("tintero-prefix-v1-")) result.push_back(f.path());
        return result;
    };
    unsetenv("TINTERO_PREFIX_SCOPE");
    unsetenv("TINTERO_QWEN4_VRAM_RESERVE_MIB");
    unsetenv("TINTERO_PREFIX_PERSIST_DIR");
    Archive disabled;
    open(disabled);
    CHECK(!disabled);
    setenv("TINTERO_PREFIX_PERSIST_DIR", name, 1);
    setenv("TINTERO_PREFIX_PERSIST_MIB", "-1", 1);
    open(disabled);
    CHECK(!disabled);
    setenv("TINTERO_PREFIX_PERSIST_MIB", "1", 1);
    chmod(name, 0755);
    open(disabled);
    CHECK(!disabled);
    chmod(name, 0700);
    disabled.open(paths, "test", 65536, 3, false);
    CHECK(!disabled);
    std::puts("PASS opt-in, invalid budget, shared directory and unsupported configurations");
    {
        Archive store;
        open(store);
        CHECK(store);
        open(disabled);
        CHECK(!disabled);
        store.save({1, 2}, 1, logits, 1 << 20, []() -> Bytes { std::abort(); });
        save(store, {1, 2});
        save(store, {1, 2, 3});
    }
    CHECK(files().size() == 2);
    const auto private_mode = fs::perms::owner_read | fs::perms::owner_write;
    for (auto& f : files()) CHECK((fs::status(f).permissions() & fs::perms::all) == private_mode);
    std::ofstream(dir / "tintero-prefix-v1.pending") << "unfinished";
    {
        Archive store;
        open(store);
        CHECK(store && !fs::exists(dir / "tintero-prefix-v1.pending"));
        auto hit = store.load({1, 2, 3, 4}, 0, layout);
        CHECK(hit.length == 3 && hit.boundary == 1 && hit.logits == logits && hit.data == Bytes(400000, 3));
        CHECK(!store.load({1, 3}, 0, layout).length);
        CHECK(!store.load({1, 2}, 2, layout).length);
        CHECK(!store.load({1, 2}, 0, [](size_t, size_t) { return 16; }).length);
        CHECK(store.load({1, 2}, 0, layout).length == 2);
        save(store, {7, 8});
        CHECK(store.load({1, 2, 3}, 0, layout).length == 2);
        CHECK(store.load({7, 8}, 0, layout).length == 2);
    }
    std::puts("PASS writer drain, exclusive access, private files, longest prefix, append, LRU and interrupted write");
    {
        Archive other;
        other.open(paths, "different", 65536, 3, true);
        CHECK(!other.load({1, 2}, 0, layout).length);
    }
    {
        Archive other;
        other.open(paths, "test", 65535, 3, true);
        CHECK(!other.load({1, 2}, 0, layout).length);
    }
    setenv("IK2_KV", "fixture", 1);
    {
        Archive other;
        open(other);
        CHECK(!other.load({1, 2}, 0, layout).length);
    }
    unsetenv("IK2_KV");
    // Whole prompts keep their pre-existing environment key, including sizing.
    setenv("TINTERO_QWEN4_VRAM_RESERVE_MIB", "517", 1);
    {
        Archive other;
        open(other);
        CHECK(other && !other.load({1, 2}, 0, layout).length);
    }
    unsetenv("TINTERO_QWEN4_VRAM_RESERVE_MIB");
    setenv("TINTERO_PREFIX_SCOPE", "other-profile", 1);
    {
        Archive other;
        open(other);
        CHECK(other && !other.load({1, 2}, 0, layout).length);
    }
    setenv("TINTERO_PREFIX_SCOPE", "", 1);
    {
        Archive original;
        open(original);
        CHECK(original.load({1, 2}, 0, layout).length == 2);
    }
    std::ofstream(shard, std::ios::app) << "changed";
    {
        Archive store;
        open(store);
        CHECK(!store.load({1, 2}, 0, layout).length);
        save(store, {11, 12}, 700000);
    }
    std::puts("PASS layout, context, environment and second shard invalidation");
    CHECK(files().size() == 1);
    const auto f = files().front();
    auto large = [](size_t, size_t) { return 700000; };
    {
        std::fstream file(f, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(-1, std::ios::end);
        file.put('X');
    }
    {
        Archive store;
        open(store);
        CHECK(!store.load({11, 12}, 0, large).length);
        fs::resize_file(f, 80);
        CHECK(!store.load({11, 12}, 0, large).length);
        fs::last_write_time(f, fs::file_time_type::clock::now() - std::chrono::hours(24 * 8));
        CHECK(!store.load({11, 12}, 0, large).length && !fs::exists(f));
        fs::create_symlink(model, f);
        CHECK(!store.load({11, 12}, 0, large).length && fs::is_symlink(f));
    }
    CHECK(fs::file_size(model) == 7);
    std::puts("PASS corrupt, truncated, expired and symlink entries");
    fs::remove(f);
    {
        Archive store;
        open(store);
        for (int i = 1; i <= 65; ++i) save(store, {42, i}, 128);
        auto small = [](size_t, size_t) { return 128; };
        CHECK(store.load({42, 65}, 0, small).length == 2);
        CHECK(!store.load({42, 1}, 0, small).length);
        CHECK(files().size() == 64);
    }
    std::puts("PASS snapshot count bound");
    for (auto& f : files()) fs::remove(f);
    setenv("TINTERO_PREFIX_SCOPE", "one", 1);
    setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 1);
    setenv("IK2_TRANSCODE_CODA", "auto", 1);
    auto scoped = [&](Archive& store, int type, bool dense) {
        const auto key = ik2::engine::prefix_weight_layout("test/hip/gfx1201", type, dense);
        store.open(paths, key, 65536, 3, true);
        CHECK(store);
    };
    {
        Archive store;
        scoped(store, 0, true);
        save(store, {19, 20});
    }
    for (int type : {0, ik2::coda::kTypeIQ4_NL, ik2::coda::kTypeNVFP4}) for (bool dense : {false, true}) {
        Archive store;
        scoped(store, type, dense);
        auto hit = store.load({19, 20}, 0, layout);
        CHECK(hit.length == (type == 0 && dense ? 2u : 0u));
    }
    setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 1);
    {
        Archive store;
        scoped(store, 0, true);
        CHECK(!store.load({19, 20}, 0, layout).length);
    }
    setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 1);
    setenv("TINTERO_PREFIX_SCOPE", "two", 1);
    {
        Archive store;
        scoped(store, 0, true);
        CHECK(!store.load({19, 20}, 0, layout).length);
    }
    std::puts("PASS resolved Mini profiles for scoped whole snapshots");
}
