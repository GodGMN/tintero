#include "../src/ik2/ik2_coda_transcode.hpp"
#include "../src/ik2/ik2_prefix_archive.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>

namespace fs = std::filesystem;
using Archive = tintero::PrefixArchive;
using namespace ik2::engine;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + " at " + std::to_string(__LINE__)); } while (false)

// Two visits to the same sliding layer separated by one global visit.
// Padded row widths stand in for formats with scales and mixed K/V state.
struct Fixture {
    PrefixRows layout;
    std::array<uint8_t, 64 * 9> k{}, v{};
    std::array<std::array<float, 12>, 12> conv{};
    PromptSnap sn;
    Fixture() {
        layout.add_visit(nullptr, nullptr, 3, 5, 2, 4);
        layout.add_visit(k.data(), v.data(), 9, 0, 2, 4);
        layout.add_visit(nullptr, nullptr, 3, 5, 2, 4);
        for (auto& h : conv) sn.h.push_back(h.data());
        sn.kv_k.resize(3);
        sn.kv_v.resize(3);
    }

    void fill(int n) {
        sn.pos = n;
        std::iota(k.begin(), k.end(), 1);
        std::iota(v.begin(), v.end(), 42);
        for (int i = 0; i < 12; ++i) conv[i].fill(float(100 * n + i));
        for (int i : {0, 2}) {
            sn.kv_k[i].assign(15, n + i);
            sn.kv_v[i].assign(15, n + i + 1);
        }
    }
};

int main() {
    using tintero::prefix_identity::cuda_device;
    CHECK(cuda_device("test", 8, 0) != cuda_device("test", 8, 9));
    CHECK(cuda_device("test", 8, 0) != cuda_device("other", 8, 0));
    CHECK(cuda_device("", 8, 0).empty() && cuda_device("test", 0, 0).empty());
    CHECK(!prefix_replay_compatible("gfx1201", nullptr));
    CHECK(!prefix_replay_compatible("gfx1201:xnack-", "1"));
    CHECK(!prefix_replay_compatible("gfx1201", "00"));
    CHECK(prefix_replay_compatible("gfx1201:xnack-", "0"));
    CHECK(prefix_replay_compatible("gfx1200", nullptr));
    Fixture src;
    auto copy = [](uint8_t* d, const uint8_t* s, size_t n) { std::memcpy(d, s, n); };
    auto sync = [] {};
    CHECK(src.layout.state_bytes() == 4 * 15 + 3 * 36 * sizeof(float));
    CHECK(src.layout(16) == std::vector<size_t>({144,144}));
    src.fill(16);
    auto first = src.layout.capture(src.sn, 0, 8, false, copy, sync);
    CHECK(first.state.empty() && first.rows.size() == 8 * 18);
    auto last = src.layout.capture(src.sn, 8, 16, true, copy, sync);
    CHECK(last.state.size() == src.layout.state_bytes());
    // A truncated state cannot queue a partial upload or change an existing mark.
    Archive::Hit short_hit;
    short_hit.length = 16;
    short_hit.data.resize(src.layout.state_bytes() + 16 * 18 - 1);
    auto unexpected = [](auto...) { throw std::runtime_error("unexpected upload"); };
    CHECK(!src.layout.restore(src.sn, short_hit, unexpected, unexpected));
    CHECK(src.sn.pos == 16);
    CHECK(last.rows[0] == src.k[72] && last.rows[72] == src.v[72]);
    CHECK(!src.layout.restore(src.sn, Archive::Hit{16, {0}, {}}, copy, sync));
    src.sn.discard_windows();
    CHECK(src.sn.pos == -1 && src.sn.kv_v[2].capacity() == 0 && src.sn.kv_k[0].capacity() == 0);

#if defined(__linux__) || defined(_WIN32)
    const auto dir = fs::temp_directory_path() / ("ik2-points-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{dir};
#ifndef _WIN32
    fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace);
#endif
    const auto model = dir / "model";
    std::ofstream(model) << "fixture";
    auto env = [](const char* name, const std::string& value) {
#ifdef _WIN32
        _putenv_s(name, value.c_str());
#else
        if (value.empty()) unsetenv(name);
        else setenv(name, value.c_str(), 1);
#endif
    };
    env("TINTERO_PREFIX_SCOPE", "");
    env("TINTERO_PREFIX_PERSIST_DIR", dir.string());
    env("TINTERO_PREFIX_PERSIST_MIB", "1");
    env("TINTERO_PREFIX_PERSIST_STEP", "");
    env("IK2_PREFIX_STEP", "16");
    env("ROCBLAS_USE_HIPBLASLT", "0");
    env("IK2_KV", "fp4-global");
    env("IK2_TRANSCODE_CODA", "auto");
    std::vector<int> prompt(49);
    std::iota(prompt.begin(), prompt.end(), 11);
    auto open = [&](Archive& store, const char* device = "hip/test", int coda_type = 0, bool dense_q8 = true) {
        store.open({model.string()}, prefix_archive_layout("inkling/fixture", device, coda_type, dense_q8),
                   64, src.layout.state_bytes(), true, 16);
        CHECK(store);
    };
    size_t downloaded = 0;
    {
        Archive store;
        open(store);
        Archive::Source source;
        for (int pos : {16, 32, 48}) {
            src.fill(pos);
            source = store.save(prompt, pos, std::cref(src.layout), [&](size_t a, size_t b, bool end) {
                downloaded += (b - a) * 18;
                return src.layout.capture(src.sn, a, b, end, copy, sync);
            }, source);
            CHECK(source && source->length == size_t(pos));
        }
    }
    CHECK(downloaded == 48 * 18);
    // Same device, model and environment, different resolved loader decisions.
    auto expect_miss = [&](int coda_type, bool dense_q8) {
        Archive changed;
        open(changed, "hip/test", coda_type, dense_q8);
        CHECK(!changed.load(prompt, 0, std::cref(src.layout)).length);
    };
    expect_miss(ik2::coda::kTypeIQ4_NL, true);
    expect_miss(ik2::coda::kTypeNVFP4, true);
    expect_miss(0, false);
    env("TINTERO_PREFIX_SCOPE", "one");
    expect_miss(0, true);
    env("TINTERO_PREFIX_SCOPE", "");
    {
        Archive store;
        open(store);
        Fixture target;
        auto read = [&](auto ids, size_t reused = 0) { return store.load(ids, reused, std::cref(target.layout)); };
        CHECK(read(prompt).length == 48);
        CHECK(read(prompt, 48).length == 0);
        auto edit = prompt;
        edit[32]++;
        auto hit = read(edit);
        CHECK(hit.length == 32 && !hit.source);
        target.sn.logits = {1, 2};
        CHECK(target.layout.restore(target.sn, hit, copy, sync));
        src.fill(32);
        CHECK(target.sn.pos == 32 && target.sn.logits.empty());
        CHECK(target.sn.kv_k == src.sn.kv_k && target.sn.kv_v == src.sn.kv_v);
        CHECK(std::equal(target.k.begin(), target.k.begin() + 288, src.k.begin()));
        CHECK(std::equal(target.v.begin(), target.v.begin() + 288, src.v.begin()));
        CHECK(target.k[288] == 0 && target.v[288] == 0);
        for (int i = 0; i < 12; ++i) {
            const int n = i % 4 < 2 ? 6 : 12;
            CHECK(std::equal(target.conv[i].begin(), target.conv[i].begin() + n, src.conv[i].begin()));
        }
        edit.resize(32);
        CHECK(read(edit).length == 16);
        edit[15]++;
        CHECK(!read(edit).length);
    }
    {
        Archive changed;
        open(changed, "hip/other-device");
        CHECK(!changed.load(prompt, 0, std::cref(src.layout)).length);
    }
    env("ROCBLAS_USE_HIPBLASLT", "1");
    {
        Archive changed;
        open(changed);
        CHECK(!changed.load(prompt, 0, std::cref(src.layout)).length);
    }
    env("ROCBLAS_USE_HIPBLASLT", "0");
    env("IK2_PREFIX_STEP", "32");
    {
        Archive changed;
        open(changed);
        CHECK(!changed.load(prompt, 0, std::cref(src.layout)).length);
    }
    env("IK2_PREFIX_STEP", "16");
    for (auto name : {"IK2_KV", "ROCBLAS_USE_HIPBLASLT_BATCHED", "ROCBLAS_DEFAULT_ATOMICS_MODE",
                      "HIPBLASLT_TUNING_OVERRIDE_FILE", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE"}) {
        const char* old = std::getenv(name);
        const std::string before = old ? old : "";
        env(name, before + "-changed");
        Archive changed;
        open(changed);
        CHECK(!changed.load(prompt, 0, std::cref(src.layout)).length);
        env(name, before);
    }

    // A damaged last append must never reach the device. The previous mark survives.
    fs::path file;
    for (const auto& entry : fs::directory_iterator(dir))
        if (entry.path().extension() == ".bin") {
            CHECK(file.empty());
            file = entry.path();
        }
    CHECK(!file.empty());
    {
        Archive store;
        open(store);
        CHECK(store.load(prompt, 0, std::cref(src.layout)).length == 48);
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(-1, std::ios::end);
        const int byte = f.get();
        CHECK(byte != std::char_traits<char>::eof());
        f.seekp(-1, std::ios::end);
        f.put(char(byte ^ 1));
        f.close();
        CHECK(f);
        CHECK(!store.load(prompt, 0, std::cref(src.layout)).length);
    }
    {
        Archive recovered;
        open(recovered);
        CHECK(recovered.load(prompt, 0, std::cref(src.layout)).length == 32);
    }
    // Same path, different weights.
    std::ofstream(model, std::ios::app) << "changed";
    Archive replaced;
    open(replaced);
    CHECK(!replaced.load(prompt, 0, std::cref(src.layout)).length);
#endif
}
