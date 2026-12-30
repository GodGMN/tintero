#include "persistent_prefix.hpp"
#include "prefix_identity.hpp"

#include <cstdio>
#include <cstdlib>
#ifdef __linux__
#include <algorithm>
#include <charconv>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <future>
#include <string_view>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tintero {
#ifdef __linux__
namespace {
namespace fs = std::filesystem;
using File = std::unique_ptr<FILE, int (*)(FILE*)>;
using Clock = std::chrono::steady_clock;
constexpr int64_t lifetime = 7 * 86400;
constexpr size_t max_entries = 64;
constexpr char pending[] = "tintero-prefix-v1.pending";

struct Header {
    uint64_t identity, length, boundary, vocab, bytes, checksum;
};

// This is a local cache for one executable in a private directory. Never
// accept snapshots from other users or use the checksum for authentication.
uint64_t digest(const void* ptr, size_t bytes) {
    return std::hash<std::string_view>{}({static_cast<const char*>(ptr), bytes});
}

template<typename T> uint64_t digest(const std::vector<T>& v) {
    return digest(v.data(), v.size() * sizeof(T));
}

uint64_t checksum(const Header& h, const std::vector<int>& ids, const std::vector<float>& logits,
                  const PersistentPrefixes::Bytes& data) {
    uint64_t parts[] = {h.identity, h.length, h.boundary, h.vocab, h.bytes,
                        digest(ids), digest(logits), digest(data)};
    return digest(parts, sizeof(parts));
}

uint64_t fingerprint(const std::vector<std::string>& shards, std::string config) {
    auto add_file = [&](const char* path) {
        struct stat st{};
        if (stat(path, &st) || !S_ISREG(st.st_mode)) throw std::runtime_error("cannot identify model or binary");
        for (auto v : {uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
                       uint64_t(st.st_mtim.tv_sec), uint64_t(st.st_mtim.tv_nsec),
                       uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec)})
            config += "/" + std::to_string(v);
    };
    add_file("/proc/self/exe");
    for (const auto& path : shards) add_file(path.c_str());
    prefix_identity::append_scope(config);
    std::vector<std::string_view> settings;
    for (char** p = environ; *p; ++p) {
        std::string_view s(*p);
        if (s.starts_with("IK2_POP_OUT=") || s.starts_with("IK2_WARM=")) continue;
        if (s.starts_with("IK2_") || s.starts_with("TINTERO_IK2_") || s.starts_with("TINTERO_QWEN4_"))
            settings.push_back(s);
    }
    std::sort(settings.begin(), settings.end());
    for (auto s : settings) { config += '\0'; config += s; }
    return digest(config.data(), config.size());
}

struct Entry {
    std::string name;
    size_t size;
    timespec used;
};
// futimens(fd, nullptr) can round multiple accesses to the same kernel tick.
void touch(int fd) {
    timespec times[2]{};
    times[0].tv_nsec = UTIME_OMIT;
    if (!clock_gettime(CLOCK_REALTIME, &times[1])) futimens(fd, times);
}

bool private_file(const struct stat& st) {
    return S_ISREG(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 0077) && st.st_nlink == 1;
}
bool snapshot_name(std::string_view name) {
    constexpr std::string_view prefix = "tintero-prefix-v1-";
    return name.starts_with(prefix) && name.size() == prefix.size() + 16 &&
           name.find_first_not_of("0123456789abcdef", prefix.size()) == std::string_view::npos;
}
} // namespace

struct PersistentPrefixes::Impl {
    int dir = -1;
    size_t budget = 0, context = 0, vocab = 0;
    uint64_t identity = 0;
    std::future<void> writer;

    ~Impl() {
        drain();
        if (dir >= 0) close(dir);
    }

    void drain() {
        if (writer.valid()) writer.get();
    }

    // The directory lock is held for the engine lifetime. Across model
    // switches the same budget covers all identities, including older builds.
    std::vector<Entry> prune(size_t incoming = 0) {
        std::vector<Entry> entries;
        auto now = std::time(nullptr);
        for (const auto& item : fs::directory_iterator("/proc/self/fd/" + std::to_string(dir))) {
            auto name = item.path().filename().string();
            if (!snapshot_name(name)) continue;
            struct stat st{};
            if (fstatat(dir, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) || !private_file(st)) continue;
            if (st.st_mtime <= now - lifetime || st.st_size < off_t(sizeof(Header))) {
                if (unlinkat(dir, name.c_str(), 0)) throw std::runtime_error("cannot expire snapshot");
                continue;
            }
            entries.push_back({name, size_t(st.st_size), st.st_mtim});
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return a.used.tv_sec != b.used.tv_sec ? a.used.tv_sec > b.used.tv_sec : a.used.tv_nsec > b.used.tv_nsec;
        });
        size_t left = budget - incoming, keep = 0;
        for (auto& e : entries) {
            if (keep < max_entries - (incoming != 0) && e.size <= left) {
                left -= e.size;
                if (&entries[keep] != &e) entries[keep] = std::move(e);
                ++keep;
            } else if (unlinkat(dir, e.name.c_str(), 0)) throw std::runtime_error("cannot evict snapshot");
        }
        entries.resize(keep);
        return entries;
    }

    File read_file(const Entry& e) const {
        int fd = openat(dir, e.name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        struct stat st{};
        FILE* file = nullptr;
        if (fd >= 0 && !fstat(fd, &st) && private_file(st) && size_t(st.st_size) == e.size)
            file = fdopen(fd, "rb");
        if (!file && fd >= 0) close(fd);
        return File(file, std::fclose);
    }

    Hit load(const std::vector<int>& prompt, size_t best, const Layout& expected) {
        drain();
        const auto start = Clock::now();
        File chosen(nullptr, std::fclose);
        Header saved{};
        std::vector<int> ids;
        for (const auto& e : prune()) {
            auto file = read_file(e);
            Header h{};
            if (!file || std::fread(&h, sizeof(h), 1, file.get()) != 1 || h.identity != identity ||
                h.length <= best || h.length > prompt.size() || h.length > context ||
                h.boundary >= h.length || h.vocab != vocab || !h.bytes) continue;
            const size_t meta = sizeof(h) + h.length * sizeof(int) + vocab * sizeof(float);
            if (meta >= e.size || h.bytes != e.size - meta || h.bytes != expected(h.length, h.boundary)) continue;
            std::vector<int> tokens(h.length);
            if (std::fread(tokens.data(), sizeof(int), h.length, file.get()) != h.length ||
                !std::equal(tokens.begin(), tokens.end(), prompt.begin())) continue;
            chosen = std::move(file);
            saved = h;
            ids = std::move(tokens);
            best = h.length;
        }
        if (!chosen) return {};
        Hit hit{best, saved.boundary, std::vector<float>(vocab), Bytes(saved.bytes)};
        if (std::fread(hit.logits.data(), sizeof(float), vocab, chosen.get()) != vocab ||
            std::fread(hit.data.data(), 1, saved.bytes, chosen.get()) != saved.bytes ||
            checksum(saved, ids, hit.logits, hit.data) != saved.checksum) {
            std::fprintf(stderr, "persistent prefix: corrupt snapshot, recomputing\n");
            return {};
        }
        touch(fileno(chosen.get()));
        std::fprintf(stderr, "persistent prefix: loaded_tokens=%zu bytes=%zu read_ms=%.3f\n", best, hit.data.size(),
                     std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        return hit;
    }

    void write(const std::vector<int>& ids, size_t boundary, const std::vector<float>& logits, const Bytes& data) {
        Header h{identity, ids.size(), boundary, vocab, data.size(), 0};
        h.checksum = checksum(h, ids, logits, data);
        uint64_t key[] = {identity, digest(ids)};
        char name[64];
        std::snprintf(name, sizeof(name), "tintero-prefix-v1-%016llx", (unsigned long long)digest(key, sizeof(key)));
        prune(sizeof(h) + ids.size() * sizeof(int) + vocab * sizeof(float) + data.size());
        int fd = openat(dir, pending, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) throw std::runtime_error("cannot create snapshot");
        File file(fdopen(fd, "wb"), std::fclose);
        if (!file) close(fd);
        if (!file || std::fwrite(&h, sizeof(h), 1, file.get()) != 1 ||
            std::fwrite(ids.data(), sizeof(int), ids.size(), file.get()) != ids.size() ||
            std::fwrite(logits.data(), sizeof(float), vocab, file.get()) != vocab ||
            std::fwrite(data.data(), 1, data.size(), file.get()) != data.size() ||
            std::fflush(file.get())) {
            unlinkat(dir, pending, 0);
            throw std::runtime_error("cannot write snapshot");
        }
        touch(fd);
        if (fsync(fd) || std::fclose(file.release()) || renameat(dir, pending, dir, name)) {
            unlinkat(dir, pending, 0);
            throw std::runtime_error("cannot publish snapshot");
        }
        fsync(dir);
        std::fprintf(stderr, "persistent prefix: saved_tokens=%zu bytes=%zu\n", ids.size(), data.size());
    }
};
#else
struct PersistentPrefixes::Impl {};
#endif

PersistentPrefixes::PersistentPrefixes() = default;
PersistentPrefixes::~PersistentPrefixes() = default;

void PersistentPrefixes::open(const std::vector<std::string>& shards, const std::string& layout,
                              size_t context, size_t vocab, bool supported) {
    const char* path = std::getenv("TINTERO_PREFIX_PERSIST_DIR");
    if (!path || !*path) return;
#ifdef __linux__
    try {
        if (!supported) throw std::runtime_error("unsupported engine configuration");
        auto p = std::make_unique<Impl>();
        const char* value = std::getenv("TINTERO_PREFIX_PERSIST_MIB");
        std::string_view s(value ? value : "");
        size_t mib = 0;
        const auto parsed = std::from_chars(s.data(), s.data() + s.size(), mib);
        if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() || !mib || mib > (SIZE_MAX >> 20))
            throw std::runtime_error("set a positive TINTERO_PREFIX_PERSIST_MIB");
        p->budget = mib << 20;
        p->context = context;
        p->vocab = vocab;
        p->identity = fingerprint(shards, layout + "/" + std::to_string(context) + "/" + std::to_string(vocab));
        p->dir = ::open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        struct stat st{};
        if (p->dir < 0 || fstat(p->dir, &st) || st.st_uid != geteuid() || (st.st_mode & 0077))
            throw std::runtime_error("use an existing private directory (0700)");
        if (flock(p->dir, LOCK_EX | LOCK_NB)) throw std::runtime_error("cache directory busy");
        unlinkat(p->dir, pending, 0);
        p->prune();
        impl = std::move(p);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "persistent prefix disabled: %s\n", e.what());
    }
#else
    std::fprintf(stderr, "persistent prefix disabled: requires Linux\n");
#endif
}

PersistentPrefixes::Hit PersistentPrefixes::load(const std::vector<int>& prompt, size_t reused, const Layout& expected) {
#ifdef __linux__
    if (impl && reused < prompt.size()) {
        try { return impl->load(prompt, reused, expected); }
        catch (const std::exception& e) { std::fprintf(stderr, "persistent prefix: %s\n", e.what()); }
    }
#endif
    return {};
}

void PersistentPrefixes::save(const std::vector<int>& prompt, size_t boundary, const std::vector<float>& logits,
                              size_t bytes, const std::function<Bytes()>& capture) {
#ifdef __linux__
    if (!impl || !bytes || prompt.empty() || prompt.size() > impl->context || boundary >= prompt.size() ||
        logits.size() != impl->vocab || bytes > impl->budget ||
        sizeof(Header) + prompt.size() * sizeof(int) + logits.size() * sizeof(float) > impl->budget - bytes) return;
    try {
        impl->drain();
        auto data = capture();
        if (data.size() != bytes) return;
        impl->writer = std::async(std::launch::async, [p = impl.get(), prompt, boundary, logits, data = std::move(data)] {
            try { p->write(prompt, boundary, logits, data); }
            catch (const std::exception& e) { std::fprintf(stderr, "persistent prefix: %s\n", e.what()); }
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "persistent prefix: %s\n", e.what());
    }
#endif
}

} // namespace tintero
