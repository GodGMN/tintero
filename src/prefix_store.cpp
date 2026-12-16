#include "prefix_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <list>
#include <string_view>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

namespace tintero {
namespace {
using Bytes = PrefixStore::Bytes;
using File = std::unique_ptr<FILE, int (*)(FILE*)>;
using Clock = std::chrono::steady_clock;

File temporary_file(const std::filesystem::path& directory) {
    auto path = (directory / "tintero-prefix-XXXXXX").native();
#ifdef _WIN32
    int fd = -1;
    if (_wmktemp_s(path.data(), path.size() + 1) ||
        _wsopen_s(&fd, path.c_str(), _O_RDWR | _O_BINARY | _O_CREAT | _O_EXCL | _O_TEMPORARY | _O_NOINHERIT,
                  _SH_DENYRW, _S_IREAD | _S_IWRITE)) return {nullptr, std::fclose};
    FILE* file = _fdopen(fd, "w+b");
    if (!file) _close(fd);
#else
    const int fd = mkstemp(path.data());
    if (fd < 0) return {nullptr, std::fclose};
    FILE* file = unlink(path.c_str()) == 0 ? fdopen(fd, "w+b") : nullptr;
    if (!file) close(fd);
#endif
    return {file, std::fclose};
}

// Files never cross process boundaries. Keep the expected digest in memory.
size_t digest(const Bytes& data) {
    return std::hash<std::string_view>{}({reinterpret_cast<const char*>(data.data()), data.size()});
}

struct Snapshot {
    File file{nullptr, std::fclose};
    size_t hash = 0;
};

Snapshot write_snapshot(const std::filesystem::path& directory, Bytes data) {
    auto file = temporary_file(directory);
    if (!file || std::fwrite(data.data(), 1, data.size(), file.get()) != data.size() ||
        std::fflush(file.get()) || std::fseek(file.get(), 0, SEEK_SET)) {
        std::fprintf(stderr, "prefix cache: disk write failed, dropping prefix\n");
        return {};
    }
    return {std::move(file), digest(data)};
}
} // namespace

std::filesystem::path prefix_directory() {
    const char* dir = std::getenv("TINTERO_SLOT_DISK_DIR");
    if (dir && *dir) return dir;
    std::error_code ec;
    auto path = std::filesystem::temp_directory_path(ec);
    return ec ? std::filesystem::path{} : path;
}

struct PrefixStore::Impl {
    struct Entry {
        uint64_t key, used;
        size_t size;
        Bytes data;
        std::future<Snapshot> write;
        bool on_disk() const { return write.valid(); }
    };
    using Entries = std::list<Entry>;
    size_t slots, ram_limit, disk_limit;
    std::filesystem::path directory;
    bool trace;
    Entries entries;

    size_t bytes(bool disk) const {
        size_t total = 0;
        for (const auto& e : entries) if (e.on_disk() == disk) total += e.size;
        return total;
    }

    void wait_for_writer() {
        for (auto& e : entries) if (e.on_disk()) e.write.wait();
    }

    auto find(uint64_t key) {
        return std::find_if(entries.begin(), entries.end(), [key](const Entry& e) { return e.key == key; });
    }

    void spill(Entries::iterator it) {
        if (it->size > disk_limit || directory.empty()) {
            entries.erase(it);
            return;
        }
        while (bytes(true) > disk_limit - it->size) {
            auto oldest = std::find_if(entries.begin(), entries.end(), [](const Entry& e) { return e.on_disk(); });
            if (oldest->used > it->used) {
                entries.erase(it);
                return;
            }
            entries.erase(oldest);
        }
        // Bound in-flight host memory to one pending write. std::async joins
        // on eviction, so no worker can outlive its anonymous file.
        wait_for_writer();
        try {
            it->write = std::async(std::launch::async, write_snapshot, directory, std::move(it->data));
        } catch (const std::exception&) {
            std::fprintf(stderr, "prefix cache: cannot start writer, dropping prefix\n");
            entries.erase(it);
        }
    }
};

PrefixStore::PrefixStore(size_t slots, size_t ram, size_t disk, std::filesystem::path dir, bool trace)
    : impl(new Impl{slots, ram, disk, std::move(dir), trace, {}}) {}
PrefixStore::~PrefixStore() = default;

bool PrefixStore::fits(size_t n) const {
    return impl->slots && n && (n <= impl->ram_limit || n <= impl->disk_limit);
}
// Release RAM victims before allocating a full GPU download. In disk mode
// finish the previous write first so a swap stages at most two payloads.
bool PrefixStore::prepare(size_t n) {
    if (!fits(n)) return false;
    if (impl->disk_limit) {
        impl->wait_for_writer();
    } else {
        while (impl->entries.size() >= impl->slots || ram_bytes() > impl->ram_limit - n)
            impl->entries.pop_front();
    }
    return true;
}
bool PrefixStore::contains(uint64_t key) const { return impl->find(key) != impl->entries.end(); }
size_t PrefixStore::ram_bytes() const { return impl->bytes(false); }
size_t PrefixStore::disk_bytes() const { return impl->bytes(true); }
void PrefixStore::erase(uint64_t key) {
    auto it = impl->find(key);
    if (it != impl->entries.end()) impl->entries.erase(it);
}

void PrefixStore::put(uint64_t key, Bytes data, uint64_t used) {
    erase(key);
    if (!fits(data.size())) return;
    auto& entries = impl->entries;
    auto next = std::find_if(entries.begin(), entries.end(), [used](const auto& e) { return e.used > used; });
    const auto n = data.size();
    auto added = entries.insert(next, Impl::Entry{key, used, n, std::move(data), {}});
    if (entries.size() > impl->slots) {
        if (added == entries.begin()) {
            entries.pop_front();
            return;
        }
        entries.pop_front();
    }
    if (n > impl->ram_limit) impl->spill(added);
    while (ram_bytes() > impl->ram_limit) {
        impl->spill(std::find_if(entries.begin(), entries.end(), [](const auto& e) { return !e.on_disk(); }));
    }
    if (impl->trace)
        std::fprintf(stderr, "prefix cache: parked_bytes=%zu total_parked_bytes=%zu disk_bytes=%zu\n",
                     n, ram_bytes(), disk_bytes());
}

PrefixStore::Bytes PrefixStore::take(uint64_t key) {
    auto it = impl->find(key);
    if (it == impl->entries.end()) return {};
    auto saved = std::move(*it);
    impl->entries.erase(it);
    if (!saved.on_disk()) return std::move(saved.data);
    const auto start = Clock::now();
    try {
        auto snapshot = saved.write.get();
        if (!snapshot.file) return {};
        Bytes data(saved.size);
        if (std::fread(data.data(), 1, saved.size, snapshot.file.get()) == saved.size && digest(data) == snapshot.hash) {
            if (impl->trace)
                std::fprintf(stderr, "prefix cache: disk_restored_bytes=%zu disk_restore_ms=%.3f\n", saved.size,
                             std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            return data;
        }
    } catch (const std::exception&) {
        // Allocation and I/O failures are cache misses.
    }
    std::fprintf(stderr, "prefix cache: disk restore failed, recomputing prefix\n");
    return {};
}
} // namespace tintero
