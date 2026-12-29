#pragma once

// Private local files shared by the persistent prefix caches: checksums, file access that
// refuses links and other users' files, the directory lock and the engine fingerprint.
#if defined(_WIN32) || defined(__linux__)
#include "prefix_identity.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <future>
#include <stdexcept>
#include <string_view>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
extern char** environ;
#endif

namespace tintero::files {
namespace fs = std::filesystem;
constexpr size_t io_block = size_t(1) << 26;

// A local cache for one executable in a private directory: never use these sums for authentication.
inline uint64_t digest(const void* data, size_t bytes, uint64_t seed = 0) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t lane[4] = {seed ^ 0x9e3779b97f4a7c15ull, seed + bytes, ~seed, seed * 0xbf58476d1ce4e5b9ull + 1};
    size_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
        for (int k = 0; k < 4; ++k) {
            uint64_t word;
            std::memcpy(&word, p + i + 8 * k, 8);
            lane[k] = (lane[k] ^ word) * 0x9e3779b97f4a7c15ull;
            lane[k] ^= lane[k] >> 31;
        }
    }
    uint64_t h = bytes;
    for (uint64_t v : lane) {
        h = (h ^ v) * 0xbf58476d1ce4e5b9ull;
        h ^= h >> 29;
    }
    for (; i < bytes; ++i) h = (h ^ p[i]) * 0x94d049bb133111ebull;
    return h ^ (h >> 32);
}

template <class T> inline uint64_t digest(const std::vector<T>& v, uint64_t seed = 0) {
    return digest(v.data(), v.size() * sizeof(T), seed);
}

inline size_t common(const std::vector<int>& a, const std::vector<int>& b, size_t limit) {
    limit = std::min({limit, a.size(), b.size()});
    return size_t(std::mismatch(a.begin(), a.begin() + limit, b.begin()).first - a.begin());
}

struct Closer {
    void operator()(FILE* f) const { if (f) std::fclose(f); }
};
using File = std::unique_ptr<FILE, Closer>;
enum class Mode { Read, Update, Create };

#ifdef _WIN32
inline bool plain(const fs::path& path, bool directory) {
    const DWORD a = GetFileAttributesW(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_REPARSE_POINT) &&
           bool(a & FILE_ATTRIBUTE_DIRECTORY) == directory;
}
#endif

// Files nobody else can read (POSIX), never through a link.
inline File open_file(const fs::path& path, Mode mode) {
#ifdef _WIN32
    if (mode != Mode::Create && !plain(path, false)) return File(nullptr);
    const int flags = _O_BINARY | _O_NOINHERIT |
                      (mode == Mode::Read ? _O_RDONLY : mode == Mode::Update ? _O_RDWR : (_O_WRONLY | _O_CREAT | _O_EXCL));
    int fd = -1;
    if (_wsopen_s(&fd, path.c_str(), flags, _SH_DENYWR, _S_IREAD | _S_IWRITE)) return File(nullptr);
    FILE* f = _fdopen(fd, mode == Mode::Read ? "rb" : mode == Mode::Update ? "r+b" : "wb");
    if (!f) _close(fd);
    return File(f);
#else
    const int flags = O_CLOEXEC | O_NOFOLLOW |
                      (mode == Mode::Read ? O_RDONLY : mode == Mode::Update ? O_RDWR : (O_WRONLY | O_CREAT | O_EXCL));
    const int fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0) return File(nullptr);
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0077) || st.st_nlink != 1) {
        close(fd);
        return File(nullptr);
    }
    FILE* f = fdopen(fd, mode == Mode::Read ? "rb" : mode == Mode::Update ? "r+b" : "wb");
    if (!f) close(fd);
    return File(f);
#endif
}

inline bool seek(FILE* f, uint64_t at) {
#ifdef _WIN32
    return !_fseeki64(f, int64_t(at), SEEK_SET);
#else
    return !fseeko(f, off_t(at), SEEK_SET);
#endif
}

inline bool read_all(FILE* f, void* data, size_t bytes) {
    auto* p = static_cast<uint8_t*>(data);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(io_block, bytes - done);
        if (std::fread(p + done, 1, n, f) != n) return false;
        done += n;
    }
    return true;
}

inline bool write_all(FILE* f, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(io_block, bytes - done);
        if (std::fwrite(p + done, 1, n, f) != n) return false;
        done += n;
    }
    return true;
}

inline bool commit(FILE* f) {
    if (std::fflush(f)) return false;
#ifdef _WIN32
    return !_commit(_fileno(f));
#else
    return !fsync(fileno(f));
#endif
}

inline void check_directory(const fs::path& dir) {
#ifdef _WIN32
    if (!plain(dir, true)) throw std::runtime_error("use an existing local directory");
#else
    struct stat st{};
    if (lstat(dir.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0077))
        throw std::runtime_error("use an existing private directory (0700)");
#endif
}

// One engine per directory, held for its lifetime (released by the system if it is killed).
struct Lock {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~Lock() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
    bool take(const fs::path& dir) {
        handle = CreateFileW((dir / L"tintero-archive.lock").c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                             OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        return handle != INVALID_HANDLE_VALUE;
    }
#else
    int fd = -1;
    ~Lock() { if (fd >= 0) close(fd); }
    bool take(const fs::path& dir) {
        fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        return fd >= 0 && !flock(fd, LOCK_EX | LOCK_NB);
    }
#endif
};

inline fs::path executable() {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!n || n >= path.size()) throw std::runtime_error("cannot identify the engine");
    path.resize(n);
    return path;
#else
    return fs::read_symlink("/proc/self/exe");
#endif
}

// Settings that size caches or print diagnostics. None of them changes the format of the saved state. They can
// move experts between VRAM, RAM and disk, which already varies with the memory free at startup. What they can
// change beyond that (prefill chunk, split kernel, serial or batch serving) is part of the caller's layout.
inline bool sizing_setting(std::string_view s) {
    for (std::string_view name : {"TINTERO_QWEN4_VRAM_RESERVE_MIB=", "TINTERO_QWEN4_HOST_CACHE_MIB=",
                                  "TINTERO_QWEN4_SLOT_PARK_MIB=", "TINTERO_QWEN4_SLOT_DISK_MIB=",
                                  "TINTERO_QWEN4_CACHE_SLOTS=", "TINTERO_QWEN4_BATCH_TRACE="})
        if (s.starts_with(name)) return true;
    return false;
}

// The engine, the weights and the settings that shape the saved state.
inline uint64_t fingerprint(const std::vector<std::string>& shards, std::string config) {
    auto add_file = [&](const fs::path& path) {
        const auto name = fs::absolute(path).u8string();
        config += '/';
        config.append(name.begin(), name.end());
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open model or binary");
        BY_HANDLE_FILE_INFORMATION info{};
        FILE_BASIC_INFO times{};
        const bool ok = GetFileInformationByHandle(file, &info) &&
                        GetFileInformationByHandleEx(file, FileBasicInfo, &times, sizeof times);
        CloseHandle(file);
        if (!ok || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
            throw std::runtime_error("cannot identify model or binary");
        for (auto v : {info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow,
                       info.nFileSizeHigh, info.nFileSizeLow})
            config += "/" + std::to_string(v);
        config += "/" + std::to_string(times.LastWriteTime.QuadPart) + "/" + std::to_string(times.ChangeTime.QuadPart);
#else
        struct stat st{};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode)) throw std::runtime_error("cannot identify model or binary");
        for (auto v : {uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
                       uint64_t(st.st_mtim.tv_sec), uint64_t(st.st_mtim.tv_nsec),
                       uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec)})
            config += "/" + std::to_string(v);
#endif
    };
    add_file(executable());
    for (const auto& path : shards) add_file(fs::path(path));
    prefix_identity::append_scope(config);
#ifdef _WIN32
    char** env = _environ;
#else
    char** env = environ;
#endif
    std::vector<std::string_view> settings;
    for (char** p = env; p && *p; ++p) {
        std::string_view s(*p);
        if (s.starts_with("IK2_POP_OUT=") || s.starts_with("IK2_WARM=") || sizing_setting(s)) continue;
        if (s.starts_with("IK2_") || s.starts_with("TINTERO_IK2_") || s.starts_with("TINTERO_QWEN4_"))
            settings.push_back(s);
    }
    std::sort(settings.begin(), settings.end());
    for (auto s : settings) {
        config += '\0';
        config += s;
    }
    return digest(config.data(), config.size());
}

inline size_t setting(const char* name, size_t fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    std::string_view s(value);
    size_t n = 0;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() || !n)
        throw std::runtime_error(std::string("set a positive ") + name);
    return n;
}

} // namespace tintero::files
#endif
