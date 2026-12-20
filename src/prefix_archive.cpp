#include "prefix_archive.hpp"

#include <cstdio>
#include <cstdlib>
#if defined(_WIN32) || defined(__linux__)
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
#endif

namespace tintero {
#if defined(_WIN32) || defined(__linux__)
namespace {
namespace fs = std::filesystem;
using Bytes = PrefixArchive::Bytes;
using Clock = std::chrono::steady_clock;
constexpr std::string_view file_prefix = "tintero-archive-v1-";
constexpr std::string_view file_suffix = ".bin";
constexpr std::string_view pending_suffix = ".pending";
constexpr std::array<char, 8> file_magic{'T', 'N', 'T', 'A', 'R', 'C', 'H', '1'};
constexpr uint64_t segment_magic = 0x31544e454d474553ull;  // "SEGMENT1"
constexpr auto lifetime = std::chrono::hours(7 * 24);
constexpr size_t max_files = 64;
constexpr size_t io_block = size_t(1) << 26;
constexpr size_t segment_tokens = 4096;   // rows copied and written at a time (~50 MB for Qwen4 35B)

// A file: FileHeader, then segments. A segment: SegmentHeader, the bytes of each piece's rows,
// the token ids [from, to), the state at `to` if any, then each piece's rows [from, to).
struct FileHeader {
    std::array<char, 8> magic;
    uint64_t identity, state_bytes, pieces, check;
};
struct SegmentHeader {
    uint64_t magic, from, to, state, state_check, rows_check, ids_check, check;
};

// A local cache for one executable in a private directory: never use these sums for authentication.
uint64_t digest(const void* data, size_t bytes, uint64_t seed = 0) {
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

template <class T> uint64_t digest(const std::vector<T>& v, uint64_t seed = 0) {
    return digest(v.data(), v.size() * sizeof(T), seed);
}

uint64_t header_check(const FileHeader& h) { return digest(&h, offsetof(FileHeader, check)); }
uint64_t header_check(const SegmentHeader& h, const std::vector<uint64_t>& parts) {
    return digest(parts, digest(&h, offsetof(SegmentHeader, check)));
}

size_t common(const std::vector<int>& a, const std::vector<int>& b, size_t limit) {
    limit = std::min({limit, a.size(), b.size()});
    return size_t(std::mismatch(a.begin(), a.begin() + limit, b.begin()).first - a.begin());
}

struct Closer {
    void operator()(FILE* f) const { if (f) std::fclose(f); }
};
using File = std::unique_ptr<FILE, Closer>;
enum class Mode { Read, Update, Create };

#ifdef _WIN32
bool plain(const fs::path& path, bool directory) {
    const DWORD a = GetFileAttributesW(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_REPARSE_POINT) &&
           bool(a & FILE_ATTRIBUTE_DIRECTORY) == directory;
}
#endif

// Files nobody else can read (POSIX), never through a link.
File open_file(const fs::path& path, Mode mode) {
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

bool seek(FILE* f, uint64_t at) {
#ifdef _WIN32
    return !_fseeki64(f, int64_t(at), SEEK_SET);
#else
    return !fseeko(f, off_t(at), SEEK_SET);
#endif
}

bool read_all(FILE* f, void* data, size_t bytes) {
    auto* p = static_cast<uint8_t*>(data);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(io_block, bytes - done);
        if (std::fread(p + done, 1, n, f) != n) return false;
        done += n;
    }
    return true;
}

bool write_all(FILE* f, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(io_block, bytes - done);
        if (std::fwrite(p + done, 1, n, f) != n) return false;
        done += n;
    }
    return true;
}

bool commit(FILE* f) {
    if (std::fflush(f)) return false;
#ifdef _WIN32
    return !_commit(_fileno(f));
#else
    return !fsync(fileno(f));
#endif
}

void check_directory(const fs::path& dir) {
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

fs::path executable() {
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

// The engine, the weights and the settings that shape the saved state.
uint64_t fingerprint(const std::vector<std::string>& shards, std::string config) {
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
#ifdef _WIN32
    char** env = _environ;
#else
    char** env = environ;
#endif
    std::vector<std::string_view> settings;
    for (char** p = env; p && *p; ++p) {
        std::string_view s(*p);
        if (s.starts_with("IK2_POP_OUT=") || s.starts_with("IK2_WARM=")) continue;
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

size_t setting(const char* name, size_t fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    std::string_view s(value);
    size_t n = 0;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() || !n)
        throw std::runtime_error(std::string("set a positive ") + name);
    return n;
}

bool archive_name(std::string_view name) {
    if (!name.starts_with(file_prefix) || !name.ends_with(file_suffix) ||
        name.size() != file_prefix.size() + 16 + file_suffix.size()) return false;
    const auto hex = name.substr(file_prefix.size(), 16);
    return hex.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

struct Segment {
    uint64_t from = 0, to = 0, offset = 0, end = 0, state_check = 0, rows_check = 0;
    bool state = false;
    std::vector<uint64_t> parts;
};

struct Entry {
    std::string name;
    uint64_t size = 0;
    fs::file_time_type used{};
    bool ours = false;
    uint64_t pieces = 0;
    std::vector<int> ids;
    std::vector<Segment> segments;
    PrefixArchive::Source source;
    uint64_t end() const { return segments.empty() ? 0 : segments.back().to; }
};

// One segment for the writer: its header and ids are filled in, the sums by the writer.
struct Job {
    fs::path path, publish;
    bool create = false;
    uint64_t offset = 0;      // where an appended segment starts (the index's end of the file)
    FileHeader file{};
    SegmentHeader head{};
    std::vector<uint64_t> parts;
    std::vector<int> ids;
    PrefixArchive::Rows rows;
};
struct Written {
    bool ok = false;
    uint64_t state_check = 0, rows_check = 0;
};

// The sum of a segment's rows, piece by piece (as load reads them).
uint64_t rows_digest(const Bytes& rows, const std::vector<uint64_t>& parts) {
    uint64_t check = 0, at = 0;
    for (uint64_t n : parts) {
        check = digest(rows.data() + at, size_t(n), check);
        at += n;
    }
    return check;
}

Written write_segment(Job& job) {
    Written w;
    w.state_check = digest(job.rows.state);
    w.rows_check = rows_digest(job.rows.rows, job.parts);
    job.head.state_check = w.state_check;
    job.head.rows_check = w.rows_check;
    job.head.ids_check = digest(job.ids);
    job.head.check = header_check(job.head, job.parts);
    File f = open_file(job.path, job.create ? Mode::Create : Mode::Update);
    if (!f || (!job.create && !seek(f.get(), job.offset)) ||
        (job.create && !write_all(f.get(), &job.file, sizeof job.file)) ||
        !write_all(f.get(), &job.head, sizeof job.head) ||
        !write_all(f.get(), job.parts.data(), job.parts.size() * sizeof(uint64_t)) ||
        !write_all(f.get(), job.ids.data(), job.ids.size() * sizeof(int)) ||
        !write_all(f.get(), job.rows.state.data(), job.rows.state.size()) ||
        !write_all(f.get(), job.rows.rows.data(), job.rows.rows.size()) || !commit(f.get())) {
        std::fprintf(stderr, "prefix archive: cannot write %zu..%zu\n", size_t(job.head.from), size_t(job.head.to));
        return w;
    }
    f.reset();
    if (!job.publish.empty()) {
        std::error_code ec;
        fs::rename(job.path, job.publish, ec);
        if (ec) {
            std::fprintf(stderr, "prefix archive: cannot publish a conversation\n");
            return w;
        }
    }
    std::fprintf(stderr, "prefix archive: saved_tokens=%zu..%zu bytes=%zu\n", size_t(job.head.from),
                 size_t(job.head.to), job.rows.state.size() + job.rows.rows.size());
    w.ok = true;
    return w;
}
} // namespace

struct PrefixArchive::Impl {
    fs::path dir;
    Lock lock;
    uint64_t identity = 0, budget = 0, state_bytes = 0;
    size_t context = 0, step = 0;
    std::vector<Entry> entries;
    std::future<Written> writer;
    std::string writing;      // the entry the writer is writing to
    size_t writing_segment = 0;
    bool writing_fresh = false;              // (a new file, still .pending)
    std::vector<std::string> superseded;     // older copies, dropped once the writer's last segment is safe

    ~Impl() { drain(); }

    Entry* find(const std::string& name) {
        for (auto& e : entries) if (e.name == name) return &e;
        return nullptr;
    }

    void drop(std::string name) {
        std::error_code ec;
        fs::remove(dir / name, ec);
        fs::remove(dir / (name + std::string(pending_suffix)), ec);
        std::erase_if(entries, [&](const Entry& e) { return e.name == name; });
    }

    // The writer's last segment: its sums into the index. If it failed, a new file goes and an
    // older one keeps the segments before it.
    void drain() {
        if (!writer.valid()) return;
        Written w;
        try { w = writer.get(); } catch (const std::exception& e) {
            std::fprintf(stderr, "prefix archive: %s\n", e.what());
        }
        Entry* e = find(writing);
        if (e && w.ok && writing_segment < e->segments.size()) {
            e->segments[writing_segment].state_check = w.state_check;
            e->segments[writing_segment].rows_check = w.rows_check;
            for (const auto& old : superseded)
                if (old != writing) drop(old);
        } else if (e) {
            if (writing_fresh) drop(writing);
            else cut(*e, writing_segment);
        }
        superseded.clear();
        writing.clear();
    }

    // Header, segments and ids of a file. A torn last segment (the engine stopped while
    // appending) is cut off; a file of another engine, model or layout only counts for the budget.
    void read_index(Entry& e) {
        File file = open_file(dir / e.name, Mode::Read);
        FileHeader h{};
        if (!file || !read_all(file.get(), &h, sizeof h) || h.magic != file_magic || h.check != header_check(h)) return;
        if (h.identity != identity || h.state_bytes != state_bytes || !h.pieces || h.pieces > 4096) return;
        e.ours = true;
        e.pieces = h.pieces;
        uint64_t at = sizeof h;
        while (at + sizeof(SegmentHeader) <= e.size) {
            SegmentHeader s{};
            std::vector<uint64_t> parts(h.pieces);
            if (!seek(file.get(), at) || !read_all(file.get(), &s, sizeof s) ||
                !read_all(file.get(), parts.data(), parts.size() * sizeof(uint64_t)) ||
                s.magic != segment_magic || s.check != header_check(s, parts) || s.from != e.end() ||
                s.to <= s.from || s.to > context || s.state > 1) break;
            uint64_t rows = 0;
            for (uint64_t n : parts) rows += n;
            const uint64_t n = s.to - s.from;
            const uint64_t end = at + sizeof s + parts.size() * sizeof(uint64_t) + n * sizeof(int) +
                                 (s.state ? state_bytes : 0) + rows;
            if (end > e.size) break;
            std::vector<int> ids(n);
            if (!read_all(file.get(), ids.data(), ids.size() * sizeof(int)) || digest(ids) != s.ids_check) break;
            e.ids.insert(e.ids.end(), ids.begin(), ids.end());
            e.segments.push_back({s.from, s.to, at, end, s.state_check, s.rows_check, s.state == 1, std::move(parts)});
            at = end;
        }
        // A complete row segment is not a checkpoint until its turn's state is on disk.
        while (!e.segments.empty() && !e.segments.back().state) {
            at = e.segments.back().offset;
            e.ids.resize(e.segments.back().from);
            e.segments.pop_back();
        }
        if (at < e.size) {
            file.reset();
            std::error_code ec;
            fs::resize_file(dir / e.name, at, ec);
            if (ec) throw std::system_error(ec, "cannot trim unfinished archive");
            e.size = at;
            std::fprintf(stderr, "prefix archive: cut an unfinished segment\n");
        }
    }

    void scan() {
        entries.clear();
        const auto oldest = fs::file_time_type::clock::now() - lifetime;
        std::vector<std::string> names;
        for (const auto& item : fs::directory_iterator(dir)) {
            try { names.push_back(item.path().filename().string()); }
            catch (const std::exception&) {}  // (a name this code page cannot show: not one of ours)
        }
        std::error_code ec;
        for (const auto& name : names) {
            if (name.starts_with(file_prefix) && name.ends_with(pending_suffix)) {
                fs::remove(dir / name, ec);
                continue;
            }
            if (!archive_name(name)) continue;
            Entry e;
            e.name = name;
            e.used = fs::last_write_time(dir / name, ec);
            if (ec) continue;
            if (e.used < oldest) {
                fs::remove(dir / name, ec);
                continue;
            }
            e.size = fs::file_size(dir / name, ec);
            if (ec) continue;
            read_index(e);
            if (e.ours && e.segments.empty()) {
                fs::remove(dir / name, ec);
                continue;
            }
            entries.push_back(std::move(e));
        }
    }

    // Room for `incoming` more bytes in `keep` (or a new file): the least recently used others go.
    bool make_room(uint64_t incoming, const std::string& keep) {
        const Entry* kept = find(keep);
        if (incoming > budget || (kept && kept->size > budget - incoming)) return false;
        std::vector<const Entry*> order;
        for (const auto& e : entries) if (&e != kept) order.push_back(&e);
        std::sort(order.begin(), order.end(), [](const Entry* a, const Entry* b) { return a->used > b->used; });
        uint64_t used = incoming + (kept ? kept->size : 0);
        size_t files = (kept || incoming) ? 1 : 0;
        std::vector<std::string> gone;
        for (const Entry* e : order) {
            if (files < max_files && e->size <= budget - used) {
                used += e->size;
                ++files;
            } else {
                gone.push_back(e->name);
            }
        }
        for (const auto& name : gone) drop(name);
        return true;
    }

    Hit load(const std::vector<int>& prompt, size_t reused, const Pieces& pieces) {
        drain();
        const auto start = Clock::now();
        Entry* best = nullptr;
        size_t best_k = 0, length = reused;
        for (auto& e : entries) {
            if (!e.ours) continue;
            const size_t shared = common(e.ids, prompt, prompt.size() - 1);
            for (size_t k = e.segments.size(); k; --k) {
                const auto& s = e.segments[k - 1];
                if (!s.state || s.to > shared) continue;
                if (s.to > length) {
                    best = &e;
                    best_k = k;
                    length = s.to;
                }
                break;
            }
        }
        if (!best) return {};
        const auto full = pieces(length);
        if (full.size() != best->pieces) return {};
        Hit hit;
        hit.length = length;
        size_t total = state_bytes;
        std::vector<size_t> into(full.size()), filled(full.size());
        for (size_t i = 0; i < full.size(); ++i) {
            into[i] = total;
            total += full[i];
        }
        File file = open_file(dir / best->name, Mode::Read);
        if (!file) return {};    // (busy, or no longer a plain file: left as it is)
        hit.data.resize(total);
        for (size_t k = 0; k < best_k; ++k) {
            const auto& s = best->segments[k];
            const uint64_t state_at = s.offset + sizeof(SegmentHeader) + s.parts.size() * sizeof(uint64_t) +
                                      (s.to - s.from) * sizeof(int);
            const bool here = k + 1 == best_k;
            if (!seek(file.get(), here || !s.state ? state_at : state_at + state_bytes)) return {};
            bool ok = !here || (read_all(file.get(), hit.data.data(), state_bytes) &&
                                digest(hit.data.data(), state_bytes) == s.state_check);
            uint64_t check = 0;
            for (size_t i = 0; ok && i < s.parts.size(); ++i) {
                const size_t n = size_t(s.parts[i]);
                ok = filled[i] + n <= full[i] && read_all(file.get(), hit.data.data() + into[i] + filled[i], n);
                if (ok) check = digest(hit.data.data() + into[i] + filled[i], n, check);
                filled[i] += n;
            }
            if (!ok || check != s.rows_check) {
                std::fprintf(stderr, "prefix archive: corrupt conversation, reading it again\n");
                file.reset();
                cut(*best, k);
                return {};
            }
        }
        if (filled != full) return {};
        if (length == best->end()) {
            if (!best->source) best->source = std::make_shared<Checkpoint>(Checkpoint{length});
            hit.source = best->source;
        }
        file.reset();
        std::error_code ec;
        best->used = fs::file_time_type::clock::now();
        fs::last_write_time(dir / best->name, best->used, ec);
        std::fprintf(stderr, "prefix archive: loaded_tokens=%zu bytes=%zu read_ms=%.1f\n", length, hit.data.size(),
                     std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        return hit;
    }

    // Keep the first `k` segments of a file.
    void cut(Entry& e, size_t k) {
        if (k >= e.segments.size()) return;
        while (k && !e.segments[k - 1].state) --k;
        if (!k) {
            drop(e.name);
            return;
        }
        const uint64_t at = e.segments[k].offset;
        std::error_code ec;
        fs::resize_file(dir / e.name, at, ec);
        if (ec) {
            drop(e.name);
            return;
        }
        e.ids.resize(size_t(e.segments[k].from));
        e.segments.resize(k);
        if (e.source && e.source->length != e.end()) e.source.reset();
        e.size = at;
    }

    void save(const std::vector<int>& prompt, size_t position, const Pieces& pieces, const Capture& capture,
              Source& source) {
        drain();
        if (position < step || position > prompt.size() || position > context) return;
        const auto zero = pieces(0);
        // Only a session retaining this exact checkpoint can extend it in place. A replay
        // can produce different earlier KV even when its last segment happens to match.
        const Entry* base = nullptr;
        std::string replace;
        size_t best_shared = 0;
        for (const auto& e : entries) {
            if (!e.ours || e.pieces != zero.size()) continue;
            const size_t shared = common(e.ids, prompt, position);
            for (auto it = e.segments.rbegin(); it != e.segments.rend(); ++it) {
                if (it->state && it->to <= shared) {
                    if (position - it->to < step) return;
                    break;
                }
            }
            if (source && source == e.source && shared == e.end() && source->length == shared)
                base = &e;
            if (shared > best_shared && shared >= e.segments.front().to && e.end() - shared <= 2 * step) {
                best_shared = shared;
                replace = e.name;
            }
        }
        const bool fresh = !base;
        const size_t from = base ? size_t(base->end()) : 0;
        std::string name = base ? base->name : std::string();
        // Everything this save writes, checked against the budget before anything changes.
        std::vector<size_t> before = pieces(from);
        const auto all = pieces(position);
        if (before.size() != zero.size() || all.size() != zero.size()) return;
        const size_t span = std::min(step, segment_tokens);
        const uint64_t segments = (position - from + span - 1) / span;
        uint64_t bytes = (fresh ? sizeof(FileHeader) : 0) +
                         segments * (sizeof(SegmentHeader) + zero.size() * sizeof(uint64_t)) +
                         (position - from) * sizeof(int) + state_bytes;
        for (size_t i = 0; i < all.size(); ++i) bytes += all[i] - before[i];
        if ((fresh ? 0 : base->size) + bytes > budget) {
            std::fprintf(stderr, "prefix archive: %zu tokens do not fit the budget, not saving them\n", position);
            return;
        }
        if (fresh) {
            uint64_t key[] = {identity, digest(prompt.data(), position * sizeof(int)),
                              uint64_t(std::chrono::system_clock::now().time_since_epoch().count())};
            char text[32];
            std::snprintf(text, sizeof text, "%016llx", (unsigned long long)digest(key, sizeof key));
            name = std::string(file_prefix) + text + std::string(file_suffix);
            if (find(name) || fs::exists(dir / name)) return;
        }
        // Never evict the previous checkpoint to make space for its pending replacement.
        if (!make_room(bytes, fresh ? replace : name)) return;
        const size_t committed = fresh ? 0 : find(name)->segments.size();
        try {
            write_turn(prompt, position, pieces, capture, source, name, from, span, std::move(before), replace);
        } catch (...) {
            superseded.clear();
            if (auto* e = find(name)) {
                if (fresh) drop(name);
                else cut(*e, committed);
            }
            throw;
        }
    }

    // Only the last segment has a state. Earlier segments must finish before the
    // next capture, so only the last write needs a background thread.
    void write_turn(const std::vector<int>& prompt, size_t position, const Pieces& pieces, const Capture& capture,
                    Source& source, const std::string& name, size_t from, size_t span,
                    std::vector<size_t> before, const std::string& replace) {
        const bool fresh = from == 0;
        for (size_t a = from; a < position;) {
            const size_t b = std::min(position, a + span);
            const bool last = b == position, first = fresh && a == from;
            auto after = pieces(b);
            if (after.size() != before.size()) throw std::runtime_error("inconsistent KV layout");
            Job job;
            job.head = {segment_magic, a, b, last ? 1u : 0u, 0, 0, 0, 0};
            uint64_t rows = 0;
            for (size_t i = 0; i < after.size(); ++i) {
                job.parts.push_back(after[i] - before[i]);
                rows += after[i] - before[i];
            }
            job.ids.assign(prompt.begin() + a, prompt.begin() + b);
            job.rows = capture(a, b, last);
            if (job.rows.rows.size() != rows || job.rows.state.size() != (last ? state_bytes : 0))
                throw std::runtime_error("the engine gave other sizes, not saving");
            if (first) {
                Entry e;
                e.name = name;
                e.ours = true;
                e.pieces = before.size();
                entries.push_back(std::move(e));
                job.create = true;
                job.file = {file_magic, identity, state_bytes, before.size(), 0};
                job.file.check = header_check(job.file);
            }
            job.path = dir / (fresh ? name + std::string(pending_suffix) : name);
            if (fresh && last) job.publish = dir / name;
            Entry* e = find(name);
            job.offset = e->size;
            const uint64_t offset = e->size + (first ? sizeof(FileHeader) : 0);
            const uint64_t size = sizeof(SegmentHeader) + job.parts.size() * sizeof(uint64_t) +
                                  job.ids.size() * sizeof(int) + (last ? state_bytes : 0) + rows;
            e->segments.push_back({a, b, offset, offset + size, 0, 0, last, job.parts});
            e->ids.insert(e->ids.end(), job.ids.begin(), job.ids.end());
            e->size = offset + size;
            e->used = fs::file_time_type::clock::now();
            if (last) {
                e->source = std::make_shared<Checkpoint>(Checkpoint{position});
                source = e->source;
                // Earlier copies and near-end edits retire only after the new file is published.
                for (const auto& o : entries)
                    if (o.ours && o.name != name && ((fresh && o.name == replace) ||
                        (o.end() <= position && common(o.ids, prompt, position) == o.end())))
                        superseded.push_back(o.name);
                writing = name;
                writing_segment = e->segments.size() - 1;
                writing_fresh = fresh;
                writer = std::async(std::launch::async, [job = std::move(job)]() mutable { return write_segment(job); });
                return;
            }
            const auto w = write_segment(job);
            if (!w.ok) throw std::runtime_error("cannot write intermediate segment");
            e->segments.back().rows_check = w.rows_check;
            e->segments.back().state_check = w.state_check;
            before = std::move(after);
            a = b;
        }
    }
};
#else
struct PrefixArchive::Impl {};
#endif

PrefixArchive::PrefixArchive() = default;
PrefixArchive::~PrefixArchive() = default;

void PrefixArchive::open(const std::vector<std::string>& shards, const std::string& layout, size_t context,
                         size_t state_bytes, bool supported) {
    const char* path = std::getenv("TINTERO_PREFIX_PERSIST_DIR");
    if (!path || !*path) return;
#if defined(_WIN32) || defined(__linux__)
    try {
        if (!supported) throw std::runtime_error("unsupported engine configuration");
        auto p = std::make_unique<Impl>();
        const size_t mib = setting("TINTERO_PREFIX_PERSIST_MIB", 0);
        if (!mib || mib > (SIZE_MAX >> 20)) throw std::runtime_error("set a positive TINTERO_PREFIX_PERSIST_MIB");
        p->budget = uint64_t(mib) << 20;
        p->step = setting("TINTERO_PREFIX_PERSIST_STEP", 16384);
        p->context = context;
        p->state_bytes = state_bytes;
        p->dir = fs::path(path);
        check_directory(p->dir);
        if (!p->lock.take(p->dir)) throw std::runtime_error("cache directory busy");
        p->identity = fingerprint(shards, layout + "/" + std::to_string(context) + "/" + std::to_string(state_bytes));
        p->scan();
        p->make_room(0, {});
        size_t ours = 0;
        for (const auto& e : p->entries) ours += e.ours;
        std::fprintf(stderr, "prefix archive: %zu conversation(s) on disk, budget %zu MiB, a state every %zu tokens\n",
                     ours, mib, p->step);
        impl = std::move(p);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefix archive disabled: %s\n", e.what());
    }
#else
    (void)shards, (void)layout, (void)context, (void)state_bytes, (void)supported;
    std::fprintf(stderr, "prefix archive disabled: requires Linux or Windows\n");
#endif
}

PrefixArchive::Hit PrefixArchive::load(const std::vector<int>& prompt, size_t reused, const Pieces& pieces) {
#if defined(_WIN32) || defined(__linux__)
    if (impl && reused + 1 < prompt.size()) {
        try { return impl->load(prompt, reused, pieces); }
        catch (const std::exception& e) { std::fprintf(stderr, "prefix archive: %s\n", e.what()); }
    }
#else
    (void)prompt, (void)reused, (void)pieces;
#endif
    return {};
}

void PrefixArchive::wait() {
#if defined(_WIN32) || defined(__linux__)
    if (impl) {
        try { impl->drain(); }
        catch (const std::exception& e) { std::fprintf(stderr, "prefix archive: %s\n", e.what()); }
    }
#endif
}

PrefixArchive::Source PrefixArchive::save(const std::vector<int>& prompt, size_t position, const Pieces& pieces,
                                          const Capture& capture, Source source) {
#if defined(_WIN32) || defined(__linux__)
    if (impl) {
        try { impl->save(prompt, position, pieces, capture, source); }
        catch (const std::exception& e) { std::fprintf(stderr, "prefix archive: %s\n", e.what()); }
    }
#else
    (void)prompt, (void)position, (void)pieces, (void)capture;
#endif
    return source;
}

} // namespace tintero
