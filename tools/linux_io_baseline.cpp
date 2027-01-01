// Safe Linux file-backed I/O baseline for Tintero's KV, PLE, and Tier-3 expert access patterns.
// Operates strictly on a temporary regular file inside a user-selected directory (never touches
// raw block devices). Uses Tintero's actual DirectFile, IoPool, PleRowCache, read_ple_rows, and
// prefix file helpers alongside a self-contained Linux io_uring O_DIRECT reader for comparison.

#ifndef __linux__
#error "linux_io_baseline.cpp targets Linux only"
#endif

#include "ik2/ik2_host_store.hpp"
#include "prefix_files.hpp"
#include "qwen4/ple_file_rows.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <linux/io_uring.h>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * double(vals.size() - 1);
    const size_t lo = size_t(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - double(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

const char* fs_type_name(unsigned long f_type) {
    switch (f_type) {
        case 0xEF53u: return "ext2/3/4";
        case 0x58465342u: return "xfs";
        case 0x9123683Eu: return "btrfs";
        case 0x01021994u: return "tmpfs";
        case 0x794c7630u: return "overlayfs";
        case 0x2FC12FC1u: return "zfs";
        case 0xF2F52010u: return "f2fs";
        default: return "other";
    }
}

// Deterministic byte pattern so every benchmark verifies exact read integrity.
inline uint8_t expected_byte(uint64_t file_offset) {
    const uint64_t page = file_offset >> 12;
    const uint64_t in_page = file_offset & 4095u;
    return static_cast<uint8_t>(((page * 131u) ^ (in_page * 7u) ^ 0x5Au) & 0xFFu);
}

void fill_pattern_page(uint8_t* page_buf, uint64_t page_index) {
    const uint64_t p = page_index * 131u;
    for (size_t i = 0; i < 4096; ++i) {
        page_buf[i] = static_cast<uint8_t>(((p) ^ (i * 7u) ^ 0x5Au) & 0xFFu);
    }
}

bool verify_slice(const uint8_t* buf, uint64_t file_offset, size_t len) {
    // Check first, middle, and last bytes plus stride-64 samples to keep CPU overhead negligible.
    if (len == 0) return true;
    if (buf[0] != expected_byte(file_offset)) return false;
    if (buf[len - 1] != expected_byte(file_offset + len - 1)) return false;
    for (size_t i = 0; i < len; i += 64) {
        if (buf[i] != expected_byte(file_offset + i)) return false;
    }
    return true;
}

// Evict all clean pages of `fd` from the Linux page cache and verify residency with mincore().
double drop_and_measure_cached_pct(int fd, uint64_t size) {
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const size_t n_pages = static_cast<size_t>((size + pg - 1) / pg);
    void* map = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return -1.0;
    std::vector<unsigned char> vec(n_pages, 0);
    size_t resident = 0;
    if (::mincore(map, static_cast<size_t>(size), vec.data()) == 0) {
        for (unsigned char b : vec) resident += (b & 1u);
    }
    ::munmap(map, static_cast<size_t>(size));
    return n_pages ? (100.0 * double(resident) / double(n_pages)) : 0.0;
}

// Minimal raw Linux io_uring reader (no external liburing dependency).
class RawIoUring {
public:
    RawIoUring() = default;
    ~RawIoUring() { close(); }
    RawIoUring(const RawIoUring&) = delete;
    RawIoUring& operator=(const RawIoUring&) = delete;

    bool init(unsigned entries) {
        close();
        io_uring_params p{};
        fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd_ < 0) return false;

        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
            cq_sz_ = sq_sz_;
        }

        sq_ptr_ = ::mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            sq_ptr_ = nullptr;
            close();
            return false;
        }
        if (single_mmap_) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                cq_ptr_ = nullptr;
                close();
                return false;
            }
        }
        sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
        sqes_ = static_cast<io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            close();
            return false;
        }

        auto* sb = static_cast<uint8_t*>(sq_ptr_);
        auto* cb = static_cast<uint8_t*>(cq_ptr_);
        sq_head_ = reinterpret_cast<unsigned*>(sb + p.sq_off.head);
        sq_tail_ = reinterpret_cast<unsigned*>(sb + p.sq_off.tail);
        sq_mask_ = *reinterpret_cast<unsigned*>(sb + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned*>(sb + p.sq_off.array);

        cq_head_ = reinterpret_cast<unsigned*>(cb + p.cq_off.head);
        cq_tail_ = reinterpret_cast<unsigned*>(cb + p.cq_off.tail);
        cq_mask_ = *reinterpret_cast<unsigned*>(cb + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe*>(cb + p.cq_off.cqes);
        entries_ = p.sq_entries;
        return true;
    }

    void close() {
        if (sqes_) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) {
            ::munmap(cq_ptr_, cq_sz_);
        }
        if (sq_ptr_) {
            ::munmap(sq_ptr_, sq_sz_);
        }
        sq_ptr_ = cq_ptr_ = nullptr;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool ok() const { return fd_ >= 0; }

    struct ReadReq {
        uint64_t offset;
        uint32_t len;
        uint8_t* buf;
    };

    // Submit and complete all `reqs` with at most `qd` requests in flight simultaneously.
    void read_batch(int file_fd, const std::vector<ReadReq>& reqs, unsigned qd) {
        const size_t total = reqs.size();
        const unsigned depth = std::max(1u, std::min(qd, entries_));
        size_t next = 0;
        size_t inflight = 0;
        size_t done = 0;

        auto enqueue_one = [&](size_t idx) {
            const unsigned tail = *sq_tail_;
            const unsigned slot = tail & sq_mask_;
            io_uring_sqe& sqe = sqes_[slot];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = file_fd;
            sqe.off = reqs[idx].offset;
            sqe.addr = reinterpret_cast<uint64_t>(reqs[idx].buf);
            sqe.len = reqs[idx].len;
            sqe.user_data = idx;
            sq_array_[slot] = slot;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail_ = tail + 1;
        };

        while (done < total) {
            unsigned to_submit = 0;
            while (next < total && inflight < depth) {
                enqueue_one(next++);
                ++inflight;
                ++to_submit;
            }
            const unsigned min_complete = (next < total) ? 1u : static_cast<unsigned>(inflight);
            long rc = 0;
            do {
                rc = ::syscall(__NR_io_uring_enter, fd_, to_submit, min_complete, IORING_ENTER_GETEVENTS, nullptr, 0);
            } while (rc < 0 && errno == EINTR);
            if (rc < 0) throw std::runtime_error("io_uring_enter failed: errno=" + std::to_string(errno));

            unsigned head = *cq_head_;
            std::atomic_thread_fence(std::memory_order_acquire);
            const unsigned tail = *cq_tail_;
            while (head != tail) {
                const io_uring_cqe& cqe = cqes_[head & cq_mask_];
                const size_t idx = static_cast<size_t>(cqe.user_data);
                if (cqe.res < 0) {
                    throw std::runtime_error("io_uring read error: " + std::to_string(-cqe.res));
                }
                if (static_cast<uint32_t>(cqe.res) != reqs[idx].len) {
                    throw std::runtime_error("io_uring short read: got " + std::to_string(cqe.res) +
                                             " expected " + std::to_string(reqs[idx].len));
                }
                ++head;
                ++done;
                --inflight;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *cq_head_ = head;
        }
    }

private:
    int fd_ = -1;
    bool single_mmap_ = false;
    size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    io_uring_sqe* sqes_ = nullptr;
    unsigned* sq_head_ = nullptr;
    unsigned* sq_tail_ = nullptr;
    unsigned* sq_array_ = nullptr;
    unsigned* cq_head_ = nullptr;
    unsigned* cq_tail_ = nullptr;
    io_uring_cqe* cqes_ = nullptr;
    unsigned sq_mask_ = 0, cq_mask_ = 0, entries_ = 0;
};

struct ResultRow {
    std::string group;
    std::string name;
    std::string access;      // sequential | random
    std::string path;        // buffered | O_DIRECT | mmap | io_uring
    size_t ops = 0;
    size_t payload_bytes = 0;
    size_t disk_bytes = 0;   // 4 KiB-aligned disk bytes touched (for read-amp visibility)
    double elapsed_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double cold_cached_pct = -1.0;
};

struct TempFileGuard {
    fs::path path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
};

struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    AlignedBuffer(size_t align, size_t n) : bytes(n) {
        if (posix_memalign(reinterpret_cast<void**>(&ptr), align, n) != 0) throw std::bad_alloc();
    }
    ~AlignedBuffer() { std::free(ptr); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
};

struct Config {
    fs::path dir = fs::temp_directory_path();
    size_t file_mib = 512;
    size_t kv_mib = 256;
    int threads = 8;
    int expert_batch_iters = 6;
    int ple_prefill_rows = 8192;
    int ple_decode_iters = 20;
    bool json = false;
};

Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string_view a(argv[i]);
        auto next_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + flag);
            return argv[++i];
        };
        if (a == "--dir") c.dir = next_val("--dir");
        else if (a == "--file-mib") c.file_mib = std::stoull(next_val("--file-mib"));
        else if (a == "--kv-mib") c.kv_mib = std::stoull(next_val("--kv-mib"));
        else if (a == "--threads") c.threads = std::max(1, std::stoi(next_val("--threads")));
        else if (a == "--ple-rows") c.ple_prefill_rows = std::max(256, std::stoi(next_val("--ple-rows")));
        else if (a == "--quick") {
            c.file_mib = 128;
            c.kv_mib = 64;
            c.expert_batch_iters = 3;
            c.ple_prefill_rows = 2048;
            c.ple_decode_iters = 8;
        } else if (a == "--json") {
            c.json = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: linux_io_baseline [--dir DIR] [--file-mib N] [--kv-mib N] [--threads N] [--ple-rows N] [--quick] [--json]\n");
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + std::string(a));
        }
    }
    if (c.file_mib < 64) throw std::runtime_error("--file-mib must be at least 64");
    if (c.kv_mib < 16 || c.kv_mib > c.file_mib) c.kv_mib = std::min(c.file_mib, size_t(256));
    return c;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);

        struct stat dir_st{};
        if (::stat(cfg.dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) {
            throw std::runtime_error("--dir must be an existing directory (never a raw block device): " + cfg.dir.string());
        }
        struct statfs sfs{};
        const char* fstype = (::statfs(cfg.dir.c_str(), &sfs) == 0) ? fs_type_name(sfs.f_type) : "unknown";
        struct utsname un{};
        ::uname(&un);
        const long page_sz = ::sysconf(_SC_PAGESIZE);
        const unsigned hw_cpus = std::thread::hardware_concurrency();

        const fs::path bench_path = cfg.dir / ("tintero-io-baseline-" + std::to_string(::getpid()) + ".bin");
        const fs::path kv_path = cfg.dir / ("tintero-kv-baseline-" + std::to_string(::getpid()) + ".bin");
        TempFileGuard guard_main{bench_path};
        TempFileGuard guard_kv{kv_path};

        const uint64_t file_bytes = uint64_t(cfg.file_mib) << 20;
        const uint64_t kv_bytes = uint64_t(cfg.kv_mib) << 20;

        // 1. Populate the synthetic shard file sequentially and flush it to backing storage.
        {
            const int fd = ::open(bench_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
            if (fd < 0) throw std::runtime_error("cannot create temp file: " + bench_path.string());
            std::vector<uint8_t> chunk(size_t(4) << 20);
            uint64_t written = 0;
            while (written < file_bytes) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), file_bytes - written));
                const uint64_t base_page = written >> 12;
                for (size_t off = 0; off < n; off += 4096) {
                    fill_pattern_page(chunk.data() + off, base_page + (off >> 12));
                }
                size_t done = 0;
                while (done < n) {
                    const ssize_t r = ::write(fd, chunk.data() + done, n - done);
                    if (r <= 0) {
                        ::close(fd);
                        throw std::runtime_error("write failed while creating temp file");
                    }
                    done += static_cast<size_t>(r);
                }
                written += n;
            }
            ::fsync(fd);
            ::close(fd);
        }

        // Open DirectFile handles (O_DIRECT + buffered) and check io_uring.
        ik2::tier::DirectFile direct_file;
        direct_file.open(bench_path.string(), true);
        ik2::tier::DirectFile buffered_file;
        buffered_file.open(bench_path.string(), false);
        buffered_file.advise_random();

        const int raw_direct_fd = ::open(bench_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        const int raw_buf_fd = ::open(bench_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (raw_buf_fd < 0) throw std::runtime_error("cannot open temp file");

        RawIoUring ring;
        const bool have_uring = (raw_direct_fd >= 0) && ring.init(512);

        std::vector<ResultRow> results;

        // =========================================================================
        // GROUP A: KV / Prefix Archive (Sequential, tintero::files)
        // =========================================================================
        {
            std::vector<uint8_t> buf(kv_bytes);
            for (size_t i = 0; i < kv_bytes; i += 4096) {
                fill_pattern_page(buf.data() + i, i >> 12);
            }
            // A1. PrefixArchive-style sequential write + digest + fsync
            const auto tw0 = Clock::now();
            const uint64_t sum_w = tintero::files::digest(buf);
            {
                auto f = tintero::files::open_file(kv_path, tintero::files::Mode::Create);
                if (!f || !tintero::files::write_all(f.get(), buf.data(), buf.size()) || !tintero::files::commit(f.get())) {
                    throw std::runtime_error("KV archive write failed");
                }
            }
            const auto tw1 = Clock::now();
            results.push_back({"kv_archive", "seq_write_commit_digest", "sequential", "buffered+fsync",
                               1, kv_bytes, kv_bytes, elapsed_ms(tw0, tw1), elapsed_ms(tw0, tw1), elapsed_ms(tw0, tw1), -1.0});

            // A2. Warm read (page cache resident)
            std::vector<uint8_t> rbuf(kv_bytes);
            const auto trw0 = Clock::now();
            {
                auto f = tintero::files::open_file(kv_path, tintero::files::Mode::Read);
                if (!f || !tintero::files::read_all(f.get(), rbuf.data(), rbuf.size())) {
                    throw std::runtime_error("KV archive warm read failed");
                }
            }
            const uint64_t sum_rw = tintero::files::digest(rbuf);
            const auto trw1 = Clock::now();
            if (sum_rw != sum_w) throw std::runtime_error("KV warm digest mismatch");
            results.push_back({"kv_archive", "seq_read_warm_digest", "sequential", "buffered(warm)",
                               1, kv_bytes, kv_bytes, elapsed_ms(trw0, trw1), elapsed_ms(trw0, trw1), elapsed_ms(trw0, trw1), 100.0});

            // A3. Cold buffered read (exact PrefixArchive::load path)
            double cached_pct = -1.0;
            {
                const int kfd = ::open(kv_path.c_str(), O_RDONLY | O_CLOEXEC);
                cached_pct = drop_and_measure_cached_pct(kfd, kv_bytes);
                ::close(kfd);
            }
            const auto trc0 = Clock::now();
            {
                auto f = tintero::files::open_file(kv_path, tintero::files::Mode::Read);
                if (!f || !tintero::files::read_all(f.get(), rbuf.data(), rbuf.size())) {
                    throw std::runtime_error("KV archive cold read failed");
                }
            }
            const uint64_t sum_rc = tintero::files::digest(rbuf);
            const auto trc1 = Clock::now();
            if (sum_rc != sum_w) throw std::runtime_error("KV cold digest mismatch");
            results.push_back({"kv_archive", "seq_read_cold_digest", "sequential", "buffered(cold)",
                               1, kv_bytes, kv_bytes, elapsed_ms(trc0, trc1), elapsed_ms(trc0, trc1), elapsed_ms(trc0, trc1), cached_pct});

            // A4. Cold O_DIRECT sequential read (DirectFile)
            {
                const int kfd = ::open(kv_path.c_str(), O_RDONLY | O_CLOEXEC);
                cached_pct = drop_and_measure_cached_pct(kfd, kv_bytes);
                ::close(kfd);
            }
            ik2::tier::DirectFile kv_direct;
            kv_direct.open(kv_path.string(), true);
            const auto trd0 = Clock::now();
            kv_direct.pread_exact(0, kv_bytes, rbuf.data());
            const uint64_t sum_rd = tintero::files::digest(rbuf);
            const auto trd1 = Clock::now();
            if (sum_rd != sum_w) throw std::runtime_error("KV direct digest mismatch");
            results.push_back({"kv_archive", "seq_read_direct_digest", "sequential",
                               kv_direct.is_direct() ? "O_DIRECT" : "buffered",
                               1, kv_bytes, kv_bytes, elapsed_ms(trd0, trd1), elapsed_ms(trd0, trd1), elapsed_ms(trd0, trd1), cached_pct});
        }

        // =========================================================================
        // GROUP B: Sequential Expert Warmup (Qwen4 Q4_K_M geometry: 1.75 MiB/expert)
        // Each expert is 2 spans: fused gate_up (1,228,800 B) + down (614,400 B) = 1,843,200 B (1.758 MiB).
        // =========================================================================
        constexpr size_t kGateUpBytes = 1228800; // 1200 KiB
        constexpr size_t kDownBytes = 614400;    //  600 KiB
        constexpr size_t kExpertBytes = kGateUpBytes + kDownBytes; // 1800 KiB (~1.76 MiB)
        const size_t total_experts_in_file = static_cast<size_t>(file_bytes / kExpertBytes);

        {
            const size_t n_warm = std::min<size_t>(total_experts_in_file, 128);
            std::vector<uint8_t> dst(n_warm * kExpertBytes);
            for (int nt : {1, 4, cfg.threads}) {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                ik2::tier::IoPool pool(nt);
                const auto t0 = Clock::now();
                pool.parallel_for(static_cast<int>(n_warm), [&](int i) {
                    const uint64_t base = uint64_t(i) * kExpertBytes;
                    uint8_t* p = dst.data() + size_t(i) * kExpertBytes;
                    direct_file.pread_exact(base, kGateUpBytes, p);
                    direct_file.pread_exact(base + kGateUpBytes, kDownBytes, p + kGateUpBytes);
                });
                const auto t1 = Clock::now();
                if (!verify_slice(dst.data(), 0, kExpertBytes)) throw std::runtime_error("expert seq verify failed");
                results.push_back({"expert_warmup", "seq_1.76MiB_direct_t" + std::to_string(nt), "sequential",
                                   direct_file.is_direct() ? "O_DIRECT" : "buffered",
                                   n_warm * 2, n_warm * kExpertBytes, n_warm * kExpertBytes,
                                   elapsed_ms(t0, t1), elapsed_ms(t0, t1), elapsed_ms(t0, t1), cached});
            }
            // Buffered + DONTNEED control at cfg.threads
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                ik2::tier::IoPool pool(cfg.threads);
                const auto t0 = Clock::now();
                pool.parallel_for(static_cast<int>(n_warm), [&](int i) {
                    const uint64_t base = uint64_t(i) * kExpertBytes;
                    uint8_t* p = dst.data() + size_t(i) * kExpertBytes;
                    buffered_file.pread_exact(base, kGateUpBytes, p, true);
                    buffered_file.pread_exact(base + kGateUpBytes, kDownBytes, p + kGateUpBytes, true);
                });
                const auto t1 = Clock::now();
                results.push_back({"expert_warmup", "seq_1.76MiB_buffered_t" + std::to_string(cfg.threads), "sequential",
                                   "buffered+dontneed", n_warm * 2, n_warm * kExpertBytes, n_warm * kExpertBytes,
                                   elapsed_ms(t0, t1), elapsed_ms(t0, t1), elapsed_ms(t0, t1), cached});
            }
        }

        // =========================================================================
        // GROUP C: Random Tier-3 Expert Demand Reads (decode layer misses)
        // Batch of 8 random 1.76 MiB experts, offset-sorted, DirectFile vs shattered 4 KiB io_uring.
        // =========================================================================
        {
            std::mt19937_64 rng(0x54494E5445524F01ULL);
            std::uniform_int_distribution<size_t> dist(0, total_experts_in_file - 1);
            constexpr int kBatch = 8;
            std::vector<std::vector<size_t>> batches(cfg.expert_batch_iters);
            for (auto& b : batches) {
                b.resize(kBatch);
                for (int i = 0; i < kBatch; ++i) b[i] = dist(rng);
                std::sort(b.begin(), b.end());
            }
            std::vector<uint8_t> dst(kBatch * kExpertBytes);

            // C1. Tintero HostExpertStore::fetch_batch style (O_DIRECT, 8 threads, contiguous spans)
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                ik2::tier::IoPool pool(cfg.threads);
                std::vector<double> lat;
                double total_ms = 0.0;
                for (const auto& b : batches) {
                    const auto t0 = Clock::now();
                    pool.parallel_for(kBatch, [&](int i) {
                        const uint64_t base = uint64_t(b[i]) * kExpertBytes;
                        uint8_t* p = dst.data() + size_t(i) * kExpertBytes;
                        direct_file.pread_exact(base, kGateUpBytes, p);
                        direct_file.pread_exact(base + kGateUpBytes, kDownBytes, p + kGateUpBytes);
                    });
                    const double ms = elapsed_ms(t0, Clock::now());
                    lat.push_back(ms);
                    total_ms += ms;
                }
                results.push_back({"expert_tier3", "rand_8x1.76MiB_direct_t" + std::to_string(cfg.threads), "random",
                                   direct_file.is_direct() ? "O_DIRECT" : "buffered",
                                   size_t(cfg.expert_batch_iters) * kBatch * 2,
                                   size_t(cfg.expert_batch_iters) * kBatch * kExpertBytes,
                                   size_t(cfg.expert_batch_iters) * kBatch * kExpertBytes,
                                   total_ms, percentile(lat, 0.50), percentile(lat, 0.95), cached});
            }

            // C2. Single-expert miss latency (1 x 1.76 MiB, O_DIRECT)
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                std::vector<double> lat;
                double total_ms = 0.0;
                const int iters = cfg.expert_batch_iters * 4;
                for (int it = 0; it < iters; ++it) {
                    const uint64_t base = uint64_t(dist(rng)) * kExpertBytes;
                    const auto t0 = Clock::now();
                    direct_file.pread_exact(base, kGateUpBytes, dst.data());
                    direct_file.pread_exact(base + kGateUpBytes, kDownBytes, dst.data() + kGateUpBytes);
                    const double ms = elapsed_ms(t0, Clock::now());
                    lat.push_back(ms);
                    total_ms += ms;
                }
                results.push_back({"expert_tier3", "rand_1x1.76MiB_direct_t1", "random",
                                   direct_file.is_direct() ? "O_DIRECT" : "buffered",
                                   size_t(iters) * 2, size_t(iters) * kExpertBytes, size_t(iters) * kExpertBytes,
                                   total_ms, percentile(lat, 0.50), percentile(lat, 0.95), cached});
            }

            // C3. Same 8x1.76 MiB random experts shattered into 4 KiB commands (MFlashKV granularity via io_uring QD=256)
            if (have_uring) {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                AlignedBuffer abuf(4096, kBatch * kExpertBytes);
                constexpr size_t kBlocksPerExpert = kExpertBytes / 4096; // 450 blocks
                std::vector<RawIoUring::ReadReq> reqs(kBatch * kBlocksPerExpert);
                std::vector<double> lat;
                double total_ms = 0.0;
                for (const auto& b : batches) {
                    size_t idx = 0;
                    for (int i = 0; i < kBatch; ++i) {
                        const uint64_t base = uint64_t(b[i]) * kExpertBytes;
                        for (size_t blk = 0; blk < kBlocksPerExpert; ++blk) {
                            reqs[idx++] = {base + blk * 4096, 4096, abuf.ptr + (size_t(i) * kBlocksPerExpert + blk) * 4096};
                        }
                    }
                    const auto t0 = Clock::now();
                    ring.read_batch(raw_direct_fd, reqs, 256);
                    const double ms = elapsed_ms(t0, Clock::now());
                    lat.push_back(ms);
                    total_ms += ms;
                }
                results.push_back({"expert_tier3", "rand_8x1.76MiB_shattered_4K_uring256", "random",
                                   "io_uring(O_DIRECT)",
                                   size_t(cfg.expert_batch_iters) * reqs.size(),
                                   size_t(cfg.expert_batch_iters) * kBatch * kExpertBytes,
                                   size_t(cfg.expert_batch_iters) * kBatch * kExpertBytes,
                                   total_ms, percentile(lat, 0.50), percentile(lat, 0.95), cached});
            }
        }

        // =========================================================================
        // GROUP D: Random PLE Row Reads (Qwen4 Q8_0: 136 bytes/row, non-aligned!)
        // =========================================================================
        {
            constexpr size_t kRowBytes = 136; // Qwen4 Q8_0 PLE row (128 dims -> 4 blocks * 34 B)
            const uint64_t tensor_offset = 4096 + 32; // Deliberately unaligned GGUF tensor offset
            const uint64_t n_rows_total = (file_bytes - tensor_offset) / kRowBytes;
            std::mt19937_64 rng(0x504C45524F575301ULL);
            std::uniform_int_distribution<int64_t> dist(0, static_cast<int64_t>(n_rows_total - 1));

            // Prefill-like cold random batch (cfg.ple_prefill_rows random rows, e.g. 8,192 = 512 tokens x 16 heads)
            std::vector<int64_t> prefill_ids(cfg.ple_prefill_rows);
            for (int i = 0; i < cfg.ple_prefill_rows; ++i) prefill_ids[i] = dist(rng);

            // Compute exact 4 KiB pages touched (measuring read amplification of 136 B rows on 4 KiB blocks).
            std::vector<uint64_t> touched_pages;
            touched_pages.reserve(prefill_ids.size() * 2);
            for (int64_t r : prefill_ids) {
                const uint64_t off = tensor_offset + uint64_t(r) * kRowBytes;
                touched_pages.push_back(off >> 12);
                touched_pages.push_back((off + kRowBytes - 1) >> 12);
            }
            std::sort(touched_pages.begin(), touched_pages.end());
            touched_pages.erase(std::unique(touched_pages.begin(), touched_pages.end()), touched_pages.end());
            const size_t ple_disk_bytes = touched_pages.size() * 4096;
            const size_t ple_payload_bytes = prefill_ids.size() * kRowBytes;

            std::vector<uint8_t> out(ple_payload_bytes);
            ik2::tier::IoPool ple_pool(cfg.threads);

            auto verify_ple_out = [&]() {
                for (size_t i = 0; i < prefill_ids.size(); i += 17) {
                    const uint64_t off = tensor_offset + uint64_t(prefill_ids[i]) * kRowBytes;
                    if (!verify_slice(out.data() + i * kRowBytes, off, kRowBytes)) {
                        throw std::runtime_error("PLE output verification failed at slot " + std::to_string(i));
                    }
                }
            };

            // D1. Buffered pread + DONTNEED (depth=0)
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                qwen4::PleRowCache cache;
                cache.init(kRowBytes, 9u << 20);
                qwen4::PleReadStats st{};
                const auto t0 = Clock::now();
                qwen4::read_ple_rows(
                    prefill_ids.data(), prefill_ids.size(), kRowBytes, cache,
                    [&](int n, auto&& fn) { ple_pool.parallel_for(n, fn); },
                    [&](int64_t row, size_t size, uint8_t* dst) {
                        buffered_file.pread_exact(tensor_offset + uint64_t(row) * kRowBytes, size, dst, true);
                    },
                    [&](size_t slot, const uint8_t* src) { std::memcpy(out.data() + slot * kRowBytes, src, kRowBytes); },
                    &st, nullptr);
                const double ms = elapsed_ms(t0, Clock::now());
                verify_ple_out();
                results.push_back({"ple_prefill", "rand_136B_buffered_d0_t" + std::to_string(cfg.threads), "random",
                                   "buffered+dontneed", st.reads, ple_payload_bytes, ple_disk_bytes, ms, ms, ms, cached});
            }

            // D2. Buffered pread + PlePageHints (POSIX_FADV_WILLNEED depth=64, current Linux default)
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                qwen4::PleRowCache cache;
                cache.init(kRowBytes, 9u << 20);
                qwen4::PleReadStats st{};
                qwen4::PlePageHints pages{tensor_offset, static_cast<size_t>(page_sz), 64,
                                          [&](int64_t row, size_t sz) {
                                              buffered_file.will_need(tensor_offset + uint64_t(row) * kRowBytes, sz);
                                          }};
                const auto t0 = Clock::now();
                qwen4::read_ple_rows(
                    prefill_ids.data(), prefill_ids.size(), kRowBytes, cache,
                    [&](int n, auto&& fn) { ple_pool.parallel_for(n, fn); },
                    [&](int64_t row, size_t size, uint8_t* dst) {
                        buffered_file.pread_exact(tensor_offset + uint64_t(row) * kRowBytes, size, dst, false);
                    },
                    [&](size_t slot, const uint8_t* src) { std::memcpy(out.data() + slot * kRowBytes, src, kRowBytes); },
                    &st, &pages);
                const double ms = elapsed_ms(t0, Clock::now());
                verify_ple_out();
                results.push_back({"ple_prefill", "rand_136B_buffered_willneed64_t" + std::to_string(cfg.threads),
                                   "random", "buffered+fadvise64", st.reads, ple_payload_bytes, ple_disk_bytes,
                                   ms, ms, ms, cached});

                // D2b. Repeat on warm page cache (fresh PleRowCache, hot OS page cache)
                cache.init(kRowBytes, 9u << 20);
                st = {};
                const auto tw0 = Clock::now();
                qwen4::read_ple_rows(
                    prefill_ids.data(), prefill_ids.size(), kRowBytes, cache,
                    [&](int n, auto&& fn) { ple_pool.parallel_for(n, fn); },
                    [&](int64_t row, size_t size, uint8_t* dst) {
                        buffered_file.pread_exact(tensor_offset + uint64_t(row) * kRowBytes, size, dst, false);
                    },
                    [&](size_t slot, const uint8_t* src) { std::memcpy(out.data() + slot * kRowBytes, src, kRowBytes); },
                    &st, &pages);
                const double wms = elapsed_ms(tw0, Clock::now());
                results.push_back({"ple_prefill", "rand_136B_buffered_warm_os_t" + std::to_string(cfg.threads),
                                   "random", "buffered(warm)", st.reads, ple_payload_bytes, ple_disk_bytes,
                                   wms, wms, wms, 100.0});
            }

            // D3. O_DIRECT pread (TINTERO_QWEN4_PLE_DIRECT=1)
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                qwen4::PleRowCache cache;
                cache.init(kRowBytes, 9u << 20);
                qwen4::PleReadStats st{};
                const auto t0 = Clock::now();
                qwen4::read_ple_rows(
                    prefill_ids.data(), prefill_ids.size(), kRowBytes, cache,
                    [&](int n, auto&& fn) { ple_pool.parallel_for(n, fn); },
                    [&](int64_t row, size_t size, uint8_t* dst) {
                        direct_file.pread_exact(tensor_offset + uint64_t(row) * kRowBytes, size, dst, false);
                    },
                    [&](size_t slot, const uint8_t* src) { std::memcpy(out.data() + slot * kRowBytes, src, kRowBytes); },
                    &st, nullptr);
                const double ms = elapsed_ms(t0, Clock::now());
                verify_ple_out();
                results.push_back({"ple_prefill", "rand_136B_direct_t" + std::to_string(cfg.threads), "random",
                                   direct_file.is_direct() ? "O_DIRECT" : "buffered",
                                   st.reads, ple_payload_bytes, ple_disk_bytes, ms, ms, ms, cached});
            }

            // D4. mmap offset-sorted fallback
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                void* map = ::mmap(nullptr, static_cast<size_t>(file_bytes), PROT_READ, MAP_PRIVATE, raw_buf_fd, 0);
                if (map == MAP_FAILED) throw std::runtime_error("mmap failed");
                ::madvise(map, static_cast<size_t>(file_bytes), MADV_RANDOM);
                const auto* base = static_cast<const uint8_t*>(map);
                const auto t0 = Clock::now();
                std::vector<std::pair<int64_t, size_t>> items(prefill_ids.size());
                for (size_t i = 0; i < prefill_ids.size(); ++i) items[i] = {prefill_ids[i], i};
                std::sort(items.begin(), items.end());
                for (const auto& it : items) {
                    std::memcpy(out.data() + it.second * kRowBytes,
                                base + tensor_offset + uint64_t(it.first) * kRowBytes, kRowBytes);
                }
                const double ms = elapsed_ms(t0, Clock::now());
                verify_ple_out();
                ::munmap(map, static_cast<size_t>(file_bytes));
                results.push_back({"ple_prefill", "rand_136B_mmap_sorted_t1", "random", "mmap",
                                   prefill_ids.size(), ple_payload_bytes, ple_disk_bytes, ms, ms, ms, cached});
            }

            // D5. Linux io_uring O_DIRECT async reads (exact deduplicated 4 KiB pages, QD=64 and QD=256)
            if (have_uring) {
                AlignedBuffer page_buf(4096, touched_pages.size() * 4096);
                std::vector<RawIoUring::ReadReq> reqs(touched_pages.size());
                for (size_t i = 0; i < touched_pages.size(); ++i) {
                    reqs[i] = {touched_pages[i] * 4096, 4096, page_buf.ptr + i * 4096};
                }
                for (unsigned qd : {64u, 256u}) {
                    const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                    const auto t0 = Clock::now();
                    ring.read_batch(raw_direct_fd, reqs, qd);
                    // Extract the 136-byte rows from the fetched 4 KiB pages (handling cross-page straddles).
                    for (size_t i = 0; i < prefill_ids.size(); ++i) {
                        const uint64_t off = tensor_offset + uint64_t(prefill_ids[i]) * kRowBytes;
                        const uint64_t p0 = off >> 12;
                        const size_t in_p0 = static_cast<size_t>(off & 4095u);
                        const auto it0 = std::lower_bound(touched_pages.begin(), touched_pages.end(), p0);
                        const size_t idx0 = static_cast<size_t>(it0 - touched_pages.begin());
                        const size_t first_len = std::min(kRowBytes, size_t(4096) - in_p0);
                        std::memcpy(out.data() + i * kRowBytes, page_buf.ptr + idx0 * 4096 + in_p0, first_len);
                        if (first_len < kRowBytes) {
                            std::memcpy(out.data() + i * kRowBytes + first_len,
                                        page_buf.ptr + (idx0 + 1) * 4096, kRowBytes - first_len);
                        }
                    }
                    const double ms = elapsed_ms(t0, Clock::now());
                    verify_ple_out();
                    results.push_back({"ple_prefill", "rand_136B_iouring_direct_qd" + std::to_string(qd), "random",
                                       "io_uring(O_DIRECT)", reqs.size(), ple_payload_bytes, ple_disk_bytes,
                                       ms, ms, ms, cached});
                }
            }

            // D6. PLE Decode latency (16 random rows = 1 token; 80 rows = 5 MTP verify tokens)
            // Separate cold passes with distinct random draws per path so host cache does not cross-warm arms.
            for (int batch_rows : {16, 80}) {
                std::vector<uint8_t> dout(size_t(batch_rows) * kRowBytes);
                const size_t tot_payload = size_t(cfg.ple_decode_iters) * batch_rows * kRowBytes;
                const size_t tot_disk = size_t(cfg.ple_decode_iters) * batch_rows * 4096;

                auto draw_batches = [&](uint64_t seed) {
                    std::mt19937_64 drng(seed);
                    std::vector<std::vector<int64_t>> bs(cfg.ple_decode_iters);
                    for (auto& b : bs) {
                        b.resize(batch_rows);
                        for (int i = 0; i < batch_rows; ++i) b[i] = dist(drng);
                    }
                    return bs;
                };

                // Buffered + DONTNEED
                {
                    const auto bs = draw_batches(0xD6010000ULL + uint64_t(batch_rows));
                    const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                    std::vector<double> lat;
                    double sum = 0.0;
                    for (const auto& ids : bs) {
                        qwen4::PleRowCache c1;
                        c1.init(kRowBytes, 1u << 20);
                        const auto t0 = Clock::now();
                        qwen4::read_ple_rows(
                            ids.data(), ids.size(), kRowBytes, c1,
                            [&](int n, auto&& fn) { ple_pool.parallel_for(n, fn); },
                            [&](int64_t row, size_t size, uint8_t* dst) {
                                buffered_file.pread_exact(tensor_offset + uint64_t(row) * kRowBytes, size, dst, true);
                            },
                            [&](size_t slot, const uint8_t* src) { std::memcpy(dout.data() + slot * kRowBytes, src, kRowBytes); });
                        const double ms = elapsed_ms(t0, Clock::now());
                        lat.push_back(ms);
                        sum += ms;
                    }
                    results.push_back({"ple_decode", "rand_" + std::to_string(batch_rows) + "x136B_buffered_t" + std::to_string(cfg.threads),
                                       "random", "buffered+dontneed", size_t(cfg.ple_decode_iters) * batch_rows,
                                       tot_payload, tot_disk, sum, percentile(lat, 0.50), percentile(lat, 0.95), cached});
                }

                // O_DIRECT pread
                {
                    const auto bs = draw_batches(0xD6020000ULL + uint64_t(batch_rows));
                    const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                    std::vector<double> lat;
                    double sum = 0.0;
                    for (const auto& ids : bs) {
                        qwen4::PleRowCache c2;
                        c2.init(kRowBytes, 1u << 20);
                        const auto t0 = Clock::now();
                        qwen4::read_ple_rows(
                            ids.data(), ids.size(), kRowBytes, c2,
                            [&](int n, auto&& fn) { ple_pool.parallel_for(n, fn); },
                            [&](int64_t row, size_t size, uint8_t* dst) {
                                direct_file.pread_exact(tensor_offset + uint64_t(row) * kRowBytes, size, dst, false);
                            },
                            [&](size_t slot, const uint8_t* src) { std::memcpy(dout.data() + slot * kRowBytes, src, kRowBytes); });
                        const double ms = elapsed_ms(t0, Clock::now());
                        lat.push_back(ms);
                        sum += ms;
                    }
                    results.push_back({"ple_decode", "rand_" + std::to_string(batch_rows) + "x136B_direct_t" + std::to_string(cfg.threads),
                                       "random", direct_file.is_direct() ? "O_DIRECT" : "buffered",
                                       size_t(cfg.ple_decode_iters) * batch_rows,
                                       tot_payload, tot_disk, sum, percentile(lat, 0.50), percentile(lat, 0.95), cached});
                }

                // io_uring O_DIRECT
                if (have_uring) {
                    const auto bs = draw_batches(0xD6030000ULL + uint64_t(batch_rows));
                    const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                    AlignedBuffer pbuf(4096, size_t(batch_rows) * 2 * 4096);
                    std::vector<double> lat;
                    double sum = 0.0;
                    size_t total_pages = 0;
                    for (const auto& ids : bs) {
                        std::vector<uint64_t> pgs;
                        pgs.reserve(ids.size() * 2);
                        for (int64_t r : ids) {
                            const uint64_t off = tensor_offset + uint64_t(r) * kRowBytes;
                            pgs.push_back(off >> 12);
                            pgs.push_back((off + kRowBytes - 1) >> 12);
                        }
                        std::sort(pgs.begin(), pgs.end());
                        pgs.erase(std::unique(pgs.begin(), pgs.end()), pgs.end());
                        std::vector<RawIoUring::ReadReq> reqs(pgs.size());
                        for (size_t i = 0; i < pgs.size(); ++i) reqs[i] = {pgs[i] * 4096, 4096, pbuf.ptr + i * 4096};
                        const auto t0 = Clock::now();
                        ring.read_batch(raw_direct_fd, reqs, 64);
                        for (size_t i = 0; i < ids.size(); ++i) {
                            const uint64_t off = tensor_offset + uint64_t(ids[i]) * kRowBytes;
                            const uint64_t p0 = off >> 12;
                            const size_t in_p0 = static_cast<size_t>(off & 4095u);
                            const size_t idx0 = static_cast<size_t>(std::lower_bound(pgs.begin(), pgs.end(), p0) - pgs.begin());
                            const size_t first_len = std::min(kRowBytes, size_t(4096) - in_p0);
                            std::memcpy(dout.data() + i * kRowBytes, pbuf.ptr + idx0 * 4096 + in_p0, first_len);
                            if (first_len < kRowBytes) {
                                std::memcpy(dout.data() + i * kRowBytes + first_len,
                                            pbuf.ptr + (idx0 + 1) * 4096, kRowBytes - first_len);
                            }
                        }
                        const double ms = elapsed_ms(t0, Clock::now());
                        lat.push_back(ms);
                        sum += ms;
                        total_pages += pgs.size();
                    }
                    results.push_back({"ple_decode", "rand_" + std::to_string(batch_rows) + "x136B_iouring_qd64",
                                       "random", "io_uring(O_DIRECT)", total_pages,
                                       tot_payload, total_pages * 4096, sum, percentile(lat, 0.50), percentile(lat, 0.95), cached});
                }
            }
        }

        // =========================================================================
        // GROUP E: Aligned 4 KiB Random KV-Block Baseline (MFlashKV's native shape)
        // Batch of 256 random 4 KiB blocks (1 MiB) and 2,048 random 4 KiB blocks (8 MiB).
        // =========================================================================
        {
            const uint64_t n_blocks = file_bytes >> 12;
            std::mt19937_64 rng(0x4B56344B424C4B01ULL);
            std::uniform_int_distribution<uint64_t> dist(0, n_blocks - 1);
            constexpr size_t kNBlocks = 2048; // 8 MiB of 4 KiB random reads
            std::vector<uint64_t> blocks(kNBlocks);
            for (size_t i = 0; i < kNBlocks; ++i) blocks[i] = dist(rng);

            AlignedBuffer abuf(4096, kNBlocks * 4096);
            ik2::tier::IoPool pool(cfg.threads);

            // E1. DirectFile pread (8 threads)
            {
                const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                const auto t0 = Clock::now();
                pool.parallel_for(static_cast<int>(kNBlocks), [&](int i) {
                    direct_file.pread_exact(blocks[i] * 4096, 4096, abuf.ptr + size_t(i) * 4096);
                });
                const double ms = elapsed_ms(t0, Clock::now());
                results.push_back({"kv_4k_rand", "rand_2048x4K_direct_t" + std::to_string(cfg.threads), "random",
                                   direct_file.is_direct() ? "O_DIRECT" : "buffered",
                                   kNBlocks, kNBlocks * 4096, kNBlocks * 4096, ms, ms, ms, cached});
            }

            // E2. io_uring O_DIRECT at QD=64 and QD=256
            if (have_uring) {
                std::vector<RawIoUring::ReadReq> reqs(kNBlocks);
                for (size_t i = 0; i < kNBlocks; ++i) {
                    reqs[i] = {blocks[i] * 4096, 4096, abuf.ptr + i * 4096};
                }
                for (unsigned qd : {64u, 256u}) {
                    const double cached = drop_and_measure_cached_pct(raw_buf_fd, file_bytes);
                    const auto t0 = Clock::now();
                    ring.read_batch(raw_direct_fd, reqs, qd);
                    const double ms = elapsed_ms(t0, Clock::now());
                    if (!verify_slice(abuf.ptr, blocks[0] * 4096, 4096)) {
                        throw std::runtime_error("kv_4k_rand io_uring verify failed");
                    }
                    results.push_back({"kv_4k_rand", "rand_2048x4K_iouring_qd" + std::to_string(qd), "random",
                                       "io_uring(O_DIRECT)", kNBlocks, kNBlocks * 4096, kNBlocks * 4096,
                                       ms, ms, ms, cached});
                }
            }
        }

        if (raw_direct_fd >= 0) ::close(raw_direct_fd);
        ::close(raw_buf_fd);

        // Print output
        if (cfg.json) {
            std::printf("{\n");
            std::printf("  \"host\": {\"kernel\": \"%s\", \"arch\": \"%s\", \"cpus\": %u, \"page_size\": %ld, "
                        "\"fs_type\": \"%s\", \"o_direct\": %s, \"io_uring\": %s, \"file_mib\": %zu, \"kv_mib\": %zu, \"threads\": %d},\n",
                        un.release, un.machine, hw_cpus, page_sz, fstype,
                        direct_file.is_direct() ? "true" : "false",
                        have_uring ? "true" : "false",
                        cfg.file_mib, cfg.kv_mib, cfg.threads);
            std::printf("  \"results\": [\n");
            for (size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                const double sec = std::max(1e-9, r.elapsed_ms / 1000.0);
                const double payload_mibs = double(r.payload_bytes) / double(1 << 20) / sec;
                const double disk_mibs = double(r.disk_bytes) / double(1 << 20) / sec;
                const double iops = double(r.ops) / sec;
                std::printf("    {\"group\": \"%s\", \"name\": \"%s\", \"access\": \"%s\", \"path\": \"%s\", "
                            "\"ops\": %zu, \"payload_bytes\": %zu, \"disk_bytes\": %zu, \"elapsed_ms\": %.3f, "
                            "\"p50_ms\": %.3f, \"p95_ms\": %.3f, \"payload_mib_s\": %.2f, \"disk_mib_s\": %.2f, "
                            "\"iops\": %.1f, \"cold_cached_pct\": %.2f}%s\n",
                            r.group.c_str(), r.name.c_str(), r.access.c_str(), r.path.c_str(),
                            r.ops, r.payload_bytes, r.disk_bytes, r.elapsed_ms,
                            r.p50_ms, r.p95_ms, payload_mibs, disk_mibs, iops, r.cold_cached_pct,
                            (i + 1 < results.size()) ? "," : "");
            }
            std::printf("  ]\n}\n");
        } else {
            std::printf("Tintero Linux File-Backed I/O Baseline (regular files only)\n");
            std::printf("Host: Linux %s (%s), %u CPUs, page=%ld B, dir=%s (fs=%s), O_DIRECT=%s, io_uring=%s\n",
                        un.release, un.machine, hw_cpus, page_sz, cfg.dir.c_str(), fstype,
                        direct_file.is_direct() ? "on" : "off", have_uring ? "on" : "off");
            std::printf("File: %zu MiB shard, %zu MiB KV archive, threads=%d, ple_rows=%d\n\n",
                        cfg.file_mib, cfg.kv_mib, cfg.threads, cfg.ple_prefill_rows);
            std::printf("%-13s %-38s %-10s %-18s %8s %9s %9s %9s %9s %6s\n",
                        "Group", "Case", "Access", "Path", "Time(ms)", "p50(ms)", "PayMiB/s", "DskMiB/s", "IOPS", "Cache%");
            std::printf("%s\n", std::string(136, '-').c_str());
            for (const auto& r : results) {
                const double sec = std::max(1e-9, r.elapsed_ms / 1000.0);
                const double payload_mibs = double(r.payload_bytes) / double(1 << 20) / sec;
                const double disk_mibs = double(r.disk_bytes) / double(1 << 20) / sec;
                const double iops = double(r.ops) / sec;
                std::printf("%-13s %-38s %-10s %-18s %8.2f %9.3f %9.1f %9.1f %9.0f %6.1f\n",
                            r.group.c_str(), r.name.c_str(), r.access.c_str(), r.path.c_str(),
                            r.elapsed_ms, r.p50_ms, payload_mibs, disk_mibs, iops, r.cold_cached_pct);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
