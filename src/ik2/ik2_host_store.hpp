#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dxgi1_4.h>
#include <malloc.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ik2::tier {

inline void* aligned_alloc_bytes(size_t align, size_t bytes) {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, align);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, align, bytes) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free_bytes(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct HostRamInfo {
    size_t total = 0;
    size_t avail = 0;
};

inline HostRamInfo query_host_ram() {
    HostRamInfo info{};
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        info.total = (size_t)st.ullTotalPhys;
        info.avail = (size_t)st.ullAvailPhys;
    }
#else
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) info.total = (size_t)kb * 1024;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) info.avail = (size_t)kb * 1024;
        }
        std::fclose(f);
    }
    if (info.total == 0) {
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long pg = ::sysconf(_SC_PAGESIZE);
        if (pages > 0 && pg > 0) info.total = (size_t)pages * (size_t)pg;
    }
    if (info.avail == 0) info.avail = info.total / 2;
#endif
    return info;
}

// Query current process resident set size (VmRSS) on POSIX. Returns 0 if unavailable.
inline size_t query_process_rss_bytes() {
#ifndef _WIN32
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    size_t rss = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "VmRSS: %llu kB", &kb) == 1) {
            rss = static_cast<size_t>(kb) * 1024;
            break;
        }
    }
    std::fclose(f);
    return rss;
#else
    return 0;
#endif
}

// Adaptive pinned host RAM budget for expert caching.
// Accounts for live host MemAvailable and remaining non-reclaimable cgroup room (which already
// reflects this process RSS, the server, and any loaded vision encoder) using bounded proportional
// reserves instead of fixed 2-2.5 GiB deductions. When the full offloaded model fits above the
// strict safety floor, stretches into that band (also saving the pinned staging ring) instead of
// spilling the last few percent unnecessarily.
struct AdaptiveHostBudget {
    size_t budget = 0;
    size_t sys_cap = 0;
    size_t cg_cap = 0;
    bool stretched_to_fit = false;
};

inline AdaptiveHostBudget compute_adaptive_host_ram_budget(
    const HostRamInfo& ram,
    size_t cg_limit,
    size_t cg_avail,
    size_t proc_rss,
    size_t total_offload_bytes,
    size_t partial_stage_bytes,
    bool is_windows =
#ifdef _WIN32
        true
#else
        false
#endif
) {
    AdaptiveHostBudget out{};
    if (ram.avail == 0 || total_offload_bytes == 0) return out;

    const size_t sys_min_res = is_windows ? (size_t(1536) << 20) : (size_t(1024) << 20);
    const size_t sys_max_res = is_windows ? (size_t(3072) << 20) : (size_t(2048) << 20);
    const size_t sys_normal_res = std::clamp(ram.avail / (is_windows ? 8 : 10), sys_min_res, sys_max_res);
    const size_t sys_normal = ram.avail > sys_normal_res ? (ram.avail - sys_normal_res) : 0;
    const size_t sys_floor = ram.avail > sys_min_res ? (ram.avail - sys_min_res) : 0;

    size_t cg_normal = std::numeric_limits<size_t>::max();
    size_t cg_floor = std::numeric_limits<size_t>::max();
    if (cg_limit > 0) {
        const size_t avail_room = (cg_avail != std::numeric_limits<size_t>::max())
            ? cg_avail
            : (cg_limit > proc_rss ? (cg_limit - proc_rss) : 0);
        constexpr size_t kCgMinReserve = size_t(768) << 20;
        constexpr size_t kCgMaxReserve = size_t(1536) << 20;
        const size_t cg_normal_res = std::clamp(avail_room / 10, kCgMinReserve, kCgMaxReserve);
        cg_normal = avail_room > cg_normal_res ? (avail_room - cg_normal_res) : 0;
        cg_floor = avail_room > kCgMinReserve ? (avail_room - kCgMinReserve) : 0;
    }

    const size_t normal_cap = std::min(sys_normal, cg_normal);
    const size_t floor_cap = std::min(sys_floor, cg_floor);
    out.sys_cap = sys_normal;
    out.cg_cap = cg_normal;

    if (total_offload_bytes <= normal_cap) {
        out.budget = total_offload_bytes;
    } else if (total_offload_bytes <= floor_cap) {
        out.budget = total_offload_bytes;
        out.stretched_to_fit = true;
    } else {
        out.budget = normal_cap > partial_stage_bytes ? (normal_cap - partial_stage_bytes) : 0;
    }
    return out;
}

// Default RAM budget for experts when auto-sizing: leave OS & desktop headroom so the machine stays responsive.
inline size_t default_host_ram_budget(const HostRamInfo& info = query_host_ram()) {
    if (info.avail == 0) return 0;
#ifdef _WIN32
    const size_t min_headroom = 4ULL << 30;
    const size_t pct_headroom = (info.total / 100) * 15;
#else
    const size_t min_headroom = 2ULL << 30;
    const size_t pct_headroom = (info.total / 100) * 10;
#endif
    const size_t headroom = std::max(min_headroom, pct_headroom);
    return info.avail > headroom ? info.avail - headroom : 0;
}

// Query real GPU-wide physical free VRAM via NVML on Windows WDDM (where cudaMemGetInfo can omit
// VRAM held by other desktop processes like browsers/compositors). Returns 0 if NVML is unavailable.
inline size_t query_win32_nvml_free_vram(const char* pci_bus_id, unsigned int fallback_index = 0) {
#ifdef _WIN32
    struct NvmlMem {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };
    using InitFn = int (*)(void);
    using ShutFn = int (*)(void);
    using ByPciFn = int (*)(const char*, void**);
    using ByIdxFn = int (*)(unsigned int, void**);
    using MemFn = int (*)(void*, NvmlMem*);

    HMODULE lib = LoadLibraryA("nvml.dll");
    if (!lib) lib = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    if (!lib) return 0;

    size_t free_bytes = 0;
    auto init_fn = reinterpret_cast<InitFn>(GetProcAddress(lib, "nvmlInit_v2"));
    auto shut_fn = reinterpret_cast<ShutFn>(GetProcAddress(lib, "nvmlShutdown"));
    auto by_pci = reinterpret_cast<ByPciFn>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto by_idx = reinterpret_cast<ByIdxFn>(GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto mem_fn = reinterpret_cast<MemFn>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo"));
    if (init_fn && shut_fn && mem_fn && init_fn() == 0) {
        void* dev = nullptr;
        int rc = (pci_bus_id && pci_bus_id[0] && by_pci) ? by_pci(pci_bus_id, &dev) : -1;
        if ((rc != 0 || !dev) && by_idx) rc = by_idx(fallback_index, &dev);
        if (rc == 0 && dev) {
            NvmlMem m{};
            if (mem_fn(dev, &m) == 0 && m.free > 0) free_bytes = static_cast<size_t>(m.free);
        }
        shut_fn();
    }
    FreeLibrary(lib);
    return free_bytes;
#else
    (void)pci_bus_id;
    (void)fallback_index;
    return 0;
#endif
}

// The same NVML reading for callers that poll: the library and device handle are opened once
// and kept, so a call costs one nvmlDeviceGetMemoryInfo. free_bytes() returns false when NVML
// is unavailable (always on other platforms).
class Win32NvmlFreeVram {
public:
    Win32NvmlFreeVram() = default;
    Win32NvmlFreeVram(const Win32NvmlFreeVram&) = delete;
    Win32NvmlFreeVram& operator=(const Win32NvmlFreeVram&) = delete;
    ~Win32NvmlFreeVram() { close(); }

    bool open(const char* pci_bus_id, unsigned int fallback_index = 0) {
#ifdef _WIN32
        close();
        using InitFn = int (*)(void);
        using ByPciFn = int (*)(const char*, void**);
        using ByIdxFn = int (*)(unsigned int, void**);
        lib_ = LoadLibraryA("nvml.dll");
        if (!lib_) lib_ = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
        if (!lib_) return false;
        auto init_fn = reinterpret_cast<InitFn>(GetProcAddress(lib_, "nvmlInit_v2"));
        auto by_pci = reinterpret_cast<ByPciFn>(GetProcAddress(lib_, "nvmlDeviceGetHandleByPciBusId_v2"));
        auto by_idx = reinterpret_cast<ByIdxFn>(GetProcAddress(lib_, "nvmlDeviceGetHandleByIndex_v2"));
        shut_fn_ = reinterpret_cast<ShutFn>(GetProcAddress(lib_, "nvmlShutdown"));
        mem_fn_ = reinterpret_cast<MemFn>(GetProcAddress(lib_, "nvmlDeviceGetMemoryInfo"));
        if (!init_fn || !shut_fn_ || !mem_fn_ || init_fn() != 0) {
            FreeLibrary(lib_);
            lib_ = nullptr;
            return false;
        }
        inited_ = true;
        int rc = (pci_bus_id && pci_bus_id[0] && by_pci) ? by_pci(pci_bus_id, &dev_) : -1;
        if ((rc != 0 || !dev_) && by_idx) rc = by_idx(fallback_index, &dev_);
        if (rc != 0 || !dev_) {
            close();
            return false;
        }
        return true;
#else
        (void)pci_bus_id;
        (void)fallback_index;
        return false;
#endif
    }

    bool free_bytes(size_t& out) const {
#ifdef _WIN32
        if (!dev_ || !mem_fn_) return false;
        NvmlMem m{};
        if (mem_fn_(dev_, &m) != 0) return false;
        out = static_cast<size_t>(m.free);
        return true;
#else
        (void)out;
        return false;
#endif
    }

    void close() {
#ifdef _WIN32
        if (inited_ && shut_fn_) shut_fn_();
        if (lib_) FreeLibrary(lib_);
        lib_ = nullptr;
        dev_ = nullptr;
        shut_fn_ = nullptr;
        mem_fn_ = nullptr;
        inited_ = false;
#endif
    }

private:
#ifdef _WIN32
    struct NvmlMem {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };
    using ShutFn = int (*)(void);
    using MemFn = int (*)(void*, NvmlMem*);
    HMODULE lib_ = nullptr;
    void* dev_ = nullptr;
    ShutFn shut_fn_ = nullptr;
    MemFn mem_fn_ = nullptr;
    bool inited_ = false;
#endif
};

struct Win32DxgiVramInfo {
    size_t dedicated = 0;
    size_t budget = 0;
    size_t usage = 0;
    size_t avail = 0;
};

struct DxgiAdapterCandidate {
    unsigned int vendor_id = 0;
    size_t dedicated_memory = 0;
    bool is_software = false;
    uint8_t luid[8] = {};
};

inline bool dxgi_luid_nonzero(const uint8_t* luid) {
    if (!luid) return false;
    for (int i = 0; i < 8; ++i) {
        if (luid[i] != 0) return true;
    }
    return false;
}

inline unsigned int dxgi_node_index_from_mask(unsigned int node_mask) {
    if (node_mask == 0) return 0;
    unsigned int idx = 0;
    while ((node_mask & 1u) == 0u) {
        node_mask >>= 1u;
        ++idx;
    }
    return idx;
}

// Select the best non-software DXGI adapter index: exact 8-byte LUID match first,
// then preferred PCI vendor ID with the largest dedicated VRAM, then largest dedicated VRAM
// unless `require_vendor` restricts fallback to the requested vendor.
inline int select_dxgi_adapter_index(const DxgiAdapterCandidate* candidates, size_t count,
                                     unsigned int preferred_vendor_id,
                                     const uint8_t* adapter_luid = nullptr,
                                     bool require_vendor = false) {
    const bool have_luid = dxgi_luid_nonzero(adapter_luid);
    int best = -1;
    size_t best_mem = 0;
    bool best_vendor = false;
    for (size_t i = 0; i < count; ++i) {
        const auto& c = candidates[i];
        if (c.is_software) continue;
        if (have_luid && std::memcmp(c.luid, adapter_luid, 8) == 0) {
            return static_cast<int>(i);
        }
        const bool vendor_match = (preferred_vendor_id != 0 && c.vendor_id == preferred_vendor_id);
        if (require_vendor && !vendor_match) continue;
        const bool better =
            (best < 0) || (vendor_match && !best_vendor) || (vendor_match == best_vendor && c.dedicated_memory > best_mem);
        if (better) {
            best = static_cast<int>(i);
            best_mem = c.dedicated_memory;
            best_vendor = vendor_match;
        }
    }
    return best;
}

#ifdef _WIN32
namespace detail {

inline bool open_win32_dxgi_adapter(HMODULE lib, unsigned int preferred_vendor_id, const uint8_t* adapter_luid,
                                    bool require_vendor, IDXGIAdapter3*& out_ad3, size_t& out_dedicated) {
    out_ad3 = nullptr;
    out_dedicated = 0;
    if (!lib) return false;
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    auto create_factory = reinterpret_cast<CreateFactoryFn>(GetProcAddress(lib, "CreateDXGIFactory1"));
    if (!create_factory) return false;
    static const GUID kIID_IDXGIFactory1 = {
        0x770aae78u, 0xf26fu, 0x4dbau, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    static const GUID kIID_IDXGIAdapter3 = {
        0x645967a4u, 0x1392u, 0x4310u, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};
    IDXGIFactory1* factory = nullptr;
    if (FAILED(create_factory(kIID_IDXGIFactory1, reinterpret_cast<void**>(&factory))) || !factory) {
        return false;
    }
    std::vector<IDXGIAdapter1*> adapters;
    std::vector<DxgiAdapterCandidate> candidates;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* ad = nullptr;
        if (factory->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        if (!ad) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(ad->GetDesc1(&desc))) {
            static_assert(sizeof(desc.AdapterLuid) == 8, "DXGI LUID must be 8 bytes");
            DxgiAdapterCandidate cand{};
            cand.vendor_id = static_cast<unsigned int>(desc.VendorId);
            cand.dedicated_memory = static_cast<size_t>(desc.DedicatedVideoMemory);
            cand.is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            std::memcpy(cand.luid, &desc.AdapterLuid, 8);
            adapters.push_back(ad);
            candidates.push_back(cand);
        } else {
            ad->Release();
        }
    }
    const int picked = select_dxgi_adapter_index(
        candidates.data(), candidates.size(), preferred_vendor_id, adapter_luid, require_vendor);
    bool ok = false;
    if (picked >= 0) {
        IDXGIAdapter3* ad3 = nullptr;
        if (SUCCEEDED(adapters[picked]->QueryInterface(kIID_IDXGIAdapter3, reinterpret_cast<void**>(&ad3))) && ad3) {
            out_ad3 = ad3;
            out_dedicated = candidates[picked].dedicated_memory;
            ok = true;
        }
    }
    for (IDXGIAdapter1* ad : adapters) ad->Release();
    factory->Release();
    return ok;
}

} // namespace detail
#endif

// Per-instance handle for querying a GPU's local WDDM VRAM budget and process usage via DXGI.
// Matches a CUDA/HIP device by its 8-byte Windows LUID when available and falls back to PCI vendor ID.
class Win32DxgiVram {
public:
    Win32DxgiVram() = default;
    Win32DxgiVram(const Win32DxgiVram&) = delete;
    Win32DxgiVram& operator=(const Win32DxgiVram&) = delete;
    ~Win32DxgiVram() { close(); }

    bool open(unsigned int preferred_vendor_id = 0x10DEu, const void* adapter_luid = nullptr,
              unsigned int luid_node_mask = 0, bool require_vendor = true) {
#ifdef _WIN32
        close();
        lib_ = LoadLibraryA("dxgi.dll");
        if (!lib_) return false;
        const auto* luid_bytes = static_cast<const uint8_t*>(adapter_luid);
        if (!detail::open_win32_dxgi_adapter(lib_, preferred_vendor_id, luid_bytes, require_vendor, ad3_, dedicated_)) {
            close();
            return false;
        }
        node_index_ = dxgi_node_index_from_mask(luid_node_mask);
        return true;
#else
        (void)preferred_vendor_id;
        (void)adapter_luid;
        (void)luid_node_mask;
        (void)require_vendor;
        return false;
#endif
    }

    bool query(Win32DxgiVramInfo& out) const {
        out = {};
#ifdef _WIN32
        if (!ad3_) return false;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (FAILED(ad3_->QueryVideoMemoryInfo(node_index_, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            return false;
        }
        out.dedicated = dedicated_;
        out.budget = static_cast<size_t>(info.Budget);
        out.usage = static_cast<size_t>(info.CurrentUsage);
        out.avail = info.Budget > info.CurrentUsage ? static_cast<size_t>(info.Budget - info.CurrentUsage) : 0;
        return true;
#else
        return false;
#endif
    }

    void close() {
#ifdef _WIN32
        if (ad3_) {
            ad3_->Release();
            ad3_ = nullptr;
        }
        if (lib_) {
            FreeLibrary(lib_);
            lib_ = nullptr;
        }
        dedicated_ = 0;
        node_index_ = 0;
#endif
    }

private:
#ifdef _WIN32
    HMODULE lib_ = nullptr;
    IDXGIAdapter3* ad3_ = nullptr;
    size_t dedicated_ = 0;
    UINT node_index_ = 0;
#endif
};

// Query real GPU-wide local VRAM budget and process usage via DXGI on Windows WDDM (where hipMemGetInfo
// or cudaMemGetInfo can omit VRAM held by dwm.exe, browsers, and other desktop apps). Uses dynamic
// LoadLibraryA("dxgi.dll") so no extra link library is needed, and caches the IDXGIAdapter3 handle after
// first init (<10 us per call).
inline Win32DxgiVramInfo query_win32_dxgi_vram(unsigned int preferred_vendor_id = 0x1002u,
                                               const void* adapter_luid = nullptr,
                                               unsigned int luid_node_mask = 0,
                                               bool require_vendor = false) {
    Win32DxgiVramInfo out{};
#ifdef _WIN32
    struct CachedAdapter {
        HMODULE lib = nullptr;
        IDXGIAdapter3* ad3 = nullptr;
        size_t dedicated = 0;
        UINT node_index = 0;
        bool initialized = false;
        unsigned int vendor_id = 0;
        bool has_luid = false;
        uint8_t luid[8] = {};
        unsigned int node_mask = 0;
        bool require_vendor = false;
    };
    static std::mutex mu;
    static CachedAdapter cache;
    std::lock_guard<std::mutex> lk(mu);
    const auto* luid_bytes = static_cast<const uint8_t*>(adapter_luid);
    const bool has_luid = dxgi_luid_nonzero(luid_bytes);
    const bool same_luid = (cache.has_luid == has_luid) && (!has_luid || std::memcmp(cache.luid, luid_bytes, 8) == 0);
    if (!cache.initialized || cache.vendor_id != preferred_vendor_id || !same_luid ||
        cache.node_mask != luid_node_mask || cache.require_vendor != require_vendor) {
        if (cache.ad3) {
            cache.ad3->Release();
            cache.ad3 = nullptr;
        }
        cache.dedicated = 0;
        cache.node_index = dxgi_node_index_from_mask(luid_node_mask);
        cache.vendor_id = preferred_vendor_id;
        cache.has_luid = has_luid;
        if (has_luid) std::memcpy(cache.luid, luid_bytes, 8);
        else std::memset(cache.luid, 0, 8);
        cache.node_mask = luid_node_mask;
        cache.require_vendor = require_vendor;
        cache.initialized = true;
        if (!cache.lib) cache.lib = LoadLibraryA("dxgi.dll");
        if (cache.lib) {
            if (!detail::open_win32_dxgi_adapter(cache.lib, preferred_vendor_id, has_luid ? cache.luid : nullptr,
                                                 require_vendor, cache.ad3, cache.dedicated)) {
                FreeLibrary(cache.lib);
                cache.lib = nullptr;
            }
        }
    }
    if (cache.ad3) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(cache.ad3->QueryVideoMemoryInfo(cache.node_index, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            out.dedicated = cache.dedicated;
            out.budget = static_cast<size_t>(info.Budget);
            out.usage = static_cast<size_t>(info.CurrentUsage);
            out.avail = info.Budget > info.CurrentUsage ? static_cast<size_t>(info.Budget - info.CurrentUsage) : 0;
        }
    }
#else
    (void)preferred_vendor_id;
    (void)adapter_luid;
    (void)luid_node_mask;
    (void)require_vendor;
#endif
    return out;
}

// Thread-safe random-access file reader that bypasses the OS page cache when supported
// (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED on Windows, O_DIRECT on Linux).
class DirectFile {
public:
    DirectFile() = default;
    ~DirectFile() { close(); }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    DirectFile(DirectFile&& o) noexcept { move_from(std::move(o)); }
    DirectFile& operator=(DirectFile&& o) noexcept {
        if (this != &o) {
            close();
            move_from(std::move(o));
        }
        return *this;
    }

    void open(const std::string& path, bool prefer_direct = true) {
        close();
        path_ = path;
        direct_ = false;
        sector_ = 4096;
#ifdef _WIN32
        DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        HANDLE h = INVALID_HANDLE_VALUE;
        if (prefer_direct) {
            h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            flags | FILE_FLAG_NO_BUFFERING, nullptr);
            if (h != INVALID_HANDLE_VALUE) direct_ = true;
        }
        if (h == INVALID_HANDLE_VALUE) {
            h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        }
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("DirectFile: cannot open " + path);
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li)) {
            CloseHandle(h);
            throw std::runtime_error("DirectFile: GetFileSizeEx failed for " + path);
        }
        size_ = (uint64_t)li.QuadPart;
        if (direct_) {
            // Query logical sector size for the volume; fall back to 4096 if unavailable.
            char root[4] = {};
            if (path.size() >= 3 && path[1] == ':' && (path[2] == '\\' || path[2] == '/')) {
                root[0] = path[0];
                root[1] = ':';
                root[2] = '\\';
                DWORD spc = 0, bps = 0, fc = 0, tc = 0;
                if (GetDiskFreeSpaceA(root, &spc, &bps, &fc, &tc) && bps >= 512 && (bps & (bps - 1)) == 0)
                    sector_ = std::max<size_t>(4096, bps);
            }
        }
        handle_ = h;
#else
        int fd = -1;
#ifdef O_DIRECT
        if (prefer_direct) {
            fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) direct_ = true;
        }
#endif
        if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("DirectFile: cannot open " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("DirectFile: fstat failed for " + path);
        }
        size_ = (uint64_t)st.st_size;
        fd_ = fd;
#endif
    }

    void close() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
        direct_ = false;
    }

    bool is_open() const {
#ifdef _WIN32
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }
    bool is_direct() const { return direct_; }
    size_t sector_size() const { return sector_; }
    uint64_t file_size() const { return size_; }
    const std::string& path() const { return path_; }

#if defined(__linux__)
    // Advisory only. A later pread still checks the exact bytes and reports errors.
    void will_need(uint64_t offset, size_t bytes) const {
        (void)::posix_fadvise(fd_, (off_t)offset, (off_t)bytes, POSIX_FADV_WILLNEED);
    }
    void advise_random() const {
        if (!direct_ && fd_ >= 0) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    }
#endif

    // Thread-safe exact read of `bytes` at 64-bit `offset` into `dst` (arbitrary alignment).
    void pread_exact(uint64_t offset, size_t bytes, uint8_t* dst, bool discard = true) const {
        if (bytes == 0) return;
        if (offset + bytes > size_) throw std::runtime_error("DirectFile: read past EOF in " + path_);

        // Max single OS read chunk (64 MiB keeps Win32 DWORD and bounce memory bounded).
        constexpr size_t kMaxChunk = 16ULL << 20;
        if (!direct_) {
            size_t done = 0;
            while (done < bytes) {
                const size_t n = std::min(kMaxChunk, bytes - done);
                const size_t got = raw_pread(offset + done, n, dst + done);
                if (got == 0) throw std::runtime_error("DirectFile: unexpected EOF in " + path_);
                done += got;
            }
#ifndef _WIN32
            if (discard) ::posix_fadvise(fd_, (off_t)offset, (off_t)bytes, POSIX_FADV_DONTNEED);
#endif
            return;
        }

        // Direct unbuffered read: align file offset down and length up to sector_ boundaries.
        const size_t align = sector_;
        const uint64_t a_off = offset & ~(uint64_t(align) - 1);
        const size_t head = (size_t)(offset - a_off);
        const uint64_t end = offset + bytes;
        const uint64_t a_end = (end + align - 1) & ~(uint64_t(align) - 1);

        // Thread-local aligned bounce buffer avoids per-read heap churn and stays page-aligned.
        struct Bounce {
            uint8_t* ptr = nullptr;
            size_t cap = 0;
            ~Bounce() { aligned_free_bytes(ptr); }
            uint8_t* ensure(size_t align_b, size_t need) {
                if (cap < need) {
                    aligned_free_bytes(ptr);
                    ptr = static_cast<uint8_t*>(aligned_alloc_bytes(align_b, need));
                    if (!ptr) throw std::bad_alloc();
                    cap = need;
                }
                return ptr;
            }
        };
        thread_local Bounce bounce;

        size_t copied = 0;
        uint64_t cur_a = a_off;
        while (copied < bytes) {
            const size_t rem_a = (size_t)(a_end - cur_a);
            const size_t chunk_a = std::min(kMaxChunk, rem_a);
            uint8_t* buf = bounce.ensure(align, chunk_a);
            size_t got_total = 0;
            // On the final chunk, EOF may be unaligned if file_size() is not a multiple of sector_.
            const uint64_t max_possible = cur_a < size_ ? std::min<uint64_t>(chunk_a, size_ - cur_a) : 0;
            while (got_total < max_possible) {
                const size_t req = chunk_a - got_total;
                const size_t got = raw_pread(cur_a + got_total, req, buf + got_total);
                if (got == 0) break;
                got_total += got;
            }
            const size_t slice_off = (cur_a == a_off) ? head : 0;
            const size_t avail_in_chunk = got_total > slice_off ? got_total - slice_off : 0;
            const size_t take = std::min(bytes - copied, avail_in_chunk);
            if (take == 0) throw std::runtime_error("DirectFile: short direct read in " + path_);
            std::memcpy(dst + copied, buf + slice_off, take);
            copied += take;
            cur_a += chunk_a;
        }
    }

private:
    size_t raw_pread(uint64_t offset, size_t bytes, uint8_t* dst) const {
#ifdef _WIN32
        struct EventHolder {
            HANDLE ev = nullptr;
            EventHolder() : ev(CreateEventA(nullptr, TRUE, FALSE, nullptr)) {}
            ~EventHolder() {
                if (ev) CloseHandle(ev);
            }
        };
        thread_local EventHolder holder;
        if (!holder.ev) throw std::runtime_error("DirectFile: CreateEvent failed");
        ResetEvent(holder.ev);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(offset >> 32);
        ov.hEvent = holder.ev;
        DWORD got = 0;
        const DWORD req = (DWORD)std::min<size_t>(bytes, 0x7FFFF000ULL);
        BOOL ok = ReadFile(handle_, dst, req, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(handle_, &ov, &got, TRUE)) {
                    const DWORD err2 = GetLastError();
                    if (err2 == ERROR_HANDLE_EOF) return 0;
                    throw std::runtime_error("DirectFile: GetOverlappedResult error " + std::to_string(err2) +
                                             " on " + path_);
                }
            } else if (err == ERROR_HANDLE_EOF) {
                return 0;
            } else {
                throw std::runtime_error("DirectFile: ReadFile error " + std::to_string(err) + " on " + path_);
            }
        }
        return (size_t)got;
#else
        for (;;) {
            const ssize_t r = ::pread(fd_, dst, bytes, (off_t)offset);
            if (r >= 0) return (size_t)r;
            if (errno == EINTR) continue;
            throw std::runtime_error("DirectFile: pread error " + std::to_string(errno) + " on " + path_);
        }
#endif
    }

    void move_from(DirectFile&& o) noexcept {
        path_ = std::move(o.path_);
        size_ = o.size_;
        sector_ = o.sector_;
        direct_ = o.direct_;
#ifdef _WIN32
        handle_ = o.handle_;
        o.handle_ = INVALID_HANDLE_VALUE;
#else
        fd_ = o.fd_;
        o.fd_ = -1;
#endif
        o.size_ = 0;
        o.direct_ = false;
    }

    std::string path_;
    uint64_t size_ = 0;
    size_t sector_ = 4096;
    bool direct_ = false;
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// Simple persistent worker pool for parallel disk expert reads without per-token thread creation overhead.
class IoPool {
public:
    explicit IoPool(int n_threads = 0) { start(n_threads); }
    ~IoPool() { stop(); }
    IoPool(const IoPool&) = delete;
    IoPool& operator=(const IoPool&) = delete;

    void start(int n_threads) {
        stop();
        if (n_threads <= 1) return;
        stop_ = false;
        workers_.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.emplace_back([this]() {
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [this]() { return stop_ || !q_.empty(); });
                        if (stop_ && q_.empty()) return;
                        task = std::move(q_.front());
                        q_.pop_front();
                    }
                    try {
                        task();
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu_);
                        if (!err_) err_ = std::current_exception();
                    }
                    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mu_);
                        done_cv_.notify_all();
                    }
                }
            });
        }
    }

    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_)
            if (w.joinable()) w.join();
        workers_.clear();
    }

    int size() const { return (int)workers_.size(); }

    template <typename Fn>
    void parallel_for(int n, Fn&& fn) {
        if (n <= 0) return;
        if (n == 1 || workers_.empty()) {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        err_ = nullptr;
        pending_.store(n, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) q_.emplace_back([&fn, i]() { fn(i); });
        }
        cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
        }
        if (err_) {
            auto e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<std::function<void()>> q_;
    std::atomic<int> pending_{0};
    bool stop_ = false;
    std::mutex err_mu_;
    std::exception_ptr err_;
};

// Immutable on-disk location of one expert's three tensors (gate, up, down) in a GGUF shard.
struct DiskExpertLoc {
    int file_idx[3] = {-1, -1, -1};
    uint64_t off[3] = {0, 0, 0};
    size_t bytes[3] = {0, 0, 0};
    size_t slot_bytes() const { return bytes[0] + bytes[1] + bytes[2]; }
};

// Host RAM cache + Direct-I/O Disk tier for experts (Tier 2 + Tier 3 beneath VRAM Tier 1).
// Memory allocation and DMA fence synchronization are injected via callbacks so this class
// is 100% unit-testable without CUDA and works identically with cudaHostAlloc / mmap+register.
struct HostExpertStore {
    using AllocFn = std::function<uint8_t*(size_t)>;
    using FreeFn = std::function<void(uint8_t*)>;
    using WaitFenceFn = std::function<void(uint64_t)>;
    // Optional callback returning >= 0 (VRAM hotness score) if expert (l, e) is currently resident
    // in VRAM and safe to reclaim from RAM, or -1 if it is not in VRAM.
    using VramScoreFn = std::function<int(int, int)>;

    static constexpr int kReservedOwner = -2;
    // Cap each individual pinned host allocation so Windows WDDM does not reject a single
    // multi-GiB cudaHostAlloc call even when ample physical RAM is available.
    static constexpr size_t kDefaultMaxChunkBytes = 256ULL << 20;

    struct Pool {
        size_t slot_bytes = 0;
        int n_slots = 0;
        int n_layers = 0;
        int chunk_slots = 0;
        int clock_hand = 0;
        int vram_reclaim_hand = 0;
        int free_slots = 0;
        std::vector<uint8_t*> chunks;
        std::vector<int> owner;       // slot -> expert idx (l * E + e), -1 if free, kReservedOwner if uncommitted
        std::vector<uint8_t> freq;    // clock / LFU score [0..7]
        std::vector<uint64_t> stamp;  // last access tick (protects current-batch slots)
        std::vector<uint64_t> fence;  // DMA fence sequence (must wait before overwriting)

        uint8_t* slot_ptr(int s) const {
            const int ci = s / chunk_slots;
            const int off = s % chunk_slots;
            return chunks[ci] + (size_t)off * slot_bytes;
        }
        int slot_chunk(int s) const { return s / chunk_slots; }
        size_t slot_chunk_offset(int s) const { return (size_t)(s % chunk_slots) * slot_bytes; }
    };

    int n_layers = 0;
    int E = 0;
    bool active = false;
    bool all_in_ram = false;
    size_t requested_ram_budget = 0;
    bool budget_backed_off = false;
    uint64_t tick = 0;
    uint64_t ram_hits = 0;
    std::atomic<uint64_t> disk_hits{0};
    std::atomic<uint64_t> disk_bytes{0};
    uint64_t demotes = 0;

    std::vector<DirectFile> files;
    std::vector<DiskExpertLoc> disk;   // [n_layers * E]
    std::vector<int> layer_pool;       // [n_layers]
    std::vector<int> loc;              // [n_layers * E] -> slot in pool, -1 if disk-only
    std::vector<Pool> pools;
    // Small fallback staging buffer used only when a pool has 0 RAM slots (pure VRAM + Disk).
    std::vector<uint8_t*> stage_bufs;
    size_t stage_bytes = 0;
    IoPool io_pool;

    // Optional background warmer for remaining disk-cold experts once all_in_ram is nearly full.
    std::thread bg_thread;
    std::mutex bg_mu;
    std::condition_variable bg_cv;
    std::vector<uint8_t> bg_loading;   // [n_layers * E] -> 1 while a thread is reading from disk
    std::atomic<bool> bg_stop{false};
    std::atomic<bool> bg_active{false};
    bool bg_launched = false;
    bool bg_warm_enabled = []() {
        const char* v = std::getenv("TINTERO_QWEN4_HOST_BG_WARM");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();

    AllocFn alloc_fn;
    FreeFn free_fn;
    WaitFenceFn wait_fence_fn;

    HostExpertStore() = default;
    ~HostExpertStore() { release(); }
    HostExpertStore(const HostExpertStore&) = delete;
    HostExpertStore& operator=(const HostExpertStore&) = delete;

    void stop_bg_warm() {
        bg_stop.store(true, std::memory_order_release);
        if (bg_thread.joinable()) bg_thread.join();
        bg_active.store(false, std::memory_order_release);
        bg_launched = false;
        bg_loading.clear();
    }

    void free_pool_allocations() {
        if (free_fn) {
            for (auto& p : pools) {
                for (auto* ptr : p.chunks)
                    if (ptr) free_fn(ptr);
                p.chunks.clear();
                p.chunk_slots = 0;
            }
            for (auto* b : stage_bufs)
                if (b) free_fn(b);
        } else {
            for (auto& p : pools) {
                p.chunks.clear();
                p.chunk_slots = 0;
            }
        }
        stage_bufs.clear();
        stage_bytes = 0;
    }

    void release() {
        stop_bg_warm();
        io_pool.stop();
        free_pool_allocations();
        pools.clear();
        files.clear();
        disk.clear();
        layer_pool.clear();
        loc.clear();
        active = false;
        all_in_ram = false;
        requested_ram_budget = 0;
        budget_backed_off = false;
    }

    size_t total_ram_bytes() const {
        size_t b = 0;
        for (const auto& p : pools) b += (size_t)p.n_slots * p.slot_bytes;
        return b;
    }
    int total_ram_slots() const {
        int s = 0;
        for (const auto& p : pools) s += p.n_slots;
        return s;
    }

    bool has_in_ram(int l, int e) const { return active && loc[(size_t)l * E + e] >= 0; }

    // Configure per-size-class RAM pools to fit within `ram_budget`, open DirectFile handles,
    // and start the parallel disk I/O worker pool.
    // Backing buffers are allocated in chunks of at most `max_chunk_bytes` and, if pinned host
    // allocation hits an OS/driver limit (e.g. Windows WDDM), chunk size and RAM budget back off
    // gracefully instead of discarding the entire pinned host store.
    void init(const std::vector<std::string>& shard_paths, int n_layers_in, int E_in,
              std::vector<DiskExpertLoc> disk_locs, size_t ram_budget, int io_threads, bool prefer_direct,
              AllocFn alloc_cb, FreeFn free_cb, WaitFenceFn wait_fence_cb = nullptr, int max_stage = 32,
              bool always_stage = false, size_t max_chunk_bytes = kDefaultMaxChunkBytes) {
        release();
        n_layers = n_layers_in;
        E = E_in;
        disk = std::move(disk_locs);
        alloc_fn = std::move(alloc_cb);
        free_fn = std::move(free_cb);
        wait_fence_fn = std::move(wait_fence_cb);
        requested_ram_budget = ram_budget;
        budget_backed_off = false;
        layer_pool.assign(n_layers, -1);
        loc.assign((size_t)n_layers * E, -1);
        bg_loading.assign((size_t)n_layers * E, 0);
        bg_stop.store(false, std::memory_order_release);
        bg_active.store(false, std::memory_order_release);
        bg_launched = false;

        files.resize(shard_paths.size());
        for (size_t i = 0; i < shard_paths.size(); ++i) files[i].open(shard_paths[i], prefer_direct);

        // Group layers by exact expert byte size (rounded up to 256 B for GPU alignment).
        std::map<size_t, std::vector<int>> by_sb;
        size_t max_sb = 0;
        size_t total_model_exp = 0;
        for (int l = 0; l < n_layers; ++l) {
            const size_t raw = disk[(size_t)l * E].slot_bytes();
            const size_t sb = (raw + 255) / 256 * 256;
            by_sb[sb].push_back(l);
            max_sb = std::max(max_sb, sb);
            total_model_exp += (size_t)E * sb;
        }

        pools.resize(by_sb.size());
        std::vector<int> pmax(pools.size(), 0);
        size_t pi = 0;
        for (const auto& kv : by_sb) {
            pools[pi].slot_bytes = kv.first;
            pools[pi].n_layers = (int)kv.second.size();
            for (int l : kv.second) layer_pool[l] = (int)pi;
            pmax[pi] = pools[pi].n_layers * E;
            ++pi;
        }

        auto try_allocate = [&](size_t attempt_budget, size_t chunk_cap, size_t& allocated_bytes_out,
                                size_t& max_ok_chunk_out, size_t& failed_chunk_out) -> bool {
            free_pool_allocations();
            allocated_bytes_out = 0;
            max_ok_chunk_out = 0;
            failed_chunk_out = 0;
            all_in_ram = (attempt_budget >= total_model_exp);
            if (all_in_ram) {
                for (size_t p = 0; p < pools.size(); ++p) pools[p].n_slots = pmax[p];
            } else {
                // Distribute RAM slots proportionally across layer size classes.
                auto used_for = [&](double spl) {
                    size_t u = 0;
                    for (size_t p = 0; p < pools.size(); ++p) {
                        const int ns = std::clamp((int)std::floor(pools[p].n_layers * spl), 0, pmax[p]);
                        u += (size_t)ns * pools[p].slot_bytes;
                    }
                    return u;
                };
                double lo = 0.0, hi = (double)E;
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    if (used_for(mid) <= attempt_budget) lo = mid;
                    else hi = mid;
                }
                size_t used = 0;
                for (size_t p = 0; p < pools.size(); ++p) {
                    pools[p].n_slots = std::clamp((int)std::floor(pools[p].n_layers * lo), 0, pmax[p]);
                    used += (size_t)pools[p].n_slots * pools[p].slot_bytes;
                }
                size_t rem = attempt_budget > used ? attempt_budget - used : 0;
                bool grew = true;
                while (grew) {
                    grew = false;
                    for (size_t p = 0; p < pools.size(); ++p) {
                        if (pools[p].n_slots < pmax[p] && pools[p].slot_bytes <= rem) {
                            ++pools[p].n_slots;
                            rem -= pools[p].slot_bytes;
                            grew = true;
                        }
                    }
                }
            }

            // Allocate chunked pinned host buffers per pool.
            for (auto& P : pools) {
                if (P.n_slots <= 0) continue;
                const size_t cap = std::max(chunk_cap, P.slot_bytes);
                P.chunk_slots = (int)std::clamp<size_t>(cap / P.slot_bytes, 1, (size_t)P.n_slots);
                const int n_chunks = (P.n_slots + P.chunk_slots - 1) / P.chunk_slots;
                P.chunks.reserve(n_chunks);
                for (int c = 0; c < n_chunks; ++c) {
                    const int sc = std::min(P.chunk_slots, P.n_slots - c * P.chunk_slots);
                    const size_t cbytes = (size_t)sc * P.slot_bytes;
                    uint8_t* ptr = alloc_fn(cbytes);
                    if (!ptr) {
                        failed_chunk_out = cbytes;
                        free_pool_allocations();
                        return false;
                    }
                    P.chunks.push_back(ptr);
                    allocated_bytes_out += cbytes;
                    max_ok_chunk_out = std::max(max_ok_chunk_out, cbytes);
                }
            }

            // Allocate small staging ring if any pool has fewer slots than a batch (or caller wants streaming bypass).
            bool need_stage = always_stage && !all_in_ram;
            for (const auto& P : pools)
                if (P.n_slots < max_stage) need_stage = true;
            if (need_stage && max_stage > 0 && max_sb > 0) {
                stage_bytes = max_sb;
                stage_bufs.reserve(max_stage);
                for (int i = 0; i < max_stage; ++i) {
                    uint8_t* ptr = alloc_fn(stage_bytes);
                    if (!ptr) {
                        failed_chunk_out = stage_bytes;
                        free_pool_allocations();
                        return false;
                    }
                    stage_bufs.push_back(ptr);
                    allocated_bytes_out += stage_bytes;
                    max_ok_chunk_out = std::max(max_ok_chunk_out, stage_bytes);
                }
            }

            for (auto& P : pools) {
                if (P.n_slots <= 0) {
                    P.owner.clear();
                    P.freq.clear();
                    P.stamp.clear();
                    P.fence.clear();
                    P.free_slots = 0;
                    P.clock_hand = 0;
                    P.vram_reclaim_hand = 0;
                    continue;
                }
                P.owner.assign(P.n_slots, -1);
                P.freq.assign(P.n_slots, 0);
                P.stamp.assign(P.n_slots, 0);
                P.fence.assign(P.n_slots, 0);
                P.free_slots = P.n_slots;
                P.clock_hand = 0;
                P.vram_reclaim_hand = 0;
            }
            return true;
        };

        size_t attempt = ram_budget;
        size_t cur_chunk = (max_chunk_bytes > 0) ? max_chunk_bytes : kDefaultMaxChunkBytes;
        const size_t min_budget = (ram_budget > 0 && max_sb > 0)
            ? std::min(max_sb * 16, std::max(max_sb, ram_budget / 4))
            : 0;
        const size_t stage_reserve = (max_stage > 0 && max_sb > 0) ? (size_t)max_stage * max_sb : 0;
        bool allocated_ok = false;
        for (int tries = 0; tries < 32; ++tries) {
            size_t got = 0, max_ok_chunk = 0, failed_chunk = 0;
            if (try_allocate(attempt, cur_chunk, got, max_ok_chunk, failed_chunk)) {
                budget_backed_off = (attempt < ram_budget);
                allocated_ok = true;
                break;
            }
            if (attempt == 0) break;
            if (failed_chunk > max_ok_chunk && failed_chunk > max_sb && cur_chunk > max_sb) {
                // Failed on a larger chunk than any that succeeded so far (e.g. Windows per-allocation cap):
                // halve chunk size before reducing total RAM budget.
                const size_t next_chunk = std::max(max_sb, std::min(cur_chunk, failed_chunk) / 2);
                if (next_chunk < cur_chunk) {
                    cur_chunk = next_chunk;
                    continue;
                }
            }
            if (got == 0) break;
            const size_t cap_from_got = (got > stage_reserve) ? ((got - stage_reserve) * 7 / 8) : 0;
            const size_t cap_from_prev = (attempt * 3) / 4;
            size_t next_budget = (cap_from_got > 0) ? std::min(cap_from_prev, cap_from_got) : cap_from_prev;
            if (next_budget >= attempt) next_budget = (attempt > max_sb) ? (attempt - max_sb) : 0;
            if (next_budget < min_budget) break;
            attempt = next_budget;
        }
        if (!allocated_ok) throw std::bad_alloc();

        io_pool.start(std::max(1, io_threads));
        active = true;
    }

    // Read one expert's 3 tensors contiguously into `dst` (gate | up | down).
    // Coalesces adjacent same-file roles (such as fused gate_up GGUF tensors) into one direct read.
    void read_expert_from_disk(int l, int e, uint8_t* dst) const {
        const auto& d = disk[(size_t)l * E + e];
        if (d.file_idx[0] == d.file_idx[1] && d.off[1] == d.off[0] + d.bytes[0]) {
            const size_t gu = d.bytes[0] + d.bytes[1];
            files[d.file_idx[0]].pread_exact(d.off[0], gu, dst);
            files[d.file_idx[2]].pread_exact(d.off[2], d.bytes[2], dst + gu);
            return;
        }
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            files[d.file_idx[r]].pread_exact(d.off[r], d.bytes[r], dst + off);
            off += d.bytes[r];
        }
    }

    // Copy an already-read expert buffer into a free RAM slot (used during VRAM warmup to back
    // eviction-candidate VRAM experts in surplus RAM slots at zero extra disk I/O).
    bool insert_free_ram(int l, int e, const uint8_t* src, uint8_t init_freq = 1) {
        if (!active || l < 0 || l >= n_layers || e < 0 || e >= E) return false;
        const int idx = l * E + e;
        if (loc[idx] >= 0) return true;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        for (int s = 0; s < P.n_slots; ++s) {
            if (P.owner[s] == -1) {
                std::memcpy(P.slot_ptr(s), src, disk[idx].slot_bytes());
                P.owner[s] = idx;
                P.freq[s] = init_freq;
                P.stamp[s] = 0;
                P.fence[s] = 0;
                loc[idx] = s;
                if (P.free_slots > 0) --P.free_slots;
                return true;
            }
        }
        return false;
    }

    int surplus_ram_slots_for_layer(int l, int vram_count_in_pool) const {
        if (!active || l < 0 || l >= n_layers) return 0;
        const Pool& P = pools[layer_pool[l]];
        const int total_in_pool = P.n_layers * E;
        const int non_vram = std::max(0, total_in_pool - vram_count_in_pool);
        return std::max(0, P.n_slots - non_vram);
    }

    // Pre-populate the RAM pools in parallel with the highest-priority experts not already in VRAM.
    // `skip_in_vram(l, e)` returns true if the expert is already warm in VRAM so we maximize the
    // disjoint union (VRAM U RAM) and never read VRAM experts twice from disk at startup.
    // When `preserve_existing` is true, experts already backed in RAM (e.g. surplus VRAM-eviction
    // backups inserted during VRAM warmup) are kept in their slots and only free slots are filled.
    // Returns {experts_loaded, bytes_loaded}.
    struct WarmResult {
        int loaded = 0;
        size_t bytes = 0;
    };
    WarmResult warm_ram(const std::vector<uint64_t>& counts, const std::function<bool(int, int)>& skip_in_vram = nullptr,
                        bool preserve_existing = false) {
        WarmResult res;
        if (!active) return res;
        struct LoadJob {
            int l, e, p, slot;
            uint8_t* dst;
            size_t bytes;
        };
        std::vector<LoadJob> jobs;
        for (size_t p = 0; p < pools.size(); ++p) {
            Pool& P = pools[p];
            if (P.n_slots <= 0) continue;
            if (!preserve_existing) {
                // Clear any pre-existing RAM slot mappings cleanly so `loc` can never go stale.
                for (int s = 0; s < P.n_slots; ++s) {
                    if (P.owner[s] >= 0) {
                        if (P.fence[s] != 0 && wait_fence_fn) {
                            wait_fence_fn(P.fence[s]);
                            P.fence[s] = 0;
                        }
                        loc[P.owner[s]] = -1;
                        P.owner[s] = -1;
                        P.freq[s] = 0;
                        P.stamp[s] = 0;
                    }
                }
                P.clock_hand = 0;
                P.vram_reclaim_hand = 0;
                P.free_slots = P.n_slots;
            }

            std::vector<int> free_slots;
            free_slots.reserve(P.n_slots);
            for (int s = 0; s < P.n_slots; ++s)
                if (P.owner[s] == -1) free_slots.push_back(s);
            if (free_slots.empty()) continue;

            std::vector<int> cand;
            cand.reserve(P.n_layers * E);
            for (int l = 0; l < n_layers; ++l) {
                if (layer_pool[l] != (int)p) continue;
                for (int e = 0; e < E; ++e) {
                    const int idx = l * E + e;
                    if (loc[idx] >= 0) continue;
                    if (!all_in_ram && skip_in_vram && skip_in_vram(l, e)) continue;
                    cand.push_back(idx);
                }
            }
            if (!counts.empty()) {
                std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return counts[a] > counts[b]; });
            }
            const int take = std::min((int)cand.size(), (int)free_slots.size());
            for (int i = 0; i < take; ++i) {
                const int s = free_slots[i];
                const int idx = cand[i];
                const int l = idx / E, e = idx % E;
                P.owner[s] = idx;
                P.freq[s] = (!counts.empty() && counts[idx] > 0) ? 2 : 1;
                P.stamp[s] = 0;
                P.fence[s] = 0;
                loc[idx] = s;
                if (P.free_slots > 0) --P.free_slots;
                const size_t sb = disk[idx].slot_bytes();
                jobs.push_back({l, e, (int)p, s, P.slot_ptr(s), sb});
                res.bytes += sb;
            }
        }
        // Sort by on-disk offset so startup reads sweep sequentially across each GGUF shard.
        std::sort(jobs.begin(), jobs.end(), [&](const LoadJob& a, const LoadJob& b) {
            const auto& da = disk[(size_t)a.l * E + a.e];
            const auto& db = disk[(size_t)b.l * E + b.e];
            if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
            return da.off[0] < db.off[0];
        });
        io_pool.parallel_for((int)jobs.size(), [&](int i) {
            const auto& J = jobs[i];
            read_expert_from_disk(J.l, J.e, J.dst);
        });
        res.loaded = (int)jobs.size();
        return res;
    }

    // Stream `n` experts directly from disk in file-offset order through temporary pinned bounce
    // buffers without touching RAM cache pools (used for fast parallel VRAM warmup).
    template <typename ReadyFn, typename SyncFn>
    void stream_from_disk(const std::vector<std::pair<int, int>>& items, ReadyFn&& on_ready, SyncFn&& on_chunk_done) {
        const int n = (int)items.size();
        if (n <= 0) return;
        const int chunk = std::max(1, std::min(n, 16));
        size_t max_b = 0;
        for (int i = 0; i < n; ++i)
            max_b = std::max(max_b, disk[(size_t)items[i].first * E + items[i].second].slot_bytes());
        std::vector<uint8_t*> bufs(chunk, nullptr);
        for (int c = 0; c < chunk; ++c) {
            bufs[c] = alloc_fn(max_b);
            if (!bufs[c]) {
                for (int k = 0; k < c; ++k) free_fn(bufs[k]);
                throw std::bad_alloc();
            }
        }
        try {
            std::vector<int> order(n);
            for (int i = 0; i < n; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const auto& da = disk[(size_t)items[a].first * E + items[a].second];
                const auto& db = disk[(size_t)items[b].first * E + items[b].second];
                if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
                return da.off[0] < db.off[0];
            });
            for (int base = 0; base < n; base += chunk) {
                const int m = std::min(chunk, n - base);
                io_pool.parallel_for(m, [&](int j) {
                    const auto& it = items[order[base + j]];
                    read_expert_from_disk(it.first, it.second, bufs[j]);
                });
                for (int j = 0; j < m; ++j) {
                    const int orig = order[base + j];
                    const auto& it = items[orig];
                    on_ready(orig, bufs[j], disk[(size_t)it.first * E + it.second].slot_bytes());
                }
                on_chunk_done();
            }
        } catch (...) {
            for (auto* b : bufs)
                if (b) free_fn(b);
            throw;
        }
        for (auto* b : bufs)
            if (b) free_fn(b);
    }

    int max_stage_batch() const { return stage_bufs.empty() ? 0 : (int)stage_bufs.size(); }
    bool pool_needs_stage(int l, int batch_n) const {
        if (!active || l < 0 || l >= n_layers) return false;
        return pools[layer_pool[l]].n_slots < batch_n;
    }

    uint64_t next_tick() { return ++tick; }

    // Allocate or evict a RAM slot in pool `p` (never evicts slots touched in current `cur_tick`
    // or slots currently reserved with kReservedOwner).
    // When `vram_score` is supplied, prefers reclaiming RAM copies of experts currently resident
    // in VRAM (favoring the hottest VRAM experts, which are least likely to be evicted back out)
    // before touching any non-VRAM RAM expert. When `vram_dup_only` is true, stops if neither a
    // free slot nor a VRAM-duplicated slot is available.
    int alloc_ram_slot(Pool& P, uint64_t cur_tick, bool allow_evict = true,
                       const VramScoreFn& vram_score = nullptr, bool vram_dup_only = false) {
        if (P.n_slots <= 0) return -1;
        if (P.free_slots > 0) {
            for (int step = 0; step < P.n_slots; ++step) {
                const int s = P.clock_hand;
                P.clock_hand = (P.clock_hand + 1) % P.n_slots;
                if (P.owner[s] == -1) {
                    --P.free_slots;
                    return s;
                }
            }
            P.free_slots = 0;
        }
        if (vram_score) {
            int best_s = -1;
            int best_vs = -1;
            const int window = std::min(P.n_slots, 64);
            for (int step = 0; step < P.n_slots; ++step) {
                const int s = P.vram_reclaim_hand;
                P.vram_reclaim_hand = (P.vram_reclaim_hand + 1) % P.n_slots;
                const int own = P.owner[s];
                if (own == -1) {
                    if (P.free_slots > 0) --P.free_slots;
                    return s;
                }
                if (own < 0 || P.stamp[s] == cur_tick) continue;
                const int vs = vram_score(own / E, own % E);
                if (vs > best_vs) {
                    best_vs = vs;
                    best_s = s;
                    if (best_vs >= 256) break;
                }
                if (step + 1 >= window && best_s >= 0) break;
            }
            if (best_s >= 0) {
                if (P.fence[best_s] != 0 && wait_fence_fn) {
                    wait_fence_fn(P.fence[best_s]);
                    P.fence[best_s] = 0;
                }
                loc[P.owner[best_s]] = -1;
                P.owner[best_s] = -1;
                return best_s;
            }
        }
        if (!allow_evict || vram_dup_only) return -1;
        // Fallback: LFU-clock scan across non-VRAM RAM slots.
        for (int pass = 0; pass < 9; ++pass) {
            for (int step = 0; step < P.n_slots; ++step) {
                const int s = P.clock_hand;
                P.clock_hand = (P.clock_hand + 1) % P.n_slots;
                if (P.owner[s] == -1) {
                    if (P.free_slots > 0) --P.free_slots;
                    return s;
                }
                if (P.owner[s] < 0 || P.stamp[s] == cur_tick) continue;
                if (P.freq[s] == 0) {
                    if (P.fence[s] != 0 && wait_fence_fn) {
                        wait_fence_fn(P.fence[s]);
                        P.fence[s] = 0;
                    }
                    loc[P.owner[s]] = -1;
                    P.owner[s] = -1;
                    return s;
                }
                --P.freq[s];
            }
        }
        return -1;
    }

    // Two-phase transactional demotion: reserve_demote() claims a RAM slot (marked kReservedOwner)
    // WITHOUT publishing loc[idx] so no reader can observe an incomplete copy. The caller must
    // call commit_demote(r, fence_seq) only after the D2H copy and fence/sync succeed, or
    // abort_demote(r) after draining the stream on failure.
    struct DemoteReservation {
        int pool_idx = -1;
        int slot = -1;
        int expert_idx = -1;
        uint8_t init_freq = 1;
        uint64_t cur_tick = 0;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
    };

    DemoteReservation reserve_demote(int l, int e, const VramScoreFn& vram_score,
                                     uint8_t init_freq = 1, bool allow_non_vram_evict = false,
                                     uint64_t batch_tick = 0) {
        if (!active || all_in_ram || l < 0 || l >= n_layers || e < 0 || e >= E) return {};
        const int idx = l * E + e;
        if (loc[idx] >= 0) return {};
        const int p = layer_pool[l];
        Pool& P = pools[p];
        const uint64_t cur_tick = (batch_tick != 0) ? batch_tick : ++tick;
        const int s = alloc_ram_slot(P, cur_tick, allow_non_vram_evict, vram_score, !allow_non_vram_evict);
        if (s < 0) return {};
        P.owner[s] = kReservedOwner;
        P.stamp[s] = cur_tick;
        P.freq[s] = 0;
        P.fence[s] = 0;
        return {p, s, idx, init_freq, cur_tick, P.slot_ptr(s), disk[idx].slot_bytes()};
    }

    void commit_demote(const DemoteReservation& r, uint64_t fence_seq) {
        if (r.pool_idx < 0 || r.slot < 0 || r.expert_idx < 0) return;
        Pool& P = pools[r.pool_idx];
        if (P.owner[r.slot] != kReservedOwner) return;
        if (loc[r.expert_idx] >= 0) {
            abort_demote(r);
            return;
        }
        P.owner[r.slot] = r.expert_idx;
        P.stamp[r.slot] = r.cur_tick;
        P.freq[r.slot] = r.init_freq;
        P.fence[r.slot] = fence_seq;
        loc[r.expert_idx] = r.slot;
        ++demotes;
    }

    void abort_demote(const DemoteReservation& r) {
        if (r.pool_idx < 0 || r.slot < 0) return;
        Pool& P = pools[r.pool_idx];
        if (P.owner[r.slot] == kReservedOwner) {
            P.owner[r.slot] = -1;
            P.freq[r.slot] = 0;
            P.fence[r.slot] = 0;
            P.stamp[r.slot] = 0;
            ++P.free_slots;
        }
    }

    // Batch fetch `n` experts (all VRAM misses) into host buffers and invoke `on_ready(i, host_ptr, slot_bytes)`
    // for each item so the caller can issue `cudaMemcpyAsync` immediately.
    // RAM hits are dispatched first without waiting for disk; disk misses are read in parallel!
    // Returns true if any temporary staging buffer was used (caller must synchronize stream before next batch).
    struct BatchItem {
        int l = 0;
        int e = 0;
    };

    void maybe_start_bg_warm() {
        if (!active || !all_in_ram || !bg_warm_enabled || bg_launched) return;
        const size_t total = (size_t)n_layers * E;
        if (total == 0 || disk_hits < (total * 80) / 100) return;
        bg_launched = true;
        std::vector<int> todo;
        todo.reserve(total - std::min(total, (size_t)disk_hits));
        for (int idx = 0; idx < (int)total; ++idx) {
            if (loc[idx] < 0) todo.push_back(idx);
        }
        if (todo.empty()) return;
        std::sort(todo.begin(), todo.end(), [&](int a, int b) {
            const auto& da = disk[a];
            const auto& db = disk[b];
            if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
            return da.off[0] < db.off[0];
        });
        bg_stop.store(false, std::memory_order_release);
        bg_active.store(true, std::memory_order_release);
        bg_thread = std::thread([this, todo = std::move(todo)]() {
            for (int idx : todo) {
                if (bg_stop.load(std::memory_order_acquire)) break;
                const int l = idx / E, e = idx % E;
                const int p = layer_pool[l];
                Pool& P = pools[p];
                int s = -1;
                uint8_t* dst = nullptr;
                const size_t sb = disk[idx].slot_bytes();
                {
                    std::lock_guard<std::mutex> lk(bg_mu);
                    if (loc[idx] >= 0 || bg_loading[idx]) continue;
                    s = alloc_ram_slot(P, 0, false);
                    if (s < 0) continue;
                    P.owner[s] = idx;
                    P.freq[s] = 1;
                    P.stamp[s] = 0;
                    P.fence[s] = 0;
                    bg_loading[idx] = 1;
                    dst = P.slot_ptr(s);
                }
                bool ok = true;
                try {
                    read_expert_from_disk(l, e, dst);
                } catch (...) {
                    ok = false;
                }
                {
                    std::lock_guard<std::mutex> lk(bg_mu);
                    if (ok) {
                        loc[idx] = s;
                        ++disk_hits;
                        disk_bytes += sb;
                    } else {
                        P.owner[s] = -1;
                        P.freq[s] = 0;
                        ++P.free_slots;
                    }
                    bg_loading[idx] = 0;
                }
                bg_cv.notify_all();
                if (!ok) break;
            }
            bg_active.store(false, std::memory_order_release);
        });
    }

    template <typename ReadyFn>
    bool fetch_batch(const BatchItem* items, int n, uint64_t fence_seq, ReadyFn&& on_ready,
                     bool allow_evict = true, int stage_offset = 0, uint8_t init_freq = 1,
                     const VramScoreFn& vram_score = nullptr) {
        if (n <= 0) return false;
        const bool sync_bg = bg_active.load(std::memory_order_acquire);
        const uint64_t cur_tick = ++tick;

        struct DiskJob {
            int item_idx;
            int l, e;
            int pool_idx;
            int slot;        // >= 0 if placed in RAM pool, < 0 if using staging buffer
            bool dup;        // duplicate of an earlier job in the same batch (already read)
            uint8_t* dst;
            size_t bytes;
        };
        std::vector<DiskJob> disk_jobs;
        disk_jobs.reserve(n);
        int stage_next = stage_offset;

        // Pass 1: Serve RAM hits immediately and mark them protected for cur_tick.
        if (sync_bg) {
            std::unique_lock<std::mutex> lk(bg_mu);
            for (int i = 0; i < n; ++i) {
                const int l = items[i].l, e = items[i].e;
                const int idx = l * E + e;
                bg_cv.wait(lk, [&]() { return !bg_loading[idx]; });
                const int p = layer_pool[l];
                Pool& P = pools[p];
                const int s = loc[idx];
                if (s >= 0) {
                    ++ram_hits;
                    P.stamp[s] = cur_tick;
                    if (allow_evict && P.freq[s] < 7) ++P.freq[s];
                    P.fence[s] = fence_seq;
                    on_ready(i, P.slot_ptr(s), disk[idx].slot_bytes());
                } else {
                    disk_jobs.push_back({i, l, e, p, -1, false, nullptr, disk[idx].slot_bytes()});
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const int l = items[i].l, e = items[i].e;
                const int idx = l * E + e;
                const int p = layer_pool[l];
                Pool& P = pools[p];
                const int s = loc[idx];
                if (s >= 0) {
                    ++ram_hits;
                    P.stamp[s] = cur_tick;
                    if (allow_evict && P.freq[s] < 7) ++P.freq[s];
                    P.fence[s] = fence_seq;
                    on_ready(i, P.slot_ptr(s), disk[idx].slot_bytes());
                } else {
                    disk_jobs.push_back({i, l, e, p, -1, false, nullptr, disk[idx].slot_bytes()});
                }
            }
        }
        if (disk_jobs.empty()) return false;

        // Pass 2: Assign RAM slots (or staging buffers if pool has 0/saturated slots) for all disk misses.
        bool used_stage = false;
        auto rollback_ram = [&]() {
            std::unique_lock<std::mutex> lk(bg_mu, std::defer_lock);
            if (sync_bg) lk.lock();
            for (const auto& J : disk_jobs) {
                if (!J.dup && J.slot >= 0) {
                    Pool& P = pools[J.pool_idx];
                    const int idx = J.l * E + J.e;
                    if (loc[idx] == J.slot) loc[idx] = -1;
                    if (P.owner[J.slot] == idx) {
                        P.owner[J.slot] = -1;
                        P.freq[J.slot] = 0;
                        P.fence[J.slot] = 0;
                        P.stamp[J.slot] = 0;
                        ++P.free_slots;
                    }
                    if (!bg_loading.empty()) bg_loading[idx] = 0;
                }
            }
            if (sync_bg) {
                lk.unlock();
                bg_cv.notify_all();
            }
        };
        try {
            {
                std::unique_lock<std::mutex> lk(bg_mu, std::defer_lock);
                if (sync_bg) lk.lock();
                for (size_t ji = 0; ji < disk_jobs.size(); ++ji) {
                    auto& J = disk_jobs[ji];
                    Pool& P = pools[J.pool_idx];
                    const int idx = J.l * E + J.e;
                    // Check if an earlier job in THIS same batch already claimed idx.
                    bool same_batch_dup = false;
                    for (size_t prev = 0; prev < ji; ++prev) {
                        const auto& PJ = disk_jobs[prev];
                        if (!PJ.dup && PJ.l == J.l && PJ.e == J.e && PJ.slot >= 0) {
                            J.slot = PJ.slot;
                            J.dup = true;
                            J.dst = PJ.dst;
                            same_batch_dup = true;
                            break;
                        }
                    }
                    if (same_batch_dup) continue;
                    if (sync_bg) bg_cv.wait(lk, [&]() { return !bg_loading[idx]; });
                    // Deduplicate if bg finished it (or already in RAM).
                    if (loc[idx] >= 0) {
                        J.slot = loc[idx];
                        J.dup = true;
                        J.dst = P.slot_ptr(J.slot);
                        continue;
                    }
                    const int s = alloc_ram_slot(P, cur_tick, allow_evict, vram_score, false);
                    if (s >= 0) {
                        P.owner[s] = idx;
                        P.stamp[s] = cur_tick;
                        P.freq[s] = init_freq;
                        P.fence[s] = fence_seq;
                        if (sync_bg) bg_loading[idx] = 1;
                        else loc[idx] = s;
                        J.slot = s;
                        J.dst = P.slot_ptr(s);
                    } else {
                        if (stage_bufs.empty() || stage_next >= (int)stage_bufs.size())
                            throw std::runtime_error("HostExpertStore: staging buffer exhausted (chunk batch <= max_stage)");
                        J.slot = -1;
                        J.dst = stage_bufs[stage_next++];
                        used_stage = true;
                    }
                }
            }

            // Pass 3: Read all unique disk-cold experts in parallel with DirectFile (sorted by offset).
            std::vector<int> read_idx;
            read_idx.reserve(disk_jobs.size());
            for (int j = 0; j < (int)disk_jobs.size(); ++j)
                if (!disk_jobs[j].dup) read_idx.push_back(j);
            std::sort(read_idx.begin(), read_idx.end(), [&](int a, int b) {
                const auto& da = disk[(size_t)disk_jobs[a].l * E + disk_jobs[a].e];
                const auto& db = disk[(size_t)disk_jobs[b].l * E + disk_jobs[b].e];
                if (da.file_idx[0] != db.file_idx[0]) return da.file_idx[0] < db.file_idx[0];
                return da.off[0] < db.off[0];
            });
            io_pool.parallel_for((int)read_idx.size(), [&](int k) {
                const auto& J = disk_jobs[read_idx[k]];
                read_expert_from_disk(J.l, J.e, J.dst);
            });

            // Pass 4: Publish RAM locations (if sync_bg), dispatch H2D copies and update tier counters.
            if (sync_bg) {
                std::lock_guard<std::mutex> lk(bg_mu);
                for (const auto& J : disk_jobs) {
                    if (!J.dup && J.slot >= 0) {
                        const int idx = J.l * E + J.e;
                        loc[idx] = J.slot;
                        bg_loading[idx] = 0;
                    }
                }
                bg_cv.notify_all();
            }
            for (const auto& J : disk_jobs) {
                if (!J.dup) {
                    ++disk_hits;
                    disk_bytes += J.bytes;
                } else {
                    ++ram_hits;
                }
                on_ready(J.item_idx, J.dst, J.bytes);
            }
        } catch (...) {
            rollback_ram();
            throw;
        }
        return used_stage;
    }
};

} // namespace ik2::tier
