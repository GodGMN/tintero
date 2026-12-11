#include "gpu_engine.hpp"
#include "block_projection.hpp"
#include "dense_rdna3_wmma.cuh"
#include "dflash2.cuh"
#include "elastic_vmm.hpp"
#include "head_proxy.cuh"
#include "iq_lowbit.cuh"
#include "lora.hpp"
#include "ple_file_rows.hpp"
#include "qsa_topk.cuh"
#include "top20.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../ik2/ik2_cuda_mma.cuh"
#include "device_arch.cuh"
#if defined(STRATA_USE_HIP) || defined(QWEN4_EMULATE_MMA)
#include "mma_emulation.cuh"
#endif
#include "../ik2/ik2_host_store.hpp"
#include "../ik2/ik2_iq_tables.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <utility>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace qwen4 {
namespace {

constexpr int kMaxPrefillChunk = 2048;
constexpr int kDefaultPrefillChunk = 1024;
constexpr int kMaxPrefillWindow = 32768;
constexpr int kDefaultPrefillWindow = 8192;
// Up to this many tokens run through the decode kernels, which read each weight row once
// for all of them. A draft being verified is this short.
constexpr int kSmallBatch = 8;
constexpr int kMaxTopExperts = 16;
constexpr int kMaxMtpSteps = 3;

enum class KvMode : int {
    F16 = 0,
    Q8 = 1,
    Q4 = 2,
};

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::string_view(v) != "0";
}

bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !v || v[0] == '\0' || std::string_view(v) != "0";
}

int env_tristate(const char* name) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return -1;
    return (std::string_view(v) != "0") ? 1 : 0;
}

int dense_opt_master_tristate() {
    static const int v = env_tristate("TINTERO_QWEN4_DENSE_OPT");
    return v;
}

// Runtime controls for orthogonal bit-exact M=2..8 dense verify and QSA optimizations (100% CUDA Graph safe).
// Hardware-tuned occupancy/staging defaults (u4 SMEM, Q6_K SMEM, Q8_1 fusions, QSA side stream) are scoped to
// tested SM89 unless explicitly enabled via env; algorithmic fixes (Q5_K multi-token, QSA M>=2 hist top-k)
// default ON on all CUDA GPUs. Set TINTERO_QWEN4_DENSE_OPT=0 to revert all to baseline.
bool dense_opt_q8_gemv(bool sm89) {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_Q8_GEMV");
    if (v >= 0) return v != 0;
    const int m = dense_opt_master_tristate();
    return (m >= 0) ? (m != 0) : sm89;
}

bool dense_opt_qfuse(bool sm89) {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_QFUSE");
    if (v >= 0) return v != 0;
    const int m = dense_opt_master_tristate();
    return (m >= 0) ? (m != 0) : sm89;
}

bool dense_opt_hc_fused_h(bool sm89) {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_HC_FUSED_H");
    if (v >= 0) return v != 0;
    return dense_opt_qfuse(sm89);
}

bool dense_opt_q5k_f32() {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_Q5K_Q6K_F32");
    if (v >= 0) return v != 0;
    const int m = dense_opt_master_tristate();
    return (m >= 0) ? (m != 0) : true;
}

bool dense_opt_q6k_f32(bool sm89) {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_Q5K_Q6K_F32");
    if (v >= 0) return v != 0;
    const int m = dense_opt_master_tristate();
    return (m >= 0) ? (m != 0) : sm89;
}

bool dense_opt_qsa_m2() {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_QSA_M2");
    if (v >= 0) return v != 0;
    const int m = dense_opt_master_tristate();
    return (m >= 0) ? (m != 0) : true;
}

bool dense_opt_qsa_stream(bool sm89) {
    static const int v = env_tristate("TINTERO_QWEN4_OPT_QSA_STREAM");
    if (v >= 0) return v != 0;
    const int m = dense_opt_master_tristate();
    return (m >= 0) ? (m != 0) : sm89;
}

float parse_env_float(const char* name, float fallback) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    char* end = nullptr;
    const float val = std::strtof(v, &end);
    return (end != v && std::isfinite(val)) ? val : fallback;
}

// Parse a non-negative MiB environment variable safely into bytes without float->size_t UB.
// Returns true if the env var was present and valid (sets out_bytes=0 for <=0 or malformed).
bool parse_env_mib(const char* name, size_t& out_bytes) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    char* end = nullptr;
    const double mib = std::strtod(v, &end);
    if (end == v || !std::isfinite(mib) || mib <= 0.0) {
        out_bytes = 0;
        return true;
    }
    const double max_mib = static_cast<double>(std::numeric_limits<size_t>::max() >> 20);
    const double clamped = std::min(mib, max_mib);
    out_bytes = static_cast<size_t>(clamped * double(size_t(1) << 20));
    return true;
}

// The expert pool uses the cgroup v2 ceiling. Host page registration also checks
// the unused memory at each ancestor, including v1 memory controllers.
size_t query_cgroup_memory_limit(size_t* available = nullptr) {
    if (available) *available = std::numeric_limits<size_t>::max();
#ifndef _WIN32
    std::ifstream cg("/proc/self/cgroup");
    std::string line, rel, memory_v1;
    while (std::getline(cg, line)) {
        if (line.rfind("0::", 0) == 0) {
            rel = line.substr(3);
        } else if (available) {
            const size_t first = line.find(':');
            const size_t last = line.find(':', first + 1);
            if (last != std::string::npos && first < last) {
                const std::string controllers = "," + line.substr(first + 1, last - first - 1) + ",";
                if (controllers.find(",memory,") != std::string::npos) memory_v1 = line.substr(last + 1);
            }
        }
    }
    const bool v1 = !memory_v1.empty();
    if (v1) rel = memory_v1;
    if (rel.empty()) return 0;
    size_t best = 0;
    std::string cur = rel;
    for (;;) {
        std::string dir = "/sys/fs/cgroup";
        if (v1) dir += "/memory";
        if (cur != "/") dir += cur;
        const char* hard_limit = v1 ? "/memory.limit_in_bytes" : "/memory.max";
        const char* throttle = v1 ? nullptr : "/memory.high";
        for (const char* fname : {hard_limit, throttle}) {
            if (!fname) continue;
            std::ifstream f(dir + fname);
            std::string val;
            if (f >> val && val != "max") {
                try {
                    const size_t bytes = static_cast<size_t>(std::stoull(val));
                    if (bytes > 0 && (best == 0 || bytes < best)) best = bytes;
                    if (available) {
                        size_t used = 0;
                        std::ifstream usage(dir + (v1 ? "/memory.usage_in_bytes" : "/memory.current"));
                        const size_t room = (usage >> used) && used < bytes ? bytes - used : 0;
                        *available = std::min(*available, room);
                    }
                } catch (...) {}
            }
        }
        if (cur == "/" || cur.empty()) break;
        const size_t slash = cur.rfind('/');
        cur = (slash == std::string::npos || slash == 0) ? "/" : cur.substr(0, slash);
    }
    return best;
#else
    return 0;
#endif
}

inline float host_half_to_float(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0] | (p[1] << 8));
    return __half2float(__ushort_as_half(bits));
}

void unpack_host_row(uint32_t type, const uint8_t* row, int width, float scale, float* dst) {
    static constexpr int8_t kIQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    switch (type) {
        case QUANT_F32: {
            const float* src = reinterpret_cast<const float*>(row);
            for (int i = 0; i < width; ++i) dst[i] = src[i] * scale;
            return;
        }
        case QUANT_F16: {
            for (int i = 0; i < width; ++i) dst[i] = host_half_to_float(row + size_t(i) * 2) * scale;
            return;
        }
        case QUANT_BF16: {
            for (int i = 0; i < width; ++i) {
                const uint8_t* p = row + size_t(i) * 2;
                uint32_t bits = uint32_t(p[0] | (p[1] << 8)) << 16;
                float v;
                std::memcpy(&v, &bits, sizeof(v));
                dst[i] = v * scale;
            }
            return;
        }
        case QUANT_Q8_0: {
            const int nb = width / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 34;
                const float d = host_half_to_float(blk);
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = (d * static_cast<int8_t>(blk[2 + j])) * scale;
            }
            return;
        }
        case QUANT_Q5_0: {
            const int nb = width / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 22;
                const float d = host_half_to_float(blk);
                for (int j = 0; j < 32; ++j) {
                    const int low = (blk[6 + (j & 15)] >> (4 * (j >> 4))) & 15;
                    const int high = (blk[2 + (j >> 3)] >> (j & 7)) & 1;
                    dst[b * 32 + j] = (d * ((low | (high << 4)) - 16)) * scale;
                }
            }
            return;
        }
        case QUANT_IQ4_NL: {
            const int nb = width / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 18;
                const float d = host_half_to_float(blk);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blk[2 + j];
                    dst[b * 32 + j] = (d * static_cast<float>(kIQ4NL[byte & 15])) * scale;
                    dst[b * 32 + j + 16] = (d * static_cast<float>(kIQ4NL[byte >> 4])) * scale;
                }
            }
            return;
        }
        case QUANT_IQ4_XS: {
            const int nb = width / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 136;
                const float d = host_half_to_float(blk);
                const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((blk[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32) * scale;
                    const uint8_t* qs = blk + 8 + 16 * ib;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dst[b * 256 + ib * 32 + j] = dl * static_cast<float>(kIQ4NL[byte & 15]);
                        dst[b * 256 + ib * 32 + j + 16] = dl * static_cast<float>(kIQ4NL[byte >> 4]);
                    }
                }
            }
            return;
        }
        case QUANT_IQ3_XXS: {
            static constexpr uint32_t kGrid[256] = {IK2_IQ3XXS_GRID};
            auto signs8 = [](uint32_t s7) -> uint32_t {
                uint32_t p = s7 ^ (s7 >> 4);
                p ^= p >> 2;
                p ^= p >> 1;
                return s7 | ((p & 1u) << 7);
            };
            const int nb = width / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 98;
                const float d = host_half_to_float(blk);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t* q = blk + 2 + 64 + 4 * ib32;
                    const uint32_t aux = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
                    const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f * scale;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t signs = signs8((aux >> (7 * l)) & 127u);
                        const uint32_t g0 = kGrid[blk[2 + 8 * ib32 + 2 * l]];
                        const uint32_t g1 = kGrid[blk[2 + 8 * ib32 + 2 * l + 1]];
                        for (int j = 0; j < 4; ++j) {
                            const float w0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                            const float w1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            dst[b * 256 + ib32 * 32 + l * 8 + j] = db * w0 * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                            dst[b * 256 + ib32 * 32 + l * 8 + 4 + j] = db * w1 * (((signs >> (j + 4)) & 1u) ? -1.0f : 1.0f);
                        }
                    }
                }
            }
            return;
        }
        case QUANT_Q2_K: {
            const int nb = width / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 84;
                const float d = host_half_to_float(blk + 80);
                const float dmin = host_half_to_float(blk + 82);
                for (int i = 0; i < 256; ++i) {
                    const int n = i / 128, sub = (i % 128) / 32, l = i % 32;
                    const int is = 8 * n + 2 * sub + (l / 16);
                    const uint8_t sc = blk[is];
                    const int q = (blk[16 + 32 * n + l] >> (2 * sub)) & 3;
                    dst[b * 256 + i] = (d * static_cast<float>(sc & 15) * static_cast<float>(q) -
                                        dmin * static_cast<float>(sc >> 4)) * scale;
                }
            }
            return;
        }
        case QUANT_Q3_K: {
            const int nb = width / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 110;
                const float d = host_half_to_float(blk + 108);
                const uint8_t* scales = blk + 96;
                for (int i = 0; i < 256; ++i) {
                    const int n = i / 128, sub = (i % 128) / 32, l = i % 32, is = i / 16;
                    int sc;
                    if (is < 4) sc = (scales[is] & 15) | ((scales[8 + is] & 3) << 4);
                    else if (is < 8) sc = (scales[is] & 15) | (((scales[8 + is - 4] >> 2) & 3) << 4);
                    else if (is < 12) sc = (scales[is - 8] >> 4) | (((scales[8 + is - 8] >> 4) & 3) << 4);
                    else sc = (scales[is - 8] >> 4) | (((scales[8 + is - 12] >> 6) & 3) << 4);
                    const int q2 = (blk[32 + 32 * n + l] >> (2 * sub)) & 3;
                    const int hbit = (blk[l] >> (i / 32)) & 1;
                    dst[b * 256 + i] = (d * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4))) * scale;
                }
            }
            return;
        }
        case QUANT_Q4_K:
        case QUANT_Q5_K: {
            const bool is_q5 = (type == QUANT_Q5_K);
            const size_t blk_bytes = is_q5 ? 176 : 144;
            const size_t q_off = is_q5 ? 48 : 16;
            const int nb = width / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * blk_bytes;
                const float d = host_half_to_float(blk);
                const float dmin = host_half_to_float(blk + 2);
                const uint8_t* sc = blk + 4;
                for (int g = 0; g < 8; ++g) {
                    int s, m;
                    if (g < 4) {
                        s = sc[g] & 63;
                        m = sc[g + 4] & 63;
                    } else {
                        s = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                        m = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
                    }
                    const float ds = d * s;
                    const float dm = dmin * m;
                    const uint8_t* qs = blk + q_off + 32 * (g / 2);
                    const int shift = 4 * (g & 1);
                    for (int lane = 0; lane < 32; ++lane) {
                        int q = (qs[lane] >> shift) & 15;
                        if (is_q5) q |= ((blk[16 + lane] >> g) & 1) << 4;
                        dst[b * 256 + g * 32 + lane] = (ds * q - dm) * scale;
                    }
                }
            }
            return;
        }
        case QUANT_Q6_K: {
            const int nb = width / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * 210;
                const float d = host_half_to_float(blk + 208);
                for (int g = 0; g < 8; ++g) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int packed = blk[64 * (g / 4) + 32 * (g % 2) + lane];
                        const int low = (packed >> (4 * ((g % 4) / 2))) & 15;
                        const int high = (blk[128 + 32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
                        const int8_t sc = static_cast<int8_t>(blk[192 + 2 * g + lane / 16]);
                        dst[b * 256 + g * 32 + lane] = (d * sc * ((low | (high << 4)) - 32)) * scale;
                    }
                }
            }
            return;
        }
        case QUANT_IQ2_XXS: case QUANT_IQ2_XS: case QUANT_IQ2_S: case QUANT_IQ3_S: case QUANT_IQ1_M: {
            auto unpack = [&](auto tag) {
                constexpr uint32_t Q = decltype(tag)::value;
                for (int b = 0; b < width / 256; ++b) {
                    const uint8_t* blk = row + size_t(b) * iq_lowbit::block_bytes(Q);
                    for (int i = 0; i < 256; ++i) dst[b * 256 + i] = iq_lowbit::value<Q>(blk, i) * scale;
                }
            };
            switch (type) {
                case QUANT_IQ2_XXS: unpack(std::integral_constant<uint32_t, QUANT_IQ2_XXS>{}); break;
                case QUANT_IQ2_XS: unpack(std::integral_constant<uint32_t, QUANT_IQ2_XS>{}); break;
                case QUANT_IQ2_S: unpack(std::integral_constant<uint32_t, QUANT_IQ2_S>{}); break;
                case QUANT_IQ3_S: unpack(std::integral_constant<uint32_t, QUANT_IQ3_S>{}); break;
                default: unpack(std::integral_constant<uint32_t, QUANT_IQ1_M>{}); break;
            }
            return;
        }
        default:
            throw std::runtime_error("Qwen4 GPU: unsupported host unpack type " + std::to_string(type));
    }
}

void check_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4 GPU: ") + op + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* op) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Qwen4 cuBLAS: ") + op + " failed (code " + std::to_string(int(st)) + ")");
    }
}

// A few threads that run one indexed loop at a time. The caller takes part.
class ParallelFor {
public:
    ParallelFor() {
        const unsigned n = std::clamp(std::thread::hardware_concurrency(), 2u, 8u) - 1;
        for (unsigned i = 0; i < n; ++i) workers_.emplace_back([this] { work(); });
    }
    ~ParallelFor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : workers_) t.join();
    }
    void run(size_t count, const std::function<void(size_t)>& body) {
        if (count < 2) {
            for (size_t i = 0; i < count; ++i) body(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            body_ = &body;
            count_ = count;
            next_ = 0;
            busy_ = workers_.size();
            ++round_;
        }
        wake_.notify_all();
        drain();
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [this] { return busy_ == 0; });
    }

private:
    void drain() {
        for (size_t i; (i = next_.fetch_add(1)) < count_;) (*body_)(i);
    }
    void work() {
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || round_ != seen; });
                if (stop_) return;
                seen = round_;
            }
            drain();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --busy_;
            }
            idle_.notify_one();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_, idle_;
    const std::function<void(size_t)>* body_ = nullptr;
    size_t count_ = 0, round_ = 0, busy_ = 0;
    std::atomic<size_t> next_{0};
    bool stop_ = false;
};

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    // Counts freed buffers. A CUDA graph captured before a free may hold the freed address.
    static inline uint64_t generation = 0;

    GpuBuf() = default;
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        std::swap(ptr, o.ptr);
        std::swap(bytes, o.bytes);
        return *this;
    }
    ~GpuBuf() { free(); }

    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
            ++generation;
        }
    }
    void alloc(size_t n) {
        if (n == 0) return;
        if (n <= bytes) return;
        free();
        check_cuda(cudaMalloc(&ptr, n), "cudaMalloc");
        bytes = n;
    }
    void zero(cudaStream_t s = nullptr) {
        if (ptr && bytes) check_cuda(cudaMemsetAsync(ptr, 0, bytes, s), "cudaMemsetAsync");
    }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

// ---------------------------------------------------------------------------
// Device math & quantized dot product primitives
// ---------------------------------------------------------------------------

__device__ __constant__ int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ const uint32_t kIQ3XXSGrid[256] = {IK2_IQ3XXS_GRID};

__device__ __forceinline__ uint32_t iq_signs8_dev(uint32_t s7) {
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
}

__device__ __forceinline__ int q3k_scale_at(const uint8_t* scales, int is) {
    if (is < 4) return (scales[is] & 15) | ((scales[8 + is] & 3) << 4);
    if (is < 8) return (scales[is] & 15) | (((scales[8 + is - 4] >> 2) & 3) << 4);
    if (is < 12) return (scales[is - 8] >> 4) | (((scales[8 + is - 8] >> 4) & 3) << 4);
    return (scales[is - 8] >> 4) | (((scales[8 + is - 12] >> 6) & 3) << 4);
}

__device__ __forceinline__ float load_half_u8(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float load_bf16_u8(const uint8_t* p) {
    uint32_t bits = (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void project_block_kernel(float* __restrict__ output, const float* __restrict__ u0, float scale) {
    constexpr int width = BlockProjection::width;
    float* row = output + size_t(blockIdx.x) * width;
    const float* u1 = u0 + width;
    float dot0 = 0.0f, dot1 = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dot0 = fmaf(row[i], u0[i], dot0);
        dot1 = fmaf(row[i], u1[i], dot1);
    }
    dot0 = warp_reduce_sum(dot0);
    dot1 = warp_reduce_sum(dot1);
    __shared__ float sums0[8], sums1[8], k0, k1;
    if ((threadIdx.x & 31) == 0) {
        sums0[threadIdx.x >> 5] = dot0;
        sums1[threadIdx.x >> 5] = dot1;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float total0 = warp_reduce_sum(threadIdx.x < 8 ? sums0[threadIdx.x] : 0.0f);
        const float total1 = warp_reduce_sum(threadIdx.x < 8 ? sums1[threadIdx.x] : 0.0f);
        if (threadIdx.x == 0) {
            k0 = scale * total0;
            k1 = scale * total1;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        row[i] = row[i] - k0 * u0[i] - k1 * u1[i];
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f to +0.0f
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// One weight a lane a step, for the formats dot_quant_rows has no wider loop for.
template <Quant Q>
__device__ __forceinline__ float dot_quant_row_bytewise(const uint8_t* __restrict__ row,
                                                        const float* __restrict__ x,
                                                        int K, int lane, int start_b, int stride_b) {
    float sum = 0.0f;
    if constexpr (Q == QUANT_F16) {
        const __half* w = reinterpret_cast<const __half*>(row);
        for (int i = start_b * 32 + lane; i < K; i += stride_b * 32) {
            sum = fmaf(__half2float(w[i]), x[i], sum);
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = K >> 5;
        const int lo_idx = 6 + (lane & 15);
        const int lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3);
        const int hi_shift = lane & 7;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 22;
            const float d = load_half_u8(blk);
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            sum = fmaf(d * static_cast<float>((low | (high << 4)) - 16), x[(b << 5) + lane], sum);
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = K >> 5;
        const int q_idx = 2 + (lane & 15);
        const int q_shift = (lane >> 4) << 2;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 18;
            const float d = load_half_u8(blk);
            const int idx = (blk[q_idx] >> q_shift) & 15;
            sum = fmaf(d * static_cast<float>(kIQ4NLValues[idx]), x[(b << 5) + lane], sum);
        }
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int nb = K >> 8;
        const int q_off = lane & 15;
        const int q_shift = (lane >> 4) << 2;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 136;
            const float d = load_half_u8(blk);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            const float* xb = x + (b << 8);
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                const uint8_t byte = blk[8 + 16 * ib + q_off];
                const int idx = (byte >> q_shift) & 15;
                sum = fmaf(d * static_cast<float>(ls - 32) * static_cast<float>(kIQ4NLValues[idx]),
                           xb[(ib << 5) + lane], sum);
            }
        }
    } else if constexpr (iq_lowbit::is_type(Q)) {
        const int nb = K >> 8;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * iq_lowbit::block_bytes(Q);
            const float* xb = x + (b << 8);
            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                sum = fmaf(iq_lowbit::value<Q>(blk, (ib32 << 5) + lane), xb[(ib32 << 5) + lane], sum);
            }
        }
    } else if constexpr (Q == QUANT_IQ3_XXS) {
        const int nb = K >> 8;
        const int l = lane >> 3;
        const int j = lane & 7;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 98;
            const float d = load_half_u8(blk);
            const float* xb = x + (b << 8);
            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* q = blk + 2 + 64 + 4 * ib32;
                const uint32_t aux = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
                const uint32_t g = __ldg(kIQ3XXSGrid + blk[2 + 8 * ib32 + 2 * l + (j >> 2)]);
                const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
                const float sgn = ((signs >> j) & 1u) ? -1.0f : 1.0f;
                sum = fmaf(db * w * sgn, xb[(ib32 << 5) + lane], sum);
            }
        }
    } else if constexpr (Q == QUANT_Q2_K) {
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 84;
            const float d = load_half_u8(blk + 80);
            const float dmin = load_half_u8(blk + 82);
            const float* xb = x + (b << 8);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[16 + 32 * n + lane];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint8_t sc = blk[8 * n + 2 * sub + half_lane];
                    const int q = (qbyte >> (2 * sub)) & 3;
                    const float w = fmaf(d * static_cast<float>(sc & 15), static_cast<float>(q),
                                         -dmin * static_cast<float>(sc >> 4));
                    sum = fmaf(w, xb[n * 128 + sub * 32 + lane], sum);
                }
            }
        }
    } else if constexpr (Q == QUANT_Q3_K) {
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 110;
            const float d = load_half_u8(blk + 108);
            const uint8_t hm = blk[lane];
            const uint8_t* scales = blk + 96;
            const float* xb = x + (b << 8);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[32 + 32 * n + lane];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int g = n * 4 + sub;
                    const int sc = q3k_scale_at(scales, 2 * g + half_lane);
                    const int q2 = (qbyte >> (2 * sub)) & 3;
                    const int hbit = (hm >> g) & 1;
                    const float w = d * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4));
                    sum = fmaf(w, xb[(g << 5) + lane], sum);
                }
            }
        }
    } else {
        static_assert(Q == QUANT_Q5_K);
        const int nb = K >> 8;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 176;
            const float d = load_half_u8(blk);
            const float dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t hm = blk[16 + lane];
            const uint8_t* qs = blk + 48;
            const float* xb = x + (b << 8);

            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));

            uint8_t q01 = qs[lane];
            uint8_t q23 = qs[32 + lane];
            uint8_t q45 = qs[64 + lane];
            uint8_t q67 = qs[96 + lane];

            sum = fmaf(fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        -m0), xb[lane],       sum);
            sum = fmaf(fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1), xb[32  + lane], sum);
            sum = fmaf(fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2), xb[64  + lane], sum);
            sum = fmaf(fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3), xb[96  + lane], sum);
            sum = fmaf(fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4), xb[128 + lane], sum);
            sum = fmaf(fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5), xb[160 + lane], sum);
            sum = fmaf(fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6), xb[192 + lane], sum);
            sum = fmaf(fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7), xb[224 + lane], sum);
        }
    }
    return warp_reduce_sum(sum);
}

// The dot products of one weight row with NT activation vectors, reading the row once.
// The lane-0 results are complete. Formats without a multi-vector loop read the row NT times.
template <Quant Q, int NT>
__device__ __forceinline__ void dot_quant_rows(const uint8_t* __restrict__ row, const float* const* __restrict__ xs,
                                               int K, int lane, int start_b, int stride_b, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    if constexpr (Q == QUANT_F32) {
        const float* w = reinterpret_cast<const float*>(row);
        for (int i = start_b * 32 + lane; i < K; i += stride_b * 32) {
            const float wi = w[i];
            #pragma unroll
            for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][i], sum[t]);
        }
    } else if constexpr (Q == QUANT_BF16) {
        if (K & 127) {
            for (int i = start_b * 32 + lane; i < K; i += stride_b * 32) {
                const float wi = load_bf16_u8(row + size_t(i) * 2);
                #pragma unroll
                for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][i], sum[t]);
            }
        } else {
            const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
            for (int i = start_b * 128 + lane * 4; i < K; i += stride_b * 128) {
                const uint2 wraw = *reinterpret_cast<const uint2*>(w + i);
                const float w0 = __uint_as_float((wraw.x & 0xFFFFu) << 16);
                const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
                const float w2 = __uint_as_float((wraw.y & 0xFFFFu) << 16);
                const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 xv = *reinterpret_cast<const float4*>(xs[t] + i);
                    sum[t] = fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, fmaf(w0, xv.x, sum[t]))));
                }
            }
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = K >> 5;
        if (nb & 7) {
            for (int b = start_b; b < nb; b += stride_b) {
                const uint8_t* blk = row + size_t(b) * 34;
                const float wi = load_half_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
                #pragma unroll
                for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][(b << 5) + lane], sum[t]);
            }
        } else {
            const int side = lane >> 2, at = (lane & 3) * 8;
            for (int group = start_b; group < (nb >> 3); group += stride_b) {
                const int b = group * 8 + side;
                const uint8_t* blk = row + size_t(b) * 34;
                const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + at);
                const int base = (b << 5) + at;
                float acc[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t pair = q[i];
                    const float w0 = static_cast<float>(static_cast<int8_t>(pair & 255));
                    const float w1 = static_cast<float>(static_cast<int8_t>(pair >> 8));
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        acc[t] = fmaf(w0, xs[t][base + 2 * i], acc[t]);
                        acc[t] = fmaf(w1, xs[t][base + 2 * i + 1], acc[t]);
                    }
                }
                const float d = load_half_u8(blk);
                #pragma unroll
                for (int t = 0; t < NT; ++t) sum[t] = fmaf(d, acc[t], sum[t]);
            }
        }
    } else if constexpr (Q == QUANT_Q4_K) {
        const int nb = K >> 8;
        const int pair = lane >> 3, at = (lane & 7) * 4;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 144;
            const uint8_t* sc = blk + 4;
            const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
            const int lo = (b << 8) + 64 * pair + at, hi = lo + 32;
            float qx_lo[NT], qx_hi[NT], x_lo[NT], x_hi[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) qx_lo[t] = qx_hi[t] = x_lo[t] = x_hi[t] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float ql = static_cast<float>((q >> (8 * i)) & 15);
                const float qh = static_cast<float>((q >> (8 * i + 4)) & 15);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float l = xs[t][lo + i], h = xs[t][hi + i];
                    qx_lo[t] = fmaf(ql, l, qx_lo[t]);
                    qx_hi[t] = fmaf(qh, h, qx_hi[t]);
                    x_lo[t] += l;
                    x_hi[t] += h;
                }
            }
            int s_lo, m_lo, s_hi, m_hi;
            if (pair < 2) {
                s_lo = sc[2 * pair] & 63;
                m_lo = sc[2 * pair + 4] & 63;
                s_hi = sc[2 * pair + 1] & 63;
                m_hi = sc[2 * pair + 5] & 63;
            } else {
                s_lo = (sc[2 * pair + 4] & 15) | ((sc[2 * pair - 4] >> 6) << 4);
                m_lo = (sc[2 * pair + 4] >> 4) | ((sc[2 * pair] >> 6) << 4);
                s_hi = (sc[2 * pair + 5] & 15) | ((sc[2 * pair - 3] >> 6) << 4);
                m_hi = (sc[2 * pair + 5] >> 4) | ((sc[2 * pair + 1] >> 6) << 4);
            }
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                sum[t] = fmaf(d * s_lo, qx_lo[t], sum[t]);
                sum[t] = fmaf(d * s_hi, qx_hi[t], sum[t]);
                sum[t] = fmaf(-dmin * m_lo, x_lo[t], sum[t]);
                sum[t] = fmaf(-dmin * m_hi, x_hi[t], sum[t]);
            }
        }
    } else if constexpr (Q == QUANT_Q6_K) {
        // A block holds 256 weights: 128 bytes of low nibbles, 64 bytes of two-bit tops and 16
        // scales. A lane takes one 32-bit span of nibbles, in two 16-bit loads because blocks
        // are 210 bytes long: four weights of one 32-weight group in the low nibbles and four
        // of the group two further on in the high ones.
        const int nb = K >> 8;
        const int half = lane >> 4, sub = (lane >> 3) & 1, at = (lane & 7) * 4;
        const int first = 4 * half + sub, second = first + 2;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 210;
            const uint16_t* lo = reinterpret_cast<const uint16_t*>(blk + 64 * half + 32 * sub + at);
            const uint16_t* hi = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * half + at);
            const uint32_t nibbles = uint32_t(lo[0]) | uint32_t(lo[1]) << 16;
            const uint32_t tops = uint32_t(hi[0]) | uint32_t(hi[1]) << 16;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float s_first = static_cast<float>(sc[2 * first + (at >> 4)]);
            const float s_second = static_cast<float>(sc[2 * second + (at >> 4)]);
            const int x_first = (b << 8) + 32 * first + at, x_second = (b << 8) + 32 * second + at;
            float acc_first[NT], acc_second[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc_first[t] = acc_second[t] = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int q1 = int((nibbles >> (8 * c)) & 15) | int(((tops >> (8 * c + 2 * sub)) & 3) << 4);
                const int q2 = int((nibbles >> (8 * c + 4)) & 15) | int(((tops >> (8 * c + 2 * sub + 4)) & 3) << 4);
                const float w1 = static_cast<float>(q1 - 32), w2 = static_cast<float>(q2 - 32);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc_first[t] = fmaf(w1, xs[t][x_first + c], acc_first[t]);
                    acc_second[t] = fmaf(w2, xs[t][x_second + c], acc_second[t]);
                }
            }
            const float d = load_half_u8(blk + 208);
            #pragma unroll
            for (int t = 0; t < NT; ++t) sum[t] = fmaf(d, fmaf(s_first, acc_first[t], s_second * acc_second[t]), sum[t]);
        }
    } else if constexpr (Q == QUANT_Q5_K) {
        const int nb = K >> 8;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 176;
            const float d = load_half_u8(blk);
            const float dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t hm = blk[16 + lane];
            const uint8_t* qs = blk + 48;

            const float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            const float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            const float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            const float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            const float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            const float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            const float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            const float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));

            const uint8_t q01 = qs[lane];
            const uint8_t q23 = qs[32 + lane];
            const uint8_t q45 = qs[64 + lane];
            const uint8_t q67 = qs[96 + lane];

            const float w0 = fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        -m0);
            const float w1 = fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1);
            const float w2 = fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2);
            const float w3 = fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3);
            const float w4 = fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4);
            const float w5 = fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5);
            const float w6 = fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6);
            const float w7 = fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7);

            const int base = (b << 8) + lane;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xb = xs[t] + base;
                sum[t] = fmaf(w0, xb[0],   sum[t]);
                sum[t] = fmaf(w1, xb[32],  sum[t]);
                sum[t] = fmaf(w2, xb[64],  sum[t]);
                sum[t] = fmaf(w3, xb[96],  sum[t]);
                sum[t] = fmaf(w4, xb[128], sum[t]);
                sum[t] = fmaf(w5, xb[160], sum[t]);
                sum[t] = fmaf(w6, xb[192], sum[t]);
                sum[t] = fmaf(w7, xb[224], sum[t]);
            }
        }
    } else if constexpr (iq_lowbit::is_type(Q)) {
        // Each lane decodes one 8-weight group per superblock (one grid lookup for IQ2_*/IQ1_M, two for IQ3_S)
        // and reuses the decoded weights across all NT activation vectors.
        const int nb = K >> 8;
        const int lane_off = lane << 3;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * iq_lowbit::block_bytes(Q);
            float db, w[8];
            iq_lowbit::decode8<Q>(blk, lane, db, w);
            const int x_off = (b << 8) + lane_off;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 x0 = *reinterpret_cast<const float4*>(xs[t] + x_off);
                const float4 x1 = *reinterpret_cast<const float4*>(xs[t] + x_off + 4);
                const float d0 = fmaf(w[3], x0.w, fmaf(w[2], x0.z, fmaf(w[1], x0.y, w[0] * x0.x)));
                const float d1 = fmaf(w[7], x1.w, fmaf(w[6], x1.z, fmaf(w[5], x1.y, fmaf(w[4], x1.x, d0))));
                sum[t] = fmaf(db, d1, sum[t]);
            }
        }
    } else if constexpr (Q == QUANT_IQ3_XXS) {
        const int nb = K >> 8;
        const int ib32 = lane >> 2, l = lane & 3;
        const int lane_off = lane << 3;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 98;
            const float d = iq_lowbit::ld_half_aligned2(blk);
            const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
            const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
            const uint32_t qp = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * lane);
            const uint32_t g0 = __ldg(kIQ3XXSGrid + (qp & 0xFFu));
            const uint32_t g1 = __ldg(kIQ3XXSGrid + (qp >> 8));
            float w[8];
            iq_lowbit::unpack_u8x4_signed_f32(g0, signs, w);
            iq_lowbit::unpack_u8x4_signed_f32(g1, signs >> 4, w + 4);
            const int x_off = (b << 8) + lane_off;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 x0 = *reinterpret_cast<const float4*>(xs[t] + x_off);
                const float4 x1 = *reinterpret_cast<const float4*>(xs[t] + x_off + 4);
                const float d0 = fmaf(w[3], x0.w, fmaf(w[2], x0.z, fmaf(w[1], x0.y, w[0] * x0.x)));
                const float d1 = fmaf(w[7], x1.w, fmaf(w[6], x1.z, fmaf(w[5], x1.y, fmaf(w[4], x1.x, d0))));
                sum[t] = fmaf(db, d1, sum[t]);
            }
        }
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int nb = K >> 8;
        const int ib = lane >> 2;
        const int at = (lane & 3) * 4;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 136;
            const float d = iq_lowbit::ld_half_aligned2(blk);
            const uint32_t sh = iq_lowbit::ld_u16_aligned2(blk + 2);
            const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 8 + 16 * ib + at);
            const uint32_t q = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
            const float wl0 = static_cast<float>(kIQ4NLValues[q & 15u]);
            const float wh0 = static_cast<float>(kIQ4NLValues[(q >> 4) & 15u]);
            const float wl1 = static_cast<float>(kIQ4NLValues[(q >> 8) & 15u]);
            const float wh1 = static_cast<float>(kIQ4NLValues[(q >> 12) & 15u]);
            const float wl2 = static_cast<float>(kIQ4NLValues[(q >> 16) & 15u]);
            const float wh2 = static_cast<float>(kIQ4NLValues[(q >> 20) & 15u]);
            const float wl3 = static_cast<float>(kIQ4NLValues[(q >> 24) & 15u]);
            const float wh3 = static_cast<float>(kIQ4NLValues[(q >> 28) & 15u]);
            const int lo = (b << 8) + (ib << 5) + at;
            const int hi = lo + 16;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xl = *reinterpret_cast<const float4*>(xs[t] + lo);
                const float4 xh = *reinterpret_cast<const float4*>(xs[t] + hi);
                const float d0 = fmaf(wl3, xl.w, fmaf(wl2, xl.z, fmaf(wl1, xl.y, wl0 * xl.x)));
                const float d1 = fmaf(wh3, xh.w, fmaf(wh2, xh.z, fmaf(wh1, xh.y, fmaf(wh0, xh.x, d0))));
                sum[t] = fmaf(dl, d1, sum[t]);
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < NT; ++t) out[t] = dot_quant_row_bytewise<Q>(row, xs[t], K, lane, start_b, stride_b);
        return;
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

// One row with one vector. With start_b and stride_b, the warps of a block share the row:
// warp w of n passes (w, n). The lane-0 result is complete.
template <Quant Q>
__device__ __forceinline__ float dot_quant_row_strided(const uint8_t* __restrict__ row, const float* __restrict__ x,
                                                       int K, int lane, int start_b, int stride_b) {
    const float* xs[1] = {x};
    float out[1];
    dot_quant_rows<Q, 1>(row, xs, K, lane, start_b, stride_b, out);
    return out[0];
}

template <Quant Q>
__device__ __forceinline__ float dot_quant_row_warp(const uint8_t* __restrict__ row, const float* __restrict__ x,
                                                    int K, int lane) {
    return dot_quant_row_strided<Q>(row, x, K, lane, 0, 1);
}

// A routed row uses the original expert ID for LoRA and the cache row for a base tensor.
// input_repeat is k_used when reading a token activation shared by its routed experts.
template <Quant Q, bool Add>
__global__ void projection_rows_kernel(const uint8_t* weights, size_t row_bytes, size_t expert_bytes,
                                       const float* x, float* y, int K, int N, int out_stride,
                                       int input_repeat, const int* ids, const int* cache_rows, float scale) {
    const unsigned groups = (unsigned(N) + blockDim.y - 1) / blockDim.y;
    const unsigned slot = blockIdx.x / groups;
    const unsigned row = (blockIdx.x % groups) * blockDim.y + threadIdx.y;
    if (row >= unsigned(N)) return;
    const int expert = ids ? ids[slot] : 0;
    const int weight_row = cache_rows ? cache_rows[expert] : expert;
    float value = 0.0f;
    if (weight_row >= 0) {
        const auto* w = weights + size_t(weight_row) * expert_bytes + size_t(row) * row_bytes;
        value = dot_quant_row_warp<Q>(w, x + size_t(slot / input_repeat) * K, K, threadIdx.x);
    }
    if (threadIdx.x == 0) {
        float& out = y[size_t(slot) * out_stride + row];
        if constexpr (Add) out = fmaf(scale, value, out);
        else out = value;
    }
}

__global__ void lora_moe_swiglu_kernel(const float* gate_up, float* mid, int ff_dim, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t gate = i + (i / ff_dim) * ff_dim;
    const float g = gate_up[gate];
    mid[i] = (g * d_sigmoid(g)) * gate_up[gate + ff_dim];
}

template <Quant Q, int NT>
__device__ __forceinline__ void dot_quant_row_warp_multi(const uint8_t* __restrict__ row,
                                                         const float* const* __restrict__ xs,
                                                         int K, int lane, float out[NT]) {
    dot_quant_rows<Q, NT>(row, xs, K, lane, 0, 1, out);
}

// y[t][row] = w[row] . x[t] for M <= NT tokens. blockDim.y warps share each row (split-K).
template <Quant Q, int NT>
__global__ void gemv_quant_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                        const float* __restrict__ x, float* __restrict__ y,
                                        int K, int N, int M) {
    const int row = blockIdx.x;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_quant_rows<Q, NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) total += sm[i][threadIdx.x];
        y[size_t(threadIdx.x) * N + row] = total;
    }
}

// Multi-row variant (blockDim.y warps = blockDim.y independent rows, zero smem / __syncthreads).
template <Quant Q, int NT>
__global__ void gemv_quant_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                             const float* __restrict__ x, float* __restrict__ y,
                                             int K, int N, int M) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float out[NT];
    dot_quant_rows<Q, NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, 0, 1, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < M) y[size_t(t) * N + row] = out[t];
        }
    }
}

// Fused main + 1-row auxiliary multi-token GEMV (e.g. MoE router + shared-expert gate on same d_hidden).
// Block N computes the single auxiliary row; bit-for-bit identical to two separate gemv_quant_multi_kernel launches.
template <Quant Q, int NT>
__global__ void gemv_quant_multi_aux_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                            const uint8_t* __restrict__ w_aux, size_t row_bytes_aux,
                                            const float* __restrict__ x,
                                            float* __restrict__ y, float* __restrict__ y_aux,
                                            int K, int N, int M) {
    const int b = blockIdx.x;
    const bool is_aux = (b == N);
    if (b > N) return;
    const uint8_t* row_ptr = is_aux ? w_aux : (w + size_t(b) * row_bytes);
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_quant_rows<Q, NT>(row_ptr, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) total += sm[i][threadIdx.x];
        if (is_aux) y_aux[threadIdx.x] = total;
        else y[size_t(threadIdx.x) * N + b] = total;
    }
}

// Exact FP32 multi-token Q5_K dot product: reads each 176-byte Q5_K superblock ONCE for all NT tokens.
template <int NT>
__device__ __forceinline__ void dot_q5_k_f32_rows(const uint8_t* __restrict__ row,
                                                  const float* const* __restrict__ xs,
                                                  int K, int lane, int start_b, int stride_b,
                                                  float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 8;
    const int pair = lane >> 3;
    const int at = (lane & 7) * 4;
    for (int b = start_b; b < nb; b += stride_b) {
        const uint8_t* blk = row + size_t(b) * 176;
        const uint8_t* sc = blk + 4;
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 16 + at);
        const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 48 + 4 * lane);
        const int lo = (b << 8) + 64 * pair + at;
        const int hi = lo + 32;
        const int bit_lo = 2 * pair;
        const int bit_hi = bit_lo + 1;
        float qx_lo[NT], qx_hi[NT], x_lo[NT], x_hi[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) qx_lo[t] = qx_hi[t] = x_lo[t] = x_hi[t] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t hm = (qh >> (8 * i)) & 255u;
            const float ql = static_cast<float>(((q >> (8 * i)) & 15u) | (((hm >> bit_lo) & 1u) << 4));
            const float qhi = static_cast<float>(((q >> (8 * i + 4)) & 15u) | (((hm >> bit_hi) & 1u) << 4));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float l = xs[t][lo + i];
                const float h = xs[t][hi + i];
                qx_lo[t] = fmaf(ql, l, qx_lo[t]);
                qx_hi[t] = fmaf(qhi, h, qx_hi[t]);
                x_lo[t] += l;
                x_hi[t] += h;
            }
        }
        int s_lo, m_lo, s_hi, m_hi;
        if (pair < 2) {
            s_lo = sc[2 * pair] & 63;
            m_lo = sc[2 * pair + 4] & 63;
            s_hi = sc[2 * pair + 1] & 63;
            m_hi = sc[2 * pair + 5] & 63;
        } else {
            s_lo = (sc[2 * pair + 4] & 15) | ((sc[2 * pair - 4] >> 6) << 4);
            m_lo = (sc[2 * pair + 4] >> 4) | ((sc[2 * pair] >> 6) << 4);
            s_hi = (sc[2 * pair + 5] & 15) | ((sc[2 * pair - 3] >> 6) << 4);
            m_hi = (sc[2 * pair + 5] >> 4) | ((sc[2 * pair + 1] >> 6) << 4);
        }
        const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            sum[t] = fmaf(d * s_lo, qx_lo[t], sum[t]);
            sum[t] = fmaf(d * s_hi, qx_hi[t], sum[t]);
            sum[t] = fmaf(-dmin * m_lo, x_lo[t], sum[t]);
            sum[t] = fmaf(-dmin * m_hi, x_hi[t], sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template <int NT>
__global__ void gemv_q5_k_f32_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                const float* __restrict__ x, float* __restrict__ y,
                                                int K, int N, int M) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float out[NT];
    dot_q5_k_f32_rows<NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, 0, 1, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < M) y[size_t(t) * N + row] = out[t];
        }
    }
}

template <int NT>
__global__ void gemv_q5_k_f32_multi_splitk_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                  const float* __restrict__ x, float* __restrict__ y,
                                                  int K, int N, int M) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_q5_k_f32_rows<NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) total += sm[i][threadIdx.x];
        y[size_t(threadIdx.x) * N + row] = total;
    }
}

// Coalesced 32-bit -> SMEM 2-superblock staging Q6_K GEMV with exact FP32 activations (zero activation quantization).
// Requires K % 512 == 0 and 4-byte aligned w (420 bytes = 105 uint32_t per 2 superblocks).
template <int NT, int RPP>
__global__ void gemv_q6_k_f32_coalesced_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                    const float* __restrict__ x, float* __restrict__ y,
                                                    int K, int N, int M) {
    __shared__ uint32_t s_blk[4][106];
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * RPP;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nb2 = K >> 9;
    const int half = lane >> 4, sub = (lane >> 3) & 1, at = (lane & 7) * 4;
    const int first = 4 * half + sub, second = first + 2;
    float sum[RPP][NT];
    #pragma unroll
    for (int r = 0; r < RPP; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) sum[r][t] = 0.0f;

    const uint8_t* sb = reinterpret_cast<const uint8_t*>(&s_blk[warp][0]);
    for (int p = 0; p < nb2; ++p) {
        const int b0 = 2 * p, b1 = 2 * p + 1;
        float4 xf0[NT], xs0[NT], xf1[NT], xs1[NT];
        const int xf_off0 = (b0 << 8) + 32 * first + at, xs_off0 = (b0 << 8) + 32 * second + at;
        const int xf_off1 = (b1 << 8) + 32 * first + at, xs_off1 = (b1 << 8) + 32 * second + at;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* xt = x + size_t(min(t, M - 1)) * K;
            xf0[t] = *reinterpret_cast<const float4*>(xt + xf_off0);
            xs0[t] = *reinterpret_cast<const float4*>(xt + xs_off0);
            xf1[t] = *reinterpret_cast<const float4*>(xt + xf_off1);
            xs1[t] = *reinterpret_cast<const float4*>(xt + xs_off1);
        }
        #pragma unroll
        for (int r = 0; r < RPP; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w + size_t(row) * row_bytes + size_t(p) * 420);
                s_blk[warp][lane] = __ldg(p32 + lane);
                s_blk[warp][32 + lane] = __ldg(p32 + 32 + lane);
                s_blk[warp][64 + lane] = __ldg(p32 + 64 + lane);
                if (lane < 9) s_blk[warp][96 + lane] = __ldg(p32 + 96 + lane);
                __syncwarp();
                #pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
                    const uint8_t* blk = sb + bi * 210;
                    const uint16_t* lo = reinterpret_cast<const uint16_t*>(blk + 64 * half + 32 * sub + at);
                    const uint16_t* hi = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * half + at);
                    const uint32_t nibbles = uint32_t(lo[0]) | (uint32_t(lo[1]) << 16);
                    const uint32_t tops = uint32_t(hi[0]) | (uint32_t(hi[1]) << 16);
                    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                    const float s_first = static_cast<float>(sc[2 * first + (at >> 4)]);
                    const float s_second = static_cast<float>(sc[2 * second + (at >> 4)]);
                    const float d = load_half_u8(blk + 208);
                    float w1[4], w2[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int q1 = int((nibbles >> (8 * c)) & 15) | int(((tops >> (8 * c + 2 * sub)) & 3) << 4);
                        const int q2 = int((nibbles >> (8 * c + 4)) & 15) | int(((tops >> (8 * c + 2 * sub + 4)) & 3) << 4);
                        w1[c] = static_cast<float>(q1 - 32);
                        w2[c] = static_cast<float>(q2 - 32);
                    }
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float4& vf = (bi == 0) ? xf0[t] : xf1[t];
                        const float4& vs = (bi == 0) ? xs0[t] : xs1[t];
                        const float af = fmaf(w1[3], vf.w, fmaf(w1[2], vf.z, fmaf(w1[1], vf.y, w1[0] * vf.x)));
                        const float as = fmaf(w2[3], vs.w, fmaf(w2[2], vs.z, fmaf(w2[1], vs.y, w2[0] * vs.x)));
                        sum[r][t] = fmaf(d, fmaf(s_first, af, s_second * as), sum[r][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPP; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float s = warp_reduce_sum(sum[r][t]);
                if (lane == 0 && t < M) y[size_t(t) * N + row] = s;
            }
        }
    }
}

// Conditional multi-token GEMV for QSA idx_q_proj inside verify CUDA Graph.
template <Quant Q, int NT>
__global__ void gemv_quant_multi_qsa_cond_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                 const float* __restrict__ x, float* __restrict__ y,
                                                 int K, int N, int M, const int* __restrict__ d_pos,
                                                 int pool_size, int top_pools) {
    if ((*d_pos + M) / pool_size <= top_pools) return;
    const int row = blockIdx.x;
    if (row >= N) return;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_quant_rows<Q, NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) total += sm[i][threadIdx.x];
        y[size_t(threadIdx.x) * N + row] = total;
    }
}

// Fast Q8_0 x Q8_1 __dp4a multi-token dot product (K % 256 == 0). Reads each Q8_0 weight row ONCE for NT tokens.
template <int NT>
__device__ __forceinline__ void dot_q8_0_q8_1_rows(const uint8_t* __restrict__ row,
                                                   const int8_t* __restrict__ xq_base,
                                                   const __half2* __restrict__ xds_base,
                                                   int K, int lane, int start_g, int stride_g,
                                                   float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 5;
    const int n_groups = nb >> 3;
    const int side = lane >> 2;
    const int at = (lane & 3) * 8;
    for (int group = start_g; group < n_groups; group += stride_g) {
        const int b = (group << 3) + side;
        const uint8_t* blk = row + size_t(b) * 34;
        const float dw = load_half_u8(blk);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk + 2 + at);
        const int w0 = static_cast<int>(qp[0]) | (static_cast<int>(qp[1]) << 16);
        const int w1 = static_cast<int>(qp[2]) | (static_cast<int>(qp[3]) << 16);
        const int base = (b << 5) + at;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int2 xv = *reinterpret_cast<const int2*>(xq_base + size_t(t) * K + base);
            int acc = __dp4a(w0, xv.x, 0);
            acc = __dp4a(w1, xv.y, acc);
            const float dx = __low2float(xds_base[size_t(t) * nb + b]);
            sum[t] = fmaf(dw * dx, static_cast<float>(acc), sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template <int NT>
__global__ void gemv_q8_0_q8_1_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                 const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                 float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    float out[NT];
    dot_q8_0_q8_1_rows<NT>(w + size_t(row) * row_bytes, xq, xds, K, threadIdx.x, 0, 1, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) y[size_t(t) * N + row] = out[t];
    }
}

template <int NT>
__global__ void gemv_q8_0_q8_1_multi_splitk_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                   float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    float partial[NT];
    dot_q8_0_q8_1_rows<NT>(w + size_t(row) * row_bytes, xq, xds, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < NT) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) total += sm[i][threadIdx.x];
        y[size_t(threadIdx.x) * N + row] = total;
    }
}

// Coalesced 128-bit (uint4) -> SMEM 8-block Q8_0 x Q8_1 multi-row GEMV (bit-exact with dot_q8_0_q8_1_rows).
// 17 lanes per warp load 272 bytes (8 Q8_0 blocks) via 128-bit __ldg into per-warp SMEM (1088 B/CTA).
// RPP rows/warp share activation loads (xv, dx) in registers; requires 16-byte aligned w/row_bytes and K % 256 == 0.
template <int NT, int RPP>
__global__ void gemv_q8_0_q8_1_u4_smem_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                   float* __restrict__ y, int K, int N) {
    __shared__ uint4 s_raw[4][17];
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * RPP;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nb = K >> 5;
    const int n8 = nb >> 3;
    const int side = lane >> 2;
    const int at = (lane & 3) * 8;
    float sum[RPP][NT];
    #pragma unroll
    for (int r = 0; r < RPP; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) sum[r][t] = 0.0f;

    const uint8_t* sw = reinterpret_cast<const uint8_t*>(&s_raw[warp][0]);
    for (int g8 = 0; g8 < n8; ++g8) {
        const int b = (g8 << 3) + side;
        const int base = (b << 5) + at;
        int2 xv[NT];
        float dx[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            xv[t] = *reinterpret_cast<const int2*>(xq + size_t(t) * K + base);
            dx[t] = __low2float(xds[size_t(t) * nb + b]);
        }
        #pragma unroll
        for (int r = 0; r < RPP; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w + size_t(row) * row_bytes + size_t(g8) * 272);
                if (lane < 17) s_raw[warp][lane] = __ldg(src4 + lane);
                __syncwarp();
                const uint8_t* blk = sw + size_t(side) * 34;
                const float dw = load_half_u8(blk);
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk + 2 + at);
                const int w0 = static_cast<int>(qp[0]) | (static_cast<int>(qp[1]) << 16);
                const int w1 = static_cast<int>(qp[2]) | (static_cast<int>(qp[3]) << 16);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int acc = __dp4a(w0, xv[t].x, 0);
                    acc = __dp4a(w1, xv[t].y, acc);
                    sum[r][t] = fmaf(dw * dx[t], static_cast<float>(acc), sum[r][t]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPP; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float s = warp_reduce_sum(sum[r][t]);
                if (lane == 0) y[size_t(t) * N + row] = s;
            }
        }
    }
}

// Fused shared-expert gate + up + SwiGLU for M=2..8 Q8_0 (bit-exact with dot_q8_0_q8_1_rows split-K 4 warps).
// Reads d_hidden_q8 ONCE for both gate and up, eliminating up_shexp and swiglu_inplace launches.
template <int NT>
__global__ void shexp_fused_gate_up_swiglu_q8_multi_kernel(const uint8_t* __restrict__ wg, size_t g_rb,
                                                           const uint8_t* __restrict__ wu, size_t u_rb,
                                                           const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                           float* __restrict__ out, int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nb = K >> 5;
    const int n_groups = nb >> 3;
    const int side = lane >> 2;
    const int at = (lane & 3) * 8;
    const uint8_t* gp = wg + size_t(row) * g_rb;
    const uint8_t* up = wu + size_t(row) * u_rb;
    float g_sum[NT], u_sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    for (int group = warp; group < n_groups; group += blockDim.y) {
        const int b = (group << 3) + side;
        const uint8_t* gblk = gp + size_t(b) * 34;
        const float gd = load_half_u8(gblk);
        const uint16_t* gqp = reinterpret_cast<const uint16_t*>(gblk + 2 + at);
        const int gw0 = static_cast<int>(gqp[0]) | (static_cast<int>(gqp[1]) << 16);
        const int gw1 = static_cast<int>(gqp[2]) | (static_cast<int>(gqp[3]) << 16);

        const uint8_t* ublk = up + size_t(b) * 34;
        const float ud = load_half_u8(ublk);
        const uint16_t* uqp = reinterpret_cast<const uint16_t*>(ublk + 2 + at);
        const int uw0 = static_cast<int>(uqp[0]) | (static_cast<int>(uqp[1]) << 16);
        const int uw1 = static_cast<int>(uqp[2]) | (static_cast<int>(uqp[3]) << 16);

        const int base = (b << 5) + at;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int2 xv = *reinterpret_cast<const int2*>(xq + size_t(t) * K + base);
            const float dx = __low2float(xds[size_t(t) * nb + b]);
            int gacc = __dp4a(gw0, xv.x, 0);
            gacc = __dp4a(gw1, xv.y, gacc);
            g_sum[t] = fmaf(gd * dx, static_cast<float>(gacc), g_sum[t]);
            int uacc = __dp4a(uw0, xv.x, 0);
            uacc = __dp4a(uw1, xv.y, uacc);
            u_sum[t] = fmaf(ud * dx, static_cast<float>(uacc), u_sum[t]);
        }
    }
    __shared__ float sm_g[4][NT];
    __shared__ float sm_u[4][NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float gs = warp_reduce_sum(g_sum[t]);
        const float us = warp_reduce_sum(u_sum[t]);
        if (lane == 0) { sm_g[warp][t] = gs; sm_u[warp][t] = us; }
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        float g_tot = 0.0f, u_tot = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 4; ++w_i) { g_tot += sm_g[w_i][lane]; u_tot += sm_u[w_i][lane]; }
        out[size_t(lane) * N + row] = (g_tot * d_sigmoid(g_tot)) * u_tot;
    }
}

// Fused shared-expert down projection for K=512 Q8_0 (bit-exact with quantize_to_q8_1 + gemv_q8_0_q8_1_multi_rows).
// Quantizes d_shexp_g (NT*512 floats) into SMEM on CTA entry, eliminating the separate quantize launch.
template <int NT>
__global__ void shexp_down_q8_smem_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                const float* __restrict__ x_f32, float* __restrict__ y,
                                                int N) {
    __shared__ int2 s_xq_v[NT][64];
    __shared__ __half2 s_xds[NT][16];
    int8_t* s_xq = reinterpret_cast<int8_t*>(&s_xq_v[0][0]);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    for (int b = warp; b < NT * 16; b += nwarps) {
        const float v = x_f32[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        s_xq[b * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_xds[b >> 4][b & 15] = __floats2half2_rn(d, 0.0f);
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.y + warp;
    if (row >= N) return;
    float out[NT];
    dot_q8_0_q8_1_rows<NT>(w + size_t(row) * row_bytes, s_xq, &s_xds[0][0], 512, lane, 0, 1, out);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) y[size_t(t) * N + row] = out[t];
    }
}

// Fused Q4_K x Q8_1 __dp4a gate+up dot product: reads hidden_q and hidden_ds ONCE for both gate and up!
template <int NT>
__device__ __forceinline__ void dot_q4k_q8_1_gate_up_rows(const uint8_t* __restrict__ g_row,
                                                          const uint8_t* __restrict__ u_row,
                                                          const int8_t* __restrict__ xq_base,
                                                          const __half2* __restrict__ xds_base,
                                                          const int tok_ids[NT],
                                                          int K, int lane,
                                                          float g_out[NT], float u_out[NT]) {
    float g_sum[NT], u_sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int pair = lane >> 3;
    const int at = (lane & 7) * 4;
    const bool first_in_sub = ((lane & 7) == 0);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* g_blk = g_row + size_t(b) * 144;
        const uint8_t* u_blk = u_row + size_t(b) * 144;
        const uint8_t* g_sc = g_blk + 4;
        const uint8_t* u_sc = u_blk + 4;
        const uint32_t gq = *reinterpret_cast<const uint32_t*>(g_blk + 16 + 4 * lane);
        const uint32_t uq = *reinterpret_cast<const uint32_t*>(u_blk + 16 + 4 * lane);
        const int gql = static_cast<int>(gq & 0x0F0F0F0Fu);
        const int gqh = static_cast<int>((gq >> 4) & 0x0F0F0F0Fu);
        const int uql = static_cast<int>(uq & 0x0F0F0F0Fu);
        const int uqh = static_cast<int>((uq >> 4) & 0x0F0F0F0Fu);

        int gs_lo, gm_lo, gs_hi, gm_hi;
        int us_lo, um_lo, us_hi, um_hi;
        if (pair < 2) {
            gs_lo = g_sc[2 * pair] & 63;      gm_lo = g_sc[2 * pair + 4] & 63;
            gs_hi = g_sc[2 * pair + 1] & 63;  gm_hi = g_sc[2 * pair + 5] & 63;
            us_lo = u_sc[2 * pair] & 63;      um_lo = u_sc[2 * pair + 4] & 63;
            us_hi = u_sc[2 * pair + 1] & 63;  um_hi = u_sc[2 * pair + 5] & 63;
        } else {
            gs_lo = (g_sc[2 * pair + 4] & 15) | ((g_sc[2 * pair - 4] >> 6) << 4);
            gm_lo = (g_sc[2 * pair + 4] >> 4) | ((g_sc[2 * pair] >> 6) << 4);
            gs_hi = (g_sc[2 * pair + 5] & 15) | ((g_sc[2 * pair - 3] >> 6) << 4);
            gm_hi = (g_sc[2 * pair + 5] >> 4) | ((g_sc[2 * pair + 1] >> 6) << 4);
            us_lo = (u_sc[2 * pair + 4] & 15) | ((u_sc[2 * pair - 4] >> 6) << 4);
            um_lo = (u_sc[2 * pair + 4] >> 4) | ((u_sc[2 * pair] >> 6) << 4);
            us_hi = (u_sc[2 * pair + 5] & 15) | ((u_sc[2 * pair - 3] >> 6) << 4);
            um_hi = (u_sc[2 * pair + 5] >> 4) | ((u_sc[2 * pair + 1] >> 6) << 4);
        }
        const float gd = load_half_u8(g_blk), gdmin = load_half_u8(g_blk + 2);
        const float ud = load_half_u8(u_blk), udmin = load_half_u8(u_blk + 2);
        const float gds_lo = gd * float(gs_lo), gds_hi = gd * float(gs_hi);
        const float gdm_lo = -gdmin * float(gm_lo), gdm_hi = -gdmin * float(gm_hi);
        const float uds_lo = ud * float(us_lo), uds_hi = ud * float(us_hi);
        const float udm_lo = -udmin * float(um_lo), udm_hi = -udmin * float(um_hi);

        const int lo = (b << 8) + 64 * pair + at;
        const int hi = lo + 32;
        const int sb_lo = (b << 3) + 2 * pair;
        const int sb_hi = sb_lo + 1;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t tidx = size_t(tok_ids[t]);
            const int8_t* xq_t = xq_base + tidx * K;
            const __half2* xds_t = xds_base + tidx * K_blks;
            const int xl = *reinterpret_cast<const int*>(xq_t + lo);
            const int xh = *reinterpret_cast<const int*>(xq_t + hi);
            const float2 dsx_lo = __half22float2(xds_t[sb_lo]);
            const float2 dsx_hi = __half22float2(xds_t[sb_hi]);

            const int gdl = __dp4a(gql, xl, 0);
            const int gdh = __dp4a(gqh, xh, 0);
            g_sum[t] = fmaf(gds_lo * dsx_lo.x, static_cast<float>(gdl), g_sum[t]);
            g_sum[t] = fmaf(gds_hi * dsx_hi.x, static_cast<float>(gdh), g_sum[t]);

            const int udl = __dp4a(uql, xl, 0);
            const int udh = __dp4a(uqh, xh, 0);
            u_sum[t] = fmaf(uds_lo * dsx_lo.x, static_cast<float>(udl), u_sum[t]);
            u_sum[t] = fmaf(uds_hi * dsx_hi.x, static_cast<float>(udh), u_sum[t]);

            if (first_in_sub) {
                g_sum[t] = fmaf(gdm_lo, dsx_lo.y, g_sum[t]);
                g_sum[t] = fmaf(gdm_hi, dsx_hi.y, g_sum[t]);
                u_sum[t] = fmaf(udm_lo, dsx_lo.y, u_sum[t]);
                u_sum[t] = fmaf(udm_hi, dsx_hi.y, u_sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        g_out[t] = warp_reduce_sum(g_sum[t]);
        u_out[t] = warp_reduce_sum(u_sum[t]);
    }
}

// Fast Q4_K x Q8_1 __dp4a multi-token dot product (K % 256 == 0).
// Supports arbitrary token indices (for MoE gate/up) or contiguous slots (for MoE down).
template <int NT, bool CONTIGUOUS>
__device__ __forceinline__ void dot_q4k_q8_1_rows(const uint8_t* __restrict__ row,
                                                  const int8_t* __restrict__ xq_base,
                                                  const __half2* __restrict__ xds_base,
                                                  const int tok_ids[NT], int slot0,
                                                  int K, int lane, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int pair = lane >> 3;
    const int at = (lane & 7) * 4;
    const bool first_in_sub = ((lane & 7) == 0);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * 144;
        const uint8_t* sc = blk + 4;
        const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
        const int ql = static_cast<int>(q & 0x0F0F0F0Fu);
        const int qh = static_cast<int>((q >> 4) & 0x0F0F0F0Fu);
        int s_lo, m_lo, s_hi, m_hi;
        if (pair < 2) {
            s_lo = sc[2 * pair] & 63;
            m_lo = sc[2 * pair + 4] & 63;
            s_hi = sc[2 * pair + 1] & 63;
            m_hi = sc[2 * pair + 5] & 63;
        } else {
            s_lo = (sc[2 * pair + 4] & 15) | ((sc[2 * pair - 4] >> 6) << 4);
            m_lo = (sc[2 * pair + 4] >> 4) | ((sc[2 * pair] >> 6) << 4);
            s_hi = (sc[2 * pair + 5] & 15) | ((sc[2 * pair - 3] >> 6) << 4);
            m_hi = (sc[2 * pair + 5] >> 4) | ((sc[2 * pair + 1] >> 6) << 4);
        }
        const float d = load_half_u8(blk);
        const float dmin = load_half_u8(blk + 2);
        const float ds_lo = d * float(s_lo);
        const float ds_hi = d * float(s_hi);
        const float dm_lo = -dmin * float(m_lo);
        const float dm_hi = -dmin * float(m_hi);

        const int lo = (b << 8) + 64 * pair + at;
        const int hi = lo + 32;
        const int sb_lo = (b << 3) + 2 * pair;
        const int sb_hi = sb_lo + 1;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t tidx = CONTIGUOUS ? size_t(slot0 + t) : size_t(tok_ids[t]);
            const int8_t* xq_t = xq_base + tidx * K;
            const __half2* xds_t = xds_base + tidx * K_blks;
            const int xl = *reinterpret_cast<const int*>(xq_t + lo);
            const int xh = *reinterpret_cast<const int*>(xq_t + hi);
            const int dl = __dp4a(ql, xl, 0);
            const int dh = __dp4a(qh, xh, 0);
            const float2 dsx_lo = __half22float2(xds_t[sb_lo]);
            const float2 dsx_hi = __half22float2(xds_t[sb_hi]);
            sum[t] = fmaf(ds_lo * dsx_lo.x, static_cast<float>(dl), sum[t]);
            sum[t] = fmaf(ds_hi * dsx_hi.x, static_cast<float>(dh), sum[t]);
            if (first_in_sub) {
                sum[t] = fmaf(dm_lo, dsx_lo.y, sum[t]);
                sum[t] = fmaf(dm_hi, dsx_hi.y, sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

// Fast Q5_K x Q8_1 __dp4a multi-token dot product (K % 256 == 0, 4-byte aligned row).
template <int NT>
__device__ __forceinline__ void dot_q5k_q8_1_rows(const uint8_t* __restrict__ row,
                                                  const int8_t* __restrict__ xq_base,
                                                  const __half2* __restrict__ xds_base,
                                                  int K, int lane, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int pair = lane >> 3;
    const int at = (lane & 7) * 4;
    const bool first_in_sub = ((lane & 7) == 0);
    const int bit_lo = 2 * pair;
    const int bit_hi = bit_lo + 1;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * 176;
        const uint8_t* sc = blk + 4;
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 16 + at);
        const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 48 + 4 * lane);
        const int ql = static_cast<int>((q & 0x0F0F0F0Fu) | (((qh >> bit_lo) & 0x01010101u) << 4));
        const int qhi = static_cast<int>(((q >> 4) & 0x0F0F0F0Fu) | (((qh >> bit_hi) & 0x01010101u) << 4));
        int s_lo, m_lo, s_hi, m_hi;
        if (pair < 2) {
            s_lo = sc[2 * pair] & 63;
            m_lo = sc[2 * pair + 4] & 63;
            s_hi = sc[2 * pair + 1] & 63;
            m_hi = sc[2 * pair + 5] & 63;
        } else {
            s_lo = (sc[2 * pair + 4] & 15) | ((sc[2 * pair - 4] >> 6) << 4);
            m_lo = (sc[2 * pair + 4] >> 4) | ((sc[2 * pair] >> 6) << 4);
            s_hi = (sc[2 * pair + 5] & 15) | ((sc[2 * pair - 3] >> 6) << 4);
            m_hi = (sc[2 * pair + 5] >> 4) | ((sc[2 * pair + 1] >> 6) << 4);
        }
        const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
        const float ds_lo = d * float(s_lo), ds_hi = d * float(s_hi);
        const float dm_lo = -dmin * float(m_lo), dm_hi = -dmin * float(m_hi);

        const int lo = (b << 8) + 64 * pair + at;
        const int hi = lo + 32;
        const int sb_lo = (b << 3) + 2 * pair;
        const int sb_hi = sb_lo + 1;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int8_t* xq_t = xq_base + size_t(t) * K;
            const __half2* xds_t = xds_base + size_t(t) * K_blks;
            const int xl = *reinterpret_cast<const int*>(xq_t + lo);
            const int xh = *reinterpret_cast<const int*>(xq_t + hi);
            const int dl = __dp4a(ql, xl, 0);
            const int dh = __dp4a(qhi, xh, 0);
            const float2 dsx_lo = __half22float2(xds_t[sb_lo]);
            const float2 dsx_hi = __half22float2(xds_t[sb_hi]);
            sum[t] = fmaf(ds_lo * dsx_lo.x, static_cast<float>(dl), sum[t]);
            sum[t] = fmaf(ds_hi * dsx_hi.x, static_cast<float>(dh), sum[t]);
            if (first_in_sub) {
                sum[t] = fmaf(dm_lo, dsx_lo.y, sum[t]);
                sum[t] = fmaf(dm_hi, dsx_hi.y, sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

// Fast Q6_K x Q8_1 __dp4a multi-token dot product (K % 256 == 0, 2-byte aligned row).
template <int NT>
__device__ __forceinline__ void dot_q6k_q8_1_rows(const uint8_t* __restrict__ row,
                                                  const int8_t* __restrict__ xq_base,
                                                  const __half2* __restrict__ xds_base,
                                                  int K, int lane, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int half = lane >> 4;
    const int sub = (lane >> 3) & 1;
    const int at = (lane & 7) * 4;
    const int first = 4 * half + sub;
    const int second = first + 2;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * 210;
        const uint16_t* lo16 = reinterpret_cast<const uint16_t*>(blk + 64 * half + 32 * sub + at);
        const uint16_t* hi16 = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * half + at);
        const uint32_t nibbles = uint32_t(lo16[0]) | (uint32_t(lo16[1]) << 16);
        const uint32_t tops = uint32_t(hi16[0]) | (uint32_t(hi16[1]) << 16);
        const uint32_t u1 = (nibbles & 0x0F0F0F0Fu) | (((tops >> (2 * sub)) & 0x03030303u) << 4);
        const uint32_t u2 = ((nibbles >> 4) & 0x0F0F0F0Fu) | (((tops >> (2 * sub + 4)) & 0x03030303u) << 4);
        const int32_t q1 = static_cast<int32_t>((u1 & 0x1F1F1F1Fu) | ((~u1 & 0x20202020u) * 7u));
        const int32_t q2 = static_cast<int32_t>((u2 & 0x1F1F1F1Fu) | ((~u2 & 0x20202020u) * 7u));

        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = load_half_u8(blk + 208);
        const float ds1 = d * static_cast<float>(sc[2 * first + (at >> 4)]);
        const float ds2 = d * static_cast<float>(sc[2 * second + (at >> 4)]);

        const int off1 = (b << 8) + 32 * first + at;
        const int off2 = (b << 8) + 32 * second + at;
        const int sb1 = (b << 3) + first;
        const int sb2 = (b << 3) + second;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int8_t* xq_t = xq_base + size_t(t) * K;
            const __half2* xds_t = xds_base + size_t(t) * K_blks;
            const int x1 = *reinterpret_cast<const int*>(xq_t + off1);
            const int x2 = *reinterpret_cast<const int*>(xq_t + off2);
            const float dx1 = __low2float(xds_t[sb1]);
            const float dx2 = __low2float(xds_t[sb2]);
            sum[t] = fmaf(ds1 * dx1, static_cast<float>(__dp4a(q1, x1, 0)), sum[t]);
            sum[t] = fmaf(ds2 * dx2, static_cast<float>(__dp4a(q2, x2, 0)), sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

template <Quant Q>
__global__ void gemv_quant_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const float sum = dot_quant_row_warp<Q>(w + size_t(row) * row_bytes, x, K, threadIdx.x);
    if (threadIdx.x == 0) y[row] = sum;
}

// Exact quantized GEMV restricted to `cand_ids[0..n_cand)` selected by HeadProxy.
template <Quant Q>
__global__ void head_exact_candidates_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                             const float* __restrict__ x,
                                             const int* __restrict__ cand_ids,
                                             const uint32_t* __restrict__ aux,
                                             int k_cap, int K,
                                             float* __restrict__ cand_scores) {
    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int n_cand = min(static_cast<int>(aux[head_proxy_detail::kAuxOutCount]), k_cap);
    if (idx >= n_cand) return;
    const int row = cand_ids[idx];
    const float sum = dot_quant_row_warp<Q>(w + size_t(row) * row_bytes, x, K, threadIdx.x);
    if (threadIdx.x == 0) cand_scores[idx] = sum;
}

// Multi-warp split-K GEMV (1 block = 1 row, blockDim.y warps splitting K) for small-N matrices.
template <Quant Q>
__global__ void gemv_quant_splitk_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const float partial = dot_quant_row_strided<Q>(w + size_t(row) * row_bytes, x, K, lane, warp, nwarps);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = partial;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        y[row] = tot;
    }
}

// Conditional GEMV for QSA idx_q_proj inside CUDA Graph (skips work while pools <= top_pools).
template <Quant Q>
__global__ void gemv_quant_qsa_cond_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int K, int N, const int* __restrict__ d_pos,
                                           int pool_size, int top_pools) {
    if ((*d_pos + 1) / pool_size <= top_pools) return;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const float partial = dot_quant_row_strided<Q>(w + size_t(row) * row_bytes, x, K, lane, warp, nwarps);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = partial;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        y[row] = tot;
    }
}

// Fused shared expert gate + up + SwiGLU (same quant type)
template <Quant Q>
__global__ void shexp_fused_gate_up_swiglu_kernel(const uint8_t* __restrict__ wg, size_t g_rb,
                                                  const uint8_t* __restrict__ wu, size_t u_rb,
                                                  const float* __restrict__ x, float* __restrict__ out,
                                                  int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const float pg = dot_quant_row_strided<Q>(wg + size_t(row) * g_rb, x, K, lane, warp, nwarps);
    const float pu = dot_quant_row_strided<Q>(wu + size_t(row) * u_rb, x, K, lane, warp, nwarps);
    __shared__ float smg[8], smu[8];
    if (lane == 0) { smg[warp] = pg; smu[warp] = pu; }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float g = 0.0f, u = 0.0f;
        for (int i = 0; i < nwarps; ++i) { g += smg[i]; u += smu[i]; }
        out[row] = (g * d_sigmoid(g)) * u;
    }
}

template <Quant Q>
__global__ void dequant_to_f32_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                      float* __restrict__ out, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const uint8_t* src = w + size_t(row) * row_bytes;
    float* dst = out + size_t(row) * K;

    if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = lane; i < K; i += 32) dst[i] = wf[i];
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = lane; i < K; i += 32) dst[i] = __half2float(wh[i]);
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = lane; i < K; i += 32) dst[i] = load_bf16_u8(src + size_t(i) * 2);
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 34;
            dst[(b << 5) + lane] = load_half_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = K >> 5;
        const int lo_idx = 6 + (lane & 15);
        const int lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3);
        const int hi_shift = lane & 7;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            dst[(b << 5) + lane] = load_half_u8(blk) * static_cast<float>((low | (high << 4)) - 16);
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = K >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 18;
            dst[(b << 5) + lane] = load_half_u8(blk) * static_cast<float>(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]);
        }
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int nb = K >> 8;
        const int q_off = lane & 15, q_shift = (lane >> 4) << 2;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 136;
            const float d = load_half_u8(blk);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            float* ob = dst + (b << 8);
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                const uint8_t byte = blk[8 + 16 * ib + q_off];
                ob[(ib << 5) + lane] = d * static_cast<float>(ls - 32) * static_cast<float>(kIQ4NLValues[(byte >> q_shift) & 15]);
            }
        }
    } else if constexpr (iq_lowbit::is_type(Q)) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * iq_lowbit::block_bytes(Q);
            float db, w[8];
            iq_lowbit::decode8<Q>(blk, lane, db, w);
            float4* ob = reinterpret_cast<float4*>(dst + (b << 8) + (lane << 3));
            ob[0] = make_float4(db * w[0], db * w[1], db * w[2], db * w[3]);
            ob[1] = make_float4(db * w[4], db * w[5], db * w[6], db * w[7]);
        }
    } else if constexpr (Q == QUANT_IQ3_XXS) {
        const int nb = K >> 8;
        const int ib32 = lane >> 2, l = lane & 3;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 98;
            const float d = iq_lowbit::ld_half_aligned2(blk);
            const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
            const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
            const uint32_t qp = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * lane);
            float w[8];
            iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp & 0xFFu)), signs, w);
            iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp >> 8)), signs >> 4, w + 4);
            float4* ob = reinterpret_cast<float4*>(dst + (b << 8) + (lane << 3));
            ob[0] = make_float4(db * w[0], db * w[1], db * w[2], db * w[3]);
            ob[1] = make_float4(db * w[4], db * w[5], db * w[6], db * w[7]);
        }
    } else if constexpr (Q == QUANT_Q2_K) {
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 84;
            const float d = load_half_u8(blk + 80), dmin = load_half_u8(blk + 82);
            float* ob = dst + (b << 8);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[16 + 32 * n + lane];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint8_t sc = blk[8 * n + 2 * sub + half_lane];
                    const int q = (qbyte >> (2 * sub)) & 3;
                    ob[n * 128 + sub * 32 + lane] = fmaf(d * static_cast<float>(sc & 15), static_cast<float>(q),
                                                         -dmin * static_cast<float>(sc >> 4));
                }
            }
        }
    } else if constexpr (Q == QUANT_Q3_K) {
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 110;
            const float d = load_half_u8(blk + 108);
            const uint8_t hm = blk[lane];
            const uint8_t* scales = blk + 96;
            float* ob = dst + (b << 8);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[32 + 32 * n + lane];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int g = n * 4 + sub;
                    const int sc = q3k_scale_at(scales, 2 * g + half_lane);
                    const int q2 = (qbyte >> (2 * sub)) & 3;
                    const int hbit = (hm >> g) & 1;
                    ob[(g << 5) + lane] = d * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4));
                }
            }
        }
    } else if constexpr (Q == QUANT_Q4_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 144;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + 16;
            float* ob = dst + (b << 8);
            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));
            uint8_t q01 = qs[lane], q23 = qs[32 + lane], q45 = qs[64 + lane], q67 = qs[96 + lane];
            ob[lane]       = fmaf(s0, float(q01 & 15), -m0);
            ob[32  + lane] = fmaf(s1, float(q01 >> 4), -m1);
            ob[64  + lane] = fmaf(s2, float(q23 & 15), -m2);
            ob[96  + lane] = fmaf(s3, float(q23 >> 4), -m3);
            ob[128 + lane] = fmaf(s4, float(q45 & 15), -m4);
            ob[160 + lane] = fmaf(s5, float(q45 >> 4), -m5);
            ob[192 + lane] = fmaf(s6, float(q67 & 15), -m6);
            ob[224 + lane] = fmaf(s7, float(q67 >> 4), -m7);
        }
    } else if constexpr (Q == QUANT_Q5_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 176;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t hm = blk[16 + lane];
            const uint8_t* qs = blk + 48;
            float* ob = dst + (b << 8);
            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));
            uint8_t q01 = qs[lane], q23 = qs[32 + lane], q45 = qs[64 + lane], q67 = qs[96 + lane];
            ob[lane]       = fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        -m0);
            ob[32  + lane] = fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1);
            ob[64  + lane] = fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2);
            ob[96  + lane] = fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3);
            ob[128 + lane] = fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4);
            ob[160 + lane] = fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5);
            ob[192 + lane] = fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6);
            ob[224 + lane] = fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7);
        }
    } else {
        static_assert(Q == QUANT_Q6_K);
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = load_half_u8(blk + 208);
            float* ob = dst + (b << 8);
            const uint8_t l0 = ql[lane], l1 = ql[32 + lane], h0 = qh[lane];
            const uint8_t l2 = ql[64 + lane], l3 = ql[96 + lane], h1 = qh[32 + lane];
            ob[lane]       = d * float(sc[0  + half_lane] * (((l0 & 15) | (((h0 >> 0) & 3) << 4)) - 32));
            ob[32  + lane] = d * float(sc[2  + half_lane] * (((l1 & 15) | (((h0 >> 2) & 3) << 4)) - 32));
            ob[64  + lane] = d * float(sc[4  + half_lane] * (((l0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32));
            ob[96  + lane] = d * float(sc[6  + half_lane] * (((l1 >> 4) | (((h0 >> 6) & 3) << 4)) - 32));
            ob[128 + lane] = d * float(sc[8  + half_lane] * (((l2 & 15) | (((h1 >> 0) & 3) << 4)) - 32));
            ob[160 + lane] = d * float(sc[10 + half_lane] * (((l3 & 15) | (((h1 >> 2) & 3) << 4)) - 32));
            ob[192 + lane] = d * float(sc[12 + half_lane] * (((l2 >> 4) | (((h1 >> 4) & 3) << 4)) - 32));
            ob[224 + lane] = d * float(sc[14 + half_lane] * (((l3 >> 4) | (((h1 >> 6) & 3) << 4)) - 32));
        }
    }
}

template <Quant Q> struct QTag { static constexpr Quant value = Q; };

template <typename F>
void dispatch_quant(uint32_t type, F&& f) {
    switch (type) {
        case QUANT_F32:  f(QTag<QUANT_F32>{});  break;
        case QUANT_F16:  f(QTag<QUANT_F16>{});  break;
        case QUANT_BF16: f(QTag<QUANT_BF16>{}); break;
        case QUANT_Q5_0: f(QTag<QUANT_Q5_0>{}); break;
        case QUANT_Q8_0: f(QTag<QUANT_Q8_0>{}); break;
        case QUANT_Q2_K: f(QTag<QUANT_Q2_K>{}); break;
        case QUANT_Q3_K: f(QTag<QUANT_Q3_K>{}); break;
        case QUANT_Q4_K: f(QTag<QUANT_Q4_K>{}); break;
        case QUANT_Q5_K: f(QTag<QUANT_Q5_K>{}); break;
        case QUANT_Q6_K: f(QTag<QUANT_Q6_K>{}); break;
        case QUANT_IQ2_XXS: f(QTag<QUANT_IQ2_XXS>{}); break;
        case QUANT_IQ2_XS: f(QTag<QUANT_IQ2_XS>{}); break;
        case QUANT_IQ2_S: f(QTag<QUANT_IQ2_S>{}); break;
        case QUANT_IQ3_S: f(QTag<QUANT_IQ3_S>{}); break;
        case QUANT_IQ1_M: f(QTag<QUANT_IQ1_M>{}); break;
        case QUANT_IQ3_XXS: f(QTag<QUANT_IQ3_XXS>{}); break;
        case QUANT_IQ4_NL: f(QTag<QUANT_IQ4_NL>{}); break;
        case QUANT_IQ4_XS: f(QTag<QUANT_IQ4_XS>{}); break;
        default: throw std::runtime_error("Qwen4 GPU: unsupported quant type " + std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// Packed weight rows as FP16, for the tensor-core kernels of a prefill chunk
// ---------------------------------------------------------------------------
//
// MmaRows<Q>::pair returns two consecutive weights of a row as packed halves.

template <Quant Q> struct MmaRows { static constexpr bool supported = false; };

__device__ __forceinline__ uint32_t pack_halves(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    uint32_t bits;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

template <> struct MmaRows<QUANT_F32> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const float* w = reinterpret_cast<const float*>(row) + k;
        return pack_halves(w[0], w[1]);
    }
};

template <> struct MmaRows<QUANT_F16> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        uint32_t bits;
        memcpy(&bits, row + size_t(k) * 2, sizeof(bits));
        return bits;
    }
};

template <> struct MmaRows<QUANT_BF16> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        return pack_halves(load_bf16_u8(row + size_t(k) * 2), load_bf16_u8(row + size_t(k) * 2 + 2));
    }
};

template <> struct MmaRows<QUANT_Q8_0> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 5) * 34;
        const float d = load_half_u8(block);
        const int8_t* q = reinterpret_cast<const int8_t*>(block) + 2 + (k & 31);
        return pack_halves(d * q[0], d * q[1]);
    }
};

template <> struct MmaRows<QUANT_IQ4_NL> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 5) * 18;
        const float d = load_half_u8(block);
        const int j = k & 31;
        const int shift = j < 16 ? 0 : 4;
        const uint8_t* q = block + 2 + (j & 15);
        return pack_halves(d * kIQ4NLValues[(q[0] >> shift) & 15], d * kIQ4NLValues[(q[1] >> shift) & 15]);
    }
};

template <> struct MmaRows<QUANT_IQ4_XS> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 136;
        const float d = load_half_u8(block);
        const uint32_t sh = uint32_t(block[2]) | (uint32_t(block[3]) << 8);
        const int ib = (k & 255) >> 5, j = k & 31;
        const int ls = ((block[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const int shift = j < 16 ? 0 : 4;
        const uint8_t* q = block + 8 + 16 * ib + (j & 15);
        return pack_halves(dl * kIQ4NLValues[(q[0] >> shift) & 15], dl * kIQ4NLValues[(q[1] >> shift) & 15]);
    }
};

template <Quant Q> struct MmaRowsIqLowbit {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * iq_lowbit::block_bytes(Q);
        const int loc = k & 255;
        return pack_halves(iq_lowbit::value<Q>(block, loc), iq_lowbit::value<Q>(block, loc + 1));
    }
};
template <> struct MmaRows<QUANT_IQ2_XXS> : MmaRowsIqLowbit<QUANT_IQ2_XXS> {};
template <> struct MmaRows<QUANT_IQ2_XS> : MmaRowsIqLowbit<QUANT_IQ2_XS> {};
template <> struct MmaRows<QUANT_IQ2_S> : MmaRowsIqLowbit<QUANT_IQ2_S> {};
template <> struct MmaRows<QUANT_IQ3_S> : MmaRowsIqLowbit<QUANT_IQ3_S> {};
template <> struct MmaRows<QUANT_IQ1_M> : MmaRowsIqLowbit<QUANT_IQ1_M> {};

template <> struct MmaRows<QUANT_IQ3_XXS> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 98;
        const float d = load_half_u8(block);
        const int loc = k & 255, ib32 = loc >> 5, l = (loc & 31) >> 3, j = loc & 7;
        const uint8_t* q = block + 2 + 64 + 4 * ib32;
        const uint32_t aux = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
        const uint32_t g = __ldg(kIQ3XXSGrid + block[2 + 8 * ib32 + 2 * l + (j >> 2)]);
        const float w0 = db * static_cast<float>((g >> (8 * (j & 3))) & 0xFFu) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
        const float w1 = db * static_cast<float>((g >> (8 * ((j + 1) & 3))) & 0xFFu) * (((signs >> (j + 1)) & 1u) ? -1.0f : 1.0f);
        return pack_halves(w0, w1);
    }
};

template <> struct MmaRows<QUANT_Q2_K> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 84;
        const float d = load_half_u8(block + 80), dmin = load_half_u8(block + 82);
        const int loc = k & 255, n = loc >> 7, sub = (loc & 127) >> 5, l = loc & 31;
        const uint8_t sc = block[8 * n + 2 * sub + (l >> 4)];
        const float ds = d * static_cast<float>(sc & 15);
        const float dm = dmin * static_cast<float>(sc >> 4);
        const int shift = 2 * sub;
        const int q0 = (block[16 + 32 * n + l] >> shift) & 3;
        const int q1 = (block[16 + 32 * n + l + 1] >> shift) & 3;
        return pack_halves(fmaf(ds, float(q0), -dm), fmaf(ds, float(q1), -dm));
    }
};

template <> struct MmaRows<QUANT_Q3_K> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 110;
        const float d = load_half_u8(block + 108);
        const int loc = k & 255, n = loc >> 7, sub = (loc & 127) >> 5, l = loc & 31;
        const int g = loc >> 5;
        const int sc = q3k_scale_at(block + 96, loc >> 4);
        const float ds = d * static_cast<float>(sc - 32);
        const int shift = 2 * sub;
        const int q0 = ((block[32 + 32 * n + l] >> shift) & 3) - (((block[l] >> g) & 1) ? 0 : 4);
        const int q1 = ((block[32 + 32 * n + l + 1] >> shift) & 3) - (((block[l + 1] >> g) & 1) ? 0 : 4);
        return pack_halves(ds * float(q0), ds * float(q1));
    }
};

// Q4_K rows are unpacked sixteen weights at a time, in unpack16.
template <> struct MmaRows<QUANT_Q4_K> { static constexpr bool supported = true; };

template <> struct MmaRows<QUANT_Q5_K> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 176;
        const uint8_t* scales = block + 4;
        const int group = (k & 255) >> 5, lane = k & 31;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        const float d = load_half_u8(block) * scale;
        const float m = load_half_u8(block + 2) * minimum;
        const uint8_t* low = block + 48 + 32 * (group >> 1) + lane;
        const uint8_t* high = block + 16 + lane;
        const int shift = 4 * (group & 1);
        const int q0 = ((low[0] >> shift) & 15) | (((high[0] >> group) & 1) << 4);
        const int q1 = ((low[1] >> shift) & 15) | (((high[1] >> group) & 1) << 4);
        return pack_halves(d * q0 - m, d * q1 - m);
    }
};

template <> struct MmaRows<QUANT_Q6_K> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 210;
        const int group = (k & 255) >> 5, lane = k & 31;
        const uint8_t* low = block + 64 * (group >> 2) + 32 * (group & 1) + lane;
        const uint8_t* high = block + 128 + 32 * (group >> 2) + lane;
        const int low_shift = 4 * ((group & 3) >> 1), high_shift = 2 * (group & 3);
        const float d = load_half_u8(block + 208) * static_cast<int8_t>(block[192 + 2 * group + (lane >> 4)]);
        const int q0 = ((low[0] >> low_shift) & 15) | (((high[0] >> high_shift) & 3) << 4);
        const int q1 = ((low[1] >> low_shift) & 15) | (((high[1] >> high_shift) & 3) << 4);
        return pack_halves(d * (q0 - 32), d * (q1 - 32));
    }
};

template <Quant Q> constexpr bool mma_rows_supported() { return MmaRows<Q>::supported; }

__global__ void float_to_half_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void float_to_half_vec4_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[idx];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    memcpy(&out.x, &h0, 4);
    memcpy(&out.y, &h1, 4);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

__global__ void float_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void float_to_bf16_vec4_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[idx];
#if QWEN4_DEVICE_SM80
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    memcpy(&out.x, &b0, 4);
    memcpy(&out.y, &b1, 4);
    reinterpret_cast<uint2*>(dst)[idx] = out;
#else
    dst[idx * 4 + 0] = __float2bfloat16_rn(v.x);
    dst[idx * 4 + 1] = __float2bfloat16_rn(v.y);
    dst[idx * 4 + 2] = __float2bfloat16_rn(v.z);
    dst[idx * 4 + 3] = __float2bfloat16_rn(v.w);
#endif
}

static inline void launch_float_to_half(const float* src, __half* dst, size_t n, cudaStream_t s) {
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
        const size_t n4 = n >> 2;
        float_to_half_vec4_kernel<<<(n4 + 255) / 256, 256, 0, s>>>(src, dst, n4);
    } else {
        float_to_half_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
    }
}

static inline void launch_float_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t s) {
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
        const size_t n4 = n >> 2;
        float_to_bf16_vec4_kernel<<<(n4 + 255) / 256, 256, 0, s>>>(src, dst, n4);
    } else {
        float_to_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
    }
}

template <Quant Q>
__global__ void dequant_to_f16_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                      __half* __restrict__ out, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const uint8_t* src = w + size_t(row) * row_bytes;
    __half* dst = out + size_t(row) * K;

    if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = lane; i < K; i += 32) dst[i] = __float2half_rn(wf[i]);
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = lane; i < K; i += 32) dst[i] = wh[i];
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = lane; i < K; i += 32) dst[i] = __float2half_rn(load_bf16_u8(src + size_t(i) * 2));
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 34;
            dst[(b << 5) + lane] = __float2half_rn(load_half_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane])));
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = K >> 5;
        const int lo_idx = 6 + (lane & 15), lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3), hi_shift = lane & 7;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            dst[(b << 5) + lane] = __float2half_rn(load_half_u8(blk) * static_cast<float>((low | (high << 4)) - 16));
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = K >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 18;
            dst[(b << 5) + lane] = __float2half_rn(load_half_u8(blk) * static_cast<float>(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]));
        }
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int nb = K >> 8;
        const int q_off = lane & 15, q_shift = (lane >> 4) << 2;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 136;
            const float d = load_half_u8(blk);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            __half* ob = dst + (b << 8);
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                const uint8_t byte = blk[8 + 16 * ib + q_off];
                ob[(ib << 5) + lane] = __float2half_rn(d * static_cast<float>(ls - 32) * static_cast<float>(kIQ4NLValues[(byte >> q_shift) & 15]));
            }
        }
    } else if constexpr (iq_lowbit::is_type(Q)) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * iq_lowbit::block_bytes(Q);
            float db, w[8];
            iq_lowbit::decode8<Q>(blk, lane, db, w);
            uint32_t* ob = reinterpret_cast<uint32_t*>(dst + (b << 8) + (lane << 3));
            iq_lowbit::store_half2_4(db, w, ob);
            iq_lowbit::store_half2_4(db, w + 4, ob + 2);
        }
    } else if constexpr (Q == QUANT_IQ3_XXS) {
        const int nb = K >> 8;
        const int ib32 = lane >> 2, l = lane & 3;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 98;
            const float d = iq_lowbit::ld_half_aligned2(blk);
            const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
            const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
            const uint32_t qp = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * lane);
            float w[8];
            iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp & 0xFFu)), signs, w);
            iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp >> 8)), signs >> 4, w + 4);
            uint32_t* ob = reinterpret_cast<uint32_t*>(dst + (b << 8) + (lane << 3));
            iq_lowbit::store_half2_4(db, w, ob);
            iq_lowbit::store_half2_4(db, w + 4, ob + 2);
        }
    } else if constexpr (Q == QUANT_Q2_K) {
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 84;
            const float d = load_half_u8(blk + 80), dmin = load_half_u8(blk + 82);
            __half* ob = dst + (b << 8);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[16 + 32 * n + lane];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint8_t sc = blk[8 * n + 2 * sub + half_lane];
                    const int q = (qbyte >> (2 * sub)) & 3;
                    ob[n * 128 + sub * 32 + lane] = __float2half_rn(
                        fmaf(d * static_cast<float>(sc & 15), static_cast<float>(q),
                             -dmin * static_cast<float>(sc >> 4)));
                }
            }
        }
    } else if constexpr (Q == QUANT_Q3_K) {
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 110;
            const float d = load_half_u8(blk + 108);
            const uint8_t hm = blk[lane];
            const uint8_t* scales = blk + 96;
            __half* ob = dst + (b << 8);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[32 + 32 * n + lane];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int g = n * 4 + sub;
                    const int sc = q3k_scale_at(scales, 2 * g + half_lane);
                    const int q2 = (qbyte >> (2 * sub)) & 3;
                    const int hbit = (hm >> g) & 1;
                    ob[(g << 5) + lane] = __float2half_rn(d * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4)));
                }
            }
        }
    } else if constexpr (Q == QUANT_Q4_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 144;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + 16;
            __half* ob = dst + (b << 8);
            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));
            uint8_t q01 = qs[lane], q23 = qs[32 + lane], q45 = qs[64 + lane], q67 = qs[96 + lane];
            ob[lane]       = __float2half_rn(fmaf(s0, float(q01 & 15), -m0));
            ob[32  + lane] = __float2half_rn(fmaf(s1, float(q01 >> 4), -m1));
            ob[64  + lane] = __float2half_rn(fmaf(s2, float(q23 & 15), -m2));
            ob[96  + lane] = __float2half_rn(fmaf(s3, float(q23 >> 4), -m3));
            ob[128 + lane] = __float2half_rn(fmaf(s4, float(q45 & 15), -m4));
            ob[160 + lane] = __float2half_rn(fmaf(s5, float(q45 >> 4), -m5));
            ob[192 + lane] = __float2half_rn(fmaf(s6, float(q67 & 15), -m6));
            ob[224 + lane] = __float2half_rn(fmaf(s7, float(q67 >> 4), -m7));
        }
    } else if constexpr (Q == QUANT_Q5_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 176;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t hm = blk[16 + lane];
            const uint8_t* qs = blk + 48;
            __half* ob = dst + (b << 8);
            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));
            uint8_t q01 = qs[lane], q23 = qs[32 + lane], q45 = qs[64 + lane], q67 = qs[96 + lane];
            ob[lane]       = __float2half_rn(fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        -m0));
            ob[32  + lane] = __float2half_rn(fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1));
            ob[64  + lane] = __float2half_rn(fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2));
            ob[96  + lane] = __float2half_rn(fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3));
            ob[128 + lane] = __float2half_rn(fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4));
            ob[160 + lane] = __float2half_rn(fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5));
            ob[192 + lane] = __float2half_rn(fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6));
            ob[224 + lane] = __float2half_rn(fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7));
        }
    } else {
        static_assert(Q == QUANT_Q6_K);
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = load_half_u8(blk + 208);
            __half* ob = dst + (b << 8);
            const uint8_t l0 = ql[lane], l1 = ql[32 + lane], h0 = qh[lane];
            const uint8_t l2 = ql[64 + lane], l3 = ql[96 + lane], h1 = qh[32 + lane];
            ob[lane]       = __float2half_rn(d * float(sc[0  + half_lane] * (((l0 & 15) | (((h0 >> 0) & 3) << 4)) - 32)));
            ob[32  + lane] = __float2half_rn(d * float(sc[2  + half_lane] * (((l1 & 15) | (((h0 >> 2) & 3) << 4)) - 32)));
            ob[64  + lane] = __float2half_rn(d * float(sc[4  + half_lane] * (((l0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32)));
            ob[96  + lane] = __float2half_rn(d * float(sc[6  + half_lane] * (((l1 >> 4) | (((h0 >> 6) & 3) << 4)) - 32)));
            ob[128 + lane] = __float2half_rn(d * float(sc[8  + half_lane] * (((l2 & 15) | (((h1 >> 0) & 3) << 4)) - 32)));
            ob[160 + lane] = __float2half_rn(d * float(sc[10 + half_lane] * (((l3 & 15) | (((h1 >> 2) & 3) << 4)) - 32)));
            ob[192 + lane] = __float2half_rn(d * float(sc[12 + half_lane] * (((l2 >> 4) | (((h1 >> 4) & 3) << 4)) - 32)));
            ob[224 + lane] = __float2half_rn(d * float(sc[14 + half_lane] * (((l3 >> 4) | (((h1 >> 6) & 3) << 4)) - 32)));
        }
    }
}


// mid[bucket][row] = silu(gate[row] . x) * (up[row] . x) for every token routed to the expert.
// ---------------------------------------------------------------------------
// Utility & Embedding kernels
// ---------------------------------------------------------------------------

__global__ void inc_pos_kernel(int* __restrict__ d_pos) {
    *d_pos += 1;
}

template <Quant Q>
__global__ void embed_broadcast_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                                       const int* __restrict__ tokens, float* __restrict__ residual,
                                       int width, int streams, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tok = tokens[m];
    const uint8_t* src = table + size_t(tok) * row_bytes;
    float* dst_base = residual + size_t(m) * streams * width;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = tid; i < width; i += blockDim.x) {
            float v = wf[i];
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = tid; i < width; i += blockDim.x) {
            float v = __half2float(wh[i]);
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = tid; i < width; i += blockDim.x) {
            float v = load_bf16_u8(src + size_t(i) * 2);
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = width >> 5;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 34;
            float v = load_half_u8(blk) * float(static_cast<int8_t>(blk[2 + lane]));
            const int i = (b << 5) + lane;
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = width >> 5;
        const int lo_idx = 6 + (lane & 15), lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3), hi_shift = lane & 7;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            float v = load_half_u8(blk) * float((low | (high << 4)) - 16);
            const int i = (b << 5) + lane;
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = width >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 18;
            float v = load_half_u8(blk) * float(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]);
            const int i = (b << 5) + lane;
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int nb = width >> 8;
        const int q_off = lane & 15, q_shift = (lane >> 4) << 2;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 136;
            const float d = load_half_u8(blk);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
                const uint8_t byte = blk[8 + 16 * ib + q_off];
                const float v = d * static_cast<float>(ls - 32) * static_cast<float>(kIQ4NLValues[(byte >> q_shift) & 15]);
                const int i = (b << 8) + (ib << 5) + lane;
                for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
            }
        }
    } else if constexpr (iq_lowbit::is_type(Q)) {
        const int nb = width >> 8;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * iq_lowbit::block_bytes(Q);
            float db, w[8];
            iq_lowbit::decode8<Q>(blk, lane, db, w);
            const int base = (b << 8) + (lane << 3);
            for (int st = 0; st < streams; ++st) {
                float4* ob = reinterpret_cast<float4*>(dst_base + st * width + base);
                ob[0] = make_float4(db * w[0], db * w[1], db * w[2], db * w[3]);
                ob[1] = make_float4(db * w[4], db * w[5], db * w[6], db * w[7]);
            }
        }
    } else if constexpr (Q == QUANT_IQ3_XXS) {
        const int nb = width >> 8;
        const int l = lane >> 3, j = lane & 7;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 98;
            const float d = load_half_u8(blk);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* q = blk + 2 + 64 + 4 * ib32;
                const uint32_t aux = uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
                const uint32_t g = __ldg(kIQ3XXSGrid + blk[2 + 8 * ib32 + 2 * l + (j >> 2)]);
                const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
                const float v = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                const int i = (b << 8) + (ib32 << 5) + lane;
                for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
            }
        }
    } else if constexpr (Q == QUANT_Q2_K) {
        const int nb = width >> 8;
        const int half_lane = lane >> 4;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 84;
            const float d = load_half_u8(blk + 80), dmin = load_half_u8(blk + 82);
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[16 + 32 * n + lane];
                for (int sub = 0; sub < 4; ++sub) {
                    const uint8_t sc = blk[8 * n + 2 * sub + half_lane];
                    const int q = (qbyte >> (2 * sub)) & 3;
                    const float v = fmaf(d * static_cast<float>(sc & 15), static_cast<float>(q),
                                         -dmin * static_cast<float>(sc >> 4));
                    const int i = (b << 8) + n * 128 + sub * 32 + lane;
                    for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
                }
            }
        }
    } else if constexpr (Q == QUANT_Q3_K) {
        const int nb = width >> 8;
        const int half_lane = lane >> 4;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 110;
            const float d = load_half_u8(blk + 108);
            const uint8_t hm = blk[lane];
            const uint8_t* scales = blk + 96;
            for (int n = 0; n < 2; ++n) {
                const uint8_t qbyte = blk[32 + 32 * n + lane];
                for (int sub = 0; sub < 4; ++sub) {
                    const int g = n * 4 + sub;
                    const int sc = q3k_scale_at(scales, 2 * g + half_lane);
                    const int q2 = (qbyte >> (2 * sub)) & 3;
                    const int hbit = (hm >> g) & 1;
                    const float v = d * static_cast<float>(sc - 32) * static_cast<float>(q2 - (hbit ? 0 : 4));
                    const int i = (b << 8) + (g << 5) + lane;
                    for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
                }
            }
        }
    } else if constexpr (Q == QUANT_Q4_K || Q == QUANT_Q5_K) {
        constexpr int bb = (Q == QUANT_Q4_K) ? 144 : 176;
        constexpr int qoff = (Q == QUANT_Q4_K) ? 16 : 48;
        const int nb = width >> 8;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * bb;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + qoff;
            const uint8_t hm = (Q == QUANT_Q5_K) ? blk[16 + lane] : 0;
            for (int g = 0; g < 8; ++g) {
                int s = (g < 4) ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
                int mn = (g < 4) ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
                int q = (qs[32 * (g >> 1) + lane] >> (4 * (g & 1))) & 15;
                if constexpr (Q == QUANT_Q5_K) q |= ((hm >> g) & 1) << 4;
                float v = d * float(s) * float(q) - dmin * float(mn);
                const int i = (b << 8) + (g << 5) + lane;
                for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
            }
        }
    } else {
        static_assert(Q == QUANT_Q6_K);
        const int nb = width >> 8;
        const int half_lane = lane >> 4;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = load_half_u8(blk + 208);
            for (int g = 0; g < 8; ++g) {
                int packed = ql[64 * (g >> 2) + 32 * (g & 1) + lane];
                int low = (packed >> (4 * ((g & 3) >> 1))) & 15;
                int high = (qh[32 * (g >> 2) + lane] >> (2 * (g & 3))) & 3;
                float v = d * float(sc[2 * g + half_lane]) * float((low | (high << 4)) - 32);
                const int i = (b << 8) + (g << 5) + lane;
                for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hyper-Connection Mixer & Residual Combine kernels
// ---------------------------------------------------------------------------

// With block_out, first adds the output of the block before this mixer to the residual:
// residual[stream] += scatter[stream] * block_out. A decode step runs about a thousand small
// kernels, each costing a few microseconds whatever it does, so the mixers fold steps together.
__device__ __forceinline__ void hc_quant_group8_store(const float4& r, int idx,
                                                      int8_t* __restrict__ q_out,
                                                      __half2* __restrict__ ds_out, size_t base) {
    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qx = __float2int_rn(r.x * id);
    const int qy = __float2int_rn(r.y * id);
    const int qz = __float2int_rn(r.z * id);
    const int qw = __float2int_rn(r.w * id);
    int qsum = qx + qy + qz + qw;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
    const uint32_t packed = uint32_t(uint8_t(int8_t(qx)))
                          | (uint32_t(uint8_t(int8_t(qy))) << 8)
                          | (uint32_t(uint8_t(int8_t(qz))) << 16)
                          | (uint32_t(uint8_t(int8_t(qw))) << 24);
    reinterpret_cast<uint32_t*>(q_out + base)[idx] = packed;
    if ((threadIdx.x & 7) == 0) {
        ds_out[(base >> 5) + (idx >> 3)] = __floats2half2_rn(d, d * float(qsum));
    }
}

__global__ void hc_rmsnorm_kernel(float* __restrict__ residual, const float* __restrict__ gamma,
                                  float* __restrict__ normalized, int width, int streams, float eps,
                                  const float* __restrict__ block_out, const float* __restrict__ scatter,
                                  int norm_16_mode = 0, int8_t* __restrict__ q_out = nullptr,
                                  __half2* __restrict__ ds_out = nullptr) {
    const int m = blockIdx.y;
    const int st = blockIdx.x;
    const size_t base = (size_t(m) * streams + st) * width;
    float* x = residual + base;
    const float* g = gamma + size_t(st) * width;
    float* y = normalized + base;

    // Fast single-pass float4 path for width == 2048 (8 floats = 2 float4s per thread -> keeps residual in registers!).
    if (width == 2048 && blockDim.x == 256) {
        const int idx0 = threadIdx.x;
        const int idx1 = threadIdx.x + 256;
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4 v0 = x4[idx0];
        float4 v1 = x4[idx1];
        if (block_out) {
            const float w = scatter[m * streams + st];
            const float4* o4 = reinterpret_cast<const float4*>(block_out + size_t(m) * width);
            const float4 o0 = o4[idx0];
            const float4 o1 = o4[idx1];
            v0.x = fmaf(w, o0.x, v0.x); v0.y = fmaf(w, o0.y, v0.y); v0.z = fmaf(w, o0.z, v0.z); v0.w = fmaf(w, o0.w, v0.w);
            v1.x = fmaf(w, o1.x, v1.x); v1.y = fmaf(w, o1.y, v1.y); v1.z = fmaf(w, o1.z, v1.z); v1.w = fmaf(w, o1.w, v1.w);
            x4[idx0] = v0;
            x4[idx1] = v1;
        }
        float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                 + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        sq = warp_reduce_sum(sq);
        __shared__ float smem[8];
        if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
        __syncthreads();
        float total = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
        total = warp_reduce_sum(total);
        __shared__ float inv_rms;
        if (threadIdx.x == 0) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float s = inv_rms;
        const float4 gm0 = g4[idx0];
        const float4 gm1 = g4[idx1];
        const float4 r0 = make_float4(v0.x * s * gm0.x, v0.y * s * gm0.y, v0.z * s * gm0.z, v0.w * s * gm0.w);
        const float4 r1 = make_float4(v1.x * s * gm1.x, v1.y * s * gm1.y, v1.z * s * gm1.z, v1.w * s * gm1.w);
        if (norm_16_mode == 0) {
            float4* y4 = reinterpret_cast<float4*>(y);
            y4[idx0] = r0;
            y4[idx1] = r1;
            if (q_out && ds_out) {
                hc_quant_group8_store(r0, idx0, q_out, ds_out, base);
                hc_quant_group8_store(r1, idx1, q_out, ds_out, base);
            }
        } else if (norm_16_mode == 1) {
            uint2* yh = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(normalized) + base);
            const __half2 h00 = __floats2half2_rn(r0.x, r0.y), h01 = __floats2half2_rn(r0.z, r0.w);
            const __half2 h10 = __floats2half2_rn(r1.x, r1.y), h11 = __floats2half2_rn(r1.z, r1.w);
            uint2 u0, u1;
            memcpy(&u0.x, &h00, 4); memcpy(&u0.y, &h01, 4);
            memcpy(&u1.x, &h10, 4); memcpy(&u1.y, &h11, 4);
            yh[idx0] = u0;
            yh[idx1] = u1;
        } else {
#if QWEN4_DEVICE_SM80
            uint2* yb = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(normalized) + base);
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(r0.x, r0.y), b01 = __floats2bfloat162_rn(r0.z, r0.w);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(r1.x, r1.y), b11 = __floats2bfloat162_rn(r1.z, r1.w);
            uint2 u0, u1;
            memcpy(&u0.x, &b00, 4); memcpy(&u0.y, &b01, 4);
            memcpy(&u1.x, &b10, 4); memcpy(&u1.y, &b11, 4);
            yb[idx0] = u0;
            yb[idx1] = u1;
#endif
        }
        return;
    }

    float sq = 0.0f;
    if (block_out) {
        const float weight = scatter[m * streams + st];
        const float* out = block_out + size_t(m) * width;
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const float v = fmaf(weight, out[i], x[i]);
            x[i] = v;
            sq = fmaf(v, v, sq);
        }
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            float v = x[i];
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x < (blockDim.x >> 5)) total = smem[threadIdx.x];
    total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(total / float(width) + eps);
    __syncthreads();
    const float s = inv_rms;
    if (norm_16_mode == 0) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) y[i] = x[i] * s * g[i];
    } else if (norm_16_mode == 1) {
        __half* yh = reinterpret_cast<__half*>(normalized) + base;
        for (int i = threadIdx.x; i < width; i += blockDim.x) yh[i] = __float2half_rn(x[i] * s * g[i]);
    } else {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(normalized) + base;
        for (int i = threadIdx.x; i < width; i += blockDim.x) yb[i] = __float2bfloat16_rn(x[i] * s * g[i]);
    }
}

__global__ void hc_low_act_kernel(float* __restrict__ down_out, float* __restrict__ low_out,
                                  float* __restrict__ scatter_out, int rank, int streams,
                                  int down_stride, bool has_scatter_in_down, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * down_stride;
    if (idx >= total) return;
    const int m = idx / down_stride;
    const int c = idx % down_stride;
    const float mean = 1.0f / float(streams);
    float v = down_out[idx];
    if (c < rank) {
        v *= mean;
        v *= d_sigmoid(v);
        low_out[m * rank + c] = v;
    } else if (has_scatter_in_down && c < rank + streams) {
        scatter_out[m * streams + (c - rank)] = 2.0f * d_sigmoid(v * mean);
    }
}

__global__ void hc_scatter_act_kernel(float* __restrict__ scatter, int streams, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * streams) return;
    const float mean = 1.0f / float(streams);
    scatter[idx] = 2.0f * d_sigmoid(scatter[idx] * mean);
}

__global__ void hc_reduce_streams_kernel(const float* __restrict__ normalized, const float* __restrict__ gate,
                                         float* __restrict__ hidden, int width, int streams, int M) {
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= M * w4) return;
        const int m = idx / w4;
        const int i = idx - m * w4;
        const float mean = 1.0f / float(streams);
        const float4* n4 = reinterpret_cast<const float4*>(normalized) + size_t(m) * streams * w4 + i;
        const float4* g4 = reinterpret_cast<const float4*>(gate) + size_t(m) * streams * w4 + i;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int st = 0; st < streams; ++st) {
            const float4 nv = n4[size_t(st) * w4];
            const float4 gv = g4[size_t(st) * w4];
            sum.x = fmaf(nv.x, d_sigmoid(gv.x), sum.x);
            sum.y = fmaf(nv.y, d_sigmoid(gv.y), sum.y);
            sum.z = fmaf(nv.z, d_sigmoid(gv.z), sum.z);
            sum.w = fmaf(nv.w, d_sigmoid(gv.w), sum.w);
        }
        reinterpret_cast<float4*>(hidden)[idx] = make_float4(sum.x * mean, sum.y * mean, sum.z * mean, sum.w * mean);
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * width) return;
    const int m = idx / width;
    const int i = idx % width;
    const float mean = 1.0f / float(streams);
    const size_t base = size_t(m) * streams * width;
    float sum = 0.0f;
    for (int st = 0; st < streams; ++st) {
        const size_t off = base + size_t(st) * width + i;
        sum = fmaf(normalized[off], d_sigmoid(gate[off]), sum);
    }
    hidden[idx] = sum * mean;
}

template <int Mode>
__device__ __forceinline__ float4 load_vec4_16(const void* base, size_t idx4) {
    const uint2 u = reinterpret_cast<const uint2*>(base)[idx4];
    if constexpr (Mode == 1) {
        __half2 h0, h1;
        memcpy(&h0, &u.x, 4);
        memcpy(&h1, &u.y, 4);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
#if QWEN4_DEVICE_SM80
        __nv_bfloat162 b0, b1;
        memcpy(&b0, &u.x, 4);
        memcpy(&b1, &u.y, 4);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
    }
}

// Vectorized 16-bit (FP16/BF16) stream reduction: halves DRAM traffic on d_norm and d_gate.
template <int NormMode, int GateMode>
__global__ void hc_reduce_streams_16_kernel(const void* __restrict__ norm_16,
                                            const void* __restrict__ gate_16,
                                            float* __restrict__ hidden,
                                            int width, int streams, int M) {
    const int w4 = width >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * w4) return;
    const int m = idx / w4;
    const int i = idx - m * w4;
    const float mean = 1.0f / float(streams);
    const size_t base4 = size_t(m) * streams * w4 + i;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int st = 0; st < streams; ++st) {
        const size_t off4 = base4 + size_t(st) * w4;
        const float4 nv = load_vec4_16<NormMode>(norm_16, off4);
        const float4 gv = load_vec4_16<GateMode>(gate_16, off4);
        sum.x = fmaf(nv.x, d_sigmoid(gv.x), sum.x);
        sum.y = fmaf(nv.y, d_sigmoid(gv.y), sum.y);
        sum.z = fmaf(nv.z, d_sigmoid(gv.z), sum.z);
        sum.w = fmaf(nv.w, d_sigmoid(gv.w), sum.w);
    }
    reinterpret_cast<float4*>(hidden)[idx] = make_float4(sum.x * mean, sum.y * mean, sum.z * mean, sum.w * mean);
}

__global__ void hc_combine_kernel(float* __restrict__ residual, const float* __restrict__ block_out,
                                  const float* __restrict__ scatter, int width, int streams, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * streams * width;
    if (idx >= total) return;
    const int m = idx / (streams * width);
    const int rem = idx % (streams * width);
    const int st = rem / width;
    const int i = rem % width;
    residual[idx] += scatter[m * streams + st] * block_out[m * width + i];
}

// The mixer's low-rank projection of up to NT tokens with its activations applied:
// rows below `rank` feed the gate projection, the rest weigh the block output per stream.
template <Quant Q, int NT>
__global__ void hc_down_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ x,
                               float* __restrict__ low, float* __restrict__ scatter,
                               int K, int M, int rank, int streams) {
    const int row = blockIdx.x;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_quant_rows<Q, NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        const int m = threadIdx.x;
        float v = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) v += sm[i][m];
        const float mean = 1.0f / float(streams);
        if (row < rank) {
            v *= mean;
            low[m * rank + row] = v * d_sigmoid(v);
        } else {
            scatter[m * streams + (row - rank)] = 2.0f * d_sigmoid(v * mean);
        }
    }
}

// The mixer's gate projection and the gated mean over streams: one warp per hidden channel.
template <Quant Q, int NT>
__global__ void hc_up_reduce_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ low,
                                    const float* __restrict__ normalized, float* __restrict__ hidden,
                                    int K, int width, int streams, int M) {
    const int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= width) return;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = low + size_t(min(t, M - 1)) * K;
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
    for (int st = 0; st < streams; ++st) {
        float gate[NT];
        dot_quant_rows<Q, NT>(w + (size_t(st) * width + i) * row_bytes, xs, K, threadIdx.x, 0, 1, gate);
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < M) sum[t] = fmaf(normalized[(size_t(t) * streams + st) * width + i], d_sigmoid(gate[t]), sum[t]);
            }
        }
    }
    if (threadIdx.x == 0) {
        const float mean = 1.0f / float(streams);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < M) hidden[size_t(t) * width + i] = sum[t] * mean;
        }
    }
}

// Fast shared-low BF16 hc_up_reduce for M in [2..8], K == 256 (zero pointer-array reg pressure!).
template <int NT>
__global__ void hc_up_reduce_bf16_256_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                             const float* __restrict__ low,
                                             const float* __restrict__ normalized, float* __restrict__ hidden,
                                             int width, int streams) {
    __shared__ float4 s_low[NT][64];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int n_vec4 = NT * 64;
    const float4* low4 = reinterpret_cast<const float4*>(low);
    for (int idx = tid; idx < n_vec4; idx += 128) {
        s_low[idx >> 6][idx & 63] = low4[idx];
    }
    __syncthreads();

    const int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= width) return;
    const int lane = threadIdx.x;
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    for (int st = 0; st < streams; ++st) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w + (size_t(st) * width + i) * row_bytes);
        const uint2 wraw0 = *reinterpret_cast<const uint2*>(wr + lane * 4);
        const uint2 wraw1 = *reinterpret_cast<const uint2*>(wr + 128 + lane * 4);
        const float w00 = __uint_as_float((wraw0.x & 0xFFFFu) << 16);
        const float w01 = __uint_as_float(wraw0.x & 0xFFFF0000u);
        const float w02 = __uint_as_float((wraw0.y & 0xFFFFu) << 16);
        const float w03 = __uint_as_float(wraw0.y & 0xFFFF0000u);
        const float w10 = __uint_as_float((wraw1.x & 0xFFFFu) << 16);
        const float w11 = __uint_as_float(wraw1.x & 0xFFFF0000u);
        const float w12 = __uint_as_float((wraw1.y & 0xFFFFu) << 16);
        const float w13 = __uint_as_float(wraw1.y & 0xFFFF0000u);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 x0 = s_low[t][lane];
            const float4 x1 = s_low[t][32 + lane];
            float g = fmaf(w03, x0.w, fmaf(w02, x0.z, fmaf(w01, x0.y, w00 * x0.x)));
            g = fmaf(w13, x1.w, fmaf(w12, x1.z, fmaf(w11, x1.y, fmaf(w10, x1.x, g))));
            g = warp_reduce_sum(g);
            if (lane == 0) {
                sum[t] = fmaf(normalized[(size_t(t) * streams + st) * width + i], d_sigmoid(g), sum[t]);
            }
        }
    }
    if (lane == 0) {
        const float mean = 1.0f / float(streams);
        #pragma unroll
        for (int t = 0; t < NT; ++t) hidden[size_t(t) * width + i] = sum[t] * mean;
    }
}

// Q8_0 x Q8_1 __dp4a variants of hc_down and hc_up_reduce for M in [2..8].
template <int NT>
__global__ void hc_down_q8_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                  const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                  float* __restrict__ low, float* __restrict__ scatter,
                                  int K, int rank, int streams) {
    const int row = blockIdx.x;
    float partial[NT];
    dot_q8_0_q8_1_rows<NT>(w + size_t(row) * row_bytes, xq, xds, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < NT) {
        const int m = threadIdx.x;
        float v = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) v += sm[i][m];
        const float mean = 1.0f / float(streams);
        if (row < rank) {
            v *= mean;
            low[m * rank + row] = v * d_sigmoid(v);
        } else {
            scatter[m * streams + (row - rank)] = 2.0f * d_sigmoid(v * mean);
        }
    }
}

template <int NT>
__global__ void hc_up_reduce_q8_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                       const int8_t* __restrict__ low_q, const __half2* __restrict__ low_ds,
                                       const float* __restrict__ normalized, float* __restrict__ hidden,
                                       int K, int width, int streams) {
    const int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= width) return;
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
    for (int st = 0; st < streams; ++st) {
        float gate[NT];
        dot_q8_0_q8_1_rows<NT>(w + (size_t(st) * width + i) * row_bytes, low_q, low_ds, K, threadIdx.x, 0, 1, gate);
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                sum[t] = fmaf(normalized[(size_t(t) * streams + st) * width + i], d_sigmoid(gate[t]), sum[t]);
            }
        }
    }
    if (threadIdx.x == 0) {
        const float mean = 1.0f / float(streams);
        #pragma unroll
        for (int t = 0; t < NT; ++t) hidden[size_t(t) * width + i] = sum[t] * mean;
    }
}

// Bit-exact Q8_0 hc_up_reduce for rank == 256: quantizes d_low into SMEM on entry (eliminates quantize(d_low)),
// pins all 8 blocks of d_low in registers across all streams, and runs exact dot_q8_0_q8_1_rows arithmetic.
template <int NT>
__global__ void hc_up_reduce_q8_smem_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                            const float* __restrict__ d_low,
                                            const float* __restrict__ normalized, float* __restrict__ hidden,
                                            int width, int streams) {
    __shared__ int2 s_low_q_v[NT][32];
    __shared__ __half2 s_low_ds[NT][8];
    int8_t* s_low_q = reinterpret_cast<int8_t*>(&s_low_q_v[0][0]);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    for (int b = warp; b < NT * 8; b += nwarps) {
        const float v = d_low[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        s_low_q[b * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_low_ds[b >> 3][b & 7] = __floats2half2_rn(d, 0.0f);
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.y + warp;
    if (i >= width) return;
    const int side = lane >> 2;
    const int at = (lane & 3) * 8;
    int2 xv[NT];
    float dx[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        xv[t] = s_low_q_v[t][lane];
        dx[t] = __low2float(s_low_ds[t][side]);
    }
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
    for (int st = 0; st < streams; ++st) {
        const uint8_t* blk = w + (size_t(st) * width + i) * row_bytes + size_t(side) * 34;
        const float dw = load_half_u8(blk);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk + 2 + at);
        const int w0 = static_cast<int>(qp[0]) | (static_cast<int>(qp[1]) << 16);
        const int w1 = static_cast<int>(qp[2]) | (static_cast<int>(qp[3]) << 16);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int acc = __dp4a(w0, xv[t].x, 0);
            acc = __dp4a(w1, xv[t].y, acc);
            const float g = warp_reduce_sum(fmaf(dw * dx[t], static_cast<float>(acc), 0.0f));
            if (lane == 0) {
                sum[t] = fmaf(normalized[(size_t(t) * streams + st) * width + i], d_sigmoid(g), sum[t]);
            }
        }
    }
    if (lane == 0) {
        const float mean = 1.0f / float(streams);
        #pragma unroll
        for (int t = 0; t < NT; ++t) hidden[size_t(t) * width + i] = sum[t] * mean;
    }
}

template <int NT, int NW>
__global__ void hc_up_reduce_q8_fused_hidden_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                    const float* __restrict__ d_low,
                                                    const float* __restrict__ normalized, float* __restrict__ hidden,
                                                    int8_t* __restrict__ h_q8, __half2* __restrict__ h_ds,
                                                    int width, int streams) {
    static_assert(32 % NW == 0);
    constexpr int RPP = 32 / NW;
    __shared__ int2 s_low_q_v[NT][32];
    __shared__ __half2 s_low_ds[NT][8];
    __shared__ float s_h[NT][32];
    int8_t* s_low_q = reinterpret_cast<int8_t*>(&s_low_q_v[0][0]);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    for (int b = warp; b < NT * 8; b += NW) {
        const float v = d_low[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        s_low_q[b * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_low_ds[b >> 3][b & 7] = __floats2half2_rn(d, 0.0f);
    }
    __syncthreads();
    const int blk_base = blockIdx.x * 32;
    const int side = lane >> 2;
    const int at = (lane & 3) * 8;
    int2 xv[NT];
    float dx[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        xv[t] = s_low_q_v[t][lane];
        dx[t] = __low2float(s_low_ds[t][side]);
    }
    float sum[RPP][NT];
    #pragma unroll
    for (int r = 0; r < RPP; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) sum[r][t] = 0.0f;
    for (int st = 0; st < streams; ++st) {
        #pragma unroll
        for (int r = 0; r < RPP; ++r) {
            const int loc = warp * RPP + r;
            const int i = blk_base + loc;
            const uint8_t* blk = w + (size_t(st) * width + i) * row_bytes + size_t(side) * 34;
            const float dw = load_half_u8(blk);
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk + 2 + at);
            const int w0 = static_cast<int>(qp[0]) | (static_cast<int>(qp[1]) << 16);
            const int w1 = static_cast<int>(qp[2]) | (static_cast<int>(qp[3]) << 16);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int acc = __dp4a(w0, xv[t].x, 0);
                acc = __dp4a(w1, xv[t].y, acc);
                const float g = warp_reduce_sum(fmaf(dw * dx[t], static_cast<float>(acc), 0.0f));
                if (lane == 0) {
                    sum[r][t] = fmaf(normalized[(size_t(t) * streams + st) * width + i], d_sigmoid(g), sum[r][t]);
                }
            }
        }
    }
    if (lane == 0) {
        const float mean = 1.0f / float(streams);
        #pragma unroll
        for (int r = 0; r < RPP; ++r) {
            const int loc = warp * RPP + r;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float val = sum[r][t] * mean;
                s_h[t][loc] = val;
                hidden[size_t(t) * width + blk_base + loc] = val;
            }
        }
    }
    __syncthreads();
    if (warp < NT) {
        const int t = warp;
        const float v = s_h[t][lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        h_q8[size_t(t) * width + blk_base + lane] = static_cast<int8_t>(q);
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) h_ds[size_t(t) * (width >> 5) + blockIdx.x] = __floats2half2_rn(d, d * float(qsum));
    }
}

// Calls f with the smallest supported token count that holds M, as a compile-time constant.
template <typename F>
void with_token_count(int M, F&& f) {
    if (M <= 1) f(std::integral_constant<int, 1>{});
    else if (M == 2) f(std::integral_constant<int, 2>{});
    else if (M == 3) f(std::integral_constant<int, 3>{});
    else if (M == 4) f(std::integral_constant<int, 4>{});
    else if (M <= 6) f(std::integral_constant<int, 6>{});
    else f(std::integral_constant<int, 8>{});
}

template <typename F>
void with_exact_token_count_2_8(int M, F&& f) {
    switch (M) {
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}

// ---------------------------------------------------------------------------
// PLE kernels (100% GPU-resident state + hash + gather + dilated causal conv)
// ---------------------------------------------------------------------------

__global__ void ple_init_prev_kernel(int64_t* __restrict__ ple_prev, int count, int64_t eos) {
    const int i = threadIdx.x;
    if (i < count) ple_prev[i] = eos;
}

__global__ void ple_hash_update_kernel(const int* __restrict__ tokens, int M,
                                       int64_t* __restrict__ ple_prev,
                                       const int64_t* __restrict__ mults,
                                       const int64_t* __restrict__ offsets,
                                       const int64_t* __restrict__ vocabs,
                                       int64_t* __restrict__ out_indices,
                                       int dilation, int heads_per_ngram, int n_heads, int64_t eos,
                                       int64_t* __restrict__ after_each = nullptr) {
    if (threadIdx.x != 0) return;
    for (int m = 0; m < M; ++m) {
        const int tok = tokens[m];
        uint64_t mixed = static_cast<uint64_t>(tok) * static_cast<uint64_t>(mults[0]);
        bool cut = false;
        int64_t* idx_m = out_indices + size_t(m) * n_heads;
        for (int back = 1; back < dilation; ++back) {
            int64_t prev = ple_prev[back - 1];
            cut = cut || (prev == eos);
            mixed ^= static_cast<uint64_t>(cut ? eos : prev) * static_cast<uint64_t>(mults[back]);
            for (int g = 0; g < heads_per_ngram; ++g) {
                const int h = (back - 1) * heads_per_ngram + g;
                idx_m[h] = offsets[h] + static_cast<int64_t>(mixed % static_cast<uint64_t>(vocabs[h]));
            }
        }
        for (int k = dilation - 2; k > 0; --k) ple_prev[k] = ple_prev[k - 1];
        if (dilation > 1) ple_prev[0] = static_cast<int64_t>(tok);
        if (after_each && m + 1 < M) {
            const int prev_len = (dilation > 1) ? (dilation - 1) : 1;
            int64_t* dst = after_each + size_t(m) * prev_len;
            for (int k = 0; k < dilation - 1; ++k) dst[k] = ple_prev[k];
        }
    }
}

template <Quant Q>
__global__ void ple_gather_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                                  const int64_t* __restrict__ indices, float* __restrict__ out,
                                  int head_dim, int n_heads, int width, float table_scale) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= n_heads) return;
    const int64_t row_idx = indices[size_t(m) * n_heads + h];
    const uint8_t* src = table + size_t(row_idx) * row_bytes;
    float* dst = out + size_t(m) * width + size_t(h) * head_dim;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    if constexpr (Q == QUANT_Q5_0) {
        const int nb = head_dim >> 5;
        const int lo_idx = 6 + (lane & 15), lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3), hi_shift = lane & 7;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            dst[(b << 5) + lane] = load_half_u8(blk) * float((low | (high << 4)) - 16) * table_scale;
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = head_dim >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 18;
            dst[(b << 5) + lane] = load_half_u8(blk) * float(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]) * table_scale;
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = head_dim >> 5;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 34;
            dst[(b << 5) + lane] = load_half_u8(blk) * float(static_cast<int8_t>(blk[2 + lane])) * table_scale;
        }
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = __half2float(wh[i]) * table_scale;
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = load_bf16_u8(src + size_t(i) * 2) * table_scale;
    } else if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = wf[i] * table_scale;
    }
}

__global__ void ple_hash_chunk_parallel_kernel(const int* __restrict__ tokens, int M,
                                               const int64_t* __restrict__ ple_prev,
                                               const int64_t* __restrict__ mults,
                                               const int64_t* __restrict__ offsets,
                                               const int64_t* __restrict__ vocabs,
                                               int64_t* __restrict__ out_indices,
                                               int dilation, int heads_per_ngram, int n_heads, int64_t eos) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    ple_chunk_hash(tokens, m, ple_prev, mults, offsets, vocabs, dilation, heads_per_ngram, eos,
                   out_indices + size_t(m) * n_heads);
}

__global__ void ple_advance_prev_kernel(const int* __restrict__ tokens, int M,
                                        int64_t* __restrict__ ple_prev, int dilation,
                                        int64_t* __restrict__ saved_prev) {
    if (threadIdx.x != 0 || dilation <= 1) return;
    const int keep = dilation - 1;
    int64_t old_prev[16];
    for (int k = 0; k < keep; ++k) old_prev[k] = ple_prev[k];
    if (saved_prev) {
        for (int kept = 1; kept < M; ++kept) {
            int64_t* dst = saved_prev + size_t(kept - 1) * keep;
            for (int k = 0; k < keep; ++k) {
                const int src = kept - 1 - k;
                dst[k] = (src >= 0) ? static_cast<int64_t>(tokens[src]) : old_prev[k - kept];
            }
        }
    }
    for (int k = 0; k < keep; ++k) {
        const int src = M - 1 - k;
        ple_prev[k] = (src >= 0) ? static_cast<int64_t>(tokens[src]) : old_prev[k - M];
    }
}

__global__ void ple_gate_norm_chunk_kernel(const float* __restrict__ residual,
                                           const float* __restrict__ key,
                                           const float* __restrict__ value,
                                           const float* __restrict__ norm_key,
                                           const float* __restrict__ norm_query,
                                           const float* __restrict__ norm_conv,
                                           float* __restrict__ out_norm,
                                           float* __restrict__ out_gates,
                                           int width, int streams, float eps) {
    const int st = blockIdx.x;
    const int m = blockIdx.y;
    const size_t ch = size_t(streams) * width;
    const int start = st * width;
    const float* res_m = residual + size_t(m) * ch + start;
    const float* key_m = key + size_t(m) * ch + start;
    const float* val_m = value + size_t(m) * width;
    float* norm_m = out_norm + size_t(m) * ch + start;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float smem_k[8], smem_q[8], smem_dot[8], smem_v[8];
    __shared__ float s_kn, s_qn, s_gate, s_vn;

    float ksq = 0.0f, qsq = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float kv = key_m[i], qv = res_m[i];
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    ksq = warp_reduce_sum(ksq);
    qsq = warp_reduce_sum(qsq);
    if (lane == 0) { smem_k[warp] = ksq; smem_q[warp] = qsq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < nwarps; ++w) { tk += smem_k[w]; tq += smem_q[w]; }
        s_kn = rsqrtf(tk / float(width) + eps);
        s_qn = rsqrtf(tq / float(width) + eps);
    }
    __syncthreads();

    float dot = 0.0f;
    const float kn = s_kn, qn = s_qn;
    for (int i = tid; i < width; i += blockDim.x) {
        dot = fmaf(key_m[i] * kn * norm_key[start + i], res_m[i] * qn * norm_query[start + i], dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int w = 0; w < nwarps; ++w) td += smem_dot[w];
        td *= rsqrtf(float(width));
        float sr = (td == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(td), 1e-6f)), td);
        s_gate = d_sigmoid(sr);
        out_gates[size_t(m) * streams + st] = s_gate;
    }
    __syncthreads();

    const float gate = s_gate;
    float vsq = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float gv = val_m[i] * gate;
        vsq = fmaf(gv, gv, vsq);
    }
    vsq = warp_reduce_sum(vsq);
    if (lane == 0) smem_v[warp] = vsq;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int w = 0; w < nwarps; ++w) tv += smem_v[w];
        s_vn = rsqrtf(tv / float(width) + eps);
    }
    __syncthreads();

    const float vn = s_vn;
    for (int i = tid; i < width; i += blockDim.x) {
        norm_m[i] = (val_m[i] * gate) * vn * norm_conv[start + i];
    }
}

__global__ void ple_conv_add_chunk_kernel(float* __restrict__ residual,
                                          const float* __restrict__ value,
                                          const float* __restrict__ norm_buf,
                                          const float* __restrict__ gates,
                                          const float* __restrict__ conv_w,
                                          const float* __restrict__ hist_buf,
                                          int width, int streams, int kernel_sz, int dilation,
                                          int hist_cap, const int* __restrict__ d_pos, int M) {
    const int ch = streams * width;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(M) * ch) return;
    const int m = static_cast<int>(idx / ch);
    const int gidx = static_cast<int>(idx - size_t(m) * ch);
    const int st = gidx / width;
    const int i = gidx - st * width;
    const int start_pos = *d_pos;
    const int pos = start_pos + m;
    float cval = 0.0f;
    for (int k = 0; k < kernel_sz; ++k) {
        const int back = (kernel_sz - 1 - k) * dilation;
        if (back <= pos) {
            float h;
            if (m >= back) {
                h = norm_buf[size_t(m - back) * ch + gidx];
            } else {
                const int slot = (pos - back) % hist_cap;
                h = hist_buf[size_t(slot) * ch + gidx];
            }
            cval = fmaf(conv_w[gidx * kernel_sz + k], h, cval);
        }
    }
    const float gv = value[size_t(m) * width + i] * gates[size_t(m) * streams + st];
    residual[idx] += gv + cval * d_sigmoid(cval);
}

__global__ void ple_commit_hist_kernel(const float* __restrict__ norm_buf, float* __restrict__ hist_buf,
                                       int ch, int hist_cap, const int* __restrict__ d_pos, int M) {
    const int keep = min(M, hist_cap);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(keep) * ch) return;
    const int r = static_cast<int>(idx / ch);
    const int gidx = static_cast<int>(idx - size_t(r) * ch);
    const int m = M - keep + r;
    const int slot = (*d_pos + m) % hist_cap;
    hist_buf[size_t(slot) * ch + gidx] = norm_buf[size_t(m) * ch + gidx];
}

__global__ void ple_gate_conv_add_kernel(float* __restrict__ residual,
                                         const float* __restrict__ key,
                                         const float* __restrict__ value,
                                         const float* __restrict__ norm_key,
                                         const float* __restrict__ norm_query,
                                         const float* __restrict__ norm_conv,
                                         const float* __restrict__ conv_w,
                                         float* __restrict__ hist_buf,
                                         int width, int streams, int kernel_sz, int dilation,
                                         int hist_cap, const int* __restrict__ d_pos, int pos_offset, float eps) {
    const int pos = *d_pos + pos_offset;
    const int st = blockIdx.x;
    const int start = st * width;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float smem_k[8], smem_q[8], smem_dot[8], smem_v[8];
    __shared__ float s_kn, s_qn, s_gate, s_vn;

    float ksq = 0.0f, qsq = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float kv = key[start + i];
        float qv = residual[start + i];
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    ksq = warp_reduce_sum(ksq);
    qsq = warp_reduce_sum(qsq);
    if (lane == 0) { smem_k[warp] = ksq; smem_q[warp] = qsq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < nwarps; ++w) { tk += smem_k[w]; tq += smem_q[w]; }
        s_kn = rsqrtf(tk / float(width) + eps);
        s_qn = rsqrtf(tq / float(width) + eps);
    }
    __syncthreads();

    float dot = 0.0f;
    const float kn = s_kn, qn = s_qn;
    for (int i = tid; i < width; i += blockDim.x) {
        float a = key[start + i] * kn * norm_key[start + i];
        float b = residual[start + i] * qn * norm_query[start + i];
        dot = fmaf(a, b, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int w = 0; w < nwarps; ++w) td += smem_dot[w];
        td *= rsqrtf(float(width));
        float sr = (td == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(td), 1e-6f)), td);
        s_gate = d_sigmoid(sr);
    }
    __syncthreads();

    const float gate = s_gate;
    float vsq = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float gv = value[i] * gate;
        vsq = fmaf(gv, gv, vsq);
    }
    vsq = warp_reduce_sum(vsq);
    if (lane == 0) smem_v[warp] = vsq;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int w = 0; w < nwarps; ++w) tv += smem_v[w];
        s_vn = rsqrtf(tv / float(width) + eps);
    }
    __syncthreads();

    const float vn = s_vn;
    const size_t hidden_size = size_t(streams) * width;
    const int cur_slot = pos % hist_cap;
    float* cur_norm = hist_buf + size_t(cur_slot) * hidden_size + start;
    for (int i = tid; i < width; i += blockDim.x) {
        float gv = value[i] * gate;
        cur_norm[i] = gv * vn * norm_conv[start + i];
    }
    __syncthreads();

    for (int i = tid; i < width; i += blockDim.x) {
        float cval = 0.0f;
        const int gidx = start + i;
        for (int k = 0; k < kernel_sz; ++k) {
            const int back = (kernel_sz - 1 - k) * dilation;
            if (back <= pos) {
                const int slot = (pos - back) % hist_cap;
                cval = fmaf(conv_w[gidx * kernel_sz + k], hist_buf[size_t(slot) * hidden_size + gidx], cval);
            }
        }
        float gv = value[i] * gate;
        residual[gidx] += gv + cval * d_sigmoid(cval);
    }
}

// ---------------------------------------------------------------------------
// Recurrent GatedDeltaNet kernels (single-token decode + register-resident chunk prefill)
// ---------------------------------------------------------------------------

__global__ void recurrent_conv_silu_decode_kernel(float* __restrict__ qkv, float* __restrict__ conv_state,
                                                  const float* __restrict__ conv_w,
                                                  int channels, int taps, const int* __restrict__ d_pos) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int next_slot = (*d_pos) % taps;
    conv_state[size_t(next_slot) * channels + c] = qkv[c];
    const int new_next = (next_slot + 1) % taps;
    float sum = 0.0f;
    for (int t = 0; t < taps; ++t) {
        const int slot = (new_next + t) % taps;
        sum = fmaf(conv_state[size_t(slot) * channels + c], conv_w[c * taps + t], sum);
    }
    qkv[c] = sum * d_sigmoid(sum);
}

// Fully parallel causal depthwise conv1d + SiLU across all M tokens (writes out-of-place to qkv_out!).
__global__ void recurrent_conv_silu_parallel_kernel(const float* __restrict__ qkv_in, size_t in_stride,
                                                    float* __restrict__ qkv_out, size_t out_stride,
                                                    const float* __restrict__ conv_state,
                                                    const float* __restrict__ conv_w,
                                                    int channels, int taps, int start_pos, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= channels || m >= M) return;
    float sum = 0.0f;
    const float* w = conv_w + size_t(c) * taps;
    for (int t = 0; t < taps; ++t) {
        const int back = taps - 1 - t;
        float val;
        if (m >= back) {
            val = qkv_in[size_t(m - back) * in_stride + c];
        } else {
            // Before this chunk, the oldest tap is at start_pos % taps, newest at (start_pos - 1) % taps.
            const int hist_offset = taps - (back - m); // in [1 .. taps-1]
            const int slot = (start_pos + hist_offset) % taps;
            val = conv_state[size_t(slot) * channels + c];
        }
        sum = fmaf(val, w[t], sum);
    }
    qkv_out[size_t(m) * out_stride + c] = sum * d_sigmoid(sum);
}

__global__ void recurrent_conv_commit_state_kernel(const float* __restrict__ qkv_in, size_t in_stride,
                                                   float* __restrict__ conv_state,
                                                   int channels, int taps, int start_pos, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int keep = min(M, taps);
    for (int r = 0; r < keep; ++r) {
        const int m = M - keep + r;
        const int slot = (start_pos + m) % taps;
        conv_state[size_t(slot) * channels + c] = qkv_in[size_t(m) * in_stride + c];
    }
}

__global__ void recurrent_conv_silu_chunk_kernel(float* __restrict__ qkv_base, size_t qkv_stride,
                                                 float* __restrict__ conv_state,
                                                 const float* __restrict__ conv_w,
                                                 int channels, int taps, const int* __restrict__ d_pos, int M,
                                                 float* __restrict__ conv_snaps = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float buf[8];
    float w[8];
    for (int t = 0; t < taps; ++t) {
        buf[t] = conv_state[size_t(t) * channels + c];
        w[t] = conv_w[c * taps + t];
    }
    int cur = (*d_pos) % taps;
    for (int m = 0; m < M; ++m) {
        float* qkv_m = qkv_base + size_t(m) * qkv_stride;
        buf[cur] = qkv_m[c];
        int next = (cur + 1 == taps) ? 0 : (cur + 1);
        float sum = 0.0f;
        int slot = next;
        for (int t = 0; t < taps; ++t) {
            sum = fmaf(buf[slot], w[t], sum);
            slot = (slot + 1 == taps) ? 0 : (slot + 1);
        }
        qkv_m[c] = sum * d_sigmoid(sum);
        cur = next;
        if (conv_snaps && m + 1 < M) {
            float* snap = conv_snaps + size_t(m) * size_t(taps) * channels;
            for (int t = 0; t < taps; ++t) snap[size_t(t) * channels + c] = buf[t];
        }
    }
    for (int t = 0; t < taps; ++t) {
        conv_state[size_t(t) * channels + c] = buf[t];
    }
}

__global__ void recurrent_l2_norm_chunk_kernel(float* __restrict__ qkv_base, size_t qkv_stride,
                                               int dim, int key_heads, float eps) {
    const int m = blockIdx.y;
    const int idx = blockIdx.x;
    float* vec = qkv_base + size_t(m) * qkv_stride + size_t(idx) * dim;
    const int lane = threadIdx.x;
    float sq = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = vec[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(__shfl_sync(0xffffffff, sq, 0) + eps);
    for (int i = lane; i < dim; i += 32) vec[i] *= scale;
}

__global__ void recurrent_deltanet_decode_kernel(const float* __restrict__ qkv,
                                                 const float* __restrict__ z,
                                                 const float* __restrict__ beta,
                                                 const float* __restrict__ alpha,
                                                 const float* __restrict__ dt,
                                                 const float* __restrict__ ssm_a,
                                                 const float* __restrict__ ssm_norm,
                                                 float* __restrict__ state_mem,
                                                 float* __restrict__ output,
                                                 int dim, int key_heads, int value_heads, float eps) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int key_width = key_heads * dim;
    const int kh = head % key_heads;
    const float* q_g = qkv + kh * dim;
    const float* k_g = qkv + key_width + kh * dim;
    const float* v_g = qkv + 2 * key_width + head * dim;
    const float* z_g = z + head * dim;

    __shared__ float sq[256];
    __shared__ float sk[256];
    __shared__ float sout[256];

    for (int i = tid; i < dim; i += blockDim.x) {
        sq[i] = q_g[i];
        sk[i] = k_g[i];
    }
    __syncthreads();

    const float decay = expf(ssm_a[head] * d_softplus(alpha[head] + dt[head]));
    const float update = d_sigmoid(beta[head]);
    const float q_scale = rsqrtf(float(dim));
    const size_t head_state_off = size_t(head) * dim * dim;

    if (dim == 128) {
        const float4 kv = reinterpret_cast<const float4*>(sk)[lane];
        const float4 qv = reinterpret_cast<const float4*>(sq)[lane];
        for (int j = warp; j < 128; j += 8) {
            float4* row_ptr = reinterpret_cast<float4*>(state_mem + head_state_off + size_t(j) * 128);
            float4 rv = row_ptr[lane];
            rv.x *= decay; rv.y *= decay; rv.z *= decay; rv.w *= decay;
            float pred = rv.x * kv.x + rv.y * kv.y + rv.z * kv.z + rv.w * kv.w;
            pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
            const float delta = (v_g[j] - pred) * update;
            rv.x = fmaf(delta, kv.x, rv.x);
            rv.y = fmaf(delta, kv.y, rv.y);
            rv.z = fmaf(delta, kv.z, rv.z);
            rv.w = fmaf(delta, kv.w, rv.w);
            row_ptr[lane] = rv;
            float val = rv.x * qv.x + rv.y * qv.y + rv.z * qv.z + rv.w * qv.w;
            val = warp_reduce_sum(val);
            if (lane == 0) sout[j] = val * q_scale;
        }
    } else {
        for (int j = warp; j < dim; j += 8) {
            float* row = state_mem + head_state_off + size_t(j) * dim;
            float pred = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                float r = row[i] * decay;
                row[i] = r;
                pred = fmaf(r, sk[i], pred);
            }
            pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
            const float delta = (v_g[j] - pred) * update;
            float val = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                float r = fmaf(delta, sk[i], row[i]);
                row[i] = r;
                val = fmaf(r, sq[i], val);
            }
            val = warp_reduce_sum(val);
            if (lane == 0) sout[j] = val * q_scale;
        }
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    __shared__ float sm_rms[8];
    float ssq = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float v = sout[j];
        ssq = fmaf(v, v, ssq);
    }
    ssq = warp_reduce_sum(ssq);
    if (lane == 0) sm_rms[warp] = ssq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_rms[w];
        s_inv_rms = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    float* out_h = output + head * dim;
    for (int j = tid; j < dim; j += blockDim.x) {
        out_h[j] = sout[j] * inv_rms * ssm_norm[j] * d_sigmoid(z_g[j]);
    }
}

// Register-resident chunk GatedDeltaNet prefill: loads each state row ONCE across all M tokens!
__global__ void recurrent_stash_qkv_ba_kernel(const float* __restrict__ qkv_base, size_t qkv_stride,
                                              const float* __restrict__ beta_base, size_t ba_stride,
                                              const float* __restrict__ alpha_base, size_t alpha_stride,
                                              float* __restrict__ dst_qkv, float* __restrict__ dst_ba,
                                              int ssm_ch, int value_heads, int n_save) {
    const int m = blockIdx.y;
    if (m >= n_save) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ssm_ch) {
        dst_qkv[size_t(m) * ssm_ch + idx] = qkv_base[size_t(m) * qkv_stride + idx];
    }
    if (blockIdx.x == 0 && threadIdx.x < value_heads) {
        const int h = threadIdx.x;
        dst_ba[size_t(m) * (2 * value_heads) + h] = beta_base[size_t(m) * ba_stride + h];
        dst_ba[size_t(m) * (2 * value_heads) + value_heads + h] = alpha_base[size_t(m) * alpha_stride + h];
    }
}

__global__ void recurrent_deltanet_chunk_kernel(const float* __restrict__ qkv_base, size_t qkv_stride,
                                                const float* __restrict__ beta_base, size_t ba_stride,
                                                const float* __restrict__ alpha_base, size_t alpha_stride,
                                                const float* __restrict__ dt,
                                                const float* __restrict__ ssm_a,
                                                float* __restrict__ state_mem,
                                                float* __restrict__ raw_out,
                                                int dim, int key_heads, int value_heads, int M,
                                                float* __restrict__ saved_s0 = nullptr) {
    // saved_s0 receives the pre-verify state S_0 once (before token 0); rollback replays 0..kept-1 bit-identically.
    // Each state row walks the tokens in order. Blocks along y share the rows of a head.
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const int key_width = key_heads * dim;
    const int val_width = value_heads * dim;
    const int kh = head % key_heads;
    const float a_h = ssm_a[head];
    const float dt_h = dt[head];
    const float q_scale = rsqrtf(float(dim));
    const size_t head_state_off = size_t(head) * dim * dim;

    // Precompute decay[m] and update[m] for this head in shared memory.
    __shared__ float s_decay[kMaxPrefillChunk];
    __shared__ float s_update[kMaxPrefillChunk];
    for (int m = tid; m < M; m += blockDim.x) {
        const float al = alpha_base[size_t(m) * alpha_stride + head];
        const float bt = beta_base[size_t(m) * ba_stride + head];
        s_decay[m] = expf(a_h * d_softplus(al + dt_h));
        s_update[m] = d_sigmoid(bt);
    }
    __syncthreads();

    if (dim == 128) {
        for (int j = blockIdx.y * nwarps + warp; j < 128; j += gridDim.y * nwarps) {
            float4* row_ptr = reinterpret_cast<float4*>(state_mem + head_state_off + size_t(j) * 128);
            float4 rv = row_ptr[lane];
            if (saved_s0) {
                reinterpret_cast<float4*>(saved_s0 + head_state_off + size_t(j) * 128)[lane] = rv;
            }
            for (int m = 0; m < M; ++m) {
                const float* qkv_m = qkv_base + size_t(m) * qkv_stride;
                const float4 qv = reinterpret_cast<const float4*>(qkv_m + kh * 128)[lane];
                const float4 kv = reinterpret_cast<const float4*>(qkv_m + key_width + kh * 128)[lane];
                const float vj = qkv_m[2 * key_width + head * 128 + j];
                const float decay = s_decay[m];
                const float update = s_update[m];

                rv.x *= decay; rv.y *= decay; rv.z *= decay; rv.w *= decay;
                float pred = rv.x * kv.x + rv.y * kv.y + rv.z * kv.z + rv.w * kv.w;
                pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
                const float delta = (vj - pred) * update;
                rv.x = fmaf(delta, kv.x, rv.x);
                rv.y = fmaf(delta, kv.y, rv.y);
                rv.z = fmaf(delta, kv.z, rv.z);
                rv.w = fmaf(delta, kv.w, rv.w);
                float val = rv.x * qv.x + rv.y * qv.y + rv.z * qv.z + rv.w * qv.w;
                val = warp_reduce_sum(val);
                if (lane == 0) raw_out[size_t(m) * val_width + head * 128 + j] = val * q_scale;
            }
            row_ptr[lane] = rv;
        }
    } else {
        for (int j = blockIdx.y * nwarps + warp; j < dim; j += gridDim.y * nwarps) {
            float* row = state_mem + head_state_off + size_t(j) * dim;
            if (saved_s0) {
                float* copy = saved_s0 + head_state_off + size_t(j) * dim;
                for (int i = lane; i < dim; i += 32) copy[i] = row[i];
            }
            for (int m = 0; m < M; ++m) {
                const float* qkv_m = qkv_base + size_t(m) * qkv_stride;
                const float* q_g = qkv_m + kh * dim;
                const float* k_g = qkv_m + key_width + kh * dim;
                const float vj = qkv_m[2 * key_width + head * dim + j];
                const float decay = s_decay[m];
                const float update = s_update[m];
                float pred = 0.0f;
                for (int i = lane; i < dim; i += 32) {
                    float r = row[i] * decay;
                    row[i] = r;
                    pred = fmaf(r, k_g[i], pred);
                }
                pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
                const float delta = (vj - pred) * update;
                float val = 0.0f;
                for (int i = lane; i < dim; i += 32) {
                    float r = fmaf(delta, k_g[i], row[i]);
                    row[i] = r;
                    val = fmaf(r, q_g[i], val);
                }
                val = warp_reduce_sum(val);
                if (lane == 0) raw_out[size_t(m) * val_width + head * dim + j] = val * q_scale;
            }
        }
    }
}

__global__ void recurrent_deltanet_rollback_kernel(const float* __restrict__ qkv_base, int ssm_ch,
                                                   const float* __restrict__ ba_base,
                                                   const float* __restrict__ dt,
                                                   const float* __restrict__ ssm_a,
                                                   const float* __restrict__ saved_s0,
                                                   float* __restrict__ state_mem,
                                                   int dim, int key_heads, int value_heads, int kept) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int key_width = key_heads * dim;
    const int kh = head % key_heads;
    const float a_h = ssm_a[head];
    const float dt_h = dt[head];
    const size_t head_state_off = size_t(head) * dim * dim;

    __shared__ float s_decay[kSmallBatch];
    __shared__ float s_update[kSmallBatch];
    for (int m = tid; m < kept; m += blockDim.x) {
        const float bt = ba_base[size_t(m) * (2 * value_heads) + head];
        const float al = ba_base[size_t(m) * (2 * value_heads) + value_heads + head];
        s_decay[m] = expf(a_h * d_softplus(al + dt_h));
        s_update[m] = d_sigmoid(bt);
    }
    __syncthreads();

    if (dim == 128) {
        for (int j = blockIdx.y * nwarps + warp; j < 128; j += gridDim.y * nwarps) {
            float4 rv = reinterpret_cast<const float4*>(saved_s0 + head_state_off + size_t(j) * 128)[lane];
            for (int m = 0; m < kept; ++m) {
                const float* qkv_m = qkv_base + size_t(m) * ssm_ch;
                const float4 kv = reinterpret_cast<const float4*>(qkv_m + key_width + kh * 128)[lane];
                const float vj = qkv_m[2 * key_width + head * 128 + j];
                const float decay = s_decay[m];
                const float update = s_update[m];
                rv.x *= decay; rv.y *= decay; rv.z *= decay; rv.w *= decay;
                float pred = rv.x * kv.x + rv.y * kv.y + rv.z * kv.z + rv.w * kv.w;
                pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
                const float delta = (vj - pred) * update;
                rv.x = fmaf(delta, kv.x, rv.x);
                rv.y = fmaf(delta, kv.y, rv.y);
                rv.z = fmaf(delta, kv.z, rv.z);
                rv.w = fmaf(delta, kv.w, rv.w);
            }
            reinterpret_cast<float4*>(state_mem + head_state_off + size_t(j) * 128)[lane] = rv;
        }
    } else {
        for (int j = blockIdx.y * nwarps + warp; j < dim; j += gridDim.y * nwarps) {
            const float* src = saved_s0 + head_state_off + size_t(j) * dim;
            float* dst = state_mem + head_state_off + size_t(j) * dim;
            for (int i = lane; i < dim; i += 32) dst[i] = src[i];
            for (int m = 0; m < kept; ++m) {
                const float* qkv_m = qkv_base + size_t(m) * ssm_ch;
                const float* k_g = qkv_m + key_width + kh * dim;
                const float vj = qkv_m[2 * key_width + head * dim + j];
                const float decay = s_decay[m];
                const float update = s_update[m];
                float pred = 0.0f;
                for (int i = lane; i < dim; i += 32) {
                    float r = dst[i] * decay;
                    dst[i] = r;
                    pred = fmaf(r, k_g[i], pred);
                }
                pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
                const float delta = (vj - pred) * update;
                for (int i = lane; i < dim; i += 32) {
                    dst[i] = fmaf(delta, k_g[i], dst[i]);
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t wy_pair(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t wy_pack_h2(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    uint32_t bits;
    memcpy(&bits, &h, 4);
    return bits;
}

// Chunkwise WY Tensor-Core GatedDeltaNet (BT=32, dim=128):
// Pass 1 (100% parallel across all sub-chunks & heads): computes exact FP32 T = (I + L)^{-1},
// WY factors W, U, causal intra-chunk matrix M_causal, and decay-scaled Qs, Ks.
__global__ void recurrent_wy_prep_kernel(const float* __restrict__ qkv_base, size_t qkv_stride,
                                         const float* __restrict__ beta_base, size_t ba_stride,
                                         const float* __restrict__ alpha_base, size_t alpha_stride,
                                         const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                         __half* __restrict__ wy_W, __half* __restrict__ wy_U,
                                         __half* __restrict__ wy_Qs, __half* __restrict__ wy_Ks,
                                         __half* __restrict__ wy_M, float* __restrict__ wy_g_end,
                                         int key_heads, int value_heads, int M, int n_chunks) {
    constexpr int BT = 32;
    constexpr int D = 128;
    const int c = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;

    const int m0 = c * BT;
    const int len = min(BT, M - m0);
    const int kh = head % key_heads;
    const int key_width = key_heads * D;
    const float a_h = ssm_a[head];
    const float dt_h = dt[head];

    __shared__ __half s_k[BT][136];
    __shared__ __half s_qv[BT][136];
    __shared__ float s_A[BT][33];
    __shared__ float s_T[BT][33];
    __shared__ __half s_Th[BT][40];
    __shared__ float s_g[BT], s_G[BT], s_beta[BT];

    if (tid < BT) {
        if (tid < len) {
            const int m = m0 + tid;
            const float al = alpha_base[size_t(m) * alpha_stride + head];
            const float bt = beta_base[size_t(m) * ba_stride + head];
            s_g[tid] = a_h * d_softplus(al + dt_h);
            s_beta[tid] = d_sigmoid(bt);
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < BT; ++t) {
            acc += s_g[t];
            s_G[t] = acc;
        }
        wy_g_end[size_t(head) * n_chunks + c] = expf(s_G[len - 1]);
    }
    __syncthreads();

    const float G_end = s_G[len - 1];
    const size_t hc_off = (size_t(head) * n_chunks + c) * BT * D;
    __half* dst_Qs = wy_Qs + hc_off;
    __half* dst_Ks = wy_Ks + hc_off;
    for (int t = 0; t < BT; ++t) {
        if (t < len) {
            const float* qkv_m = qkv_base + size_t(m0 + t) * qkv_stride;
            const float qv = qkv_m[kh * D + tid];
            const float kv = qkv_m[key_width + kh * D + tid];
            s_qv[t][tid] = __float2half_rn(qv);
            s_k[t][tid] = __float2half_rn(kv);
            dst_Qs[t * D + tid] = __float2half_rn(expf(s_G[t]) * qv);
            dst_Ks[t * D + tid] = __float2half_rn(expf(G_end - s_G[t]) * kv);
        } else {
            const __half z = __float2half_rn(0.0f);
            s_qv[t][tid] = z;
            s_k[t][tid] = z;
            dst_Qs[t * D + tid] = z;
            dst_Ks[t * D + tid] = z;
        }
    }
    __syncthreads();

    // Warps 0,1 compute KK = K @ K^T -> strictly lower triangular A; Warps 2,3 compute QK = Q @ K^T -> M_causal.
    {
        const bool is_qk = (warp >= 2);
        const int r_base = (warp & 1) * 16;
        const int r0 = r_base + group;
        const __half (*lhs)[136] = is_qk ? s_qv : s_k;
        float acc[4][4] = {};
        for (int k = 0; k < D; k += 16) {
            const uint32_t a[4] = {
                wy_pair(&lhs[r0][k + 2 * tig]),
                wy_pair(&lhs[r0 + 8][k + 2 * tig]),
                wy_pair(&lhs[r0][k + 2 * tig + 8]),
                wy_pair(&lhs[r0 + 8][k + 2 * tig + 8]),
            };
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t b0 = wy_pair(&s_k[g * 8 + group][k + 2 * tig]);
                const uint32_t b1 = wy_pair(&s_k[g * 8 + group][k + 2 * tig + 8]);
                ik2::k::mma16816(acc[g], a, b0, b1);
            }
        }
        __half* dst_M = wy_M + (size_t(head) * n_chunks + c) * BT * BT;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = r_base + group + (i >> 1) * 8;
                const int col = g * 8 + 2 * tig + (i & 1);
                if (!is_qk) {
                    s_A[row][col] = (row > col && row < len)
                        ? (s_beta[row] * expf(s_G[row] - s_G[col]) * acc[g][i]) : 0.0f;
                } else {
                    const float v = (row >= col && row < len) ? (expf(s_G[row] - s_G[col]) * acc[g][i]) : 0.0f;
                    dst_M[row * BT + col] = __float2half_rn(v);
                }
            }
        }
    }
    __syncthreads();

    // Warp 0 solves unit lower-triangular T = (I + s_A)^{-1} in FP32.
    if (warp == 0) {
        const int j = lane;
        for (int i = 0; i < BT; ++i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
        __syncwarp();
        for (int i = 1; i < BT; ++i) {
            if (j < i) {
                float acc = 0.0f;
                for (int k = j; k < i; ++k) acc = fmaf(-s_A[i][k], s_T[k][j], acc);
                s_T[i][j] = acc;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Stage T (half), B_k = beta * exp(G) * K into s_k, and B_v = beta * V into s_qv.
    for (int idx = tid; idx < BT * BT; idx += 128) {
        const int r = idx >> 5, col = idx & 31;
        s_Th[r][col] = __float2half_rn(s_T[r][col]);
    }
    for (int t = 0; t < BT; ++t) {
        if (t < len) {
            const float bt = s_beta[t];
            const float bk_s = bt * expf(s_G[t]);
            const float* qkv_m = qkv_base + size_t(m0 + t) * qkv_stride;
            s_k[t][tid] = __float2half_rn(__half2float(s_k[t][tid]) * bk_s);
            s_qv[t][tid] = __float2half_rn(qkv_m[2 * key_width + head * D + tid] * bt);
        } else {
            const __half z = __float2half_rn(0.0f);
            s_k[t][tid] = z;
            s_qv[t][tid] = z;
        }
    }
    __syncthreads();

    // Compute W = T @ B_k and U = T @ B_v (32 x 32 x 128) via mma16816.
    const int warp_r = warp >> 1;
    const int warp_c = warp & 1;
    const int r_base = warp_r * 16;
    const int c_base = warp_c * 64;
    const int r0 = r_base + group;
    __half* dst_W = wy_W + hc_off;
    __half* dst_U = wy_U + hc_off;
    for (int pass = 0; pass < 2; ++pass) {
        const __half (*rhs)[136] = (pass == 0) ? s_k : s_qv;
        __half* dst = (pass == 0) ? dst_W : dst_U;
        float acc[8][4] = {};
        #pragma unroll
        for (int k_sub = 0; k_sub < BT; k_sub += 16) {
            const uint32_t a[4] = {
                wy_pair(&s_Th[r0][k_sub + 2 * tig]),
                wy_pair(&s_Th[r0 + 8][k_sub + 2 * tig]),
                wy_pair(&s_Th[r0][k_sub + 2 * tig + 8]),
                wy_pair(&s_Th[r0 + 8][k_sub + 2 * tig + 8]),
            };
            const int k0 = k_sub + 2 * tig;
            const int k1 = k0 + 8;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int col = c_base + g * 8 + group;
                const uint32_t b0 = wy_pack_h2(rhs[k0][col], rhs[k0 + 1][col]);
                const uint32_t b1 = wy_pack_h2(rhs[k1][col], rhs[k1 + 1][col]);
                ik2::k::mma16816(acc[g], a, b0, b1);
            }
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = r_base + group + (i >> 1) * 8;
                const int col = c_base + g * 8 + 2 * tig + (i & 1);
                dst[row * D + col] = __float2half_rn(acc[g][i]);
            }
        }
    }
}

// Pass 2 (register-resident FP32 state S tile, 32 value rows per block = 4 blocks/head):
// Walks sub-chunks c = 0..n_chunks-1 with Tensor Cores (mma16816), updating S once every 32 tokens.
__global__ void recurrent_wy_scan_kernel(const __half* __restrict__ wy_W, const __half* __restrict__ wy_U,
                                         const __half* __restrict__ wy_Qs, const __half* __restrict__ wy_Ks,
                                         const __half* __restrict__ wy_M, const float* __restrict__ wy_g_end,
                                         float* __restrict__ state_mem, float* __restrict__ raw_out,
                                         int value_heads, int M, int n_chunks) {
    constexpr int BT = 32;
    constexpr int D = 128;
    const int head = blockIdx.x;
    const int j0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int warp_r = warp >> 1;
    const int warp_c = warp & 1;
    const int val_width = value_heads * D;
    const float q_scale = rsqrtf(float(D));

    __shared__ __half s_Sh[32][136];
    __shared__ __half s_mat[BT][136];
    __shared__ __half s_Vnew[32][40];
    __shared__ __half s_M[BT][40];
    __shared__ __half s_U[BT][40];

    float* S_head = state_mem + size_t(head) * D * D;
    float s_reg[8][4];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r_loc = warp_r * 16 + group + (i >> 1) * 8;
            const int col = warp_c * 64 + g * 8 + 2 * tig + (i & 1);
            s_reg[g][i] = S_head[size_t(j0 + r_loc) * D + col];
        }
    }

    const int r0 = warp_r * 16 + group;
    for (int c = 0; c < n_chunks; ++c) {
        const size_t hc_off = (size_t(head) * n_chunks + c) * BT * D;
        const size_t hm_off = (size_t(head) * n_chunks + c) * BT * BT;
        const int m0 = c * BT;

        // 1. Stage FP32 s_reg -> half s_Sh, plus W -> s_mat, U[:, j0..j0+31] -> s_U, M -> s_M.
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r_loc = warp_r * 16 + group + (i >> 1) * 8;
                const int col = warp_c * 64 + g * 8 + 2 * tig + (i & 1);
                s_Sh[r_loc][col] = __float2half_rn(s_reg[g][i]);
            }
        }
        {
            const __half* src_W = wy_W + hc_off;
            for (int idx = tid; idx < BT * (D / 8); idx += 128) {
                const int r = idx >> 4, v = idx & 15;
                *reinterpret_cast<uint4*>(&s_mat[r][v * 8]) = reinterpret_cast<const uint4*>(src_W + r * D)[v];
            }
            const __half* src_U = wy_U + hc_off;
            {
                const int r = tid >> 2, v = tid & 3;
                *reinterpret_cast<uint4*>(&s_U[r][v * 8]) = reinterpret_cast<const uint4*>(src_U + r * D + j0)[v];
            }
            const __half* src_M = wy_M + hm_off;
            {
                const int r = tid >> 2, v = tid & 3;
                *reinterpret_cast<uint4*>(&s_M[r][v * 8]) = reinterpret_cast<const uint4*>(src_M + r * BT)[v];
            }
        }
        __syncthreads();

        // 2. V_new[32_j x 32_t] = U^T - S_old @ W^T.
        {
            const int t_base = warp_c * 16;
            float c_sw[2][4] = {};
            for (int k = 0; k < D; k += 16) {
                const uint32_t a[4] = {
                    wy_pair(&s_Sh[r0][k + 2 * tig]),
                    wy_pair(&s_Sh[r0 + 8][k + 2 * tig]),
                    wy_pair(&s_Sh[r0][k + 2 * tig + 8]),
                    wy_pair(&s_Sh[r0 + 8][k + 2 * tig + 8]),
                };
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t b0 = wy_pair(&s_mat[t_base + g * 8 + group][k + 2 * tig]);
                    const uint32_t b1 = wy_pair(&s_mat[t_base + g * 8 + group][k + 2 * tig + 8]);
                    ik2::k::mma16816(c_sw[g], a, b0, b1);
                }
            }
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r_loc = warp_r * 16 + group + (i >> 1) * 8;
                    const int tok = t_base + g * 8 + 2 * tig + (i & 1);
                    s_Vnew[r_loc][tok] = __float2half_rn(__half2float(s_U[tok][r_loc]) - c_sw[g][i]);
                }
            }
        }
        __syncthreads();

        // 3. Stage Qs -> s_mat.
        {
            const __half* src_Qs = wy_Qs + hc_off;
            for (int idx = tid; idx < BT * (D / 8); idx += 128) {
                const int r = idx >> 4, v = idx & 15;
                *reinterpret_cast<uint4*>(&s_mat[r][v * 8]) = reinterpret_cast<const uint4*>(src_Qs + r * D)[v];
            }
        }
        __syncthreads();

        // 4. O = q_scale * (S_old @ Qs^T + V_new @ M_causal^T).
        {
            const int t_base = warp_c * 16;
            float c_o[2][4] = {};
            for (int k = 0; k < D; k += 16) {
                const uint32_t a[4] = {
                    wy_pair(&s_Sh[r0][k + 2 * tig]),
                    wy_pair(&s_Sh[r0 + 8][k + 2 * tig]),
                    wy_pair(&s_Sh[r0][k + 2 * tig + 8]),
                    wy_pair(&s_Sh[r0 + 8][k + 2 * tig + 8]),
                };
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t b0 = wy_pair(&s_mat[t_base + g * 8 + group][k + 2 * tig]);
                    const uint32_t b1 = wy_pair(&s_mat[t_base + g * 8 + group][k + 2 * tig + 8]);
                    ik2::k::mma16816(c_o[g], a, b0, b1);
                }
            }
            #pragma unroll
            for (int k_sub = 0; k_sub < BT; k_sub += 16) {
                const uint32_t a[4] = {
                    wy_pair(&s_Vnew[r0][k_sub + 2 * tig]),
                    wy_pair(&s_Vnew[r0 + 8][k_sub + 2 * tig]),
                    wy_pair(&s_Vnew[r0][k_sub + 2 * tig + 8]),
                    wy_pair(&s_Vnew[r0 + 8][k_sub + 2 * tig + 8]),
                };
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t b0 = wy_pair(&s_M[t_base + g * 8 + group][k_sub + 2 * tig]);
                    const uint32_t b1 = wy_pair(&s_M[t_base + g * 8 + group][k_sub + 2 * tig + 8]);
                    ik2::k::mma16816(c_o[g], a, b0, b1);
                }
            }
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r_loc = warp_r * 16 + group + (i >> 1) * 8;
                    const int tok = t_base + g * 8 + 2 * tig + (i & 1);
                    const int m = m0 + tok;
                    if (m < M) raw_out[size_t(m) * val_width + head * D + j0 + r_loc] = c_o[g][i] * q_scale;
                }
            }
        }
        __syncthreads();

        // 5. Stage Ks -> s_mat and update FP32 state S = g_end * S + V_new @ Ks.
        {
            const __half* src_Ks = wy_Ks + hc_off;
            for (int idx = tid; idx < BT * (D / 8); idx += 128) {
                const int r = idx >> 4, v = idx & 15;
                *reinterpret_cast<uint4*>(&s_mat[r][v * 8]) = reinterpret_cast<const uint4*>(src_Ks + r * D)[v];
            }
        }
        const float g_end = wy_g_end[size_t(head) * n_chunks + c];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            s_reg[g][0] *= g_end; s_reg[g][1] *= g_end; s_reg[g][2] *= g_end; s_reg[g][3] *= g_end;
        }
        __syncthreads();

        const int c_base = warp_c * 64;
        #pragma unroll
        for (int k_sub = 0; k_sub < BT; k_sub += 16) {
            const uint32_t a[4] = {
                wy_pair(&s_Vnew[r0][k_sub + 2 * tig]),
                wy_pair(&s_Vnew[r0 + 8][k_sub + 2 * tig]),
                wy_pair(&s_Vnew[r0][k_sub + 2 * tig + 8]),
                wy_pair(&s_Vnew[r0 + 8][k_sub + 2 * tig + 8]),
            };
            const int k0 = k_sub + 2 * tig;
            const int k1 = k0 + 8;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int col = c_base + g * 8 + group;
                const uint32_t b0 = wy_pack_h2(s_mat[k0][col], s_mat[k0 + 1][col]);
                const uint32_t b1 = wy_pack_h2(s_mat[k1][col], s_mat[k1 + 1][col]);
                ik2::k::mma16816(s_reg[g], a, b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r_loc = warp_r * 16 + group + (i >> 1) * 8;
            const int col = warp_c * 64 + g * 8 + 2 * tig + (i & 1);
            S_head[size_t(j0 + r_loc) * D + col] = s_reg[g][i];
        }
    }
}

__global__ void recurrent_rmsnorm_gate_chunk_kernel(float* __restrict__ out,
                                                    const float* __restrict__ z_base, size_t z_stride,
                                                    const float* __restrict__ ssm_norm,
                                                    int dim, int value_heads, float eps,
                                                    int8_t* __restrict__ q_out = nullptr,
                                                    __half2* __restrict__ ds_out = nullptr) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int val_width = value_heads * dim;

    const size_t base = size_t(m) * val_width + size_t(head) * dim;
    float* oh = out + base;
    const float* zh = z_base + size_t(m) * z_stride + head * dim;

    float sq = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float v = oh[j];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    __shared__ float s_inv;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w];
        s_inv = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    if (q_out && ds_out && dim == 128 && blockDim.x == 128) {
        const float val = oh[tid] * inv * ssm_norm[tid] * d_sigmoid(zh[tid]);
        oh[tid] = val;
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        q_out[base + tid] = static_cast<int8_t>(q);
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) ds_out[(base >> 5) + warp] = __floats2half2_rn(d, d * float(qsum));
        return;
    }
    for (int j = tid; j < dim; j += blockDim.x) {
        oh[j] = oh[j] * inv * ssm_norm[j] * d_sigmoid(zh[j]);
    }
}

// ---------------------------------------------------------------------------
// Attention + 100% GPU-Side QSA Sparse Indexer & Radix Top-K kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ void apply_norm_rope_warp(float* head, const float* norm,
                                                     const float* rope_freq, int dim,
                                                     int pairs, int pos, const int* positions, float eps, int lane) {
    float sq = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = head[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sq, 0) / float(dim) + eps);
    for (int i = lane; i < dim; i += 32) {
        head[i] = (head[i] * inv_rms) * norm[i];
    }
    __syncwarp();
    for (int i = lane; i < pairs; i += 32) {
        // Qwen4 interleaves T/H/W in its 32 rotated pairs (11/11/10).
        const int coordinate = positions ? positions[3 * pos + i % 3] : pos;
        const float theta = float(coordinate) * rope_freq[i];
        float s, c;
        sincosf(theta, &s, &c);
        const float x = head[i];
        const float y = head[i + pairs];
        head[i] = c * x - s * y;
        head[i + pairs] = s * x + c * y;
    }
}

__global__ void attn_k_store_chunk_kernel(float* __restrict__ k, const float* __restrict__ v,
                                          const float* __restrict__ k_norm, const float* __restrict__ rope_freq,
                                          __half* __restrict__ k_cache, __half* __restrict__ v_cache,
                                          int kv_heads, int head_dim, int pairs,
                                          const int* positions, const int* __restrict__ d_pos, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= kv_heads) return;
    const int pos = *d_pos + m;
    const int lane = threadIdx.x;
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    float* kh = k + size_t(m) * kv_stride + size_t(h) * head_dim;
    const float* vh = v + size_t(m) * kv_stride + size_t(h) * head_dim;
    apply_norm_rope_warp(kh, k_norm, rope_freq, head_dim, pairs, pos, positions, eps, lane);
    __syncwarp();
    const size_t dst_off = size_t(pos) * kv_stride + size_t(h) * head_dim;
    for (int i = lane; i < head_dim; i += 32) {
        k_cache[dst_off + i] = __float2half_rn(kh[i]);
        v_cache[dst_off + i] = __float2half_rn(vh[i]);
    }
}

// Per-group-32 symmetric Q8_0 KV store: 1 int8_t per element + 1 __half scale per 32 elements
// (272 bytes vs 512 bytes per 256-dim head = 46.9% VRAM savings with ~0.28% RMS quant error).
__global__ void attn_k_store_chunk_q8_kernel(float* __restrict__ k, const float* __restrict__ v,
                                             const float* __restrict__ k_norm, const float* __restrict__ rope_freq,
                                             int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
                                             __half* __restrict__ k_scales, __half* __restrict__ v_scales,
                                             int kv_heads, int head_dim, int pairs,
                                             const int* positions, const int* __restrict__ d_pos, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= kv_heads) return;
    const int pos = *d_pos + m;
    const int lane = threadIdx.x;
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    float* kh = k + size_t(m) * kv_stride + size_t(h) * head_dim;
    const float* vh = v + size_t(m) * kv_stride + size_t(h) * head_dim;
    apply_norm_rope_warp(kh, k_norm, rope_freq, head_dim, pairs, pos, positions, eps, lane);
    __syncwarp();
    const size_t dst_off = size_t(pos) * kv_stride + size_t(h) * head_dim;
    const int n_groups = head_dim >> 5;
    const size_t sc_off = size_t(pos) * size_t(kv_heads) * n_groups + size_t(h) * n_groups;
    for (int g = 0; g < n_groups; ++g) {
        const int i = (g << 5) + lane;
        const float kv = kh[i];
        float kamax = fabsf(kv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffff, kamax, off));
        const float ksc = kamax * (1.0f / 127.0f);
        const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        k_cache[dst_off + i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kv * kinv))));
        if (lane == 0) k_scales[sc_off + g] = __float2half_rn(ksc);

        const float vv = vh[i];
        float vamax = fabsf(vv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffff, vamax, off));
        const float vsc = vamax * (1.0f / 127.0f);
        const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        v_cache[dst_off + i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv * vinv))));
        if (lane == 0) v_scales[sc_off + g] = __float2half_rn(vsc);
    }
}

// Per-group-32 asymmetric Q4_0 KV store: 4 bits per element + __half2(scale, min) per 32 elements
// (160 bytes vs 512 bytes per 256-dim head = 3.2x VRAM savings, enabling 512K-1M ctx on 12 GB GPUs).
__global__ void attn_k_store_chunk_q4_kernel(float* __restrict__ k, const float* __restrict__ v,
                                             const float* __restrict__ k_norm, const float* __restrict__ rope_freq,
                                             uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                             __half2* __restrict__ k_scales, __half2* __restrict__ v_scales,
                                             int kv_heads, int head_dim, int pairs,
                                             const int* positions, const int* __restrict__ d_pos, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= kv_heads) return;
    const int pos = *d_pos + m;
    const int lane = threadIdx.x;
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    float* kh = k + size_t(m) * kv_stride + size_t(h) * head_dim;
    const float* vh = v + size_t(m) * kv_stride + size_t(h) * head_dim;
    apply_norm_rope_warp(kh, k_norm, rope_freq, head_dim, pairs, pos, positions, eps, lane);
    __syncwarp();
    const size_t q4_stride = size_t(kv_heads) * (head_dim >> 1);
    const size_t dst_off = size_t(pos) * q4_stride + size_t(h) * (head_dim >> 1);
    const int n_groups = head_dim >> 5;
    const size_t sc_off = size_t(pos) * size_t(kv_heads) * n_groups + size_t(h) * n_groups;
    for (int g = 0; g < n_groups; ++g) {
        const int i = (g << 5) + lane;
        const float kv = kh[i];
        float kmin = kv, kmax = kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kmin = fminf(kmin, __shfl_xor_sync(0xffffffff, kmin, off));
            kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffff, kmax, off));
        }
        const float kspan = kmax - kmin;
        const float ksc = kspan * (1.0f / 15.0f);
        const float kinv = (kspan > 0.0f) ? (15.0f / kspan) : 0.0f;
        const uint32_t kq = static_cast<uint32_t>(max(0, min(15, __float2int_rn((kv - kmin) * kinv))));
        const uint32_t kq_odd = __shfl_xor_sync(0xffffffff, kq, 1);
        if ((lane & 1) == 0) {
            k_cache[dst_off + (g << 4) + (lane >> 1)] = static_cast<uint8_t>(kq | (kq_odd << 4));
        }
        if (lane == 0) k_scales[sc_off + g] = __floats2half2_rn(ksc, kmin);

        const float vv = vh[i];
        float vmin = vv, vmax = vv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffff, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
        }
        const float vspan = vmax - vmin;
        const float vsc = vspan * (1.0f / 15.0f);
        const float vinv = (vspan > 0.0f) ? (15.0f / vspan) : 0.0f;
        const uint32_t vq = static_cast<uint32_t>(max(0, min(15, __float2int_rn((vv - vmin) * vinv))));
        const uint32_t vq_odd = __shfl_xor_sync(0xffffffff, vq, 1);
        if ((lane & 1) == 0) {
            v_cache[dst_off + (g << 4) + (lane >> 1)] = static_cast<uint8_t>(vq | (vq_odd << 4));
        }
        if (lane == 0) v_scales[sc_off + g] = __floats2half2_rn(vsc, vmin);
    }
}

__global__ void attn_q_norm_rope_chunk_kernel(float* __restrict__ qg, const float* __restrict__ q_norm,
                                              const float* __restrict__ rope_freq,
                                              int heads, int head_dim, int pairs,
                                              const int* positions, const int* __restrict__ d_pos, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= heads) return;
    const int pos = *d_pos + m;
    const size_t qg_stride = size_t(2) * heads * head_dim;
    float* qh = qg + size_t(m) * qg_stride + size_t(h) * 2 * head_dim;
    apply_norm_rope_warp(qh, q_norm, rope_freq, head_dim, pairs, pos, positions, eps, threadIdx.x);
}

__global__ void qsa_pool_update_kernel(const float* __restrict__ raw_k, float* __restrict__ pool_sum,
                                       const float* __restrict__ idx_k_norm, const float* __restrict__ rope_freq,
                                       __half* __restrict__ pooled_keys,
                                       int dim, int pairs, int pool_size,
                                       const int* positions, const int* __restrict__ d_pos, int pos_offset, float eps) {
    const int pos = *d_pos + pos_offset;
    const int lane = threadIdx.x;
    for (int i = lane; i < dim; i += 32) {
        pool_sum[i] += __half2float(__float2half_rn(raw_k[i]));
    }
    __syncwarp();
    const int length = pos + 1;
    if (length % pool_size == 0) {
        const float inv_p = 1.0f / float(pool_size);
        for (int i = lane; i < dim; i += 32) pool_sum[i] *= inv_p;
        __syncwarp();
        apply_norm_rope_warp(pool_sum, idx_k_norm, rope_freq, dim, pairs, length - pool_size, positions, eps, lane);
        __syncwarp();
        const int pool_idx = length / pool_size - 1;
        __half* dst = pooled_keys + size_t(pool_idx) * dim;
        for (int i = lane; i < dim; i += 32) {
            dst[i] = __float2half_rn(pool_sum[i]);
            pool_sum[i] = 0.0f;
        }
    }
}

__global__ void qsa_q_norm_rope_kernel(float* __restrict__ iq, const float* __restrict__ idx_q_norm,
                                       const float* __restrict__ rope_freq,
                                       int index_heads, int dim, int pairs,
                                       const int* positions, const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools, float eps) {
    // blockIdx.y is the token within a prefill chunk.
    const int pos = *d_pos + pos_offset + blockIdx.y;
    if ((pos + 1) / pool_size <= top_pools) return;
    const int h = blockIdx.x;
    if (h >= index_heads) return;
    apply_norm_rope_warp(iq + (size_t(blockIdx.y) * index_heads + h) * dim, idx_q_norm, rope_freq, dim, pairs, pos, positions,
                         eps, threadIdx.x);
}

// The pooled index keys of a prefill chunk. Sums carry across tokens, so one warp walks the chunk.
__global__ void qsa_pool_update_chunk_kernel(const float* __restrict__ raw_k, float* __restrict__ pool_sum,
                                             const float* __restrict__ idx_k_norm, const float* __restrict__ rope_freq,
                                             __half* __restrict__ pooled_keys,
                                             int dim, int pairs, int pool_size,
                                             const int* positions, const int* __restrict__ d_pos, int M, float eps,
                                             float* __restrict__ after_each = nullptr) {
    const int lane = threadIdx.x;
    for (int m = 0; m < M; ++m) {
        const float* raw = raw_k + size_t(m) * dim;
        for (int i = lane; i < dim; i += 32) {
            pool_sum[i] += __half2float(__float2half_rn(raw[i]));
        }
        __syncwarp();
        const int length = *d_pos + m + 1;
        if (length % pool_size == 0) {
            const float inv_p = 1.0f / float(pool_size);
            for (int i = lane; i < dim; i += 32) pool_sum[i] *= inv_p;
            __syncwarp();
            apply_norm_rope_warp(pool_sum, idx_k_norm, rope_freq, dim, pairs, length - pool_size, positions, eps, lane);
            __syncwarp();
            __half* dst = pooled_keys + size_t(length / pool_size - 1) * dim;
            for (int i = lane; i < dim; i += 32) {
                dst[i] = __float2half_rn(pool_sum[i]);
                pool_sum[i] = 0.0f;
            }
            __syncwarp();
        }
        if (after_each && m + 1 < M) {
            float* snap = after_each + size_t(m) * dim;
            for (int i = lane; i < dim; i += 32) snap[i] = pool_sum[i];
            __syncwarp();
        }
    }
}

// Reduces ReLU(iq[m, h] . pooled_key[p]) over index_heads after a batched FP16 Tensor-Core GEMM.
__global__ void qsa_relu_sum_heads_kernel(const float* __restrict__ raw_dots, float* __restrict__ scores,
                                          int M, int index_heads, int pools, int score_stride) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (p >= pools || m >= M) return;
    const float* base = raw_dots + size_t(m) * index_heads * pools + p;
    float total = 0.0f;
    for (int h = 0; h < index_heads; ++h) {
        const float v = base[size_t(h) * pools];
        if (v > 0.0f) total += v;
    }
    scores[size_t(m) * score_stride + p] = total;
}

// Fixed-grid grid-stride QSA pool scoring (100% CUDA Graph compatible!)
// When d_hist != nullptr, also accumulates a 12-bit (4096-bin) top-bits histogram of scores
// in shared memory and flushes once per block so parallel top-K skips scanning all scores twice.
__global__ void qsa_score_pools_kernel(const float* __restrict__ iq, const __half* __restrict__ pooled_keys,
                                       float* __restrict__ scores,
                                       const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools, int index_heads, int dim,
                                       uint32_t* __restrict__ d_hist = nullptr) {
    const int pos = *d_pos + pos_offset;
    const int pools = (pos + 1) / pool_size;
    if (pools <= top_pools) return;
    const int lane = threadIdx.x;
    const int tid = threadIdx.y * blockDim.x + lane;
    const int nthreads = blockDim.x * blockDim.y;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;

    __shared__ uint32_t s_hist[4096];
    if (d_hist) {
        for (int b = tid; b < 4096; b += nthreads) s_hist[b] = 0u;
        __syncthreads();
    }

    if (dim == 128 && index_heads == 4) {
        const float4 q0 = reinterpret_cast<const float4*>(iq)[lane];
        const float4 q1 = reinterpret_cast<const float4*>(iq + 128)[lane];
        const float4 q2 = reinterpret_cast<const float4*>(iq + 256)[lane];
        const float4 q3 = reinterpret_cast<const float4*>(iq + 384)[lane];
        for (int p = warp_id; p < pools; p += total_warps) {
            const uint2 raw = reinterpret_cast<const uint2*>(pooled_keys + size_t(p) * 128)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            float d0 = fmaf(q0.w, f1.y, fmaf(q0.z, f1.x, fmaf(q0.y, f0.y, q0.x * f0.x)));
            float d1 = fmaf(q1.w, f1.y, fmaf(q1.z, f1.x, fmaf(q1.y, f0.y, q1.x * f0.x)));
            float d2 = fmaf(q2.w, f1.y, fmaf(q2.z, f1.x, fmaf(q2.y, f0.y, q2.x * f0.x)));
            float d3 = fmaf(q3.w, f1.y, fmaf(q3.z, f1.x, fmaf(q3.y, f0.y, q3.x * f0.x)));
            d0 = warp_reduce_sum(d0);
            d1 = warp_reduce_sum(d1);
            d2 = warp_reduce_sum(d2);
            d3 = warp_reduce_sum(d3);
            if (lane == 0) {
                const float total = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                scores[p] = total;
                if (d_hist) atomicAdd(&s_hist[float_to_ordered_u32(total) >> 20], 1u);
            }
        }
    } else {
        for (int p = warp_id; p < pools; p += total_warps) {
            const __half* pk = pooled_keys + size_t(p) * dim;
            float total = 0.0f;
            for (int h = 0; h < index_heads; ++h) {
                const float* qh = iq + size_t(h) * dim;
                float dot = 0.0f;
                for (int i = lane; i < dim; i += 32) {
                    dot = fmaf(qh[i], __half2float(pk[i]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0 && dot > 0.0f) total += dot;
            }
            if (lane == 0) {
                scores[p] = total;
                if (d_hist) atomicAdd(&s_hist[float_to_ordered_u32(total) >> 20], 1u);
            }
        }
    }

    if (d_hist) {
        __syncthreads();
        for (int b = tid; b < 4096; b += nthreads) {
            const uint32_t c = s_hist[b];
            if (c) atomicAdd(&d_hist[b], c);
        }
    }
}

// Multi-block exact Top-K for single-query QSA (100% CUDA Graph compatible, self-cleaning histogram).
// Step 1: Scan the 4096-bin top-12-bit histogram, find pivot bucket + remainder, reset histogram & counters.
__global__ void qsa_topk_find_pivot_kernel(uint32_t* __restrict__ d_hist,
                                           uint32_t* __restrict__ d_pivot,
                                           const int* __restrict__ d_pos, int pos_offset,
                                           int pool_size, int top_pools,
                                           int* __restrict__ d_visible,
                                           int* __restrict__ d_use_selected) {
    const int tid = threadIdx.x;
    const int pos = *d_pos + pos_offset;
    const int length = pos + 1;
    const int pools = (pool_size > 0) ? (length / pool_size) : 0;
    if (pool_size <= 0 || pools <= top_pools) {
        if (tid == 0) {
            *d_visible = length;
            *d_use_selected = 0;
        }
        return;
    }

    __shared__ uint32_t s_hist[4096];
    __shared__ uint32_t s_chunk[256];

    uint32_t csum = 0u;
    const int base = tid * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t v = d_hist[base + i];
        s_hist[base + i] = v;
        if (v) d_hist[base + i] = 0u;
        csum += v;
    }
    s_chunk[tid] = csum;
    __syncthreads();

    if (tid == 0) {
        int rem = top_pools;
        int win_chunk = 0;
        for (int c = 255; c >= 0; --c) {
            const int cnt = static_cast<int>(s_chunk[c]);
            if (cnt < rem) {
                rem -= cnt;
            } else {
                win_chunk = c;
                break;
            }
        }
        uint32_t pivot_hi = 0u;
        for (int i = 15; i >= 0; --i) {
            const int b = win_chunk * 16 + i;
            const int cnt = static_cast<int>(s_hist[b]);
            if (cnt < rem) {
                rem -= cnt;
            } else {
                pivot_hi = static_cast<uint32_t>(b);
                break;
            }
        }
        d_pivot[0] = pivot_hi;
        d_pivot[1] = static_cast<uint32_t>(rem);
        d_pivot[2] = 0u; // gt_count
        d_pivot[3] = 0u; // eq_count
    }
}

// Step 2: All SMs scan scores in parallel, collecting guaranteed winners (hi > pivot_hi)
// and pivot-bucket candidates (hi == pivot_hi) with warp-aggregated atomics.
__global__ void qsa_topk_filter_kernel(const float* __restrict__ scores,
                                       uint32_t* __restrict__ d_pivot,
                                       int* __restrict__ d_gt_idx,
                                       int* __restrict__ d_eq_idx,
                                       uint32_t* __restrict__ d_eq_key,
                                       const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools) {
    const int pos = *d_pos + pos_offset;
    const int pools = (pool_size > 0) ? ((pos + 1) / pool_size) : 0;
    if (pool_size <= 0 || pools <= top_pools) return;

    const uint32_t pivot_hi = d_pivot[0];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int stride = gridDim.x * blockDim.x;

    for (int base = blockIdx.x * blockDim.x; base < pools; base += stride) {
        const int p = base + tid;
        uint32_t k = 0u;
        bool is_gt = false;
        bool is_eq = false;
        if (p < pools) {
            k = float_to_ordered_u32(scores[p]);
            const uint32_t hi = k >> 20;
            is_gt = (hi > pivot_hi);
            is_eq = (hi == pivot_hi);
        }
        const uint32_t gt_mask = __ballot_sync(0xffffffff, is_gt);
        if (gt_mask) {
            uint32_t gt_base = 0u;
            if (lane == 0) gt_base = atomicAdd(&d_pivot[2], static_cast<uint32_t>(__popc(gt_mask)));
            gt_base = __shfl_sync(0xffffffff, gt_base, 0);
            if (is_gt) d_gt_idx[gt_base + __popc(gt_mask & lane_mask)] = p;
        }
        const uint32_t eq_mask = __ballot_sync(0xffffffff, is_eq);
        if (eq_mask) {
            uint32_t eq_base = 0u;
            if (lane == 0) eq_base = atomicAdd(&d_pivot[3], static_cast<uint32_t>(__popc(eq_mask)));
            eq_base = __shfl_sync(0xffffffff, eq_base, 0);
            if (is_eq) {
                const uint32_t dst = eq_base + __popc(eq_mask & lane_mask);
                d_eq_idx[dst] = p;
                d_eq_key[dst] = k;
            }
        }
    }
}

// Step 3: Exact selection among pivot-bucket candidates (bottom 20 bits + deterministic smaller-index tie-break),
// in-block bitonic sort to strictly ascending pool order, and expansion to selected_pos + tail.
// Supports top_pools <= 2048.
__global__ void qsa_topk_finalize_kernel(const uint32_t* __restrict__ d_pivot,
                                         const int* __restrict__ d_gt_idx,
                                         const int* __restrict__ d_eq_idx,
                                         const uint32_t* __restrict__ d_eq_key,
                                         const int* __restrict__ d_pos, int pos_offset,
                                         int pool_size, int top_pools,
                                         int* __restrict__ selected_pos,
                                         int* __restrict__ d_visible,
                                         int* __restrict__ d_use_selected) {
    const int tid = threadIdx.x;
    const int pos = *d_pos + pos_offset;
    const int length = pos + 1;
    const int pools = (pool_size > 0) ? (length / pool_size) : 0;
    if (pool_size <= 0 || pools <= top_pools) return;

    const int rem_in_bucket = static_cast<int>(d_pivot[1]);
    const int n_gt = static_cast<int>(d_pivot[2]);
    const int n_eq = static_cast<int>(d_pivot[3]);

    __shared__ int s_out[2048];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_exact_cnt;

    for (int i = tid; i < n_gt; i += 256) s_out[i] = d_gt_idx[i];
    if (tid == 0) s_out_cnt = static_cast<uint32_t>(n_gt);
    __syncthreads();

    if (n_eq <= rem_in_bucket) {
        for (int i = tid; i < n_eq; i += 256) s_out[n_gt + i] = d_eq_idx[i];
        __syncthreads();
    } else {
        // Resolve the bottom 20 bits of d_eq_key in 3 radix passes (8 + 8 + 4 bits).
        if (tid == 0) {
            s_prefix = 0u;
            s_mask = 0u;
            s_rem = rem_in_bucket;
        }
        __syncthreads();

        const int shifts[3] = {12, 4, 0};
        const uint32_t bmasks[3] = {0xffu, 0xffu, 0x0fu};
        const int nbins[3] = {256, 256, 16};

        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const uint32_t bm = bmasks[pass];
            if (tid < nbins[pass]) s_hist[tid] = 0u;
            __syncthreads();

            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int i = tid; i < n_eq; i += 256) {
                const uint32_t lo = d_eq_key[i] & 0xfffffu;
                if ((lo & msk) == pref) {
                    atomicAdd(&s_hist[(lo >> sh) & bm], 1u);
                }
            }
            __syncthreads();

            if (tid == 0) {
                int rem = s_rem;
                for (int b = nbins[pass] - 1; b >= 0; --b) {
                    const int cnt = static_cast<int>(s_hist[b]);
                    if (cnt < rem) {
                        rem -= cnt;
                    } else {
                        s_prefix = pref | (static_cast<uint32_t>(b) << sh);
                        s_mask = msk | (bm << sh);
                        s_rem = rem;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t lo_thresh = s_prefix;
        const int rem_exact = s_rem;
        if (tid == 0) s_exact_cnt = 0u;
        __syncthreads();

        // Append strictly greater items and count exact ties at lo_thresh.
        for (int i = tid; i < n_eq; i += 256) {
            const uint32_t lo = d_eq_key[i] & 0xfffffu;
            if (lo > lo_thresh) {
                const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                s_out[dst] = d_eq_idx[i];
            } else if (lo == lo_thresh) {
                atomicAdd(&s_exact_cnt, 1u);
            }
        }
        __syncthreads();

        const int n_exact = static_cast<int>(s_exact_cnt);
        if (n_exact <= rem_exact) {
            for (int i = tid; i < n_eq; i += 256) {
                if ((d_eq_key[i] & 0xfffffu) == lo_thresh) {
                    const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                    s_out[dst] = d_eq_idx[i];
                }
            }
            __syncthreads();
        } else {
            // Deterministic tie-break: take the rem_exact items with the smallest pool index p.
            if (tid == 0) {
                s_prefix = 0u;
                s_mask = 0u;
                s_rem = rem_exact;
            }
            __syncthreads();

            for (int pass = 0; pass < 3; ++pass) {
                const int sh = 16 - pass * 8;
                s_hist[tid] = 0u;
                __syncthreads();

                const uint32_t pref = s_prefix;
                const uint32_t msk = s_mask;
                for (int i = tid; i < n_eq; i += 256) {
                    if ((d_eq_key[i] & 0xfffffu) == lo_thresh) {
                        const uint32_t p = static_cast<uint32_t>(d_eq_idx[i]);
                        if ((p & msk) == pref) {
                            atomicAdd(&s_hist[(p >> sh) & 0xffu], 1u);
                        }
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    int rem = s_rem;
                    for (int b = 0; b < 256; ++b) {
                        const int cnt = static_cast<int>(s_hist[b]);
                        if (cnt < rem) {
                            rem -= cnt;
                        } else {
                            s_prefix = pref | (static_cast<uint32_t>(b) << sh);
                            s_mask = msk | (0xffu << sh);
                            s_rem = rem;
                            break;
                        }
                    }
                }
                __syncthreads();
            }

            const int p_thresh = static_cast<int>(s_prefix);
            for (int i = tid; i < n_eq; i += 256) {
                if ((d_eq_key[i] & 0xfffffu) == lo_thresh && d_eq_idx[i] <= p_thresh) {
                    const uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                    s_out[dst] = d_eq_idx[i];
                }
            }
            __syncthreads();
        }
    }

    // In-block bitonic sort of s_out[0 .. top_pools - 1] in strictly ascending pool index order.
    int n_pow2 = 1;
    while (n_pow2 < top_pools) n_pow2 <<= 1;
    for (int i = top_pools + tid; i < n_pow2; i += 256) s_out[i] = 0x7fffffff;
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = s_out[i];
                    const int b = s_out[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_out[i] = b;
                        s_out[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int sel_base = top_pools * pool_size;
    for (int idx = tid; idx < sel_base; idx += 256) {
        const int out_pool = idx / pool_size;
        const int off = idx - out_pool * pool_size;
        selected_pos[idx] = s_out[out_pool] * pool_size + off;
    }
    const int tail_start = pools * pool_size;
    const int tail_len = length - tail_start;
    for (int j = tid; j < tail_len; j += 256) {
        selected_pos[sel_base + j] = tail_start + j;
    }
    if (tid == 0) {
        *d_visible = sel_base + tail_len;
        *d_use_selected = 1;
    }
}

// Online-softmax GQA FlashDecoding kernel (reads visible & use_selected from GPU scalars!)
template <KvMode KV>
__global__ void gqa_attention_decode_kernel(const float* __restrict__ qg,
                                            const void* __restrict__ k_cache_v,
                                            const void* __restrict__ v_cache_v,
                                            const void* __restrict__ k_scales_v,
                                            const void* __restrict__ v_scales_v,
                                            const int* __restrict__ selected_pos,
                                            const int* __restrict__ d_visible,
                                            const int* __restrict__ d_use_selected,
                                            float* __restrict__ out,
                                            int heads, int kv_heads, int head_dim) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = 8;

    const int visible = *d_visible;
    const bool use_sel = (*d_use_selected != 0);

    const float* q_ptr = qg + size_t(h) * 2 * head_dim;
    const float* g_ptr = q_ptr + head_dim;
    const int kv_h = h / (heads / kv_heads);
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * (head_dim >> 1)) : (size_t(kv_heads) * head_dim);
    const size_t kv_head_off = (KV == KvMode::Q4) ? (size_t(kv_h) * (head_dim >> 1)) : (size_t(kv_h) * head_dim);
    const int n_groups = head_dim >> 5;
    const size_t sc_stride = size_t(kv_heads) * n_groups;
    const size_t sc_head_off = size_t(kv_h) * n_groups;
    const float scale = rsqrtf(float(head_dim));

    __shared__ float sq[256];
    for (int i = tid; i < head_dim; i += blockDim.x) sq[i] = q_ptr[i];
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const int elems_per_lane = head_dim >> 5;

    for (int j = warp; j < visible; j += nwarps) {
        const int pos = use_sel ? selected_pos[j] : j;
        const size_t base = size_t(pos) * kv_stride + kv_head_off;
        const size_t sc_base = size_t(pos) * sc_stride + sc_head_off;

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                float kval;
                if constexpr (KV == KvMode::Q8) {
                    const int8_t* kp = static_cast<const int8_t*>(k_cache_v) + base;
                    const __half* ks = static_cast<const __half*>(k_scales_v);
                    kval = float(kp[i]) * __half2float(ks[sc_base + e]);
                } else if constexpr (KV == KvMode::Q4) {
                    const uint8_t* kp = static_cast<const uint8_t*>(k_cache_v) + base;
                    const __half2 sm = static_cast<const __half2*>(k_scales_v)[sc_base + e];
                    const uint8_t byte = kp[i >> 1];
                    const int q = (i & 1) ? (byte >> 4) : (byte & 15);
                    kval = fmaf(float(q), __low2float(sm), __high2float(sm));
                } else {
                    const __half* kp = static_cast<const __half*>(k_cache_v) + base;
                    kval = __half2float(kp[i]);
                }
                dot = fmaf(sq[i], kval, dot);
            }
        }
        dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                float vval;
                if constexpr (KV == KvMode::Q8) {
                    const int8_t* vp = static_cast<const int8_t*>(v_cache_v) + base;
                    const __half* vs = static_cast<const __half*>(v_scales_v);
                    vval = float(vp[i]) * __half2float(vs[sc_base + e]);
                } else if constexpr (KV == KvMode::Q4) {
                    const uint8_t* vp = static_cast<const uint8_t*>(v_cache_v) + base;
                    const __half2 sm = static_cast<const __half2*>(v_scales_v)[sc_base + e];
                    const uint8_t byte = vp[i >> 1];
                    const int q = (i & 1) ? (byte >> 4) : (byte & 15);
                    vval = fmaf(float(q), __low2float(sm), __high2float(sm));
                } else {
                    const __half* vp = static_cast<const __half*>(v_cache_v) + base;
                    vval = __half2float(vp[i]);
                }
                acc[e] = acc[e] * alpha + p * vval;
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];

    if (lane == 0) {
        sm_m[warp] = m_val;
        sm_l[warp] = l_val;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems_per_lane) sm_acc[warp][(e << 5) + lane] = acc[e];
    }
    __syncthreads();

    float* out_h = out + size_t(h) * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        }
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float factor = expf(sm_m[w] - gm);
                num = fmaf(sm_acc[w][i], factor, num);
                den = fmaf(sm_l[w], factor, den);
            }
        }
        out_h[i] = (num / den) * d_sigmoid(g_ptr[i]);
    }
}

// Batched dense causal GQA prefill kernel (when all M tokens in chunk have pools <= top_pools)
template <KvMode KV>
__global__ void gqa_attention_dense_chunk_kernel(const float* __restrict__ qg,
                                                 const void* __restrict__ k_cache_v,
                                                 const void* __restrict__ v_cache_v,
                                                 const void* __restrict__ k_scales_v,
                                                 const void* __restrict__ v_scales_v,
                                                 float* __restrict__ out,
                                                 int heads, int kv_heads, int head_dim, int start_pos) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int visible = start_pos + m + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = 8;

    const size_t qg_stride = size_t(2) * heads * head_dim;
    const float* q_ptr = qg + size_t(m) * qg_stride + size_t(h) * 2 * head_dim;
    const float* g_ptr = q_ptr + head_dim;
    const int kv_h = h / (heads / kv_heads);
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * (head_dim >> 1)) : (size_t(kv_heads) * head_dim);
    const size_t kv_head_off = (KV == KvMode::Q4) ? (size_t(kv_h) * (head_dim >> 1)) : (size_t(kv_h) * head_dim);
    const int n_groups = head_dim >> 5;
    const size_t sc_stride = size_t(kv_heads) * n_groups;
    const size_t sc_head_off = size_t(kv_h) * n_groups;
    const float scale = rsqrtf(float(head_dim));

    __shared__ float sq[256];
    for (int i = tid; i < head_dim; i += blockDim.x) sq[i] = q_ptr[i];
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const int elems_per_lane = head_dim >> 5;

    for (int pos = warp; pos < visible; pos += nwarps) {
        const size_t base = size_t(pos) * kv_stride + kv_head_off;
        const size_t sc_base = size_t(pos) * sc_stride + sc_head_off;

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                float kval;
                if constexpr (KV == KvMode::Q8) {
                    const int8_t* kp = static_cast<const int8_t*>(k_cache_v) + base;
                    const __half* ks = static_cast<const __half*>(k_scales_v);
                    kval = float(kp[i]) * __half2float(ks[sc_base + e]);
                } else if constexpr (KV == KvMode::Q4) {
                    const uint8_t* kp = static_cast<const uint8_t*>(k_cache_v) + base;
                    const __half2 sm = static_cast<const __half2*>(k_scales_v)[sc_base + e];
                    const uint8_t byte = kp[i >> 1];
                    const int q = (i & 1) ? (byte >> 4) : (byte & 15);
                    kval = fmaf(float(q), __low2float(sm), __high2float(sm));
                } else {
                    const __half* kp = static_cast<const __half*>(k_cache_v) + base;
                    kval = __half2float(kp[i]);
                }
                dot = fmaf(sq[i], kval, dot);
            }
        }
        dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                float vval;
                if constexpr (KV == KvMode::Q8) {
                    const int8_t* vp = static_cast<const int8_t*>(v_cache_v) + base;
                    const __half* vs = static_cast<const __half*>(v_scales_v);
                    vval = float(vp[i]) * __half2float(vs[sc_base + e]);
                } else if constexpr (KV == KvMode::Q4) {
                    const uint8_t* vp = static_cast<const uint8_t*>(v_cache_v) + base;
                    const __half2 sm = static_cast<const __half2*>(v_scales_v)[sc_base + e];
                    const uint8_t byte = vp[i >> 1];
                    const int q = (i & 1) ? (byte >> 4) : (byte & 15);
                    vval = fmaf(float(q), __low2float(sm), __high2float(sm));
                } else {
                    const __half* vp = static_cast<const __half*>(v_cache_v) + base;
                    vval = __half2float(vp[i]);
                }
                acc[e] = acc[e] * alpha + p * vval;
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];

    if (lane == 0) {
        sm_m[warp] = m_val;
        sm_l[warp] = l_val;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems_per_lane) sm_acc[warp][(e << 5) + lane] = acc[e];
    }
    __syncthreads();

    float* out_h = out + size_t(m) * heads * head_dim + size_t(h) * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        }
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float factor = expf(sm_m[w] - gm);
                num = fmaf(sm_acc[w][i], factor, num);
                den = fmaf(sm_l[w], factor, den);
            }
        }
        out_h[i] = (num / den) * d_sigmoid(g_ptr[i]);
    }
}

// ---------------------------------------------------------------------------
// MoE Routing + Decode Fused Kernels + Batched Grouped Prefill Kernels
// ---------------------------------------------------------------------------

__global__ void moe_route_topk_batch_kernel(const float* __restrict__ logits, int n_experts, int k_used,
                                            int* __restrict__ out_ids, float* __restrict__ out_weights) {
    // One block of 256 threads per token. Each thread ranks one expert: the experts with a
    // larger logit, or an equal logit and a lower index, come before it.
    const int m = blockIdx.x;
    const float* row_logits = logits + size_t(m) * n_experts;
    int* dst_ids = out_ids + size_t(m) * k_used;
    float* dst_w = out_weights + size_t(m) * k_used;

    __shared__ float s_val[256];
    __shared__ float s_top[kMaxTopExperts];
    const int tid = threadIdx.x;
    if (tid < 256) s_val[tid] = tid < n_experts ? row_logits[tid] : -INFINITY;
    __syncthreads();
    if (tid < n_experts) {
        const float mine = s_val[tid];
        int rank = 0;
        for (int e = 0; e < n_experts; ++e) {
            const float other = s_val[e];
            rank += other > mine || (other == mine && e < tid);
        }
        if (rank < k_used) {
            dst_ids[rank] = tid;
            s_top[rank] = mine;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float max_l = s_top[0];
        float vals[kMaxTopExperts];
        float sum = 0.0f;
        for (int slot = 0; slot < k_used; ++slot) {
            vals[slot] = expf(s_top[slot] - max_l);
            sum += vals[slot];
        }
        for (int slot = 0; slot < k_used; ++slot) dst_w[slot] = vals[slot] / sum;
    }
}

// Group M*k_used token-expert assignments by expert ID on GPU (1 block, zero host sync).
// Also compacts non-empty expert IDs into active_experts[0 .. *n_active_out - 1].
__global__ void moe_bucket_tokens_kernel(const int* __restrict__ exp_ids, const float* __restrict__ exp_w,
                                         int M, int k_used, int n_experts,
                                         int* __restrict__ exp_offsets,
                                         int* __restrict__ bucket_tok,
                                         float* __restrict__ bucket_w,
                                         int* __restrict__ bucket_pos,
                                         int* __restrict__ active_experts = nullptr,
                                         int* __restrict__ n_active_out = nullptr) {
    __shared__ int counts[256];
    __shared__ int cursor[256];
    const int tid = threadIdx.x;
    if (tid < n_experts) counts[tid] = 0;
    __syncthreads();

    const int total = M * k_used;
    for (int i = tid; i < total; i += blockDim.x) {
        atomicAdd(&counts[exp_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int n_act = 0;
        for (int e = 0; e < n_experts; ++e) {
            exp_offsets[e] = acc;
            cursor[e] = acc;
            if (counts[e] > 0) {
                if (active_experts) active_experts[n_act] = e;
                ++n_act;
            }
            acc += counts[e];
        }
        exp_offsets[n_experts] = acc;
        if (n_active_out) *n_active_out = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        const int e = exp_ids[i];
        const int dst = atomicAdd(&cursor[e], 1);
        bucket_tok[dst] = i / k_used;
        bucket_w[dst] = exp_w[i];
        if (bucket_pos) bucket_pos[i] = dst;
    }
}

template <Quant Q>
__global__ void moe_fused_gate_up_swiglu_kernel(const uint8_t* __restrict__ gate_up_exps,
                                                size_t row_bytes, size_t expert_bytes,
                                                const float* __restrict__ hidden,
                                                const int* __restrict__ exp_ids,
                                                float* __restrict__ moe_mid,
                                                int K, int ff_dim, int k_used,
        const int* __restrict__ slot_of) {
    // blockIdx.y counts the routed experts of every token in the step.
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int exp = exp_ids[slot];
    hidden += size_t(slot / k_used) * K;
    const uint8_t* base = gate_up_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes;
    const float g = dot_quant_row_warp<Q>(base + size_t(row) * row_bytes, hidden, K, threadIdx.x);
    const float u = dot_quant_row_warp<Q>(base + size_t(row + ff_dim) * row_bytes, hidden, K, threadIdx.x);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
}

template <Quant Q>
__global__ void moe_sep_gate_up_swiglu_kernel(const uint8_t* __restrict__ gate_exps, size_t g_row_bytes, size_t g_exp_bytes,
                                              const uint8_t* __restrict__ up_exps, size_t u_row_bytes, size_t u_exp_bytes,
                                              const float* __restrict__ hidden,
                                              const int* __restrict__ exp_ids,
                                              float* __restrict__ moe_mid,
                                              int K, int ff_dim, int k_used,
        const int* __restrict__ slot_of) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int exp = exp_ids[slot];
    hidden += size_t(slot / k_used) * K;
    const float g = dot_quant_row_warp<Q>(gate_exps + size_t(slot_of ? slot_of[exp] : exp) * g_exp_bytes + size_t(row) * g_row_bytes, hidden, K, threadIdx.x);
    const float u = dot_quant_row_warp<Q>(up_exps + size_t(slot_of ? slot_of[exp] : exp) * u_exp_bytes + size_t(row) * u_row_bytes, hidden, K, threadIdx.x);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
}

template <Quant Q>
__global__ void moe_down_reduce_kernel(const uint8_t* __restrict__ down_exps,
                                       size_t row_bytes, size_t expert_bytes,
                                       const float* __restrict__ moe_mid,
                                       const int* __restrict__ exp_ids,
                                       const float* __restrict__ exp_weights,
                                       const float* __restrict__ shexp_out,
                                       const float* __restrict__ shexp_logit,
                                       float* __restrict__ out,
                                       int ff_dim, int width, int k_used,
        const int* __restrict__ slot_of) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int m = blockIdx.y;   // token within the step
    exp_ids += m * k_used;
    exp_weights += m * k_used;
    moe_mid += size_t(m) * k_used * ff_dim;
    float acc = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const int exp = exp_ids[slot];
        const uint8_t* w_row = down_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes + size_t(row) * row_bytes;
        const float v = dot_quant_row_warp<Q>(w_row, moe_mid + size_t(slot) * ff_dim, ff_dim, threadIdx.x);
        if (threadIdx.x == 0) acc = fmaf(v, exp_weights[slot], acc);
    }
    if (threadIdx.x == 0) {
        const float sg = d_sigmoid(shexp_logit[m]);
        out[size_t(m) * width + row] = fmaf(shexp_out[size_t(m) * width + row], sg, acc);
    }
}

// Latch VRAM cache row indices for a decode batch before copy_stream updates d_row_of.
__global__ void moe_snapshot_hits_kernel(const int* __restrict__ exp_ids,
                                         const int* __restrict__ layer_row_of,
                                         int* __restrict__ hit_rows,
                                         int count) {
    const int i = threadIdx.x;
    if (i < count) hit_rows[i] = layer_row_of[exp_ids[i]];
}

// A decode graph in cache mode cannot stop for the host between the router and the experts.
// Resolve the routed experts to cache rows on the GPU, keep their ids for the host's hit
// bookkeeping and flag a miss. A missed expert reads some resident row, which keeps the expert
// kernels in bounds: the host discards the whole step when the flag is set.
__global__ void moe_graph_rows_kernel(const int* __restrict__ exp_ids,
                                      const int* __restrict__ layer_row_of,
                                      int* __restrict__ graph_rows,
                                      int* __restrict__ routes,
                                      int* __restrict__ missed,
                                      int count, int n_experts) {
    const int i = threadIdx.x;
    if (i >= count) return;
    const int expert = exp_ids[i];
    routes[i] = expert;
    int row = layer_row_of[expert];
    if (row < 0) {
        *missed = 1;
        row = 0;
        for (int j = 0; j < n_experts; ++j) {
            if (layer_row_of[j] >= 0) {
                row = layer_row_of[j];
                break;
            }
        }
    }
    graph_rows[expert] = row;
}

// Apply sparse (key, row) table updates to the flat d_row_of[n_layers * n_experts] table on GPU.
__global__ void update_row_of_kernel(int* __restrict__ d_row_of,
                                     const int2* __restrict__ updates,
                                     int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int2 u = updates[i];
        d_row_of[u.x] = u.y;
    }
}

struct InlineRowUpdates {
    int2 items[16];
    int count = 0;
};

__global__ void update_row_of_inline_kernel(int* __restrict__ d_row_of, InlineRowUpdates u) {
    const int i = threadIdx.x;
    if (i < u.count) {
        d_row_of[u.items[i].x] = u.items[i].y;
    }
}

struct BypassClears {
    int keys[16];
    int count = 0;
};

__global__ void clear_bypass_row_of_kernel(int* __restrict__ d_row_of, BypassClears bc) {
    const int i = threadIdx.x;
    if (i < bc.count) {
        d_row_of[bc.keys[i]] = -1;
    }
}

// Filtered Gate+Up+SwiGLU for split hit/miss overlap:
// - WANT_HIT=true runs immediately on VRAM-resident hits while copy_stream uploads misses.
// - WANT_HIT=false runs after upload_done_ev only on the missed slots (skipping pruned w==0 slots).
template <Quant Q, bool WANT_HIT>
__global__ void moe_fused_gate_up_swiglu_filtered_kernel(const uint8_t* __restrict__ gate_up_exps,
                                                         size_t row_bytes, size_t expert_bytes,
                                                         const float* __restrict__ hidden,
                                                         const int* __restrict__ exp_ids,
                                                         const float* __restrict__ exp_w,
                                                         const int* __restrict__ hit_rows,
                                                         const int* __restrict__ layer_row_of,
                                                         float* __restrict__ moe_mid,
                                                         int K, int ff_dim, int k_used) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int hrow = hit_rows[slot];
    if constexpr (WANT_HIT) {
        if (hrow < 0) return;
    } else {
        if (hrow >= 0) return;
    }
    if (exp_w && exp_w[slot] == 0.0f) return;
    const int slot_row = WANT_HIT ? hrow : layer_row_of[exp_ids[slot]];
    if (slot_row < 0) return;
    hidden += size_t(slot / k_used) * K;
    const uint8_t* base = gate_up_exps + size_t(slot_row) * expert_bytes;
    const float g = dot_quant_row_warp<Q>(base + size_t(row) * row_bytes, hidden, K, threadIdx.x);
    const float u = dot_quant_row_warp<Q>(base + size_t(row + ff_dim) * row_bytes, hidden, K, threadIdx.x);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
}

struct QKScaleMin {
    int scale, minimum;
};

__device__ __forceinline__ QKScaleMin qk_scale_min(const uint8_t* scales, int group) {
    if (group < 4) return {scales[group] & 63, scales[group + 4] & 63};
    return {(scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4)};
}

// Keep the FP32 accumulation order of the single-row dot product while reusing each activation block.
template <Quant Q>
__device__ __forceinline__ void dot_gate_up(const uint8_t* gate, const uint8_t* up, const float* x,
                                            int K, int lane, float& gate_dot, float& up_dot) {
    static_assert(Q == QUANT_Q4_K || Q == QUANT_Q5_K);
    const uint8_t* weights[2] = {gate, up};
    float accum[2] = {};
    for (int b = 0; b < (K >> 8); ++b) {
        const float* xb = x + (b << 8);
        if constexpr (Q == QUANT_Q4_K) {
            const int pair = lane >> 3;
            const int offset = 64 * pair + (lane & 7) * 4;
            const float4 low = *reinterpret_cast<const float4*>(xb + offset);
            const float4 high = *reinterpret_cast<const float4*>(xb + offset + 32);
            const float lo[4] = {low.x, low.y, low.z, low.w};
            const float hi[4] = {high.x, high.y, high.z, high.w};
            float x_lo = 0.0f, x_hi = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x_lo += lo[i];
                x_hi += hi[i];
            }
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint8_t* blk = weights[w] + size_t(b) * 144;
                const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
                float qx_lo = 0.0f, qx_hi = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qx_lo = fmaf(float((q >> (8 * i)) & 15), lo[i], qx_lo);
                    qx_hi = fmaf(float((q >> (8 * i + 4)) & 15), hi[i], qx_hi);
                }
                const QKScaleMin a = qk_scale_min(blk + 4, 2 * pair);
                const QKScaleMin c = qk_scale_min(blk + 4, 2 * pair + 1);
                const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
                accum[w] = fmaf(d * a.scale, qx_lo, accum[w]);
                accum[w] = fmaf(d * c.scale, qx_hi, accum[w]);
                accum[w] = fmaf(-dmin * a.minimum, x_lo, accum[w]);
                accum[w] = fmaf(-dmin * c.minimum, x_hi, accum[w]);
            }
        } else {
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint8_t* blk = weights[w] + size_t(b) * 176;
                const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
                const uint8_t high_bits = blk[16 + lane];
                #pragma unroll
                for (int group = 0; group < 8; ++group) {
                    const uint8_t packed = blk[48 + 32 * (group >> 1) + lane];
                    const int q = ((packed >> (4 * (group & 1))) & 15)
                                  | (((high_bits >> group) & 1) << 4);
                    const QKScaleMin scale = qk_scale_min(blk + 4, group);
                    const float weight = fmaf(d * scale.scale, float(q), -dmin * scale.minimum);
                    accum[w] = fmaf(weight, xb[32 * group + lane], accum[w]);
                }
            }
        }
    }
    gate_dot = warp_reduce_sum(accum[0]);
    up_dot = warp_reduce_sum(accum[1]);
}

// Bit-exact multi-token Gate+Up dot product: reads each weight superblock ONCE across NT tokens
// sharing an expert AND reuses each activation block across gate and up projections.
template <Quant Q, int NT>
__device__ __forceinline__ void dot_gate_up_multi(const uint8_t* gate, const uint8_t* up,
                                                  const float* const* __restrict__ xs,
                                                  int K, int lane, bool share_input,
                                                  float gate_out[NT], float up_out[NT]) {
    if constexpr (Q == QUANT_Q4_K || Q == QUANT_Q5_K) {
        if (share_input) {
            const uint8_t* weights[2] = {gate, up};
            float accum[2][NT];
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) accum[w][t] = 0.0f;
            }
            const int nb = K >> 8;
            if constexpr (Q == QUANT_Q4_K) {
                const int pair = lane >> 3;
                const int offset = 64 * pair + (lane & 7) * 4;
                for (int b = 0; b < nb; ++b) {
                    const int base_off = (b << 8) + offset;
                    float lo[NT][4], hi[NT][4], x_lo[NT], x_hi[NT];
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float4 lv = *reinterpret_cast<const float4*>(xs[t] + base_off);
                        const float4 hv = *reinterpret_cast<const float4*>(xs[t] + base_off + 32);
                        lo[t][0] = lv.x; lo[t][1] = lv.y; lo[t][2] = lv.z; lo[t][3] = lv.w;
                        hi[t][0] = hv.x; hi[t][1] = hv.y; hi[t][2] = hv.z; hi[t][3] = hv.w;
                        float xl = 0.0f, xh = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            xl += lo[t][i];
                            xh += hi[t][i];
                        }
                        x_lo[t] = xl;
                        x_hi[t] = xh;
                    }
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint8_t* blk = weights[w] + size_t(b) * 144;
                        const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
                        float ql[4], qh[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ql[i] = float((q >> (8 * i)) & 15);
                            qh[i] = float((q >> (8 * i + 4)) & 15);
                        }
                        const QKScaleMin a = qk_scale_min(blk + 4, 2 * pair);
                        const QKScaleMin c = qk_scale_min(blk + 4, 2 * pair + 1);
                        const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
                        const float da = d * a.scale, dc = d * c.scale;
                        const float ma = -dmin * a.minimum, mc = -dmin * c.minimum;
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            float qx_lo = 0.0f, qx_hi = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                qx_lo = fmaf(ql[i], lo[t][i], qx_lo);
                                qx_hi = fmaf(qh[i], hi[t][i], qx_hi);
                            }
                            accum[w][t] = fmaf(da, qx_lo, accum[w][t]);
                            accum[w][t] = fmaf(dc, qx_hi, accum[w][t]);
                            accum[w][t] = fmaf(ma, x_lo[t], accum[w][t]);
                            accum[w][t] = fmaf(mc, x_hi[t], accum[w][t]);
                        }
                    }
                }
            } else {
                for (int b = 0; b < nb; ++b) {
                    const int base = (b << 8) + lane;
                    float xreg[NT <= 2 ? NT : 1][8];
                    if constexpr (NT <= 2) {
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const float* xb = xs[t] + base;
                            xreg[t][0] = xb[0];   xreg[t][1] = xb[32];
                            xreg[t][2] = xb[64];  xreg[t][3] = xb[96];
                            xreg[t][4] = xb[128]; xreg[t][5] = xb[160];
                            xreg[t][6] = xb[192]; xreg[t][7] = xb[224];
                        }
                    }
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint8_t* blk = weights[w] + size_t(b) * 176;
                        const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
                        const uint8_t* sc = blk + 4;
                        const uint8_t hm = blk[16 + lane];
                        const uint8_t* qs = blk + 48;

                        const float s0 = d * float(sc[0] & 63), m0 = -dmin * float(sc[4] & 63);
                        const float s1 = d * float(sc[1] & 63), m1 = -dmin * float(sc[5] & 63);
                        const float s2 = d * float(sc[2] & 63), m2 = -dmin * float(sc[6] & 63);
                        const float s3 = d * float(sc[3] & 63), m3 = -dmin * float(sc[7] & 63);
                        const float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = -dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
                        const float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = -dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
                        const float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = -dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
                        const float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = -dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));

                        const uint8_t q01 = qs[lane];
                        const uint8_t q23 = qs[32 + lane];
                        const uint8_t q45 = qs[64 + lane];
                        const uint8_t q67 = qs[96 + lane];

                        const float w0 = fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        m0);
                        const float w1 = fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), m1);
                        const float w2 = fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), m2);
                        const float w3 = fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), m3);
                        const float w4 = fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), m4);
                        const float w5 = fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), m5);
                        const float w6 = fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), m6);
                        const float w7 = fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), m7);

                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if constexpr (NT <= 2) {
                                accum[w][t] = fmaf(w0, xreg[t][0], accum[w][t]);
                                accum[w][t] = fmaf(w1, xreg[t][1], accum[w][t]);
                                accum[w][t] = fmaf(w2, xreg[t][2], accum[w][t]);
                                accum[w][t] = fmaf(w3, xreg[t][3], accum[w][t]);
                                accum[w][t] = fmaf(w4, xreg[t][4], accum[w][t]);
                                accum[w][t] = fmaf(w5, xreg[t][5], accum[w][t]);
                                accum[w][t] = fmaf(w6, xreg[t][6], accum[w][t]);
                                accum[w][t] = fmaf(w7, xreg[t][7], accum[w][t]);
                            } else {
                                const float* xb = xs[t] + base;
                                accum[w][t] = fmaf(w0, xb[0],   accum[w][t]);
                                accum[w][t] = fmaf(w1, xb[32],  accum[w][t]);
                                accum[w][t] = fmaf(w2, xb[64],  accum[w][t]);
                                accum[w][t] = fmaf(w3, xb[96],  accum[w][t]);
                                accum[w][t] = fmaf(w4, xb[128], accum[w][t]);
                                accum[w][t] = fmaf(w5, xb[160], accum[w][t]);
                                accum[w][t] = fmaf(w6, xb[192], accum[w][t]);
                                accum[w][t] = fmaf(w7, xb[224], accum[w][t]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                gate_out[t] = warp_reduce_sum(accum[0][t]);
                up_out[t] = warp_reduce_sum(accum[1][t]);
            }
            return;
        }
    }
    dot_quant_rows<Q, NT>(gate, xs, K, lane, 0, 1, gate_out);
    dot_quant_rows<Q, NT>(up, xs, K, lane, 0, 1, up_out);
}

constexpr int kMaxMoePlanSlots = kSmallBatch * kMaxTopExperts;
constexpr int kMaxDoorbellLayers = 64;
constexpr uint32_t kDoorbellError = 0xFFFFFFFFu;
constexpr int kMissGridBlocks = 116;

struct MoeLayerPlan {
    int n_unique_hits;
    int n_misses;
    int n_unique_misses;
    int n_unique_all;
    int u_hit_row[kMaxMoePlanSlots];
    int u_hit_count[kMaxMoePlanSlots];
    int u_hit_slots[kMaxMoePlanSlots * kSmallBatch];
    int u_miss_row[kMaxMoePlanSlots];
    int u_miss_count[kMaxMoePlanSlots];
    int u_miss_slots[kMaxMoePlanSlots * kSmallBatch];
    const uint8_t* u_slab[kMaxMoePlanSlots];
    uint8_t u_is_host[kMaxMoePlanSlots];
    int u_all_count[kMaxMoePlanSlots];
    int u_all_slots[kMaxMoePlanSlots * kSmallBatch];
};

struct SlabUpdate {
    int key;
    int row;
    const uint8_t* slab_ptr;
};

__global__ void apply_slab_updates_kernel(int* __restrict__ d_row_of,
                                          const uint8_t** __restrict__ d_slab_ptrs,
                                          const SlabUpdate* __restrict__ updates,
                                          int n_updates) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_updates; i += gridDim.x * blockDim.x) {
        const SlabUpdate u = updates[i];
        d_row_of[u.key] = u.row;
        d_slab_ptrs[u.key] = u.slab_ptr;
    }
}

// Resolve every routed expert for a layer directly to its active slab pointer (VRAM slot on hit,
// mapped pinned host slab on miss), deduplicate across M tokens, and order host misses FIRST so
// PCIe transfers launch at t=0 and overlap with VRAM-resident hits inside the same kernel.
__global__ void moe_plan_slab_kernel(const int* __restrict__ exp_ids,
                                     const int* __restrict__ layer_row_of,
                                     const uint8_t* const* __restrict__ layer_slab_ptrs,
                                     int* __restrict__ d_layer_all_experts,
                                     MoeLayerPlan* __restrict__ plan,
                                     int count) {
    __shared__ int s_row[kMaxMoePlanSlots];
    __shared__ const uint8_t* s_slab[kMaxMoePlanSlots];
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int exp = exp_ids[i];
        s_row[i] = layer_row_of[exp];
        s_slab[i] = layer_slab_ptrs[exp];
        if (d_layer_all_experts) d_layer_all_experts[i] = exp;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;

    int nu = 0;
    // Pass 1: host misses first (overlap PCIe latency with VRAM hits).
    for (int pass = 0; pass < 2; ++pass) {
        for (int slot = 0; slot < count; ++slot) {
            const bool is_host = (s_row[slot] < 0);
            if ((pass == 0) != is_host) continue;
            const uint8_t* slab = s_slab[slot];
            int found = -1;
            for (int u = 0; u < nu; ++u) {
                if (plan->u_slab[u] == slab) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                const int c = plan->u_all_count[found];
                if (c < kSmallBatch) {
                    plan->u_all_slots[found * kSmallBatch + c] = slot;
                    plan->u_all_count[found] = c + 1;
                }
            } else {
                plan->u_slab[nu] = slab;
                plan->u_is_host[nu] = is_host ? uint8_t(1) : uint8_t(0);
                plan->u_all_count[nu] = 1;
                plan->u_all_slots[nu * kSmallBatch] = slot;
                ++nu;
            }
        }
    }
    plan->n_unique_all = nu;
}

struct alignas(64) DoorbellLayerSlot {
    uint32_t gpu_seq;
    uint32_t host_done;
    int n_misses;
    int all_count;
    int n_updates;
    int miss_experts[kMaxMoePlanSlots];
    int miss_rows[kMaxMoePlanSlots];
    int all_experts[kMaxMoePlanSlots];
    int2 updates[kMaxMoePlanSlots * 2];
};

struct alignas(64) HostDoorbell {
    uint32_t finish_seq;
    int pad[15];
    DoorbellLayerSlot layers[kMaxDoorbellLayers];
};

// Snapshot VRAM hit rows in parallel, deduplicate resident experts across M tokens, log routed IDs
// to VRAM (zero PCIe writes on zero-miss layers), and ring the host doorbell ONLY on misses.
__global__ void moe_plan_hits_doorbell_kernel(const int* __restrict__ exp_ids,
                                              const int* __restrict__ layer_row_of,
                                              int* __restrict__ hit_rows,
                                              int* __restrict__ d_layer_all_experts,
                                              MoeLayerPlan* __restrict__ plan,
                                              DoorbellLayerSlot* __restrict__ db_layer,
                                              const uint32_t* __restrict__ d_round_seq,
                                              int count) {
    __shared__ int s_exp[kMaxMoePlanSlots];
    __shared__ int s_row[kMaxMoePlanSlots];
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int exp = exp_ids[i];
        const int row = layer_row_of[exp];
        s_exp[i] = exp;
        s_row[i] = row;
        hit_rows[i] = row;
        if (d_layer_all_experts) d_layer_all_experts[i] = exp;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int nh = 0;
    int nm = 0;
    int miss_exps[kMaxMoePlanSlots];
    for (int slot = 0; slot < count; ++slot) {
        const int exp = s_exp[slot];
        const int row = s_row[slot];
        if (row >= 0) {
            int found = -1;
            for (int u = 0; u < nh; ++u) {
                if (plan->u_hit_row[u] == row) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                const int c = plan->u_hit_count[found];
                if (c < kSmallBatch) {
                    plan->u_hit_slots[found * kSmallBatch + c] = slot;
                    plan->u_hit_count[found] = c + 1;
                }
            } else {
                plan->u_hit_row[nh] = row;
                plan->u_hit_count[nh] = 1;
                plan->u_hit_slots[nh * kSmallBatch] = slot;
                ++nh;
            }
        } else {
            bool dup = false;
            for (int j = 0; j < nm; ++j) {
                if (miss_exps[j] == exp) {
                    dup = true;
                    break;
                }
            }
            if (!dup) miss_exps[nm++] = exp;
        }
    }
    plan->n_unique_hits = nh;
    plan->n_misses = nm;
    plan->n_unique_misses = 0;
    if (db_layer && nm > 0) {
        db_layer->all_count = count;
        for (int slot = 0; slot < count; ++slot) db_layer->all_experts[slot] = s_exp[slot];
        db_layer->n_misses = nm;
        for (int j = 0; j < nm; ++j) db_layer->miss_experts[j] = miss_exps[j];
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&db_layer->gpu_seq) = *d_round_seq;
    }
}

// Fast-path zero-miss exit; when misses exist, wait for host DMA completion, update d_row_of,
// and group missed slots by unique uploaded VRAM row.
__global__ void moe_wait_miss_doorbell_kernel(const int* __restrict__ exp_ids,
                                              const int* __restrict__ hit_rows,
                                              int* __restrict__ d_row_of,
                                              const int* __restrict__ layer_row_of,
                                              MoeLayerPlan* __restrict__ plan,
                                              const DoorbellLayerSlot* __restrict__ db_layer,
                                              const uint32_t* __restrict__ d_round_seq,
                                              int count) {
    if (threadIdx.x != 0) return;
    if (plan->n_misses == 0) {
        plan->n_unique_misses = 0;
        return;
    }
    const uint32_t target = *d_round_seq;
    uint32_t seen = 0;
    do {
        seen = *reinterpret_cast<const volatile uint32_t*>(&db_layer->host_done);
    } while (seen != target && seen != kDoorbellError);
    if (seen == kDoorbellError) {
        plan->n_unique_misses = 0;
        return;
    }
    __threadfence_system();
    const int nu = *reinterpret_cast<const volatile int*>(&db_layer->n_updates);
    for (int i = 0; i < nu; ++i) {
        const int x = *reinterpret_cast<const volatile int*>(&db_layer->updates[i].x);
        const int y = *reinterpret_cast<const volatile int*>(&db_layer->updates[i].y);
        d_row_of[x] = y;
    }
    __threadfence();
    const int nm_db = *reinterpret_cast<const volatile int*>(&db_layer->n_misses);
    int nm_u = 0;
    for (int slot = 0; slot < count; ++slot) {
        if (hit_rows[slot] >= 0) continue;
        const int exp = exp_ids[slot];
        int row = layer_row_of[exp];
        if (row < 0) {
            for (int j = 0; j < nm_db; ++j) {
                if (*reinterpret_cast<const volatile int*>(&db_layer->miss_experts[j]) == exp) {
                    row = *reinterpret_cast<const volatile int*>(&db_layer->miss_rows[j]);
                    break;
                }
            }
        }
        if (row < 0) continue;
        int found = -1;
        for (int u = 0; u < nm_u; ++u) {
            if (plan->u_miss_row[u] == row) {
                found = u;
                break;
            }
        }
        if (found >= 0) {
            const int c = plan->u_miss_count[found];
            if (c < kSmallBatch) {
                plan->u_miss_slots[found * kSmallBatch + c] = slot;
                plan->u_miss_count[found] = c + 1;
            }
        } else {
            plan->u_miss_row[nm_u] = row;
            plan->u_miss_count[nm_u] = 1;
            plan->u_miss_slots[nm_u * kSmallBatch] = slot;
            ++nm_u;
        }
    }
    plan->n_unique_misses = nm_u;
}

__global__ void doorbell_finish_kernel(HostDoorbell* __restrict__ db, const uint32_t* __restrict__ d_round_seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&db->finish_seq) = *d_round_seq;
    }
}

template <Quant Q, int MAX_NT>
__device__ __forceinline__ void moe_grouped_gate_up_exec(const uint8_t* __restrict__ g_row,
                                                         const uint8_t* __restrict__ u_row,
                                                         const float* __restrict__ hidden,
                                                         const int* __restrict__ slots_ptr,
                                                         int n_slots,
                                                         float* __restrict__ moe_mid,
                                                         int row, int K, int ff_dim, int k_used,
                                                         int lane, bool share_input) {
    for (int off = 0; off < n_slots; ) {
        const int rem = n_slots - off;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const int s2 = slots_ptr[off + 2], s3 = slots_ptr[off + 3];
                const float* xs[4] = {
                    hidden + size_t(s0 / k_used) * K, hidden + size_t(s1 / k_used) * K,
                    hidden + size_t(s2 / k_used) * K, hidden + size_t(s3 / k_used) * K,
                };
                float g[4], u[4];
                dot_gate_up_multi<Q, 4>(g_row, u_row, xs, K, lane, share_input, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                    moe_mid[size_t(s2) * ff_dim + row] = (g[2] * d_sigmoid(g[2])) * u[2];
                    moe_mid[size_t(s3) * ff_dim + row] = (g[3] * d_sigmoid(g[3])) * u[3];
                }
                off += 4;
                continue;
            }
            if (rem == 3) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1], s2 = slots_ptr[off + 2];
                const float* xs[3] = {
                    hidden + size_t(s0 / k_used) * K,
                    hidden + size_t(s1 / k_used) * K,
                    hidden + size_t(s2 / k_used) * K,
                };
                float g[3], u[3];
                dot_gate_up_multi<Q, 3>(g_row, u_row, xs, K, lane, share_input, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                    moe_mid[size_t(s2) * ff_dim + row] = (g[2] * d_sigmoid(g[2])) * u[2];
                }
                off += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const float* xs[2] = {
                    hidden + size_t(s0 / k_used) * K,
                    hidden + size_t(s1 / k_used) * K,
                };
                float g[2], u[2];
                dot_gate_up_multi<Q, 2>(g_row, u_row, xs, K, lane, share_input, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                }
                off += 2;
                continue;
            }
        }
        const int s0 = slots_ptr[off];
        const float* xs[1] = {hidden + size_t(s0 / k_used) * K};
        float g[1], u[1];
        dot_gate_up_multi<Q, 1>(g_row, u_row, xs, K, lane, share_input, g, u);
        if (lane == 0) moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
        off += 1;
    }
}

template <Quant Q, int MAX_NT>
__device__ __forceinline__ void moe_grouped_down_exec(const uint8_t* __restrict__ w_row,
                                                      const float* __restrict__ moe_mid,
                                                      const int* __restrict__ slots_ptr,
                                                      int n_slots,
                                                      float* __restrict__ down_parts,
                                                      int row, int ff_dim, int width, int lane) {
    for (int off = 0; off < n_slots; ) {
        const int rem = n_slots - off;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const int s2 = slots_ptr[off + 2], s3 = slots_ptr[off + 3];
                const float* xs[4] = {
                    moe_mid + size_t(s0) * ff_dim, moe_mid + size_t(s1) * ff_dim,
                    moe_mid + size_t(s2) * ff_dim, moe_mid + size_t(s3) * ff_dim,
                };
                float v[4];
                dot_quant_rows<Q, 4>(w_row, xs, ff_dim, lane, 0, 1, v);
                if (lane == 0) {
                    down_parts[size_t(s0) * width + row] = v[0];
                    down_parts[size_t(s1) * width + row] = v[1];
                    down_parts[size_t(s2) * width + row] = v[2];
                    down_parts[size_t(s3) * width + row] = v[3];
                }
                off += 4;
                continue;
            }
            if (rem == 3) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1], s2 = slots_ptr[off + 2];
                const float* xs[3] = {
                    moe_mid + size_t(s0) * ff_dim,
                    moe_mid + size_t(s1) * ff_dim,
                    moe_mid + size_t(s2) * ff_dim,
                };
                float v[3];
                dot_quant_rows<Q, 3>(w_row, xs, ff_dim, lane, 0, 1, v);
                if (lane == 0) {
                    down_parts[size_t(s0) * width + row] = v[0];
                    down_parts[size_t(s1) * width + row] = v[1];
                    down_parts[size_t(s2) * width + row] = v[2];
                }
                off += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const float* xs[2] = {
                    moe_mid + size_t(s0) * ff_dim,
                    moe_mid + size_t(s1) * ff_dim,
                };
                float v[2];
                dot_quant_rows<Q, 2>(w_row, xs, ff_dim, lane, 0, 1, v);
                if (lane == 0) {
                    down_parts[size_t(s0) * width + row] = v[0];
                    down_parts[size_t(s1) * width + row] = v[1];
                }
                off += 2;
                continue;
            }
        }
        const int s0 = slots_ptr[off];
        const float v = dot_quant_row_warp<Q>(w_row, moe_mid + size_t(s0) * ff_dim, ff_dim, lane);
        if (lane == 0) down_parts[size_t(s0) * width + row] = v;
        off += 1;
    }
}

template <Quant Q, int MAX_NT>
__global__ void moe_sep_gate_up_grouped_hit_kernel(const uint8_t* __restrict__ gate_exps, size_t g_row_bytes, size_t g_exp_bytes,
                                                   const uint8_t* __restrict__ up_exps, size_t u_row_bytes, size_t u_exp_bytes,
                                                   const float* __restrict__ hidden,
                                                   const MoeLayerPlan* __restrict__ plan,
                                                   float* __restrict__ moe_mid,
                                                   int K, int ff_dim, int k_used, bool share_input) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int slot_row = plan->u_hit_row[u];
    const uint8_t* g_row = gate_exps + size_t(slot_row) * g_exp_bytes + size_t(row) * g_row_bytes;
    const uint8_t* u_row = up_exps + size_t(slot_row) * u_exp_bytes + size_t(row) * u_row_bytes;
    moe_grouped_gate_up_exec<Q, MAX_NT>(g_row, u_row, hidden, plan->u_hit_slots + u * kSmallBatch,
                                        plan->u_hit_count[u], moe_mid, row, K, ff_dim, k_used, threadIdx.x, share_input);
}

template <Quant Q, int MAX_NT>
__global__ void moe_fused_gate_up_grouped_hit_kernel(const uint8_t* __restrict__ gate_up_exps, size_t row_bytes, size_t exp_bytes,
                                                     const float* __restrict__ hidden,
                                                     const MoeLayerPlan* __restrict__ plan,
                                                     float* __restrict__ moe_mid,
                                                     int K, int ff_dim, int k_used, bool share_input) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const uint8_t* base = gate_up_exps + size_t(plan->u_hit_row[u]) * exp_bytes;
    moe_grouped_gate_up_exec<Q, MAX_NT>(base + size_t(row) * row_bytes, base + size_t(row + ff_dim) * row_bytes,
                                        hidden, plan->u_hit_slots + u * kSmallBatch,
                                        plan->u_hit_count[u], moe_mid, row, K, ff_dim, k_used, threadIdx.x, share_input);
}

template <Quant Q, int MAX_NT>
__global__ void moe_down_parts_grouped_hit_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t exp_bytes,
                                                  const float* __restrict__ moe_mid,
                                                  const MoeLayerPlan* __restrict__ plan,
                                                  float* __restrict__ down_parts,
                                                  int ff_dim, int width) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const uint8_t* w_row = down_exps + size_t(plan->u_hit_row[u]) * exp_bytes + size_t(row) * row_bytes;
    moe_grouped_down_exec<Q, MAX_NT>(w_row, moe_mid, plan->u_hit_slots + u * kSmallBatch,
                                     plan->u_hit_count[u], down_parts, row, ff_dim, width, threadIdx.x);
}

template <Quant Q, int MAX_NT>
__global__ void moe_sep_gate_up_grouped_miss_kernel(const uint8_t* __restrict__ gate_exps, size_t g_row_bytes, size_t g_exp_bytes,
                                                    const uint8_t* __restrict__ up_exps, size_t u_row_bytes, size_t u_exp_bytes,
                                                    const float* __restrict__ hidden,
                                                    const MoeLayerPlan* __restrict__ plan,
                                                    float* __restrict__ moe_mid,
                                                    int K, int ff_dim, int k_used, bool share_input) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * ff_dim;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / ff_dim;
        const int row = task - u * ff_dim;
        const int slot_row = plan->u_miss_row[u];
        const uint8_t* g_row = gate_exps + size_t(slot_row) * g_exp_bytes + size_t(row) * g_row_bytes;
        const uint8_t* u_row = up_exps + size_t(slot_row) * u_exp_bytes + size_t(row) * u_row_bytes;
        moe_grouped_gate_up_exec<Q, MAX_NT>(g_row, u_row, hidden, plan->u_miss_slots + u * kSmallBatch,
                                            plan->u_miss_count[u], moe_mid, row, K, ff_dim, k_used, threadIdx.x, share_input);
    }
}

template <Quant Q, int MAX_NT>
__global__ void moe_fused_gate_up_grouped_miss_kernel(const uint8_t* __restrict__ gate_up_exps, size_t row_bytes, size_t exp_bytes,
                                                      const float* __restrict__ hidden,
                                                      const MoeLayerPlan* __restrict__ plan,
                                                      float* __restrict__ moe_mid,
                                                      int K, int ff_dim, int k_used, bool share_input) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * ff_dim;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / ff_dim;
        const int row = task - u * ff_dim;
        const uint8_t* base = gate_up_exps + size_t(plan->u_miss_row[u]) * exp_bytes;
        moe_grouped_gate_up_exec<Q, MAX_NT>(base + size_t(row) * row_bytes, base + size_t(row + ff_dim) * row_bytes,
                                            hidden, plan->u_miss_slots + u * kSmallBatch,
                                            plan->u_miss_count[u], moe_mid, row, K, ff_dim, k_used, threadIdx.x, share_input);
    }
}

template <Quant Q, int MAX_NT>
__global__ void moe_down_parts_grouped_miss_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t exp_bytes,
                                                   const float* __restrict__ moe_mid,
                                                   const MoeLayerPlan* __restrict__ plan,
                                                   float* __restrict__ down_parts,
                                                   int ff_dim, int width) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * width;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / width;
        const int row = task - u * width;
        const uint8_t* w_row = down_exps + size_t(plan->u_miss_row[u]) * exp_bytes + size_t(row) * row_bytes;
        moe_grouped_down_exec<Q, MAX_NT>(w_row, moe_mid, plan->u_miss_slots + u * kSmallBatch,
                                         plan->u_miss_count[u], down_parts, row, ff_dim, width, threadIdx.x);
    }
}

// Fast low-bit IQ x Q8_1 __dp4a routed-expert kernels (IQ2_XXS/XS/S, IQ3_S, IQ1_M, IQ3_XXS, IQ4_XS).
__host__ __device__ constexpr bool is_iq_dp4a_type(uint32_t q) {
    return iq_lowbit::is_type(q) || q == QUANT_IQ3_XXS || q == QUANT_IQ4_XS;
}

__host__ __device__ constexpr int iq_dp4a_block_bytes(uint32_t q) {
    return q == QUANT_IQ3_XXS ? 98 : q == QUANT_IQ4_XS ? 136 : iq_lowbit::block_bytes(q);
}

__device__ __forceinline__ int32_t pack_iq4nl_4(uint32_t q) {
    uint32_t r = static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[q & 15u]));
    r |= static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[(q >> 8) & 15u])) << 8;
    r |= static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[(q >> 16) & 15u])) << 16;
    r |= static_cast<uint32_t>(static_cast<uint8_t>(kIQ4NLValues[(q >> 24) & 15u])) << 24;
    return static_cast<int32_t>(r);
}

template <Quant Q>
__device__ __forceinline__ void decode8_iq_i8(const uint8_t* __restrict__ blk, int g8,
                                              float& db, int32_t& w0, int32_t& w1, float& delta) {
    if constexpr (iq_lowbit::is_type(Q)) {
        iq_lowbit::decode8_i8<Q>(blk, g8, db, w0, w1, delta);
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const int ib32 = g8 >> 2, l = g8 & 3;
        const float d = iq_lowbit::ld_half_aligned2(blk);
        const uint32_t sh = iq_lowbit::ld_u16_aligned2(blk + 2);
        const int ls = ((blk[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 15) | (int((sh >> (2 * ib32)) & 3u) << 4);
        db = d * static_cast<float>(ls - 32);
        const uint32_t shift = (l & 2) ? 4u : 0u;
        const uint8_t* qp = blk + 8 + 16 * ib32 + 8 * (l & 1);
        const uint32_t q0 = (uint32_t(iq_lowbit::ld_u16_aligned2(qp)) |
                             (uint32_t(iq_lowbit::ld_u16_aligned2(qp + 2)) << 16)) >> shift;
        const uint32_t q1 = (uint32_t(iq_lowbit::ld_u16_aligned2(qp + 4)) |
                             (uint32_t(iq_lowbit::ld_u16_aligned2(qp + 6)) << 16)) >> shift;
        w0 = pack_iq4nl_4(q0);
        w1 = pack_iq4nl_4(q1);
        delta = 0.0f;
    } else {
        static_assert(Q == QUANT_IQ3_XXS);
        const int ib32 = g8 >> 2, l = g8 & 3;
        const float d = iq_lowbit::ld_half_aligned2(blk);
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
        const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
        db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t signs = iq_signs8_dev((aux >> (7 * l)) & 127u);
        const uint32_t qp = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * g8);
        w0 = iq_lowbit::sign_u8x4_i8(__ldg(kIQ3XXSGrid + (qp & 0xFFu)), signs);
        w1 = iq_lowbit::sign_u8x4_i8(__ldg(kIQ3XXSGrid + (qp >> 8)), signs >> 4);
        delta = 0.0f;
    }
}

// IQ x Q8_1 __dp4a multi-slot dot product (used by grouped MoE down projection).
template <Quant Q, int NT>
__device__ __forceinline__ void dot_iq_q8_1_rows(const uint8_t* __restrict__ w_row,
                                                 const int8_t* __restrict__ xq_base,
                                                 const __half2* __restrict__ xds_base,
                                                 const int slot_ids[NT],
                                                 int K, int lane, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int ib32 = lane >> 2;
    const int lane_off = lane << 3;
    constexpr int bb = iq_dp4a_block_bytes(Q);

    for (int b = 0; b < nb; ++b) {
        const int x_off = (b << 8) + lane_off;
        const int sb = (b << 3) + ib32;
        float db, delta;
        int32_t w0, w1;
        decode8_iq_i8<Q>(w_row + size_t(b) * bb, lane, db, w0, w1, delta);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t sidx = size_t(slot_ids[t]);
            const int2 xv = *reinterpret_cast<const int2*>(xq_base + sidx * K + x_off);
            const float dx = __low2float(xds_base[sidx * K_blks + sb]);
            int acc = __dp4a(w0, xv.x, 0);
            acc = __dp4a(w1, xv.y, acc);
            if constexpr (Q == QUANT_IQ1_M) {
                int xs = __dp4a(0x01010101, xv.x, 0);
                xs = __dp4a(0x01010101, xv.y, xs);
                sum[t] = fmaf(db * dx, fmaf(delta, static_cast<float>(xs), static_cast<float>(acc)), sum[t]);
            } else {
                sum[t] = fmaf(db * dx, static_cast<float>(acc), sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

static constexpr int kMaxSmemGateUpRowBytes = 1280;
static constexpr int kMaxSmemDownRowBytes   = 640;

// Coalesced streaming load of one 4-byte-aligned quantized weight row into warp-private shared memory.
// Issues full 128B PCIe cache-line reads via __ldcs without polluting L1/L2, then lets format decoders
// read arbitrary 1B/2B fields from smem at 1-cycle latency.
__device__ __forceinline__ void ldcs_row_to_smem(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                 int row_bytes, int lane) {
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    const int n32 = row_bytes >> 2;
    for (int i = lane; i < n32; i += 32) {
        d32[i] = __ldcs(s32 + i);
    }
    __syncwarp();
}

// Fused gate + up __dp4a dot product reading d_hidden_q8/d_hidden_ds ONCE for both gate and up across NT tokens.
template <Quant Q, int NT>
__device__ __forceinline__ void dot_iq_q8_1_gate_up_rows(const uint8_t* __restrict__ g_row,
                                                         const uint8_t* __restrict__ u_row,
                                                         const int8_t* __restrict__ xq_base,
                                                         const __half2* __restrict__ xds_base,
                                                         const int tok_ids[NT],
                                                         int K, int lane,
                                                         float g_out[NT], float u_out[NT]) {
    float g_sum[NT], u_sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { g_sum[t] = 0.0f; u_sum[t] = 0.0f; }

    const int nb = K >> 8;
    const int K_blks = K >> 5;
    const int ib32 = lane >> 2;
    const int lane_off = lane << 3;
    constexpr int bb = iq_dp4a_block_bytes(Q);

    for (int b = 0; b < nb; ++b) {
        const int x_off = (b << 8) + lane_off;
        const int sb = (b << 3) + ib32;
        int2 xv[NT];
        float dx[NT];
        int xsum[Q == QUANT_IQ1_M ? NT : 1];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const size_t tidx = size_t(tok_ids[t]);
            xv[t] = *reinterpret_cast<const int2*>(xq_base + tidx * K + x_off);
            dx[t] = __low2float(xds_base[tidx * K_blks + sb]);
            if constexpr (Q == QUANT_IQ1_M) {
                int xs = __dp4a(0x01010101, xv[t].x, 0);
                xsum[t] = __dp4a(0x01010101, xv[t].y, xs);
            }
        }
        {
            float db, delta;
            int32_t w0, w1;
            decode8_iq_i8<Q>(g_row + size_t(b) * bb, lane, db, w0, w1, delta);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int acc = __dp4a(w0, xv[t].x, 0);
                acc = __dp4a(w1, xv[t].y, acc);
                if constexpr (Q == QUANT_IQ1_M) {
                    g_sum[t] = fmaf(db * dx[t], fmaf(delta, static_cast<float>(xsum[t]), static_cast<float>(acc)), g_sum[t]);
                } else {
                    g_sum[t] = fmaf(db * dx[t], static_cast<float>(acc), g_sum[t]);
                }
            }
        }
        {
            float db, delta;
            int32_t w0, w1;
            decode8_iq_i8<Q>(u_row + size_t(b) * bb, lane, db, w0, w1, delta);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int acc = __dp4a(w0, xv[t].x, 0);
                acc = __dp4a(w1, xv[t].y, acc);
                if constexpr (Q == QUANT_IQ1_M) {
                    u_sum[t] = fmaf(db * dx[t], fmaf(delta, static_cast<float>(xsum[t]), static_cast<float>(acc)), u_sum[t]);
                } else {
                    u_sum[t] = fmaf(db * dx[t], static_cast<float>(acc), u_sum[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        g_out[t] = warp_reduce_sum(g_sum[t]);
        u_out[t] = warp_reduce_sum(u_sum[t]);
    }
}

template <Quant Q, int MAX_NT>
__device__ __forceinline__ void moe_grouped_gate_up_iq_q8_exec(const uint8_t* __restrict__ g_row,
                                                               const uint8_t* __restrict__ u_row,
                                                               const int8_t* __restrict__ hidden_q,
                                                               const __half2* __restrict__ hidden_ds,
                                                               const int* __restrict__ slots_ptr,
                                                               int n_slots,
                                                               float* __restrict__ moe_mid,
                                                               int row, int K, int ff_dim, int k_used, int lane) {
    for (int off = 0; off < n_slots; ) {
        const int rem = n_slots - off;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const int s2 = slots_ptr[off + 2], s3 = slots_ptr[off + 3];
                const int tids[4] = {s0 / k_used, s1 / k_used, s2 / k_used, s3 / k_used};
                float g[4], u[4];
                dot_iq_q8_1_gate_up_rows<Q, 4>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                    moe_mid[size_t(s2) * ff_dim + row] = (g[2] * d_sigmoid(g[2])) * u[2];
                    moe_mid[size_t(s3) * ff_dim + row] = (g[3] * d_sigmoid(g[3])) * u[3];
                }
                off += 4;
                continue;
            }
            if (rem == 3) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1], s2 = slots_ptr[off + 2];
                const int tids[3] = {s0 / k_used, s1 / k_used, s2 / k_used};
                float g[3], u[3];
                dot_iq_q8_1_gate_up_rows<Q, 3>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                    moe_mid[size_t(s2) * ff_dim + row] = (g[2] * d_sigmoid(g[2])) * u[2];
                }
                off += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const int tids[2] = {s0 / k_used, s1 / k_used};
                float g[2], u[2];
                dot_iq_q8_1_gate_up_rows<Q, 2>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                }
                off += 2;
                continue;
            }
        }
        const int s0 = slots_ptr[off];
        const int tids[1] = {s0 / k_used};
        float g[1], u[1];
        dot_iq_q8_1_gate_up_rows<Q, 1>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
        if (lane == 0) moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
        off += 1;
    }
}

template <Quant Q, int MAX_NT>
__global__ void moe_gate_up_grouped_hit_iq_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                     const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                     const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                     const MoeLayerPlan* __restrict__ plan,
                                                     float* __restrict__ moe_mid,
                                                     int K, int ff_dim, int k_used) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const size_t slot_row = size_t(plan->u_hit_row[u]);
    const uint8_t* g_row = gate_exps + slot_row * g_eb + size_t(row) * g_rb;
    const uint8_t* u_row = up_exps + slot_row * u_eb + size_t(row) * u_rb;
    moe_grouped_gate_up_iq_q8_exec<Q, MAX_NT>(g_row, u_row, hidden_q, hidden_ds,
                                              plan->u_hit_slots + u * kSmallBatch, plan->u_hit_count[u],
                                              moe_mid, row, K, ff_dim, k_used, threadIdx.x);
}

template <Quant Q, int MAX_NT>
__global__ void moe_gate_up_grouped_miss_iq_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                      const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                      const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                      const MoeLayerPlan* __restrict__ plan,
                                                      float* __restrict__ moe_mid,
                                                      int K, int ff_dim, int k_used) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * ff_dim;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / ff_dim;
        const int row = task - u * ff_dim;
        const size_t slot_row = size_t(plan->u_miss_row[u]);
        const uint8_t* g_row = gate_exps + slot_row * g_eb + size_t(row) * g_rb;
        const uint8_t* u_row = up_exps + slot_row * u_eb + size_t(row) * u_rb;
        moe_grouped_gate_up_iq_q8_exec<Q, MAX_NT>(g_row, u_row, hidden_q, hidden_ds,
                                                  plan->u_miss_slots + u * kSmallBatch, plan->u_miss_count[u],
                                                  moe_mid, row, K, ff_dim, k_used, threadIdx.x);
    }
}

template <Quant Q, bool WANT_HIT>
__global__ void moe_gate_up_filtered_iq_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                  const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                  const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                  const int* __restrict__ exp_ids, const float* __restrict__ exp_w,
                                                  const int* __restrict__ hit_rows, const int* __restrict__ layer_row_of,
                                                  float* __restrict__ moe_mid, int K, int ff_dim, int k_used) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int hrow = hit_rows[slot];
    if constexpr (WANT_HIT) {
        if (hrow < 0) return;
    } else {
        if (hrow >= 0) return;
    }
    if (exp_w && exp_w[slot] == 0.0f) return;
    const int slot_row = WANT_HIT ? hrow : layer_row_of[exp_ids[slot]];
    if (slot_row < 0) return;
    const int tids[1] = {slot / k_used};
    float g[1], u[1];
    dot_iq_q8_1_gate_up_rows<Q, 1>(gate_exps + size_t(slot_row) * g_eb + size_t(row) * g_rb,
                                   up_exps + size_t(slot_row) * u_eb + size_t(row) * u_rb,
                                   hidden_q, hidden_ds, tids, K, threadIdx.x, g, u);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
}

template <bool WANT_HIT>
__global__ void moe_gate_up_filtered_q4k_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                   const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                   const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                   const int* __restrict__ exp_ids, const float* __restrict__ exp_w,
                                                   const int* __restrict__ hit_rows, const int* __restrict__ layer_row_of,
                                                   float* __restrict__ moe_mid, int K, int ff_dim, int k_used) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int hrow = hit_rows[slot];
    if constexpr (WANT_HIT) {
        if (hrow < 0) return;
    } else {
        if (hrow >= 0) return;
    }
    if (exp_w && exp_w[slot] == 0.0f) return;
    const int slot_row = WANT_HIT ? hrow : layer_row_of[exp_ids[slot]];
    if (slot_row < 0) return;
    const int tids[1] = {slot / k_used};
    float g[1], u[1];
    dot_q4k_q8_1_gate_up_rows<1>(gate_exps + size_t(slot_row) * g_eb + size_t(row) * g_rb,
                                 up_exps + size_t(slot_row) * u_eb + size_t(row) * u_rb,
                                 hidden_q, hidden_ds, tids, K, threadIdx.x, g, u);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
}

template <Quant Q, int MAX_NT>
__global__ void moe_grouped_gate_up_iq_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                 const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                 const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                 const int* __restrict__ exp_offsets, const int* __restrict__ bucket_tok,
                                                 float* __restrict__ moe_mid, int K, int ff_dim,
                                                 const int* __restrict__ slot_of,
                                                 const int* __restrict__ active_experts, const int* __restrict__ n_active) {
    if (blockIdx.y >= *n_active) return;
    const int exp = active_experts[blockIdx.y];
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_row = gate_exps + e_idx * g_eb + size_t(row) * g_rb;
    const uint8_t* u_row = up_exps + e_idx * u_eb + size_t(row) * u_rb;
    for (int t = start; t < end; ) {
        const int rem = end - t;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int tids[4] = {bucket_tok[t], bucket_tok[t + 1], bucket_tok[t + 2], bucket_tok[t + 3]};
                float g[4], u[4];
                dot_iq_q8_1_gate_up_rows<Q, 4>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
                }
                t += 4;
                continue;
            }
            if (rem == 3) {
                const int tids[3] = {bucket_tok[t], bucket_tok[t + 1], bucket_tok[t + 2]};
                float g[3], u[3];
                dot_iq_q8_1_gate_up_rows<Q, 3>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
                }
                t += 3;
                continue;
            }
        }
        if (rem >= 2) {
            const int tids[2] = {bucket_tok[t], bucket_tok[t + 1]};
            float g[2], u[2];
            dot_iq_q8_1_gate_up_rows<Q, 2>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
            if (lane == 0) {
                moe_mid[size_t(t + 0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                moe_mid[size_t(t + 1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
            }
            t += 2;
        } else {
            const int tids[1] = {bucket_tok[t]};
            float g[1], u[1];
            dot_iq_q8_1_gate_up_rows<Q, 1>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
            if (lane == 0) moe_mid[size_t(t) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
            t += 1;
        }
    }
}

template <Quant Q, int MAX_NT>
__device__ __forceinline__ void moe_grouped_down_iq_q8_exec(const uint8_t* __restrict__ w_row,
                                                            const int8_t* __restrict__ mid_q,
                                                            const __half2* __restrict__ mid_ds,
                                                            const int* __restrict__ slots_ptr,
                                                            int n_slots,
                                                            float* __restrict__ down_parts,
                                                            int row, int ff_dim, int width, int lane) {
    for (int off = 0; off < n_slots; ) {
        const int rem = n_slots - off;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int sids[4] = {slots_ptr[off + 0], slots_ptr[off + 1], slots_ptr[off + 2], slots_ptr[off + 3]};
                float v[4];
                dot_iq_q8_1_rows<Q, 4>(w_row, mid_q, mid_ds, sids, ff_dim, lane, v);
                if (lane == 0) {
                    down_parts[size_t(sids[0]) * width + row] = v[0];
                    down_parts[size_t(sids[1]) * width + row] = v[1];
                    down_parts[size_t(sids[2]) * width + row] = v[2];
                    down_parts[size_t(sids[3]) * width + row] = v[3];
                }
                off += 4;
                continue;
            }
            if (rem == 3) {
                const int sids[3] = {slots_ptr[off + 0], slots_ptr[off + 1], slots_ptr[off + 2]};
                float v[3];
                dot_iq_q8_1_rows<Q, 3>(w_row, mid_q, mid_ds, sids, ff_dim, lane, v);
                if (lane == 0) {
                    down_parts[size_t(sids[0]) * width + row] = v[0];
                    down_parts[size_t(sids[1]) * width + row] = v[1];
                    down_parts[size_t(sids[2]) * width + row] = v[2];
                }
                off += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                const int sids[2] = {slots_ptr[off + 0], slots_ptr[off + 1]};
                float v[2];
                dot_iq_q8_1_rows<Q, 2>(w_row, mid_q, mid_ds, sids, ff_dim, lane, v);
                if (lane == 0) {
                    down_parts[size_t(sids[0]) * width + row] = v[0];
                    down_parts[size_t(sids[1]) * width + row] = v[1];
                }
                off += 2;
                continue;
            }
        }
        const int sids[1] = {slots_ptr[off]};
        float v[1];
        dot_iq_q8_1_rows<Q, 1>(w_row, mid_q, mid_ds, sids, ff_dim, lane, v);
        if (lane == 0) down_parts[size_t(sids[0]) * width + row] = v[0];
        off += 1;
    }
}

template <int MAX_NT>
__device__ __forceinline__ void moe_grouped_gate_up_q4k_q8_exec(const uint8_t* __restrict__ g_row,
                                                                const uint8_t* __restrict__ u_row,
                                                                const int8_t* __restrict__ hidden_q,
                                                                const __half2* __restrict__ hidden_ds,
                                                                const int* __restrict__ slots_ptr,
                                                                int n_slots,
                                                                float* __restrict__ moe_mid,
                                                                int row, int K, int ff_dim, int k_used, int lane) {
    for (int off = 0; off < n_slots; ) {
        const int rem = n_slots - off;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const int s2 = slots_ptr[off + 2], s3 = slots_ptr[off + 3];
                const int tids[4] = {s0 / k_used, s1 / k_used, s2 / k_used, s3 / k_used};
                float g[4], u[4];
                dot_q4k_q8_1_gate_up_rows<4>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                    moe_mid[size_t(s2) * ff_dim + row] = (g[2] * d_sigmoid(g[2])) * u[2];
                    moe_mid[size_t(s3) * ff_dim + row] = (g[3] * d_sigmoid(g[3])) * u[3];
                }
                off += 4;
                continue;
            }
            if (rem == 3) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1], s2 = slots_ptr[off + 2];
                const int tids[3] = {s0 / k_used, s1 / k_used, s2 / k_used};
                float g[3], u[3];
                dot_q4k_q8_1_gate_up_rows<3>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                    moe_mid[size_t(s2) * ff_dim + row] = (g[2] * d_sigmoid(g[2])) * u[2];
                }
                off += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                const int s0 = slots_ptr[off + 0], s1 = slots_ptr[off + 1];
                const int tids[2] = {s0 / k_used, s1 / k_used};
                float g[2], u[2];
                dot_q4k_q8_1_gate_up_rows<2>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
                if (lane == 0) {
                    moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                    moe_mid[size_t(s1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
                }
                off += 2;
                continue;
            }
        }
        const int s0 = slots_ptr[off];
        const int tids[1] = {s0 / k_used};
        float g[1], u[1];
        dot_q4k_q8_1_gate_up_rows<1>(g_row, u_row, hidden_q, hidden_ds, tids, K, lane, g, u);
        if (lane == 0) moe_mid[size_t(s0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
        off += 1;
    }
}

template <int MAX_NT>
__device__ __forceinline__ void moe_grouped_down_q4k_q8_exec(const uint8_t* __restrict__ w_row,
                                                             const int8_t* __restrict__ mid_q,
                                                             const __half2* __restrict__ mid_ds,
                                                             const int* __restrict__ slots_ptr,
                                                             int n_slots,
                                                             float* __restrict__ down_parts,
                                                             int row, int ff_dim, int width, int lane) {
    for (int off = 0; off < n_slots; ) {
        const int rem = n_slots - off;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                const int sids[4] = {slots_ptr[off + 0], slots_ptr[off + 1], slots_ptr[off + 2], slots_ptr[off + 3]};
                float v[4];
                dot_q4k_q8_1_rows<4, false>(w_row, mid_q, mid_ds, sids, 0, ff_dim, lane, v);
                if (lane == 0) {
                    down_parts[size_t(sids[0]) * width + row] = v[0];
                    down_parts[size_t(sids[1]) * width + row] = v[1];
                    down_parts[size_t(sids[2]) * width + row] = v[2];
                    down_parts[size_t(sids[3]) * width + row] = v[3];
                }
                off += 4;
                continue;
            }
            if (rem == 3) {
                const int sids[3] = {slots_ptr[off + 0], slots_ptr[off + 1], slots_ptr[off + 2]};
                float v[3];
                dot_q4k_q8_1_rows<3, false>(w_row, mid_q, mid_ds, sids, 0, ff_dim, lane, v);
                if (lane == 0) {
                    down_parts[size_t(sids[0]) * width + row] = v[0];
                    down_parts[size_t(sids[1]) * width + row] = v[1];
                    down_parts[size_t(sids[2]) * width + row] = v[2];
                }
                off += 3;
                continue;
            }
        }
        if constexpr (MAX_NT >= 2) {
            if (rem >= 2) {
                const int sids[2] = {slots_ptr[off + 0], slots_ptr[off + 1]};
                float v[2];
                dot_q4k_q8_1_rows<2, false>(w_row, mid_q, mid_ds, sids, 0, ff_dim, lane, v);
                if (lane == 0) {
                    down_parts[size_t(sids[0]) * width + row] = v[0];
                    down_parts[size_t(sids[1]) * width + row] = v[1];
                }
                off += 2;
                continue;
            }
        }
        const int sids[1] = {slots_ptr[off]};
        float v[1];
        dot_q4k_q8_1_rows<1, false>(w_row, mid_q, mid_ds, sids, 0, ff_dim, lane, v);
        if (lane == 0) down_parts[size_t(sids[0]) * width + row] = v[0];
        off += 1;
    }
}

// Unified zero-copy slab kernels: handle VRAM hits directly and mapped host misses via coalesced
// 128B __ldcs staging into warp-private shared memory, inside a single uninterrupted kernel launch.
template <int MAX_NT>
__global__ void moe_gate_up_grouped_hit_q4k_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                      const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                      const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                      const MoeLayerPlan* __restrict__ plan,
                                                      float* __restrict__ moe_mid,
                                                      int K, int ff_dim, int k_used) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const size_t slot_row = size_t(plan->u_hit_row[u]);
    const uint8_t* g_row = gate_exps + slot_row * g_eb + size_t(row) * g_rb;
    const uint8_t* u_row = up_exps + slot_row * u_eb + size_t(row) * u_rb;
    moe_grouped_gate_up_q4k_q8_exec<MAX_NT>(g_row, u_row, hidden_q, hidden_ds,
                                            plan->u_hit_slots + u * kSmallBatch, plan->u_hit_count[u],
                                            moe_mid, row, K, ff_dim, k_used, threadIdx.x);
}

template <int MAX_NT>
__global__ void moe_gate_up_grouped_miss_q4k_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                       const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                       const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                       const MoeLayerPlan* __restrict__ plan,
                                                       float* __restrict__ moe_mid,
                                                       int K, int ff_dim, int k_used) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * ff_dim;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / ff_dim;
        const int row = task - u * ff_dim;
        const size_t slot_row = size_t(plan->u_miss_row[u]);
        const uint8_t* g_row = gate_exps + slot_row * g_eb + size_t(row) * g_rb;
        const uint8_t* u_row = up_exps + slot_row * u_eb + size_t(row) * u_rb;
        moe_grouped_gate_up_q4k_q8_exec<MAX_NT>(g_row, u_row, hidden_q, hidden_ds,
                                                plan->u_miss_slots + u * kSmallBatch, plan->u_miss_count[u],
                                                moe_mid, row, K, ff_dim, k_used, threadIdx.x);
    }
}

template <Quant Q, int MAX_NT>
__global__ void moe_down_parts_grouped_hit_iq_q8_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t exp_bytes,
                                                        const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                                        const MoeLayerPlan* __restrict__ plan,
                                                        float* __restrict__ down_parts,
                                                        int ff_dim, int width) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const uint8_t* w_row = down_exps + size_t(plan->u_hit_row[u]) * exp_bytes + size_t(row) * row_bytes;
    moe_grouped_down_iq_q8_exec<Q, MAX_NT>(w_row, mid_q, mid_ds, plan->u_hit_slots + u * kSmallBatch,
                                           plan->u_hit_count[u], down_parts, row, ff_dim, width, threadIdx.x);
}

template <Quant Q, int MAX_NT>
__global__ void moe_down_parts_grouped_miss_iq_q8_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t exp_bytes,
                                                         const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                                         const MoeLayerPlan* __restrict__ plan,
                                                         float* __restrict__ down_parts,
                                                         int ff_dim, int width) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * width;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / width;
        const int row = task - u * width;
        const uint8_t* w_row = down_exps + size_t(plan->u_miss_row[u]) * exp_bytes + size_t(row) * row_bytes;
        moe_grouped_down_iq_q8_exec<Q, MAX_NT>(w_row, mid_q, mid_ds, plan->u_miss_slots + u * kSmallBatch,
                                               plan->u_miss_count[u], down_parts, row, ff_dim, width, threadIdx.x);
    }
}

template <int MAX_NT>
__global__ void moe_down_parts_grouped_hit_q4k_q8_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t exp_bytes,
                                                         const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                                         const MoeLayerPlan* __restrict__ plan,
                                                         float* __restrict__ down_parts,
                                                         int ff_dim, int width) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_hits) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const uint8_t* w_row = down_exps + size_t(plan->u_hit_row[u]) * exp_bytes + size_t(row) * row_bytes;
    moe_grouped_down_q4k_q8_exec<MAX_NT>(w_row, mid_q, mid_ds, plan->u_hit_slots + u * kSmallBatch,
                                         plan->u_hit_count[u], down_parts, row, ff_dim, width, threadIdx.x);
}

template <int MAX_NT>
__global__ void moe_down_parts_grouped_miss_q4k_q8_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t exp_bytes,
                                                          const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                                          const MoeLayerPlan* __restrict__ plan,
                                                          float* __restrict__ down_parts,
                                                          int ff_dim, int width) {
    const int n_u = plan->n_unique_misses;
    if (n_u == 0) return;
    const int total = n_u * width;
    const int stride = gridDim.x * blockDim.y;
    for (int task = blockIdx.x * blockDim.y + threadIdx.y; task < total; task += stride) {
        const int u = task / width;
        const int row = task - u * width;
        const uint8_t* w_row = down_exps + size_t(plan->u_miss_row[u]) * exp_bytes + size_t(row) * row_bytes;
        moe_grouped_down_q4k_q8_exec<MAX_NT>(w_row, mid_q, mid_ds, plan->u_miss_slots + u * kSmallBatch,
                                             plan->u_miss_count[u], down_parts, row, ff_dim, width, threadIdx.x);
    }
}

template <Quant Q, int MAX_NT>
__global__ void moe_gate_up_slab_iq_q8_kernel(size_t up_off, size_t g_rb, size_t u_rb,
                                              const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                              const MoeLayerPlan* __restrict__ plan,
                                              float* __restrict__ moe_mid,
                                              int K, int ff_dim, int k_used) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_all) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const uint8_t* slab = plan->u_slab[u];
    const uint8_t* g_src = slab + size_t(row) * g_rb;
    const uint8_t* u_src = slab + up_off + size_t(row) * u_rb;
    __shared__ __align__(16) uint8_t s_g[4][kMaxSmemGateUpRowBytes];
    __shared__ __align__(16) uint8_t s_u[4][kMaxSmemGateUpRowBytes];
    const bool stage = plan->u_is_host[u] &&
                       g_rb <= kMaxSmemGateUpRowBytes && u_rb <= kMaxSmemGateUpRowBytes &&
                       ((g_rb & 3) == 0) && ((u_rb & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(g_src) & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(u_src) & 3) == 0);
    const uint8_t* g_row = g_src;
    const uint8_t* u_row = u_src;
    if (stage) {
        ldcs_row_to_smem(g_src, s_g[threadIdx.y], static_cast<int>(g_rb), threadIdx.x);
        ldcs_row_to_smem(u_src, s_u[threadIdx.y], static_cast<int>(u_rb), threadIdx.x);
        g_row = s_g[threadIdx.y];
        u_row = s_u[threadIdx.y];
    }
    moe_grouped_gate_up_iq_q8_exec<Q, MAX_NT>(g_row, u_row, hidden_q, hidden_ds,
                                              plan->u_all_slots + u * kSmallBatch, plan->u_all_count[u],
                                              moe_mid, row, K, ff_dim, k_used, threadIdx.x);
}

template <int MAX_NT>
__global__ void moe_gate_up_slab_q4k_q8_kernel(size_t up_off, size_t g_rb, size_t u_rb,
                                               const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                               const MoeLayerPlan* __restrict__ plan,
                                               float* __restrict__ moe_mid,
                                               int K, int ff_dim, int k_used) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_all) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const uint8_t* slab = plan->u_slab[u];
    const uint8_t* g_src = slab + size_t(row) * g_rb;
    const uint8_t* u_src = slab + up_off + size_t(row) * u_rb;
    __shared__ __align__(16) uint8_t s_g[4][kMaxSmemGateUpRowBytes];
    __shared__ __align__(16) uint8_t s_u[4][kMaxSmemGateUpRowBytes];
    const bool stage = plan->u_is_host[u] &&
                       g_rb <= kMaxSmemGateUpRowBytes && u_rb <= kMaxSmemGateUpRowBytes &&
                       ((g_rb & 3) == 0) && ((u_rb & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(g_src) & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(u_src) & 3) == 0);
    const uint8_t* g_row = g_src;
    const uint8_t* u_row = u_src;
    if (stage) {
        ldcs_row_to_smem(g_src, s_g[threadIdx.y], static_cast<int>(g_rb), threadIdx.x);
        ldcs_row_to_smem(u_src, s_u[threadIdx.y], static_cast<int>(u_rb), threadIdx.x);
        g_row = s_g[threadIdx.y];
        u_row = s_u[threadIdx.y];
    }
    moe_grouped_gate_up_q4k_q8_exec<MAX_NT>(g_row, u_row, hidden_q, hidden_ds,
                                            plan->u_all_slots + u * kSmallBatch, plan->u_all_count[u],
                                            moe_mid, row, K, ff_dim, k_used, threadIdx.x);
}

template <Quant Q, int MAX_NT>
__global__ void moe_gate_up_slab_f32_kernel(size_t up_off, size_t g_rb, size_t u_rb,
                                            const float* __restrict__ hidden,
                                            const MoeLayerPlan* __restrict__ plan,
                                            float* __restrict__ moe_mid,
                                            int K, int ff_dim, int k_used, bool share_input) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_all) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const uint8_t* slab = plan->u_slab[u];
    const uint8_t* g_src = slab + size_t(row) * g_rb;
    const uint8_t* u_src = slab + up_off + size_t(row) * u_rb;
    __shared__ __align__(16) uint8_t s_g[4][kMaxSmemGateUpRowBytes];
    __shared__ __align__(16) uint8_t s_u[4][kMaxSmemGateUpRowBytes];
    const bool stage = plan->u_is_host[u] &&
                       g_rb <= kMaxSmemGateUpRowBytes && u_rb <= kMaxSmemGateUpRowBytes &&
                       ((g_rb & 3) == 0) && ((u_rb & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(g_src) & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(u_src) & 3) == 0);
    const uint8_t* g_row = g_src;
    const uint8_t* u_row = u_src;
    if (stage) {
        ldcs_row_to_smem(g_src, s_g[threadIdx.y], static_cast<int>(g_rb), threadIdx.x);
        ldcs_row_to_smem(u_src, s_u[threadIdx.y], static_cast<int>(u_rb), threadIdx.x);
        g_row = s_g[threadIdx.y];
        u_row = s_u[threadIdx.y];
    }
    moe_grouped_gate_up_exec<Q, MAX_NT>(g_row, u_row, hidden, plan->u_all_slots + u * kSmallBatch,
                                        plan->u_all_count[u], moe_mid, row, K, ff_dim, k_used, threadIdx.x, share_input);
}

template <Quant Q, int MAX_NT>
__global__ void moe_down_slab_iq_q8_kernel(size_t dn_off, size_t d_rb,
                                           const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                           const MoeLayerPlan* __restrict__ plan,
                                           float* __restrict__ down_parts,
                                           int ff_dim, int width) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_all) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const uint8_t* w_src = plan->u_slab[u] + dn_off + size_t(row) * d_rb;
    __shared__ __align__(16) uint8_t s_w[8][kMaxSmemDownRowBytes];
    const bool stage = plan->u_is_host[u] &&
                       d_rb <= kMaxSmemDownRowBytes && ((d_rb & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_src) & 3) == 0);
    const uint8_t* w_row = w_src;
    if (stage) {
        ldcs_row_to_smem(w_src, s_w[threadIdx.y], static_cast<int>(d_rb), threadIdx.x);
        w_row = s_w[threadIdx.y];
    }
    moe_grouped_down_iq_q8_exec<Q, MAX_NT>(w_row, mid_q, mid_ds, plan->u_all_slots + u * kSmallBatch,
                                           plan->u_all_count[u], down_parts, row, ff_dim, width, threadIdx.x);
}

template <int MAX_NT>
__global__ void moe_down_slab_q4k_q8_kernel(size_t dn_off, size_t d_rb,
                                            const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                            const MoeLayerPlan* __restrict__ plan,
                                            float* __restrict__ down_parts,
                                            int ff_dim, int width) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_all) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const uint8_t* w_src = plan->u_slab[u] + dn_off + size_t(row) * d_rb;
    __shared__ __align__(16) uint8_t s_w[8][kMaxSmemDownRowBytes];
    const bool stage = plan->u_is_host[u] &&
                       d_rb <= kMaxSmemDownRowBytes && ((d_rb & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_src) & 3) == 0);
    const uint8_t* w_row = w_src;
    if (stage) {
        ldcs_row_to_smem(w_src, s_w[threadIdx.y], static_cast<int>(d_rb), threadIdx.x);
        w_row = s_w[threadIdx.y];
    }
    moe_grouped_down_q4k_q8_exec<MAX_NT>(w_row, mid_q, mid_ds, plan->u_all_slots + u * kSmallBatch,
                                         plan->u_all_count[u], down_parts, row, ff_dim, width, threadIdx.x);
}

template <Quant Q, int MAX_NT>
__global__ void moe_down_slab_f32_kernel(size_t dn_off, size_t d_rb,
                                         const float* __restrict__ moe_mid,
                                         const MoeLayerPlan* __restrict__ plan,
                                         float* __restrict__ down_parts,
                                         int ff_dim, int width) {
    const int u = blockIdx.y;
    if (u >= plan->n_unique_all) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const uint8_t* w_src = plan->u_slab[u] + dn_off + size_t(row) * d_rb;
    __shared__ __align__(16) uint8_t s_w[4][kMaxSmemDownRowBytes];
    const bool stage = plan->u_is_host[u] &&
                       d_rb <= kMaxSmemDownRowBytes && ((d_rb & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_src) & 3) == 0);
    const uint8_t* w_row = w_src;
    if (stage) {
        ldcs_row_to_smem(w_src, s_w[threadIdx.y], static_cast<int>(d_rb), threadIdx.x);
        w_row = s_w[threadIdx.y];
    }
    moe_grouped_down_exec<Q, MAX_NT>(w_row, moe_mid, plan->u_all_slots + u * kSmallBatch,
                                     plan->u_all_count[u], down_parts, row, ff_dim, width, threadIdx.x);
}

template <Quant Q, bool WANT_HIT>
__global__ void moe_sep_gate_up_swiglu_filtered_kernel(const uint8_t* __restrict__ gate_exps, size_t g_row_bytes, size_t g_exp_bytes,
                                                       const uint8_t* __restrict__ up_exps, size_t u_row_bytes, size_t u_exp_bytes,
                                                       const float* __restrict__ hidden,
                                                       const int* __restrict__ exp_ids,
                                                       const float* __restrict__ exp_w,
                                                       const int* __restrict__ hit_rows,
                                                       const int* __restrict__ layer_row_of,
                                                       float* __restrict__ moe_mid,
                                                       int K, int ff_dim, int k_used, bool share_input) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int hrow = hit_rows[slot];
    if constexpr (WANT_HIT) {
        if (hrow < 0) return;
    } else {
        if (hrow >= 0) return;
    }
    if (exp_w && exp_w[slot] == 0.0f) return;
    const int slot_row = WANT_HIT ? hrow : layer_row_of[exp_ids[slot]];
    if (slot_row < 0) return;
    hidden += size_t(slot / k_used) * K;
    if constexpr (Q == QUANT_Q4_K || Q == QUANT_Q5_K) {
        if (share_input) {
            const uint8_t* gate = gate_exps + size_t(slot_row) * g_exp_bytes + size_t(row) * g_row_bytes;
            const uint8_t* up = up_exps + size_t(slot_row) * u_exp_bytes + size_t(row) * u_row_bytes;
            float g, u;
            dot_gate_up<Q>(gate, up, hidden, K, threadIdx.x, g, u);
            if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
            return;
        }
    }
    const float g = dot_quant_row_warp<Q>(gate_exps + size_t(slot_row) * g_exp_bytes + size_t(row) * g_row_bytes, hidden, K, threadIdx.x);
    const float u = dot_quant_row_warp<Q>(up_exps + size_t(slot_row) * u_exp_bytes + size_t(row) * u_row_bytes, hidden, K, threadIdx.x);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
}

template <Quant Q, bool WANT_HIT>
__global__ void moe_down_parts_filtered_kernel(const uint8_t* __restrict__ down_exps,
                                               size_t row_bytes, size_t expert_bytes,
                                               const float* __restrict__ moe_mid,
                                               const int* __restrict__ exp_ids,
                                               const float* __restrict__ exp_w,
                                               const int* __restrict__ hit_rows,
                                               const int* __restrict__ layer_row_of,
                                               float* __restrict__ down_parts,
                                               int ff_dim, int width) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= width) return;
    const int hrow = hit_rows[slot];
    if constexpr (WANT_HIT) {
        if (hrow < 0) return;
    } else {
        if (hrow >= 0) return;
    }
    if (exp_w && exp_w[slot] == 0.0f) {
        if (threadIdx.x == 0) down_parts[size_t(slot) * width + row] = 0.0f;
        return;
    }
    const int slot_row = WANT_HIT ? hrow : layer_row_of[exp_ids[slot]];
    if (slot_row < 0) {
        if (threadIdx.x == 0) down_parts[size_t(slot) * width + row] = 0.0f;
        return;
    }
    const uint8_t* w_row = down_exps + size_t(slot_row) * expert_bytes + size_t(row) * row_bytes;
    const float v = dot_quant_row_warp<Q>(w_row, moe_mid + size_t(slot) * ff_dim, ff_dim, threadIdx.x);
    if (threadIdx.x == 0) down_parts[size_t(slot) * width + row] = v;
}

// Deterministic in-order weighted reduction of per-slot down_parts + shared expert output.
// Bit-exact with moe_down_reduce_kernel when all k_used experts are active.
__global__ void moe_reduce_parts_kernel(const float* __restrict__ down_parts,
                                        const float* __restrict__ exp_weights,
                                        const float* __restrict__ shexp_out,
                                        const float* __restrict__ shexp_logit,
                                        float* __restrict__ out,
                                        int width, int k_used, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (row >= width || m >= M) return;
    const float* ew = exp_weights + size_t(m) * k_used;
    const float* parts = down_parts + size_t(m) * k_used * width;
    float acc = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const float w = ew[slot];
        if (w != 0.0f) acc = fmaf(parts[size_t(slot) * width + row], w, acc);
    }
    const float sg = d_sigmoid(shexp_logit[m]);
    out[size_t(m) * width + row] = fmaf(shexp_out[size_t(m) * width + row], sg, acc);
}

// Compact Grouped MoE: reads each active expert's weight row ONCE per up to 4 tokens!
template <Quant Q>
__global__ void moe_grouped_fused_gate_up_kernel(const uint8_t* __restrict__ gate_up_exps,
                                                 size_t row_bytes, size_t expert_bytes,
                                                 const float* __restrict__ hidden,
                                                 const int* __restrict__ exp_offsets,
                                                 const int* __restrict__ bucket_tok,
                                                 float* __restrict__ moe_mid,
                                                 int K, int ff_dim,
        const int* __restrict__ slot_of,
        const int* __restrict__ active_experts = nullptr,
        const int* __restrict__ n_active = nullptr) {
    int exp = blockIdx.y;
    if (active_experts) {
        if (blockIdx.y >= *n_active) return;
        exp = active_experts[blockIdx.y];
    }
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const uint8_t* base = gate_up_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes;
    const uint8_t* g_row = base + size_t(row) * row_bytes;
    const uint8_t* u_row = base + size_t(row + ff_dim) * row_bytes;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if (rem >= 4) {
            const float* xs[4] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
                hidden + size_t(bucket_tok[t + 2]) * K,
                hidden + size_t(bucket_tok[t + 3]) * K,
            };
            float g[4], u[4];
            dot_quant_row_warp_multi<Q, 4>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 4>(u_row, xs, K, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
            }
            t += 4;
        } else if (rem >= 2) {
            const float* xs[2] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
            };
            float g[2], u[2];
            dot_quant_row_warp_multi<Q, 2>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 2>(u_row, xs, K, lane, u);
            if (lane == 0) {
                moe_mid[size_t(t + 0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                moe_mid[size_t(t + 1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
            }
            t += 2;
        } else {
            const float* x0 = hidden + size_t(bucket_tok[t]) * K;
            const float g = dot_quant_row_warp<Q>(g_row, x0, K, lane);
            const float u = dot_quant_row_warp<Q>(u_row, x0, K, lane);
            if (lane == 0) moe_mid[size_t(t) * ff_dim + row] = (g * d_sigmoid(g)) * u;
            t += 1;
        }
    }
}

template <Quant Q>
__global__ void moe_grouped_sep_gate_up_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                               const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                               const float* __restrict__ hidden,
                                               const int* __restrict__ exp_offsets,
                                               const int* __restrict__ bucket_tok,
                                               float* __restrict__ moe_mid,
                                               int K, int ff_dim,
        const int* __restrict__ slot_of,
        const int* __restrict__ active_experts = nullptr,
        const int* __restrict__ n_active = nullptr) {
    int exp = blockIdx.y;
    if (active_experts) {
        if (blockIdx.y >= *n_active) return;
        exp = active_experts[blockIdx.y];
    }
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const uint8_t* g_row = gate_exps + size_t(slot_of ? slot_of[exp] : exp) * g_eb + size_t(row) * g_rb;
    const uint8_t* u_row = up_exps + size_t(slot_of ? slot_of[exp] : exp) * u_eb + size_t(row) * u_rb;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if (rem >= 4) {
            const float* xs[4] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
                hidden + size_t(bucket_tok[t + 2]) * K,
                hidden + size_t(bucket_tok[t + 3]) * K,
            };
            float g[4], u[4];
            dot_quant_row_warp_multi<Q, 4>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 4>(u_row, xs, K, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
            }
            t += 4;
        } else if (rem >= 2) {
            const float* xs[2] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
            };
            float g[2], u[2];
            dot_quant_row_warp_multi<Q, 2>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 2>(u_row, xs, K, lane, u);
            if (lane == 0) {
                moe_mid[size_t(t + 0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                moe_mid[size_t(t + 1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
            }
            t += 2;
        } else {
            const float* x0 = hidden + size_t(bucket_tok[t]) * K;
            const float g = dot_quant_row_warp<Q>(g_row, x0, K, lane);
            const float u = dot_quant_row_warp<Q>(u_row, x0, K, lane);
            if (lane == 0) moe_mid[size_t(t) * ff_dim + row] = (g * d_sigmoid(g)) * u;
            t += 1;
        }
    }
}

template <Quant Q>
__global__ void moe_grouped_down_slot_kernel(const uint8_t* __restrict__ down_exps,
                                             size_t row_bytes, size_t expert_bytes,
                                             const float* __restrict__ moe_mid,
                                             const int* __restrict__ exp_offsets,
                                             float* __restrict__ slot_out,
                                             int ff_dim, int width,
        const int* __restrict__ slot_of,
        const int* __restrict__ active_experts = nullptr,
        const int* __restrict__ n_active = nullptr) {
    int exp = blockIdx.y;
    if (active_experts) {
        if (blockIdx.y >= *n_active) return;
        exp = active_experts[blockIdx.y];
    }
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int lane = threadIdx.x;
    const uint8_t* w_row = down_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes + size_t(row) * row_bytes;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if (rem >= 4) {
            const float* xs[4] = {
                moe_mid + size_t(t + 0) * ff_dim,
                moe_mid + size_t(t + 1) * ff_dim,
                moe_mid + size_t(t + 2) * ff_dim,
                moe_mid + size_t(t + 3) * ff_dim,
            };
            float v[4];
            dot_quant_row_warp_multi<Q, 4>(w_row, xs, ff_dim, lane, v);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    slot_out[size_t(t + k) * width + row] = v[k];
                }
            }
            t += 4;
        } else if (rem >= 2) {
            const float* xs[2] = {
                moe_mid + size_t(t + 0) * ff_dim,
                moe_mid + size_t(t + 1) * ff_dim,
            };
            float v[2];
            dot_quant_row_warp_multi<Q, 2>(w_row, xs, ff_dim, lane, v);
            if (lane == 0) {
                slot_out[size_t(t + 0) * width + row] = v[0];
                slot_out[size_t(t + 1) * width + row] = v[1];
            }
            t += 2;
        } else {
            const float v = dot_quant_row_warp<Q>(w_row, moe_mid + size_t(t) * ff_dim, ff_dim, lane);
            if (lane == 0) slot_out[size_t(t) * width + row] = v;
            t += 1;
        }
    }
}

// Fast compact grouped Q4_K x Q8_1 __dp4a MoE gate+up+SwiGLU for M in [2, 32).
// Handles 1..8 tokens per expert in a SINGLE weight read!
template <int NT>
__device__ __forceinline__ void moe_q4k_gate_up_step(const uint8_t* __restrict__ g_row,
                                                     const uint8_t* __restrict__ u_row,
                                                     const int8_t* __restrict__ xq_base,
                                                     const __half2* __restrict__ xds_base,
                                                     const int* __restrict__ bucket_tok,
                                                     float* __restrict__ moe_mid,
                                                     int t, int row, int K, int ff_dim, int lane) {
    int tids[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) tids[k] = bucket_tok[t + k];
    float g[NT], u[NT];
    dot_q4k_q8_1_gate_up_rows<NT>(g_row, u_row, xq_base, xds_base, tids, K, lane, g, u);
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
        }
    }
}

template <int MAX_NT>
__global__ void moe_grouped_gate_up_q4k_q8_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                                  const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                                  const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                                  const int* __restrict__ exp_offsets,
                                                  const int* __restrict__ bucket_tok,
                                                  float* __restrict__ moe_mid,
                                                  int K, int ff_dim,
                                                  const int* __restrict__ slot_of,
                                                  const int* __restrict__ active_experts,
                                                  const int* __restrict__ n_active) {
    if (blockIdx.y >= *n_active) return;
    const int exp = active_experts[blockIdx.y];
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const size_t e_idx = size_t(slot_of ? slot_of[exp] : exp);
    const uint8_t* g_row = gate_exps + e_idx * g_eb + size_t(row) * g_rb;
    const uint8_t* u_row = up_exps + e_idx * u_eb + size_t(row) * u_rb;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                moe_q4k_gate_up_step<4>(g_row, u_row, hidden_q, hidden_ds, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
                t += 4;
                continue;
            }
            if (rem == 3) {
                moe_q4k_gate_up_step<3>(g_row, u_row, hidden_q, hidden_ds, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
                t += 3;
                continue;
            }
        }
        if (rem >= 2) {
            moe_q4k_gate_up_step<2>(g_row, u_row, hidden_q, hidden_ds, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
            t += 2;
        } else {
            moe_q4k_gate_up_step<1>(g_row, u_row, hidden_q, hidden_ds, bucket_tok, moe_mid, t, row, K, ff_dim, lane);
            t += 1;
        }
    }
}

template <int NT>
__device__ __forceinline__ void moe_q4k_down_slot_step(const uint8_t* __restrict__ w_row,
                                                       const int8_t* __restrict__ mid_q,
                                                       const __half2* __restrict__ mid_ds,
                                                       float* __restrict__ slot_out,
                                                       int t, int row, int ff_dim, int width, int lane) {
    int dummy[NT] = {};
    float v[NT];
    dot_q4k_q8_1_rows<NT, true>(w_row, mid_q, mid_ds, dummy, t, ff_dim, lane, v);
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            slot_out[size_t(t + k) * width + row] = v[k];
        }
    }
}

template <int MAX_NT>
__global__ void moe_grouped_down_slot_q4k_q8_kernel(const uint8_t* __restrict__ down_exps,
                                                    size_t row_bytes, size_t expert_bytes,
                                                    const int8_t* __restrict__ moe_mid_q,
                                                    const __half2* __restrict__ moe_mid_ds,
                                                    const int* __restrict__ exp_offsets,
                                                    float* __restrict__ slot_out,
                                                    int ff_dim, int width,
                                                    const int* __restrict__ slot_of,
                                                    const int* __restrict__ active_experts,
                                                    const int* __restrict__ n_active) {
    if (blockIdx.y >= *n_active) return;
    const int exp = active_experts[blockIdx.y];
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int lane = threadIdx.x;
    const uint8_t* w_row = down_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes + size_t(row) * row_bytes;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if constexpr (MAX_NT >= 4) {
            if (rem >= 4) {
                moe_q4k_down_slot_step<4>(w_row, moe_mid_q, moe_mid_ds, slot_out, t, row, ff_dim, width, lane);
                t += 4;
                continue;
            }
            if (rem == 3) {
                moe_q4k_down_slot_step<3>(w_row, moe_mid_q, moe_mid_ds, slot_out, t, row, ff_dim, width, lane);
                t += 3;
                continue;
            }
        }
        if (rem >= 2) {
            moe_q4k_down_slot_step<2>(w_row, moe_mid_q, moe_mid_ds, slot_out, t, row, ff_dim, width, lane);
            t += 2;
        } else {
            moe_q4k_down_slot_step<1>(w_row, moe_mid_q, moe_mid_ds, slot_out, t, row, ff_dim, width, lane);
            t += 1;
        }
    }
}

// ---- Routed experts of a prefill chunk as tiled products on tensor cores ----
//
// A block multiplies a tile of 64 weight rows by up to 64 of the tokens routed to one
// expert. For every 32 columns its threads unpack the weights and copy the activations
// into shared memory as FP16, once for the whole tile, and each warp then multiplies its
// 16 rows by the token groups.
constexpr int kTileRows = 64, kTileTokens = 64, kTileColumns = 32;

// The MoE expert tiles stage one 16-value row of weights per line and one 16-value row of tokens per line,
// which is exactly the operand layout of the RDNA 3 matrix core: lane & 15 is both the weight row of A and
// the token of B's column. Those kernels therefore hand the staged lines to the WMMA product directly
// instead of building PTX mma16816 fragments; every other Qwen4 kernel keeps the emulation through
// ik2::k::mma16816.
#if defined(QWEN4_MMA_RDNA3_WMMA) && QWEN4_HAS_RDNA3_WMMA
#define QWEN4_MOE_WMMA 1
#else
#define QWEN4_MOE_WMMA 0
#endif
// Rows of the staged tiles are 72 bytes apart: at 64, the threads of a warp would write the
// same few shared-memory banks.
constexpr int kTileStride = kTileColumns + 4;

// Sixteen consecutive weights of a row as FP16. k is a multiple of 16.
template <Quant Q>
__device__ __forceinline__ void unpack16(const uint8_t* row, int k, __half* out) {
    if constexpr (Q == QUANT_Q4_K) {
        const uint8_t* block = row + size_t(k >> 8) * 144;
        const uint8_t* scales = block + 4;
        const int group = (k & 255) >> 5;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        const float d = load_half_u8(block) * scale;
        const float m = load_half_u8(block + 2) * minimum;
        // A byte holds a weight of the even group in its low nibble and one of the odd group above it.
        const uint64_t* q = reinterpret_cast<const uint64_t*>(block + 16 + 32 * (group >> 1) + (k & 16));
        const int shift = 4 * (group & 1);
        #pragma unroll
        for (int word = 0; word < 2; ++word) {
            const uint64_t bits = q[word] >> shift;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[word * 8 + i] = __float2half_rn(fmaf(d, static_cast<float>((bits >> (8 * i)) & 15), -m));
            }
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const uint8_t* block = row + size_t(k >> 5) * 34;
        const float d = load_half_u8(block);
        const uint16_t* q = reinterpret_cast<const uint16_t*>(block + 2 + (k & 16));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t pair = q[i];
            out[2 * i] = __float2half_rn(d * static_cast<float>(static_cast<int8_t>(pair & 255)));
            out[2 * i + 1] = __float2half_rn(d * static_cast<float>(static_cast<int8_t>(pair >> 8)));
        }
    } else if constexpr (Q == QUANT_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row) + k;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = __float2half_rn(__uint_as_float(uint32_t(w[i]) << 16));
    } else if constexpr (iq_lowbit::is_type(Q)) {
        iq_lowbit::unpack16<Q>(row, k, out);
    } else if constexpr (Q == QUANT_IQ3_XXS) {
        const uint8_t* blk = row + size_t(k >> 8) * 98;
        const int loc = k & 255;
        const int ib32 = loc >> 5, l0 = (loc >> 3) & 3, g8_0 = loc >> 3;
        const float d = iq_lowbit::ld_half_aligned2(blk);
        const uint16_t* a16 = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * ib32);
        const uint32_t aux = uint32_t(a16[0]) | (uint32_t(a16[1]) << 16);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t s0 = iq_signs8_dev((aux >> (7 * l0)) & 127u);
        const uint32_t s1 = iq_signs8_dev((aux >> (7 * (l0 + 1))) & 127u);
        const uint32_t qp0 = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * g8_0);
        const uint32_t qp1 = iq_lowbit::ld_u16_aligned2(blk + 2 + 2 * (g8_0 + 1));
        uint32_t* dst = reinterpret_cast<uint32_t*>(out);
        float w[4];
        iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp0 & 0xFFu)), s0, w);
        iq_lowbit::store_half2_4(db, w, dst + 0);
        iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp0 >> 8)), s0 >> 4, w);
        iq_lowbit::store_half2_4(db, w, dst + 2);
        iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp1 & 0xFFu)), s1, w);
        iq_lowbit::store_half2_4(db, w, dst + 4);
        iq_lowbit::unpack_u8x4_signed_f32(__ldg(kIQ3XXSGrid + (qp1 >> 8)), s1 >> 4, w);
        iq_lowbit::store_half2_4(db, w, dst + 6);
    } else if constexpr (Q == QUANT_IQ4_XS) {
        const uint8_t* blk = row + size_t(k >> 8) * 136;
        const float d = iq_lowbit::ld_half_aligned2(blk);
        const uint32_t sh = iq_lowbit::ld_u16_aligned2(blk + 2);
        const int ib = (k & 255) >> 5;
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (int((sh >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const int shift = (k & 16) ? 4 : 0;
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 8 + 16 * ib);
        uint32_t* dst = reinterpret_cast<uint32_t*>(out);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t pair = q16[i];
            const float w0 = dl * static_cast<float>(kIQ4NLValues[(pair >> shift) & 15u]);
            const float w1 = dl * static_cast<float>(kIQ4NLValues[(pair >> (shift + 8)) & 15u]);
            const __half2 h = __floats2half2_rn(w0, w1);
            memcpy(dst + i, &h, 4);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t pair = MmaRows<Q>::pair(row, k + 2 * i);
            memcpy(out + 2 * i, &pair, sizeof(pair));
        }
    }
}

// A thread's share of a staged tile: 16 consecutive weights of one row, or activations of one token.
constexpr int kStageSpan = kTileColumns / 2;

template <Quant Q>
__device__ __forceinline__ void stage_weights(const uint8_t* row, int k, bool live, __half* out) {
    if (live) {
        #pragma unroll
        for (int i = 0; i < kStageSpan; i += 16) unpack16<Q>(row, k + i, out + i);
    } else {
        #pragma unroll
        for (int i = 0; i < kStageSpan; ++i) out[i] = __float2half_rn(0.0f);
    }
}

__device__ __forceinline__ void stage_activations(const __half* x, __half* out) {
    uint64_t* dst = reinterpret_cast<uint64_t*>(out);
    if (x) {
        const uint64_t* src = reinterpret_cast<const uint64_t*>(x);
        #pragma unroll
        for (int i = 0; i < kStageSpan / 4; ++i) dst[i] = src[i];
    } else {
        #pragma unroll
        for (int i = 0; i < kStageSpan / 4; ++i) dst[i] = 0;
    }
}

__device__ __forceinline__ uint32_t shared_pair(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// One m16n8k16 step of a warp: its 16 rows of `weights` times eight tokens of `tokens`.
__device__ __forceinline__ void tile_fragment(const __half (*weights)[kTileStride], int row, int column, int tig,
                                              uint32_t a[4]) {
    a[0] = shared_pair(&weights[row][column + 2 * tig]);
    a[1] = shared_pair(&weights[row + 8][column + 2 * tig]);
    a[2] = shared_pair(&weights[row][column + 2 * tig + 8]);
    a[3] = shared_pair(&weights[row + 8][column + 2 * tig + 8]);
}

// mid[bucket][row] = silu(gate[row] . x) * (up[row] . x) for every token routed to the expert.
template <Quant Q>
__global__ void moe_tile_gate_up_kernel(const uint8_t* __restrict__ gate_exps, const uint8_t* __restrict__ up_exps,
                                        size_t row_bytes, size_t expert_bytes,
                                        const __half* __restrict__ hidden,
                                        const int* __restrict__ exp_offsets, const int* __restrict__ bucket_tok,
                                        __half* __restrict__ mid, int K, int ff_dim,
                                        const int* __restrict__ slot_of, int exp_begin = 0, int slot_base = 0) {
    const int expert = exp_begin + blockIdx.y;
    const int start = exp_offsets[expert];
    const int out_start = start - slot_base;
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kTileRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int stage_row = tid >> 1, stage_half = (tid & 1) * kStageSpan;   // what this thread unpacks and copies

    __shared__ __half s_gate[kTileRows][kTileStride], s_up[kTileRows][kTileStride];
    __shared__ __half s_x[kTileTokens][kTileStride];

    for (int t0 = 0; t0 < count; t0 += kTileTokens) {
        const int tokens = min(kTileTokens, count - t0);
#if QWEN4_MOE_WMMA
        const int groups = (tokens + 15) / 16;   // one WMMA tile carries 16 tokens
#else
        const int groups = (tokens + 7) / 8;
#endif
        const int token = t0 + stage_row;
        const __half* x = token < count ? hidden + size_t(bucket_tok[start + token]) * K : nullptr;
        const bool live_row = row0 + stage_row < ff_dim;
        const uint8_t* gate = gate_exps + base + size_t(row0 + stage_row) * row_bytes;
        const uint8_t* up = up_exps + base + size_t(row0 + stage_row) * row_bytes;
#if QWEN4_MOE_WMMA
        // Lane & 15 selects the weight row of A and the token of B's column, so a staged line feeds the
        // matrix core with one 32-byte load. The Float8 accumulators live across the whole K loop and D
        // element i is weight row 2 i + (lane >> 4) of token lane & 15, as the hardware lays it out.
        qwen4::mma_emu::WmmaFloat8 cg[kTileTokens / 16] = {}, cu[kTileTokens / 16] = {};
        const int tile_row = warp * 16 + (lane & 15);
        for (int k = 0; k < K; k += kTileColumns) {
            stage_weights<Q>(gate, k + stage_half, live_row, &s_gate[stage_row][stage_half]);
            stage_weights<Q>(up, k + stage_half, live_row, &s_up[stage_row][stage_half]);
            stage_activations(x ? x + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
            __syncthreads();
            #pragma unroll
            for (int column = 0; column < kTileColumns; column += 16) {
                const __half* gate_col = &s_gate[tile_row][column];
                const __half* up_col = &s_up[tile_row][column];
                #pragma unroll
                for (int g = 0; g < kTileTokens / 16; ++g) {
                    if (g >= groups) break;
                    const __half* token_col = &s_x[g * 16 + (lane & 15)][column];
                    qwen4::mma_emu::wmma_product_16(gate_col, token_col, cg[g]);
                    qwen4::mma_emu::wmma_product_16(up_col, token_col, cu[g]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < kTileTokens / 16; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = t0 + g * 16 + (lane & 15);
                const int row = row0 + warp * 16 + 2 * i + (lane >> 4);
                if (idx >= count || row >= ff_dim) continue;
                const float v = cg[g][i];
                mid[size_t(out_start + idx) * ff_dim + row] = __float2half_rn(v * d_sigmoid(v) * cu[g][i]);
            }
        }
#else
        float cg[8][4] = {}, cu[8][4] = {};
        for (int k = 0; k < K; k += kTileColumns) {
            stage_weights<Q>(gate, k + stage_half, live_row, &s_gate[stage_row][stage_half]);
            stage_weights<Q>(up, k + stage_half, live_row, &s_up[stage_row][stage_half]);
            stage_activations(x ? x + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
            __syncthreads();
            #pragma unroll
            for (int column = 0; column < kTileColumns; column += 16) {
                uint32_t ag[4], au[4];
                tile_fragment(s_gate, warp * 16 + group, column, tig, ag);
                tile_fragment(s_up, warp * 16 + group, column, tig, au);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g >= groups) break;
                    const uint32_t b0 = shared_pair(&s_x[g * 8 + group][column + 2 * tig]);
                    const uint32_t b1 = shared_pair(&s_x[g * 8 + group][column + 2 * tig + 8]);
                    ik2::k::mma16816(cg[g], ag, b0, b1);
                    ik2::k::mma16816(cu[g], au, b0, b1);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t0 + g * 8 + 2 * tig + (i & 1);
                const int row = row0 + warp * 16 + group + (i >> 1) * 8;
                if (idx >= count || row >= ff_dim) continue;
                const float v = cg[g][i];
                mid[size_t(out_start + idx) * ff_dim + row] = __float2half_rn(v * d_sigmoid(v) * cu[g][i]);
            }
        }
#endif
    }
}

// out[bucket][row] = down[row] . mid[bucket]. The caller sums the slots of each token.
template <Quant Q>
__global__ void moe_tile_down_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t expert_bytes,
                                     const __half* __restrict__ mid, const int* __restrict__ exp_offsets,
                                     float* __restrict__ out, int ff_dim, int width,
                                     const int* __restrict__ slot_of, int exp_begin = 0, int slot_base = 0) {
    const int expert = exp_begin + blockIdx.y;
    const int start = exp_offsets[expert];
    const int out_start = start - slot_base;
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kTileRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int stage_row = tid >> 1, stage_half = (tid & 1) * kStageSpan;

    __shared__ __half s_down[kTileRows][kTileStride];
    __shared__ __half s_x[kTileTokens][kTileStride];

    for (int t0 = 0; t0 < count; t0 += kTileTokens) {
        const int tokens = min(kTileTokens, count - t0);
#if QWEN4_MOE_WMMA
        const int groups = (tokens + 15) / 16;   // one WMMA tile carries 16 tokens
#else
        const int groups = (tokens + 7) / 8;
#endif
        const int token = t0 + stage_row;
        const __half* x = token < count ? mid + size_t(out_start + token) * ff_dim : nullptr;
        const bool live_row = row0 + stage_row < width;
        const uint8_t* down = down_exps + base + size_t(row0 + stage_row) * row_bytes;
#if QWEN4_MOE_WMMA
        // Same operand layout as the gate/up tile: lane & 15 is the weight row of A and the token of B's
        // column, and the FP32 result i is weight row 2 i + (lane >> 4) of that token, so it lands in the
        // slice's output without a cross-lane move.
        qwen4::mma_emu::WmmaFloat8 c[kTileTokens / 16] = {};
        const int tile_row = warp * 16 + (lane & 15);
        for (int k = 0; k < ff_dim; k += kTileColumns) {
            stage_weights<Q>(down, k + stage_half, live_row, &s_down[stage_row][stage_half]);
            stage_activations(x ? x + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
            __syncthreads();
            #pragma unroll
            for (int column = 0; column < kTileColumns; column += 16) {
                const __half* down_col = &s_down[tile_row][column];
                #pragma unroll
                for (int g = 0; g < kTileTokens / 16; ++g) {
                    if (g >= groups) break;
                    qwen4::mma_emu::wmma_product_16(down_col, &s_x[g * 16 + (lane & 15)][column], c[g]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < kTileTokens / 16; ++g) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = t0 + g * 16 + (lane & 15);
                const int row = row0 + warp * 16 + 2 * i + (lane >> 4);
                if (idx < count && row < width) out[size_t(out_start + idx) * width + row] = c[g][i];
            }
        }
#else
        float c[8][4] = {};
        for (int k = 0; k < ff_dim; k += kTileColumns) {
            stage_weights<Q>(down, k + stage_half, live_row, &s_down[stage_row][stage_half]);
            stage_activations(x ? x + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
            __syncthreads();
            #pragma unroll
            for (int column = 0; column < kTileColumns; column += 16) {
                uint32_t a[4];
                tile_fragment(s_down, warp * 16 + group, column, tig, a);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g >= groups) break;
                    ik2::k::mma16816(c[g], a, shared_pair(&s_x[g * 8 + group][column + 2 * tig]),
                                     shared_pair(&s_x[g * 8 + group][column + 2 * tig + 8]));
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t0 + g * 8 + 2 * tig + (i & 1);
                const int row = row0 + warp * 16 + group + (i >> 1) * 8;
                if (idx < count && row < width) out[size_t(out_start + idx) * width + row] = c[g][i];
            }
        }
#endif
    }
}

// ---- INT8 Tensor Core Q4_K x Q8_1 MoE tile kernels (Ampere+ / Blackwell sm_80+) ----
//
// Each Q4_K sub-block of 32 weights is w[i] = d * sc * q[i] - dmin * mn with 4-bit q[i] in [0..15].
// Quantizing activations once to Q8_1 (int8 qx[32], d_x, s_x = d_x * sum(qx)) lets us unpack
// two Q4_K sub-blocks (64 columns) from a single 32-byte qs load using pure bitwise ops and
// multiply via mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (2x K per MMA, 0 float dequant!).

constexpr int kQ8TileRows = 32, kQ8TileTokens = 128, kQ8TileK = 64;
constexpr int kQ8IqGateRows = 64;
constexpr int kQ8DownRows = 128, kQ8DownTokens = 64;
constexpr int kQ8TileStride = kQ8TileK + 16; // 80 bytes: 16B aligned for uint4, 0 bank conflicts

template <typename T>
__global__ void quantize_to_q8_1_kernel(const T* __restrict__ src, int8_t* __restrict__ q_out,
                                        __half2* __restrict__ ds_out, int n_blocks) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(b) * 32 + lane;
    float v;
    if constexpr (std::is_same_v<T, float>) v = src[base];
    else v = __half2float(src[base]);

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    q_out[base] = static_cast<int8_t>(q);

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffff, qsum, off);
    if (lane == 0) ds_out[b] = __floats2half2_rn(d, d * float(qsum));
}

__device__ __forceinline__ void decode_q4k_superblock_scales(const uint8_t* block, bool live, int half_id,
                                                             float d_sub[4], float m_sub[4]) {
    if (!live) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) { d_sub[s] = 0.0f; m_sub[s] = 0.0f; }
        return;
    }
    uint4 hdr_u4;
    memcpy(&hdr_u4, block, sizeof(hdr_u4));
    const uint8_t* hdr = reinterpret_cast<const uint8_t*>(&hdr_u4);
    const float d = load_half_u8(hdr);
    const float dmin = load_half_u8(hdr + 2);
    const uint8_t* sc = hdr + 4;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int g = 2 * s + half_id;
        int scale, minimum;
        if (g < 4) {
            scale = sc[g] & 63;
            minimum = sc[g + 4] & 63;
        } else {
            scale = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
            minimum = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
        }
        d_sub[s] = d * float(scale);
        m_sub[s] = dmin * float(minimum);
    }
}

__device__ __forceinline__ void stage_q4k_qs64_i8(const uint8_t* block, int s64, bool live, int half_id,
                                                  int8_t* dst_row) {
    if (live) {
        uint4 packed;
        memcpy(&packed, block + 16 + s64 * 32 + half_id * 16, sizeof(packed));
        uint4 lo, hi;
        lo.x = packed.x & 0x0F0F0F0Fu; hi.x = (packed.x >> 4) & 0x0F0F0F0Fu;
        lo.y = packed.y & 0x0F0F0F0Fu; hi.y = (packed.y >> 4) & 0x0F0F0F0Fu;
        lo.z = packed.z & 0x0F0F0F0Fu; hi.z = (packed.z >> 4) & 0x0F0F0F0Fu;
        lo.w = packed.w & 0x0F0F0F0Fu; hi.w = (packed.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(dst_row + half_id * 16) = lo;
        *reinterpret_cast<uint4*>(dst_row + 32 + half_id * 16) = hi;
    } else {
        const uint4 z = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dst_row + half_id * 16) = z;
        *reinterpret_cast<uint4*>(dst_row + 32 + half_id * 16) = z;
    }
}

__device__ __forceinline__ uint32_t shared_u32_i8(const int8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// 256-thread (2 row-warps x 4 token-warps) Q4_K x Q8_1 INT8 Tensor-Core MoE gate+up kernel.
// Processes 32 rows x 128 tokens per pass (1 expert weight read for up to 128 tokens at chunk=2048!),
// stages gate and up in parallel, and decodes Q4_K superblock headers once per 256 cols.
__global__ void moe_tile_gate_up_q4k_q8_kernel(const uint8_t* __restrict__ gate_exps, const uint8_t* __restrict__ up_exps,
                                               size_t row_bytes, size_t expert_bytes,
                                               const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                               const int* __restrict__ exp_offsets, const int* __restrict__ bucket_tok,
                                               __half* __restrict__ mid, int K, int ff_dim,
                                               const int* __restrict__ slot_of, int exp_begin = 0, int slot_base = 0) {
#if QWEN4_DEVICE_SM80
    const int expert = exp_begin + blockIdx.y;
    const int start = exp_offsets[expert];
    const int out_start = start - slot_base;
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kQ8TileRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;
    const bool stage_w = (tid < 128);
    const bool is_up = (tid >= 64);
    const int ltid = tid & 63;
    const int stage_row = ltid >> 1, half_id = ltid & 1;
    const int tok_row0 = tid >> 2, tok_row1 = 64 + (tid >> 2), tok_seg = (tid & 3) * 16;
    const int K_blks = K >> 5;

    __shared__ int8_t s_wg[kQ8TileRows][kQ8TileStride];
    __shared__ int8_t s_wu[kQ8TileRows][kQ8TileStride];
    __shared__ int8_t s_x[kQ8TileTokens][kQ8TileStride];
    __shared__ float s_dg[kQ8TileRows][2], s_mg[kQ8TileRows][2];
    __shared__ float s_du[kQ8TileRows][2], s_mu[kQ8TileRows][2];
    __shared__ __half2 s_dsx[kQ8TileTokens][2];

    const bool live_row = stage_w && (row0 + stage_row < ff_dim);
    const uint8_t* w_row = (is_up ? up_exps : gate_exps) + base + size_t(row0 + stage_row) * row_bytes;
    int8_t* dst_w_row = is_up ? s_wu[stage_row] : s_wg[stage_row];
    float* dst_d_row = is_up ? s_du[stage_row] : s_dg[stage_row];
    float* dst_m_row = is_up ? s_mu[stage_row] : s_mg[stage_row];

    for (int t0 = 0; t0 < count; t0 += kQ8TileTokens) {
        const int tokens = min(kQ8TileTokens, count - t0);
        const int tok_base = warp_n * 32;
        const int warp_tokens = max(0, min(32, tokens - tok_base));
        const int warp_groups = (warp_tokens + 7) >> 3;

        const bool live_tok0 = tok_row0 < tokens;
        const int tok_id0 = live_tok0 ? bucket_tok[start + t0 + tok_row0] : 0;
        const int8_t* xq0 = live_tok0 ? hidden_q + size_t(tok_id0) * K : nullptr;
        const __half2* xds0 = live_tok0 ? hidden_ds + size_t(tok_id0) * K_blks : nullptr;

        const bool live_tok1 = tok_row1 < tokens;
        const int tok_id1 = live_tok1 ? bucket_tok[start + t0 + tok_row1] : 0;
        const int8_t* xq1 = live_tok1 ? hidden_q + size_t(tok_id1) * K : nullptr;
        const __half2* xds1 = live_tok1 ? hidden_ds + size_t(tok_id1) * K_blks : nullptr;

        float cg[4][4] = {}, cu[4][4] = {};
        for (int k0 = 0; k0 < K; k0 += 256) {
            const uint8_t* blk = w_row + size_t(k0 >> 8) * 144;
            float d_sub[4], m_sub[4];
            if (stage_w) decode_q4k_superblock_scales(blk, live_row, half_id, d_sub, m_sub);

            #pragma unroll
            for (int s64 = 0; s64 < 4; ++s64) {
                const int k = k0 + s64 * 64;
                if (stage_w) {
                    stage_q4k_qs64_i8(blk, s64, live_row, half_id, dst_w_row);
                    dst_d_row[half_id] = d_sub[s64];
                    dst_m_row[half_id] = m_sub[s64];
                }
                if (xq0) {
                    uint4 xv;
                    memcpy(&xv, xq0 + k + tok_seg, sizeof(xv));
                    *reinterpret_cast<uint4*>(&s_x[tok_row0][tok_seg]) = xv;
                    if ((tid & 3) < 2) s_dsx[tok_row0][tid & 1] = xds0[(k >> 5) + (tid & 1)];
                } else {
                    *reinterpret_cast<uint4*>(&s_x[tok_row0][tok_seg]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) s_dsx[tok_row0][tid & 1] = __floats2half2_rn(0.0f, 0.0f);
                }
                if (xq1) {
                    uint4 xv;
                    memcpy(&xv, xq1 + k + tok_seg, sizeof(xv));
                    *reinterpret_cast<uint4*>(&s_x[tok_row1][tok_seg]) = xv;
                    if ((tid & 3) < 2) s_dsx[tok_row1][tid & 1] = xds1[(k >> 5) + (tid & 1)];
                } else if (tokens > 64) {
                    *reinterpret_cast<uint4*>(&s_x[tok_row1][tok_seg]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) s_dsx[tok_row1][tid & 1] = __floats2half2_rn(0.0f, 0.0f);
                }
                __syncthreads();

                if (warp_groups > 0) {
                    const int r0 = warp_m * 16 + group;
                    const int r1 = r0 + 8;
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int col = sub * 32;
                        const uint32_t ag[4] = {
                            shared_u32_i8(&s_wg[r0][col + 4 * tig]),
                            shared_u32_i8(&s_wg[r1][col + 4 * tig]),
                            shared_u32_i8(&s_wg[r0][col + 4 * tig + 16]),
                            shared_u32_i8(&s_wg[r1][col + 4 * tig + 16]),
                        };
                        const uint32_t au[4] = {
                            shared_u32_i8(&s_wu[r0][col + 4 * tig]),
                            shared_u32_i8(&s_wu[r1][col + 4 * tig]),
                            shared_u32_i8(&s_wu[r0][col + 4 * tig + 16]),
                            shared_u32_i8(&s_wu[r1][col + 4 * tig + 16]),
                        };
                        const float dg0 = s_dg[r0][sub], dg1 = s_dg[r1][sub];
                        const float mg0 = s_mg[r0][sub], mg1 = s_mg[r1][sub];
                        const float du0 = s_du[r0][sub], du1 = s_du[r1][sub];
                        const float mu0 = s_mu[r0][sub], mu1 = s_mu[r1][sub];

                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            if (g >= warp_groups) break;
                            const int tg = tok_base + g * 8;
                            const uint32_t b0 = shared_u32_i8(&s_x[tg + group][col + 4 * tig]);
                            const uint32_t b1 = shared_u32_i8(&s_x[tg + group][col + 4 * tig + 16]);
                            int32_t ig[4] = {}, iu[4] = {};
                            ik2::k::mma16832_s8(ig, ag, b0, b1);
                            ik2::k::mma16832_s8(iu, au, b0, b1);

                            const float2 ds0 = __half22float2(s_dsx[tg + 2 * tig][sub]);
                            const float2 ds1 = __half22float2(s_dsx[tg + 2 * tig + 1][sub]);
                            cg[g][0] = fmaf(dg0 * ds0.x, float(ig[0]), fmaf(-mg0, ds0.y, cg[g][0]));
                            cg[g][1] = fmaf(dg0 * ds1.x, float(ig[1]), fmaf(-mg0, ds1.y, cg[g][1]));
                            cg[g][2] = fmaf(dg1 * ds0.x, float(ig[2]), fmaf(-mg1, ds0.y, cg[g][2]));
                            cg[g][3] = fmaf(dg1 * ds1.x, float(ig[3]), fmaf(-mg1, ds1.y, cg[g][3]));
                            cu[g][0] = fmaf(du0 * ds0.x, float(iu[0]), fmaf(-mu0, ds0.y, cu[g][0]));
                            cu[g][1] = fmaf(du0 * ds1.x, float(iu[1]), fmaf(-mu0, ds1.y, cu[g][1]));
                            cu[g][2] = fmaf(du1 * ds0.x, float(iu[2]), fmaf(-mu1, ds0.y, cu[g][2]));
                            cu[g][3] = fmaf(du1 * ds1.x, float(iu[3]), fmaf(-mu1, ds1.y, cu[g][3]));
                        }
                    }
                }
                __syncthreads();
            }
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= warp_groups) break;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t0 + tok_base + g * 8 + 2 * tig + (i & 1);
                const int row = row0 + warp_m * 16 + group + (i >> 1) * 8;
                if (idx >= count || row >= ff_dim) continue;
                const float v = cg[g][i];
                mid[size_t(out_start + idx) * ff_dim + row] = __float2half_rn(v * d_sigmoid(v) * cu[g][i]);
            }
        }
    }
#endif
}

// 256-thread (4 row-warps x 2 token-warps) Q4_K x Q8_1 INT8 Tensor-Core MoE down kernel:
// 128 output rows x 64 tokens per block (all 256 threads load down weights; 2x fewer blocks & 2x less activation reload!).
__global__ void moe_tile_down_q4k_q8_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t expert_bytes,
                                            const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                            const int* __restrict__ exp_offsets, float* __restrict__ out,
                                            int ff_dim, int width, const int* __restrict__ slot_of,
                                            int exp_begin = 0, int slot_base = 0) {
#if QWEN4_DEVICE_SM80
    const int expert = exp_begin + blockIdx.y;
    const int start = exp_offsets[expert];
    const int out_start = start - slot_base;
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kQ8DownRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    const int stage_row = tid >> 1, half_id = tid & 1;
    const int tok_row = tid >> 2, tok_seg = (tid & 3) * 16;
    const int K_blks = ff_dim >> 5;

    __shared__ int8_t s_wd[kQ8DownRows][kQ8TileStride];
    __shared__ int8_t s_x[kQ8DownTokens][kQ8TileStride];
    __shared__ float s_dd[kQ8DownRows][2], s_md[kQ8DownRows][2];
    __shared__ __half2 s_dsx[kQ8DownTokens][2];

    const bool live_row = row0 + stage_row < width;
    const uint8_t* down_row = down_exps + base + size_t(row0 + stage_row) * row_bytes;

    for (int t0 = 0; t0 < count; t0 += kQ8DownTokens) {
        const int tokens = min(kQ8DownTokens, count - t0);
        const int tok_base = warp_n * 32;
        const int warp_tokens = max(0, min(32, tokens - tok_base));
        const int warp_groups = (warp_tokens + 7) >> 3;
        const bool live_tok = tok_row < tokens;
        const int8_t* xq = live_tok ? mid_q + size_t(out_start + t0 + tok_row) * ff_dim : nullptr;
        const __half2* xds = live_tok ? mid_ds + size_t(out_start + t0 + tok_row) * K_blks : nullptr;

        float c[2][4][4] = {};
        for (int k0 = 0; k0 < ff_dim; k0 += 256) {
            const uint8_t* blk = down_row + size_t(k0 >> 8) * 144;
            float d_sub[4], m_sub[4];
            decode_q4k_superblock_scales(blk, live_row, half_id, d_sub, m_sub);

            #pragma unroll
            for (int s64 = 0; s64 < 4; ++s64) {
                const int k = k0 + s64 * 64;
                stage_q4k_qs64_i8(blk, s64, live_row, half_id, s_wd[stage_row]);
                s_dd[stage_row][half_id] = d_sub[s64];
                s_md[stage_row][half_id] = m_sub[s64];
                if (xq) {
                    uint4 xv;
                    memcpy(&xv, xq + k + tok_seg, sizeof(xv));
                    *reinterpret_cast<uint4*>(&s_x[tok_row][tok_seg]) = xv;
                    if ((tid & 3) < 2) s_dsx[tok_row][tid & 1] = xds[(k >> 5) + (tid & 1)];
                } else {
                    *reinterpret_cast<uint4*>(&s_x[tok_row][tok_seg]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) s_dsx[tok_row][tid & 1] = __floats2half2_rn(0.0f, 0.0f);
                }
                __syncthreads();

                if (warp_groups > 0) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int col = sub * 32;
                        const int r0a = (warp_m * 2) * 16 + group, r1a = r0a + 8;
                        const int r0b = (warp_m * 2 + 1) * 16 + group, r1b = r0b + 8;
                        const uint32_t aa[4] = {
                            shared_u32_i8(&s_wd[r0a][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r1a][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r0a][col + 4 * tig + 16]),
                            shared_u32_i8(&s_wd[r1a][col + 4 * tig + 16]),
                        };
                        const uint32_t ab[4] = {
                            shared_u32_i8(&s_wd[r0b][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r1b][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r0b][col + 4 * tig + 16]),
                            shared_u32_i8(&s_wd[r1b][col + 4 * tig + 16]),
                        };
                        const float dda0 = s_dd[r0a][sub], dda1 = s_dd[r1a][sub];
                        const float mda0 = s_md[r0a][sub], mda1 = s_md[r1a][sub];
                        const float ddb0 = s_dd[r0b][sub], ddb1 = s_dd[r1b][sub];
                        const float mdb0 = s_md[r0b][sub], mdb1 = s_md[r1b][sub];

                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            if (g >= warp_groups) break;
                            const int tg = tok_base + g * 8;
                            const uint32_t b0 = shared_u32_i8(&s_x[tg + group][col + 4 * tig]);
                            const uint32_t b1 = shared_u32_i8(&s_x[tg + group][col + 4 * tig + 16]);
                            int32_t ida[4] = {}, idb[4] = {};
                            ik2::k::mma16832_s8(ida, aa, b0, b1);
                            ik2::k::mma16832_s8(idb, ab, b0, b1);

                            const float2 ds0 = __half22float2(s_dsx[tg + 2 * tig][sub]);
                            const float2 ds1 = __half22float2(s_dsx[tg + 2 * tig + 1][sub]);
                            c[0][g][0] = fmaf(dda0 * ds0.x, float(ida[0]), fmaf(-mda0, ds0.y, c[0][g][0]));
                            c[0][g][1] = fmaf(dda0 * ds1.x, float(ida[1]), fmaf(-mda0, ds1.y, c[0][g][1]));
                            c[0][g][2] = fmaf(dda1 * ds0.x, float(ida[2]), fmaf(-mda1, ds0.y, c[0][g][2]));
                            c[0][g][3] = fmaf(dda1 * ds1.x, float(ida[3]), fmaf(-mda1, ds1.y, c[0][g][3]));
                            c[1][g][0] = fmaf(ddb0 * ds0.x, float(idb[0]), fmaf(-mdb0, ds0.y, c[1][g][0]));
                            c[1][g][1] = fmaf(ddb0 * ds1.x, float(idb[1]), fmaf(-mdb0, ds1.y, c[1][g][1]));
                            c[1][g][2] = fmaf(ddb1 * ds0.x, float(idb[2]), fmaf(-mdb1, ds0.y, c[1][g][2]));
                            c[1][g][3] = fmaf(ddb1 * ds1.x, float(idb[3]), fmaf(-mdb1, ds1.y, c[1][g][3]));
                        }
                    }
                }
                __syncthreads();
            }
        }
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g >= warp_groups) break;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = t0 + tok_base + g * 8 + 2 * tig + (i & 1);
                    const int row = row0 + (warp_m * 2 + rt) * 16 + group + (i >> 1) * 8;
                    if (idx < count && row < width) out[size_t(out_start + idx) * width + row] = c[rt][g][i];
                }
            }
        }
    }
#endif
}

// IQ formats supported by the INT8 Tensor-Core (m16n8k32) prefill MMA path (zero offset/delta).
// IQ4_XS/IQ3_S/IQ3_XXS/IQ2_XXS have one scale per 32 weights; IQ2_S/IQ2_XS have two 16-weight sub-scales
// per 32 weights (handled with two half-masked m16n8k32 ops). Covers 39/40 gate+up & 40/40 down layers in GSQ-RCO.
__host__ __device__ constexpr bool is_iq_mma_two_half_scales(uint32_t q) {
    return q == QUANT_IQ2_XS || q == QUANT_IQ2_S;
}

__host__ __device__ constexpr bool is_iq_mma_i8_type(uint32_t q) {
    return q == QUANT_IQ4_XS || q == QUANT_IQ3_S || q == QUANT_IQ3_XXS || q == QUANT_IQ2_XXS ||
           q == QUANT_IQ2_XS || q == QUANT_IQ2_S;
}

template <Quant Q>
__device__ __forceinline__ void stage_iq_qs64_i8(const uint8_t* __restrict__ blk, int s64, bool live, int half_id,
                                                 int8_t* __restrict__ dst_w, float* __restrict__ dst_d) {
    int32_t* w32 = reinterpret_cast<int32_t*>(dst_w + half_id * 32);
    if (!live) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) w32[i] = 0;
        dst_d[2 * half_id + 0] = 0.0f;
        dst_d[2 * half_id + 1] = 0.0f;
        return;
    }
    const int ib32 = s64 * 2 + half_id;
    float db0 = 0.0f, db1 = 0.0f, delta = 0.0f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        int32_t w0, w1;
        float db = 0.0f;
        decode8_iq_i8<Q>(blk, ib32 * 4 + l, db, w0, w1, delta);
        w32[2 * l + 0] = w0;
        w32[2 * l + 1] = w1;
        if (l == 0) db0 = db;
        if (l == 2) db1 = db;
    }
    dst_d[2 * half_id + 0] = db0;
    dst_d[2 * half_id + 1] = db1;
}

template <Quant Q>
__global__ void moe_tile_gate_up_iq_q8_kernel(const uint8_t* __restrict__ gate_exps, const uint8_t* __restrict__ up_exps,
                                              size_t row_bytes, size_t expert_bytes,
                                              const int8_t* __restrict__ hidden_q, const __half2* __restrict__ hidden_ds,
                                              const int* __restrict__ exp_offsets, const int* __restrict__ bucket_tok,
                                              __half* __restrict__ mid, int K, int ff_dim,
                                              const int* __restrict__ slot_of, int exp_begin = 0, int slot_base = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int expert = exp_begin + blockIdx.y;
    const int start = exp_offsets[expert];
    const int out_start = start - slot_base;
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kQ8IqGateRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;
    const bool is_up = (tid >= 128);
    const int ltid = tid & 127;
    const int stage_row = ltid >> 1, half_id = ltid & 1;
    const int tok_row0 = tid >> 2, tok_row1 = 64 + (tid >> 2), tok_seg = (tid & 3) * 16;
    const int K_blks = K >> 5;
    constexpr int bb = iq_dp4a_block_bytes(Q);
    constexpr bool kTwoHalf = is_iq_mma_two_half_scales(Q);

    __shared__ int8_t s_wg[kQ8IqGateRows][kQ8TileStride];
    __shared__ int8_t s_wu[kQ8IqGateRows][kQ8TileStride];
    __shared__ int8_t s_x[kQ8TileTokens][kQ8TileStride];
    __shared__ float s_dg[kQ8IqGateRows][4], s_du[kQ8IqGateRows][4];
    __shared__ __half2 s_dsx[kQ8TileTokens][2];

    const bool live_row = (row0 + stage_row < ff_dim);
    const uint8_t* w_row = (is_up ? up_exps : gate_exps) + base + size_t(row0 + stage_row) * row_bytes;
    int8_t* dst_w_row = is_up ? s_wu[stage_row] : s_wg[stage_row];
    float* dst_d_row = is_up ? s_du[stage_row] : s_dg[stage_row];

    for (int t0 = 0; t0 < count; t0 += kQ8TileTokens) {
        const int tokens = min(kQ8TileTokens, count - t0);
        const int tok_base = warp_n * 32;
        const int warp_tokens = max(0, min(32, tokens - tok_base));
        const int warp_groups = (warp_tokens + 7) >> 3;

        const bool live_tok0 = tok_row0 < tokens;
        const int tok_id0 = live_tok0 ? bucket_tok[start + t0 + tok_row0] : 0;
        const int8_t* xq0 = live_tok0 ? hidden_q + size_t(tok_id0) * K : nullptr;
        const __half2* xds0 = live_tok0 ? hidden_ds + size_t(tok_id0) * K_blks : nullptr;

        const bool live_tok1 = tok_row1 < tokens;
        const int tok_id1 = live_tok1 ? bucket_tok[start + t0 + tok_row1] : 0;
        const int8_t* xq1 = live_tok1 ? hidden_q + size_t(tok_id1) * K : nullptr;
        const __half2* xds1 = live_tok1 ? hidden_ds + size_t(tok_id1) * K_blks : nullptr;

        float cg[2][4][4] = {}, cu[2][4][4] = {};
        for (int k0 = 0; k0 < K; k0 += 256) {
            const uint8_t* blk = w_row + size_t(k0 >> 8) * bb;
            #pragma unroll
            for (int s64 = 0; s64 < 4; ++s64) {
                const int k = k0 + s64 * 64;
                stage_iq_qs64_i8<Q>(blk, s64, live_row, half_id, dst_w_row, dst_d_row);
                if (xq0) {
                    uint4 xv;
                    memcpy(&xv, xq0 + k + tok_seg, sizeof(xv));
                    *reinterpret_cast<uint4*>(&s_x[tok_row0][tok_seg]) = xv;
                    if ((tid & 3) < 2) s_dsx[tok_row0][tid & 1] = xds0[(k >> 5) + (tid & 1)];
                } else {
                    *reinterpret_cast<uint4*>(&s_x[tok_row0][tok_seg]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) s_dsx[tok_row0][tid & 1] = __floats2half2_rn(0.0f, 0.0f);
                }
                if (xq1) {
                    uint4 xv;
                    memcpy(&xv, xq1 + k + tok_seg, sizeof(xv));
                    *reinterpret_cast<uint4*>(&s_x[tok_row1][tok_seg]) = xv;
                    if ((tid & 3) < 2) s_dsx[tok_row1][tid & 1] = xds1[(k >> 5) + (tid & 1)];
                } else if (tokens > 64) {
                    *reinterpret_cast<uint4*>(&s_x[tok_row1][tok_seg]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) s_dsx[tok_row1][tid & 1] = __floats2half2_rn(0.0f, 0.0f);
                }
                __syncthreads();

                if (warp_groups > 0) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int col = sub * 32;
                        #pragma unroll
                        for (int rt = 0; rt < 2; ++rt) {
                            const int r0 = (warp_m * 2 + rt) * 16 + group;
                            const int r1 = r0 + 8;
                            const uint32_t ag[4] = {
                                shared_u32_i8(&s_wg[r0][col + 4 * tig]),
                                shared_u32_i8(&s_wg[r1][col + 4 * tig]),
                                shared_u32_i8(&s_wg[r0][col + 4 * tig + 16]),
                                shared_u32_i8(&s_wg[r1][col + 4 * tig + 16]),
                            };
                            const uint32_t au[4] = {
                                shared_u32_i8(&s_wu[r0][col + 4 * tig]),
                                shared_u32_i8(&s_wu[r1][col + 4 * tig]),
                                shared_u32_i8(&s_wu[r0][col + 4 * tig + 16]),
                                shared_u32_i8(&s_wu[r1][col + 4 * tig + 16]),
                            };
                            const float dg0 = s_dg[r0][2 * sub], dg1 = s_dg[r1][2 * sub];
                            const float du0 = s_du[r0][2 * sub], du1 = s_du[r1][2 * sub];
                            const float dg0_hi = kTwoHalf ? s_dg[r0][2 * sub + 1] : 0.0f;
                            const float dg1_hi = kTwoHalf ? s_dg[r1][2 * sub + 1] : 0.0f;
                            const float du0_hi = kTwoHalf ? s_du[r0][2 * sub + 1] : 0.0f;
                            const float du1_hi = kTwoHalf ? s_du[r1][2 * sub + 1] : 0.0f;

                            #pragma unroll
                            for (int g = 0; g < 4; ++g) {
                                if (g >= warp_groups) break;
                                const int tg = tok_base + g * 8;
                                const uint32_t b0 = shared_u32_i8(&s_x[tg + group][col + 4 * tig]);
                                const uint32_t b1 = shared_u32_i8(&s_x[tg + group][col + 4 * tig + 16]);
                                const float dx0 = __low2float(s_dsx[tg + 2 * tig][sub]);
                                const float dx1 = __low2float(s_dsx[tg + 2 * tig + 1][sub]);
                                if constexpr (kTwoHalf) {
                                    int32_t ig0[4] = {}, ig1[4] = {}, iu0[4] = {}, iu1[4] = {};
                                    ik2::k::mma16816_s8(ig0, ag[0], ag[1], b0);
                                    ik2::k::mma16816_s8(ig1, ag[2], ag[3], b1);
                                    ik2::k::mma16816_s8(iu0, au[0], au[1], b0);
                                    ik2::k::mma16816_s8(iu1, au[2], au[3], b1);
                                    cg[rt][g][0] = fmaf(dx0, fmaf(dg0, float(ig0[0]), dg0_hi * float(ig1[0])), cg[rt][g][0]);
                                    cg[rt][g][1] = fmaf(dx1, fmaf(dg0, float(ig0[1]), dg0_hi * float(ig1[1])), cg[rt][g][1]);
                                    cg[rt][g][2] = fmaf(dx0, fmaf(dg1, float(ig0[2]), dg1_hi * float(ig1[2])), cg[rt][g][2]);
                                    cg[rt][g][3] = fmaf(dx1, fmaf(dg1, float(ig0[3]), dg1_hi * float(ig1[3])), cg[rt][g][3]);
                                    cu[rt][g][0] = fmaf(dx0, fmaf(du0, float(iu0[0]), du0_hi * float(iu1[0])), cu[rt][g][0]);
                                    cu[rt][g][1] = fmaf(dx1, fmaf(du0, float(iu0[1]), du0_hi * float(iu1[1])), cu[rt][g][1]);
                                    cu[rt][g][2] = fmaf(dx0, fmaf(du1, float(iu0[2]), du1_hi * float(iu1[2])), cu[rt][g][2]);
                                    cu[rt][g][3] = fmaf(dx1, fmaf(du1, float(iu0[3]), du1_hi * float(iu1[3])), cu[rt][g][3]);
                                } else {
                                    int32_t ig[4] = {}, iu[4] = {};
                                    ik2::k::mma16832_s8(ig, ag, b0, b1);
                                    ik2::k::mma16832_s8(iu, au, b0, b1);
                                    cg[rt][g][0] = fmaf(dg0 * dx0, float(ig[0]), cg[rt][g][0]);
                                    cg[rt][g][1] = fmaf(dg0 * dx1, float(ig[1]), cg[rt][g][1]);
                                    cg[rt][g][2] = fmaf(dg1 * dx0, float(ig[2]), cg[rt][g][2]);
                                    cg[rt][g][3] = fmaf(dg1 * dx1, float(ig[3]), cg[rt][g][3]);
                                    cu[rt][g][0] = fmaf(du0 * dx0, float(iu[0]), cu[rt][g][0]);
                                    cu[rt][g][1] = fmaf(du0 * dx1, float(iu[1]), cu[rt][g][1]);
                                    cu[rt][g][2] = fmaf(du1 * dx0, float(iu[2]), cu[rt][g][2]);
                                    cu[rt][g][3] = fmaf(du1 * dx1, float(iu[3]), cu[rt][g][3]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g >= warp_groups) break;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = t0 + tok_base + g * 8 + 2 * tig + (i & 1);
                    const int row = row0 + (warp_m * 2 + rt) * 16 + group + (i >> 1) * 8;
                    if (idx >= count || row >= ff_dim) continue;
                    const float v = cg[rt][g][i];
                    mid[size_t(out_start + idx) * ff_dim + row] = __float2half_rn(v * d_sigmoid(v) * cu[rt][g][i]);
                }
            }
        }
    }
#endif
}

template <Quant Q>
__global__ void moe_tile_down_iq_q8_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t expert_bytes,
                                           const int8_t* __restrict__ mid_q, const __half2* __restrict__ mid_ds,
                                           const int* __restrict__ exp_offsets, float* __restrict__ out,
                                           int ff_dim, int width, const int* __restrict__ slot_of,
                                           int exp_begin = 0, int slot_base = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int expert = exp_begin + blockIdx.y;
    const int start = exp_offsets[expert];
    const int out_start = start - slot_base;
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kQ8DownRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;
    const int stage_row = tid >> 1, half_id = tid & 1;
    const int tok_row = tid >> 2, tok_seg = (tid & 3) * 16;
    const int K_blks = ff_dim >> 5;
    constexpr int bb = iq_dp4a_block_bytes(Q);
    constexpr bool kTwoHalf = is_iq_mma_two_half_scales(Q);

    __shared__ int8_t s_wd[kQ8DownRows][kQ8TileStride];
    __shared__ int8_t s_x[kQ8DownTokens][kQ8TileStride];
    __shared__ float s_dd[kQ8DownRows][4];
    __shared__ __half2 s_dsx[kQ8DownTokens][2];

    const bool live_row = row0 + stage_row < width;
    const uint8_t* down_row = down_exps + base + size_t(row0 + stage_row) * row_bytes;

    for (int t0 = 0; t0 < count; t0 += kQ8DownTokens) {
        const int tokens = min(kQ8DownTokens, count - t0);
        const int tok_base = warp_n * 32;
        const int warp_tokens = max(0, min(32, tokens - tok_base));
        const int warp_groups = (warp_tokens + 7) >> 3;
        const bool live_tok = tok_row < tokens;
        const int8_t* xq = live_tok ? mid_q + size_t(out_start + t0 + tok_row) * ff_dim : nullptr;
        const __half2* xds = live_tok ? mid_ds + size_t(out_start + t0 + tok_row) * K_blks : nullptr;

        float c[2][4][4] = {};
        for (int k0 = 0; k0 < ff_dim; k0 += 256) {
            const uint8_t* blk = down_row + size_t(k0 >> 8) * bb;
            #pragma unroll
            for (int s64 = 0; s64 < 4; ++s64) {
                const int k = k0 + s64 * 64;
                stage_iq_qs64_i8<Q>(blk, s64, live_row, half_id, s_wd[stage_row], s_dd[stage_row]);
                if (xq) {
                    uint4 xv;
                    memcpy(&xv, xq + k + tok_seg, sizeof(xv));
                    *reinterpret_cast<uint4*>(&s_x[tok_row][tok_seg]) = xv;
                    if ((tid & 3) < 2) s_dsx[tok_row][tid & 1] = xds[(k >> 5) + (tid & 1)];
                } else {
                    *reinterpret_cast<uint4*>(&s_x[tok_row][tok_seg]) = make_uint4(0, 0, 0, 0);
                    if ((tid & 3) < 2) s_dsx[tok_row][tid & 1] = __floats2half2_rn(0.0f, 0.0f);
                }
                __syncthreads();

                if (warp_groups > 0) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int col = sub * 32;
                        const int r0a = (warp_m * 2) * 16 + group, r1a = r0a + 8;
                        const int r0b = (warp_m * 2 + 1) * 16 + group, r1b = r0b + 8;
                        const uint32_t aa[4] = {
                            shared_u32_i8(&s_wd[r0a][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r1a][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r0a][col + 4 * tig + 16]),
                            shared_u32_i8(&s_wd[r1a][col + 4 * tig + 16]),
                        };
                        const uint32_t ab[4] = {
                            shared_u32_i8(&s_wd[r0b][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r1b][col + 4 * tig]),
                            shared_u32_i8(&s_wd[r0b][col + 4 * tig + 16]),
                            shared_u32_i8(&s_wd[r1b][col + 4 * tig + 16]),
                        };
                        const float dda0 = s_dd[r0a][2 * sub], dda1 = s_dd[r1a][2 * sub];
                        const float ddb0 = s_dd[r0b][2 * sub], ddb1 = s_dd[r1b][2 * sub];
                        const float dda0_hi = kTwoHalf ? s_dd[r0a][2 * sub + 1] : 0.0f;
                        const float dda1_hi = kTwoHalf ? s_dd[r1a][2 * sub + 1] : 0.0f;
                        const float ddb0_hi = kTwoHalf ? s_dd[r0b][2 * sub + 1] : 0.0f;
                        const float ddb1_hi = kTwoHalf ? s_dd[r1b][2 * sub + 1] : 0.0f;

                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            if (g >= warp_groups) break;
                            const int tg = tok_base + g * 8;
                            const uint32_t b0 = shared_u32_i8(&s_x[tg + group][col + 4 * tig]);
                            const uint32_t b1 = shared_u32_i8(&s_x[tg + group][col + 4 * tig + 16]);
                            const float dx0 = __low2float(s_dsx[tg + 2 * tig][sub]);
                            const float dx1 = __low2float(s_dsx[tg + 2 * tig + 1][sub]);
                            if constexpr (kTwoHalf) {
                                int32_t ida0[4] = {}, ida1[4] = {}, idb0[4] = {}, idb1[4] = {};
                                ik2::k::mma16816_s8(ida0, aa[0], aa[1], b0);
                                ik2::k::mma16816_s8(ida1, aa[2], aa[3], b1);
                                ik2::k::mma16816_s8(idb0, ab[0], ab[1], b0);
                                ik2::k::mma16816_s8(idb1, ab[2], ab[3], b1);
                                c[0][g][0] = fmaf(dx0, fmaf(dda0, float(ida0[0]), dda0_hi * float(ida1[0])), c[0][g][0]);
                                c[0][g][1] = fmaf(dx1, fmaf(dda0, float(ida0[1]), dda0_hi * float(ida1[1])), c[0][g][1]);
                                c[0][g][2] = fmaf(dx0, fmaf(dda1, float(ida0[2]), dda1_hi * float(ida1[2])), c[0][g][2]);
                                c[0][g][3] = fmaf(dx1, fmaf(dda1, float(ida0[3]), dda1_hi * float(ida1[3])), c[0][g][3]);
                                c[1][g][0] = fmaf(dx0, fmaf(ddb0, float(idb0[0]), ddb0_hi * float(idb1[0])), c[1][g][0]);
                                c[1][g][1] = fmaf(dx1, fmaf(ddb0, float(idb0[1]), ddb0_hi * float(idb1[1])), c[1][g][1]);
                                c[1][g][2] = fmaf(dx0, fmaf(ddb1, float(idb0[2]), ddb1_hi * float(idb1[2])), c[1][g][2]);
                                c[1][g][3] = fmaf(dx1, fmaf(ddb1, float(idb0[3]), ddb1_hi * float(idb1[3])), c[1][g][3]);
                            } else {
                                int32_t ida[4] = {}, idb[4] = {};
                                ik2::k::mma16832_s8(ida, aa, b0, b1);
                                ik2::k::mma16832_s8(idb, ab, b0, b1);
                                c[0][g][0] = fmaf(dda0 * dx0, float(ida[0]), c[0][g][0]);
                                c[0][g][1] = fmaf(dda0 * dx1, float(ida[1]), c[0][g][1]);
                                c[0][g][2] = fmaf(dda1 * dx0, float(ida[2]), c[0][g][2]);
                                c[0][g][3] = fmaf(dda1 * dx1, float(ida[3]), c[0][g][3]);
                                c[1][g][0] = fmaf(ddb0 * dx0, float(idb[0]), c[1][g][0]);
                                c[1][g][1] = fmaf(ddb0 * dx1, float(idb[1]), c[1][g][1]);
                                c[1][g][2] = fmaf(ddb1 * dx0, float(idb[2]), c[1][g][2]);
                                c[1][g][3] = fmaf(ddb1 * dx1, float(idb[3]), c[1][g][3]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g >= warp_groups) break;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = t0 + tok_base + g * 8 + 2 * tig + (i & 1);
                    const int row = row0 + (warp_m * 2 + rt) * 16 + group + (i >> 1) * 8;
                    if (idx < count && row < width) out[size_t(out_start + idx) * width + row] = c[rt][g][i];
                }
            }
        }
    }
#endif
}

// y[m][row] = w[row] . x[m] for a tile of 64 rows and up to 64 tokens, like the expert tiles.
// Unlike dequantizing the matrix for cuBLAS, this costs about the same for 8 tokens as for 64.
// A block walks its columns in sequence, so a matrix with few rows would keep few threads
// busy: blocks along z split the columns and write partial sums for linear_sum_kernel.
template <Quant Q>
__global__ void linear_tile_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const __half* __restrict__ x,
                                   float* __restrict__ out, int K, int N, int M) {
    const int row0 = blockIdx.x * kTileRows, t0 = blockIdx.y * kTileTokens;
    const int span = K / gridDim.z, k_begin = blockIdx.z * span;
    const int tokens = min(kTileTokens, M - t0);
    const int groups = (tokens + 7) / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int stage_row = tid >> 1, stage_half = (tid & 1) * kStageSpan;
    const bool live_row = row0 + stage_row < N;
    const uint8_t* weights = w + size_t(row0 + stage_row) * row_bytes;
    const __half* in = stage_row < tokens ? x + size_t(t0 + stage_row) * K : nullptr;

    __shared__ __half s_w[kTileRows][kTileStride];
    __shared__ __half s_x[kTileTokens][kTileStride];
    float c[8][4] = {};
    for (int k = k_begin; k < k_begin + span; k += kTileColumns) {
        stage_weights<Q>(weights, k + stage_half, live_row, &s_w[stage_row][stage_half]);
        stage_activations(in ? in + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
        __syncthreads();
        #pragma unroll
        for (int column = 0; column < kTileColumns; column += 16) {
            uint32_t a[4];
            tile_fragment(s_w, warp * 16 + group, column, tig, a);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g >= groups) break;
                ik2::k::mma16816(c[g], a, shared_pair(&s_x[g * 8 + group][column + 2 * tig]),
                                 shared_pair(&s_x[g * 8 + group][column + 2 * tig + 8]));
            }
        }
        __syncthreads();
    }
    float* y = out + size_t(blockIdx.z) * M * N;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = t0 + g * 8 + 2 * tig + (i & 1);
            const int row = row0 + warp * 16 + group + (i >> 1) * 8;
            if (m < M && row < N) y[size_t(m) * N + row] = c[g][i];
        }
    }
}

__global__ void linear_sum_kernel(const float* __restrict__ parts, float* __restrict__ y, size_t n, int count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    for (int z = 0; z < count; ++z) sum += parts[size_t(z) * n + i];
    y[i] = sum;
}

// Sum each token's routed experts in routing order, then the shared expert.
__global__ void moe_sum_slots_kernel(const float* __restrict__ slot_out, const int* __restrict__ bucket_pos,
                                     const float* __restrict__ exp_w, const float* __restrict__ sh_out,
                                     const float* __restrict__ sh_logit, float* __restrict__ out,
                                     int width, int k_used, int M) {
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= M * w4) return;
        const int m = idx / w4, col4 = idx - m * w4;
        const float4* slot4 = reinterpret_cast<const float4*>(slot_out);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int slot = 0; slot < k_used; ++slot) {
            const int pair = m * k_used + slot;
            const float w = exp_w[pair];
            const float4 v = slot4[size_t(bucket_pos[pair]) * w4 + col4];
            sum.x = fmaf(v.x, w, sum.x);
            sum.y = fmaf(v.y, w, sum.y);
            sum.z = fmaf(v.z, w, sum.z);
            sum.w = fmaf(v.w, w, sum.w);
        }
        const float sw = d_sigmoid(sh_logit[m]);
        const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            fmaf(sv.x, sw, sum.x), fmaf(sv.y, sw, sum.y), fmaf(sv.z, sw, sum.z), fmaf(sv.w, sw, sum.w));
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * width) return;
    const int m = idx / width, column = idx - m * width;
    float sum = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const int pair = m * k_used + slot;
        sum = fmaf(slot_out[size_t(bucket_pos[pair]) * width + column], exp_w[pair], sum);
    }
    out[idx] = fmaf(sh_out[idx], d_sigmoid(sh_logit[m]), sum);
}

// Deterministic expert-slice accumulator for window-wide MoE prefill (avoids atomicAdd and caps scratch).
__global__ void moe_accum_slice_kernel(const float* __restrict__ slot_out, const int* __restrict__ exp_ids,
                                       const int* __restrict__ bucket_pos, const float* __restrict__ exp_w,
                                       const float* __restrict__ sh_out, const float* __restrict__ sh_logit,
                                       float* __restrict__ out, int width, int k_used, int M,
                                       int e0, int e1, int slot_base, bool is_first, bool is_last) {
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= M * w4) return;
        const int m = idx / w4, col4 = idx - m * w4;
        const float4* slot4 = reinterpret_cast<const float4*>(slot_out);
        float4 sum = is_first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : reinterpret_cast<float4*>(out)[idx];
        for (int slot = 0; slot < k_used; ++slot) {
            const int pair = m * k_used + slot;
            const int eid = exp_ids[pair];
            if (eid >= e0 && eid < e1) {
                const float w = exp_w[pair];
                const float4 v = slot4[size_t(bucket_pos[pair] - slot_base) * w4 + col4];
                sum.x = fmaf(v.x, w, sum.x);
                sum.y = fmaf(v.y, w, sum.y);
                sum.z = fmaf(v.z, w, sum.z);
                sum.w = fmaf(v.w, w, sum.w);
            }
        }
        if (is_last) {
            const float sw = d_sigmoid(sh_logit[m]);
            const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx];
            sum = make_float4(fmaf(sv.x, sw, sum.x), fmaf(sv.y, sw, sum.y),
                              fmaf(sv.z, sw, sum.z), fmaf(sv.w, sw, sum.w));
        }
        reinterpret_cast<float4*>(out)[idx] = sum;
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * width) return;
    const int m = idx / width, column = idx - m * width;
    float sum = is_first ? 0.0f : out[idx];
    for (int slot = 0; slot < k_used; ++slot) {
        const int pair = m * k_used + slot;
        const int eid = exp_ids[pair];
        if (eid >= e0 && eid < e1) {
            sum = fmaf(slot_out[size_t(bucket_pos[pair] - slot_base) * width + column], exp_w[pair], sum);
        }
    }
    if (is_last) sum = fmaf(sh_out[idx], d_sigmoid(sh_logit[m]), sum);
    out[idx] = sum;
}

// ---- Attention for a prefill chunk on tensor cores ----
//
// One block serves one query position and one KV head. The query heads that share the
// KV head, at most eight, are the columns of the product.

__device__ __forceinline__ uint32_t load_half_pair(const __half* p) {
    uint32_t bits = 0;
    if (p) memcpy(&bits, p, sizeof(bits));
    return bits;
}

__device__ inline uint32_t load_kv_pair_q8_scaled(const int8_t* row, float s, int col) {
    if (!row) return 0u;
    const int8_t a = row[col], b = row[col + 1];
    const __half2 h2 = __floats2half2_rn(float(a) * s, float(b) * s);
    uint32_t bits;
    memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

__device__ inline uint32_t load_kv_pair_q4_scaled(const uint8_t* row, float s, float mn, int col) {
    if (!row) return 0u;
    const uint8_t byte = row[col >> 1];
    const __half2 h2 = __floats2half2_rn(fmaf(float(byte & 15), s, mn), fmaf(float(byte >> 4), s, mn));
    uint32_t bits;
    memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

template <KvMode KV>
__device__ inline void stage_kv_vec8(__half* dst, const void* base_v, const void* sc_base_v,
                                     size_t pos, size_t kv_stride, size_t sc_stride, int v) {
    if constexpr (KV == KvMode::Q8) {
        uint2 raw;
        memcpy(&raw, static_cast<const int8_t*>(base_v) + pos * kv_stride + v * 8, sizeof(raw));
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        const __half* sc_base = static_cast<const __half*>(sc_base_v);
        const float s = __half2float(sc_base[pos * sc_stride + (v >> 2)]);
        __half out_h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_h[i] = __float2half_rn(float(q[i]) * s);
        uint4 packed;
        memcpy(&packed, out_h, sizeof(packed));
        *reinterpret_cast<uint4*>(dst) = packed;
    } else if constexpr (KV == KvMode::Q4) {
        uint32_t raw;
        memcpy(&raw, static_cast<const uint8_t*>(base_v) + pos * kv_stride + v * 4, sizeof(raw));
        const __half2 sm = static_cast<const __half2*>(sc_base_v)[pos * sc_stride + (v >> 2)];
        const float s = __low2float(sm);
        const float mn = __high2float(sm);
        __half out_h[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t byte = (raw >> (i * 8)) & 0xFFu;
            out_h[2 * i] = __float2half_rn(fmaf(float(byte & 15u), s, mn));
            out_h[2 * i + 1] = __float2half_rn(fmaf(float(byte >> 4), s, mn));
        }
        uint4 packed;
        memcpy(&packed, out_h, sizeof(packed));
        *reinterpret_cast<uint4*>(dst) = packed;
    } else {
        uint4 kv;
        memcpy(&kv, static_cast<const __half*>(base_v) + pos * kv_stride + v * 8, sizeof(kv));
        *reinterpret_cast<uint4*>(dst) = kv;
    }
}

// scores[m][head][j] = q[m][head] . key[j] * scale over the visible keys of query m.
template <KvMode KV>
__global__ void attn_mma_scores_kernel(const __half* __restrict__ qg, const void* __restrict__ k_cache_v,
                                       const void* __restrict__ k_scales_v,
                                       const int* __restrict__ selected, const int* __restrict__ visible,
                                       const int* __restrict__ use_selected, float* __restrict__ scores,
                                       int heads, int kv_heads, int head_dim, int selected_stride, int cap) {
    const int kv_head = blockIdx.x, m = blockIdx.y;
    const int count = visible[m];
    const int* sel = use_selected[m] ? selected + size_t(m) * selected_stride : nullptr;
    const int group = threadIdx.x >> 2, tig = threadIdx.x & 3;
    const int per_kv = heads / kv_heads;
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * (head_dim >> 1)) : (size_t(kv_heads) * head_dim);
    const size_t kv_head_off = (KV == KvMode::Q4) ? (size_t(kv_head) * (head_dim >> 1)) : (size_t(kv_head) * head_dim);
    const int n_groups = head_dim >> 5;
    const size_t sc_stride = size_t(kv_heads) * n_groups;
    // Columns past the heads of this KV head stay zero.
    const __half* q = group < per_kv ? qg + (size_t(m) * heads + kv_head * per_kv + group) * 2 * head_dim : nullptr;
    const float scale = rsqrtf(float(head_dim));
    float* out = scores + (size_t(m) * heads + kv_head * per_kv) * cap;

    // Blocks along z share the key tiles of one query.
    for (int j0 = (blockIdx.z * blockDim.y + threadIdx.y) * 16; j0 < count; j0 += gridDim.z * blockDim.y * 16) {
        int pos[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = j0 + group + half * 8;
            pos[half] = j < count ? (sel ? sel[j] : j) : -1;
        }
        float c[4] = {};
        if constexpr (KV == KvMode::Q8) {
            const int8_t* k0 = pos[0] >= 0 ? static_cast<const int8_t*>(k_cache_v) + size_t(pos[0]) * kv_stride + kv_head_off : nullptr;
            const int8_t* k1 = pos[1] >= 0 ? static_cast<const int8_t*>(k_cache_v) + size_t(pos[1]) * kv_stride + kv_head_off : nullptr;
            const __half* ks = static_cast<const __half*>(k_scales_v);
            const __half* s0 = pos[0] >= 0 ? ks + size_t(pos[0]) * sc_stride + size_t(kv_head) * n_groups : nullptr;
            const __half* s1 = pos[1] >= 0 ? ks + size_t(pos[1]) * sc_stride + size_t(kv_head) * n_groups : nullptr;
            for (int g = 0; g < head_dim; g += 32) {
                const float sc0 = s0 ? __half2float(s0[g >> 5]) : 0.0f;
                const float sc1 = s1 ? __half2float(s1[g >> 5]) : 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 32; sub += 16) {
                    const int col = g + sub + 2 * tig;
                    const uint32_t a[4] = {load_kv_pair_q8_scaled(k0, sc0, col),
                                           load_kv_pair_q8_scaled(k1, sc1, col),
                                           load_kv_pair_q8_scaled(k0, sc0, col + 8),
                                           load_kv_pair_q8_scaled(k1, sc1, col + 8)};
                    ik2::k::mma16816(c, a, load_half_pair(q ? q + col : nullptr), load_half_pair(q ? q + col + 8 : nullptr));
                }
            }
        } else if constexpr (KV == KvMode::Q4) {
            const uint8_t* k0 = pos[0] >= 0 ? static_cast<const uint8_t*>(k_cache_v) + size_t(pos[0]) * kv_stride + kv_head_off : nullptr;
            const uint8_t* k1 = pos[1] >= 0 ? static_cast<const uint8_t*>(k_cache_v) + size_t(pos[1]) * kv_stride + kv_head_off : nullptr;
            const __half2* ks = static_cast<const __half2*>(k_scales_v);
            const __half2* s0 = pos[0] >= 0 ? ks + size_t(pos[0]) * sc_stride + size_t(kv_head) * n_groups : nullptr;
            const __half2* s1 = pos[1] >= 0 ? ks + size_t(pos[1]) * sc_stride + size_t(kv_head) * n_groups : nullptr;
            for (int g = 0; g < head_dim; g += 32) {
                const float sc0 = s0 ? __low2float(s0[g >> 5]) : 0.0f;
                const float mn0 = s0 ? __high2float(s0[g >> 5]) : 0.0f;
                const float sc1 = s1 ? __low2float(s1[g >> 5]) : 0.0f;
                const float mn1 = s1 ? __high2float(s1[g >> 5]) : 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 32; sub += 16) {
                    const int col = g + sub + 2 * tig;
                    const uint32_t a[4] = {load_kv_pair_q4_scaled(k0, sc0, mn0, col),
                                           load_kv_pair_q4_scaled(k1, sc1, mn1, col),
                                           load_kv_pair_q4_scaled(k0, sc0, mn0, col + 8),
                                           load_kv_pair_q4_scaled(k1, sc1, mn1, col + 8)};
                    ik2::k::mma16816(c, a, load_half_pair(q ? q + col : nullptr), load_half_pair(q ? q + col + 8 : nullptr));
                }
            }
        } else {
            const __half* key[2] = {
                pos[0] >= 0 ? static_cast<const __half*>(k_cache_v) + size_t(pos[0]) * kv_stride + kv_head_off : nullptr,
                pos[1] >= 0 ? static_cast<const __half*>(k_cache_v) + size_t(pos[1]) * kv_stride + kv_head_off : nullptr,
            };
            for (int k = 0; k < head_dim; k += 16) {
                const int col = k + 2 * tig;
                const uint32_t a[4] = {load_half_pair(key[0] ? key[0] + col : nullptr),
                                       load_half_pair(key[1] ? key[1] + col : nullptr),
                                       load_half_pair(key[0] ? key[0] + col + 8 : nullptr),
                                       load_half_pair(key[1] ? key[1] + col + 8 : nullptr)};
                ik2::k::mma16816(c, a, load_half_pair(q ? q + col : nullptr), load_half_pair(q ? q + col + 8 : nullptr));
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = j0 + group + (i >> 1) * 8;
            const int head = 2 * tig + (i & 1);
            if (j < count && head < per_kv) out[size_t(head) * cap + j] = c[i] * scale;
        }
    }
}

// Softmax over the visible keys of one query head. Entries up to the next multiple of 16 are zero.
__global__ void attn_softmax_kernel(const float* __restrict__ scores, const int* __restrict__ visible,
                                    __half* __restrict__ probs, int heads, int cap) {
    const int head = blockIdx.x, m = blockIdx.y;
    const int count = visible[m];
    const float* row = scores + (size_t(m) * heads + head) * cap;
    __half* out = probs + (size_t(m) * heads + head) * cap;
    __shared__ float reduce[32];
    __shared__ float peak, denom;

    float best = -INFINITY;
    for (int j = threadIdx.x; j < count; j += blockDim.x) best = fmaxf(best, row[j]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, offset));
    if ((threadIdx.x & 31) == 0) reduce[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        float value = reduce[0];
        for (int w = 1; w < blockDim.x / 32; ++w) value = fmaxf(value, reduce[w]);
        peak = value;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int j = threadIdx.x; j < count; j += blockDim.x) sum += expf(row[j] - peak);
    sum = warp_reduce_sum(sum);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) reduce[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float value = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) value += reduce[w];
        denom = value;
    }
    __syncthreads();

    const float inv = 1.0f / denom;
    const int padded = (count + 15) & ~15;
    for (int j = threadIdx.x; j < padded; j += blockDim.x) {
        out[j] = __float2half_rn(j < count ? expf(row[j] - peak) * inv : 0.0f);
    }
}

// out[m][head] = sigmoid(gate) * sum_j probs[m][head][j] * value[j].
template <KvMode KV>
__global__ void attn_mma_values_kernel(const __half* __restrict__ probs, const void* __restrict__ v_cache_v,
                                       const void* __restrict__ v_scales_v,
                                       const int* __restrict__ selected, const int* __restrict__ visible,
                                       const int* __restrict__ use_selected, const float* __restrict__ qg,
                                       float* __restrict__ out, int heads, int kv_heads, int head_dim,
                                       int selected_stride, int cap) {
    const int kv_head = blockIdx.x, m = blockIdx.y;
    const int count = visible[m];
    const int* sel = use_selected[m] ? selected + size_t(m) * selected_stride : nullptr;
    const int group = threadIdx.x >> 2, tig = threadIdx.x & 3;
    const int per_kv = heads / kv_heads;
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * (head_dim >> 1)) : (size_t(kv_heads) * head_dim);
    const size_t kv_head_off = (KV == KvMode::Q4) ? (size_t(kv_head) * (head_dim >> 1)) : (size_t(kv_head) * head_dim);
    const int n_groups = head_dim >> 5;
    const size_t sc_stride = size_t(kv_heads) * n_groups;
    const __half* p = group < per_kv ? probs + (size_t(m) * heads + kv_head * per_kv + group) * cap : nullptr;

    for (int dim0 = (blockIdx.z * blockDim.y + threadIdx.y) * 16; dim0 < head_dim; dim0 += gridDim.z * blockDim.y * 16) {
        const int dim = dim0 + group;
        const int g_idx = dim >> 5;
        float c[4] = {};
        for (int j0 = 0; j0 < count; j0 += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half v[2][2] = {};   // [key][row]
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int j = j0 + 2 * tig + part * 8 + n;
                    if (j >= count) continue;
                    const size_t pos = size_t(sel ? sel[j] : j);
                    if constexpr (KV == KvMode::Q8) {
                        const int8_t* row = static_cast<const int8_t*>(v_cache_v) + pos * kv_stride + kv_head_off + dim;
                        const __half* vs = static_cast<const __half*>(v_scales_v);
                        const float s = __half2float(vs[pos * sc_stride + size_t(kv_head) * n_groups + g_idx]);
                        v[n][0] = __float2half_rn(float(row[0]) * s);
                        v[n][1] = __float2half_rn(float(row[8]) * s);
                    } else if constexpr (KV == KvMode::Q4) {
                        const uint8_t* row = static_cast<const uint8_t*>(v_cache_v) + pos * kv_stride + kv_head_off;
                        const __half2 sm = static_cast<const __half2*>(v_scales_v)[pos * sc_stride + size_t(kv_head) * n_groups + g_idx];
                        const float s = __low2float(sm), mn = __high2float(sm);
                        const uint8_t b0 = row[dim >> 1];
                        const uint8_t b1 = row[(dim + 8) >> 1];
                        const int q0 = (dim & 1) ? (b0 >> 4) : (b0 & 15);
                        const int q1 = ((dim + 8) & 1) ? (b1 >> 4) : (b1 & 15);
                        v[n][0] = __float2half_rn(fmaf(float(q0), s, mn));
                        v[n][1] = __float2half_rn(fmaf(float(q1), s, mn));
                    } else {
                        const __half* row = static_cast<const __half*>(v_cache_v) + pos * kv_stride + kv_head_off + dim;
                        v[n][0] = row[0];
                        v[n][1] = row[8];
                    }
                }
                const __half2 top = __halves2half2(v[0][0], v[1][0]);
                const __half2 bottom = __halves2half2(v[0][1], v[1][1]);
                memcpy(&a[part * 2], &top, 4);
                memcpy(&a[part * 2 + 1], &bottom, 4);
            }
            ik2::k::mma16816(c, a, load_half_pair(p ? p + j0 + 2 * tig : nullptr),
                             load_half_pair(p ? p + j0 + 2 * tig + 8 : nullptr));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (2 * tig + (i & 1) >= per_kv) continue;
            const int head = kv_head * per_kv + 2 * tig + (i & 1);
            const int d = dim + (i >> 1) * 8;
            const float gate = qg[(size_t(m) * heads + head) * 2 * head_dim + head_dim + d];
            out[(size_t(m) * heads + head) * head_dim + d] = c[i] * d_sigmoid(gate);
        }
    }
}

// Fused Split-KV FlashDecoding for GQA (head_dim == 256, per_kv <= 8, M >= 1).
// Grid: (kv_heads, M, n_splits), Block: 256 threads (8 warps = up to 8 query heads sharing K/V).
// All 8 warps cooperatively stage 8 keys and 8 values via 100%-coalesced vectorized loads
// (uint32_t for Q8_0 KV, uint2 for FP16 KV) into zero-bank-conflict float4 shared memory,
// then each active head warp runs tiled online softmax in registers.
constexpr int kAttnSplitKVMax = 48;

template <KvMode KV>
__global__ void attn_splitkv_decode_kernel(const float* __restrict__ qg,
                                           const void* __restrict__ k_cache_v,
                                           const void* __restrict__ v_cache_v,
                                           const void* __restrict__ k_scales_v,
                                           const void* __restrict__ v_scales_v,
                                           const int* __restrict__ selected,
                                           const int* __restrict__ visible,
                                           const int* __restrict__ use_selected,
                                           float* __restrict__ part_m,
                                           float* __restrict__ part_l,
                                           float* __restrict__ part_o,
                                           int heads, int kv_heads, int selected_stride, int n_splits) {
    const int kv_head = blockIdx.x;
    const int m = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int count = visible[m];
    const int per_kv = heads / kv_heads;

    const int j_start = (count * split_idx) / n_splits;
    const int j_end = (count * (split_idx + 1)) / n_splits;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (j_start >= j_end) {
        if (warp < per_kv && lane == 0) {
            const size_t slot = (size_t(m) * heads + kv_head * per_kv + warp) * n_splits + split_idx;
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    const int* sel = use_selected[m] ? (selected + size_t(m) * selected_stride) : nullptr;
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * 128) : (size_t(kv_heads) * 256);
    const size_t kv_head_off = (KV == KvMode::Q4) ? (size_t(kv_head) * 128) : (size_t(kv_head) * 256);
    const size_t sc_stride = size_t(kv_heads) * 8;
    const size_t sc_head_off = size_t(kv_head) * 8;
    const float scale = rsqrtf(256.0f);

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (warp < per_kv) {
        const float* q_ptr = qg + (size_t(m) * heads + kv_head * per_kv + warp) * 512;
        q0 = reinterpret_cast<const float4*>(q_ptr)[lane];
        q1 = reinterpret_cast<const float4*>(q_ptr)[32 + lane];
        q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
        q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
    }

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    __shared__ float4 s_k[8][64];
    __shared__ float4 s_v[8][64];

    const int g0 = lane >> 3;
    const int g1 = 4 + g0;

    for (int j0 = j_start; j0 < j_end; j0 += 8) {
        const int jw = j0 + warp;
        if (jw < j_end) {
            const size_t pos = size_t(sel ? sel[jw] : jw);
            const size_t kv_off = pos * kv_stride + kv_head_off;
            if constexpr (KV == KvMode::Q8) {
                const int8_t* kp = static_cast<const int8_t*>(k_cache_v) + kv_off;
                const int8_t* vp = static_cast<const int8_t*>(v_cache_v) + kv_off;
                const __half* k_scales = static_cast<const __half*>(k_scales_v);
                const __half* v_scales = static_cast<const __half*>(v_scales_v);
                const size_t sc_off = pos * sc_stride + sc_head_off;
                const uint32_t kr0 = reinterpret_cast<const uint32_t*>(kp)[lane];
                const uint32_t kr1 = reinterpret_cast<const uint32_t*>(kp + 128)[lane];
                const uint32_t vr0 = reinterpret_cast<const uint32_t*>(vp)[lane];
                const uint32_t vr1 = reinterpret_cast<const uint32_t*>(vp + 128)[lane];
                const float ks0 = __half2float(k_scales[sc_off + g0]);
                const float ks1 = __half2float(k_scales[sc_off + g1]);
                const float vs0 = __half2float(v_scales[sc_off + g0]);
                const float vs1 = __half2float(v_scales[sc_off + g1]);
                s_k[warp][lane] = make_float4(
                    float(static_cast<int8_t>(kr0)) * ks0,
                    float(static_cast<int8_t>(kr0 >> 8)) * ks0,
                    float(static_cast<int8_t>(kr0 >> 16)) * ks0,
                    float(static_cast<int8_t>(kr0 >> 24)) * ks0);
                s_k[warp][32 + lane] = make_float4(
                    float(static_cast<int8_t>(kr1)) * ks1,
                    float(static_cast<int8_t>(kr1 >> 8)) * ks1,
                    float(static_cast<int8_t>(kr1 >> 16)) * ks1,
                    float(static_cast<int8_t>(kr1 >> 24)) * ks1);
                s_v[warp][lane] = make_float4(
                    float(static_cast<int8_t>(vr0)) * vs0,
                    float(static_cast<int8_t>(vr0 >> 8)) * vs0,
                    float(static_cast<int8_t>(vr0 >> 16)) * vs0,
                    float(static_cast<int8_t>(vr0 >> 24)) * vs0);
                s_v[warp][32 + lane] = make_float4(
                    float(static_cast<int8_t>(vr1)) * vs1,
                    float(static_cast<int8_t>(vr1 >> 8)) * vs1,
                    float(static_cast<int8_t>(vr1 >> 16)) * vs1,
                    float(static_cast<int8_t>(vr1 >> 24)) * vs1);
            } else if constexpr (KV == KvMode::Q4) {
                const uint8_t* kp = static_cast<const uint8_t*>(k_cache_v) + kv_off;
                const uint8_t* vp = static_cast<const uint8_t*>(v_cache_v) + kv_off;
                const __half2* k_scales = static_cast<const __half2*>(k_scales_v);
                const __half2* v_scales = static_cast<const __half2*>(v_scales_v);
                const size_t sc_off = pos * sc_stride + sc_head_off;
                const uint16_t kr0 = reinterpret_cast<const uint16_t*>(kp)[lane];
                const uint16_t kr1 = reinterpret_cast<const uint16_t*>(kp + 64)[lane];
                const uint16_t vr0 = reinterpret_cast<const uint16_t*>(vp)[lane];
                const uint16_t vr1 = reinterpret_cast<const uint16_t*>(vp + 64)[lane];
                const __half2 ksm0 = k_scales[sc_off + g0];
                const __half2 ksm1 = k_scales[sc_off + g1];
                const __half2 vsm0 = v_scales[sc_off + g0];
                const __half2 vsm1 = v_scales[sc_off + g1];
                const float ks0 = __low2float(ksm0), km0 = __high2float(ksm0);
                const float ks1 = __low2float(ksm1), km1 = __high2float(ksm1);
                const float vs0 = __low2float(vsm0), vm0 = __high2float(vsm0);
                const float vs1 = __low2float(vsm1), vm1 = __high2float(vsm1);
                s_k[warp][lane] = make_float4(
                    fmaf(float(kr0 & 15), ks0, km0),
                    fmaf(float((kr0 >> 4) & 15), ks0, km0),
                    fmaf(float((kr0 >> 8) & 15), ks0, km0),
                    fmaf(float(kr0 >> 12), ks0, km0));
                s_k[warp][32 + lane] = make_float4(
                    fmaf(float(kr1 & 15), ks1, km1),
                    fmaf(float((kr1 >> 4) & 15), ks1, km1),
                    fmaf(float((kr1 >> 8) & 15), ks1, km1),
                    fmaf(float(kr1 >> 12), ks1, km1));
                s_v[warp][lane] = make_float4(
                    fmaf(float(vr0 & 15), vs0, vm0),
                    fmaf(float((vr0 >> 4) & 15), vs0, vm0),
                    fmaf(float((vr0 >> 8) & 15), vs0, vm0),
                    fmaf(float(vr0 >> 12), vs0, vm0));
                s_v[warp][32 + lane] = make_float4(
                    fmaf(float(vr1 & 15), vs1, vm1),
                    fmaf(float((vr1 >> 4) & 15), vs1, vm1),
                    fmaf(float((vr1 >> 8) & 15), vs1, vm1),
                    fmaf(float(vr1 >> 12), vs1, vm1));
            } else {
                const __half* kp = static_cast<const __half*>(k_cache_v) + kv_off;
                const __half* vp = static_cast<const __half*>(v_cache_v) + kv_off;
                const uint2 kr0 = reinterpret_cast<const uint2*>(kp)[lane];
                const uint2 kr1 = reinterpret_cast<const uint2*>(kp + 128)[lane];
                const uint2 vr0 = reinterpret_cast<const uint2*>(vp)[lane];
                const uint2 vr1 = reinterpret_cast<const uint2*>(vp + 128)[lane];
                const float2 kf0a = __half22float2(*reinterpret_cast<const __half2*>(&kr0.x));
                const float2 kf0b = __half22float2(*reinterpret_cast<const __half2*>(&kr0.y));
                const float2 kf1a = __half22float2(*reinterpret_cast<const __half2*>(&kr1.x));
                const float2 kf1b = __half22float2(*reinterpret_cast<const __half2*>(&kr1.y));
                const float2 vf0a = __half22float2(*reinterpret_cast<const __half2*>(&vr0.x));
                const float2 vf0b = __half22float2(*reinterpret_cast<const __half2*>(&vr0.y));
                const float2 vf1a = __half22float2(*reinterpret_cast<const __half2*>(&vr1.x));
                const float2 vf1b = __half22float2(*reinterpret_cast<const __half2*>(&vr1.y));
                s_k[warp][lane] = make_float4(kf0a.x, kf0a.y, kf0b.x, kf0b.y);
                s_k[warp][32 + lane] = make_float4(kf1a.x, kf1a.y, kf1b.x, kf1b.y);
                s_v[warp][lane] = make_float4(vf0a.x, vf0a.y, vf0b.x, vf0b.y);
                s_v[warp][32 + lane] = make_float4(vf1a.x, vf1a.y, vf1b.x, vf1b.y);
            }
        }
        __syncthreads();

        if (warp < per_kv) {
            const int tile_n = min(8, j_end - j0);
            float scores[8];
            float rmax = m_val;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile_n) {
                    const float4 kv0 = s_k[k][lane];
                    const float4 kv1 = s_k[k][32 + lane];
                    float d = fmaf(q0.x, kv0.x, fmaf(q0.y, kv0.y, fmaf(q0.z, kv0.z, q0.w * kv0.w)));
                    d = fmaf(q1.x, kv1.x, fmaf(q1.y, kv1.y, fmaf(q1.z, kv1.z, fmaf(q1.w, kv1.w, d))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffff, d, off);
                    scores[k] = d;
                    rmax = fmaxf(rmax, d);
                }
            }
            const float alpha = (l_val > 0.0f) ? expf(m_val - rmax) : 0.0f;
            acc0.x *= alpha; acc0.y *= alpha; acc0.z *= alpha; acc0.w *= alpha;
            acc1.x *= alpha; acc1.y *= alpha; acc1.z *= alpha; acc1.w *= alpha;
            l_val *= alpha;
            m_val = rmax;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tile_n) {
                    const float p = expf(scores[k] - m_val);
                    l_val += p;
                    const float4 vv0 = s_v[k][lane];
                    const float4 vv1 = s_v[k][32 + lane];
                    acc0.x = fmaf(p, vv0.x, acc0.x);
                    acc0.y = fmaf(p, vv0.y, acc0.y);
                    acc0.z = fmaf(p, vv0.z, acc0.z);
                    acc0.w = fmaf(p, vv0.w, acc0.w);
                    acc1.x = fmaf(p, vv1.x, acc1.x);
                    acc1.y = fmaf(p, vv1.y, acc1.y);
                    acc1.z = fmaf(p, vv1.z, acc1.z);
                    acc1.w = fmaf(p, vv1.w, acc1.w);
                }
            }
        }
        __syncthreads();
    }

    if (warp < per_kv) {
        const size_t slot = (size_t(m) * heads + kv_head * per_kv + warp) * n_splits + split_idx;
        if (lane == 0) {
            part_m[slot] = m_val;
            part_l[slot] = l_val;
        }
        reinterpret_cast<float4*>(part_o + slot * 256)[lane] = acc0;
        reinterpret_cast<float4*>(part_o + slot * 256)[32 + lane] = acc1;
    }
}

__global__ void attn_splitkv_reduce_kernel(const float* __restrict__ part_m,
                                           const float* __restrict__ part_l,
                                           const float* __restrict__ part_o,
                                           const float* __restrict__ qg,
                                           float* __restrict__ out,
                                           int heads, int n_splits,
                                           int8_t* __restrict__ q_out = nullptr,
                                           __half2* __restrict__ ds_out = nullptr) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = (size_t(m) * heads + head) * n_splits;

    __shared__ float s_m[kAttnSplitKVMax];
    __shared__ float s_l[kAttnSplitKVMax];
    __shared__ float s_w[kAttnSplitKVMax];

    if (d < n_splits) {
        s_m[d] = part_m[base + d];
        s_l[d] = part_l[base + d];
    }
    __syncthreads();

    if (d == 0) {
        float gm = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            if (s_l[s] > 0.0f) gm = fmaxf(gm, s_m[s]);
        }
        float den = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            if (s_l[s] > 0.0f) {
                const float f = expf(s_m[s] - gm);
                s_w[s] = f;
                den = fmaf(s_l[s], f, den);
            } else {
                s_w[s] = 0.0f;
            }
        }
        const float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
        for (int s = 0; s < n_splits; ++s) s_w[s] *= inv;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) acc = fmaf(w, part_o[(base + s) * 256 + d], acc);
    }
    const float gate = qg[(size_t(m) * heads + head) * 512 + 256 + d];
    const size_t out_base = (size_t(m) * heads + head) * 256;
    const float val = acc * d_sigmoid(gate);
    out[out_base + d] = val;
    if (q_out && ds_out && blockDim.x == 256) {
        const int lane = d & 31;
        const int warp = d >> 5;
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = amax * (1.0f / 127.0f);
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * inv_s);
        q_out[out_base + d] = static_cast<int8_t>(q);
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) ds_out[(out_base >> 5) + warp] = __floats2half2_rn(scale, scale * float(qsum));
    }
}

// Fused online-softmax Flash-QSA Tensor-Core attention for prefill chunks (head_dim <= 256, per_kv <= 8).
// Uses BK=32 keys/step (23 KB smem -> 4 blocks/SM high occupancy to hide L2 latency), caches s_pos[32] once
// per tile, coalesces K/V loads with uint4, and orders grid as (M, kv_heads) for L2 residency.
template <KvMode KV>
__global__ void attn_flash_mma_kernel(const __half* __restrict__ qg_half, const float* __restrict__ qg_f32,
                                      const void* __restrict__ k_cache_v, const void* __restrict__ v_cache_v,
                                      const void* __restrict__ k_scales_v, const void* __restrict__ v_scales_v,
                                      const int* __restrict__ selected, const int* __restrict__ visible,
                                      const int* __restrict__ use_selected, float* __restrict__ out,
                                      int heads, int kv_heads, int head_dim, int selected_stride) {
    const int m = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int count = visible[m];
    const int* sel = use_selected[m] ? selected + size_t(m) * selected_stride : nullptr;
    const int per_kv = heads / kv_heads;
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * (head_dim >> 1)) : (size_t(kv_heads) * head_dim);
    const int n_groups = head_dim >> 5;
    const size_t sc_stride = size_t(kv_heads) * n_groups;
    const float scale = rsqrtf(float(head_dim));

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;

    __shared__ __half s_q[8][264];
    __shared__ __half s_kv[32][264];
    __shared__ float s_scores[8][32];
    __shared__ float s_partial[8][32];
    __shared__ __half s_probs[8][40];
    __shared__ int s_pos[32];
    __shared__ float s_m[8], s_l[8], s_alpha[8];

    const int vecs = head_dim >> 3;
    for (int idx = tid; idx < 8 * vecs; idx += 128) {
        const int h = idx / vecs;
        const int v = idx - h * vecs;
        if (h < per_kv) {
            const __half* qp = qg_half + (size_t(m) * heads + kv_head * per_kv + h) * 2 * head_dim + v * 8;
            uint4 qv;
            memcpy(&qv, qp, sizeof(qv));
            *reinterpret_cast<uint4*>(&s_q[h][v * 8]) = qv;
        } else {
            *reinterpret_cast<uint4*>(&s_q[h][v * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 8) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    if (tid < 32) {
        s_pos[tid] = (tid < count) ? (sel ? sel[tid] : tid) : -1;
    }
    __syncthreads();

    const int n_dtiles = head_dim >> 4;
    float o_acc[4][4] = {};
    const int key_half = warp >> 1;
    const int d_half = warp & 1;
    const int half_d = (head_dim / 32) * 16;
    const int d_begin = d_half ? half_d : 0;
    const int d_end = d_half ? head_dim : half_d;

    const void* k_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const int8_t*>(k_cache_v) + size_t(kv_head) * head_dim)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const uint8_t*>(k_cache_v) + size_t(kv_head) * (head_dim >> 1))
            : static_cast<const void*>(static_cast<const __half*>(k_cache_v) + size_t(kv_head) * head_dim);
    const void* v_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const int8_t*>(v_cache_v) + size_t(kv_head) * head_dim)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const uint8_t*>(v_cache_v) + size_t(kv_head) * (head_dim >> 1))
            : static_cast<const void*>(static_cast<const __half*>(v_cache_v) + size_t(kv_head) * head_dim);
    const void* ks_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const __half*>(k_scales_v) + size_t(kv_head) * n_groups)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const __half2*>(k_scales_v) + size_t(kv_head) * n_groups)
            : nullptr;
    const void* vs_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const __half*>(v_scales_v) + size_t(kv_head) * n_groups)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const __half2*>(v_scales_v) + size_t(kv_head) * n_groups)
            : nullptr;

    for (int j0 = 0; j0 < count; j0 += 32) {
        // 1. Stage 32 keys into s_kv with coalesced loads using cached s_pos.
        for (int idx = tid; idx < 32 * vecs; idx += 128) {
            const int r = idx / vecs;
            const int v = idx - r * vecs;
            const int pos_j = s_pos[r];
            if (pos_j >= 0) {
                stage_kv_vec8<KV>(&s_kv[r][v * 8], k_base, ks_base, size_t(pos_j), kv_stride, sc_stride, v);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[r][v * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Compute S = K @ Q^T via mma16816 (warps split keys 0..15/16..31 and head_dim halves).
        float sc[4] = {};
        const int r0 = key_half * 16 + group;
        for (int k = d_begin; k < d_end; k += 16) {
            const uint32_t a[4] = {
                shared_pair(&s_kv[r0][k + 2 * tig]),
                shared_pair(&s_kv[r0 + 8][k + 2 * tig]),
                shared_pair(&s_kv[r0][k + 2 * tig + 8]),
                shared_pair(&s_kv[r0 + 8][k + 2 * tig + 8]),
            };
            const uint32_t b0 = shared_pair(&s_q[group][k + 2 * tig]);
            const uint32_t b1 = shared_pair(&s_q[group][k + 2 * tig + 8]);
            ik2::k::mma16816(sc, a, b0, b1);
        }
        float (*dst_s)[32] = d_half ? s_partial : s_scores;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key_loc = key_half * 16 + group + (i >> 1) * 8;
            const int h_loc = 2 * tig + (i & 1);
            dst_s[h_loc][key_loc] = sc[i];
        }
        __syncthreads();

        // 3. Online softmax: each warp handles 2 query heads, 32 lanes = 32 keys.
        const bool valid_key = (j0 + lane < count);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = warp * 2 + hh;
            if (h < per_kv) {
                const float val = valid_key ? (s_scores[h][lane] + s_partial[h][lane]) * scale : -INFINITY;
                float rmax = val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, off));
                const float m_old = s_m[h];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float p = valid_key ? expf(val - m_new) : 0.0f;
                const float p_sum = warp_reduce_sum(p);
                s_probs[h][lane] = __float2half_rn(p);
                if (lane == 0) {
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + p_sum;
                    s_alpha[h] = alpha;
                }
            } else {
                s_probs[h][lane] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[h] = 1.0f;
            }
        }
        __syncthreads();

        // 4. Rescale running O accumulators + stage 32 values into s_kv using cached s_pos.
        const float a0 = s_alpha[2 * tig];
        const float a1 = s_alpha[2 * tig + 1];
        for (int t = 0, dt = warp; dt < n_dtiles; ++t, dt += 4) {
            o_acc[t][0] *= a0; o_acc[t][1] *= a1;
            o_acc[t][2] *= a0; o_acc[t][3] *= a1;
        }
        for (int idx = tid; idx < 32 * vecs; idx += 128) {
            const int r = idx / vecs;
            const int v = idx - r * vecs;
            const int pos_j = s_pos[r];
            if (pos_j >= 0) {
                stage_kv_vec8<KV>(&s_kv[r][v * 8], v_base, vs_base, size_t(pos_j), kv_stride, sc_stride, v);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[r][v * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 5. Accumulate O += V^T @ P^T via mma16816 over 32 keys, and prefetch next tile's s_pos.
        for (int t = 0, dt = warp; dt < n_dtiles; ++t, dt += 4) {
            const int d0 = dt * 16 + group;
            #pragma unroll
            for (int k_sub = 0; k_sub < 32; k_sub += 16) {
                const int k0 = k_sub + 2 * tig;
                const int k1 = k0 + 8;
                const uint32_t a[4] = {
                    wy_pack_h2(s_kv[k0][d0], s_kv[k0 + 1][d0]),
                    wy_pack_h2(s_kv[k0][d0 + 8], s_kv[k0 + 1][d0 + 8]),
                    wy_pack_h2(s_kv[k1][d0], s_kv[k1 + 1][d0]),
                    wy_pack_h2(s_kv[k1][d0 + 8], s_kv[k1 + 1][d0 + 8]),
                };
                const uint32_t b0 = shared_pair(&s_probs[group][k0]);
                const uint32_t b1 = shared_pair(&s_probs[group][k1]);
                ik2::k::mma16816(o_acc[t], a, b0, b1);
            }
        }
        if (tid < 32 && j0 + 32 < count) {
            const int j_next = j0 + 32 + tid;
            s_pos[tid] = (j_next < count) ? (sel ? sel[j_next] : j_next) : -1;
        }
        __syncthreads();
    }

    const float inv_l0 = (2 * tig < per_kv) ? (1.0f / s_l[2 * tig]) : 0.0f;
    const float inv_l1 = (2 * tig + 1 < per_kv) ? (1.0f / s_l[2 * tig + 1]) : 0.0f;
    for (int t = 0, dt = warp; dt < n_dtiles; ++t, dt += 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h_loc = 2 * tig + (i & 1);
            if (h_loc >= per_kv) continue;
            const int head = kv_head * per_kv + h_loc;
            const int d = dt * 16 + group + (i >> 1) * 8;
            const float inv_l = (i & 1) ? inv_l1 : inv_l0;
            const float gate = qg_f32[(size_t(m) * heads + head) * 2 * head_dim + head_dim + d];
            out[(size_t(m) * heads + head) * head_dim + d] = o_acc[t][i] * inv_l * d_sigmoid(gate);
        }
    }
}

// Dense-causal FlashAttention-2 Tensor-Core kernel (BQ=4 queries sharing BK=32 K/V tiles -> 4x less K/V traffic!).
// Used when every query in the chunk attends densely (pools <= top_pools).
template <KvMode KV>
__global__ void attn_flash_dense_mma_kernel(const __half* __restrict__ qg_half, const float* __restrict__ qg_f32,
                                            const void* __restrict__ k_cache_v, const void* __restrict__ v_cache_v,
                                            const void* __restrict__ k_scales_v, const void* __restrict__ v_scales_v,
                                            const int* __restrict__ visible, float* __restrict__ out,
                                            int M, int heads, int kv_heads, int head_dim) {
    const int m0 = blockIdx.x * 4;
    const int kv_head = blockIdx.y;
    const int per_kv = heads / kv_heads;
    const size_t kv_stride = (KV == KvMode::Q4) ? (size_t(kv_heads) * (head_dim >> 1)) : (size_t(kv_heads) * head_dim);
    const int n_groups = head_dim >> 5;
    const size_t sc_stride = size_t(kv_heads) * n_groups;
    const float scale = rsqrtf(float(head_dim));

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int my_m = m0 + warp;
    const int my_count = (my_m < M) ? visible[my_m] : 0;
    const int max_m = min(M - 1, m0 + 3);
    const int max_count = visible[max_m];

    __shared__ __half s_q[4][8][264];
    __shared__ __half s_kv[32][264];
    __shared__ float s_scores[4][8][32];
    __shared__ __half s_probs[4][8][40];
    __shared__ float s_m[4][8], s_l[4][8], s_alpha[4][8];

    const int vecs = head_dim >> 3;
    for (int idx = tid; idx < 32 * vecs; idx += 128) {
        const int qh = idx / vecs;
        const int v = idx - qh * vecs;
        const int q = qh >> 3;
        const int h = qh & 7;
        const int mq = m0 + q;
        if (mq < M && h < per_kv) {
            const __half* qp = qg_half + (size_t(mq) * heads + kv_head * per_kv + h) * 2 * head_dim + v * 8;
            uint4 qv;
            memcpy(&qv, qp, sizeof(qv));
            *reinterpret_cast<uint4*>(&s_q[q][h][v * 8]) = qv;
        } else {
            *reinterpret_cast<uint4*>(&s_q[q][h][v * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 32) {
        const int q = tid >> 3, h = tid & 7;
        s_m[q][h] = -INFINITY;
        s_l[q][h] = 0.0f;
        s_alpha[q][h] = 1.0f;
    }
    __syncthreads();

    const int n_dtiles = head_dim >> 4;
    float o_acc[16][4] = {};
    const void* k_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const int8_t*>(k_cache_v) + size_t(kv_head) * head_dim)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const uint8_t*>(k_cache_v) + size_t(kv_head) * (head_dim >> 1))
            : static_cast<const void*>(static_cast<const __half*>(k_cache_v) + size_t(kv_head) * head_dim);
    const void* v_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const int8_t*>(v_cache_v) + size_t(kv_head) * head_dim)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const uint8_t*>(v_cache_v) + size_t(kv_head) * (head_dim >> 1))
            : static_cast<const void*>(static_cast<const __half*>(v_cache_v) + size_t(kv_head) * head_dim);
    const void* ks_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const __half*>(k_scales_v) + size_t(kv_head) * n_groups)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const __half2*>(k_scales_v) + size_t(kv_head) * n_groups)
            : nullptr;
    const void* vs_base = (KV == KvMode::Q8)
        ? static_cast<const void*>(static_cast<const __half*>(v_scales_v) + size_t(kv_head) * n_groups)
        : (KV == KvMode::Q4)
            ? static_cast<const void*>(static_cast<const __half2*>(v_scales_v) + size_t(kv_head) * n_groups)
            : nullptr;

    for (int j0 = 0; j0 < max_count; j0 += 32) {
        // 1. All 4 warps cooperatively stage 32 keys into s_kv (shared across all 4 queries!).
        for (int idx = tid; idx < 32 * vecs; idx += 128) {
            const int r = idx / vecs;
            const int v = idx - r * vecs;
            const int j = j0 + r;
            if (j < max_count) {
                stage_kv_vec8<KV>(&s_kv[r][v * 8], k_base, ks_base, size_t(j), kv_stride, sc_stride, v);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[r][v * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Each warp independently computes S = K @ Q[warp]^T and warp-local online softmax (0 block barriers!).
        if (j0 < my_count) {
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                float sc[4] = {};
                const int r0 = kh * 16 + group;
                for (int k = 0; k < head_dim; k += 16) {
                    const uint32_t a[4] = {
                        shared_pair(&s_kv[r0][k + 2 * tig]),
                        shared_pair(&s_kv[r0 + 8][k + 2 * tig]),
                        shared_pair(&s_kv[r0][k + 2 * tig + 8]),
                        shared_pair(&s_kv[r0 + 8][k + 2 * tig + 8]),
                    };
                    const uint32_t b0 = shared_pair(&s_q[warp][group][k + 2 * tig]);
                    const uint32_t b1 = shared_pair(&s_q[warp][group][k + 2 * tig + 8]);
                    ik2::k::mma16816(sc, a, b0, b1);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_scores[warp][2 * tig + (i & 1)][kh * 16 + group + (i >> 1) * 8] = sc[i];
                }
            }
            __syncwarp();

            const bool valid = (j0 + lane < my_count);
            for (int h = 0; h < per_kv; ++h) {
                const float val = valid ? s_scores[warp][h][lane] * scale : -INFINITY;
                float rmax = val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, off));
                const float m_old = s_m[warp][h];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float p = valid ? expf(val - m_new) : 0.0f;
                const float p_sum = warp_reduce_sum(p);
                s_probs[warp][h][lane] = __float2half_rn(p);
                if (lane == 0) {
                    s_m[warp][h] = m_new;
                    s_l[warp][h] = s_l[warp][h] * alpha + p_sum;
                    s_alpha[warp][h] = alpha;
                }
            }
            for (int h = per_kv; h < 8; ++h) {
                s_probs[warp][h][lane] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[warp][h] = 1.0f;
            }
            __syncwarp();
            const float a0 = s_alpha[warp][2 * tig];
            const float a1 = s_alpha[warp][2 * tig + 1];
            for (int dt = 0; dt < n_dtiles; ++dt) {
                o_acc[dt][0] *= a0; o_acc[dt][1] *= a1;
                o_acc[dt][2] *= a0; o_acc[dt][3] *= a1;
            }
        }
        __syncthreads();

        // 3. All 4 warps cooperatively stage 32 values into s_kv.
        for (int idx = tid; idx < 32 * vecs; idx += 128) {
            const int r = idx / vecs;
            const int v = idx - r * vecs;
            const int j = j0 + r;
            if (j < max_count) {
                stage_kv_vec8<KV>(&s_kv[r][v * 8], v_base, vs_base, size_t(j), kv_stride, sc_stride, v);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[r][v * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 4. Each warp independently accumulates O += V^T @ P[warp]^T.
        if (j0 < my_count) {
            for (int dt = 0; dt < n_dtiles; ++dt) {
                const int d0 = dt * 16 + group;
                #pragma unroll
                for (int k_sub = 0; k_sub < 32; k_sub += 16) {
                    const int k0 = k_sub + 2 * tig;
                    const int k1 = k0 + 8;
                    const uint32_t a[4] = {
                        wy_pack_h2(s_kv[k0][d0], s_kv[k0 + 1][d0]),
                        wy_pack_h2(s_kv[k0][d0 + 8], s_kv[k0 + 1][d0 + 8]),
                        wy_pack_h2(s_kv[k1][d0], s_kv[k1 + 1][d0]),
                        wy_pack_h2(s_kv[k1][d0 + 8], s_kv[k1 + 1][d0 + 8]),
                    };
                    const uint32_t b0 = shared_pair(&s_probs[warp][group][k0]);
                    const uint32_t b1 = shared_pair(&s_probs[warp][group][k1]);
                    ik2::k::mma16816(o_acc[dt], a, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (my_m >= M) return;
    const float inv_l0 = (2 * tig < per_kv) ? (1.0f / s_l[warp][2 * tig]) : 0.0f;
    const float inv_l1 = (2 * tig + 1 < per_kv) ? (1.0f / s_l[warp][2 * tig + 1]) : 0.0f;
    for (int dt = 0; dt < n_dtiles; ++dt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h_loc = 2 * tig + (i & 1);
            if (h_loc >= per_kv) continue;
            const int head = kv_head * per_kv + h_loc;
            const int d = dt * 16 + group + (i >> 1) * 8;
            const float inv_l = (i & 1) ? inv_l1 : inv_l0;
            const float gate = qg_f32[(size_t(my_m) * heads + head) * 2 * head_dim + head_dim + d];
            out[(size_t(my_m) * heads + head) * head_dim + d] = o_acc[dt][i] * inv_l * d_sigmoid(gate);
        }
    }
}

// ---- MTP draft head ----

// The MTP block reads, for each hyper-connection stream, the normalized embedding of the
// token followed by the normalized residual the main model left at the previous position.
__global__ void mtp_input_kernel(const float* __restrict__ embed, const float* __restrict__ h,
                                 const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                 float* __restrict__ out, int width, int streams, float eps) {
    const int stream = blockIdx.x, m = blockIdx.y;
    const size_t row = size_t(m) * streams + stream;
    const float* e = embed + row * width;
    const float* r = h + row * width;
    float e_sq = 0.0f, r_sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        e_sq = fmaf(e[i], e[i], e_sq);
        r_sq = fmaf(r[i], r[i], r_sq);
    }
    __shared__ float sums[2][8];
    e_sq = warp_reduce_sum(e_sq);
    r_sq = warp_reduce_sum(r_sq);
    if ((threadIdx.x & 31) == 0) {
        sums[0][threadIdx.x >> 5] = e_sq;
        sums[1][threadIdx.x >> 5] = r_sq;
    }
    __syncthreads();
    float e_total = 0.0f, r_total = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) {
        e_total += sums[0][w];
        r_total += sums[1][w];
    }
    const float e_scale = rsqrtf(e_total / float(width) + eps);
    const float r_scale = rsqrtf(r_total / float(width) + eps);
    float* dst = out + row * 2 * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[i] = e[i] * e_scale * enorm[i];
        dst[width + i] = r[i] * r_scale * hnorm[size_t(stream) * width + i];
    }
}

// The first index of the largest logit.
__global__ void argmax_kernel(const float* __restrict__ logits, int n, int* __restrict__ result) {
    float best = -INFINITY;
    int at = n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (logits[i] > best) {
            best = logits[i];
            at = i;
        }
    }
    __shared__ float s_best[1024];
    __shared__ int s_at[1024];
    s_best[threadIdx.x] = best;
    s_at[threadIdx.x] = at;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            const float other = s_best[threadIdx.x + step];
            const int other_at = s_at[threadIdx.x + step];
            if (other > s_best[threadIdx.x] || (other == s_best[threadIdx.x] && other_at < s_at[threadIdx.x])) {
                s_best[threadIdx.x] = other;
                s_at[threadIdx.x] = other_at;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = s_at[0];
}

__global__ void swiglu_inplace_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g * d_sigmoid(g)) * up[i];
    }
}

__global__ void add_scaled_kernel(float* __restrict__ acc, const float* __restrict__ src, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] = fmaf(src[i], scale, acc[i]);
}

__global__ void add_sigmoid_scaled_kernel(float* __restrict__ acc, const float* __restrict__ src,
                                          const float* __restrict__ logit_ptr, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] = fmaf(src[i], d_sigmoid(logit_ptr[0]), acc[i]);
}

void launch_gemv(const TensorView& tv, const uint8_t* w_ptr, const float* d_x, float* d_y, cudaStream_t s) {
    const int N = tv.rows;
    const int K = tv.width;
    // Use split-K multi-warp per row for small-N projections to saturate all SMs!
    if (N <= 1024 && K >= 1024) {
        const int nwarps = (K >= 4096 || N <= 256) ? 8 : 4;
        dispatch_quant(tv.type, [&](auto tag) {
            gemv_quant_splitk_kernel<decltype(tag)::value><<<N, dim3(32, nwarps), 0, s>>>(
                w_ptr, tv.row_bytes, d_x, d_y, K, N);
        });
        return;
    }
    const int warps = (N >= 16384) ? 8 : 4;
    const int blocks = (N + warps - 1) / warps;
    dispatch_quant(tv.type, [&](auto tag) {
        gemv_quant_kernel<decltype(tag)::value><<<blocks, dim3(32, warps), 0, s>>>(w_ptr, tv.row_bytes, d_x, d_y, K, N);
    });
}

template <int NT>
__global__ void gemv_q4k_q8_1_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int dummy[NT] = {};
    float out[NT];
    dot_q4k_q8_1_rows<NT, true>(w + size_t(row) * row_bytes, xq, xds, dummy, 0, K, threadIdx.x, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) y[size_t(t) * N + row] = out[t];
    }
}

template <int NT>
__global__ void gemv_iq4xs_q8_1_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                  const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                  float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int sids[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sids[t] = t;
    float out[NT];
    dot_iq_q8_1_rows<QUANT_IQ4_XS, NT>(w + size_t(row) * row_bytes, xq, xds, sids, K, threadIdx.x, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) y[size_t(t) * N + row] = out[t];
    }
}

void launch_gemv_q4k_q8_1_multi(const TensorView& tv, const uint8_t* w_ptr,
                                const int8_t* d_xq, const __half2* d_xds,
                                float* d_y, int M, cudaStream_t s) {
    const int K = tv.width, N = tv.rows;
    with_exact_token_count_2_8(M, [&](auto nt) {
        gemv_q4k_q8_1_multi_rows_kernel<decltype(nt)::value><<<(N + 7) / 8, dim3(32, 8), 0, s>>>(
            w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
    });
}

void launch_gemv_iq4xs_q8_1_multi(const TensorView& tv, const uint8_t* w_ptr,
                                  const int8_t* d_xq, const __half2* d_xds,
                                  float* d_y, int M, cudaStream_t s) {
    const int K = tv.width, N = tv.rows;
    with_exact_token_count_2_8(M, [&](auto nt) {
        gemv_iq4xs_q8_1_multi_rows_kernel<decltype(nt)::value><<<(N + 7) / 8, dim3(32, 8), 0, s>>>(
            w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
    });
}

template <int NT>
__global__ void gemv_q5k_q8_1_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    float out[NT];
    dot_q5k_q8_1_rows<NT>(w + size_t(row) * row_bytes, xq, xds, K, threadIdx.x, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) y[size_t(t) * N + row] = out[t];
    }
}

template <int NT>
__global__ void gemv_q6k_q8_1_multi_rows_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                const int8_t* __restrict__ xq, const __half2* __restrict__ xds,
                                                float* __restrict__ y, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    float out[NT];
    dot_q6k_q8_1_rows<NT>(w + size_t(row) * row_bytes, xq, xds, K, threadIdx.x, out);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) y[size_t(t) * N + row] = out[t];
    }
}

void launch_gemv_q5k_q8_1_multi(const TensorView& tv, const uint8_t* w_ptr,
                                const int8_t* d_xq, const __half2* d_xds,
                                float* d_y, int M, cudaStream_t s) {
    const int K = tv.width, N = tv.rows;
    with_exact_token_count_2_8(M, [&](auto nt) {
        gemv_q5k_q8_1_multi_rows_kernel<decltype(nt)::value><<<(N + 7) / 8, dim3(32, 8), 0, s>>>(
            w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
    });
}

void launch_gemv_q6k_q8_1_multi(const TensorView& tv, const uint8_t* w_ptr,
                                const int8_t* d_xq, const __half2* d_xds,
                                float* d_y, int M, cudaStream_t s) {
    const int K = tv.width, N = tv.rows;
    with_exact_token_count_2_8(M, [&](auto nt) {
        gemv_q6k_q8_1_multi_rows_kernel<decltype(nt)::value><<<(N + 7) / 8, dim3(32, 8), 0, s>>>(
            w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
    });
}

void launch_gemv_q8_0_q8_1_multi(const TensorView& tv, const uint8_t* w_ptr,
                                 const int8_t* d_xq, const __half2* d_xds,
                                 float* d_y, int M, cudaStream_t s, bool sm89 = false) {
    const int K = tv.width;
    const int N = tv.rows;
    const bool use_splitk = (N <= 512 && K >= 1024);
    const int warps = use_splitk ? ((K >= 4096 || N <= 256) ? 8 : 4) : 4;
    const bool use_u4_smem = dense_opt_q8_gemv(sm89) && !use_splitk && (N >= 4096) && (K >= 2048) && (K % 256 == 0) &&
                             ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0) && ((tv.row_bytes & 15) == 0);
    with_exact_token_count_2_8(M, [&](auto nt) {
        constexpr int NT = decltype(nt)::value;
        if (use_u4_smem) {
            gemv_q8_0_q8_1_u4_smem_rows_kernel<NT, 2><<<(N + 7) / 8, dim3(32, 4), 0, s>>>(
                w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
            return;
        }
        if (use_splitk) {
            gemv_q8_0_q8_1_multi_splitk_kernel<NT><<<N, dim3(32, warps), 0, s>>>(
                w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
        } else {
            gemv_q8_0_q8_1_multi_rows_kernel<NT><<<(N + 3) / 4, dim3(32, 4), 0, s>>>(
                w_ptr, tv.row_bytes, d_xq, d_xds, d_y, K, N);
        }
    });
}

// With half_ws:
// - for M in [2, kSmallBatch] and Q8_0 (when small_q8/small_ds provided), runs Q8_0 x Q8_1 __dp4a GEMV;
// - for M in (kSmallBatch, 2*kTileTokens], runs the fused tiled tensor-core kernel;
// - for M > 2*kTileTokens, runs FP16/BF16 Tensor Core cuBLAS (2x less dequant traffic and 2x TFLOPS vs TF32).
// When half_ws is null (TINTERO_QWEN4_FP32=1), dequantizes to FP32 and runs cublasSgemm.
// The launcher declines unsupported devices and shapes; =0 also keeps the BLAS product on gfx1100.
static inline bool dense_wmma_enabled() {
    static const bool on = env_flag_default_on("TINTERO_QWEN4_DENSE_WMMA");
    return on;
}

static inline bool dense_k_q8_enabled(int K) {
    static const int mode = []() {
        const char* v = std::getenv("TINTERO_QWEN4_DENSE_Q8");
        if (!v || !*v) return -1;
        return (std::atoi(v) != 0) ? 1 : 0;
    }();
    return (mode >= 0) ? (mode != 0) : (K >= 2048);
}

void launch_linear(cublasHandle_t cublas, const TensorView& tv, const float* d_x, float* d_y,
                   int M, GpuBuf& dequant_ws, GpuBuf& stage_ws, cudaStream_t s, GpuBuf* half_ws = nullptr,
                   int cc_major = 0, GpuBuf* small_q8 = nullptr, GpuBuf* small_ds = nullptr, bool sm89 = false) {
    const uint8_t* w_ptr = tv.data;
    if (!tv.on_gpu) {
        stage_ws.alloc(tv.total_bytes);
        check_cuda(cudaMemcpyAsync(stage_ws.ptr, tv.host, tv.total_bytes, cudaMemcpyHostToDevice, s), "stage dense tensor");
        w_ptr = stage_ws.as<uint8_t>();
    }
    if (M == 1) {
        launch_gemv(tv, w_ptr, d_x, d_y, s);
        return;
    }
    const int K = tv.width;
    const int N = tv.rows;
    if (M <= kSmallBatch) {
        const bool allow_k_q8 = dense_k_q8_enabled(K);
        if (half_ws && cc_major >= 8 && (K % 256 == 0) && small_q8 && small_ds &&
            (tv.type == QUANT_Q8_0 ||
             (allow_k_q8 &&
              ((tv.type == QUANT_Q4_K && ((reinterpret_cast<uintptr_t>(w_ptr) & 3) == 0)) ||
               (tv.type == QUANT_Q5_K && ((reinterpret_cast<uintptr_t>(w_ptr) & 3) == 0)) ||
               (tv.type == QUANT_Q6_K && ((reinterpret_cast<uintptr_t>(w_ptr) & 1) == 0)) ||
               (tv.type == QUANT_IQ4_XS && ((reinterpret_cast<uintptr_t>(w_ptr) & 1) == 0)))))) {
            const int n_blks = M * (K >> 5);
            small_q8->alloc(size_t(M) * K * sizeof(int8_t));
            small_ds->alloc(size_t(n_blks) * sizeof(__half2));
            quantize_to_q8_1_kernel<float><<<(n_blks + 3) / 4, dim3(32, 4), 0, s>>>(
                d_x, small_q8->as<int8_t>(), small_ds->as<__half2>(), n_blks);
            if (tv.type == QUANT_Q8_0) {
                launch_gemv_q8_0_q8_1_multi(tv, w_ptr, small_q8->as<int8_t>(), small_ds->as<__half2>(), d_y, M, s, sm89);
            } else if (tv.type == QUANT_Q4_K) {
                launch_gemv_q4k_q8_1_multi(tv, w_ptr, small_q8->as<int8_t>(), small_ds->as<__half2>(), d_y, M, s);
            } else if (tv.type == QUANT_Q5_K) {
                launch_gemv_q5k_q8_1_multi(tv, w_ptr, small_q8->as<int8_t>(), small_ds->as<__half2>(), d_y, M, s);
            } else if (tv.type == QUANT_Q6_K) {
                launch_gemv_q6k_q8_1_multi(tv, w_ptr, small_q8->as<int8_t>(), small_ds->as<__half2>(), d_y, M, s);
            } else {
                launch_gemv_iq4xs_q8_1_multi(tv, w_ptr, small_q8->as<int8_t>(), small_ds->as<__half2>(), d_y, M, s);
            }
            return;
        }
        const bool use_splitk = (N <= 1024 && K >= 1024);
        const int warps = use_splitk ? ((K >= 4096 || N <= 256) ? 8 : 4) : 4;
        if (dense_opt_q5k_f32() && tv.type == QUANT_Q5_K && (K % 256 == 0)) {
            with_token_count(M, [&](auto nt) {
                constexpr int NT = decltype(nt)::value;
                if (use_splitk) {
                    gemv_q5_k_f32_multi_splitk_kernel<NT><<<N, dim3(32, warps), 0, s>>>(
                        w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
                } else {
                    gemv_q5_k_f32_multi_rows_kernel<NT><<<(N + 3) / 4, dim3(32, 4), 0, s>>>(
                        w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
                }
            });
            return;
        }
        if (dense_opt_q6k_f32(sm89) && !use_splitk && tv.type == QUANT_Q6_K && (K % 512 == 0) &&
            ((reinterpret_cast<uintptr_t>(w_ptr) & 3) == 0) && ((tv.row_bytes & 3) == 0)) {
            with_token_count(M, [&](auto nt) {
                constexpr int NT = decltype(nt)::value;
                gemv_q6_k_f32_coalesced_rows_kernel<NT, 1><<<(N + 3) / 4, dim3(32, 4), 0, s>>>(
                    w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
            });
            return;
        }
        dispatch_quant(tv.type, [&](auto tag) {
            using Q = decltype(tag);
            with_token_count(M, [&](auto nt) {
                constexpr int NT = decltype(nt)::value;
                if (use_splitk) {
                    gemv_quant_multi_kernel<Q::value, NT><<<N, dim3(32, warps), 0, s>>>(
                        w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
                } else {
                    gemv_quant_multi_rows_kernel<Q::value, NT><<<(N + 3) / 4, dim3(32, 4), 0, s>>>(
                        w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
                }
            });
        });
        return;
    }
    if (half_ws && M <= 2 * kTileTokens && K % kTileColumns == 0) {
        bool done = false;
        dispatch_quant(tv.type, [&](auto tag) {
            using Q = decltype(tag);
            if constexpr (mma_rows_supported<Q::value>()) {
                const size_t count = size_t(M) * K, outputs = size_t(M) * N;
                const int row_tiles = (N + kTileRows - 1) / kTileRows, token_tiles = (M + kTileTokens - 1) / kTileTokens;
                // Enough blocks to fill the GPU, each with a power-of-two share of the columns.
                int split = 1;
                while (row_tiles * token_tiles * split < 768 && (K / kTileColumns) % (2 * split) == 0) split *= 2;
                half_ws->alloc(count * sizeof(__half) + (split > 1 ? outputs * split * sizeof(float) : 0));
                __half* half = half_ws->as<__half>();
                float* parts = reinterpret_cast<float*>(half_ws->as<uint8_t>() + ((count * sizeof(__half) + 15) & ~size_t(15)));
                launch_float_to_half(d_x, half, count, s);
                linear_tile_kernel<Q::value><<<dim3(row_tiles, token_tiles, split), kTileRows * 2, 0, s>>>(
                    w_ptr, tv.row_bytes, half, split > 1 ? parts : d_y, K, N, M);
                if (split > 1) {
                    linear_sum_kernel<<<(outputs + 255) / 256, 256, 0, s>>>(parts, d_y, outputs, split);
                }
                done = true;
            }
        });
        if (done) return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    if (half_ws && tv.type != QUANT_F32) {
        const size_t x_count = size_t(M) * K;
        if (tv.type == QUANT_BF16 && cc_major >= 8) {
            half_ws->alloc(x_count * sizeof(__nv_bfloat16));
            launch_float_to_bf16(d_x, half_ws->as<__nv_bfloat16>(), x_count, s);
            check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                      w_ptr, CUDA_R_16BF, K, half_ws->ptr, CUDA_R_16BF, K,
                                      &beta, d_y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmEx bf16 linear");
            return;
        }
        const void* d_wh = w_ptr;
        if (tv.type != QUANT_F16) {
            dequant_ws.alloc(size_t(N) * K * sizeof(__half));
            const int blocks = (N + 3) / 4;
            dispatch_quant(tv.type, [&](auto tag) {
                dequant_to_f16_kernel<decltype(tag)::value><<<blocks, dim3(32, 4), 0, s>>>(
                    w_ptr, tv.row_bytes, dequant_ws.as<__half>(), K, N);
            });
            d_wh = dequant_ws.ptr;
        }
        half_ws->alloc(x_count * sizeof(__half));
        launch_float_to_half(d_x, half_ws->as<__half>(), x_count, s);
        check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                  d_wh, CUDA_R_16F, K, half_ws->ptr, CUDA_R_16F, K,
                                  &beta, d_y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "cublasGemmEx fp16 linear");
        return;
    }
    const float* d_wf = nullptr;
    if (tv.type == QUANT_F32) {
        d_wf = reinterpret_cast<const float*>(w_ptr);
    } else {
        dequant_ws.alloc(size_t(N) * K * sizeof(float));
        const int blocks = (N + 3) / 4;
        dispatch_quant(tv.type, [&](auto tag) {
            dequant_to_f32_kernel<decltype(tag)::value><<<blocks, dim3(32, 4), 0, s>>>(
                w_ptr, tv.row_bytes, dequant_ws.as<float>(), K, N);
        });
        d_wf = dequant_ws.as<float>();
    }
    check_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, d_wf, K, d_x, K, &beta, d_y, N),
                 "cublasSgemm linear");
}

// ---------------------------------------------------------------------------
// Per-layer descriptor & GPU model implementation
// ---------------------------------------------------------------------------

struct GpuMixer {
    const float* d_gamma = nullptr;
    TensorView down;
    TensorView up;
    TensorView inject;
    bool merged = false;
    bool has_inject = false;
    int width = 0;
    int streams = 0;
    int rank = 0;
    float eps = 0.0f;

    void init(Weights& w, const std::string& prefix, bool block, int width_, int streams_, int rank_, float eps_) {
        width = width_;
        streams = streams_;
        rank = rank_;
        eps = eps_;
        d_gamma = w.device_f32(prefix + "_norm.weight");
        merged = block && w.has(prefix + "_down_inject.weight");
        has_inject = block;
        down = w.view(merged ? (prefix + "_down_inject.weight") : (prefix + "_down.weight"));
        up = w.view(prefix + "_up.weight");
        if (block && !merged) inject = w.view(prefix + "_inject.weight");
    }
};

struct GpuLayer {
    int id = 0;
    bool is_recurrent = false;
    bool has_ple = false;
    int dflash_tap_idx = -1;
    GpuMixer attn_mixer;
    GpuMixer ffn_mixer;

    bool qkv_merged = false;
    bool ba_merged = false;
    TensorView attn_qkv_gate, attn_qkv, attn_gate;
    TensorView ssm_beta_alpha, ssm_beta, ssm_alpha;
    TensorView ssm_out;
    const float* d_ssm_dt = nullptr;
    const float* d_ssm_a = nullptr;
    const float* d_ssm_norm = nullptr;
    const float* d_ssm_conv = nullptr;
    GpuBuf d_conv_state;
    GpuBuf d_conv_state_snaps;  // after each token 0..M-2 of a verified block (DFlash2 / MTP)
    GpuBuf d_ssm_state;
    GpuBuf d_ssm_state_first;   // pre-verify state S_0 (single snapshot; rollback replays 0..kept-1)
    GpuBuf d_ssm_verify_qkv;    // post-conv, post-L2 qkv for tokens 0..verify_snap_slots-1
    GpuBuf d_ssm_verify_ba;     // [beta, alpha] for tokens 0..verify_snap_slots-1

    TensorView attn_q, attn_k, attn_v, attn_o;
    TensorView idx_k_proj, idx_q_proj;
    const float* d_q_norm = nullptr;
    const float* d_k_norm = nullptr;
    const float* d_idx_q_norm = nullptr;
    const float* d_idx_k_norm = nullptr;
    int pool_size = 0;
    int top_pools = 0;
    int index_heads = 0;
    int index_dim = 0;
    ElasticBuf d_k_cache;
    ElasticBuf d_v_cache;
    ElasticBuf d_k_scales;
    ElasticBuf d_v_scales;
    ElasticBuf d_pooled_keys;
    GpuBuf d_pool_sum;
    GpuBuf d_pool_sum_first;    // after each token 0..M-2 of a verified block (DFlash2 / MTP)

    TensorView ple_key, ple_value;
    const float* d_ple_norm_key = nullptr;
    const float* d_ple_norm_query = nullptr;
    const float* d_ple_norm_conv = nullptr;
    const float* d_ple_conv = nullptr;
    GpuBuf d_ple_hist;
    GpuBuf d_ple_hist_snaps;    // after each token 0..M-2 of a verified block (DFlash2 / MTP)

    TensorView gate_inp;
    bool moe_fused = false;
    TensorView gate_up_exps, gate_exps, up_exps, down_exps;
    TensorView gate_shexp, up_shexp, gate_inp_shexp, down_shexp;

    // With an expert cache, points into flat d_row_of + id * n_experts. Null when resident.
    const int* slot_of_ptr = nullptr;
    size_t slab_up_off = 0;                  // byte offset of up_exps within a contiguous expert slab
    size_t slab_dn_off = 0;                  // byte offset of down_exps within a contiguous expert slab
    std::vector<size_t> expert_host_bytes;   // gate, up, down as stored in the file
    const int* slot_of() const { return slot_of_ptr; }
};

} // namespace

struct GpuModel::Impl {
    Weights& weights;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t qsa_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t route_ready_ev = nullptr;
    cudaEvent_t route_d2h_ev = nullptr;
    cudaEvent_t upload_done_ev = nullptr;
    cudaEvent_t moe_done_ev = nullptr;
    cudaEvent_t qsa_fork_ev = nullptr;
    cudaEvent_t qsa_join_ev = nullptr;
    bool moe_done_recorded = false;
    static constexpr int kFenceSlots = 64;
    cudaEvent_t dma_fences[kFenceSlots] = {};
    uint64_t dma_fence_seq = 0;

    // Capture lazily for each projection mode so stock graphs contain only stock kernels.
    cudaGraphExec_t decode_graph[2] = {};
    cudaGraphExec_t verify_graph[2][kSmallBatch + 1] = {};
    cudaGraphExec_t doorbell_verify_graph[2][kSmallBatch + 1] = {};
    cudaGraphExec_t slab_decode_graph[2] = {};
    cudaGraphExec_t slab_verify_graph[2][kSmallBatch + 1] = {};
    cudaGraphExec_t mtp_graph_exec[5] = {};
    uint64_t mtp_warm_gen[5] = {};
    struct DraftPick {
        int id;
        float prob;
    };
    bool can_use_graph = false;
    bool can_use_verify_graph = false;
    bool can_use_cached_verify_graph = false;
    bool can_use_slab_verify_graph = false;
    bool share_gate_up_input = env_flag("TINTERO_QWEN4_DUAL_GATE");
    bool grouped_moe = env_flag_default_on("TINTERO_QWEN4_GROUPED_MOE");
    bool use_doorbell_opt = env_flag_default_on("TINTERO_QWEN4_DOORBELL");
    bool use_verify_graph_opt = env_flag_default_on("TINTERO_QWEN4_VERIFY_GRAPH");
    bool use_mtp_graph_opt = env_flag_default_on("TINTERO_QWEN4_MTP_GRAPH");
    bool zero_copy_opt = env_flag("TINTERO_QWEN4_ZERO_COPY");
    bool down_q8_opt = env_flag("TINTERO_QWEN4_DOWN_Q8");
    bool host_preload_opt = env_flag_default_on("TINTERO_QWEN4_HOST_PRELOAD");
    bool doorbell_bypass_opt = env_flag("TINTERO_QWEN4_DOORBELL_BYPASS");
    bool doorbell_spin_sync = env_flag("TINTERO_QWEN4_DOORBELL_SPIN");
    bool doorbell_down_q8_opt = env_flag("TINTERO_QWEN4_DOORBELL_DOWN_Q8");
    bool hot_seed_opt = env_flag_default_on("TINTERO_QWEN4_HOT_SEED");
    int doorbell_admit_freq = []() {
        const char* v = std::getenv("TINTERO_QWEN4_DOORBELL_ADMIT_FREQ");
        return (v && *v) ? std::max(1, std::atoi(v)) : 2;
    }();
    float mtp_min_p = std::clamp(parse_env_float("TINTERO_QWEN4_MTP_MIN_P", 0.55f), 0.0f, 1.0f);
    bool window_layer_prefetched = false;
    bool prefetch_upload_pending = false;
    bool use_win_f16_cache = false;
    struct WindowF16Cache {
        static constexpr int kMaxEntries = 8;
        const uint8_t* keys[kMaxEntries] = {};
        GpuBuf bufs[kMaxEntries];
        int count = 0;
        void clear_keys() {
            count = 0;
            for (auto& k : keys) k = nullptr;
        }
        void free_all() {
            clear_keys();
            for (auto& b : bufs) b.free();
        }
        const void* find(const uint8_t* key) const {
            for (int i = 0; i < count; ++i) {
                if (keys[i] == key) return bufs[i].ptr;
            }
            return nullptr;
        }
        void* alloc_slot(const uint8_t* key, size_t bytes) {
            if (count >= kMaxEntries) return nullptr;
            keys[count] = key;
            bufs[count].alloc(bytes);
            return bufs[count++].ptr;
        }
    } win_f16_cache;
    int* h_win_offs_pinned = nullptr;
    size_t h_win_offs_cap = 0;
    std::vector<int> win_offs_records;
    void flush_win_offs_to_prefill_freq() {
        if (win_offs_records.empty() || !h_win_offs_pinned || cache.prefill_freq.empty()) {
            win_offs_records.clear();
            return;
        }
        const size_t n_offs = size_t(n_experts) + 1;
        for (size_t r = 0; r < win_offs_records.size(); ++r) {
            const int base_key = win_offs_records[r] * n_experts;
            const int* offs = h_win_offs_pinned + r * n_offs;
            for (int e = 0; e < n_experts; ++e) {
                const uint32_t c = static_cast<uint32_t>(std::max(0, offs[e + 1] - offs[e]));
                const uint32_t cur = cache.prefill_freq[base_key + e];
                cache.prefill_freq[base_key + e] = (cur + c < 0xFFFFFFu) ? (cur + c) : 0xFFFFFFu;
            }
        }
        win_offs_records.clear();
    }
    bool zero_copy_slabs_ready = false;
    bool host_pools_mapped = false;
    bool doorbell_active_pass = false;
    bool slab_active_pass = false;
    bool d_pos_dirty = true;
    GpuBuf d_moe_plan;
    GpuBuf d_round_seq;
    GpuBuf d_round_all_experts;
    GpuBuf d_slab_ptrs;
    GpuBuf d_slab_updates;
    std::vector<const uint8_t*> host_pool_dev_ptrs;
    std::vector<const uint8_t*> h_host_slab_dev;
    std::vector<const uint8_t*> h_slab_ptrs;
    SlabUpdate* h_slab_updates = nullptr;
    static constexpr int kMaxSlabUpdates = 256;
    cudaEvent_t adapt_done_ev = nullptr;
    bool adapt_copy_pending = false;
    int adapt_round = 0;
    long adapt_swaps_total = 0;
    int adapt_every = []() {
        const char* v = std::getenv("TINTERO_QWEN4_ADAPT_EVERY");
        return (v && *v) ? std::max(1, std::atoi(v)) : 2;
    }();
    int adapt_min_freq = []() {
        const char* v = std::getenv("TINTERO_QWEN4_ADAPT_MIN_FREQ");
        return (v && *v) ? std::max(1, std::atoi(v)) : 2;
    }();
    int adapt_max_swaps = []() {
        const char* v = std::getenv("TINTERO_QWEN4_ADAPT_MAX_SWAPS");
        return (v && *v) ? std::clamp(std::atoi(v), 0, 128) : 32;
    }();
    int* h_round_all_experts = nullptr;
    RankedLogit* h_ranked_pinned = nullptr;
    int* h_draft_id_pinned = nullptr;
    DraftPick* h_draft_pick_pinned = nullptr;
    HostDoorbell* h_doorbell = nullptr;
    HostDoorbell* d_doorbell = nullptr;
    uint32_t doorbell_seq = 0;

    // Decode graphs over the expert cache (TINTERO_QWEN4_CACHE_GRAPH=0 turns them off). A graph step is a bet
    // that every routed expert is already in VRAM: it saves the state a step overwrites, runs
    // without the host and reports misses in d_graph_status[0]. On a miss the host restores the
    // state and repeats the step on the path that uploads experts. The bet is only placed
    // after cache_graph_after host-driven steps in a row without a miss.
    int cache_graph_after = []() {
        const char* v = std::getenv("TINTERO_QWEN4_CACHE_GRAPH_AFTER");
        return (v && *v) ? std::max(0, std::atoi(v)) : 16;
    }();
    static constexpr int kGraphRouteStride = kSmallBatch * 32;
    bool cache_graph = false;
    bool capturing_cache_graph = false;
    int cache_clean_steps = 0;
    // GpuBuf::generation + 1 after the last host-driven step of each width. A graph of that
    // width is captured only while it still matches: that step allocated the scratch the
    // graph body uses, and nothing can be allocated while a stream is capturing.
    uint64_t host_step_generation[kSmallBatch + 1] = {};
    uint64_t graph_generation = 0;
    uint64_t doorbell_generation = 0;
    long graph_steps = 0, graph_fallbacks = 0, graph_captures = 0;
    GpuBuf d_graph_rows, d_graph_status, d_graph_state, d_graph_ple_prev;
    int* h_graph_status = nullptr;   // pinned: miss flag, then the routed expert ids of each layer

    GpuBuf d_ablate_directions;
    int ablate_begin = 0, ablate_end = 0;
    float ablate_scale = 0;
    bool ablate = false;

    int device_id = 0;
    int width = 0;
    int streams = 0;
    int rank = 0;
    int vocab = 0;
    int n_layers = 0;
    int max_ctx = 0;
    int pos = 0;
    float eps = 0.0f;

    int ssm_dim = 0, ssm_key_heads = 0, ssm_val_heads = 0, ssm_taps = 0;
    int attn_heads = 0, attn_kv_heads = 0, attn_head_dim = 0, rope_pairs = 0;
    int n_experts = 0, k_used = 0, ff_dim = 0, sh_ff_dim = 0;

    // MTP draft head: block n_layers of `layers`, with its own embedding, projection and output.
    bool has_mtp = false;
    int mtp_steps = 1;
    TensorView mtp_eh_proj, mtp_token_embd, mtp_output;
    const float* d_mtp_enorm = nullptr;
    const float* d_mtp_hnorm = nullptr;
    GpuMixer mtp_head;
    GpuBuf d_last_residual;   // the residual the main model left for each token of its last pass
    GpuBuf d_verify_residual; // per-slot residual rows from batched verify (kSmallBatch rows)
    GpuBuf d_mtp_h;           // residual rows the next MTP pass reads, one a token
    GpuBuf d_mtp_chain_h;     // chained MTP residual for multi-step drafting (steps j >= 1)
    GpuBuf d_mtp_pool_sum_save; // saved MTP block pool_sum before chained draft steps
    GpuBuf d_mtp_cat, d_draft_id, d_draft_pick;
    std::vector<int> mtp_backlog;   // verified tokens the MTP block has not read yet
    // State snapshots after each token 0..M-2 of a verified block (mtp_steps slots for MTP, kSmallBatch-1 for DFlash2).
    GpuBuf d_ple_prev_first;
    GpuBuf d_verify_pre;
    int verify_snap_slots = 0;
    int verify2_score_stride = 0;
    int verify_start = 0, verify_count = 0;
    std::vector<int> verify_tokens;
    bool verifying = false;
    bool verify_from_batch = false;

    // Native DFlash2 drafter state (separate 5-layer sliding-window block diffusion + conditional lattice selector).
    struct DFlashLayer {
        const float* d_attn_norm = nullptr;
        const float* d_attn_conv_base = nullptr;
        TensorView attn_conv_proj;
        TensorView wq, wk, wv, wo;
        const float* d_q_norm = nullptr;
        const float* d_k_norm = nullptr;
        const float* d_ffn_norm = nullptr;
        const float* d_ffn_conv_base = nullptr;
        TensorView ffn_conv_proj;
        TensorView ffn_gate, ffn_up, ffn_down;
        GpuBuf d_k_ring, d_v_ring;   // FP16 ring buffer [df_kv_cap, df_kv_heads * df_head_dim]
    };
    bool has_dflash = false;
    int df_n_layers = 0, df_block_size = 8, df_max_n = 7;
    int df_heads = 0, df_kv_heads = 0, df_head_dim = 0, df_rope_dim = 0;
    int df_ff = 0, df_conv_k = 2, df_conv_g = 16;
    int df_sel_rank = 0, df_sel_topk = 16;
    int df_window = 0, df_kv_cap = 0, df_mask_id = 0;
    int df_n_taps = 0, df_ctx_len = 0;
    bool df_causal = true, df_softcap_post = false;
    float df_eps = 1e-6f, df_rope_base = 1e7f, df_logit_scale = 1.0f, df_softcap = 0.0f;
    std::vector<int> df_target_layers;
    TensorView df_fc, df_sel_hidden, df_sel_pred, df_sel_succ;
    const float* d_df_enc_norm = nullptr;
    const float* d_df_out_norm = nullptr;
    std::vector<DFlashLayer> df_layers;
    GpuBuf d_df_taps;           // [max(M, kSmallBatch), df_n_taps * width]
    GpuBuf d_verify_df_taps;    // per-slot taps from batched verify [kSmallBatch, df_n_taps * width]
    GpuBuf d_df_g;              // [max(M, kSmallBatch), width]
    GpuBuf d_df_tokens;         // [kSmallBatch]
    GpuBuf d_df_x, d_df_h, d_df_conv_out, d_df_dyn;
    GpuBuf d_df_q, d_df_k, d_df_v, d_df_attn_out;
    GpuBuf d_df_ff_g, d_df_ff_u;
    GpuBuf d_df_gate, d_df_uniforms, d_df_steps;

    bool has_any_ple = false;
    struct UnregisterHost {
        void operator()(uint8_t* p) const { cudaHostUnregister(p); }
    };
    std::unique_ptr<uint8_t, UnregisterHost> registered_ple;
    const uint8_t* d_ple_table = nullptr;
    bool ple_on_host = false;   // A decode graph gathers the embeddings before it launches.
    TensorView ple_table;
    float ple_table_scale = 1.0f;
    int ple_kernel = 0, ple_heads_per_ngram = 0, ple_head_dim = 0, ple_n_heads = 0, ple_dilation = 0, ple_hist_cap = 0;
    int64_t ple_eos = 0;
    GpuBuf d_ple_mults, d_ple_offsets, d_ple_vocabs, d_ple_prev;
    ik2::tier::DirectFile ple_file;
    ik2::tier::IoPool ple_io;
    PleRowCache ple_rows;
    PleReadStats demand_stats, ahead_stats;
    PlePrefetchHash ple_prefetch;
    bool ple_read_ahead = false;
    int64_t* h_ple_idx = nullptr;
    size_t h_ple_idx_cap = 0;
    float* h_ple_emb = nullptr;
    size_t h_ple_emb_cap = 0;

    TensorView token_embd;
    GpuBuf d_emb_stage, d_iota;
    uint8_t* h_emb_stage = nullptr;
    size_t h_emb_stage_bytes = 0;
    int iota_cap = 0;
    TensorView output_w;
    GpuMixer head_mixer;
    GpuBuf d_rope_freq, d_image_positions;
    VisionPrompt image_prompt;
    const int* image_positions() const { return image_prompt.images.empty() ? nullptr : d_image_positions.as<int>(); }
    std::vector<GpuLayer> layers;

    // LM-head shortlist proxies (opt-in 2-bit/4096 for target decode; default 1-bit/2048 lossless for MTP draft)
    HeadProxy decode_proxy;
    HeadProxy draft_proxy;
    const HeadProxy* active_draft_proxy = nullptr;

    // Elastic CUDA VMM state for on-demand KV growth + dynamic expert pool resize
    bool elastic_enabled = false;
    size_t vmm_gran = size_t(2) << 20;
    size_t vram_headroom = size_t(640) << 20;
    int kv_mapped_ctx = 0;
    int kv_floor_ctx = 0;
    bool in_prefill_mode = false;
    int alloc_scratch_M = 0;

    // Split hit/miss MoE overlap & opt-in cold-expert pruning knobs
    bool split_hit_overlap = env_flag_default_on("TINTERO_QWEN4_HIT_OVERLAP");
    int cold_min = 0;
    int cold_cap = 0;
    float cold_mass = 0.0f;
    int cold_first_layer = 2;
    int cold_last_pad = 2;
    long cold_pruned_experts = 0;
    long cold_total_experts = 0;

    // GPU scalar control state (for CUDA Graph execution across all positions)
    GpuBuf d_pos;
    GpuBuf d_visible;
    GpuBuf d_use_selected;

    // Scratch buffers
    GpuBuf d_tokens;
    GpuBuf d_residual;
    GpuBuf d_norm;
    GpuBuf d_down_out;
    GpuBuf d_low;
    GpuBuf d_scatter;
    GpuBuf d_gate;
    GpuBuf d_hidden;
    GpuBuf d_block_out;

    GpuBuf d_qkv_gate, d_qkv, d_z, d_ba, d_beta, d_alpha, d_ssm_in;
    GpuBuf d_qg, d_k, d_v, d_attn_in, d_idx_k, d_idx_q, d_pool_scores, d_selected_pos;
    GpuBuf d_ple_indices, d_ple_emb, d_ple_key, d_ple_val, d_ple_norm_buf, d_ple_gates;

    GpuBuf d_router_logits, d_exp_ids, d_exp_w, d_moe_mid;
    GpuBuf d_lora_low, d_lora_moe;
    int dense_lora_rank = 0, expert_lora_rank = 0;
    GpuBuf d_exp_offsets, d_bucket_tok, d_bucket_w, d_bucket_pos;
    GpuBuf d_active_experts, d_n_active;
    GpuBuf d_hidden_half, d_moe_mid_half, d_moe_slot_out;
    GpuBuf d_hidden_q8, d_hidden_ds, d_moe_mid_q8, d_moe_mid_ds;
    GpuBuf d_small_q8, d_small_ds;
    GpuBuf d_hit_rows, d_moe_down_parts, d_row_of, d_row_updates;
    GpuBuf d_wy_W, d_wy_U, d_wy_Qs, d_wy_Ks, d_wy_M, d_wy_g_end;
    GpuBuf d_qsa_raw_dots;
    int cc_major = 0;
    int cc_minor = 0;
    int no_wy_override = -1;
    bool prefer_chunked_recurrent = false;
    int qsa_gt_stride = 1;
    int qsa_eq_stride = 1;
    bool is_sm89() const { return cc_major == 8 && cc_minor == 9; }
    GpuBuf d_chunk_pool_scores, d_chunk_selected, d_chunk_visible, d_chunk_use_selected;
    GpuBuf d_attn_scores, d_attn_probs, d_qg_half;
    GpuBuf d_step_scores, d_step_probs, d_step_qg_half;
    GpuBuf d_qsa_hist, d_qsa_pivot, d_qsa_gt_idx, d_qsa_eq_idx, d_qsa_eq_key;
    GpuBuf d_step_part_m, d_step_part_l, d_step_part_o;
    GpuBuf d_chunk_part_m, d_chunk_part_l, d_chunk_part_o;
    GpuBuf d_verify2_pool_scores, d_verify2_selected, d_verify2_visible, d_verify2_use_selected;
    GpuBuf d_verify2_part_m, d_verify2_part_l, d_verify2_part_o;
    GpuBuf d_verify2_moe_slot_out;
    GpuBuf d_shexp_g, d_shexp_u, d_shexp_logit, d_shexp_out;

    GpuBuf d_logits;
    GpuBuf d_dequant_ws;
    GpuBuf d_dense_stage;
    GpuBuf d_win_res;
    GpuBuf d_win_tokens;
    GpuBuf d_win_hidden_q8, d_win_hidden_ds, d_win_hidden_half;
    GpuBuf d_win_scatter, d_win_exp_ids, d_win_exp_w;
    GpuBuf d_win_shexp_out, d_win_shexp_logit, d_win_block_out;
    GpuBuf d_win_bucket_tok, d_win_bucket_w, d_win_bucket_pos;

    // TINTERO_QWEN4_PROFILE=1 synchronizes after each stage and reports where the time goes.
    enum Stage { kPle, kMixer, kRecurrent, kAttention, kCombine, kMoe, kExpertUpload, kHead, kDraft, kStages };
    bool profile = env_flag("TINTERO_QWEN4_PROFILE");
    int prefill_chunk = kDefaultPrefillChunk;
    int prefill_window = kDefaultPrefillWindow;
    // Tensor cores serve a prefill chunk and the attention of a decode step, with activations
    // rounded to FP16 or TF32. TINTERO_QWEN4_FP32=1 keeps the FP32 kernels.
    bool tensor_cores = !env_flag("TINTERO_QWEN4_FP32");
    KvMode kv_mode = KvMode::F16;
    double stage_ms[2][kStages] = {};
    long profiled_tokens[2] = {};
    std::chrono::steady_clock::time_point stage_start;

    template <typename Fn>
    void dispatch_kv(Fn&& fn) const {
        switch (kv_mode) {
            case KvMode::F16: fn(std::integral_constant<KvMode, KvMode::F16>{}); break;
            case KvMode::Q8:  fn(std::integral_constant<KvMode, KvMode::Q8>{});  break;
            case KvMode::Q4:  fn(std::integral_constant<KvMode, KvMode::Q4>{});  break;
        }
    }

    static const char* kv_mode_name(KvMode m) {
        switch (m) {
            case KvMode::Q8: return "Q8_0";
            case KvMode::Q4: return "Q4_0";
            default:         return "FP16";
        }
    }

    size_t kv_data_bytes_per_layer(int ctx) const {
        if (kv_mode == KvMode::Q4) return size_t(ctx) * attn_kv_heads * (attn_head_dim / 2);
        if (kv_mode == KvMode::Q8) return size_t(ctx) * attn_kv_heads * attn_head_dim;
        return size_t(ctx) * attn_kv_heads * attn_head_dim * sizeof(__half);
    }

    size_t kv_scale_bytes_per_layer(int ctx) const {
        if (kv_mode == KvMode::Q4) return size_t(ctx) * attn_kv_heads * (attn_head_dim / 32) * sizeof(__half2);
        if (kv_mode == KvMode::Q8) return size_t(ctx) * attn_kv_heads * (attn_head_dim / 32) * sizeof(__half);
        return 0;
    }

    size_t kv_total_bytes_per_layer(int ctx) const {
        return 2 * kv_data_bytes_per_layer(ctx) + 2 * kv_scale_bytes_per_layer(ctx);
    }

    void tick(Stage stage, int M) {
        if (!profile) return;
        check_cuda(cudaStreamSynchronize(stream), "profile sync");
        const auto now = std::chrono::steady_clock::now();
        stage_ms[M > 1][stage] += std::chrono::duration<double, std::milli>(now - stage_start).count();
        stage_start = now;
    }

    void report_profile() const {
        if (demand_stats.rows || ahead_stats.rows) {
            for (const auto* stats : {&demand_stats, &ahead_stats}) {
                std::fprintf(stderr, "qwen4 PLE %s: %llu rows, %llu cache hits, %llu grouped file reads\n",
                             stats == &demand_stats ? "demand" : "read-ahead",
                             static_cast<unsigned long long>(stats->rows), static_cast<unsigned long long>(stats->hits),
                             static_cast<unsigned long long>(stats->reads));
            }
        }
        if (cache.total_rows && cache.hits + cache.misses) {
            std::fprintf(stderr, "qwen4 expert cache: %ld hits, %ld misses (%.1f%% hit), %ld decode hits, %ld decode misses (%.1f%% decode hit, %ld bypass)\n",
                         cache.hits, cache.misses,
                         100.0 * cache.hits / double(cache.hits + cache.misses),
                         cache.decode_hits, cache.decode_misses,
                         (cache.decode_hits + cache.decode_misses) > 0
                             ? 100.0 * cache.decode_hits / double(cache.decode_hits + cache.decode_misses) : 0.0,
                         cache.decode_bypasses);
        }
        if (cache_graph && (graph_steps || graph_fallbacks)) {
            std::fprintf(stderr, "qwen4 cache graph: %ld graph steps, %ld repeated after a miss, %ld captures\n",
                         graph_steps, graph_fallbacks, graph_captures);
        }
        for (int d = 1; d >= 0 && cache.total_rows; --d) {
            if (!cache.tokens[d]) continue;
            const long misses = d ? cache.decode_misses : (cache.misses - cache.decode_misses);
            const double t = double(cache.tokens[d]);
            std::fprintf(stderr, "qwen4 expert traffic, %s: %ld tokens, %.3f misses/token, %.3f MiB/token uploaded, "
                                 "%.3f MiB/token from disk (%ld disk reads), %.2f GiB uploaded in total\n",
                         d ? "decode" : "prefill", cache.tokens[d], misses / t,
                         double(cache.upload_bytes[d]) / double(1 << 20) / t,
                         double(cache.disk_bytes[d]) / double(1 << 20) / t, cache.disk_reads[d],
                         double(cache.upload_bytes[d]) / double(size_t(1) << 30));
        }
        if (cold_total_experts > 0 && cold_pruned_experts > 0) {
            std::fprintf(stderr, "qwen4 cold prune: %ld of %ld decode expert slots skipped (%.1f%%)\n",
                         cold_pruned_experts, cold_total_experts,
                         100.0 * double(cold_pruned_experts) / double(cold_total_experts));
        }
        if (host_store.active && (host_store.ram_hits + host_store.disk_hits) > 0) {
            std::fprintf(stderr, "qwen4 host store: %llu ram hits, %llu disk reads (%.2f GiB from disk, %.1f%% ram hit, %llu demotes)\n",
                         static_cast<unsigned long long>(host_store.ram_hits),
                         static_cast<unsigned long long>(host_store.disk_hits),
                         double(host_store.disk_bytes) / double(size_t(1) << 30),
                         100.0 * double(host_store.ram_hits) / double(host_store.ram_hits + host_store.disk_hits),
                         static_cast<unsigned long long>(host_store.demotes));
        }
        static const char* names[kStages] = {"ple", "mixer", "recurrent", "attention", "combine", "moe", "upload", "head", "draft"};
        for (int mode = 0; mode < 2; ++mode) {
            if (!profiled_tokens[mode]) continue;
            double total = 0;
            for (double ms : stage_ms[mode]) total += ms;
            std::fprintf(stderr, "qwen4 profile, %s: %ld tokens, %.3f ms/token\n",
                         mode ? "prefill" : "decode", profiled_tokens[mode], total / profiled_tokens[mode]);
            for (int i = 0; i < kStages; ++i) {
                std::fprintf(stderr, "  %-10s %8.3f ms/token %5.1f%%\n", names[i],
                             stage_ms[mode][i] / profiled_tokens[mode], 100 * stage_ms[mode][i] / total);
            }
        }
    }

    Impl(Weights& w, int requested_ctx, bool enable_mtp) : weights(w) {
        width = static_cast<int>(w.integer("qwen4exp.embedding_length"));
        n_layers = static_cast<int>(w.integer("qwen4exp.block_count"));
        if (w.has("qwen4exp.nextn_predict_layers")) {
            n_layers -= static_cast<int>(w.integer("qwen4exp.nextn_predict_layers"));
        }
        if (const char* path = std::getenv("QWEN4_ABLATE_VEC"); path && *path) {
            if (const char* site = std::getenv("QWEN4_ABLATE_SITE"); site && *site && std::string_view(site) != "block")
                throw std::invalid_argument("Qwen4 ablate: QWEN4_ABLATE_SITE must be block");
            if (const char* rank = std::getenv("QWEN4_ABLATE_RANK"); rank && *rank && std::string_view(rank) != "2")
                throw std::invalid_argument("Qwen4 ablate: QWEN4_ABLATE_RANK must be 2");
            const char* range = std::getenv("QWEN4_ABLATE_LAYERS");
            const char* scale = std::getenv("QWEN4_ABLATE_SCALE");
            const auto projection = BlockProjection::load(path, width, n_layers, range && *range ? range : "8:36",
                                                          scale && *scale ? scale : "1.55");
            d_ablate_directions.alloc(projection.directions.size() * sizeof(float));
            check_cuda(cudaMemcpy(d_ablate_directions.ptr, projection.directions.data(), d_ablate_directions.bytes,
                                  cudaMemcpyHostToDevice), "upload Qwen4 block projection");
            ablate_begin = projection.first_layer;
            ablate_end = projection.end_layer;
            ablate_scale = projection.scale;
        }
        check_cuda(cudaStreamCreate(&stream), "create stream");
        check_cuda(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "create copy stream");
        check_cuda(cudaStreamCreateWithFlags(&qsa_stream, cudaStreamNonBlocking), "create qsa stream");
        check_cuda(cudaEventCreateWithFlags(&route_ready_ev, cudaEventDisableTiming), "create route_ready_ev");
        check_cuda(cudaEventCreateWithFlags(&route_d2h_ev, cudaEventDisableTiming), "create route_d2h_ev");
        check_cuda(cudaEventCreateWithFlags(&upload_done_ev, cudaEventDisableTiming), "create upload_done_ev");
        check_cuda(cudaEventCreateWithFlags(&moe_done_ev, cudaEventDisableTiming), "create moe_done_ev");
        check_cuda(cudaEventCreateWithFlags(&qsa_fork_ev, cudaEventDisableTiming), "create qsa_fork_ev");
        check_cuda(cudaEventCreateWithFlags(&qsa_join_ev, cudaEventDisableTiming), "create qsa_join_ev");
        for (int i = 0; i < kFenceSlots; ++i) {
            check_cuda(cudaEventCreateWithFlags(&dma_fences[i], cudaEventDisableTiming), "create dma_fence");
        }
        check_cuda(cudaGetDevice(&device_id), "get device");
        check_cuda(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_id), "get cc major");
        check_cuda(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device_id), "get cc minor");
        no_wy_override = env_tristate("TINTERO_QWEN4_NO_WY");
#if defined(STRATA_USE_HIP)
        // On gfx1100 the ordinary chunked scan beats the emulated WY matrix products for prefill.
        cudaDeviceProp prop{};
        if (no_wy_override < 0 && cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
            const std::string_view arch(prop.gcnArchName);
            prefer_chunked_recurrent = arch.substr(0, arch.find(':')) == "gfx1100";
        }
#endif
        check_cublas(cublasCreate(&cublas), "create cublas");
        check_cublas(cublasSetStream(cublas, stream), "set cublas stream");
        // The dense products of a prompt chunk go through cuBLAS. TF32 rounds their inputs to
        // ten mantissa bits and runs them on tensor cores.
        if (tensor_cores) check_cublas(cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH), "set cublas math mode");

        streams = static_cast<int>(w.integer("qwen4exp.hyper_connection.count"));
        rank = static_cast<int>(w.integer("qwen4exp.hyper_connection.low_rank"));
        eps = w.number("qwen4exp.attention.layer_norm_rms_epsilon");
        const int trained_ctx = static_cast<int>(w.integer("qwen4exp.context_length"));
        max_ctx = (requested_ctx > 0) ? std::min(requested_ctx, trained_ctx) : std::min(8192, trained_ctx);

        const auto emb_dims = w.dims("token_embd.weight");
        vocab = static_cast<int>(emb_dims.at(1));

        attn_heads = static_cast<int>(w.integer("qwen4exp.attention.head_count"));
        attn_kv_heads = static_cast<int>(w.integer("qwen4exp.attention.head_count_kv"));
        attn_head_dim = static_cast<int>(w.integer("qwen4exp.attention.key_length"));
        const int rope_dim = static_cast<int>(w.integer("qwen4exp.rope.dimension_count"));
        rope_pairs = rope_dim / 2;
        const float rope_base = w.number("qwen4exp.rope.freq_base");

        ssm_dim = static_cast<int>(w.integer("qwen4exp.ssm.state_size"));
        ssm_key_heads = static_cast<int>(w.integer("qwen4exp.ssm.group_count"));
        ssm_val_heads = static_cast<int>(w.integer("qwen4exp.ssm.time_step_rank"));
        ssm_taps = static_cast<int>(w.integer("qwen4exp.ssm.conv_kernel"));

        n_experts = static_cast<int>(w.integer("qwen4exp.expert_count"));
        k_used = static_cast<int>(w.integer("qwen4exp.expert_used_count"));
        ff_dim = static_cast<int>(w.integer("qwen4exp.expert_feed_forward_length"));
        sh_ff_dim = w.has("qwen4exp.expert_shared_feed_forward_length")
            ? static_cast<int>(w.integer("qwen4exp.expert_shared_feed_forward_length")) : ff_dim;

        std::vector<int64_t> recurrent_flags;
        if (w.has("qwen4exp.attention.recurrent_layers")) {
            recurrent_flags = w.integers("qwen4exp.attention.recurrent_layers");
        } else {
            const int iv = w.has("qwen4exp.full_attention_interval") ? int(w.integer("qwen4exp.full_attention_interval")) : 4;
            for (int i = 0; i < n_layers; ++i) recurrent_flags.push_back((i + 1) % iv != 0);
        }
        int n_attn = 0, n_rec = 0;
        for (int i = 0; i < n_layers; ++i) {
            if (recurrent_flags[i]) ++n_rec; else ++n_attn;
        }
        // The draft head is either an MTP block (blk.N) or a DFlash2 drafter (dflash.*).
        has_dflash = w.has_dflash();
        const std::string mtp_prefix = "blk." + std::to_string(n_layers) + ".";
        has_mtp = enable_mtp && !has_dflash && w.has(mtp_prefix + "nextn.eh_proj.weight");
        if (has_mtp) {
            ++n_attn;
            mtp_steps = 3;
            if (const char* v = std::getenv("TINTERO_QWEN4_MTP_STEPS")) {
                mtp_steps = std::clamp(std::atoi(v), 1, kMaxMtpSteps);
            }
        }
        if (const char* v = std::getenv("TINTERO_QWEN4_PREFILL_CHUNK")) {
            prefill_chunk = std::clamp(std::atoi(v), 1, kMaxPrefillChunk);
        } else {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(60) << 30)) {
                prefill_chunk = kMaxPrefillChunk;
            }
        }
        if (const char* v = std::getenv("TINTERO_QWEN4_PREFILL_WINDOW")) {
            prefill_window = std::clamp(std::atoi(v), 0, kMaxPrefillWindow);
        } else {
            prefill_window = kDefaultPrefillWindow;
        }
        if (prefill_window > prefill_chunk) {
            prefill_window = (prefill_window / prefill_chunk) * prefill_chunk;
        }

        // KV quantization mode: default FP16 (strictly lossless); Q8_0 and Q4_0 are opt-in.
        if (attn_head_dim % 32 == 0) {
            if (const char* kv_env = std::getenv("TINTERO_QWEN4_KV")) {
                std::string_view sv(kv_env);
                if (sv == "q4" || sv == "Q4" || sv == "q4_0" || sv == "Q4_0") kv_mode = KvMode::Q4;
                else if (sv == "q8" || sv == "Q8" || sv == "q8_0" || sv == "Q8_0") kv_mode = KvMode::Q8;
                else kv_mode = KvMode::F16;
            } else if (env_flag("TINTERO_QWEN4_KV_Q4")) {
                kv_mode = KvMode::Q4;
            } else if (env_flag("TINTERO_QWEN4_KV_Q8")) {
                kv_mode = KvMode::Q8;
            }
        }

        // Opt-in cold-expert pruning knobs (default OFF: cold_min=0, cold_cap=0, cold_mass=0).
        if (const char* v = std::getenv("TINTERO_QWEN4_COLD_MIN")) cold_min = std::clamp(std::atoi(v), 0, k_used);
        if (const char* v = std::getenv("TINTERO_QWEN4_COLD_CAP")) cold_cap = std::clamp(std::atoi(v), 0, k_used);
        cold_mass = std::clamp(parse_env_float("TINTERO_QWEN4_COLD_MASS", cold_mass), 0.0f, 1.0f);
        if (const char* v = std::getenv("TINTERO_QWEN4_COLD_FIRST_LAYER")) cold_first_layer = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("TINTERO_QWEN4_COLD_LAST_PAD")) cold_last_pad = std::max(0, std::atoi(v));

        // HeadProxy configuration (decode proxy opt-in; MTP 1-bit draft proxy default ON & 100% lossless).
        const bool want_decode_proxy = env_flag("TINTERO_QWEN4_HEAD_PROXY") && (width % 32 == 0) && width <= 4096;
        int decode_proxy_bits = 2;
        if (const char* v = std::getenv("TINTERO_QWEN4_HEAD_PROXY_BITS")) {
            decode_proxy_bits = (std::atoi(v) == 1) ? 1 : 2;
        }
        int decode_proxy_k = 4096;
        if (const char* v = std::getenv("TINTERO_QWEN4_HEAD_PROXY_K")) {
            decode_proxy_k = std::clamp(std::atoi(v), 64, vocab);
        }
        const bool want_draft_proxy = has_mtp && env_flag_default_on("TINTERO_QWEN4_DRAFT_PROXY") &&
                                      (width % 32 == 0) && width <= 4096 && vocab > 2048;
        int draft_proxy_k = 2048;
        if (const char* v = std::getenv("TINTERO_QWEN4_DRAFT_PROXY_K")) {
            draft_proxy_k = std::clamp(std::atoi(v), 64, vocab);
        }

        // Elastic CUDA VMM: auto ON when VMM is supported and full KV exceeds 128 MiB,
        // or when multi-slot batching / live LoRA needs a shrinkable VRAM expert cache.
        const size_t kv_max_bytes = size_t(n_attn) * kv_total_bytes_per_layer(max_ctx);
        const bool vmm_ok = ElasticBuf::supported(device_id);
        if (vmm_ok) vmm_gran = ElasticBuf::min_granularity(device_id);
        const char* batch_env = std::getenv("TINTERO_QWEN4_BATCH");
        const bool batch_multi_env = batch_env && *batch_env && std::atoi(batch_env) > 1;
        const bool want_elastic_pool = batch_multi_env || env_flag("TINTERO_QWEN4_LIVE_LORA");
        if (const char* el_env = std::getenv("TINTERO_QWEN4_ELASTIC")) {
            elastic_enabled = vmm_ok && (el_env[0] != '\0' && std::string_view(el_env) != "0");
        } else {
            elastic_enabled = vmm_ok && (kv_max_bytes > (size_t(128) << 20) || want_elastic_pool);
        }

        if (elastic_enabled) {
            kv_floor_ctx = (max_ctx <= 4096) ? std::min(max_ctx, 64) : std::min(max_ctx, 4096);
        } else {
            kv_floor_ctx = max_ctx;
        }
        kv_mapped_ctx = kv_floor_ctx;

        const size_t kv_init_bytes = size_t(n_attn) * kv_total_bytes_per_layer(kv_mapped_ctx);
        const size_t rec_bytes = size_t(n_rec) * size_t(ssm_val_heads) * ssm_dim * ssm_dim * sizeof(float);
        const size_t win_res_bytes = (!has_dflash && prefill_window > prefill_chunk)
            ? size_t(prefill_window) * size_t(streams) * size_t(width) * sizeof(float) : 0;
        vram_headroom = size_t(640) << 20;
        if (size_t parsed = 0; parse_env_mib("TINTERO_QWEN4_VRAM_RESERVE_MIB", parsed)) {
            vram_headroom = parsed;
        }
        const size_t spec_snap_bytes = has_dflash
            ? (rec_bytes + (size_t(128) << 20))
            : (has_mtp ? (rec_bytes + (size_t(20) << 20)) : 0);
        size_t proxy_reserve = 0;
        if (want_decode_proxy) proxy_reserve += HeadProxy::estimate_bytes(decode_proxy_bits, width, vocab, decode_proxy_k);
        if (want_draft_proxy && !want_decode_proxy) proxy_reserve += HeadProxy::estimate_bytes(1, width, vocab, draft_proxy_k);
        // Under elastic VMM, prefill scratch is allocated transiently and reclaimed into the expert pool
        // during decode, so we reserve only the decode baseline + proxy + spec snapshots + headroom before prepare_gpu().
        const size_t scratch = elastic_enabled
            ? ((size_t(180) << 20) + size_t(prefill_chunk) * (size_t(260) << 10) + spec_snap_bytes + proxy_reserve + vram_headroom)
            : ((size_t(550) << 20) + size_t(prefill_chunk) * (size_t(550) << 10) + win_res_bytes + spec_snap_bytes + proxy_reserve + vram_headroom);
        // TINTERO_QWEN4_PREFIX keeps two prompt checkpoints (~128 MiB on 35B-A3B).
        const size_t prefix_bytes = env_flag("TINTERO_QWEN4_PREFIX") ? 2 * rec_bytes + (size_t(32) << 20) : 0;
        dense_lora_rank = w.dense_lora_rank();
        expert_lora_rank = w.expert_lora_rank();
        const size_t reserve = kv_init_bytes + rec_bytes + scratch + prefix_bytes +
                               lora_scratch_bytes(std::max(prefill_chunk, kSmallBatch));

        const int req_batch = batch_env && *batch_env ? std::clamp(std::atoi(batch_env), 1, kSmallBatch) : 1;
        const size_t est_checkpoint_bytes = 2 * rec_bytes + (size_t(32) << 20);
        const size_t est_slot_bytes = kv_max_bytes + rec_bytes + est_checkpoint_bytes +
            (has_dflash ? (size_t(kSmallBatch - 1) * rec_bytes + (size_t(64) << 20))
                        : (has_mtp ? (size_t(std::max(mtp_steps, 3)) * rec_bytes + (size_t(16) << 20)) : 0));
        const size_t batch_slot_reserve = (req_batch > 1)
            ? (size_t(req_batch - 1) * est_slot_bytes + est_checkpoint_bytes +
               ((has_mtp || has_dflash) ? (size_t(32) << 20) : 0))
            : 0;
        const size_t live_lora_reserve = env_flag("TINTERO_QWEN4_LIVE_LORA") ? (size_t(256) << 20) : 0;
        const size_t elastic_kv_extra = elastic_enabled ? (kv_max_bytes - std::min(kv_max_bytes, kv_init_bytes)) : 0;

        // Under elastic VMM only the KV floor is reserved. Resident experts could never give memory back, so they are
        // made resident only when the KV for the whole context and any extra batch/live-LoRA headroom still fit
        // beside them; otherwise the expert cache takes them and shrinks as needed.
        w.prepare_gpu(reserve, elastic_kv_extra + batch_slot_reserve + live_lora_reserve);

        token_embd = w.view("token_embd.weight");
        output_w = w.view(w.has("output.weight") ? "output.weight" : "token_embd.weight");
        head_mixer.init(w, "output_hc", false, width, streams, rank, eps);

        std::vector<float> h_rope(rope_pairs);
        const float step = std::pow(rope_base, -2.0f / float(rope_dim));
        for (int i = 0; i < rope_pairs; ++i) h_rope[i] = std::pow(step, float(i));
        d_rope_freq.alloc(h_rope.size() * sizeof(float));
        check_cuda(cudaMemcpy(d_rope_freq.ptr, h_rope.data(), h_rope.size() * sizeof(float), cudaMemcpyHostToDevice), "upload rope freq");

        std::vector<int64_t> ple_layers;
        if (w.has("qwen4exp.ple.layers")) ple_layers = w.integers("qwen4exp.ple.layers");
        std::vector<int64_t> compress_ratios;
        if (w.has("qwen4exp.attention.compress_ratios")) compress_ratios = w.integers("qwen4exp.attention.compress_ratios");

        if (!ple_layers.empty()) {
            has_any_ple = true;
            ple_table = w.view("per_layer_token_embd.weight");
            if (w.has("per_layer_token_embd.scale")) ple_table_scale = w.tensor("per_layer_token_embd.scale").at(0);
            ple_kernel = static_cast<int>(w.integer("qwen4exp.ple.conv_kernel"));
            ple_heads_per_ngram = static_cast<int>(w.integer("qwen4exp.ple.heads_per_ngram"));
            const auto mults = w.integers("qwen4exp.ple.layer_multipliers");
            const auto offsets = w.integers("qwen4exp.ple.head_offsets");
            const auto vocabs = w.integers("qwen4exp.ple.head_vocab_sizes");
            ple_eos = w.integer("qwen4exp.ple.eos_token_id");
            ple_n_heads = static_cast<int>(offsets.size());
            ple_head_dim = width / ple_n_heads;
            ple_dilation = static_cast<int>(mults.size());
            ple_hist_cap = (ple_kernel - 1) * ple_dilation + 1;

            if (env_flag("TINTERO_QWEN4_PLE_READ_AHEAD")) {
                ple_prefetch = {mults, offsets, vocabs, ple_heads_per_ngram, ple_eos};
                ple_read_ahead = ple_prefetch.valid(ple_table.rows);
            }
            d_ple_mults.alloc(mults.size() * sizeof(int64_t));
            d_ple_offsets.alloc(offsets.size() * sizeof(int64_t));
            d_ple_vocabs.alloc(vocabs.size() * sizeof(int64_t));
            d_ple_prev.alloc(std::max(1, ple_dilation - 1) * sizeof(int64_t));
            check_cuda(cudaMemcpy(d_ple_mults.ptr, mults.data(), mults.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "upload ple mults");
            check_cuda(cudaMemcpy(d_ple_offsets.ptr, offsets.data(), offsets.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "upload ple offsets");
            check_cuda(cudaMemcpy(d_ple_vocabs.ptr, vocabs.data(), vocabs.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "upload ple vocabs");
        }

        bool all_gpu = output_w.on_gpu && head_mixer.down.on_gpu && head_mixer.up.on_gpu;
        bool experts_gpu = true;   // Expert tensors, which the expert cache may hold instead.

        if (has_mtp) {
            recurrent_flags.resize(n_layers);
            recurrent_flags.push_back(0);
            // Sparse like the main attention layers when the head ships an indexer.
            int64_t ratio = 0;
            if (w.has(mtp_prefix + "indexer.k_proj.weight")) {
                for (int i = 0; i < n_layers && i < static_cast<int>(compress_ratios.size()); ++i) {
                    if (compress_ratios[i] > 0) ratio = compress_ratios[i];
                }
            }
            compress_ratios.resize(n_layers, 0);
            compress_ratios.push_back(ratio);
        }

        int max_sel_pos = 4096;
        int max_idx_k = 256, max_idx_q = 1024;
        int min_pool_size = 0;
        const int n_blocks = n_layers + (has_mtp ? 1 : 0);
        layers.resize(n_blocks);
        const size_t kv_vmm_chunk = std::max(vmm_gran, size_t(2) << 20);
        auto init_elastic_kv_buf = [&](ElasticBuf& buf, size_t max_b, size_t init_b) {
            if (max_b == 0) return;
            if (elastic_enabled && max_b >= vmm_gran) {
                buf.reserve_vmm(max_b, kv_vmm_chunk, device_id);
                if (!buf.ensure_mapped(init_b)) {
                    throw std::runtime_error("Qwen4 GPU: out of VRAM mapping initial elastic KV buffer");
                }
            } else {
                buf.alloc_static(max_b);
            }
        };

        for (int i = 0; i < n_blocks; ++i) {
            GpuLayer& L = layers[i];
            L.id = i;
            L.is_recurrent = (recurrent_flags[i] != 0);
            L.has_ple = (!ple_layers.empty() && ple_layers[0] == i);
            const std::string p = "blk." + std::to_string(i) + ".";
            L.attn_mixer.init(w, p + "hc_attn", true, width, streams, rank, eps);
            L.ffn_mixer.init(w, p + "hc_ffn", true, width, streams, rank, eps);
            all_gpu = all_gpu && L.attn_mixer.down.on_gpu && L.attn_mixer.up.on_gpu
                              && L.ffn_mixer.down.on_gpu && L.ffn_mixer.up.on_gpu;
            if (!L.attn_mixer.merged) all_gpu = all_gpu && L.attn_mixer.inject.on_gpu;
            if (!L.ffn_mixer.merged) all_gpu = all_gpu && L.ffn_mixer.inject.on_gpu;

            if (L.has_ple) {
                L.ple_key = w.view(p + "ple_key.weight");
                L.ple_value = w.view(p + "ple_value.weight");
                L.d_ple_norm_key = w.device_f32(p + "ple_norm_key.weight");
                L.d_ple_norm_query = w.device_f32(p + "ple_norm_query.weight");
                L.d_ple_norm_conv = w.device_f32(p + "ple_norm_conv.weight");
                L.d_ple_conv = w.device_f32(p + "ple_conv1d.weight");
                L.d_ple_hist.alloc(size_t(ple_hist_cap) * streams * width * sizeof(float));
                all_gpu = all_gpu && L.ple_key.on_gpu && L.ple_value.on_gpu;
            }

            if (L.is_recurrent) {
                L.qkv_merged = w.has(p + "attn_qkv_gate.weight");
                if (L.qkv_merged) {
                    L.attn_qkv_gate = w.view(p + "attn_qkv_gate.weight");
                    all_gpu = all_gpu && L.attn_qkv_gate.on_gpu;
                } else {
                    L.attn_qkv = w.view(p + "attn_qkv.weight");
                    L.attn_gate = w.view(p + "attn_gate.weight");
                    all_gpu = all_gpu && L.attn_qkv.on_gpu && L.attn_gate.on_gpu;
                }
                L.ba_merged = w.has(p + "ssm_beta_alpha.weight");
                if (L.ba_merged) {
                    L.ssm_beta_alpha = w.view(p + "ssm_beta_alpha.weight");
                    all_gpu = all_gpu && L.ssm_beta_alpha.on_gpu;
                } else {
                    L.ssm_beta = w.view(p + "ssm_beta.weight");
                    L.ssm_alpha = w.view(p + "ssm_alpha.weight");
                    all_gpu = all_gpu && L.ssm_beta.on_gpu && L.ssm_alpha.on_gpu;
                }
                L.ssm_out = w.view(p + "ssm_out.weight");
                all_gpu = all_gpu && L.ssm_out.on_gpu;
                L.d_ssm_dt = w.device_f32(p + "ssm_dt.bias");
                L.d_ssm_a = w.device_f32(p + "ssm_a");
                L.d_ssm_norm = w.device_f32(p + "ssm_norm.weight");
                L.d_ssm_conv = w.device_f32(p + "ssm_conv1d.weight");
                const int channels = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
                L.d_conv_state.alloc(size_t(ssm_taps) * channels * sizeof(float));
                L.d_ssm_state.alloc(size_t(ssm_val_heads) * ssm_dim * ssm_dim * sizeof(float));
            } else {
                L.attn_q = w.view(p + "attn_q.weight");
                L.attn_k = w.view(p + "attn_k.weight");
                L.attn_v = w.view(p + "attn_v.weight");
                L.attn_o = w.view(p + "attn_output.weight");
                all_gpu = all_gpu && L.attn_q.on_gpu && L.attn_k.on_gpu && L.attn_v.on_gpu && L.attn_o.on_gpu;
                L.d_q_norm = w.device_f32(p + "attn_q_norm.weight");
                L.d_k_norm = w.device_f32(p + "attn_k_norm.weight");
                const size_t max_kv_b = kv_data_bytes_per_layer(max_ctx);
                const size_t init_kv_b = kv_data_bytes_per_layer(kv_mapped_ctx);
                const size_t max_sc_b = kv_scale_bytes_per_layer(max_ctx);
                const size_t init_sc_b = kv_scale_bytes_per_layer(kv_mapped_ctx);
                init_elastic_kv_buf(L.d_k_cache, max_kv_b, init_kv_b);
                init_elastic_kv_buf(L.d_v_cache, max_kv_b, init_kv_b);
                if (max_sc_b > 0) {
                    init_elastic_kv_buf(L.d_k_scales, max_sc_b, init_sc_b);
                    init_elastic_kv_buf(L.d_v_scales, max_sc_b, init_sc_b);
                }
                L.pool_size = (i < static_cast<int>(compress_ratios.size())) ? static_cast<int>(compress_ratios[i]) : 0;
                if (L.pool_size > 0) {
                    const int budget = static_cast<int>(w.integer("qwen4exp.attention.indexer.top_k"));
                    L.top_pools = budget / L.pool_size;
                    L.index_heads = static_cast<int>(w.integer("qwen4exp.attention.indexer.head_count"));
                    L.index_dim = static_cast<int>(w.integer("qwen4exp.attention.indexer.key_length"));
                    L.idx_k_proj = w.view(p + "indexer.k_proj.weight");
                    L.idx_q_proj = w.view(p + "indexer.q_proj.weight");
                    all_gpu = all_gpu && L.idx_k_proj.on_gpu && L.idx_q_proj.on_gpu;
                    L.d_idx_q_norm = w.device_f32(p + "indexer.q_norm.weight");
                    L.d_idx_k_norm = w.device_f32(p + "indexer.k_norm.weight");
                    const int max_pools = (max_ctx + L.pool_size - 1) / L.pool_size;
                    const int init_pools = (kv_mapped_ctx + L.pool_size - 1) / L.pool_size;
                    init_elastic_kv_buf(L.d_pooled_keys,
                                        size_t(max_pools) * L.index_dim * sizeof(__half),
                                        size_t(init_pools) * L.index_dim * sizeof(__half));
                    L.d_pool_sum.alloc(size_t(L.index_dim) * sizeof(float));
                    max_idx_k = std::max(max_idx_k, L.index_dim);
                    max_idx_q = std::max(max_idx_q, L.index_heads * L.index_dim);
                    max_sel_pos = std::max(max_sel_pos, L.top_pools * L.pool_size + L.pool_size + 16);
                    min_pool_size = (min_pool_size == 0) ? L.pool_size : std::min(min_pool_size, L.pool_size);
                }
            }

            L.gate_inp = w.view(p + "ffn_gate_inp.weight");
            L.moe_fused = w.has(p + "ffn_gate_up_exps.weight");
            if (L.moe_fused) {
                L.gate_up_exps = w.view(p + "ffn_gate_up_exps.weight");
                experts_gpu = experts_gpu && L.gate_up_exps.on_gpu;
            } else {
                L.gate_exps = w.view(p + "ffn_gate_exps.weight");
                L.up_exps = w.view(p + "ffn_up_exps.weight");
                experts_gpu = experts_gpu && L.gate_exps.on_gpu && L.up_exps.on_gpu;
            }
            L.down_exps = w.view(p + "ffn_down_exps.weight");
            L.gate_shexp = w.view(p + "ffn_gate_shexp.weight");
            L.up_shexp = w.view(p + "ffn_up_shexp.weight");
            L.gate_inp_shexp = w.view(p + "ffn_gate_inp_shexp.weight");
            L.down_shexp = w.view(p + "ffn_down_shexp.weight");
            experts_gpu = experts_gpu && L.down_exps.on_gpu;
            all_gpu = all_gpu && L.gate_inp.on_gpu
                              && L.gate_shexp.on_gpu && L.up_shexp.on_gpu
                              && L.gate_inp_shexp.on_gpu && L.down_shexp.on_gpu;
        }

        if (has_mtp) {
            mtp_eh_proj = w.view(mtp_prefix + "nextn.eh_proj.weight");
            d_mtp_enorm = w.device_f32(mtp_prefix + "nextn.enorm.weight");
            d_mtp_hnorm = w.device_f32(mtp_prefix + "nextn.hnorm.weight");
            mtp_head.init(w, mtp_prefix + "nextn.hc_head", false, width, streams, rank, eps);
            mtp_token_embd = w.view(w.has("mtp.token_embd.weight") ? "mtp.token_embd.weight" : "token_embd.weight");
            mtp_output = w.view(w.has("mtp.output.weight") ? "mtp.output.weight" : "output.weight");
            if (mtp_eh_proj.width != 2 * width || mtp_eh_proj.rows != width) {
                throw std::runtime_error("Qwen4 GPU: unexpected MTP projection shape");
            }
            all_gpu = all_gpu && mtp_eh_proj.on_gpu && mtp_output.on_gpu
                              && mtp_head.down.on_gpu && mtp_head.up.on_gpu;
        }
        if (has_dflash) {
            df_n_layers = static_cast<int>(w.draft_integer("dflash.block_count"));
            df_block_size = w.draft_has("dflash.block_size") ? static_cast<int>(w.draft_integer("dflash.block_size")) : 8;
            df_heads = static_cast<int>(w.draft_integer("dflash.attention.head_count"));
            df_kv_heads = static_cast<int>(w.draft_integer("dflash.attention.head_count_kv"));
            df_head_dim = static_cast<int>(w.draft_integer("dflash.attention.key_length"));
            df_rope_dim = w.draft_has("dflash.rope.dimension_count")
                ? static_cast<int>(w.draft_integer("dflash.rope.dimension_count")) : df_head_dim;
            df_ff = static_cast<int>(w.draft_integer("dflash.feed_forward_length"));
            df_conv_k = static_cast<int>(w.draft_integer("dflash.conv_kernel_size"));
            df_conv_g = static_cast<int>(w.draft_integer("dflash.conv_group_size"));
            df_sel_rank = static_cast<int>(w.draft_integer("dflash.selector_rank"));
            df_sel_topk = static_cast<int>(w.draft_integer("dflash.selector_top_k"));
            df_window = w.draft_has("dflash.attention.sliding_window")
                ? static_cast<int>(w.draft_integer("dflash.attention.sliding_window")) : 0;
            df_kv_cap = (df_window > 0) ? df_window : max_ctx;
            df_mask_id = static_cast<int>(w.draft_integer("tokenizer.ggml.mask_token_id"));
            df_causal = w.draft_bool("dflash.attention.causal", false);
            df_eps = w.draft_number("dflash.attention.layer_norm_rms_epsilon");
            df_rope_base = w.draft_has("dflash.rope.freq_base") ? w.draft_number("dflash.rope.freq_base") : rope_base;
            df_logit_scale = w.draft_has("dflash.logit_scale") ? w.draft_number("dflash.logit_scale") : 1.0f;
            df_softcap = w.draft_has("dflash.final_logit_softcapping") ? w.draft_number("dflash.final_logit_softcapping") : 0.0f;
            df_softcap_post = w.draft_bool("dflash.selector_softcap_after_correction", false);
            const auto t_layers = w.draft_integers("dflash.target_layers");
            df_n_taps = static_cast<int>(t_layers.size());
            df_target_layers.resize(df_n_taps);
            for (int k = 0; k < df_n_taps; ++k) {
                const int il = static_cast<int>(t_layers[k]);
                if (il < 0 || il >= n_layers) throw std::runtime_error("Qwen4 GPU: DFlash2 target_layer out of range");
                df_target_layers[k] = il;
                layers[il].dflash_tap_idx = k;
            }
            if (df_sel_topk <= 0 || df_sel_topk > DraftStep::kMaxCandidates) {
                throw std::runtime_error("Qwen4 GPU: unsupported DFlash2 selector_top_k");
            }
            if (df_head_dim % 32 != 0 || df_head_dim > 256 || df_heads % df_kv_heads != 0) {
                throw std::runtime_error("Qwen4 GPU: unsupported DFlash2 head geometry");
            }
            if (static_cast<int>(w.draft_integer("dflash.embedding_length")) != width) {
                throw std::runtime_error("Qwen4 GPU: DFlash2 embedding_length does not match target");
            }
            df_max_n = std::min(df_block_size - 1, kSmallBatch - 1);
            if (const char* v = std::getenv("TINTERO_QWEN4_DRAFT_N")) {
                df_max_n = std::clamp(std::atoi(v), 1, std::min(df_block_size - 1, kSmallBatch - 1));
            }
            df_fc = w.view("dflash.fc.weight");
            d_df_enc_norm = w.device_f32("dflash.enc.output_norm.weight");
            d_df_out_norm = w.device_f32("dflash.output_norm.weight");
            df_sel_hidden = w.view("dflash.selector_hidden.weight");
            df_sel_pred = w.view("dflash.selector_predecessor.weight");
            df_sel_succ = w.view("dflash.selector_successor.weight");
            if (df_sel_pred.type != df_sel_succ.type) {
                throw std::runtime_error("Qwen4 GPU: DFlash2 predecessor/successor quant types differ");
            }
            all_gpu = all_gpu && df_fc.on_gpu && df_sel_hidden.on_gpu && df_sel_pred.on_gpu && df_sel_succ.on_gpu;
            df_layers.resize(df_n_layers);
            for (int il = 0; il < df_n_layers; ++il) {
                DFlashLayer& DL = df_layers[il];
                const std::string dp = "dflash.blk." + std::to_string(il) + ".";
                DL.d_attn_norm = w.device_f32(dp + "attn_norm.weight");
                DL.d_attn_conv_base = w.device_f32(dp + "attn_conv_base");
                DL.attn_conv_proj = w.view(dp + "attn_conv_proj.weight");
                DL.wq = w.view(dp + "attn_q.weight");
                DL.wk = w.view(dp + "attn_k.weight");
                DL.wv = w.view(dp + "attn_v.weight");
                DL.wo = w.view(dp + "attn_output.weight");
                DL.d_q_norm = w.device_f32(dp + "attn_q_norm.weight");
                DL.d_k_norm = w.device_f32(dp + "attn_k_norm.weight");
                DL.d_ffn_norm = w.device_f32(dp + "ffn_norm.weight");
                DL.d_ffn_conv_base = w.device_f32(dp + "ffn_conv_base");
                DL.ffn_conv_proj = w.view(dp + "ffn_conv_proj.weight");
                DL.ffn_gate = w.view(dp + "ffn_gate.weight");
                DL.ffn_up = w.view(dp + "ffn_up.weight");
                DL.ffn_down = w.view(dp + "ffn_down.weight");
                DL.d_k_ring.alloc(size_t(df_kv_cap) * df_kv_heads * df_head_dim * sizeof(__half));
                DL.d_v_ring.alloc(size_t(df_kv_cap) * df_kv_heads * df_head_dim * sizeof(__half));
                all_gpu = all_gpu && DL.attn_conv_proj.on_gpu && DL.wq.on_gpu && DL.wk.on_gpu && DL.wv.on_gpu && DL.wo.on_gpu
                                  && DL.ffn_conv_proj.on_gpu && DL.ffn_gate.on_gpu && DL.ffn_up.on_gpu && DL.ffn_down.on_gpu;
            }
            std::fprintf(stderr,
                         "tintero: Qwen4 DFlash2 drafter loaded (%d layers, block=%d, max_draft=%d, window=%d, causal=%d, taps=%d)\n",
                         df_n_layers, df_block_size, df_max_n, df_window, df_causal ? 1 : 0, df_n_taps);
        }

        // Build LM-head proxies before init_expert_cache so expert cache budget sees exact remaining VRAM.
        auto build_proxy_for = [&](HeadProxy& proxy, const TensorView& tv, int bits, int k_cand, const char* label) {
            if (!tv.on_gpu) return;
            proxy.init(bits, tv.width, tv.rows, k_cand, stream, [&](int r0, int rn, float* d_tmp, cudaStream_t s) {
                dispatch_quant(tv.type, [&](auto tag) {
                    dequant_to_f32_kernel<decltype(tag)::value><<<(rn + 3) / 4, dim3(32, 4), 0, s>>>(
                        tv.data + size_t(r0) * tv.row_bytes, tv.row_bytes, d_tmp, tv.width, rn);
                });
            });
            if (proxy.ready()) {
                std::fprintf(stderr, "tintero: Qwen4 %s head proxy: %d-bit, k=%d (%.1f MiB)\n",
                             label, proxy.bits, proxy.k_cand, double(proxy.bytes) / double(size_t(1) << 20));
            }
        };
        if (want_decode_proxy && output_w.on_gpu) {
            build_proxy_for(decode_proxy, output_w, decode_proxy_bits, decode_proxy_k, "decode");
        }
        if (want_draft_proxy && mtp_output.on_gpu) {
            if (decode_proxy.ready() && mtp_output.data == output_w.data) {
                active_draft_proxy = &decode_proxy;
            } else {
                build_proxy_for(draft_proxy, mtp_output, 1, draft_proxy_k, "MTP draft");
                if (draft_proxy.ready()) active_draft_proxy = &draft_proxy;
            }
        }

        if (const size_t bytes = w.expert_cache_bytes()) {
            init_expert_cache(bytes);
            // The host picks cache rows between the router and the experts, so a graph only
            // covers the steps whose experts are all in VRAM already.
            experts_gpu = true;
            for (GpuLayer& L : layers) {
                for (const TensorView* view : expert_tensors(L)) experts_gpu = experts_gpu && view->on_gpu;
            }
            cache_graph = experts_gpu && k_used <= 32 && env_flag_default_on("TINTERO_QWEN4_CACHE_GRAPH");
            experts_gpu = cache_graph;
        }
        if (has_any_ple) {
            init_ple_gather();
            if (ple_file.is_open() && (env_flag("TINTERO_QWEN4_PLE_ROW_CACHE") || ple_read_ahead)) {
                size_t ple_mib = 32u << 20;
                if (size_t parsed = 0; parse_env_mib("TINTERO_QWEN4_PLE_ROW_CACHE_MIB", parsed) && parsed > 0) {
                    ple_mib = parsed;
                }
                ple_rows.init(ple_table.row_bytes, ple_mib);
            }
            ple_on_host = !(ple_table.on_gpu && d_ple_table);
        }
        can_use_graph = all_gpu && experts_gpu && !profile && !env_flag("TINTERO_QWEN4_NO_GRAPH");
        cache_graph = cache_graph && can_use_graph;
        if (cache_graph) {
            const size_t status_bytes = (1 + size_t(n_layers) * kGraphRouteStride) * sizeof(int);
            d_graph_rows.alloc(size_t(n_experts) * sizeof(int));
            d_graph_status.alloc(status_bytes);
            check_cuda(cudaMallocHost(&h_graph_status, status_bytes), "allocate graph status");
        }
        can_use_verify_graph = (has_mtp || has_dflash) && can_use_graph && tensor_cores && attention_splitkv_fits();
        if (can_use_verify_graph) {
            for (int i = 0; i < n_layers; ++i) {
                if (!layers[i].is_recurrent && !attention_mma_fits(layers[i])) {
                    can_use_verify_graph = false;
                    break;
                }
            }
        }
        if (cache.total_rows > 0 && static_cast<int>(layers.size()) <= kMaxDoorbellLayers && k_used <= kMaxTopExperts) {
            d_moe_plan.alloc(sizeof(MoeLayerPlan));
            d_round_seq.alloc(sizeof(uint32_t));
            const size_t round_exp_bytes = layers.size() * kMaxMoePlanSlots * sizeof(int);
            d_round_all_experts.alloc(round_exp_bytes);
            if (cudaMallocHost(&h_round_all_experts, round_exp_bytes) != cudaSuccess) {
                h_round_all_experts = nullptr;
                cudaGetLastError();
            }
            if (cudaMallocHost(&h_ranked_pinned, size_t(kSmallBatch) * shortlist * sizeof(RankedLogit)) != cudaSuccess) {
                h_ranked_pinned = nullptr;
                cudaGetLastError();
            }
            if (cudaMallocHost(&h_draft_id_pinned, sizeof(int)) != cudaSuccess) {
                h_draft_id_pinned = nullptr;
                cudaGetLastError();
            }
            if (cudaMallocHost(&h_draft_pick_pinned, sizeof(DraftPick)) != cudaSuccess) {
                h_draft_pick_pinned = nullptr;
                cudaGetLastError();
            }
            void* hp = nullptr;
            if (h_round_all_experts && cudaHostAlloc(&hp, sizeof(HostDoorbell), cudaHostAllocMapped) == cudaSuccess) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                    h_doorbell = static_cast<HostDoorbell*>(hp);
                    d_doorbell = static_cast<HostDoorbell*>(dp);
                    std::memset(h_doorbell, 0, sizeof(HostDoorbell));
                } else {
                    cudaFreeHost(hp);
                    cudaGetLastError();
                }
            } else {
                cudaGetLastError();
            }
        }
        // A cooperative partial host tier needs the host-driven demotion and DMA fences.
        can_use_cached_verify_graph = all_gpu && split_hit_overlap && !(cache.coop_tier && host_store.active && !host_store.all_in_ram) &&
                                      (cache.total_rows > 0) && use_doorbell_opt && use_verify_graph_opt &&
                                      (h_doorbell != nullptr) && (has_mtp || has_dflash) &&
                                      !profile && !env_flag("TINTERO_QWEN4_NO_GRAPH") &&
                                      tensor_cores && attention_splitkv_fits();
        can_use_slab_verify_graph = all_gpu && zero_copy_slabs_ready && (cache.total_rows > 0) &&
                                    use_verify_graph_opt && (h_round_all_experts != nullptr) &&
                                    !profile && !env_flag("TINTERO_QWEN4_NO_GRAPH") &&
                                    tensor_cores && attention_splitkv_fits();
        if (can_use_cached_verify_graph || can_use_slab_verify_graph) {
            for (int i = 0; i < n_layers; ++i) {
                if (!layers[i].is_recurrent && !attention_mma_fits(layers[i])) {
                    can_use_cached_verify_graph = false;
                    can_use_slab_verify_graph = false;
                    break;
                }
            }
        }
        if (zero_copy_slabs_ready) {
            check_cuda(cudaEventCreateWithFlags(&adapt_done_ev, cudaEventDisableTiming), "create adapt_done_ev");
            check_cuda(cudaMallocHost(&h_slab_updates, size_t(kMaxSlabUpdates) * sizeof(SlabUpdate)), "alloc h_slab_updates");
            d_slab_updates.alloc(size_t(kMaxSlabUpdates) * sizeof(SlabUpdate));
        }

        const int M_init = (elastic_enabled && cache.total_rows > 0) ? kSmallBatch : std::max(prefill_chunk, kSmallBatch);
        const int ch = streams * width;

        if (has_mtp || has_dflash) {
            const int min_mtp_snaps = env_flag_default_on("TINTERO_QWEN4_SUFFIX_SNAPS") ? 3 : mtp_steps;
            verify_snap_slots = has_dflash ? (kSmallBatch - 1) : std::max(mtp_steps, min_mtp_snaps);
            if (has_any_ple) d_ple_prev_first.alloc(size_t(verify_snap_slots) * d_ple_prev.bytes);
            const int ssm_ch_alloc = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
            for (GpuLayer& L : layers) {
                if (L.is_recurrent) {
                    L.d_ssm_state_first.alloc(L.d_ssm_state.bytes);
                    L.d_ssm_verify_qkv.alloc(size_t(verify_snap_slots) * size_t(ssm_ch_alloc) * sizeof(float));
                    L.d_ssm_verify_ba.alloc(size_t(verify_snap_slots) * size_t(2 * ssm_val_heads) * sizeof(float));
                    L.d_conv_state_snaps.alloc(size_t(verify_snap_slots) * L.d_conv_state.bytes);
                }
                if (L.pool_size > 0 && L.id < n_layers) L.d_pool_sum_first.alloc(size_t(verify_snap_slots) * L.d_pool_sum.bytes);
                if (L.has_ple) L.d_ple_hist_snaps.alloc(size_t(verify_snap_slots) * L.d_ple_hist.bytes);
            }
        }
        if (has_mtp) {
            const size_t rows = static_cast<size_t>(std::max(prefill_chunk, kSmallBatch));
            d_last_residual.alloc(rows * ch * sizeof(float));
            d_verify_residual.alloc(size_t(kSmallBatch) * ch * sizeof(float));
            d_mtp_h.alloc(rows * ch * sizeof(float));
            d_mtp_h.zero(stream);
            d_mtp_chain_h.alloc(size_t(ch) * sizeof(float));
            d_mtp_cat.alloc(rows * 2 * ch * sizeof(float));
            d_draft_id.alloc(sizeof(int));
            d_draft_pick.alloc(sizeof(DraftPick));
            if (layers[n_layers].pool_size > 0) {
                d_mtp_pool_sum_save.alloc(layers[n_layers].d_pool_sum.bytes);
            }
        }
        if (has_dflash) {
            const size_t inject_rows = static_cast<size_t>(std::max(prefill_chunk, kSmallBatch));
            const size_t blk_rows = static_cast<size_t>(kSmallBatch);
            const int df_qdim = df_heads * df_head_dim;
            const int df_kvdim = df_kv_heads * df_head_dim;
            const int df_dyn_dim = 2 * df_conv_k * (width / df_conv_g);
            d_df_taps.alloc(inject_rows * size_t(df_n_taps) * width * sizeof(float));
            d_verify_df_taps.alloc(blk_rows * size_t(df_n_taps) * width * sizeof(float));
            d_df_g.alloc(inject_rows * width * sizeof(float));
            d_df_tokens.alloc(blk_rows * sizeof(int));
            d_df_x.alloc(blk_rows * width * sizeof(float));
            d_df_h.alloc(blk_rows * width * sizeof(float));
            d_df_conv_out.alloc(blk_rows * width * sizeof(float));
            d_df_dyn.alloc(blk_rows * df_dyn_dim * sizeof(float));
            d_df_q.alloc(blk_rows * df_qdim * sizeof(float));
            d_df_k.alloc(inject_rows * df_kvdim * sizeof(float));
            d_df_v.alloc(inject_rows * df_kvdim * sizeof(float));
            d_df_attn_out.alloc(blk_rows * df_qdim * sizeof(float));
            d_df_ff_g.alloc(blk_rows * df_ff * sizeof(float));
            d_df_ff_u.alloc(blk_rows * df_ff * sizeof(float));
            d_df_gate.alloc(blk_rows * df_sel_rank * sizeof(float));
            d_df_uniforms.alloc(blk_rows * sizeof(double));
            d_df_steps.alloc(blk_rows * sizeof(dflash2_k::SelectorStepOut));
        }

        int step_cap = 0;
        int max_qsa_pools = 1;
        int max_qsa_top_pools = 1;
        for (const GpuLayer& L : layers) {
            if (L.pool_size > 0) {
                step_cap = std::max(step_cap, ((L.top_pools + 1) * L.pool_size + 15) & ~15);
                max_qsa_pools = std::max(max_qsa_pools, (max_ctx + L.pool_size - 1) / L.pool_size);
                max_qsa_top_pools = std::max(max_qsa_top_pools, L.top_pools);
            }
        }
        d_step_scores.alloc(size_t(attn_heads) * step_cap * sizeof(float));
        d_step_probs.alloc(size_t(attn_heads) * step_cap * sizeof(__half));
        d_step_qg_half.alloc(size_t(attn_heads) * 2 * attn_head_dim * sizeof(__half));
        qsa_gt_stride = std::max(1, max_qsa_top_pools);
        qsa_eq_stride = std::max(1, max_qsa_pools + 2);
        d_qsa_hist.alloc(size_t(kSmallBatch) * 4096 * sizeof(uint32_t));
        d_qsa_hist.zero(stream);
        d_qsa_pivot.alloc(size_t(kSmallBatch) * 4 * sizeof(uint32_t));
        d_qsa_gt_idx.alloc(size_t(kSmallBatch) * qsa_gt_stride * sizeof(int));
        d_qsa_eq_idx.alloc(size_t(kSmallBatch) * qsa_eq_stride * sizeof(int));
        d_qsa_eq_key.alloc(size_t(kSmallBatch) * qsa_eq_stride * sizeof(uint32_t));
        d_step_part_m.alloc(size_t(attn_heads) * kAttnSplitKVMax * sizeof(float));
        d_step_part_l.alloc(size_t(attn_heads) * kAttnSplitKVMax * sizeof(float));
        d_step_part_o.alloc(size_t(attn_heads) * kAttnSplitKVMax * attn_head_dim * sizeof(float));
        if (can_use_verify_graph || can_use_cached_verify_graph || can_use_slab_verify_graph) {
            const int v_max = kSmallBatch;
            verify2_score_stride = max_qsa_pools + 2;
            const int v2_sel_stride = std::max(16, step_cap);
            const size_t v2_slots = size_t(v_max) * attn_heads * size_t(kAttnSplitKVMax);
            d_verify2_pool_scores.alloc(size_t(v_max) * verify2_score_stride * sizeof(float));
            d_verify2_selected.alloc(size_t(v_max) * v2_sel_stride * sizeof(int));
            d_verify2_visible.alloc(size_t(v_max) * sizeof(int));
            d_verify2_use_selected.alloc(size_t(v_max) * sizeof(int));
            d_verify2_part_m.alloc(v2_slots * sizeof(float));
            d_verify2_part_l.alloc(v2_slots * sizeof(float));
            d_verify2_part_o.alloc(v2_slots * attn_head_dim * sizeof(float));
            d_verify2_moe_slot_out.alloc(size_t(v_max) * k_used * width * sizeof(float));
        }

        const int max_small_K = std::max({ch, ssm_val_heads * ssm_dim, attn_heads * attn_head_dim, 2 * width, 256,
                                          has_dflash ? df_ff : 0, has_dflash ? (df_n_taps * width) : 0});
        d_small_q8.alloc(size_t(kSmallBatch) * max_small_K * sizeof(int8_t));
        d_small_ds.alloc(size_t(kSmallBatch) * ((max_small_K + 31) >> 5) * sizeof(__half2));
        d_active_experts.alloc(size_t(n_experts) * sizeof(int));
        d_n_active.alloc(sizeof(int));
        const size_t q8_rows = static_cast<size_t>(std::max(M_init, kSmallBatch));
        if (width % 32 == 0) {
            d_hidden_q8.alloc(q8_rows * width * sizeof(int8_t));
            d_hidden_ds.alloc(q8_rows * (width >> 5) * sizeof(__half2));
        }
        if (ff_dim % 32 == 0) {
            d_moe_mid_q8.alloc(q8_rows * k_used * ff_dim * sizeof(int8_t));
            d_moe_mid_ds.alloc(q8_rows * k_used * (ff_dim >> 5) * sizeof(__half2));
        }

        d_pos.alloc(sizeof(int));
        d_visible.alloc(sizeof(int));
        d_use_selected.alloc(sizeof(int));

        const int pool_scores_cap = (min_pool_size > 0) ? (max_ctx / min_pool_size + 16) : 16;
        d_pool_scores.alloc(size_t(pool_scores_cap) * sizeof(float));
        d_selected_pos.alloc(size_t(max_sel_pos) * sizeof(int));
        d_exp_offsets.alloc(size_t(n_experts + 1) * sizeof(int));
        d_logits.alloc(size_t(kSmallBatch) * vocab * sizeof(float));

        if (cache.total_rows > 0) {
            d_hit_rows.alloc(size_t(kSmallBatch) * k_used * sizeof(int));
            d_moe_down_parts.alloc(size_t(kSmallBatch) * k_used * width * sizeof(float));
            d_row_updates.alloc(size_t(2) * n_experts * sizeof(int2));
        }

        max_idx_k_cap = max_idx_k;
        max_idx_q_cap = max_idx_q;
        alloc_activation_scratch(M_init);

        if (elastic_enabled || kv_mode != KvMode::F16) {
            size_t kv_b = 0;
            for (const GpuLayer& L : layers) {
                if (!L.is_recurrent) {
                    kv_b += L.d_k_cache.mapped + L.d_v_cache.mapped + L.d_k_scales.mapped + L.d_v_scales.mapped;
                }
            }
            std::fprintf(stderr, "tintero: Qwen4 KV cache: %s (%.2f GiB mapped for %d/%d ctx, elastic=%s)\n",
                         kv_mode_name(kv_mode), double(kv_b) / double(size_t(1) << 30),
                         kv_mapped_ctx, max_ctx, elastic_enabled ? "vmm" : "off");
        }

        if (!token_embd.on_gpu) {
            d_emb_stage.alloc(size_t(kSmallBatch) * token_embd.row_bytes);
            std::vector<int> iota(kSmallBatch);
            for (int i = 0; i < kSmallBatch; ++i) iota[i] = i;
            d_iota.alloc(size_t(kSmallBatch) * sizeof(int));
            check_cuda(cudaMemcpy(d_iota.ptr, iota.data(), size_t(kSmallBatch) * sizeof(int), cudaMemcpyHostToDevice), "init d_iota");
            iota_cap = kSmallBatch;
        }
        layer_lora_gen.assign(layers.size(), 0);
        reset();
    }

    int max_idx_k_cap = 256;
    int max_idx_q_cap = 1024;

    struct LoraScratch {
        GpuBuf low, moe;
    };
    struct LayerLoraViews {
        const std::vector<LoraPair>* attn_q = nullptr;
        const std::vector<LoraPair>* attn_k = nullptr;
        const std::vector<LoraPair>* attn_v = nullptr;
        const std::vector<LoraPair>* attn_o = nullptr;
        const std::vector<LoraPair>* ssm_out = nullptr;
        const std::vector<LoraPair>* gate_shexp = nullptr;
        const std::vector<LoraPair>* up_shexp = nullptr;
        const std::vector<LoraPair>* down_shexp = nullptr;
        const std::vector<LoraPair>* gate_up_exps = nullptr;
        const std::vector<LoraPair>* gate_exps = nullptr;
        const std::vector<LoraPair>* up_exps = nullptr;
        const std::vector<LoraPair>* down_exps = nullptr;
        bool has_shexp_lora = false;
        bool has_expert_lora = false;
    };
    struct LoraBinding {
        LoraScratch scratch;
        int dense_rank = 0;
        int expert_rank = 0;
        int scratch_rows = 0;
        std::vector<LayerLoraViews> per_layer;
    };
    std::map<uint64_t, LoraBinding> live_lora_bindings;
    std::vector<uint64_t> layer_lora_gen;
    LoraBinding* active_lora_binding = nullptr;
    LoraScratch* active_lora_scratch = nullptr;
    uint64_t active_lora_generation = 0;
    bool layers_lora_mixed = false;
    bool multi_session = false;

    void ensure_lora_scratch(LoraBinding* binding, int M) {
        if (!binding || M <= binding->scratch_rows) return;
        const size_t rows = static_cast<size_t>(M);
        binding->scratch.low.alloc(rows * std::max(size_t(binding->dense_rank), size_t(binding->expert_rank) * k_used) * sizeof(float));
        if (binding->expert_rank) {
            binding->scratch.moe.alloc(rows * k_used * std::max(2 * ff_dim, width) * sizeof(float));
        }
        binding->scratch_rows = M;
    }

    void bind_layer_lora(GpuLayer& L, uint64_t generation, LoraBinding* binding) {
        active_lora_binding = binding;
        active_lora_scratch = binding ? &binding->scratch : nullptr;
        if (layer_lora_gen[L.id] == generation) return;
        const LayerLoraViews empty{};
        const LayerLoraViews& v = binding ? binding->per_layer[L.id] : empty;
        L.attn_q.lora = v.attn_q;
        L.attn_k.lora = v.attn_k;
        L.attn_v.lora = v.attn_v;
        L.attn_o.lora = v.attn_o;
        L.ssm_out.lora = v.ssm_out;
        L.gate_shexp.lora = v.gate_shexp;
        L.up_shexp.lora = v.up_shexp;
        L.down_shexp.lora = v.down_shexp;
        L.gate_up_exps.lora = v.gate_up_exps;
        L.gate_exps.lora = v.gate_exps;
        L.up_exps.lora = v.up_exps;
        L.down_exps.lora = v.down_exps;
        layer_lora_gen[L.id] = generation;
    }

    void load_lora(uint64_t generation, const std::string& spec) {
        if (elastic_enabled && cache.total_rows > 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t want_free = std::max(vram_headroom, size_t(512) << 20);
                if (free_b < want_free) shrink_vram_pools(want_free - free_b);
            }
        }
        try {
            weights.load_lora(generation, spec);
        } catch (...) {
            cudaGetLastError();
            throw;
        }
        try {
            const auto [dense, expert] = weights.lora_ranks(generation);
            LoraBinding binding;
            binding.dense_rank = dense;
            binding.expert_rank = expert;
            const int rows = std::max({prefill_chunk, kSmallBatch, decode_scratch_rows()});
            ensure_lora_scratch(&binding, rows);
            size_t free = 0, total = 0;
            check_cuda(cudaMemGetInfo(&free, &total), "query LoRA memory");
            if (free < std::min(vram_headroom / 2, size_t(256) << 20))
                throw std::runtime_error("Qwen4 GPU: LoRA would consume working VRAM headroom");

            binding.per_layer.resize(layers.size());
            weights.select_lora(generation);
            try {
                for (const auto& layer : layers) {
                    LayerLoraViews& v = binding.per_layer[layer.id];
                    const std::string prefix = "blk." + std::to_string(layer.id) + ".";
                    const auto grab = [&](const TensorView& view, const char* target) -> const std::vector<LoraPair>* {
                        return view.host ? weights.view(prefix + target).lora : nullptr;
                    };
                    v.attn_q = grab(layer.attn_q, "attn_q.weight");
                    v.attn_k = grab(layer.attn_k, "attn_k.weight");
                    v.attn_v = grab(layer.attn_v, "attn_v.weight");
                    v.attn_o = grab(layer.attn_o, "attn_output.weight");
                    v.ssm_out = grab(layer.ssm_out, "ssm_out.weight");
                    v.gate_shexp = grab(layer.gate_shexp, "ffn_gate_shexp.weight");
                    v.up_shexp = grab(layer.up_shexp, "ffn_up_shexp.weight");
                    v.down_shexp = grab(layer.down_shexp, "ffn_down_shexp.weight");
                    v.gate_up_exps = grab(layer.gate_up_exps, "ffn_gate_up_exps.weight");
                    v.gate_exps = grab(layer.gate_exps, "ffn_gate_exps.weight");
                    v.up_exps = grab(layer.up_exps, "ffn_up_exps.weight");
                    v.down_exps = grab(layer.down_exps, "ffn_down_exps.weight");
                    v.has_shexp_lora = v.gate_shexp || v.up_shexp || v.down_shexp;
                    v.has_expert_lora = v.gate_up_exps || v.gate_exps || v.up_exps || v.down_exps;
                }
            } catch (...) {
                weights.select_lora(active_lora_generation);
                throw;
            }
            weights.select_lora(active_lora_generation);
            live_lora_bindings.emplace(generation, std::move(binding));
            std::fprintf(stderr, "qwen4 LoRA %llu loaded: %zu device bytes free\n",
                         static_cast<unsigned long long>(generation), free);
        } catch (...) {
            weights.unload_lora(generation);
            cudaGetLastError();
            throw;
        }
    }

    void select_lora(uint64_t generation) {
        if (!layers_lora_mixed && generation == active_lora_generation) return;
        LoraBinding* binding = generation ? &live_lora_bindings.at(generation) : nullptr;
        if (sequences.size() <= 1) {
            check_cuda(cudaStreamSynchronize(stream), "switch LoRA");
            // Captured graphs contain both factor and scratch addresses.
            destroy_graphs();
        }
        weights.select_lora(generation);
        for (auto& layer : layers) bind_layer_lora(layer, generation, binding);
        active_lora_binding = binding;
        active_lora_scratch = binding ? &binding->scratch : nullptr;
        active_lora_generation = generation;
        layers_lora_mixed = false;
        if (!multi_session) {
            for (auto& state : prefix_states) state.position = -1;
        }
    }

    void unload_lora(uint64_t generation) {
        check_cuda(cudaStreamSynchronize(stream), "unload LoRA");
        size_t before = 0, after = 0, total = 0;
        if (cudaMemGetInfo(&before, &total) != cudaSuccess) before = 0;
        if (active_lora_generation == generation) {
            select_lora(0);
        } else {
            for (auto& layer : layers) {
                if (layer_lora_gen[layer.id] == generation) bind_layer_lora(layer, 0, nullptr);
            }
            if (active_lora_binding && active_lora_generation == 0) {
                active_lora_binding = nullptr;
                active_lora_scratch = nullptr;
            }
        }
        size_t bytes = 0;
        if (const auto it = live_lora_bindings.find(generation); it != live_lora_bindings.end()) {
            bytes = it->second.scratch.low.bytes + it->second.scratch.moe.bytes;
            if (active_lora_binding == &it->second) {
                active_lora_binding = nullptr;
                active_lora_scratch = nullptr;
            }
            live_lora_bindings.erase(it);
        }
        bytes += weights.unload_lora(generation);
        if (cudaMemGetInfo(&after, &total) != cudaSuccess) after = 0;
        std::fprintf(stderr, "qwen4 LoRA %llu unloaded: %zu allocation bytes released, %zu -> %zu device bytes free\n",
                     static_cast<unsigned long long>(generation), bytes, before, after);
    }

    size_t lora_low_cols() const {
        return std::max(size_t(dense_lora_rank), size_t(expert_lora_rank) * k_used);
    }

    size_t lora_moe_cols() const {
        return expert_lora_rank ? size_t(k_used) * std::max(2 * ff_dim, width) : 0;
    }

    size_t lora_scratch_bytes(int M) const {
        return size_t(M) * (lora_low_cols() + lora_moe_cols()) * sizeof(float);
    }

    void alloc_activation_scratch(int M) {
        if (M <= alloc_scratch_M) return;
        const int ch = streams * width;
        const int ssm_ch = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
        const int ssm_vw = ssm_val_heads * ssm_dim;

        d_tokens.alloc(size_t(M) * sizeof(int));
        d_residual.alloc(size_t(M) * ch * sizeof(float));
        d_norm.alloc(size_t(M) * ch * sizeof(float));
        d_down_out.alloc(size_t(M) * (rank + streams) * sizeof(float));
        d_low.alloc(size_t(M) * rank * sizeof(float));
        d_scatter.alloc(size_t(M) * streams * sizeof(float));
        d_gate.alloc(size_t(M) * ch * sizeof(float));
        d_hidden.alloc(size_t(M) * width * sizeof(float));
        d_block_out.alloc(size_t(M) * width * sizeof(float));

        d_qkv_gate.alloc(size_t(M) * (ssm_ch + ssm_vw) * sizeof(float));
        d_qkv.alloc(size_t(M) * ssm_ch * sizeof(float));
        d_z.alloc(size_t(M) * ssm_vw * sizeof(float));
        d_ba.alloc(size_t(M) * 2 * ssm_val_heads * sizeof(float));
        d_beta.alloc(size_t(M) * ssm_val_heads * sizeof(float));
        d_alpha.alloc(size_t(M) * ssm_val_heads * sizeof(float));
        d_ssm_in.alloc(size_t(M) * ssm_vw * sizeof(float));

        d_qg.alloc(size_t(M) * 2 * attn_heads * attn_head_dim * sizeof(float));
        d_k.alloc(size_t(M) * attn_kv_heads * attn_head_dim * sizeof(float));
        d_v.alloc(size_t(M) * attn_kv_heads * attn_head_dim * sizeof(float));
        d_attn_in.alloc(size_t(M) * attn_heads * attn_head_dim * sizeof(float));
        d_idx_k.alloc(size_t(M) * max_idx_k_cap * sizeof(float));
        d_idx_q.alloc(size_t(M) * max_idx_q_cap * sizeof(float));

        if (has_any_ple) {
            d_ple_indices.alloc(size_t(M) * ple_n_heads * sizeof(int64_t));
            d_ple_emb.alloc(size_t(M) * width * sizeof(float));
            d_ple_key.alloc(size_t(M) * ch * sizeof(float));
            d_ple_val.alloc(size_t(M) * width * sizeof(float));
        }

        d_router_logits.alloc(size_t(M) * n_experts * sizeof(float));
        d_exp_ids.alloc(size_t(M) * k_used * sizeof(int));
        d_exp_w.alloc(size_t(M) * k_used * sizeof(float));
        d_moe_mid.alloc(size_t(M) * k_used * ff_dim * sizeof(float));
        d_lora_low.alloc(size_t(M) * lora_low_cols() * sizeof(float));
        d_lora_moe.alloc(size_t(M) * lora_moe_cols() * sizeof(float));
        d_bucket_tok.alloc(size_t(M) * k_used * sizeof(int));
        d_bucket_w.alloc(size_t(M) * k_used * sizeof(float));
        d_bucket_pos.alloc(size_t(M) * k_used * sizeof(int));
        d_shexp_g.alloc(size_t(M) * sh_ff_dim * sizeof(float));
        d_shexp_u.alloc(size_t(M) * sh_ff_dim * sizeof(float));
        d_shexp_logit.alloc(size_t(M) * sizeof(float));
        d_shexp_out.alloc(size_t(M) * width * sizeof(float));
        if (M != alloc_scratch_M) destroy_graphs();
        alloc_scratch_M = M;
    }

    void release_prefill_scratch() {
        destroy_graphs();
        d_win_res.free();
        d_win_tokens.free();
        d_win_hidden_q8.free();
        d_win_hidden_ds.free();
        d_win_hidden_half.free();
        d_win_scatter.free();
        d_win_exp_ids.free();
        d_win_exp_w.free();
        d_win_shexp_out.free();
        d_win_shexp_logit.free();
        d_win_block_out.free();
        d_win_bucket_tok.free();
        d_win_bucket_w.free();
        d_win_bucket_pos.free();
        win_f16_cache.free_all();
        d_wy_W.free();
        d_wy_U.free();
        d_wy_Qs.free();
        d_wy_Ks.free();
        d_wy_M.free();
        d_wy_g_end.free();
        d_qsa_raw_dots.free();
        d_chunk_pool_scores.free();
        d_chunk_selected.free();
        d_chunk_visible.free();
        d_chunk_use_selected.free();
        d_chunk_part_m.free();
        d_chunk_part_l.free();
        d_chunk_part_o.free();
        d_attn_scores.free();
        d_attn_probs.free();
        d_qg_half.free();
        d_moe_mid_half.free();
        d_moe_slot_out.free();
        d_hidden_half.free();
        d_hidden_q8.free();
        d_hidden_ds.free();
        d_moe_mid_q8.free();
        d_moe_mid_ds.free();
        if (width % 32 == 0) {
            d_hidden_q8.alloc(size_t(kSmallBatch) * width * sizeof(int8_t));
            d_hidden_ds.alloc(size_t(kSmallBatch) * (width >> 5) * sizeof(__half2));
        }
        if (ff_dim % 32 == 0) {
            d_moe_mid_q8.alloc(size_t(kSmallBatch) * k_used * ff_dim * sizeof(int8_t));
            d_moe_mid_ds.alloc(size_t(kSmallBatch) * k_used * (ff_dim >> 5) * sizeof(__half2));
        }
        d_linear_half.free();
        d_hidden_f16.free();
        d_hidden_bf16.free();
        d_ple_norm_buf.free();
        d_ple_gates.free();
        d_dequant_ws.free();
        d_dense_stage.free();
        if (!token_embd.on_gpu && d_emb_stage.bytes > size_t(kSmallBatch) * token_embd.row_bytes) {
            d_emb_stage.free();
            d_emb_stage.alloc(size_t(kSmallBatch) * token_embd.row_bytes);
        }
    }

    void shrink_activation_scratch(int M) {
        if (alloc_scratch_M <= M) return;
        destroy_graphs();
        d_tokens.free();
        d_residual.free();
        d_norm.free();
        d_down_out.free();
        d_low.free();
        d_scatter.free();
        d_gate.free();
        d_hidden.free();
        d_block_out.free();
        d_qkv_gate.free();
        d_qkv.free();
        d_z.free();
        d_ba.free();
        d_beta.free();
        d_alpha.free();
        d_ssm_in.free();
        d_qg.free();
        d_k.free();
        d_v.free();
        d_attn_in.free();
        d_idx_k.free();
        d_idx_q.free();
        d_ple_indices.free();
        d_ple_emb.free();
        d_ple_key.free();
        d_ple_val.free();
        d_router_logits.free();
        d_exp_ids.free();
        d_exp_w.free();
        d_moe_mid.free();
        d_lora_low.free();
        d_lora_moe.free();
        d_bucket_tok.free();
        d_bucket_w.free();
        d_bucket_pos.free();
        d_shexp_g.free();
        d_shexp_u.free();
        d_shexp_logit.free();
        d_shexp_out.free();
        alloc_scratch_M = 0;
        alloc_activation_scratch(M);
    }

    void enter_prefill_mode(int W, int M) {
        if (M <= kSmallBatch) return;
        const size_t need_win = (W > prefill_chunk && !has_dflash)
            ? (size_t(W) * size_t(streams) * size_t(width) * sizeof(float) + (size_t(384) << 20)) : 0;
        const size_t need_act = (alloc_scratch_M < M)
            ? size_t(M) * (size_t(380) << 10) + lora_scratch_bytes(M) : 0;
        const size_t need_extra = need_win + need_act + size_t(M) * (size_t(520) << 10) + (size_t(256) << 20);
        if (elastic_enabled && cache.total_rows > 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t min_free = std::min(vram_headroom / 2, size_t(256) << 20);
                if (free_b < need_extra + min_free) {
                    shrink_vram_pools((need_extra + min_free) - free_b);
                }
            }
        }
        alloc_activation_scratch(M);
        in_prefill_mode = true;
    }

    int decode_scratch_rows() const {
        if (sequences.size() > 1 && (has_mtp || has_dflash)) {
            const int per_slot = has_dflash ? (df_max_n + 1) : std::max(mtp_steps + 1, 4);
            return std::max(kSmallBatch, static_cast<int>(sequences.size()) * per_slot);
        }
        return kSmallBatch;
    }

    void enter_decode_mode() {
        if (!in_prefill_mode) return;
        in_prefill_mode = false;
        if (!elastic_enabled || cache.total_rows == 0) {
            if (!win_offs_records.empty()) {
                check_cuda(cudaStreamSynchronize(stream), "sync win_offs");
                flush_win_offs_to_prefill_freq();
            }
            if (zero_copy_slabs_ready) sync_d_row_of_full();
            return;
        }
        check_cuda(cudaStreamSynchronize(stream), "sync before decode mode");
        flush_win_offs_to_prefill_freq();
        release_prefill_scratch();
        shrink_activation_scratch(decode_scratch_rows());
        grow_vram_pools();
        if (zero_copy_slabs_ready) {
            fill_free_vram_rows_from_host();
            sync_d_row_of_full();
        } else {
            warm_vram_cache_for_decode(/*allow_replace_cold=*/true);
        }
    }

    size_t kv_short_bytes(int target_ctx) const {
        const size_t kv_b = kv_data_bytes_per_layer(target_ctx);
        const size_t sc_b = kv_scale_bytes_per_layer(target_ctx);
        size_t need = 0;
        for (const GpuLayer& L : layers) {
            if (L.is_recurrent) continue;
            need += L.d_k_cache.short_of(kv_b) + L.d_v_cache.short_of(kv_b);
            if (sc_b > 0) need += L.d_k_scales.short_of(sc_b) + L.d_v_scales.short_of(sc_b);
            if (L.pool_size > 0) {
                const int pools = (target_ctx + L.pool_size - 1) / L.pool_size;
                need += L.d_pooled_keys.short_of(size_t(pools) * L.index_dim * sizeof(__half));
            }
        }
        return need;
    }

    bool map_kv_for_ctx(int target_ctx) {
        const size_t kv_b = kv_data_bytes_per_layer(target_ctx);
        const size_t sc_b = kv_scale_bytes_per_layer(target_ctx);
        for (GpuLayer& L : layers) {
            if (L.is_recurrent) continue;
            if (!L.d_k_cache.ensure_mapped(kv_b) || !L.d_v_cache.ensure_mapped(kv_b)) return false;
            if (sc_b > 0 && (!L.d_k_scales.ensure_mapped(sc_b) || !L.d_v_scales.ensure_mapped(sc_b))) return false;
            if (L.pool_size > 0) {
                const int pools = (target_ctx + L.pool_size - 1) / L.pool_size;
                if (!L.d_pooled_keys.ensure_mapped(size_t(pools) * L.index_dim * sizeof(__half))) return false;
            }
        }
        return true;
    }

    void ensure_kv_capacity(int needed_ctx) {
        if (!elastic_enabled || needed_ctx <= kv_mapped_ctx) return;
        const int grow_step = (max_ctx <= 4096)
            ? std::max(64, kv_mapped_ctx)
            : (cache.coop_tier ? std::clamp(kv_mapped_ctx / 8, 4096, 8192) : std::max(4096, kv_mapped_ctx / 2));
        const int target_ctx = std::min(max_ctx, std::max(needed_ctx, kv_mapped_ctx + grow_step));
        const size_t need = kv_short_bytes(target_ctx);
        if (need > 0 && cache.total_rows > 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t min_free = std::min(vram_headroom / 2, size_t(256) << 20);
                if (free_b < need + min_free) {
                    shrink_vram_pools((need + min_free) - free_b);
                }
            }
        }
        if (!map_kv_for_ctx(target_ctx)) {
            if (cache.total_rows > 0) {
                shrink_vram_pools(need + (size_t(64) << 20));
            }
            if (!map_kv_for_ctx(target_ctx)) {
                throw std::runtime_error("Qwen4 GPU: out of VRAM growing elastic KV cache");
            }
        }
        kv_mapped_ctx = target_ctx;
    }

    void shrink_kv_to_floor() {
        if (!elastic_enabled || kv_mapped_ctx <= kv_floor_ctx) return;
        int min_ctx = kv_floor_ctx;
        for (const auto& ps : prefix_states) {
            if (ps.position > min_ctx) min_ctx = ps.position;
        }
        if (min_ctx >= kv_mapped_ctx) return;
        check_cuda(cudaStreamSynchronize(stream), "sync before elastic KV shrink");
        const size_t kv_b = kv_data_bytes_per_layer(min_ctx);
        const size_t sc_b = kv_scale_bytes_per_layer(min_ctx);
        for (GpuLayer& L : layers) {
            if (L.is_recurrent) continue;
            L.d_k_cache.resize(kv_b);
            L.d_v_cache.resize(kv_b);
            if (sc_b > 0) {
                L.d_k_scales.resize(sc_b);
                L.d_v_scales.resize(sc_b);
            }
            if (L.pool_size > 0) {
                const int pools = (min_ctx + L.pool_size - 1) / L.pool_size;
                L.d_pooled_keys.resize(size_t(pools) * L.index_dim * sizeof(__half));
            }
        }
        kv_mapped_ctx = min_ctx;
        if (cache.total_rows > 0) grow_vram_pools();
    }

    void destroy_graphs() {
        for (int mode = 0; mode < 2; ++mode) {
            if (decode_graph[mode]) cudaGraphExecDestroy(std::exchange(decode_graph[mode], nullptr));
            if (slab_decode_graph[mode]) cudaGraphExecDestroy(std::exchange(slab_decode_graph[mode], nullptr));
            for (auto& exec : doorbell_verify_graph[mode]) {
                if (exec) cudaGraphExecDestroy(std::exchange(exec, nullptr));
            }
            for (auto& exec : slab_verify_graph[mode]) {
                if (exec) cudaGraphExecDestroy(std::exchange(exec, nullptr));
            }
            for (auto& exec : verify_graph[mode]) {
                if (exec) cudaGraphExecDestroy(std::exchange(exec, nullptr));
            }
        }
        for (auto& exec : mtp_graph_exec) {
            if (exec) cudaGraphExecDestroy(std::exchange(exec, nullptr));
        }
        for (auto& g : mtp_warm_gen) g = 0;
    }

    ~Impl() {
        save_expert_profile();
        report_profile();
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (qsa_stream) cudaStreamSynchronize(qsa_stream);
        if (stream) cudaStreamSynchronize(stream);
        host_store.release();
        ple_io.stop();
        ple_file.close();
        if (h_ple_idx) cudaFreeHost(h_ple_idx);
        if (h_ple_emb) cudaFreeHost(h_ple_emb);
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_route_ids) cudaFreeHost(h_route_ids);
        if (h_route_w) cudaFreeHost(h_route_w);
        if (h_row_updates) cudaFreeHost(h_row_updates);
        if (h_graph_status) cudaFreeHost(h_graph_status);
        if (h_round_all_experts) cudaFreeHost(h_round_all_experts);
        if (h_ranked_pinned) cudaFreeHost(h_ranked_pinned);
        if (h_draft_id_pinned) cudaFreeHost(h_draft_id_pinned);
        if (h_draft_pick_pinned) cudaFreeHost(h_draft_pick_pinned);
        if (h_doorbell) cudaFreeHost(h_doorbell);
        if (h_slab_updates) cudaFreeHost(h_slab_updates);
        if (h_win_offs_pinned) cudaFreeHost(h_win_offs_pinned);
        if (adapt_done_ev) cudaEventDestroy(adapt_done_ev);
        for (int i = 0; i < kFenceSlots; ++i) {
            if (dma_fences[i]) cudaEventDestroy(dma_fences[i]);
        }
        if (route_ready_ev) cudaEventDestroy(route_ready_ev);
        if (route_d2h_ev) cudaEventDestroy(route_d2h_ev);
        if (upload_done_ev) cudaEventDestroy(upload_done_ev);
        if (moe_done_ev) cudaEventDestroy(moe_done_ev);
        if (qsa_fork_ev) cudaEventDestroy(qsa_fork_ev);
        if (qsa_join_ev) cudaEventDestroy(qsa_join_ev);
        destroy_graphs();
        if (cublas) cublasDestroy(cublas);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (qsa_stream) cudaStreamDestroy(qsa_stream);
        if (stream) cudaStreamDestroy(stream);
    }

    // A checkpoint of a prompt. KV rows and finished index pools below `position` are only
    // ever appended to, so the checkpoint holds the rest of what a later token overwrites.
    struct PrefixState {
        GpuBuf data;
        int position = -1;
    };
    PrefixState prefix_states[2];

    struct Sequence {
        std::vector<GpuLayer> state;
        GpuBuf ple_prev, ple_prev_first, image_positions;
        GpuBuf mtp_h, verify_residual;
        std::vector<int> mtp_backlog;
        std::vector<GpuBuf> df_k_rings, df_v_rings;
        GpuBuf verify_df_taps;
        int df_ctx_len = 0;
        int verify_start = 0, verify_count = 0;
        std::vector<int> verify_tokens;
        bool verify_from_batch = false;
        VisionPrompt image;
        PrefixState checkpoints[2];
        int position = 0;
        int mapped_ctx = 0;
    };
    std::vector<Sequence> sequences;
    int selected_slot = 0;
    GpuBuf batch_residual, batch_hidden, batch_scatter, batch_tokens;

    template<class Visit>
    static void sequence_buffers(GpuLayer& live, GpuLayer& slot, Visit visit) {
        visit(live.d_conv_state, slot.d_conv_state);
        visit(live.d_conv_state_snaps, slot.d_conv_state_snaps);
        visit(live.d_ssm_state, slot.d_ssm_state);
        visit(live.d_ssm_state_first, slot.d_ssm_state_first);
        visit(live.d_ple_hist, slot.d_ple_hist);
        visit(live.d_ple_hist_snaps, slot.d_ple_hist_snaps);
        visit(live.d_pool_sum, slot.d_pool_sum);
        visit(live.d_pool_sum_first, slot.d_pool_sum_first);
        visit(live.d_k_cache, slot.d_k_cache);
        visit(live.d_v_cache, slot.d_v_cache);
        visit(live.d_k_scales, slot.d_k_scales);
        visit(live.d_v_scales, slot.d_v_scales);
        visit(live.d_pooled_keys, slot.d_pooled_keys);
    }

    void select_slot(int slot) {
        if (slot == selected_slot) return;
        auto swap_state = [&](Sequence& seq) {
            for (size_t i = 0; i < layers.size(); ++i)
                sequence_buffers(layers[i], seq.state[i], [](auto& a, auto& b) { std::swap(a, b); });
            std::swap(d_ple_prev, seq.ple_prev);
            std::swap(d_ple_prev_first, seq.ple_prev_first);
            std::swap(d_mtp_h, seq.mtp_h);
            std::swap(d_verify_residual, seq.verify_residual);
            std::swap(mtp_backlog, seq.mtp_backlog);
            if (has_dflash) {
                for (int il = 0; il < df_n_layers; ++il) {
                    std::swap(df_layers[il].d_k_ring, seq.df_k_rings[il]);
                    std::swap(df_layers[il].d_v_ring, seq.df_v_rings[il]);
                }
                std::swap(d_verify_df_taps, seq.verify_df_taps);
                std::swap(df_ctx_len, seq.df_ctx_len);
            }
            std::swap(verify_start, seq.verify_start);
            std::swap(verify_count, seq.verify_count);
            std::swap(verify_tokens, seq.verify_tokens);
            std::swap(verify_from_batch, seq.verify_from_batch);
            std::swap(d_image_positions, seq.image_positions);
            std::swap(image_prompt, seq.image);
            std::swap(prefix_states, seq.checkpoints);
            std::swap(pos, seq.position);
            std::swap(kv_mapped_ctx, seq.mapped_ctx);
        };
        swap_state(sequences[selected_slot]);
        swap_state(sequences[slot]);
        selected_slot = slot;
        d_pos_dirty = true;
    }

    int configure_slots(int requested) {
        multi_session = true;
        if (requested <= 1) return 1;
        requested = std::min(requested, kSmallBatch);
        size_t device_free = 0, total = 0;
        check_cuda(cudaMemGetInfo(&device_free, &total), "batch VRAM budget");
        const size_t checkpoint_bytes = 2 * prefix_state_bytes();
        const size_t spec_extra_reserve = (has_mtp || has_dflash) ? (size_t(32) << 20) : 0;
        const size_t reserve = vram_headroom + kv_short_bytes(max_ctx) + checkpoint_bytes + spec_extra_reserve;
        size_t sequence_bytes = d_ple_prev.bytes + d_ple_prev_first.bytes + checkpoint_bytes;
        if (has_mtp) sequence_bytes += d_mtp_h.bytes + d_verify_residual.bytes;
        if (has_dflash) {
            sequence_bytes += d_verify_df_taps.bytes;
            for (const DFlashLayer& DL : df_layers) {
                sequence_bytes += DL.d_k_ring.bytes + DL.d_v_ring.bytes;
            }
        }
        for (GpuLayer& L : layers) {
            sequence_buffers(L, L, [&](auto& a, auto&) {
                using Buffer = std::remove_reference_t<decltype(a)>;
                if constexpr (std::is_same_v<Buffer, GpuBuf>) sequence_bytes += a.bytes;
                else sequence_bytes += a.reserved;
            });
        }
        const size_t budget = device_free + shrinkable_pool_bytes();
        const size_t spare = budget > reserve ? budget - reserve : 0;
        const int admitted = 1 + static_cast<int>(std::min<size_t>(requested - 1, spare / sequence_bytes));
        if (admitted < requested) {
            std::fprintf(stderr,
                         "qwen4: VRAM admits %d of %d active contexts (%zu MiB per additional slot, %zu MiB available)\n",
                         admitted, requested, sequence_bytes >> 20, spare >> 20);
        }
        if (admitted == 1) return 1;
        const size_t required = size_t(admitted - 1) * sequence_bytes + reserve;
        if (required > device_free) shrink_vram_pools(required - device_free);
        sequences.reserve(admitted);
        sequences.emplace_back();
        sequences[0].state.resize(layers.size());
        if (has_dflash) {
            sequences[0].df_k_rings.resize(df_n_layers);
            sequences[0].df_v_rings.resize(df_n_layers);
        }
        for (int slot = 1; slot < admitted; ++slot) {
            try {
                Sequence seq;
                seq.state.resize(layers.size());
                seq.ple_prev.alloc(d_ple_prev.bytes);
                if (d_ple_prev_first.bytes) seq.ple_prev_first.alloc(d_ple_prev_first.bytes);
                if (has_mtp) {
                    seq.mtp_h.alloc(d_mtp_h.bytes);
                    seq.mtp_h.zero(stream);
                    seq.verify_residual.alloc(d_verify_residual.bytes);
                }
                if (has_dflash) {
                    seq.df_k_rings.resize(df_n_layers);
                    seq.df_v_rings.resize(df_n_layers);
                    for (int il = 0; il < df_n_layers; ++il) {
                        seq.df_k_rings[il].alloc(df_layers[il].d_k_ring.bytes);
                        seq.df_v_rings[il].alloc(df_layers[il].d_v_ring.bytes);
                    }
                    seq.verify_df_taps.alloc(d_verify_df_taps.bytes);
                }
                seq.mapped_ctx = max_ctx;
                for (size_t i = 0; i < layers.size(); ++i) {
                    sequence_buffers(layers[i], seq.state[i], [&](auto& a, auto& b) {
                        using Buffer = std::remove_reference_t<decltype(a)>;
                        if constexpr (std::is_same_v<Buffer, GpuBuf>) b.alloc(a.bytes);
                        else b.alloc_static(a.reserved);
                    });
                }
                sequences.push_back(std::move(seq));
            } catch (const std::runtime_error& e) {
                std::fprintf(stderr, "qwen4: limiting active slots after allocation failure: %s\n", e.what());
                break;
            }
        }
        // Single-sequence CUDA graphs embed pointers to the currently selected sequence.
        if (sequences.size() > 1) {
            can_use_graph = false;
            can_use_verify_graph = false;
            can_use_cached_verify_graph = false;
            can_use_slab_verify_graph = false;
            destroy_graphs();
        }
        return static_cast<int>(sequences.size());
    }

    template<class Visit>
    void visit_prefix_kv(int length, Visit visit) const {
        for (const GpuLayer& L : layers) {
            if (L.is_recurrent) continue;
            const size_t rows = kv_data_bytes_per_layer(length);
            const size_t scales = kv_scale_bytes_per_layer(length);
            visit(L.d_k_cache.ptr, rows);
            visit(L.d_v_cache.ptr, rows);
            visit(L.d_k_scales.ptr, scales);
            visit(L.d_v_scales.ptr, scales);
            if (L.pool_size > 0) {
                const size_t pools = size_t(length / L.pool_size);
                visit(L.d_pooled_keys.ptr, pools * L.index_dim * sizeof(__half));
            }
        }
    }

    size_t parked_prefix_bytes() const {
        const int length = prefix_states[0].position;
        if (length <= 0) return 0;
        size_t bytes = 2 * sizeof(int);
        for (const auto& state : prefix_states)
            if (state.position >= 0) bytes += state.data.bytes;
        visit_prefix_kv(length, [&](void*, size_t n) { bytes += n; });
        return bytes;
    }

    std::vector<uint8_t> park_prefix() {
        std::vector<uint8_t> packed(parked_prefix_bytes());
        if (packed.empty()) return packed;
        auto* at = packed.data();
        for (const auto& state : prefix_states) {
            std::memcpy(at, &state.position, sizeof(int));
            at += sizeof(int);
        }
        auto download = [&](void* device, size_t n) {
            if (!n) return;
            check_cuda(cudaMemcpyAsync(at, device, n, cudaMemcpyDeviceToHost, stream), "park Qwen4 prefix");
            at += n;
        };
        for (const auto& state : prefix_states)
            if (state.position >= 0) download(state.data.ptr, state.data.bytes);
        visit_prefix_kv(prefix_states[0].position, download);
        check_cuda(cudaStreamSynchronize(stream), "sync parked Qwen4 prefix");
        forget_prefix();
        return packed;
    }

    void unpark_prefix(const std::vector<uint8_t>& packed) {
        const auto* at = packed.data();
        const auto* end = at + packed.size();
        if (packed.size() < 2 * sizeof(int)) throw std::logic_error("invalid parked prefix");
        int positions[2];
        std::memcpy(positions, at, sizeof(positions));
        at += sizeof(positions);
        forget_prefix();
        ensure_kv_capacity(positions[0]);
        auto upload = [&](void* device, size_t n) {
            if (!n) return;
            if (n > size_t(end - at)) throw std::logic_error("truncated parked prefix");
            check_cuda(cudaMemcpyAsync(device, at, n, cudaMemcpyHostToDevice, stream), "restore parked Qwen4 prefix");
            at += n;
        };
        for (int i = 0; i < 2; ++i) {
            if (positions[i] < 0) continue;
            prefix_states[i].data.alloc(prefix_state_bytes());
            upload(prefix_states[i].data.ptr, prefix_states[i].data.bytes);
        }
        visit_prefix_kv(positions[0], upload);
        check_cuda(cudaStreamSynchronize(stream), "sync restored Qwen4 prefix");
        for (int i = 0; i < 2; ++i) prefix_states[i].position = positions[i];
    }

    void forget_prefix() {
        for (auto& state : prefix_states) {
            state.position = -1;
            state.data.free();
        }
    }

    void set_ablate(bool enabled) {
        if (enabled && !d_ablate_directions.ptr)
            throw std::invalid_argument("Qwen4 ablate: no block direction loaded");
        if (enabled == ablate) return;
        ablate = enabled;
        for (auto& state : prefix_states) state.position = -1;
    }

    template <class Visit>
    void prefix_buffers(Visit visit) {
        visit(d_ple_prev.ptr, d_ple_prev.bytes);
        // Row 0 is the residual of the last token read, where the next MTP pass starts.
        if (has_mtp) visit(d_mtp_h.ptr, size_t(streams) * width * sizeof(float));
        for (GpuLayer& L : layers) {
            for (GpuBuf* buf : {&L.d_ple_hist, &L.d_conv_state, &L.d_ssm_state, &L.d_pool_sum})
                visit(buf->ptr, buf->bytes);
        }
        if (has_dflash) {
            for (DFlashLayer& DL : df_layers) {
                visit(DL.d_k_ring.ptr, DL.d_k_ring.bytes);
                visit(DL.d_v_ring.ptr, DL.d_v_ring.bytes);
            }
        }
    }

    size_t prefix_state_bytes() {
        size_t bytes = 0;
        prefix_buffers([&](void*, size_t n) { bytes += n; });
        return bytes;
    }

    void copy_prefix(GpuBuf& saved, bool save) {
        size_t offset = 0;
        prefix_buffers([&](void* live, size_t bytes) {
            if (!bytes) return;
            void* kept = saved.as<uint8_t>() + offset;
            check_cuda(cudaMemcpyAsync(save ? kept : live, save ? live : kept, bytes,
                                       cudaMemcpyDeviceToDevice, stream), "copy prefix state");
            offset += bytes;
        });
    }

    // Returns the device bytes the checkpoints hold.
    size_t save_prefix(PrefixPoint point) {
        if (combine_pending || verifying || !mtp_backlog.empty())
            throw std::logic_error("Qwen4 GPU: a prefix is saved between the chunks of a prompt");
        PrefixState& state = prefix_states[static_cast<int>(point)];
        state.position = -1;
        state.data.alloc(prefix_state_bytes());
        copy_prefix(state.data, true);
        check_cuda(cudaStreamSynchronize(stream), "save prefix");
        state.position = pos;
        return prefix_states[0].data.bytes + prefix_states[1].data.bytes;
    }

    // Returns the position the model continues from.
    int restore_prefix(PrefixPoint point) {
        PrefixState& state = prefix_states[static_cast<int>(point)];
        if (state.position < 0) throw std::logic_error("Qwen4 GPU: no saved prefix to restore");
        ensure_kv_capacity(state.position);
        copy_prefix(state.data, false);
        pos = state.position;
        d_pos_dirty = true;
        combine_pending = false;
        hidden_f16_valid = false;
        hidden_bf16_valid = false;
        hidden_q8_valid = false;
        image_prompt = {};
        mtp_backlog.clear();
        verify_count = 0;
        verifying = false;
        verify_from_batch = false;
        df_ctx_len = pos;
        return pos;
    }

    template <class Visit>
    void prefix_kv(int position, Visit visit) {
        const size_t rows = kv_data_bytes_per_layer(position);
        const size_t scales = kv_scale_bytes_per_layer(position);
        for (auto& layer : layers) {
            if (layer.is_recurrent) continue;
            visit(layer.d_k_cache.ptr, rows);
            visit(layer.d_v_cache.ptr, rows);
            visit(layer.d_k_scales.ptr, scales);
            visit(layer.d_v_scales.ptr, scales);
            if (layer.pool_size > 0) {
                const size_t pools = position / layer.pool_size;
                visit(layer.d_pooled_keys.ptr, pools * layer.index_dim * sizeof(__half));
            }
        }
    }

    size_t snapshot_bytes(int boundary) {
        const auto& end = prefix_states[static_cast<int>(PrefixPoint::PromptEnd)];
        size_t bytes = prefix_state_bytes() * (boundary ? 2 : 1);
        prefix_kv(end.position, [&](void*, size_t n) { bytes += n; });
        return bytes;
    }

    template <class Copy>
    void transfer_snapshot(const PrefixSnapshot& snapshot, Copy copy) {
        copy(prefix_states[static_cast<int>(PrefixPoint::PromptEnd)].data.ptr, prefix_state_bytes());
        if (snapshot.boundary) {
            copy(prefix_states[static_cast<int>(PrefixPoint::ChunkBoundary)].data.ptr, prefix_state_bytes());
        }
        prefix_kv(snapshot.position, copy);
        check_cuda(cudaStreamSynchronize(stream), "sync LoRA prefix");
    }

    PrefixSnapshot snapshot_prefix(int boundary) {
        PrefixSnapshot snapshot;
        snapshot.position = prefix_states[static_cast<int>(PrefixPoint::PromptEnd)].position;
        snapshot.boundary = boundary;
        snapshot.data.resize(snapshot_bytes(boundary));
        auto* data = snapshot.data.data();
        transfer_snapshot(snapshot, [&](const void* device, size_t bytes) {
            if (!bytes) return;
            check_cuda(cudaMemcpyAsync(data, device, bytes, cudaMemcpyDeviceToHost, stream), "save LoRA prefix");
            data += bytes;
        });
        return snapshot;
    }

    void import_prefix(const PrefixSnapshot& snapshot) {
        ensure_kv_capacity(snapshot.position);
        auto& end = prefix_states[static_cast<int>(PrefixPoint::PromptEnd)];
        auto& boundary = prefix_states[static_cast<int>(PrefixPoint::ChunkBoundary)];
        end.data.alloc(prefix_state_bytes());
        if (snapshot.boundary) boundary.data.alloc(prefix_state_bytes());
        const auto* data = snapshot.data.data();
        transfer_snapshot(snapshot, [&](void* device, size_t bytes) {
            if (!bytes) return;
            check_cuda(cudaMemcpyAsync(device, data, bytes, cudaMemcpyHostToDevice, stream), "load LoRA prefix");
            data += bytes;
        });
        end.position = snapshot.position;
        boundary.position = snapshot.boundary ? snapshot.boundary : -1;
    }

    void reset() {
        image_prompt = {};
        combine_pending = false;
        mtp_backlog.clear();
        verify_count = 0;
        verifying = false;
        verify_from_batch = false;
        hidden_f16_valid = false;
        hidden_bf16_valid = false;
        hidden_q8_valid = false;
        if (has_mtp) d_mtp_h.zero(stream);
        df_ctx_len = 0;
        pos = 0;
        d_pos.zero(stream);
        d_qsa_hist.zero(stream);
        d_pos_dirty = false;
        if (has_any_ple) {
            ple_init_prev_kernel<<<1, 32, 0, stream>>>(d_ple_prev.as<int64_t>(), std::max(1, ple_dilation - 1), ple_eos);
        }
        for (auto& L : layers) {
            if (L.is_recurrent) {
                L.d_conv_state.zero(stream);
                L.d_ssm_state.zero(stream);
            } else if (L.pool_size > 0) {
                L.d_pool_sum.zero(stream);
            }
            if (L.has_ple) L.d_ple_hist.zero(stream);
        }
        shrink_kv_to_floor();
    }

    // Tensor-core scratch for mid-sized tiled GEMM and large-chunk FP16/BF16 cuBLAS.
    GpuBuf d_linear_half;
    GpuBuf d_hidden_f16, d_hidden_bf16;
    bool hidden_f16_valid = false, hidden_bf16_valid = false, hidden_q8_valid = false;
    GpuBuf* tile_ws(int M) { return tensor_cores ? &d_linear_half : nullptr; }

    void ensure_hidden_q8(int M) {
        if (hidden_q8_valid) return;
        const int h_blks = M * (width >> 5);
        d_hidden_q8.alloc(size_t(M) * width * sizeof(int8_t));
        d_hidden_ds.alloc(size_t(h_blks) * sizeof(__half2));
        quantize_to_q8_1_kernel<float><<<(h_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
            d_hidden.as<float>(), d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), h_blks);
        hidden_q8_valid = true;
    }

    template <bool Add>
    void projection_rows(uint32_t type, const uint8_t* data, size_t row_bytes, size_t expert_bytes,
                         const float* x, float* y, int K, int N, int out_stride, int slots,
                         int input_repeat, const int* ids, const int* cache_rows, float scale = 1.0f) {
        const size_t blocks = ((size_t(N) + 3) / 4) * slots;
        dispatch_quant(type, [&](auto tag) {
            projection_rows_kernel<decltype(tag)::value, Add><<<blocks, dim3(32, 4), 0, stream>>>(
                data, row_bytes, expert_bytes, x, y, K, N, out_stride, input_repeat, ids, cache_rows, scale);
        });
    }

    void add_lora(const TensorView& tv, const float* x, float* y, int out_stride,
                  int slots, int input_repeat = 1, const int* ids = nullptr) {
        if (!tv.lora) return;
        auto* low = (active_lora_scratch ? active_lora_scratch->low : d_lora_low).as<float>();
        for (const LoraPair& pair : *tv.lora) {
            projection_rows<false>(pair.a.type, pair.a.data, pair.a.row_bytes, pair.a.row_bytes * pair.rank,
                                   x, low, tv.width, pair.rank, pair.rank, slots, input_repeat, ids, nullptr);
            projection_rows<true>(pair.b.type, pair.b.data, pair.b.row_bytes, pair.b.row_bytes * tv.rows,
                                  low, y, pair.rank, tv.rows, out_stride, slots, 1, ids, nullptr, pair.scale);
        }
    }

    void dense_linear(const TensorView& tv, const float* x, float* y, int M) {
        dense_base_linear(tv, x, y, M);
        add_lora(tv, x, y, tv.rows, M);
    }

    const void* get_f16_weight(const TensorView& tv) {
        if (tv.type == QUANT_F16) return tv.data;
        const size_t bytes = size_t(tv.rows) * size_t(tv.width) * sizeof(__half);
        if (use_win_f16_cache) {
            if (const void* hit = win_f16_cache.find(tv.data)) return hit;
            if (void* slot = win_f16_cache.alloc_slot(tv.data, bytes)) {
                dispatch_quant(tv.type, [&](auto tag) {
                    dequant_to_f16_kernel<decltype(tag)::value><<<(tv.rows + 3) / 4, dim3(32, 4), 0, stream>>>(
                        tv.data, tv.row_bytes, static_cast<__half*>(slot), tv.width, tv.rows);
                });
                return slot;
            }
        }
        d_dequant_ws.alloc(bytes);
        dispatch_quant(tv.type, [&](auto tag) {
            dequant_to_f16_kernel<decltype(tag)::value><<<(tv.rows + 3) / 4, dim3(32, 4), 0, stream>>>(
                tv.data, tv.row_bytes, d_dequant_ws.as<__half>(), tv.width, tv.rows);
        });
        return d_dequant_ws.ptr;
    }

    void dense_base_linear(const TensorView& tv, const float* d_x, float* d_y, int M) {
        const bool allow_k_q8 = dense_k_q8_enabled(tv.width);
        if (tensor_cores && cc_major >= 8 && M >= 2 && M <= kSmallBatch && tv.on_gpu &&
            (tv.width % 256 == 0) && d_x == d_hidden.as<float>() &&
            (tv.type == QUANT_Q8_0 ||
             (allow_k_q8 &&
              ((tv.type == QUANT_Q4_K && ((reinterpret_cast<uintptr_t>(tv.data) & 3) == 0)) ||
               (tv.type == QUANT_Q5_K && ((reinterpret_cast<uintptr_t>(tv.data) & 3) == 0)) ||
               (tv.type == QUANT_Q6_K && ((reinterpret_cast<uintptr_t>(tv.data) & 1) == 0)) ||
               (tv.type == QUANT_IQ4_XS && ((reinterpret_cast<uintptr_t>(tv.data) & 1) == 0)))))) {
            ensure_hidden_q8(M);
            if (tv.type == QUANT_Q8_0) {
                launch_gemv_q8_0_q8_1_multi(tv, tv.data, d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), d_y, M, stream, is_sm89());
            } else if (tv.type == QUANT_Q4_K) {
                launch_gemv_q4k_q8_1_multi(tv, tv.data, d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), d_y, M, stream);
            } else if (tv.type == QUANT_Q5_K) {
                launch_gemv_q5k_q8_1_multi(tv, tv.data, d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), d_y, M, stream);
            } else if (tv.type == QUANT_Q6_K) {
                launch_gemv_q6k_q8_1_multi(tv, tv.data, d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), d_y, M, stream);
            } else {
                launch_gemv_iq4xs_q8_1_multi(tv, tv.data, d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), d_y, M, stream);
            }
            return;
        }
        if (tensor_cores && M > 2 * kTileTokens && tv.on_gpu && tv.type != QUANT_F32 &&
            (d_x == d_hidden.as<float>() || (use_win_f16_cache && tv.type != QUANT_BF16 && tv.type != QUANT_F16))) {
            const int K = tv.width, N = tv.rows;
            const size_t x_count = size_t(M) * K;
            const float alpha = 1.0f, beta = 0.0f;
            if (tv.type == QUANT_BF16 && cc_major >= 8 && d_x == d_hidden.as<float>()) {
                if (!hidden_bf16_valid) {
                    d_hidden_bf16.alloc(x_count * sizeof(__nv_bfloat16));
                    launch_float_to_bf16(d_x, d_hidden_bf16.as<__nv_bfloat16>(), x_count, stream);
                    hidden_bf16_valid = true;
                }
                check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                          tv.data, CUDA_R_16BF, K, d_hidden_bf16.ptr, CUDA_R_16BF, K,
                                          &beta, d_y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                             "cublasGemmEx cached bf16 linear");
                return;
            }
            const void* d_wh = get_f16_weight(tv);
            const void* d_xh = nullptr;
            if (d_x == d_hidden.as<float>()) {
                if (!hidden_f16_valid) {
                    d_hidden_f16.alloc(x_count * sizeof(__half));
                    launch_float_to_half(d_x, d_hidden_f16.as<__half>(), x_count, stream);
                    hidden_f16_valid = true;
                }
                d_xh = d_hidden_f16.ptr;
            } else {
                d_linear_half.alloc(x_count * sizeof(__half));
                launch_float_to_half(d_x, d_linear_half.as<__half>(), x_count, stream);
                d_xh = d_linear_half.ptr;
            }
            // The same halves, the same FP32 accumulation and the same output stride as the call below; only
            // the summation order differs, so an unavailable tile falls back without a numerics change.
            if (in_prefill_mode && !verifying && dense_wmma_enabled() &&
                qwen4::dense_wmma::launch_gemm(d_wh, d_xh, d_y, M, N, K, stream)) {
                return;
            }
            check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                      d_wh, CUDA_R_16F, K, d_xh, CUDA_R_16F, K,
                                      &beta, d_y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmEx cached fp16 linear");
            return;
        }
        launch_linear(cublas, tv, d_x, d_y, M, d_dequant_ws, d_dense_stage, stream, tile_ws(M), cc_major, &d_small_q8, &d_small_ds, is_sm89());
    }

    // run_combine leaves the residual update to the next mixer, which reads the residual anyway.
    bool combine_pending = false;

    void run_mixer_read(const GpuMixer& mx, int M) {
        hidden_f16_valid = false;
        hidden_bf16_valid = false;
        hidden_q8_valid = false;
        const int down_rows = mx.down.rows;
        const bool can_compact_chunk = tensor_cores && M > 2 * kTileTokens && mx.down.on_gpu && mx.up.on_gpu &&
            (mx.merged || !mx.has_inject) && (width & 3) == 0 &&
            mx.down.type != QUANT_F32 && mx.up.type != QUANT_F32;
        if (can_compact_chunk) {
            const int norm_16_mode = (mx.down.type == QUANT_BF16 && cc_major >= 8) ? 2 : 1;
            const int gate_16_mode = (mx.up.type == QUANT_BF16 && cc_major >= 8) ? 2 : 1;
            hc_rmsnorm_kernel<<<dim3(streams, M), 256, 0, stream>>>(
                d_residual.as<float>(), mx.d_gamma, d_norm.as<float>(), width, streams, eps,
                combine_pending ? d_block_out.as<float>() : nullptr, d_scatter.as<float>(), norm_16_mode);
            combine_pending = false;

            const int ch = streams * width;
            const float alpha = 1.0f, beta = 0.0f;
            if (norm_16_mode == 2) {
                check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, down_rows, M, ch, &alpha,
                                          mx.down.data, CUDA_R_16BF, ch, d_norm.ptr, CUDA_R_16BF, ch,
                                          &beta, d_down_out.ptr, CUDA_R_32F, down_rows, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                             "cublasGemmEx bf16 hc_down");
            } else {
                const void* d_wh = get_f16_weight(mx.down);
                // Same FP16 operands, FP32 accumulation and output stride as the hipBLAS call below.
                if (!(in_prefill_mode && !verifying && dense_wmma_enabled() &&
                      qwen4::dense_wmma::launch_gemm(d_wh, d_norm.ptr, d_down_out.as<float>(), M, down_rows, ch, stream))) {
                    check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, down_rows, M, ch, &alpha,
                                              d_wh, CUDA_R_16F, ch, d_norm.ptr, CUDA_R_16F, ch,
                                              &beta, d_down_out.ptr, CUDA_R_32F, down_rows, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                 "cublasGemmEx fp16 hc_down");
                }
            }

            const int n_tot = M * down_rows;
            hc_low_act_kernel<<<(n_tot + 255) / 256, 256, 0, stream>>>(
                d_down_out.as<float>(), d_low.as<float>(), d_scatter.as<float>(),
                rank, streams, down_rows, mx.merged, M);

            const size_t low_count = size_t(M) * rank;
            if (gate_16_mode == 2) {
                d_linear_half.alloc(low_count * sizeof(__nv_bfloat16));
                launch_float_to_bf16(d_low.as<float>(), d_linear_half.as<__nv_bfloat16>(), low_count, stream);
                check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, ch, M, rank, &alpha,
                                          mx.up.data, CUDA_R_16BF, rank, d_linear_half.ptr, CUDA_R_16BF, rank,
                                          &beta, d_gate.ptr, CUDA_R_16BF, ch, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                             "cublasGemmEx bf16 hc_up");
            } else {
                const void* d_wh = get_f16_weight(mx.up);
                d_linear_half.alloc(low_count * sizeof(__half));
                launch_float_to_half(d_low.as<float>(), d_linear_half.as<__half>(), low_count, stream);
                check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, ch, M, rank, &alpha,
                                          d_wh, CUDA_R_16F, rank, d_linear_half.ptr, CUDA_R_16F, rank,
                                          &beta, d_gate.ptr, CUDA_R_16F, ch, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                             "cublasGemmEx fp16 hc_up");
            }

            const int hw = M * (width >> 2);
            const int blocks = (hw + 255) / 256;
            if (norm_16_mode == 2 && gate_16_mode == 2) {
                hc_reduce_streams_16_kernel<2, 2><<<blocks, 256, 0, stream>>>(d_norm.ptr, d_gate.ptr, d_hidden.as<float>(), width, streams, M);
            } else if (norm_16_mode == 2 && gate_16_mode == 1) {
                hc_reduce_streams_16_kernel<2, 1><<<blocks, 256, 0, stream>>>(d_norm.ptr, d_gate.ptr, d_hidden.as<float>(), width, streams, M);
            } else if (norm_16_mode == 1 && gate_16_mode == 2) {
                hc_reduce_streams_16_kernel<1, 2><<<blocks, 256, 0, stream>>>(d_norm.ptr, d_gate.ptr, d_hidden.as<float>(), width, streams, M);
            } else {
                hc_reduce_streams_16_kernel<1, 1><<<blocks, 256, 0, stream>>>(d_norm.ptr, d_gate.ptr, d_hidden.as<float>(), width, streams, M);
            }
            return;
        }

        const bool fast_q8_small = tensor_cores && cc_major >= 8 && M >= 2 && M <= kSmallBatch &&
                                   mx.down.on_gpu && mx.up.on_gpu && (mx.merged || !mx.has_inject || down_rows == rank);
        const bool down_is_q8 = fast_q8_small && mx.down.type == QUANT_Q8_0 && (mx.down.width % 256 == 0);
        const bool fuse_norm_q8 = dense_opt_qfuse(is_sm89()) && down_is_q8 && (width == 2048) && (mx.down.width == streams * width);
        if (fuse_norm_q8) {
            const int d_blks = M * (mx.down.width >> 5);
            d_small_q8.alloc(size_t(M) * mx.down.width * sizeof(int8_t));
            d_small_ds.alloc(size_t(d_blks) * sizeof(__half2));
        }
        hc_rmsnorm_kernel<<<dim3(streams, M), 256, 0, stream>>>(
            d_residual.as<float>(), mx.d_gamma, d_norm.as<float>(), width, streams, eps,
            combine_pending ? d_block_out.as<float>() : nullptr, d_scatter.as<float>(), 0,
            fuse_norm_q8 ? d_small_q8.as<int8_t>() : nullptr,
            fuse_norm_q8 ? d_small_ds.as<__half2>() : nullptr);
        combine_pending = false;
        if (M <= kSmallBatch && mx.down.on_gpu && mx.up.on_gpu && (mx.merged || !mx.has_inject || down_rows == rank)) {
            if (down_is_q8) {
                if (!fuse_norm_q8) {
                    const int d_blks = M * (mx.down.width >> 5);
                    d_small_q8.alloc(size_t(M) * mx.down.width * sizeof(int8_t));
                    d_small_ds.alloc(size_t(d_blks) * sizeof(__half2));
                    quantize_to_q8_1_kernel<float><<<(d_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_norm.as<float>(), d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(), d_blks);
                }
                with_exact_token_count_2_8(M, [&](auto nt) {
                    hc_down_q8_kernel<decltype(nt)::value><<<down_rows, dim3(32, 8), 0, stream>>>(
                        mx.down.data, mx.down.row_bytes, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                        d_low.as<float>(), d_scatter.as<float>(), mx.down.width, rank, streams);
                });
            } else {
                dispatch_quant(mx.down.type, [&](auto tag) {
                    with_token_count(M, [&](auto nt) {
                        hc_down_kernel<decltype(tag)::value, decltype(nt)::value><<<down_rows, dim3(32, 8), 0, stream>>>(
                            mx.down.data, mx.down.row_bytes, d_norm.as<float>(), d_low.as<float>(), d_scatter.as<float>(),
                            mx.down.width, M, rank, streams);
                    });
                });
            }
            if (mx.has_inject && !mx.merged) {
                launch_linear(cublas, mx.inject, d_norm.as<float>(), d_scatter.as<float>(), M,
                              d_dequant_ws, d_dense_stage, stream, tile_ws(M), cc_major, &d_small_q8, &d_small_ds);
                hc_scatter_act_kernel<<<(M * streams + 255) / 256, 256, 0, stream>>>(d_scatter.as<float>(), streams, M);
            }
            if (tensor_cores && cc_major >= 8 && M >= 2 && mx.up.type == QUANT_Q8_0 && (mx.up.width % 256 == 0)) {
                const bool can_smem_up = dense_opt_qfuse(is_sm89()) && mx.up.width == 256;
                const bool fuse_hc_hidden = dense_opt_hc_fused_h(is_sm89());
                if (can_smem_up && fuse_hc_hidden && (width % 32 == 0)) {
                    const int h_blks = M * (width >> 5);
                    d_hidden_q8.alloc(size_t(M) * width * sizeof(int8_t));
                    d_hidden_ds.alloc(size_t(h_blks) * sizeof(__half2));
                    with_exact_token_count_2_8(M, [&](auto nt) {
                        hc_up_reduce_q8_fused_hidden_kernel<decltype(nt)::value, 16><<<width / 32, dim3(32, 16), 0, stream>>>(
                            mx.up.data, mx.up.row_bytes, d_low.as<float>(), d_norm.as<float>(), d_hidden.as<float>(),
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), width, streams);
                    });
                    hidden_q8_valid = true;
                } else if (can_smem_up) {
                    with_exact_token_count_2_8(M, [&](auto nt) {
                        hc_up_reduce_q8_smem_kernel<decltype(nt)::value><<<(width + 3) / 4, dim3(32, 4), 0, stream>>>(
                            mx.up.data, mx.up.row_bytes, d_low.as<float>(), d_norm.as<float>(), d_hidden.as<float>(),
                            width, streams);
                    });
                } else {
                    const int u_blks = M * (mx.up.width >> 5);
                    d_small_q8.alloc(size_t(M) * mx.up.width * sizeof(int8_t));
                    d_small_ds.alloc(size_t(u_blks) * sizeof(__half2));
                    quantize_to_q8_1_kernel<float><<<(u_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_low.as<float>(), d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(), u_blks);
                    with_exact_token_count_2_8(M, [&](auto nt) {
                        hc_up_reduce_q8_kernel<decltype(nt)::value><<<(width + 3) / 4, dim3(32, 4), 0, stream>>>(
                            mx.up.data, mx.up.row_bytes, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                            d_norm.as<float>(), d_hidden.as<float>(), mx.up.width, width, streams);
                    });
                }
            } else if (M >= 2 && mx.up.type == QUANT_BF16 && mx.up.width == 256) {
                with_exact_token_count_2_8(M, [&](auto nt) {
                    hc_up_reduce_bf16_256_kernel<decltype(nt)::value><<<(width + 3) / 4, dim3(32, 4), 0, stream>>>(
                        mx.up.data, mx.up.row_bytes, d_low.as<float>(),
                        d_norm.as<float>(), d_hidden.as<float>(), width, streams);
                });
            } else {
                dispatch_quant(mx.up.type, [&](auto tag) {
                    with_token_count(M, [&](auto nt) {
                        hc_up_reduce_kernel<decltype(tag)::value, decltype(nt)::value><<<(width + 3) / 4, dim3(32, 4), 0, stream>>>(
                            mx.up.data, mx.up.row_bytes, d_low.as<float>(), d_norm.as<float>(), d_hidden.as<float>(),
                            mx.up.width, width, streams, M);
                    });
                });
            }
            return;
        }
        dense_linear(mx.down, d_norm.as<float>(), d_down_out.as<float>(), M);
        const int n_tot = M * down_rows;
        hc_low_act_kernel<<<(n_tot + 255) / 256, 256, 0, stream>>>(
            d_down_out.as<float>(), d_low.as<float>(), d_scatter.as<float>(),
            rank, streams, down_rows, mx.merged, M);
        if (mx.has_inject && !mx.merged) {
            dense_linear(mx.inject, d_norm.as<float>(), d_scatter.as<float>(), M);
            hc_scatter_act_kernel<<<(M * streams + 255) / 256, 256, 0, stream>>>(d_scatter.as<float>(), streams, M);
        }
        dense_linear(mx.up, d_low.as<float>(), d_gate.as<float>(), M);
        const int hw = ((width & 3) == 0) ? (M * (width >> 2)) : (M * width);
        hc_reduce_streams_kernel<<<(hw + 255) / 256, 256, 0, stream>>>(
            d_norm.as<float>(), d_gate.as<float>(), d_hidden.as<float>(), width, streams, M);
    }

    void run_combine(int layer, int M) {
        if (ablate && layer >= ablate_begin && layer < ablate_end) {
            const float* directions = d_ablate_directions.as<float>() +
                                      size_t(layer) * BlockProjection::rank * BlockProjection::width;
            project_block_kernel<<<M, 256, 0, stream>>>(d_block_out.as<float>(), directions, ablate_scale);
        }
        combine_pending = true;
    }

    // Apply a pending residual update now, for a reader other than a mixer.
    void flush_combine(int M) {
        if (!combine_pending) return;
        combine_pending = false;
        const int tot = M * streams * width;
        hc_combine_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_residual.as<float>(), d_block_out.as<float>(), d_scatter.as<float>(), width, streams, M);
    }

    bool snap_verifying(int M) const {
        return verifying && M > 1 && (M - 1 <= verify_snap_slots);
    }

    void init_ple_gather() {
        const bool supported = ple_table.type == QUANT_Q5_0 || ple_table.type == QUANT_IQ4_NL ||
                               ple_table.type == QUANT_Q8_0 || ple_table.type == QUANT_F16 ||
                               ple_table.type == QUANT_BF16 || ple_table.type == QUANT_F32;
        if (supported && ple_table.on_gpu) {
            d_ple_table = ple_table.data;
            return;
        }
        size_t budget = 0;
        parse_env_mib("TINTERO_QWEN4_PLE_HOST_MIB", budget);
        if (supported && !ple_table.on_gpu && budget >= ple_table.total_bytes && try_map_ple()) return;

        if (ple_table.file_idx >= 0 && ple_table.file_idx < static_cast<int>(weights.shard_paths().size())) {
            try {
#ifdef _WIN32
                const bool ple_direct = env_flag_default_on("TINTERO_QWEN4_PLE_DIRECT");
#else
                const bool ple_direct = env_flag("TINTERO_QWEN4_PLE_DIRECT");
#endif
                ple_file.open(weights.shard_paths()[ple_table.file_idx], ple_direct);
                const unsigned hw = std::thread::hardware_concurrency();
                ple_io.start(static_cast<int>(std::clamp<unsigned>(hw * 2, 4u, 16u)));
            } catch (...) {
                ple_file.close();
            }
        }
        if (budget) {
            const char* path = ple_file.is_direct() ? "direct file reads" : ple_file.is_open() ? "file reads" : "the file mapping";
            std::fprintf(stderr, "tintero: Qwen4 PLE using %s on the host\n", path);
        }
    }

    bool try_map_ple() {
        // The expert pool is already allocated. Check both the machine and the remaining
        // cgroup budget before pinning file-backed pages for the lifetime of the model.
        ik2::tier::HostRamInfo cg;
        cg.total = query_cgroup_memory_limit(&cg.avail);
        cg.total = std::min(cg.total, ik2::tier::query_host_ram().total);
        if (ple_table.total_bytes > ik2::tier::default_host_ram_budget() ||
            (cg.avail != std::numeric_limits<size_t>::max() && ple_table.total_bytes > ik2::tier::default_host_ram_budget(cg))) {
            std::fprintf(stderr, "tintero: insufficient host RAM headroom to map the Qwen4 PLE table\n");
            return false;
        }
        int read_only = 0;
        cudaError_t status = cudaDeviceGetAttribute(&read_only, cudaDevAttrHostRegisterReadOnlySupported, device_id);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "tintero: cannot query read-only host registration for PLE (%s)\n", cudaGetErrorString(status));
            cudaGetLastError();
            return false;
        }
        if (!read_only) {
            std::fprintf(stderr, "tintero: CUDA device does not support read-only mapped PLE memory\n");
            return false;
        }
        auto* host = const_cast<uint8_t*>(ple_table.host);
        status = cudaHostRegister(host, ple_table.total_bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (status == cudaSuccess) {
            registered_ple.reset(host);
            void* device = nullptr;
            status = cudaHostGetDevicePointer(&device, host, 0);
            if (status == cudaSuccess) {
                d_ple_table = static_cast<const uint8_t*>(device);
                std::fprintf(stderr, "tintero: Qwen4 PLE gathered from %.2f GiB of mapped host RAM\n",
                             double(ple_table.total_bytes) / double(size_t(1) << 30));
                return true;
            }
            registered_ple.reset();
        }
        std::fprintf(stderr, "tintero: Qwen4 PLE host registration unavailable (%s)\n", cudaGetErrorString(status));
        cudaGetLastError();
        return false;
    }

    template<class Consume>
    void read_ple_file(const int64_t* ids, size_t count, PleReadStats& stats, Consume consume) {
        read_ple_rows(ids, count, ple_table.row_bytes, ple_rows,
            [&](int n, auto&& fn) { ple_io.parallel_for(n, fn); },
            [&](int64_t row, size_t size, uint8_t* dst) {
                ple_file.pread_exact(ple_table.file_offset + uint64_t(row) * ple_table.row_bytes, size, dst);
            }, consume, profile ? &stats : nullptr);
    }

    void run_ple(GpuLayer& L, int M, PleReadAhead* ahead = nullptr) {
        gather_ple(M, ahead);
        if (ahead) ahead->start_next();
        apply_ple(L, M);
    }

    // The per-layer token embeddings of M tokens, into d_ple_emb. They depend only on the token
    // IDs, so with the table on the host a decode graph gathers them before it launches.
    void gather_ple(int M, PleReadAhead* ahead = nullptr) {
        if (M > kSmallBatch) {
            ple_hash_chunk_parallel_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
                d_tokens.as<int>(), M, d_ple_prev.as<int64_t>(),
                d_ple_mults.as<int64_t>(), d_ple_offsets.as<int64_t>(), d_ple_vocabs.as<int64_t>(),
                d_ple_indices.as<int64_t>(), ple_dilation, ple_heads_per_ngram, ple_n_heads, ple_eos);
            ple_advance_prev_kernel<<<1, 1, 0, stream>>>(
                d_tokens.as<int>(), M, d_ple_prev.as<int64_t>(), ple_dilation,
                snap_verifying(M) ? d_ple_prev_first.as<int64_t>() : nullptr);
        } else {
            ple_hash_update_kernel<<<1, 32, 0, stream>>>(
                d_tokens.as<int>(), M, d_ple_prev.as<int64_t>(),
                d_ple_mults.as<int64_t>(), d_ple_offsets.as<int64_t>(), d_ple_vocabs.as<int64_t>(),
                d_ple_indices.as<int64_t>(), ple_dilation, ple_heads_per_ngram, ple_n_heads, ple_eos,
                snap_verifying(M) ? d_ple_prev_first.as<int64_t>() : nullptr);
        }

        if (d_ple_table) {
            dispatch_quant(ple_table.type, [&](auto tag) {
                ple_gather_kernel<decltype(tag)::value><<<dim3(ple_n_heads, M), 128, 0, stream>>>(
                    d_ple_table, ple_table.row_bytes, d_ple_indices.as<int64_t>(),
                    d_ple_emb.as<float>(), ple_head_dim, ple_n_heads, width, ple_table_scale);
            });
        } else {
            const size_t n_rows = size_t(M) * ple_n_heads;
            const size_t n_floats = size_t(M) * width;
            if (n_rows > h_ple_idx_cap) {
                if (h_ple_idx) cudaFreeHost(h_ple_idx);
                check_cuda(cudaMallocHost(&h_ple_idx, n_rows * sizeof(int64_t)), "alloc h_ple_idx");
                h_ple_idx_cap = n_rows;
            }
            if (n_floats > h_ple_emb_cap) {
                if (h_ple_emb) cudaFreeHost(h_ple_emb);
                check_cuda(cudaMallocHost(&h_ple_emb, n_floats * sizeof(float)), "alloc h_ple_emb");
                h_ple_emb_cap = n_floats;
            }
            check_cuda(cudaMemcpyAsync(h_ple_idx, d_ple_indices.ptr, n_rows * sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, stream), "copy ple indices");
            check_cuda(cudaStreamSynchronize(stream), "sync ple indices");

            const auto unpack = [&](size_t slot, const uint8_t* src) {
                unpack_host_row(ple_table.type, src, ple_head_dim, ple_table_scale,
                                h_ple_emb + slot * ple_head_dim);
            };
            if (ple_file.is_open()) {
                if (ahead) ahead->wait();
                read_ple_file(h_ple_idx, n_rows, demand_stats, unpack);
            } else {
                // Touch mmap-backed pages in file order as in the file path.
                std::vector<std::pair<int64_t, size_t>> items;
                items.reserve(n_rows);
                for (size_t i = 0; i < n_rows; ++i) items.emplace_back(h_ple_idx[i], i);
                std::sort(items.begin(), items.end());
                for (const auto& item : items)
                    unpack(item.second, ple_table.host + size_t(item.first) * ple_table.row_bytes);
            }
            check_cuda(cudaMemcpyAsync(d_ple_emb.ptr, h_ple_emb, n_floats * sizeof(float),
                                       cudaMemcpyHostToDevice, stream), "upload ple emb");
        }
    }

    void apply_ple(GpuLayer& L, int M) {
        dense_linear(L.ple_key, d_ple_emb.as<float>(), d_ple_key.as<float>(), M);
        dense_linear(L.ple_value, d_ple_emb.as<float>(), d_ple_val.as<float>(), M);

        const int ch = streams * width;
        if (M > kSmallBatch) {
            d_ple_norm_buf.alloc(size_t(M) * ch * sizeof(float));
            d_ple_gates.alloc(size_t(M) * streams * sizeof(float));
            ple_gate_norm_chunk_kernel<<<dim3(streams, M), 256, 0, stream>>>(
                d_residual.as<float>(), d_ple_key.as<float>(), d_ple_val.as<float>(),
                L.d_ple_norm_key, L.d_ple_norm_query, L.d_ple_norm_conv,
                d_ple_norm_buf.as<float>(), d_ple_gates.as<float>(), width, streams, eps);
            const size_t tot = size_t(M) * ch;
            ple_conv_add_chunk_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                d_residual.as<float>(), d_ple_val.as<float>(), d_ple_norm_buf.as<float>(),
                d_ple_gates.as<float>(), L.d_ple_conv, L.d_ple_hist.as<float>(),
                width, streams, ple_kernel, ple_dilation, ple_hist_cap, d_pos.as<int>(), M);
            const size_t hist_n = size_t(std::min(M, ple_hist_cap)) * ch;
            ple_commit_hist_kernel<<<(hist_n + 255) / 256, 256, 0, stream>>>(
                d_ple_norm_buf.as<float>(), L.d_ple_hist.as<float>(), ch, ple_hist_cap, d_pos.as<int>(), M);
        } else {
            for (int m = 0; m < M; ++m) {
                ple_gate_conv_add_kernel<<<streams, 256, 0, stream>>>(
                    d_residual.as<float>() + size_t(m) * ch,
                    d_ple_key.as<float>() + size_t(m) * ch,
                    d_ple_val.as<float>() + size_t(m) * width,
                    L.d_ple_norm_key, L.d_ple_norm_query, L.d_ple_norm_conv, L.d_ple_conv,
                    L.d_ple_hist.as<float>(),
                    width, streams, ple_kernel, ple_dilation, ple_hist_cap, d_pos.as<int>(), m, eps);
                if (snap_verifying(M) && m + 1 < M && L.d_ple_hist_snaps.ptr) {
                    check_cuda(cudaMemcpyAsync(L.d_ple_hist_snaps.as<uint8_t>() + size_t(m) * L.d_ple_hist.bytes,
                                               L.d_ple_hist.ptr, L.d_ple_hist.bytes,
                                               cudaMemcpyDeviceToDevice, stream),
                               "snapshot ple hist");
                }
            }
        }
    }

    void run_recurrent(GpuLayer& L, int M, int start_pos_host) {
        const int ssm_ch = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
        const int ssm_vw = ssm_val_heads * ssm_dim;

        if (L.qkv_merged) {
            dense_linear(L.attn_qkv_gate, d_hidden.as<float>(), d_qkv_gate.as<float>(), M);
        } else {
            dense_linear(L.attn_qkv, d_hidden.as<float>(), d_qkv.as<float>(), M);
            dense_linear(L.attn_gate, d_hidden.as<float>(), d_z.as<float>(), M);
        }
        if (L.ba_merged) {
            dense_linear(L.ssm_beta_alpha, d_hidden.as<float>(), d_ba.as<float>(), M);
        } else {
            dense_linear(L.ssm_beta, d_hidden.as<float>(), d_beta.as<float>(), M);
            dense_linear(L.ssm_alpha, d_hidden.as<float>(), d_alpha.as<float>(), M);
        }

        if (M == 1) {
            float* qkv_0 = L.qkv_merged ? d_qkv_gate.as<float>() : d_qkv.as<float>();
            const float* z_0 = L.qkv_merged ? (qkv_0 + ssm_ch) : d_z.as<float>();
            const float* b_0 = L.ba_merged ? d_ba.as<float>() : d_beta.as<float>();
            const float* a_0 = L.ba_merged ? (b_0 + ssm_val_heads) : d_alpha.as<float>();

            recurrent_conv_silu_decode_kernel<<<(ssm_ch + 255) / 256, 256, 0, stream>>>(
                qkv_0, L.d_conv_state.as<float>(), L.d_ssm_conv, ssm_ch, ssm_taps, d_pos.as<int>());
            recurrent_l2_norm_chunk_kernel<<<dim3(2 * ssm_key_heads, 1), 32, 0, stream>>>(
                qkv_0, ssm_ch, ssm_dim, ssm_key_heads, eps);
            recurrent_deltanet_decode_kernel<<<ssm_val_heads, 256, 0, stream>>>(
                qkv_0, z_0, b_0, a_0, L.d_ssm_dt, L.d_ssm_a, L.d_ssm_norm,
                L.d_ssm_state.as<float>(), d_ssm_in.as<float>(),
                ssm_dim, ssm_key_heads, ssm_val_heads, eps);
        } else {
            float* qkv_base = L.qkv_merged ? d_qkv_gate.as<float>() : d_qkv.as<float>();
            size_t qkv_stride = L.qkv_merged ? size_t(ssm_ch + ssm_vw) : size_t(ssm_ch);
            const float* z_base = L.qkv_merged ? (d_qkv_gate.as<float>() + ssm_ch) : d_z.as<float>();
            const size_t z_stride = L.qkv_merged ? size_t(ssm_ch + ssm_vw) : size_t(ssm_vw);
            const float* b_base = L.ba_merged ? d_ba.as<float>() : d_beta.as<float>();
            const size_t b_stride = L.ba_merged ? size_t(2 * ssm_val_heads) : size_t(ssm_val_heads);
            const float* a_base = L.ba_merged ? (d_ba.as<float>() + ssm_val_heads) : d_alpha.as<float>();
            const size_t a_stride = b_stride;

            if (L.qkv_merged && M > kSmallBatch) {
                // Parallel out-of-place conv1d + SiLU into unused d_qkv buffer (saturates all SMs!).
                recurrent_conv_silu_parallel_kernel<<<dim3((ssm_ch + 255) / 256, M), 256, 0, stream>>>(
                    d_qkv_gate.as<float>(), qkv_stride, d_qkv.as<float>(), size_t(ssm_ch),
                    L.d_conv_state.as<float>(), L.d_ssm_conv, ssm_ch, ssm_taps, start_pos_host, M);
                recurrent_conv_commit_state_kernel<<<(ssm_ch + 255) / 256, 256, 0, stream>>>(
                    d_qkv_gate.as<float>(), qkv_stride, L.d_conv_state.as<float>(), ssm_ch, ssm_taps, start_pos_host, M);
                qkv_base = d_qkv.as<float>();
                qkv_stride = size_t(ssm_ch);
            } else {
                recurrent_conv_silu_chunk_kernel<<<(ssm_ch + 255) / 256, 256, 0, stream>>>(
                    qkv_base, qkv_stride, L.d_conv_state.as<float>(), L.d_ssm_conv, ssm_ch, ssm_taps, d_pos.as<int>(), M,
                    snap_verifying(M) ? L.d_conv_state_snaps.as<float>() : nullptr);
            }
            recurrent_l2_norm_chunk_kernel<<<dim3(2 * ssm_key_heads, M), 32, 0, stream>>>(
                qkv_base, qkv_stride, ssm_dim, ssm_key_heads, eps);
            const bool skip_wy = no_wy_override >= 0 ? no_wy_override != 0 : (prefer_chunked_recurrent && M >= 128);
            if (tensor_cores && ssm_dim == 128 && M >= 32 && !verifying && !skip_wy) {
                const int n_chunks = (M + 31) / 32;
                const size_t mat_elems = size_t(ssm_val_heads) * n_chunks * 32 * 128;
                const size_t m_elems = size_t(ssm_val_heads) * n_chunks * 32 * 32;
                d_wy_W.alloc(mat_elems * sizeof(__half));
                d_wy_U.alloc(mat_elems * sizeof(__half));
                d_wy_Qs.alloc(mat_elems * sizeof(__half));
                d_wy_Ks.alloc(mat_elems * sizeof(__half));
                d_wy_M.alloc(m_elems * sizeof(__half));
                d_wy_g_end.alloc(size_t(ssm_val_heads) * n_chunks * sizeof(float));
                recurrent_wy_prep_kernel<<<dim3(n_chunks, ssm_val_heads), 128, 0, stream>>>(
                    qkv_base, qkv_stride, b_base, b_stride, a_base, a_stride,
                    L.d_ssm_dt, L.d_ssm_a,
                    d_wy_W.as<__half>(), d_wy_U.as<__half>(), d_wy_Qs.as<__half>(), d_wy_Ks.as<__half>(),
                    d_wy_M.as<__half>(), d_wy_g_end.as<float>(),
                    ssm_key_heads, ssm_val_heads, M, n_chunks);
                recurrent_wy_scan_kernel<<<dim3(ssm_val_heads, 4), 128, 0, stream>>>(
                    d_wy_W.as<__half>(), d_wy_U.as<__half>(), d_wy_Qs.as<__half>(), d_wy_Ks.as<__half>(),
                    d_wy_M.as<__half>(), d_wy_g_end.as<float>(),
                    L.d_ssm_state.as<float>(), d_ssm_in.as<float>(),
                    ssm_val_heads, M, n_chunks);
            } else {
                const bool do_snap = snap_verifying(M);
                if (do_snap) {
                    recurrent_stash_qkv_ba_kernel<<<dim3((ssm_ch + 255) / 256, M - 1), 256, 0, stream>>>(
                        qkv_base, qkv_stride, b_base, b_stride, a_base, a_stride,
                        L.d_ssm_verify_qkv.as<float>(), L.d_ssm_verify_ba.as<float>(),
                        ssm_ch, ssm_val_heads, M - 1);
                }
                recurrent_deltanet_chunk_kernel<<<dim3(ssm_val_heads, (ssm_dim + 7) / 8), 256, 0, stream>>>(
                    qkv_base, qkv_stride, b_base, b_stride, a_base, a_stride,
                    L.d_ssm_dt, L.d_ssm_a, L.d_ssm_state.as<float>(), d_ssm_in.as<float>(),
                    ssm_dim, ssm_key_heads, ssm_val_heads, M,
                    do_snap ? L.d_ssm_state_first.as<float>() : nullptr);
            }
            const bool ssm_out_dp4a = L.ssm_out.on_gpu && (L.ssm_out.width == ssm_val_heads * ssm_dim) &&
                                      (L.ssm_out.width % 256 == 0) &&
                                      (L.ssm_out.type == QUANT_Q8_0 ||
                                       (dense_k_q8_enabled(L.ssm_out.width) &&
                                        ((L.ssm_out.type == QUANT_Q4_K && ((reinterpret_cast<uintptr_t>(L.ssm_out.data) & 3) == 0)) ||
                                         (L.ssm_out.type == QUANT_Q5_K && ((reinterpret_cast<uintptr_t>(L.ssm_out.data) & 3) == 0)) ||
                                         (L.ssm_out.type == QUANT_Q6_K && ((reinterpret_cast<uintptr_t>(L.ssm_out.data) & 1) == 0)) ||
                                         (L.ssm_out.type == QUANT_IQ4_XS && ((reinterpret_cast<uintptr_t>(L.ssm_out.data) & 1) == 0)))));
            const bool fuse_ssm_out_q8 = dense_opt_qfuse(is_sm89()) && tensor_cores && cc_major >= 8 &&
                                         M >= 2 && M <= kSmallBatch && ssm_dim == 128 && ssm_out_dp4a;
            if (fuse_ssm_out_q8) {
                const int s_blks = M * (L.ssm_out.width >> 5);
                d_small_q8.alloc(size_t(M) * L.ssm_out.width * sizeof(int8_t));
                d_small_ds.alloc(size_t(s_blks) * sizeof(__half2));
            }
            recurrent_rmsnorm_gate_chunk_kernel<<<dim3(ssm_val_heads, M), 128, 0, stream>>>(
                d_ssm_in.as<float>(), z_base, z_stride, L.d_ssm_norm, ssm_dim, ssm_val_heads, eps,
                fuse_ssm_out_q8 ? d_small_q8.as<int8_t>() : nullptr,
                fuse_ssm_out_q8 ? d_small_ds.as<__half2>() : nullptr);
            if (fuse_ssm_out_q8) {
                if (L.ssm_out.type == QUANT_Q8_0) {
                    launch_gemv_q8_0_q8_1_multi(L.ssm_out, L.ssm_out.data, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                                                d_block_out.as<float>(), M, stream, is_sm89());
                } else if (L.ssm_out.type == QUANT_Q4_K) {
                    launch_gemv_q4k_q8_1_multi(L.ssm_out, L.ssm_out.data, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                                               d_block_out.as<float>(), M, stream);
                } else if (L.ssm_out.type == QUANT_Q5_K) {
                    launch_gemv_q5k_q8_1_multi(L.ssm_out, L.ssm_out.data, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                                               d_block_out.as<float>(), M, stream);
                } else if (L.ssm_out.type == QUANT_Q6_K) {
                    launch_gemv_q6k_q8_1_multi(L.ssm_out, L.ssm_out.data, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                                               d_block_out.as<float>(), M, stream);
                } else {
                    launch_gemv_iq4xs_q8_1_multi(L.ssm_out, L.ssm_out.data, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                                                 d_block_out.as<float>(), M, stream);
                }
                add_lora(L.ssm_out, d_ssm_in.as<float>(), d_block_out.as<float>(), L.ssm_out.rows, M);
                return;
            }
        }
        dense_linear(L.ssm_out, d_ssm_in.as<float>(), d_block_out.as<float>(), M);
    }

    // The tensor-core attention kernels need sparse selection, which bounds the visible keys,
    // and at most eight query heads for each KV head.
    bool attention_mma_fits(const GpuLayer& L) const {
        return tensor_cores && L.pool_size > 0 && attn_heads % attn_kv_heads == 0 &&
               attn_heads <= 8 * attn_kv_heads && attn_head_dim % 16 == 0;
    }

    bool attention_splitkv_fits() const {
        return attn_head_dim == 256 && attn_heads % attn_kv_heads == 0 && attn_heads <= 8 * attn_kv_heads;
    }

    // Bit-exact M=2..kSmallBatch QSA pool update + scoring + parallel histogram Top-K on stream `qs`.
    // When `run_idx_k` is true, also runs `idx_k_proj` on `qs` (caller guarantees d_hidden/d_hidden_q8 ready and
    // sel_buf/vis_buf/usesel_buf/pscores_buf pre-allocated on host when !graph_mode).
    void launch_qsa_small_m(GpuLayer& L, int M, int start_pos_host, bool graph_mode, int selected_stride,
                            GpuBuf& sel_buf, GpuBuf& vis_buf, GpuBuf& usesel_buf, GpuBuf& pscores_buf,
                            cudaStream_t qs, bool run_idx_k) {
        auto launch_hidden_proj_on_qs = [&](const TensorView& tv, float* d_y) {
            if (tensor_cores && cc_major >= 8 && tv.type == QUANT_Q8_0 && (tv.width % 256 == 0)) {
                launch_gemv_q8_0_q8_1_multi(tv, tv.data, d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                            d_y, M, qs, is_sm89());
            } else {
                launch_linear(cublas, tv, d_hidden.as<float>(), d_y, M, d_dequant_ws, d_dense_stage,
                              qs, nullptr, cc_major, nullptr, nullptr, is_sm89());
            }
        };
        if (run_idx_k) {
            launch_hidden_proj_on_qs(L.idx_k_proj, d_idx_k.as<float>());
        }
        qsa_pool_update_chunk_kernel<<<1, 32, 0, qs>>>(
            d_idx_k.as<float>(), L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
            L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, image_positions(), d_pos.as<int>(), M, eps,
            snap_verifying(M) ? L.d_pool_sum_first.as<float>() : nullptr);

        const bool use_hist_topk = dense_opt_qsa_m2() && M >= 2 && M <= kSmallBatch &&
                                   L.top_pools <= 2048 && L.top_pools <= qsa_gt_stride &&
                                   ((max_ctx + L.pool_size - 1) / L.pool_size) < 65535 * 48;
        if (graph_mode) {
            const int N = L.idx_q_proj.rows;
            const int K = L.idx_q_proj.width;
            const int nwarps = (K >= 4096 || N <= 256) ? 8 : 4;
            dispatch_quant(L.idx_q_proj.type, [&](auto tag) {
                with_token_count(M, [&](auto nt) {
                    gemv_quant_multi_qsa_cond_kernel<decltype(tag)::value, decltype(nt)::value><<<N, dim3(32, nwarps), 0, qs>>>(
                        L.idx_q_proj.data, L.idx_q_proj.row_bytes, d_hidden.as<float>(), d_idx_q.as<float>(),
                        K, N, M, d_pos.as<int>(), L.pool_size, L.top_pools);
                });
            });
            qsa_q_norm_rope_kernel<<<dim3(L.index_heads, M), 32, 0, qs>>>(
                d_idx_q.as<float>(), L.d_idx_q_norm, d_rope_freq.as<float>(),
                L.index_heads, L.index_dim, rope_pairs, image_positions(), d_pos.as<int>(), 0, L.pool_size, L.top_pools, eps);
            if (use_hist_topk) {
                if (M == 2) {
                    qsa_score_pools_multi2_hist_kernel<<<96, dim3(32, 8), 0, qs>>>(
                        d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), pscores_buf.as<float>(),
                        d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim,
                        verify2_score_stride, d_qsa_hist.as<uint32_t>());
                } else {
                    qsa_score_pools_chunk_hist_kernel<<<dim3(48, M), dim3(32, 4), 0, qs>>>(
                        d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), pscores_buf.as<float>(),
                        d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim,
                        verify2_score_stride, d_qsa_hist.as<uint32_t>());
                }
                qsa_topk_find_pivot_multi_kernel<<<M, 256, 0, qs>>>(
                    d_qsa_hist.as<uint32_t>(), d_qsa_pivot.as<uint32_t>(),
                    d_pos.as<int>(), L.pool_size, L.top_pools,
                    vis_buf.as<int>(), usesel_buf.as<int>());
                qsa_topk_filter_multi_kernel<<<dim3(48, M), 256, 0, qs>>>(
                    pscores_buf.as<float>(), d_qsa_pivot.as<uint32_t>(),
                    d_qsa_gt_idx.as<int>(), d_qsa_eq_idx.as<int>(), d_qsa_eq_key.as<uint32_t>(),
                    d_pos.as<int>(), L.pool_size, L.top_pools,
                    verify2_score_stride, qsa_gt_stride, qsa_eq_stride);
                qsa_topk_finalize_multi_kernel<<<M, 256, 0, qs>>>(
                    d_qsa_pivot.as<uint32_t>(), d_qsa_gt_idx.as<int>(), d_qsa_eq_idx.as<int>(), d_qsa_eq_key.as<uint32_t>(),
                    d_pos.as<int>(), L.pool_size, L.top_pools,
                    qsa_gt_stride, qsa_eq_stride, selected_stride,
                    sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>());
            } else {
                qsa_score_pools_chunk_kernel<<<dim3(48, M), dim3(32, 4), 0, qs>>>(
                    d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), pscores_buf.as<float>(),
                    d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim, verify2_score_stride);
                qsa_topk_select_kernel<<<M, 256, 0, qs>>>(
                    pscores_buf.as<float>(), d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                    sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>(),
                    verify2_score_stride, selected_stride);
            }
        } else {
            const int pools = (start_pos_host + M) / L.pool_size;
            if (pools > L.top_pools) {
                if (qs == stream) {
                    dense_linear(L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), M);
                } else {
                    launch_hidden_proj_on_qs(L.idx_q_proj, d_idx_q.as<float>());
                }
                qsa_q_norm_rope_kernel<<<dim3(L.index_heads, M), 32, 0, qs>>>(
                    d_idx_q.as<float>(), L.d_idx_q_norm, d_rope_freq.as<float>(),
                    L.index_heads, L.index_dim, rope_pairs, image_positions(), d_pos.as<int>(), 0, L.pool_size, L.top_pools, eps);
                if (use_hist_topk && pools <= qsa_eq_stride) {
                    if (M == 2) {
                        const int sgrid = std::clamp(pools / 32, 1, 96);
                        qsa_score_pools_multi2_hist_kernel<<<sgrid, dim3(32, 8), 0, qs>>>(
                            d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), pscores_buf.as<float>(),
                            d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim,
                            pools, d_qsa_hist.as<uint32_t>());
                    } else {
                        qsa_score_pools_chunk_hist_kernel<<<dim3(std::clamp(pools / 64, 1, 48), M), dim3(32, 4), 0, qs>>>(
                            d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), pscores_buf.as<float>(),
                            d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim,
                            pools, d_qsa_hist.as<uint32_t>());
                    }
                    qsa_topk_find_pivot_multi_kernel<<<M, 256, 0, qs>>>(
                        d_qsa_hist.as<uint32_t>(), d_qsa_pivot.as<uint32_t>(),
                        d_pos.as<int>(), L.pool_size, L.top_pools,
                        vis_buf.as<int>(), usesel_buf.as<int>());
                    qsa_topk_filter_multi_kernel<<<dim3(std::clamp((pools + 255) / 256, 1, 48), M), 256, 0, qs>>>(
                        pscores_buf.as<float>(), d_qsa_pivot.as<uint32_t>(),
                        d_qsa_gt_idx.as<int>(), d_qsa_eq_idx.as<int>(), d_qsa_eq_key.as<uint32_t>(),
                        d_pos.as<int>(), L.pool_size, L.top_pools,
                        pools, qsa_gt_stride, qsa_eq_stride);
                    qsa_topk_finalize_multi_kernel<<<M, 256, 0, qs>>>(
                        d_qsa_pivot.as<uint32_t>(), d_qsa_gt_idx.as<int>(), d_qsa_eq_idx.as<int>(), d_qsa_eq_key.as<uint32_t>(),
                        d_pos.as<int>(), L.pool_size, L.top_pools,
                        qsa_gt_stride, qsa_eq_stride, selected_stride,
                        sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>());
                } else {
                    qsa_score_pools_chunk_kernel<<<dim3(std::clamp(pools / 64, 1, 48), M), dim3(32, 4), 0, qs>>>(
                        d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), pscores_buf.as<float>(),
                        d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim, pools);
                    qsa_topk_select_kernel<<<M, 256, 0, qs>>>(
                        pscores_buf.as<float>(), d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                        sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>(),
                        pools, selected_stride);
                }
            } else {
                qsa_topk_select_kernel<<<M, 256, 0, qs>>>(
                    nullptr, d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                    sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>(),
                    0, selected_stride);
            }
        }
    }

    // FP16 tensor-core / Split-KV attention for a multi-token chunk. The keys, values, queries and index keys
    // of the chunk are already computed. Returns false when the layer needs the FP32 kernels.
    bool run_attention_mma(GpuLayer& L, int M, int start_pos_host, bool graph_mode = false,
                           bool* attn_in_q8_out = nullptr, bool qsa_on_side_stream = false) {
        if (M < 2 || !attention_mma_fits(L)) return false;
        const int selected_stride = (L.top_pools + 1) * L.pool_size;
        const int cap = (selected_stride + 15) & ~15;
        const size_t rows = size_t(M) * attn_heads;
        const bool use_flash = !graph_mode && (M > 16) && (attn_head_dim <= 256) && (attn_head_dim % 16 == 0) &&
                               !env_flag("TINTERO_QWEN4_NO_FLASH_ATTN");
        const bool use_splitkv = !use_flash && attention_splitkv_fits();

        GpuBuf& sel_buf = graph_mode ? d_verify2_selected : d_chunk_selected;
        GpuBuf& vis_buf = graph_mode ? d_verify2_visible : d_chunk_visible;
        GpuBuf& usesel_buf = graph_mode ? d_verify2_use_selected : d_chunk_use_selected;
        GpuBuf& pscores_buf = graph_mode ? d_verify2_pool_scores : d_chunk_pool_scores;
        GpuBuf& partm_buf = graph_mode ? d_verify2_part_m : d_chunk_part_m;
        GpuBuf& partl_buf = graph_mode ? d_verify2_part_l : d_chunk_part_l;
        GpuBuf& parto_buf = graph_mode ? d_verify2_part_o : d_chunk_part_o;

        if (!graph_mode) {
            sel_buf.alloc(size_t(M) * selected_stride * sizeof(int));
            vis_buf.alloc(size_t(M) * sizeof(int));
            usesel_buf.alloc(size_t(M) * sizeof(int));
            if (!use_flash && !use_splitkv) {
                d_attn_scores.alloc(rows * cap * sizeof(float));
                d_attn_probs.alloc(rows * cap * sizeof(__half));
            }
            if (!use_splitkv) {
                d_qg_half.alloc(rows * 2 * attn_head_dim * sizeof(__half));
            }
        }

        if (qsa_on_side_stream) {
            check_cuda(cudaStreamWaitEvent(stream, qsa_join_ev, 0), "wait qsa_join_ev");
        } else if (M <= kSmallBatch) {
            if (!graph_mode) {
                const int pools = (start_pos_host + M) / L.pool_size;
                if (pools > L.top_pools) pscores_buf.alloc(size_t(M) * pools * sizeof(float));
            }
            launch_qsa_small_m(L, M, start_pos_host, graph_mode, selected_stride,
                               sel_buf, vis_buf, usesel_buf, pscores_buf, stream, false);
        } else {
            qsa_pool_update_chunk_kernel<<<1, 32, 0, stream>>>(
                d_idx_k.as<float>(), L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, image_positions(), d_pos.as<int>(), M, eps,
                snap_verifying(M) ? L.d_pool_sum_first.as<float>() : nullptr);
            const int pools = (start_pos_host + M) / L.pool_size;
            if (pools > L.top_pools) {
                dense_linear(L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), M);
                qsa_q_norm_rope_kernel<<<dim3(L.index_heads, M), 32, 0, stream>>>(
                    d_idx_q.as<float>(), L.d_idx_q_norm, d_rope_freq.as<float>(),
                    L.index_heads, L.index_dim, rope_pairs, image_positions(), d_pos.as<int>(), 0, L.pool_size, L.top_pools, eps);
                const size_t iq_count = size_t(M) * L.index_heads * L.index_dim;
                d_linear_half.alloc(iq_count * sizeof(__half));
                launch_float_to_half(d_idx_q.as<float>(), d_linear_half.as<__half>(), iq_count, stream);
                // Strip QSA pool dots + top-k selection together using exact stride=pools so
                // 128K-1M ctx prefill never spikes VRAM (caps raw dots at ~32 MiB and scores at ~8 MiB).
                const size_t per_query_raw = std::max<size_t>(1, size_t(L.index_heads) * pools * sizeof(float));
                const int m_strip = std::clamp<int>(static_cast<int>((size_t(32) << 20) / per_query_raw), 16, std::min(M, 256));
                d_qsa_raw_dots.alloc(size_t(m_strip) * L.index_heads * pools * sizeof(float));
                pscores_buf.alloc(size_t(m_strip) * pools * sizeof(float));
                const float alpha = 1.0f, beta = 0.0f;
                for (int m0 = 0; m0 < M; m0 += m_strip) {
                    const int mb = std::min(m_strip, M - m0);
                    check_cublas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, pools, mb * L.index_heads, L.index_dim,
                                              &alpha, L.d_pooled_keys.ptr, CUDA_R_16F, L.index_dim,
                                              d_linear_half.as<__half>() + size_t(m0) * L.index_heads * L.index_dim, CUDA_R_16F, L.index_dim,
                                              &beta, d_qsa_raw_dots.ptr, CUDA_R_32F, pools,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                 "cublasGemmEx qsa_score_pools");
                    qsa_relu_sum_heads_kernel<<<dim3((pools + 255) / 256, mb), 256, 0, stream>>>(
                        d_qsa_raw_dots.as<float>(), pscores_buf.as<float>(),
                        mb, L.index_heads, pools, pools);
                    qsa_topk_select_kernel<<<mb, 256, 0, stream>>>(
                        pscores_buf.as<float>(), d_pos.as<int>(), m0, L.pool_size, L.top_pools,
                        sel_buf.as<int>() + size_t(m0) * selected_stride,
                        vis_buf.as<int>() + m0,
                        usesel_buf.as<int>() + m0,
                        pools, selected_stride);
                }
            } else {
                qsa_topk_select_kernel<<<M, 256, 0, stream>>>(
                    nullptr, d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                    sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>(),
                    0, selected_stride);
            }
        }

        if (use_splitkv) {
            const int n_splits = (M >= 2 && M <= kSmallBatch)
                ? std::clamp(96 / (2 * attn_kv_heads), 1, kAttnSplitKVMax)
                : std::clamp(96 / (M * attn_kv_heads), 1, kAttnSplitKVMax);
            const size_t slots = rows * size_t(n_splits);
            if (!graph_mode) {
                partm_buf.alloc(slots * sizeof(float));
                partl_buf.alloc(slots * sizeof(float));
                parto_buf.alloc(slots * attn_head_dim * sizeof(float));
            }
            dispatch_kv([&](auto kv_tag) {
                constexpr KvMode KV = decltype(kv_tag)::value;
                attn_splitkv_decode_kernel<KV><<<dim3(attn_kv_heads, M, n_splits), 256, 0, stream>>>(
                    d_qg.as<float>(), L.d_k_cache.ptr, L.d_v_cache.ptr,
                    L.d_k_scales.ptr, L.d_v_scales.ptr,
                    sel_buf.as<int>(), vis_buf.as<int>(), usesel_buf.as<int>(),
                    partm_buf.as<float>(), partl_buf.as<float>(), parto_buf.as<float>(),
                    attn_heads, attn_kv_heads, selected_stride, n_splits);
                const bool fuse_attn_o_q8 = dense_opt_qfuse(is_sm89()) && attn_in_q8_out != nullptr &&
                                            tensor_cores && cc_major >= 8 && M >= 2 && M <= kSmallBatch &&
                                            L.attn_o.on_gpu && L.attn_o.type == QUANT_Q8_0 &&
                                            (L.attn_o.width == attn_heads * 256) && (L.attn_o.width % 256 == 0);
                if (fuse_attn_o_q8) {
                    const int a_blks = M * (L.attn_o.width >> 5);
                    d_small_q8.alloc(size_t(M) * L.attn_o.width * sizeof(int8_t));
                    d_small_ds.alloc(size_t(a_blks) * sizeof(__half2));
                }
                attn_splitkv_reduce_kernel<<<dim3(attn_heads, M), 256, 0, stream>>>(
                    partm_buf.as<float>(), partl_buf.as<float>(), parto_buf.as<float>(),
                    d_qg.as<float>(), d_attn_in.as<float>(), attn_heads, n_splits,
                    fuse_attn_o_q8 ? d_small_q8.as<int8_t>() : nullptr,
                    fuse_attn_o_q8 ? d_small_ds.as<__half2>() : nullptr);
                if (fuse_attn_o_q8) *attn_in_q8_out = true;
            });
            return true;
        }

        const int pools = (start_pos_host + M) / L.pool_size;
        const size_t qg_count = rows * 2 * attn_head_dim;
        launch_float_to_half(d_qg.as<float>(), d_qg_half.as<__half>(), qg_count, stream);
        dispatch_kv([&](auto kv_tag) {
            constexpr KvMode KV = decltype(kv_tag)::value;
            if (use_flash) {
                if (pools <= L.top_pools && M >= 8) {
                    attn_flash_dense_mma_kernel<KV><<<dim3((M + 3) / 4, attn_kv_heads), 128, 0, stream>>>(
                        d_qg_half.as<__half>(), d_qg.as<float>(), L.d_k_cache.ptr, L.d_v_cache.ptr,
                        L.d_k_scales.ptr, L.d_v_scales.ptr,
                        d_chunk_visible.as<int>(), d_attn_in.as<float>(),
                        M, attn_heads, attn_kv_heads, attn_head_dim);
                } else {
                    attn_flash_mma_kernel<KV><<<dim3(M, attn_kv_heads), 128, 0, stream>>>(
                        d_qg_half.as<__half>(), d_qg.as<float>(), L.d_k_cache.ptr, L.d_v_cache.ptr,
                        L.d_k_scales.ptr, L.d_v_scales.ptr,
                        d_chunk_selected.as<int>(), d_chunk_visible.as<int>(), d_chunk_use_selected.as<int>(),
                        d_attn_in.as<float>(), attn_heads, attn_kv_heads, attn_head_dim, selected_stride);
                }
                return;
            }
            // A few queries, as when verifying a draft, spread over more blocks each.
            const bool few = M <= kSmallBatch;
            attn_mma_scores_kernel<KV><<<dim3(attn_kv_heads, M, few ? 16 : 1), dim3(32, 8), 0, stream>>>(
                d_qg_half.as<__half>(), L.d_k_cache.ptr, L.d_k_scales.ptr, d_chunk_selected.as<int>(),
                d_chunk_visible.as<int>(), d_chunk_use_selected.as<int>(), d_attn_scores.as<float>(),
                attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
            attn_softmax_kernel<<<dim3(attn_heads, M), 256, 0, stream>>>(
                d_attn_scores.as<float>(), d_chunk_visible.as<int>(), d_attn_probs.as<__half>(), attn_heads, cap);
            attn_mma_values_kernel<KV><<<dim3(attn_kv_heads, M, few ? attn_head_dim / 16 : 1), dim3(32, few ? 1 : 8), 0, stream>>>(
                d_attn_probs.as<__half>(), L.d_v_cache.ptr, L.d_v_scales.ptr, d_chunk_selected.as<int>(),
                d_chunk_visible.as<int>(), d_chunk_use_selected.as<int>(), d_qg.as<float>(), d_attn_in.as<float>(),
                attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
        });
        return true;
    }

    // While verifying a draft: save the pooled-key sum as token m (0..M-2) left it.
    void keep_pool_sum(GpuLayer& L, int m, int M) {
        if (!snap_verifying(M) || m + 1 >= M || !L.d_pool_sum_first.ptr) return;
        check_cuda(cudaMemcpyAsync(L.d_pool_sum_first.as<uint8_t>() + size_t(m) * L.d_pool_sum.bytes,
                                   L.d_pool_sum.ptr, L.d_pool_sum.bytes,
                                   cudaMemcpyDeviceToDevice, stream), "keep pooled-key sum");
    }

    void run_attention(GpuLayer& L, int M, int start_pos_host, bool graph_mode) {
        const bool use_qsa_stream = dense_opt_qsa_stream(is_sm89()) && qsa_stream != nullptr &&
                                    M >= 2 && M <= kSmallBatch && L.pool_size > 0 &&
                                    attention_mma_fits(L) && attention_splitkv_fits() &&
                                    L.idx_k_proj.on_gpu && L.idx_q_proj.on_gpu &&
                                    !L.idx_k_proj.lora && !L.idx_q_proj.lora &&
                                    L.idx_k_proj.width == width && L.idx_q_proj.width == width;
        if (use_qsa_stream) {
            const int selected_stride = (L.top_pools + 1) * L.pool_size;
            GpuBuf& sel_buf = graph_mode ? d_verify2_selected : d_chunk_selected;
            GpuBuf& vis_buf = graph_mode ? d_verify2_visible : d_chunk_visible;
            GpuBuf& usesel_buf = graph_mode ? d_verify2_use_selected : d_chunk_use_selected;
            GpuBuf& pscores_buf = graph_mode ? d_verify2_pool_scores : d_chunk_pool_scores;
            if (!graph_mode) {
                sel_buf.alloc(size_t(M) * selected_stride * sizeof(int));
                vis_buf.alloc(size_t(M) * sizeof(int));
                usesel_buf.alloc(size_t(M) * sizeof(int));
                const int pools = (start_pos_host + M) / L.pool_size;
                if (pools > L.top_pools) pscores_buf.alloc(size_t(M) * pools * sizeof(float));
            }
            if (tensor_cores && cc_major >= 8 && (width % 256 == 0) &&
                (L.attn_q.type == QUANT_Q8_0 || L.attn_k.type == QUANT_Q8_0 || L.attn_v.type == QUANT_Q8_0 ||
                 L.idx_k_proj.type == QUANT_Q8_0 || L.idx_q_proj.type == QUANT_Q8_0)) {
                ensure_hidden_q8(M);
            }
            check_cuda(cudaEventRecord(qsa_fork_ev, stream), "record qsa_fork_ev");
            check_cuda(cudaStreamWaitEvent(qsa_stream, qsa_fork_ev, 0), "wait qsa_fork_ev");
            launch_qsa_small_m(L, M, start_pos_host, graph_mode, selected_stride,
                               sel_buf, vis_buf, usesel_buf, pscores_buf, qsa_stream, true);
            check_cuda(cudaEventRecord(qsa_join_ev, qsa_stream), "record qsa_join_ev");
        }

        dense_linear(L.attn_q, d_hidden.as<float>(), d_qg.as<float>(), M);
        dense_linear(L.attn_k, d_hidden.as<float>(), d_k.as<float>(), M);
        dense_linear(L.attn_v, d_hidden.as<float>(), d_v.as<float>(), M);

        if (kv_mode == KvMode::Q4) {
            attn_k_store_chunk_q4_kernel<<<dim3(attn_kv_heads, M), 32, 0, stream>>>(
                d_k.as<float>(), d_v.as<float>(), L.d_k_norm, d_rope_freq.as<float>(),
                L.d_k_cache.as<uint8_t>(), L.d_v_cache.as<uint8_t>(),
                L.d_k_scales.as<__half2>(), L.d_v_scales.as<__half2>(),
                attn_kv_heads, attn_head_dim, rope_pairs, image_positions(), d_pos.as<int>(), eps);
        } else if (kv_mode == KvMode::Q8) {
            attn_k_store_chunk_q8_kernel<<<dim3(attn_kv_heads, M), 32, 0, stream>>>(
                d_k.as<float>(), d_v.as<float>(), L.d_k_norm, d_rope_freq.as<float>(),
                L.d_k_cache.as<int8_t>(), L.d_v_cache.as<int8_t>(),
                L.d_k_scales.as<__half>(), L.d_v_scales.as<__half>(),
                attn_kv_heads, attn_head_dim, rope_pairs, image_positions(), d_pos.as<int>(), eps);
        } else {
            attn_k_store_chunk_kernel<<<dim3(attn_kv_heads, M), 32, 0, stream>>>(
                d_k.as<float>(), d_v.as<float>(), L.d_k_norm, d_rope_freq.as<float>(),
                L.d_k_cache.as<__half>(), L.d_v_cache.as<__half>(),
                attn_kv_heads, attn_head_dim, rope_pairs, image_positions(), d_pos.as<int>(), eps);
        }

        attn_q_norm_rope_chunk_kernel<<<dim3(attn_heads, M), 32, 0, stream>>>(
            d_qg.as<float>(), L.d_q_norm, d_rope_freq.as<float>(),
            attn_heads, attn_head_dim, rope_pairs, image_positions(), d_pos.as<int>(), eps);

        if (L.pool_size > 0 && !use_qsa_stream) {
            dense_linear(L.idx_k_proj, d_hidden.as<float>(), d_idx_k.as<float>(), M);
        }

        bool attn_in_q8_ready = false;
        if (M == 1) {
            if (L.pool_size > 0) {
                qsa_pool_update_kernel<<<1, 32, 0, stream>>>(
                    d_idx_k.as<float>(), L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                    L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, image_positions(), d_pos.as<int>(), 0, eps);

                if (graph_mode) {
                    const int N = L.idx_q_proj.rows;
                    const int K = L.idx_q_proj.width;
                    const int nwarps = (K >= 4096 || N <= 256) ? 8 : 4;
                    dispatch_quant(L.idx_q_proj.type, [&](auto tag) {
                        gemv_quant_qsa_cond_kernel<decltype(tag)::value><<<N, dim3(32, nwarps), 0, stream>>>(
                            L.idx_q_proj.data, L.idx_q_proj.row_bytes, d_hidden.as<float>(), d_idx_q.as<float>(),
                            K, N, d_pos.as<int>(), L.pool_size, L.top_pools);
                    });
                } else if ((start_pos_host + 1) / L.pool_size > L.top_pools) {
                    launch_linear(cublas, L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), 1, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
                }

                qsa_q_norm_rope_kernel<<<L.index_heads, 32, 0, stream>>>(
                    d_idx_q.as<float>(), L.d_idx_q_norm, d_rope_freq.as<float>(),
                    L.index_heads, L.index_dim, rope_pairs, image_positions(), d_pos.as<int>(), 0, L.pool_size, L.top_pools, eps);
                if (L.top_pools <= 2048) {
                    qsa_score_pools_kernel<<<96, dim3(32, 8), 0, stream>>>(
                        d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), d_pool_scores.as<float>(),
                        d_pos.as<int>(), 0, L.pool_size, L.top_pools, L.index_heads, L.index_dim,
                        d_qsa_hist.as<uint32_t>());
                    qsa_topk_find_pivot_kernel<<<1, 256, 0, stream>>>(
                        d_qsa_hist.as<uint32_t>(), d_qsa_pivot.as<uint32_t>(),
                        d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                        d_visible.as<int>(), d_use_selected.as<int>());
                    qsa_topk_filter_kernel<<<48, 256, 0, stream>>>(
                        d_pool_scores.as<float>(), d_qsa_pivot.as<uint32_t>(),
                        d_qsa_gt_idx.as<int>(), d_qsa_eq_idx.as<int>(), d_qsa_eq_key.as<uint32_t>(),
                        d_pos.as<int>(), 0, L.pool_size, L.top_pools);
                    qsa_topk_finalize_kernel<<<1, 256, 0, stream>>>(
                        d_qsa_pivot.as<uint32_t>(), d_qsa_gt_idx.as<int>(), d_qsa_eq_idx.as<int>(), d_qsa_eq_key.as<uint32_t>(),
                        d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>());
                } else {
                    qsa_score_pools_kernel<<<96, dim3(32, 8), 0, stream>>>(
                        d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), d_pool_scores.as<float>(),
                        d_pos.as<int>(), 0, L.pool_size, L.top_pools, L.index_heads, L.index_dim);
                    qsa_topk_select_kernel<<<1, 256, 0, stream>>>(
                        d_pool_scores.as<float>(), d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>());
                }
            } else {
                qsa_topk_select_kernel<<<1, 256, 0, stream>>>(
                    d_pool_scores.as<float>(), d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                    d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>());
            }
            if (attention_splitkv_fits()) {
                const int n_splits = kAttnSplitKVMax;
                dispatch_kv([&](auto kv_tag) {
                    constexpr KvMode KV = decltype(kv_tag)::value;
                    attn_splitkv_decode_kernel<KV><<<dim3(attn_kv_heads, 1, n_splits), 256, 0, stream>>>(
                        d_qg.as<float>(), L.d_k_cache.ptr, L.d_v_cache.ptr,
                        L.d_k_scales.ptr, L.d_v_scales.ptr,
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>(),
                        d_step_part_m.as<float>(), d_step_part_l.as<float>(), d_step_part_o.as<float>(),
                        attn_heads, attn_kv_heads, 0, n_splits);
                    attn_splitkv_reduce_kernel<<<dim3(attn_heads, 1), 256, 0, stream>>>(
                        d_step_part_m.as<float>(), d_step_part_l.as<float>(), d_step_part_o.as<float>(),
                        d_qg.as<float>(), d_attn_in.as<float>(), attn_heads, n_splits);
                });
            } else if (attention_mma_fits(L)) {
                // Buffers of its own, allocated at start: the decode graph keeps their addresses.
                const int selected_stride = (L.top_pools + 1) * L.pool_size;
                const int cap = (selected_stride + 15) & ~15;
                const size_t qg_count = size_t(attn_heads) * 2 * attn_head_dim;
                float_to_half_kernel<<<(qg_count + 255) / 256, 256, 0, stream>>>(
                    d_qg.as<float>(), d_step_qg_half.as<__half>(), qg_count);
                // One query: spread its key tiles and value columns over many blocks.
                dispatch_kv([&](auto kv_tag) {
                    constexpr KvMode KV = decltype(kv_tag)::value;
                    attn_mma_scores_kernel<KV><<<dim3(attn_kv_heads, 1, 16), dim3(32, 8), 0, stream>>>(
                        d_step_qg_half.as<__half>(), L.d_k_cache.ptr, L.d_k_scales.ptr, d_selected_pos.as<int>(),
                        d_visible.as<int>(), d_use_selected.as<int>(), d_step_scores.as<float>(),
                        attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
                    attn_softmax_kernel<<<dim3(attn_heads, 1), 256, 0, stream>>>(
                        d_step_scores.as<float>(), d_visible.as<int>(), d_step_probs.as<__half>(), attn_heads, cap);
                    attn_mma_values_kernel<KV><<<dim3(attn_kv_heads, 1, attn_head_dim / 16), dim3(32, 1), 0, stream>>>(
                        d_step_probs.as<__half>(), L.d_v_cache.ptr, L.d_v_scales.ptr, d_selected_pos.as<int>(),
                        d_visible.as<int>(), d_use_selected.as<int>(), d_qg.as<float>(), d_attn_in.as<float>(),
                        attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
                });
            } else {
                dispatch_kv([&](auto kv_tag) {
                    constexpr KvMode KV = decltype(kv_tag)::value;
                    gqa_attention_decode_kernel<KV><<<attn_heads, 256, 0, stream>>>(
                        d_qg.as<float>(), L.d_k_cache.ptr, L.d_v_cache.ptr,
                        L.d_k_scales.ptr, L.d_v_scales.ptr,
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>(),
                        d_attn_in.as<float>(), attn_heads, attn_kv_heads, attn_head_dim);
                });
            }
        } else if (run_attention_mma(L, M, start_pos_host, graph_mode, &attn_in_q8_ready, use_qsa_stream)) {
        } else {
            const bool any_sparse = (L.pool_size > 0) && ((start_pos_host + M) / L.pool_size > L.top_pools);
            if (!any_sparse) {
                if (L.pool_size > 0) {
                    for (int m = 0; m < M; ++m) {
                        qsa_pool_update_kernel<<<1, 32, 0, stream>>>(
                            d_idx_k.as<float>() + size_t(m) * L.index_dim,
                            L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                            L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, image_positions(), d_pos.as<int>(), m, eps);
                        keep_pool_sum(L, m, M);
                    }
                }
                dispatch_kv([&](auto kv_tag) {
                    constexpr KvMode KV = decltype(kv_tag)::value;
                    gqa_attention_dense_chunk_kernel<KV><<<dim3(attn_heads, M), 256, 0, stream>>>(
                        d_qg.as<float>(), L.d_k_cache.ptr, L.d_v_cache.ptr,
                        L.d_k_scales.ptr, L.d_v_scales.ptr,
                        d_attn_in.as<float>(), attn_heads, attn_kv_heads, attn_head_dim, start_pos_host);
                });
            } else {
                launch_linear(cublas, L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
                const size_t qg_stride = size_t(2) * attn_heads * attn_head_dim;
                const size_t out_stride = size_t(attn_heads) * attn_head_dim;
                for (int m = 0; m < M; ++m) {
                    qsa_pool_update_kernel<<<1, 32, 0, stream>>>(
                        d_idx_k.as<float>() + size_t(m) * L.index_dim,
                        L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                        L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, image_positions(), d_pos.as<int>(), m, eps);
                    keep_pool_sum(L, m, M);
                    float* iq_m = d_idx_q.as<float>() + size_t(m) * L.index_heads * L.index_dim;
                    qsa_q_norm_rope_kernel<<<L.index_heads, 32, 0, stream>>>(
                        iq_m, L.d_idx_q_norm, d_rope_freq.as<float>(),
                        L.index_heads, L.index_dim, rope_pairs, image_positions(), d_pos.as<int>(), m, L.pool_size, L.top_pools, eps);
                    qsa_score_pools_kernel<<<256, dim3(32, 4), 0, stream>>>(
                        iq_m, L.d_pooled_keys.as<__half>(), d_pool_scores.as<float>(),
                        d_pos.as<int>(), m, L.pool_size, L.top_pools, L.index_heads, L.index_dim);
                    qsa_topk_select_kernel<<<1, 256, 0, stream>>>(
                        d_pool_scores.as<float>(), d_pos.as<int>(), m, L.pool_size, L.top_pools,
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>());
                    dispatch_kv([&](auto kv_tag) {
                        constexpr KvMode KV = decltype(kv_tag)::value;
                        gqa_attention_decode_kernel<KV><<<attn_heads, 256, 0, stream>>>(
                            d_qg.as<float>() + size_t(m) * qg_stride,
                            L.d_k_cache.ptr, L.d_v_cache.ptr,
                            L.d_k_scales.ptr, L.d_v_scales.ptr,
                            d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>(),
                            d_attn_in.as<float>() + size_t(m) * out_stride,
                            attn_heads, attn_kv_heads, attn_head_dim);
                    });
                }
            }
        }
        if (attn_in_q8_ready) {
            launch_gemv_q8_0_q8_1_multi(L.attn_o, L.attn_o.data, d_small_q8.as<int8_t>(), d_small_ds.as<__half2>(),
                                        d_block_out.as<float>(), M, stream, is_sm89());
            add_lora(L.attn_o, d_attn_in.as<float>(), d_block_out.as<float>(), L.attn_o.rows, M);
        } else {
            dense_linear(L.attn_o, d_attn_in.as<float>(), d_block_out.as<float>(), M);
        }
    }

    bool cold_prune_for_layer(int layer_id, int M) const {
        if (M > kSmallBatch || layer_id >= n_layers) return false;
        if (cold_min <= 0 && cold_cap <= 0 && cold_mass <= 0.0f) return false;
        if (layer_id < cold_first_layer) return false;
        if (layer_id >= n_layers - cold_last_pad) return false;
        return true;
    }

    void run_adapted_experts(const GpuLayer& L, int M, const int* slots_of) {
        const int slots = M * k_used;
        const auto* ids = d_exp_ids.as<int>();
        const auto* hidden = d_hidden.as<float>();
        auto* projected = (active_lora_scratch ? active_lora_scratch->moe : d_lora_moe).as<float>();
        auto* mid = d_moe_mid.as<float>();
        const auto project = [&](const TensorView& tv, const float* x, float* y, int stride, int repeat) {
            projection_rows<false>(tv.type, tv.data, tv.row_bytes, tv.expert_bytes, x, y,
                                   tv.width, tv.rows, stride, slots, repeat, ids, slots_of);
            add_lora(tv, x, y, stride, slots, repeat, ids);
        };
        if (L.moe_fused) {
            project(L.gate_up_exps, hidden, projected, 2 * ff_dim, k_used);
        } else {
            project(L.gate_exps, hidden, projected, 2 * ff_dim, k_used);
            project(L.up_exps, hidden, projected + ff_dim, 2 * ff_dim, k_used);
        }
        const size_t count = size_t(slots) * ff_dim;
        lora_moe_swiglu_kernel<<<(count + 255) / 256, 256, 0, stream>>>(projected, mid, ff_dim, count);
        project(L.down_exps, mid, projected, width, 1);
        moe_reduce_parts_kernel<<<dim3((width + 255) / 256, M), 256, 0, stream>>>(
            projected, d_exp_w.as<float>(), d_shexp_out.as<float>(), d_shexp_logit.as<float>(),
            d_block_out.as<float>(), width, k_used, M);
    }

    void run_moe(GpuLayer& L, int M, bool graph_mode = false, bool batch_decode = false, bool batch_verify = false) {
        const bool cached = (cache.total_rows > 0 && L.slot_of() != nullptr);
        // While a cache-mode graph is captured the host is out of the loop: see moe_graph_rows_kernel.
        const bool graph_rows = cached && capturing_cache_graph;
        const bool use_cache = cached && !graph_rows && !window_layer_prefetched;
        const int* slots_of = graph_rows ? d_graph_rows.as<int>() : L.slot_of();
        const bool expert_lora = L.gate_up_exps.lora || L.gate_exps.lora || L.up_exps.lora || L.down_exps.lora;
        const bool cold_prune = use_cache && !graph_mode && cold_prune_for_layer(L.id, M);
        const bool use_slab = zero_copy_slabs_ready && use_cache && !expert_lora && !cold_prune && !batch_decode && !batch_verify &&
                              (M <= kSmallBatch) && (d_moe_plan.ptr != nullptr) && (k_used <= kMaxTopExperts) &&
                              (L.id < kMaxDoorbellLayers) &&
                              (L.moe_fused || L.gate_exps.type == L.up_exps.type);
        const bool use_doorbell = !use_slab && doorbell_active_pass && use_cache && !expert_lora && !cold_prune && !batch_verify &&
                                  (M <= kSmallBatch) && (h_doorbell != nullptr) && (L.id < kMaxDoorbellLayers);
        // A cache-mode graph runs the hit pass alone, so its arithmetic is that of a step
        // without misses on the host-driven path.
        const bool use_overlap = !use_slab && !use_doorbell && cached && !expert_lora && !batch_verify && (M <= kSmallBatch) &&
                                 (graph_rows ? split_hit_overlap
                                             : (!graph_mode && (cold_prune || (split_hit_overlap && !batch_decode))));
        const bool use_grouped_overlap = grouped_moe && !batch_decode && !batch_verify && !graph_rows && !cold_prune && (M >= 2) && (M <= kSmallBatch) &&
                                         (d_moe_plan.ptr != nullptr) && (k_used <= kMaxTopExperts);
        auto project = [&](const TensorView& tv, const float* x, float* y) {
            // Keep the serial projection arithmetic for routing and the shared expert.
            if (batch_decode) {
                for (int row = 0; row < M; ++row)
                    dense_linear(tv, x + row * tv.width, y + row * tv.rows, 1);
            } else if (batch_verify && M > kSmallBatch) {
                for (int off = 0; off < M; off += kSmallBatch) {
                    const int cnt = std::min(kSmallBatch, M - off);
                    dense_linear(tv, x + size_t(off) * tv.width, y + size_t(off) * tv.rows, cnt);
                }
            } else {
                dense_linear(tv, x, y, M);
            }
        };
        const bool fuse_router_shexp = !batch_decode && !batch_verify && dense_opt_qfuse(is_sm89()) && M >= 2 && M <= kSmallBatch &&
                                       L.gate_inp.on_gpu && L.gate_inp_shexp.on_gpu &&
                                       L.gate_inp.type == L.gate_inp_shexp.type &&
                                       L.gate_inp.width == L.gate_inp_shexp.width &&
                                       L.gate_inp_shexp.rows == 1 && !L.gate_inp.lora && !L.gate_inp_shexp.lora &&
                                       L.gate_inp.rows <= 1024 && L.gate_inp.width >= 1024 &&
                                       !(tensor_cores && cc_major >= 8 && L.gate_inp.type == QUANT_Q8_0 && (L.gate_inp.width % 256 == 0));
        if (fuse_router_shexp) {
            const int K = L.gate_inp.width;
            const int N = L.gate_inp.rows;
            const int warps = (K >= 4096 || N <= 256) ? 8 : 4;
            dispatch_quant(L.gate_inp.type, [&](auto tag) {
                with_token_count(M, [&](auto nt) {
                    gemv_quant_multi_aux_kernel<decltype(tag)::value, decltype(nt)::value><<<N + 1, dim3(32, warps), 0, stream>>>(
                        L.gate_inp.data, L.gate_inp.row_bytes,
                        L.gate_inp_shexp.data, L.gate_inp_shexp.row_bytes,
                        d_hidden.as<float>(), d_router_logits.as<float>(), d_shexp_logit.as<float>(), K, N, M);
                });
            });
        } else {
            project(L.gate_inp, d_hidden.as<float>(), d_router_logits.as<float>());
        }
        moe_route_topk_batch_kernel<<<M, 256, 0, stream>>>(
            d_router_logits.as<float>(), n_experts, k_used, d_exp_ids.as<int>(), d_exp_w.as<float>());

        const size_t count = size_t(M) * k_used;
        if (graph_rows) {
            moe_graph_rows_kernel<<<1, static_cast<int>(((count + 31) / 32) * 32), 0, stream>>>(
                d_exp_ids.as<int>(), L.slot_of(), d_graph_rows.as<int>(),
                d_graph_status.as<int>() + 1 + size_t(L.id) * kGraphRouteStride, d_graph_status.as<int>(),
                static_cast<int>(count), n_experts);
        }
        if (use_slab) {
            moe_plan_slab_kernel<<<1, 64, 0, stream>>>(
                d_exp_ids.as<int>(), L.slot_of(),
                d_slab_ptrs.as<const uint8_t*>() + size_t(L.id) * n_experts,
                d_round_all_experts.as<int>() + size_t(L.id) * kMaxMoePlanSlots,
                d_moe_plan.as<MoeLayerPlan>(), static_cast<int>(count));
        } else if (use_doorbell) {
            moe_plan_hits_doorbell_kernel<<<1, 64, 0, stream>>>(
                d_exp_ids.as<int>(), L.slot_of(), d_hit_rows.as<int>(),
                d_round_all_experts.as<int>() + size_t(L.id) * kMaxMoePlanSlots,
                d_moe_plan.as<MoeLayerPlan>(), &d_doorbell->layers[L.id],
                d_round_seq.as<uint32_t>(), static_cast<int>(count));
        } else if (use_overlap) {
            if (use_grouped_overlap) {
                moe_plan_hits_doorbell_kernel<<<1, 64, 0, stream>>>(
                    d_exp_ids.as<int>(), L.slot_of(), d_hit_rows.as<int>(), nullptr,
                    d_moe_plan.as<MoeLayerPlan>(), nullptr, nullptr, static_cast<int>(count));
            } else {
                const int snap_threads = static_cast<int>(((count + 31) / 32) * 32);
                moe_snapshot_hits_kernel<<<1, snap_threads, 0, stream>>>(
                    d_exp_ids.as<int>(), L.slot_of(), d_hit_rows.as<int>(), static_cast<int>(count));
            }
        }

        // Start copying routed expert IDs (and weights if cold pruning) to host immediately on
        // copy_stream so the GPU runs the shared expert + VRAM-resident hits in parallel while
        // the CPU schedules miss uploads.
        if (use_cache && !use_slab && !use_doorbell) {
            if (count > route_ids_capacity) {
                if (h_route_ids) cudaFreeHost(h_route_ids);
                check_cuda(cudaMallocHost(&h_route_ids, count * sizeof(int)), "allocate routed expert ids");
                route_ids_capacity = count;
            }
            if (cold_prune && count > route_w_capacity) {
                if (h_route_w) cudaFreeHost(h_route_w);
                check_cuda(cudaMallocHost(&h_route_w, count * sizeof(float)), "allocate routed expert weights");
                route_w_capacity = count;
            }
            check_cuda(cudaEventRecord(route_ready_ev, stream), "record route_ready");
            check_cuda(cudaStreamWaitEvent(copy_stream, route_ready_ev, 0), "wait route_ready");
            check_cuda(cudaMemcpyAsync(h_route_ids, d_exp_ids.ptr, count * sizeof(int),
                                       cudaMemcpyDeviceToHost, copy_stream), "copy routed experts");
            if (cold_prune) {
                check_cuda(cudaMemcpyAsync(h_route_w, d_exp_w.ptr, count * sizeof(float),
                                           cudaMemcpyDeviceToHost, copy_stream), "copy routed weights");
            }
            check_cuda(cudaEventRecord(route_d2h_ev, copy_stream), "record route_d2h");
        }

        if (!fuse_router_shexp) {
            project(L.gate_inp_shexp, d_hidden.as<float>(), d_shexp_logit.as<float>());
        }
        if ((M == 1 || batch_decode) && !L.gate_shexp.lora && !L.up_shexp.lora &&
            L.gate_shexp.on_gpu && L.up_shexp.on_gpu && L.gate_shexp.type == L.up_shexp.type) {
            const int nwarps = (width >= 4096 || sh_ff_dim <= 256) ? 8 : 4;
            dispatch_quant(L.gate_shexp.type, [&](auto tag) {
                for (int row = 0; row < M; ++row) {
                    shexp_fused_gate_up_swiglu_kernel<decltype(tag)::value><<<sh_ff_dim, dim3(32, nwarps), 0, stream>>>(
                        L.gate_shexp.data, L.gate_shexp.row_bytes, L.up_shexp.data, L.up_shexp.row_bytes,
                        d_hidden.as<float>() + row * width, d_shexp_g.as<float>() + row * sh_ff_dim, width, sh_ff_dim);
                }
            });
        } else if (!batch_decode && dense_opt_qfuse(is_sm89()) && M >= 2 && (M <= kSmallBatch || batch_verify) && tensor_cores && cc_major >= 8 &&
                   !L.gate_shexp.lora && !L.up_shexp.lora &&
                   L.gate_shexp.on_gpu && L.up_shexp.on_gpu &&
                   L.gate_shexp.type == QUANT_Q8_0 && L.up_shexp.type == QUANT_Q8_0 &&
                   L.gate_shexp.width == width && L.up_shexp.width == width && (width % 256 == 0) &&
                   ((reinterpret_cast<uintptr_t>(L.gate_shexp.data) & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(L.up_shexp.data) & 3) == 0)) {
            ensure_hidden_q8(M);
            for (int off = 0; off < M; off += kSmallBatch) {
                const int cnt = std::min(kSmallBatch, M - off);
                if (cnt >= 2) {
                    with_exact_token_count_2_8(cnt, [&](auto nt) {
                        shexp_fused_gate_up_swiglu_q8_multi_kernel<decltype(nt)::value><<<sh_ff_dim, dim3(32, 4), 0, stream>>>(
                            L.gate_shexp.data, L.gate_shexp.row_bytes,
                            L.up_shexp.data, L.up_shexp.row_bytes,
                            d_hidden_q8.as<int8_t>() + size_t(off) * width,
                            d_hidden_ds.as<__half2>() + size_t(off) * (width >> 5),
                            d_shexp_g.as<float>() + size_t(off) * sh_ff_dim, width, sh_ff_dim);
                    });
                } else {
                    const int nwarps = (width >= 4096 || sh_ff_dim <= 256) ? 8 : 4;
                    shexp_fused_gate_up_swiglu_kernel<QUANT_Q8_0><<<sh_ff_dim, dim3(32, nwarps), 0, stream>>>(
                        L.gate_shexp.data, L.gate_shexp.row_bytes, L.up_shexp.data, L.up_shexp.row_bytes,
                        d_hidden.as<float>() + size_t(off) * width, d_shexp_g.as<float>() + size_t(off) * sh_ff_dim, width, sh_ff_dim);
                }
            }
        } else {
            project(L.gate_shexp, d_hidden.as<float>(), d_shexp_g.as<float>());
            project(L.up_shexp, d_hidden.as<float>(), d_shexp_u.as<float>());
            const int n_sh = M * sh_ff_dim;
            swiglu_inplace_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(d_shexp_g.as<float>(), d_shexp_u.as<float>(), n_sh);
        }
        if (!batch_decode && dense_opt_qfuse(is_sm89()) && M >= 2 && (M <= kSmallBatch || batch_verify) && tensor_cores && cc_major >= 8 &&
            !L.down_shexp.lora && L.down_shexp.on_gpu && L.down_shexp.type == QUANT_Q8_0 &&
            L.down_shexp.width == 512) {
            for (int off = 0; off < M; off += kSmallBatch) {
                const int cnt = std::min(kSmallBatch, M - off);
                if (cnt >= 2) {
                    with_exact_token_count_2_8(cnt, [&](auto nt) {
                        shexp_down_q8_smem_multi_kernel<decltype(nt)::value><<<(L.down_shexp.rows + 3) / 4, dim3(32, 4), 0, stream>>>(
                            L.down_shexp.data, L.down_shexp.row_bytes,
                            d_shexp_g.as<float>() + size_t(off) * sh_ff_dim,
                            d_shexp_out.as<float>() + size_t(off) * width, L.down_shexp.rows);
                    });
                } else {
                    dense_linear(L.down_shexp, d_shexp_g.as<float>() + size_t(off) * sh_ff_dim,
                                 d_shexp_out.as<float>() + size_t(off) * width, 1);
                }
            }
        } else {
            project(L.down_shexp, d_shexp_g.as<float>(), d_shexp_out.as<float>());
        }

        const TensorView& gate_tv = L.moe_fused ? L.gate_up_exps : L.gate_exps;
        const TensorView& up_tv = L.moe_fused ? L.gate_up_exps : L.up_exps;
        const uint8_t* up_exps_data = L.moe_fused ? (gate_tv.data + size_t(ff_dim) * gate_tv.row_bytes) : up_tv.data;
        // Gate/up read RMSNorm'd hidden (well-conditioned for Q8_1 __dp4a, already quantized for Q8_0 shexp).
        // Down stays in exact FP32 to avoid quantizing outlier-heavy post-SwiGLU activations.
        const bool iq_dp4a_gate_up = !batch_decode && tensor_cores && (cc_major >= 8) && !env_flag("TINTERO_QWEN4_MOE_FP16") &&
                                     (width % 256 == 0) && gate_tv.type == up_tv.type &&
                                     (iq_lowbit::is_type(gate_tv.type) ||
                                      (is_iq_dp4a_type(gate_tv.type) && dense_k_q8_enabled(width)));
        const bool q4k_dp4a_gate_up = !batch_decode && (M >= 2) && tensor_cores && (cc_major >= 8) && !env_flag("TINTERO_QWEN4_MOE_FP16") &&
                                      (width % 256 == 0) && gate_tv.type == QUANT_Q4_K && up_tv.type == QUANT_Q4_K &&
                                      (L.down_exps.type == QUANT_Q4_K || dense_k_q8_enabled(width));

        auto launch_grouped_hit = [&](int slots) {
            if (iq_dp4a_gate_up || q4k_dp4a_gate_up) ensure_hidden_q8(M);
            auto run_for = [&](auto max_nt_tag) {
                constexpr int MAX_NT = decltype(max_nt_tag)::value;
                if (iq_dp4a_gate_up) {
                    dispatch_quant(gate_tv.type, [&](auto tag) {
                        using Q = decltype(tag);
                        if constexpr (is_iq_dp4a_type(Q::value)) {
                            moe_gate_up_grouped_hit_iq_q8_kernel<Q::value, MAX_NT>
                                <<<dim3((ff_dim + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                                    gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                                    up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                                    d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                    d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                        }
                    });
                } else if (q4k_dp4a_gate_up) {
                    moe_gate_up_grouped_hit_q4k_q8_kernel<MAX_NT>
                        <<<dim3((ff_dim + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                            gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                            up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                            d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                } else if (L.moe_fused) {
                    dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                        moe_fused_gate_up_grouped_hit_kernel<decltype(tag)::value, MAX_NT>
                            <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                                L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                                d_hidden.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(),
                                width, ff_dim, k_used, share_gate_up_input);
                    });
                } else {
                    dispatch_quant(L.gate_exps.type, [&](auto tag) {
                        moe_sep_gate_up_grouped_hit_kernel<decltype(tag)::value, MAX_NT>
                            <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                                L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                                L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                                d_hidden.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(),
                                width, ff_dim, k_used, share_gate_up_input);
                    });
                }
                const bool down_iq_q8 = doorbell_down_q8_opt && !batch_decode && tensor_cores && (cc_major >= 8) &&
                                        !env_flag("TINTERO_QWEN4_MOE_FP16") && (ff_dim % 256 == 0) &&
                                        is_iq_dp4a_type(L.down_exps.type);
                const bool down_q4k_q8 = doorbell_down_q8_opt && !batch_decode && tensor_cores && (cc_major >= 8) &&
                                         !env_flag("TINTERO_QWEN4_MOE_FP16") && (ff_dim % 256 == 0) &&
                                         L.down_exps.type == QUANT_Q4_K;
                if (down_iq_q8 || down_q4k_q8) {
                    const int m_blks = slots * (ff_dim >> 5);
                    if (!doorbell_active_pass) {
                        d_moe_mid_q8.alloc(size_t(kSmallBatch) * k_used * ff_dim * sizeof(int8_t));
                        d_moe_mid_ds.alloc(size_t(kSmallBatch) * k_used * (ff_dim >> 5) * sizeof(__half2));
                    }
                    quantize_to_q8_1_kernel<float><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_moe_mid.as<float>(), d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(), m_blks);
                    if (down_iq_q8) {
                        dispatch_quant(L.down_exps.type, [&](auto tag) {
                            using Q = decltype(tag);
                            if constexpr (is_iq_dp4a_type(Q::value)) {
                                moe_down_parts_grouped_hit_iq_q8_kernel<Q::value, MAX_NT>
                                    <<<dim3((width + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                                        L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                                        d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                        d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(), ff_dim, width);
                            }
                        });
                    } else {
                        moe_down_parts_grouped_hit_q4k_q8_kernel<MAX_NT>
                            <<<dim3((width + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                                L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                                d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(), ff_dim, width);
                    }
                } else {
                    dispatch_quant(L.down_exps.type, [&](auto tag) {
                        moe_down_parts_grouped_hit_kernel<decltype(tag)::value, MAX_NT>
                            <<<dim3((width + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                                L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                                d_moe_mid.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(),
                                ff_dim, width);
                    });
                }
            };
            if (M <= 2) run_for(std::integral_constant<int, 2>{});
            else run_for(std::integral_constant<int, 4>{});
        };

        auto launch_grouped_miss = [&]() {
            if (iq_dp4a_gate_up || q4k_dp4a_gate_up) ensure_hidden_q8(M);
            auto run_for = [&](auto max_nt_tag) {
                constexpr int MAX_NT = decltype(max_nt_tag)::value;
                if (iq_dp4a_gate_up) {
                    dispatch_quant(gate_tv.type, [&](auto tag) {
                        using Q = decltype(tag);
                        if constexpr (is_iq_dp4a_type(Q::value)) {
                            moe_gate_up_grouped_miss_iq_q8_kernel<Q::value, MAX_NT>
                                <<<kMissGridBlocks, dim3(32, 8), 0, stream>>>(
                                    gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                                    up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                                    d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                    d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                        }
                    });
                } else if (q4k_dp4a_gate_up) {
                    moe_gate_up_grouped_miss_q4k_q8_kernel<MAX_NT>
                        <<<kMissGridBlocks, dim3(32, 8), 0, stream>>>(
                            gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                            up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                            d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                } else if (L.moe_fused) {
                    dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                        moe_fused_gate_up_grouped_miss_kernel<decltype(tag)::value, MAX_NT>
                            <<<kMissGridBlocks, dim3(32, 4), 0, stream>>>(
                                L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                                d_hidden.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(),
                                width, ff_dim, k_used, share_gate_up_input);
                    });
                } else {
                    dispatch_quant(L.gate_exps.type, [&](auto tag) {
                        moe_sep_gate_up_grouped_miss_kernel<decltype(tag)::value, MAX_NT>
                            <<<kMissGridBlocks, dim3(32, 4), 0, stream>>>(
                                L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                                L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                                d_hidden.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(),
                                width, ff_dim, k_used, share_gate_up_input);
                    });
                }
                const bool down_iq_q8 = doorbell_down_q8_opt && !batch_decode && tensor_cores && (cc_major >= 8) &&
                                        !env_flag("TINTERO_QWEN4_MOE_FP16") && (ff_dim % 256 == 0) &&
                                        is_iq_dp4a_type(L.down_exps.type);
                const bool down_q4k_q8 = doorbell_down_q8_opt && !batch_decode && tensor_cores && (cc_major >= 8) &&
                                         !env_flag("TINTERO_QWEN4_MOE_FP16") && (ff_dim % 256 == 0) &&
                                         L.down_exps.type == QUANT_Q4_K;
                if (down_iq_q8 || down_q4k_q8) {
                    const int m_blks = (k_used * M) * (ff_dim >> 5);
                    if (!doorbell_active_pass) {
                        d_moe_mid_q8.alloc(size_t(kSmallBatch) * k_used * ff_dim * sizeof(int8_t));
                        d_moe_mid_ds.alloc(size_t(kSmallBatch) * k_used * (ff_dim >> 5) * sizeof(__half2));
                    }
                    quantize_to_q8_1_kernel<float><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_moe_mid.as<float>(), d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(), m_blks);
                    if (down_iq_q8) {
                        dispatch_quant(L.down_exps.type, [&](auto tag) {
                            using Q = decltype(tag);
                            if constexpr (is_iq_dp4a_type(Q::value)) {
                                moe_down_parts_grouped_miss_iq_q8_kernel<Q::value, MAX_NT>
                                    <<<kMissGridBlocks, dim3(32, 8), 0, stream>>>(
                                        L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                                        d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                        d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(), ff_dim, width);
                            }
                        });
                    } else {
                        moe_down_parts_grouped_miss_q4k_q8_kernel<MAX_NT>
                            <<<kMissGridBlocks, dim3(32, 8), 0, stream>>>(
                                L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                                d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(), ff_dim, width);
                    }
                } else {
                    dispatch_quant(L.down_exps.type, [&](auto tag) {
                        moe_down_parts_grouped_miss_kernel<decltype(tag)::value, MAX_NT>
                            <<<kMissGridBlocks, dim3(32, 4), 0, stream>>>(
                                L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                                d_moe_mid.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(),
                                ff_dim, width);
                    });
                }
            };
            if (M <= 2) run_for(std::integral_constant<int, 2>{});
            else run_for(std::integral_constant<int, 4>{});
        };

        auto launch_filtered_pass = [&](auto want_hit_tag, int slots, const float* w_filter) {
            constexpr bool WANT_HIT = decltype(want_hit_tag)::value;
            if (iq_dp4a_gate_up) {
                ensure_hidden_q8(M);
                dispatch_quant(gate_tv.type, [&](auto tag) {
                    using Q = decltype(tag);
                    if constexpr (is_iq_dp4a_type(Q::value)) {
                        moe_gate_up_filtered_iq_q8_kernel<Q::value, WANT_HIT>
                            <<<dim3((ff_dim + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                                gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                                up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                                d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                d_exp_ids.as<int>(), w_filter, d_hit_rows.as<int>(), L.slot_of(),
                                d_moe_mid.as<float>(), width, ff_dim, k_used);
                    }
                });
            } else if (q4k_dp4a_gate_up) {
                ensure_hidden_q8(M);
                moe_gate_up_filtered_q4k_q8_kernel<WANT_HIT>
                    <<<dim3((ff_dim + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                        gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                        up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                        d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                        d_exp_ids.as<int>(), w_filter, d_hit_rows.as<int>(), L.slot_of(),
                        d_moe_mid.as<float>(), width, ff_dim, k_used);
            } else if (L.moe_fused) {
                dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                    moe_fused_gate_up_swiglu_filtered_kernel<decltype(tag)::value, WANT_HIT>
                        <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                            L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                            d_hidden.as<float>(), d_exp_ids.as<int>(), w_filter,
                            d_hit_rows.as<int>(), L.slot_of(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                });
            } else {
                dispatch_quant(L.gate_exps.type, [&](auto tag) {
                    moe_sep_gate_up_swiglu_filtered_kernel<decltype(tag)::value, WANT_HIT>
                        <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                            L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                            L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                            d_hidden.as<float>(), d_exp_ids.as<int>(), w_filter,
                            d_hit_rows.as<int>(), L.slot_of(), d_moe_mid.as<float>(), width, ff_dim, k_used, share_gate_up_input);
                });
            }
            dispatch_quant(L.down_exps.type, [&](auto tag) {
                moe_down_parts_filtered_kernel<decltype(tag)::value, WANT_HIT>
                    <<<dim3((width + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                        L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                        d_moe_mid.as<float>(), d_exp_ids.as<int>(), w_filter,
                        d_hit_rows.as<int>(), L.slot_of(), d_moe_down_parts.as<float>(), ff_dim, width);
            });
        };

        if (use_slab) {
            const int slots = k_used * M;
            const bool q4k_dp4a_gu = !batch_decode && tensor_cores && (cc_major >= 8) && !env_flag("TINTERO_QWEN4_MOE_FP16") &&
                                     (width % 256 == 0) && gate_tv.type == QUANT_Q4_K && up_tv.type == QUANT_Q4_K;
            const bool down_iq_dp4a = down_q8_opt && !batch_decode && tensor_cores && (cc_major >= 8) &&
                                      !env_flag("TINTERO_QWEN4_MOE_FP16") && (ff_dim % 256 == 0) &&
                                      is_iq_dp4a_type(L.down_exps.type);
            const bool down_q4k_dp4a = down_q8_opt && !batch_decode && tensor_cores && (cc_major >= 8) &&
                                       !env_flag("TINTERO_QWEN4_MOE_FP16") && (ff_dim % 256 == 0) &&
                                       L.down_exps.type == QUANT_Q4_K;
            if (iq_dp4a_gate_up || q4k_dp4a_gu) ensure_hidden_q8(M);

            auto run_slab = [&](auto max_nt_tag) {
                constexpr int MAX_NT = decltype(max_nt_tag)::value;
                if (iq_dp4a_gate_up) {
                    dispatch_quant(gate_tv.type, [&](auto tag) {
                        using Q = decltype(tag);
                        if constexpr (is_iq_dp4a_type(Q::value)) {
                            moe_gate_up_slab_iq_q8_kernel<Q::value, MAX_NT>
                                <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                                    L.slab_up_off, gate_tv.row_bytes, up_tv.row_bytes,
                                    d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                    d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                        }
                    });
                } else if (q4k_dp4a_gu) {
                    moe_gate_up_slab_q4k_q8_kernel<MAX_NT>
                        <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                            L.slab_up_off, gate_tv.row_bytes, up_tv.row_bytes,
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                            d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(), width, ff_dim, k_used);
                } else {
                    dispatch_quant(gate_tv.type, [&](auto tag) {
                        moe_gate_up_slab_f32_kernel<decltype(tag)::value, MAX_NT>
                            <<<dim3((ff_dim + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                                L.slab_up_off, gate_tv.row_bytes, up_tv.row_bytes,
                                d_hidden.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_mid.as<float>(),
                                width, ff_dim, k_used, share_gate_up_input);
                    });
                }

                if (down_iq_dp4a || down_q4k_dp4a) {
                    const int m_blks = slots * (ff_dim >> 5);
                    if (!slab_active_pass) {
                        d_moe_mid_q8.alloc(size_t(kSmallBatch) * k_used * ff_dim * sizeof(int8_t));
                        d_moe_mid_ds.alloc(size_t(kSmallBatch) * k_used * (ff_dim >> 5) * sizeof(__half2));
                    }
                    quantize_to_q8_1_kernel<float><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_moe_mid.as<float>(), d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(), m_blks);
                    if (down_iq_dp4a) {
                        dispatch_quant(L.down_exps.type, [&](auto tag) {
                            using Q = decltype(tag);
                            if constexpr (is_iq_dp4a_type(Q::value)) {
                                moe_down_slab_iq_q8_kernel<Q::value, MAX_NT>
                                    <<<dim3((width + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                                        L.slab_dn_off, L.down_exps.row_bytes,
                                        d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                        d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(), ff_dim, width);
                            }
                        });
                    } else {
                        moe_down_slab_q4k_q8_kernel<MAX_NT>
                            <<<dim3((width + 7) / 8, slots), dim3(32, 8), 0, stream>>>(
                                L.slab_dn_off, L.down_exps.row_bytes,
                                d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(), ff_dim, width);
                    }
                } else {
                    dispatch_quant(L.down_exps.type, [&](auto tag) {
                        moe_down_slab_f32_kernel<decltype(tag)::value, MAX_NT>
                            <<<dim3((width + 3) / 4, slots), dim3(32, 4), 0, stream>>>(
                                L.slab_dn_off, L.down_exps.row_bytes,
                                d_moe_mid.as<float>(), d_moe_plan.as<MoeLayerPlan>(), d_moe_down_parts.as<float>(),
                                ff_dim, width);
                    });
                }
            };
            if (M == 1) run_slab(std::integral_constant<int, 1>{});
            else if (M == 2) run_slab(std::integral_constant<int, 2>{});
            else run_slab(std::integral_constant<int, 4>{});

            moe_reduce_parts_kernel<<<dim3((width + 255) / 256, M), 256, 0, stream>>>(
                d_moe_down_parts.as<float>(), d_exp_w.as<float>(),
                d_shexp_out.as<float>(), d_shexp_logit.as<float>(),
                d_block_out.as<float>(), width, k_used, M);
            return;
        }

        if (use_doorbell) {
            const int slots = k_used * M;
            if (use_grouped_overlap) {
                launch_grouped_hit(slots);
            } else {
                launch_filtered_pass(std::true_type{}, slots, nullptr);
            }
            moe_wait_miss_doorbell_kernel<<<1, 32, 0, stream>>>(
                d_exp_ids.as<int>(), d_hit_rows.as<int>(), d_row_of.as<int>(), L.slot_of(),
                d_moe_plan.as<MoeLayerPlan>(), &d_doorbell->layers[L.id],
                d_round_seq.as<uint32_t>(), static_cast<int>(count));
            launch_grouped_miss();
            moe_reduce_parts_kernel<<<dim3((width + 255) / 256, M), 256, 0, stream>>>(
                d_moe_down_parts.as<float>(), d_exp_w.as<float>(),
                d_shexp_out.as<float>(), d_shexp_logit.as<float>(),
                d_block_out.as<float>(), width, k_used, M);
            return;
        }

        if (use_overlap) {
            // Queue VRAM-resident hit experts on `stream` immediately so both gate+up and down
            // overlap with PCIe miss uploads on `copy_stream`. Hits are never pruned, so passing
            // exp_w=nullptr avoids any concurrent read while copy_stream updates d_exp_w.
            const int slots = k_used * M;
            if (use_grouped_overlap) {
                launch_grouped_hit(slots);
            } else {
                launch_filtered_pass(std::true_type{}, slots, nullptr);
            }

            int used_bypass_bank = -1;
            BypassClears bypass_clears;
            bool has_misses = false;
            if (use_cache) {
                tick(kMoe, M);
                has_misses = cache_routed_experts(
                    L, M, cold_prune, (M == 1) ? &used_bypass_bank : nullptr, (M == 1) ? &bypass_clears : nullptr);
                tick(kExpertUpload, M);
            }

            if (has_misses) {
                const float* w_filter = cold_prune ? d_exp_w.as<float>() : nullptr;
                launch_filtered_pass(std::false_type{}, slots, w_filter);
                if (bypass_clears.count > 0) {
                    clear_bypass_row_of_kernel<<<1, 32, 0, stream>>>(d_row_of.as<int>(), bypass_clears);
                }
                if (used_bypass_bank >= 0) {
                    VramPool& P = cache.pools[cache.layer_pool[L.id]];
                    check_cuda(cudaEventRecord(P.bypass_done_ev[used_bypass_bank], stream), "record bypass_done");
                    P.bypass_done_rec[used_bypass_bank] = true;
                }
            }
            moe_reduce_parts_kernel<<<dim3((width + 255) / 256, M), 256, 0, stream>>>(
                d_moe_down_parts.as<float>(), d_exp_w.as<float>(),
                d_shexp_out.as<float>(), d_shexp_logit.as<float>(),
                d_block_out.as<float>(), width, k_used, M);
            if (use_cache) {
                check_cuda(cudaEventRecord(moe_done_ev, stream), "record moe_done");
                moe_done_recorded = true;
            }
            return;
        }

        int used_bypass_bank = -1;
        BypassClears bypass_clears;
        if (use_cache) {
            tick(kMoe, M);
            cache_routed_experts(L, M, cold_prune, (M == 1 && !graph_mode) ? &used_bypass_bank : nullptr,
                                 (M == 1 && !graph_mode) ? &bypass_clears : nullptr);
            tick(kExpertUpload, M);
        }

        if (expert_lora) {
            run_adapted_experts(L, M, slots_of);
        } else if (M == 1) {
            if (L.moe_fused) {
                dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                    moe_fused_gate_up_swiglu_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, k_used), dim3(32, 4), 0, stream>>>(
                        L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                        d_hidden.as<float>(), d_exp_ids.as<int>(), d_moe_mid.as<float>(), width, ff_dim, k_used, slots_of);
                });
            } else {
                dispatch_quant(L.gate_exps.type, [&](auto tag) {
                    moe_sep_gate_up_swiglu_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, k_used), dim3(32, 4), 0, stream>>>(
                        L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                        L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                        d_hidden.as<float>(), d_exp_ids.as<int>(), d_moe_mid.as<float>(), width, ff_dim, k_used, slots_of);
                });
            }
            dispatch_quant(L.down_exps.type, [&](auto tag) {
                moe_down_reduce_kernel<decltype(tag)::value><<<dim3((width + 3) / 4, 1), dim3(32, 4), 0, stream>>>(
                    L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                    d_moe_mid.as<float>(), d_exp_ids.as<int>(), d_exp_w.as<float>(),
                    d_shexp_out.as<float>(), d_shexp_logit.as<float>(), d_block_out.as<float>(),
                    ff_dim, width, k_used, slots_of);
            });
        } else {
            // Compact Bucketed Grouped MoE: bucket tokens by expert on GPU, compact active experts,
            // read each active expert once per up to 8 tokens (Q4_K x Q8_1 __dp4a) or tensor-core tiles for M >= 32!
            moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
                d_exp_ids.as<int>(), d_exp_w.as<float>(), M, k_used, n_experts,
                d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_bucket_w.as<float>(), d_bucket_pos.as<int>(),
                d_active_experts.as<int>(), d_n_active.as<int>());
            if (!batch_decode && !batch_verify && run_moe_mma(L, M, slots_of)) {
                if (use_cache) {
                    check_cuda(cudaEventRecord(moe_done_ev, stream), "record moe_done");
                    moe_done_recorded = true;
                }
                return;
            }
            const size_t pairs = size_t(M) * k_used;
            GpuBuf& slot_buf = graph_mode ? d_verify2_moe_slot_out : d_moe_slot_out;
            if (!graph_mode) slot_buf.alloc(pairs * width * sizeof(float));

            const int max_active = std::min(n_experts, M * k_used);
            const bool use_q4k_dp4a = !batch_decode && !batch_verify && tensor_cores && (cc_major >= 8) && !env_flag("TINTERO_QWEN4_MOE_FP16") &&
                                      gate_tv.type == QUANT_Q4_K && up_tv.type == QUANT_Q4_K &&
                                      L.down_exps.type == QUANT_Q4_K &&
                                      (width % 256 == 0) && (ff_dim % 256 == 0);
            if (use_q4k_dp4a) {
                ensure_hidden_q8(M);
                const uint8_t* up_data = L.moe_fused ? (gate_tv.data + size_t(ff_dim) * gate_tv.row_bytes) : up_tv.data;
                if (M == 2) {
                    moe_grouped_gate_up_q4k_q8_kernel<2><<<dim3((ff_dim + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                        gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                        up_data, up_tv.row_bytes, up_tv.expert_bytes,
                        d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                        d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid.as<float>(),
                        width, ff_dim, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                } else {
                    moe_grouped_gate_up_q4k_q8_kernel<4><<<dim3((ff_dim + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                        gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                        up_data, up_tv.row_bytes, up_tv.expert_bytes,
                        d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                        d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid.as<float>(),
                        width, ff_dim, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                }

                const int m_blks = static_cast<int>(pairs) * (ff_dim >> 5);
                d_moe_mid_q8.alloc(pairs * ff_dim * sizeof(int8_t));
                d_moe_mid_ds.alloc(size_t(m_blks) * sizeof(__half2));
                quantize_to_q8_1_kernel<float><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                    d_moe_mid.as<float>(), d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(), m_blks);

                if (M == 2) {
                    moe_grouped_down_slot_q4k_q8_kernel<2><<<dim3((width + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                        L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                        d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                        d_exp_offsets.as<int>(), slot_buf.as<float>(), ff_dim, width, slots_of,
                        d_active_experts.as<int>(), d_n_active.as<int>());
                } else {
                    moe_grouped_down_slot_q4k_q8_kernel<4><<<dim3((width + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                        L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                        d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                        d_exp_offsets.as<int>(), slot_buf.as<float>(), ff_dim, width, slots_of,
                        d_active_experts.as<int>(), d_n_active.as<int>());
                }
            } else {
                if (iq_dp4a_gate_up) {
                    ensure_hidden_q8(M);
                    dispatch_quant(gate_tv.type, [&](auto tag) {
                        using Q = decltype(tag);
                        if constexpr (is_iq_dp4a_type(Q::value)) {
                            if (M == 2) {
                                moe_grouped_gate_up_iq_q8_kernel<Q::value, 2><<<dim3((ff_dim + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                                    gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                                    up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                                    d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                    d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid.as<float>(),
                                    width, ff_dim, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                            } else {
                                moe_grouped_gate_up_iq_q8_kernel<Q::value, 4><<<dim3((ff_dim + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                                    gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                                    up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                                    d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                                    d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid.as<float>(),
                                    width, ff_dim, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                            }
                        }
                    });
                } else if (q4k_dp4a_gate_up) {
                    ensure_hidden_q8(M);
                    if (M == 2) {
                        moe_grouped_gate_up_q4k_q8_kernel<2><<<dim3((ff_dim + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                            gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                            up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                            d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid.as<float>(),
                            width, ff_dim, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                    } else {
                        moe_grouped_gate_up_q4k_q8_kernel<4><<<dim3((ff_dim + 7) / 8, max_active), dim3(32, 8), 0, stream>>>(
                            gate_tv.data, gate_tv.row_bytes, gate_tv.expert_bytes,
                            up_exps_data, up_tv.row_bytes, up_tv.expert_bytes,
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                            d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid.as<float>(),
                            width, ff_dim, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                    }
                } else if (L.moe_fused) {
                    dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                        moe_grouped_fused_gate_up_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, max_active), dim3(32, 4), 0, stream>>>(
                            L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                            d_hidden.as<float>(), d_exp_offsets.as<int>(), d_bucket_tok.as<int>(),
                            d_moe_mid.as<float>(), width, ff_dim, slots_of,
                            d_active_experts.as<int>(), d_n_active.as<int>());
                    });
                } else {
                    dispatch_quant(L.gate_exps.type, [&](auto tag) {
                        moe_grouped_sep_gate_up_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, max_active), dim3(32, 4), 0, stream>>>(
                            L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                            L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                            d_hidden.as<float>(), d_exp_offsets.as<int>(), d_bucket_tok.as<int>(),
                            d_moe_mid.as<float>(), width, ff_dim, slots_of,
                            d_active_experts.as<int>(), d_n_active.as<int>());
                    });
                }
                dispatch_quant(L.down_exps.type, [&](auto tag) {
                    moe_grouped_down_slot_kernel<decltype(tag)::value><<<dim3((width + 3) / 4, max_active), dim3(32, 4), 0, stream>>>(
                        L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                        d_moe_mid.as<float>(), d_exp_offsets.as<int>(), slot_buf.as<float>(),
                        ff_dim, width, slots_of, d_active_experts.as<int>(), d_n_active.as<int>());
                });
            }
            const int total = ((width & 3) == 0) ? (M * (width >> 2)) : (M * width);
            moe_sum_slots_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                slot_buf.as<float>(), d_bucket_pos.as<int>(), d_exp_w.as<float>(), d_shexp_out.as<float>(),
                d_shexp_logit.as<float>(), d_block_out.as<float>(), width, k_used, M);
        }
        if (use_cache) {
            if (bypass_clears.count > 0) {
                clear_bypass_row_of_kernel<<<1, 32, 0, stream>>>(d_row_of.as<int>(), bypass_clears);
            }
            if (used_bypass_bank >= 0) {
                VramPool& P = cache.pools[cache.layer_pool[L.id]];
                check_cuda(cudaEventRecord(P.bypass_done_ev[used_bypass_bank], stream), "record bypass_done");
                P.bypass_done_rec[used_bypass_bank] = true;
            }
            check_cuda(cudaEventRecord(moe_done_ev, stream), "record moe_done");
            moe_done_recorded = true;
        }
    }

    // ---- Size-classed, decode-protected VRAM expert cache + Tier-2 pinned HostExpertStore ----
    //
    // Offloaded layers are grouped by exact expert byte size (e.g. Q4_K-down vs Q6_K-down) to
    // avoid VRAM waste and unnecessary PCIe padding. Under elastic VMM, each pool reserves virtual
    // addresses for up to n_layers * n_experts rows so base pointers never change while physical
    // memory shrinks/grows dynamically with KV context and prefill/decode mode transitions.
    struct VramPool {
        ElasticBuf pool;
        size_t row_bytes = 0;
        int n_layers = 0;
        int rows = 0;
        int hand = 0;
        int prefill_hand = 0;
        int far_layer = -1;          // layer the farthest-use scan below was started for
        int far_next = 0;            // next (layer distance, expert) of that scan
        int bypass_per_bank = 0;     // streaming bypass slots per bank (0 when disabled)
        int bypass_rows = 0;         // [0 .. bypass_rows) reserved for double-buffered cold-miss bypass
        int bypass_bank = 0;         // alternating bank index (0 or 1)
        int free_rows = 0;           // unoccupied resident rows remaining in [bypass_rows .. rows)
        cudaEvent_t bypass_done_ev[2] = {nullptr, nullptr};
        bool bypass_done_rec[2] = {false, false};
        std::vector<int> owner;      // row -> layer * n_experts + expert, or -1
        std::vector<uint16_t> score; // decayed decode frequency [0..512]; 0 = prefill/cold
        std::vector<uint32_t> stamp; // call that last required the row
        uint32_t score_buckets[8] = {}; // occupied resident row counts per decode threshold bucket
    };
    struct ExpertCache {
        std::vector<VramPool> pools;
        std::vector<int> layer_pool;       // layer id -> index in pools, or -1 if resident
        std::vector<int> offload_layer;    // layer id -> dense index [0..n_offloaded) for HostExpertStore
        std::vector<int> offload_to_layer; // dense index [0..n_offloaded) -> layer id
        std::vector<int> row_of;           // layer * n_experts + expert -> row in its pool, or -1
        std::vector<uint8_t> seen_freq;    // decayed decode sighting counter for VRAM admission filter
        std::vector<uint32_t> prefill_freq; // cumulative prefill routing count for scan-resistant LFU eviction
        std::vector<uint32_t> decode_total_freq; // uncapped lifetime decode routing count for hot-expert profile
        std::vector<uint32_t> profile_hot;  // persisted hot-expert prior loaded from disk
        std::string profile_path;
        bool prefill_lfu = env_flag_default_on("TINTERO_QWEN4_PREFILL_LFU");
        uint32_t call = 0;
        int total_rows = 0;
        size_t max_row_bytes = 0;
        long hits = 0, misses = 0, decode_hits = 0, decode_misses = 0, decode_bypasses = 0;
        long decode_calls = 0;
        // Expert traffic per phase ([0] prefill, [1] decode): layer-0 tokens, bytes uploaded to VRAM,
        // and bytes and experts read from disk by the host store. Reported by TINTERO_QWEN4_PROFILE.
        long tokens[2] = {};
        int first_offloaded = 0;
        size_t upload_bytes[2] = {};
        size_t disk_bytes[2] = {};
        long disk_reads[2] = {};
        long trace_every = []() {
            const char* v = std::getenv("TINTERO_QWEN4_CACHE_TRACE");
            return (v && *v) ? std::max(0L, std::atol(v)) : 0L;
        }();
        size_t cap_bytes = std::numeric_limits<size_t>::max();   // TINTERO_QWEN4_EXPERT_CACHE_MIB
        bool no_bypass = env_flag("TINTERO_QWEN4_NO_BYPASS");
        bool coop_tier = env_flag_default_on("TINTERO_QWEN4_COOP_TIER");
        bool prefill_farthest = env_flag_default_on("TINTERO_QWEN4_PREFILL_FARTHEST");
        int bypass_min_freq = []() {
            const char* v = std::getenv("TINTERO_QWEN4_BYPASS_MIN_FREQ");
            return (v && *v) ? std::max(1, std::atoi(v)) : 4;
        }();
        static constexpr int kStagingRows = 64;
        void* staging[2] = {nullptr, nullptr}; // double-buffered pinned fallback when HostExpertStore is off
        cudaEvent_t stage_ev[2] = {nullptr, nullptr};
        int stage_buf_idx = 0;
        struct Miss { int expert, row; };
        struct Demote { int ol, expert, row; uint16_t old_score; };
        std::vector<Miss> missed;
        std::vector<Demote> demotes;
        std::vector<ik2::tier::HostExpertStore::DemoteReservation> reserved_demotes;
        std::vector<int2> row_updates;
        std::vector<ik2::tier::HostExpertStore::BatchItem> batch_items;
        ParallelFor copiers;
        ~ExpertCache() {
            for (auto& P : pools) {
                for (int b = 0; b < 2; ++b) {
                    if (P.bypass_done_ev[b]) cudaEventDestroy(P.bypass_done_ev[b]);
                }
            }
            for (int i = 0; i < 2; ++i) {
                if (stage_ev[i]) cudaEventDestroy(stage_ev[i]);
                if (staging[i]) cudaFreeHost(staging[i]);
            }
        }
    } cache;
    ik2::tier::HostExpertStore host_store;
    int* h_route_ids = nullptr;     // pinned
    size_t route_ids_capacity = 0;
    float* h_route_w = nullptr;     // pinned (allocated when cold pruning is active)
    size_t route_w_capacity = 0;
    int2* h_row_updates = nullptr;  // pinned sparse (key, row) updates for d_row_of
    size_t row_updates_capacity = 0;

    static std::vector<TensorView*> expert_tensors(GpuLayer& L) {
        if (L.moe_fused) return {&L.gate_up_exps, &L.down_exps};
        return {&L.gate_exps, &L.up_exps, &L.down_exps};
    }

    static int score_bucket(uint16_t s) {
        if (s == 0) return 0;
        if (s <= 16) return 1;
        if (s <= 32) return 2;
        if (s <= 64) return 3;
        if (s <= 128) return 4;
        if (s <= 256) return 5;
        if (s <= 384) return 6;
        return 7;
    }

    static void rebuild_score_buckets(VramPool& P) {
        std::memset(P.score_buckets, 0, sizeof(P.score_buckets));
        for (int r = P.bypass_rows; r < P.rows; ++r) {
            if (P.owner[r] >= 0) ++P.score_buckets[score_bucket(P.score[r])];
        }
    }

    static void set_occupied_score(VramPool& P, int r, uint16_t new_score) {
        const int old_b = score_bucket(P.score[r]);
        const int new_b = score_bucket(new_score);
        if (old_b != new_b) {
            if (P.score_buckets[old_b] > 0) --P.score_buckets[old_b];
            ++P.score_buckets[new_b];
        }
        P.score[r] = new_score;
    }

    void wait_adapt_pending() {
        if (!adapt_copy_pending || !adapt_done_ev) return;
        check_cuda(cudaStreamWaitEvent(stream, adapt_done_ev, 0), "wait adapt_done_ev on stream");
    }

    void sync_adapt_host() {
        if (!adapt_copy_pending || !adapt_done_ev) return;
        check_cuda(cudaEventSynchronize(adapt_done_ev), "sync adapt_done_ev on host");
        adapt_copy_pending = false;
    }

    void sync_d_row_of_full() {
        sync_adapt_host();
        if (!d_row_of.ptr || cache.row_of.empty()) return;
        check_cuda(cudaMemcpy(d_row_of.ptr, cache.row_of.data(),
                              cache.row_of.size() * sizeof(int), cudaMemcpyHostToDevice),
                   "sync full d_row_of");
        if (zero_copy_slabs_ready && d_slab_ptrs.ptr && !h_host_slab_dev.empty()) {
            const size_t n = cache.row_of.size();
            h_slab_ptrs.resize(n, nullptr);
            for (size_t key = 0; key < n; ++key) {
                const int lid = static_cast<int>(key / size_t(n_experts));
                const int pi = cache.layer_pool[lid];
                if (pi < 0) {
                    h_slab_ptrs[key] = nullptr;
                    continue;
                }
                const int row = cache.row_of[key];
                if (row >= 0) {
                    h_slab_ptrs[key] = cache.pools[pi].pool.as<uint8_t>() + size_t(row) * cache.pools[pi].row_bytes;
                } else {
                    h_slab_ptrs[key] = h_host_slab_dev[key];
                }
            }
            check_cuda(cudaMemcpy(d_slab_ptrs.ptr, h_slab_ptrs.data(),
                                  n * sizeof(const uint8_t*), cudaMemcpyHostToDevice),
                       "sync full d_slab_ptrs");
        }
    }

    // Fill any unoccupied VRAM pool rows round-robin from the preloaded pinned host store.
    void fill_free_vram_rows_from_host() {
        if (!zero_copy_slabs_ready || !host_store.active || !host_store.all_in_ram) return;
        sync_adapt_host();
        size_t total_copied = 0;
        int total_filled = 0;
        for (size_t pi = 0; pi < cache.pools.size(); ++pi) {
            VramPool& P = cache.pools[pi];
            if (P.free_rows <= 0) continue;
            std::vector<int> pool_layers;
            for (int lid = 0; lid < static_cast<int>(layers.size()); ++lid) {
                if (cache.layer_pool[lid] == static_cast<int>(pi)) pool_layers.push_back(lid);
            }
            if (pool_layers.empty()) continue;
            int next_r = P.bypass_rows;
            auto next_free = [&]() -> int {
                while (next_r < P.rows && P.owner[next_r] >= 0) ++next_r;
                return (next_r < P.rows) ? next_r++ : -1;
            };
            for (int e = 0; e < n_experts && P.free_rows > 0; ++e) {
                for (int lid : pool_layers) {
                    if (P.free_rows <= 0) break;
                    const int key = lid * n_experts + e;
                    if (cache.row_of[key] >= 0) continue;
                    const int ol = cache.offload_layer[lid];
                    const int hslot = host_store.loc[size_t(ol) * n_experts + e];
                    if (hslot < 0) continue;
                    const int r = next_free();
                    if (r < 0) break;
                    const auto& HP = host_store.pools[host_store.layer_pool[ol]];
                    const size_t nbytes = host_store.disk[size_t(ol) * n_experts + e].slot_bytes();
                    const uint8_t* src = HP.data + size_t(hslot) * HP.slot_bytes;
                    uint8_t* dst = P.pool.as<uint8_t>() + size_t(r) * P.row_bytes;
                    check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, copy_stream),
                               "prefill vram pool row from host");
                    P.owner[r] = key;
                    P.score[r] = 1;
                    P.stamp[r] = 0;
                    ++P.score_buckets[score_bucket(1)];
                    --P.free_rows;
                    cache.row_of[key] = r;
                    total_copied += nbytes;
                    ++total_filled;
                }
            }
        }
        if (total_filled > 0) {
            check_cuda(cudaStreamSynchronize(copy_stream), "sync vram prefill");
        }
    }

    uint64_t expert_hotness(int key) const {
        return uint64_t(cache.seen_freq[key]) * 512ULL +
               uint64_t(cache.decode_total_freq[key]) * 16ULL +
               uint64_t(cache.prefill_freq[key]) * 4ULL +
               uint64_t(cache.profile_hot[key]);
    }

    std::string resolve_expert_profile_path() const {
        const char* env = std::getenv("TINTERO_QWEN4_EXPERT_PROFILE");
        if (env) {
            if (std::string_view(env) == "0" || env[0] == '\0') return {};
            if (std::string_view(env) != "1") return std::string(env);
        }
        // Only auto-persist for real multi-layer MoE models, never tiny synthetic test fixtures.
        if (n_layers < 16 || n_experts < 64 || weights.shard_paths().empty()) return {};
        std::filesystem::path cache_root;
        if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
            cache_root = std::filesystem::path(xdg);
        } else if (const char* home = std::getenv("HOME"); home && *home) {
            cache_root = std::filesystem::path(home) / ".cache";
        } else if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
            cache_root = std::filesystem::path(local);
        } else if (const char* profile = std::getenv("USERPROFILE"); profile && *profile) {
            cache_root = std::filesystem::path(profile) / ".cache";
        } else {
            return {};
        }
        std::error_code ec;
        const std::filesystem::path shard0(weights.shard_paths()[0]);
        const uint64_t fsize = std::filesystem::file_size(shard0, ec);
        if (ec) return {};
        // FNV-1a 64-bit hash of basename, size, n_layers, n_experts.
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (i * 8)) & 0xFFu;
                h *= 1099511628211ULL;
            }
        };
        const std::string name = shard0.filename().string();
        for (unsigned char c : name) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        mix(fsize);
        mix(uint64_t(layers.size()));
        mix(uint64_t(n_experts));
        char hex[32];
        std::snprintf(hex, sizeof(hex), "qwen4-%016llx.bin", static_cast<unsigned long long>(h));
        return (cache_root / "tintero" / "expert-profiles" / hex).string();
    }

    void load_expert_profile() {
        cache.profile_path = resolve_expert_profile_path();
        if (cache.profile_path.empty()) return;
        std::ifstream in(cache.profile_path, std::ios::binary);
        if (!in) return;
        uint32_t hdr[4] = {};
        if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return;
        if (hdr[0] != 0x54494550u || hdr[1] != 1u ||
            hdr[2] != static_cast<uint32_t>(layers.size()) ||
            hdr[3] != static_cast<uint32_t>(n_experts)) return;
        std::vector<uint32_t> counts(layers.size() * n_experts, 0);
        if (!in.read(reinterpret_cast<char*>(counts.data()),
                     static_cast<std::streamsize>(counts.size() * sizeof(uint32_t)))) return;
        cache.profile_hot = std::move(counts);
    }

    void save_expert_profile() const {
        if (cache.profile_path.empty() || cache.decode_calls < 64) return;
        const size_t n = layers.size() * n_experts;
        if (cache.decode_total_freq.size() != n || cache.profile_hot.size() != n) return;
        try {
            const std::filesystem::path dst(cache.profile_path);
            std::error_code ec;
            std::filesystem::create_directories(dst.parent_path(), ec);
            if (ec) return;
            std::vector<uint32_t> blended(n, 0);
            for (size_t k = 0; k < n; ++k) {
                const uint64_t v = (uint64_t(cache.profile_hot[k]) >> 1) +
                                   uint64_t(cache.decode_total_freq[k]) * 4ULL +
                                   (uint64_t(cache.prefill_freq[k]) >> 2);
                blended[k] = static_cast<uint32_t>(std::min<uint64_t>(v, 0x3FFFFFFFu));
            }
            const std::filesystem::path tmp = dst.string() + ".tmp." + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count());
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return;
            const uint32_t hdr[4] = {0x54494550u, 1u, static_cast<uint32_t>(layers.size()), static_cast<uint32_t>(n_experts)};
            out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(blended.data()),
                      static_cast<std::streamsize>(blended.size() * sizeof(uint32_t)));
            out.flush();
            if (!out) {
                std::filesystem::remove(tmp, ec);
                return;
            }
            out.close();
            std::filesystem::rename(tmp, dst, ec);
            if (ec) std::filesystem::remove(tmp, ec);
        } catch (...) {}
    }

    // Bulk-seed free VRAM pool rows (and optionally replace cold score==0 prefill tail rows)
    // with the highest-hotness offloaded experts from pinned RAM over copy_stream.
    void warm_vram_cache_for_decode(bool allow_replace_cold) {
        if (!hot_seed_opt || zero_copy_slabs_ready || !host_store.active || cache.total_rows == 0) return;
        size_t total_copied = 0;
        int total_seeded = 0;
        struct HotCand {
            int key;
            uint64_t hot;
        };
        for (size_t pi = 0; pi < cache.pools.size(); ++pi) {
            VramPool& P = cache.pools[pi];
            const int nrows = P.rows - P.bypass_rows;
            if (nrows <= 0) continue;
            std::vector<HotCand> cands;
            cands.reserve(size_t(P.n_layers) * n_experts);
            for (int lid = 0; lid < static_cast<int>(layers.size()); ++lid) {
                if (cache.layer_pool[lid] != static_cast<int>(pi)) continue;
                const int ol = cache.offload_layer[lid];
                if (ol < 0) continue;
                for (int e = 0; e < n_experts; ++e) {
                    const int key = lid * n_experts + e;
                    if (cache.row_of[key] >= 0) continue;
                    if (host_store.loc[size_t(ol) * n_experts + e] < 0) continue;
                    const uint64_t h = expert_hotness(key);
                    if (h > 0) cands.push_back({key, h});
                }
            }
            if (cands.empty()) continue;
            std::sort(cands.begin(), cands.end(), [](const HotCand& a, const HotCand& b) {
                return a.hot > b.hot;
            });

            size_t ci = 0;
            // Phase A: fill any empty rows (fresh startup or elastic grow after prefill).
            if (P.free_rows > 0) {
                for (int r = P.bypass_rows; r < P.rows && P.free_rows > 0 && ci < cands.size(); ++r) {
                    if (P.owner[r] >= 0) continue;
                    const int key = cands[ci++].key;
                    const int lid = key / n_experts;
                    const int e = key % n_experts;
                    const int ol = cache.offload_layer[lid];
                    const int hslot = host_store.loc[size_t(ol) * n_experts + e];
                    const auto& HP = host_store.pools[host_store.layer_pool[ol]];
                    const size_t nbytes = host_store.disk[size_t(ol) * n_experts + e].slot_bytes();
                    const uint8_t* src = HP.data + size_t(hslot) * HP.slot_bytes;
                    uint8_t* dst = P.pool.as<uint8_t>() + size_t(r) * P.row_bytes;
                    check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, copy_stream),
                               "seed free vram row");
                    const uint16_t init_sc = cache.seen_freq[key] > 0
                        ? static_cast<uint16_t>(std::clamp<int>(int(cache.seen_freq[key]) * 64, 64, 256))
                        : (allow_replace_cold ? uint16_t(16) : uint16_t(1));
                    P.owner[r] = key;
                    P.score[r] = init_sc;
                    P.stamp[r] = 0;
                    ++P.score_buckets[score_bucket(init_sc)];
                    --P.free_rows;
                    cache.row_of[key] = r;
                    total_copied += nbytes;
                    ++total_seeded;
                }
            }

            // Phase B: replace cold score==0 prefill rows with hotter experts from earlier layers / profile.
            if (allow_replace_cold && ci < cands.size() && P.score_buckets[0] > 0) {
                struct ColdRow {
                    int row;
                    uint64_t hot;
                };
                std::vector<ColdRow> cold_rows;
                cold_rows.reserve(P.score_buckets[0]);
                for (int r = P.bypass_rows; r < P.rows; ++r) {
                    if (P.owner[r] >= 0 && P.score[r] == 0) {
                        cold_rows.push_back({r, expert_hotness(P.owner[r])});
                    }
                }
                std::sort(cold_rows.begin(), cold_rows.end(), [](const ColdRow& a, const ColdRow& b) {
                    return a.hot < b.hot;
                });
                const int max_swaps = std::min<int>(64, nrows / 4);
                int swaps = 0;
                for (const auto& cr : cold_rows) {
                    if (swaps >= max_swaps || ci >= cands.size()) break;
                    while (ci < cands.size()) {
                        const int ck = cands[ci].key;
                        if (cache.seen_freq[ck] > 0 || cache.profile_hot[ck] > 0 || cache.prefill_freq[ck] >= 16) break;
                        ++ci;
                    }
                    if (ci >= cands.size() || cands[ci].hot <= cr.hot) break;
                    const int key = cands[ci++].key;
                    const int lid = key / n_experts;
                    const int e = key % n_experts;
                    const int ol = cache.offload_layer[lid];
                    const int hslot = host_store.loc[size_t(ol) * n_experts + e];
                    const auto& HP = host_store.pools[host_store.layer_pool[ol]];
                    const size_t nbytes = host_store.disk[size_t(ol) * n_experts + e].slot_bytes();
                    const uint8_t* src = HP.data + size_t(hslot) * HP.slot_bytes;
                    uint8_t* dst = P.pool.as<uint8_t>() + size_t(cr.row) * P.row_bytes;
                    check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, copy_stream),
                               "seed replace cold prefill row");
                    const int old_owner = P.owner[cr.row];
                    cache.row_of[old_owner] = -1;
                    const uint16_t init_sc = cache.seen_freq[key] > 0
                        ? static_cast<uint16_t>(std::clamp<int>(int(cache.seen_freq[key]) * 64, 64, 256))
                        : uint16_t(16);
                    set_occupied_score(P, cr.row, init_sc);
                    P.owner[cr.row] = key;
                    P.stamp[cr.row] = 0;
                    cache.row_of[key] = cr.row;
                    total_copied += nbytes;
                    ++total_seeded;
                    ++swaps;
                }
            }
        }
        if (total_seeded > 0) {
            check_cuda(cudaStreamSynchronize(copy_stream), "sync hot vram seed");
            sync_d_row_of_full();
        }
    }

    // Account hits/misses after a zero-copy slab round and asynchronously promote only the hottest
    // repeated misses into VRAM on copy_stream (overlapped with MTP drafting / host sampling).
    void adapt_vram_cache_after_round(int M) {
        if (!zero_copy_slabs_ready || !h_round_all_experts) return;
        sync_adapt_host();
        const int count = M * k_used;
        const uint32_t round_call_start = cache.call;
        struct AdaptCand {
            int key;
            uint8_t freq;
        };
        std::vector<AdaptCand> cands;
        cands.reserve(64);
        int seen_miss[kMaxMoePlanSlots];

        for (int l = 0; l < n_layers; ++l) {
            GpuLayer& L = layers[l];
            if (!L.slot_of()) continue;
            const int* rids = h_round_all_experts + size_t(l) * kMaxMoePlanSlots;
            stamp_routed_hits(L, M, rids);
            int nm = 0;
            for (int i = 0; i < count; ++i) {
                const int exp = rids[i];
                const int key = l * n_experts + exp;
                if (cache.row_of[key] >= 0) continue;
                bool dup = false;
                for (int j = 0; j < nm; ++j) {
                    if (seen_miss[j] == exp) { dup = true; break; }
                }
                if (dup) continue;
                seen_miss[nm++] = exp;
                ++cache.misses;
                ++cache.decode_misses;
                ++cache.decode_bypasses;
                if (cache.seen_freq[key] < 255) ++cache.seen_freq[key];
                if (cache.seen_freq[key] >= adapt_min_freq) {
                    cands.push_back({key, cache.seen_freq[key]});
                }
            }
        }

        ++adapt_round;
        if (adapt_max_swaps <= 0 || (adapt_round % adapt_every) != 0 || cands.empty() || !h_slab_updates) return;

        std::sort(cands.begin(), cands.end(), [](const AdaptCand& a, const AdaptCand& b) {
            return a.freq > b.freq;
        });

        int n_upd = 0;
        int swaps = 0;
        for (const auto& c : cands) {
            if (swaps >= adapt_max_swaps || n_upd + 2 > kMaxSlabUpdates) break;
            const int key = c.key;
            if (cache.row_of[key] >= 0) continue;
            const int lid = key / n_experts;
            const int exp = key % n_experts;
            const int pi = cache.layer_pool[lid];
            if (pi < 0) continue;
            VramPool& P = cache.pools[pi];
            const int ol = cache.offload_layer[lid];
            const int hslot = host_store.loc[size_t(ol) * n_experts + exp];
            if (hslot < 0) continue;

            const uint16_t cand_score = static_cast<uint16_t>(std::min<int>(512, int(c.freq) * 64));
            int best_r = -1;
            if (P.free_rows > 0) {
                for (int r = P.bypass_rows; r < P.rows; ++r) {
                    if (P.owner[r] < 0) { best_r = r; break; }
                }
            }
            if (best_r < 0) {
                uint16_t best_sc = 65535;
                const int base = P.bypass_rows;
                const int nrows = P.rows - base;
                const int start = (nrows > 0) ? (P.hand - base) % nrows : 0;
                for (int step = 0; step < nrows; ++step) {
                    const int r = base + ((start + step) % nrows);
                    if (P.stamp[r] > round_call_start) continue;
                    if (P.score[r] < best_sc) {
                        best_sc = P.score[r];
                        best_r = r;
                        if (best_sc <= 1) break;
                    }
                }
                if (best_r < 0 || cand_score <= P.score[best_r] + 32) continue;
                P.hand = base + ((best_r - base + 1) % nrows);
            }

            const auto& HP = host_store.pools[host_store.layer_pool[ol]];
            const size_t nbytes = host_store.disk[size_t(ol) * n_experts + exp].slot_bytes();
            const uint8_t* src = HP.data + size_t(hslot) * HP.slot_bytes;
            uint8_t* dst = P.pool.as<uint8_t>() + size_t(best_r) * P.row_bytes;
            check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, copy_stream),
                       "adapt promote hot expert");
            cache.upload_bytes[1] += nbytes;

            const int old_owner = P.owner[best_r];
            if (old_owner >= 0) {
                cache.row_of[old_owner] = -1;
                h_slab_updates[n_upd++] = {old_owner, -1, h_host_slab_dev[old_owner]};
                set_occupied_score(P, best_r, cand_score);
            } else {
                --P.free_rows;
                P.score[best_r] = cand_score;
                ++P.score_buckets[score_bucket(cand_score)];
            }
            P.owner[best_r] = key;
            P.stamp[best_r] = cache.call;
            cache.row_of[key] = best_r;
            h_slab_updates[n_upd++] = {key, best_r, dst};
            ++swaps;
            ++adapt_swaps_total;
        }
        if (n_upd > 0) {
            check_cuda(cudaMemcpyAsync(d_slab_updates.ptr, h_slab_updates, size_t(n_upd) * sizeof(SlabUpdate),
                                       cudaMemcpyHostToDevice, copy_stream), "upload adapt slab updates");
            apply_slab_updates_kernel<<<1, 64, 0, copy_stream>>>(
                d_row_of.as<int>(), d_slab_ptrs.as<const uint8_t*>(), d_slab_updates.as<SlabUpdate>(), n_upd);
            check_cuda(cudaEventRecord(adapt_done_ev, copy_stream), "record adapt_done_ev");
            adapt_copy_pending = true;
        }
    }

    void shrink_vram_pools(size_t need_bytes) {
        if (!elastic_enabled || cache.pools.empty() || need_bytes == 0) return;
        check_cuda(cudaStreamSynchronize(copy_stream), "sync copy_stream before pool shrink");
        check_cuda(cudaStreamSynchronize(stream), "sync stream before pool shrink");

        size_t shrinkable_bytes = 0;
        for (const auto& P : cache.pools) {
            if (!P.pool.vmm) continue;
            const size_t min_b = P.pool.rounded_size(size_t(n_experts + P.bypass_rows) * P.row_bytes);
            if (P.pool.mapped > min_b) shrinkable_bytes += (P.pool.mapped - min_b);
        }
        if (shrinkable_bytes == 0) return;

        size_t freed = 0;
        bool any_changed = false;
        for (auto& P : cache.pools) {
            if (!P.pool.vmm || freed >= need_bytes) continue;
            const int min_rows = n_experts + P.bypass_rows;
            const size_t min_b = P.pool.rounded_size(size_t(min_rows) * P.row_bytes);
            if (P.pool.mapped <= min_b) continue;
            const size_t avail = P.pool.mapped - min_b;
            size_t share = (need_bytes >= shrinkable_bytes)
                ? avail
                : static_cast<size_t>((double(need_bytes) * double(avail)) / double(shrinkable_bytes));
            share = std::min(avail, ((share + P.pool.chunk - 1) / P.pool.chunk) * P.pool.chunk);
            if (share == 0) continue;

            const size_t new_mapped = P.pool.mapped - share;
            const int new_rows = std::max(min_rows, static_cast<int>(new_mapped / P.row_bytes));
            if (new_rows >= P.rows) continue;

            // Compact the hottest occupied rows from [new_rows, P.rows) into the coldest slots of [P.bypass_rows, new_rows).
            std::vector<int> dsts;
            dsts.reserve(new_rows - P.bypass_rows);
            for (int r = P.bypass_rows; r < new_rows; ++r) dsts.push_back(r);
            std::sort(dsts.begin(), dsts.end(), [&](int a, int b) {
                const bool ea = (P.owner[a] < 0), eb = (P.owner[b] < 0);
                if (ea != eb) return ea;
                return P.score[a] < P.score[b];
            });

            std::vector<int> srcs;
            for (int r = new_rows; r < P.rows; ++r) {
                if (P.owner[r] >= 0) srcs.push_back(r);
            }
            std::sort(srcs.begin(), srcs.end(), [&](int a, int b) { return P.score[a] > P.score[b]; });

            // Plan compaction first so any VRAM-only expert being dropped can be demoted to pinned
            // host RAM via D2H before its VRAM row is overwritten or unmapped.
            struct MovePlan { int src, dst; };
            std::vector<MovePlan> moves;
            std::vector<int> dropped_rows;
            size_t di = 0;
            for (int src : srcs) {
                if (di < dsts.size() && (P.owner[dsts[di]] < 0 || P.score[dsts[di]] < P.score[src])) {
                    const int dst = dsts[di++];
                    if (P.owner[dst] >= 0) dropped_rows.push_back(dst);
                    moves.push_back({src, dst});
                } else {
                    dropped_rows.push_back(src);
                }
            }

            std::vector<ik2::tier::HostExpertStore::DemoteReservation> shrink_demotes;
            try {
                if (cache.coop_tier && host_store.active && !host_store.all_in_ram && !dropped_rows.empty()) {
                    std::vector<uint8_t> row_dropped(P.rows, 0);
                    for (int r : dropped_rows) row_dropped[r] = 1;
                    auto shrink_vram_score = [&](int ol, int e) -> int {
                        if (ol < 0 || ol >= static_cast<int>(cache.offload_to_layer.size())) return -1;
                        const int lid = cache.offload_to_layer[ol];
                        const int k = lid * n_experts + e;
                        const int r = cache.row_of[k];
                        if (r < 0) return -1;
                        const VramPool& VP = cache.pools[cache.layer_pool[lid]];
                        if (r < VP.bypass_rows) return -1;
                        if (&VP == &P && (r >= new_rows || row_dropped[r])) return -1;
                        return static_cast<int>(VP.score[r]);
                    };
                    const uint64_t batch_tick = host_store.next_tick();
                    for (int r : dropped_rows) {
                        const int key = P.owner[r];
                        if (key < 0) continue;
                        const int ol = cache.offload_layer[key / n_experts];
                        const int exp = key % n_experts;
                        if (ol >= 0 && !host_store.has_in_ram(ol, exp)) {
                            const uint16_t sc = P.score[r];
                            auto res = host_store.reserve_demote(ol, exp, shrink_vram_score,
                                                                 sc > 0 ? uint8_t(4) : uint8_t(1), sc > 0, batch_tick);
                            if (res.dst) {
                                shrink_demotes.push_back(res);
                                check_cuda(cudaMemcpyAsync(res.dst, P.pool.as<uint8_t>() + size_t(r) * P.row_bytes,
                                                           res.bytes, cudaMemcpyDeviceToHost, stream),
                                           "demote shrunk expert to host store");
                            }
                        }
                    }
                }

                for (const auto& mv : moves) {
                    const int key = P.owner[mv.src];
                    if (P.owner[mv.dst] >= 0) cache.row_of[P.owner[mv.dst]] = -1;
                    check_cuda(cudaMemcpyAsync(P.pool.as<uint8_t>() + size_t(mv.dst) * P.row_bytes,
                                               P.pool.as<uint8_t>() + size_t(mv.src) * P.row_bytes,
                                               P.row_bytes, cudaMemcpyDeviceToDevice, stream),
                               "compact hot expert row");
                    P.owner[mv.dst] = key;
                    P.score[mv.dst] = P.score[mv.src];
                    P.stamp[mv.dst] = 0;
                    cache.row_of[key] = mv.dst;
                    P.owner[mv.src] = -1;
                    P.score[mv.src] = 0;
                    P.stamp[mv.src] = 0;
                }
                for (int r = new_rows; r < P.rows; ++r) {
                    if (P.owner[r] >= 0) {
                        cache.row_of[P.owner[r]] = -1;
                        P.owner[r] = -1;
                        P.score[r] = 0;
                        P.stamp[r] = 0;
                    }
                }
                check_cuda(cudaStreamSynchronize(stream), "sync after pool compaction");
            } catch (...) {
                cudaStreamSynchronize(stream);
                for (const auto& res : shrink_demotes) host_store.abort_demote(res);
                throw;
            }
            for (const auto& res : shrink_demotes) host_store.commit_demote(res, /*fence_seq=*/0);

            const size_t before_mapped = P.pool.mapped;
            P.pool.resize(size_t(new_rows) * P.row_bytes);
            P.rows = static_cast<int>(std::min<size_t>(size_t(P.n_layers) * n_experts, P.pool.mapped / P.row_bytes));
            P.owner.resize(P.rows, -1);
            P.score.resize(P.rows, 0);
            P.stamp.resize(P.rows, 0);
            const int res_rows = std::max(1, P.rows - P.bypass_rows);
            P.free_rows = 0;
            for (int r = P.bypass_rows; r < P.rows; ++r) {
                if (P.owner[r] < 0) ++P.free_rows;
            }
            rebuild_score_buckets(P);
            P.hand = P.bypass_rows + ((std::max(0, P.hand - P.bypass_rows)) % res_rows);
            P.prefill_hand = P.bypass_rows + ((std::max(0, P.prefill_hand - P.bypass_rows)) % res_rows);
            freed += (before_mapped > P.pool.mapped) ? (before_mapped - P.pool.mapped) : 0;
            any_changed = true;
        }
        if (any_changed) {
            cache.total_rows = 0;
            for (const auto& P : cache.pools) cache.total_rows += P.rows;
            sync_d_row_of_full();
        }
    }

    void grow_vram_pools() {
        if (!elastic_enabled || cache.pools.empty()) return;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
        const size_t keep_free = std::min(vram_headroom, size_t(512) << 20);
        if (free_b <= keep_free) return;
        size_t spare = free_b - keep_free;
        size_t pool_bytes = 0;
        for (const auto& P : cache.pools) pool_bytes += P.pool.mapped;

        bool any_changed = false;
        for (;;) {
            // Balance elastic growth across size-class pools by resident experts per layer,
            // matching init_expert_cache() instead of over-filling smaller pools in round-robin.
            VramPool* best = nullptr;
            double best_ratio = std::numeric_limits<double>::max();
            for (auto& P : cache.pools) {
                if (!P.pool.vmm) continue;
                const int max_rows = P.n_layers * n_experts;
                if (P.rows >= max_rows || P.pool.mapped >= P.pool.reserved) continue;
                if (spare < P.pool.chunk) continue;
                if (pool_bytes + P.pool.chunk > cache.cap_bytes) continue;   // honour TINTERO_QWEN4_EXPERT_CACHE_MIB
                const double ratio = double(std::max(0, P.rows - P.bypass_rows)) / double(std::max(1, P.n_layers));
                if (ratio < best_ratio) {
                    best_ratio = ratio;
                    best = &P;
                }
            }
            if (!best) break;
            VramPool& P = *best;
            const int max_rows = P.n_layers * n_experts;
            const size_t target = std::min(P.pool.reserved, P.pool.mapped + P.pool.chunk);
            if (!P.pool.resize(target)) break;
            spare -= P.pool.chunk;
            pool_bytes += P.pool.chunk;
            const int new_rows = std::min(max_rows, static_cast<int>(P.pool.mapped / P.row_bytes));
            if (new_rows > P.rows) {
                P.free_rows += (new_rows - P.rows);
                P.owner.resize(new_rows, -1);
                P.score.resize(new_rows, 0);
                P.stamp.resize(new_rows, 0);
                P.rows = new_rows;
                any_changed = true;
            }
        }
        if (any_changed) {
            cache.total_rows = 0;
            for (const auto& P : cache.pools) cache.total_rows += P.rows;
        }
    }

    void init_expert_cache(size_t bytes) {
        cache.layer_pool.assign(layers.size(), -1);
        cache.offload_layer.assign(layers.size(), -1);
        cache.offload_to_layer.clear();
        cache.row_of.assign(layers.size() * n_experts, -1);
        cache.seen_freq.assign(layers.size() * n_experts, 0);
        cache.prefill_freq.assign(layers.size() * n_experts, 0);
        cache.decode_total_freq.assign(layers.size() * n_experts, 0);
        cache.profile_hot.assign(layers.size() * n_experts, 0);

        std::map<size_t, std::vector<int>> by_sb;
        size_t max_sb = 0;
        int n_offloaded = 0;
        size_t total_offload_bytes = 0;
        for (GpuLayer& L : layers) {
            if (L.down_exps.on_gpu) continue;   // already resident: e.g. the MTP block
            size_t raw = 0;
            for (TensorView* view : expert_tensors(L)) raw += view->expert_bytes;
            const size_t sb = (raw + 255) & ~size_t(255);
            by_sb[sb].push_back(L.id);
            max_sb = std::max(max_sb, sb);
            cache.offload_layer[L.id] = n_offloaded++;
            cache.offload_to_layer.push_back(L.id);
            total_offload_bytes += size_t(n_experts) * sb;
        }
        if (n_offloaded == 0) return;
        cache.max_row_bytes = max_sb;
        for (const GpuLayer& L : layers) {
            if (!L.down_exps.on_gpu) { cache.first_offloaded = L.id; break; }
        }
        if (size_t cap = 0; parse_env_mib("TINTERO_QWEN4_EXPERT_CACHE_MIB", cap) && cap > 0) cache.cap_bytes = cap;

        // Coalesce distinct layer size classes into <= 4 pools via exact DP minimizing padded bytes,
        // keeping the minimum floor (n_experts per pool) small enough to shrink cleanly for prefill.
        struct SizeGroup {
            size_t row_bytes = 0;
            std::vector<int> layers;
        };
        std::vector<SizeGroup> raw_groups;
        raw_groups.reserve(by_sb.size());
        for (const auto& kv : by_sb) raw_groups.push_back({kv.first, kv.second});

        // Under elastic VMM, keep >= 1.15 GiB of shrinkable headroom (or 30% on tiny budgets)
        // so chunk=1024 prefill scratch never OOMs when mixed-quant models have many size classes.
        const size_t floor_cap = elastic_enabled
            ? ((bytes > (size_t(1600) << 20)) ? std::min(bytes - (size_t(1152) << 20), (bytes * 55) / 100) : (bytes * 70) / 100)
            : bytes;

        std::vector<SizeGroup> chosen_groups;
        const int C = static_cast<int>(raw_groups.size());
        const int max_k = std::min(C, 4);
        for (int K = max_k; K >= 2; --K) {
            constexpr size_t kInf = std::numeric_limits<size_t>::max() / 4;
            std::vector<std::vector<size_t>> dp(K + 1, std::vector<size_t>(C + 1, kInf));
            std::vector<std::vector<int>> prev(K + 1, std::vector<int>(C + 1, -1));
            std::vector<int> pref_layers(C + 1, 0);
            for (int i = 0; i < C; ++i) pref_layers[i + 1] = pref_layers[i] + static_cast<int>(raw_groups[i].layers.size());
            dp[0][0] = 0;
            for (int k = 1; k <= K; ++k) {
                for (int j = k; j <= C; ++j) {
                    const size_t sb = raw_groups[j - 1].row_bytes;
                    for (int i = k - 1; i < j; ++i) {
                        if (dp[k - 1][i] >= kInf) continue;
                        const size_t cost = dp[k - 1][i] + size_t(pref_layers[j] - pref_layers[i]) * sb;
                        if (cost < dp[k][j]) {
                            dp[k][j] = cost;
                            prev[k][j] = i;
                        }
                    }
                }
            }
            if (dp[K][C] >= kInf) continue;
            std::vector<SizeGroup> cand(K);
            size_t floor_b = 0;
            int cur = C;
            for (int k = K; k >= 1; --k) {
                const int start = prev[k][cur];
                cand[k - 1].row_bytes = raw_groups[cur - 1].row_bytes;
                for (int idx = start; idx < cur; ++idx) {
                    for (int lid : raw_groups[idx].layers) cand[k - 1].layers.push_back(lid);
                }
                floor_b += size_t(n_experts) * cand[k - 1].row_bytes;
                cur = start;
            }
            if (floor_b <= floor_cap && floor_b <= bytes) {
                chosen_groups = std::move(cand);
                break;
            }
        }

        size_t min_split_bytes = 0;
        for (const auto& g : chosen_groups) min_split_bytes += size_t(n_experts) * g.row_bytes;
        const bool split_pools = (chosen_groups.size() > 1 && min_split_bytes <= bytes);

        if (split_pools) {
            cache.pools.resize(chosen_groups.size());
            for (size_t pi = 0; pi < chosen_groups.size(); ++pi) {
                cache.pools[pi].row_bytes = chosen_groups[pi].row_bytes;
                cache.pools[pi].n_layers = static_cast<int>(chosen_groups[pi].layers.size());
                for (int lid : chosen_groups[pi].layers) cache.layer_pool[lid] = static_cast<int>(pi);
            }
            // Start each pool at n_experts, then distribute remaining budget proportionally to layer count.
            size_t rem = bytes - min_split_bytes;
            for (auto& P : cache.pools) P.rows = n_experts;
            auto extra_bytes = [&](double extra_per_layer) {
                size_t u = 0;
                for (const auto& P : cache.pools) {
                    const int max_extra = P.n_layers * n_experts - P.rows;
                    const int add = std::clamp(static_cast<int>(std::floor(P.n_layers * extra_per_layer)), 0, max_extra);
                    u += size_t(add) * P.row_bytes;
                }
                return u;
            };
            double lo = 0.0, hi = double(n_experts);
            for (int it = 0; it < 50; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (extra_bytes(mid) <= rem) lo = mid; else hi = mid;
            }
            size_t used = 0;
            for (auto& P : cache.pools) {
                const int max_extra = P.n_layers * n_experts - P.rows;
                const int add = std::clamp(static_cast<int>(std::floor(P.n_layers * lo)), 0, max_extra);
                P.rows += add;
                used += size_t(add) * P.row_bytes;
            }
            rem -= used;
            bool grew = true;
            while (grew) {
                grew = false;
                for (auto& P : cache.pools) {
                    if (P.rows < P.n_layers * n_experts && P.row_bytes <= rem) {
                        ++P.rows;
                        rem -= P.row_bytes;
                        grew = true;
                    }
                }
            }
        } else {
            cache.pools.resize(1);
            cache.pools[0].row_bytes = max_sb;
            cache.pools[0].n_layers = n_offloaded;
            cache.pools[0].rows = static_cast<int>(std::min<size_t>(bytes / max_sb, size_t(n_offloaded) * n_experts));
            if (cache.pools[0].rows < n_experts) {
                throw std::runtime_error("Qwen4 GPU: not enough GPU memory for one layer of experts");
            }
            for (GpuLayer& L : layers) {
                if (!L.down_exps.on_gpu) cache.layer_pool[L.id] = 0;
            }
        }

        size_t total_vram_bytes = 0;
        cache.total_rows = 0;
        const size_t pool_vmm_chunk = std::max(vmm_gran, size_t(16) << 20);
        for (auto& P : cache.pools) {
            const size_t max_pool_bytes = size_t(P.n_layers) * n_experts * P.row_bytes;
            const size_t init_pool_bytes = size_t(P.rows) * P.row_bytes;
            if (elastic_enabled && max_pool_bytes >= vmm_gran) {
                P.pool.reserve_vmm(max_pool_bytes, pool_vmm_chunk, device_id);
                size_t want = init_pool_bytes;
                const size_t min_b = size_t(n_experts) * P.row_bytes;
                while (!P.pool.resize(want)) {
                    if (want <= min_b) {
                        throw std::runtime_error("Qwen4 GPU: out of VRAM mapping elastic expert cache");
                    }
                    want = (want > P.pool.chunk + min_b) ? (want - P.pool.chunk) : min_b;
                }
                P.rows = std::min(P.n_layers * n_experts, static_cast<int>(P.pool.mapped / P.row_bytes));
            } else {
                P.pool.alloc_static(init_pool_bytes);
            }
            const int want_bpb = (doorbell_bypass_opt && P.rows >= n_experts + 32) ? std::max(k_used, 16) : k_used;
            P.bypass_per_bank = (!cache.no_bypass && k_used <= 16 && P.rows >= n_experts + 2 * want_bpb) ? want_bpb : 0;
            P.bypass_rows = 2 * P.bypass_per_bank;
            P.free_rows = P.rows - P.bypass_rows;
            P.hand = P.bypass_rows;
            P.prefill_hand = P.bypass_rows;
            if (P.bypass_per_bank > 0) {
                for (int b = 0; b < 2; ++b) {
                    check_cuda(cudaEventCreateWithFlags(&P.bypass_done_ev[b], cudaEventDisableTiming), "create bypass_done_ev");
                    P.bypass_done_rec[b] = false;
                }
            }
            P.owner.assign(P.rows, -1);
            P.score.assign(P.rows, 0);
            P.stamp.assign(P.rows, 0);
            std::memset(P.score_buckets, 0, sizeof(P.score_buckets));
            cache.total_rows += P.rows;
            total_vram_bytes += P.pool.mapped;
        }

        // Single flat GPU lookup table d_row_of[n_blocks * n_experts] initialized to -1.
        d_row_of.alloc(cache.row_of.size() * sizeof(int));
        sync_d_row_of_full();

        // Build DiskExpertLoc metadata BEFORE rewriting TensorView::data/expert_bytes to VRAM cache.
        std::vector<ik2::tier::DiskExpertLoc> disk_locs(size_t(n_offloaded) * n_experts);
        bool can_direct_io = !weights.shard_paths().empty();
        for (GpuLayer& L : layers) {
            if (L.down_exps.on_gpu) continue;
            const int ol = cache.offload_layer[L.id];
            const int pi = cache.layer_pool[L.id];
            const VramPool& P = cache.pools[pi];

            if (L.moe_fused) {
                if (L.gate_up_exps.file_idx < 0 || L.down_exps.file_idx < 0) can_direct_io = false;
                const size_t gu_b = L.gate_up_exps.expert_bytes;
                const size_t dn_b = L.down_exps.expert_bytes;
                for (int e = 0; e < n_experts; ++e) {
                    auto& loc = disk_locs[size_t(ol) * n_experts + e];
                    loc.file_idx[0] = L.gate_up_exps.file_idx;
                    loc.off[0] = L.gate_up_exps.file_offset + uint64_t(e) * gu_b;
                    loc.bytes[0] = gu_b;
                    loc.file_idx[1] = L.gate_up_exps.file_idx;
                    loc.off[1] = loc.off[0] + gu_b;
                    loc.bytes[1] = 0;
                    loc.file_idx[2] = L.down_exps.file_idx;
                    loc.off[2] = L.down_exps.file_offset + uint64_t(e) * dn_b;
                    loc.bytes[2] = dn_b;
                }
            } else {
                if (L.gate_exps.file_idx < 0 || L.up_exps.file_idx < 0 || L.down_exps.file_idx < 0) can_direct_io = false;
                const size_t g_b = L.gate_exps.expert_bytes;
                const size_t u_b = L.up_exps.expert_bytes;
                const size_t d_b = L.down_exps.expert_bytes;
                for (int e = 0; e < n_experts; ++e) {
                    auto& loc = disk_locs[size_t(ol) * n_experts + e];
                    loc.file_idx[0] = L.gate_exps.file_idx;
                    loc.off[0] = L.gate_exps.file_offset + uint64_t(e) * g_b;
                    loc.bytes[0] = g_b;
                    loc.file_idx[1] = L.up_exps.file_idx;
                    loc.off[1] = L.up_exps.file_offset + uint64_t(e) * u_b;
                    loc.bytes[1] = u_b;
                    loc.file_idx[2] = L.down_exps.file_idx;
                    loc.off[2] = L.down_exps.file_offset + uint64_t(e) * d_b;
                    loc.bytes[2] = d_b;
                }
            }

            // Save contiguous slab offsets BEFORE rewriting TensorView::expert_bytes to P.row_bytes.
            L.slab_up_off = L.moe_fused ? (size_t(ff_dim) * L.gate_up_exps.row_bytes) : L.gate_exps.expert_bytes;
            L.slab_dn_off = L.moe_fused ? L.gate_up_exps.expert_bytes : (L.gate_exps.expert_bytes + L.up_exps.expert_bytes);

            // Rewrite TensorView pointers so GPU kernels address experts as pool + slot * row_bytes.
            // Under VMM, P.pool.ptr is a fixed virtual address that remains valid across resizes.
            size_t offset = 0;
            for (TensorView* view : expert_tensors(L)) {
                L.expert_host_bytes.push_back(view->expert_bytes);
                view->data = P.pool.as<uint8_t>() + offset;
                offset += view->expert_bytes;
                view->expert_bytes = P.row_bytes;
                view->on_gpu = true;
            }
            L.slot_of_ptr = d_row_of.as<int>() + size_t(L.id) * n_experts;
        }

        // Initialize Tier-2 pinned HostExpertStore + O_DIRECT cold tail unless explicitly disabled.
        static constexpr int kHostStageBankSize = 32;
        static constexpr int kHostStageTotal = kHostStageBankSize * 2;
        size_t host_budget = 0;
        bool host_cache_enabled = true;
        if (size_t parsed = 0; parse_env_mib("TINTERO_QWEN4_HOST_CACHE_MIB", parsed)) {
            if (parsed == 0) host_cache_enabled = false;
            else host_budget = std::min(parsed, total_offload_bytes);
        } else {
            const auto ram = ik2::tier::query_host_ram();
            const size_t cg = query_cgroup_memory_limit();
            const size_t sys_b = ram.avail > (size_t(2048) << 20) ? (ram.avail - (size_t(2048) << 20)) : 0;
            // Reserve ~2.5 GiB inside cgroup for Python + vision mmproj (~0.9 GiB) + pinned stage + prompt overhead.
            const size_t cg_b = (cg > 0)
                ? (cg > (size_t(2560) << 20) ? (cg - (size_t(2560) << 20)) : 0)
                : std::numeric_limits<size_t>::max();
            host_budget = std::min({sys_b, cg_b, total_offload_bytes});
        }

        if (can_direct_io && host_cache_enabled && host_budget >= max_sb * 64) {
            const unsigned hw = std::thread::hardware_concurrency();
            const int io_threads = static_cast<int>(std::clamp<unsigned>(hw, 4u, 8u));
            auto alloc_pinned = [want_map = zero_copy_opt](size_t n) -> uint8_t* {
                void* p = nullptr;
                if (want_map && cudaHostAlloc(&p, n, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
                    return static_cast<uint8_t*>(p);
                }
                if (want_map) cudaGetLastError();
                if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess) return nullptr;
                return static_cast<uint8_t*>(p);
            };
            auto free_pinned = [](uint8_t* p) {
                if (p) cudaFreeHost(p);
            };
            auto wait_fence = [this](uint64_t seq) {
                if (seq == 0) return;
                if (dma_fence_seq >= seq && (dma_fence_seq - seq) < static_cast<uint64_t>(kFenceSlots)) {
                    check_cuda(cudaEventSynchronize(dma_fences[seq % kFenceSlots]), "wait host dma fence");
                } else {
                    check_cuda(cudaStreamSynchronize(copy_stream), "wait host copy stream");
                }
            };
            try {
                host_store.init(weights.shard_paths(), n_offloaded, n_experts, std::move(disk_locs),
                                host_budget, io_threads, true, alloc_pinned, free_pinned, wait_fence,
                                kHostStageTotal, /*always_stage=*/true);
                for (int i = 0; i < 2; ++i) {
                    check_cuda(cudaEventCreateWithFlags(&cache.stage_ev[i], cudaEventDisableTiming), "create host stage_ev");
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "tintero: host pinned expert store unavailable (%s), falling back to mmap staging\n", e.what());
                host_store.release();
            }
        }

        if (!host_store.active) {
            for (int i = 0; i < 2; ++i) {
                check_cuda(cudaMallocHost(&cache.staging[i], ExpertCache::kStagingRows * max_sb), "allocate expert staging");
                check_cuda(cudaEventCreateWithFlags(&cache.stage_ev[i], cudaEventDisableTiming), "create stage_ev");
            }
        }

        // Load persisted hot-expert profile before RAM/VRAM preloading so partial host stores
        // prioritize hot experts in sequential startup reads and seed VRAM immediately.
        if (host_store.active) {
            load_expert_profile();
        }

        // Preload pinned RAM (all offloaded experts when they fit, or the hottest subset when
        // host memory is partial), then map zero-copy slabs or pre-fill the VRAM cache from RAM.
        if (host_store.active && host_preload_opt) {
            std::vector<uint64_t> ram_counts;
            if (!host_store.all_in_ram && !cache.profile_hot.empty()) {
                ram_counts.assign(size_t(n_offloaded) * n_experts, 0);
                bool any_hot = false;
                for (int ol = 0; ol < n_offloaded; ++ol) {
                    const int lid = cache.offload_to_layer[ol];
                    for (int e = 0; e < n_experts; ++e) {
                        const uint64_t h = cache.profile_hot[size_t(lid) * n_experts + e];
                        ram_counts[size_t(ol) * n_experts + e] = h;
                        if (h > 0) any_hot = true;
                    }
                }
                if (!any_hot) ram_counts.clear();
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto wr = host_store.warm_ram(ram_counts);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "tintero: Qwen4 host RAM preloaded: %d experts (%.2f GiB) in %.2f s (%.1f GB/s)\n",
                         wr.loaded, double(wr.bytes) / double(size_t(1) << 30), sec,
                         sec > 1e-6 ? (double(wr.bytes) / 1e9 / sec) : 0.0);

            if (zero_copy_opt && host_store.all_in_ram && wr.loaded == n_offloaded * n_experts) {
                host_pool_dev_ptrs.assign(host_store.pools.size(), nullptr);
                bool all_mapped = !host_store.pools.empty();
                for (size_t p = 0; p < host_store.pools.size(); ++p) {
                    if (!host_store.pools[p].data) { all_mapped = false; break; }
                    void* dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, host_store.pools[p].data, 0) != cudaSuccess || !dp) {
                        cudaGetLastError();
                        all_mapped = false;
                        break;
                    }
                    host_pool_dev_ptrs[p] = static_cast<const uint8_t*>(dp);
                }
                if (all_mapped) {
                    host_pools_mapped = true;
                    h_host_slab_dev.assign(layers.size() * n_experts, nullptr);
                    bool all_valid = true;
                    for (int ol = 0; ol < n_offloaded; ++ol) {
                        const int lid = cache.offload_to_layer[ol];
                        const int hp = host_store.layer_pool[ol];
                        const auto& HP = host_store.pools[hp];
                        for (int e = 0; e < n_experts; ++e) {
                            const int hslot = host_store.loc[size_t(ol) * n_experts + e];
                            if (hslot < 0) { all_valid = false; break; }
                            h_host_slab_dev[size_t(lid) * n_experts + e] =
                                host_pool_dev_ptrs[hp] + size_t(hslot) * HP.slot_bytes;
                        }
                        if (!all_valid) break;
                    }
                    if (all_valid) {
                        d_slab_ptrs.alloc(layers.size() * n_experts * sizeof(const uint8_t*));
                        zero_copy_slabs_ready = true;
                        const auto tf0 = std::chrono::steady_clock::now();
                        fill_free_vram_rows_from_host();
                        sync_d_row_of_full();
                        const double fsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
                        std::fprintf(stderr, "tintero: Qwen4 zero-copy mapped slabs: on (VRAM prefilled in %.2f s, adapt=%d/%d/%d, down_q8=%s)\n",
                                     fsec, adapt_every, adapt_min_freq, adapt_max_swaps, down_q8_opt ? "on" : "off");
                    }
                }
            }
            if (!zero_copy_slabs_ready && wr.loaded > 0) {
                const auto tf0 = std::chrono::steady_clock::now();
                warm_vram_cache_for_decode(/*allow_replace_cold=*/false);
                int seeded = 0;
                for (const auto& P : cache.pools) seeded += (P.rows - P.bypass_rows) - P.free_rows;
                if (seeded > 0) {
                    const double fsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
                    std::fprintf(stderr, "tintero: Qwen4 expert cache seeded from profile: %d rows in %.2f s\n", seeded, fsec);
                }
            }
        }

        std::fprintf(stderr, "tintero: Qwen4 expert cache: %d of %d experts, %.2f GiB (%zu size %s, overlap=%s)\n",
                     cache.total_rows, n_offloaded * n_experts,
                     double(total_vram_bytes) / double(size_t(1) << 30),
                     cache.pools.size(), cache.pools.size() == 1 ? "class" : "classes",
                     split_hit_overlap ? "on" : "off");
        if (host_store.active) {
            std::fprintf(stderr, "tintero: Qwen4 pinned host expert pool: %d of %d experts, %.2f GiB (direct=%s, threads=%d)\n",
                         host_store.total_ram_slots(), n_offloaded * n_experts,
                         double(host_store.total_ram_bytes()) / double(size_t(1) << 30),
                         (!host_store.files.empty() && host_store.files[0].is_direct()) ? "on" : "off",
                         host_store.io_pool.size());
        }
    }

    int pick_vram_victim(VramPool& P, bool is_prefill, int cur_layer) {
        const uint32_t cur_call = cache.call;
        const int base = P.bypass_rows;
        const int nrows = P.rows - base;
        if (is_prefill && cache.prefill_farthest) {
            // A prompt visits the layers in a cycle, so the cold expert needed last is one of the
            // layer read just before this one, then of the layer before that. Evicting in load
            // order instead drops every layer shortly before its turn comes round again.
            if (P.free_rows > 0) {
                for (int step = 0; step < nrows; ++step) {
                    const int r = P.prefill_hand;
                    P.prefill_hand = base + ((r - base + 1) % nrows);
                    if (P.owner[r] < 0) return r;
                }
            }
            const int blocks = static_cast<int>(layers.size());
            if (P.far_layer != cur_layer) {
                P.far_layer = cur_layer;
                P.far_next = 0;
            }
            // Rows this scan passed stay unusable while the layer is read: decode-hot, or taken by it.
            for (const int end = (blocks - 1) * n_experts; P.far_next < end; ++P.far_next) {
                const int layer = ((cur_layer - 1 - P.far_next / n_experts) % blocks + blocks) % blocks;
                const int pool = cache.layer_pool[layer];
                if (pool < 0 || &cache.pools[pool] != &P) continue;
                const int r = cache.row_of[layer * n_experts + P.far_next % n_experts];
                if (r >= base && r < P.rows && P.stamp[r] != cur_call && P.score[r] <= 1) return r;
            }
        }
        if (is_prefill) {
            if (cache.prefill_lfu) {
                if (P.free_rows > 0) {
                    for (int step = 0; step < nrows; ++step) {
                        const int r = P.prefill_hand;
                        P.prefill_hand = base + ((r - base + 1) % nrows);
                        if (P.owner[r] < 0) return r;
                    }
                }
                int best = -1;
                uint64_t best_rank = std::numeric_limits<uint64_t>::max();
                const int start = P.prefill_hand - base;
                for (int step = 0; step < nrows; ++step) {
                    const int r = base + ((start + step) % nrows);
                    if (P.owner[r] < 0) {
                        P.prefill_hand = base + ((r - base + 1) % nrows);
                        return r;
                    }
                    if (P.stamp[r] == cur_call) continue;
                    const int owner = P.owner[r];
                    const uint64_t has_decode = (P.score[r] > 0) ? 1ULL : 0ULL;
                    const uint64_t same_layer = ((owner / n_experts) == cur_layer) ? 1ULL : 0ULL;
                    const uint64_t rank = (has_decode << 41) | (same_layer << 40) |
                                          (uint64_t(P.score[r]) << 24) | uint64_t(cache.prefill_freq[owner] & 0xFFFFFFu);
                    if (rank < best_rank) {
                        best_rank = rank;
                        best = r;
                        if (rank == 0) break;
                    }
                }
                if (best >= 0) {
                    P.prefill_hand = base + ((best - base + 1) % nrows);
                    return best;
                }
            }
            // Pass 1: prefer empty or cold/prefill slots (score == 0) from OTHER layers so both
            // decode-hot experts AND already-loaded experts of the current layer-major window survive!
            for (int step = 0; step < nrows; ++step) {
                const int r = P.prefill_hand;
                P.prefill_hand = base + ((r - base + 1) % nrows);
                if (P.owner[r] < 0) return r;
                if (P.stamp[r] != cur_call && P.score[r] == 0 && (P.owner[r] / n_experts) != cur_layer) return r;
            }
            // Pass 2: any score == 0 row not needed in this call.
            for (int step = 0; step < nrows; ++step) {
                const int r = P.prefill_hand;
                P.prefill_hand = base + ((r - base + 1) % nrows);
                if (P.stamp[r] != cur_call && P.score[r] == 0) return r;
            }
            // Pass 3: lowest-score row (preferring other layers first).
            int best = -1;
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            for (int step = 0; step < nrows; ++step) {
                const int r = P.prefill_hand;
                P.prefill_hand = base + ((r - base + 1) % nrows);
                if (P.stamp[r] == cur_call) continue;
                const uint32_t same_layer = ((P.owner[r] / n_experts) == cur_layer) ? 1u : 0u;
                const uint32_t rank = (uint32_t(P.score[r]) << 1) | same_layer;
                if (rank < best_rank) {
                    best_rank = rank;
                    best = r;
                }
            }
            if (best >= 0) return best;
        } else {
            if (cache.prefill_lfu && P.free_rows == 0 && P.score_buckets[0] > 0) {
                int best = -1;
                uint32_t best_freq = std::numeric_limits<uint32_t>::max();
                const int start = P.hand - base;
                for (int step = 0; step < nrows; ++step) {
                    const int r = base + ((start + step) % nrows);
                    if (P.owner[r] < 0) {
                        P.hand = base + ((r - base + 1) % nrows);
                        return r;
                    }
                    if (P.stamp[r] == cur_call || P.score[r] > 0) continue;
                    const uint32_t f = cache.prefill_freq[P.owner[r]];
                    if (f < best_freq) {
                        best_freq = f;
                        best = r;
                        if (f == 0) break;
                    }
                }
                if (best >= 0) {
                    P.hand = base + ((best - base + 1) % nrows);
                    return best;
                }
            }
            // Decode ClassLRU clock: scan up to 8 threshold buckets, preferring empty and lowest decayed score.
            if (P.free_rows > 0) {
                for (int step = 0; step < nrows; ++step) {
                    const int r = P.hand;
                    P.hand = base + ((r - base + 1) % nrows);
                    if (P.owner[r] < 0) return r;
                }
            }
            static constexpr uint16_t kThresholds[8] = {0, 16, 32, 64, 128, 256, 384, 512};
            for (int b = 0; b < 8; ++b) {
                if (cache.coop_tier && P.score_buckets[b] == 0) continue;
                const uint16_t thresh = kThresholds[b];
                for (int step = 0; step < nrows; ++step) {
                    const int r = P.hand;
                    P.hand = base + ((r - base + 1) % nrows);
                    if (P.owner[r] < 0) return r;
                    if (P.stamp[r] == cur_call) continue;
                    if (P.score[r] <= thresh) return r;
                }
            }
        }
        throw std::runtime_error("Qwen4 GPU: expert cache exhausted within a single layer call");
    }

    // Open one cache call for a layer and stamp the routed experts that are already in VRAM.
    void stamp_routed_hits(GpuLayer& L, int M, const int* route_ids) {
        const size_t count = size_t(M) * k_used;
        const bool is_decode = (M <= kSmallBatch);
        VramPool& P = cache.pools[cache.layer_pool[L.id]];
        if (L.id == cache.first_offloaded) {
            cache.tokens[is_decode] += M;
            if (is_decode && cache.trace_every > 0 && ((cache.decode_calls + 1) % cache.trace_every) == 0) {
                std::fprintf(stderr, "qwen4 cache trace: tokens=%ld misses=%ld uploaded_mib=%.1f disk_mib=%.1f rows=%d\n",
                             cache.tokens[1], cache.decode_misses,
                             double(cache.upload_bytes[1]) / double(1 << 20),
                             double(cache.disk_bytes[1]) / double(1 << 20), cache.total_rows);
            }
        }
        if (is_decode && L.id == cache.first_offloaded) {
            ++cache.decode_calls;
            if ((cache.decode_calls & 63) == 0) {
                for (auto& pool : cache.pools) {
                    for (uint16_t& s : pool.score) s >>= 1;
                    rebuild_score_buckets(pool);
                }
                for (uint8_t& f : cache.seen_freq) f >>= 1;
            }
            if ((cache.decode_calls & 511) == 0) {
                save_expert_profile();
            }
        }

        ++cache.call;
        // Pass 1: stamp ALL VRAM hits BEFORE picking any victim in Pass 2.
        // This guarantees a miss early in the batch can never evict a hit later in the same batch,
        // and keeps split hit/miss overlap strictly race-free.
        for (size_t i = 0; i < count; ++i) {
            const int expert = route_ids[i];
            const int key = L.id * n_experts + expert;
            if (!is_decode && cache.prefill_lfu && cache.prefill_freq[key] < 0xFFFFFFu) ++cache.prefill_freq[key];
            const int row = cache.row_of[key];
            if (row >= 0) {
                if (P.stamp[row] != cache.call) {
                    ++cache.hits;
                    if (is_decode) {
                        ++cache.decode_hits;
                        set_occupied_score(P, row, static_cast<uint16_t>(std::min<int>(512, int(P.score[row]) + 64)));
                        if (cache.seen_freq[key] < 255) ++cache.seen_freq[key];
                        if (cache.decode_total_freq[key] < 0x3FFFFFFFu) ++cache.decode_total_freq[key];
                    }
                    P.stamp[row] = cache.call;
                }
            }
        }
    }

    // Bring the experts the router picked for M tokens into the VRAM cache asynchronously on copy_stream.
    // Returns true if any missed experts were uploaded (requiring the miss pass on `stream`).
    bool cache_routed_experts(GpuLayer& L, int M, bool cold_prune,
                              int* used_bypass_bank_out = nullptr,
                              BypassClears* bypass_clears_out = nullptr) {
        const size_t count = size_t(M) * k_used;
        const bool is_decode = (M <= kSmallBatch);
        const int pi = cache.layer_pool[L.id];
        VramPool& P = cache.pools[pi];

        // Wait ONLY for the tiny route_ids (and route_w if pruning) D2H copy.
        check_cuda(cudaEventSynchronize(route_d2h_ev), "sync route_d2h");

        stamp_routed_hits(L, M, h_route_ids);
        cache.missed.clear();
        cache.demotes.clear();
        cache.reserved_demotes.clear();
        cache.row_updates.clear();
        if (used_bypass_bank_out) *used_bypass_bank_out = -1;
        if (bypass_clears_out) bypass_clears_out->count = 0;

        // Optional opt-in cold-expert pruning (decode only, hits are never pruned, L2-RMS renormalized).
        uint8_t slot_pruned[kSmallBatch * 32];
        bool weights_modified = false;
        if (cold_prune && count <= sizeof(slot_pruned)) {
            std::memset(slot_pruned, 0, count);
            for (int m = 0; m < M; ++m) {
                const size_t base = size_t(m) * k_used;
                int kept = 0;
                float kept_mass = 0.0f;
                float total_mass = 0.0f;
                float orig_l2 = 0.0f;
                std::pair<float, int> misses_m[32];
                int n_miss = 0;
                for (int s = 0; s < k_used; ++s) {
                    const float w = h_route_w[base + s];
                    total_mass += w;
                    orig_l2 += w * w;
                    const int key = L.id * n_experts + h_route_ids[base + s];
                    if (cache.row_of[key] >= 0) {
                        ++kept;
                        kept_mass += w;
                    } else if (n_miss < 32) {
                        misses_m[n_miss++] = {w, s};
                    }
                }
                std::sort(misses_m, misses_m + n_miss, [](const auto& a, const auto& b) { return a.first > b.first; });
                bool token_pruned = false;
                for (int j = 0; j < n_miss; ++j) {
                    const float w = misses_m[j].first;
                    const int s = misses_m[j].second;
                    bool drop = false;
                    if (cold_cap > 0 && kept >= cold_cap) {
                        drop = true;
                    } else if (cold_min > 0 && kept >= cold_min) {
                        if (cold_mass <= 0.0f || kept_mass >= cold_mass * total_mass) drop = true;
                    } else if (cold_min == 0 && cold_mass > 0.0f && kept >= 1 && kept_mass >= cold_mass * total_mass) {
                        drop = true;
                    }
                    if (drop) {
                        slot_pruned[base + s] = 1;
                        h_route_w[base + s] = 0.0f;
                        token_pruned = true;
                        ++cold_pruned_experts;
                    } else {
                        ++kept;
                        kept_mass += w;
                    }
                }
                cold_total_experts += k_used;
                if (token_pruned) {
                    weights_modified = true;
                    float kept_l2 = 0.0f;
                    for (int s = 0; s < k_used; ++s) {
                        const float w = h_route_w[base + s];
                        kept_l2 += w * w;
                    }
                    if (kept_l2 > 0.0f && orig_l2 > 0.0f) {
                        const float scale = std::sqrt(orig_l2 / kept_l2);
                        for (int s = 0; s < k_used; ++s) h_route_w[base + s] *= scale;
                    }
                }
            }
        }

        // Pass 2: allocate victim rows (or streaming bypass slots for cold 1..3-hit misses).
        bool any_eviction = false;
        int used_bypass_bank = -1;
        int bypass_used = 0;
        for (size_t i = 0; i < count; ++i) {
            if (cold_prune && i < sizeof(slot_pruned) && slot_pruned[i]) continue;
            const int expert = h_route_ids[i];
            const int key = L.id * n_experts + expert;
            if (cache.row_of[key] >= 0) continue;   // hit (Pass 1) or duplicate miss in this batch
            if (is_decode && cache.seen_freq[key] < 255) ++cache.seen_freq[key];
            ++cache.misses;
            if (is_decode) ++cache.decode_misses;
            const bool use_bypass = (M == 1) && (used_bypass_bank_out != nullptr) && (bypass_clears_out != nullptr) &&
                                    (P.bypass_per_bank > 0) && (P.free_rows == 0) &&
                                    (int(cache.seen_freq[key]) < cache.bypass_min_freq) &&
                                    (bypass_used < P.bypass_per_bank);
            int row = -1;
            if (use_bypass) {
                if (used_bypass_bank < 0) used_bypass_bank = P.bypass_bank;
                row = used_bypass_bank * P.bypass_per_bank + bypass_used++;
                ++cache.decode_bypasses;
                bypass_clears_out->keys[bypass_clears_out->count++] = key;
            } else {
                row = pick_vram_victim(P, !is_decode, L.id);
                const int old_owner = P.owner[row];
                const uint16_t old_score = P.score[row];
                if (old_owner >= 0) {
                    if (cache.coop_tier && host_store.active && !host_store.all_in_ram) {
                        const int old_l = old_owner / n_experts;
                        const int old_e = old_owner % n_experts;
                        const int old_ol = cache.offload_layer[old_l];
                        if (old_ol >= 0 && !host_store.has_in_ram(old_ol, old_e)) {
                            cache.demotes.push_back({old_ol, old_e, row, old_score});
                        }
                    }
                    cache.row_of[old_owner] = -1;
                    cache.row_updates.push_back(make_int2(old_owner, -1));
                    any_eviction = true;
                } else {
                    --P.free_rows;
                    ++P.score_buckets[score_bucket(is_decode ? 64 : 0)];
                }
                P.owner[row] = key;
                cache.row_of[key] = row;
                if (old_owner >= 0) set_occupied_score(P, row, is_decode ? 64 : 0);
                else P.score[row] = is_decode ? 64 : 0;
                P.stamp[row] = cache.call;
            }
            cache.row_updates.push_back(make_int2(key, row));
            cache.missed.push_back({expert, row});
        }

        if (used_bypass_bank >= 0) {
            P.bypass_bank ^= 1;
            if (used_bypass_bank_out) *used_bypass_bank_out = used_bypass_bank;
        }

        if (cache.missed.empty() && !weights_modified) {
            return false;
        }

        // Ensure previous layer's MoE compute kernels have finished reading any evicted VRAM slot
        // or the reused bypass bank. If any host read or H2D copy fails, drain copy_stream and
        // invalidate every missed resident VRAM row so a subsequent request cannot hit stale weights.
        try {
            if (any_eviction && moe_done_recorded) {
                check_cuda(cudaStreamWaitEvent(copy_stream, moe_done_ev, 0), "wait moe_done before upload");
            }
            if (used_bypass_bank >= 0 && P.bypass_done_rec[used_bypass_bank]) {
                check_cuda(cudaStreamWaitEvent(copy_stream, P.bypass_done_ev[used_bypass_bank], 0), "wait bypass_done before upload");
            }

            if (!cache.missed.empty()) {
                if (host_store.active) {
                    ik2::tier::HostExpertStore::VramScoreFn vram_score_fn;
                    if (cache.coop_tier && !host_store.all_in_ram) {
                        vram_score_fn = [this](int ol, int e) -> int {
                            if (ol < 0 || ol >= static_cast<int>(cache.offload_to_layer.size())) return -1;
                            const int lid = cache.offload_to_layer[ol];
                            const int key = lid * n_experts + e;
                            const int r = cache.row_of[key];
                            if (r < 0) return -1;
                            const VramPool& VP = cache.pools[cache.layer_pool[lid]];
                            if (r < VP.bypass_rows || VP.stamp[r] == cache.call) return -1;
                            return static_cast<int>(VP.score[r]);
                        };
                    }
                    if (!cache.demotes.empty()) {
                        const uint64_t batch_tick = host_store.next_tick();
                        for (const auto& dm : cache.demotes) {
                            auto res = host_store.reserve_demote(
                                dm.ol, dm.expert, vram_score_fn,
                                /*init_freq=*/(dm.old_score > 0 ? uint8_t(4) : uint8_t(1)),
                                /*allow_non_vram_evict=*/(is_decode && dm.old_score > 0),
                                batch_tick);
                            if (res.dst) {
                                cache.reserved_demotes.push_back(res);
                                const uint8_t* src = P.pool.as<uint8_t>() + size_t(dm.row) * P.row_bytes;
                                check_cuda(cudaMemcpyAsync(res.dst, src, res.bytes, cudaMemcpyDeviceToHost, copy_stream),
                                           "demote evicted expert to host store");
                            }
                        }
                        if (!cache.reserved_demotes.empty()) {
                            const uint64_t dseq = dma_fence_seq + 1;
                            check_cuda(cudaEventRecord(dma_fences[dseq % kFenceSlots], copy_stream),
                                       "record demote dma fence");
                            dma_fence_seq = dseq;
                            for (const auto& res : cache.reserved_demotes) {
                                host_store.commit_demote(res, dseq);
                            }
                            cache.reserved_demotes.clear();
                        }
                    }
                    const int ol = cache.offload_layer[L.id];
                    static constexpr size_t kHostBank = 32;
                    const size_t batch = host_store.all_in_ram ? size_t(ExpertCache::kStagingRows) : kHostBank;
                    auto& items = cache.batch_items;
                    items.reserve(batch);
                    for (size_t first = 0; first < cache.missed.size(); first += batch) {
                        const size_t n = std::min(batch, cache.missed.size() - first);
                        items.resize(n);
                        for (size_t i = 0; i < n; ++i) items[i] = {ol, cache.missed[first + i].expert};
                        const int bank = cache.stage_buf_idx;
                        if (!host_store.all_in_ram && cache.stage_ev[bank]) {
                            check_cuda(cudaEventSynchronize(cache.stage_ev[bank]), "sync host stage bank");
                        }
                        const uint64_t seq = ++dma_fence_seq;
                        const uint64_t disk_b0 = host_store.disk_bytes, disk_n0 = host_store.disk_hits;
                        const bool used_stage = host_store.fetch_batch(
                            items.data(), static_cast<int>(n), seq,
                            [&](int idx, const uint8_t* host_ptr, size_t nbytes) {
                                uint8_t* dst = P.pool.as<uint8_t>() + size_t(cache.missed[first + idx].row) * P.row_bytes;
                                check_cuda(cudaMemcpyAsync(dst, host_ptr, nbytes, cudaMemcpyHostToDevice, copy_stream),
                                           "upload expert from host store");
                                cache.upload_bytes[is_decode] += nbytes;
                            },
                            /*allow_evict=*/is_decode,
                            /*stage_offset=*/bank * static_cast<int>(kHostBank),
                            /*init_freq=*/is_decode ? uint8_t(4) : uint8_t(0),
                            vram_score_fn);
                        cache.disk_bytes[is_decode] += host_store.disk_bytes - disk_b0;
                        cache.disk_reads[is_decode] += long(host_store.disk_hits - disk_n0);
                        check_cuda(cudaEventRecord(dma_fences[seq % kFenceSlots], copy_stream), "record dma fence");
                        if (used_stage) {
                            check_cuda(cudaEventRecord(cache.stage_ev[bank], copy_stream), "record host stage bank");
                            cache.stage_buf_idx ^= 1;
                        }
                    }
                } else {
                    // Double-buffered pinned staging fallback from mmap (overlaps CPU gather with PCIe H2D).
                    const std::vector<TensorView*> tensors = expert_tensors(L);
                    const size_t batch = ExpertCache::kStagingRows;
                    size_t exact_bytes = 0;
                    for (size_t b : L.expert_host_bytes) exact_bytes += b;
                    for (size_t first = 0; first < cache.missed.size(); first += batch) {
                        const int buf_id = cache.stage_buf_idx;
                        cache.stage_buf_idx ^= 1;
                        check_cuda(cudaEventSynchronize(cache.stage_ev[buf_id]), "sync double-buffered stage");
                        const size_t n = std::min(batch, cache.missed.size() - first);
                        constexpr size_t kPiece = size_t(256) << 10;
                        const size_t pieces = (exact_bytes + kPiece - 1) / kPiece;
                        uint8_t* stage_base = static_cast<uint8_t*>(cache.staging[buf_id]);
                        cache.copiers.run(n * pieces, [&](size_t job) {
                            const size_t i = job / pieces;
                            const size_t begin = (job % pieces) * kPiece, end = std::min(begin + kPiece, exact_bytes);
                            uint8_t* staging = stage_base + i * P.row_bytes;
                            size_t offset = 0;
                            for (size_t t = 0; t < tensors.size(); ++t) {
                                const size_t bytes = L.expert_host_bytes[t];
                                const size_t from = std::max(begin, offset), to = std::min(end, offset + bytes);
                                if (from < to) {
                                    const uint8_t* source = tensors[t]->host + size_t(cache.missed[first + i].expert) * bytes;
                                    std::memcpy(staging + from, source + (from - offset), to - from);
                                }
                                offset += bytes;
                            }
                        });
                        for (size_t i = 0; i < n; ++i) {
                            check_cuda(cudaMemcpyAsync(P.pool.as<uint8_t>() + size_t(cache.missed[first + i].row) * P.row_bytes,
                                                       stage_base + i * P.row_bytes, exact_bytes,
                                                       cudaMemcpyHostToDevice, copy_stream), "upload expert");
                        }
                        cache.upload_bytes[is_decode] += n * exact_bytes;
                        check_cuda(cudaEventRecord(cache.stage_ev[buf_id], copy_stream), "record stage_ev");
                    }
                }
            }

            if (weights_modified) {
                check_cuda(cudaMemcpyAsync(d_exp_w.ptr, h_route_w, count * sizeof(float),
                                           cudaMemcpyHostToDevice, copy_stream), "upload pruned expert weights");
            }
            if (!cache.row_updates.empty()) {
                const size_t nu = cache.row_updates.size();
                if (cache.coop_tier && nu <= 16) {
                    InlineRowUpdates u;
                    u.count = static_cast<int>(nu);
                    for (size_t i = 0; i < nu; ++i) u.items[i] = cache.row_updates[i];
                    update_row_of_inline_kernel<<<1, 32, 0, copy_stream>>>(d_row_of.as<int>(), u);
                } else {
                    if (nu > row_updates_capacity) {
                        if (h_row_updates) cudaFreeHost(h_row_updates);
                        check_cuda(cudaMallocHost(&h_row_updates, nu * sizeof(int2)), "allocate h_row_updates");
                        row_updates_capacity = nu;
                    }
                    d_row_updates.alloc(nu * sizeof(int2));
                    std::memcpy(h_row_updates, cache.row_updates.data(), nu * sizeof(int2));
                    check_cuda(cudaMemcpyAsync(d_row_updates.ptr, h_row_updates, nu * sizeof(int2),
                                               cudaMemcpyHostToDevice, copy_stream), "upload row updates");
                    update_row_of_kernel<<<static_cast<unsigned>((nu + 127) / 128), 128, 0, copy_stream>>>(
                        d_row_of.as<int>(), d_row_updates.as<int2>(), static_cast<int>(nu));
                }
            }
            check_cuda(cudaEventRecord(upload_done_ev, copy_stream), "record upload_done");
            check_cuda(cudaStreamWaitEvent(stream, upload_done_ev, 0), "wait upload_done");
            return !cache.missed.empty();
        } catch (...) {
            cudaStreamSynchronize(copy_stream);
            for (const auto& res : cache.reserved_demotes) {
                host_store.abort_demote(res);
            }
            cache.reserved_demotes.clear();
            for (const auto& m : cache.missed) {
                if (m.row >= P.bypass_rows) {
                    if (P.owner[m.row] >= 0) {
                        cache.row_of[P.owner[m.row]] = -1;
                        ++P.free_rows;
                    }
                    P.owner[m.row] = -1;
                    P.score[m.row] = 0;
                    P.stamp[m.row] = 0;
                }
            }
            rebuild_score_buckets(P);
            sync_d_row_of_full();
            throw;
        }
    }

    void account_doorbell_hits_layer(int layer_id, int count) {
        GpuLayer& L = layers[layer_id];
        if (L.slot_of()) stamp_routed_hits(L, count / k_used, h_round_all_experts + size_t(layer_id) * kMaxMoePlanSlots);
    }

    void service_doorbell_misses_layer(int layer_id, uint32_t round_seq) {
        GpuLayer& L = layers[layer_id];
        DoorbellLayerSlot& slot = h_doorbell->layers[layer_id];
        if (L.slot_of() == nullptr) {
            slot.n_updates = 0;
            std::atomic_ref(slot.host_done).store(round_seq, std::memory_order_release);
            return;
        }
        const int pi = cache.layer_pool[L.id];
        VramPool& P = cache.pools[pi];
        cache.missed.clear();
        cache.row_updates.clear();
        stamp_routed_hits(L, slot.all_count / k_used, slot.all_experts);

        try {
            // Pass 2: allocate resident rows or transient DMA bypass rows for each unique missed expert.
            const int nm = slot.n_misses;
            int bypass_used = 0;
            for (int j = 0; j < nm; ++j) {
                const int expert = slot.miss_experts[j];
                const int key = L.id * n_experts + expert;
                if (cache.row_of[key] >= 0) {
                    slot.miss_rows[j] = cache.row_of[key];
                    continue;
                }
                if (cache.seen_freq[key] < 255) ++cache.seen_freq[key];
                if (cache.decode_total_freq[key] < 0x3FFFFFFFu) ++cache.decode_total_freq[key];
                ++cache.misses;
                ++cache.decode_misses;
                int row = -1;
                bool bypassed = false;
                if (doorbell_bypass_opt && P.bypass_rows > 0 && P.free_rows == 0 && P.score_buckets[0] == 0 &&
                    bypass_used < P.bypass_rows) {
                    const uint16_t cand_score = static_cast<uint16_t>(std::min<int>(512, int(cache.seen_freq[key]) * 64));
                    if (int(cache.seen_freq[key]) < doorbell_admit_freq) {
                        bypassed = true;
                    } else {
                        const int cand_row = pick_vram_victim(P, /*is_prefill=*/false, L.id);
                        if (P.owner[cand_row] >= 0 && cand_score <= P.score[cand_row]) {
                            bypassed = true;
                        } else {
                            row = cand_row;
                        }
                    }
                    if (bypassed) {
                        row = bypass_used++;
                        ++cache.decode_bypasses;
                    }
                }
                if (!bypassed) {
                    if (row < 0) row = pick_vram_victim(P, /*is_prefill=*/false, L.id);
                    const uint16_t new_score = static_cast<uint16_t>(std::clamp<int>(int(cache.seen_freq[key]) * 64, 64, 512));
                    const int old_owner = P.owner[row];
                    if (old_owner >= 0) {
                        cache.row_of[old_owner] = -1;
                        cache.row_updates.push_back(make_int2(old_owner, -1));
                        set_occupied_score(P, row, new_score);
                    } else {
                        --P.free_rows;
                        P.score[row] = new_score;
                        ++P.score_buckets[score_bucket(new_score)];
                    }
                    P.owner[row] = key;
                    cache.row_of[key] = row;
                    P.stamp[row] = cache.call;
                    cache.row_updates.push_back(make_int2(key, row));
                }
                slot.miss_rows[j] = row;
                cache.missed.push_back({expert, row});
            }

            bool fast_ram_dma = false;
            if (!cache.missed.empty()) {
                if (host_store.active) {
                    const int ol = cache.offload_layer[L.id];
                    if (host_store.all_in_ram) {
                        fast_ram_dma = true;
                        for (const auto& m : cache.missed) {
                            if (host_store.loc[size_t(ol) * n_experts + m.expert] < 0) {
                                fast_ram_dma = false;
                                break;
                            }
                        }
                    }
                    if (fast_ram_dma) {
                        const auto& HP = host_store.pools[host_store.layer_pool[ol]];
                        for (const auto& m : cache.missed) {
                            const size_t idx = size_t(ol) * n_experts + m.expert;
                            const int hslot = host_store.loc[idx];
                            const uint8_t* host_ptr = HP.data + size_t(hslot) * HP.slot_bytes;
                            const size_t nbytes = host_store.disk[idx].slot_bytes();
                            uint8_t* dst = P.pool.as<uint8_t>() + size_t(m.row) * P.row_bytes;
                            check_cuda(cudaMemcpyAsync(dst, host_ptr, nbytes, cudaMemcpyHostToDevice, copy_stream),
                                       "upload doorbell expert fast");
                            cache.upload_bytes[1] += nbytes;
                            ++host_store.ram_hits;
                        }
                    } else {
                        static constexpr size_t kHostBank = 32;
                        const size_t batch = host_store.all_in_ram ? size_t(ExpertCache::kStagingRows) : kHostBank;
                        auto& items = cache.batch_items;
                        items.reserve(batch);
                        for (size_t first = 0; first < cache.missed.size(); first += batch) {
                            const size_t n = std::min(batch, cache.missed.size() - first);
                            items.resize(n);
                            for (size_t i = 0; i < n; ++i) items[i] = {ol, cache.missed[first + i].expert};
                            const int bank = cache.stage_buf_idx;
                            if (!host_store.all_in_ram && cache.stage_ev[bank]) {
                                check_cuda(cudaEventSynchronize(cache.stage_ev[bank]), "sync host stage bank");
                            }
                            const uint64_t seq = ++dma_fence_seq;
                            const uint64_t disk_b0 = host_store.disk_bytes, disk_n0 = host_store.disk_hits;
                            const bool used_stage = host_store.fetch_batch(
                                items.data(), static_cast<int>(n), seq,
                                [&](int idx, const uint8_t* host_ptr, size_t nbytes) {
                                    uint8_t* dst = P.pool.as<uint8_t>() + size_t(cache.missed[first + idx].row) * P.row_bytes;
                                    check_cuda(cudaMemcpyAsync(dst, host_ptr, nbytes, cudaMemcpyHostToDevice, copy_stream),
                                               "upload doorbell expert from host store");
                                    cache.upload_bytes[1] += nbytes;
                                },
                                /*allow_evict=*/true,
                                /*stage_offset=*/bank * static_cast<int>(kHostBank),
                                /*init_freq=*/uint8_t(4));
                            cache.disk_bytes[1] += host_store.disk_bytes - disk_b0;
                            cache.disk_reads[1] += long(host_store.disk_hits - disk_n0);
                            check_cuda(cudaEventRecord(dma_fences[seq % kFenceSlots], copy_stream), "record dma fence");
                            if (used_stage) {
                                check_cuda(cudaEventRecord(cache.stage_ev[bank], copy_stream), "record host stage bank");
                                cache.stage_buf_idx ^= 1;
                            }
                        }
                    }
                } else {
                    const std::vector<TensorView*> tensors = expert_tensors(L);
                    const size_t batch = ExpertCache::kStagingRows;
                    size_t exact_bytes = 0;
                    for (size_t b : L.expert_host_bytes) exact_bytes += b;
                    for (size_t first = 0; first < cache.missed.size(); first += batch) {
                        const int buf_id = cache.stage_buf_idx;
                        cache.stage_buf_idx ^= 1;
                        check_cuda(cudaEventSynchronize(cache.stage_ev[buf_id]), "sync doorbell stage");
                        const size_t n = std::min(batch, cache.missed.size() - first);
                        constexpr size_t kPiece = size_t(256) << 10;
                        const size_t pieces = (exact_bytes + kPiece - 1) / kPiece;
                        uint8_t* stage_base = static_cast<uint8_t*>(cache.staging[buf_id]);
                        cache.copiers.run(n * pieces, [&](size_t job) {
                            const size_t i = job / pieces;
                            const size_t begin = (job % pieces) * kPiece, end = std::min(begin + kPiece, exact_bytes);
                            uint8_t* staging = stage_base + i * P.row_bytes;
                            size_t offset = 0;
                            for (size_t t = 0; t < tensors.size(); ++t) {
                                const size_t bytes = L.expert_host_bytes[t];
                                const size_t from = std::max(begin, offset), to = std::min(end, offset + bytes);
                                if (from < to) {
                                    const uint8_t* source = tensors[t]->host + size_t(cache.missed[first + i].expert) * bytes;
                                    std::memcpy(staging + from, source + (from - offset), to - from);
                                }
                                offset += bytes;
                            }
                        });
                        for (size_t i = 0; i < n; ++i) {
                            check_cuda(cudaMemcpyAsync(P.pool.as<uint8_t>() + size_t(cache.missed[first + i].row) * P.row_bytes,
                                                       stage_base + i * P.row_bytes, exact_bytes,
                                                       cudaMemcpyHostToDevice, copy_stream), "upload doorbell expert");
                        }
                        cache.upload_bytes[1] += n * exact_bytes;
                        check_cuda(cudaEventRecord(cache.stage_ev[buf_id], copy_stream), "record doorbell stage_ev");
                    }
                }
            }
            const int nu = static_cast<int>(cache.row_updates.size());
            slot.n_updates = nu;
            for (int i = 0; i < nu; ++i) slot.updates[i] = cache.row_updates[i];
            if (!cache.missed.empty()) {
                if (doorbell_spin_sync && upload_done_ev) {
                    check_cuda(cudaEventRecord(upload_done_ev, copy_stream), "record doorbell upload_done");
                    while (true) {
                        const auto st = cudaEventQuery(upload_done_ev);
                        if (st == cudaSuccess) break;
                        if (st != cudaErrorNotReady) check_cuda(st, "spin doorbell upload_done");
#if defined(__x86_64__) && !defined(_MSC_VER)
                        asm volatile("pause" ::: "memory");
#else
                        std::this_thread::yield();
#endif
                    }
                } else {
                    check_cuda(cudaStreamSynchronize(copy_stream), "sync doorbell miss upload");
                }
            }
            std::atomic_ref(slot.host_done).store(round_seq, std::memory_order_release);
        } catch (...) {
            // Subsequent layers in the already queued graph must also be able to leave their wait.
            for (auto& layer : h_doorbell->layers)
                std::atomic_ref(layer.host_done).store(kDoorbellError, std::memory_order_release);
            cudaStreamSynchronize(copy_stream);
            cudaStreamSynchronize(stream);
            for (const auto& m : cache.missed) {
                if (m.row >= P.bypass_rows) {
                    if (P.owner[m.row] >= 0) {
                        cache.row_of[P.owner[m.row]] = -1;
                        --P.score_buckets[score_bucket(P.score[m.row])];
                        ++P.free_rows;
                    }
                    P.owner[m.row] = -1;
                    P.score[m.row] = 0;
                    P.stamp[m.row] = 0;
                }
            }
            sync_d_row_of_full();
            std::memset(h_doorbell, 0, sizeof(HostDoorbell));
            throw;
        }
    }

    void run_doorbell_loop_range(uint32_t round_seq, int count_slots, int start_layer, int end_layer) {
        bool serviced[kMaxDoorbellLayers] = {};
        unsigned polls = 0;
        int scan_from = start_layer;
        while (true) {
            bool handled = false;
            for (int l = scan_from; l < end_layer; ++l) {
                if (std::atomic_ref(h_doorbell->layers[l].gpu_seq).load(std::memory_order_acquire) == round_seq) {
                    service_doorbell_misses_layer(l, round_seq);
                    serviced[l] = true;
                    scan_from = l + 1;
                    handled = true;
                    break;
                }
            }
            if (handled) continue;
            if (std::atomic_ref(h_doorbell->finish_seq).load(std::memory_order_acquire) == round_seq) {
                for (int l = start_layer; l < end_layer; ++l) {
                    if (!serviced[l]) account_doorbell_hits_layer(l, count_slots);
                }
                break;
            }
            // Surface asynchronous launch failures even if no device flag can be written.
            if ((++polls & 0x3fffu) == 0) {
                const auto status = cudaStreamQuery(stream);
                if (status != cudaErrorNotReady) check_cuda(status, "wait for routed experts");
            }
#if defined(__x86_64__) && !defined(_MSC_VER)
            asm volatile("pause" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
        moe_done_recorded = false;
    }

    void run_doorbell_loop(uint32_t round_seq, int count_slots) {
        run_doorbell_loop_range(round_seq, count_slots, 0, n_layers);
    }

    // FP16 tensor-core path for a prefill chunk. Returns false when the layer needs the FP32 kernels.
    bool run_moe_mma(GpuLayer& L, int M, const int* slots_of) {
        const TensorView& gate = L.moe_fused ? L.gate_up_exps : L.gate_exps;
        const TensorView& up = L.moe_fused ? L.gate_up_exps : L.up_exps;
        const TensorView& down = L.down_exps;
        if (!tensor_cores || M < 32 || width % kTileColumns || ff_dim % kTileColumns || gate.type != up.type ||
            gate.row_bytes != up.row_bytes || gate.expert_bytes != up.expert_bytes) {
            return false;
        }
        bool supported = true;
        dispatch_quant(gate.type, [&](auto tag) { supported &= mma_rows_supported<decltype(tag)::value>(); });
        dispatch_quant(down.type, [&](auto tag) { supported &= mma_rows_supported<decltype(tag)::value>(); });
        if (!supported) return false;

        const size_t pairs = size_t(M) * k_used;
        d_moe_mid_half.alloc(pairs * ff_dim * sizeof(__half));
        d_moe_slot_out.alloc(pairs * width * sizeof(float));

        const uint8_t* up_data = L.moe_fused ? up.data + size_t(ff_dim) * up.row_bytes : up.data;
        const bool allow_i8 = (cc_major >= 8) && !env_flag("TINTERO_QWEN4_MOE_FP16") && (width % 256 == 0) && (ff_dim % 256 == 0);
        const bool q4k_pair_i8 = allow_i8 && gate.type == QUANT_Q4_K && down.type == QUANT_Q4_K;
        const bool real_i8 = dense_k_q8_enabled(width);
        // The IQ INT8 expert tiles are not ported to HIP yet (device_arch.cuh), and their bodies compile away
        // there: keep the FP16 tile kernels for those formats so the launch is never an empty no-op.
        const bool gate_i8 = allow_i8 &&
            (q4k_pair_i8 || (real_i8 && (gate.type == QUANT_Q4_K || (QWEN4_IQ_I8_TILES_PORTED && is_iq_mma_i8_type(gate.type)))));
        const bool down_i8 = allow_i8 &&
            (q4k_pair_i8 || (real_i8 && (down.type == QUANT_Q4_K || (QWEN4_IQ_I8_TILES_PORTED && is_iq_mma_i8_type(down.type)))));
        const dim3 q8_block(256);
        const dim3 f16_block(kTileRows * 2);

        if (gate_i8) {
            const int h_blks = M * (width >> 5);
            d_hidden_q8.alloc(size_t(M) * width * sizeof(int8_t));
            d_hidden_ds.alloc(size_t(h_blks) * sizeof(__half2));
            quantize_to_q8_1_kernel<float><<<(h_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                d_hidden.as<float>(), d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(), h_blks);
            if (gate.type == QUANT_Q4_K) {
                moe_tile_gate_up_q4k_q8_kernel<<<dim3((ff_dim + kQ8TileRows - 1) / kQ8TileRows, n_experts), q8_block, 0, stream>>>(
                    gate.data, up_data, gate.row_bytes, gate.expert_bytes,
                    d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                    d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(),
                    width, ff_dim, slots_of);
            } else {
                dispatch_quant(gate.type, [&](auto tag) {
                    using Q = decltype(tag);
                    if constexpr (is_iq_mma_i8_type(Q::value)) {
                        moe_tile_gate_up_iq_q8_kernel<Q::value><<<dim3((ff_dim + kQ8IqGateRows - 1) / kQ8IqGateRows, n_experts), q8_block, 0, stream>>>(
                            gate.data, up_data, gate.row_bytes, gate.expert_bytes,
                            d_hidden_q8.as<int8_t>(), d_hidden_ds.as<__half2>(),
                            d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(),
                            width, ff_dim, slots_of);
                    }
                });
            }
        } else {
            d_hidden_half.alloc(size_t(M) * width * sizeof(__half));
            const size_t hidden_count = size_t(M) * width;
            launch_float_to_half(d_hidden.as<float>(), d_hidden_half.as<__half>(), hidden_count, stream);
            dispatch_quant(gate.type, [&](auto tag) {
                using Q = decltype(tag);
                if constexpr (mma_rows_supported<Q::value>()) {
                    moe_tile_gate_up_kernel<Q::value><<<dim3((ff_dim + kTileRows - 1) / kTileRows, n_experts), f16_block, 0, stream>>>(
                        gate.data, up_data, gate.row_bytes, gate.expert_bytes, d_hidden_half.as<__half>(),
                        d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(), width, ff_dim, slots_of);
                }
            });
        }

        if (down_i8) {
            const int m_blks = static_cast<int>(pairs) * (ff_dim >> 5);
            d_moe_mid_q8.alloc(pairs * ff_dim * sizeof(int8_t));
            d_moe_mid_ds.alloc(size_t(m_blks) * sizeof(__half2));
            quantize_to_q8_1_kernel<__half><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                d_moe_mid_half.as<__half>(), d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(), m_blks);
            if (down.type == QUANT_Q4_K) {
                moe_tile_down_q4k_q8_kernel<<<dim3((width + kQ8DownRows - 1) / kQ8DownRows, n_experts), q8_block, 0, stream>>>(
                    down.data, down.row_bytes, down.expert_bytes,
                    d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                    d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, slots_of);
            } else {
                dispatch_quant(down.type, [&](auto tag) {
                    using Q = decltype(tag);
                    if constexpr (is_iq_mma_i8_type(Q::value)) {
                        moe_tile_down_iq_q8_kernel<Q::value><<<dim3((width + kQ8DownRows - 1) / kQ8DownRows, n_experts), q8_block, 0, stream>>>(
                            down.data, down.row_bytes, down.expert_bytes,
                            d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                            d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, slots_of);
                    }
                });
            }
        } else {
            dispatch_quant(down.type, [&](auto tag) {
                using Q = decltype(tag);
                if constexpr (mma_rows_supported<Q::value>()) {
                    moe_tile_down_kernel<Q::value><<<dim3((width + kTileRows - 1) / kTileRows, n_experts), f16_block, 0, stream>>>(
                        down.data, down.row_bytes, down.expert_bytes, d_moe_mid_half.as<__half>(),
                        d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, slots_of);
                }
            });
        }
        const int total = ((width & 3) == 0) ? (M * (width >> 2)) : (M * width);
        moe_sum_slots_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_moe_slot_out.as<float>(), d_bucket_pos.as<int>(), d_exp_w.as<float>(), d_shexp_out.as<float>(),
            d_shexp_logit.as<float>(), d_block_out.as<float>(), width, k_used, M);
        return true;
    }

    // Asynchronously prefetch all missing experts of layer L onto copy_stream so Phase 1
    // (PLE + Attention/Recurrent) overlaps 100% with PCIe expert uploads during run_window.
    bool prefetch_layer_experts_for_window(GpuLayer& L, int W) {
        if (cache.total_rows == 0 || !L.slot_of() || !host_store.active || !host_store.all_in_ram ||
            zero_copy_slabs_ready || env_flag("TINTERO_QWEN4_NO_PREFILL_PREFETCH")) {
            return false;
        }
        const int pi = cache.layer_pool[L.id];
        if (pi < 0) return false;
        VramPool& P = cache.pools[pi];
        const int ol = cache.offload_layer[L.id];
        if (ol < 0) return false;
        const auto& HP = host_store.pools[host_store.layer_pool[ol]];
        for (int e = 0; e < n_experts; ++e) {
            if (cache.row_of[L.id * n_experts + e] < 0 && host_store.loc[size_t(ol) * n_experts + e] < 0) {
                return false;
            }
        }

        if (L.id == cache.first_offloaded) cache.tokens[0] += W;
        ++cache.call;
        cache.missed.clear();
        cache.row_updates.clear();

        // Pass 1: stamp all currently-resident experts of layer L so none can be evicted.
        for (int e = 0; e < n_experts; ++e) {
            const int key = L.id * n_experts + e;
            const int r = cache.row_of[key];
            if (r >= 0) {
                P.stamp[r] = cache.call;
                ++cache.hits;
            }
        }

        // Pass 2: allocate VRAM rows for all missing experts of layer L.
        for (int e = 0; e < n_experts; ++e) {
            const int key = L.id * n_experts + e;
            if (cache.row_of[key] >= 0) continue;
            const int r = pick_vram_victim(P, /*is_prefill=*/true, L.id);
            const int old_owner = P.owner[r];
            if (old_owner >= 0) {
                cache.row_of[old_owner] = -1;
                cache.row_updates.push_back(make_int2(old_owner, -1));
                set_occupied_score(P, r, 0);
            } else {
                --P.free_rows;
                P.score[r] = 0;
                ++P.score_buckets[0];
            }
            P.owner[r] = key;
            cache.row_of[key] = r;
            P.stamp[r] = cache.call;
            cache.row_updates.push_back(make_int2(key, r));
            cache.missed.push_back({e, r});
            ++cache.misses;
        }

        if (!cache.missed.empty()) {
            if (prefetch_upload_pending) {
                check_cuda(cudaEventSynchronize(upload_done_ev), "sync prev prefetch upload_done");
                prefetch_upload_pending = false;
            }
            if (moe_done_recorded) {
                check_cuda(cudaStreamWaitEvent(copy_stream, moe_done_ev, 0), "prefetch wait moe_done");
            }
            for (const auto& m : cache.missed) {
                const size_t idx = size_t(ol) * n_experts + m.expert;
                const int hslot = host_store.loc[idx];
                const uint8_t* host_ptr = HP.data + size_t(hslot) * HP.slot_bytes;
                const size_t nbytes = host_store.disk[idx].slot_bytes();
                uint8_t* dst = P.pool.as<uint8_t>() + size_t(m.row) * P.row_bytes;
                check_cuda(cudaMemcpyAsync(dst, host_ptr, nbytes, cudaMemcpyHostToDevice, copy_stream),
                           "prefetch window expert");
                cache.upload_bytes[0] += nbytes;
                ++host_store.ram_hits;
            }
            if (!cache.row_updates.empty()) {
                const size_t nu = cache.row_updates.size();
                const size_t cap_need = std::max(nu, size_t(2) * size_t(n_experts));
                if (cap_need > row_updates_capacity) {
                    if (h_row_updates) cudaFreeHost(h_row_updates);
                    check_cuda(cudaMallocHost(&h_row_updates, cap_need * sizeof(int2)), "allocate h_row_updates");
                    row_updates_capacity = cap_need;
                }
                d_row_updates.alloc(cap_need * sizeof(int2));
                std::memcpy(h_row_updates, cache.row_updates.data(), nu * sizeof(int2));
                check_cuda(cudaMemcpyAsync(d_row_updates.ptr, h_row_updates, nu * sizeof(int2),
                                           cudaMemcpyHostToDevice, copy_stream), "upload prefetch row updates");
                update_row_of_kernel<<<static_cast<unsigned>((nu + 127) / 128), 128, 0, copy_stream>>>(
                    d_row_of.as<int>(), d_row_updates.as<int2>(), static_cast<int>(nu));
            }
            check_cuda(cudaEventRecord(upload_done_ev, copy_stream), "record prefetch upload_done");
            prefetch_upload_pending = true;
        }
        return true;
    }

    // Window-wide batched Phase 2 MoE: runs mixer + router + shared expert in subchunks into
    // compact window buffers, then buckets all BM tokens (up to 4096 -> ~128 tok/expert) so all
    // Tensor Core warps saturate with 4x fewer VRAM expert weight reads, slicing experts in groups
    // of 64 to keep scratch VRAM bounded.
    bool run_moe_window_batched(GpuLayer& L, float* win_res_base, int bm_off, int BM, int sub_chunk) {
        if (env_flag("TINTERO_QWEN4_NO_WIN_MOE")) return false;
        const TensorView& gate = L.moe_fused ? L.gate_up_exps : L.gate_exps;
        const TensorView& up = L.moe_fused ? L.gate_up_exps : L.up_exps;
        const TensorView& down = L.down_exps;
        const bool any_lora = L.gate_up_exps.lora || L.gate_exps.lora || L.up_exps.lora || L.down_exps.lora ||
                              L.gate_inp.lora || L.gate_inp_shexp.lora ||
                              L.gate_shexp.lora || L.up_shexp.lora || L.down_shexp.lora;
        if (!tensor_cores || any_lora || BM < 2 * sub_chunk || width % kTileColumns || ff_dim % kTileColumns ||
            gate.type != up.type || gate.row_bytes != up.row_bytes || gate.expert_bytes != up.expert_bytes) {
            return false;
        }
        bool supported = true;
        dispatch_quant(gate.type, [&](auto tag) { supported &= mma_rows_supported<decltype(tag)::value>(); });
        dispatch_quant(down.type, [&](auto tag) { supported &= mma_rows_supported<decltype(tag)::value>(); });
        if (!supported) return false;

        const bool allow_i8 = (cc_major >= 8) && !env_flag("TINTERO_QWEN4_MOE_FP16") && (width % 256 == 0) && (ff_dim % 256 == 0);
        const bool q4k_pair_i8 = allow_i8 && gate.type == QUANT_Q4_K && down.type == QUANT_Q4_K;
        const bool real_i8 = dense_k_q8_enabled(width);
        // The IQ INT8 expert tiles are not ported to HIP yet (device_arch.cuh), and their bodies compile away
        // there: keep the FP16 tile kernels for those formats so the launch is never an empty no-op.
        const bool gate_i8 = allow_i8 &&
            (q4k_pair_i8 || (real_i8 && (gate.type == QUANT_Q4_K || (QWEN4_IQ_I8_TILES_PORTED && is_iq_mma_i8_type(gate.type)))));
        const bool down_i8 = allow_i8 &&
            (q4k_pair_i8 || (real_i8 && (down.type == QUANT_Q4_K || (QWEN4_IQ_I8_TILES_PORTED && is_iq_mma_i8_type(down.type)))));

        const int ch = streams * width;
        const size_t row_bytes_f = size_t(ch) * sizeof(float);
        const size_t bm_pairs = size_t(BM) * k_used;
        if (gate_i8) {
            d_win_hidden_q8.alloc(size_t(BM) * width * sizeof(int8_t));
            d_win_hidden_ds.alloc(size_t(BM) * (width >> 5) * sizeof(__half2));
        } else {
            d_win_hidden_half.alloc(size_t(BM) * width * sizeof(__half));
        }
        d_win_scatter.alloc(size_t(BM) * streams * sizeof(float));
        d_win_exp_ids.alloc(bm_pairs * sizeof(int));
        d_win_exp_w.alloc(bm_pairs * sizeof(float));
        d_win_shexp_out.alloc(size_t(BM) * width * sizeof(float));
        d_win_shexp_logit.alloc(size_t(BM) * sizeof(float));
        d_win_block_out.alloc(size_t(BM) * width * sizeof(float));
        d_win_bucket_tok.alloc(bm_pairs * sizeof(int));
        d_win_bucket_w.alloc(bm_pairs * sizeof(float));
        d_win_bucket_pos.alloc(bm_pairs * sizeof(int));

        struct ScopedBufAlias {
            GpuBuf& buf;
            void* orig_ptr;
            size_t orig_bytes;
            explicit ScopedBufAlias(GpuBuf& b) : buf(b), orig_ptr(b.ptr), orig_bytes(b.bytes) {}
            void set(void* p, size_t n) { buf.ptr = p; buf.bytes = n; }
            ~ScopedBufAlias() { buf.ptr = orig_ptr; buf.bytes = orig_bytes; }
        };

        {
            ScopedBufAlias res_alias(d_residual);
            for (int sub = 0; sub < BM; sub += sub_chunk) {
                const int cnt = std::min(sub_chunk, BM - sub);
                res_alias.set(win_res_base + size_t(bm_off + sub) * ch, size_t(cnt) * row_bytes_f);
                run_mixer_read(L.ffn_mixer, cnt);
                tick(kMixer, BM);

                if (gate_i8) {
                    const int h_blks = cnt * (width >> 5);
                    quantize_to_q8_1_kernel<float><<<(h_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_hidden.as<float>(),
                        d_win_hidden_q8.as<int8_t>() + size_t(sub) * width,
                        d_win_hidden_ds.as<__half2>() + size_t(sub) * (width >> 5),
                        h_blks);
                } else {
                    launch_float_to_half(d_hidden.as<float>(),
                                         d_win_hidden_half.as<__half>() + size_t(sub) * width,
                                         size_t(cnt) * width, stream);
                }
                check_cuda(cudaMemcpyAsync(d_win_scatter.as<float>() + size_t(sub) * streams,
                                           d_scatter.ptr, size_t(cnt) * streams * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream), "save win scatter");

                dense_linear(L.gate_inp, d_hidden.as<float>(), d_router_logits.as<float>(), cnt);
                moe_route_topk_batch_kernel<<<cnt, 256, 0, stream>>>(
                    d_router_logits.as<float>(), n_experts, k_used,
                    d_win_exp_ids.as<int>() + size_t(sub) * k_used,
                    d_win_exp_w.as<float>() + size_t(sub) * k_used);

                dense_linear(L.gate_inp_shexp, d_hidden.as<float>(), d_win_shexp_logit.as<float>() + sub, cnt);
                dense_linear(L.gate_shexp, d_hidden.as<float>(), d_shexp_g.as<float>(), cnt);
                dense_linear(L.up_shexp, d_hidden.as<float>(), d_shexp_u.as<float>(), cnt);
                const int n_sh = cnt * sh_ff_dim;
                swiglu_inplace_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(d_shexp_g.as<float>(), d_shexp_u.as<float>(), n_sh);
                dense_linear(L.down_shexp, d_shexp_g.as<float>(), d_win_shexp_out.as<float>() + size_t(sub) * width, cnt);
                tick(kMoe, BM);
            }
        }

        moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
            d_win_exp_ids.as<int>(), d_win_exp_w.as<float>(), BM, k_used, n_experts,
            d_exp_offsets.as<int>(), d_win_bucket_tok.as<int>(), d_win_bucket_w.as<float>(),
            d_win_bucket_pos.as<int>(), d_active_experts.as<int>(), d_n_active.as<int>());

        const int slice_step = [&]() {
            const char* v = std::getenv("TINTERO_QWEN4_WIN_MOE_SLICE");
            if (v && *v) return std::clamp(std::atoi(v), 16, n_experts);
            return (BM <= 4096) ? n_experts : 128;
        }();
        const bool single_slice = (slice_step >= n_experts);
        std::vector<int> h_offs;
        if (!single_slice) {
            h_offs.assign(size_t(n_experts) + 1, 0);
            check_cuda(cudaMemcpyAsync(h_offs.data(), d_exp_offsets.ptr, h_offs.size() * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream), "copy win exp_offsets");
            check_cuda(cudaStreamSynchronize(stream), "sync win exp_offsets");
            if (cache.prefill_lfu && !cache.prefill_freq.empty()) {
                const int base_key = L.id * n_experts;
                for (int e = 0; e < n_experts; ++e) {
                    const uint32_t c = static_cast<uint32_t>(std::max(0, h_offs[e + 1] - h_offs[e]));
                    const uint32_t cur = cache.prefill_freq[base_key + e];
                    cache.prefill_freq[base_key + e] = (cur + c < 0xFFFFFFu) ? (cur + c) : 0xFFFFFFu;
                }
            }
        }

        const int* slots_of = L.slot_of();
        const uint8_t* up_data = L.moe_fused ? (up.data + size_t(ff_dim) * up.row_bytes) : up.data;
        const dim3 q8_block(256);
        const dim3 f16_block(kTileRows * 2);
        const int acc_total = ((width & 3) == 0) ? (BM * (width >> 2)) : (BM * width);

        for (int e0 = 0; e0 < n_experts; e0 += slice_step) {
            const int e1 = std::min(n_experts, e0 + slice_step);
            const int ne = e1 - e0;
            const int slot_base = single_slice ? 0 : h_offs[e0];
            const int slice_pairs = single_slice ? (BM * k_used) : (h_offs[e1] - slot_base);
            if (slice_pairs > 0) {
                d_moe_mid_half.alloc(size_t(slice_pairs) * ff_dim * sizeof(__half));
                d_moe_slot_out.alloc(size_t(slice_pairs) * width * sizeof(float));
                if (gate_i8) {
                    if (gate.type == QUANT_Q4_K) {
                        moe_tile_gate_up_q4k_q8_kernel<<<dim3((ff_dim + kQ8TileRows - 1) / kQ8TileRows, ne), q8_block, 0, stream>>>(
                            gate.data, up_data, gate.row_bytes, gate.expert_bytes,
                            d_win_hidden_q8.as<int8_t>(), d_win_hidden_ds.as<__half2>(),
                            d_exp_offsets.as<int>(), d_win_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(),
                            width, ff_dim, slots_of, e0, slot_base);
                    } else {
                        dispatch_quant(gate.type, [&](auto tag) {
                            using Q = decltype(tag);
                            if constexpr (is_iq_mma_i8_type(Q::value)) {
                                moe_tile_gate_up_iq_q8_kernel<Q::value><<<dim3((ff_dim + kQ8IqGateRows - 1) / kQ8IqGateRows, ne), q8_block, 0, stream>>>(
                                    gate.data, up_data, gate.row_bytes, gate.expert_bytes,
                                    d_win_hidden_q8.as<int8_t>(), d_win_hidden_ds.as<__half2>(),
                                    d_exp_offsets.as<int>(), d_win_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(),
                                    width, ff_dim, slots_of, e0, slot_base);
                            }
                        });
                    }
                } else {
                    dispatch_quant(gate.type, [&](auto tag) {
                        using Q = decltype(tag);
                        if constexpr (mma_rows_supported<Q::value>()) {
                            moe_tile_gate_up_kernel<Q::value><<<dim3((ff_dim + kTileRows - 1) / kTileRows, ne), f16_block, 0, stream>>>(
                                gate.data, up_data, gate.row_bytes, gate.expert_bytes, d_win_hidden_half.as<__half>(),
                                d_exp_offsets.as<int>(), d_win_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(),
                                width, ff_dim, slots_of, e0, slot_base);
                        }
                    });
                }

                if (down_i8) {
                    const int m_blks = slice_pairs * (ff_dim >> 5);
                    d_moe_mid_q8.alloc(size_t(slice_pairs) * ff_dim * sizeof(int8_t));
                    d_moe_mid_ds.alloc(size_t(m_blks) * sizeof(__half2));
                    quantize_to_q8_1_kernel<__half><<<(m_blks + 3) / 4, dim3(32, 4), 0, stream>>>(
                        d_moe_mid_half.as<__half>(), d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(), m_blks);
                    if (down.type == QUANT_Q4_K) {
                        moe_tile_down_q4k_q8_kernel<<<dim3((width + kQ8DownRows - 1) / kQ8DownRows, ne), q8_block, 0, stream>>>(
                            down.data, down.row_bytes, down.expert_bytes,
                            d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                            d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, slots_of, e0, slot_base);
                    } else {
                        dispatch_quant(down.type, [&](auto tag) {
                            using Q = decltype(tag);
                            if constexpr (is_iq_mma_i8_type(Q::value)) {
                                moe_tile_down_iq_q8_kernel<Q::value><<<dim3((width + kQ8DownRows - 1) / kQ8DownRows, ne), q8_block, 0, stream>>>(
                                    down.data, down.row_bytes, down.expert_bytes,
                                    d_moe_mid_q8.as<int8_t>(), d_moe_mid_ds.as<__half2>(),
                                    d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, slots_of, e0, slot_base);
                            }
                        });
                    }
                } else {
                    dispatch_quant(down.type, [&](auto tag) {
                        using Q = decltype(tag);
                        if constexpr (mma_rows_supported<Q::value>()) {
                            moe_tile_down_kernel<Q::value><<<dim3((width + kTileRows - 1) / kTileRows, ne), f16_block, 0, stream>>>(
                                down.data, down.row_bytes, down.expert_bytes, d_moe_mid_half.as<__half>(),
                                d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, slots_of, e0, slot_base);
                        }
                    });
                }
            }
            if (single_slice) {
                moe_sum_slots_kernel<<<(acc_total + 255) / 256, 256, 0, stream>>>(
                    d_moe_slot_out.as<float>(), d_win_bucket_pos.as<int>(),
                    d_win_exp_w.as<float>(), d_win_shexp_out.as<float>(), d_win_shexp_logit.as<float>(),
                    d_win_block_out.as<float>(), width, k_used, BM);
            } else {
                moe_accum_slice_kernel<<<(acc_total + 255) / 256, 256, 0, stream>>>(
                    d_moe_slot_out.as<float>(), d_win_exp_ids.as<int>(), d_win_bucket_pos.as<int>(),
                    d_win_exp_w.as<float>(), d_win_shexp_out.as<float>(), d_win_shexp_logit.as<float>(),
                    d_win_block_out.as<float>(), width, k_used, BM, e0, e1, slot_base,
                    e0 == 0, e1 == n_experts);
            }
        }
        if (single_slice && cache.prefill_lfu && !cache.prefill_freq.empty()) {
            const size_t n_offs = size_t(n_experts) + 1;
            const size_t need = (win_offs_records.size() + 1) * n_offs;
            if (h_win_offs_cap < need) {
                check_cuda(cudaStreamSynchronize(stream), "sync grow win_offs");
                flush_win_offs_to_prefill_freq();
                const size_t cap = std::max(need, size_t(layers.size()) * 4 * n_offs);
                if (h_win_offs_pinned) cudaFreeHost(h_win_offs_pinned);
                h_win_offs_pinned = nullptr;
                h_win_offs_cap = 0;
                if (cudaMallocHost(&h_win_offs_pinned, cap * sizeof(int)) == cudaSuccess) {
                    h_win_offs_cap = cap;
                }
            }
            if (h_win_offs_pinned) {
                const size_t rec_idx = win_offs_records.size();
                win_offs_records.push_back(L.id);
                check_cuda(cudaMemcpyAsync(h_win_offs_pinned + rec_idx * n_offs, d_exp_offsets.ptr,
                                           n_offs * sizeof(int), cudaMemcpyDeviceToHost, stream),
                           "async copy win exp_offsets");
            }
        }
        tick(kMoe, BM);

        if (ablate && L.id >= ablate_begin && L.id < ablate_end) {
            const float* directions = d_ablate_directions.as<float>() +
                                      size_t(L.id) * BlockProjection::rank * BlockProjection::width;
            project_block_kernel<<<BM, 256, 0, stream>>>(d_win_block_out.as<float>(), directions, ablate_scale);
        }
        const int tot = BM * ch;
        hc_combine_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            win_res_base + size_t(bm_off) * ch, d_win_block_out.as<float>(), d_win_scatter.as<float>(), width, streams, BM);
        tick(kCombine, BM);
        return true;
    }
    template <class Visit>
    void graph_state_buffers(Visit visit) {
        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            for (GpuBuf* buf : {&L.d_ple_hist, &L.d_conv_state, &L.d_ssm_state, &L.d_pool_sum})
                visit(buf->ptr, buf->bytes);
        }
    }

    void copy_graph_state(bool save) {
        size_t offset = 0;
        graph_state_buffers([&](void* live, size_t bytes) {
            if (!bytes) return;
            void* kept = d_graph_state.as<uint8_t>() + offset;
            check_cuda(cudaMemcpyAsync(save ? kept : live, save ? live : kept, bytes,
                                       cudaMemcpyDeviceToDevice, stream), "copy graph step state");
            offset += bytes;
        });
    }

    // First nodes of a cache-mode graph: clear the miss flag and save the state to restore.
    void begin_cache_graph_body() {
        if (!capturing_cache_graph) return;
        check_cuda(cudaMemsetAsync(d_graph_status.ptr, 0, sizeof(int), stream), "clear graph miss flag");
        copy_graph_state(true);
    }

    // True when the next decode or verify step may run as a graph.
    bool graph_step_ready(int M) {
        if (!cache_graph) return true;
        if (cache_clean_steps < cache_graph_after) return false;
        // Elastic scratch moves between prompt reading and decode; graphs keep the old addresses.
        if (graph_generation != GpuBuf::generation || !d_graph_state.ptr) {
            destroy_graphs();
            size_t bytes = 0;
            graph_state_buffers([&](void*, size_t n) { bytes += n; });
            d_graph_state.alloc(bytes);
            d_graph_ple_prev.alloc(d_ple_prev.bytes);
            graph_generation = GpuBuf::generation;
        }
        return host_step_generation[M] == GpuBuf::generation + 1;
    }

    // What a graph step of M tokens needs from the host before it launches.
    void prepare_graph_step(int M) {
        if (cache_graph && d_ple_prev.bytes) {
            check_cuda(cudaMemcpyAsync(d_graph_ple_prev.ptr, d_ple_prev.ptr, d_ple_prev.bytes,
                                       cudaMemcpyDeviceToDevice, stream), "save PLE window");
        }
        if (ple_on_host) gather_ple(M);
    }

    // Queue the miss flag and routed expert ids of the graph step that was just launched.
    void fetch_graph_status() {
        if (!cache_graph) return;
        check_cuda(cudaMemcpyAsync(h_graph_status, d_graph_status.ptr,
                                   (1 + size_t(n_layers) * kGraphRouteStride) * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream), "copy graph status");
    }

    // After the stream is synchronized: true when the graph step of M tokens stands. Otherwise
    // the state is back to where the step started and the host-driven path must repeat it.
    bool graph_step_kept(int M) {
        if (!cache_graph) return true;
        if (h_graph_status[0] == 0) {
            for (int i = 0; i < n_layers; ++i) {
                GpuLayer& L = layers[i];
                if (L.slot_of()) stamp_routed_hits(L, M, h_graph_status + 1 + size_t(i) * kGraphRouteStride);
            }
            ++graph_steps;
            return true;
        }
        copy_graph_state(false);
        if (d_ple_prev.bytes) {
            check_cuda(cudaMemcpyAsync(d_ple_prev.ptr, d_graph_ple_prev.ptr, d_ple_prev.bytes,
                                       cudaMemcpyDeviceToDevice, stream), "restore PLE window");
        }
        d_pos_dirty = true;
        combine_pending = false;
        hidden_f16_valid = false;
        hidden_bf16_valid = false;
        hidden_q8_valid = false;
        cache_clean_steps = 0;
        ++graph_fallbacks;
        return false;
    }

    void stage_token_embd(const TensorView& tv, const int* tokens, int M) {
        if (tv.on_gpu || M <= 0) return;
        const int want_cap = std::max(M, kSmallBatch);
        const size_t want_bytes = size_t(want_cap) * tv.row_bytes;
        if (want_bytes > h_emb_stage_bytes) {
            if (h_emb_stage) cudaFreeHost(h_emb_stage);
            check_cuda(cudaMallocHost(&h_emb_stage, want_bytes), "alloc h_emb_stage");
            h_emb_stage_bytes = want_bytes;
        }
        d_emb_stage.alloc(want_bytes);
        if (want_cap > iota_cap) {
            std::vector<int> iota(want_cap);
            for (int i = 0; i < want_cap; ++i) iota[i] = i;
            d_iota.alloc(size_t(want_cap) * sizeof(int));
            check_cuda(cudaMemcpyAsync(d_iota.ptr, iota.data(), size_t(want_cap) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream), "upload d_iota");
            iota_cap = want_cap;
        }
        for (int m = 0; m < M; ++m) {
            std::memcpy(h_emb_stage + size_t(m) * tv.row_bytes,
                        tv.host + size_t(tokens[m]) * tv.row_bytes, tv.row_bytes);
        }
        check_cuda(cudaMemcpyAsync(d_emb_stage.ptr, h_emb_stage, size_t(M) * tv.row_bytes,
                                   cudaMemcpyHostToDevice, stream), "upload host token_embd rows");
    }

    void launch_embed_broadcast(const TensorView& tv, const int* d_tok_ptr, float* d_out, int M) {
        const uint8_t* table = tv.on_gpu ? tv.data : d_emb_stage.as<uint8_t>();
        const int* ids = tv.on_gpu ? d_tok_ptr : d_iota.as<int>();
        dispatch_quant(tv.type, [&](auto tag) {
            embed_broadcast_kernel<decltype(tag)::value><<<M, 256, 0, stream>>>(
                table, tv.row_bytes, ids, d_out, width, streams, M);
        });
    }

    // Pure GPU forward sequence for M=1 decode (capturable into a single CUDA Graph!)
    void launch_decode_body_gpu() {
        begin_cache_graph_body();
        launch_embed_broadcast(token_embd, d_tokens.as<int>(), d_residual.as<float>(), 1);
        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            if (L.has_ple) {
                flush_combine(1);
                if (ple_on_host) apply_ple(L, 1);
                else run_ple(L, 1);
            }
            run_mixer_read(L.attn_mixer, 1);
            if (L.is_recurrent) run_recurrent(L, 1, 0);
            else run_attention(L, 1, 0, true);
            run_combine(L.id, 1);

            run_mixer_read(L.ffn_mixer, 1);
            run_moe(L, 1);
            run_combine(L.id, 1);
        }
        run_mixer_read(head_mixer, 1);
        launch_gemv(output_w, output_w.data, d_hidden.as<float>(), d_logits.as<float>(), stream);
        inc_pos_kernel<<<1, 1, 0, stream>>>(d_pos.as<int>());
    }

    // Pure GPU forward sequence for M=2..kSmallBatch verification (capturable into a single CUDA Graph!)
    void launch_verify_body_gpu(int M) {
        const int ch = streams * width;
        begin_cache_graph_body();
        combine_pending = false;
        hidden_f16_valid = false;
        hidden_bf16_valid = false;
        hidden_q8_valid = false;
        launch_embed_broadcast(token_embd, d_tokens.as<int>(), d_residual.as<float>(), M);
        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            if (L.has_ple) {
                flush_combine(M);
                if (ple_on_host) apply_ple(L, M);
                else run_ple(L, M);
            }
            run_mixer_read(L.attn_mixer, M);
            if (has_dflash && L.dflash_tap_idx >= 0) {
                dflash2_k::capture_tap_kernel<<<dim3((width + 255) / 256, M), 256, 0, stream>>>(
                    d_hidden.as<float>(), d_df_taps.as<float>(), M, width, df_n_taps, L.dflash_tap_idx);
            }
            if (L.is_recurrent) run_recurrent(L, M, 0);
            else run_attention(L, M, 0, true);
            run_combine(L.id, M);

            run_mixer_read(L.ffn_mixer, M);
            run_moe(L, M, true);
            run_combine(L.id, M);
        }
        flush_combine(M);
        if (has_mtp) {
            check_cuda(cudaMemcpyAsync(d_last_residual.ptr, d_residual.ptr, size_t(M) * ch * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "keep residual rows");
        }
        run_mixer_read(head_mixer, M);
        dense_linear(output_w, d_hidden.as<float>(), d_logits.as<float>(), M);
    }

    GpuBuf top_keys[2], ranked;

    void unpack_ranked_top20(const std::vector<RankedLogit>& host, int rows, CandidateRows* compact) const {
        compact->assign(rows, {});
        for (int row = 0; row < rows; ++row) {
            if (host[size_t(row) * shortlist].id < 0) continue;
            for (int j = 0; j < std::min(vocab, shortlist); ++j) {
                const auto entry = host[size_t(row) * shortlist + j];
                if (entry.id < 0) break;
                (*compact)[row].emplace_back(entry.score, entry.id);
            }
        }
    }

    Vec read_logits(int rows, CandidateRows* compact) {
        if (!compact) {
            Vec full(size_t(rows) * vocab);
            check_cuda(cudaMemcpyAsync(full.data(), d_logits.ptr, full.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "copy logits");
            check_cuda(cudaStreamSynchronize(stream), "sync logits");
            return full;
        }
        const size_t scratch = top20_scratch_bytes(rows, vocab);
        top_keys[0].alloc(scratch);
        top_keys[1].alloc(scratch);
        std::vector<RankedLogit> host(size_t(rows) * shortlist);
        ranked.alloc(host.size() * sizeof(RankedLogit));
        select_top20(d_logits.as<float>(), rows, vocab, top_keys[0].as<uint64_t>(),
                     top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
        check_cuda(cudaMemcpyAsync(host.data(), ranked.ptr, host.size() * sizeof(RankedLogit),
                                   cudaMemcpyDeviceToHost, stream), "copy top20");
        check_cuda(cudaStreamSynchronize(stream), "sync top20");
        unpack_ranked_top20(host, rows, compact);
        return {};
    }

    // Opt-in 2-bit/1-bit shortlist + exact rescore for single-row target decode top-20.
    void run_head_proxy_top20(const HeadProxy& proxy, const TensorView& tv, const float* d_x, CandidateRows* compact) {
        proxy.shortlist_candidates(d_x, stream);
        dispatch_quant(tv.type, [&](auto tag) {
            head_exact_candidates_kernel<decltype(tag)::value><<<(proxy.k_cand + 3) / 4, dim3(32, 4), 0, stream>>>(
                tv.data, tv.row_bytes, d_x, proxy.d_cand_ids, proxy.d_aux, proxy.k_cand, tv.width, proxy.d_cand_scores);
        });
        const size_t scratch = top20_scratch_bytes(1, proxy.k_cand);
        top_keys[0].alloc(scratch);
        top_keys[1].alloc(scratch);
        std::vector<RankedLogit> host(shortlist);
        ranked.alloc(host.size() * sizeof(RankedLogit));
        proxy.top20_candidates(top_keys[0].as<uint64_t>(), top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
        check_cuda(cudaMemcpyAsync(host.data(), ranked.ptr, host.size() * sizeof(RankedLogit),
                                   cudaMemcpyDeviceToHost, stream), "copy proxy top20");
        check_cuda(cudaStreamSynchronize(stream), "sync proxy top20");
        unpack_ranked_top20(host, 1, compact);
    }

    // 1-bit/2-bit shortlist + exact rescore argmax (and optional top-1 softmax prob) for MTP speculative draft head.
    DraftPick run_head_proxy_pick(const HeadProxy& proxy, const TensorView& tv, const float* d_x) {
        proxy.shortlist_candidates(d_x, stream);
        dispatch_quant(tv.type, [&](auto tag) {
            head_exact_candidates_kernel<decltype(tag)::value><<<(proxy.k_cand + 3) / 4, dim3(32, 4), 0, stream>>>(
                tv.data, tv.row_bytes, d_x, proxy.d_cand_ids, proxy.d_aux, proxy.k_cand, tv.width, proxy.d_cand_scores);
        });
        DraftPick* dp = d_draft_pick.as<DraftPick>();
        proxy.argmax_candidates(&dp->id, stream, &dp->prob);
        DraftPick pick{-1, 0.0f};
        check_cuda(cudaMemcpyAsync(&pick, d_draft_pick.ptr, sizeof(DraftPick), cudaMemcpyDeviceToHost, stream), "copy proxy draft pick");
        check_cuda(cudaStreamSynchronize(stream), "sync proxy draft pick");
        return pick;
    }

    uint64_t effective_moe_lora_gen(int layer_id, uint64_t gen, const LoraBinding* binding) const {
        if (!gen || !binding) return 0;
        const LayerLoraViews& v = binding->per_layer[layer_id];
        return (v.has_shexp_lora || v.has_expert_lora) ? gen : 0;
    }

    void run_batch_moe_layer(GpuLayer& L, int S, const int* row_offs, const int* row_cnts,
                             const uint64_t* row_gens, LoraBinding* const* slot_bindings,
                             int total_M, size_t stride, size_t hidden_stride, size_t scatter_stride,
                             bool batch_verify) {
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "copy batch row");
        };
        const uint64_t first_eff = effective_moe_lora_gen(L.id, row_gens[0], slot_bindings[0]);
        bool homogeneous = true;
        for (int r = 1; r < S; ++r) {
            if (effective_moe_lora_gen(L.id, row_gens[r], slot_bindings[r]) != first_eff) {
                homogeneous = false;
                break;
            }
        }
        if (homogeneous) {
            LoraBinding* b = first_eff ? slot_bindings[0] : nullptr;
            if (first_eff) {
                for (int r = 0; r < S; ++r) {
                    if (row_gens[r] == first_eff) { b = slot_bindings[r]; break; }
                }
            }
            if (!live_lora_bindings.empty() || active_lora_generation != 0 || layers_lora_mixed) {
                bind_layer_lora(L, first_eff, b);
                ensure_lora_scratch(b, total_M);
                if (first_eff != active_lora_generation) layers_lora_mixed = true;
            }
            copy(d_residual.ptr, batch_residual.ptr, size_t(total_M) * stride);
            copy(d_hidden.ptr, batch_hidden.ptr, size_t(total_M) * hidden_stride);
            copy(d_scatter.ptr, batch_scatter.ptr, size_t(total_M) * scatter_stride);
            hidden_f16_valid = false;
            hidden_bf16_valid = false;
            hidden_q8_valid = false;
            run_moe(L, total_M, false, !batch_verify, batch_verify);
            run_combine(L.id, total_M);
            flush_combine(total_M);
            copy(batch_residual.ptr, d_residual.ptr, size_t(total_M) * stride);
            return;
        }
        layers_lora_mixed = true;
        std::vector<uint64_t> groups;
        groups.reserve(S);
        for (int r = 0; r < S; ++r) {
            const uint64_t eg = effective_moe_lora_gen(L.id, row_gens[r], slot_bindings[r]);
            if (std::find(groups.begin(), groups.end(), eg) == groups.end()) groups.push_back(eg);
        }
        for (uint64_t g : groups) {
            LoraBinding* b = nullptr;
            int g_M = 0;
            for (int r = 0; r < S; ++r) {
                if (effective_moe_lora_gen(L.id, row_gens[r], slot_bindings[r]) != g) continue;
                if (g && !b) b = slot_bindings[r];
                const int m_r = row_cnts[r];
                copy(d_residual.as<uint8_t>() + size_t(g_M) * stride,
                     batch_residual.as<uint8_t>() + size_t(row_offs[r]) * stride, size_t(m_r) * stride);
                copy(d_hidden.as<uint8_t>() + size_t(g_M) * hidden_stride,
                     batch_hidden.as<uint8_t>() + size_t(row_offs[r]) * hidden_stride, size_t(m_r) * hidden_stride);
                copy(d_scatter.as<uint8_t>() + size_t(g_M) * scatter_stride,
                     batch_scatter.as<uint8_t>() + size_t(row_offs[r]) * scatter_stride, size_t(m_r) * scatter_stride);
                g_M += m_r;
            }
            bind_layer_lora(L, g, b);
            ensure_lora_scratch(b, g_M);
            hidden_f16_valid = false;
            hidden_bf16_valid = false;
            hidden_q8_valid = false;
            run_moe(L, g_M, false, !batch_verify, batch_verify);
            run_combine(L.id, g_M);
            flush_combine(g_M);
            int off = 0;
            for (int r = 0; r < S; ++r) {
                if (effective_moe_lora_gen(L.id, row_gens[r], slot_bindings[r]) != g) continue;
                const int m_r = row_cnts[r];
                copy(batch_residual.as<uint8_t>() + size_t(row_offs[r]) * stride,
                     d_residual.as<uint8_t>() + size_t(off) * stride, size_t(m_r) * stride);
                off += m_r;
            }
        }
    }

    void decode_batch(const std::vector<GpuModel::DecodeRow>& rows) {
        const int count = static_cast<int>(rows.size());
        if (count == 0) return;
        const bool any_live_lora = !live_lora_bindings.empty() || active_lora_generation != 0 || layers_lora_mixed;
        if (count == 1) {
            const auto& row = rows.front();
            select_slot(row.slot);
            if (any_live_lora || row.lora_generation != 0) select_lora(row.lora_generation);
            *row.logits = (can_use_graph || can_use_slab_verify_graph) && image_prompt.images.empty()
                ? step_decode(row.token, row.candidates)
                : run_chunk(&row.token, 1, true, row.candidates);
            return;
        }
        enter_decode_mode();
        std::array<int, kSmallBatch> tokens{}, positions{}, row_offs{}, row_cnts{};
        std::array<uint64_t, kSmallBatch> row_gens{};
        std::array<LoraBinding*, kSmallBatch> slot_bindings{};
        for (int r = 0; r < count; ++r) {
            select_slot(rows[r].slot);
            if (pos >= max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
            ensure_kv_capacity(pos + 1);
            tokens[r] = rows[r].token;
            positions[r] = pos;
            row_offs[r] = r;
            row_cnts[r] = 1;
            row_gens[r] = rows[r].lora_generation;
            slot_bindings[r] = row_gens[r] ? &live_lora_bindings.at(row_gens[r]) : nullptr;
            if (row_gens[r] != active_lora_generation) layers_lora_mixed = true;
        }
        const size_t hidden_stride = size_t(width) * sizeof(float);
        const size_t scatter_stride = size_t(streams) * sizeof(float);
        const size_t stride = size_t(streams) * hidden_stride;
        batch_residual.alloc(count * stride);
        batch_hidden.alloc(count * hidden_stride);
        batch_scatter.alloc(count * scatter_stride);
        batch_tokens.alloc(count * sizeof(int));
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "copy batch row");
        };
        check_cuda(cudaMemcpyAsync(batch_tokens.ptr, tokens.data(), count * sizeof(int),
                                   cudaMemcpyHostToDevice, stream), "upload batch tokens");
        if (token_embd.on_gpu) {
            dispatch_quant(token_embd.type, [&](auto tag) {
                embed_broadcast_kernel<decltype(tag)::value><<<count, 256, 0, stream>>>(
                    token_embd.data, token_embd.row_bytes, batch_tokens.as<int>(),
                    batch_residual.as<float>(), width, streams, count);
            });
        } else {
            Vec embeddings(size_t(count) * streams * width);
            for (int r = 0; r < count; ++r) {
                const Vec emb = weights.row("token_embd.weight", tokens[r]);
                for (int st = 0; st < streams; ++st)
                    std::copy(emb.begin(), emb.end(), embeddings.begin() + (size_t(r) * streams + st) * width);
            }
            check_cuda(cudaMemcpyAsync(batch_residual.ptr, embeddings.data(), count * stride,
                                       cudaMemcpyHostToDevice, stream), "upload batch embeddings");
        }

        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            for (int r = 0; r < count; ++r) {
                select_slot(rows[r].slot);
                if (any_live_lora || row_gens[r] != 0) {
                    bind_layer_lora(L, row_gens[r], slot_bindings[r]);
                    ensure_lora_scratch(slot_bindings[r], 1);
                }
                auto* residual = batch_residual.as<uint8_t>() + r * stride;
                copy(d_residual.ptr, residual, stride);
                copy(d_tokens.ptr, batch_tokens.as<int>() + r, sizeof(int));
                check_cuda(cudaMemcpyAsync(d_pos.ptr, positions.data() + r, sizeof(int),
                                           cudaMemcpyHostToDevice, stream), "upload batch position");
                if (L.has_ple) run_ple(L, 1);
                run_mixer_read(L.attn_mixer, 1);
                if (L.is_recurrent) run_recurrent(L, 1, positions[r]);
                else run_attention(L, 1, positions[r], false);
                run_combine(L.id, 1);
                run_mixer_read(L.ffn_mixer, 1);
                copy(residual, d_residual.ptr, stride);
                copy(batch_hidden.as<uint8_t>() + r * hidden_stride, d_hidden.ptr, hidden_stride);
                copy(batch_scatter.as<uint8_t>() + r * scatter_stride, d_scatter.ptr, scatter_stride);
            }
            run_batch_moe_layer(L, count, row_offs.data(), row_cnts.data(), row_gens.data(),
                                slot_bindings.data(), count, stride, hidden_stride, scatter_stride, false);
        }
        for (int r = 0; r < count; ++r) {
            select_slot(rows[r].slot);
            copy(d_residual.ptr, batch_residual.as<uint8_t>() + r * stride, stride);
            run_mixer_read(head_mixer, 1);
            if (rows[r].candidates && decode_proxy.ready() && output_w.on_gpu) {
                run_head_proxy_top20(decode_proxy, output_w, d_hidden.as<float>(), rows[r].candidates);
                rows[r].logits->clear();
            } else {
                dense_linear(output_w, d_hidden.as<float>(), d_logits.as<float>(), 1);
                *rows[r].logits = read_logits(1, rows[r].candidates);
            }
            ++pos;
            d_pos_dirty = true;
        }
        if (env_flag("TINTERO_QWEN4_BATCH_TRACE"))
            std::fprintf(stderr, "qwen4 decode: gpu_batch_width=%d\n", count);
    }

    void verify_batch(const std::vector<GpuModel::VerifyRow>& rows) {
        const int S = static_cast<int>(rows.size());
        if (S == 0) return;
        const bool any_live_lora = !live_lora_bindings.empty() || active_lora_generation != 0 || layers_lora_mixed;
        if (S == 1) {
            const auto& row = rows.front();
            select_slot(row.slot);
            if (any_live_lora || row.lora_generation != 0) select_lora(row.lora_generation);
            *row.logits = verify(row.tokens, row.count, row.candidates);
            return;
        }
        enter_decode_mode();
        wait_adapt_pending();
        std::vector<int> row_offs(S), row_cnts(S), positions(S), flat_tokens;
        std::vector<uint64_t> row_gens(S);
        std::vector<LoraBinding*> slot_bindings(S, nullptr);
        int total_M = 0;
        for (int r = 0; r < S; ++r) {
            const int m_r = rows[r].count;
            if (m_r < 1 || m_r > kSmallBatch)
                throw std::invalid_argument("Qwen4 GPU: invalid batched verify token count");
            if (m_r > 1 && m_r - 1 > verify_snap_slots)
                throw std::invalid_argument("Qwen4 GPU: batched verify count exceeds snapshot capacity");
            select_slot(rows[r].slot);
            if (pos + m_r > max_ctx)
                throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
            for (int k = 0; k < m_r; ++k) {
                if (rows[r].tokens[k] < 0 || rows[r].tokens[k] >= vocab)
                    throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");
            }
            ensure_kv_capacity(pos + m_r);
            row_offs[r] = total_M;
            row_cnts[r] = m_r;
            positions[r] = pos;
            row_gens[r] = rows[r].lora_generation;
            slot_bindings[r] = row_gens[r] ? &live_lora_bindings.at(row_gens[r]) : nullptr;
            if (row_gens[r] != active_lora_generation) layers_lora_mixed = true;
            flat_tokens.insert(flat_tokens.end(), rows[r].tokens, rows[r].tokens + m_r);
            verify_start = pos;
            verify_count = m_r;
            verify_tokens.assign(rows[r].tokens, rows[r].tokens + m_r);
            verify_from_batch = true;
            total_M += m_r;
        }
        alloc_activation_scratch(total_M);
        const size_t hidden_stride = size_t(width) * sizeof(float);
        const size_t scatter_stride = size_t(streams) * sizeof(float);
        const size_t stride = size_t(streams) * hidden_stride;
        batch_residual.alloc(size_t(total_M) * stride);
        batch_hidden.alloc(size_t(total_M) * hidden_stride);
        batch_scatter.alloc(size_t(total_M) * scatter_stride);
        batch_tokens.alloc(size_t(total_M) * sizeof(int));
        auto copy = [&](void* dst, const void* src, size_t bytes) {
            check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "copy batch verify row");
        };
        check_cuda(cudaMemcpyAsync(batch_tokens.ptr, flat_tokens.data(), size_t(total_M) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream), "upload batch verify tokens");
        if (token_embd.on_gpu) {
            dispatch_quant(token_embd.type, [&](auto tag) {
                embed_broadcast_kernel<decltype(tag)::value><<<total_M, 256, 0, stream>>>(
                    token_embd.data, token_embd.row_bytes, batch_tokens.as<int>(),
                    batch_residual.as<float>(), width, streams, total_M);
            });
        } else {
            Vec embeddings(size_t(total_M) * streams * width);
            for (int t = 0; t < total_M; ++t) {
                const Vec emb = weights.row("token_embd.weight", flat_tokens[t]);
                for (int st = 0; st < streams; ++st)
                    std::copy(emb.begin(), emb.end(), embeddings.begin() + (size_t(t) * streams + st) * width);
            }
            check_cuda(cudaMemcpyAsync(batch_residual.ptr, embeddings.data(), size_t(total_M) * stride,
                                       cudaMemcpyHostToDevice, stream), "upload batch verify embeddings");
        }

        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            verifying = true;
            for (int r = 0; r < S; ++r) {
                const int m_r = row_cnts[r];
                select_slot(rows[r].slot);
                if (any_live_lora || row_gens[r] != 0) {
                    bind_layer_lora(L, row_gens[r], slot_bindings[r]);
                    ensure_lora_scratch(slot_bindings[r], m_r);
                }
                auto* residual = batch_residual.as<uint8_t>() + size_t(row_offs[r]) * stride;
                copy(d_residual.ptr, residual, size_t(m_r) * stride);
                copy(d_tokens.ptr, batch_tokens.as<int>() + row_offs[r], size_t(m_r) * sizeof(int));
                check_cuda(cudaMemcpyAsync(d_pos.ptr, positions.data() + r, sizeof(int),
                                           cudaMemcpyHostToDevice, stream), "upload batch verify position");
                if (L.has_ple) run_ple(L, m_r);
                run_mixer_read(L.attn_mixer, m_r);
                if (has_dflash && L.dflash_tap_idx >= 0) {
                    dflash2_k::capture_tap_kernel<<<dim3((width + 255) / 256, m_r), 256, 0, stream>>>(
                        d_hidden.as<float>(), d_verify_df_taps.as<float>(), m_r, width, df_n_taps, L.dflash_tap_idx);
                }
                if (L.is_recurrent) run_recurrent(L, m_r, positions[r]);
                else run_attention(L, m_r, positions[r], false);
                run_combine(L.id, m_r);
                run_mixer_read(L.ffn_mixer, m_r);
                copy(residual, d_residual.ptr, size_t(m_r) * stride);
                copy(batch_hidden.as<uint8_t>() + size_t(row_offs[r]) * hidden_stride, d_hidden.ptr, size_t(m_r) * hidden_stride);
                copy(batch_scatter.as<uint8_t>() + size_t(row_offs[r]) * scatter_stride, d_scatter.ptr, size_t(m_r) * scatter_stride);
            }
            verifying = false;
            run_batch_moe_layer(L, S, row_offs.data(), row_cnts.data(), row_gens.data(),
                                slot_bindings.data(), total_M, stride, hidden_stride, scatter_stride, true);
        }

        for (int r = 0; r < S; ++r) {
            const int m_r = row_cnts[r];
            select_slot(rows[r].slot);
            copy(d_residual.ptr, batch_residual.as<uint8_t>() + size_t(row_offs[r]) * stride, size_t(m_r) * stride);
            if (has_mtp) {
                copy(d_verify_residual.ptr, d_residual.ptr, size_t(m_r) * stride);
            }
            run_mixer_read(head_mixer, m_r);
            if (m_r == 1 && rows[r].candidates && decode_proxy.ready() && output_w.on_gpu) {
                run_head_proxy_top20(decode_proxy, output_w, d_hidden.as<float>(), rows[r].candidates);
                rows[r].logits->clear();
            } else {
                dense_linear(output_w, d_hidden.as<float>(), d_logits.as<float>(), m_r);
                *rows[r].logits = read_logits(m_r, rows[r].candidates);
            }
            pos += m_r;
            d_pos_dirty = true;
        }
        if (env_flag("TINTERO_QWEN4_BATCH_TRACE"))
            std::fprintf(stderr, "qwen4 verify: gpu_batch_width=%d total_tokens=%d\n", S, total_M);
    }

    template <class Body>
    void launch_graph(cudaGraphExec_t& exec, Body body, bool doorbell = false) {
        if (graph_generation != GpuBuf::generation || (doorbell && doorbell_generation != GpuBuf::generation)) {
            destroy_graphs();
            graph_generation = GpuBuf::generation;
            doorbell_generation = GpuBuf::generation;
        }
        while (!exec) {
            const uint64_t generation = GpuBuf::generation;
            cudaGraph_t graph = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin Qwen4 graph capture");
            capturing_cache_graph = cache_graph && !doorbell;
            body();
            capturing_cache_graph = false;
            check_cuda(cudaStreamEndCapture(stream, &graph), "end Qwen4 graph capture");
            const auto result = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            check_cuda(result, "instantiate Qwen4 graph");
            ++graph_captures;
            // A body that grew a scratch buffer moved it under every graph captured so far.
            if (generation != GpuBuf::generation) {
                destroy_graphs();
                graph_generation = GpuBuf::generation;
                doorbell_generation = GpuBuf::generation;
            }
        }
        check_cuda(cudaGraphLaunch(exec, stream), "launch Qwen4 graph");
    }

    Vec step_decode(int token, CandidateRows* compact = nullptr) {
        if (pos >= max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
        if (token < 0 || token >= vocab) throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");
        enter_decode_mode();
        ensure_kv_capacity(pos + 1);

        const bool can_slab_decode = can_use_slab_verify_graph && image_prompt.images.empty() && !ablate &&
                                     !active_lora_generation && sequences.size() <= 1 && (expert_lora_rank == 0) &&
                                     (cold_min == 0 && cold_cap == 0 && cold_mass <= 0.0f) &&
                                     !(compact && decode_proxy.ready() && output_w.on_gpu);
        if (can_slab_decode) {
            const bool inline_top20 = (compact != nullptr) && (h_ranked_pinned != nullptr);
            if (inline_top20) {
                const size_t scratch = top20_scratch_bytes(kSmallBatch, vocab);
                top_keys[0].alloc(scratch);
                top_keys[1].alloc(scratch);
                ranked.alloc(size_t(kSmallBatch) * shortlist * sizeof(RankedLogit));
            }
            if (host_step_generation[1] == GpuBuf::generation + 1) {
                wait_adapt_pending();
                if (d_pos_dirty) {
                    check_cuda(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, stream), "sync d_pos");
                    d_pos_dirty = false;
                }
                check_cuda(cudaMemcpyAsync(d_tokens.ptr, &token, sizeof(int), cudaMemcpyHostToDevice, stream), "upload token");
                stage_token_embd(token_embd, &token, 1);
                if (ple_on_host) gather_ple(1);
                const size_t round_exp_bytes = size_t(n_layers) * kMaxMoePlanSlots * sizeof(int);
                auto emit_slab_decode = [&]() {
                    slab_active_pass = true;
                    launch_decode_body_gpu();
                    slab_active_pass = false;
                    if (inline_top20) {
                        select_top20(d_logits.as<float>(), 1, vocab, top_keys[0].as<uint64_t>(),
                                     top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
                        check_cuda(cudaMemcpyAsync(h_ranked_pinned, ranked.ptr, size_t(shortlist) * sizeof(RankedLogit),
                                                   cudaMemcpyDeviceToHost, stream), "copy slab decode top20");
                    }
                    check_cuda(cudaMemcpyAsync(h_round_all_experts, d_round_all_experts.ptr, round_exp_bytes,
                                               cudaMemcpyDeviceToHost, stream), "copy slab decode routed experts");
                };
                launch_graph(slab_decode_graph[inline_top20], emit_slab_decode, true);
                check_cuda(cudaStreamSynchronize(stream), "sync slab decode graph");
                adapt_vram_cache_after_round(1);
                ++pos;
                if (inline_top20) {
                    compact->assign(1, {});
                    if (h_ranked_pinned[0].id >= 0) {
                        for (int j = 0; j < std::min(vocab, shortlist); ++j) {
                            const auto entry = h_ranked_pinned[j];
                            if (entry.id < 0) break;
                            (*compact)[0].emplace_back(entry.score, entry.id);
                        }
                    }
                    return {};
                }
                return read_logits(1, compact);
            }
        }

        if (d_pos_dirty) {
            check_cuda(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, stream), "sync d_pos");
            d_pos_dirty = false;
        }
        check_cuda(cudaMemcpyAsync(d_tokens.ptr, &token, sizeof(int), cudaMemcpyHostToDevice, stream), "upload token");

        if (!can_slab_decode && can_use_graph && !(compact && decode_proxy.ready() && output_w.on_gpu) && graph_step_ready(1)) {
            stage_token_embd(token_embd, &token, 1);
            prepare_graph_step(1);
            launch_graph(decode_graph[ablate], [&] { launch_decode_body_gpu(); });
            fetch_graph_status();
            Vec logits = read_logits(1, compact);
            if (graph_step_kept(1)) {
                ++pos;
                return logits;
            }
        }
        return run_chunk(&token, 1, true, compact);
    }

    Vec run_chunk(const int* tokens, int M, bool need_logits, CandidateRows* compact = nullptr, bool skip_mtp = false, PleReadAhead* ahead = nullptr) {
        if (M <= 0) return {};
        if (pos + M > max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
        for (int m = 0; m < M; ++m) {
            if (tokens[m] < 0 || tokens[m] >= vocab) throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");
        }
        if (M <= kSmallBatch) {
            enter_decode_mode();
            wait_adapt_pending();
        } else {
            enter_prefill_mode(M, M);
        }
        ensure_kv_capacity(pos + M);
        ensure_lora_scratch(active_lora_binding, M);

        const int start_pos = pos;
        check_cuda(cudaMemcpyAsync(d_pos.ptr, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload start_pos");
        check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(M) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload tokens");

        if (token_embd.on_gpu) {
            dispatch_quant(token_embd.type, [&](auto tag) {
                embed_broadcast_kernel<decltype(tag)::value><<<M, 256, 0, stream>>>(
                    token_embd.data, token_embd.row_bytes, d_tokens.as<int>(), d_residual.as<float>(), width, streams, M);
            });
        } else {
            stage_token_embd(token_embd, tokens, M);
            launch_embed_broadcast(token_embd, d_tokens.as<int>(), d_residual.as<float>(), M);
        }

        for (const ImageRows& image : image_prompt.images) {
            const int begin = std::max(start_pos, image.first);
            const int end = std::min(start_pos + M, image.first + image.count);
            if (begin >= end) continue;
            const size_t row_bytes = size_t(width) * sizeof(float);
            const float* src = image.values.data() + size_t(begin - image.first) * width;
            float* dst = d_residual.as<float>() + size_t(begin - start_pos) * streams * width;
            for (int st = 0; st < streams; ++st)
                check_cuda(cudaMemcpy2DAsync(dst + st * width, streams * row_bytes, src, row_bytes,
                                             row_bytes, end - begin, cudaMemcpyHostToDevice, stream),
                           "upload image embeddings");
        }

        if (profile) {
            check_cuda(cudaStreamSynchronize(stream), "profile sync");
            stage_start = std::chrono::steady_clock::now();
            profiled_tokens[M > 1] += M;
        }
        const long misses_before = cache.misses;
        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            if (L.has_ple) {
                flush_combine(M);
                run_ple(L, M, ahead);
                tick(kPle, M);
            }

            run_mixer_read(L.attn_mixer, M);
            tick(kMixer, M);
            if (has_dflash && L.dflash_tap_idx >= 0) {
                dflash2_k::capture_tap_kernel<<<dim3((width + 255) / 256, M), 256, 0, stream>>>(
                    d_hidden.as<float>(), d_df_taps.as<float>(), M, width, df_n_taps, L.dflash_tap_idx);
            }
            if (L.is_recurrent) { run_recurrent(L, M, start_pos); tick(kRecurrent, M); }
            else { run_attention(L, M, start_pos, false); tick(kAttention, M); }
            run_combine(L.id, M);
            tick(kCombine, M);

            run_mixer_read(L.ffn_mixer, M);
            tick(kMixer, M);
            run_moe(L, M);
            tick(kMoe, M);
            run_combine(L.id, M);
            tick(kCombine, M);
        }

        if (M <= kSmallBatch) cache_clean_steps = (cache.misses == misses_before) ? cache_clean_steps + 1 : 0;

        flush_combine(M);
        pos += M;
        d_pos_dirty = true;
        const int ch = streams * width;
        if (has_mtp) {
            check_cuda(cudaMemcpyAsync(d_last_residual.ptr, d_residual.ptr, size_t(M) * ch * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "keep residual rows");
        }

        // Logits of the last token, or of every token while verifying a draft.
        Vec out_logits;
        if (need_logits) {
            const int rows = verifying ? M : 1;
            if (M > rows) {
                check_cuda(cudaMemcpyAsync(d_residual.ptr, d_residual.as<float>() + size_t(M - 1) * ch,
                                           size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "select last residual");
            }
            run_mixer_read(head_mixer, rows);
            if (rows == 1 && compact && decode_proxy.ready() && output_w.on_gpu) {
                run_head_proxy_top20(decode_proxy, output_w, d_hidden.as<float>(), compact);
            } else {
                dense_linear(output_w, d_hidden.as<float>(), d_logits.as<float>(), rows);
                out_logits = read_logits(rows, compact);
            }
            tick(kHead, M);
        }

        if (M <= kSmallBatch && zero_copy_slabs_ready && h_round_all_experts &&
            (cold_min == 0 && cold_cap == 0 && cold_mass <= 0.0f) && expert_lora_rank == 0) {
            const size_t round_exp_bytes = size_t(n_layers) * kMaxMoePlanSlots * sizeof(int);
            check_cuda(cudaMemcpyAsync(h_round_all_experts, d_round_all_experts.ptr, round_exp_bytes,
                                       cudaMemcpyDeviceToHost, stream), "copy eager slab routed experts");
            check_cuda(cudaStreamSynchronize(stream), "sync eager slab routed experts");
            adapt_vram_cache_after_round(M);
        }

        if (has_mtp && !verifying && !skip_mtp && image_prompt.images.empty()) {
            // Prompt tokens: the MTP block reads each with the residual of the token before it.
            // Row 0 of d_mtp_h holds the residual of the last token of the previous pass.
            if (M > 1) {
                check_cuda(cudaMemcpyAsync(d_mtp_h.as<float>() + ch, d_last_residual.ptr, size_t(M - 1) * ch * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream), "shift residual rows");
            }
            run_mtp(tokens, M, start_pos, false);
            check_cuda(cudaMemcpyAsync(d_mtp_h.ptr, d_last_residual.as<float>() + size_t(M - 1) * ch,
                                       size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "keep last residual");
            tick(kDraft, M);
        } else if (has_dflash && !verifying && !skip_mtp && image_prompt.images.empty()) {
            dflash_inject(start_pos, M);
            tick(kDraft, M);
        }
        if (M <= kSmallBatch) host_step_generation[M] = GpuBuf::generation + 1;
        if (M > kSmallBatch && host_store.active) {
            host_store.maybe_start_bg_warm();
        }
        return out_logits;
    }

    // Fuse captured target taps [0..count-1] at positions [start_pos..start_pos+count-1]
    // and inject K/V into each DFlash2 layer's sliding-window ring buffer.
    void dflash_inject(int start_pos, int count, const float* taps_base = nullptr) {
        if (!has_dflash || count <= 0) return;
        int skip = 0;
        if (df_window > 0 && count > df_window) {
            skip = count - df_window;
        }
        const int n = count - skip;
        const int pos0 = start_pos + skip;
        const float* base = taps_base ? taps_base : d_df_taps.as<float>();
        const float* taps_ptr = base + size_t(skip) * size_t(df_n_taps) * width;
        launch_linear(cublas, df_fc, taps_ptr, d_df_g.as<float>(), n,
                      d_dequant_ws, d_dense_stage, stream, tile_ws(n), cc_major, &d_small_q8, &d_small_ds);
        dflash2_k::rmsnorm_rows_kernel<<<n, 256, 0, stream>>>(
            d_df_g.as<float>(), d_df_enc_norm, d_df_g.as<float>(), n, width, df_eps);
        const int kv_dim = df_kv_heads * df_head_dim;
        for (int il = 0; il < df_n_layers; ++il) {
            DFlashLayer& DL = df_layers[il];
            launch_linear(cublas, DL.wk, d_df_g.as<float>(), d_df_k.as<float>(), n,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(n), cc_major, &d_small_q8, &d_small_ds);
            launch_linear(cublas, DL.wv, d_df_g.as<float>(), d_df_v.as<float>(), n,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(n), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::head_norm_rope_neox_kernel<<<dim3(df_kv_heads, n), 32, 0, stream>>>(
                d_df_k.as<float>(), DL.d_k_norm, n, df_kv_heads, df_head_dim, df_rope_dim,
                pos0, df_rope_base, df_eps);
            dflash2_k::store_kv_ring_kernel<<<dim3((kv_dim + 255) / 256, n), 256, 0, stream>>>(
                d_df_k.as<float>(), d_df_v.as<float>(), DL.d_k_ring.as<__half>(), DL.d_v_ring.as<__half>(),
                kv_dim, df_kv_cap, pos0, n);
        }
        df_ctx_len = start_pos + count;
    }

    // Run one DFlash2 noise-block forward pass [anchor, MASK, ..., MASK] (B = n_draft + 1 <= kSmallBatch)
    // and conditional selector walk. Returns up to n_draft proposals (plus exact q when probabilistic).
    DraftBatch draft_block(int token, int max_draft, double temperature, const double* uniforms) {
        DraftBatch out;
        if (!has_dflash) return out;
        const int n_draft = std::clamp(max_draft, 0, df_max_n);
        if (n_draft <= 0) return out;
        const int B = n_draft + 1;
        if (profile) {
            check_cuda(cudaStreamSynchronize(stream), "profile sync");
            stage_start = std::chrono::steady_clock::now();
        }
        int h_toks[kSmallBatch];
        h_toks[0] = token;
        for (int i = 1; i < B; ++i) h_toks[i] = df_mask_id;
        check_cuda(cudaMemcpyAsync(d_df_tokens.ptr, h_toks, size_t(B) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream), "upload dflash tokens");
        if (token_embd.on_gpu) {
            dispatch_quant(token_embd.type, [&](auto tag) {
                dflash2_k::embed_rows_kernel<decltype(tag)::value><<<B, 256, 0, stream>>>(
                    token_embd.data, token_embd.row_bytes, d_df_tokens.as<int>(), d_df_x.as<float>(), width, B);
            });
        } else {
            stage_token_embd(token_embd, h_toks, B);
            dispatch_quant(token_embd.type, [&](auto tag) {
                dflash2_k::embed_rows_kernel<decltype(tag)::value><<<B, 256, 0, stream>>>(
                    d_emb_stage.as<uint8_t>(), token_embd.row_bytes, d_iota.as<int>(), d_df_x.as<float>(), width, B);
            });
        }

        const int bw = B * width;
        const int bf = B * df_ff;
        for (int il = 0; il < df_n_layers; ++il) {
            const DFlashLayer& DL = df_layers[il];
            dflash2_k::rmsnorm_rows_kernel<<<B, 256, 0, stream>>>(
                d_df_x.as<float>(), DL.d_attn_norm, d_df_h.as<float>(), B, width, df_eps);
            launch_linear(cublas, DL.attn_conv_proj, d_df_h.as<float>(), d_df_dyn.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::dflash2_conv_kernel<<<dim3((width + 255) / 256, B), 256, 0, stream>>>(
                d_df_h.as<float>(), d_df_dyn.as<float>(), DL.d_attn_conv_base, d_df_conv_out.as<float>(),
                B, width, df_conv_k, df_conv_g, 0);
            launch_linear(cublas, DL.wq, d_df_conv_out.as<float>(), d_df_q.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            launch_linear(cublas, DL.wk, d_df_conv_out.as<float>(), d_df_k.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            launch_linear(cublas, DL.wv, d_df_conv_out.as<float>(), d_df_v.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::head_norm_rope_neox_kernel<<<dim3(df_heads, B), 32, 0, stream>>>(
                d_df_q.as<float>(), DL.d_q_norm, B, df_heads, df_head_dim, df_rope_dim,
                df_ctx_len, df_rope_base, df_eps);
            dflash2_k::head_norm_rope_neox_kernel<<<dim3(df_kv_heads, B), 32, 0, stream>>>(
                d_df_k.as<float>(), DL.d_k_norm, B, df_kv_heads, df_head_dim, df_rope_dim,
                df_ctx_len, df_rope_base, df_eps);
            dflash2_k::dflash2_attn_kernel<<<dim3(df_heads, B), 128, 0, stream>>>(
                d_df_q.as<float>(), DL.d_k_ring.as<__half>(), DL.d_v_ring.as<__half>(),
                d_df_k.as<float>(), d_df_v.as<float>(), d_df_attn_out.as<float>(),
                B, df_heads, df_kv_heads, df_head_dim, df_ctx_len, df_kv_cap, df_window, df_causal);
            launch_linear(cublas, DL.wo, d_df_attn_out.as<float>(), d_df_h.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::dflash2_conv_kernel<<<dim3((width + 255) / 256, B), 256, 0, stream>>>(
                d_df_h.as<float>(), d_df_dyn.as<float>(), DL.d_attn_conv_base, d_df_conv_out.as<float>(),
                B, width, df_conv_k, df_conv_g, 1);
            dflash2_k::add_inplace_kernel<<<(bw + 255) / 256, 256, 0, stream>>>(
                d_df_x.as<float>(), d_df_conv_out.as<float>(), bw);

            dflash2_k::rmsnorm_rows_kernel<<<B, 256, 0, stream>>>(
                d_df_x.as<float>(), DL.d_ffn_norm, d_df_h.as<float>(), B, width, df_eps);
            launch_linear(cublas, DL.ffn_conv_proj, d_df_h.as<float>(), d_df_dyn.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::dflash2_conv_kernel<<<dim3((width + 255) / 256, B), 256, 0, stream>>>(
                d_df_h.as<float>(), d_df_dyn.as<float>(), DL.d_ffn_conv_base, d_df_conv_out.as<float>(),
                B, width, df_conv_k, df_conv_g, 0);
            launch_linear(cublas, DL.ffn_gate, d_df_conv_out.as<float>(), d_df_ff_g.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            launch_linear(cublas, DL.ffn_up, d_df_conv_out.as<float>(), d_df_ff_u.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::swiglu_kernel<<<(bf + 255) / 256, 256, 0, stream>>>(
                d_df_ff_g.as<float>(), d_df_ff_u.as<float>(), d_df_ff_g.as<float>(), bf);
            launch_linear(cublas, DL.ffn_down, d_df_ff_g.as<float>(), d_df_h.as<float>(), B,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(B), cc_major, &d_small_q8, &d_small_ds);
            dflash2_k::dflash2_conv_kernel<<<dim3((width + 255) / 256, B), 256, 0, stream>>>(
                d_df_h.as<float>(), d_df_dyn.as<float>(), DL.d_ffn_conv_base, d_df_conv_out.as<float>(),
                B, width, df_conv_k, df_conv_g, 1);
            dflash2_k::add_inplace_kernel<<<(bw + 255) / 256, 256, 0, stream>>>(
                d_df_x.as<float>(), d_df_conv_out.as<float>(), bw);
        }

        // Final norm + shared target LM head + top-20 reduction + selector gate on mask rows 1..n_draft.
        dflash2_k::rmsnorm_rows_kernel<<<n_draft, 256, 0, stream>>>(
            d_df_x.as<float>() + width, d_df_out_norm, d_df_h.as<float>(), n_draft, width, df_eps);
        launch_linear(cublas, output_w, d_df_h.as<float>(), d_logits.as<float>(), n_draft,
                      d_dequant_ws, d_dense_stage, stream, tile_ws(n_draft), cc_major, &d_small_q8, &d_small_ds);
        const size_t t20_scratch = top20_scratch_bytes(n_draft, vocab);
        top_keys[0].alloc(t20_scratch);
        top_keys[1].alloc(t20_scratch);
        ranked.alloc(size_t(n_draft) * shortlist * sizeof(RankedLogit));
        select_top20(d_logits.as<float>(), n_draft, vocab, top_keys[0].as<uint64_t>(),
                     top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
        launch_linear(cublas, df_sel_hidden, d_df_h.as<float>(), d_df_gate.as<float>(), n_draft,
                      d_dequant_ws, d_dense_stage, stream, tile_ws(n_draft), cc_major, &d_small_q8, &d_small_ds);

        const bool sample = (temperature > 0.0 && uniforms != nullptr);
        if (sample) {
            check_cuda(cudaMemcpyAsync(d_df_uniforms.ptr, uniforms, size_t(n_draft) * sizeof(double),
                                       cudaMemcpyHostToDevice, stream), "upload dflash uniforms");
        }
        auto launch_walk = [&](auto tag) {
            constexpr Quant Q = decltype(tag)::value;
            if constexpr (Q == QUANT_Q8_0 || Q == QUANT_F16 || Q == QUANT_BF16 || Q == QUANT_F32) {
                dflash2_k::selector_walk_kernel<Q><<<1, 16 * 32, 0, stream>>>(
                    ranked.as<RankedLogit>(), shortlist, d_df_gate.as<float>(),
                    df_sel_pred.data, df_sel_pred.row_bytes,
                    df_sel_succ.data, df_sel_succ.row_bytes,
                    token, n_draft, std::min(df_sel_topk, vocab), df_sel_rank,
                    df_logit_scale, df_softcap, df_softcap_post,
                    sample ? temperature : 0.0, sample ? d_df_uniforms.as<double>() : nullptr,
                    d_df_steps.as<dflash2_k::SelectorStepOut>());
            } else {
                throw std::runtime_error("Qwen4 GPU: unsupported DFlash2 selector quant type");
            }
        };
        dispatch_quant(df_sel_pred.type, launch_walk);

        std::vector<dflash2_k::SelectorStepOut> h_steps(n_draft);
        check_cuda(cudaMemcpyAsync(h_steps.data(), d_df_steps.ptr, size_t(n_draft) * sizeof(dflash2_k::SelectorStepOut),
                                   cudaMemcpyDeviceToHost, stream), "copy dflash steps");
        check_cuda(cudaStreamSynchronize(stream), "sync dflash steps");
        tick(kDraft, 1);

        out.probabilistic = sample;
        out.steps.resize(n_draft);
        const int tk = std::min(df_sel_topk, vocab);
        for (int r = 0; r < n_draft; ++r) {
            DraftStep& st = out.steps[r];
            st.token = h_steps[r].token;
            st.n_candidates = tk;
            for (int k = 0; k < tk; ++k) {
                st.cand_ids[k] = h_steps[r].cand_ids[k];
                st.cand_probs[k] = h_steps[r].cand_probs[k];
            }
        }
        return out;
    }

    // One pass of the MTP block over M tokens at positions start_pos.., reading d_mtp_h.
    // Returns {id, prob} for the token it predicts after the last one, or {-1, 0} when want_draft is false.
    // When save_chain_h is true, saves the last token's MTP residual into d_mtp_chain_h for chained drafting.
    DraftPick run_mtp_pick(const int* tokens, int M, int start_pos, bool want_draft, bool save_chain_h = false) {
        const int ch = streams * width;
        const bool mtp_is_resident = (layers[n_layers].slot_of() == nullptr);
        const bool can_mtp_graph = want_draft && (M >= 1 && M <= 4) &&
                                   use_mtp_graph_opt &&
                                   (can_use_cached_verify_graph || (can_use_slab_verify_graph && mtp_is_resident)) &&
                                   (mtp_warm_gen[M] == GpuBuf::generation + 1) &&
                                   (h_draft_pick_pinned != nullptr) &&
                                   active_draft_proxy && active_draft_proxy->ready() && mtp_output.on_gpu &&
                                   (layers[n_layers].id < kMaxDoorbellLayers) &&
                                   image_prompt.images.empty() && !ablate && !active_lora_generation && sequences.size() <= 1 &&
                                   (expert_lora_rank == 0) &&
                                   (cold_min == 0 && cold_cap == 0 && cold_mass <= 0.0f);
        if (can_mtp_graph) {
            ++doorbell_seq;
            if (doorbell_seq == 0 || doorbell_seq == kDoorbellError) doorbell_seq = 1;
            const uint32_t round_seq = doorbell_seq;
            check_cuda(cudaMemcpyAsync(d_pos.ptr, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload MTP graph pos");
            check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(M) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload MTP graph tokens");
            stage_token_embd(mtp_token_embd, tokens, M);
            if (!mtp_is_resident) {
                check_cuda(cudaMemcpyAsync(d_round_seq.ptr, &round_seq, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "upload MTP round_seq");
            }
            d_pos_dirty = true;
            launch_graph(mtp_graph_exec[M], [&] {
                launch_embed_broadcast(mtp_token_embd, d_tokens.as<int>(), d_residual.as<float>(), M);
                mtp_input_kernel<<<dim3(streams, M), 256, 0, stream>>>(
                    d_residual.as<float>(), d_mtp_h.as<float>(), d_mtp_enorm, d_mtp_hnorm, d_mtp_cat.as<float>(), width, streams, eps);
                if (M * streams <= kSmallBatch || M > kSmallBatch) {
                    launch_linear(cublas, mtp_eh_proj, d_mtp_cat.as<float>(), d_residual.as<float>(), M * streams,
                                  d_dequant_ws, d_dense_stage, stream, tile_ws(M * streams), cc_major, &d_small_q8, &d_small_ds);
                } else {
                    for (int m = 0; m < M; ++m) {
                        launch_linear(cublas, mtp_eh_proj, d_mtp_cat.as<float>() + size_t(m) * 2 * ch,
                                      d_residual.as<float>() + size_t(m) * ch, streams,
                                      d_dequant_ws, d_dense_stage, stream, tile_ws(M), cc_major, &d_small_q8, &d_small_ds);
                    }
                }
                GpuLayer& L = layers[n_layers];
                const bool was_verifying = verifying;
                verifying = false;
                run_mixer_read(L.attn_mixer, M);
                run_attention(L, M, 0, true);
                run_combine(L.id, M);
                run_mixer_read(L.ffn_mixer, M);
                doorbell_active_pass = !mtp_is_resident;
                run_moe(L, M, true);
                doorbell_active_pass = false;
                run_combine(L.id, M);
                flush_combine(M);
                verifying = was_verifying;
                if (M > 1) {
                    check_cuda(cudaMemcpyAsync(d_residual.ptr, d_residual.as<float>() + size_t(M - 1) * ch,
                                               size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "select last MTP residual");
                }
                // Always save chain residual (~32 KB D2D, <0.5 us) so one graph serves both single and chained steps.
                check_cuda(cudaMemcpyAsync(d_mtp_chain_h.ptr, d_residual.ptr,
                                           size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "save MTP graph chain residual");
                run_mixer_read(mtp_head, 1);
                active_draft_proxy->shortlist_candidates(d_hidden.as<float>(), stream);
                dispatch_quant(mtp_output.type, [&](auto tag) {
                    head_exact_candidates_kernel<decltype(tag)::value><<<(active_draft_proxy->k_cand + 3) / 4, dim3(32, 4), 0, stream>>>(
                        mtp_output.data, mtp_output.row_bytes, d_hidden.as<float>(), active_draft_proxy->d_cand_ids,
                        active_draft_proxy->d_aux, active_draft_proxy->k_cand, mtp_output.width, active_draft_proxy->d_cand_scores);
                });
                DraftPick* dp = d_draft_pick.as<DraftPick>();
                active_draft_proxy->argmax_candidates(&dp->id, stream, &dp->prob);
                check_cuda(cudaMemcpyAsync(h_draft_pick_pinned, d_draft_pick.ptr, sizeof(DraftPick), cudaMemcpyDeviceToHost, stream), "copy MTP graph draft pick");
                if (!mtp_is_resident) {
                    check_cuda(cudaMemcpyAsync(h_round_all_experts + size_t(n_layers) * kMaxMoePlanSlots,
                                               d_round_all_experts.as<int>() + size_t(n_layers) * kMaxMoePlanSlots,
                                               size_t(M * k_used) * sizeof(int), cudaMemcpyDeviceToHost, stream), "copy MTP routed experts");
                    doorbell_finish_kernel<<<1, 1, 0, stream>>>(d_doorbell, d_round_seq.as<uint32_t>());
                }
            }, true);
            if (mtp_is_resident) {
                check_cuda(cudaStreamSynchronize(stream), "sync resident MTP graph");
            } else {
                run_doorbell_loop_range(round_seq, M * k_used, n_layers, n_layers + 1);
            }
            return *h_draft_pick_pinned;
        }
        check_cuda(cudaMemcpyAsync(d_pos.ptr, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload MTP position");
        check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(M) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload MTP tokens");
        stage_token_embd(mtp_token_embd, tokens, M);
        d_pos_dirty = true;
        launch_embed_broadcast(mtp_token_embd, d_tokens.as<int>(), d_residual.as<float>(), M);
        mtp_input_kernel<<<dim3(streams, M), 256, 0, stream>>>(
            d_residual.as<float>(), d_mtp_h.as<float>(), d_mtp_enorm, d_mtp_hnorm, d_mtp_cat.as<float>(), width, streams, eps);
        if (M * streams <= kSmallBatch || M > kSmallBatch) {
            launch_linear(cublas, mtp_eh_proj, d_mtp_cat.as<float>(), d_residual.as<float>(), M * streams,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(M * streams), cc_major, &d_small_q8, &d_small_ds);
        } else {
            for (int m = 0; m < M; ++m) {
                launch_linear(cublas, mtp_eh_proj, d_mtp_cat.as<float>() + size_t(m) * 2 * ch,
                              d_residual.as<float>() + size_t(m) * ch, streams,
                              d_dequant_ws, d_dense_stage, stream, tile_ws(M), cc_major, &d_small_q8, &d_small_ds);
            }
        }

        GpuLayer& L = layers[n_layers];
        const bool was_verifying = verifying;
        verifying = false;   // Nothing the MTP block reads is ever undone by main-model verify.
        run_mixer_read(L.attn_mixer, M);
        run_attention(L, M, start_pos, false);
        run_combine(L.id, M);
        run_mixer_read(L.ffn_mixer, M);
        run_moe(L, M);
        run_combine(L.id, M);
        flush_combine(M);
        verifying = was_verifying;
        if (!want_draft) return {-1, 0.0f};

        if (M > 1) {
            check_cuda(cudaMemcpyAsync(d_residual.ptr, d_residual.as<float>() + size_t(M - 1) * ch,
                                       size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "select last MTP residual");
        }
        if (save_chain_h) {
            check_cuda(cudaMemcpyAsync(d_mtp_chain_h.ptr, d_residual.ptr,
                                       size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "save MTP chain residual");
        }
        run_mixer_read(mtp_head, 1);
        DraftPick pick{-1, 1.0f};
        if (active_draft_proxy && active_draft_proxy->ready() && mtp_output.on_gpu) {
            pick = run_head_proxy_pick(*active_draft_proxy, mtp_output, d_hidden.as<float>());
        } else {
            launch_linear(cublas, mtp_output, d_hidden.as<float>(), d_logits.as<float>(), 1, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            argmax_kernel<<<1, 1024, 0, stream>>>(d_logits.as<float>(), vocab, d_draft_id.as<int>());
            check_cuda(cudaMemcpyAsync(&pick.id, d_draft_id.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream), "copy draft");
            check_cuda(cudaStreamSynchronize(stream), "sync draft");
        }
        if (M >= 1 && M <= 4) mtp_warm_gen[M] = GpuBuf::generation + 1;
        return pick;
    }

    int run_mtp(const int* tokens, int M, int start_pos, bool want_draft, bool save_chain_h = false) {
        return run_mtp_pick(tokens, M, start_pos, want_draft, save_chain_h).id;
    }

    // Propose up to `count` (1..kMaxMtpSteps) speculative tokens after `token`, chaining the
    // MTP block's own residual for steps j >= 1 (gated by mtp_min_p) and restoring its pool_sum
    // afterwards so the next real backlog pass overwrites speculative positions cleanly.
    std::vector<int> draft_multi(int token, int count) {
        count = std::clamp(count, 1, kMaxMtpSteps);
        enter_decode_mode();
        ensure_kv_capacity(std::min(max_ctx, pos + count + 1));

        std::vector<int> tokens = mtp_backlog;
        tokens.push_back(token);
        mtp_backlog.clear();
        const int M = static_cast<int>(tokens.size());
        if (profile) {
            check_cuda(cudaStreamSynchronize(stream), "profile sync");
            stage_start = std::chrono::steady_clock::now();
        }

        const bool will_chain = (count > 1 && pos + 1 < max_ctx);
        std::vector<int> drafts;
        drafts.reserve(count);
        const DraftPick first = run_mtp_pick(tokens.data(), M, pos - (M - 1), true, will_chain);
        drafts.push_back(first.id);

        if (will_chain && first.id >= 0 && first.id < vocab && (mtp_min_p <= 0.0f || first.prob >= mtp_min_p)) {
            GpuLayer& L_mtp = layers[n_layers];
            if (L_mtp.pool_size > 0 && d_mtp_pool_sum_save.ptr) {
                check_cuda(cudaMemcpyAsync(d_mtp_pool_sum_save.ptr, L_mtp.d_pool_sum.ptr,
                                           L_mtp.d_pool_sum.bytes, cudaMemcpyDeviceToDevice, stream),
                           "save MTP pool_sum before chain");
            }
            const int ch = streams * width;
            int prev = first.id;
            for (int j = 1; j < count && pos + j < max_ctx; ++j) {
                check_cuda(cudaMemcpyAsync(d_mtp_h.ptr, d_mtp_chain_h.ptr,
                                           size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                           "load MTP chain residual");
                const bool more = (j + 1 < count && pos + j + 1 < max_ctx);
                const DraftPick nxt = run_mtp_pick(&prev, 1, pos + j, true, more);
                if (nxt.id < 0 || nxt.id >= vocab) break;
                if (mtp_min_p > 0.0f && nxt.prob < mtp_min_p) break;
                drafts.push_back(nxt.id);
                prev = nxt.id;
            }
            if (L_mtp.pool_size > 0 && d_mtp_pool_sum_save.ptr) {
                check_cuda(cudaMemcpyAsync(L_mtp.d_pool_sum.ptr, d_mtp_pool_sum_save.ptr,
                                           L_mtp.d_pool_sum.bytes, cudaMemcpyDeviceToDevice, stream),
                           "restore MTP pool_sum after chain");
            }
        }
        tick(kDraft, 1);
        return drafts;
    }

    // The single token the MTP head expects after `token`, which the main model has not read yet.
    int draft(int token) {
        auto ds = draft_multi(token, 1);
        return ds.empty() ? -1 : ds[0];
    }

    // Read `count` tokens (1..kSmallBatch) and return the logits after each. keep() must follow.
    Vec verify(const int* tokens, int count, CandidateRows* compact = nullptr) {
        if (count < 1 || count > kSmallBatch) throw std::invalid_argument("Qwen4 GPU: invalid verified token count");
        if (pos + count > max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
        for (int m = 0; m < count; ++m) {
            if (tokens[m] < 0 || tokens[m] >= vocab) throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");
        }
        enter_decode_mode();
        ensure_kv_capacity(pos + count);
        verifying = true;
        verify_from_batch = false;
        verify_start = pos;
        verify_count = count;
        verify_tokens.assign(tokens, tokens + count);
        const bool has_snaps = (count - 1 <= verify_snap_slots);
        const bool can_slab_verify = (count >= 2) && can_use_slab_verify_graph && has_snaps &&
                                     image_prompt.images.empty() && !ablate && !active_lora_generation && sequences.size() <= 1 &&
                                     (expert_lora_rank == 0) &&
                                     (cold_min == 0 && cold_cap == 0 && cold_mass <= 0.0f);
        const bool can_doorbell_verify = !can_slab_verify && (count >= 2) && can_use_cached_verify_graph && has_snaps &&
                                         image_prompt.images.empty() && !ablate && !active_lora_generation && sequences.size() <= 1 &&
                                         (expert_lora_rank == 0) &&
                                         (cold_min == 0 && cold_cap == 0 && cold_mass <= 0.0f);
        if (can_slab_verify) {
            const bool inline_top20 = (compact != nullptr) && (h_ranked_pinned != nullptr);
            if (inline_top20) {
                const size_t scratch = top20_scratch_bytes(kSmallBatch, vocab);
                top_keys[0].alloc(scratch);
                top_keys[1].alloc(scratch);
                ranked.alloc(size_t(kSmallBatch) * shortlist * sizeof(RankedLogit));
            }
            if (host_step_generation[count] == GpuBuf::generation + 1) {
                wait_adapt_pending();
                const size_t round_exp_bytes = size_t(n_layers) * kMaxMoePlanSlots * sizeof(int);
                check_cuda(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload verify pos");
                check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(count) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload verify tokens");
                stage_token_embd(token_embd, tokens, count);
                if (ple_on_host) gather_ple(count);
                auto emit_slab_body = [&]() {
                    slab_active_pass = true;
                    launch_verify_body_gpu(count);
                    slab_active_pass = false;
                    if (inline_top20) {
                        select_top20(d_logits.as<float>(), count, vocab, top_keys[0].as<uint64_t>(),
                                     top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
                        check_cuda(cudaMemcpyAsync(h_ranked_pinned, ranked.ptr, size_t(count) * shortlist * sizeof(RankedLogit),
                                                   cudaMemcpyDeviceToHost, stream), "copy slab graph top20");
                    }
                    check_cuda(cudaMemcpyAsync(h_round_all_experts, d_round_all_experts.ptr, round_exp_bytes,
                                               cudaMemcpyDeviceToHost, stream), "copy slab round routed experts");
                };
                launch_graph(slab_verify_graph[inline_top20][count], emit_slab_body, true);
                check_cuda(cudaStreamSynchronize(stream), "sync slab verify graph");
                adapt_vram_cache_after_round(count);
                pos += count;
                d_pos_dirty = true;
                verifying = false;
                if (inline_top20) {
                    compact->assign(count, {});
                    for (int row = 0; row < count; ++row) {
                        if (h_ranked_pinned[size_t(row) * shortlist].id < 0) continue;
                        for (int j = 0; j < std::min(vocab, shortlist); ++j) {
                            const auto entry = h_ranked_pinned[size_t(row) * shortlist + j];
                            if (entry.id < 0) break;
                            (*compact)[row].emplace_back(entry.score, entry.id);
                        }
                    }
                    return {};
                }
                return read_logits(count, compact);
            }
        }
        if (!can_slab_verify && !can_doorbell_verify && count >= 2 && can_use_verify_graph && has_snaps && image_prompt.images.empty() && graph_step_ready(count)) {
            check_cuda(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload verify pos");
            check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(count) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload verify tokens");
            stage_token_embd(token_embd, tokens, count);
            prepare_graph_step(count);
            launch_graph(verify_graph[ablate][count], [&] { launch_verify_body_gpu(count); });
            fetch_graph_status();
            Vec logits = read_logits(count, compact);
            if (graph_step_kept(count)) {
                pos += count;
                d_pos_dirty = true;
                verifying = false;
                return logits;
            }
        }
        if (can_doorbell_verify) {
            const bool inline_top20 = (compact != nullptr) && (h_ranked_pinned != nullptr);
            if (inline_top20) {
                const size_t scratch = top20_scratch_bytes(kSmallBatch, vocab);
                top_keys[0].alloc(scratch);
                top_keys[1].alloc(scratch);
                ranked.alloc(size_t(kSmallBatch) * shortlist * sizeof(RankedLogit));
            }
            if (host_step_generation[count] == GpuBuf::generation + 1) {
                ++doorbell_seq;
                if (doorbell_seq == 0 || doorbell_seq == kDoorbellError) doorbell_seq = 1;
                const uint32_t round_seq = doorbell_seq;
                const size_t round_exp_bytes = size_t(n_layers) * kMaxMoePlanSlots * sizeof(int);
                check_cuda(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload verify pos");
                check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(count) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload verify tokens");
                stage_token_embd(token_embd, tokens, count);
                if (ple_on_host) gather_ple(count);
                check_cuda(cudaMemcpyAsync(d_round_seq.ptr, &round_seq, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "upload round_seq");
                auto emit_doorbell_body = [&]() {
                    doorbell_active_pass = true;
                    launch_verify_body_gpu(count);
                    doorbell_active_pass = false;
                    if (inline_top20) {
                        select_top20(d_logits.as<float>(), count, vocab, top_keys[0].as<uint64_t>(),
                                     top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
                        check_cuda(cudaMemcpyAsync(h_ranked_pinned, ranked.ptr, size_t(count) * shortlist * sizeof(RankedLogit),
                                                   cudaMemcpyDeviceToHost, stream), "copy graph top20");
                    }
                    check_cuda(cudaMemcpyAsync(h_round_all_experts, d_round_all_experts.ptr, round_exp_bytes,
                                               cudaMemcpyDeviceToHost, stream), "copy round routed experts");
                    doorbell_finish_kernel<<<1, 1, 0, stream>>>(d_doorbell, d_round_seq.as<uint32_t>());
                };
                launch_graph(doorbell_verify_graph[inline_top20][count], emit_doorbell_body, true);
                run_doorbell_loop(round_seq, count * k_used);
                pos += count;
                d_pos_dirty = true;
                verifying = false;
                if (inline_top20) {
                    compact->assign(count, {});
                    for (int row = 0; row < count; ++row) {
                        if (h_ranked_pinned[size_t(row) * shortlist].id < 0) continue;
                        for (int j = 0; j < std::min(vocab, shortlist); ++j) {
                            const auto entry = h_ranked_pinned[size_t(row) * shortlist + j];
                            if (entry.id < 0) break;
                            (*compact)[row].emplace_back(entry.score, entry.id);
                        }
                    }
                    return {};
                }
                return read_logits(count, compact);
            }
        }
        if (count > 1 && !has_snaps) {
            d_verify_pre.alloc(prefix_state_bytes());
            copy_prefix(d_verify_pre, true);
        }
        Vec logits = run_chunk(tokens, count, true, compact);
        verifying = false;
        return logits;
    }

    // Keep the first `kept` tokens of the verified step and undo the rest.
    void keep(int kept) {
        if (kept < 1 || kept > verify_count) throw std::invalid_argument("Qwen4 GPU: invalid number of verified tokens");
        const int ch = streams * width;
        if (kept < verify_count) {
            if (verify_count - 1 <= verify_snap_slots) {
                const size_t snap = static_cast<size_t>(kept - 1);
                const int ssm_ch_rb = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
                for (GpuLayer& L : layers) {
                    if (L.is_recurrent) {
                        recurrent_deltanet_rollback_kernel<<<dim3(ssm_val_heads, (ssm_dim + 7) / 8), 256, 0, stream>>>(
                            L.d_ssm_verify_qkv.as<float>(), ssm_ch_rb,
                            L.d_ssm_verify_ba.as<float>(),
                            L.d_ssm_dt, L.d_ssm_a,
                            L.d_ssm_state_first.as<float>(),
                            L.d_ssm_state.as<float>(),
                            ssm_dim, ssm_key_heads, ssm_val_heads, kept);
                        if (L.d_conv_state_snaps.bytes) {
                            check_cuda(cudaMemcpyAsync(L.d_conv_state.ptr,
                                                       L.d_conv_state_snaps.as<uint8_t>() + snap * L.d_conv_state.bytes,
                                                       L.d_conv_state.bytes, cudaMemcpyDeviceToDevice, stream),
                                       "restore conv state");
                        }
                    } else if (L.pool_size > 0 && L.id < n_layers) {
                        check_cuda(cudaMemcpyAsync(L.d_pool_sum.ptr,
                                                   L.d_pool_sum_first.as<uint8_t>() + snap * L.d_pool_sum.bytes,
                                                   L.d_pool_sum.bytes, cudaMemcpyDeviceToDevice, stream),
                                   "restore pooled-key sum");
                    }
                    if (L.has_ple && L.d_ple_hist_snaps.bytes) {
                        check_cuda(cudaMemcpyAsync(L.d_ple_hist.ptr,
                                                   L.d_ple_hist_snaps.as<uint8_t>() + snap * L.d_ple_hist.bytes,
                                                   L.d_ple_hist.bytes, cudaMemcpyDeviceToDevice, stream),
                                   "restore PLE hist");
                    }
                }
                if (has_any_ple) {
                    check_cuda(cudaMemcpyAsync(d_ple_prev.ptr,
                                               d_ple_prev_first.as<uint8_t>() + snap * d_ple_prev.bytes,
                                               d_ple_prev.bytes, cudaMemcpyDeviceToDevice, stream),
                               "restore PLE window");
                }
                pos = verify_start + kept;
                d_pos_dirty = true;
            } else {
                // Exact state rollback for multi-token verify without snapshots.
                copy_prefix(d_verify_pre, false);
                pos = verify_start;
                d_pos_dirty = true;
                combine_pending = false;
                hidden_f16_valid = false;
                hidden_bf16_valid = false;
                hidden_q8_valid = false;
                run_chunk(verify_tokens.data(), kept, false, nullptr, true);
            }
        }
        if (has_dflash) {
            dflash_inject(verify_start, kept, verify_from_batch ? d_verify_df_taps.as<float>() : d_df_taps.as<float>());
        } else if (has_mtp) {
            // The MTP block still has to read the kept tokens after the first, then the next one.
            const void* res_src = verify_from_batch ? d_verify_residual.ptr : d_last_residual.ptr;
            check_cuda(cudaMemcpyAsync(d_mtp_h.ptr, res_src, size_t(kept) * ch * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "queue residual rows");
            mtp_backlog.assign(verify_tokens.begin() + 1, verify_tokens.begin() + kept);
        }
    }

    size_t shrinkable_pool_bytes() const {
        if (!elastic_enabled) return 0;
        size_t s = 0;
        for (const auto& P : cache.pools) {
            if (!P.pool.vmm) continue;
            const size_t min_b = P.pool.rounded_size(size_t(n_experts + P.bypass_rows) * P.row_bytes);
            if (P.pool.mapped > min_b) s += (P.pool.mapped - min_b);
        }
        return s;
    }

    int effective_prefill_window() const {
        if (cache.total_rows > 0 && !has_dflash && prefill_window > prefill_chunk) {
            int w = prefill_window;
            if (elastic_enabled && w > kDefaultPrefillWindow) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const size_t row_bytes_f = size_t(streams) * size_t(width) * sizeof(float);
                    const size_t min_free = std::min(vram_headroom / 2, size_t(256) << 20);
                    const size_t need_act = (alloc_scratch_M < prefill_chunk)
                        ? size_t(prefill_chunk) * (size_t(380) << 10) : 0;
                    const size_t need_other = need_act + size_t(prefill_chunk) * (size_t(520) << 10)
                        + (size_t(256) << 20) + min_free;
                    const size_t budget = free_b + d_win_res.bytes + shrinkable_pool_bytes();
                    while (w > kDefaultPrefillWindow) {
                        const size_t need_win = size_t(w) * row_bytes_f;
                        const size_t need_kv = kv_short_bytes(std::min(max_ctx, pos + w));
                        if (budget >= need_other + need_win + need_kv) break;
                        w = std::max(kDefaultPrefillWindow, w - prefill_chunk * 4);
                    }
                }
            }
            return w;
        }
        return prefill_chunk;
    }

    // Layer-major prefill window: runs each layer across W tokens in causal subchunks of
    // `prefill_chunk` so every layer's routed experts are uploaded to VRAM once per W tokens
    // instead of once per `prefill_chunk` tokens, while keeping scratch memory and arithmetic
    // shapes identical to `run_chunk`. The MTP block reads the window last, in the same subchunks.
    Vec run_window(const int* tokens, int W, bool need_logits, int checkpoint_at = -1, CandidateRows* compact = nullptr) {
        PleReadAhead ahead;
        PleReadAhead* reader = nullptr;
        if (W > kSmallBatch && prefill_chunk > kSmallBatch && ple_read_ahead && ple_rows.enabled() && !verifying) {
            ahead.end = W;
            ahead.chunk = prefill_chunk;
            ahead.read = [this, tokens](int begin, int end) {
                const auto ids = ple_prefetch.rows(tokens, begin, end);
                read_ple_file(ids.data(), ids.size(), ahead_stats, [](size_t, const uint8_t*) {});
            };
            ahead.start_next();
            reader = &ahead;
        }
        if (W <= prefill_chunk || cache.total_rows == 0 || has_dflash || verifying || prefill_window <= prefill_chunk) {
            Vec out;
            for (int off = 0; off < W; off += prefill_chunk) {
                if (checkpoint_at > 0 && off == checkpoint_at) save_prefix(PrefixPoint::ChunkBoundary);
                const int chunk = std::min(prefill_chunk, W - off);
                const bool is_last = (off + chunk == W);
                out = run_chunk(tokens + off, chunk, need_logits && is_last, is_last ? compact : nullptr, false, reader);
            }
            return out;
        }
        if (pos + W > max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
        for (int m = 0; m < W; ++m) {
            if (tokens[m] < 0 || tokens[m] >= vocab) throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");
        }
        enter_prefill_mode(W, prefill_chunk);
        ensure_kv_capacity(pos + W);
        ensure_lora_scratch(active_lora_binding, prefill_chunk);

        const int win_start = pos;
        const int ch = streams * width;
        const size_t row_bytes_f = size_t(ch) * sizeof(float);
        d_win_tokens.alloc(size_t(W) * sizeof(int));
        d_win_res.alloc(size_t(W) * row_bytes_f);
        check_cuda(cudaMemcpyAsync(d_win_tokens.ptr, tokens, size_t(W) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream), "upload window tokens");

        if (token_embd.on_gpu) {
            dispatch_quant(token_embd.type, [&](auto tag) {
                embed_broadcast_kernel<decltype(tag)::value><<<W, 256, 0, stream>>>(
                    token_embd.data, token_embd.row_bytes, d_win_tokens.as<int>(), d_win_res.as<float>(), width, streams, W);
            });
        } else {
            stage_token_embd(token_embd, tokens, W);
            launch_embed_broadcast(token_embd, d_win_tokens.as<int>(), d_win_res.as<float>(), W);
        }

        for (const ImageRows& image : image_prompt.images) {
            const int begin = std::max(win_start, image.first);
            const int end = std::min(win_start + W, image.first + image.count);
            if (begin >= end) continue;
            const size_t img_row_bytes = size_t(width) * sizeof(float);
            const float* src = image.values.data() + size_t(begin - image.first) * width;
            float* dst = d_win_res.as<float>() + size_t(begin - win_start) * ch;
            for (int st = 0; st < streams; ++st) {
                check_cuda(cudaMemcpy2DAsync(dst + st * width, streams * img_row_bytes, src, img_row_bytes,
                                             img_row_bytes, end - begin, cudaMemcpyHostToDevice, stream),
                           "upload window image embeddings");
            }
        }

        const int M = prefill_chunk;
        PrefixState* ckpt = nullptr;
        std::vector<size_t> layer_ckpt_off;
        if (checkpoint_at > 0 && checkpoint_at < W) {
            if (checkpoint_at % M != 0) {
                throw std::logic_error("Qwen4 GPU: in-window prefix checkpoint must align to prefill_chunk");
            }
            ckpt = &prefix_states[static_cast<int>(PrefixPoint::ChunkBoundary)];
            ckpt->position = -1;
            ckpt->data.alloc(prefix_state_bytes());
            // The order of prefix_buffers().
            layer_ckpt_off.resize(layers.size());
            size_t off = d_ple_prev.bytes + (has_mtp ? row_bytes_f : 0);
            for (size_t i = 0; i < layers.size(); ++i) {
                layer_ckpt_off[i] = off;
                for (GpuBuf* buf : {&layers[i].d_ple_hist, &layers[i].d_conv_state,
                                    &layers[i].d_ssm_state, &layers[i].d_pool_sum}) {
                    off += buf->bytes;
                }
            }
        }

        if (profile) {
            check_cuda(cudaStreamSynchronize(stream), "profile sync");
            stage_start = std::chrono::steady_clock::now();
            profiled_tokens[1] += W;
        }

        struct ScopedResAlias {
            GpuBuf& buf;
            void* orig_ptr;
            size_t orig_bytes;
            explicit ScopedResAlias(GpuBuf& b) : buf(b), orig_ptr(b.ptr), orig_bytes(b.bytes) {}
            void set(void* p, size_t n) { buf.ptr = p; buf.bytes = n; }
            ~ScopedResAlias() { buf.ptr = orig_ptr; buf.bytes = orig_bytes; }
        };
        struct ScopedPrefetchFlag {
            bool& flag;
            explicit ScopedPrefetchFlag(bool& f) : flag(f) {}
            ~ScopedPrefetchFlag() { flag = false; }
        };
        struct ScopedF16CacheFlag {
            bool& flag;
            WindowF16Cache& c;
            explicit ScopedF16CacheFlag(bool& f, WindowF16Cache& wc) : flag(f), c(wc) { flag = true; }
            ~ScopedF16CacheFlag() { flag = false; c.clear_keys(); }
        };
        ScopedF16CacheFlag f16_cache_guard(use_win_f16_cache, win_f16_cache);

        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            const bool layer_prefetched = prefetch_layer_experts_for_window(L, W);
            // Phase 1: PLE + Attention/Recurrent in causal subchunk order across the window.
            // Operates directly in-place on d_win_res (zero D2D copies), overlapped with layer i expert DMA.
            win_f16_cache.clear_keys();
            {
                ScopedResAlias res_alias(d_residual);
                for (int sub = 0; sub < W; sub += M) {
                    const int cnt = std::min(M, W - sub);
                    const int sub_pos = win_start + sub;
                    const size_t sub_bytes = size_t(cnt) * row_bytes_f;
                    float* win_slice = d_win_res.as<float>() + size_t(sub) * ch;
                    res_alias.set(win_slice, sub_bytes);
                    check_cuda(cudaMemcpyAsync(d_pos.ptr, &sub_pos, sizeof(int),
                                               cudaMemcpyHostToDevice, stream), "upload sub_pos");
                    if (L.has_ple) {
                        check_cuda(cudaMemcpyAsync(d_tokens.ptr, d_win_tokens.as<int>() + sub, size_t(cnt) * sizeof(int),
                                                   cudaMemcpyDeviceToDevice, stream), "load window ple tokens");
                        run_ple(L, cnt, reader);
                        tick(kPle, W);
                    }
                    run_mixer_read(L.attn_mixer, cnt);
                    tick(kMixer, W);
                    if (L.is_recurrent) { run_recurrent(L, cnt, sub_pos); tick(kRecurrent, W); }
                    else { run_attention(L, cnt, sub_pos, false); tick(kAttention, W); }
                    run_combine(L.id, cnt);
                    flush_combine(cnt);
                    tick(kCombine, W);
                    if (ckpt && sub + cnt == checkpoint_at) {
                        if (L.has_ple && d_ple_prev.bytes) {
                            check_cuda(cudaMemcpyAsync(ckpt->data.as<uint8_t>(), d_ple_prev.ptr, d_ple_prev.bytes,
                                                       cudaMemcpyDeviceToDevice, stream), "save window ple_prev");
                        }
                        size_t off = layer_ckpt_off[i];
                        for (GpuBuf* buf : {&L.d_ple_hist, &L.d_conv_state, &L.d_ssm_state, &L.d_pool_sum}) {
                            if (!buf->bytes) continue;
                            check_cuda(cudaMemcpyAsync(ckpt->data.as<uint8_t>() + off, buf->ptr, buf->bytes,
                                                       cudaMemcpyDeviceToDevice, stream), "save window layer prefix");
                            off += buf->bytes;
                        }
                    }
                }
            }
            if (layer_prefetched && !cache.missed.empty()) {
                check_cuda(cudaStreamWaitEvent(stream, upload_done_ev, 0), "wait window layer prefetch");
                tick(kExpertUpload, W);
            }
            // Phase 2: FFN/MoE across the window while layer i's experts stay hot in VRAM.
            win_f16_cache.clear_keys();
            ScopedPrefetchFlag pf_guard(window_layer_prefetched);
            window_layer_prefetched = layer_prefetched;
            const int bm_max = []() {
                const char* v = std::getenv("TINTERO_QWEN4_WIN_MOE_BM");
                return (v && *v) ? std::clamp(std::atoi(v), 1024, 16384) : 4096;
            }();
            // Only batch full chunk multiples when M >= 32 (where single-chunk MoE already uses MMA)
            // so partial tails match cold/checkpoint-resumed kernel selection bit-for-bit.
            const int w_full = (W / M) * M;
            const int bm_step = std::min(w_full, std::max(M, (bm_max / M) * M));
            int sub_rem = 0;
            if ((layer_prefetched || !L.slot_of()) && M >= 32 && w_full >= 2 * M && bm_step >= 2 * M) {
                for (int bm_off = 0; bm_off < w_full; bm_off += bm_step) {
                    const int bm = std::min(bm_step, w_full - bm_off);
                    if (!run_moe_window_batched(L, d_win_res.as<float>(), bm_off, bm, M)) {
                        sub_rem = bm_off;
                        break;
                    }
                    sub_rem = bm_off + bm;
                }
            }
            if (sub_rem < W) {
                ScopedResAlias res_alias(d_residual);
                for (int sub = sub_rem; sub < W; sub += M) {
                    const int cnt = std::min(M, W - sub);
                    const size_t sub_bytes = size_t(cnt) * row_bytes_f;
                    res_alias.set(d_win_res.as<float>() + size_t(sub) * ch, sub_bytes);
                    run_mixer_read(L.ffn_mixer, cnt);
                    tick(kMixer, W);
                    run_moe(L, cnt);
                    tick(kMoe, W);
                    run_combine(L.id, cnt);
                    flush_combine(cnt);
                    tick(kCombine, W);
                }
            }
            if (layer_prefetched) {
                check_cuda(cudaEventRecord(moe_done_ev, stream), "record window moe_done");
                moe_done_recorded = true;
            }
        }

        pos += W;
        d_pos_dirty = true;
        Vec out_logits;
        if (need_logits) {
            check_cuda(cudaMemcpyAsync(d_residual.ptr, d_win_res.as<float>() + size_t(W - 1) * ch,
                                       row_bytes_f, cudaMemcpyDeviceToDevice, stream), "select window last residual");
            run_mixer_read(head_mixer, 1);
            if (compact && decode_proxy.ready() && output_w.on_gpu) {
                run_head_proxy_top20(decode_proxy, output_w, d_hidden.as<float>(), compact);
            } else {
                launch_linear(cublas, output_w, d_hidden.as<float>(), d_logits.as<float>(), 1, d_dequant_ws, d_dense_stage, stream, tile_ws(1));
                out_logits = read_logits(1, compact);
            }
            tick(kHead, W);
        }

        if (has_mtp && image_prompt.images.empty()) {
            // The MTP block reads each token with the last-layer residual of the token before it.
            // Row 0 of d_mtp_h holds the one the previous pass ended on.
            GpuLayer& L = layers[n_layers];
            for (int sub = 0; sub < W; sub += M) {
                const int cnt = std::min(M, W - sub);
                const float* rows = d_win_res.as<float>() + size_t(sub) * ch;
                if (cnt > 1) {
                    check_cuda(cudaMemcpyAsync(d_mtp_h.as<float>() + ch, rows, size_t(cnt - 1) * row_bytes_f,
                                               cudaMemcpyDeviceToDevice, stream), "shift window residual rows");
                }
                run_mtp(tokens + sub, cnt, win_start + sub, false);
                check_cuda(cudaMemcpyAsync(d_mtp_h.ptr, rows + size_t(cnt - 1) * ch, row_bytes_f,
                                           cudaMemcpyDeviceToDevice, stream), "keep window last residual");
                if (ckpt && sub + cnt == checkpoint_at) {
                    check_cuda(cudaMemcpyAsync(ckpt->data.as<uint8_t>() + d_ple_prev.bytes, d_mtp_h.ptr, row_bytes_f,
                                               cudaMemcpyDeviceToDevice, stream), "save window MTP residual");
                    size_t off = layer_ckpt_off[n_layers];
                    for (GpuBuf* buf : {&L.d_ple_hist, &L.d_conv_state, &L.d_ssm_state, &L.d_pool_sum}) {
                        if (!buf->bytes) continue;
                        check_cuda(cudaMemcpyAsync(ckpt->data.as<uint8_t>() + off, buf->ptr, buf->bytes,
                                                   cudaMemcpyDeviceToDevice, stream), "save window MTP prefix");
                        off += buf->bytes;
                    }
                }
                tick(kDraft, W);
            }
        }
        if (host_store.active) host_store.maybe_start_bg_warm();
        if (ckpt) ckpt->position = win_start + checkpoint_at;
        return out_logits;
    }

    Vec prefill(const std::vector<int>& tokens, bool need_logits) {
        if (tokens.empty()) return {};
        const int total = static_cast<int>(tokens.size());
        const int step_w = effective_prefill_window();
        Vec out;
        for (int off = 0; off < total; off += step_w) {
            const int w = std::min(step_w, total - off);
            const bool is_last = (off + w == total);
            out = run_window(tokens.data() + off, w, need_logits && is_last);
        }
        return out;
    }
};

GpuModel::GpuModel(Weights& weights, int max_context, bool enable_mtp)
    : impl_(std::make_unique<Impl>(weights, max_context, enable_mtp)) {}
int GpuModel::configure_slots(int requested) { return impl_->configure_slots(requested); }
void GpuModel::select_slot(int slot) { impl_->select_slot(slot); }
void GpuModel::decode_batch(const std::vector<DecodeRow>& rows) { impl_->decode_batch(rows); }
void GpuModel::verify_batch(const std::vector<VerifyRow>& rows) { impl_->verify_batch(rows); }
size_t GpuModel::parked_prefix_bytes() const { return impl_->parked_prefix_bytes(); }
std::vector<uint8_t> GpuModel::park_prefix() { return impl_->park_prefix(); }
void GpuModel::unpark_prefix(const std::vector<uint8_t>& data) { impl_->unpark_prefix(data); }
void GpuModel::forget_prefix() { impl_->forget_prefix(); }
GpuModel::~GpuModel() = default;
void GpuModel::reset() { impl_->reset(); }
bool GpuModel::supports_ablate() const { return impl_->d_ablate_directions.ptr != nullptr; }
void GpuModel::set_ablate(bool enabled) { impl_->set_ablate(enabled); }
size_t GpuModel::save_prefix(PrefixPoint point) { return impl_->save_prefix(point); }
int GpuModel::restore_prefix(PrefixPoint point) { return impl_->restore_prefix(point); }
size_t GpuModel::snapshot_bytes(int boundary) { return impl_->snapshot_bytes(boundary); }
GpuModel::PrefixSnapshot GpuModel::snapshot_prefix(int boundary) { return impl_->snapshot_prefix(boundary); }
void GpuModel::import_prefix(const PrefixSnapshot& snapshot) { impl_->import_prefix(snapshot); }
void GpuModel::load_lora(uint64_t generation, const std::string& spec) { impl_->load_lora(generation, spec); }
void GpuModel::select_lora(uint64_t generation) { impl_->select_lora(generation); }
void GpuModel::unload_lora(uint64_t generation) { impl_->unload_lora(generation); }
bool GpuModel::supports_images() const {
    const auto& m = *impl_;
    return m.width == 2048 && m.rope_pairs == 32 &&
           m.weights.has("qwen4exp.rope.dimension_sections") &&
           m.weights.integers("qwen4exp.rope.dimension_sections") == std::vector<int64_t>{11, 11, 10, 0} &&
           m.weights.has("qwen4exp.ple.image_token_id") && m.weights.integer("qwen4exp.ple.image_token_id") == 248056;
}
void GpuModel::set_image_prompt(VisionPrompt prompt) {
    auto& m = *impl_;
    if (!supports_images())
        throw std::invalid_argument("Qwen4 images require the 35B-A3B layout");
    // The rows and coordinates cover the whole prompt. A model restored from a prefix
    // checkpoint reads only those from its position on.
    if (prompt.positions.size() < static_cast<size_t>(m.pos))
        throw std::invalid_argument("Qwen4 image plan is shorter than the restored prefix");
    m.image_prompt = std::move(prompt);
    const auto& positions = m.image_prompt.positions;
    const size_t bytes = positions.size() * sizeof(positions.front());
    m.d_image_positions.alloc(bytes);
    check_cuda(cudaMemcpyAsync(m.d_image_positions.ptr, positions.data(), bytes,
                               cudaMemcpyHostToDevice, m.stream), "upload rotary positions");
}
Vec GpuModel::step(int token, bool logits, CandidateRows* compact) {
    if (logits && impl_->can_use_graph && !impl_->has_mtp && !impl_->has_dflash && impl_->image_prompt.images.empty()) {
        return impl_->step_decode(token, compact);
    }
    return impl_->run_chunk(&token, 1, logits, compact);
}
Vec GpuModel::prefill_chunk(const int* tokens, int count, bool logits, int checkpoint_at, CandidateRows* compact) {
    if (count <= 0) return {};
    if (count == 1 && logits && impl_->can_use_graph && !impl_->has_mtp && !impl_->has_dflash && impl_->image_prompt.images.empty()) {
        return impl_->step_decode(tokens[0], compact);
    }
    const int step_w = impl_->effective_prefill_window();
    Vec out;
    for (int off = 0; off < count; off += step_w) {
        const int w = std::min(step_w, count - off);
        const bool is_last = (off + w == count);
        int local_ckpt = -1;
        if (checkpoint_at >= 0) {
            if (checkpoint_at == off && off > 0) impl_->save_prefix(PrefixPoint::ChunkBoundary);
            else if (checkpoint_at > off && checkpoint_at < off + w) local_ckpt = checkpoint_at - off;
        }
        out = impl_->run_window(tokens + off, w, logits && is_last, local_ckpt, is_last ? compact : nullptr);
    }
    return out;
}
Vec GpuModel::prefill(const std::vector<int>& tokens, bool logits) { return impl_->prefill(tokens, logits); }
bool GpuModel::has_draft() const { return impl_->has_mtp || impl_->has_dflash; }
bool GpuModel::has_dflash() const { return impl_->has_dflash; }
int GpuModel::draft_max_tokens() const {
    return impl_->has_dflash ? impl_->df_max_n : (impl_->has_mtp ? impl_->mtp_steps : 0);
}
int GpuModel::draft_steps() const { return impl_->has_mtp ? impl_->mtp_steps : 0; }
int GpuModel::draft(int token) { return impl_->draft(token); }
std::vector<int> GpuModel::draft_multi(int token, int count) { return impl_->draft_multi(token, count); }
DraftBatch GpuModel::draft_block(int token, int max_draft, double temperature, const double* uniforms) {
    return impl_->draft_block(token, max_draft, temperature, uniforms);
}
Vec GpuModel::verify(const int* tokens, int count, CandidateRows* compact) { return impl_->verify(tokens, count, compact); }
void GpuModel::keep(int kept) { impl_->keep(kept); }
int GpuModel::max_context() const { return impl_->max_ctx; }
int GpuModel::position() const { return impl_->pos; }
int GpuModel::prefill_chunk_size() const { return impl_->prefill_chunk; }
int GpuModel::prefill_window_size() const { return impl_->effective_prefill_window(); }

} // namespace qwen4
