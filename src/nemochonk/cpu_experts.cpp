// Clean-room MIT host CPU expert evaluation for NemoChonk Nano.
// Portable AVX2 + FMA + F16C baseline with optional AVX-512 fast path (runtime CPUID dispatch)
// and scalar fallback. Supports MXFP4 (39), Q2_K (10), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18).

#include "cpu_experts.hpp"
#include "mxfp4.cuh"
#include "../ik2/ik2_iq_tables.h"
#include "../qwen4/iq_lowbit_tables.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__) && (defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__)))
#define NEMO_CPU_AVX2 1
#include <immintrin.h>
#else
#define NEMO_CPU_AVX2 0
#endif

#if NEMO_CPU_AVX2 && (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define NEMO_CPU_AVX512_ATTR 1
#else
#define NEMO_CPU_AVX512_ATTR 0
#endif

#if defined(__linux__)
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <set>
#endif

namespace nemo::cpu {
namespace {

enum : uint32_t {
    T_Q2_K = 10,
    T_IQ2_XXS = 16,
    T_IQ2_XS = 17,
    T_IQ3_XXS = 18,
    T_MXFP4 = 39,
};

alignas(64) constexpr uint64_t kIQ2XXSGrid[256] = {Q4_IQ2XXS_GRID};
alignas(64) constexpr uint64_t kIQ2XSGrid[512] = {Q4_IQ2XS_GRID};
alignas(64) constexpr uint32_t kIQ3XXSGrid[256] = {IK2_IQ3XXS_GRID};

inline void cpu_pause() {
#if NEMO_CPU_AVX2
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ volatile("yield");
#else
    std::this_thread::yield();
#endif
}

inline float fp16_to_fp32_scalar(uint16_t h) {
#if NEMO_CPU_AVX2
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline float half_at(const uint8_t* p) {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return fp16_to_fp32_scalar(h);
}

inline uint32_t u16_at(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

inline int block_elems(uint32_t type) {
    return type == T_MXFP4 ? 32 : 256;
}

inline int block_bytes(uint32_t type) {
    switch (type) {
        case T_Q2_K: return 84;
        case T_IQ2_XXS: return 66;
        case T_IQ2_XS: return 74;
        case T_IQ3_XXS: return 98;
        case T_MXFP4: return 17;
        default: return 0;
    }
}

// Persistent worker thread pool that spins briefly between layer calls so consecutive layers
// incur sub-microsecond wakeup latency instead of OS futex sleep overhead.
static std::vector<int> physical_core_cpus() {
    std::vector<int> out;
#if defined(__linux__)
    const int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    std::set<std::pair<int, int>> seen;
    for (int cpu = 0; cpu < ncpu; ++cpu) {
        int pkg = 0, core = cpu;
        std::ifstream fpkg("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
        std::ifstream fcore("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
        if (fpkg >> pkg && fcore >> core) {
            if (seen.insert({pkg, core}).second) out.push_back(cpu);
        }
    }
    if (out.empty()) {
        for (int cpu = 0; cpu < ncpu; ++cpu) out.push_back(cpu);
    }
#endif
    return out;
}

static void pin_current_thread(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

static bool cpu_pin_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("TINTERO_NEMOCHONK_CPU_PIN");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

class SpinPool {
public:
    SpinPool() : phys_cpus_(physical_core_cpus()) {}

    ~SpinPool() {
        stop_.store(true, std::memory_order_release);
        wake_.fetch_add(1, std::memory_order_acq_rel);
        wake_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void resize(int threads) {
        std::lock_guard<std::mutex> lk(run_mu_);
        const int base = (static_cast<size_t>(threads) < phys_cpus_.size()) ? 1 : 0;
        if (cpu_pin_enabled() && !caller_pinned_ && static_cast<size_t>(base) < phys_cpus_.size()) {
            pin_current_thread(phys_cpus_[base]);
            caller_pinned_ = true;
        }
        const int want = std::max(0, threads - 1);
        if (static_cast<int>(workers_.size()) >= want) return;
        for (int i = static_cast<int>(workers_.size()); i < want; ++i) {
            const int pin_cpu = (cpu_pin_enabled() && static_cast<size_t>(base + i + 1) < phys_cpus_.size())
                ? phys_cpus_[base + i + 1]
                : -1;
            workers_.emplace_back([this, pin_cpu] {
                if (pin_cpu >= 0) pin_current_thread(pin_cpu);
                loop();
            });
        }
    }

    void set_spin_us(int us) { spin_us_.store(us, std::memory_order_relaxed); }

    template <class F>
    void run(int n, F&& f) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> lk(run_mu_);
        if (workers_.empty() || n == 1) {
            for (int i = 0; i < n; ++i) f(i);
            return;
        }
        struct Thunk {
            static void call(void* ctx, int i) { (*static_cast<F*>(ctx))(i); }
        };
        fn_ = &Thunk::call;
        ctx_ = &f;
        finished_.store(0, std::memory_order_relaxed);
        const uint64_t gen = (ticket_.load(std::memory_order_relaxed) >> 40) + 1;
        ticket_.store((gen << 40) | (static_cast<uint64_t>(n) << 20), std::memory_order_release);
        wake_.fetch_add(1, std::memory_order_release);
        if (sleepers_.load(std::memory_order_acquire) > 0) wake_.notify_all();
        work();
        while (finished_.load(std::memory_order_acquire) < n) cpu_pause();
    }

private:
    bool work() {
        bool did = false;
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            const uint32_t next = static_cast<uint32_t>(t & 0xFFFFFu);
            const uint32_t count = static_cast<uint32_t>((t >> 20) & 0xFFFFFu);
            if (next >= count) return did;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            fn_(ctx_, static_cast<int>(next));
            finished_.fetch_add(1, std::memory_order_release);
            did = true;
        }
    }

    void loop() {
        auto idle_since = std::chrono::steady_clock::now();
        unsigned spins = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            if (work()) {
                idle_since = std::chrono::steady_clock::now();
                spins = 0;
                continue;
            }
            cpu_pause();
            if ((++spins & 255u) != 0) continue;
            const auto elapsed = std::chrono::steady_clock::now() - idle_since;
            if (elapsed < std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed))) continue;
            const uint32_t w = wake_.load(std::memory_order_acquire);
            sleepers_.fetch_add(1, std::memory_order_acq_rel);
            const uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t & 0xFFFFFu) >= ((t >> 20) & 0xFFFFFu) && !stop_.load(std::memory_order_acquire)) {
                wake_.wait(w);
            }
            sleepers_.fetch_sub(1, std::memory_order_acq_rel);
            idle_since = std::chrono::steady_clock::now();
        }
    }

    std::vector<int> phys_cpus_;
    bool caller_pinned_ = false;
    std::mutex run_mu_;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int> finished_{0};
    std::atomic<uint32_t> wake_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    void (*fn_)(void*, int) = nullptr;
    void* ctx_ = nullptr;
    std::atomic<int> spin_us_{2000};
};

SpinPool& pool() {
    static SpinPool p;
    return p;
}

int pick_threads(int requested) {
    if (requested > 0) return std::clamp(requested, 1, 64);
    const char* env = std::getenv("TINTERO_NEMOCHONK_CPU_THREADS");
    if (env && *env) {
        const int v = std::atoi(env);
        if (v > 0) return std::clamp(v, 1, 64);
    }
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int phys = (hw >= 8) ? (hw / 2) : hw;
    return std::clamp(phys >= 4 ? (phys - 1) : phys, 1, 16);
}

struct alignas(32) Q8Block {
    int8_t q[32];
    float d;
    float s0;
    float s1;
    int32_t qsum;
};

// Portable scalar Q8_1 quantization (used on non-AVX2 hosts).
void quantize_q8_1_scalar(const float* x, int K, Q8Block* out) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + i * 32;
        float amax = 0.0f, s0 = 0.0f, s1 = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s0 += xp[j];
            amax = std::max(amax, std::fabs(xp[j]));
        }
        for (int j = 16; j < 32; ++j) {
            s1 += xp[j];
            amax = std::max(amax, std::fabs(xp[j]));
        }
        out[i].d = amax / 127.0f;
        out[i].s0 = s0;
        out[i].s1 = s1;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qsum = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>(std::nearbyint(xp[j] * inv));
            const int8_t qs = static_cast<int8_t>(std::clamp(q, -127, 127));
            out[i].q[j] = qs;
            qsum += qs;
        }
        out[i].qsum = qsum;
    }
}

void matvec_rows_fp32_scalar(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                             const float* const* x, int nt, float* const* y) {
    std::vector<float> tmp(static_cast<size_t>(K));
    for (int r = r0; r < r1; ++r) {
        dequant_row_scalar(type, w + static_cast<size_t>(r) * rb, K, tmp.data());
        for (int t = 0; t < nt; ++t) {
            const float* xp = x[t];
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(tmp[k]) * static_cast<double>(xp[k]);
            y[t][r] = static_cast<float>(acc);
        }
    }
}

void matvec_rows_q8_scalar(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                           const Q8Block* const* xq, int nt, float* const* y) {
    std::vector<float> tmp(static_cast<size_t>(K));
    for (int r = r0; r < r1; ++r) {
        dequant_row_scalar(type, w + static_cast<size_t>(r) * rb, K, tmp.data());
        for (int t = 0; t < nt; ++t) {
            float acc = 0.0f;
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const Q8Block& qb = xq[t][b];
                if (qb.d == 0.0f) continue;
                float bsum = 0.0f;
                for (int j = 0; j < 32; ++j) bsum += tmp[b * 32 + j] * static_cast<float>(qb.q[j]);
                acc = std::fmaf(qb.d, bsum, acc);
            }
            y[t][r] = acc;
        }
    }
}

#if NEMO_CPU_AVX2

inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline __m256 bytes8_to_ps(__m128i b) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
}

inline __m256i dot32_u8_s8(__m256i wu, __m256i xs) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xs), _mm256_set1_epi16(1));
}

inline void quantize_q8_1_avx2(const float* x, int K, Q8Block* out) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + i * 32;
        const __m256 v0 = _mm256_loadu_ps(xp);
        const __m256 v1 = _mm256_loadu_ps(xp + 8);
        const __m256 v2 = _mm256_loadu_ps(xp + 16);
        const __m256 v3 = _mm256_loadu_ps(xp + 24);
        out[i].s0 = hsum256(_mm256_add_ps(v0, v1));
        out[i].s1 = hsum256(_mm256_add_ps(v2, v3));
        const __m256 am = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
            _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
        __m128 am128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        am128 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
        am128 = _mm_max_ss(am128, _mm_movehdup_ps(am128));
        const float maxv = _mm_cvtss_f32(am128);
        out[i].d = maxv / 127.0f;
        const __m256 vid = _mm256_set1_ps(maxv > 0.0f ? (127.0f / maxv) : 0.0f);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m128i b01 = _mm_packs_epi16(
            _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1)),
            _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1)));
        const __m128i b23 = _mm_packs_epi16(
            _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1)),
            _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1)));
        const __m256i qvec = _mm256_set_m128i(b23, b01);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out[i].q), qvec);
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), qvec);
        const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(1, 0, 3, 2)));
        out[i].qsum = _mm_cvtsi128_si32(s32);
    }
}

inline __m256i expand_sign_bits32(uint32_t s32) {
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bits = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(s32)), shuf);
    const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bits), bits);
    return _mm256_or_si256(neg, _mm256_set1_epi8(1));
}

inline __m256i load_iq2xxs_mag_sgn(const uint8_t* blk, int ib32, float d, float& db, __m256i& sgn) {
    const uint8_t* q = blk + 2 + 8 * ib32;
    uint32_t aux = 0;
    std::memcpy(&aux, q + 4, 4);
    db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    uint32_t s32 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t s8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
        s32 |= s8 << (8 * l);
    }
    sgn = expand_sign_bits32(s32);
    return _mm256_setr_epi64x(
        static_cast<long long>(kIQ2XXSGrid[q[0]]), static_cast<long long>(kIQ2XXSGrid[q[1]]),
        static_cast<long long>(kIQ2XXSGrid[q[2]]), static_cast<long long>(kIQ2XXSGrid[q[3]]));
}

inline __m256i load_iq2xs_mag_sgn(const uint8_t* blk, int ib32, float d, float& a0, float& a1, __m256i& sgn) {
    const uint8_t scb = blk[66 + ib32];
    a0 = d * (0.5f + static_cast<float>(scb & 15u)) * 0.25f;
    a1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
    uint64_t g[4];
    uint32_t s32 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = u16_at(blk + 2 + 8 * ib32 + 2 * l);
        g[l] = kIQ2XSGrid[q & 511u];
        const uint32_t s7 = q >> 9;
        const uint32_t s8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
        s32 |= s8 << (8 * l);
    }
    sgn = expand_sign_bits32(s32);
    return _mm256_setr_epi64x(
        static_cast<long long>(g[0]), static_cast<long long>(g[1]),
        static_cast<long long>(g[2]), static_cast<long long>(g[3]));
}

inline __m256i load_iq3xxs_mag_sgn(const uint8_t* blk, int ib32, float d, float& db, __m256i& sgn) {
    uint32_t aux = 0;
    std::memcpy(&aux, blk + 66 + 4 * ib32, 4);
    db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    const uint8_t* gp = blk + 2 + 8 * ib32;
    const __m128i lo = _mm_setr_epi32(
        static_cast<int>(kIQ3XXSGrid[gp[0]]), static_cast<int>(kIQ3XXSGrid[gp[1]]),
        static_cast<int>(kIQ3XXSGrid[gp[2]]), static_cast<int>(kIQ3XXSGrid[gp[3]]));
    const __m128i hi = _mm_setr_epi32(
        static_cast<int>(kIQ3XXSGrid[gp[4]]), static_cast<int>(kIQ3XXSGrid[gp[5]]),
        static_cast<int>(kIQ3XXSGrid[gp[6]]), static_cast<int>(kIQ3XXSGrid[gp[7]]));
    uint32_t s32 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t s8 = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
        s32 |= s8 << (8 * l);
    }
    sgn = expand_sign_bits32(s32);
    return _mm256_set_m128i(hi, lo);
}

// High-precision FP32-activation AVX2 matvec for MXFP4.
void matvec_rows_mxfp4_fp32_avx2(const uint8_t* w, size_t rb, int K, int r0, int r1,
                                 const float* const* x, int nt, float* const* y) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mxfp4::kValues));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const int nb = K / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        __m256 acc[kMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 17;
            const __m256 vd = _mm256_set1_ps(mxfp4::e8m0_to_fp32_half(blk[0]));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4));
            const __m256 q0 = bytes8_to_ps(lo);
            const __m256 q1 = bytes8_to_ps(_mm_srli_si128(lo, 8));
            const __m256 q2 = bytes8_to_ps(hi);
            const __m256 q3 = bytes8_to_ps(_mm_srli_si128(hi, 8));
            const int k0 = b * 32;
            for (int t = 0; t < nt; ++t) {
                const float* xp = x[t] + k0;
                __m256 s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
                s0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp + 8), s0);
                __m256 s1 = _mm256_mul_ps(q2, _mm256_loadu_ps(xp + 16));
                s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp + 24), s1);
                acc[t] = _mm256_fmadd_ps(vd, _mm256_add_ps(s0, s1), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = hsum256(acc[t]);
    }
}

// AVX2 Q8_1-activation matvec for MXFP4 using shifted unsigned LUT [0..24] + maddubs.
template <int NT_STATIC>
void matvec_rows_mxfp4_q8_avx2_t(const uint8_t* w, size_t rb, int K, int r0, int r1,
                                 const Q8Block* const* xq, int nt_dyn, float* const* y) {
    const int nt = (NT_STATIC > 0) ? NT_STATIC : nt_dyn;
    constexpr int kCap = (NT_STATIC > 0) ? NT_STATIC : kMaxTokens;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mxfp4::kValuesU8Bias12));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const int nb = K / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        __m256 acc[kCap];
        float off[kCap];
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_setzero_ps();
            off[t] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            if constexpr (NT_STATIC == 1) {
                if (xq[0][b].d == 0.0f) continue;
            }
            const uint8_t* blk = row + static_cast<size_t>(b) * 17;
            const float dw = mxfp4::e8m0_to_fp32_half(blk[0]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4));
            const __m256i wu = _mm256_set_m128i(hi, lo);
            for (int t = 0; t < nt; ++t) {
                const Q8Block& qb = xq[t][b];
                if (qb.d == 0.0f) continue;
                const __m256i p = dot32_u8_s8(wu, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)));
                const float s = dw * qb.d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(p), acc[t]);
                off[t] = std::fmaf(12.0f * s, static_cast<float>(qb.qsum), off[t]);
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = hsum256(acc[t]) - off[t];
    }
}

#if NEMO_CPU_AVX512_ATTR
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
// Optional AVX-512F + AVX-512BW + AVX-512VL fast path for MXFP4: decodes 64 weights (2 blocks)
// in one vpshufb + vpmaddubsw + vpmaddwd pipeline. Dispatched only when has_avx512() is true.
template <int NT_STATIC>
__attribute__((target("avx512f,avx512bw,avx512vl")))
void matvec_rows_mxfp4_q8_avx512_t(const uint8_t* w, size_t rb, int K, int r0, int r1,
                                   const Q8Block* const* xq, int nt_dyn, float* const* y) {
    const int nt = (NT_STATIC > 0) ? NT_STATIC : nt_dyn;
    constexpr int kCap = (NT_STATIC > 0) ? NT_STATIC : kMaxTokens;
    alignas(64) uint8_t lut64[64];
    for (int lane = 0; lane < 4; ++lane) {
        std::memcpy(lut64 + lane * 16, mxfp4::kValuesU8Bias12, 16);
    }
    const __m512i lut512 = _mm512_load_si512(reinterpret_cast<const void*>(lut64));
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const int nb = K / 32;
    const int pairs = nb / 2;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        __m512 acc[kCap];
        float off[kCap];
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm512_setzero_ps();
            off[t] = 0.0f;
        }
        for (int p = 0; p < pairs; ++p) {
            const int b0 = 2 * p;
            const int b1 = b0 + 1;
            if constexpr (NT_STATIC == 1) {
                if (xq[0][b0].d == 0.0f && xq[0][b1].d == 0.0f) continue;
            }
            const uint8_t* blk0 = row + static_cast<size_t>(b0) * 17;
            const uint8_t* blk1 = blk0 + 17;
            const float d0 = mxfp4::e8m0_to_fp32_half(blk0[0]);
            const float d1 = mxfp4::e8m0_to_fp32_half(blk1[0]);
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
            const __m256i raw256 = _mm256_set_m128i(raw1, raw0);
            const __m256i n_lo = _mm256_and_si256(raw256, mask4);
            const __m256i n_hi = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), mask4);
            const __m256i q0_idx = _mm256_permute2x128_si256(n_lo, n_hi, 0x20);
            const __m256i q1_idx = _mm256_permute2x128_si256(n_lo, n_hi, 0x31);
            const __m512i idx512 = _mm512_inserti64x4(_mm512_castsi256_si512(q0_idx), q1_idx, 1);
            const __m512i wu512 = _mm512_shuffle_epi8(lut512, idx512);
            for (int t = 0; t < nt; ++t) {
                const Q8Block& qb0 = xq[t][b0];
                const Q8Block& qb1 = xq[t][b1];
                if (qb0.d == 0.0f && qb1.d == 0.0f) continue;
                const __m256i qx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qb0.q));
                const __m256i qx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qb1.q));
                const __m512i qx512 = _mm512_inserti64x4(_mm512_castsi256_si512(qx0), qx1, 1);
                const __m512i prod = _mm512_madd_epi16(_mm512_maddubs_epi16(wu512, qx512), ones16);
                const float s0 = d0 * qb0.d;
                const float s1 = d1 * qb1.d;
                const __m512 sc = _mm512_castsi512_ps(_mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_castps_si256(_mm256_set1_ps(s0))),
                    _mm256_castps_si256(_mm256_set1_ps(s1)), 1));
                acc[t] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(prod), acc[t]);
                off[t] = std::fmaf(12.0f * s1, static_cast<float>(qb1.qsum),
                                   std::fmaf(12.0f * s0, static_cast<float>(qb0.qsum), off[t]));
            }
        }
        // Handle odd trailing block if K is a multiple of 32 but not 64.
        if (nb & 1) {
            const int b = nb - 1;
            const uint8_t* blk = row + static_cast<size_t>(b) * 17;
            const float dw = mxfp4::e8m0_to_fp32_half(blk[0]);
            const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mxfp4::kValuesU8Bias12));
            const __m128i m4 = _mm_set1_epi8(0x0F);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
            const __m256i wu = _mm256_set_m128i(
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), m4)),
                _mm_shuffle_epi8(lut128, _mm_and_si128(raw, m4)));
            for (int t = 0; t < nt; ++t) {
                const Q8Block& qb = xq[t][b];
                if (qb.d == 0.0f) continue;
                const __m256i p32 = dot32_u8_s8(wu, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)));
                const float s = dw * qb.d;
                const __m256 v = _mm256_mul_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(p32));
                off[t] -= hsum256(v);
                off[t] = std::fmaf(12.0f * s, static_cast<float>(qb.qsum), off[t]);
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = _mm512_reduce_add_ps(acc[t]) - off[t];
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif // NEMO_CPU_AVX512_ATTR

template <uint32_t TYPE, int NT_STATIC>
void matvec_rows_legacy_q8_avx2_t(const uint8_t* w, size_t rb, int K, int r0, int r1,
                                  const Q8Block* const* xq, int nt_dyn, float* const* y) {
    const int nt = (NT_STATIC > 0) ? NT_STATIC : nt_dyn;
    constexpr int kCap = (NT_STATIC > 0) ? NT_STATIC : kMaxTokens;
    const int nb = K / 256;
    const int bb = block_bytes(TYPE);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        __m256 acc[kCap];
        float off[kCap];
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_setzero_ps();
            off[t] = 0.0f;
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * bb;
            if constexpr (TYPE == T_Q2_K) {
                const float d = half_at(blk + 80);
                const float dmin = half_at(blk + 82);
                for (int g = 0; g < 8; ++g) {
                    const int n = g / 4, sub = g % 4;
                    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16 + 32 * n));
                    if (sub > 0) v = _mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * sub));
                    v = _mm256_and_si256(v, _mm256_set1_epi8(0x03));
                    const uint8_t sc0 = blk[2 * g], sc1 = blk[2 * g + 1];
                    const float a0 = d * static_cast<float>(sc0 & 15);
                    const float a1 = d * static_cast<float>(sc1 & 15);
                    const float b0 = dmin * static_cast<float>(sc0 >> 4);
                    const float b1 = dmin * static_cast<float>(sc1 >> 4);
                    const int ib = b * 8 + g;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb = xq[t][ib];
                        if (qb.d == 0.0f) continue;
                        const __m256i p = dot32_u8_s8(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)));
                        const __m256 scv = _mm256_set_m128(_mm_set1_ps(a1 * qb.d), _mm_set1_ps(a0 * qb.d));
                        acc[t] = _mm256_fmadd_ps(scv, _mm256_cvtepi32_ps(p), acc[t]);
                        off[t] = std::fmaf(b1, qb.s1, std::fmaf(b0, qb.s0, off[t]));
                    }
                }
            } else if constexpr (TYPE == T_IQ2_XXS || TYPE == T_IQ3_XXS) {
                const float d = half_at(blk);
                for (int g = 0; g < 8; ++g) {
                    float db = 0.0f;
                    __m256i sgn;
                    const __m256i mag = (TYPE == T_IQ3_XXS)
                        ? load_iq3xxs_mag_sgn(blk, g, d, db, sgn)
                        : load_iq2xxs_mag_sgn(blk, g, d, db, sgn);
                    const int ib = b * 8 + g;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb = xq[t][ib];
                        if (qb.d == 0.0f) continue;
                        const __m256i xs = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)), sgn);
                        const __m256i p = dot32_u8_s8(mag, xs);
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(db * qb.d), _mm256_cvtepi32_ps(p), acc[t]);
                    }
                }
            } else if constexpr (TYPE == T_IQ2_XS) {
                const float d = half_at(blk);
                for (int g = 0; g < 8; ++g) {
                    float a0 = 0.0f, a1 = 0.0f;
                    __m256i sgn;
                    const __m256i mag = load_iq2xs_mag_sgn(blk, g, d, a0, a1, sgn);
                    const int ib = b * 8 + g;
                    for (int t = 0; t < nt; ++t) {
                        const Q8Block& qb = xq[t][ib];
                        if (qb.d == 0.0f) continue;
                        const __m256i xs = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qb.q)), sgn);
                        const __m256i p = dot32_u8_s8(mag, xs);
                        const __m256 scv = _mm256_set_m128(_mm_set1_ps(a1 * qb.d), _mm_set1_ps(a0 * qb.d));
                        acc[t] = _mm256_fmadd_ps(scv, _mm256_cvtepi32_ps(p), acc[t]);
                    }
                }
            }
        }
        for (int t = 0; t < nt; ++t) y[t][r] = hsum256(acc[t]) - off[t];
    }
}

void matvec_rows_mxfp4_q8_dispatch(const uint8_t* w, size_t rb, int K, int r0, int r1,
                                   const Q8Block* const* xq, int nt, float* const* y) {
#if NEMO_CPU_AVX512_ATTR
    if (has_avx512()) {
        if (nt == 1) { matvec_rows_mxfp4_q8_avx512_t<1>(w, rb, K, r0, r1, xq, 1, y); return; }
        if (nt == 2) { matvec_rows_mxfp4_q8_avx512_t<2>(w, rb, K, r0, r1, xq, 2, y); return; }
        if (nt == 4) { matvec_rows_mxfp4_q8_avx512_t<4>(w, rb, K, r0, r1, xq, 4, y); return; }
        matvec_rows_mxfp4_q8_avx512_t<0>(w, rb, K, r0, r1, xq, nt, y);
        return;
    }
#endif
    if (nt == 1) { matvec_rows_mxfp4_q8_avx2_t<1>(w, rb, K, r0, r1, xq, 1, y); return; }
    if (nt == 2) { matvec_rows_mxfp4_q8_avx2_t<2>(w, rb, K, r0, r1, xq, 2, y); return; }
    if (nt == 4) { matvec_rows_mxfp4_q8_avx2_t<4>(w, rb, K, r0, r1, xq, 4, y); return; }
    matvec_rows_mxfp4_q8_avx2_t<0>(w, rb, K, r0, r1, xq, nt, y);
}

template <uint32_t TYPE>
void matvec_rows_legacy_dispatch(const uint8_t* w, size_t rb, int K, int r0, int r1,
                                 const Q8Block* const* xq, int nt, float* const* y) {
    if (nt == 1) { matvec_rows_legacy_q8_avx2_t<TYPE, 1>(w, rb, K, r0, r1, xq, 1, y); return; }
    if (nt == 2) { matvec_rows_legacy_q8_avx2_t<TYPE, 2>(w, rb, K, r0, r1, xq, 2, y); return; }
    if (nt == 4) { matvec_rows_legacy_q8_avx2_t<TYPE, 4>(w, rb, K, r0, r1, xq, 4, y); return; }
    matvec_rows_legacy_q8_avx2_t<TYPE, 0>(w, rb, K, r0, r1, xq, nt, y);
}

#endif // NEMO_CPU_AVX2

void quantize_q8_1(const float* x, int K, Q8Block* out) {
#if NEMO_CPU_AVX2
    if (has_avx2()) {
        quantize_q8_1_avx2(x, K, out);
        return;
    }
#endif
    quantize_q8_1_scalar(x, K, out);
}

void matvec_rows_q8_impl(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                         const Q8Block* const* xq, int nt, float* const* y) {
#if NEMO_CPU_AVX2
    if (has_avx2()) {
        switch (type) {
            case T_MXFP4: matvec_rows_mxfp4_q8_dispatch(w, rb, K, r0, r1, xq, nt, y); return;
            case T_Q2_K: matvec_rows_legacy_dispatch<T_Q2_K>(w, rb, K, r0, r1, xq, nt, y); return;
            case T_IQ2_XXS: matvec_rows_legacy_dispatch<T_IQ2_XXS>(w, rb, K, r0, r1, xq, nt, y); return;
            case T_IQ2_XS: matvec_rows_legacy_dispatch<T_IQ2_XS>(w, rb, K, r0, r1, xq, nt, y); return;
            case T_IQ3_XXS: matvec_rows_legacy_dispatch<T_IQ3_XXS>(w, rb, K, r0, r1, xq, nt, y); return;
            default: break;
        }
    }
#endif
    matvec_rows_q8_scalar(type, w, rb, K, r0, r1, xq, nt, y);
}

} // namespace

bool supported(uint32_t t) {
    return t == T_MXFP4 || t == T_Q2_K || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ3_XXS;
}

size_t row_bytes(uint32_t t, int K) {
    const int ge = block_elems(t);
    const int bb = block_bytes(t);
    if (!bb || K % ge != 0) return 0;
    return static_cast<size_t>(K / ge) * static_cast<size_t>(bb);
}

void dequant_row_scalar(uint32_t type, const uint8_t* row, int K, float* dst) {
    if (type == T_MXFP4) {
        mxfp4::dequantize_row_f32(row, K, dst);
        return;
    }
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * block_bytes(type);
        if (type == T_Q2_K) {
            const float d = half_at(blk + 80), dmin = half_at(blk + 82);
            for (int i = 0; i < 256; ++i) {
                const int n = i / 128, sub = (i % 128) / 32, l = i % 32;
                const uint8_t sc = blk[8 * n + 2 * sub + (l / 16)];
                const int q = (blk[16 + 32 * n + l] >> (2 * sub)) & 3;
                dst[b * 256 + i] = d * static_cast<float>(sc & 15) * static_cast<float>(q) -
                                   dmin * static_cast<float>(sc >> 4);
            }
        } else if (type == T_IQ2_XXS) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* q = blk + 2 + 8 * ib;
                uint32_t aux = 0;
                std::memcpy(&aux, q + 4, 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t signs = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
                    const uint64_t g = kIQ2XXSGrid[q[l]];
                    for (int j = 0; j < 8; ++j) {
                        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (type == T_IQ2_XS) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t scb = blk[66 + ib];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t q = u16_at(blk + 2 + 8 * ib + 2 * l);
                    const uint32_t sc = (scb >> (4 * (l >> 1))) & 15u;
                    const float db = d * (0.5f + static_cast<float>(sc)) * 0.25f;
                    const uint32_t s7 = q >> 9;
                    const uint32_t signs = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
                    const uint64_t g = kIQ2XSGrid[q & 511u];
                    for (int j = 0; j < 8; ++j) {
                        const float w = static_cast<float>((g >> (8 * j)) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (type == T_IQ3_XXS) {
            const float d = half_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux = 0;
                std::memcpy(&aux, blk + 66 + 4 * ib, 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t signs = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1u) << 7);
                    const uint32_t g0 = kIQ3XXSGrid[blk[2 + 8 * ib + 2 * l]];
                    const uint32_t g1 = kIQ3XXSGrid[blk[2 + 8 * ib + 2 * l + 1]];
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t g = (j < 4) ? g0 : g1;
                        const float w = static_cast<float>((g >> (8 * (j & 3))) & 0xFFu);
                        dst[b * 256 + ib * 32 + l * 8 + j] = db * w * (((signs >> j) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    }
}

void matvec_rows_fp32(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                      const float* const* x, int nt, float* const* y) {
#if NEMO_CPU_AVX2
    if (type == T_MXFP4 && has_avx2()) {
        matvec_rows_mxfp4_fp32_avx2(w, rb, K, r0, r1, x, nt, y);
        return;
    }
#endif
    matvec_rows_fp32_scalar(type, w, rb, K, r0, r1, x, nt, y);
}

void matvec_rows_q8_host(uint32_t type, const uint8_t* w, size_t rb, int K, int r0, int r1,
                         const float* const* x, int nt, float* const* y) {
    const int nb = K / 32;
    std::vector<Q8Block> xq_buf(static_cast<size_t>(nt) * nb);
    const Q8Block* xq_ptrs[kMaxTokens];
    for (int t = 0; t < nt; ++t) {
        Q8Block* dst = xq_buf.data() + static_cast<size_t>(t) * nb;
        quantize_q8_1(x[t], K, dst);
        xq_ptrs[t] = dst;
    }
    matvec_rows_q8_impl(type, w, rb, K, r0, r1, xq_ptrs, nt, y);
}

void run_layer(const LayerDesc& d, const ExpertJob* jobs, int n_jobs,
               const float* compressed, int M, float* parts,
               int threads, int spin_us) {
    if (n_jobs <= 0 || M <= 0) return;
    const int L = d.latent;
    const int H = d.hidden;
    const int l_blocks = L / 32;
    const int h_blocks = H / 32;

    // One caller at a time (either the decode doorbell service thread or the prefill thread).
    static thread_local std::vector<Q8Block> xq_buf, mq_buf;
    xq_buf.resize(static_cast<size_t>(M) * l_blocks);
    Q8Block* const xq_ptr = xq_buf.data();
    for (int m = 0; m < M; ++m) {
        quantize_q8_1(compressed + static_cast<size_t>(m) * L, L,
                      xq_ptr + static_cast<size_t>(m) * l_blocks);
    }

    int max_nt = 1;
    for (int j = 0; j < n_jobs; ++j) max_nt = std::max(max_nt, jobs[j].nt);
    const size_t job_q_stride = static_cast<size_t>(max_nt) * h_blocks;
    mq_buf.resize(static_cast<size_t>(n_jobs) * job_q_stride);
    Q8Block* const mq_ptr = mq_buf.data();

    const int nthreads = pick_threads(threads);
    SpinPool& P = pool();
    P.set_spin_us(spin_us);
    P.resize(nthreads);

    // Phase A: up projection [H, L] + capped ReLU^2 + Q8_1 quantization in L1-friendly 32-row strips.
    const int want_up_chunks = std::max(1, (nthreads * 2 + n_jobs - 1) / n_jobs);
    const int up_chunks = std::clamp(want_up_chunks, 1, h_blocks);
    P.run(n_jobs * up_chunks, [&](int task) {
        const int j = task / up_chunks;
        const int c = task % up_chunks;
        const ExpertJob& job = jobs[j];
        if (job.nt <= 0) return;
        const int b0 = (c * h_blocks) / up_chunks;
        const int b1 = ((c + 1) * h_blocks) / up_chunks;
        const int r0 = b0 * 32;
        const int r1 = b1 * 32;
        const int nr = r1 - r0;
        const Q8Block* xs[kMaxTokens];
        float* ys[kMaxTokens];
        float stack_buf[512 * 4];
        std::vector<float> heap_buf;
        float* base = stack_buf;
        if (static_cast<size_t>(job.nt) * nr > 512 * 4) {
            heap_buf.resize(static_cast<size_t>(job.nt) * nr);
            base = heap_buf.data();
        }
        for (int t = 0; t < job.nt; ++t) {
            xs[t] = xq_ptr + static_cast<size_t>(job.token[t]) * l_blocks;
            ys[t] = base + static_cast<size_t>(t) * nr - r0;
        }
        matvec_rows_q8_impl(d.up_type, job.up, d.up_rb, L, r0, r1, xs, job.nt, ys);
        for (int t = 0; t < job.nt; ++t) {
            float* hp = base + static_cast<size_t>(t) * nr;
            for (int i = 0; i < nr; ++i) hp[i] = relu_squared_capped(hp[i]);
            quantize_q8_1(hp, nr,
                          mq_ptr + static_cast<size_t>(j) * job_q_stride +
                              static_cast<size_t>(t) * h_blocks + b0);
        }
    });

    // Phase B: down projection [L, H] straight into parts[slot * L + r].
    const int want_down_chunks = std::max(1, (nthreads * 2 + n_jobs - 1) / n_jobs);
    const int down_chunks = std::clamp(want_down_chunks, 1, std::max(1, L / 32));
    P.run(n_jobs * down_chunks, [&](int task) {
        const int j = task / down_chunks;
        const int c = task % down_chunks;
        const ExpertJob& job = jobs[j];
        if (job.nt <= 0) return;
        const Q8Block* xs[kMaxTokens];
        float* ys[kMaxTokens];
        for (int t = 0; t < job.nt; ++t) {
            xs[t] = mq_ptr + static_cast<size_t>(j) * job_q_stride +
                    static_cast<size_t>(t) * h_blocks;
            ys[t] = parts + static_cast<size_t>(job.slot[t]) * L;
        }
        const int r0 = (c * L) / down_chunks;
        const int r1 = ((c + 1) * L) / down_chunks;
        matvec_rows_q8_impl(d.down_type, job.down, d.down_rb, H, r0, r1, xs, job.nt, ys);
    });
}

double self_check(uint32_t type, const uint8_t* w, size_t rb, int K, int rows) {
    std::vector<float> x(static_cast<size_t>(K)), ref(static_cast<size_t>(K)), y(static_cast<size_t>(rows));
    uint32_t seed = 12345u;
    for (int i = 0; i < K; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = (static_cast<float>(seed >> 8) / 8388608.0f) - 1.0f;
    }
    const float* xs[1] = {x.data()};
    float* ys[1] = {y.data()};
    matvec_rows_fp32(type, w, rb, K, 0, rows, xs, 1, ys);
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        dequant_row_scalar(type, w + static_cast<size_t>(r) * rb, K, ref.data());
        double acc = 0.0;
        for (int i = 0; i < K; ++i) acc += static_cast<double>(ref[i]) * static_cast<double>(x[i]);
        worst = std::max(worst, std::fabs(static_cast<double>(y[r]) - acc) / (std::fabs(acc) + 1e-3));
    }
    return worst;
}

double benchmark_gbps(uint32_t type, int latent_dim, int hidden_dim, int threads) {
    if (!supported(type) || latent_dim <= 0 || hidden_dim <= 0) return 0.0;
    const size_t up_rb = row_bytes(type, latent_dim);
    const size_t down_rb = row_bytes(type, hidden_dim);
    const size_t up_bytes = up_rb * static_cast<size_t>(hidden_dim);
    const size_t down_bytes = down_rb * static_cast<size_t>(latent_dim);
    const size_t pair_bytes = up_bytes + down_bytes;
    if (!pair_bytes) return 0.0;

    std::vector<uint8_t> up_w(up_bytes, 0x21u);
    std::vector<uint8_t> down_w(down_bytes, 0x12u);
    if (type == T_MXFP4) {
        for (size_t off = 0; off < up_bytes; off += 17) up_w[off] = 126;
        for (size_t off = 0; off < down_bytes; off += 17) down_w[off] = 126;
    }
    std::vector<float> x(static_cast<size_t>(latent_dim), 0.25f);
    std::vector<float> out(static_cast<size_t>(latent_dim), 0.0f);

    LayerDesc d{type, type, up_rb, down_rb, latent_dim, hidden_dim};
    ExpertJob job{};
    job.up = up_w.data();
    job.down = down_w.data();
    job.nt = 1;
    job.token[0] = 0;
    job.slot[0] = 0;

    // Warm up worker pool and caches.
    run_layer(d, &job, 1, x.data(), 1, out.data(), threads, 2000);
    constexpr int kIters = 3;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        run_layer(d, &job, 1, x.data(), 1, out.data(), threads, 2000);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    if (sec <= 1e-9) return 10.0;
    const double gbps = (static_cast<double>(pair_bytes) * kIters / 1e9) / sec;
    return std::clamp(gbps, 0.5, 256.0);
}

} // namespace nemo::cpu
