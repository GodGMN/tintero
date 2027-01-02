// src/mongrelkv.cpp - Mindfall MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) adapter for Tintero.
// Consumes the canonical single-header `<mongrelkv.h>` directly (zero duplicated wire codec code).

#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>

#include "mongrelkv.hpp"
#include "glimmer/prefix.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define TINTERO_MK_X86_SIMD 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define TINTERO_MK_X86_SIMD 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#if defined(__ARM_FEATURE_SHA2)
#define TINTERO_MK_ARM64_SHA2_COMPILE 1
#include <arm_neon.h>
#elif defined(__APPLE__)
#define TINTERO_MK_APPLE_CC_SHA256 1
#include <CommonCrypto/CommonDigest.h>
#elif defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#define TINTERO_MK_ARM64_SHA2_RUNTIME 1
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#endif
#endif

namespace tintero::mongrelkv {

namespace {

constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr uint32_t kQwen4IdxRingLen = 64u;
constexpr uint32_t kQwen4IdxBlock = 4u;

struct MkBufGuard {
    uint8_t* ptr = nullptr;
    ~MkBufGuard() {
        if (ptr) mk_free(ptr);
    }
    MkBufGuard() = default;
    MkBufGuard(const MkBufGuard&) = delete;
    MkBufGuard& operator=(const MkBufGuard&) = delete;
};

struct BundleGuard {
    mk_confined_bundle_t bundle{};
    bool active = false;
    ~BundleGuard() {
        if (active) mk_confined_bundle_free(&bundle);
    }
    BundleGuard() = default;
    BundleGuard(const BundleGuard&) = delete;
    BundleGuard& operator=(const BundleGuard&) = delete;
};

struct MkkvGuard {
    mk_mkkv_page_t page{};
    bool active = false;
    ~MkkvGuard() {
        if (active) mk_mkkv_page_free(&page);
    }
    MkkvGuard() = default;
    MkkvGuard(const MkkvGuard&) = delete;
    MkkvGuard& operator=(const MkkvGuard&) = delete;
};

struct MhspGuard {
    mk_mhsp_page_t page{};
    bool active = false;
    ~MhspGuard() {
        if (active) mk_mhsp_page_free(&page);
    }
    MhspGuard() = default;
    MhspGuard(const MhspGuard&) = delete;
    MhspGuard& operator=(const MhspGuard&) = delete;
};

struct ChspGuard {
    mk_chsp_page_t page{};
    bool active = false;
    ~ChspGuard() {
        if (active) mk_chsp_page_free(&page);
    }
    ChspGuard() = default;
    ChspGuard(const ChspGuard&) = delete;
    ChspGuard& operator=(const ChspGuard&) = delete;
};

struct ManifestGuard {
    mk_manifest_t manifest{};
    bool active = false;
    ~ManifestGuard() {
        if (active) mk_manifest_free(&manifest);
    }
    ManifestGuard() = default;
    ManifestGuard(const ManifestGuard&) = delete;
    ManifestGuard& operator=(const ManifestGuard&) = delete;
};

struct BaseFpGuard {
    mk_base_fingerprint_t fp{};
    bool active = false;
    ~BaseFpGuard() {
        if (active) mk_base_fingerprint_free(&fp);
    }
    BaseFpGuard() = default;
    BaseFpGuard(const BaseFpGuard&) = delete;
    BaseFpGuard& operator=(const BaseFpGuard&) = delete;
};

Status map_mk_status(mk_status_t st) noexcept {
    switch (st) {
        case MK_OK:
            return Status::Ok;
        case MK_ERR_SECURITY:
        case MK_ERR_HMAC_MISMATCH:
        case MK_ERR_DIGEST_MISMATCH:
        case MK_ERR_CRC_MISMATCH:
            return Status::SecurityViolation;
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_ALLOC:
            return Status::CapacityExceeded;
        case MK_ERR_IO:
            return Status::IoError;
        case MK_ERR_UNSUPPORTED:
            return Status::UnsupportedArchitecture;
        default:
            return Status::InvalidRequest;
    }
}

bool is_safe_id(const std::string& s) noexcept {
    if (s.empty() || s.size() > 128u) return false;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == ':')) return false;
    }
    return true;
}

bool check_hex64_str(const std::string& in, std::string& out_lower) {
    if (in.size() != 64u) return false;
    uint8_t tmp[32];
    if (mk_hex_decode_32(in.c_str(), tmp) != MK_OK) return false;
    out_lower.resize(64u);
    for (size_t i = 0; i < 64u; ++i) {
        out_lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(in[i])));
    }
    return true;
}

std::string trim_lower_ascii(const std::string& s) {
    size_t lo = 0;
    size_t hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    std::string out = s.substr(lo, hi - lo);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool has_embedded_nul(const std::string& s) noexcept {
    return s.find('\0') != std::string::npos;
}

bool validate_relative_path(const std::string& p) noexcept {
    if (p.empty() || p[0] == '/' || p[0] == '~' || p.back() == '/') return false;
    for (char c : p) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20u || uc == 0x7Fu || std::isspace(uc) || c == '\\') return false;
    }
    size_t pos = 0;
    while (pos < p.size()) {
        const size_t next = p.find('/', pos);
        const size_t len = (next == std::string::npos) ? (p.size() - pos) : (next - pos);
        if (len == 0) return false;
        if ((len == 1 && p[pos] == '.') || (len == 2 && p[pos] == '.' && p[pos + 1] == '.')) return false;
        if (next == std::string::npos) break;
        pos = next + 1u;
    }
    return true;
}

// ---- Fast Slicing-by-8 CRC32 (strictly aliasing- & alignment-safe) ----

constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32_tables() noexcept {
    std::array<std::array<uint32_t, 256>, 8> tbl{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        tbl[0][i] = c;
    }
    for (size_t t = 1; t < 8u; ++t) {
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t prev = tbl[t - 1u][i];
            tbl[t][i] = (prev >> 8u) ^ tbl[0][prev & 0xFFu];
        }
    }
    return tbl;
}

constexpr auto kCrc32Tables = make_crc32_tables();

static inline uint32_t read_u32_le_safe(const uint8_t* p) noexcept {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
#else
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

static inline uint16_t read_u16_le_safe(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

static inline void write_u16_le_safe(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

// ---- Runtime-Dispatched Hardware SHA-256 (x86_64 SHA-NI / ARM64 SHA2 / Apple CC / Scalar) ----

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t sha_rotr32(uint32_t x, unsigned int n) noexcept {
    return (x >> n) | (x << (32u - n));
}

static void sha_secure_zero(void* ptr, size_t len) noexcept {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

static void sha256_transform_scalar(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t* block = data + blk * 64u;
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
                   static_cast<uint32_t>(block[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = sha_rotr32(w[i - 15u], 7u) ^ sha_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = sha_rotr32(w[i - 2u], 17u) ^ sha_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = sha_rotr32(e, 6u) ^ sha_rotr32(e, 11u) ^ sha_rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = sha_rotr32(a, 2u) ^ sha_rotr32(a, 13u) ^ sha_rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#if TINTERO_MK_X86_SIMD
static bool cpu_has_shani() noexcept {
    static const bool supported = []() noexcept -> bool {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        const bool has_ssse3 = (ecx & (1u << 9)) != 0u;
        const bool has_sse41 = (ecx & (1u << 19)) != 0u;
        if (!has_ssse3 || !has_sse41) return false;
        if (__get_cpuid_max(0, nullptr) < 7u) return false;
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
        return (ebx & (1u << 29)) != 0u;
    }();
    return supported;
}

static bool cpu_has_avx2_f16c() noexcept {
    static const bool supported = []() noexcept -> bool {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        const bool has_osxsave = (ecx & (1u << 27)) != 0u;
        const bool has_avx     = (ecx & (1u << 28)) != 0u;
        const bool has_f16c    = (ecx & (1u << 29)) != 0u;
        if (!has_osxsave || !has_avx || !has_f16c) return false;
        uint32_t xcr0_lo = 0, xcr0_hi = 0;
        __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        if ((xcr0_lo & 0x6u) != 0x6u) return false;
        if (__get_cpuid_max(0, nullptr) < 7u) return false;
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
        return (ebx & (1u << 5)) != 0u;
    }();
    return supported;
}

__attribute__((target("sha,sse4.1,ssse3")))
static void sha256_transform_shani(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);

    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t* block = data + blk * 64u;
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

#define TINTERO_SHANI_DO4(msg_in, k_off)                                                        \
    do {                                                                                        \
        __m128i _msg = _mm_add_epi32(                                                           \
            (msg_in),                                                                           \
            _mm_set_epi32(static_cast<int>(kSha256K[(k_off) + 3u]),                             \
                          static_cast<int>(kSha256K[(k_off) + 2u]),                             \
                          static_cast<int>(kSha256K[(k_off) + 1u]),                             \
                          static_cast<int>(kSha256K[(k_off) + 0u])));                           \
        state1 = _mm_sha256rnds2_epu32(state1, state0, _msg);                                   \
        _msg = _mm_shuffle_epi32(_msg, 0x0E);                                                   \
        state0 = _mm_sha256rnds2_epu32(state0, state1, _msg);                                   \
    } while (0)

#define TINTERO_SHANI_FINISH(dst, prev2, prev1)                                                 \
    do {                                                                                        \
        const __m128i _t = _mm_alignr_epi8((prev1), (prev2), 4);                                \
        (dst) = _mm_add_epi32((dst), _t);                                                       \
        (dst) = _mm_sha256msg2_epu32((dst), (prev1));                                           \
    } while (0)

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 0u)), shuf_mask);
        TINTERO_SHANI_DO4(msg0, 0u);

        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16u)), shuf_mask);
        TINTERO_SHANI_DO4(msg1, 4u);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 32u)), shuf_mask);
        TINTERO_SHANI_DO4(msg2, 8u);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 48u)), shuf_mask);
        TINTERO_SHANI_DO4(msg3, 12u);
        TINTERO_SHANI_FINISH(msg0, msg2, msg3);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        TINTERO_SHANI_DO4(msg0, 16u);
        TINTERO_SHANI_FINISH(msg1, msg3, msg0);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        TINTERO_SHANI_DO4(msg1, 20u);
        TINTERO_SHANI_FINISH(msg2, msg0, msg1);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        TINTERO_SHANI_DO4(msg2, 24u);
        TINTERO_SHANI_FINISH(msg3, msg1, msg2);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        TINTERO_SHANI_DO4(msg3, 28u);
        TINTERO_SHANI_FINISH(msg0, msg2, msg3);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        TINTERO_SHANI_DO4(msg0, 32u);
        TINTERO_SHANI_FINISH(msg1, msg3, msg0);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        TINTERO_SHANI_DO4(msg1, 36u);
        TINTERO_SHANI_FINISH(msg2, msg0, msg1);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        TINTERO_SHANI_DO4(msg2, 40u);
        TINTERO_SHANI_FINISH(msg3, msg1, msg2);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        TINTERO_SHANI_DO4(msg3, 44u);
        TINTERO_SHANI_FINISH(msg0, msg2, msg3);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        TINTERO_SHANI_DO4(msg0, 48u);
        TINTERO_SHANI_FINISH(msg1, msg3, msg0);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        TINTERO_SHANI_DO4(msg1, 52u);
        TINTERO_SHANI_FINISH(msg2, msg0, msg1);

        TINTERO_SHANI_DO4(msg2, 56u);
        TINTERO_SHANI_FINISH(msg3, msg1, msg2);

        TINTERO_SHANI_DO4(msg3, 60u);

#undef TINTERO_SHANI_FINISH
#undef TINTERO_SHANI_DO4

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), state1);
}
#elif defined(TINTERO_MK_ARM64_SHA2_COMPILE) || defined(TINTERO_MK_ARM64_SHA2_RUNTIME)
#if defined(TINTERO_MK_ARM64_SHA2_RUNTIME)
static bool cpu_has_arm64_sha2() noexcept {
    static const bool supported = (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0UL;
    return supported;
}
__attribute__((target("+crypto")))
#endif
static void sha256_transform_arm64(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
    uint32x4_t s0 = vld1q_u32(state);
    uint32x4_t s1 = vld1q_u32(state + 4);
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t* block = data + blk * 64u;
        const uint32x4_t abcd_save = s0;
        const uint32x4_t efgh_save = s1;

        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 0u)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16u)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 32u)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 48u)));

#define TINTERO_ARM64_STEP(m, k_off)                                                            \
    do {                                                                                        \
        const uint32x4_t _wk = vaddq_u32((m), vld1q_u32(kSha256K.data() + (k_off)));            \
        const uint32x4_t _t0 = s0;                                                              \
        s0 = vsha256hq_u32(s0, s1, _wk);                                                        \
        s1 = vsha256h2q_u32(s1, _t0, _wk);                                                      \
    } while (0)

#define TINTERO_ARM64_SCHED(a, b, c, d)                                                         \
    do {                                                                                        \
        (a) = vsha256su1q_u32(vsha256su0q_u32((a), (b)), (c), (d));                             \
    } while (0)

        TINTERO_ARM64_STEP(m0, 0u);  TINTERO_ARM64_STEP(m1, 4u);  TINTERO_ARM64_STEP(m2, 8u);  TINTERO_ARM64_STEP(m3, 12u);
        TINTERO_ARM64_SCHED(m0, m1, m2, m3); TINTERO_ARM64_STEP(m0, 16u);
        TINTERO_ARM64_SCHED(m1, m2, m3, m0); TINTERO_ARM64_STEP(m1, 20u);
        TINTERO_ARM64_SCHED(m2, m3, m0, m1); TINTERO_ARM64_STEP(m2, 24u);
        TINTERO_ARM64_SCHED(m3, m0, m1, m2); TINTERO_ARM64_STEP(m3, 28u);
        TINTERO_ARM64_SCHED(m0, m1, m2, m3); TINTERO_ARM64_STEP(m0, 32u);
        TINTERO_ARM64_SCHED(m1, m2, m3, m0); TINTERO_ARM64_STEP(m1, 36u);
        TINTERO_ARM64_SCHED(m2, m3, m0, m1); TINTERO_ARM64_STEP(m2, 40u);
        TINTERO_ARM64_SCHED(m3, m0, m1, m2); TINTERO_ARM64_STEP(m3, 44u);
        TINTERO_ARM64_SCHED(m0, m1, m2, m3); TINTERO_ARM64_STEP(m0, 48u);
        TINTERO_ARM64_SCHED(m1, m2, m3, m0); TINTERO_ARM64_STEP(m1, 52u);
        TINTERO_ARM64_SCHED(m2, m3, m0, m1); TINTERO_ARM64_STEP(m2, 56u);
        TINTERO_ARM64_SCHED(m3, m0, m1, m2); TINTERO_ARM64_STEP(m3, 60u);

#undef TINTERO_ARM64_SCHED
#undef TINTERO_ARM64_STEP

        s0 = vaddq_u32(s0, abcd_save);
        s1 = vaddq_u32(s1, efgh_save);
    }
    vst1q_u32(state, s0);
    vst1q_u32(state + 4, s1);
}
#endif

static bool sha256_hw_available() noexcept {
#if TINTERO_MK_X86_SIMD
    return cpu_has_shani();
#elif defined(TINTERO_MK_ARM64_SHA2_COMPILE) || defined(TINTERO_MK_APPLE_CC_SHA256)
    return true;
#elif defined(TINTERO_MK_ARM64_SHA2_RUNTIME)
    return cpu_has_arm64_sha2();
#else
    return false;
#endif
}

struct FastSha256Ctx {
    uint32_t state[8]{};
    uint64_t total_bits = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;
    bool use_hw = true;
#if defined(TINTERO_MK_APPLE_CC_SHA256)
    CC_SHA256_CTX cc_ctx{};
#endif

    void init(bool hw = true) noexcept {
        use_hw = hw && sha256_hw_available();
#if defined(TINTERO_MK_APPLE_CC_SHA256)
        if (use_hw) {
            CC_SHA256_Init(&cc_ctx);
            return;
        }
#endif
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total_bits = 0;
        buf_len = 0;
    }

    void transform_blocks(const uint8_t* data, size_t n_blocks) noexcept {
        if (n_blocks == 0u) return;
#if TINTERO_MK_X86_SIMD
        if (use_hw) {
            sha256_transform_shani(state, data, n_blocks);
            return;
        }
#elif defined(TINTERO_MK_ARM64_SHA2_COMPILE) || defined(TINTERO_MK_ARM64_SHA2_RUNTIME)
        if (use_hw) {
            sha256_transform_arm64(state, data, n_blocks);
            return;
        }
#endif
        sha256_transform_scalar(state, data, n_blocks);
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
#if defined(TINTERO_MK_APPLE_CC_SHA256)
        if (use_hw) {
            size_t off = 0;
            while (off < len) {
                const size_t chunk = std::min<size_t>(len - off, 0x40000000u);
                CC_SHA256_Update(&cc_ctx, data + off, static_cast<CC_LONG>(chunk));
                off += chunk;
            }
            return;
        }
#endif
        total_bits += static_cast<uint64_t>(len) * 8u;
        size_t offset = 0;
        if (buf_len > 0u) {
            const size_t need = 64u - buf_len;
            const size_t take = std::min(len, need);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            offset += take;
            if (buf_len == 64u) {
                transform_blocks(buf, 1u);
                buf_len = 0;
            }
        }
        const size_t full_blocks = (len - offset) / 64u;
        if (full_blocks > 0u) {
            transform_blocks(data + offset, full_blocks);
            offset += full_blocks * 64u;
        }
        if (offset < len) {
            buf_len = len - offset;
            std::memcpy(buf, data + offset, buf_len);
        }
    }

    void final(uint8_t out_digest[32]) noexcept {
#if defined(TINTERO_MK_APPLE_CC_SHA256)
        if (use_hw) {
            CC_SHA256_Final(out_digest, &cc_ctx);
            sha_secure_zero(&cc_ctx, sizeof(cc_ctx));
            return;
        }
#endif
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            std::memset(buf + buf_len, 0, 64u - buf_len);
            transform_blocks(buf, 1u);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56u - buf_len);
        for (size_t i = 0; i < 8u; ++i) {
            buf[56u + i] = static_cast<uint8_t>((total_bits >> ((7u - i) * 8u)) & 0xFFu);
        }
        transform_blocks(buf, 1u);
        for (size_t i = 0; i < 8u; ++i) {
            out_digest[i * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            out_digest[i * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            out_digest[i * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
            out_digest[i * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        sha_secure_zero(this, sizeof(*this));
    }
};

static bool hmac_sha256_fast(const uint8_t* key, size_t key_len,
                             const uint8_t* msg, size_t msg_len,
                             uint8_t out_mac[32]) noexcept {
    if (!key || key_len == 0u || !out_mac || (!msg && msg_len > 0u)) return false;
    uint8_t k_block[64]{};
    uint8_t ipad[64]{};
    uint8_t opad[64]{};
    uint8_t inner_digest[32]{};
    if (key_len > 64u) {
        FastSha256Ctx kh;
        kh.init(true);
        kh.update(key, key_len);
        kh.final(k_block);
    } else {
        std::memcpy(k_block, key, key_len);
    }
    for (size_t i = 0; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(k_block[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(k_block[i] ^ 0x5Cu);
    }
    FastSha256Ctx ctx;
    ctx.init(true);
    ctx.update(ipad, sizeof(ipad));
    if (msg_len > 0u) ctx.update(msg, msg_len);
    ctx.final(inner_digest);

    ctx.init(true);
    ctx.update(opad, sizeof(opad));
    ctx.update(inner_digest, sizeof(inner_digest));
    ctx.final(out_mac);

    sha_secure_zero(k_block, sizeof(k_block));
    sha_secure_zero(ipad, sizeof(ipad));
    sha_secure_zero(opad, sizeof(opad));
    sha_secure_zero(inner_digest, sizeof(inner_digest));
    return true;
}

static void combined_page_checksum_fast(const uint8_t* raw, size_t raw_len,
                                        const uint8_t* page, size_t page_len,
                                        uint8_t out_digest[32]) noexcept {
    const uint8_t sep = (page != nullptr) ? 0x01u : 0x00u;
    FastSha256Ctx ctx;
    ctx.init(true);
    if (raw && raw_len > 0u) ctx.update(raw, raw_len);
    ctx.update(&sep, 1u);
    if (page && page_len > 0u) ctx.update(page, page_len);
    ctx.final(out_digest);
}

// ---- Exception-Safe JoinAll Worker Pool ----

template <typename Fn>
static Status parallel_for_checked(size_t count, std::string& err, Fn&& fn) {
    if (count == 0u) return Status::Ok;
    if (count == 1u) return fn(size_t{0}, err);

    const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
    const size_t n_threads = std::min<size_t>(count, std::min<size_t>(16u, hw));
    if (n_threads <= 1u) {
        for (size_t i = 0; i < count; ++i) {
            const Status st = fn(i, err);
            if (st != Status::Ok) return st;
        }
        return Status::Ok;
    }

    std::atomic<size_t> next_idx{0u};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    Status first_st = Status::Ok;
    std::string first_err;
    std::exception_ptr first_exc;

    auto worker = [&]() noexcept {
        std::string local_err;
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= count) break;
                local_err.clear();
                const Status st = fn(idx, local_err);
                if (st != Status::Ok) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_st == Status::Ok) {
                        first_st = st;
                        first_err = std::move(local_err);
                    }
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_exc) first_exc = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    };

    struct JoinAll {
        std::vector<std::thread> threads;
        std::atomic<bool>& stop_flag;
        ~JoinAll() {
            stop_flag.store(true, std::memory_order_relaxed);
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
        }
    } pool{{}, failed};

    pool.threads.reserve(n_threads - 1u);
    try {
        for (size_t t = 1u; t < n_threads; ++t) {
            pool.threads.emplace_back(worker);
        }
    } catch (...) {
        // If thread creation fails partway, let already-spawned threads drain cleanly via JoinAll,
        // or still execute remaining work on caller? Fail cleanly by rethrowing after JoinAll joins.
        throw;
    }

    worker();
    for (auto& t : pool.threads) {
        if (t.joinable()) t.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
    if (first_st != Status::Ok) {
        err = std::move(first_err);
        return first_st;
    }
    return Status::Ok;
}

// ---- Exact Inline IEEE-754 FP16/BF16 <-> FP32 & Runtime-Dispatched AVX2+F16C Kernels ----

static inline float f16_bits_to_f32_fast(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    const uint32_t exp = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    const uint32_t frac = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                ++e;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline bool f32_to_f16_finite_fast(float val, uint16_t& out) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t exp_u = (bits >> 23u) & 0xFFu;
    if (exp_u == 0xFFu) return false;
    const uint16_t sign = static_cast<uint16_t>(((bits >> 31u) & 1u) << 15u);
    const uint32_t frac = bits & 0x007FFFFFu;
    const int32_t unb = static_cast<int32_t>(exp_u) - 127 + 15;
    if (unb >= 0x1F) return false;
    if (unb <= 0) {
        if (unb < -10) {
            out = sign;
            return true;
        }
        const uint32_t mant = frac | 0x00800000u;
        const unsigned int shift = static_cast<unsigned int>(14 - unb);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t out_mant = mant >> shift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) == 1u)) {
            out_mant += 1u;
        }
        out = static_cast<uint16_t>(sign | static_cast<uint16_t>(out_mant));
        return true;
    }
    uint16_t h_exp = static_cast<uint16_t>(unb);
    uint16_t h_frac = static_cast<uint16_t>(frac >> 13u);
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) == 1u)) {
        h_frac = static_cast<uint16_t>(h_frac + 1u);
        if (h_frac == 0x0400u) {
            h_frac = 0u;
            h_exp = static_cast<uint16_t>(h_exp + 1u);
            if (h_exp >= 0x1Fu) return false;
        }
    }
    out = static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10u) | h_frac);
    return true;
}

static inline float bf16_bits_to_f32_fast(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Keep thin wrappers compatible with existing call sites.
uint16_t f32_to_f16_bits(float v) noexcept {
    uint16_t out = 0x7E00u;
    if (!f32_to_f16_finite_fast(v, out)) return 0x7C00u;
    return out;
}

float f16_bits_to_f32(uint16_t h) noexcept {
    if ((h & 0x7C00u) == 0x7C00u) return std::numeric_limits<float>::quiet_NaN();
    return f16_bits_to_f32_fast(h);
}

#if TINTERO_MK_X86_SIMD
__attribute__((target("avx2,f16c")))
static Status bf16_to_f16_avx2_f16c(const uint8_t* src, size_t n, uint16_t* dst, std::string& err) {
    const __m128i bf_inf = _mm_set1_epi16(0x7F80);
    const __m128i f16_inf = _mm_set1_epi16(0x7C00);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2u));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(b16, bf_inf), bf_inf)) != 0) {
            err = "non-finite MKKV BF16 value";
            return Status::InvalidRequest;
        }
        const __m256 f32 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16));
        const __m128i h16 = _mm256_cvtps_ph(f32, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(h16, f16_inf), f16_inf)) != 0) {
            err = "MKKV value overflows IEEE FP16";
            return Status::InvalidRequest;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h16);
    }
    for (; i < n; ++i) {
        const uint16_t b = read_u16_le_safe(src + i * 2u);
        if ((b & 0x7F80u) == 0x7F80u) {
            err = "non-finite MKKV BF16 value";
            return Status::InvalidRequest;
        }
        uint16_t h = 0;
        if (!f32_to_f16_finite_fast(bf16_bits_to_f32_fast(b), h)) {
            err = "MKKV value overflows IEEE FP16";
            return Status::InvalidRequest;
        }
        dst[i] = h;
    }
    return Status::Ok;
}

__attribute__((target("avx2,f16c")))
static Status int8_g32_to_f16_avx2_f16c(const uint8_t* data, const uint8_t* scales,
                                        size_t n_groups, uint16_t* dst, std::string& err) {
    const __m256i v_min_i8 = _mm256_set1_epi8(-128);
    const __m128i f16_inf = _mm_set1_epi16(0x7C00);
    for (size_t g = 0; g < n_groups; ++g) {
        const uint16_t s_bits = read_u16_le_safe(scales + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) {
            err = "non-finite MKKV INT8 scale";
            return Status::InvalidRequest;
        }
        if ((s_bits & 0x8000u) != 0u) {
            err = "negative MKKV INT8 scale";
            return Status::InvalidRequest;
        }
        const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + g * 32u));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(q8, v_min_i8)) != 0) {
            err = "non-canonical MKKV INT8 value -128";
            return Status::InvalidRequest;
        }
        if (s_bits == 0u) {
            if (!_mm256_testz_si256(q8, q8)) {
                err = "non-canonical MKKV INT8 zero scale with non-zero element";
                return Status::InvalidRequest;
            }
            std::memset(dst + g * 32u, 0, 32u * sizeof(uint16_t));
            continue;
        }
        const __m256 vscale = _mm256_set1_ps(f16_bits_to_f32_fast(s_bits));
        const __m128i lo16 = _mm256_castsi256_si128(q8);
        const __m128i hi16 = _mm256_extracti128_si256(q8, 1);

        const __m128i chunks[4] = {
            lo16,
            _mm_srli_si128(lo16, 8),
            hi16,
            _mm_srli_si128(hi16, 8),
        };
        for (int c = 0; c < 4; ++c) {
            const __m256 f32 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(chunks[c])), vscale);
            const __m128i h16 = _mm256_cvtps_ph(f32, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(h16, f16_inf), f16_inf)) != 0) {
                err = "MKKV INT8 value overflows IEEE FP16";
                return Status::InvalidRequest;
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + g * 32u + static_cast<size_t>(c) * 8u), h16);
        }
    }
    return Status::Ok;
}

__attribute__((target("avx2,f16c")))
static Status int4_g32_to_f16_avx2_f16c(const uint8_t* data, const uint8_t* scales,
                                        size_t n_groups, uint16_t* dst, std::string& err) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i sign_bit = _mm_set1_epi8(0x08);
    const __m128i f16_inf = _mm_set1_epi16(0x7C00);
    for (size_t g = 0; g < n_groups; ++g) {
        const uint16_t s_bits = read_u16_le_safe(scales + g * 2u);
        if ((s_bits & 0x7C00u) == 0x7C00u) {
            err = "non-finite MKKV INT4 scale";
            return Status::InvalidRequest;
        }
        const __m256 vscale = _mm256_set1_ps(f16_bits_to_f32_fast(s_bits));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + g * 16u));
        const __m128i lo_u = _mm_and_si128(packed, mask_lo);
        const __m128i hi_u = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
        const __m128i lo_s = _mm_sub_epi8(_mm_xor_si128(lo_u, sign_bit), sign_bit);
        const __m128i hi_s = _mm_sub_epi8(_mm_xor_si128(hi_u, sign_bit), sign_bit);
        const __m128i first16 = _mm_unpacklo_epi8(lo_s, hi_s);
        const __m128i next16 = _mm_unpackhi_epi8(lo_s, hi_s);

        const __m128i chunks[4] = {
            first16,
            _mm_srli_si128(first16, 8),
            next16,
            _mm_srli_si128(next16, 8),
        };
        for (int c = 0; c < 4; ++c) {
            const __m256 f32 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(chunks[c])), vscale);
            const __m128i h16 = _mm256_cvtps_ph(f32, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(h16, f16_inf), f16_inf)) != 0) {
                err = "MKKV INT4 value overflows IEEE FP16";
                return Status::InvalidRequest;
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + g * 32u + static_cast<size_t>(c) * 8u), h16);
        }
    }
    return Status::Ok;
}

__attribute__((target("avx2,f16c")))
static Status q8_0_to_f16_avx2_f16c(const uint8_t* src, size_t n_blocks, uint8_t* dst_f16, std::string& err) {
    const __m128i f16_inf = _mm_set1_epi16(0x7C00);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = src + b * 34u;
        const uint16_t sh = read_u16_le_safe(bp);
        if ((sh & 0x7C00u) == 0x7C00u) {
            err = "non-finite Q8_0 scale in MHSP";
            return Status::InvalidRequest;
        }
        const __m256 vscale = _mm256_set1_ps(f16_bits_to_f32_fast(sh));
        const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2u));
        const __m128i lo16 = _mm256_castsi256_si128(q8);
        const __m128i hi16 = _mm256_extracti128_si256(q8, 1);
        const __m128i chunks[4] = {
            lo16,
            _mm_srli_si128(lo16, 8),
            hi16,
            _mm_srli_si128(hi16, 8),
        };
        uint8_t* out_p = dst_f16 + b * 64u;
        for (int c = 0; c < 4; ++c) {
            const __m256 f32 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(chunks[c])), vscale);
            const __m128i h16 = _mm256_cvtps_ph(f32, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(h16, f16_inf), f16_inf)) != 0) {
                err = "MHSP K/V value overflows FP16";
                return Status::InvalidRequest;
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_p + static_cast<size_t>(c) * 16u), h16);
        }
    }
    return Status::Ok;
}

__attribute__((target("avx2,f16c")))
static Status f16_to_q8_deinterleaved_avx2_f16c(const uint8_t* src_f16, size_t n_blocks,
                                                uint8_t* dst_q, uint16_t* dst_scales, std::string& err) {
    const __m128i f16_inf = _mm_set1_epi16(0x7C00);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* sp = src_f16 + b * 64u;
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 0u));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
        const __m128i h2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
        const __m128i h3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));

        const __m128i bad = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi16(_mm_and_si128(h0, f16_inf), f16_inf),
                         _mm_cmpeq_epi16(_mm_and_si128(h1, f16_inf), f16_inf)),
            _mm_or_si128(_mm_cmpeq_epi16(_mm_and_si128(h2, f16_inf), f16_inf),
                         _mm_cmpeq_epi16(_mm_and_si128(h3, f16_inf), f16_inf)));
        if (_mm_movemask_epi8(bad) != 0) {
            err = "non-finite F16 K/V value in MHSP";
            return Status::InvalidRequest;
        }

        const __m256 f0 = _mm256_cvtph_ps(h0);
        const __m256 f1 = _mm256_cvtph_ps(h1);
        const __m256 f2 = _mm256_cvtph_ps(h2);
        const __m256 f3 = _mm256_cvtph_ps(h3);

        __m256 am = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(f0, abs_mask), _mm256_and_ps(f1, abs_mask)),
            _mm256_max_ps(_mm256_and_ps(f2, abs_mask), _mm256_and_ps(f3, abs_mask)));
        __m128 am128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        am128 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
        am128 = _mm_max_ss(am128, _mm_shuffle_ps(am128, am128, 1));
        const float amax = _mm_cvtss_f32(am128);

        uint16_t sbits = 0;
        if (!f32_to_f16_finite_fast(amax / 127.0f, sbits)) {
            err = "MHSP K/V scale overflows FP16 for Tintero KvMode::Q8";
            return Status::InvalidRequest;
        }
        dst_scales[b] = sbits;
        const float sf = f16_bits_to_f32_fast(sbits);
        if (sf > 0.0f) {
            const __m256 vsf = _mm256_set1_ps(sf);
            // Direct FP32 division (matches spec/MHSP-v2.md; never reciprocal multiply).
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_div_ps(f0, vsf))));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_div_ps(f1, vsf))));
            const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_div_ps(f2, vsf))));
            const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_div_ps(f3, vsf))));
            // Pack 4x8 int32 -> 2x16 int16 -> 32 int8 (preserving lane order cleanly across 128-bit lanes).
            const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
            const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + b * 32u + 0u), _mm_packs_epi16(p0, p1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + b * 32u + 16u), _mm_packs_epi16(p2, p3));
        } else {
            std::memset(dst_q + b * 32u, 0, 32u);
        }
    }
    return Status::Ok;
}
#endif

static Status dequant_mkkv_tensor_to_f16(const uint8_t* data, size_t data_len,
                                         const uint8_t* scales_f16, size_t scales_len,
                                         mk_mkkv_quant_t quant, size_t n_elements,
                                         uint16_t* out_f16, std::string& err) {
    if (quant == MK_MKKV_QUANT_BF16) {
        if (data_len != n_elements * 2u || scales_len != 0u) {
            err = "MKKV BF16 buffer length mismatch";
            return Status::InvalidRequest;
        }
#if TINTERO_MK_X86_SIMD
        if (cpu_has_avx2_f16c()) {
            return bf16_to_f16_avx2_f16c(data, n_elements, out_f16, err);
        }
#endif
        for (size_t i = 0; i < n_elements; ++i) {
            const uint16_t b = read_u16_le_safe(data + i * 2u);
            if ((b & 0x7F80u) == 0x7F80u) {
                err = "non-finite MKKV BF16 value";
                return Status::InvalidRequest;
            }
            uint16_t h = 0;
            if (!f32_to_f16_finite_fast(bf16_bits_to_f32_fast(b), h)) {
                err = "MKKV value overflows IEEE FP16";
                return Status::InvalidRequest;
            }
            out_f16[i] = h;
        }
        return Status::Ok;
    }

    if ((n_elements % 32u) != 0u) {
        err = "MKKV quantized element count not divisible by 32";
        return Status::InvalidRequest;
    }
    const size_t n_groups = n_elements / 32u;
    if (scales_len != n_groups * 2u) {
        err = "MKKV scale buffer length mismatch";
        return Status::InvalidRequest;
    }

    if (quant == MK_MKKV_QUANT_INT8_G32) {
        if (data_len != n_elements) {
            err = "MKKV INT8 buffer length mismatch";
            return Status::InvalidRequest;
        }
#if TINTERO_MK_X86_SIMD
        if (cpu_has_avx2_f16c()) {
            return int8_g32_to_f16_avx2_f16c(data, scales_f16, n_groups, out_f16, err);
        }
#endif
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t s_bits = read_u16_le_safe(scales_f16 + g * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                err = "non-finite MKKV INT8 scale";
                return Status::InvalidRequest;
            }
            if ((s_bits & 0x8000u) != 0u) {
                err = "negative MKKV INT8 scale";
                return Status::InvalidRequest;
            }
            const float scale = f16_bits_to_f32_fast(s_bits);
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = static_cast<int8_t>(data[g * 32u + j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    err = "non-canonical MKKV INT8 element";
                    return Status::InvalidRequest;
                }
                uint16_t h = 0;
                if (!f32_to_f16_finite_fast(static_cast<float>(q) * scale, h)) {
                    err = "MKKV INT8 value overflows IEEE FP16";
                    return Status::InvalidRequest;
                }
                out_f16[g * 32u + j] = h;
            }
        }
        return Status::Ok;
    }

    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if (data_len != n_elements / 2u) {
            err = "MKKV INT4 buffer length mismatch";
            return Status::InvalidRequest;
        }
#if TINTERO_MK_X86_SIMD
        if (cpu_has_avx2_f16c()) {
            return int4_g32_to_f16_avx2_f16c(data, scales_f16, n_groups, out_f16, err);
        }
#endif
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t s_bits = read_u16_le_safe(scales_f16 + g * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                err = "non-finite MKKV INT4 scale";
                return Status::InvalidRequest;
            }
            const float scale = f16_bits_to_f32_fast(s_bits);
            for (size_t b = 0; b < 16u; ++b) {
                const uint8_t packed = data[g * 16u + b];
                const int lo = static_cast<int>(packed & 0x0Fu) - ((packed & 0x08u) ? 16 : 0);
                const int hi = static_cast<int>(packed >> 4u) - ((packed & 0x80u) ? 16 : 0);
                uint16_t h0 = 0, h1 = 0;
                if (!f32_to_f16_finite_fast(static_cast<float>(lo) * scale, h0) ||
                    !f32_to_f16_finite_fast(static_cast<float>(hi) * scale, h1)) {
                    err = "MKKV INT4 value overflows IEEE FP16";
                    return Status::InvalidRequest;
                }
                out_f16[g * 32u + b * 2u] = h0;
                out_f16[g * 32u + b * 2u + 1u] = h1;
            }
        }
        return Status::Ok;
    }

    err = "unsupported MKKV quantization kind";
    return Status::InvalidRequest;
}

static Status dequant_mkkv_chunk_to_f32(const uint8_t* data, const uint8_t* scales_f16,
                                        mk_mkkv_quant_t quant, size_t elem_offset,
                                        size_t count, float* out_f32, std::string& err) {
    if (quant == MK_MKKV_QUANT_BF16) {
        for (size_t i = 0; i < count; ++i) {
            const uint16_t b = read_u16_le_safe(data + (elem_offset + i) * 2u);
            if ((b & 0x7F80u) == 0x7F80u) {
                err = "non-finite MKKV BF16 value";
                return Status::InvalidRequest;
            }
            out_f32[i] = bf16_bits_to_f32_fast(b);
        }
        return Status::Ok;
    }
    const size_t g_start = elem_offset / 32u;
    const size_t n_groups = count / 32u;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const size_t gi = g_start + g;
            const uint16_t s_bits = read_u16_le_safe(scales_f16 + gi * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u || (s_bits & 0x8000u) != 0u) {
                err = "invalid MKKV INT8 scale";
                return Status::InvalidRequest;
            }
            const float scale = f16_bits_to_f32_fast(s_bits);
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = static_cast<int8_t>(data[gi * 32u + j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    err = "non-canonical MKKV INT8 element";
                    return Status::InvalidRequest;
                }
                const float v = static_cast<float>(q) * scale;
                if (!std::isfinite(v)) {
                    err = "non-finite MKKV INT8 value";
                    return Status::InvalidRequest;
                }
                out_f32[g * 32u + j] = v;
            }
        }
        return Status::Ok;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const size_t gi = g_start + g;
            const uint16_t s_bits = read_u16_le_safe(scales_f16 + gi * 2u);
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                err = "non-finite MKKV INT4 scale";
                return Status::InvalidRequest;
            }
            const float scale = f16_bits_to_f32_fast(s_bits);
            for (size_t b = 0; b < 16u; ++b) {
                const uint8_t packed = data[gi * 16u + b];
                const int lo = static_cast<int>(packed & 0x0Fu) - ((packed & 0x08u) ? 16 : 0);
                const int hi = static_cast<int>(packed >> 4u) - ((packed & 0x80u) ? 16 : 0);
                const float v0 = static_cast<float>(lo) * scale;
                const float v1 = static_cast<float>(hi) * scale;
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    err = "non-finite MKKV INT4 value";
                    return Status::InvalidRequest;
                }
                out_f32[g * 32u + b * 2u] = v0;
                out_f32[g * 32u + b * 2u + 1u] = v1;
            }
        }
        return Status::Ok;
    }
    err = "unsupported MKKV quantization kind";
    return Status::InvalidRequest;
}

static Status dequant_mkkv_keys_to_f16_chunked_rope(
    const mk_mkkv_layer_view_t& ml, size_t n_vecs, int64_t delta_pos,
    const RopeConfig& rope, uint16_t* out_f16, std::string& err) {
    const uint32_t hd = ml.head_dim;
    const uint32_t rd = rope.rot_dim;
    const size_t pairs = rd / 2u;
    const double dp = static_cast<double>(delta_pos) * rope.freq_scale;
    if (!std::isfinite(dp)) {
        err = "non-finite RoPE delta_pos * freq_scale";
        return Status::InvalidRequest;
    }
    const double denom = (rope.style == RopeStyle::Gemma4Proportional)
                             ? static_cast<double>(hd)
                             : static_cast<double>(rd);
    std::vector<double> cos_tbl(pairs), sin_tbl(pairs);
    for (size_t j = 0; j < pairs; ++j) {
        const double theta = dp * std::pow(rope.freq_base, -(2.0 * static_cast<double>(j)) / denom);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
            err = "non-finite RoPE trig table entry";
            return Status::InvalidRequest;
        }
        cos_tbl[j] = c;
        sin_tbl[j] = s;
    }

    // Small fixed chunk scratch buffer (<= 64 vectors) — avoids full-layer FP32 heap allocation.
    constexpr size_t kChunkVecs = 64u;
    const size_t chunk_cap = std::min(n_vecs, kChunkVecs);
    std::vector<float> chunk_f32(chunk_cap * hd);

    for (size_t v_base = 0; v_base < n_vecs; v_base += chunk_cap) {
        const size_t c_vecs = std::min(chunk_cap, n_vecs - v_base);
        const size_t elem_off = v_base * hd;
        const size_t c_elems = c_vecs * hd;
        const Status dst = dequant_mkkv_chunk_to_f32(
            ml.k_data, ml.k_scales_f16, ml.quant, elem_off, c_elems, chunk_f32.data(), err);
        if (dst != Status::Ok) return dst;

        for (size_t v = 0; v < c_vecs; ++v) {
            float* vec = chunk_f32.data() + v * hd;
            for (size_t j = 0; j < pairs; ++j) {
                size_t i0 = 0, i1 = 0;
                if (rope.style == RopeStyle::Gemma4Proportional) {
                    i0 = j;
                    i1 = j + (hd / 2u);
                } else if (rope.style == RopeStyle::Neox) {
                    i0 = j;
                    i1 = j + (rd / 2u);
                } else {
                    i0 = 2u * j;
                    i1 = 2u * j + 1u;
                }
                const double x0 = static_cast<double>(vec[i0]);
                const double x1 = static_cast<double>(vec[i1]);
                const double y0 = x0 * cos_tbl[j] - x1 * sin_tbl[j];
                const double y1 = x0 * sin_tbl[j] + x1 * cos_tbl[j];
                if (!std::isfinite(y0) || std::fabs(y0) > static_cast<double>(FLT_MAX) ||
                    !std::isfinite(y1) || std::fabs(y1) > static_cast<double>(FLT_MAX)) {
                    err = "non-finite rotated MKKV key";
                    return Status::InvalidRequest;
                }
                vec[i0] = static_cast<float>(y0);
                vec[i1] = static_cast<float>(y1);
            }
            uint16_t* dst_vec = out_f16 + (v_base + v) * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                uint16_t h = 0;
                if (!f32_to_f16_finite_fast(vec[d], h)) {
                    err = "rotated MKKV key overflows IEEE FP16";
                    return Status::InvalidRequest;
                }
                dst_vec[d] = h;
            }
        }
    }
    return Status::Ok;
}

static Status convert_q8_0_to_f16_blocks(const uint8_t* src, size_t n_blocks,
                                         uint8_t* dst_f16, std::string& err) {
#if TINTERO_MK_X86_SIMD
    if (cpu_has_avx2_f16c()) {
        return q8_0_to_f16_avx2_f16c(src, n_blocks, dst_f16, err);
    }
#endif
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = src + b * 34u;
        const uint16_t sh = read_u16_le_safe(bp);
        if ((sh & 0x7C00u) == 0x7C00u) {
            err = "non-finite Q8_0 scale in MHSP";
            return Status::InvalidRequest;
        }
        const float sc = f16_bits_to_f32_fast(sh);
        uint8_t* out_p = dst_f16 + b * 64u;
        for (size_t j = 0; j < 32u; ++j) {
            const float v = sc * static_cast<float>(static_cast<int8_t>(bp[2u + j]));
            uint16_t h = 0;
            if (!f32_to_f16_finite_fast(v, h)) {
                err = "MHSP K/V value overflows FP16";
                return Status::InvalidRequest;
            }
            write_u16_le_safe(out_p + j * 2u, h);
        }
    }
    return Status::Ok;
}

static Status convert_f16_to_q8_deinterleaved_blocks(const uint8_t* src_f16, size_t n_blocks,
                                                     uint8_t* dst_q, uint16_t* dst_scales, std::string& err) {
#if TINTERO_MK_X86_SIMD
    if (cpu_has_avx2_f16c()) {
        return f16_to_q8_deinterleaved_avx2_f16c(src_f16, n_blocks, dst_q, dst_scales, err);
    }
#endif
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* sp = src_f16 + b * 64u;
        float blk[32];
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            const uint16_t h = read_u16_le_safe(sp + j * 2u);
            if ((h & 0x7C00u) == 0x7C00u) {
                err = "non-finite F16 K/V value in MHSP";
                return Status::InvalidRequest;
            }
            const float v = f16_bits_to_f32_fast(h);
            blk[j] = v;
            amax = std::fmax(amax, std::fabs(v));
        }
        uint16_t sbits = 0;
        if (!f32_to_f16_finite_fast(amax / 127.0f, sbits)) {
            err = "MHSP K/V scale overflows FP16 for Tintero KvMode::Q8";
            return Status::InvalidRequest;
        }
        dst_scales[b] = sbits;
        const float sf = f16_bits_to_f32_fast(sbits);
        uint8_t* dq = dst_q + b * 32u;
        if (sf > 0.0f) {
            for (size_t j = 0; j < 32u; ++j) {
                const long r = std::lrintf(blk[j] / sf);
                const int q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                dq[j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        } else {
            std::memset(dq, 0, 32u);
        }
    }
    return Status::Ok;
}

static void convert_q8_deinterleaved_to_f16_blocks(const uint8_t* src_q, const uint16_t* src_scales,
                                                   size_t n_blocks, uint8_t* dst_f16) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float sc = f16_bits_to_f32_fast(src_scales[b]);
        const uint8_t* sq = src_q + b * 32u;
        uint8_t* out_p = dst_f16 + b * 64u;
        for (size_t j = 0; j < 32u; ++j) {
            const uint16_t h = f32_to_f16_bits(sc * static_cast<float>(static_cast<int8_t>(sq[j])));
            write_u16_le_safe(out_p + j * 2u, h);
        }
    }
}

static void convert_f16_to_q8_0_interleaved_blocks(const uint8_t* src_f16, size_t n_blocks,
                                                   uint8_t* dst_q8_0) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* sp = src_f16 + b * 64u;
        float blk[32];
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            const float v = f16_bits_to_f32_fast(read_u16_le_safe(sp + j * 2u));
            blk[j] = v;
            amax = std::fmax(amax, std::fabs(v));
        }
        const uint16_t sh = f32_to_f16_bits(amax / 127.0f);
        uint8_t* dp = dst_q8_0 + b * 34u;
        write_u16_le_safe(dp, sh);
        const float sf = f16_bits_to_f32_fast(sh);
        if (sf > 0.0f) {
            for (size_t j = 0; j < 32u; ++j) {
                const long r = std::lrintf(blk[j] / sf);
                const int q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                dp[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        } else {
            std::memset(dp + 2u, 0, 32u);
        }
    }
}

static bool decode_mk_str_hex32(const mk_str_t& s, uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
    if (!s.ptr) return false;
    size_t lo = 0;
    size_t hi = s.len;
    while (lo < hi && (s.ptr[lo] == ' ' || s.ptr[lo] == '\t' || s.ptr[lo] == '\r' || s.ptr[lo] == '\n')) ++lo;
    while (hi > lo && (s.ptr[hi - 1u] == ' ' || s.ptr[hi - 1u] == '\t' || s.ptr[hi - 1u] == '\r' || s.ptr[hi - 1u] == '\n')) --hi;
    if ((hi - lo) != 64u) return false;
    char tmp[65];
    std::memcpy(tmp, s.ptr + lo, 64u);
    tmp[64] = '\0';
    return mk_hex_decode_32(tmp, out_digest) == MK_OK;
}

Status verify_hybrid_envelope_fps(const mk_hybrid_envelope_t& env,
                                  const Policy& policy,
                                  std::string& err) {
    auto check_fp = [&](const std::string& want_hex, const uint8_t got[MK_SHA256_BYTES], const char* label) -> bool {
        if (want_hex.empty()) return true;
        uint8_t want[MK_SHA256_BYTES];
        if (want_hex.size() != 64u || mk_hex_decode_32(want_hex.c_str(), want) != MK_OK) {
            err = std::string("invalid policy ") + label;
            return false;
        }
        if (!mk_ct_eq(got, want, MK_SHA256_BYTES)) {
            err = std::string("hybrid envelope ") + label + " mismatch";
            return false;
        }
        return true;
    };
    if (!check_fp(policy.expected_model_fingerprint, env.model_fingerprint, "model_fingerprint") ||
        !check_fp(policy.expected_tokenizer_fingerprint, env.tokenizer_fingerprint, "tokenizer_fingerprint") ||
        !check_fp(policy.expected_adapter_fingerprint, env.adapter_fingerprint, "adapter_fingerprint")) {
        return Status::SecurityViolation;
    }
    return Status::Ok;
}

Format detect_format(const uint8_t* data, size_t len) noexcept {
    if (!data || len < 4u) return Format::Unknown;
    if (std::memcmp(data, "MKKV", 4) == 0) return Format::Mkkv;
    if (std::memcmp(data, "MHSP", 4) == 0) return Format::Mhsp;
    if (std::memcmp(data, "CHSP", 4) == 0) return Format::Chsp;
    return Format::Unknown;
}

bool mkkv_scope_is_global_only(mk_mkkv_scope_t scope) noexcept {
    return scope == MK_SCOPE_FA_5_11_17_23 ||
           scope == MK_SCOPE_DONOR_23_ONLY ||
           scope == MK_SCOPE_GENERIC_GLOBAL;
}

mk_rope_style_t to_mk_rope_style(RopeStyle s) noexcept {
    switch (s) {
        case RopeStyle::None: return MK_ROPE_NONE;
        case RopeStyle::Norm: return MK_ROPE_NORM;
        case RopeStyle::Neox: return MK_ROPE_NEOX;
        case RopeStyle::Gemma4Proportional: return MK_ROPE_PROPORTIONAL;
    }
    return MK_ROPE_NONE;
}

}  // namespace

const char* status_name(Status st) noexcept {
    switch (st) {
        case Status::Ok: return "ok";
        case Status::Disabled: return "disabled";
        case Status::InvalidRequest: return "invalid_request";
        case Status::SecurityViolation: return "security_violation";
        case Status::UnsupportedArchitecture: return "unsupported_architecture";
        case Status::CapacityExceeded: return "capacity_exceeded";
        case Status::IoError: return "io_error";
    }
    return "unknown";
}

bool load_hmac_key_file(const std::string& path,
                        std::string& out_key,
                        std::string& err) {
    out_key.clear();
    err.clear();
    if (path.empty() || has_embedded_nul(path)) {
        err = "empty or invalid HMAC key file path";
        return false;
    }
#if defined(_WIN32)
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open HMAC key file";
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
#else
    int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        err = std::string("cannot open HMAC key file: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        err = std::string("fstat failed on HMAC key file: ") + std::strerror(e);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "HMAC key path is not a regular file";
        return false;
    }
    if ((st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "HMAC key file must not be accessible to group or other (chmod 0600)";
        return false;
    }
    if (st.st_size <= 0 || st.st_size > 65536) {
        ::close(fd);
        err = "HMAC key file size must be in [1, 65536] bytes";
        return false;
    }
    std::string raw;
    raw.reserve(static_cast<size_t>(st.st_size));
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = std::string("read failed on HMAC key file: ") + std::strerror(e);
            return false;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > 65536u) {
            ::close(fd);
            err = "HMAC key file exceeds 64 KiB limit";
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
#endif
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) raw.pop_back();
    if (raw.empty()) {
        err = "HMAC key file is empty";
        return false;
    }
    out_key = std::move(raw);
    return true;
}

bool base64_decode(const std::string& b64, size_t max_bytes,
                   std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (b64.empty() || (b64.size() % 4u) != 0u) {
        err = "invalid base64 length";
        return false;
    }
    const size_t est = (b64.size() / 4u) * 3u;
    if (est > max_bytes + 2u) {
        err = "base64 payload exceeds maximum inline byte limit";
        return false;
    }
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.reserve(est);
    for (size_t i = 0; i < b64.size(); i += 4u) {
        const unsigned char c0 = static_cast<unsigned char>(b64[i]);
        const unsigned char c1 = static_cast<unsigned char>(b64[i + 1u]);
        const unsigned char c2 = static_cast<unsigned char>(b64[i + 2u]);
        const unsigned char c3 = static_cast<unsigned char>(b64[i + 3u]);
        const int v0 = kDec[c0], v1 = kDec[c1];
        if (v0 < 0 || v1 < 0) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        const bool pad2 = (c2 == '=');
        const bool pad3 = (c3 == '=');
        if ((pad2 || pad3) && (i + 4u != b64.size())) {
            out.clear();
            err = "unexpected base64 padding before end";
            return false;
        }
        if (pad2 && !pad3) {
            out.clear();
            err = "malformed base64 padding";
            return false;
        }
        const int v2 = pad2 ? 0 : kDec[c2];
        const int v3 = pad3 ? 0 : kDec[c3];
        if (v2 < 0 || v3 < 0) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
        if (!pad2) out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
        if (!pad3) out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
        if (out.size() > max_bytes) {
            out.clear();
            err = "decoded base64 payload exceeds maximum inline byte limit";
            return false;
        }
    }
    return !out.empty();
}

std::string compute_cache_salt(const std::string& tenant_id,
                               int64_t pos_offset,
                               const std::string& system_prompt_sha256,
                               const std::string& vo_basis_sha256,
                               const std::vector<std::string>& page_sha256_list) {
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll) return {};
    if (has_embedded_nul(tenant_id) || has_embedded_nul(system_prompt_sha256) || has_embedded_nul(vo_basis_sha256)) {
        return {};
    }
    std::vector<const char*> ptrs;
    ptrs.reserve(page_sha256_list.size());
    for (const auto& s : page_sha256_list) {
        if (has_embedded_nul(s)) return {};
        ptrs.push_back(s.c_str());
    }
    char out_salt[MK_CACHE_SALT_BUF_LEN]{};
    const mk_status_t st = mk_derive_cache_salt(
        tenant_id.c_str(),
        static_cast<uint32_t>(pos_offset),
        system_prompt_sha256.empty() ? nullptr : system_prompt_sha256.c_str(),
        vo_basis_sha256.empty() ? nullptr : vo_basis_sha256.c_str(),
        ptrs.empty() ? nullptr : ptrs.data(),
        ptrs.size(),
        out_salt);
    if (st != MK_OK) return {};
    return std::string(out_salt);
}

Status apply_model_dir_base_fingerprint(const std::string& model_dir,
                                        Policy& policy,
                                        std::string& err) {
    err.clear();
    if (model_dir.empty()) return Status::Ok;
#if defined(__unix__) || defined(__APPLE__)
    const std::string full = model_dir + "/mindfall_base_fingerprint.json";
    struct stat st{};
    if (::lstat(full.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) return Status::Ok;
        err = "cannot stat serving model mindfall_base_fingerprint.json";
        return Status::SecurityViolation;
    }
    if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        err = "serving model mindfall_base_fingerprint.json must be a regular non-symlink file";
        return Status::SecurityViolation;
    }
#endif
    MkBufGuard buf;
    size_t len = 0;
    const mk_status_t rst = mk_read_file_confined(
        model_dir.c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &buf.ptr, &len);
    if (rst == MK_ERR_IO) return Status::Ok;
    if (rst != MK_OK) {
        err = std::string("serving model mindfall_base_fingerprint.json rejected: ") + mk_status_str(rst);
        return Status::SecurityViolation;
    }
    BaseFpGuard bfp;
    const mk_status_t pst = mk_base_fingerprint_parse(buf.ptr, len, /*require_schema=*/1, &bfp.fp);
    if (pst != MK_OK) {
        err = std::string("serving model mindfall_base_fingerprint.json invalid: ") + mk_status_str(pst);
        return Status::SecurityViolation;
    }
    bfp.active = true;
    std::string vo_basis;
    if (!bfp.fp.has_vo_basis_sha256 || !bfp.fp.vo_basis_sha256.ptr ||
        !check_hex64_str(std::string(bfp.fp.vo_basis_sha256.ptr, bfp.fp.vo_basis_sha256.len), vo_basis)) {
        err = "serving model mindfall_base_fingerprint.json missing valid vo_basis_sha256";
        return Status::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string want;
        if (!check_hex64_str(policy.expected_base_fingerprint, want) ||
            !mk_ct_eq(want.c_str(), vo_basis.c_str(), 64)) {
            err = "configured expected_base_fingerprint conflicts with serving model mindfall_base_fingerprint.json";
            return Status::SecurityViolation;
        }
    } else {
        policy.expected_base_fingerprint = vo_basis;
    }
    policy.require_base_fingerprint = true;
    if (bfp.fp.has_is_oscar_rv_folded) {
        const bool folded = bfp.fp.is_oscar_rv_folded != 0u;
        if (policy.check_is_oscar_rv_folded && policy.expected_is_oscar_rv_folded != folded) {
            err = "configured expected_is_oscar_rv_folded conflicts with serving model mindfall_base_fingerprint.json";
            return Status::SecurityViolation;
        }
        policy.check_is_oscar_rv_folded = true;
        policy.expected_is_oscar_rv_folded = folded;
    }
    return Status::Ok;
}

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    const uint8_t* p = data;
    size_t rem = len;
    while (rem >= 8u) {
        const uint32_t lo = read_u32_le_safe(p);
        const uint32_t hi = read_u32_le_safe(p + 4u);
        c ^= lo;
        c = kCrc32Tables[7][c & 0xFFu] ^
            kCrc32Tables[6][(c >> 8u) & 0xFFu] ^
            kCrc32Tables[5][(c >> 16u) & 0xFFu] ^
            kCrc32Tables[4][c >> 24u] ^
            kCrc32Tables[3][hi & 0xFFu] ^
            kCrc32Tables[2][(hi >> 8u) & 0xFFu] ^
            kCrc32Tables[1][(hi >> 16u) & 0xFFu] ^
            kCrc32Tables[0][hi >> 24u];
        p += 8u;
        rem -= 8u;
    }
    while (rem > 0u) {
        c = kCrc32Tables[0][(c ^ *p++) & 0xFFu] ^ (c >> 8u);
        --rem;
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t crc32(const uint8_t* data, size_t len) noexcept {
    return crc32_update(0u, data, len);
}

void sha256(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept {
    FastSha256Ctx ctx;
    ctx.init(true);
    ctx.update(data, len);
    ctx.final(out_digest);
}

void sha256_scalar(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept {
    FastSha256Ctx ctx;
    ctx.init(false);
    ctx.update(data, len);
    ctx.final(out_digest);
}

bool sha256_hw_accelerated() noexcept {
    return sha256_hw_available();
}

uint64_t isolation_tag(const std::string& isolation_salt) noexcept {
    if (isolation_salt.empty()) return 0;
    uint8_t d[MK_SHA256_BYTES];
    sha256(reinterpret_cast<const uint8_t*>(isolation_salt.data()), isolation_salt.size(), d);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(d[i]) << (8 * i));
    return v == 0 ? 1ull : v;
}

std::string escape_standard_salt(const std::string& caller_salt) {
    if (caller_salt.empty()) return caller_salt;
    if (has_embedded_nul(caller_salt)) {
        if (caller_salt.rfind("mongrelkv:", 0) == 0) {
            return "standard:" + caller_salt;
        }
        return caller_salt;
    }
    std::string out(caller_salt.size() + 32u, '\0');
    size_t out_len = 0;
    if (mk_escape_standard_cache_salt(caller_salt.c_str(), out.data(), out.size(), &out_len) == MK_OK) {
        out.resize(out_len);
        return out;
    }
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
        return "standard:" + caller_salt;
    }
    return caller_salt;
}

// ---- TOCTOU-safe digest-keyed validation cache & opt-in immutable path cache ----
namespace {

struct DigestCacheEntry {
    std::string key;
    bool has_manifest = false;
    std::string observed_sp;
    std::string observed_vo;
    bool has_obs_folded = false;
    bool obs_folded = false;
    bool has_obs_origin = false;
    uint32_t obs_origin = 0;
    std::string manifest_model_fp;
    int64_t valid_from_ts = 0;
    int64_t valid_to_ts = 0;
    bool has_mkkv_local_checked = false;
    bool mkkv_has_local = false;
};

struct PathCacheEntry {
    std::string cache_key;
    std::string page_path;
    Format format = Format::Unknown;
    std::vector<uint8_t> wire_bytes;
    std::string sha256_hex;
    uint32_t crc32 = 0;
    bool has_manifest = false;
    std::vector<uint8_t> manifest_bytes;
    std::string manifest_sha256_hex;
    bool has_raw_sidecar = false;
    std::vector<uint8_t> raw_sidecar_bytes;
    std::string raw_sha256_hex;
    size_t total_bytes = 0;
};

struct ValidationCacheStore {
    static constexpr size_t kMaxDigestEntries = 256u;

    std::mutex mu;
    std::list<DigestCacheEntry> digest_lru;
    std::unordered_map<std::string, std::list<DigestCacheEntry>::iterator> digest_index;

    std::list<PathCacheEntry> path_lru;
    std::unordered_map<std::string, std::list<PathCacheEntry>::iterator> path_index;
    size_t path_bytes = 0;

    PageCacheStats stats;

    void evict_path_to_fit_locked(size_t max_entries, size_t max_bytes, size_t need_bytes) {
        while (!path_lru.empty() &&
               (path_lru.size() >= max_entries || path_bytes + need_bytes > max_bytes)) {
            const auto& back = path_lru.back();
            path_bytes -= back.total_bytes;
            path_index.erase(back.cache_key);
            path_lru.pop_back();
        }
        stats.path_cache_entries = path_lru.size();
        stats.path_cache_bytes = path_bytes;
    }
};

ValidationCacheStore& validation_caches() {
    static ValidationCacheStore store;
    return store;
}

std::string sha256_hex_of(const uint8_t* data, size_t len) {
    uint8_t d[MK_SHA256_BYTES];
    sha256(data, len, d);
    char hex[65];
    mk_hex_encode(d, MK_SHA256_BYTES, hex);
    return std::string(hex, 64u);
}

std::string make_allowed_dirs_key(const std::vector<std::string>& dirs) {
    std::string out;
    for (const auto& d : dirs) {
        out.append(std::to_string(d.size()));
        out.push_back(':');
        out.append(d);
        out.push_back('|');
    }
    return out;
}

std::string make_digest_cache_key(Format fmt,
                                  const std::string& page_sha,
                                  uint32_t page_crc,
                                  bool has_manifest,
                                  const std::string& manifest_sha,
                                  bool has_raw,
                                  const std::string& raw_sha,
                                  bool hmac_active,
                                  const std::string& hmac_key_sha) {
    std::string k;
    k.reserve(256u);
    k.push_back(static_cast<char>('0' + static_cast<int>(fmt)));
    k.push_back(':');
    k.append(page_sha);
    k.push_back(':');
    char crc_buf[16];
    std::snprintf(crc_buf, sizeof(crc_buf), "%08x", page_crc);
    k.append(crc_buf);
    k.push_back(':');
    k.push_back(has_manifest ? '1' : '0');
    k.push_back(':');
    k.append(manifest_sha);
    k.push_back(':');
    k.push_back(has_raw ? '1' : '0');
    k.push_back(':');
    k.append(raw_sha);
    k.push_back(':');
    k.push_back(hmac_active ? '1' : '0');
    k.push_back(':');
    k.append(hmac_key_sha);
    return k;
}

Status validate_recurrent_wire_in_place(const uint8_t* data,
                                        size_t data_len,
                                        size_t n_elements,
                                        mk_hybrid_recurrent_quant_t quant,
                                        std::string& err) {
    size_t exp_len = 0u;
    const mk_status_t lst = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (lst != MK_OK) {
        err = std::string("invalid MHSP recurrent length: ") + mk_status_str(lst);
        return map_mk_status(lst);
    }
    if (data_len != exp_len) {
        err = "MHSP recurrent wire byte length mismatch";
        return Status::InvalidRequest;
    }
    if (quant == MK_RECURRENT_FP32) {
        for (size_t i = 0; i < n_elements; ++i) {
            float v = 0.0f;
            std::memcpy(&v, data + i * 4u, sizeof(v));
            if (!std::isfinite(v)) {
                err = "MHSP FP32 GDN state contains non-finite value";
                return Status::InvalidRequest;
            }
        }
        return Status::Ok;
    }
    if (quant == MK_RECURRENT_BF16) {
        for (size_t i = 0; i < n_elements; ++i) {
            const uint16_t bits = read_u16_le_safe(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "MHSP BF16 GDN state contains non-finite value";
                return Status::InvalidRequest;
            }
        }
        return Status::Ok;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t cursor = 0u;
        size_t remaining = n_elements;
        while (remaining > 0u) {
            const size_t group_len = std::min<size_t>(remaining, MK_HYBRID_GROUP_SIZE);
            const uint16_t s_bits = read_u16_le_safe(data + cursor);
            cursor += 2u;
            if ((s_bits & 0x8000u) != 0u || (s_bits & 0x7C00u) == 0x7C00u) {
                err = "MHSP INT8_G32 GDN scale is negative or non-finite";
                return Status::InvalidRequest;
            }
            const float scale = f16_bits_to_f32_fast(s_bits);
            for (size_t j = 0; j < group_len; ++j) {
                const int8_t q = static_cast<int8_t>(data[cursor + j]);
                if (q == INT8_MIN || (s_bits == 0u && q != 0)) {
                    err = "MHSP INT8_G32 GDN quantized element violates canonical contract";
                    return Status::InvalidRequest;
                }
                const float v = static_cast<float>(q) * scale;
                if (!std::isfinite(v)) {
                    err = "MHSP INT8_G32 GDN state overflows finite FP32";
                    return Status::InvalidRequest;
                }
            }
            cursor += group_len;
            remaining -= group_len;
        }
        return Status::Ok;
    }
    err = "unsupported MHSP recurrent quantization mode";
    return Status::InvalidRequest;
}

}  // namespace

PageCacheStats get_page_cache_stats() noexcept {
    auto& vc = validation_caches();
    std::lock_guard<std::mutex> lk(vc.mu);
    return vc.stats;
}

void invalidate_immutable_path_cache(const std::string& page_path) {
    auto& vc = validation_caches();
    std::lock_guard<std::mutex> lk(vc.mu);
    if (page_path.empty()) {
        if (!vc.path_lru.empty()) {
            vc.stats.path_cache_invalidations += vc.path_lru.size();
        }
        vc.path_index.clear();
        vc.path_lru.clear();
        vc.path_bytes = 0;
    } else {
        for (auto it = vc.path_lru.begin(); it != vc.path_lru.end();) {
            if (it->page_path == page_path) {
                vc.path_bytes -= it->total_bytes;
                vc.path_index.erase(it->cache_key);
                it = vc.path_lru.erase(it);
                ++vc.stats.path_cache_invalidations;
            } else {
                ++it;
            }
        }
    }
    vc.stats.path_cache_entries = vc.path_lru.size();
    vc.stats.path_cache_bytes = vc.path_bytes;
}

void clear_validation_caches() {
    auto& vc = validation_caches();
    std::lock_guard<std::mutex> lk(vc.mu);
    vc.digest_index.clear();
    vc.digest_lru.clear();
    vc.path_index.clear();
    vc.path_lru.clear();
    vc.path_bytes = 0;
    vc.stats = PageCacheStats{};
}

Status load_and_verify(const Policy& policy,
                       const LoadRequest& req,
                       LoadedPage& out,
                       std::string& err) {
    err.clear();
    if (!policy.enabled()) {
        err = "MongrelKV is disabled; enable via --enable-mongrel-kv-dir";
        return Status::Disabled;
    }
    if (req.pos_offset < 0 || req.pos_offset > 0xFFFFFFFFll) {
        err = "mongrel_kv_pos_offset must be a non-negative 32-bit integer";
        return Status::InvalidRequest;
    }
    if (!is_safe_id(req.tenant_id)) {
        err = "mongrel_kv_tenant must be 1..128 safe identifier characters";
        return Status::InvalidRequest;
    }

    const size_t max_page = std::min(policy.max_page_bytes, static_cast<size_t>(256u * 1024u * 1024u));
    std::vector<uint8_t> page_bytes;
    std::vector<uint8_t> manifest_bytes;
    std::vector<uint8_t> raw_sidecar_bytes;
    bool has_manifest = false;
    int has_raw_sidecar = 0;

    Format fmt = Format::Unknown;
    uint32_t actual_crc = 0;
    std::string actual_sha_str;
    std::string manifest_sha_str;
    std::string raw_sha_str;
    bool from_path_cache = false;
    std::string path_cache_key;

    if (req.is_inline) {
        if (!policy.allow_inline_pages) {
            err = "inline MongrelKV payloads are disabled (--mongrel-kv-allow-inline required)";
            return Status::SecurityViolation;
        }
        if (policy.manifest_required()) {
            err = "inline payloads lack verified sidecar manifest provenance required by security policy";
            return Status::SecurityViolation;
        }
        const size_t cap = std::min(policy.max_inline_bytes, max_page);
        if (req.inline_bytes.empty() || req.inline_bytes.size() > cap) {
            err = "inline MongrelKV payload empty or exceeds max_inline_bytes";
            return Status::CapacityExceeded;
        }
        page_bytes = req.inline_bytes;
    } else {
        if (policy.allowed_dirs.empty()) {
            err = "MongrelKV disk loading is disabled (--enable-mongrel-kv-dir required)";
            return Status::SecurityViolation;
        }
        if (!validate_relative_path(req.page_path)) {
            err = "MongrelKV page path rejected (must be clean relative path without traversal or NUL)";
            return Status::SecurityViolation;
        }
        if (policy.immutable_page_cache && policy.max_path_cache_entries > 0u && policy.max_path_cache_bytes > 0u) {
            path_cache_key = make_allowed_dirs_key(policy.allowed_dirs) + "#" + req.page_path;
            auto& vc = validation_caches();
            std::lock_guard<std::mutex> lk(vc.mu);
            auto it = vc.path_index.find(path_cache_key);
            if (it != vc.path_index.end()) {
                vc.path_lru.splice(vc.path_lru.begin(), vc.path_lru, it->second);
                const PathCacheEntry& pe = *it->second;
                if (pe.wire_bytes.size() > max_page ||
                    (pe.has_raw_sidecar && pe.raw_sidecar_bytes.size() > max_page)) {
                    err = "MongrelKV page or sidecar exceeds size limit";
                    return Status::CapacityExceeded;
                }
                page_bytes = pe.wire_bytes;
                fmt = pe.format;
                actual_sha_str = pe.sha256_hex;
                actual_crc = pe.crc32;
                has_manifest = pe.has_manifest;
                if (has_manifest) {
                    manifest_bytes = pe.manifest_bytes;
                    manifest_sha_str = pe.manifest_sha256_hex;
                }
                has_raw_sidecar = pe.has_raw_sidecar ? 1 : 0;
                if (pe.has_raw_sidecar) {
                    raw_sidecar_bytes = pe.raw_sidecar_bytes;
                    raw_sha_str = pe.raw_sha256_hex;
                }
                from_path_cache = true;
                ++vc.stats.path_cache_hits;
            } else {
                ++vc.stats.path_cache_misses;
            }
        }
        if (!from_path_cache) {
            bool found = false;
            Status last_st = Status::InvalidRequest;
            std::string last_err;
            for (const auto& dir : policy.allowed_dirs) {
                // Read page + sibling .manifest.json + sibling .raw from ONE pinned parent dirfd (TOCTOU-free).
                BundleGuard bg;
                const mk_status_t st = mk_read_confined_bundle(dir.c_str(), req.page_path.c_str(), max_page, &bg.bundle);
                if (st == MK_OK) {
                    bg.active = true;
                    page_bytes.assign(bg.bundle.page_bytes, bg.bundle.page_bytes + bg.bundle.page_len);
                    if (bg.bundle.has_manifest && bg.bundle.manifest_json) {
                        manifest_bytes.assign(bg.bundle.manifest_json, bg.bundle.manifest_json + bg.bundle.manifest_len);
                        has_manifest = true;
                    }
                    if (bg.bundle.has_raw && bg.bundle.raw_bytes) {
                        raw_sidecar_bytes.assign(bg.bundle.raw_bytes, bg.bundle.raw_bytes + bg.bundle.raw_len);
                        has_raw_sidecar = 1;
                    }
                    found = true;
                    break;
                }
                if (st == MK_ERR_SECURITY) {
                    err = "confined bundle open rejected (symlink/FIFO/non-regular/traversal)";
                    return Status::SecurityViolation;
                }
                if (st == MK_ERR_SIZE_LIMIT) {
                    err = "MongrelKV page or sidecar exceeds size limit";
                    return Status::CapacityExceeded;
                }
                last_st = Status::IoError;
                last_err = std::string("MongrelKV page read failed: ") + mk_status_str(st);
            }
            if (!found) {
                err = last_err.empty() ? ("MongrelKV page not found: " + req.page_path) : last_err;
                return last_st;
            }
        }
        if (policy.manifest_required() && !has_manifest) {
            err = "manifest provenance is required by security policy (manifest-less page rejected fail closed)";
            return Status::SecurityViolation;
        }
    }

    if (!from_path_cache) {
        fmt = detect_format(page_bytes.data(), page_bytes.size());
        if (fmt == Format::Unknown) {
            err = "unrecognized MongrelKV magic (expected MKKV, MHSP, or CHSP)";
            return Status::InvalidRequest;
        }
        actual_crc = crc32(page_bytes.data(), page_bytes.size());
        actual_sha_str = sha256_hex_of(page_bytes.data(), page_bytes.size());
        if (has_manifest) {
            manifest_sha_str = sha256_hex_of(manifest_bytes.data(), manifest_bytes.size());
        }
        if (has_raw_sidecar) {
            raw_sha_str = sha256_hex_of(raw_sidecar_bytes.data(), raw_sidecar_bytes.size());
        }
    }

    // Fail-closed per-request integrity pins (enforced on BOTH cache hits and misses).
    if (req.check_crc32 && actual_crc != req.expected_crc32) {
        err = "MongrelKV CRC32 mismatch";
        return Status::SecurityViolation;
    }
    if (!req.expected_sha256.empty()) {
        std::string want_sha;
        if (!check_hex64_str(req.expected_sha256, want_sha)) {
            err = "invalid expected_sha256 format";
            return Status::InvalidRequest;
        }
        if (!mk_ct_eq(actual_sha_str.c_str(), want_sha.c_str(), 64)) {
            err = "MongrelKV SHA-256 mismatch";
            return Status::SecurityViolation;
        }
    }

    std::string observed_sp;
    std::string observed_vo;
    bool has_obs_folded = false;
    bool obs_folded = false;
    bool has_obs_origin = false;
    uint32_t obs_origin = 0;
    std::string manifest_model_fp;
    int64_t valid_from_ts = 0;
    int64_t valid_to_ts = 0;
    bool has_mkkv_local_checked = false;
    bool mkkv_has_local = false;

    const bool hmac_active = policy.require_hmac || !policy.hmac_key.empty();
    if (has_manifest && hmac_active && policy.hmac_key.empty()) {
        err = "empty HMAC key rejected fail closed";
        return Status::SecurityViolation;
    }
    std::string hmac_key_sha;
    if (has_manifest && hmac_active) {
        hmac_key_sha = sha256_hex_of(reinterpret_cast<const uint8_t*>(policy.hmac_key.data()), policy.hmac_key.size());
    }
    const std::string digest_key = make_digest_cache_key(
        fmt, actual_sha_str, actual_crc, has_manifest, manifest_sha_str,
        has_raw_sidecar != 0, raw_sha_str, hmac_active, hmac_key_sha);

    bool digest_hit = false;
    {
        auto& vc = validation_caches();
        std::lock_guard<std::mutex> lk(vc.mu);
        auto it = vc.digest_index.find(digest_key);
        if (it != vc.digest_index.end()) {
            vc.digest_lru.splice(vc.digest_lru.begin(), vc.digest_lru, it->second);
            const DigestCacheEntry& de = *it->second;
            observed_sp = de.observed_sp;
            observed_vo = de.observed_vo;
            has_obs_folded = de.has_obs_folded;
            obs_folded = de.obs_folded;
            has_obs_origin = de.has_obs_origin;
            obs_origin = de.obs_origin;
            manifest_model_fp = de.manifest_model_fp;
            valid_from_ts = de.valid_from_ts;
            valid_to_ts = de.valid_to_ts;
            has_mkkv_local_checked = de.has_mkkv_local_checked;
            mkkv_has_local = de.mkkv_has_local;
            digest_hit = true;
            ++vc.stats.digest_cache_hits;
        } else {
            ++vc.stats.digest_cache_misses;
        }
    }

    if (has_manifest && !digest_hit) {
        std::string norm_sp, norm_vo;
        if (!policy.expected_system_prompt_sha256.empty() &&
            !check_hex64_str(policy.expected_system_prompt_sha256, norm_sp)) {
            err = "invalid policy expected_system_prompt_sha256";
            return Status::SecurityViolation;
        }
        if (!policy.expected_base_fingerprint.empty() &&
            !check_hex64_str(policy.expected_base_fingerprint, norm_vo)) {
            err = "invalid policy expected_base_fingerprint";
            return Status::SecurityViolation;
        }

        // Decode hybrid envelope up front (header-only, zero tensor unpack) for manifest cross-checks.
        const bool is_hybrid = (fmt == Format::Mhsp || fmt == Format::Chsp);
        mk_hybrid_envelope_t hyb_env{};
        if (is_hybrid) {
            const mk_status_t hst = mk_hybrid_envelope_decode(page_bytes.data(), page_bytes.size(), &hyb_env);
            if (hst != MK_OK) {
                err = std::string("hybrid envelope decode failed: ") + mk_status_str(hst);
                return Status::SecurityViolation;
            }
        }

        // Canonical strict closed-schema manifest parse from <mongrelkv.h>, using our hardware-accelerated
        // SHA-256 for HMAC and .raw/page binding without re-hashing page_bytes for CRC32/SHA-256.
        ManifestGuard mg;
        const mk_status_t pst = mk_manifest_parse(manifest_bytes.data(), manifest_bytes.size(), &mg.manifest);
        if (pst != MK_OK) {
            err = std::string("canonical manifest parse failed: ") + mk_status_str(pst);
            return Status::SecurityViolation;
        }
        mg.active = true;

        if (mg.manifest.has_enable_thinking && mg.manifest.enable_thinking != 0u) {
            err = "manifest enable_thinking must be absent, null, or false";
            return Status::SecurityViolation;
        }
        if (is_hybrid && mg.manifest.has_captured_token_origin && mg.manifest.captured_token_origin != 0u) {
            err = "hybrid manifest captured_token_origin must be absent, null, or 0";
            return Status::SecurityViolation;
        }

        if (hmac_active) {
            uint8_t tag_d[MK_SHA256_BYTES];
            if (!mg.manifest.has_manifest_hmac_hex || !decode_mk_str_hex32(mg.manifest.manifest_hmac_hex, tag_d)) {
                err = "manifest missing or invalid manifest_hmac_hex";
                return Status::SecurityViolation;
            }
            MkBufGuard canon;
            size_t canon_len = 0u;
            const mk_status_t cst = mk_manifest_canonical_signing_json(&mg.manifest, &canon.ptr, &canon_len);
            if (cst != MK_OK) {
                sha_secure_zero(tag_d, sizeof(tag_d));
                err = std::string("manifest canonicalization failed: ") + mk_status_str(cst);
                return Status::SecurityViolation;
            }
            uint8_t act_mac[MK_SHA256_BYTES];
            const bool hmac_ok = hmac_sha256_fast(
                reinterpret_cast<const uint8_t*>(policy.hmac_key.data()), policy.hmac_key.size(),
                canon.ptr, canon_len, act_mac) &&
                mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES);
            sha_secure_zero(tag_d, sizeof(tag_d));
            sha_secure_zero(act_mac, sizeof(act_mac));
            if (!hmac_ok) {
                err = "canonical manifest HMAC-SHA256 verification failed";
                return Status::SecurityViolation;
            }
        }

        if (hmac_active) {
            uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES];
            if (!decode_mk_str_hex32(mg.manifest.content_hash, exp_ch) ||
                !decode_mk_str_hex32(mg.manifest.checksum, exp_cs)) {
                err = "authenticated HMAC manifest missing valid content_hash or checksum";
                return Status::SecurityViolation;
            }
            if (!has_raw_sidecar) {
                err = "authenticated manifest requires .raw sidecar";
                return Status::SecurityViolation;
            }
            uint8_t act_raw[MK_SHA256_BYTES], act_comb[MK_SHA256_BYTES];
            if (mk_hex_decode_32(raw_sha_str.c_str(), act_raw) != MK_OK ||
                !mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
                err = "manifest content_hash does not match .raw sidecar";
                return Status::SecurityViolation;
            }
            combined_page_checksum_fast(raw_sidecar_bytes.data(), raw_sidecar_bytes.size(),
                                        page_bytes.data(), page_bytes.size(), act_comb);
            if (!mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
                err = "manifest combined checksum SHA256(raw || 0x01 || page) mismatch";
                return Status::SecurityViolation;
            }
        } else if (mg.manifest.content_hash.len > 0u || mg.manifest.checksum.len > 0u) {
            if (!has_raw_sidecar) {
                err = "manifest declares content_hash/checksum without .raw sidecar";
                return Status::SecurityViolation;
            }
            if (mg.manifest.content_hash.len > 0u) {
                uint8_t exp_d[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
                if (!decode_mk_str_hex32(mg.manifest.content_hash, exp_d)) {
                    err = "invalid manifest content_hash hex";
                    return Status::SecurityViolation;
                }
                if (mk_hex_decode_32(raw_sha_str.c_str(), act_d) != MK_OK ||
                    !mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) {
                    err = "manifest content_hash mismatch";
                    return Status::SecurityViolation;
                }
            }
            if (mg.manifest.checksum.len > 0u) {
                uint8_t exp_d[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
                if (!decode_mk_str_hex32(mg.manifest.checksum, exp_d)) {
                    err = "invalid manifest checksum hex";
                    return Status::SecurityViolation;
                }
                combined_page_checksum_fast(raw_sidecar_bytes.data(), raw_sidecar_bytes.size(),
                                            page_bytes.data(), page_bytes.size(), act_d);
                if (!mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) {
                    err = "manifest combined checksum mismatch";
                    return Status::SecurityViolation;
                }
            }
        }

        if (is_hybrid) {
            uint8_t m_d[MK_FINGERPRINT_BYTES];
            if (mg.manifest.has_n_pos && mg.manifest.n_pos != hyb_env.n_pos) {
                err = "manifest n_pos does not match hybrid envelope";
                return Status::SecurityViolation;
            }
            if (mg.manifest.has_tmax && mg.manifest.tmax != hyb_env.tmax) {
                err = "manifest tmax does not match hybrid envelope";
                return Status::SecurityViolation;
            }
            if (mg.manifest.has_family) {
                const char* exp_fam = (fmt == Format::Mhsp) ? "qwen4" : "cascade";
                const size_t elen = std::strlen(exp_fam);
                if (!mg.manifest.family.ptr || mg.manifest.family.len != elen ||
                    !mk_ct_eq(mg.manifest.family.ptr, exp_fam, elen)) {
                    err = "manifest family does not match hybrid page format";
                    return Status::SecurityViolation;
                }
            }
            if (mg.manifest.model_fingerprint.len > 0u) {
                if (!decode_mk_str_hex32(mg.manifest.model_fingerprint, m_d) ||
                    !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                    err = "manifest model_fingerprint does not match hybrid envelope";
                    return Status::SecurityViolation;
                }
            }
            if (mg.manifest.tokenizer_fingerprint.len > 0u) {
                if (!decode_mk_str_hex32(mg.manifest.tokenizer_fingerprint, m_d) ||
                    !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                    err = "manifest tokenizer_fingerprint does not match hybrid envelope";
                    return Status::SecurityViolation;
                }
            }
            if (mg.manifest.has_adapter_fingerprint && mg.manifest.adapter_fingerprint.len > 0u) {
                if (!decode_mk_str_hex32(mg.manifest.adapter_fingerprint, m_d) ||
                    !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                    err = "manifest adapter_fingerprint does not match hybrid envelope";
                    return Status::SecurityViolation;
                }
            }
            if (mg.manifest.has_prefix_token_sha256) {
                if (!decode_mk_str_hex32(mg.manifest.prefix_token_sha256, m_d) ||
                    !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES)) {
                    err = "manifest prefix_token_sha256 does not match hybrid envelope";
                    return Status::SecurityViolation;
                }
            }
        }

        valid_from_ts = mg.manifest.valid_from_ts;
        valid_to_ts = mg.manifest.valid_to_ts;

        if (mg.manifest.has_system_prompt_sha256 && mg.manifest.system_prompt_sha256.ptr) {
            observed_sp = trim_lower_ascii(std::string(mg.manifest.system_prompt_sha256.ptr, mg.manifest.system_prompt_sha256.len));
        }
        if (mg.manifest.has_base_fingerprint) {
            if (mg.manifest.base_fingerprint.has_vo_basis_sha256 && mg.manifest.base_fingerprint.vo_basis_sha256.ptr) {
                observed_vo = trim_lower_ascii(std::string(
                    mg.manifest.base_fingerprint.vo_basis_sha256.ptr,
                    mg.manifest.base_fingerprint.vo_basis_sha256.len));
            }
            if (mg.manifest.base_fingerprint.has_is_oscar_rv_folded) {
                has_obs_folded = true;
                obs_folded = mg.manifest.base_fingerprint.is_oscar_rv_folded != 0u;
            }
        }
        if (mg.manifest.has_captured_token_origin) {
            has_obs_origin = true;
            obs_origin = mg.manifest.captured_token_origin;
        }
        if (mg.manifest.model_fingerprint.ptr && mg.manifest.model_fingerprint.len > 0) {
            manifest_model_fp.assign(mg.manifest.model_fingerprint.ptr, mg.manifest.model_fingerprint.len);
        }
    }

    // Always check live time validity window against wall clock (even on cache hits).
    if (has_manifest) {
        const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
        if (now_ts < valid_from_ts || (valid_to_ts > 0 && now_ts > valid_to_ts)) {
            err = "manifest is outside valid_from_ts / valid_to_ts window";
            return Status::SecurityViolation;
        }
    }

    if (policy.require_system_prompt_sha256) {
        std::string checked_sp;
        if (!check_hex64_str(observed_sp, checked_sp)) {
            err = "manifest missing valid required system_prompt_sha256";
            return Status::SecurityViolation;
        }
    }
    if (!policy.expected_system_prompt_sha256.empty()) {
        std::string want_sp;
        if (!check_hex64_str(policy.expected_system_prompt_sha256, want_sp)) {
            err = "invalid policy expected_system_prompt_sha256";
            return Status::SecurityViolation;
        }
        if (observed_sp.empty() || !mk_ct_eq(observed_sp.c_str(), want_sp.c_str(), 64)) {
            err = "manifest system_prompt_sha256 mismatch";
            return Status::SecurityViolation;
        }
    }
    if (policy.require_base_fingerprint && observed_vo.empty()) {
        err = "manifest missing required base_fingerprint.vo_basis_sha256";
        return Status::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string want_vo;
        if (!check_hex64_str(policy.expected_base_fingerprint, want_vo)) {
            err = "invalid policy expected_base_fingerprint";
            return Status::SecurityViolation;
        }
        if (observed_vo.empty() || !mk_ct_eq(observed_vo.c_str(), want_vo.c_str(), 64)) {
            err = "manifest base_fingerprint.vo_basis_sha256 mismatch";
            return Status::SecurityViolation;
        }
    }
    if (policy.check_is_oscar_rv_folded) {
        if (!has_obs_folded || obs_folded != policy.expected_is_oscar_rv_folded) {
            err = "manifest is_oscar_rv_folded does not match security policy";
            return Status::SecurityViolation;
        }
    }
    if (fmt == Format::Mhsp || fmt == Format::Chsp) {
        if (obs_origin != 0u) {
            err = "hybrid manifest captured_token_origin must be absent, null, or 0";
            return Status::SecurityViolation;
        }
        if (req.pos_offset != 0) {
            err = "hybrid pages require pos_offset == 0";
            return Status::InvalidRequest;
        }
    } else if (fmt == Format::Mkkv) {
        const int64_t delta_pos = req.pos_offset - static_cast<int64_t>(obs_origin);
        if (req.pos_offset > 0 || delta_pos != 0) {
            if (!has_mkkv_local_checked) {
                MkkvGuard mg;
                const mk_status_t pst = mk_mkkv_parse(page_bytes.data(), page_bytes.size(), 0, &mg.page);
                if (pst != MK_OK) {
                    err = std::string("MKKV parse failed: ") + mk_status_str(pst);
                    return map_mk_status(pst);
                }
                mg.active = true;
                mkkv_has_local = false;
                for (size_t li = 0; li < mg.page.n_layers; ++li) {
                    if (!mg.page.layers[li].is_global) {
                        mkkv_has_local = true;
                        break;
                    }
                }
                has_mkkv_local_checked = true;
            }
            if (mkkv_has_local) {
                err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
                return Status::InvalidRequest;
            }
        }
    }
    if (fmt == Format::Mkkv && !policy.expected_model_fingerprint.empty()) {
        if (manifest_model_fp.empty() || manifest_model_fp.size() != policy.expected_model_fingerprint.size() ||
            !mk_ct_eq(manifest_model_fp.data(), policy.expected_model_fingerprint.data(), manifest_model_fp.size())) {
            err = "MKKV manifest model_fingerprint missing or mismatch";
            return Status::SecurityViolation;
        }
    }

    // Populate TOCTOU-safe digest cache (and opt-in immutable path cache if configured).
    if (!digest_hit || (fmt == Format::Mkkv && has_mkkv_local_checked)) {
        auto& vc = validation_caches();
        std::lock_guard<std::mutex> lk(vc.mu);
        auto it = vc.digest_index.find(digest_key);
        if (it != vc.digest_index.end()) {
            it->second->has_mkkv_local_checked = has_mkkv_local_checked;
            it->second->mkkv_has_local = mkkv_has_local;
        } else {
            if (vc.digest_lru.size() >= ValidationCacheStore::kMaxDigestEntries) {
                vc.digest_index.erase(vc.digest_lru.back().key);
                vc.digest_lru.pop_back();
            }
            DigestCacheEntry de;
            de.key = digest_key;
            de.has_manifest = has_manifest;
            de.observed_sp = observed_sp;
            de.observed_vo = observed_vo;
            de.has_obs_folded = has_obs_folded;
            de.obs_folded = obs_folded;
            de.has_obs_origin = has_obs_origin;
            de.obs_origin = obs_origin;
            de.manifest_model_fp = manifest_model_fp;
            de.valid_from_ts = valid_from_ts;
            de.valid_to_ts = valid_to_ts;
            de.has_mkkv_local_checked = has_mkkv_local_checked;
            de.mkkv_has_local = mkkv_has_local;
            vc.digest_lru.push_front(std::move(de));
            vc.digest_index[digest_key] = vc.digest_lru.begin();
        }
    }

    if (!req.is_inline && policy.immutable_page_cache && !from_path_cache &&
        policy.max_path_cache_entries > 0u && policy.max_path_cache_bytes > 0u) {
        const size_t entry_bytes = page_bytes.size() + manifest_bytes.size() + raw_sidecar_bytes.size();
        if (entry_bytes <= policy.max_path_cache_bytes) {
            auto& vc = validation_caches();
            std::lock_guard<std::mutex> lk(vc.mu);
            auto existing = vc.path_index.find(path_cache_key);
            if (existing != vc.path_index.end()) {
                vc.path_bytes -= existing->second->total_bytes;
                vc.path_lru.erase(existing->second);
                vc.path_index.erase(existing);
            }
            vc.evict_path_to_fit_locked(policy.max_path_cache_entries, policy.max_path_cache_bytes, entry_bytes);
            PathCacheEntry pe;
            pe.cache_key = path_cache_key;
            pe.page_path = req.page_path;
            pe.format = fmt;
            pe.wire_bytes = page_bytes;
            pe.sha256_hex = actual_sha_str;
            pe.crc32 = actual_crc;
            pe.has_manifest = has_manifest;
            pe.manifest_bytes = std::move(manifest_bytes);
            pe.manifest_sha256_hex = std::move(manifest_sha_str);
            pe.has_raw_sidecar = has_raw_sidecar != 0;
            pe.raw_sidecar_bytes = std::move(raw_sidecar_bytes);
            pe.raw_sha256_hex = std::move(raw_sha_str);
            pe.total_bytes = entry_bytes;
            vc.path_lru.push_front(std::move(pe));
            vc.path_index[path_cache_key] = vc.path_lru.begin();
            vc.path_bytes += entry_bytes;
            vc.stats.path_cache_entries = vc.path_lru.size();
            vc.stats.path_cache_bytes = vc.path_bytes;
        }
    }

    const std::string iso_salt = compute_cache_salt(
        req.tenant_id, req.pos_offset, observed_sp, observed_vo, {actual_sha_str});
    if (iso_salt.empty()) {
        err = "failed to compute canonical MongrelKV prefix-cache isolation salt";
        return Status::SecurityViolation;
    }

    LoadedPage staged;
    staged.format = fmt;
    staged.wire_bytes = std::move(page_bytes);
    staged.sha256_hex = actual_sha_str;
    staged.crc32 = actual_crc;
    staged.observed_system_prompt_sha256 = std::move(observed_sp);
    staged.observed_vo_basis_sha256 = std::move(observed_vo);
    staged.has_observed_oscar_rv_folded = has_obs_folded;
    staged.observed_oscar_rv_folded = obs_folded;
    staged.has_captured_token_origin = has_obs_origin;
    staged.captured_token_origin = obs_origin;
    staged.isolation_salt = iso_salt;
    staged.isolation_tag = isolation_tag(staged.isolation_salt);
    out = std::move(staged);
    return Status::Ok;
}

Status validate_mhsp_headers(const uint8_t* wire,
                             size_t wire_len,
                             HybridHeaderSummary& out,
                             std::string& err,
                             bool validate_numeric) {
    err.clear();
    out = HybridHeaderSummary{};
    if (!wire || wire_len < 4u) {
        err = "truncated MHSP page";
        return Status::InvalidRequest;
    }
    if (std::memcmp(wire, "MHSP", 4u) != 0) {
        err = "invalid MHSP magic";
        return Status::InvalidRequest;
    }
    mk_hybrid_envelope_t env{};
    mk_status_t st = mk_hybrid_envelope_decode(wire, wire_len, &env);
    if (st != MK_OK) {
        err = std::string("invalid MHSP envelope: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        err = "MHSP family header byte length mismatch";
        return Status::InvalidRequest;
    }
    const uint8_t* fh = wire + MK_HYBRID_ENVELOPE_BYTES;
    const uint8_t* payload = wire + env.header_bytes;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_mhsp_header_t h{};
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    size_t kv_bytes = 0u, kv_fp32_pair_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    st = mk_mhsp_geometry(&h, env.n_pos, &kv_bytes, &kv_fp32_pair_bytes, &ring_el,
                          &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        err = std::string("invalid MHSP geometry: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    uint64_t expected_rows_u64 = 0u;
    if (!mk_add_u64(static_cast<uint64_t>(h.n_layers), static_cast<uint64_t>(h.has_mtp), &expected_rows_u64) ||
        expected_rows_u64 > static_cast<uint64_t>(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        err = "MHSP layer row table truncated";
        return Status::InvalidRequest;
    }
    const size_t expected_rows = static_cast<size_t>(expected_rows_u64);
    std::vector<mk_mhsp_layer_row_t> rows(expected_rows);
    size_t pos = 0u;
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t* rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            err = std::string("invalid MHSP layer row: ") + mk_status_str(st);
            return map_mk_status(st);
        }
    }
    st = mk_mhsp_validate_table(&h, rows.data(), expected_rows);
    if (st != MK_OK) {
        err = std::string("invalid MHSP layer table: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    size_t ple_bytes = 0u, tok_hist_bytes = 0u, nextn_bytes = 0u;
    uint64_t f3[3];
    f3[0] = ple_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_bytes);
    if (st == MK_OK) { f3[0] = env.n_pos; f3[1] = 4u; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_hist_bytes); }
    if (st == MK_OK) { f3[0] = nextn_el; f3[1] = 4u; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_bytes); }
    if (st != MK_OK) {
        err = std::string("MHSP footer byte size overflow: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    size_t expected_body = 0u, expanded_body = 0u;
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            size_t kv_pair = 0u;
            f3[0] = 2u; f3[1] = kv_bytes;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_pair);
            if (st != MK_OK || !mk_add_size(expected_body, kv_pair, &expected_body) ||
                !mk_add_size(expanded_body, kv_fp32_pair_bytes, &expanded_body)) {
                err = "MHSP KV byte length overflow";
                return Status::CapacityExceeded;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t ring_b = 0u, pooled_b = 0u;
            f3[0] = ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
            if (st == MK_OK) {
                f3[0] = rows[i].n_pool; f3[1] = h.idx_hd; f3[2] = 4u;
                st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &pooled_b);
            }
            if (st != MK_OK ||
                !mk_add_size(expected_body, ring_b, &expected_body) ||
                !mk_add_size(expected_body, pooled_b, &expected_body) ||
                !mk_add_size(expanded_body, ring_b, &expanded_body) ||
                !mk_add_size(expanded_body, pooled_b, &expanded_body)) {
                err = "MHSP indexer byte length overflow";
                return Status::CapacityExceeded;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            size_t conv_b = 0u;
            f3[0] = conv_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
            if (st != MK_OK || !mk_add_size(expected_body, conv_b, &expected_body) ||
                !mk_add_size(expanded_body, conv_b, &expanded_body)) {
                err = "MHSP conv byte length overflow";
                return Status::CapacityExceeded;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u, fp32_sb = 0u;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st == MK_OK) {
                f3[0] = state_el; f3[1] = 4u;
                st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
            }
            if (st != MK_OK || !mk_add_size(expected_body, wire_sb, &expected_body) ||
                !mk_add_size(expanded_body, fp32_sb, &expanded_body)) {
                err = "MHSP GDN state byte length overflow";
                return Status::CapacityExceeded;
            }
        }
    }
    if (!mk_add_size(expected_body, ple_bytes, &expected_body) ||
        !mk_add_size(expected_body, tok_hist_bytes, &expected_body) ||
        !mk_add_size(expected_body, nextn_bytes, &expected_body)) {
        err = "MHSP payload length overflow";
        return Status::CapacityExceeded;
    }
    if (expected_body != (payload_len - pos)) {
        err = (expected_body > (payload_len - pos)) ? "MHSP payload truncated" : "MHSP payload has trailing bytes";
        return Status::InvalidRequest;
    }
    size_t expanded_total = 0u;
    if (!mk_add_size(static_cast<size_t>(env.header_bytes), expected_rows * MK_MHSP_LAYER_ROW_BYTES, &expanded_total) ||
        !mk_add_size(expanded_total, expanded_body, &expanded_total) ||
        !mk_add_size(expanded_total, ple_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, tok_hist_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, nextn_bytes, &expanded_total) ||
        expanded_total > MK_MAX_PAGE_BYTES) {
        err = "MHSP expanded FP32 size exceeds 256 MiB ceiling";
        return Status::CapacityExceeded;
    }

    // Validate tok_hist bounds & prefix_token_sha256 directly on the wire slice (zero tensor unpack).
    const size_t tok_off = payload_len - nextn_bytes - tok_hist_bytes;
    const uint8_t* tok_wire = payload + tok_off;
    for (uint32_t i = 0; i < env.n_pos; ++i) {
        const int32_t tok = mk_read_i32_le(tok_wire + static_cast<size_t>(i) * 4u);
        if (tok < 0 || static_cast<uint64_t>(static_cast<uint32_t>(tok)) >= static_cast<uint64_t>(h.vocab)) {
            err = "MHSP tok_hist token ID outside vocabulary bounds";
            return Status::InvalidRequest;
        }
    }
    uint8_t got_tok_sha[MK_SHA256_BYTES];
    sha256(tok_wire, tok_hist_bytes, got_tok_sha);
    if (!mk_ct_eq(got_tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
        err = "MHSP prefix_token_sha256 mismatch";
        return Status::SecurityViolation;
    }
    if (h.enable_thinking != 0u) {
        err = "MHSP header has enable_thinking != 0 (fail closed)";
        return Status::SecurityViolation;
    }

    if (validate_numeric) {
        auto check_f32_slice = [&](size_t byte_off, size_t n_el, const char* label) -> Status {
            for (size_t e = 0; e < n_el; ++e) {
                float v = 0.0f;
                std::memcpy(&v, payload + byte_off + e * 4u, sizeof(v));
                if (!std::isfinite(v)) {
                    err = std::string(label) + " contains non-finite value";
                    return Status::InvalidRequest;
                }
            }
            return Status::Ok;
        };
        size_t cur = pos;
        for (size_t i = 0; i < expected_rows; ++i) {
            if ((rows[i].presence & MK_MHSP_PRESENCE_KV) != 0u) {
                const mk_status_t kst = mk_hybrid_kv_validate_finite(
                    payload + cur, kv_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim);
                if (kst != MK_OK) {
                    err = std::string("MHSP K wire validation failed: ") + mk_status_str(kst);
                    return map_mk_status(kst);
                }
                cur += kv_bytes;
                const mk_status_t vst = mk_hybrid_kv_validate_finite(
                    payload + cur, kv_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim);
                if (vst != MK_OK) {
                    err = std::string("MHSP V wire validation failed: ") + mk_status_str(vst);
                    return map_mk_status(vst);
                }
                cur += kv_bytes;
            }
        }
        for (size_t i = 0; i < expected_rows; ++i) {
            if ((rows[i].presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
                const Status rst = check_f32_slice(cur, ring_el, "MHSP indexer ring");
                if (rst != Status::Ok) return rst;
                cur += ring_el * 4u;
                const size_t pool_el = static_cast<size_t>(rows[i].n_pool) * static_cast<size_t>(h.idx_hd);
                const Status pst = check_f32_slice(cur, pool_el, "MHSP pooled indexer keys");
                if (pst != Status::Ok) return pst;
                cur += pool_el * 4u;
            }
        }
        size_t ssm_wire_bytes = 0u;
        const mk_status_t slst = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &ssm_wire_bytes);
        if (slst != MK_OK) {
            err = std::string("MHSP GDN length error: ") + mk_status_str(slst);
            return map_mk_status(slst);
        }
        for (size_t i = 0; i < expected_rows; ++i) {
            const uint8_t p = rows[i].presence;
            if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
                const Status cst = check_f32_slice(cur, conv_el, "MHSP GDN conv_state");
                if (cst != Status::Ok) return cst;
                cur += conv_el * 4u;
            }
            if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
                const Status gst = validate_recurrent_wire_in_place(
                    payload + cur, ssm_wire_bytes, state_el, env.recurrent_quant, err);
                if (gst != Status::Ok) return gst;
                cur += ssm_wire_bytes;
            }
        }
        const Status plest = check_f32_slice(cur, ple_el, "MHSP ple_conv");
        if (plest != Status::Ok) return plest;
        cur += ple_bytes + tok_hist_bytes;
        const Status nst = check_f32_slice(cur, nextn_el, "MHSP last_h_nextn");
        if (nst != Status::Ok) return nst;
    }

    out.format = Format::Mhsp;
    out.version = env.version;
    out.recurrent_quant = static_cast<uint32_t>(env.recurrent_quant);
    out.n_pos = env.n_pos;
    out.tmax = env.tmax;
    out.n_layers = h.n_layers;
    out.n_recurrent = h.n_gdn;
    out.n_attn = h.n_qsa;
    out.n_kv_heads = h.n_kv_heads;
    out.head_dim = h.head_dim;
    out.kv_type = h.kv_type;
    out.enable_thinking = h.enable_thinking != 0u;
    std::memcpy(out.model_fingerprint.data(), env.model_fingerprint, 32u);
    std::memcpy(out.tokenizer_fingerprint.data(), env.tokenizer_fingerprint, 32u);
    std::memcpy(out.adapter_fingerprint.data(), env.adapter_fingerprint, 32u);
    std::memcpy(out.prefix_token_sha256.data(), env.prefix_token_sha256, 32u);
    return Status::Ok;
}

Status validate_chsp_headers(const uint8_t* wire,
                             size_t wire_len,
                             HybridHeaderSummary& out,
                             std::string& err,
                             bool validate_numeric) {
    err.clear();
    out = HybridHeaderSummary{};
    if (!wire || wire_len < 4u) {
        err = "truncated CHSP page";
        return Status::InvalidRequest;
    }
    if (std::memcmp(wire, "CHSP", 4u) != 0) {
        err = "invalid CHSP magic";
        return Status::InvalidRequest;
    }
    mk_hybrid_envelope_t env{};
    mk_status_t st = mk_hybrid_envelope_decode(wire, wire_len, &env);
    if (st != MK_OK) {
        err = std::string("invalid CHSP envelope: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        err = "CHSP family header truncated";
        return Status::InvalidRequest;
    }
    const uint8_t* fh = wire + MK_HYBRID_ENVELOPE_BYTES;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_chsp_header_t h{};
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    const size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                           static_cast<size_t>(h.position_contract_len) +
                           static_cast<size_t>(h.layer_pattern_len);
    if (need_fh != fh_len) {
        err = (need_fh > fh_len) ? "CHSP family header truncated" : "CHSP family header has trailing bytes";
        return Status::InvalidRequest;
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) {
        err = std::string("invalid CHSP metadata: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u, attn_fp32_pair_bytes = 0u;
    st = mk_chsp_geometry(&h, env.n_pos, &conv_el, &ssm_el, &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        err = std::string("invalid CHSP geometry: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    size_t conv_bytes = 0u, ssm_bytes = 0u, mamba_layer_b = 0u;
    size_t total_mamba = 0u, total_attn = 0u, last_hidden_b = 0u, exp_payload = 0u;
    uint64_t f3[3];
    f3[0] = conv_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_bytes);
    if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes);
    if (st == MK_OK && !mk_add_size(conv_bytes, ssm_bytes, &mamba_layer_b)) st = MK_ERR_OVERFLOW;
    if (st == MK_OK) { f3[0] = h.n_mamba; f3[1] = mamba_layer_b; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &total_mamba); }
    if (st == MK_OK) { f3[0] = h.n_attn; f3[1] = 2u; f3[2] = attn_bytes; st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn); }
    if (st == MK_OK) { f3[0] = h.hidden; f3[1] = 4u; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b); }
    if (st != MK_OK || !mk_add_size(total_mamba, total_attn, &exp_payload) ||
        !mk_add_size(exp_payload, last_hidden_b, &exp_payload)) {
        err = "CHSP payload byte length overflow";
        return Status::CapacityExceeded;
    }
    if (exp_payload != payload_len) {
        err = (exp_payload > payload_len) ? "CHSP payload truncated" : "CHSP payload has trailing bytes";
        return Status::InvalidRequest;
    }

    size_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u, exp_total_attn = 0u, exp_total = 0u;
    if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
        err = "CHSP expanded element count overflow";
        return Status::CapacityExceeded;
    }
    f3[0] = exp_mamba_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    if (st == MK_OK) { f3[0] = h.n_mamba; f3[1] = exp_mamba_layer; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba); }
    if (st == MK_OK) { f3[0] = h.n_attn; f3[1] = attn_fp32_pair_bytes; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_attn); }
    if (st != MK_OK ||
        !mk_add_size(static_cast<size_t>(env.header_bytes), exp_total_mamba, &exp_total) ||
        !mk_add_size(exp_total, exp_total_attn, &exp_total) ||
        !mk_add_size(exp_total, last_hidden_b, &exp_total) ||
        exp_total > MK_MAX_PAGE_BYTES) {
        err = "CHSP expanded FP32 size exceeds 256 MiB ceiling";
        return Status::CapacityExceeded;
    }

    if (validate_numeric) {
        const uint8_t* payload = wire + env.header_bytes;
        auto check_f32_slice = [&](size_t byte_off, size_t n_el, const char* label) -> Status {
            for (size_t e = 0; e < n_el; ++e) {
                float v = 0.0f;
                std::memcpy(&v, payload + byte_off + e * 4u, sizeof(v));
                if (!std::isfinite(v)) {
                    err = std::string(label) + " contains non-finite value";
                    return Status::InvalidRequest;
                }
            }
            return Status::Ok;
        };
        size_t cur = 0u;
        for (uint32_t i = 0; i < h.n_mamba; ++i) {
            const Status cst = check_f32_slice(cur, conv_el, "CHSP mamba conv_state");
            if (cst != Status::Ok) return cst;
            cur += conv_bytes;
            const Status sst = validate_recurrent_wire_in_place(
                payload + cur, ssm_bytes, ssm_el, env.recurrent_quant, err);
            if (sst != Status::Ok) return sst;
            cur += ssm_bytes;
        }
        for (uint32_t i = 0; i < h.n_attn; ++i) {
            const mk_status_t kst = mk_hybrid_kv_validate_finite(
                payload + cur, attn_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim);
            if (kst != MK_OK) {
                err = std::string("CHSP K wire validation failed: ") + mk_status_str(kst);
                return map_mk_status(kst);
            }
            cur += attn_bytes;
            const mk_status_t vst = mk_hybrid_kv_validate_finite(
                payload + cur, attn_bytes, h.kv_type, env.n_pos, h.n_kv_heads, h.head_dim);
            if (vst != MK_OK) {
                err = std::string("CHSP V wire validation failed: ") + mk_status_str(vst);
                return map_mk_status(vst);
            }
            cur += attn_bytes;
        }
        const Status lhst = check_f32_slice(cur, h.hidden, "CHSP last_hidden");
        if (lhst != Status::Ok) return lhst;
    }

    out.format = Format::Chsp;
    out.version = env.version;
    out.recurrent_quant = static_cast<uint32_t>(env.recurrent_quant);
    out.n_pos = env.n_pos;
    out.tmax = env.tmax;
    out.n_layers = h.n_mamba + h.n_attn;
    out.n_recurrent = h.n_mamba;
    out.n_attn = h.n_attn;
    out.n_kv_heads = h.n_kv_heads;
    out.head_dim = h.head_dim;
    out.kv_type = h.kv_type;
    out.enable_thinking = false;
    std::memcpy(out.model_fingerprint.data(), env.model_fingerprint, 32u);
    std::memcpy(out.tokenizer_fingerprint.data(), env.tokenizer_fingerprint, 32u);
    std::memcpy(out.adapter_fingerprint.data(), env.adapter_fingerprint, 32u);
    std::memcpy(out.prefix_token_sha256.data(), env.prefix_token_sha256, 32u);
    return Status::Ok;
}

Status validate_chsp_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 const Policy& policy,
                                 std::string& err) {
    err.clear();
    HybridHeaderSummary hdr;
    const Status hst = validate_chsp_headers(wire, wire_len, hdr, err, /*validate_numeric=*/true);
    if (hst != Status::Ok) return hst;
    mk_hybrid_envelope_t env{};
    std::memcpy(env.model_fingerprint, hdr.model_fingerprint.data(), 32u);
    std::memcpy(env.tokenizer_fingerprint, hdr.tokenizer_fingerprint.data(), 32u);
    std::memcpy(env.adapter_fingerprint, hdr.adapter_fingerprint.data(), 32u);
    const Status fp_st = verify_hybrid_envelope_fps(env, policy, err);
    if (fp_st != Status::Ok) return fp_st;
    err = "UnsupportedArchitecture: Tintero does not implement Cascade 3 / Mamba-2 (CHSP) models";
    return Status::UnsupportedArchitecture;
}

Status validate_mkkv_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 std::string& err) {
    err.clear();
    MkkvGuard mg;
    const mk_status_t st = mk_mkkv_parse(wire, wire_len, 0, &mg.page);
    if (st != MK_OK) {
        err = std::string("invalid MKKV page: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    mg.active = true;
    err = "UnsupportedArchitecture: MKKV sparse global-only KV requires an SWA+Global or attention-only engine (use MHSP v1/v2 for Qwen4)";
    return Status::UnsupportedArchitecture;
}

Status validate_mhsp_fail_closed(const uint8_t* wire,
                                 size_t wire_len,
                                 const Policy& policy,
                                 std::string& err) {
    err.clear();
    HybridHeaderSummary hdr;
    const Status hst = validate_mhsp_headers(wire, wire_len, hdr, err, /*validate_numeric=*/true);
    if (hst != Status::Ok) return hst;
    mk_hybrid_envelope_t env{};
    std::memcpy(env.model_fingerprint, hdr.model_fingerprint.data(), 32u);
    std::memcpy(env.tokenizer_fingerprint, hdr.tokenizer_fingerprint.data(), 32u);
    std::memcpy(env.adapter_fingerprint, hdr.adapter_fingerprint.data(), 32u);
    const Status fp_st = verify_hybrid_envelope_fps(env, policy, err);
    if (fp_st != Status::Ok) return fp_st;
    err = "UnsupportedArchitecture: MHSP requires a Tintero Qwen4 hybrid GDN/QSA/PLE model";
    return Status::UnsupportedArchitecture;
}

// ---- SparseGlobalKvCache (MKKV v1/v2 sparse global-only KV + FP64 RoPE + empty-SWA) ----

SparseGlobalKvCache::SparseGlobalKvCache(std::vector<SparseLayerConfig> layers, uint32_t max_tokens)
    : max_tokens_(max_tokens) {
    layers_.reserve(layers.size());
    for (const auto& lc : layers) {
        SparseKvLayerBuffer buf;
        buf.cfg = lc;
        const size_t per_tok = static_cast<size_t>(lc.n_kv_heads) * lc.head_dim;
        buf.k.assign(static_cast<size_t>(max_tokens) * per_tok, 0.0f);
        buf.v.assign(static_cast<size_t>(max_tokens) * per_tok, 0.0f);
        buf.populated.assign(max_tokens, 0u);
        layers_.push_back(std::move(buf));
    }
}

void SparseGlobalKvCache::clear() {
    for (auto& l : layers_) {
        std::fill(l.k.begin(), l.k.end(), 0.0f);
        std::fill(l.v.begin(), l.v.end(), 0.0f);
        std::fill(l.populated.begin(), l.populated.end(), 0u);
    }
    seq_len_ = 0;
    isolation_salt_.clear();
    isolation_tag_ = 0;
    swa_skips_.clear();
}

const SparseKvLayerBuffer* SparseGlobalKvCache::find_layer(uint16_t layer_id) const {
    for (const auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

SparseKvLayerBuffer* SparseGlobalKvCache::find_layer_mut(uint16_t layer_id) {
    for (auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

bool SparseGlobalKvCache::append_token_kv(uint16_t layer_id, const float* k_row, const float* v_row, size_t elems) {
    auto* l = find_layer_mut(layer_id);
    if (!l || seq_len_ >= max_tokens_) return false;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * l->cfg.head_dim;
    if (elems != stride || !k_row || !v_row) return false;
    const size_t off = static_cast<size_t>(seq_len_) * stride;
    std::memcpy(l->k.data() + off, k_row, stride * sizeof(float));
    std::memcpy(l->v.data() + off, v_row, stride * sizeof(float));
    l->populated[seq_len_] = 1u;
    return true;
}

void SparseGlobalKvCache::advance_seq_len(uint32_t new_len) {
    if (new_len <= max_tokens_) seq_len_ = new_len;
}

Status SparseGlobalKvCache::hydrate_mkkv(const uint8_t* wire,
                                         size_t wire_len,
                                         int64_t pos_offset,
                                         int64_t captured_token_origin,
                                         const RopeConfig& rope,
                                         const std::string& isolation_salt,
                                         bool strict_bolt_geometry,
                                         std::string& err,
                                         glimmer::PromptKey* glimmer_prompt_key) {
    err.clear();
    if (!wire || wire_len == 0) {
        err = "empty MKKV payload";
        return Status::InvalidRequest;
    }
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "pos_offset and captured_token_origin must be in [0, 2^32 - 1]";
        return Status::InvalidRequest;
    }

    MkkvGuard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, strict_bolt_geometry ? 1 : 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    mg.active = true;

    const uint32_t n_tokens = mg.page.n_tokens;
    if (n_tokens == 0 ||
        static_cast<uint64_t>(pos_offset) > static_cast<uint64_t>(max_tokens_) ||
        static_cast<uint64_t>(n_tokens) > static_cast<uint64_t>(max_tokens_) - static_cast<uint64_t>(pos_offset)) {
        err = "MKKV page token span exceeds KV cache capacity";
        return Status::CapacityExceeded;
    }
    const int64_t end_pos = pos_offset + static_cast<int64_t>(n_tokens);

    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool has_local_scope = !mkkv_scope_is_global_only(mg.page.scope);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        if (!mg.page.layers[li].is_global) has_local_scope = true;
    }
    if (has_local_scope && (delta_pos != 0 || pos_offset > 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return Status::InvalidRequest;
    }
    if (delta_pos != 0) {
        if (rope.post_rope_k_norm) {
            err = "UnsupportedArchitecture: RoPE rebasing is forbidden when K-norm is applied after RoPE";
            return Status::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.yarn_ext_factor) || rope.yarn_ext_factor != 0.0) {
            err = "UnsupportedArchitecture: YaRN non-zero ext_factor RoPE rebasing is unsupported";
            return Status::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.freq_base) || rope.freq_base <= 1.0 ||
            !std::isfinite(rope.freq_scale) || rope.freq_scale <= 0.0) {
            err = "invalid RoPE freq_base or freq_scale";
            return Status::InvalidRequest;
        }
    }

    struct StagedLayer {
        size_t cache_idx = 0;
        std::vector<float> k;
        std::vector<float> v;
    };
    std::vector<StagedLayer> staged(mg.page.n_layers);

    // Pre-validate all layer mappings, 100% global-layer coverage & RoPE geometry before launching parallel workers.
    size_t expected_global_count = 0;
    for (const auto& l : layers_) {
        if (l.cfg.is_global) ++expected_global_count;
    }
    std::vector<uint8_t> seen_cache_idx(layers_.size(), 0u);
    size_t covered_global_count = 0;
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        size_t cidx = SIZE_MAX;
        for (size_t j = 0; j < layers_.size(); ++j) {
            if (layers_[j].cfg.layer_id == ml.layer_id) {
                cidx = j;
                break;
            }
        }
        if (cidx == SIZE_MAX) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) + " not present in model cache";
            return Status::UnsupportedArchitecture;
        }
        if (seen_cache_idx[cidx]) {
            err = "duplicate MKKV layer_id " + std::to_string(ml.layer_id);
            return Status::InvalidRequest;
        }
        seen_cache_idx[cidx] = 1u;
        const auto& cfg = layers_[cidx].cfg;
        if (static_cast<bool>(ml.is_global) != cfg.is_global) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) +
                  (ml.is_global ? " is global but target layer is local SWA"
                                : " is local SWA but target layer is global");
            return Status::UnsupportedArchitecture;
        }
        if (cfg.n_kv_heads != mg.page.n_kv_heads || cfg.head_dim != ml.head_dim) {
            err = "MKKV layer geometry mismatch on layer " + std::to_string(ml.layer_id);
            return Status::UnsupportedArchitecture;
        }
        const uint32_t eff_hd = rope.head_dim ? rope.head_dim : ml.head_dim;
        if (rope.rot_dim > 0) {
            if (eff_hd != ml.head_dim || rope.rot_dim > eff_hd || (rope.rot_dim % 2u) != 0u) {
                err = "invalid RoPE head_dim / rot_dim for layer " + std::to_string(ml.layer_id);
                return Status::UnsupportedArchitecture;
            }
        }
        if (cfg.is_global) ++covered_global_count;
        staged[li].cache_idx = cidx;
    }
    if (covered_global_count != expected_global_count) {
        err = "MKKV page must cover 100% of target global full-attention layers (covered " +
              std::to_string(covered_global_count) + " of " + std::to_string(expected_global_count) + ")";
        return Status::UnsupportedArchitecture;
    }

    const Status par_st = parallel_for_checked(mg.page.n_layers, err, [&](size_t li, std::string& lerr) -> Status {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        const size_t elems = static_cast<size_t>(n_tokens) * mg.page.n_kv_heads * ml.head_dim;
        StagedLayer& sl = staged[li];
        sl.k.resize(elems);
        sl.v.resize(elems);
        const mk_status_t dst = mk_mkkv_dequantize_layer(&mg.page, li, sl.k.data(), sl.v.data(), elems);
        if (dst != MK_OK) {
            lerr = std::string("MKKV dequantize failed: ") + mk_status_str(dst);
            return map_mk_status(dst);
        }
        // rot_dim == 0 is pure NoPE (NEVER coerce 0 to head_dim!).
        const uint32_t eff_hd = rope.head_dim ? rope.head_dim : ml.head_dim;
        if (delta_pos != 0 && rope.style != RopeStyle::None && rope.rot_dim > 0) {
            mk_rope_params_t rp{};
            rp.style = to_mk_rope_style(rope.style);
            rp.head_dim = eff_hd;
            rp.rope_dim = rope.rot_dim;
            rp.rope_base = rope.freq_base;
            rp.freq_scale = rope.freq_scale;
            rp.has_k_norm_after_rope = rope.post_rope_k_norm ? 1 : 0;
            const size_t n_vecs = static_cast<size_t>(n_tokens) * mg.page.n_kv_heads;
            const mk_status_t rst = mk_rope_rebase_keys_f32_checked(sl.k.data(), sl.k.size(), n_vecs, delta_pos, &rp);
            if (rst != MK_OK) {
                lerr = std::string("RoPE rebasing failed: ") + mk_status_str(rst);
                return map_mk_status(rst);
            }
        }
        return Status::Ok;
    });
    if (par_st != Status::Ok) return par_st;

    // Phase 2: atomic commit (scrub ALL prior-tenant SWA data including [0, pos_offset) on new isolation context).
    const bool new_isolation_ctx = isolation_salt.empty() || isolation_salt != isolation_salt_;
    if (new_isolation_ctx) {
        swa_skips_.clear();
        seq_len_ = 0;
    }

    std::vector<uint8_t> written(layers_.size(), 0u);
    for (const auto& sl : staged) {
        auto& dst = layers_[sl.cache_idx];
        const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
        if (new_isolation_ctx) {
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        }
        const size_t off = static_cast<size_t>(pos_offset) * stride;
        std::memcpy(dst.k.data() + off, sl.k.data(), sl.k.size() * sizeof(float));
        std::memcpy(dst.v.data() + off, sl.v.data(), sl.v.size() * sizeof(float));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            dst.populated[static_cast<size_t>(pos_offset) + t] = 1u;
        }
        written[sl.cache_idx] = 1u;
    }

    bool any_omitted_swa = false;
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (!written[j]) {
            auto& dst = layers_[j];
            if (new_isolation_ctx) {
                std::fill(dst.k.begin(), dst.k.end(), 0.0f);
                std::fill(dst.v.begin(), dst.v.end(), 0.0f);
                std::fill(dst.populated.begin(), dst.populated.end(), 0u);
            } else {
                const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
                const size_t off = static_cast<size_t>(pos_offset) * stride;
                const size_t count = static_cast<size_t>(n_tokens) * stride;
                std::fill_n(dst.k.data() + off, count, 0.0f);
                std::fill_n(dst.v.data() + off, count, 0.0f);
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    dst.populated[static_cast<size_t>(pos_offset) + t] = 0u;
                }
            }
            if (!dst.cfg.is_global) any_omitted_swa = true;
        }
    }
    if (any_omitted_swa && end_pos > 0) {
        swa_skips_.push_back(SwaSkipSpan{new_isolation_ctx ? 0 : pos_offset, end_pos});
    }

    seq_len_ = std::max(seq_len_, static_cast<uint32_t>(end_pos));
    isolation_salt_ = isolation_salt;
    isolation_tag_ = isolation_tag(isolation_salt);

    if (glimmer_prompt_key) {
        glimmer_prompt_key->mongrel_kv_isolated = true;
        glimmer_prompt_key->isolation_tag = isolation_tag_;
    }
    return Status::Ok;
}

std::vector<int64_t> SparseGlobalKvCache::visible_positions(uint16_t layer_id, int64_t query_pos) const {
    std::vector<int64_t> vis;
    const auto* l = find_layer(layer_id);
    if (!l || query_pos < 0) return vis;
    const int64_t max_p = std::min(query_pos, static_cast<int64_t>(max_tokens_) - 1);
    int64_t start = 0;
    if (!l->cfg.is_global && l->cfg.swa_window > 0) {
        start = std::max<int64_t>(0, max_p - static_cast<int64_t>(l->cfg.swa_window) + 1);
    }
    vis.reserve(static_cast<size_t>(max_p - start + 1));
    for (int64_t p = start; p <= max_p; ++p) {
        if (!l->cfg.is_global) {
            bool skipped = false;
            for (const auto& sp : swa_skips_) {
                if (p >= sp.begin && p < sp.end) {
                    skipped = true;
                    break;
                }
            }
            if (skipped) continue;
        }
        if (l->populated[static_cast<size_t>(p)]) vis.push_back(p);
    }
    return vis;
}

bool SparseGlobalKvCache::attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                                      const float* q_vec, std::vector<float>& out_vec, std::string& err) const {
    err.clear();
    const auto* l = find_layer(layer_id);
    if (!l || !q_vec || kv_head >= l->cfg.n_kv_heads) {
        err = "invalid layer_id, kv_head, or query pointer";
        return false;
    }
    const uint32_t hd = l->cfg.head_dim;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * hd;
    const auto vis = visible_positions(layer_id, query_pos);
    out_vec.assign(hd, 0.0f);
    if (vis.empty()) return true;

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> scores(vis.size(), 0.0);
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vis.size(); ++i) {
        const float* k_ptr = l->k.data() + static_cast<size_t>(vis[i]) * stride + static_cast<size_t>(kv_head) * hd;
        double dot = 0.0;
        for (uint32_t d = 0; d < hd; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_ptr[d]);
        scores[i] = dot * inv_sqrt_d;
        if (scores[i] > max_s) max_s = scores[i];
    }
    double denom = 0.0;
    for (double& s : scores) {
        s = std::exp(s - max_s);
        denom += s;
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        err = "non-finite attention softmax denominator";
        return false;
    }
    for (size_t i = 0; i < vis.size(); ++i) {
        const double w = scores[i] / denom;
        const float* v_ptr = l->v.data() + static_cast<size_t>(vis[i]) * stride + static_cast<size_t>(kv_head) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            out_vec[d] += static_cast<float>(w * static_cast<double>(v_ptr[d]));
        }
    }
    return true;
}

Status hydrate_mkkv_fp16_planes(const uint8_t* wire,
                                size_t wire_len,
                                int64_t pos_offset,
                                int64_t captured_token_origin,
                                const RopeConfig& rope,
                                const std::string& isolation_salt,
                                bool strict_bolt_geometry,
                                GlimmerMkkvHydration& out,
                                std::string& err) {
    err.clear();
    if (!wire || wire_len == 0 || pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "invalid MKKV FP16 hydration arguments";
        return Status::InvalidRequest;
    }
    MkkvGuard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, strict_bolt_geometry ? 1 : 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    mg.active = true;

    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool has_local = !mkkv_scope_is_global_only(mg.page.scope);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        if (!mg.page.layers[li].is_global) has_local = true;
    }
    if (has_local && (pos_offset > 0 || delta_pos != 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return Status::InvalidRequest;
    }

    const bool apply_rope = (delta_pos != 0 && rope.style != RopeStyle::None && rope.rot_dim > 0);
    if (delta_pos != 0) {
        if (rope.post_rope_k_norm) {
            err = "UnsupportedArchitecture: RoPE rebasing is forbidden when K-norm is applied after RoPE";
            return Status::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.yarn_ext_factor) || rope.yarn_ext_factor != 0.0) {
            err = "UnsupportedArchitecture: YaRN non-zero ext_factor RoPE rebasing is unsupported";
            return Status::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.freq_base) || rope.freq_base <= 1.0 ||
            !std::isfinite(rope.freq_scale) || rope.freq_scale <= 0.0) {
            err = "invalid RoPE freq_base or freq_scale";
            return Status::InvalidRequest;
        }
    }
    if (rope.rot_dim > 0) {
        for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
            const uint32_t ml_hd = mg.page.layers[li].head_dim;
            const uint32_t eff_hd = rope.head_dim ? rope.head_dim : ml_hd;
            if (eff_hd != ml_hd || rope.rot_dim > eff_hd || (rope.rot_dim % 2u) != 0u) {
                err = "invalid RoPE head_dim / rot_dim for layer " + std::to_string(mg.page.layers[li].layer_id);
                return Status::UnsupportedArchitecture;
            }
        }
    }

    GlimmerMkkvHydration staged;
    staged.n_tokens = mg.page.n_tokens;
    staged.pos_offset = pos_offset;
    staged.swa_min_pos = pos_offset + static_cast<int64_t>(mg.page.n_tokens);
    staged.isolation_salt = isolation_salt;
    staged.isolation_tag = isolation_tag(isolation_salt);
    staged.global_layers.resize(mg.page.n_layers);

    const Status par_st = parallel_for_checked(mg.page.n_layers, err, [&](size_t li, std::string& lerr) -> Status {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        const size_t n_vecs = static_cast<size_t>(mg.page.n_tokens) * mg.page.n_kv_heads;
        const size_t elems = n_vecs * ml.head_dim;
        GlimmerGlobalLayerFp16& gl = staged.global_layers[li];
        gl.layer_id = ml.layer_id;
        gl.k_f16.resize(elems);
        gl.v_f16.resize(elems);

        Status st = Status::Ok;
        if (apply_rope) {
            st = dequant_mkkv_keys_to_f16_chunked_rope(ml, n_vecs, delta_pos, rope, gl.k_f16.data(), lerr);
        } else {
            st = dequant_mkkv_tensor_to_f16(
                ml.k_data, ml.k_data_len, ml.k_scales_f16, ml.k_scales_len,
                ml.quant, elems, gl.k_f16.data(), lerr);
        }
        if (st != Status::Ok) return st;
        return dequant_mkkv_tensor_to_f16(
            ml.v_data, ml.v_data_len, ml.v_scales_f16, ml.v_scales_len,
            ml.quant, elems, gl.v_f16.data(), lerr);
    });
    if (par_st != Status::Ok) return par_st;

    out = std::move(staged);
    return Status::Ok;
}

Status hydrate_glimmer_mkkv_fp16(const uint8_t* wire,
                                 size_t wire_len,
                                 int64_t pos_offset,
                                 uint32_t n_layers,
                                 uint32_t kv_heads,
                                 uint32_t head_dim,
                                 const std::string& isolation_salt,
                                 GlimmerMkkvHydration& out,
                                 std::string& err,
                                 int64_t captured_token_origin) {
    err.clear();
    if (!wire || wire_len == 0 || pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "invalid Glimmer MKKV arguments";
        return Status::InvalidRequest;
    }
    if (pos_offset != 0) {
        err = "tintero-glimmer requires mongrel_kv_pos_offset == 0 (global attention begins at position 0)";
        return Status::InvalidRequest;
    }
    MkkvGuard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    mg.active = true;
    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool has_local = !mkkv_scope_is_global_only(mg.page.scope);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        if (!mg.page.layers[li].is_global) has_local = true;
    }
    if (has_local && (pos_offset > 0 || delta_pos != 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return Status::InvalidRequest;
    }

    // Validate Glimmer global layer geometry and completeness BEFORE allocating or spawning threads.
    std::vector<uint8_t> seen_global(n_layers, 0u);
    for (uint32_t li = 0; li < mg.page.n_layers; ++li) {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        if (!ml.is_global || ml.layer_id >= n_layers || (ml.layer_id % 4u) != 3u) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) + " is not a Glimmer global layer (i % 4 == 3)";
            return Status::UnsupportedArchitecture;
        }
        if (seen_global[ml.layer_id]) {
            err = "duplicate MKKV layer_id " + std::to_string(ml.layer_id);
            return Status::InvalidRequest;
        }
        seen_global[ml.layer_id] = 1u;
        if (mg.page.n_kv_heads != kv_heads || ml.head_dim != head_dim) {
            err = "MKKV layer geometry does not match Glimmer KV dimensions";
            return Status::UnsupportedArchitecture;
        }
    }
    if ((n_layers % 4u) != 0u || mg.page.n_layers != static_cast<size_t>(n_layers / 4u)) {
        err = "MKKV page must cover all Glimmer global layers (i % 4 == 3)";
        return Status::UnsupportedArchitecture;
    }

    GlimmerMkkvHydration staged;
    staged.n_tokens = mg.page.n_tokens;
    staged.pos_offset = pos_offset;
    staged.swa_min_pos = pos_offset + static_cast<int64_t>(mg.page.n_tokens);
    staged.isolation_salt = isolation_salt;
    staged.isolation_tag = isolation_tag(isolation_salt);
    staged.global_layers.resize(mg.page.n_layers);

    // Parallel direct BF16/INT8/INT4 -> FP16 dequantization (zero full-layer FP32 heap buffers;
    // Glimmer global layers are pure NoPE so delta_pos requires no RoPE rotation).
    const Status par_st = parallel_for_checked(mg.page.n_layers, err, [&](size_t li, std::string& lerr) -> Status {
        const mk_mkkv_layer_view_t& ml = mg.page.layers[li];
        const size_t elems = static_cast<size_t>(mg.page.n_tokens) * kv_heads * head_dim;
        GlimmerGlobalLayerFp16& gl = staged.global_layers[li];
        gl.layer_id = ml.layer_id;
        gl.k_f16.resize(elems);
        gl.v_f16.resize(elems);
        const Status kst = dequant_mkkv_tensor_to_f16(
            ml.k_data, ml.k_data_len, ml.k_scales_f16, ml.k_scales_len,
            ml.quant, elems, gl.k_f16.data(), lerr);
        if (kst != Status::Ok) return kst;
        return dequant_mkkv_tensor_to_f16(
            ml.v_data, ml.v_data_len, ml.v_scales_f16, ml.v_scales_len,
            ml.quant, elems, gl.v_f16.data(), lerr);
    });
    if (par_st != Status::Ok) return par_st;

    out = std::move(staged);
    return Status::Ok;
}

// ---- Native MHSP v1/v2 <-> Tintero Qwen4 hybrid state & GPU snapshot packing ----

Status hydrate_qwen4_mhsp(const uint8_t* wire,
                          size_t wire_len,
                          const Qwen4Geometry& geom,
                          const Qwen4MhspOptions& opts,
                          int64_t pos_offset,
                          const Policy& policy,
                          const std::string& isolation_salt,
                          Qwen4MhspState& out,
                          std::string& err) {
    err.clear();
    if (!wire || wire_len == 0) {
        err = "empty MHSP payload";
        return Status::InvalidRequest;
    }
    if (pos_offset != 0) {
        err = "MHSP pages are full-prefix snapshots and require pos_offset == 0";
        return Status::InvalidRequest;
    }
    if (opts.has_dflash) {
        err = "UnsupportedArchitecture: MHSP hydration is unsupported when DFlash2 speculative ring is active";
        return Status::UnsupportedArchitecture;
    }
    if (opts.has_recent_kv_ring || (opts.target_kv_mode != 0 && opts.target_kv_mode != 1)) {
        err = "UnsupportedArchitecture: Tintero Qwen4 MHSP hydration requires KvMode::F16 or KvMode::Q8 without recent ring";
        return Status::UnsupportedArchitecture;
    }
    if (opts.target_kv_mode == 1 && (geom.head_dim % 32u) != 0u) {
        err = "UnsupportedArchitecture: Tintero KvMode::Q8 requires head_dim divisible by 32";
        return Status::UnsupportedArchitecture;
    }

    MhspGuard mg;
    const mk_status_t dst = mk_mhsp_decode(wire, wire_len, &mg.page);
    if (dst != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(dst);
        return map_mk_status(dst);
    }
    mg.active = true;

    const mk_mhsp_page_t& mp = mg.page;
    const Status fp_st = verify_hybrid_envelope_fps(mp.envelope, policy, err);
    if (fp_st != Status::Ok) return fp_st;

    const auto& mh = mp.header;
    if (mh.enable_thinking != 0u) {
        err = "MHSP header has enable_thinking != 0 (fail closed)";
        return Status::SecurityViolation;
    }
    if (mh.n_layers != geom.n_layers || mh.n_qsa != geom.n_qsa || mh.n_gdn != geom.n_gdn ||
        mh.n_kv_heads != geom.n_kv_heads || mh.head_dim != geom.head_dim ||
        mh.gdn_nk != geom.gdn_nk || mh.gdn_nv != geom.gdn_nv ||
        mh.gdn_dk != geom.gdn_dk || mh.gdn_dv != geom.gdn_dv ||
        mh.gdn_dconv != geom.gdn_dconv || mh.idx_hd != geom.idx_hd ||
        mh.hidden != geom.hidden || mh.hc != geom.hc) {
        err = "MHSP geometry does not match Tintero Qwen4 model geometry";
        return Status::UnsupportedArchitecture;
    }
    const uint32_t n_pos = mp.envelope.n_pos;
    if (n_pos == 0 || mp.tok_hist_len != n_pos || !mp.tok_hist) {
        err = "MHSP missing or mismatched tok_hist";
        return Status::InvalidRequest;
    }
    if (geom.vocab > 0 && geom.vocab < mh.vocab) {
        for (uint32_t i = 0; i < n_pos; ++i) {
            if (mp.tok_hist[i] < 0 || static_cast<uint32_t>(mp.tok_hist[i]) >= geom.vocab) {
                err = "MHSP tok_hist token ID out of model vocabulary bounds";
                return Status::InvalidRequest;
            }
        }
    }
    // Note: `mk_mhsp_decode` unconditionally verifies `0 <= tok_hist[i] < mh.vocab` and
    // `SHA256(le32(tok_hist)) == envelope.prefix_token_sha256` (returning MK_ERR_DIGEST_MISMATCH
    // -> Status::SecurityViolation on any mismatch), so `opts.verify_prefix_token_sha256` is
    // already enforced without re-packing or re-hashing `tok_hist`.
    (void)opts.verify_prefix_token_sha256;

    const uint32_t conv_hist = geom.gdn_dconv > 0 ? (geom.gdn_dconv - 1u) : 3u;
    const uint32_t channels = 2u * geom.gdn_nk * geom.gdn_dk + geom.gdn_nv * geom.gdn_dv;
    const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_nv) * geom.gdn_dk * geom.gdn_dv;
    const size_t gdn_conv_elems = static_cast<size_t>(conv_hist) * channels;
    const uint32_t block = geom.idx_kpool ? geom.idx_kpool : kQwen4IdxBlock;
    if (geom.gdn_nk == 0 || (geom.gdn_nv % geom.gdn_nk) != 0) {
        err = "invalid Tintero Qwen4Geometry GDN head counts";
        return Status::InvalidRequest;
    }
    if (geom.idx_hd > 0 && mh.idx_kpool != block) {
        err = "MHSP idx_kpool does not match Tintero Qwen4Geometry idx_kpool";
        return Status::UnsupportedArchitecture;
    }

    Qwen4MhspState staged;
    staged.n_pos = n_pos;
    staged.kv_type = mh.kv_type;
    staged.recurrent_quant = static_cast<uint32_t>(mp.envelope.recurrent_quant);
    staged.mongrel_kv_isolated = true;
    staged.isolation_salt = isolation_salt;
    staged.isolation_tag = isolation_tag(isolation_salt);
    staged.tok_hist.assign(mp.tok_hist, mp.tok_hist + n_pos);

    // Populate Tintero PLE previous-token window: max(1, ple_ngram - 1) tokens, newest-first, right-padded with ple_eos.
    if (opts.has_ple) {
        const size_t n_prev = std::max<size_t>(1u, geom.ple_ngram > 1u ? (geom.ple_ngram - 1u) : 1u);
        staged.ple_prev.assign(n_prev, geom.ple_eos);
        for (size_t i = 0; i < n_prev; ++i) {
            if (i < n_pos) {
                staged.ple_prev[i] = static_cast<int64_t>(mp.tok_hist[n_pos - 1u - i]);
            }
        }
    }
    // `mk_mhsp_decode` already verified finiteness of `last_h_nextn`, `ple_conv`, `gdn_state`,
    // `gdn_conv_state`, `indexer_ring`, `indexer_pooled_keys`, and `k_bytes`/`v_bytes` during decode.
    if (mp.last_h_nextn && mp.last_h_nextn_len > 0) {
        staged.mtp_h.assign(mp.last_h_nextn, mp.last_h_nextn + mp.last_h_nextn_len);
    } else if (opts.has_mtp) {
        staged.mtp_h.assign(static_cast<size_t>(geom.hc) * geom.hidden, 0.0f);
    }

    if (opts.has_ple) {
        if (!mp.ple_conv || mp.ple_conv_len == 0) {
            err = "MHSP missing required PLE conv state";
            return Status::InvalidRequest;
        }
        if (mh.ple_conv_k <= 1u || mh.ple_ngram == 0u || mh.hc == 0u) {
            err = "MHSP invalid ple_conv_k / ple_ngram / hc";
            return Status::InvalidRequest;
        }
        const uint64_t ple_rows_u64 = static_cast<uint64_t>(mh.ple_conv_k - 1u) * static_cast<uint64_t>(mh.ple_ngram);
        const uint64_t geom_ple_rows = (geom.ple_conv_k > 1u && geom.ple_ngram > 0u)
                                           ? (static_cast<uint64_t>(geom.ple_conv_k - 1u) * static_cast<uint64_t>(geom.ple_ngram))
                                           : 0ull;
        const uint64_t hc_dim_u64 = static_cast<uint64_t>(mh.hc) * static_cast<uint64_t>(geom.hidden);
        if (geom_ple_rows > 0 && ple_rows_u64 != geom_ple_rows) {
            err = "MHSP ple_hist ((ple_conv_k - 1) * ple_ngram) does not match Tintero Qwen4Geometry";
            return Status::UnsupportedArchitecture;
        }
        if (ple_rows_u64 * hc_dim_u64 != mp.ple_conv_len) {
            err = "MHSP ple_conv length does not match (ple_conv_k - 1) * ple_ngram * hc * hidden";
            return Status::InvalidRequest;
        }
        staged.ple_hist.assign(mp.ple_conv, mp.ple_conv + mp.ple_conv_len);
    }

    const size_t total_kv_elems = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
    const uint32_t idx_dim = geom.idx_hd;
    const uint32_t n_complete = n_pos / block;

    // Pass 1: validate all layer rows and canonicalize ascending layer_id order BEFORE parallel conversion.
    std::vector<uint8_t> seen_layer(geom.n_layers, 0u);
    std::vector<std::pair<uint16_t, size_t>> gdn_rows;
    std::vector<std::pair<uint16_t, size_t>> qsa_rows;
    gdn_rows.reserve(geom.n_gdn);
    qsa_rows.reserve(geom.n_qsa);

    for (size_t ri = 0; ri < mp.n_layer_rows; ++ri) {
        const mk_mhsp_layer_t& lr = mp.layers[ri];
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.row.layer_id >= geom.n_layers) {
                err = "MHSP GDN layer_id out of range";
                return Status::UnsupportedArchitecture;
            }
            if (seen_layer[lr.row.layer_id]) {
                err = "MHSP duplicate layer_id " + std::to_string(lr.row.layer_id);
                return Status::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if ((lr.row.presence & MK_MHSP_PRESENCE_GDN) == 0 ||
                (lr.row.presence & MK_MHSP_PRESENCE_CONV) == 0 ||
                lr.gdn_state_len != gdn_state_elems || lr.gdn_conv_len != gdn_conv_elems) {
                err = "MHSP GDN layer missing state or conv payload";
                return Status::InvalidRequest;
            }
            gdn_rows.emplace_back(lr.row.layer_id, ri);
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.row.layer_id >= geom.n_layers) {
                err = "MHSP QSA layer_id out of range";
                return Status::UnsupportedArchitecture;
            }
            if (seen_layer[lr.row.layer_id]) {
                err = "MHSP duplicate layer_id " + std::to_string(lr.row.layer_id);
                return Status::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0 || !lr.k_bytes || !lr.v_bytes) {
                err = "MHSP QSA layer missing K/V payload";
                return Status::InvalidRequest;
            }
            if (mh.kv_type == MK_HYBRID_KV_F16) {
                if (lr.kv_bytes_len != total_kv_elems * 2u) {
                    err = "MHSP F16 K/V byte length mismatch";
                    return Status::InvalidRequest;
                }
            } else if (mh.kv_type == MK_HYBRID_KV_Q8_0) {
                if ((geom.head_dim % 32u) != 0u || lr.kv_bytes_len != (total_kv_elems / 32u) * 34u) {
                    err = "MHSP Q8_0 K/V byte length mismatch";
                    return Status::InvalidRequest;
                }
            } else {
                err = "unsupported MHSP kv_type";
                return Status::InvalidRequest;
            }
            if (idx_dim > 0) {
                if ((lr.row.presence & MK_MHSP_PRESENCE_INDEXER) == 0 || !lr.indexer_ring ||
                    lr.indexer_ring_len != static_cast<size_t>(kQwen4IdxRingLen) * idx_dim) {
                    err = "MHSP QSA layer missing required indexer ring state for idx_hd > 0";
                    return Status::InvalidRequest;
                }
                if (lr.row.pool_stride != block) {
                    err = "MHSP QSA layer pool_stride does not match Tintero Qwen4Geometry idx_kpool";
                    return Status::UnsupportedArchitecture;
                }
                if (lr.row.n_pool != n_complete) {
                    err = "MHSP QSA layer n_pool does not match n_pos / idx_kpool";
                    return Status::InvalidRequest;
                }
                if (n_complete > 0u) {
                    const size_t want_pooled = static_cast<size_t>(n_complete) * idx_dim;
                    if (!lr.indexer_pooled_keys || lr.indexer_pooled_len != want_pooled) {
                        err = "MHSP QSA layer pooled indexer keys length mismatch";
                        return Status::InvalidRequest;
                    }
                }
            }
            qsa_rows.emplace_back(lr.row.layer_id, ri);
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            if (staged.has_mtp_layer) {
                err = "MHSP duplicate MTP layer";
                return Status::InvalidRequest;
            }
            staged.has_mtp_layer = true;
            if (lr.k_bytes && lr.v_bytes && lr.kv_bytes_len > 0) {
                staged.mtp_k_bytes.assign(lr.k_bytes, lr.k_bytes + lr.kv_bytes_len);
                staged.mtp_v_bytes.assign(lr.v_bytes, lr.v_bytes + lr.kv_bytes_len);
            }
        } else {
            err = "MHSP unknown layer_type";
            return Status::InvalidRequest;
        }
    }

    if (gdn_rows.size() != geom.n_gdn || qsa_rows.size() != geom.n_qsa ||
        gdn_rows.size() + qsa_rows.size() != geom.n_layers) {
        err = "MHSP layer counts do not match Tintero Qwen4Geometry";
        return Status::UnsupportedArchitecture;
    }

    std::sort(gdn_rows.begin(), gdn_rows.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::sort(qsa_rows.begin(), qsa_rows.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    staged.gdn_layers.resize(gdn_rows.size());
    staged.qsa_layers.resize(qsa_rows.size());

    // Pass 2: parallel copy + fused block-level Q8_0 <-> F16 conversion (zero full-layer FP32 intermediates).
    const size_t n_gdn_w = gdn_rows.size();
    const size_t n_qsa_w = qsa_rows.size();
    const size_t n_kv_blocks = total_kv_elems / 32u;
    const bool split_single_qsa = (n_qsa_w == 1u && n_kv_blocks >= 512u &&
                                   ((opts.target_kv_mode == 0 && mh.kv_type == MK_HYBRID_KV_Q8_0) ||
                                    (opts.target_kv_mode == 1 && mh.kv_type == MK_HYBRID_KV_F16)));
    const size_t total_work = n_gdn_w + (split_single_qsa ? 0u : n_qsa_w);

    auto populate_qsa_layer = [&](size_t qi, bool parallel_blocks, std::string& lerr) -> Status {
        const mk_mhsp_layer_t& lr = mp.layers[qsa_rows[qi].second];
        Qwen4QsaLayerState& qs = staged.qsa_layers[qi];
        qs.layer_id = lr.row.layer_id;
        qs.kv_mode = opts.target_kv_mode;

        if (opts.target_kv_mode == 0) {
            if (mh.kv_type == MK_HYBRID_KV_F16) {
                qs.k_data.assign(lr.k_bytes, lr.k_bytes + lr.kv_bytes_len);
                qs.v_data.assign(lr.v_bytes, lr.v_bytes + lr.kv_bytes_len);
            } else {
                // Fused direct Q8_0 -> F16 without full-layer FP32 heap buffers.
                qs.k_data.resize(total_kv_elems * 2u);
                qs.v_data.resize(total_kv_elems * 2u);
                if (parallel_blocks) {
                    constexpr size_t kBlkChunk = 256u;
                    const size_t n_chunks = (n_kv_blocks + kBlkChunk - 1u) / kBlkChunk;
                    const Status cst = parallel_for_checked(n_chunks * 2u, lerr, [&](size_t ci, std::string& cerr) -> Status {
                        const bool is_v = (ci >= n_chunks);
                        const size_t chunk_i = is_v ? (ci - n_chunks) : ci;
                        const size_t b0 = chunk_i * kBlkChunk;
                        const size_t nb = std::min(kBlkChunk, n_kv_blocks - b0);
                        const uint8_t* src_p = (is_v ? lr.v_bytes : lr.k_bytes) + b0 * 34u;
                        uint8_t* dst_p = (is_v ? qs.v_data.data() : qs.k_data.data()) + b0 * 64u;
                        return convert_q8_0_to_f16_blocks(src_p, nb, dst_p, cerr);
                    });
                    if (cst != Status::Ok) return cst;
                } else {
                    Status st = convert_q8_0_to_f16_blocks(lr.k_bytes, n_kv_blocks, qs.k_data.data(), lerr);
                    if (st != Status::Ok) return st;
                    st = convert_q8_0_to_f16_blocks(lr.v_bytes, n_kv_blocks, qs.v_data.data(), lerr);
                    if (st != Status::Ok) return st;
                }
            }
        } else {
            // Target KvMode::Q8 (32-element groups: de-interleaved int8 data + fp16 scales).
            qs.k_data.resize(total_kv_elems);
            qs.v_data.resize(total_kv_elems);
            qs.k_scales.resize(n_kv_blocks);
            qs.v_scales.resize(n_kv_blocks);
            if (mh.kv_type == MK_HYBRID_KV_Q8_0) {
                for (size_t b = 0; b < n_kv_blocks; ++b) {
                    const uint8_t* kp = lr.k_bytes + b * 34u;
                    const uint8_t* vp = lr.v_bytes + b * 34u;
                    qs.k_scales[b] = read_u16_le_safe(kp);
                    qs.v_scales[b] = read_u16_le_safe(vp);
                    std::memcpy(qs.k_data.data() + b * 32u, kp + 2u, 32u);
                    std::memcpy(qs.v_data.data() + b * 32u, vp + 2u, 32u);
                }
            } else if (parallel_blocks) {
                constexpr size_t kBlkChunk = 256u;
                const size_t n_chunks = (n_kv_blocks + kBlkChunk - 1u) / kBlkChunk;
                const Status cst = parallel_for_checked(n_chunks * 2u, lerr, [&](size_t ci, std::string& cerr) -> Status {
                    const bool is_v = (ci >= n_chunks);
                    const size_t chunk_i = is_v ? (ci - n_chunks) : ci;
                    const size_t b0 = chunk_i * kBlkChunk;
                    const size_t nb = std::min(kBlkChunk, n_kv_blocks - b0);
                    const uint8_t* src_p = (is_v ? lr.v_bytes : lr.k_bytes) + b0 * 64u;
                    uint8_t* dst_q = (is_v ? qs.v_data.data() : qs.k_data.data()) + b0 * 32u;
                    uint16_t* dst_s = (is_v ? qs.v_scales.data() : qs.k_scales.data()) + b0;
                    return convert_f16_to_q8_deinterleaved_blocks(src_p, nb, dst_q, dst_s, cerr);
                });
                if (cst != Status::Ok) return cst;
            } else {
                // Fused direct F16 -> Q8 de-interleaved without full-layer FP32 heap buffers.
                Status st = convert_f16_to_q8_deinterleaved_blocks(
                    lr.k_bytes, n_kv_blocks, qs.k_data.data(), qs.k_scales.data(), lerr);
                if (st != Status::Ok) return st;
                st = convert_f16_to_q8_deinterleaved_blocks(
                    lr.v_bytes, n_kv_blocks, qs.v_data.data(), qs.v_scales.data(), lerr);
                if (st != Status::Ok) return st;
            }
        }

        // Indexer pooled FP16 keys + partial-block running sum (`d_pool_sum`) from circular 64-slot ring.
        qs.pool_sum.assign(idx_dim, 0.0f);
        qs.pooled_keys_f16.assign(static_cast<size_t>(n_complete) * idx_dim, 0u);
        if (idx_dim > 0) {
            if (n_complete > 0u) {
                const size_t want_pooled = static_cast<size_t>(n_complete) * idx_dim;
                for (size_t i = 0; i < want_pooled; ++i) {
                    uint16_t h = 0;
                    if (!f32_to_f16_finite_fast(lr.indexer_pooled_keys[i], h)) {
                        lerr = "MHSP pooled indexer key overflows FP16";
                        return Status::InvalidRequest;
                    }
                    qs.pooled_keys_f16[i] = h;
                }
            }
            qs.indexer_ring.assign(lr.indexer_ring, lr.indexer_ring + lr.indexer_ring_len);
            const uint32_t rem = n_pos % block;
            const uint32_t tail_start = n_complete * block;
            for (uint32_t r = 0; r < rem; ++r) {
                const uint32_t slot = (tail_start + r) & (kQwen4IdxRingLen - 1u);
                const float* row = lr.indexer_ring + static_cast<size_t>(slot) * idx_dim;
                for (uint32_t d = 0; d < idx_dim; ++d) {
                    qs.pool_sum[d] += row[d];
                }
            }
        }
        return Status::Ok;
    };

    const Status par_st = parallel_for_checked(total_work, err, [&](size_t wi, std::string& lerr) -> Status {
        if (wi < n_gdn_w) {
            const mk_mhsp_layer_t& lr = mp.layers[gdn_rows[wi].second];
            Qwen4GdnLayerState& gs = staged.gdn_layers[wi];
            gs.layer_id = lr.row.layer_id;
            gs.ssm_state.assign(lr.gdn_state, lr.gdn_state + lr.gdn_state_len);
            gs.conv_state.assign(lr.gdn_conv_state, lr.gdn_conv_state + lr.gdn_conv_len);
            return Status::Ok;
        }
        return populate_qsa_layer(wi - n_gdn_w, /*parallel_blocks=*/false, lerr);
    });
    if (par_st != Status::Ok) return par_st;
    if (split_single_qsa) {
        const Status qst = populate_qsa_layer(0u, /*parallel_blocks=*/true, err);
        if (qst != Status::Ok) return qst;
    }

    out = std::move(staged);
    return Status::Ok;
}

Status pack_qwen4_gpu_snapshot(const Qwen4MhspState& state,
                               const Qwen4Geometry& geom,
                               const Qwen4MhspOptions& opts,
                               std::vector<uint8_t>& out_snapshot_bytes,
                               std::string& err) {
    err.clear();
    out_snapshot_bytes.clear();
    if (opts.has_dflash || opts.has_mtp || opts.has_recent_kv_ring || (opts.target_kv_mode != 0 && opts.target_kv_mode != 1)) {
        err = "UnsupportedArchitecture: unsupported Qwen4 GPU snapshot mode (disable MTP/DFlash2/recent-KV/Q4 KV)";
        return Status::UnsupportedArchitecture;
    }
    if (state.gdn_layers.size() != geom.n_gdn || state.qsa_layers.size() != geom.n_qsa) {
        err = "Qwen4MhspState layer counts do not match Qwen4Geometry";
        return Status::InvalidRequest;
    }
    if (geom.n_gdn > 0u && (geom.gdn_nk == 0u || (geom.gdn_nv % geom.gdn_nk) != 0u)) {
        err = "invalid Qwen4Geometry GDN head counts";
        return Status::InvalidRequest;
    }

    const uint32_t vpk = geom.gdn_nk > 0 ? (geom.gdn_nv / geom.gdn_nk) : 1u;
    const uint32_t qk_ch = 2u * geom.gdn_nk * geom.gdn_dk;
    const uint32_t taps = geom.gdn_dconv;
    const uint32_t channels = qk_ch + geom.gdn_nv * geom.gdn_dv;
    const uint32_t ple_rows = (geom.ple_conv_k > 1u && geom.ple_ngram > 0u)
                                  ? ((geom.ple_conv_k - 1u) * geom.ple_ngram)
                                  : 0u;
    const uint32_t ple_hist_cap = ple_rows + 1u;
    const size_t hc_dim = static_cast<size_t>(geom.hc) * geom.hidden;
    const size_t head_elems = static_cast<size_t>(geom.gdn_dv) * geom.gdn_dk;
    const size_t expected_ssm_elems = static_cast<size_t>(geom.gdn_nv) * head_elems;
    for (const auto& gs : state.gdn_layers) {
        if (gs.ssm_state.size() != expected_ssm_elems) {
            err = "Qwen4GdnLayerState ssm_state size does not match Qwen4Geometry";
            return Status::InvalidRequest;
        }
    }
    const size_t ple_ring_bytes = static_cast<size_t>(ple_hist_cap) * hc_dim * sizeof(float);
    const size_t conv_ring_bytes = static_cast<size_t>(taps) * channels * sizeof(float);

    // Exact layout planning pass (qwen4::GpuModel::prefix_buffers() + prefix_kv(n_pos)):
    // Compute exact total byte size and disjoint per-item offsets so we pre-reserve ONCE
    // and write all ring/tiled buffers directly into `out_snapshot_bytes` without temp vectors.
    struct PackTask {
        enum class Kind : uint8_t { PleRing, QsaPoolSum, GdnLayer, QsaKv };
        Kind kind = Kind::QsaKv;
        size_t layer_idx = 0;
        size_t offset = 0;
        size_t bytes = 0;
    };
    std::vector<PackTask> tasks;
    tasks.reserve(static_cast<size_t>(geom.n_layers) + state.qsa_layers.size() + 2u);

    size_t cursor = 0;
    auto advance_checked = [&](size_t n) -> bool {
        if (n > std::numeric_limits<size_t>::max() - cursor) return false;
        cursor += n;
        return true;
    };

    const size_t ple_prev_bytes = opts.has_ple ? (state.ple_prev.size() * sizeof(int64_t)) : 0u;
    if (!advance_checked(ple_prev_bytes)) {
        err = "snapshot byte size overflow";
        return Status::CapacityExceeded;
    }

    size_t gi = 0, qi = 0;
    for (uint32_t l = 0; l < geom.n_layers; ++l) {
        if (opts.has_ple && l == geom.ple_index) {
            tasks.push_back(PackTask{PackTask::Kind::PleRing, 0u, cursor, ple_ring_bytes});
            if (!advance_checked(ple_ring_bytes)) {
                err = "snapshot byte size overflow";
                return Status::CapacityExceeded;
            }
        }
        const bool is_qsa = (qi < state.qsa_layers.size() && state.qsa_layers[qi].layer_id == l);
        if (is_qsa) {
            const size_t ps_bytes = state.qsa_layers[qi].pool_sum.size() * sizeof(float);
            tasks.push_back(PackTask{PackTask::Kind::QsaPoolSum, qi, cursor, ps_bytes});
            ++qi;
            if (!advance_checked(ps_bytes)) {
                err = "snapshot byte size overflow";
                return Status::CapacityExceeded;
            }
        } else {
            if (gi >= state.gdn_layers.size()) {
                err = "missing GDN layer during GPU snapshot packing";
                return Status::InvalidRequest;
            }
            const size_t ssm_bytes = state.gdn_layers[gi].ssm_state.size() * sizeof(float);
            if (ssm_bytes > std::numeric_limits<size_t>::max() - conv_ring_bytes) {
                err = "snapshot byte size overflow";
                return Status::CapacityExceeded;
            }
            const size_t gdn_bytes = conv_ring_bytes + ssm_bytes;
            tasks.push_back(PackTask{PackTask::Kind::GdnLayer, gi, cursor, gdn_bytes});
            ++gi;
            if (!advance_checked(gdn_bytes)) {
                err = "snapshot byte size overflow";
                return Status::CapacityExceeded;
            }
        }
    }

    for (size_t i = 0; i < state.qsa_layers.size(); ++i) {
        const auto& qs = state.qsa_layers[i];
        const size_t kv_b = qs.k_data.size() + qs.v_data.size() +
                            qs.k_scales.size() * sizeof(uint16_t) +
                            qs.v_scales.size() * sizeof(uint16_t) +
                            qs.pooled_keys_f16.size() * sizeof(uint16_t);
        tasks.push_back(PackTask{PackTask::Kind::QsaKv, i, cursor, kv_b});
        if (!advance_checked(kv_b)) {
            err = "snapshot byte size overflow";
            return Status::CapacityExceeded;
        }
    }

    out_snapshot_bytes.reserve(cursor);
    out_snapshot_bytes.resize(cursor);
    uint8_t* base = out_snapshot_bytes.data();

    if (ple_prev_bytes > 0u) {
        std::memcpy(base, state.ple_prev.data(), ple_prev_bytes);
    }

    const Status par_st = parallel_for_checked(tasks.size(), err, [&](size_t ti, std::string&) -> Status {
        const PackTask& t = tasks[ti];
        uint8_t* dst = base + t.offset;
        switch (t.kind) {
            case PackTask::Kind::PleRing: {
                std::memset(dst, 0, ple_ring_bytes);
                if (!state.ple_hist.empty() && ple_rows > 0 &&
                    state.ple_hist.size() == static_cast<size_t>(ple_rows) * hc_dim) {
                    for (uint32_t r = 0; r < ple_rows; ++r) {
                        const int64_t p = static_cast<int64_t>(state.n_pos) - static_cast<int64_t>(ple_rows) + static_cast<int64_t>(r);
                        if (p < 0) continue;
                        const size_t slot = static_cast<size_t>(p % static_cast<int64_t>(ple_hist_cap));
                        std::memcpy(dst + slot * hc_dim * sizeof(float),
                                    state.ple_hist.data() + static_cast<size_t>(r) * hc_dim,
                                    hc_dim * sizeof(float));
                    }
                }
                break;
            }
            case PackTask::Kind::QsaPoolSum: {
                const auto& qs = state.qsa_layers[t.layer_idx];
                if (t.bytes > 0u) std::memcpy(dst, qs.pool_sum.data(), t.bytes);
                break;
            }
            case PackTask::Kind::GdnLayer: {
                const auto& gs = state.gdn_layers[t.layer_idx];
                // 1. Write conv_ring directly into destination slice.
                std::memset(dst, 0, conv_ring_bytes);
                if (taps > 1u && gs.conv_state.size() == static_cast<size_t>(taps - 1u) * channels) {
                    for (uint32_t r = 0; r < taps - 1u; ++r) {
                        const size_t slot = static_cast<size_t>((state.n_pos + 1u + r) % taps);
                        const float* src_row = gs.conv_state.data() + static_cast<size_t>(r) * channels;
                        uint8_t* dst_row_b = dst + slot * static_cast<size_t>(channels) * sizeof(float);
                        std::memcpy(dst_row_b, src_row, static_cast<size_t>(qk_ch) * sizeof(float));
                        for (uint32_t qh = 0; qh < geom.gdn_nk; ++qh) {
                            for (uint32_t v = 0; v < vpk; ++v) {
                                const uint32_t src_vh = qh * vpk + v;
                                const uint32_t dst_vh = v * geom.gdn_nk + qh;
                                std::memcpy(dst_row_b + (qk_ch + static_cast<size_t>(dst_vh) * geom.gdn_dv) * sizeof(float),
                                            src_row + qk_ch + static_cast<size_t>(src_vh) * geom.gdn_dv,
                                            static_cast<size_t>(geom.gdn_dv) * sizeof(float));
                            }
                        }
                    }
                }
                // 2. Write GGUF-tiled ssm_state directly into destination slice.
                uint8_t* ssm_dst = dst + conv_ring_bytes;
                const size_t head_bytes = head_elems * sizeof(float);
                for (uint32_t qh = 0; qh < geom.gdn_nk; ++qh) {
                    for (uint32_t v = 0; v < vpk; ++v) {
                        const uint32_t src_vh = qh * vpk + v;
                        const uint32_t dst_vh = v * geom.gdn_nk + qh;
                        std::memcpy(ssm_dst + static_cast<size_t>(dst_vh) * head_bytes,
                                    gs.ssm_state.data() + static_cast<size_t>(src_vh) * head_elems,
                                    head_bytes);
                    }
                }
                break;
            }
            case PackTask::Kind::QsaKv: {
                const auto& qs = state.qsa_layers[t.layer_idx];
                size_t off = 0;
                auto copy_part = [&](const void* src, size_t n) {
                    if (n == 0u) return;
                    std::memcpy(dst + off, src, n);
                    off += n;
                };
                copy_part(qs.k_data.data(), qs.k_data.size());
                copy_part(qs.v_data.data(), qs.v_data.size());
                copy_part(qs.k_scales.data(), qs.k_scales.size() * sizeof(uint16_t));
                copy_part(qs.v_scales.data(), qs.v_scales.size() * sizeof(uint16_t));
                copy_part(qs.pooled_keys_f16.data(), qs.pooled_keys_f16.size() * sizeof(uint16_t));
                break;
            }
        }
        return Status::Ok;
    });
    if (par_st != Status::Ok) {
        out_snapshot_bytes.clear();
        return par_st;
    }
    return Status::Ok;
}

Status export_qwen4_mhsp(const Qwen4MhspState& state,
                         const Qwen4Geometry& geom,
                         uint8_t kv_type,
                         int recurrent_quant,
                         const uint8_t model_fp[32],
                         const uint8_t tokenizer_fp[32],
                         const uint8_t adapter_fp[32],
                         std::vector<uint8_t>& out_mhsp,
                         std::string& err) {
    err.clear();
    out_mhsp.clear();
    if (state.n_pos == 0 || state.tok_hist.size() != state.n_pos) {
        err = "invalid Qwen4MhspState for MHSP export";
        return Status::InvalidRequest;
    }
    if (kv_type != MK_HYBRID_KV_F16 && kv_type != MK_HYBRID_KV_Q8_0) {
        err = "MHSP kv_type must be F16 (0) or Q8_0 (1)";
        return Status::InvalidRequest;
    }
    mk_hybrid_recurrent_quant_t rquant = MK_RECURRENT_FP32;
    if (recurrent_quant == 1) rquant = MK_RECURRENT_INT8_G32;
    else if (recurrent_quant == 2) rquant = MK_RECURRENT_BF16;
    else if (recurrent_quant != 0) {
        err = "MHSP recurrent_quant must be 0 (FP32), 1 (Int8Group32), or 2 (BF16)";
        return Status::InvalidRequest;
    }

    const uint32_t n_pos = state.n_pos;
    std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
    for (uint32_t i = 0; i < n_pos; ++i) {
        const uint32_t v = static_cast<uint32_t>(state.tok_hist[i]);
        tok_le[i * 4u + 0u] = static_cast<uint8_t>(v & 0xFFu);
        tok_le[i * 4u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        tok_le[i * 4u + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        tok_le[i * 4u + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    mk_mhsp_page_t mp{};
    mp.envelope.version = (rquant == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
    mp.envelope.flags = 0u;
    mp.envelope.n_pos = n_pos;
    mp.envelope.tmax = n_pos;
    std::memcpy(mp.envelope.model_fingerprint, model_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.tokenizer_fingerprint, tokenizer_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.adapter_fingerprint, adapter_fp, MK_SHA256_BYTES);
    sha256(tok_le.data(), tok_le.size(), mp.envelope.prefix_token_sha256);

    const uint32_t block = geom.idx_kpool ? geom.idx_kpool : kQwen4IdxBlock;
    mp.header.hidden = geom.hidden;
    mp.header.n_layers = geom.n_layers;
    mp.header.n_qsa = geom.n_qsa;
    mp.header.n_gdn = geom.n_gdn;
    mp.header.n_kv_heads = geom.n_kv_heads;
    mp.header.head_dim = geom.head_dim;
    mp.header.idx_hd = geom.idx_hd;
    mp.header.idx_kpool = block;
    mp.header.ple_index = state.ple_hist.empty() ? 0u : geom.ple_index;
    mp.header.hc = geom.hc;
    mp.header.gdn_nk = geom.gdn_nk;
    mp.header.gdn_nv = geom.gdn_nv;
    mp.header.gdn_dk = geom.gdn_dk;
    mp.header.gdn_dv = geom.gdn_dv;
    mp.header.gdn_dconv = geom.gdn_dconv;
    mp.header.ple_conv_k = state.ple_hist.empty() ? 1u : geom.ple_conv_k;
    mp.header.ple_ngram = state.ple_hist.empty() ? 0u : geom.ple_ngram;
    mp.header.vocab = geom.vocab;
    mp.header.kv_type = kv_type;
    mp.header.has_mtp = state.has_mtp_layer ? 1u : 0u;
    mp.header.enable_thinking = 0u;

    std::vector<std::vector<uint8_t>> k_bufs(state.qsa_layers.size());
    std::vector<std::vector<uint8_t>> v_bufs(state.qsa_layers.size());
    std::vector<std::vector<float>> pool_f32_bufs(state.qsa_layers.size());
    std::vector<std::vector<float>> ring_bufs(state.qsa_layers.size());
    std::vector<mk_mhsp_layer_t> rows;
    rows.reserve(geom.n_layers + (state.has_mtp_layer ? 1u : 0u));

    size_t gi = 0, qi = 0;
    for (uint32_t l = 0; l < geom.n_layers; ++l) {
        if (qi < state.qsa_layers.size() && state.qsa_layers[qi].layer_id == l) {
            const auto& qs = state.qsa_layers[qi];
            const size_t total = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
            if (qs.kv_mode == 0 && kv_type == MK_HYBRID_KV_F16) {
                k_bufs[qi] = qs.k_data;
                v_bufs[qi] = qs.v_data;
            } else if (qs.kv_mode == 1 && kv_type == MK_HYBRID_KV_Q8_0) {
                const size_t n_blocks = total / 32u;
                k_bufs[qi].resize(n_blocks * 34u);
                v_bufs[qi].resize(n_blocks * 34u);
                for (size_t b = 0; b < n_blocks; ++b) {
                    k_bufs[qi][b * 34u + 0u] = static_cast<uint8_t>(qs.k_scales[b] & 0xFFu);
                    k_bufs[qi][b * 34u + 1u] = static_cast<uint8_t>(qs.k_scales[b] >> 8);
                    std::memcpy(&k_bufs[qi][b * 34u + 2u], &qs.k_data[b * 32u], 32u);
                    v_bufs[qi][b * 34u + 0u] = static_cast<uint8_t>(qs.v_scales[b] & 0xFFu);
                    v_bufs[qi][b * 34u + 1u] = static_cast<uint8_t>(qs.v_scales[b] >> 8);
                    std::memcpy(&v_bufs[qi][b * 34u + 2u], &qs.v_data[b * 32u], 32u);
                }
            } else {
                // Fused direct block-level cross-format conversion (zero full-layer FP32 heap buffers).
                const size_t n_blocks = total / 32u;
                if (qs.kv_mode == 1 && kv_type == MK_HYBRID_KV_F16) {
                    k_bufs[qi].resize(total * 2u);
                    v_bufs[qi].resize(total * 2u);
                    convert_q8_deinterleaved_to_f16_blocks(qs.k_data.data(), qs.k_scales.data(), n_blocks, k_bufs[qi].data());
                    convert_q8_deinterleaved_to_f16_blocks(qs.v_data.data(), qs.v_scales.data(), n_blocks, v_bufs[qi].data());
                } else {
                    k_bufs[qi].resize(n_blocks * 34u);
                    v_bufs[qi].resize(n_blocks * 34u);
                    convert_f16_to_q8_0_interleaved_blocks(qs.k_data.data(), n_blocks, k_bufs[qi].data());
                    convert_f16_to_q8_0_interleaved_blocks(qs.v_data.data(), n_blocks, v_bufs[qi].data());
                }
            }

            mk_mhsp_layer_t lr{};
            lr.row.layer_id = qs.layer_id;
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
            lr.row.presence = MK_MHSP_PRESENCE_KV;
            lr.k_bytes = k_bufs[qi].data();
            lr.v_bytes = v_bufs[qi].data();
            lr.kv_bytes_len = k_bufs[qi].size();
            if (geom.idx_hd > 0) {
                lr.row.presence |= MK_MHSP_PRESENCE_INDEXER;
                const uint32_t n_complete = n_pos / block;
                lr.row.pool_stride = block;
                lr.row.n_pool = n_complete;
                pool_f32_bufs[qi].resize(qs.pooled_keys_f16.size());
                for (size_t i = 0; i < qs.pooled_keys_f16.size(); ++i) {
                    pool_f32_bufs[qi][i] = f16_bits_to_f32(qs.pooled_keys_f16[i]);
                }
                lr.indexer_pooled_keys = pool_f32_bufs[qi].empty() ? nullptr : pool_f32_bufs[qi].data();
                lr.indexer_pooled_len = pool_f32_bufs[qi].size();
                if (qs.indexer_ring.size() == static_cast<size_t>(kQwen4IdxRingLen) * geom.idx_hd) {
                    ring_bufs[qi] = qs.indexer_ring;
                } else {
                    ring_bufs[qi].assign(static_cast<size_t>(kQwen4IdxRingLen) * geom.idx_hd, 0.0f);
                }
                lr.indexer_ring = ring_bufs[qi].data();
                lr.indexer_ring_len = ring_bufs[qi].size();
            } else {
                lr.row.pool_stride = 1u;
                lr.row.n_pool = n_pos;
            }
            rows.push_back(lr);
            ++qi;
        } else {
            if (gi >= state.gdn_layers.size()) {
                err = "missing GDN layer during MHSP export";
                return Status::InvalidRequest;
            }
            const auto& gs = state.gdn_layers[gi++];
            mk_mhsp_layer_t lr{};
            lr.row.layer_id = gs.layer_id;
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
            lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
            lr.row.pool_stride = 1u;
            lr.row.n_pool = n_pos;
            lr.gdn_state = const_cast<float*>(gs.ssm_state.data());
            lr.gdn_state_len = gs.ssm_state.size();
            lr.gdn_conv_state = const_cast<float*>(gs.conv_state.data());
            lr.gdn_conv_len = gs.conv_state.size();
            rows.push_back(lr);
        }
    }

    if (state.has_mtp_layer && !state.mtp_k_bytes.empty()) {
        mk_mhsp_layer_t lr{};
        lr.row.layer_id = static_cast<uint16_t>(geom.n_layers);
        lr.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
        lr.row.presence = MK_MHSP_PRESENCE_KV;
        lr.row.pool_stride = 1u;
        lr.row.n_pool = n_pos;
        lr.k_bytes = const_cast<uint8_t*>(state.mtp_k_bytes.data());
        lr.v_bytes = const_cast<uint8_t*>(state.mtp_v_bytes.data());
        lr.kv_bytes_len = state.mtp_k_bytes.size();
        rows.push_back(lr);
    }

    std::vector<float> last_h = state.mtp_h;
    if (last_h.empty()) last_h.assign(static_cast<size_t>(geom.hc) * geom.hidden, 0.0f);

    mp.layers = rows.data();
    mp.n_layer_rows = rows.size();
    mp.ple_conv = state.ple_hist.empty() ? nullptr : const_cast<float*>(state.ple_hist.data());
    mp.ple_conv_len = state.ple_hist.size();
    mp.tok_hist = const_cast<int32_t*>(state.tok_hist.data());
    mp.tok_hist_len = state.tok_hist.size();
    mp.last_h_nextn = last_h.data();
    mp.last_h_nextn_len = last_h.size();

    MkBufGuard encoded;
    size_t encoded_len = 0;
    const mk_status_t est = mk_mhsp_encode(&mp, rquant, &encoded.ptr, &encoded_len);
    if (est != MK_OK) {
        err = std::string("mk_mhsp_encode failed: ") + mk_status_str(est);
        return map_mk_status(est);
    }
    out_mhsp.assign(encoded.ptr, encoded.ptr + encoded_len);
    return Status::Ok;
}

Status parse_qwen4_mhsp_raw(const uint8_t* wire,
                            size_t wire_len,
                            const Qwen4Geometry& geom,
                            const Qwen4MhspOptions& opts,
                            int64_t pos_offset,
                            const Policy& policy,
                            const std::string& isolation_salt,
                            Qwen4MhspRawPlan& out,
                            std::string& err) {
    err.clear();
    out = Qwen4MhspRawPlan{};
    if (!wire || wire_len < 4u) {
        err = "empty or truncated MHSP payload";
        return Status::InvalidRequest;
    }
    if (pos_offset != 0) {
        err = "MHSP pages are full-prefix snapshots and require pos_offset == 0";
        return Status::InvalidRequest;
    }
    if (opts.has_dflash || opts.has_mtp) {
        err = "UnsupportedArchitecture: direct MHSP GPU hydration requires Qwen4 without MTP/DFlash2";
        return Status::UnsupportedArchitecture;
    }
    if (opts.has_recent_kv_ring || (opts.target_kv_mode != 0 && opts.target_kv_mode != 1)) {
        err = "UnsupportedArchitecture: Tintero Qwen4 MHSP hydration requires KvMode::F16 or KvMode::Q8 without recent ring";
        return Status::UnsupportedArchitecture;
    }
    if (opts.target_kv_mode == 1 && (geom.head_dim % 32u) != 0u) {
        err = "UnsupportedArchitecture: Tintero KvMode::Q8 requires head_dim divisible by 32";
        return Status::UnsupportedArchitecture;
    }
    if (std::memcmp(wire, "MHSP", 4u) != 0) {
        err = "invalid MHSP magic";
        return Status::InvalidRequest;
    }

    mk_hybrid_envelope_t env{};
    mk_status_t st = mk_hybrid_envelope_decode(wire, wire_len, &env);
    if (st != MK_OK) {
        err = std::string("MHSP envelope decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    const Status fp_st = verify_hybrid_envelope_fps(env, policy, err);
    if (fp_st != Status::Ok) return fp_st;

    const size_t fh_len = static_cast<size_t>(env.header_bytes) - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        err = "MHSP family header length mismatch";
        return Status::InvalidRequest;
    }
    const uint8_t* fh = wire + MK_HYBRID_ENVELOPE_BYTES;
    const uint8_t* payload = wire + env.header_bytes;
    const size_t payload_len = static_cast<size_t>(env.payload_bytes);

    mk_mhsp_header_t mh{};
    mh.hidden          = mk_read_u32_le(fh + 0u);
    mh.n_layers        = mk_read_u32_le(fh + 4u);
    mh.n_qsa           = mk_read_u32_le(fh + 8u);
    mh.n_gdn           = mk_read_u32_le(fh + 12u);
    mh.n_kv_heads      = mk_read_u32_le(fh + 16u);
    mh.head_dim        = mk_read_u32_le(fh + 20u);
    mh.idx_hd          = mk_read_u32_le(fh + 24u);
    mh.idx_kpool       = mk_read_u32_le(fh + 28u);
    mh.ple_index       = mk_read_u32_le(fh + 32u);
    mh.hc              = mk_read_u32_le(fh + 36u);
    mh.gdn_nk          = mk_read_u32_le(fh + 40u);
    mh.gdn_nv          = mk_read_u32_le(fh + 44u);
    mh.gdn_dk          = mk_read_u32_le(fh + 48u);
    mh.gdn_dv          = mk_read_u32_le(fh + 52u);
    mh.gdn_dconv       = mk_read_u32_le(fh + 56u);
    mh.ple_conv_k      = mk_read_u32_le(fh + 60u);
    mh.ple_ngram       = mk_read_u32_le(fh + 64u);
    mh.vocab           = mk_read_u32_le(fh + 68u);
    mh.kv_type         = fh[72u];
    mh.has_mtp         = fh[73u];
    mh.enable_thinking = fh[74u];
    mh.reserved        = fh[75u];

    if (mh.enable_thinking != 0u) {
        err = "MHSP header has enable_thinking != 0 (fail closed)";
        return Status::SecurityViolation;
    }
    if (mh.n_layers != geom.n_layers || mh.n_qsa != geom.n_qsa || mh.n_gdn != geom.n_gdn ||
        mh.n_kv_heads != geom.n_kv_heads || mh.head_dim != geom.head_dim ||
        mh.gdn_nk != geom.gdn_nk || mh.gdn_nv != geom.gdn_nv ||
        mh.gdn_dk != geom.gdn_dk || mh.gdn_dv != geom.gdn_dv ||
        mh.gdn_dconv != geom.gdn_dconv || mh.idx_hd != geom.idx_hd ||
        mh.hidden != geom.hidden || mh.hc != geom.hc) {
        err = "MHSP geometry does not match Tintero Qwen4 model geometry";
        return Status::UnsupportedArchitecture;
    }

    size_t kv_bytes = 0u, kv_fp32_pair_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    st = mk_mhsp_geometry(&mh, env.n_pos, &kv_bytes, &kv_fp32_pair_bytes, &ring_el,
                          &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        err = std::string("MHSP geometry invalid: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    const uint32_t n_pos = env.n_pos;
    if (n_pos == 0u) {
        err = "MHSP n_pos must be > 0";
        return Status::InvalidRequest;
    }
    if (geom.gdn_nk == 0u || (geom.gdn_nv % geom.gdn_nk) != 0u) {
        err = "invalid Tintero Qwen4Geometry GDN head counts";
        return Status::InvalidRequest;
    }
    const uint32_t block = geom.idx_kpool ? geom.idx_kpool : kQwen4IdxBlock;
    if (geom.idx_hd > 0u && mh.idx_kpool != block) {
        err = "MHSP idx_kpool does not match Tintero Qwen4Geometry idx_kpool";
        return Status::UnsupportedArchitecture;
    }

    uint64_t expected_rows_u64 = 0u;
    if (!mk_add_u64(static_cast<uint64_t>(mh.n_layers), static_cast<uint64_t>(mh.has_mtp), &expected_rows_u64) ||
        expected_rows_u64 > static_cast<uint64_t>(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        err = "MHSP layer row table truncated";
        return Status::InvalidRequest;
    }
    const size_t expected_rows = static_cast<size_t>(expected_rows_u64);
    std::vector<mk_mhsp_layer_row_t> rows(expected_rows);
    size_t pos = 0u;
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t* rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&mh, &rows[i], n_pos);
        if (st != MK_OK) {
            err = std::string("MHSP layer row invalid: ") + mk_status_str(st);
            return map_mk_status(st);
        }
    }
    st = mk_mhsp_validate_table(&mh, rows.data(), expected_rows);
    if (st != MK_OK) {
        err = std::string("MHSP layer table invalid: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    size_t ple_bytes = 0u, tok_hist_bytes = 0u, nextn_bytes = 0u, ssm_wire_bytes = 0u, conv_bytes = 0u;
    uint64_t f3[3];
    f3[0] = ple_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_bytes);
    if (st == MK_OK) { f3[0] = n_pos; f3[1] = 4u; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_hist_bytes); }
    if (st == MK_OK) { f3[0] = nextn_el; f3[1] = 4u; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_bytes); }
    if (st == MK_OK) { f3[0] = conv_el; f3[1] = 4u; st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_bytes); }
    if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &ssm_wire_bytes);
    if (st != MK_OK) {
        err = std::string("MHSP section byte length overflow: ") + mk_status_str(st);
        return map_mk_status(st);
    }

    // Compute exact per-row wire offsets across Sections 1..4 without copying or expanding GDN states.
    struct RowOffsets {
        size_t k_off = 0, v_off = 0;
        size_t ring_off = 0, pool_off = 0, pool_el = 0;
        size_t conv_off = 0, ssm_off = 0;
    };
    std::vector<RowOffsets> row_offs(expected_rows);
    size_t cur = pos;
    size_t expanded_body = 0u;

    // Section 1: KV pairs
    for (size_t i = 0; i < expected_rows; ++i) {
        if ((rows[i].presence & MK_MHSP_PRESENCE_KV) != 0u) {
            size_t kv_pair = 0u;
            f3[0] = 2u; f3[1] = kv_bytes;
            if (mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_pair) != MK_OK ||
                kv_pair > payload_len - cur ||
                !mk_add_size(expanded_body, kv_fp32_pair_bytes, &expanded_body)) {
                err = "MHSP KV section truncated or exceeds bounds";
                return Status::InvalidRequest;
            }
            row_offs[i].k_off = cur;
            row_offs[i].v_off = cur + kv_bytes;
            cur += kv_pair;
        }
    }
    // Section 2: Indexer state
    for (size_t i = 0; i < expected_rows; ++i) {
        if ((rows[i].presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t ring_b = 0u, pool_b = 0u, pool_el = 0u;
            f3[0] = ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
            if (st == MK_OK) {
                f3[0] = rows[i].n_pool; f3[1] = mh.idx_hd;
                st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &pool_el);
            }
            if (st == MK_OK) {
                f3[0] = pool_el; f3[1] = 4u;
                st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &pool_b);
            }
            if (st != MK_OK || ring_b > payload_len - cur || pool_b > payload_len - cur - ring_b ||
                !mk_add_size(expanded_body, ring_b, &expanded_body) ||
                !mk_add_size(expanded_body, pool_b, &expanded_body)) {
                err = "MHSP indexer section truncated or exceeds bounds";
                return Status::InvalidRequest;
            }
            row_offs[i].ring_off = cur;
            row_offs[i].pool_off = cur + ring_b;
            row_offs[i].pool_el = pool_el;
            cur += ring_b + pool_b;
        }
    }
    // Section 3: GDN conv + GDN raw recurrent state
    size_t fp32_ssm_bytes = 0u;
    f3[0] = state_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_ssm_bytes);
    if (st != MK_OK) {
        err = "MHSP GDN FP32 size overflow";
        return Status::CapacityExceeded;
    }
    for (size_t i = 0; i < expected_rows; ++i) {
        const uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            if (conv_bytes > payload_len - cur || !mk_add_size(expanded_body, conv_bytes, &expanded_body)) {
                err = "MHSP GDN conv section truncated";
                return Status::InvalidRequest;
            }
            row_offs[i].conv_off = cur;
            cur += conv_bytes;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (ssm_wire_bytes > payload_len - cur || !mk_add_size(expanded_body, fp32_ssm_bytes, &expanded_body)) {
                err = "MHSP GDN state section truncated";
                return Status::InvalidRequest;
            }
            row_offs[i].ssm_off = cur;
            cur += ssm_wire_bytes;
        }
    }
    // Section 4: PLE conv + tok_hist + last_h_nextn
    if (ple_bytes > payload_len - cur ||
        tok_hist_bytes > payload_len - cur - ple_bytes ||
        nextn_bytes != payload_len - cur - ple_bytes - tok_hist_bytes) {
        err = "MHSP payload length mismatch";
        return Status::InvalidRequest;
    }
    const size_t ple_off = cur;
    const size_t tok_off = cur + ple_bytes;
    const size_t nextn_off = tok_off + tok_hist_bytes;

    size_t expanded_total = 0u;
    if (!mk_add_size(static_cast<size_t>(env.header_bytes), expected_rows * MK_MHSP_LAYER_ROW_BYTES, &expanded_total) ||
        !mk_add_size(expanded_total, expanded_body, &expanded_total) ||
        !mk_add_size(expanded_total, ple_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, tok_hist_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, nextn_bytes, &expanded_total) ||
        expanded_total > MK_MAX_PAGE_BYTES) {
        err = "MHSP expanded FP32 size exceeds 256 MiB ceiling";
        return Status::CapacityExceeded;
    }

    // Validate tok_hist bounds & prefix_token_sha256 + last_h_nextn finiteness.
    Qwen4MhspRawPlan staged;
    staged.n_pos = n_pos;
    staged.kv_type = mh.kv_type;
    staged.recurrent_quant = static_cast<uint32_t>(env.recurrent_quant);
    staged.mongrel_kv_isolated = true;
    staged.isolation_salt = isolation_salt;
    staged.isolation_tag = isolation_tag(isolation_salt);
    staged.tok_hist.resize(n_pos);
    const uint8_t* tok_wire = payload + tok_off;
    for (uint32_t i = 0; i < n_pos; ++i) {
        const int32_t tid = mk_read_i32_le(tok_wire + static_cast<size_t>(i) * 4u);
        if (tid < 0 || static_cast<uint64_t>(static_cast<uint32_t>(tid)) >= static_cast<uint64_t>(mh.vocab) ||
            (geom.vocab > 0u && static_cast<uint32_t>(tid) >= geom.vocab)) {
            err = "MHSP tok_hist token ID outside vocabulary bounds";
            return Status::InvalidRequest;
        }
        staged.tok_hist[i] = tid;
    }
    if (opts.verify_prefix_token_sha256) {
        uint8_t got_tok_sha[MK_SHA256_BYTES];
        sha256(tok_wire, tok_hist_bytes, got_tok_sha);
        if (!mk_ct_eq(got_tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
            err = "MHSP prefix_token_sha256 mismatch";
            return Status::SecurityViolation;
        }
    }
    for (size_t i = 0; i < nextn_el; ++i) {
        float v = 0.0f;
        std::memcpy(&v, payload + nextn_off + i * 4u, sizeof(v));
        if (!std::isfinite(v)) {
            err = "MHSP last_h_nextn contains non-finite value";
            return Status::InvalidRequest;
        }
    }

    // Pack PLE prev + PLE ring directly from wire.
    const uint32_t ple_rows = (geom.ple_conv_k > 1u && geom.ple_ngram > 0u)
                                  ? ((geom.ple_conv_k - 1u) * geom.ple_ngram)
                                  : 0u;
    const size_t hc_dim = static_cast<size_t>(geom.hc) * geom.hidden;
    if (opts.has_ple) {
        if (ple_el == 0u || mh.ple_conv_k <= 1u || mh.ple_ngram == 0u || mh.hc == 0u) {
            err = "MHSP missing or invalid PLE conv state";
            return Status::InvalidRequest;
        }
        const uint64_t mh_ple_rows = static_cast<uint64_t>(mh.ple_conv_k - 1u) * static_cast<uint64_t>(mh.ple_ngram);
        if (ple_rows > 0u && mh_ple_rows != static_cast<uint64_t>(ple_rows)) {
            err = "MHSP ple_hist does not match Tintero Qwen4Geometry";
            return Status::UnsupportedArchitecture;
        }
        if (mh_ple_rows * static_cast<uint64_t>(hc_dim) != ple_el) {
            err = "MHSP ple_conv element count mismatch";
            return Status::InvalidRequest;
        }
        const size_t n_prev = std::max<size_t>(1u, geom.ple_ngram > 1u ? (geom.ple_ngram - 1u) : 1u);
        staged.ple_prev.assign(n_prev, geom.ple_eos);
        for (size_t i = 0; i < n_prev && i < n_pos; ++i) {
            staged.ple_prev[i] = static_cast<int64_t>(staged.tok_hist[n_pos - 1u - i]);
        }
        const uint32_t ple_hist_cap = ple_rows + 1u;
        staged.ple_ring.assign(static_cast<size_t>(ple_hist_cap) * hc_dim, 0.0f);
        const uint8_t* ple_wire = payload + ple_off;
        for (size_t i = 0; i < ple_el; ++i) {
            float v = 0.0f;
            std::memcpy(&v, ple_wire + i * 4u, sizeof(v));
            if (!std::isfinite(v)) {
                err = "MHSP ple_conv contains non-finite value";
                return Status::InvalidRequest;
            }
        }
        for (uint32_t r = 0; r < ple_rows; ++r) {
            const int64_t p = static_cast<int64_t>(n_pos) - static_cast<int64_t>(ple_rows) + static_cast<int64_t>(r);
            if (p < 0) continue;
            const size_t slot = static_cast<size_t>(p % static_cast<int64_t>(ple_hist_cap));
            std::memcpy(staged.ple_ring.data() + slot * hc_dim,
                        ple_wire + static_cast<size_t>(r) * hc_dim * sizeof(float),
                        hc_dim * sizeof(float));
        }
    }

    // Collect ascending GDN and QSA layer row indices.
    std::vector<uint8_t> seen_layer(geom.n_layers, 0u);
    std::vector<std::pair<uint16_t, size_t>> gdn_rows;
    std::vector<std::pair<uint16_t, size_t>> qsa_rows;
    gdn_rows.reserve(geom.n_gdn);
    qsa_rows.reserve(geom.n_qsa);
    const size_t total_kv_elems = static_cast<size_t>(n_pos) * geom.n_kv_heads * geom.head_dim;
    const uint32_t idx_dim = geom.idx_hd;
    const uint32_t n_complete = n_pos / block;

    for (size_t ri = 0; ri < expected_rows; ++ri) {
        const mk_mhsp_layer_row_t& lr = rows[ri];
        if (lr.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.layer_id >= geom.n_layers || seen_layer[lr.layer_id]) {
                err = "MHSP GDN layer_id out of range or duplicate";
                return Status::InvalidRequest;
            }
            seen_layer[lr.layer_id] = 1u;
            if ((lr.presence & MK_MHSP_PRESENCE_GDN) == 0u || (lr.presence & MK_MHSP_PRESENCE_CONV) == 0u) {
                err = "MHSP GDN layer missing state or conv payload";
                return Status::InvalidRequest;
            }
            gdn_rows.emplace_back(lr.layer_id, ri);
        } else if (lr.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.layer_id >= geom.n_layers || seen_layer[lr.layer_id]) {
                err = "MHSP QSA layer_id out of range or duplicate";
                return Status::InvalidRequest;
            }
            seen_layer[lr.layer_id] = 1u;
            if ((lr.presence & MK_MHSP_PRESENCE_KV) == 0u) {
                err = "MHSP QSA layer missing KV payload";
                return Status::InvalidRequest;
            }
            if (idx_dim > 0u) {
                if ((lr.presence & MK_MHSP_PRESENCE_INDEXER) == 0u ||
                    lr.pool_stride != block || lr.n_pool != n_complete) {
                    err = "MHSP QSA layer indexer metadata mismatch";
                    return Status::InvalidRequest;
                }
            }
            qsa_rows.emplace_back(lr.layer_id, ri);
        } else if (lr.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            // MTP layer row ignored when opts.has_mtp == false (still validate KV finiteness if present).
            if ((lr.presence & MK_MHSP_PRESENCE_KV) != 0u) {
                const mk_status_t kst = mk_hybrid_kv_validate_finite(
                    payload + row_offs[ri].k_off, kv_bytes, mh.kv_type, n_pos, mh.n_kv_heads, mh.head_dim);
                const mk_status_t vst = (kst == MK_OK) ? mk_hybrid_kv_validate_finite(
                    payload + row_offs[ri].v_off, kv_bytes, mh.kv_type, n_pos, mh.n_kv_heads, mh.head_dim) : kst;
                if (vst != MK_OK) {
                    err = "MHSP MTP KV contains non-finite values";
                    return map_mk_status(vst);
                }
            }
        }
    }
    if (gdn_rows.size() != geom.n_gdn || qsa_rows.size() != geom.n_qsa ||
        gdn_rows.size() + qsa_rows.size() != geom.n_layers) {
        err = "MHSP layer counts do not match Tintero Qwen4Geometry";
        return Status::UnsupportedArchitecture;
    }
    std::sort(gdn_rows.begin(), gdn_rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::sort(qsa_rows.begin(), qsa_rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    staged.gdn_layers.resize(gdn_rows.size());
    staged.qsa_layers.resize(qsa_rows.size());

    const uint32_t vpk = geom.gdn_nv / geom.gdn_nk;
    const uint32_t qk_ch = 2u * geom.gdn_nk * geom.gdn_dk;
    const uint32_t taps = geom.gdn_dconv;
    const uint32_t channels = qk_ch + geom.gdn_nv * geom.gdn_dv;
    const size_t n_kv_blocks = total_kv_elems / 32u;
    const size_t total_work = gdn_rows.size() + qsa_rows.size();

    const Status par_st = parallel_for_checked(total_work, err, [&](size_t wi, std::string& lerr) -> Status {
        if (wi < gdn_rows.size()) {
            const size_t ri = gdn_rows[wi].second;
            const RowOffsets& ro = row_offs[ri];
            Qwen4MhspRawGdnLayer& gl = staged.gdn_layers[wi];
            gl.layer_id = gdn_rows[wi].first;

            // Validate raw SSM wire slice in-place with ZERO FP32 allocation.
            const Status vst = validate_recurrent_wire_in_place(
                payload + ro.ssm_off, ssm_wire_bytes, state_el, env.recurrent_quant, lerr);
            if (vst != Status::Ok) return vst;
            gl.raw_ssm_offset = static_cast<size_t>(env.header_bytes) + ro.ssm_off;
            gl.raw_ssm_bytes = ssm_wire_bytes;
            gl.ssm_elements = state_el;

            // Validate conv_state finiteness & pack directly into GGUF-reordered ring.
            const uint8_t* conv_wire = payload + ro.conv_off;
            gl.conv_ring.assign(static_cast<size_t>(taps) * channels, 0.0f);
            if (taps > 1u && conv_el == static_cast<size_t>(taps - 1u) * channels) {
                for (size_t e = 0; e < conv_el; ++e) {
                    float v = 0.0f;
                    std::memcpy(&v, conv_wire + e * 4u, sizeof(v));
                    if (!std::isfinite(v)) {
                        lerr = "MHSP GDN conv_state contains non-finite value";
                        return Status::InvalidRequest;
                    }
                }
                for (uint32_t r = 0; r < taps - 1u; ++r) {
                    const size_t slot = static_cast<size_t>((n_pos + 1u + r) % taps);
                    const uint8_t* src_row = conv_wire + static_cast<size_t>(r) * channels * sizeof(float);
                    float* dst_row = gl.conv_ring.data() + slot * channels;
                    std::memcpy(dst_row, src_row, static_cast<size_t>(qk_ch) * sizeof(float));
                    for (uint32_t qh = 0; qh < geom.gdn_nk; ++qh) {
                        for (uint32_t v = 0; v < vpk; ++v) {
                            const uint32_t src_vh = qh * vpk + v;
                            const uint32_t dst_vh = v * geom.gdn_nk + qh;
                            std::memcpy(dst_row + qk_ch + static_cast<size_t>(dst_vh) * geom.gdn_dv,
                                        src_row + (qk_ch + static_cast<size_t>(src_vh) * geom.gdn_dv) * sizeof(float),
                                        static_cast<size_t>(geom.gdn_dv) * sizeof(float));
                        }
                    }
                }
            }
            return Status::Ok;
        }

        const size_t qi = wi - gdn_rows.size();
        const size_t ri = qsa_rows[qi].second;
        const RowOffsets& ro = row_offs[ri];
        Qwen4MhspRawQsaLayer& ql = staged.qsa_layers[qi];
        ql.layer_id = qsa_rows[qi].first;
        ql.kv_mode = opts.target_kv_mode;

        const uint8_t* k_wire = payload + ro.k_off;
        const uint8_t* v_wire = payload + ro.v_off;
        const mk_status_t kst = mk_hybrid_kv_validate_finite(k_wire, kv_bytes, mh.kv_type, n_pos, mh.n_kv_heads, mh.head_dim);
        if (kst != MK_OK) {
            lerr = "MHSP QSA K contains non-finite value";
            return map_mk_status(kst);
        }
        const mk_status_t vst = mk_hybrid_kv_validate_finite(v_wire, kv_bytes, mh.kv_type, n_pos, mh.n_kv_heads, mh.head_dim);
        if (vst != MK_OK) {
            lerr = "MHSP QSA V contains non-finite value";
            return map_mk_status(vst);
        }

        if (opts.target_kv_mode == 0 && mh.kv_type == MK_HYBRID_KV_F16) {
            // Exact wire-layout match: zero CPU copy!
            ql.direct_wire_kv = true;
            ql.raw_k_offset = static_cast<size_t>(env.header_bytes) + ro.k_off;
            ql.raw_v_offset = static_cast<size_t>(env.header_bytes) + ro.v_off;
            ql.raw_kv_bytes = kv_bytes;
        } else if (opts.target_kv_mode == 0) {
            ql.k_data.resize(total_kv_elems * 2u);
            ql.v_data.resize(total_kv_elems * 2u);
            Status cst = convert_q8_0_to_f16_blocks(k_wire, n_kv_blocks, ql.k_data.data(), lerr);
            if (cst != Status::Ok) return cst;
            cst = convert_q8_0_to_f16_blocks(v_wire, n_kv_blocks, ql.v_data.data(), lerr);
            if (cst != Status::Ok) return cst;
        } else {
            ql.k_data.resize(total_kv_elems);
            ql.v_data.resize(total_kv_elems);
            ql.k_scales.resize(n_kv_blocks);
            ql.v_scales.resize(n_kv_blocks);
            if (mh.kv_type == MK_HYBRID_KV_Q8_0) {
                for (size_t b = 0; b < n_kv_blocks; ++b) {
                    const uint8_t* kp = k_wire + b * 34u;
                    const uint8_t* vp = v_wire + b * 34u;
                    ql.k_scales[b] = read_u16_le_safe(kp);
                    ql.v_scales[b] = read_u16_le_safe(vp);
                    std::memcpy(ql.k_data.data() + b * 32u, kp + 2u, 32u);
                    std::memcpy(ql.v_data.data() + b * 32u, vp + 2u, 32u);
                }
            } else {
                Status cst = convert_f16_to_q8_deinterleaved_blocks(k_wire, n_kv_blocks, ql.k_data.data(), ql.k_scales.data(), lerr);
                if (cst != Status::Ok) return cst;
                cst = convert_f16_to_q8_deinterleaved_blocks(v_wire, n_kv_blocks, ql.v_data.data(), ql.v_scales.data(), lerr);
                if (cst != Status::Ok) return cst;
            }
        }

        ql.pool_sum.assign(idx_dim, 0.0f);
        ql.pooled_keys_f16.assign(static_cast<size_t>(n_complete) * idx_dim, 0u);
        if (idx_dim > 0u) {
            const uint8_t* ring_wire = payload + ro.ring_off;
            for (size_t i = 0; i < ring_el; ++i) {
                float v = 0.0f;
                std::memcpy(&v, ring_wire + i * 4u, sizeof(v));
                if (!std::isfinite(v)) {
                    lerr = "MHSP indexer ring contains non-finite value";
                    return Status::InvalidRequest;
                }
            }
            const uint8_t* pool_wire = payload + ro.pool_off;
            for (size_t i = 0; i < ro.pool_el; ++i) {
                float v = 0.0f;
                std::memcpy(&v, pool_wire + i * 4u, sizeof(v));
                uint16_t h16 = 0u;
                if (!std::isfinite(v) || !f32_to_f16_finite_fast(v, h16)) {
                    lerr = "MHSP pooled indexer key is non-finite or overflows FP16";
                    return Status::InvalidRequest;
                }
                ql.pooled_keys_f16[i] = h16;
            }
            const uint32_t rem = n_pos % block;
            const uint32_t tail_start = n_complete * block;
            for (uint32_t r = 0; r < rem; ++r) {
                const uint32_t slot = (tail_start + r) & (kQwen4IdxRingLen - 1u);
                const uint8_t* row_p = ring_wire + static_cast<size_t>(slot) * idx_dim * sizeof(float);
                for (uint32_t d = 0; d < idx_dim; ++d) {
                    float v = 0.0f;
                    std::memcpy(&v, row_p + static_cast<size_t>(d) * sizeof(float), sizeof(v));
                    ql.pool_sum[d] += v;
                }
            }
        }
        return Status::Ok;
    });
    if (par_st != Status::Ok) return par_st;

    out = std::move(staged);
    return Status::Ok;
}

std::vector<PinnedRingChunk> plan_pinned_ring_chunks(size_t total_bytes,
                                                     size_t slot_bytes,
                                                     size_t num_slots,
                                                     size_t start_slot) {
    std::vector<PinnedRingChunk> out;
    if (total_bytes == 0u || slot_bytes == 0u || num_slots == 0u) return out;
    const size_t n = (total_bytes + slot_bytes - 1u) / slot_bytes;
    out.reserve(n);
    size_t off = 0u;
    size_t slot = start_slot % num_slots;
    while (off < total_bytes) {
        const size_t chunk = std::min(slot_bytes, total_bytes - off);
        out.push_back(PinnedRingChunk{off, chunk, slot});
        off += chunk;
        slot = (slot + 1u) % num_slots;
    }
    return out;
}

}  // namespace tintero::mongrelkv
