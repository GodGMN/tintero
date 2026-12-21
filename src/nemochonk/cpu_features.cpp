#include "cpu_experts.hpp"

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace nemo::cpu {
namespace {

#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || \
    ((defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)))

inline uint64_t read_xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

inline void cpuid_leaf(int leaf, int subleaf, uint32_t out[4]) {
#if defined(_MSC_VER)
    int regs[4] = {};
    __cpuidex(regs, leaf, subleaf);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(regs[i]);
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(static_cast<unsigned>(leaf), static_cast<unsigned>(subleaf), a, b, c, d);
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
#endif
}

struct Features {
    bool avx2 = false;
    bool avx512 = false;

    Features() {
        uint32_t r0[4] = {};
        cpuid_leaf(0, 0, r0);
        if (r0[0] < 7) return;

        uint32_t r1[4] = {};
        cpuid_leaf(1, 0, r1);
        // ECX bits: FMA (12), OSXSAVE (27), AVX (28), F16C (29).
        constexpr uint32_t kLeaf1Req = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
        if ((r1[2] & kLeaf1Req) != kLeaf1Req) return;

        const uint64_t xcr0 = read_xcr0();
        // XMM (bit 1) and YMM (bit 2) state must be OS-enabled.
        if ((xcr0 & 0x6ull) != 0x6ull) return;

        uint32_t r7[4] = {};
        cpuid_leaf(7, 0, r7);
        // EBX bit 5 = AVX2.
        avx2 = (r7[1] & (1u << 5)) != 0;

        // AVX-512 requires ZMM state in XCR0 (opmask bit 5, ZMM_Hi256 bit 6, Hi16_ZMM bit 7)
        // plus AVX512F (EBX bit 16), AVX512BW (EBX bit 30), AVX512VL (EBX bit 31).
        constexpr uint64_t kAvx512Xcr0 = 0xE6ull;
        constexpr uint32_t kAvx512Bits = (1u << 16) | (1u << 30) | (1u << 31);
        avx512 = avx2 && ((xcr0 & kAvx512Xcr0) == kAvx512Xcr0) &&
                 ((r7[1] & kAvx512Bits) == kAvx512Bits);
    }
};

const Features& detect() {
    static const Features f;
    return f;
}

#else

struct Features {
    bool avx2 = false;
    bool avx512 = false;
};

const Features& detect() {
    static const Features f{};
    return f;
}

#endif

} // namespace

bool has_avx2() { return detect().avx2; }
bool has_avx512() { return detect().avx512; }

SimdLevel simd_level() {
    const Features& f = detect();
    if (f.avx512) return SimdLevel::Avx512;
    if (f.avx2) return SimdLevel::Avx2;
    return SimdLevel::Scalar;
}

bool available() {
    return has_avx2();
}

} // namespace nemo::cpu
