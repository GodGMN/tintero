#pragma once

// RDNA 3 WMMA in the Qwen4 MoE expert tiles, -DTINTERO_QWEN4_RDNA3_WMMA=ON (the default for HIP builds).
//
//   D(16x16, f32) = wmma_f32_16x16x16_f16_w32(A(16x16, f16), B(16x16, f16), C(16x16, f32))
//
// Its wave32 fragment layout (GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA"), per lane l
// with p = l & 15:
//
//   A: 16 f16, element e is A[p][e]           one full row of A per lane
//   B: 16 f16, element e is B[e][p]           one full column of B per lane
//   D:  8 f32, element i is D[2 i + (l >> 4)][p]
//
// and lanes 16..31 must carry the same A and B values as lanes 0..15.
//
// The MoE tiles stage one 16-value row of weights per shared-memory line and one 16-value row of tokens per
// line, so lane p reads A row p and B column p straight out of those lines: one 32-byte load per operand, no
// cross-lane repack, and D element i is the weight row 2 i + (lane >> 4) of token p as the hardware returns
// it. Verified on gfx1100 against a dense reference by tests/qwen4_mma_wmma_parity_test.cu.
//
// A variant that instead translated the PTX mma16816 fragments into these fragments is gone: on hardware its
// accumulator repack was wrong (45.2 relative worst case, see that test's history for the review) and by then
// the direct path had replaced every caller.
//
// mma16832_s8 keeps the emulation: it feeds the IQ INT8 expert tiles, which the HIP build does not select
// (QWEN4_IQ_I8_TILES_PORTED).

// Only gfx1100 is validated on hardware (see the parity test's results in the commit that enabled this by
// default); gfx1101 and gfx1102 keep the emulation until someone runs the unit on them.
#if defined(__gfx1100__)
#define QWEN4_HAS_RDNA3_WMMA 1
#else
#define QWEN4_HAS_RDNA3_WMMA 0
#endif

#include <cstdint>

namespace qwen4::mma_emu {

// Declared in every pass so callers and tests can name them; only the body is gfx110x, and off that target
// the product is a no-op that no device path reaches (the MoE tiles keep the emulation there).
using WmmaHalf16 = _Float16 __attribute__((ext_vector_type(16)));
using WmmaFloat8 = float __attribute__((ext_vector_type(8)));

#if QWEN4_HAS_RDNA3_WMMA

// A 16x16x16 product whose A row and B column are each 16 contiguous halves: lane & 15 selects both, so the
// two fragments are one 32-byte load each. Lanes 16..31 load the same addresses as lanes 0..15, which is the
// replication the ISA requires. Accumulates into acc, whose element i ends up as A row 2 i + (lane >> 4) of
// column lane & 15.
__device__ __forceinline__ void wmma_product_16(const void* a_row, const void* b_col, WmmaFloat8& acc) {
    WmmaHalf16 a, b;
    __builtin_memcpy(&a, a_row, sizeof(a));
    __builtin_memcpy(&b, b_col, sizeof(b));
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}

#else

__device__ __forceinline__ void wmma_product_16(const void*, const void*, WmmaFloat8&) {}

#endif  // QWEN4_HAS_RDNA3_WMMA

}  // namespace qwen4::mma_emu
