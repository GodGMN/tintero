#pragma once

// Native CUDA and HIP kernels for ggml TQ1_0 ternary weights (GGUF type 34).
//
// Block format (ggml block_tq1_0, QK_K = 256 weights, 54 bytes per block):
//   - qs[48] : bytes  0..47, 5 base-3 trits per byte (240 weights)
//   - qh[4]  : bytes 48..51, 4 base-3 trits per byte ( 16 weights)
//   - d      : bytes 52..53, IEEE-754 float16 block scale
//
// Element mapping for r in [0, 255]:
//   - r < 160 : byte = qs[r % 32],             trit index n = r / 32          (0..4)
//   - r < 240 : byte = qs[32 + (r - 160) % 16], trit index n = (r - 160) / 16 (0..4)
//   - r < 256 : byte = qh[(r - 240) % 4],      trit index n = (r - 240) / 4   (0..3)
//   q = uint8_t(byte * 3^n);  trit = ((uint32_t(q) * 3) >> 8) - 1  in {-1, 0, +1};
//   weight = float(d) * trit.
//
// Public API (namespace qwen4::tq1_0)
// -----------------------------------
// Constants & scalar/tile primitives:
//   - kBlockElems (256), kBlockBytes (54), row_bytes(K)
//   - trit(blk, loc)                       : host/device signed trit in {-1, 0, +1}
//   - value(blk, loc)                      : host/device exact FP32 dequantized weight
//   - unpack_row_f32(row, dst, K, scale)   : host/device row unpacker into FP32
//   - unpack_pair_f16(row, k)              : device 2-element packed FP16 (__half2 bits) at even k
//   - unpack16(row, k, out)                : device 16-element FP16 unpacker at 16-aligned k
//
// Dequantization to FP16 / FP32 (for cuBLAS / hipBLAS / dense_wmma prefill):
//   - launch_dequant_f16(w, row_bytes, out, K, N, stream)
//       Dequantizes N x K TQ1_0 matrix `w` to row-major FP16 `out[N, K]`. Bit-exact for finite d.
//   - launch_dequant_f32(w, row_bytes, out, K, N, stream)
//       Dequantizes N x K TQ1_0 matrix `w` to row-major FP32 `out[N, K]`.
//
// Decode / multi-column GEMV (M = 1..N columns; y[m, n] = sum_k w[n, k] * x[m, k]):
//   - launch_gemv(w, row_bytes, x, y, K, N, M, stream)
//       Exact FP32-activation GEMV for arbitrary M >= 1 (fast unrolled kernels for M = 1..8,
//       chunked in groups of <= 8 for larger M; split-K for small N <= 1024).
//   - launch_quantize_q8_1(x, xq, xds, K, M, stream)
//       Quantizes FP32 activations x[M, K] to Q8_1 (xq[M, K] int8 + xds[M, K/32] half2{d, sum}),
//       matching gpu_engine.cu's quantize_to_q8_1_kernel layout.
//   - launch_gemv_q8_1(w, row_bytes, xq, xds, y, K, N, M, stream)
//       Bandwidth-saturated Q8_1 __dp4a / v_dot4_i32_i8 GEMV for M >= 1 (fast unrolled kernels
//       for M = 1..8; consumes the same d_small_q8 / d_small_ds buffers as gpu_engine.cu).
//
// Prefill GEMM (M > 8 tokens; y[m, n] = sum_k w[n, k] * x[m, k]):
//   - launch_prefill(w, row_bytes, x_f16, y, K, N, M, split_ws, split_ws_elems, stream)
//       Fused tiled TQ1_0 -> shared FP16 -> Tensor Core MMA (CUDA sm_75+) / RDNA 3 WMMA
//       (HIP gfx1100) / emulated MMA (other HIP targets). Requires zero full-matrix FP16
//       weight workspace; uses optional `split_ws` for split-K when M and N are small.
//   - launch_prefill_f32(w, row_bytes, x_f32, x_f16_ws, y, K, N, M, split_ws, split_ws_elems, stream)
//       Converts FP32 `x_f32[M, K]` to `x_f16_ws[M, K]` and dispatches `launch_prefill`.
//
// Contract / requirements:
//   - K > 0 and K % 256 == 0; N > 0; M > 0.
//   - row_bytes >= (K / 256) * 54, and `w` and `row_bytes` must be 2-byte aligned for device
//     vectorized kernels (GGUF tensors are 32-byte aligned and 54 is even, so this always holds
//     for valid GGUF TQ1_0 tensors).
//   - `x` / `y` / `out` buffers are row-major: w[N, K], x[M, K], y[M, N].

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "device_arch.cuh"
#include "weights.hpp"

#if defined(STRATA_USE_HIP)
#include "mma_emulation.cuh"
#include "mma_rdna3_wmma.cuh"
#endif

namespace qwen4::tq1_0 {

constexpr int kBlockElems = 256;
constexpr int kBlockBytes = 54;

__host__ __device__ constexpr size_t row_bytes(int K) {
    return size_t(K / kBlockElems) * kBlockBytes;
}

namespace detail {

__host__ __device__ __forceinline__ uint16_t u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
}

__host__ __device__ __forceinline__ float half_bits_to_float(uint16_t bits) {
#if QWEN4_DEVICE_PASS
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = uint32_t(bits >> 15) << 31;
    uint32_t exp = (bits >> 10) & 31u, man = bits & 1023u, out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            exp = 113;
            while (!(man & 1024u)) {
                man <<= 1;
                --exp;
            }
            out = sign | (exp << 23) | ((man & 1023u) << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t pow3_u32(int n) {
    constexpr uint32_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
    return kPow3[n];
}

__host__ __device__ __forceinline__ int8_t decode_trit_byte(uint8_t b, int n) {
    const uint8_t q = static_cast<uint8_t>(uint32_t(b) * pow3_u32(n));
    return static_cast<int8_t>(((uint32_t(q) * 3u) >> 8) - 1u);
}

// Convert unsigned trit u in {0, 1, 2} (representing {-1, 0, +1}) and FP16 scale bits `d_bits`
// into exact IEEE-754 FP16 bits for float16(float(u - 1) * float(d)). Exact for all finite d.
__host__ __device__ __forceinline__ uint16_t trit_u_to_f16_bits(uint16_t d_bits, uint32_t u) {
    if (u == 1u) return static_cast<uint16_t>(d_bits & 0x8000u);
    return static_cast<uint16_t>(d_bits ^ (u == 0u ? 0x8000u : 0u));
}

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ uint16_t ld_u16_align2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float ld_half_align2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

// Load 4 bytes from a 2-byte aligned pointer (TQ1_0 blocks are 54 bytes, so odd blocks are 2 mod 4).
__device__ __forceinline__ uint32_t ld_u32_align2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
}

// SWAR step: advance two 16-bit lane pairs (bytes 0,2 in `lo` and bytes 1,3 in `hi`) by one base-3 digit
// and pack the 4 resulting unsigned trits {0, 1, 2} into bytes [0..3] of a uint32_t.
__device__ __forceinline__ uint32_t swar_step_trits(uint32_t& lo, uint32_t& hi) {
    lo = (lo & 0x00FF00FFu) * 3u;
    hi = (hi & 0x00FF00FFu) * 3u;
    return __byte_perm(lo, hi, 0x7351u);
}

// Extract 4 signed floats {-1, 0, +1} from a SWAR step and accumulate dot(trits, float4) into acc.
__device__ __forceinline__ float swar_dot4_f32(uint32_t lo, uint32_t hi, float4 xv, float acc) {
    const float t0 = static_cast<float>(static_cast<int>((lo >> 8) & 3u) - 1);
    const float t1 = static_cast<float>(static_cast<int>((hi >> 8) & 3u) - 1);
    const float t2 = static_cast<float>(static_cast<int>(lo >> 24) - 1);
    const float t3 = static_cast<float>(static_cast<int>(hi >> 24) - 1);
    return fmaf(t3, xv.w, fmaf(t2, xv.z, fmaf(t1, xv.y, fmaf(t0, xv.x, acc))));
}

// Convert 4 packed unsigned trits in {0, 1, 2} to 4 packed signed int8 trits in {-1, 0, +1}.
// Because every byte of u4 is <= 2, adding 0x7F7F7F7F never carries across byte lanes.
__device__ __forceinline__ int32_t trits_u4_to_i8x4(uint32_t u4) {
    return static_cast<int32_t>((u4 + 0x7F7F7F7Fu) ^ 0x80808080u);
}

// Convert 4 packed unsigned trits in `u4` (bytes 0..3, each in {0, 1, 2}) into 4 FP16 values (uint2).
__device__ __forceinline__ uint2 trits_u4_to_f16x4(uint16_t d_bits, uint32_t u4) {
    const uint32_t h0 = trit_u_to_f16_bits(d_bits, u4 & 0xFFu);
    const uint32_t h1 = trit_u_to_f16_bits(d_bits, (u4 >> 8) & 0xFFu);
    const uint32_t h2 = trit_u_to_f16_bits(d_bits, (u4 >> 16) & 0xFFu);
    const uint32_t h3 = trit_u_to_f16_bits(d_bits, (u4 >> 24) & 0xFFu);
    return make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
}

__device__ __forceinline__ float4 trits_u4_to_f32x4(float d, uint32_t u4) {
    const float f0 = static_cast<float>(static_cast<int>(u4 & 0xFFu) - 1) * d;
    const float f1 = static_cast<float>(static_cast<int>((u4 >> 8) & 0xFFu) - 1) * d;
    const float f2 = static_cast<float>(static_cast<int>((u4 >> 16) & 0xFFu) - 1) * d;
    const float f3 = static_cast<float>(static_cast<int>((u4 >> 24) & 0xFFu) - 1) * d;
    return make_float4(f0, f1, f2, f3);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t shared_pair(const __half* p) {
    uint32_t bits;
    memcpy(&bits, p, sizeof(bits));
    return bits;
}

#ifndef STRATA_USE_HIP
__device__ __forceinline__ void mma16816_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    asm volatile(
        "{ .reg .f32 d<4>;\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {d0,d1,d2,d3}, {%4,%5}, {%8}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%6,%7}, {%9}, {d0,d1,d2,d3}; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma16832_s8(int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(src), "r"(n));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
#else
__device__ __forceinline__ void mma16816_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    qwen4::mma_emu::mma16816(c, a, b0, b1);
}
#endif

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace detail

// ---------------------------------------------------------------------------
// Scalar / row / tile primitives
// ---------------------------------------------------------------------------

// Signed trit in {-1, 0, +1} at position `loc` (0..255) of the TQ1_0 block `blk`.
__host__ __device__ __forceinline__ int8_t trit(const uint8_t* blk, int loc) {
    if (loc < 160) {
        return detail::decode_trit_byte(blk[loc & 31], loc >> 5);
    } else if (loc < 240) {
        const int r = loc - 160;
        return detail::decode_trit_byte(blk[32 + (r & 15)], r >> 4);
    } else {
        const int r = loc - 240;
        return detail::decode_trit_byte(blk[48 + (r & 3)], r >> 2);
    }
}

// Exact dequantized FP32 weight at position `loc` (0..255) of the TQ1_0 block `blk`.
__host__ __device__ __forceinline__ float value(const uint8_t* blk, int loc) {
    const float d = detail::half_bits_to_float(detail::u16_unaligned(blk + 52));
    return d * static_cast<float>(trit(blk, loc));
}

// Unpack an entire TQ1_0 row of length `K` (multiple of 256) into FP32 `dst`, optionally scaled.
__host__ __device__ __forceinline__ void unpack_row_f32(const uint8_t* row, float* dst, int K, float scale = 1.0f) {
    const int nb = K / kBlockElems;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * kBlockBytes;
        const float d = detail::half_bits_to_float(detail::u16_unaligned(blk + 52)) * scale;
        float* out = dst + size_t(b) * kBlockElems;
        for (int n = 0; n < 5; ++n) {
            for (int m = 0; m < 32; ++m) {
                out[n * 32 + m] = static_cast<float>(detail::decode_trit_byte(blk[m], n)) * d;
            }
        }
        for (int n = 0; n < 5; ++n) {
            for (int m = 0; m < 16; ++m) {
                out[160 + n * 16 + m] = static_cast<float>(detail::decode_trit_byte(blk[32 + m], n)) * d;
            }
        }
        for (int n = 0; n < 4; ++n) {
            for (int m = 0; m < 4; ++m) {
                out[240 + n * 4 + m] = static_cast<float>(detail::decode_trit_byte(blk[48 + m], n)) * d;
            }
        }
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Unpack 2 consecutive weights at even `k` as packed __half2 bits (for MmaRows<QUANT_TQ1_0>::pair).
__device__ __forceinline__ uint32_t unpack_pair_f16(const uint8_t* __restrict__ row, int k) {
    const uint8_t* blk = row + size_t(k >> 8) * kBlockBytes;
    const uint16_t d_bits = detail::ld_u16_align2(blk + 52);
    const int loc = k & 255;
    const uint32_t u0 = static_cast<uint32_t>(static_cast<int>(trit(blk, loc)) + 1);
    const uint32_t u1 = static_cast<uint32_t>(static_cast<int>(trit(blk, loc + 1)) + 1);
    return uint32_t(detail::trit_u_to_f16_bits(d_bits, u0)) |
           (uint32_t(detail::trit_u_to_f16_bits(d_bits, u1)) << 16);
}

// Unpack 16 consecutive weights starting at `k` (multiple of 16) as packed FP16 into `out` (8-byte aligned).
__device__ __forceinline__ void unpack16(const uint8_t* __restrict__ row, int k, __half* __restrict__ out) {
    const uint8_t* blk = row + size_t(k >> 8) * kBlockBytes;
    const int loc = k & 255;
    const uint16_t d_bits = detail::ld_u16_align2(blk + 52);
    uint2* dst = reinterpret_cast<uint2*>(out);

    if (loc < 160) {
        const int n = loc >> 5;
        const uint32_t p3 = detail::pow3_u32(n);
        const uint8_t* src = blk + (loc & 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = detail::ld_u32_align2(src + 4 * i);
            uint32_t lo = ((w & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            uint32_t hi = (((w >> 8) & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            const uint32_t u4 = detail::swar_step_trits(lo, hi);
            dst[i] = detail::trits_u4_to_f16x4(d_bits, u4);
        }
    } else if (loc < 240) {
        const int n = (loc - 160) >> 4;
        const uint32_t p3 = detail::pow3_u32(n);
        const uint8_t* src = blk + 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = detail::ld_u32_align2(src + 4 * i);
            uint32_t lo = ((w & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            uint32_t hi = (((w >> 8) & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            const uint32_t u4 = detail::swar_step_trits(lo, hi);
            dst[i] = detail::trits_u4_to_f16x4(d_bits, u4);
        }
    } else {
        const uint32_t wh = detail::ld_u32_align2(blk + 48);
        uint32_t lo = wh & 0x00FF00FFu;
        uint32_t hi = (wh >> 8) & 0x00FF00FFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u4 = detail::swar_step_trits(lo, hi);
            dst[i] = detail::trits_u4_to_f16x4(d_bits, u4);
        }
    }
}

// ---------------------------------------------------------------------------
// Dequantization kernels (TQ1_0 -> FP16 / FP32)
// ---------------------------------------------------------------------------

// 8 lanes per 256-weight TQ1_0 block (4 blocks per warp, 16 blocks per 128-thread CTA).
// Every lane unpacks 32 weights = 8 coalesced 4-element chunks with zero branch divergence.
template <bool ToHalf>
__global__ void dequant_tq1_0_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                     void* __restrict__ out, int K, int N) {
    const int nb_row = K >> 8;
    const size_t total_blocks = size_t(N) * size_t(nb_row);
    const int tid = threadIdx.x;
    const size_t blk_linear = (size_t(blockIdx.x) * (blockDim.x >> 3)) + (tid >> 3);
    if (blk_linear >= total_blocks) return;

    const size_t row = blk_linear / size_t(nb_row);
    const int b = static_cast<int>(blk_linear - row * size_t(nb_row));
    const int t = tid & 7;
    const int s = t & 3;
    const int hi = t >> 2;

    const uint8_t* blk = w + row * row_bytes + size_t(b) * kBlockBytes;
    const uint16_t d_bits = detail::ld_u16_align2(blk + 52);
    const float d_f32 = ToHalf ? 0.0f : __half2float(__ushort_as_half(d_bits));

    const size_t dst_base = (row * size_t(K)) + (size_t(b) << 8);
    __half* dst16 = static_cast<__half*>(out) + dst_base;
    float* dst32 = static_cast<float*>(out) + dst_base;

    auto store4 = [&](int offset, uint32_t u4) {
        if constexpr (ToHalf) {
            const uint2 v = detail::trits_u4_to_f16x4(d_bits, u4);
            *reinterpret_cast<uint2*>(dst16 + offset) = v;
        } else {
            const float4 v = detail::trits_u4_to_f32x4(d_f32, u4);
            *reinterpret_cast<float4*>(dst32 + offset) = v;
        }
    };

    // Part 1: qs[0..31] -> elements 0..159 (5 steps x 4 elements per lane).
    const uint32_t w0 = detail::ld_u32_align2(blk + 4 * t);
    uint32_t lo0 = w0 & 0x00FF00FFu;
    uint32_t hi0 = (w0 >> 8) & 0x00FF00FFu;
    #pragma unroll
    for (int n = 0; n < 5; ++n) {
        const uint32_t u4 = detail::swar_step_trits(lo0, hi0);
        store4(n * 32 + 4 * t, u4);
    }

    // Part 2: qs[32..47] + qh[0..3] -> elements 160..255 (3 steps x 4 elements per lane).
    const uint32_t w1 = detail::ld_u32_align2(blk + 32 + 4 * s);
    const uint32_t mul_init = hi ? 27u : 1u;
    uint32_t lo1 = ((w1 & 0x00FF00FFu) * mul_init) & 0x00FF00FFu;
    uint32_t hi1 = (((w1 >> 8) & 0x00FF00FFu) * mul_init) & 0x00FF00FFu;

    const uint32_t u_a = detail::swar_step_trits(lo1, hi1);
    const uint32_t u_b = detail::swar_step_trits(lo1, hi1);
    store4(160 + hi * 48 + 4 * s, u_a);
    store4(176 + hi * 48 + 4 * s, u_b);

    uint32_t lo_c = lo1, hi_c = hi1;
    if (hi) {
        const uint32_t wh = detail::ld_u32_align2(blk + 48);
        const uint32_t p3 = (s == 0) ? 1u : (s == 1) ? 3u : (s == 2) ? 9u : 27u;
        lo_c = ((wh & 0x00FF00FFu) * p3) & 0x00FF00FFu;
        hi_c = (((wh >> 8) & 0x00FF00FFu) * p3) & 0x00FF00FFu;
    }
    const uint32_t u_c = detail::swar_step_trits(lo_c, hi_c);
    store4(192 + hi * 48 + 4 * s, u_c);
}

inline void launch_dequant_f16(const uint8_t* w, size_t rb, __half* out, int K, int N,
                               cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0) return;
    const size_t total_blocks = size_t(N) * size_t(K >> 8);
    constexpr int kThreads = 128;  // 16 TQ1_0 blocks per CTA
    constexpr size_t kBlocksPerCta = kThreads >> 3;
    const unsigned grid = static_cast<unsigned>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    dequant_tq1_0_kernel<true><<<grid, kThreads, 0, stream>>>(w, rb, out, K, N);
}

inline void launch_dequant_f32(const uint8_t* w, size_t rb, float* out, int K, int N,
                               cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0) return;
    const size_t total_blocks = size_t(N) * size_t(K >> 8);
    constexpr int kThreads = 128;
    constexpr size_t kBlocksPerCta = kThreads >> 3;
    const unsigned grid = static_cast<unsigned>((total_blocks + kBlocksPerCta - 1) / kBlocksPerCta);
    dequant_tq1_0_kernel<false><<<grid, kThreads, 0, stream>>>(w, rb, out, K, N);
}

// ---------------------------------------------------------------------------
// Q8_1 activation quantizer (matches gpu_engine.cu quantize_to_q8_1_kernel)
// ---------------------------------------------------------------------------

static __global__ void quantize_q8_1_kernel(const float* __restrict__ src, int8_t* __restrict__ q_out,
                                     __half2* __restrict__ ds_out, int n_blocks) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(b) * 32 + lane;
    const float v = src[base];

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    q_out[base] = static_cast<int8_t>(q);

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }
    if (lane == 0) ds_out[b] = __floats2half2_rn(d, d * static_cast<float>(qsum));
}

inline void launch_quantize_q8_1(const float* x, int8_t* xq, __half2* xds, int K, int M,
                                 cudaStream_t stream = nullptr) {
    if (K <= 0 || M <= 0) return;
    const int n_blocks = M * (K >> 5);
    quantize_q8_1_kernel<<<(n_blocks + 3) / 4, dim3(32, 4), 0, stream>>>(x, xq, xds, n_blocks);
}

// ---------------------------------------------------------------------------
// Decode / verify GEMV kernels (FP32 exact activations & Q8_1 __dp4a)
// ---------------------------------------------------------------------------

namespace detail {

// Stage up to 4 contiguous TQ1_0 blocks (216 bytes = 27 x uint2) for one warp into `s_u16`
// (used by small-N split-K kernels).
__device__ __forceinline__ void stage_warp_4blocks(const uint8_t* __restrict__ row_ptr,
                                                   int b0, int nb, bool aligned8,
                                                   int lane, uint16_t* s_u16) {
    const uint8_t* src = row_ptr + size_t(b0) * kBlockBytes;
    if (aligned8 && b0 + 4 <= nb) {
        if (lane < 27) {
            reinterpret_cast<uint2*>(s_u16)[lane] = reinterpret_cast<const uint2*>(src)[lane];
        }
    } else {
        const int n_blks = min(4, nb - b0);
        const int n_u16 = n_blks * (kBlockBytes / 2);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
        for (int i = lane; i < n_u16; i += 32) {
            s_u16[i] = src16[i];
        }
    }
    __syncwarp();
}

// Cooperatively stage 32 rows x 4 TQ1_0 blocks (216 B/row) into s_w[32][57] using 4 warps.
// Row stride is 57 uint32_t (odd -> zero shared-memory bank conflicts when lane 0..31 reads row 0..31).
__device__ __forceinline__ void stage_cta_32x4(const uint8_t* __restrict__ w, size_t row_bytes,
                                               int row0, int N, int b0, int nb, bool aligned8,
                                               int warp, int lane, uint32_t (*s_w)[57]) {
    if (aligned8 && b0 + 4 <= nb) {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = warp * 8 + ri;
            if (row0 + r < N && lane < 27) {
                const uint2 v = reinterpret_cast<const uint2*>(
                    w + size_t(row0 + r) * row_bytes + size_t(b0) * kBlockBytes)[lane];
                s_w[r][2 * lane + 0] = v.x;
                s_w[r][2 * lane + 1] = v.y;
            }
        }
    } else {
        const int rem_u16 = min(4, nb - b0) * (kBlockBytes / 2);
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = warp * 8 + ri;
            if (row0 + r < N) {
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(
                    w + size_t(row0 + r) * row_bytes + size_t(b0) * kBlockBytes);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_w[r]);
                for (int i = lane; i < rem_u16; i += 32) dst16[i] = src16[i];
            }
        }
    }
}

__device__ __forceinline__ float dot_i8x4_f32(int32_t t4, float4 xv, float acc) {
    const float t0 = static_cast<float>(static_cast<int8_t>(t4));
    const float t1 = static_cast<float>(static_cast<int8_t>(t4 >> 8));
    const float t2 = static_cast<float>(static_cast<int8_t>(t4 >> 16));
    const float t3 = static_cast<float>(static_cast<int8_t>(t4 >> 24));
    return fmaf(t3, xv.w, fmaf(t2, xv.z, fmaf(t1, xv.y, fmaf(t0, xv.x, acc))));
}

// Evaluate one complete 256-weight TQ1_0 block `blk` (in shared memory) against NT Q8_1 activation vectors.
// All 32 lanes in a warp call this at the same `b` for 32 different output rows -> 32-way uniform broadcast
// of xq and xds, zero branch divergence, and only 8 I2F+FMA ops per 256 weights per column.
template <int NT>
__device__ __forceinline__ void eval_block_q8_bcast(const uint8_t* blk, const int8_t* __restrict__ xq,
                                                    const __half2* __restrict__ xds, int K, int k_ds, int b,
                                                    float acc[NT]) {
    const float d = ld_half_align2(blk + 52);
    const int k_base = b << 8;
    const int ds_base = b << 3;

    float bsum[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) bsum[m] = 0.0f;

    auto dot_group32 = [&](const int32_t tw[8], int g_off, int ds_idx) {
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const int4* xp = reinterpret_cast<const int4*>(xq + size_t(m) * K + k_base + g_off);
            const int4 a = __ldg(xp);
            const int4 b4 = __ldg(xp + 1);
            if constexpr (NT == 1) {
                int32_t s0 = __dp4a(tw[0], a.x, 0);
                int32_t s1 = __dp4a(tw[4], b4.x, 0);
                s0 = __dp4a(tw[1], a.y, s0);
                s1 = __dp4a(tw[5], b4.y, s1);
                s0 = __dp4a(tw[2], a.z, s0);
                s1 = __dp4a(tw[6], b4.z, s1);
                s0 = __dp4a(tw[3], a.w, s0);
                s1 = __dp4a(tw[7], b4.w, s1);
                bsum[m] = fmaf(__low2float(__ldg(xds + size_t(m) * k_ds + ds_base + ds_idx)),
                               static_cast<float>(s0 + s1), bsum[m]);
            } else {
                int32_t s = __dp4a(tw[0], a.x, 0);
                s = __dp4a(tw[1], a.y, s);
                s = __dp4a(tw[2], a.z, s);
                s = __dp4a(tw[3], a.w, s);
                s = __dp4a(tw[4], b4.x, s);
                s = __dp4a(tw[5], b4.y, s);
                s = __dp4a(tw[6], b4.z, s);
                s = __dp4a(tw[7], b4.w, s);
                bsum[m] = fmaf(__low2float(__ldg(xds + size_t(m) * k_ds + ds_base + ds_idx)),
                               static_cast<float>(s), bsum[m]);
            }
        }
    };

    // Groups 0..4 from qs[0..31] (8 x u32 -> 5 trits)
    uint32_t lo[8], hi[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = ld_u32_align2(blk + 4 * i);
        lo[i] = q & 0x00FF00FFu;
        hi[i] = (q >> 8) & 0x00FF00FFu;
    }
    #pragma unroll
    for (int n = 0; n < 5; ++n) {
        int32_t tw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo[i], hi[i]));
        dot_group32(tw, n * 32, n);
    }

    // Groups 5, 6, 7 from qs[32..47] + qh[0..3]
    uint32_t lo2[4], hi2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = ld_u32_align2(blk + 32 + 4 * i);
        lo2[i] = q & 0x00FF00FFu;
        hi2[i] = (q >> 8) & 0x00FF00FFu;
    }
    // Group 5 (trits 0, 1)
    {
        int32_t tw[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo2[i], hi2[i]));
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[4 + i] = trits_u4_to_i8x4(swar_step_trits(lo2[i], hi2[i]));
        dot_group32(tw, 160, 5);
    }
    // Group 6 (trits 2, 3)
    {
        int32_t tw[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo2[i], hi2[i]));
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[4 + i] = trits_u4_to_i8x4(swar_step_trits(lo2[i], hi2[i]));
        dot_group32(tw, 192, 6);
    }
    // Group 7 (trit 4 of qs[32..47] + trits 0..3 of qh[0..3])
    {
        int32_t tw[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo2[i], hi2[i]));
        const uint32_t qh = ld_u32_align2(blk + 48);
        uint32_t loh = qh & 0x00FF00FFu, hih = (qh >> 8) & 0x00FF00FFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[4 + i] = trits_u4_to_i8x4(swar_step_trits(loh, hih));
        dot_group32(tw, 224, 7);
    }

    #pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = fmaf(d, bsum[m], acc[m]);
}

// Register-lean variant for NT = 5..8 single-pass decode/verify on large N:
// splits qs[0..31] into two 4-word halves (lo[4], hi[4], tw[4], one int4 load at a time),
// halving live unpack registers so 5..8 columns read weights once from DRAM without spilling.
template <int NT>
__device__ __forceinline__ void eval_block_q8_bcast_half16(const uint8_t* blk, const int8_t* __restrict__ xq,
                                                           const __half2* __restrict__ xds, int K, int k_ds, int b,
                                                           float acc[NT]) {
    const float d = ld_half_align2(blk + 52);
    const int k_base = b << 8;
    const int ds_base = b << 3;

    float bsum[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) bsum[m] = 0.0f;

    auto dot_half16 = [&](const int32_t tw[4], int g_off, int ds_idx) {
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const int4 a = __ldg(reinterpret_cast<const int4*>(xq + size_t(m) * K + k_base + g_off));
            int32_t s = __dp4a(tw[0], a.x, 0);
            s = __dp4a(tw[1], a.y, s);
            s = __dp4a(tw[2], a.z, s);
            s = __dp4a(tw[3], a.w, s);
            bsum[m] = fmaf(__low2float(__ldg(xds + size_t(m) * k_ds + ds_base + ds_idx)),
                           static_cast<float>(s), bsum[m]);
        }
    };

    // Half A of groups 0..4: qs[0..15]
    {
        uint32_t lo[4], hi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld_u32_align2(blk + 4 * i);
            lo[i] = q & 0x00FF00FFu;
            hi[i] = (q >> 8) & 0x00FF00FFu;
        }
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            int32_t tw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo[i], hi[i]));
            dot_half16(tw, n * 32, n);
        }
    }
    // Half B of groups 0..4: qs[16..31]
    {
        uint32_t lo[4], hi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld_u32_align2(blk + 16 + 4 * i);
            lo[i] = q & 0x00FF00FFu;
            hi[i] = (q >> 8) & 0x00FF00FFu;
        }
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            int32_t tw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo[i], hi[i]));
            dot_half16(tw, n * 32 + 16, n);
        }
    }
    // Groups 5, 6, 7 (first half): qs[32..47]
    {
        uint32_t lo[4], hi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld_u32_align2(blk + 32 + 4 * i);
            lo[i] = q & 0x00FF00FFu;
            hi[i] = (q >> 8) & 0x00FF00FFu;
        }
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            int32_t tw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo[i], hi[i]));
            dot_half16(tw, 160 + n * 16, 5 + (n >> 1));
        }
    }
    // Group 7 (second half): qh[0..3]
    {
        const uint32_t qh = ld_u32_align2(blk + 48);
        uint32_t loh = qh & 0x00FF00FFu, hih = (qh >> 8) & 0x00FF00FFu;
        int32_t tw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(loh, hih));
        dot_half16(tw, 240, 7);
    }

    #pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = fmaf(d, bsum[m], acc[m]);
}

// Evaluate one complete 256-weight TQ1_0 block `blk` (in shared memory) against NT FP32 activation vectors
// (32-way uniform broadcast of x across all 32 output rows in the warp).
template <int NT>
__device__ __forceinline__ void eval_block_f32_bcast(const uint8_t* blk, const float* __restrict__ x,
                                                     int K, int b, float acc[NT]) {
    const float d = ld_half_align2(blk + 52);
    const int k_base = b << 8;

    float bsum[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) bsum[m] = 0.0f;

    uint32_t lo[8], hi[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = ld_u32_align2(blk + 4 * i);
        lo[i] = q & 0x00FF00FFu;
        hi[i] = (q >> 8) & 0x00FF00FFu;
    }
    #pragma unroll
    for (int n = 0; n < 5; ++n) {
        int32_t tw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo[i], hi[i]));
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * K + k_base + n * 32);
            float s = bsum[m];
            #pragma unroll
            for (int i = 0; i < 8; ++i) s = dot_i8x4_f32(tw[i], __ldg(xp + i), s);
            bsum[m] = s;
        }
    }

    uint32_t lo2[4], hi2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = ld_u32_align2(blk + 32 + 4 * i);
        lo2[i] = q & 0x00FF00FFu;
        hi2[i] = (q >> 8) & 0x00FF00FFu;
    }
    #pragma unroll
    for (int n = 0; n < 5; ++n) {
        int32_t tw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) tw[i] = trits_u4_to_i8x4(swar_step_trits(lo2[i], hi2[i]));
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * K + k_base + 160 + n * 16);
            float s = bsum[m];
            #pragma unroll
            for (int i = 0; i < 4; ++i) s = dot_i8x4_f32(tw[i], __ldg(xp + i), s);
            bsum[m] = s;
        }
    }

    const uint32_t qh = ld_u32_align2(blk + 48);
    uint32_t loh = qh & 0x00FF00FFu, hih = (qh >> 8) & 0x00FF00FFu;
    int32_t twh[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) twh[i] = trits_u4_to_i8x4(swar_step_trits(loh, hih));
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * K + k_base + 240);
        float s = bsum[m];
        #pragma unroll
        for (int i = 0; i < 4; ++i) s = dot_i8x4_f32(twh[i], __ldg(xp + i), s);
        acc[m] = fmaf(d, s, acc[m]);
    }
}

// Convergent 8-lane-per-block unpacker for small-N split-K kernels (where 8 warps cooperate on 1 row).
__device__ __forceinline__ void unpack_lane32_i8x4(const uint8_t* blk, int t, int32_t trits[8]) {
    const int s = t & 3;
    const int hi = t >> 2;
    const uint32_t mul_init = hi ? 27u : 1u;
    const uint32_t p3_h = (s == 0) ? 1u : (s == 1) ? 3u : (s == 2) ? 9u : 27u;

    const uint32_t w0 = ld_u32_align2(blk + 4 * t);
    uint32_t lo0 = w0 & 0x00FF00FFu;
    uint32_t hi0 = (w0 >> 8) & 0x00FF00FFu;
    #pragma unroll
    for (int n = 0; n < 5; ++n) {
        trits[n] = trits_u4_to_i8x4(swar_step_trits(lo0, hi0));
    }

    const uint32_t w1 = ld_u32_align2(blk + 32 + 4 * s);
    uint32_t lo1 = ((w1 & 0x00FF00FFu) * mul_init) & 0x00FF00FFu;
    uint32_t hi1 = (((w1 >> 8) & 0x00FF00FFu) * mul_init) & 0x00FF00FFu;

    trits[5] = trits_u4_to_i8x4(swar_step_trits(lo1, hi1));
    trits[6] = trits_u4_to_i8x4(swar_step_trits(lo1, hi1));

    uint32_t lo_c = lo1, hi_c = hi1;
    if (hi) {
        const uint32_t wh = ld_u32_align2(blk + 48);
        lo_c = ((wh & 0x00FF00FFu) * p3_h) & 0x00FF00FFu;
        hi_c = (((wh >> 8) & 0x00FF00FFu) * p3_h) & 0x00FF00FFu;
    }
    trits[7] = trits_u4_to_i8x4(swar_step_trits(lo_c, hi_c));
}

}  // namespace detail

// 32-row warp-broadcast FP32 GEMV:
//   - 4 warps cooperatively load 32 rows x 4 TQ1_0 blocks (216 B/row) via coalesced 64-bit loads into s_w[32][57]
//   - Warp w computes block (b0 + w) across all 32 rows (lane 0..31) with 32-way uniform broadcast of x
//   - Zero bank conflicts, zero branch divergence, deterministic 4-warp reduction in shared memory.
template <int NT>
__global__ void __launch_bounds__(128) gemv_tq1_0_f32_bcast32_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                                     const float* __restrict__ x, float* __restrict__ y,
                                                                     int K, int N) {
    __shared__ uint32_t s_w[32][57];
    const int row0 = blockIdx.x * 32;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nb = K >> 8;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(w) | row_bytes) & 7u) == 0u;
    const bool lane_live = (row0 + lane) < N;

    float acc[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        detail::stage_cta_32x4(w, row_bytes, row0, N, b0, nb, aligned8, warp, lane, s_w);
        __syncthreads();

        const int b = b0 + warp;
        if (b < nb && lane_live) {
            const uint8_t* blk = reinterpret_cast<const uint8_t*>(s_w[lane]) + warp * kBlockBytes;
            detail::eval_block_f32_bcast<NT>(blk, x, K, b, acc);
        }
        __syncthreads();
    }

    __shared__ float s_out[4][32];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        s_out[warp][lane] = acc[m];
        __syncthreads();
        if (warp == 0 && lane_live) {
            y[size_t(m) * N + row0 + lane] = s_out[0][lane] + s_out[1][lane] + s_out[2][lane] + s_out[3][lane];
        }
        __syncthreads();
    }
}

// Small-N split-K FP32 GEMV (1 CTA = 1 row, 4 or 8 warps split K).
template <int NT>
__global__ void __launch_bounds__(256) gemv_tq1_0_f32_splitk_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                                    const float* __restrict__ x, float* __restrict__ y,
                                                                    int K, int N) {
    __shared__ __align__(16) uint16_t s_blocks[8][112];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const int nb = K >> 8;
    const int grp = lane >> 3;
    const int t = lane & 7;
    const int s = t & 3;
    const int hi = t >> 2;
    const int off_a = 160 + hi * 48 + 4 * s;
    const int off_b = 176 + hi * 48 + 4 * s;
    const int off_c = 192 + hi * 48 + 4 * s;
    const uint8_t* row_ptr = w + size_t(row) * row_bytes;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(row_ptr) | row_bytes) & 7u) == 0u;
    const uint8_t* s_blk = reinterpret_cast<const uint8_t*>(s_blocks[warp]) + grp * kBlockBytes;

    float acc[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;

    for (int b0 = warp * 4; b0 < nb; b0 += nwarps * 4) {
        detail::stage_warp_4blocks(row_ptr, b0, nb, aligned8, lane, s_blocks[warp]);
        const int b = b0 + grp;
        if (b < nb) {
            const float d = detail::ld_half_align2(s_blk + 52);
            int32_t trits[8];
            detail::unpack_lane32_i8x4(s_blk, t, trits);
            const int k_base = b << 8;
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float* xm = x + size_t(m) * K + k_base;
                float bsum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 5; ++n) {
                    bsum = detail::dot_i8x4_f32(trits[n], *reinterpret_cast<const float4*>(xm + n * 32 + 4 * t), bsum);
                }
                bsum = detail::dot_i8x4_f32(trits[5], *reinterpret_cast<const float4*>(xm + off_a), bsum);
                bsum = detail::dot_i8x4_f32(trits[6], *reinterpret_cast<const float4*>(xm + off_b), bsum);
                bsum = detail::dot_i8x4_f32(trits[7], *reinterpret_cast<const float4*>(xm + off_c), bsum);
                acc[m] = fmaf(d, bsum, acc[m]);
            }
        }
        __syncwarp();
    }

    __shared__ float smem[8][NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        const float sum = detail::warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp][m] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        float total = 0.0f;
        for (int w_idx = 0; w_idx < nwarps; ++w_idx) total += smem[w_idx][lane];
        y[size_t(lane) * N + row] = total;
    }
}

// 32-row warp-broadcast Q8_1 __dp4a GEMV:
//   - Coalesced 64-bit weight staging into s_w[32][57] (odd stride -> 0 bank conflicts)
//   - 32-way uniform broadcast of xq & xds across all 32 output rows in the warp
//   - 8 back-to-back __dp4a per Q8_1 group -> 7x fewer I2F+FMA ops than per-4-elem scaling
//   - Zero branch divergence, deterministic 4-warp reduction.
template <int NT>
__global__ void __launch_bounds__(128) gemv_tq1_0_q8_1_bcast32_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                                      const int8_t* __restrict__ xq,
                                                                      const __half2* __restrict__ xds,
                                                                      float* __restrict__ y, int K, int N) {
    __shared__ uint32_t s_w[32][57];
    const int row0 = blockIdx.x * 32;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nb = K >> 8;
    const int k_ds = K >> 5;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(w) | row_bytes) & 7u) == 0u;
    const bool lane_live = (row0 + lane) < N;

    float acc[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        detail::stage_cta_32x4(w, row_bytes, row0, N, b0, nb, aligned8, warp, lane, s_w);
        __syncthreads();

        const int b = b0 + warp;
        if (b < nb && lane_live) {
            const uint8_t* blk = reinterpret_cast<const uint8_t*>(s_w[lane]) + warp * kBlockBytes;
            if constexpr (NT <= 4) {
                detail::eval_block_q8_bcast<NT>(blk, xq, xds, K, k_ds, b, acc);
            } else {
                detail::eval_block_q8_bcast_half16<NT>(blk, xq, xds, K, k_ds, b, acc);
            }
        }
        __syncthreads();
    }

    __shared__ float s_out[4][32];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        s_out[warp][lane] = acc[m];
        __syncthreads();
        if (warp == 0 && lane_live) {
            y[size_t(m) * N + row0 + lane] = s_out[0][lane] + s_out[1][lane] + s_out[2][lane] + s_out[3][lane];
        }
        __syncthreads();
    }
}

// Small-N split-K Q8_1 GEMV (1 CTA = 1 row, 4 or 8 warps split K).
template <int NT>
__global__ void __launch_bounds__(256) gemv_tq1_0_q8_1_splitk_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                                     const int8_t* __restrict__ xq,
                                                                     const __half2* __restrict__ xds,
                                                                     float* __restrict__ y, int K, int N) {
    __shared__ __align__(16) uint16_t s_blocks[8][112];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const int nb = K >> 8;
    const int k_ds = K >> 5;
    const int grp = lane >> 3;
    const int t = lane & 7;
    const int s = t & 3;
    const int hi = t >> 2;
    const int off_a = 160 + hi * 48 + 4 * s;
    const int off_b = 176 + hi * 48 + 4 * s;
    const int off_c = 192 + hi * 48 + 4 * s;
    const int g_same = hi ? 7 : 5;
    const uint8_t* row_ptr = w + size_t(row) * row_bytes;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(row_ptr) | row_bytes) & 7u) == 0u;
    const uint8_t* s_blk = reinterpret_cast<const uint8_t*>(s_blocks[warp]) + grp * kBlockBytes;

    float acc[NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;

    for (int b0 = warp * 4; b0 < nb; b0 += nwarps * 4) {
        detail::stage_warp_4blocks(row_ptr, b0, nb, aligned8, lane, s_blocks[warp]);
        const int b = b0 + grp;
        if (b < nb) {
            const float d = detail::ld_half_align2(s_blk + 52);
            int32_t trits[8];
            detail::unpack_lane32_i8x4(s_blk, t, trits);
            const int k_base = b << 8;
            const int ds_base = b << 3;
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                const int8_t* xqm = xq + size_t(m) * K + k_base;
                const __half2* xdsm = xds + size_t(m) * k_ds + ds_base;
                float bsum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 5; ++n) {
                    const int32_t xq4 = *reinterpret_cast<const int32_t*>(xqm + n * 32 + 4 * t);
                    bsum = fmaf(__low2float(xdsm[n]), static_cast<float>(__dp4a(trits[n], xq4, 0)), bsum);
                }
                const int32_t pa = __dp4a(trits[5], *reinterpret_cast<const int32_t*>(xqm + off_a), 0);
                const int32_t pb = __dp4a(trits[6], *reinterpret_cast<const int32_t*>(xqm + off_b), 0);
                const int32_t pc = __dp4a(trits[7], *reinterpret_cast<const int32_t*>(xqm + off_c), 0);
                const int32_t p_same = hi ? (pb + pc) : (pa + pb);
                const int32_t p_g6 = hi ? pa : pc;
                bsum = fmaf(__low2float(xdsm[g_same]), static_cast<float>(p_same),
                            fmaf(__low2float(xdsm[6]), static_cast<float>(p_g6), bsum));
                acc[m] = fmaf(d, bsum, acc[m]);
            }
        }
        __syncwarp();
    }

    __shared__ float smem[8][NT];
    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        const float sum = detail::warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp][m] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        float total = 0.0f;
        for (int w_idx = 0; w_idx < nwarps; ++w_idx) total += smem[w_idx][lane];
        y[size_t(lane) * N + row] = total;
    }
}

namespace detail {

template <typename F>
inline void dispatch_nt_1_4(int count, F&& f) {
    switch (count) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        default: f(std::integral_constant<int, 4>{}); break;
    }
}

template <typename F>
inline void dispatch_nt_1_8(int count, F&& f) {
    switch (count) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}

}  // namespace detail

// Exact FP32-activation GEMV for M >= 1 columns: y[m, n] = sum_k w[n, k] * x[m, k].
inline void launch_gemv(const uint8_t* w, size_t rb, const float* x, float* y,
                        int K, int N, int M, cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0 || M <= 0) return;
    const bool use_splitk = (N <= 1024 && K >= 1024);
    const int split_warps = (K >= 4096 || N <= 256) ? 8 : 4;
    // Chunk in <= 4 columns for bcast32 to keep register pressure low and SM occupancy high.
    const int step = use_splitk ? 8 : 4;

    for (int off = 0; off < M; off += step) {
        const int cnt = (M - off > step) ? step : (M - off);
        const float* x_chunk = x + size_t(off) * K;
        float* y_chunk = y + size_t(off) * N;
        if (use_splitk) {
            detail::dispatch_nt_1_8(cnt, [&](auto nt_tag) {
                gemv_tq1_0_f32_splitk_kernel<decltype(nt_tag)::value><<<N, dim3(32, split_warps), 0, stream>>>(
                    w, rb, x_chunk, y_chunk, K, N);
            });
        } else {
            detail::dispatch_nt_1_4(cnt, [&](auto nt_tag) {
                gemv_tq1_0_f32_bcast32_kernel<decltype(nt_tag)::value><<<(N + 31) / 32, dim3(32, 4), 0, stream>>>(
                    w, rb, x_chunk, y_chunk, K, N);
            });
        }
    }
}

// Q8_1 __dp4a / v_dot4_i32_i8 GEMV for M >= 1 columns: y[m, n] = sum_k w[n, k] * x_q8[m, k].
inline void launch_gemv_q8_1(const uint8_t* w, size_t rb, const int8_t* xq, const __half2* xds,
                             float* y, int K, int N, int M, cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0 || M <= 0) return;
    const bool use_splitk = (N <= 1024 && K >= 1024);
    const int split_warps = (K >= 4096 || N <= 256) ? 8 : 4;
    const int k_ds = K >> 5;
    // Large-N matrices (e.g. gate/up 17408x5120) have plenty of CTAs to hide latency with single-pass NT=5..8;
    // medium-N matrices (e.g. down 5120x17408) keep step=4 to sustain higher SM occupancy.
    const bool bcast_wide = (!use_splitk && N >= 8192);
    const int step = (use_splitk || bcast_wide) ? 8 : 4;

    for (int off = 0; off < M; off += step) {
        const int cnt = (M - off > step) ? step : (M - off);
        const int8_t* xq_chunk = xq + size_t(off) * K;
        const __half2* xds_chunk = xds + size_t(off) * k_ds;
        float* y_chunk = y + size_t(off) * N;
        if (use_splitk) {
            detail::dispatch_nt_1_8(cnt, [&](auto nt_tag) {
                gemv_tq1_0_q8_1_splitk_kernel<decltype(nt_tag)::value><<<N, dim3(32, split_warps), 0, stream>>>(
                    w, rb, xq_chunk, xds_chunk, y_chunk, K, N);
            });
        } else if (bcast_wide) {
            detail::dispatch_nt_1_8(cnt, [&](auto nt_tag) {
                gemv_tq1_0_q8_1_bcast32_kernel<decltype(nt_tag)::value><<<(N + 31) / 32, dim3(32, 4), 0, stream>>>(
                    w, rb, xq_chunk, xds_chunk, y_chunk, K, N);
            });
        } else {
            detail::dispatch_nt_1_4(cnt, [&](auto nt_tag) {
                gemv_tq1_0_q8_1_bcast32_kernel<decltype(nt_tag)::value><<<(N + 31) / 32, dim3(32, 4), 0, stream>>>(
                    w, rb, xq_chunk, xds_chunk, y_chunk, K, N);
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Fused tiled prefill GEMM (TQ1_0 -> shared FP16 -> Tensor Core MMA / RDNA3 WMMA)
// ---------------------------------------------------------------------------

namespace detail {

constexpr int kTileRows = 64;
constexpr int kTileTokens = 64;
constexpr int kTileCols = 32;
constexpr int kTileStride = kTileCols + 4;  // 72 bytes, bank-conflict free, 8-byte aligned

__device__ __forceinline__ void stage_f16_16(const __half* src, __half* dst) {
    uint2* out = reinterpret_cast<uint2*>(dst);
    if (src) {
        const uint2* in = reinterpret_cast<const uint2*>(src);
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = in[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ void store_zero_16(__half* dst) {
    uint2* out = reinterpret_cast<uint2*>(dst);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = make_uint2(0u, 0u);
}

__device__ __forceinline__ void tile_fragment_a(const __half (*s_w)[kTileStride], int row, int col, int tig,
                                                uint32_t a[4]) {
    a[0] = shared_pair(&s_w[row][col + 2 * tig]);
    a[1] = shared_pair(&s_w[row + 8][col + 2 * tig]);
    a[2] = shared_pair(&s_w[row][col + 2 * tig + 8]);
    a[3] = shared_pair(&s_w[row + 8][col + 2 * tig + 8]);
}

// Fused block-by-block TQ1_0 prefill tile kernel:
// Iterates over 256-element TQ1_0 blocks so qs[0..31], qs[32..47], qh[0..3], and d are each read from
// global memory ONCE per block, then unpacked on the fly into s_w[64][36] across 8 K=32 sub-steps.
// On CUDA: uses PTX mma.sync.aligned.m16n8k16 (sm_80+) / m16n8k8 (sm_75).
// On HIP gfx1100: uses native wave32 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32.
// On other HIP targets: uses qwen4::mma_emu::mma16816.
static __global__ void __launch_bounds__(128) prefill_tq1_0_tile_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                                 const __half* __restrict__ x,
                                                                 float* __restrict__ out,
                                                                 int K, int N, int M) {
    const int nb = K >> 8;
    const int b_begin = (nb * int(blockIdx.z)) / int(gridDim.z);
    const int b_end = (nb * (int(blockIdx.z) + 1)) / int(gridDim.z);
    if (b_begin >= b_end) return;

    const int row0 = blockIdx.x * kTileRows;
    const int t0 = blockIdx.y * kTileTokens;
    const int tokens = min(kTileTokens, M - t0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stage_row = tid >> 1;
    const int stage_half = tid & 1;  // 0: cols 0..15, 1: cols 16..31
    const bool live_row = (row0 + stage_row) < N;
    const uint8_t* w_row = live_row ? (w + size_t(row0 + stage_row) * row_bytes) : nullptr;
    const __half* x_row = (stage_row < tokens) ? (x + size_t(t0 + stage_row) * K) : nullptr;

    __shared__ __align__(16) __half s_w[kTileRows][kTileStride];
    __shared__ __align__(16) __half s_x[kTileTokens][kTileStride];

#if defined(STRATA_USE_HIP) && QWEN4_HAS_RDNA3_WMMA && defined(__gfx1100__)
    qwen4::mma_emu::WmmaFloat8 c_wmma[4] = {};
    const int tile_row = warp * 16 + (lane & 15);
    const int tok_groups = (tokens + 15) >> 4;
#else
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int groups = (tokens + 7) >> 3;
    float c[8][4] = {};
#endif

    auto mma_k32 = [&]() {
        __syncthreads();
#if defined(STRATA_USE_HIP) && QWEN4_HAS_RDNA3_WMMA && defined(__gfx1100__)
        #pragma unroll
        for (int col = 0; col < kTileCols; col += 16) {
            const __half* w_col = &s_w[tile_row][col];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g < tok_groups) {
                    qwen4::mma_emu::wmma_product_16(w_col, &s_x[g * 16 + (lane & 15)][col], c_wmma[g]);
                }
            }
        }
#else
        #pragma unroll
        for (int col = 0; col < kTileCols; col += 16) {
            uint32_t a[4];
            tile_fragment_a(s_w, warp * 16 + group, col, tig, a);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g >= groups) break;
                mma16816_f16(c[g], a, shared_pair(&s_x[g * 8 + group][col + 2 * tig]),
                             shared_pair(&s_x[g * 8 + group][col + 2 * tig + 8]));
            }
        }
#endif
        __syncthreads();
    };

    for (int b = b_begin; b < b_end; ++b) {
        const uint8_t* blk = live_row ? (w_row + size_t(b) * kBlockBytes) : nullptr;
        const uint16_t d_bits = live_row ? ld_u16_align2(blk + 52) : 0u;
        const int k_blk = b << 8;

        // Sub-steps 0..4: load 16 bytes of qs[0..31] ONCE and unpack 5 trits in registers.
        uint32_t lo[4] = {}, hi[4] = {};
        if (live_row) {
            const uint8_t* qs_src = blk + stage_half * 16;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t raw = ld_u32_align2(qs_src + 4 * i);
                lo[i] = raw & 0x00FF00FFu;
                hi[i] = (raw >> 8) & 0x00FF00FFu;
            }
        }

        #pragma unroll
        for (int sub = 0; sub < 5; ++sub) {
            if (live_row) {
                uint2* dst = reinterpret_cast<uint2*>(&s_w[stage_row][stage_half * 16]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u4 = swar_step_trits(lo[i], hi[i]);
                    dst[i] = trits_u4_to_f16x4(d_bits, u4);
                }
            } else {
                store_zero_16(&s_w[stage_row][stage_half * 16]);
            }
            stage_f16_16(x_row ? (x_row + k_blk + sub * 32 + stage_half * 16) : nullptr,
                         &s_x[stage_row][stage_half * 16]);
            mma_k32();
        }

        // Sub-steps 5..7: load qs[32..47] ONCE; stage_half==0 emits trits {0, 2, 4},
        // stage_half==1 emits trits {1, 3} then unpacks qh[0..3] for sub==7.
        if (live_row) {
            const uint8_t* qs_mid = blk + 32;
            const uint32_t init_mul = stage_half ? 3u : 1u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t raw = ld_u32_align2(qs_mid + 4 * i);
                lo[i] = ((raw & 0x00FF00FFu) * init_mul) & 0x00FF00FFu;
                hi[i] = (((raw >> 8) & 0x00FF00FFu) * init_mul) & 0x00FF00FFu;
            }
        }

        // Sub-step 5: elements 160..191 (trit 0 for half 0, trit 1 for half 1)
        if (live_row) {
            uint2* dst = reinterpret_cast<uint2*>(&s_w[stage_row][stage_half * 16]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t u4 = swar_step_trits(lo[i], hi[i]);
                dst[i] = trits_u4_to_f16x4(d_bits, u4);
            }
        } else {
            store_zero_16(&s_w[stage_row][stage_half * 16]);
        }
        stage_f16_16(x_row ? (x_row + k_blk + 160 + stage_half * 16) : nullptr,
                     &s_x[stage_row][stage_half * 16]);
        mma_k32();

        // Sub-step 6: elements 192..223 (trit 2 for half 0, trit 3 for half 1 -> advance one extra *3)
        if (live_row) {
            uint2* dst = reinterpret_cast<uint2*>(&s_w[stage_row][stage_half * 16]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                lo[i] = ((lo[i] & 0x00FF00FFu) * 3u) & 0x00FF00FFu;
                hi[i] = ((hi[i] & 0x00FF00FFu) * 3u) & 0x00FF00FFu;
                const uint32_t u4 = swar_step_trits(lo[i], hi[i]);
                dst[i] = trits_u4_to_f16x4(d_bits, u4);
            }
        } else {
            store_zero_16(&s_w[stage_row][stage_half * 16]);
        }
        stage_f16_16(x_row ? (x_row + k_blk + 192 + stage_half * 16) : nullptr,
                     &s_x[stage_row][stage_half * 16]);
        mma_k32();

        // Sub-step 7: elements 224..255 (trit 4 of qs[32..47] for half 0, trits 0..3 of qh[0..3] for half 1)
        if (live_row) {
            uint2* dst = reinterpret_cast<uint2*>(&s_w[stage_row][stage_half * 16]);
            if (stage_half == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lo[i] = ((lo[i] & 0x00FF00FFu) * 3u) & 0x00FF00FFu;
                    hi[i] = ((hi[i] & 0x00FF00FFu) * 3u) & 0x00FF00FFu;
                    const uint32_t u4 = swar_step_trits(lo[i], hi[i]);
                    dst[i] = trits_u4_to_f16x4(d_bits, u4);
                }
            } else {
                const uint32_t wh = ld_u32_align2(blk + 48);
                uint32_t loh = wh & 0x00FF00FFu;
                uint32_t hih = (wh >> 8) & 0x00FF00FFu;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u4 = swar_step_trits(loh, hih);
                    dst[i] = trits_u4_to_f16x4(d_bits, u4);
                }
            }
        } else {
            store_zero_16(&s_w[stage_row][stage_half * 16]);
        }
        stage_f16_16(x_row ? (x_row + k_blk + 224 + stage_half * 16) : nullptr,
                     &s_x[stage_row][stage_half * 16]);
        mma_k32();
    }

    float* y_dst = out + size_t(blockIdx.z) * size_t(M) * size_t(N);
#if defined(STRATA_USE_HIP) && QWEN4_HAS_RDNA3_WMMA && defined(__gfx1100__)
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = t0 + g * 16 + (lane & 15);
            const int row = row0 + warp * 16 + 2 * i + (lane >> 4);
            if (m < M && row < N) y_dst[size_t(m) * N + row] = c_wmma[g][i];
        }
    }
#else
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = t0 + g * 8 + 2 * tig + (i & 1);
            const int row = row0 + warp * 16 + group + (i >> 1) * 8;
            if (m < M && row < N) y_dst[size_t(m) * N + row] = c[g][i];
        }
    }
#endif
}

static __global__ void prefill_splitk_reduce_kernel(const float* __restrict__ parts, float* __restrict__ y,
                                             size_t count, int splits) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = 0.0f;
    for (int z = 0; z < splits; ++z) sum += parts[size_t(z) * count + i];
    y[i] = sum;
}

static __global__ void f32_to_f16_vec4_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    memcpy(&out.x, &h0, 4);
    memcpy(&out.y, &h1, 4);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

}  // namespace detail

// Fused tiled prefill GEMM: y[M, N] = x_f16[M, K] * W[N, K]^T.
// Uses optional `split_ws` (capacity `split_ws_elems` floats) for split-K when M and N produce few CTAs.
inline void launch_prefill(const uint8_t* w, size_t rb, const __half* x_f16, float* y,
                           int K, int N, int M, float* split_ws = nullptr, size_t split_ws_elems = 0,
                           cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0 || M <= 0) return;
    const int row_tiles = (N + detail::kTileRows - 1) / detail::kTileRows;
    const int tok_tiles = (M + detail::kTileTokens - 1) / detail::kTileTokens;
    const int nb = K >> 8;
    const size_t out_elems = size_t(M) * size_t(N);

    int splits = 1;
    if (split_ws && out_elems > 0) {
        const int max_by_ws = static_cast<int>(split_ws_elems / out_elems);
        while (splits * 2 <= max_by_ws && splits * 2 <= nb && row_tiles * tok_tiles * splits < 256) {
            splits *= 2;
        }
    }

    detail::prefill_tq1_0_tile_kernel<<<dim3(row_tiles, tok_tiles, splits), 128, 0, stream>>>(
        w, rb, x_f16, (splits > 1) ? split_ws : y, K, N, M);
    if (splits > 1) {
        detail::prefill_splitk_reduce_kernel<<<static_cast<unsigned>((out_elems + 255) / 256), 256, 0, stream>>>(
            split_ws, y, out_elems, splits);
    }
}

// Convenience prefill wrapper taking FP32 activations `x_f32[M, K]` and a caller-provided FP16 scratch `x_f16_ws[M, K]`.
inline void launch_prefill_f32(const uint8_t* w, size_t rb, const float* x_f32, __half* x_f16_ws,
                               float* y, int K, int N, int M, float* split_ws = nullptr,
                               size_t split_ws_elems = 0, cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0 || M <= 0) return;
    const size_t n4 = (size_t(M) * size_t(K)) >> 2;
    detail::f32_to_f16_vec4_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, stream>>>(
        x_f32, x_f16_ws, n4);
    launch_prefill(w, rb, x_f16_ws, y, K, N, M, split_ws, split_ws_elems, stream);
}

// ---------------------------------------------------------------------------
// INT8 Tensor Core (sm_80+) TQ1_0 x Q8_256 prefill GEMM & fused Gate+Up+SwiGLU
// ---------------------------------------------------------------------------
//
// Each TQ1_0 block shares a single FP16 scale `d_w` across 256 weights. Quantizing activations
// per 256-element block (`Q8_256`: `xq[M, K]` int8 + `xd[M, K/256]` float) lets all 8
// `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` instructions across a 256-element block
// accumulate directly in int32, with a single FP32 scale-and-accumulate per 256 K-elements.
// The TQ1_0 byte layout maps 1-to-1 onto the m16n8k32 A-fragment lanes with zero weight shuffles.

namespace detail {

__device__ __forceinline__ int32_t pack_i8x4(int a, int b, int c, int d) {
    return static_cast<int32_t>((static_cast<uint32_t>(a) & 0xFFu) |
                                ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(c) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(d) & 0xFFu) << 24));
}

// 1 warp (32 lanes) per 256-element block; 4 warps (128 threads) per CTA.
static __global__ void quantize_q8_256_f32_kernel(const float* __restrict__ src, int8_t* __restrict__ q_out,
                                                  float* __restrict__ d_out, int n_blocks) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(b) << 8;
    const float4 v0 = *reinterpret_cast<const float4*>(src + base + lane * 4);
    const float4 v1 = *reinterpret_cast<const float4*>(src + base + 128 + lane * 4);

    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) d_out[b] = d;

    const int32_t q0 = pack_i8x4(__float2int_rn(v0.x * id), __float2int_rn(v0.y * id),
                                 __float2int_rn(v0.z * id), __float2int_rn(v0.w * id));
    const int32_t q1 = pack_i8x4(__float2int_rn(v1.x * id), __float2int_rn(v1.y * id),
                                 __float2int_rn(v1.z * id), __float2int_rn(v1.w * id));
    *reinterpret_cast<int32_t*>(q_out + base + lane * 4) = q0;
    *reinterpret_cast<int32_t*>(q_out + base + 128 + lane * 4) = q1;
}

#ifndef STRATA_USE_HIP

constexpr int kQ8PrefillRows = 128;
constexpr int kQ8PrefillTokens = 64;
constexpr int kQ8PrefillStride = 256 + 16;  // 272 bytes: 16B aligned, bank-conflict free for ldmatrix.x4

__device__ __forceinline__ void stage_q8_x_async(const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                 int K, int nb, int t0, int tokens, int b, int tid,
                                                 int8_t (*s_x)[kQ8PrefillStride], float* s_dx) {
    const int r0 = tid >> 4;         // 0..15
    const int seg = (tid & 15) << 4; // 0, 16, ..., 240
    const int k_base = b << 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + i * 16;
        const bool valid = (r < tokens);
        const int8_t* src = valid ? (xq + size_t(t0 + r) * K + k_base + seg) : xq;
        cp_async16_cg(&s_x[r][seg], src, valid);
    }
    if (tid < kQ8PrefillTokens) {
        s_dx[tid] = (tid < tokens) ? __ldg(xd + size_t(t0 + tid) * nb + b) : 0.0f;
    }
    cp_async_commit();
}

__device__ __forceinline__ void mma_k32_s8_8groups(int32_t id[8][4], const uint32_t a[4],
                                                   const int8_t (*s_x)[kQ8PrefillStride],
                                                   int sub, int m_idx, int r_in_m) {
    const int col = (sub << 5) + ((m_idx & 1) << 4);
    const int r_off = ((m_idx >> 1) << 3) + r_in_m;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0a, b1a, b0b, b1b;
        ldmatrix_x4(b0a, b1a, b0b, b1b, &s_x[(p << 4) + r_off][col]);
        mma16832_s8(id[2 * p + 0], a, b0a, b1a);
        mma16832_s8(id[2 * p + 1], a, b0b, b1b);
    }
}

// Evaluate one 256-weight TQ1_0 block for a warp's 16 rows x 64 tokens using 64 int8 MMAs (8 K=32 x 8 tok-groups).
__device__ __forceinline__ void eval_tq1_0_block_mma_s8(const uint8_t* blk0, const uint8_t* blk1,
                                                        bool live0, bool live1,
                                                        const int8_t (*s_x)[kQ8PrefillStride],
                                                        const float* s_dx, int lane, float acc[8][4]) {
    const int tig = lane & 3;
    const int m_idx = lane >> 3;
    const int r_in_m = lane & 7;

    const float dw0 = live0 ? ld_half_align2(blk0 + 52) : 0.0f;
    const float dw1 = live1 ? ld_half_align2(blk1 + 52) : 0.0f;

    int32_t id[8][4] = {};

    // Sub-steps 0..4: qs[0..31] -> 5 trits per byte
    {
        const uint32_t qa0 = live0 ? ld_u32_align2(blk0 + 4 * tig) : 0u;
        const uint32_t qa1 = live1 ? ld_u32_align2(blk1 + 4 * tig) : 0u;
        const uint32_t qb0 = live0 ? ld_u32_align2(blk0 + 16 + 4 * tig) : 0u;
        const uint32_t qb1 = live1 ? ld_u32_align2(blk1 + 16 + 4 * tig) : 0u;

        uint32_t lo_a0 = qa0 & 0x00FF00FFu, hi_a0 = (qa0 >> 8) & 0x00FF00FFu;
        uint32_t lo_a1 = qa1 & 0x00FF00FFu, hi_a1 = (qa1 >> 8) & 0x00FF00FFu;
        uint32_t lo_b0 = qb0 & 0x00FF00FFu, hi_b0 = (qb0 >> 8) & 0x00FF00FFu;
        uint32_t lo_b1 = qb1 & 0x00FF00FFu, hi_b1 = (qb1 >> 8) & 0x00FF00FFu;

        #pragma unroll
        for (int sub = 0; sub < 5; ++sub) {
            const uint32_t a[4] = {
                static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_a0, hi_a0))),
                static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_a1, hi_a1))),
                static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_b0, hi_b0))),
                static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_b1, hi_b1))),
            };
            mma_k32_s8_8groups(id, a, s_x, sub, m_idx, r_in_m);
        }
    }

    // Sub-steps 5..7: qs[32..47] + qh[0..3]
    {
        const uint32_t qm0 = live0 ? ld_u32_align2(blk0 + 32 + 4 * tig) : 0u;
        const uint32_t qm1 = live1 ? ld_u32_align2(blk1 + 32 + 4 * tig) : 0u;
        uint32_t lo_m0 = qm0 & 0x00FF00FFu, hi_m0 = (qm0 >> 8) & 0x00FF00FFu;
        uint32_t lo_m1 = qm1 & 0x00FF00FFu, hi_m1 = (qm1 >> 8) & 0x00FF00FFu;

        // sub = 5 (trits 0 and 1 of qs[32..47])
        {
            const uint32_t a0 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m0, hi_m0)));
            const uint32_t a1 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m1, hi_m1)));
            const uint32_t a2 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m0, hi_m0)));
            const uint32_t a3 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m1, hi_m1)));
            const uint32_t a[4] = {a0, a1, a2, a3};
            mma_k32_s8_8groups(id, a, s_x, 5, m_idx, r_in_m);
        }
        // sub = 6 (trits 2 and 3 of qs[32..47])
        {
            const uint32_t a0 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m0, hi_m0)));
            const uint32_t a1 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m1, hi_m1)));
            const uint32_t a2 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m0, hi_m0)));
            const uint32_t a3 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m1, hi_m1)));
            const uint32_t a[4] = {a0, a1, a2, a3};
            mma_k32_s8_8groups(id, a, s_x, 6, m_idx, r_in_m);
        }
        // sub = 7 (trit 4 of qs[32..47] + trit `tig` of qh[0..3])
        {
            const uint32_t a0 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m0, hi_m0)));
            const uint32_t a1 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(lo_m1, hi_m1)));
            const uint32_t qh0 = live0 ? ld_u32_align2(blk0 + 48) : 0u;
            const uint32_t qh1 = live1 ? ld_u32_align2(blk1 + 48) : 0u;
            const uint32_t p3 = (tig == 0) ? 1u : (tig == 1) ? 3u : (tig == 2) ? 9u : 27u;
            uint32_t loh0 = ((qh0 & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            uint32_t hih0 = (((qh0 >> 8) & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            uint32_t loh1 = ((qh1 & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            uint32_t hih1 = (((qh1 >> 8) & 0x00FF00FFu) * p3) & 0x00FF00FFu;
            const uint32_t a2 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(loh0, hih0)));
            const uint32_t a3 = static_cast<uint32_t>(trits_u4_to_i8x4(swar_step_trits(loh1, hih1)));
            const uint32_t a[4] = {a0, a1, a2, a3};
            mma_k32_s8_8groups(id, a, s_x, 7, m_idx, r_in_m);
        }
    }

    // Scale int32 block accumulators into FP32 ONCE per 256 K-elements.
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float dx0 = s_dx[g * 8 + 2 * tig];
        const float dx1 = s_dx[g * 8 + 2 * tig + 1];
        acc[g][0] = fmaf(dw0 * dx0, static_cast<float>(id[g][0]), acc[g][0]);
        acc[g][1] = fmaf(dw0 * dx1, static_cast<float>(id[g][1]), acc[g][1]);
        acc[g][2] = fmaf(dw1 * dx0, static_cast<float>(id[g][2]), acc[g][2]);
        acc[g][3] = fmaf(dw1 * dx1, static_cast<float>(id[g][3]), acc[g][3]);
    }
}

// 256-thread (8 warps) register-direct TQ1_0 x Q8_256 INT8 Tensor-Core prefill GEMM (sm_80+):
// 128 output rows x 64 tokens per CTA, double-buffered cp.async activation staging (35 KB SMEM,
// 128 regs/thread, 2 CTAs/SM on sm_89).
static __global__ void __launch_bounds__(256, 2) prefill_tq1_0_q8_256_kernel(
    const uint8_t* __restrict__ w, size_t row_bytes,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ out, int K, int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nb = K >> 8;
    const int b_begin = (nb * int(blockIdx.z)) / int(gridDim.z);
    const int b_end = (nb * (int(blockIdx.z) + 1)) / int(gridDim.z);
    if (b_begin >= b_end) return;

    const int row0 = int(blockIdx.x) * kQ8PrefillRows;
    const int t0 = int(blockIdx.y) * kQ8PrefillTokens;
    const int tokens = min(kQ8PrefillTokens, M - t0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    const int r0 = row0 + warp * 16 + group;
    const int r1 = r0 + 8;
    const bool live0 = (r0 < N);
    const bool live1 = (r1 < N);
    const uint8_t* w_row0 = live0 ? (w + size_t(r0) * row_bytes) : nullptr;
    const uint8_t* w_row1 = live1 ? (w + size_t(r1) * row_bytes) : nullptr;

    __shared__ __align__(16) int8_t s_x[2][kQ8PrefillTokens][kQ8PrefillStride];
    __shared__ float s_dx[2][kQ8PrefillTokens];

    float acc[8][4] = {};

    int stage = 0;
    stage_q8_x_async(xq, xd, K, nb, t0, tokens, b_begin, tid, s_x[0], s_dx[0]);

    for (int b = b_begin; b < b_end; ++b) {
        cp_async_wait<0>();
        __syncthreads();

        const int next_stage = stage ^ 1;
        if (b + 1 < b_end) {
            stage_q8_x_async(xq, xd, K, nb, t0, tokens, b + 1, tid, s_x[next_stage], s_dx[next_stage]);
        }

        const uint8_t* blk0 = live0 ? (w_row0 + size_t(b) * kBlockBytes) : nullptr;
        const uint8_t* blk1 = live1 ? (w_row1 + size_t(b) * kBlockBytes) : nullptr;

        eval_tq1_0_block_mma_s8(blk0, blk1, live0, live1, s_x[stage], s_dx[stage], lane, acc);
        stage = next_stage;
    }

    float* y_dst = out + size_t(blockIdx.z) * size_t(M) * size_t(N);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = t0 + g * 8 + 2 * tig + (i & 1);
            const int row = r0 + (i >> 1) * 8;
            if (m < M && row < N) y_dst[size_t(m) * N + row] = acc[g][i];
        }
    }
#endif
}

#endif  // !STRATA_USE_HIP

}  // namespace detail

inline void launch_quantize_q8_256(const float* x, int8_t* xq, float* xd, int K, int M,
                                   cudaStream_t stream = nullptr) {
    if (K <= 0 || M <= 0) return;
    const int n_blocks = M * (K >> 8);
    detail::quantize_q8_256_f32_kernel<<<(n_blocks + 3) / 4, dim3(32, 4), 0, stream>>>(x, xq, xd, n_blocks);
}

#ifndef STRATA_USE_HIP
inline void launch_prefill_q8_256(const uint8_t* w, size_t rb, const int8_t* xq, const float* xd,
                                  float* y, int K, int N, int M, float* split_ws = nullptr,
                                  size_t split_ws_elems = 0, cudaStream_t stream = nullptr) {
    if (K <= 0 || N <= 0 || M <= 0) return;
    const int row_tiles = (N + detail::kQ8PrefillRows - 1) / detail::kQ8PrefillRows;
    const int tok_tiles = (M + detail::kQ8PrefillTokens - 1) / detail::kQ8PrefillTokens;
    const int nb = K >> 8;
    const size_t out_elems = size_t(M) * size_t(N);

    int splits = 1;
    if (split_ws && out_elems > 0) {
        const int max_by_ws = static_cast<int>(split_ws_elems / out_elems);
        while (splits * 2 <= max_by_ws && splits * 2 <= nb && row_tiles * tok_tiles * splits < 256) {
            splits *= 2;
        }
    }

    detail::prefill_tq1_0_q8_256_kernel<<<dim3(row_tiles, tok_tiles, splits), 256, 0, stream>>>(
        w, rb, xq, xd, (splits > 1) ? split_ws : y, K, N, M);
    if (splits > 1) {
        detail::prefill_splitk_reduce_kernel<<<static_cast<unsigned>((out_elems + 255) / 256), 256, 0, stream>>>(
            split_ws, y, out_elems, splits);
    }
}
#endif

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace qwen4::tq1_0
