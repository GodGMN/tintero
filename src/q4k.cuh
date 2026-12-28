#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace tintero::q4k {

__device__ __forceinline__ float load_half_u8(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// 0-ULP bit-exact int32 -> float conversion for |x| <= 4,194,303 without the NVIDIA XU-pipe I2F bottleneck.
__device__ __forceinline__ float i32_to_f32_fast_dp4a(int32_t x) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(static_cast<uint32_t>(x + 0x4B400000)) - 12582912.0f;
#else
    return static_cast<float>(x);
#endif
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
            sum[t] = fmaf(ds_lo * dsx_lo.x, i32_to_f32_fast_dp4a(dl), sum[t]);
            sum[t] = fmaf(ds_hi * dsx_hi.x, i32_to_f32_fast_dp4a(dh), sum[t]);
            if (first_in_sub) {
                sum[t] = fmaf(dm_lo, dsx_lo.y, sum[t]);
                sum[t] = fmaf(dm_hi, dsx_hi.y, sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

// One wave owns a Q8_1 block. Keep the same rounding and scaled sum for
// stored activations and values produced in registers by the shared expert.
template <typename Scale>
__device__ __forceinline__ void store_q8_1_value(float v, int b, int8_t* q_out, Scale* ds_out) {
    const int lane = threadIdx.x;
    const size_t base = size_t(b) * 32 + lane;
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
    if (lane == 0) {
        const auto scale = __floats2half2_rn(d, d * float(qsum));
        // Large prompt tiles reuse each rounded scale across many dot products.
        if constexpr (std::is_same_v<Scale, float2>) ds_out[b] = __half22float2(scale);
        else ds_out[b] = scale;
    }
}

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
    store_q8_1_value(v, b, q_out, ds_out);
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

} // namespace tintero::q4k
