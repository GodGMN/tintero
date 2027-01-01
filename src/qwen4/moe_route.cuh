#pragma once

#include <cstddef>
#include <cuda_runtime.h>

#include "pdl.cuh"

namespace qwen4 {

// One 32-lane warp/wave selects eight of 256 experts. Contiguous IDs within
// each lane let the first matching lane break ties by the lowest expert ID.
static __device__ __forceinline__ void route8_wave(const float* __restrict__ logits, int* __restrict__ ids,
                                         float* __restrict__ weights, int tokens) {
    const int m = blockIdx.x * 4 + threadIdx.x / 32;
    if (m >= tokens) return;
    const int lane = threadIdx.x % 32;
    const int base = lane * 8;
    const float* row = logits + size_t(m) * 256;
    unsigned keys[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = row[base + i];
        // Ordered FP32 bits put even -infinity above the retired key 0.
        // Signed zeros must tie, just as in the comparison-based router.
        const unsigned bits = x == 0.0f ? 0u : __float_as_uint(x);
        keys[i] = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    }
    float high = 0.0f, sum = 0.0f, numerator = 0.0f;
    int selected = 0;
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        unsigned best = keys[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) best = max(best, keys[i]);
        #pragma unroll
        for (int d = 16; d; d >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, d));

        int id = 256;
        #pragma unroll
        for (int i = 7; i >= 0; --i) if (keys[i] == best) id = base + i;
        const int winner = __ffs(static_cast<unsigned>(__ballot_sync(0xffffffffu, id != 256))) - 1;
        id = __shfl_sync(0xffffffffu, id, winner);
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (base + i == id) keys[i] = 0;

        // Accumulate in rank order to match the serial FP32 softmax.
        const float x = __uint_as_float(best & 0x80000000u ? best ^ 0x80000000u : ~best);
        if (k == 0) high = x;
        const float value = expf(x - high);
        sum += value;
        if (lane == k) {
            numerator = value;
            selected = id;
        }
    }
    if (lane < 8) {
        ids[size_t(m) * 8 + lane] = selected;
        weights[size_t(m) * 8 + lane] = numerator / sum;
    }
}

static __global__ void moe_route8_kernel(const float* logits, int* ids, float* weights, int tokens) {
    route8_wave(logits, ids, weights, tokens);
}

inline void launch_moe_route8(const float* logits, int* ids, float* weights, int tokens, cudaStream_t stream) {
    if (tokens <= 0) return;
    const int threads = tokens < 4 ? tokens * 32 : 128;
    moe_route8_kernel<<<(tokens + 3) / 4, threads, 0, stream>>>(logits, ids, weights, tokens);
}

// One block handles at most 2,048 tokens. Retain the slot returned by
// the histogram atomic so the scatter needs no second atomic cursor.
template<int Steps, bool Plan = false>
static __device__ __forceinline__ void bucket8_block(
        const int* __restrict__ ids, const float* __restrict__ weights, int tokens,
        int* __restrict__ offsets, int* __restrict__ bucket_tok, float* __restrict__ bucket_w,
        int* __restrict__ bucket_pos, int* __restrict__ active, int* __restrict__ n_active,
        int4* __restrict__ jobs = nullptr) {
    __shared__ int counts[256], prefix[256];
    __shared__ int job_start[257];
    const int tid = threadIdx.x;
    if (tid < 256) counts[tid] = 0;
    __syncthreads();
    int slots[Steps];
    #pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const int i = tid + j * blockDim.x;
        if (i < tokens * 8) {
            const int e = ids[i];
            slots[j] = (atomicAdd(counts + e, 1) << 8) | e;
        }
    }
    __syncthreads();

    // The first wave scans pairs (active experts, assignments) in ID
    // order. At most 16,384 assignments fit in the low 16 bits.
    if (tid < 32) {
        int sizes[8], local = 0, tiles = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int count = counts[tid * 8 + i];
            sizes[i] = count + ((count > 0) << 16);
            local += sizes[i];
            if constexpr (Plan) tiles += (count + 63) / 64;
        }
        int total = local, jobs_total = tiles;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, total, d);
            if (tid >= d) total += prev;
            if constexpr (Plan) {
                const int prev_jobs = __shfl_up_sync(0xffffffffu, jobs_total, d);
                if (tid >= d) jobs_total += prev_jobs;
            }
        }
        int start = total - local, first = jobs_total - tiles;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = tid * 8 + i;
            offsets[e] = prefix[e] = start & 0xffff;
            if (sizes[i]) active[start >> 16] = e;
            start += sizes[i];
            if constexpr (Plan) {
                job_start[e] = first;
                first += ((sizes[i] & 0xffff) + 63) / 64;
            }
        }
        if (tid == 31) {
            offsets[256] = tokens * 8;
            *n_active = total >> 16;
            if constexpr (Plan) job_start[256] = jobs_total;
        }
    }
    __syncthreads();
    if constexpr (Plan) {
        // One descriptor per nonempty 64-token tile for both IQ projections.
        // Zero the unused grid suffix so later layers can reuse the buffer.
        if (tid < 256) {
            for (int j = 0; j < counts[tid]; j += 64)
                jobs[job_start[tid] + j / 64] = make_int4(tid, prefix[tid] + j, min(64, counts[tid] - j), 0);
        }
        const int unused = job_start[256] + tid;
        if (unused < 256 + tokens / 8) jobs[unused] = make_int4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const int i = tid + j * blockDim.x;
        if (i < tokens * 8) {
            const int dst = prefix[slots[j] & 255] + (slots[j] >> 8);
            bucket_tok[dst] = i / 8;
            bucket_w[dst] = weights[i];
            bucket_pos[i] = dst;
        }
    }
}

#ifndef STRATA_USE_HIP
// Fused top-8 routing + expert bucketing for small batches (tokens <= 8, 256 experts).
// Single 1-CTA kernel (8 warps = 256 threads): warp m routes token m, then all threads histogram & scatter.
// Bit-exact to moe_route8_kernel + moe_bucket8_kernel<1>, saving 1 kernel launch per MoE layer.
static __global__ void moe_route_bucket8_small_kernel(
        const float* __restrict__ logits, int tokens,
        int* __restrict__ ids, float* __restrict__ weights,
        int* __restrict__ offsets, int* __restrict__ bucket_tok, float* __restrict__ bucket_w,
        int* __restrict__ bucket_pos, int* __restrict__ active, int* __restrict__ n_active) {
    __shared__ int counts[256], prefix[256];
    __shared__ int s_ids[64];
    __shared__ float s_weights[64];

    const int tid = threadIdx.x; // 0..255
    const int m = tid >> 5;      // 0..7
    const int lane = tid & 31;
    counts[tid] = 0;

    pdl_wait();
    if (m < tokens) {
        const int base = lane * 8;
        const float* row = logits + size_t(m) * 256;
        unsigned keys[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = row[base + i];
            const unsigned bits = x == 0.0f ? 0u : __float_as_uint(x);
            keys[i] = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
        }
        float high = 0.0f, sum = 0.0f, numerator = 0.0f;
        int selected = 0;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            unsigned best = keys[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) best = max(best, keys[i]);
            #pragma unroll
            for (int d = 16; d; d >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, d));

            int id = 256;
            #pragma unroll
            for (int i = 7; i >= 0; --i) if (keys[i] == best) id = base + i;
            const int winner = __ffs(static_cast<unsigned>(__ballot_sync(0xffffffffu, id != 256))) - 1;
            id = __shfl_sync(0xffffffffu, id, winner);
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (base + i == id) keys[i] = 0;

            const float x = __uint_as_float(best & 0x80000000u ? best ^ 0x80000000u : ~best);
            if (k == 0) high = x;
            const float value = expf(x - high);
            sum += value;
            if (lane == k) {
                numerator = value;
                selected = id;
            }
        }
        if (lane < 8) {
            const int idx = m * 8 + lane;
            const float w = numerator / sum;
            s_ids[idx] = selected;
            s_weights[idx] = w;
            ids[idx] = selected;
            weights[idx] = w;
        }
    }
    __syncthreads();

    int slot_enc = 0;
    const int pairs = tokens * 8;
    if (tid < pairs) {
        const int e = s_ids[tid];
        slot_enc = (atomicAdd(counts + e, 1) << 8) | e;
    }
    __syncthreads();

    if (tid < 32) {
        int sizes[8], local = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int count = counts[tid * 8 + i];
            sizes[i] = count + ((count > 0) << 16);
            local += sizes[i];
        }
        int total = local;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, total, d);
            if (tid >= d) total += prev;
        }
        int start = total - local;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = tid * 8 + i;
            offsets[e] = prefix[e] = start & 0xffff;
            if (sizes[i]) active[start >> 16] = e;
            start += sizes[i];
        }
        if (tid == 31) {
            offsets[256] = pairs;
            *n_active = total >> 16;
        }
    }
    __syncthreads();

    if (tid < pairs) {
        const int dst = prefix[slot_enc & 255] + (slot_enc >> 8);
        bucket_tok[dst] = tid >> 3;
        bucket_w[dst] = s_weights[tid];
        bucket_pos[tid] = dst;
    }
    __syncthreads();
    pdl_trigger();
}

inline void launch_moe_route_bucket8_small(
        const float* logits, int tokens,
        int* ids, float* weights,
        int* offsets, int* bucket_tok, float* bucket_w, int* bucket_pos,
        int* active, int* n_active, cudaStream_t stream, bool use_pdl = false) {
    if (tokens <= 0 || tokens > 8) return;
    launch_pdl(use_pdl, dim3(1), dim3(256), 0, stream,
               moe_route_bucket8_small_kernel,
               logits, tokens, ids, weights, offsets, bucket_tok, bucket_w, bucket_pos, active, n_active);
}
#endif

template<int Steps, bool Plan = false>
static __global__ void moe_bucket8_kernel(
        const int* __restrict__ ids, const float* __restrict__ weights, int tokens,
        int* __restrict__ offsets, int* __restrict__ bucket_tok, float* __restrict__ bucket_w,
        int* __restrict__ bucket_pos, int* __restrict__ active, int* __restrict__ n_active,
        int4* __restrict__ jobs = nullptr) {
    bucket8_block<Steps, Plan>(ids, weights, tokens, offsets, bucket_tok, bucket_w, bucket_pos, active, n_active, jobs);
}

#ifdef STRATA_USE_HIP
inline int route_bucket_threads(int tokens) { return tokens <= 8 ? 256 : 512; }

// A single workgroup covers up to sixteen rows. The barrier after clearing
// counts in bucket8_block also publishes all the selected IDs and weights.
static __global__ void moe_route_bucket8_kernel(
        const float* logits, int* ids, float* weights, int tokens, int* offsets,
        int* bucket_tok, float* bucket_w, int* bucket_pos, int* active, int* n_active) {
    __shared__ int selected[128];
    __shared__ float probabilities[128];
    route8_wave(logits, selected, probabilities, tokens);
    bucket8_block<1>(selected, probabilities, tokens, offsets, bucket_tok,
                     bucket_w, bucket_pos, active, n_active);
    const int i = threadIdx.x;
    if (i < tokens * 8) {
        ids[i] = selected[i];
        weights[i] = probabilities[i];
    }
}
#endif

// Short batches and verification need only one slot per thread (up to 32 tokens = 256 slots).
// Keep 256 threads to clear all expert counters in parallel.
inline void launch_moe_bucket8(const int* ids, const float* weights, int tokens,
                               int* offsets, int* bucket_tok, float* bucket_w, int* bucket_pos,
                               int* active, int* n_active, cudaStream_t stream, int4* jobs = nullptr) {
    if (tokens <= 32 && !jobs) {
        moe_bucket8_kernel<1><<<1, 256, 0, stream>>>(
            ids, weights, tokens, offsets, bucket_tok, bucket_w, bucket_pos, active, n_active);
    } else if (jobs) {
        moe_bucket8_kernel<16, true><<<1, 1024, 0, stream>>>(
            ids, weights, tokens, offsets, bucket_tok, bucket_w, bucket_pos, active, n_active, jobs);
    } else {
        moe_bucket8_kernel<16><<<1, 1024, 0, stream>>>(
            ids, weights, tokens, offsets, bucket_tok, bucket_w, bucket_pos, active, n_active);
    }
}

} // namespace qwen4
