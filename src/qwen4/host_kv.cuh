#pragma once
// Host-RAM KV cache for the sparse (QSA) attention layers of the Qwen4 engine.
//
// With TINTERO_QWEN4_KV_HOST=1 the full K/V (and Q8/Q4 scales) of every sparse attention
// layer lives in pinned, device-mapped host memory. VRAM keeps a cache of index pools
// (pool_size consecutive positions): `slots` pools per layer, laid out exactly like the
// regular KV cache, so slot s holds "positions" s*pool_size .. s*pool_size+pool_size-1.
//
// Every attention pass already knows the positions it reads (the QSA selection lists). Before
// the attention kernels run, four small kernels:
//   mark    collect the distinct pools the queries of the group select,
//   alloc   (one block) look them up in the pool -> slot table, pick victims for the misses
//           among the slots no query of this pass uses, and update the tables,
//   gather  copy the missing pools from host memory into their slots (zero-copy reads),
//   remap   rewrite each selected position as slot*pool_size + offset.
// The attention kernels then run unchanged on the slot buffer. Nothing needs the host, so the
// decode and verify CUDA graphs capture these kernels as they are.
//
// New K/V rows are written straight to host memory; the pools they touch are dropped from the
// cache, so a later pass reads them again. That keeps the cache right when a partial pool
// grows, when rejected drafts are overwritten and when a prefix checkpoint rewinds.
//
// The tables live on the GPU and are only read there. Only CUDA runtime calls that the HIP
// compat shim maps are used (cudaHostAlloc mapped, cudaHostGetDevicePointer, async copies).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace qwen4_hkv {

// Control words of a layer, on the device.
enum : int { kStep = 0, kNeeded = 1, kMiss = 2, kHand = 3, kError = 4, kCtlWords = 8 };
// Statistics, per phase (0 = prompt chunks, 1 = decode and verify): pools looked up, pools
// copied from host memory, passes.
enum : int { kStatLookups = 0, kStatMisses = 1, kStatPasses = 2, kStatWords = 3 };
// A slot used within the last kAge passes is evicted only when no older slot is left.
constexpr int kAge = 4;
constexpr int kAllocThreads = 1024;

inline void hkv_check(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4 host KV: ") + op + ": " + cudaGetErrorString(err));
    }
}

__global__ void hkv_init_kernel(int* pool_slot, int* need_stamp, int max_pools,
                                int* slot_pool, int* slot_stamp, int slots, int* ctl) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < max_pools) {
        pool_slot[i] = -1;
        need_stamp[i] = -1;
    }
    if (i < slots) {
        slot_pool[i] = -1;
        slot_stamp[i] = -(1 << 30);
    }
    if (i < kCtlWords) ctl[i] = (i == kStep) ? 1 : 0;
}

// Drop the pools that positions *d_pos .. *d_pos+count-1 fall in.
__global__ void hkv_invalidate_kernel(const int* __restrict__ d_pos, int count, int pool_size,
                                      int* __restrict__ pool_slot, int* __restrict__ slot_pool) {
    const int first = d_pos[0] / pool_size;
    const int last = (d_pos[0] + count - 1) / pool_size;
    for (int p = first + int(threadIdx.x); p <= last; p += blockDim.x) {
        const int s = pool_slot[p];
        if (s >= 0) {
            pool_slot[p] = -1;
            slot_pool[s] = -1;
        }
    }
}

// blockIdx.y: query of the group. A query that attends densely (use_selected 0) gets the
// explicit list 0..visible-1, which remap then rewrites like any other.
__global__ void hkv_mark_kernel(int* __restrict__ sel, const int* __restrict__ vis,
                                const int* __restrict__ use_sel, int stride, int pool_size,
                                int* __restrict__ need_stamp, int* __restrict__ needed, int cap,
                                int* __restrict__ ctl) {
    const int m = blockIdx.y;
    const int count = vis[m];
    const bool dense = (use_sel[m] == 0);
    int* s = sel + size_t(m) * stride;
    const int step = ctl[kStep];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x) {
        int pos, prev;
        if (dense) {
            pos = j;
            prev = j - 1;
            s[j] = j;
        } else {
            pos = s[j];
            prev = (j > 0) ? s[j - 1] : -1;
        }
        const int p = pos / pool_size;
        if (j > 0 && prev >= 0 && prev / pool_size == p) continue;
        if (atomicExch(&need_stamp[p], step) != step) {
            const int i = atomicAdd(&ctl[kNeeded], 1);
            if (i < cap) needed[i] = p;
        }
    }
}

__device__ __forceinline__ int hkv_block_exclusive_scan(int flag, int* s_warp, int* s_total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned ballot = __ballot_sync(0xffffffffu, flag != 0);
    const int in_warp = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) s_warp[warp] = __popc(ballot);
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) {
            const int c = s_warp[w];
            s_warp[w] = acc;
            acc += c;
        }
        *s_total = acc;
    }
    __syncthreads();
    return s_warp[warp] + in_warp;
}

// One block of kAllocThreads. The caller guarantees that the pass needs at most `slots` pools.
__global__ void __launch_bounds__(kAllocThreads)
hkv_alloc_kernel(int slots, int* __restrict__ pool_slot, int* __restrict__ slot_pool,
                 int* __restrict__ slot_stamp, const int* __restrict__ needed,
                 int* __restrict__ miss_pool, int* __restrict__ miss_slot, int* __restrict__ ctl,
                 unsigned long long* __restrict__ stats) {
    __shared__ int s_nmiss, s_taken, s_total, s_last;
    __shared__ int s_warp[32];
    const int tid = threadIdx.x;
    const int step = ctl[kStep];
    const int n_needed = ctl[kNeeded];
    const int n = min(n_needed, slots);
    if (tid == 0) {
        s_nmiss = 0;
        s_taken = 0;
        s_last = -1;
        if (n_needed > slots) ctl[kError] = 1;
    }
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        const int p = needed[i];
        const int s = pool_slot[p];
        if (s >= 0) slot_stamp[s] = step;
        else miss_pool[atomicAdd(&s_nmiss, 1)] = p;
    }
    __syncthreads();
    const int nmiss = s_nmiss;
    const int hand = ctl[kHand];
    // Victims in clock order from the hand: first slots unused for kAge passes, then any slot
    // this pass does not use.
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < slots; base += blockDim.x) {
            if (s_taken >= nmiss) break;
            const int idx = base + tid;
            int s = -1;
            bool cand = false;
            if (idx < slots) {
                s = hand + idx;
                if (s >= slots) s -= slots;
                const int st = slot_stamp[s];
                cand = (pass == 0) ? (st < step - kAge) : (st != step);
            }
            const int rank = s_taken + hkv_block_exclusive_scan(cand, s_warp, &s_total);
            if (cand && rank < nmiss) {
                miss_slot[rank] = s;
                slot_stamp[s] = step;
                atomicMax(&s_last, idx);
            }
            __syncthreads();
            if (tid == 0) s_taken += s_total;
            __syncthreads();
        }
    }
    const int assigned = min(nmiss, s_taken);
    for (int r = tid; r < assigned; r += blockDim.x) {
        const int s = miss_slot[r];
        const int p = miss_pool[r];
        const int old = slot_pool[s];
        if (old >= 0) pool_slot[old] = -1;
        pool_slot[p] = s;
        slot_pool[s] = p;
    }
    if (tid == 0) {
        if (assigned < nmiss) ctl[kError] = 2;
        ctl[kMiss] = assigned;
        ctl[kNeeded] = 0;
        ctl[kStep] = step + 1;
        if (s_last >= 0) {
            int h = hand + s_last + 1;
            while (h >= slots) h -= slots;
            ctl[kHand] = h;
        }
        stats[kStatLookups] += static_cast<unsigned long long>(n);
        stats[kStatMisses] += static_cast<unsigned long long>(assigned);
        stats[kStatPasses] += 1ull;
    }
}

// Abandon a probe: forget the marks of this pass.
__global__ void hkv_abort_kernel(int* ctl) {
    ctl[kNeeded] = 0;
    ctl[kStep] += 1;
}

// Copy the missing pools from host memory into their slots. `words`/`sc_words`: 16-byte words
// of one pool of K (= V) data and of K (= V) scales.
template <typename W>
__global__ void hkv_gather_kernel(const int* __restrict__ miss_pool, const int* __restrict__ miss_slot,
                                  const int* __restrict__ ctl,
                                  const W* __restrict__ hk, const W* __restrict__ hv,
                                  const W* __restrict__ hks, const W* __restrict__ hvs,
                                  W* __restrict__ dk, W* __restrict__ dv, W* __restrict__ dks, W* __restrict__ dvs,
                                  int words, int sc_words) {
    const int n = ctl[kMiss];
    const int per = 2 * (words + sc_words);
    for (int r = blockIdx.x; r < n; r += gridDim.x) {
        const size_t src = size_t(miss_pool[r]);
        const size_t dst = size_t(miss_slot[r]);
        for (int i = threadIdx.x; i < per; i += blockDim.x) {
            if (i < words) {
                dk[dst * words + i] = hk[src * words + i];
            } else if (i < 2 * words) {
                const int k = i - words;
                dv[dst * words + k] = hv[src * words + k];
            } else if (i < 2 * words + sc_words) {
                const int k = i - 2 * words;
                dks[dst * sc_words + k] = hks[src * sc_words + k];
            } else {
                const int k = i - 2 * words - sc_words;
                dvs[dst * sc_words + k] = hvs[src * sc_words + k];
            }
        }
    }
}

__global__ void hkv_remap_kernel(int* __restrict__ sel, const int* __restrict__ vis, int* __restrict__ use_sel,
                                 int stride, int pool_size, const int* __restrict__ pool_slot,
                                 int* __restrict__ ctl) {
    const int m = blockIdx.y;
    const int count = vis[m];
    int* s = sel + size_t(m) * stride;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x) {
        const int pos = s[j];
        const int p = pos / pool_size;
        int slot = pool_slot[p];
        if (slot < 0) {
            ctl[kError] = 3;
            slot = 0;
        }
        s[j] = slot * pool_size + (pos - p * pool_size);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) use_sel[m] = 1;
}

// One hosted attention layer.
struct Layer {
    int pool_size = 0;
    int slots = 0;           // pools the VRAM cache holds
    int max_pools = 0;
    size_t tok_bytes = 0;    // K (= V) bytes of one position
    size_t tok_sc_bytes = 0; // K (= V) scale bytes of one position, 0 for FP16
    size_t host_bytes = 0;

    uint8_t* h_k = nullptr;  // pinned host memory: K | V | K scales | V scales
    uint8_t* m_k = nullptr;  // device aliases of the same memory
    uint8_t* m_v = nullptr;
    uint8_t* m_ks = nullptr;
    uint8_t* m_vs = nullptr;

    int* d_tables = nullptr;
    int* pool_slot = nullptr;
    int* need_stamp = nullptr;
    int* slot_pool = nullptr;
    int* slot_stamp = nullptr;
    int* needed = nullptr;
    int* miss_pool = nullptr;
    int* miss_slot = nullptr;
    int* ctl = nullptr;
    unsigned long long* d_stats = nullptr;

    Layer() = default;
    Layer(const Layer&) = delete;
    Layer& operator=(const Layer&) = delete;
    ~Layer() { release(); }

    void init(int pool_size_, int max_ctx, int slots_, size_t tok_bytes_, size_t tok_sc_bytes_, cudaStream_t stream) {
        pool_size = pool_size_;
        slots = slots_;
        max_pools = (max_ctx + pool_size - 1) / pool_size;
        tok_bytes = tok_bytes_;
        tok_sc_bytes = tok_sc_bytes_;
        const size_t positions = size_t(max_pools) * pool_size;
        const size_t data = positions * tok_bytes;
        const size_t sc = positions * tok_sc_bytes;
        host_bytes = 2 * data + 2 * sc;
        void* h = nullptr;
        hkv_check(cudaHostAlloc(&h, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "allocate pinned KV");
        h_k = static_cast<uint8_t*>(h);
        void* m = nullptr;
        hkv_check(cudaHostGetDevicePointer(&m, h, 0), "map pinned KV");
        m_k = static_cast<uint8_t*>(m);
        m_v = m_k + data;
        m_ks = sc ? m_v + data : nullptr;
        m_vs = sc ? m_ks + sc : nullptr;

        const size_t ints = 2 * size_t(max_pools) + 5 * size_t(slots) + kCtlWords;
        hkv_check(cudaMalloc(&d_tables, ints * sizeof(int)), "allocate host KV tables");
        pool_slot = d_tables;
        need_stamp = pool_slot + max_pools;
        slot_pool = need_stamp + max_pools;
        slot_stamp = slot_pool + slots;
        needed = slot_stamp + slots;
        miss_pool = needed + slots;
        miss_slot = miss_pool + slots;
        ctl = miss_slot + slots;
        hkv_check(cudaMalloc(&d_stats, 2 * kStatWords * sizeof(unsigned long long)), "allocate host KV stats");
        hkv_check(cudaMemsetAsync(d_stats, 0, 2 * kStatWords * sizeof(unsigned long long), stream), "clear host KV stats");
        const int n = std::max(std::max(max_pools, slots), int(kCtlWords));
        hkv_init_kernel<<<(n + 255) / 256, 256, 0, stream>>>(pool_slot, need_stamp, max_pools, slot_pool, slot_stamp, slots, ctl);
    }

    void release() {
        if (h_k) cudaFreeHost(h_k);
        if (d_tables) cudaFree(d_tables);
        if (d_stats) cudaFree(d_stats);
        h_k = m_k = m_v = m_ks = m_vs = nullptr;
        d_tables = nullptr;
        d_stats = nullptr;
    }

    // VRAM bytes of the slot buffers (K, V and scales).
    static size_t slot_bytes(int slots, int pool_size, size_t tok_bytes, size_t tok_sc_bytes) {
        return size_t(slots) * pool_size * (2 * tok_bytes + 2 * tok_sc_bytes);
    }

    void after_store(const int* d_pos, int count, cudaStream_t stream) const {
        hkv_invalidate_kernel<<<1, 128, 0, stream>>>(d_pos, count, pool_size, pool_slot, slot_pool);
    }

    void mark(int* sel, const int* vis, const int* use_sel, int stride, int nq, int max_count, cudaStream_t stream) const {
        const int bx = std::max(1, std::min(16, (max_count + 255) / 256));
        hkv_mark_kernel<<<dim3(bx, nq), 256, 0, stream>>>(sel, vis, use_sel, stride, pool_size,
                                                          need_stamp, needed, slots, ctl);
    }

    // Everything after mark: the pass must need at most `slots` pools.
    void finish(int* sel, const int* vis, int* use_sel, int stride, int nq, int max_count, int phase,
                void* dk, void* dv, void* dks, void* dvs, cudaStream_t stream) const {
        hkv_alloc_kernel<<<1, kAllocThreads, 0, stream>>>(slots, pool_slot, slot_pool, slot_stamp, needed,
                                                          miss_pool, miss_slot, ctl, d_stats + phase * kStatWords);
        const size_t pool_b = size_t(pool_size) * tok_bytes;
        const size_t pool_sc = size_t(pool_size) * tok_sc_bytes;
        if (pool_b % 16 == 0 && pool_sc % 16 == 0) {
            hkv_gather_kernel<uint4><<<128, 256, 0, stream>>>(
                miss_pool, miss_slot, ctl,
                reinterpret_cast<const uint4*>(m_k), reinterpret_cast<const uint4*>(m_v),
                reinterpret_cast<const uint4*>(m_ks), reinterpret_cast<const uint4*>(m_vs),
                static_cast<uint4*>(dk), static_cast<uint4*>(dv), static_cast<uint4*>(dks), static_cast<uint4*>(dvs),
                int(pool_b / 16), int(pool_sc / 16));
        } else {
            hkv_gather_kernel<uint32_t><<<128, 256, 0, stream>>>(
                miss_pool, miss_slot, ctl,
                reinterpret_cast<const uint32_t*>(m_k), reinterpret_cast<const uint32_t*>(m_v),
                reinterpret_cast<const uint32_t*>(m_ks), reinterpret_cast<const uint32_t*>(m_vs),
                static_cast<uint32_t*>(dk), static_cast<uint32_t*>(dv), static_cast<uint32_t*>(dks), static_cast<uint32_t*>(dvs),
                int(pool_b / 4), int(pool_sc / 4));
        }
        const int bx = std::max(1, std::min(16, (max_count + 255) / 256));
        hkv_remap_kernel<<<dim3(bx, nq), 256, 0, stream>>>(sel, vis, use_sel, stride, pool_size, pool_slot, ctl);
    }

    void abort(cudaStream_t stream) const { hkv_abort_kernel<<<1, 1, 0, stream>>>(ctl); }
};

}  // namespace qwen4_hkv
