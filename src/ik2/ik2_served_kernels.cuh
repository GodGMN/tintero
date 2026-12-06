#pragma once

#ifndef IK2_SERVED_PRUNED
#define IK2_SERVED_PRUNED (-2147483647 - 1)
#endif

__global__ void copy_served_experts(const int* picks, const uint8_t* const* table, const uint8_t* cold,
                                    const uint8_t* const* reserve, size_t bytes, int* records) {
    int k = blockIdx.y, e = picks[k];
    bool miss = table[e] == cold + e * bytes;
    if (!blockIdx.x && !threadIdx.x) records[k] = miss ? ~e : e;
    if (!miss) return;
    auto src = reinterpret_cast<const uint4*>(table[e]);
    auto dst = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reserve[k]));
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void publish_served_experts(const int* records, int K, const uint8_t** table,
                                      const uint8_t* const* reserve, const uint8_t** selected) {
    int k = threadIdx.x;
    if (k >= K) return;
    int record = records[k];
    if (record < 0) selected[k] = table[~record] = reserve[k];
}

// The overlapped form: which picks are in VRAM (records, the hit and miss blob lists) and the table published at
// once. The misses' blobs are copied by copy_served_records on a second stream while the hits compute.
__global__ void split_served_picks(const int* picks, const uint8_t** table, const uint8_t* cold, size_t bytes,
                                   const uint8_t* const* reserve, int* records, const uint8_t** hit,
                                   const uint8_t** miss, const uint8_t** all) {
    const int k = threadIdx.x;
    const int e = picks[k];
    const bool m = table[e] == cold + e * bytes;
    records[k] = m ? ~e : e;
    hit[k] = m ? nullptr : table[e];
    miss[k] = m ? reserve[k] : nullptr;
    all[k] = m ? reserve[k] : table[e];
    if (m) table[e] = reserve[k];
}

__global__ void copy_served_records(const int* records, const uint8_t* cold, const uint8_t* const* reserve,
                                    size_t bytes) {
    const int k = blockIdx.y;
    const int r = records[k];
    if (r >= 0) return;
    auto src = reinterpret_cast<const uint4*>(cold + size_t(~r) * bytes);
    auto dst = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reserve[k]));
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void reset_served_arena(int* arena_next) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *arena_next = 0;
}

// Shared-arena + scratch pick splitter with optional GPU-side cold-expert pruning and L2-RMS weight
// renormalization (CUDA-graph capturable, zero host sync, warp-size agnostic).
__global__ void split_served_picks_arena(int K, const int* __restrict__ picks, const uint8_t** table,
                                         const uint8_t* cold, size_t bytes,
                                         uint8_t* scratch_buf, uint8_t* arena_buf, size_t slot_stride,
                                         int arena_cap, int can_reuse, int* arena_next,
                                         int* __restrict__ records, int* __restrict__ arena_slots,
                                         uint8_t** __restrict__ dst_ptrs,
                                         const uint8_t** __restrict__ hit,
                                         const uint8_t** __restrict__ miss,
                                         const uint8_t** __restrict__ all,
                                         const float* __restrict__ rw, float* __restrict__ wt,
                                         int cold_min, int cold_cap, float cold_mass) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    constexpr int kMaxK = 32;
    const int n = K < kMaxK ? K : kMaxK;
    int exp_id[kMaxK];
    bool is_miss[kMaxK];
    bool keep[kMaxK];

    for (int k = 0; k < n; ++k) {
        const int e = picks[k];
        exp_id[k] = e;
        is_miss[k] = (table[e] == cold + size_t(e) * bytes);
        keep[k] = true;
    }

    const bool do_prune = (cold_min > 0 || cold_cap > 0 || cold_mass > 0.0f) && rw && wt;
    if (do_prune) {
        int miss_idx[kMaxK];
        int n_miss = 0;
        int kept_cnt = 0;
        float total_w = 0.0f;
        float kept_w = 0.0f;
        for (int k = 0; k < n; ++k) {
            total_w += rw[k];
            if (!is_miss[k]) {
                ++kept_cnt;
                kept_w += rw[k];
            } else {
                keep[k] = false;
                miss_idx[n_miss++] = k;
            }
        }
        // Sort misses descending by router weight rw[k].
        for (int i = 1; i < n_miss; ++i) {
            const int key = miss_idx[i];
            const float kw = rw[key];
            int j = i - 1;
            while (j >= 0 && rw[miss_idx[j]] < kw) {
                miss_idx[j + 1] = miss_idx[j];
                --j;
            }
            miss_idx[j + 1] = key;
        }
        const int min_total = cold_min > 1 ? cold_min : 1;
        const int max_misses = cold_cap > 0 ? cold_cap : n;
        int kept_misses = 0;
        bool pruned_any = false;
        for (int i = 0; i < n_miss; ++i) {
            const int k = miss_idx[i];
            bool take = false;
            if (kept_cnt < min_total) {
                take = true;
            } else if (cold_mass > 0.0f) {
                take = (kept_misses < max_misses) && (kept_w < cold_mass * total_w);
            } else if (cold_cap > 0) {
                take = (kept_misses < max_misses);
            }
            if (take) {
                keep[k] = true;
                ++kept_cnt;
                ++kept_misses;
                kept_w += rw[k];
            } else {
                pruned_any = true;
            }
        }
        if (pruned_any) {
            float sum_sq_all = 0.0f;
            float sum_sq_kept = 0.0f;
            for (int k = 0; k < n; ++k) {
                const float w = wt[k];
                sum_sq_all += w * w;
                if (keep[k]) sum_sq_kept += w * w;
            }
            const float scale = (sum_sq_kept > 0.0f) ? sqrtf(sum_sq_all / sum_sq_kept) : 1.0f;
            for (int k = 0; k < n; ++k) {
                wt[k] = keep[k] ? (wt[k] * scale) : 0.0f;
            }
        }
    }

    for (int k = 0; k < n; ++k) {
        if (!keep[k]) {
            records[k] = IK2_SERVED_PRUNED;
            arena_slots[k] = -1;
            dst_ptrs[k] = nullptr;
            if (hit) hit[k] = nullptr;
            if (miss) miss[k] = nullptr;
            all[k] = nullptr;
            continue;
        }
        const int e = exp_id[k];
        if (!is_miss[k]) {
            const uint8_t* ptr = table[e];
            records[k] = e;
            arena_slots[k] = -1;
            dst_ptrs[k] = nullptr;
            if (hit) hit[k] = ptr;
            if (miss) miss[k] = nullptr;
            all[k] = ptr;
        } else {
            uint8_t* dst = nullptr;
            int aslot = -1;
            if (can_reuse && arena_buf && arena_cap > 0) {
                const int s = atomicAdd(arena_next, 1);
                if (s < arena_cap) {
                    aslot = s;
                    dst = arena_buf + size_t(s) * slot_stride;
                    table[e] = dst;
                }
            }
            if (!dst) {
                dst = scratch_buf + size_t(k) * slot_stride;
            }
            records[k] = ~e;
            arena_slots[k] = aslot;
            dst_ptrs[k] = dst;
            if (hit) hit[k] = nullptr;
            if (miss) miss[k] = dst;
            all[k] = dst;
        }
    }
}

__global__ void copy_served_records_arena(const int* __restrict__ records, const uint8_t* __restrict__ cold,
                                          uint8_t* const* __restrict__ dst_ptrs, size_t bytes) {
    const int k = blockIdx.y;
    const int r = records[k];
    if (r >= 0 || r == IK2_SERVED_PRUNED) return;
    uint8_t* dst_b = dst_ptrs[k];
    if (!dst_b) return;
    auto src = reinterpret_cast<const uint4*>(cold + size_t(~r) * bytes);
    auto dst = reinterpret_cast<uint4*>(dst_b);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}
