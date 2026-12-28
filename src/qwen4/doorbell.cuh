#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4 {

// Maximum tokens in a single verify() block (supports DFlash2 block_size up to 16) and decode/verify graphs.
constexpr int kMaxVerifyTokens = 16;
constexpr int kMaxTopExperts = 16;

constexpr int kMaxMoePlanSlots = kMaxVerifyTokens * kMaxTopExperts;
constexpr int kMaxDoorbellLayers = 64;
constexpr uint32_t kDoorbellError = 0xFFFFFFFFu;
constexpr int kDoorbellMissZeroCopy = -2;
constexpr int kMissGridBlocks = 116;

constexpr int doorbell_threads(int slots) {
    return ((slots + 31) / 32) * 32;
}

struct MoeLayerPlan {
    int n_unique_hits;
    int n_misses;
    int n_unique_misses;
    int n_unique_all;
    int n_cpu_slots;
    int u_hit_row[kMaxMoePlanSlots];
    int u_hit_count[kMaxMoePlanSlots];
    int u_hit_slots[kMaxMoePlanSlots * kMaxVerifyTokens];
    int u_miss_row[kMaxMoePlanSlots];
    const uint8_t* u_miss_slab[kMaxMoePlanSlots];
    int u_miss_count[kMaxMoePlanSlots];
    int u_miss_slots[kMaxMoePlanSlots * kMaxVerifyTokens];
    const uint8_t* u_slab[kMaxMoePlanSlots];
    uint8_t u_is_host[kMaxMoePlanSlots];
    int u_all_count[kMaxMoePlanSlots];
    int u_all_slots[kMaxMoePlanSlots * kMaxVerifyTokens];
};

struct alignas(64) DoorbellLayerSlot {
    uint32_t gpu_seq;
    uint32_t host_done;
    int n_misses;
    int all_count;
    int n_updates;
    int n_cpu_slots;
    int miss_experts[kMaxMoePlanSlots];
    int miss_rows[kMaxMoePlanSlots];
    const uint8_t* miss_slabs[kMaxMoePlanSlots];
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
    // Each slot finds its first occurrence. Compact the leaders in slot order
    // so the host sees the same sequence of misses and makes the same evictions.
    __shared__ int experts[kMaxMoePlanSlots];
    __shared__ int2 sizes[(kMaxMoePlanSlots + 31) / 32];
    const int slot = threadIdx.x;
    const int warp = slot >> 5, lane = slot & 31;
    const int expert = slot < count ? exp_ids[slot] : -1;
    const int row = slot < count ? layer_row_of[expert] : -1;
    if (slot < count) {
        experts[slot] = expert;
        hit_rows[slot] = row;
        if (d_layer_all_experts) d_layer_all_experts[slot] = expert;
    }
    __syncthreads();
    bool leader = slot < count;
    for (int i = 0; i < slot && leader; ++i) leader = experts[i] != expert;
    const unsigned hits = __ballot_sync(0xffffffff, leader && row >= 0);
    const unsigned misses = __ballot_sync(0xffffffff, leader && row < 0);
    if (!lane) sizes[warp] = make_int2(__popc(hits), __popc(misses));
    __syncthreads();
    const unsigned lower = (1u << lane) - 1u;
    int group = __popc((row >= 0 ? hits : misses) & lower);
    int nh = 0, nm = 0;
    for (int w = 0; w < int(blockDim.x) / 32; ++w) {
        if (w < warp) group += row >= 0 ? sizes[w].x : sizes[w].y;
        nh += sizes[w].x;
        nm += sizes[w].y;
    }
    if (!slot) {
        plan->n_unique_hits = nh;
        plan->n_misses = nm;
        plan->n_unique_misses = 0;
        plan->n_cpu_slots = 0;
    }
    if (leader) {
        int* slots = (row >= 0 ? plan->u_hit_slots : plan->u_miss_slots) + group * kMaxVerifyTokens;
        int n = 0;
        for (int i = slot; i < count; ++i) {
            if (experts[i] == expert && n < kMaxVerifyTokens) slots[n++] = i;
        }
        if (row >= 0) {
            plan->u_hit_row[group] = row;
            plan->u_hit_count[group] = n;
        } else {
            plan->u_miss_count[group] = n;
            if (db_layer) db_layer->miss_experts[group] = expert;
        }
    }
    if (db_layer && nm) {
        if (slot < count) db_layer->all_experts[slot] = expert;
        if (!slot) {
            db_layer->all_count = count;
            db_layer->n_misses = nm;
        }
        __threadfence_system();
        __syncthreads();
        if (!slot) *reinterpret_cast<volatile uint32_t*>(&db_layer->gpu_seq) = *d_round_seq;
    }
}

// One warp applies the host reply. The ordered miss list already includes
// transient bypass rows, which are deliberately absent from the resident map.
// Any entry with miss_rows[i] < 0 was evaluated on the host CPU and is omitted
// from the GPU miss plan (its rows are scattered by moe_scatter_doorbell_cpu_kernel).
__global__ void moe_wait_miss_doorbell_kernel(int* __restrict__ d_row_of,
                                              MoeLayerPlan* __restrict__ plan,
                                              const DoorbellLayerSlot* __restrict__ db_layer,
                                              const uint32_t* __restrict__ d_round_seq) {
    const int nm = plan->n_misses;
    if (!nm) return;
    const int lane = threadIdx.x;
    uint32_t seen = 0;
    if (!lane) {
        const uint32_t target = *d_round_seq;
        do {
            seen = *reinterpret_cast<const volatile uint32_t*>(&db_layer->host_done);
        } while (seen != target && seen != kDoorbellError);
    }
    if (__shfl_sync(0xffffffff, seen, 0) == kDoorbellError) return;
    __threadfence_system();
    const int nu = *reinterpret_cast<const volatile int*>(&db_layer->n_updates);
    // The host pins each newly assigned row until this round ends, so
    // evicted and admitted keys are disjoint and each update is unique.
    for (int i = lane; i < nu; i += 32) {
        const int x = *reinterpret_cast<const volatile int*>(&db_layer->updates[i].x);
        const int y = *reinterpret_cast<const volatile int*>(&db_layer->updates[i].y);
        d_row_of[x] = y;
    }
    if (!lane) {
        int out_g = 0;
        for (int i = 0; i < nm; ++i) {
            const int r = *reinterpret_cast<const volatile int*>(&db_layer->miss_rows[i]);
            if (r >= 0 || r == kDoorbellMissZeroCopy) {
                plan->u_miss_row[out_g] = r;
                plan->u_miss_slab[out_g] = (r == kDoorbellMissZeroCopy)
                    ? *reinterpret_cast<const uint8_t* const volatile*>(&db_layer->miss_slabs[i])
                    : nullptr;
                if (out_g != i) {
                    const int cnt = plan->u_miss_count[i];
                    plan->u_miss_count[out_g] = cnt;
                    const int* src_s = plan->u_miss_slots + i * kMaxVerifyTokens;
                    int* dst_s = plan->u_miss_slots + out_g * kMaxVerifyTokens;
                    for (int k = 0; k < cnt; ++k) dst_s[k] = src_s[k];
                }
                ++out_g;
            }
        }
        plan->n_unique_misses = out_g;
        plan->n_cpu_slots = *reinterpret_cast<const volatile int*>(&db_layer->n_cpu_slots);
    }
}

// Scatter host-evaluated missed expert rows into d_moe_down_parts inside the doorbell graph.
// Reads plan->n_cpu_slots from VRAM/L2 and streams host-mapped cpu_parts/cpu_slots via
// cache-bypassing loads (__ldcv / volatile) so zero-copy host outputs stay coherent across layers.
__global__ void moe_scatter_doorbell_cpu_kernel(const MoeLayerPlan* __restrict__ plan,
                                                const float* __restrict__ db_cpu_parts,
                                                const int* __restrict__ db_cpu_slots,
                                                float* __restrict__ down_parts,
                                                int width) {
    const int n_cpu = plan->n_cpu_slots;
    if (int(blockIdx.y) >= n_cpu) return;
    const int slot = *reinterpret_cast<const volatile int*>(db_cpu_slots + blockIdx.y);
    const int w4 = width >> 2;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= w4) return;
    const float4* src = reinterpret_cast<const float4*>(db_cpu_parts + size_t(blockIdx.y) * width) + col4;
#if defined(__CUDACC__) && !defined(__HIP_PLATFORM_AMD__)
    const float4 v = __ldcv(src);
#else
    const float4 v = *src;
#endif
    reinterpret_cast<float4*>(down_parts + size_t(slot) * width)[col4] = v;
}

} // namespace qwen4
