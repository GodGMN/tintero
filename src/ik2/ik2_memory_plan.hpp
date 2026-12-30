#pragma once

// Pre-load VRAM and host RAM estimator and feasibility check for the Inkling 2 engine.
// Pure C++20 (no CUDA/HIP headers) so it can be unit-tested on CPU-only hosts and MSVC.

#include "ik2_host_store.hpp"
#include "ik2_loop_q8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ik2::memplan {

inline constexpr size_t kMiB = size_t(1) << 20;
inline constexpr size_t kGiB = size_t(1) << 30;
inline constexpr size_t kDefaultHostPinnedMargin = size_t(2) << 30;  // ~2 GiB OS/desktop headroom
inline constexpr size_t kDefaultHostMinimalMargin = size_t(512) << 20;

struct DeviceMemoryInfo {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    bool clamped_nvml = false;
    bool clamped_dxgi = false;
};

struct LayerMemorySpec {
    int dev = 0;
    bool sliding = false;
    int visits = 1;
    bool is_core = false;
    size_t raw_slot_bytes = 0;  // gate + up + down for one expert
    int expert_type = 0;        // optional ggml type (8=Q8_0, 20=IQ4_NL, 40=NVFP4)
    bool transcoded = false;    // true when Q8_0 coda layer is transcoded to 4-bit at load
};

struct MemoryPlanInputs {
    // Model dimensions
    int n_layer = 0;
    int n_visit = 0;
    int n_pass = 1;
    int core0 = 0;
    int core1 = 0;
    int rank = 0;
    int C = 0;
    int H = 0;
    int KV = 0;
    int D = 128;
    int E = 0;
    int K = 0;
    int F = 0;
    int window = 0;
    int d_rel = 0;
    int extent = 0;
    int extent_swa = 0;
    int block = 1;
    int n_vocab = 0;
    int n_rows = 0;
    std::vector<LayerMemorySpec> layers;

    // Topology / device index being evaluated
    int n_gpu = 1;
    int gpu_index = 0;
    bool dual_ep = false;
    bool dual_tp = false;
    double ep_share = 0.5;

    // Resident dense / adapter / drafter VRAM already computed for this GPU
    size_t dense_vram_bytes = 0;
    size_t lora_vram_bytes = 0;
    size_t drafter_vram_bytes = 0;
    size_t head_extra_vram_bytes = 0;
    size_t embd_bytes = 0;

    // Runtime & KV configuration
    int ctx = 0;          // per-slot context (already divided by cache_slots if !slot_park_host)
    int user_ctx = 0;     // user-facing --ctx / --max-context value for diagnostics
    int chunk = 2048;
    int batch_width = 1;
    int batch_rows = 1;
    int cache_slots = 1;
    bool slot_park_host = false;
    size_t slot_park_mib = 0;
    size_t slot_disk_mib = 0;
    std::string kv_format = "f16";
    size_t kv_row_bytes_sliding = 0;
    size_t kv_row_bytes_global = 0;
    bool kv_managed = false;
    bool kv_paged = false;
    bool kv_vmm_enabled = false;
    int kv_vmm_floor = 4096;
    size_t kv_vmm_granularity = size_t(2) << 20;
    bool kv_slabs_enabled = false;
    int kv_slab_tokens = 32768;

    // Execution plan flags
    bool dense_q8 = false;
    bool gate_q8 = false;
    bool fast_want = false;
    bool flash_only = false;
    bool use_relb = true;
    bool sparse_decode = false;
    bool byte_cache_global = false;
    bool is_hip = false;
    bool is_windows = false;
    bool fits_all_experts = false;
    bool resident_only = false;
    bool gpu_served = false;
    bool served_arena = true;
    bool served_stage = true;
    bool served_core_pinned = false;
    bool served_overlap = true;
    bool use_host_store = false;
    bool host_mmap = false;
    bool has_cpu_pool = false;
    bool serve_mode = false;
    bool has_drafter = false;
    bool managed_experts = false;
    bool use_fast_load = false;
    int suffix_window = 0;
    int max_lora_rank = 0;
    bool lora_experts = false;
    int rg_slots_want = -1;  // < 0 -> default 96 * K
    int t_sup = 0;
    int head_rows = 1;
    bool batch_group_moe = false;
    size_t cand_scratch_ints = 0;
    bool transcode_coda = false;
    int transcode_coda_target = 0;
    int transcode_coda_layers = 0;

    // Explicit budgets / overrides
    size_t vram_limit = std::numeric_limits<size_t>::max();
    size_t cache_limit = std::numeric_limits<size_t>::max();
    size_t ram_limit = std::numeric_limits<size_t>::max();
    bool ram_limit_set = false;
    size_t host_ram_budget = 0;
    bool has_vram_margin_override = false;
    size_t vram_margin_override = 0;
    bool has_ram_margin_override = false;
    size_t ram_margin_override = 0;

    // Aggregate bytes for one grouped batch. Zero keeps ordinary private KV.
    size_t batch_global_bytes = 0;  // Fixed global pool replacing all private global rows
    size_t batch_table_bytes = 0;   // Device page tables, also needed with on-demand pages
    size_t batch_host_bytes = 0;    // Separate pinned checkpoint budget
};

struct MemoryPlanEstimate {
    // Per-GPU VRAM breakdown
    size_t vram_dense = 0;             // dense weights + output head + LoRA + drafter
    size_t vram_kv_initial = 0;        // KV mapped/allocated at startup (non-managed)
    size_t vram_kv_full = 0;           // full KV needed for --ctx (non-managed)
    size_t vram_work = 0;              // GPU work buffers + conv state + slot storage
    size_t vram_expert_cache_min = 0;  // minimum VRAM expert cache / arena for this plan
    size_t vram_headroom = 0;          // safety margin
    size_t vram_required = 0;          // total minimum VRAM needed (full --ctx)
    size_t vram_expert_cache_avail = 0;  // VRAM left for hot experts beyond fixed requirements
    size_t total_expert_bytes = 0;     // total aligned expert bytes on this GPU
    size_t max_expert_slot_bytes = 0;  // largest aligned expert slot on this GPU
    bool uniform_expert_slots = false; // true when all layers on this GPU share one slot_bytes

    // Host RAM breakdown (evaluated once on GPU 0 / host)
    size_t ram_pinned_experts = 0;
    size_t ram_pinned_work = 0;
    size_t ram_slot_park = 0;
    size_t ram_embd_owned = 0;
    size_t ram_margin = 0;
    size_t ram_required = 0;
};

struct MemoryCheckResult {
    bool ok = true;
    bool vram_ok = true;
    bool ram_ok = true;
    bool cache_limit_ok = true;
    size_t vram_required = 0;
    size_t vram_available = 0;
    size_t vram_total = 0;
    size_t vram_shortfall = 0;
    size_t ram_required = 0;
    size_t ram_available = 0;
    size_t ram_total = 0;
    size_t ram_shortfall = 0;
    MemoryPlanEstimate estimate{};
    std::string summary;
    std::string error;
};

// Optional extension to the worker's INFO line. Report the exact preflight
// totals, including margins, without estimating a second time after load.
inline std::string plan_info_fields(const MemoryPlanInputs& in, const MemoryCheckResult& check,
                                    int prefix_step, const char* report) {
    if (!report || report[0] != '1' || report[1] != '\0' || in.n_gpu != 1 || !check.ok) return {};
    return " prefix_step=" + std::to_string(prefix_step) + " chunk=" + std::to_string(in.chunk) +
           " plan_vram_bytes=" + std::to_string(check.vram_required) +
           " plan_ram_bytes=" + std::to_string(check.ram_required);
}

inline std::string format_gib(size_t bytes) {
    char buf[64];
    if (bytes >= kGiB / 10) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(kGiB));
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / static_cast<double>(kMiB));
    }
    return buf;
}

inline size_t align_up(size_t n, size_t align) {
    if (align <= 1) return n;
    return ((n + align - 1) / align) * align;
}

// Keep dense weights in their GGUF blocks (planar Q8 when supported) unless IK2_DENSE
// explicitly overrides the layout (e.g. IK2_DENSE=f16), including partial-cache / 16 GB /
// 3-tier fallbacks where experts do not all fit and GPU-served decode is off.
inline bool should_use_dense_q8(bool dense_q8_requested, bool dense_env_set, bool fits, bool gpu_served,
                                bool dense_planar_q8) {
    return dense_q8_requested || (!dense_env_set && (fits || gpu_served || dense_planar_q8));
}

// W.kv_k16 / W.kv_v16 are only read by the non-flash tiled attention path in run_layer_attn.
// When flash_only is active (g_flash && relb), flash attention reads the quantized KV cache
// directly regardless of g_fast_want.
inline bool needs_kv_f16_unpack_scratch(bool byte_cache_global, bool flash_only) {
    return byte_cache_global && !flash_only;
}

inline size_t expert_slot_bytes_for_type(int ggml_type, int C, int F) {
    const size_t elems = static_cast<size_t>(std::max(0, C)) * static_cast<size_t>(std::max(0, F));
    if (ggml_type == 40) return 3 * (elems / 64) * 36;  // NVFP4: 36 B / 64 vals
    if (ggml_type == 20) return 3 * (elems / 32) * 18;  // IQ4_NL: 18 B / 32 vals
    if (ggml_type == 8) return 3 * (elems / 32) * 34;   // Q8_0: 34 B / 32 vals
    return 0;
}

inline bool has_q8_coda(const MemoryPlanInputs& in) {
    const int n = static_cast<int>(in.layers.size());
    if (n < 2) return false;
    int start = n;
    while (start > 0 && in.layers[start - 1].expert_type == 8) --start;
    if (start == 0 || start == n) return false;
    for (int l = 0; l < start; ++l) {
        if (in.layers[l].expert_type == 40 || in.layers[l].expert_type == 20) return true;
    }
    return false;
}

// Mutates `in` to reflect load-time transcoding of trailing Q8_0 coda layers to `target_type` (40=NVFP4, 20=IQ4_NL).
// Returns total expert bytes saved across the transcoded coda layers.
inline size_t apply_coda_transcode(MemoryPlanInputs& in, int target_type) {
    const int n = static_cast<int>(in.layers.size());
    if (n <= 0 || (target_type != 40 && target_type != 20)) return 0;
    const size_t new_slot = expert_slot_bytes_for_type(target_type, in.C, in.F);
    if (new_slot == 0) return 0;
    int start = n;
    while (start > 0 && in.layers[start - 1].expert_type == 8) --start;
    const int n_coda = n - start;
    if (n_coda <= 0) return 0;
    const size_t E = static_cast<size_t>(std::max(0, in.E));
    size_t savings = 0;
    for (int l = start; l < n; ++l) {
        auto& ly = in.layers[l];
        if (ly.raw_slot_bytes > new_slot) savings += E * (ly.raw_slot_bytes - new_slot);
        ly.raw_slot_bytes = new_slot;
        ly.expert_type = target_type;
        ly.transcoded = true;
        if (target_type == 40 && (in.dual_ep || in.dual_tp || ly.dev == in.gpu_index)) {
            in.dense_vram_bytes += 3 * E * sizeof(float);
        }
    }
    in.transcode_coda = true;
    in.transcode_coda_target = target_type;
    in.transcode_coda_layers = n_coda;
    return savings;
}

// Total VRAM bytes for looped-core message gate controllers (lp_down, lp_forget, lp_gain) across n_core_layers.
// When gate_q8 is true, only Q8_ROW weights are stored (no F32 or BF16 copies).
inline size_t loop_controller_vram_bytes(int n_core_layers, int rank, int C, bool gate_q8, bool gate_bf16) {
    if (n_core_layers <= 0 || rank <= 0 || C <= 0) return 0;
    const size_t per_layer = gate_q8
                                 ? ik2::loop_q8::layer_q8_bytes(rank, C)
                                 : (ik2::loop_q8::layer_f32_bytes(rank, C) +
                                    (gate_bf16 ? ik2::loop_q8::layer_bf16_bytes(rank, C) : 0));
    return static_cast<size_t>(n_core_layers) * per_layer;
}

inline size_t compute_vram_headroom(const MemoryPlanInputs& in, size_t total_vram_bytes) {
    if (in.has_vram_margin_override) return in.vram_margin_override;
    const size_t card = std::min(total_vram_bytes, in.vram_limit);
    const size_t stream_room = std::min<size_t>(size_t(2) << 30, std::max<size_t>(size_t(512) << 20, card / 16));
    const size_t served_room = in.is_windows ? std::max<size_t>(stream_room, size_t(1024) << 20) : stream_room;
    if (in.gpu_served) return served_room;
    if (in.fits_all_experts && in.fast_want) return size_t(256) << 20;
    return stream_room;
}

inline size_t compute_ram_margin(const MemoryPlanInputs& in, size_t ram_pinned_experts) {
    if (in.has_ram_margin_override) return in.ram_margin_override;
    const bool explicit_zero_ram = in.ram_limit_set && in.ram_limit == 0;
    if (!explicit_zero_ram && (ram_pinned_experts > 0 || in.slot_park_host || in.kv_managed || in.batch_host_bytes)) {
        return kDefaultHostPinnedMargin;
    }
    return kDefaultHostMinimalMargin;
}

inline MemoryPlanEstimate estimate_memory_plan(const MemoryPlanInputs& in, const DeviceMemoryInfo& dev) {
    MemoryPlanEstimate est{};
    const size_t C = static_cast<size_t>(std::max(0, in.C));
    const size_t HD = static_cast<size_t>(std::max(0, in.H)) * static_cast<size_t>(std::max(0, in.D));
    const size_t KD = static_cast<size_t>(std::max(0, in.KV)) * static_cast<size_t>(std::max(0, in.D));
    const size_t F = static_cast<size_t>(std::max(0, in.F));
    const size_t E = static_cast<size_t>(std::max(0, in.E));
    const size_t K = static_cast<size_t>(std::max(0, in.K));
    const size_t n_rows = static_cast<size_t>(std::max(0, in.n_rows));
    const bool dual = in.dual_ep || in.dual_tp;

    // 1. Resident dense weights, output head (including bit-plane delta), LoRA, drafter on this GPU.
    est.vram_dense = in.dense_vram_bytes + in.lora_vram_bytes + in.drafter_vram_bytes + in.head_extra_vram_bytes;

    // 2. KV cache & conv histories on this GPU.
    constexpr int kDraftBlock = 8;
    const size_t vmm_gran = in.kv_vmm_granularity ? in.kv_vmm_granularity : (size_t(2) << 20);
    size_t kv_init_single = 0;
    size_t kv_full_single = 0;
    size_t conv_hist_single = 0;
    if (in.batch_global_bytes || in.batch_table_bytes || in.batch_host_bytes) {
        if (in.n_gpu != 1 || in.gpu_index != 0 || in.batch_width < 2 || in.cache_slots != in.batch_width ||
            in.slot_park_host || in.kv_managed || in.kv_paged || in.kv_vmm_enabled || in.kv_slabs_enabled)
            throw std::invalid_argument("batch reservations require a single GPU with private local KV");
        if (in.batch_global_bytes && !in.batch_table_bytes)
            throw std::invalid_argument("a fixed global pool requires page tables");
    }
    for (const auto& ly : in.layers) {
        if (ly.dev != in.gpu_index) continue;
        const size_t visits = static_cast<size_t>(std::max(1, ly.visits));
        const size_t row_b = (ly.sliding ? in.kv_row_bytes_sliding : in.kv_row_bytes_global) * 2;
        const size_t cap = ly.sliding
                               ? static_cast<size_t>(std::min(in.ctx, in.window + std::max(in.chunk, kDraftBlock)))
                               : static_cast<size_t>(in.ctx);
        const size_t slots = (in.kv_paged && !ly.sliding) ? align_up(cap, 16) : cap;
        if (ly.sliding || (!in.kv_managed && !in.batch_global_bytes)) {
            const size_t full_b = static_cast<size_t>(in.batch_width) * slots * row_b;
            size_t init_b = full_b;
            if (in.kv_slabs_enabled && !ly.sliding) {
                init_b = static_cast<size_t>(in.kv_slab_tokens) * row_b;
            } else if (in.kv_vmm_enabled && !ly.sliding) {
                const size_t half_b = align_up(static_cast<size_t>(in.kv_vmm_floor) * (row_b / 2), vmm_gran);
                init_b = half_b * 2;
            }
            kv_full_single += visits * full_b;
            kv_init_single += visits * init_b;
        }
        conv_hist_single += visits * static_cast<size_t>(in.batch_width) * (2 * 3 * KD + 2 * 3 * C) * sizeof(float);
    }

    const size_t vram_kv_mult = (in.batch_width == 1 && in.cache_slots > 1 && !in.slot_park_host)
                                    ? static_cast<size_t>(in.cache_slots)
                                    : size_t(1);
    est.vram_kv_initial = kv_init_single * vram_kv_mult;
    est.vram_kv_full = kv_full_single * vram_kv_mult;
    if (in.batch_width == 1 && in.cache_slots > 1 && !in.slot_park_host) {
        est.vram_work += conv_hist_single * static_cast<size_t>(in.cache_slots) + (size_t(4) << 20);
    } else {
        est.vram_work += conv_hist_single;
    }

    // 3. Work buffers on this GPU (mirrors ik2_main.cu Work allocations).
    constexpr int kBlockMax = 16;
    constexpr int kRelbRows = 512;
    constexpr int kGroupMax = 8;
    constexpr int kGroupRouteSlots = 512;
    constexpr int kSparsePages = 224;
    constexpr int kCandCap = 4096;

    const size_t Tm = static_cast<size_t>(std::max(in.batch_rows, in.has_drafter ? std::max(in.chunk, kBlockMax) : in.chunk));
    const size_t S8 = Tm * K;
    const size_t T_buf = std::max(Tm, static_cast<size_t>(std::max(0, in.t_sup)));
    const size_t S_buf = T_buf * K;
    const size_t n_blocks = static_cast<size_t>(in.block > 0 ? (in.n_layer / in.block + 1) : 1);

    size_t work_v = 0;
    if (in.max_lora_rank > 0) work_v += T_buf * static_cast<size_t>(in.max_lora_rank) * sizeof(float);
    work_v += 3 * T_buf * C * sizeof(float);                                    // h, r, tmp
    work_v += 5 * Tm * C * sizeof(float);                                       // res, a, xq, xk, xv
    work_v += 3 * Tm * HD * sizeof(float);                                      // q, gate, o
    work_v += 4 * Tm * KD * sizeof(float);                                      // kk, vv, kconv, vconv
    work_v += (Tm * static_cast<size_t>(in.H) * static_cast<size_t>(in.d_rel) + Tm * static_cast<size_t>(in.H) +
               2 * Tm * static_cast<size_t>(in.KV) * 4) * sizeof(float);        // rr, sink, dyn

    size_t lg_cap = std::max(size_t(kBlockMax) * static_cast<size_t>(in.H) * static_cast<size_t>(in.ctx) +
                                 size_t(kBlockMax) * static_cast<size_t>(in.H) * 128 * 130,
                             size_t(64) << 20);
    if (in.flash_only && in.fast_want) {
        if (in.is_hip) {
            const size_t flash = std::min<size_t>(Tm, kRelbRows) * static_cast<size_t>(in.H) * 130 * 16;
            const size_t short_attn = std::max(size_t(8) * static_cast<size_t>(in.H) * 130 * 128,
                                               size_t(kBlockMax) * static_cast<size_t>(in.H) * 130 * 256);
            const size_t exp_lg = (S8 * std::max(C, F) * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
            lg_cap = std::max({flash, short_attn, exp_lg});
        } else {
            lg_cap = std::max(size_t(64) << 20, size_t(kBlockMax) * static_cast<size_t>(in.H) * 128 * 130);
        }
    }
    work_v += lg_cap * sizeof(float);                                           // lg
    work_v += n_blocks * T_buf * C * sizeof(float);                             // blocks
    work_v += (Tm * std::max(C, HD) + 2 * Tm * C) * sizeof(uint16_t);           // x16, xk16, xv16
    if (in.t_sup > 0 || dual) work_v += T_buf * C * sizeof(uint16_t);           // xq16_sup
    if (in.use_relb) {
        const size_t relb_ext = static_cast<size_t>(std::max(in.extent, in.extent_swa));
        const size_t rows = in.fast_want ? std::min<size_t>(Tm, kRelbRows) : size_t(kRelbRows);
        work_v += rows * static_cast<size_t>(in.H) * relb_ext * sizeof(float);  // relb
    }
    if (needs_kv_f16_unpack_scratch(in.byte_cache_global, in.flash_only)) {
        const size_t kv_tmp_cap = static_cast<size_t>(std::min(in.ctx, 32768));
        work_v += 2 * kv_tmp_cap * KD * sizeof(uint16_t);                       // kv_k16, kv_v16
    }
    if (in.sparse_decode) work_v += static_cast<size_t>(in.KV) * kSparsePages * sizeof(int);
    work_v += T_buf * sizeof(int) + T_buf * E * sizeof(float) + S_buf * 2 * sizeof(int);  // pos, rlog, route_d
    const size_t max_rows_h = std::max({size_t(kBlockMax) * K, size_t(64), T_buf, static_cast<size_t>(in.batch_rows) * K});
    work_v += (T_buf * C + 2 * F * C + max_rows_h * F) * sizeof(uint16_t);      // ex16, w16, h16
    const size_t gu32_bytes = 4 * std::max({
        Tm * C,
        S8 * 2 * F,
        Tm * std::max<size_t>(2 * HD + 2 * KD + static_cast<size_t>(in.H) * static_cast<size_t>(in.d_rel) + static_cast<size_t>(in.H),
                              (2 * HD + static_cast<size_t>(in.H) * static_cast<size_t>(in.d_rel) + static_cast<size_t>(in.H)) +
                                  2 * (KD + static_cast<size_t>(in.KV) * 4)),
        T_buf * 2 * F,
        (lg_cap + 1) / 2,
    });
    work_v += gu32_bytes;                                                       // gu32
    work_v += max_rows_h * C * sizeof(float);                                   // y32
    if (in.dual_tp) work_v += std::max<size_t>(64, S_buf) * F * sizeof(uint16_t);
    work_v += 4 * S_buf * sizeof(float) + 2 * S_buf * sizeof(int);              // wtr, sg, su, wt, gidx, inv
    size_t token_entries = S8;
    if (in.batch_group_moe) {
        const size_t entries = static_cast<size_t>(std::min<size_t>(static_cast<size_t>(in.batch_rows) * K, kGroupRouteSlots)) * kGroupMax;
        token_entries = std::max(token_entries, entries);
        work_v += entries * sizeof(int);                                        // batch_group_row
    }
    work_v += S8 * sizeof(void*) + token_entries * sizeof(int);                 // blob, tok
    if (in.lora_experts) work_v += S_buf * sizeof(int);                         // lora_eid
    work_v += 4 * 8192;                                                         // pack_d
    work_v += Tm * sizeof(int);                                                 // argmax_d

    const int rg_want = in.rg_slots_want >= 0 ? in.rg_slots_want : static_cast<int>(96 * K);
    const size_t rg_slots = static_cast<size_t>(std::max(0, std::min(rg_want, static_cast<int>(std::max<size_t>(64, T_buf)))));
    const size_t rg_groups = E + rg_slots / kGroupMax;
    const size_t rg_bytes = rg_groups * (8 + 4 + 8 * kGroupMax) + rg_slots * 16;
    work_v += rg_bytes;                                                         // rg_d
    if (in.lora_experts) {
        const size_t lora_gu_rows = std::max({rg_slots, size_t(kGroupRouteSlots), K, static_cast<size_t>(in.batch_rows) * K});
        work_v += lora_gu_rows * 2 * F * sizeof(float);                         // lora_gu
    }
    work_v += (2 + 2 * size_t(kCandCap)) * sizeof(int);                         // cand_d
    work_v += in.cand_scratch_ints * sizeof(int);                               // cand_part
    const size_t eff_head_rows = static_cast<size_t>(std::max({in.head_rows, kBlockMax, in.batch_rows}));
    work_v += eff_head_rows * n_rows * sizeof(float);                           // logits
    if (in.n_pass > 1) {
        const size_t n_core = static_cast<size_t>(std::max(0, in.core1 - in.core0));
        const size_t core_blocks = static_cast<size_t>(in.block > 0 ? (n_core / static_cast<size_t>(in.block)) : 0);
        work_v += Tm * C * sizeof(float);                                       // lp_pre
        work_v += core_blocks * Tm * C * sizeof(float);                         // lp_bank
        work_v += 4 * Tm * C * sizeof(float);                                   // lp_msg
        work_v += n_core * 4 * C * static_cast<size_t>(in.batch_rows) * sizeof(float);  // lp_msg_all
        work_v += 3 * Tm * C * sizeof(float);                                   // lp_in
        work_v += 3 * Tm * (2 * static_cast<size_t>(in.rank) + 2) * sizeof(float);      // lp_g
        work_v += 3 * Tm * static_cast<size_t>(in.rank) * sizeof(float);        // lp_a
        if (in.gate_q8) {
            work_v += 2 * static_cast<size_t>(in.rank) * C * sizeof(float);     // lp_f (reusable dequantized D scratch)
        } else {
            work_v += 2 * Tm * C * sizeof(float);                               // lp_f
        }
    }
    if (in.suffix_window >= 8 && in.gpu_index == 0) {
        const size_t sw = static_cast<size_t>(in.suffix_window);
        work_v += static_cast<size_t>(in.n_visit) * (3 + sw) * (2 * KD + 2 * C) * sizeof(float);
    }
    if (in.has_drafter && in.gpu_index == 0) {
        const size_t final_tap = in.n_pass == 1 ? 7 : 3;
        const size_t taps_ld = std::max({static_cast<size_t>(in.chunk), size_t(kDraftBlock), static_cast<size_t>(in.batch_rows)});
        work_v += (final_tap + 1) * taps_ld * C * sizeof(float);
        if (in.batch_width == 1) {
            work_v += static_cast<size_t>(in.n_visit) * (3 + kDraftBlock) * (2 * KD + 2 * C) * sizeof(float);
        }
    }
    est.vram_work += work_v;

    // 4. Minimum expert cache VRAM on this GPU.
    size_t max_sb_gpu = 0;
    size_t min_sb_gpu = std::numeric_limits<size_t>::max();
    size_t total_exp_gpu = 0;
    size_t total_exp_all_aligned = 0;
    size_t total_exp_all_raw = 0;
    size_t layers_on_gpu = 0;
    size_t core_exp_bytes = 0;
    size_t all_reserve_bytes = 0;
    for (const auto& ly : in.layers) {
        const size_t sb_full = align_up(ly.raw_slot_bytes, 256);
        total_exp_all_aligned += E * sb_full;
        total_exp_all_raw += E * ly.raw_slot_bytes;
        if (ly.is_core) core_exp_bytes += E * ly.raw_slot_bytes;
        all_reserve_bytes += K * static_cast<size_t>(std::max(1, ly.visits)) * ly.raw_slot_bytes;
        const bool on_this_gpu = dual || ly.dev == in.gpu_index;
        if (!on_this_gpu) continue;
        ++layers_on_gpu;
        const size_t slot_gpu = in.dual_tp ? align_up((ly.raw_slot_bytes + 1) / 2, 256) : sb_full;
        max_sb_gpu = std::max(max_sb_gpu, slot_gpu);
        min_sb_gpu = std::min(min_sb_gpu, slot_gpu);
        total_exp_gpu += E * slot_gpu;
    }
    if (in.dual_ep) {
        const double share = (in.gpu_index == 1) ? in.ep_share : (1.0 - in.ep_share);
        total_exp_gpu = static_cast<size_t>(std::ceil(static_cast<double>(total_exp_gpu) * std::clamp(share, 0.0, 1.0)));
    }
    est.total_expert_bytes = total_exp_gpu;
    est.max_expert_slot_bytes = max_sb_gpu;
    est.uniform_expert_slots = (layers_on_gpu > 0 && min_sb_gpu == max_sb_gpu);

    if (in.resident_only || in.fits_all_experts) {
        est.vram_expert_cache_min = total_exp_gpu;
    } else if (in.gpu_served) {
        constexpr size_t kStageSlots = 8 * 3;  // ServedExperts::kStageBatch * kStageRing
        const size_t entries = in.served_arena ? (static_cast<size_t>(in.n_layer) * E)
                                               : (static_cast<size_t>(in.n_layer) * E + static_cast<size_t>(in.n_visit) * K);
        size_t meta = entries * sizeof(void*) + static_cast<size_t>(in.n_visit) * K * sizeof(int);
        if (in.served_overlap) meta += 2 * K * sizeof(void*);
        if (in.served_arena) {
            const size_t min_pool_slots = std::max<size_t>(K, in.served_stage ? kStageSlots : 0);
            meta += static_cast<size_t>(in.n_visit) * K * sizeof(int) + K * sizeof(void*) + sizeof(int);
            est.vram_expert_cache_min = min_pool_slots * max_sb_gpu + meta;
            if (!in.served_stage) est.vram_expert_cache_min += E * max_sb_gpu;
        } else {
            est.vram_expert_cache_min =
                all_reserve_bytes + (in.served_stage ? (kStageSlots * max_sb_gpu) : (E * max_sb_gpu)) + meta;
        }
        if (in.served_core_pinned && !in.served_arena) {
            est.vram_expert_cache_min = std::max(est.vram_expert_cache_min, core_exp_bytes + meta);
        }
    } else if (layers_on_gpu > 0 && E > 0 && max_sb_gpu > 0) {
        // Streaming / 3-tier ExpertCache::init requires at least min(E, layers_on_gpu * E) * max_sb_gpu.
        const size_t min_slots = std::min<size_t>(E, layers_on_gpu * E);
        est.vram_expert_cache_min = min_slots * max_sb_gpu;
    }

    // 5. VRAM headroom & total requirement (including full --ctx KV).
    est.vram_headroom = compute_vram_headroom(in, dev.total_bytes);
    const size_t vram_kv_need = std::max(est.vram_kv_initial, est.vram_kv_full);
    est.vram_required = est.vram_dense + vram_kv_need + est.vram_work + est.vram_expert_cache_min + est.vram_headroom;
    // Check the aggregate before adding the same reservations to its components.
    const auto reserve = [](size_t current, size_t bytes) {
        if (bytes > std::numeric_limits<size_t>::max() - current)
            throw std::overflow_error("batch reservation exceeds the address space");
        return current + bytes;
    };
    est.vram_required = reserve(reserve(est.vram_required, in.batch_global_bytes), in.batch_table_bytes);
    est.vram_kv_initial += in.batch_global_bytes;
    est.vram_kv_full += in.batch_global_bytes;
    est.vram_work += in.batch_table_bytes;
    const size_t vram_fixed_without_cache = est.vram_dense + est.vram_kv_initial + est.vram_work + est.vram_headroom;
    if (dev.free_bytes > vram_fixed_without_cache) {
        est.vram_expert_cache_avail = std::min(in.cache_limit, dev.free_bytes - vram_fixed_without_cache);
    }

    // 6. Host RAM breakdown.
    const size_t T_host = std::max<size_t>(T_buf, in.t_sup > 0 ? static_cast<size_t>(in.ctx) : 0);
    const size_t S_host = T_host * K;
    size_t work_h = 0;
    work_h += 4 * 8192;                                                         // pack_h
    if (in.has_cpu_pool) work_h += 4 * 64 * C * sizeof(float);                  // y_h
    work_h += 2 * 6 * S_host * sizeof(float);                                   // gidx_h..wtr_h
    work_h += (8 * C + Tm * C + n_rows) * sizeof(float);                        // x_h, emb_h, logits_h
    work_h += (T_host + Tm + (2 + 2 * size_t(kCandCap))) * sizeof(int);         // pos_h, argmax_h, cand_h
    work_h += S_host * 8 + rg_bytes;                                            // route_h, rg_h
    if (in.gpu_served) {
        const size_t entries = in.served_arena ? (static_cast<size_t>(in.n_layer) * E)
                                               : (static_cast<size_t>(in.n_layer) * E + static_cast<size_t>(in.n_visit) * K);
        work_h += entries * sizeof(void*) + static_cast<size_t>(in.n_visit) * K * sizeof(int);
        if (in.served_arena) work_h += static_cast<size_t>(in.n_visit) * K * sizeof(int);
    }
    if (in.fits_all_experts && in.host_mmap && in.use_fast_load && !in.dual_tp) {
        work_h += size_t(128) << 20;  // 2 x 64 MiB temporary pinned staging ring during resident upload
    }
    est.ram_pinned_work = work_h * static_cast<size_t>(std::max(1, in.n_gpu));

    if (in.fits_all_experts && in.host_mmap) {
        est.ram_pinned_experts = 0;
    } else if (in.host_mmap) {
        est.ram_pinned_experts = 0;
    } else if (in.use_host_store) {
        const size_t capped = std::min(in.host_ram_budget, total_exp_all_aligned);
        // HostExpertStore allocates a 32-slot staging ring if any pool has < 32 slots.
        size_t max_sb_all = 0;
        for (const auto& ly : in.layers) max_sb_all = std::max(max_sb_all, align_up(ly.raw_slot_bytes, 256));
        const bool needs_stage = (capped < total_exp_all_aligned) && (max_sb_all > 0) && (capped < 32 * max_sb_all);
        est.ram_pinned_experts = capped + (needs_stage ? (32 * max_sb_all) : 0);
    } else {
        // All experts pinned in host RAM (gpu_served or IK2_HOST=pinned without 3-tier).
        est.ram_pinned_experts = total_exp_all_raw;
    }

    if (in.slot_park_host && in.batch_width == 1 && in.cache_slots > 1) {
        const size_t full = kv_full_single + conv_hist_single;
        if (in.slot_disk_mib) {
            // Packed slots stage the incoming and outgoing payloads during a swap.
            const size_t ram = in.slot_park_mib << 20;
            const size_t transfer = std::min(full, std::max(ram, in.slot_disk_mib << 20));
            est.ram_slot_park = 2 * transfer + std::min(ram, size_t(in.cache_slots - 2) * full);
        } else {
            // Pinned-only mode immediately allocates the first full slab.
            est.ram_slot_park = full;
        }
    }
    if (in.serve_mode && in.fits_all_experts && in.host_mmap && !in.managed_experts) {
        est.ram_embd_owned = in.embd_bytes;
    }

    est.ram_margin = compute_ram_margin(in, est.ram_pinned_experts);
    est.ram_required =
        est.ram_pinned_experts + est.ram_pinned_work + est.ram_slot_park + est.ram_embd_owned + est.ram_margin;
    est.ram_required = reserve(est.ram_required, in.batch_host_bytes);
    est.ram_pinned_work += in.batch_host_bytes;
    return est;
}

// When host_ram_budget was auto-sized (no explicit --ram-gb) for 3-tier HostExpertStore,
// default_host_ram_budget() reserves OS headroom (e.g. 2 GiB on Linux) without subtracting
// pinned work buffers, parked slots, or the 32-slot staging ring. On a 16 GiB RAM host where
// default headroom equals kDefaultHostPinnedMargin, that leaves the auto-selected 3-tier plan
// short by ram_pinned_work (~5-6 MiB). Trim only the auto-sized expert budget so pre-check
// and HostExpertStore::init() agree on the same fitting ceiling.
inline size_t clamp_auto_host_ram_budget(MemoryPlanInputs& in, const DeviceMemoryInfo& dev,
                                         const ik2::tier::HostRamInfo& ram) {
    if (in.ram_limit_set || !in.use_host_store || in.host_mmap || in.fits_all_experts || ram.avail == 0) {
        return in.host_ram_budget;
    }
    const MemoryPlanEstimate est = estimate_memory_plan(in, dev);
    if (est.ram_required <= ram.avail) return in.host_ram_budget;

    size_t total_exp_all_aligned = 0;
    size_t max_sb_all = 0;
    for (const auto& ly : in.layers) {
        const size_t sb = align_up(ly.raw_slot_bytes, 256);
        total_exp_all_aligned += sb * static_cast<size_t>(std::max(0, in.E));
        max_sb_all = std::max(max_sb_all, sb);
    }

    const size_t fixed = est.ram_required - est.ram_pinned_experts;
    if (ram.avail <= fixed) {
        in.host_ram_budget = 0;
        return in.host_ram_budget;
    }
    size_t budget = std::min(in.host_ram_budget, ram.avail - fixed);
    if (budget < total_exp_all_aligned && max_sb_all > 0 && budget < 32 * max_sb_all) {
        const size_t stage = 32 * max_sb_all;
        budget = (ram.avail > fixed + stage) ? std::min(budget, ram.avail - fixed - stage) : 0;
    }
    in.host_ram_budget = budget;
    return in.host_ram_budget;
}

inline bool can_fit_resident(const MemoryPlanInputs& base, const DeviceMemoryInfo& dev) {
    MemoryPlanInputs probe = base;
    probe.fits_all_experts = true;
    probe.gpu_served = false;
    probe.use_host_store = false;
    probe.host_mmap = true;
    probe.dense_q8 = true;
    probe.fast_want = true;
    const MemoryPlanEstimate est = estimate_memory_plan(probe, dev);
    return est.vram_required <= dev.free_bytes && est.vram_expert_cache_min <= probe.cache_limit;
}

inline MemoryCheckResult check_memory_plan(const MemoryPlanInputs& in, const DeviceMemoryInfo& dev,
                                           const ik2::tier::HostRamInfo& ram, bool check_host_ram = true) {
    MemoryCheckResult res{};
    res.estimate = estimate_memory_plan(in, dev);
    const auto& e = res.estimate;

    res.vram_required = e.vram_required;
    res.vram_available = dev.free_bytes;
    res.vram_total = dev.total_bytes;
    if (e.vram_required > dev.free_bytes) {
        res.vram_ok = false;
        res.vram_shortfall = e.vram_required - dev.free_bytes;
    }
    if (in.cache_limit < e.vram_expert_cache_min) {
        res.cache_limit_ok = false;
    }

    res.ram_required = e.ram_required;
    res.ram_available = ram.avail;
    res.ram_total = ram.total;
    if (check_host_ram && ram.avail > 0 && e.ram_required > ram.avail) {
        res.ram_ok = false;
        res.ram_shortfall = e.ram_required - ram.avail;
    }

    res.ok = res.vram_ok && res.ram_ok && res.cache_limit_ok;

    const int report_ctx = in.user_ctx > 0 ? in.user_ctx : in.ctx;
    {
        std::ostringstream os;
        os << "memory pre-check (GPU " << in.gpu_index << "): VRAM need " << format_gib(e.vram_required)
           << " [dense " << format_gib(e.vram_dense)
           << ", kv(" << in.kv_format << " ctx=" << report_ctx << ") " << format_gib(std::max(e.vram_kv_initial, e.vram_kv_full))
           << ", work " << format_gib(e.vram_work)
           << ", experts>=" << format_gib(e.vram_expert_cache_min);
        if (in.transcode_coda) {
            os << " (coda 4-bit: " << in.transcode_coda_layers << "L)";
        }
        os << ", margin " << format_gib(e.vram_headroom) << "] / "
           << format_gib(dev.free_bytes) << " free";
        if (dev.clamped_nvml) os << " (NVML)";
        else if (dev.clamped_dxgi) os << " (DXGI)";
        if (check_host_ram) {
            os << "; RAM need " << format_gib(e.ram_required)
               << " [experts " << format_gib(e.ram_pinned_experts)
               << ", work " << format_gib(e.ram_pinned_work)
               << ", margin " << format_gib(e.ram_margin) << "] / "
               << format_gib(ram.avail) << " avail";
        }
        res.summary = os.str();
    }

    if (!res.ok) {
        std::ostringstream err;
        err << "insufficient memory for the selected plan before loading weights:";
        if (!res.vram_ok) {
            err << "\n  VRAM (GPU " << in.gpu_index << "): need at least " << format_gib(res.vram_required)
                << ", only " << format_gib(res.vram_available) << " free";
            if (res.vram_total > 0) err << " of " << format_gib(res.vram_total);
            err << " (short by " << format_gib(res.vram_shortfall) << ")";
            err << "\n    breakdown: resident weights " << format_gib(e.vram_dense)
                << " + KV (--ctx " << report_ctx << ", IK2_KV=" << in.kv_format << ") "
                << format_gib(std::max(e.vram_kv_initial, e.vram_kv_full))
                << " + work buffers " << format_gib(e.vram_work)
                << " + min expert cache " << format_gib(e.vram_expert_cache_min)
                << " + margin " << format_gib(e.vram_headroom);
        }
        if (!res.cache_limit_ok) {
            err << "\n  VRAM expert cache ceiling (--cache-gb): " << format_gib(in.cache_limit)
                << " is smaller than the minimum " << format_gib(e.vram_expert_cache_min)
                << " needed by this plan (short by " << format_gib(e.vram_expert_cache_min - in.cache_limit) << ")";
        }
        if (!res.ram_ok) {
            err << "\n  Host RAM: need " << format_gib(res.ram_required)
                << ", only " << format_gib(res.ram_available) << " available";
            if (res.ram_total > 0) err << " of " << format_gib(res.ram_total);
            err << " (short by " << format_gib(res.ram_shortfall) << ")";
            err << "\n    breakdown: pinned experts " << format_gib(e.ram_pinned_experts)
                << " + host work buffers " << format_gib(e.ram_pinned_work);
            if (e.ram_slot_park > 0) err << " + parked slot " << format_gib(e.ram_slot_park);
            if (e.ram_embd_owned > 0) err << " + host embeddings " << format_gib(e.ram_embd_owned);
            err << " + margin " << format_gib(e.ram_margin);
        }

        // Actionable remediation hints.
        err << "\n  Suggestions:";
        if (!res.vram_ok) {
            if (res.vram_total > 0 && res.vram_available + (size_t(2) << 30) < res.vram_total) {
                err << "\n    - Close other GPU applications or another running Tintero instance ("
                    << format_gib(res.vram_total - res.vram_available) << " currently in use).";
            }
            if (std::max(e.vram_kv_initial, e.vram_kv_full) >= (size_t(128) << 20)) {
                err << "\n    - Reduce --ctx (currently " << report_ctx << ")";
                if (in.kv_format == "f16" || in.kv_format == "fp16") {
                    err << " or set IK2_KV=fp8 / IK2_KV=fp4-global to cut KV VRAM.";
                } else if (in.kv_format == "fp8" || in.kv_format == "fp8-global") {
                    err << " or set IK2_KV=fp4-global" << (in.is_hip ? " / IK2_KV=fp4" : "") << " to cut KV VRAM.";
                } else {
                    err << ".";
                }
            } else {
                err << "\n    - Reduce --ctx or set a more compact IK2_KV (e.g. IK2_KV=fp8 or IK2_KV=fp4-global).";
            }
            if (in.chunk > 512 && e.vram_work >= (size_t(256) << 20)) {
                err << "\n    - Reduce --chunk (currently " << in.chunk << ") to shrink work buffers.";
            }
            if (in.n_pass > 1 && !in.gate_q8) {
                err << "\n    - Set IK2_GATE_Q8=1 to quantize looped-core controllers to Q8_ROW and save VRAM.";
            }
            if (in.resident_only) {
                err << "\n    - Unset IK2_RESIDENT_ONLY to allow streaming experts from RAM/disk.";
            }
            if (!in.transcode_coda && has_q8_coda(in)) {
                err << "\n    - Set IK2_TRANSCODE_CODA=auto to transcode Q8_0 coda layers to 4-bit (~1.9 GiB VRAM saved).";
            }
        }
        if (!res.cache_limit_ok) {
            err << "\n    - Raise --cache-gb to at least " << format_gib(e.vram_expert_cache_min)
                << " (or omit --cache-gb to auto-size).";
        }
        if (!res.ram_ok) {
            const size_t non_exp = e.ram_pinned_work + e.ram_slot_park + e.ram_embd_owned + e.ram_margin;
            if (res.ram_available > non_exp) {
                const size_t fit_gib = (res.ram_available - non_exp) / kGiB;
                err << "\n    - Lower --ram-gb (e.g. --ram-gb " << fit_gib
                    << " or --ram-gb 0 for disk streaming) to fit within available host RAM.";
            } else {
                err << "\n    - Lower --ram-gb (e.g. --ram-gb 0) and close other memory-heavy applications or another Tintero instance.";
            }
        }
        res.error = err.str();
    }

    return res;
}

}  // namespace ik2::memplan
