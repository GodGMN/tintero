#pragma once

// Clean-room MIT per-layer mapped host doorbell and adaptive CPU/PCIe prefill split planner
// for NemoChonk Nano hybrid CPU+GPU execution.

#include "model.hpp"
#include "cpu_experts.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "projections.cuh"
#endif

namespace nemo {

constexpr int kMaxDoorbellLayers = layers;
constexpr uint32_t kDoorbellError = 0xFFFFFFFFu;

// Device-resident plan produced by doorbell_plan_and_ring_kernel for one decode layer.
struct MoeLayerPlan {
    int n_hits;
    int n_misses;
    int status; // 0 = ok, 1 = released via kDoorbellError
    int pad;
    int hit_slots[selected];
    const uint8_t* hit_up_ptrs[selected];
    const uint8_t* hit_down_ptrs[selected];
};

// Zero-copy mapped host mailbox slot for one layer during single-token decode.
struct alignas(64) DoorbellLayerSlot {
    uint32_t gpu_seq;
    uint32_t host_done;
    int n_misses;
    int pad;
    int miss_experts[selected];
    int miss_slots[selected];
    alignas(16) float compressed[latent];
    alignas(16) float cpu_out[selected * latent];
};

// Mapped host doorbell shared between the GPU stream and the host DoorbellService thread.
struct alignas(64) HostDoorbell {
    uint32_t finish_seq;
    uint32_t pad[15];
    DoorbellLayerSlot layers[kMaxDoorbellLayers];
};

// Stall watchdog for a doorbell round. If a round makes no progress for timeout_ms,
// on_trip writes kDoorbellError into every layer's host_done so spinning GPU kernels exit cleanly.
class DoorbellWatch {
public:
    using TripFn = std::function<void(long long idle_ms)>;

    DoorbellWatch() = default;
    DoorbellWatch(const DoorbellWatch&) = delete;
    DoorbellWatch& operator=(const DoorbellWatch&) = delete;
    ~DoorbellWatch() { stop(); }

    void start(int timeout_ms, TripFn on_trip, int poll_ms = 50) {
        stop();
        timeout_ms_ = timeout_ms;
        poll_ms_ = poll_ms;
        on_trip_ = std::move(on_trip);
        stop_ = false;
        thread_ = std::thread([this] { run(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            armed_ = false;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void arm() {
        std::lock_guard<std::mutex> lk(mu_);
        tripped_.store(false, std::memory_order_relaxed);
        touch(-1);
        armed_ = true;
    }

    void disarm() {
        std::lock_guard<std::mutex> lk(mu_);
        armed_ = false;
    }

    void touch(int layer) {
        layer_.store(layer, std::memory_order_relaxed);
        progress_ns_.store(now_ns(), std::memory_order_relaxed);
    }

    bool tripped() const { return tripped_.load(std::memory_order_acquire); }
    int layer() const { return layer_.load(std::memory_order_relaxed); }

private:
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_) {
            cv_.wait_for(lk, std::chrono::milliseconds(poll_ms_), [this] { return stop_; });
            if (stop_) break;
            if (!armed_ || tripped_.load(std::memory_order_relaxed)) continue;
            const long long idle_ms = (now_ns() - progress_ns_.load(std::memory_order_relaxed)) / 1000000;
            if (idle_ms < timeout_ms_) continue;
            tripped_.store(true, std::memory_order_release);
            if (on_trip_) on_trip_(idle_ms);
        }
    }

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    TripFn on_trip_;
    int timeout_ms_ = 5000;
    int poll_ms_ = 50;
    bool stop_ = false;
    bool armed_ = false;
    std::atomic<bool> tripped_{false};
    std::atomic<int64_t> progress_ns_{0};
    std::atomic<int> layer_{-1};
};

// Dedicated host service thread that polls mapped DoorbellLayerSlots across all routed layers
// during a decode round and executes cold experts concurrently with GPU attention/FFN/hits.
class DoorbellService {
public:
    using LayerHandler = std::function<void(int layer, DoorbellLayerSlot& slot)>;

    struct RoundResult {
        int layers_served = 0;
        int cpu_experts = 0;
        bool tripped = false;
        std::exception_ptr error;
    };

    DoorbellService() = default;
    DoorbellService(const DoorbellService&) = delete;
    DoorbellService& operator=(const DoorbellService&) = delete;
    ~DoorbellService() { stop(); }

    void start(HostDoorbell* db, std::vector<int> routed_layers, LayerHandler handler,
               int timeout_ms = 5000, int poll_ms = 50) {
        stop();
        db_ = db;
        routed_layers_ = std::move(routed_layers);
        handler_ = std::move(handler);
        stop_flag_ = false;
        stop_requested_.store(false, std::memory_order_release);
        active_ = false;
        done_ = true;
        if (timeout_ms > 0) {
            watch_.start(timeout_ms, [this](long long) { release_all_layers(); }, poll_ms);
        }
        worker_ = std::thread([this] { loop(); });
    }

    void stop() {
        watch_.stop();
        stop_requested_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_ = true;
        }
        release_all_layers();
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        db_ = nullptr;
    }

    void begin_round(uint32_t round_seq) {
        std::lock_guard<std::mutex> lk(mu_);
        round_seq_ = round_seq;
        result_ = {};
        done_ = false;
        active_ = true;
        watch_.arm();
        cv_.notify_one();
    }

    RoundResult end_round() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return done_; });
        watch_.disarm();
        return result_;
    }

    void release_all_layers() {
        if (!db_) return;
        for (int l : routed_layers_) {
            std::atomic_ref<uint32_t>(db_->layers[l].host_done)
                .store(kDoorbellError, std::memory_order_release);
        }
    }

private:
    static void pause_hint() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
        _mm_pause();
#else
        __builtin_ia32_pause();
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
        __asm__ volatile("yield");
#else
        std::this_thread::yield();
#endif
    }

    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_flag_) {
            cv_.wait(lk, [this] { return stop_flag_ || active_; });
            if (stop_flag_) break;
            const uint32_t seq = round_seq_;
            lk.unlock();

            RoundResult res{};
            uint64_t answered = 0;
            unsigned idle_spins = 0;
            try {
                for (;;) {
                    bool did_work = false;
                    for (int l : routed_layers_) {
                        const uint64_t bit = uint64_t(1) << l;
                        if (answered & bit) continue;
                        DoorbellLayerSlot& slot = db_->layers[l];
                        if (std::atomic_ref<uint32_t>(slot.gpu_seq).load(std::memory_order_acquire) != seq) {
                            continue;
                        }
                        watch_.touch(l);
                        const int nm = slot.n_misses;
                        if (nm > 0 && nm <= selected) {
                            handler_(l, slot);
                            res.cpu_experts += nm;
                        }
                        std::atomic_ref<uint32_t>(slot.host_done).store(seq, std::memory_order_release);
                        answered |= bit;
                        ++res.layers_served;
                        did_work = true;
                        idle_spins = 0;
                        watch_.touch(l);
                    }
                    if (did_work) continue;
                    if (std::atomic_ref<uint32_t>(db_->finish_seq).load(std::memory_order_acquire) == seq) {
                        break;
                    }
                    if (stop_requested_.load(std::memory_order_acquire)) {
                        break;
                    }
                    if (watch_.tripped()) {
                        res.tripped = true;
                        break;
                    }
                    if (++idle_spins < 4096) pause_hint();
                    else std::this_thread::yield();
                }
            } catch (...) {
                res.error = std::current_exception();
                release_all_layers();
            }

            lk.lock();
            result_ = res;
            active_ = false;
            done_ = true;
            cv_done_.notify_one();
        }
    }

    HostDoorbell* db_ = nullptr;
    std::vector<int> routed_layers_;
    LayerHandler handler_;
    DoorbellWatch watch_;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    uint32_t round_seq_ = 0;
    bool stop_flag_ = false;
    std::atomic<bool> stop_requested_{false};
    bool active_ = false;
    bool done_ = true;
    RoundResult result_{};
};

// Adaptive CPU/PCIe split planner for prefill cold experts.
// Uses measured startup PCIe bandwidth and CPU expert throughput to minimize layer makespan:
// low-token cold experts run on CPU while high-token cold experts stream over PCIe.
struct PrefillSplitConfig {
    double pcie_gbps = 12.0;
    double cpu_gbps = 15.0;
    double extra_token_alpha = 0.35;
    double max_cpu_pcie_ratio = 1.5;
    int max_cpu_tokens = cpu::kMaxTokens;
    double gpu_overlap_us = 0.0;
};

struct ColdExpert {
    int expert_id = -1;
    int token_count = 0;
};

struct PrefillSplitDecision {
    std::vector<int> cpu_experts;
    std::vector<int> pcie_experts;
    double est_cpu_us = 0.0;
    double est_pcie_us = 0.0;
};

inline PrefillSplitDecision plan_prefill_split(const std::vector<ColdExpert>& misses,
                                               size_t pair_bytes,
                                               const PrefillSplitConfig& cfg) {
    PrefillSplitDecision out;
    if (misses.empty() || pair_bytes == 0) return out;
    if (cfg.cpu_gbps <= 0.0 || cfg.max_cpu_tokens <= 0) {
        out.pcie_experts.reserve(misses.size());
        for (const auto& m : misses) out.pcie_experts.push_back(m.expert_id);
        if (cfg.pcie_gbps > 0.0) {
            out.est_pcie_us = (static_cast<double>(pair_bytes) * misses.size() / (cfg.pcie_gbps * 1e9)) * 1e6;
        }
        return out;
    }

    std::vector<ColdExpert> sorted = misses;
    std::sort(sorted.begin(), sorted.end(), [](const ColdExpert& a, const ColdExpert& b) {
        if (a.token_count != b.token_count) return a.token_count < b.token_count;
        return a.expert_id < b.expert_id;
    });

    const double t_pcie_us = (cfg.pcie_gbps > 0.0)
        ? ((static_cast<double>(pair_bytes) / (cfg.pcie_gbps * 1e9)) * 1e6)
        : 1e12;
    const double t_cpu_1_us = (static_cast<double>(pair_bytes) / (cfg.cpu_gbps * 1e9)) * 1e6;

    double cpu_us = 0.0;
    double pcie_us = static_cast<double>(sorted.size()) * t_pcie_us;
    size_t split = 0;
    for (; split < sorted.size(); ++split) {
        const ColdExpert& m = sorted[split];
        if (m.token_count <= 0 || m.token_count > cfg.max_cpu_tokens) break;
        const double cost_cpu = t_cpu_1_us * (1.0 + cfg.extra_token_alpha * std::max(0, m.token_count - 1));
        if (cost_cpu > cfg.max_cpu_pcie_ratio * t_pcie_us) break;
        const double before = std::max(cpu_us, pcie_us + cfg.gpu_overlap_us);
        const double next_cpu = cpu_us + cost_cpu;
        const double next_pcie = pcie_us - t_pcie_us;
        const double after = std::max(next_cpu, next_pcie + cfg.gpu_overlap_us);
        if (after < before || (after <= before && next_cpu <= next_pcie + cfg.gpu_overlap_us)) {
            cpu_us = next_cpu;
            pcie_us = next_pcie;
        } else {
            break;
        }
    }

    out.cpu_experts.reserve(split);
    out.pcie_experts.reserve(sorted.size() - split);
    for (size_t i = 0; i < split; ++i) out.cpu_experts.push_back(sorted[i].expert_id);
    for (size_t i = split; i < sorted.size(); ++i) out.pcie_experts.push_back(sorted[i].expert_id);
    out.est_cpu_us = cpu_us;
    out.est_pcie_us = pcie_us;
    return out;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Classify the 10 routed experts for a single decode token into GPU-resident hits and CPU misses.
// On any miss, copy the 768-float compressed latent vector into mapped host memory and ring gpu_seq.
// On zero-miss layers, perform zero PCIe writes.
__global__ void doorbell_plan_and_ring_kernel(const int* __restrict__ routed_ids,
                                              const int* __restrict__ row_of,
                                              const uint8_t* __restrict__ vram_slots,
                                              size_t up_stride,
                                              size_t down_stride,
                                              const float* __restrict__ compressed,
                                              MoeLayerPlan* __restrict__ plan,
                                              DoorbellLayerSlot* __restrict__ db_layer,
                                              uint32_t round_seq) {
    __shared__ int s_nm;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int nh = 0;
        int nm = 0;
        const size_t pair = up_stride + down_stride;
        for (int s = 0; s < selected; ++s) {
            const int id = routed_ids[s];
            const int row = row_of[id];
            if (row >= 0) {
                const uint8_t* base = vram_slots + static_cast<size_t>(row) * pair;
                plan->hit_slots[nh] = s;
                plan->hit_up_ptrs[nh] = base;
                plan->hit_down_ptrs[nh] = base + up_stride;
                ++nh;
            } else {
                db_layer->miss_experts[nm] = id;
                db_layer->miss_slots[nm] = s;
                ++nm;
            }
        }
        plan->n_hits = nh;
        plan->n_misses = nm;
        plan->status = 0;
        if (nm > 0) db_layer->n_misses = nm;
        s_nm = nm;
    }
    __syncthreads();
    if (s_nm > 0) {
        for (int j = tid; j < latent; j += blockDim.x) {
            db_layer->compressed[j] = compressed[j];
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            *reinterpret_cast<volatile uint32_t*>(&db_layer->gpu_seq) = round_seq;
        }
    }
}

// One warp waits for the host service thread to finish cold experts for this layer.
// Immediately returns on zero-miss layers.
__global__ void doorbell_wait_kernel(MoeLayerPlan* __restrict__ plan,
                                     const DoorbellLayerSlot* __restrict__ db_layer,
                                     uint32_t round_seq) {
    if (plan->n_misses == 0) return;
    const int lane = threadIdx.x;
    uint32_t seen = 0;
    if (lane == 0) {
        const auto* done_ptr = reinterpret_cast<const volatile uint32_t*>(&db_layer->host_done);
        do {
            seen = *done_ptr;
            if (seen != round_seq && seen != kDoorbellError) __nanosleep(64);
        } while (seen != round_seq && seen != kDoorbellError);
    }
    seen = __shfl_sync(0xffffffffu, seen, 0);
    __threadfence_system();
    if (lane == 0) {
        plan->status = (seen == kDoorbellError) ? 1 : 0;
    }
}

// Scatter host-evaluated cold expert outputs from mapped memory into w.down[slot * latent].
// Uses cache-bypassing loads on CUDA so mapped host outputs stay coherent across rounds.
__global__ void doorbell_scatter_kernel(const MoeLayerPlan* __restrict__ plan,
                                        const DoorbellLayerSlot* __restrict__ db_layer,
                                        float* __restrict__ down_out) {
    const int m = blockIdx.y;
    if (m >= plan->n_misses || plan->status != 0) return;
    const int slot = *reinterpret_cast<const volatile int*>(&db_layer->miss_slots[m]);
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kLatent4 = latent / 4;
    if (col4 >= kLatent4) return;
    const float4* src = reinterpret_cast<const float4*>(db_layer->cpu_out + static_cast<size_t>(m) * latent) + col4;
#if defined(__CUDACC__) && !defined(__HIP_PLATFORM_AMD__)
    const float4 v = __ldcv(src);
#else
    const float4 v = *src;
#endif
    reinterpret_cast<float4*>(down_out + static_cast<size_t>(slot) * latent)[col4] = v;
}

// Signal end-of-step to DoorbellService so it exits the round cleanly even if trailing layers had 0 misses.
__global__ void doorbell_finish_kernel(uint32_t* __restrict__ finish_seq, uint32_t round_seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(finish_seq) = round_seq;
    }
}

// Scatter device-copied CPU prefill outputs into their original routed slots in w.down.
__global__ void scatter_slots_kernel(const float* __restrict__ src_rows,
                                     const int* __restrict__ dst_slots,
                                     int n_slots,
                                     float* __restrict__ down_out) {
    const int m = blockIdx.y;
    if (m >= n_slots) return;
    const int slot = dst_slots[m];
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kLatent4 = latent / 4;
    if (col4 >= kLatent4) return;
    const float4 v = reinterpret_cast<const float4*>(src_rows + static_cast<size_t>(m) * latent)[col4];
    reinterpret_cast<float4*>(down_out + static_cast<size_t>(slot) * latent)[col4] = v;
}

// GPU-resident expert helpers driven directly by device-side MoeLayerPlan (no host sync).
__global__ void relu_squared_hits_kernel(float* __restrict__ values, const MoeLayerPlan* __restrict__ plan) {
    const int h = blockIdx.y;
    if (h >= plan->n_hits) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    const int idx = h * hidden + j;
    const float f = 16.0f * tanhf(fmaxf(values[idx], 0.0f) / 16.0f);
    values[idx] = f * f;
}

__global__ void quantize_hits_kernel(const float* __restrict__ x, int8_t* __restrict__ q,
                                     half* __restrict__ scales, const MoeLayerPlan* __restrict__ plan) {
    const int h = blockIdx.y;
    if (h >= plan->n_hits) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    const int idx = h * hidden + j;
    const float f = x[idx];
    const float a = max_warp(fabsf(f));
    q[idx] = (a == 0.0f) ? 0 : __float2int_rn(f * (127.0f / a));
    if (!(j & 31)) scales[idx >> 5] = __float2half(a / 127.0f);
}

template <int Type, bool IsDown>
__global__ void project_hits_kernel(const MoeLayerPlan* __restrict__ plan,
                                    int cols, int rows, size_t stride,
                                    const int8_t* __restrict__ x,
                                    const half* __restrict__ scales,
                                    float* __restrict__ y) {
    const int h = blockIdx.y;
    if (h >= plan->n_hits) return;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const uint8_t* w = IsDown ? plan->hit_down_ptrs[h] : plan->hit_up_ptrs[h];
    const uint8_t* p = w + static_cast<size_t>(row) * stride;
    const int offset = IsDown ? (h * cols) : 0;
    const int8_t* q = x + offset;

    float sum = 0.0f;
    for (int b = 0; b < cols; b += 256) {
        uint32_t a, c;
        float da, minus = 0.0f;
        int i = b + lane * 8;
        int j = i + 4;
        if constexpr (Type == 10) {
            const auto* part = p + 16 + (lane >> 4) * 32 + (lane & 3) * 8;
            const int shift = 2 * ((lane >> 2) & 3);
            a = (load4(part) >> shift) & 0x03030303u;
            c = (load4(part + 4) >> shift) & 0x03030303u;
            const int sc = p[lane >> 1];
            da = iq::ld_half_aligned2(p + 80) * (sc & 15);
            minus = iq::ld_half_aligned2(p + 82) * (sc >> 4);
            p += 84;
        } else if constexpr (Type == 18) {
            const uint32_t aux = load4(p + 66 + (lane >> 2) * 4);
            const uint32_t signs = iq::signs8((aux >> ((lane & 3) * 7)) & 127);
            a = iq::sign_u8x4_i8(grid3[p[2 + 2 * lane]], signs);
            c = iq::sign_u8x4_i8(grid3[p[3 + 2 * lane]], signs >> 4);
            da = iq::ld_half_aligned2(p) * (0.5f + float(aux >> 28)) * 0.5f;
            p += 98;
        } else if constexpr (Type == 39) {
            const int blk = lane >> 2, sub = lane & 3;
            mxfp4::decode_sub4(p + blk * mxfp4::kBlockBytes, sub, a, c, da);
            i = b + blk * 32 + sub * 4;
            j = i + 16;
            p += 8 * mxfp4::kBlockBytes;
        } else {
            int32_t lo, hi;
            float delta;
            iq::decode8_i8<Type>(p, lane, da, lo, hi, delta);
            a = static_cast<uint32_t>(lo);
            c = static_cast<uint32_t>(hi);
            p += (Type == 16) ? 66 : 74;
        }
        const float d = __half2float(scales[(offset + i) >> 5]);
        float value = da * dot4(static_cast<int>(c), q + j, dot4(static_cast<int>(a), q + i));
        if constexpr (Type == 10) {
            value -= minus * dot4(0x01010101, q + j, dot4(0x01010101, q + i));
        }
        sum = fmaf(d, value, sum);
    }
    const float v = sum_warp(sum);
    if (!lane) {
        const int out_slot = IsDown ? plan->hit_slots[h] : h;
        y[static_cast<size_t>(out_slot) * rows + row] = v;
    }
}

template <bool IsDown>
inline void launch_project_hits(Weight w, const MoeLayerPlan* plan,
                                const int8_t* q, const half* scales, float* y) {
    const dim3 grid((w.rows + 3) / 4, selected);
    const dim3 block(32, 4);
    const size_t row_stride = w.stride / w.rows;
    switch (w.type) {
        case 10: project_hits_kernel<10, IsDown><<<grid, block>>>(plan, w.cols, w.rows, row_stride, q, scales, y); break;
        case 16: project_hits_kernel<16, IsDown><<<grid, block>>>(plan, w.cols, w.rows, row_stride, q, scales, y); break;
        case 17: project_hits_kernel<17, IsDown><<<grid, block>>>(plan, w.cols, w.rows, row_stride, q, scales, y); break;
        case 18: project_hits_kernel<18, IsDown><<<grid, block>>>(plan, w.cols, w.rows, row_stride, q, scales, y); break;
        case 39: project_hits_kernel<39, IsDown><<<grid, block>>>(plan, w.cols, w.rows, row_stride, q, scales, y); break;
        default: throw std::invalid_argument("unsupported Nano doorbell expert projection");
    }
}

// Grouped multi-token expert projection for prefill (supports all 5 NemoChonk expert types).
// Each tile shares one weight matrix pointer across up to 8 tokens, cutting VRAM bandwidth.
template <int Type>
__global__ void project_grouped_kernel(const mxfp4::GroupedTile* __restrict__ tiles,
                                       int cols, int rows, size_t stride,
                                       const int8_t* __restrict__ x,
                                       const half* __restrict__ scales,
                                       float* __restrict__ y) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    const mxfp4::GroupedTile tile = tiles[blockIdx.y];
    const int lane = threadIdx.x;
    const uint8_t* p = tile.w + static_cast<size_t>(row) * stride;

    float sum[mxfp4::kGroupedTileTokens] = {};
    for (int b = 0; b < cols; b += 256) {
        uint32_t a, c;
        float da, minus = 0.0f;
        int i = b + lane * 8;
        int j = i + 4;
        if constexpr (Type == 10) {
            const auto* part = p + 16 + (lane >> 4) * 32 + (lane & 3) * 8;
            const int shift = 2 * ((lane >> 2) & 3);
            a = (load4(part) >> shift) & 0x03030303u;
            c = (load4(part + 4) >> shift) & 0x03030303u;
            const int sc = p[lane >> 1];
            da = iq::ld_half_aligned2(p + 80) * (sc & 15);
            minus = iq::ld_half_aligned2(p + 82) * (sc >> 4);
            p += 84;
        } else if constexpr (Type == 18) {
            const uint32_t aux = load4(p + 66 + (lane >> 2) * 4);
            const uint32_t signs = iq::signs8((aux >> ((lane & 3) * 7)) & 127);
            a = iq::sign_u8x4_i8(grid3[p[2 + 2 * lane]], signs);
            c = iq::sign_u8x4_i8(grid3[p[3 + 2 * lane]], signs >> 4);
            da = iq::ld_half_aligned2(p) * (0.5f + float(aux >> 28)) * 0.5f;
            p += 98;
        } else {
            int32_t lo, hi;
            float delta;
            iq::decode8_i8<Type>(p, lane, da, lo, hi, delta);
            a = static_cast<uint32_t>(lo);
            c = static_cast<uint32_t>(hi);
            p += (Type == 16) ? 66 : 74;
        }

        #pragma unroll
        for (int t = 0; t < mxfp4::kGroupedTileTokens; ++t) {
            if (t >= tile.count) break;
            const int offset = tile.in_idx[t] * cols;
            const int8_t* q = x + offset;
            const float d = __half2float(scales[(offset + i) >> 5]);
            float value = da * dot4(static_cast<int>(c), q + j, dot4(static_cast<int>(a), q + i));
            if constexpr (Type == 10) {
                value -= minus * dot4(0x01010101, q + j, dot4(0x01010101, q + i));
            }
            sum[t] = fmaf(d, value, sum[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < mxfp4::kGroupedTileTokens; ++t) {
        if (t >= tile.count) break;
        const float v = sum_warp(sum[t]);
        if (!lane) y[static_cast<size_t>(tile.out_slot[t]) * rows + row] = v;
    }
}

inline void launch_project_grouped(Weight w, const mxfp4::GroupedTile* tiles, int n_tiles,
                                   const int8_t* q, const half* scales, float* y) {
    if (n_tiles <= 0) return;
    const dim3 grid((w.rows + 3) / 4, n_tiles);
    const dim3 block(32, 4);
    const size_t row_stride = w.stride / w.rows;
    switch (w.type) {
        case 10: project_grouped_kernel<10><<<grid, block>>>(tiles, w.cols, w.rows, row_stride, q, scales, y); break;
        case 16: project_grouped_kernel<16><<<grid, block>>>(tiles, w.cols, w.rows, row_stride, q, scales, y); break;
        case 17: project_grouped_kernel<17><<<grid, block>>>(tiles, w.cols, w.rows, row_stride, q, scales, y); break;
        case 18: project_grouped_kernel<18><<<grid, block>>>(tiles, w.cols, w.rows, row_stride, q, scales, y); break;
        case 39: mxfp4::project_mxfp4_grouped_kernel<<<grid, block>>>(tiles, w.cols, w.rows, row_stride, q, scales, y); break;
        default: throw std::invalid_argument("unsupported Nano grouped expert projection");
    }
}

// Startup PCIe H2D bandwidth measurement in GB/s using pinned host memory and CUDA/HIP events.
inline double measure_pcie_bandwidth_gbps(void* dst_dev, size_t max_dev_bytes, cudaStream_t stream) {
    const size_t probe_bytes = std::min<size_t>(max_dev_bytes, size_t(8) << 20);
    if (!dst_dev || probe_bytes < (size_t(1) << 20)) return 12.0;
    uint8_t* host_buf = nullptr;
    if (cudaMallocHost(&host_buf, probe_bytes) != cudaSuccess || !host_buf) return 12.0;
    std::memset(host_buf, 0x5A, probe_bytes);
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    double gbps = 12.0;
    if (cudaEventCreate(&ev_start) == cudaSuccess && cudaEventCreate(&ev_stop) == cudaSuccess) {
        // Warmup transfer.
        if (cudaMemcpyAsync(dst_dev, host_buf, probe_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            constexpr int kReps = 3;
            cudaEventRecord(ev_start, stream);
            for (int i = 0; i < kReps; ++i) {
                cudaMemcpyAsync(dst_dev, host_buf, probe_bytes, cudaMemcpyHostToDevice, stream);
            }
            cudaEventRecord(ev_stop, stream);
            if (cudaEventSynchronize(ev_stop) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess && ms > 1e-3f) {
                    const double total_gb = (static_cast<double>(probe_bytes) * kReps) / 1e9;
                    gbps = std::clamp(total_gb / (static_cast<double>(ms) * 1e-3), 0.5, 128.0);
                }
            }
        }
    }
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    cudaFreeHost(host_buf);
    return gbps;
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace nemo
