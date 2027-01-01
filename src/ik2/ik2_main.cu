// src/ik2/ik2_main.cu - tintero: Inkling 2 (thinkingmachines/Inkling-2-Small, 594B / ~17B active) on one or two
// GPUs, from an `inkling2` GGUF in llama.cpp PR #32187's layout (docs/INKLING2.md; unsloth/Inkling-2-Small-GGUF's
// files: NVFP4, IQ3_XXS / IQ4_XS and Q*_K experts).
//
//   * The dense weights (attention, router, head) decoded once to FP16 in VRAM (the router in F32); cuBLAS' FP16 GEMMs
//     with F32 sums.  The attention (relative bias, sinks, sliding window, L2 clips) fused: an mma.sync kernel, and a
//     wgmma one on Hopper (sm_90a); the KV cache in FP16 (IK2_KV=fp8: E4M3).
//   * The routed experts as the GGUF holds them, all in pinned host memory (~323 GiB for UD-Q4_K_XL), and a cache of
//     them in VRAM (--cache-gb, at most what the GPU has room for).  A prompt goes through layer by layer in passes of
//     up to 16384 tokens, so each pass streams every expert it misses once, the next layer's prefetched while this one
//     runs; a scan-resistant eviction keeps a pass from flushing the cache.  IK2_WARM fills the cache at load with the
//     experts tokens pick most (a profile written with IK2_POP_OUT).
//   * Decode a token at a time; with IK2_CPU=1 a missing expert is computed on the CPU (AVX-512) when that is sooner
//     than its copy.  Two GPUs (--gpus 2): IK2_EP=1 deals each layer's experts to both (expert parallel - each with its
//     own cache and PCIe link), else the layers are split between them.
//
//   tintero --model FIRST-SHARD.gguf --serve [--max-context 262144] [--cache-gb 60] [--gpus 1] [--threads 8]
//            [--eos a,b] [--lora attn-output-adapter.gguf]
//   tintero --model FIRST-SHARD.gguf --tokens 1,2,3|@FILE [--gen N] [--chunk 2048] [--dump DIR]
// --serve: Maya's engine protocol on stdin / stdout (serve/server.py's StrataEngine: INFO / READY, GEN, PP, T, DONE,
// STOP); --serve-ik2 the older @-line one.  --dump: each layer's output (blk.L.out) and the log-probabilities of every
// prompt position, F32 raw files ([T][C], [T][n_vocab]) - what tools/ik2_compare.py holds against ref/inkling2.py's
// seams.  Settings (IK2_*): docs/SETTINGS.md.
#include "ik2_engine_internal.cuh"
#include "ik2_batch_pool.hpp"
#include "ik2_coda_transcode.hpp"
#include "ik2_draft_weights.hpp"
#include "ik2_loop_q8.hpp"
#include "ik2_memory_plan.hpp"
#include "ik2_prefix_archive.hpp"
#include "ik2_prefix_points.hpp"
#include "ik2_slot_rows.hpp"
#include "../hip_wmma_probe.cuh"
#include "../persistent_prefix.hpp"
#include "../utf8_path.hpp"
#ifdef TINTERO_HAVE_MONGRELKV
#include "../mongrelkv.hpp"
#endif
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <list>
#ifdef TINTERO_QWEN4_CUDA
#include "../qwen4/protocol.hpp"
#endif
#ifdef TINTERO_NEMOCHONK
#include "../nemochonk/protocol.hpp"
#endif

namespace ik2::engine {

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "tintero: %s\n", m.c_str());
    std::exit(1);
}

static bool env_enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::atoi(value) != 0;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- the files

struct Shards {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::vector<std::string> paths;
    std::map<std::string, std::pair<int, const strata::TensorInfo*>> by_name;

    explicit Shards(const std::string& first) {
        std::vector<std::string> ps{first};
        const size_t at = first.find("-00001-of-");
        if (at != std::string::npos) {
            const int n = std::atoi(first.c_str() + at + 10);
            for (int i = 2; i <= n; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                std::string p = first;
                p.replace(at + 1, 5, num);
                ps.push_back(p);
            }
        }
        for (const auto& p : ps) {
            files.emplace_back(new strata::GgufFile(p));
            paths.push_back(p);
            for (const auto& t : files.back()->tensors()) by_name[t.name] = {(int) files.size() - 1, &t};
        }
    }
    const strata::TensorInfo* info(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    const uint8_t* data(const std::string& n) const {
        auto it = by_name.find(n);
        if (it == by_name.end()) die("no tensor " + n);
        return files[it->second.first]->tensor_data(*it->second.second);
    }
    uint64_t file_offset(const std::string& n) const {
        auto it = by_name.find(n);
        return files[it->second.first]->data_start() + it->second.second->offset;
    }
    int file_of(const std::string& n) const { return by_name.at(n).first; }
    const strata::MetaValue* get(const std::string& key) const { return files[0]->get(key); }

    struct FileSpan {
        int file_idx = -1;
        uint64_t begin = 0;
        uint64_t end = 0;
    };

    size_t release_spans(std::vector<FileSpan> spans) const {
        if (spans.empty()) return 0;
        std::sort(spans.begin(), spans.end(), [](const FileSpan& a, const FileSpan& b) {
            if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
            return a.begin < b.begin;
        });
        size_t released = 0;
        size_t i = 0;
        while (i < spans.size()) {
            const int fi = spans[i].file_idx;
            if (fi < 0 || static_cast<size_t>(fi) >= files.size() || !files[fi]) {
                ++i;
                continue;
            }
            const uint64_t gap_pad = files[fi]->alignment() > 0 ? (files[fi]->alignment() - 1) : 31;
            uint64_t cur_begin = spans[i].begin;
            uint64_t cur_end = spans[i].end;
            ++i;
            while (i < spans.size() && spans[i].file_idx == fi && spans[i].begin <= cur_end + gap_pad) {
                cur_end = std::max(cur_end, spans[i].end);
                ++i;
            }
            if (cur_end > cur_begin) {
                released += files[fi]->release_pages(cur_begin, static_cast<size_t>(cur_end - cur_begin));
            }
        }
        return released;
    }
};

size_t tensor_bytes(const strata::TensorInfo& t) {
    // (the blocks decoded here first: strata's block_geometry names NVFP4 but has no geometry for it)
    if (k::block_values((int) t.type)) return (size_t) (t.elements() / k::block_values((int) t.type)) * k::block_bytes((int) t.type);
    int e = 0, b = 0;
    if (!strata::block_geometry(t.type, e, b)) die(std::string("type ") + t.type_name() + " of " + t.name);
    return (size_t) (t.elements() / e) * b;
}

static size_t release_gguf_tensors(const Shards& S, const std::vector<std::string>& names) {
    std::vector<Shards::FileSpan> spans;
    spans.reserve(names.size());
    for (const auto& n : names) {
        const auto* ti = S.info(n);
        if (!ti) continue;
        const int fi = S.file_of(n);
        const uint64_t off = S.file_offset(n);
        const size_t nb = tensor_bytes(*ti);
        if (nb > 0) spans.push_back({fi, off, off + nb});
    }
    return S.release_spans(std::move(spans));
}

static size_t release_layer_dense_pages(const Shards& S, int layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::vector<Shards::FileSpan> spans;
    for (const auto& kv : S.by_name) {
        const std::string& name = kv.first;
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        if (name.find("_exps.weight") != std::string::npos) continue;
        const int fi = kv.second.first;
        const auto* ti = kv.second.second;
        const uint64_t off = S.files[fi]->data_start() + ti->offset;
        const size_t nb = tensor_bytes(*ti);
        if (nb > 0) spans.push_back({fi, off, off + nb});
    }
    return S.release_spans(std::move(spans));
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- the device helpers

cublasHandle_t g_blas;
cudaStream_t g_s;
cudaStream_t g_cs;          // the experts' copies of the token path, beside the compute stream
cudaEvent_t g_ev;
bool g_overlap = true;      // IK2_OVERLAP=0: the copies on the compute stream, before the experts
// The CPU lane (IK2_CPU=1: on): a missing NVFP4 expert computed in host memory by the pool while the others' blocks
// are copied; its own blocks follow on the copy stream without being waited for ("lazy"), so it is in VRAM next time.
ik2::cpu::Pool* g_pool = nullptr;
double g_t_cpu = 0.5e-3, g_t_up = 0.36e-3;   // seconds an expert: the pool's (measured as it runs), the link's
uint64_t g_n_cpu = 0, g_n_wait = 0;
bool g_cpu_lazy = true;   // IK2_CPU_LAZY=0: a CPU-computed expert is not copied in afterwards (the link carries less)
cudaEvent_t g_ring[kRing];                   // a lazy batch's end on the copy stream, by sequence number
uint64_t g_seq_next = 1, g_seq_done = 0;
// 3-tier host RAM + Direct-I/O disk expert store (active when host RAM budget < total expert bytes).
ik2::tier::HostExpertStore g_host_store;
cudaEvent_t g_host_fence_ev[kHostFenceRing] = {};
uint64_t g_host_fence_ev_seq[kHostFenceRing] = {};
uint64_t g_host_fence_seq = 1;

void wait_host_fence(uint64_t seq) {
    if (seq == 0) return;
    const int slot = (int)(seq % kHostFenceRing);
    if (g_host_fence_ev_seq[slot] == seq && g_host_fence_ev[slot]) {
        CU(cudaEventSynchronize(g_host_fence_ev[slot]));
        g_host_fence_ev_seq[slot] = 0;
    }
}
void lazy_poll() {
    while (g_seq_done + 1 < g_seq_next && cudaEventQuery(g_ring[(g_seq_done + 1) % kRing]) == cudaSuccess) ++g_seq_done;
}

// IK2_PROF=1: the stream waited for at each phase's end, its time added to the phase (slower, but where it goes)
bool g_prof = false;
bool g_mv = true;   // IK2_MV=0: a few tokens' experts through the FP16 GEMMs too
// How often each expert is picked by a token (prefill and decode), [n_layer * E]: IK2_POP_OUT=FILE writes it at
// the end (int32 n_layer, int32 E, then uint64 counts); IK2_WARM=FILE fills the expert cache with the most picked
// experts at load, so the first requests do not start from an empty cache.
std::vector<uint64_t> g_pop;
int g_pop_E = 0;
std::filesystem::path g_profile_out;
// Resident graphs accumulate session deltas without a host read at each visit.
unsigned long long* g_pop_device = nullptr;
unsigned long long* device_counts(int layer) {
    return g_pop_device ? g_pop_device + size_t(layer) * g_pop_E : nullptr;
}
bool host_profile() { return !g_pop.empty() && !g_pop_device; }
void add_picks(size_t index, uint64_t picks) {
    auto& count = g_pop[index];
    while (picks > UINT64_MAX - count) {
        picks -= UINT64_MAX - count;
        count = UINT64_MAX;
        for (auto& value : g_pop) value >>= 1;
    }
    count += picks;
}
void pop_count(int l, const int* top, int S) {
    if (g_pop.empty()) return;
    for (int i = 0; i < S; ++i) add_picks(size_t(l) * g_pop_E + top[i], 1);
}
void pop_dump() {
    if (g_pop_device) {
        std::vector<unsigned long long> delta(g_pop.size());
        CU(cudaMemcpy(delta.data(), g_pop_device, delta.size() * sizeof(delta[0]), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < delta.size(); ++i) add_picks(i, delta[i]);
    }
    ik2::usage::write(g_profile_out, g_pop_E, g_pop);
}
int g_pop_E_ep = 0;
// IK2_EP=1 with --gpus 2: expert parallel. Every layer's attention and dense weights (and the KV cache) on GPU 0;
// expert e of every layer belongs to GPU e & 1, each GPU with its own cache over all layers and its own PCIe link.
// In decode a layer's picks go to their GPUs at once, both links copying the misses side by side.
bool g_ep = false;
cudaEvent_t g_ep_x, g_ep_cp[2], g_ep_done;
// IK2_TP=1 with --gpus 2: the experts tensor-parallel instead. GPU d holds half of every expert: rows [d F/2, ..) of
// gate and up and rows [d C/2, ..) of down, so every miss is half on each link. A layer: each GPU its half of h
// (gate/up/SwiGLU), the halves swapped (P2P), each GPU its half of the output rows (down), concatenated on GPU 0.
// Attention, dense weights and the KV cache on GPU 0 as with IK2_EP.
bool g_tp = false;
cudaEvent_t g_tp_h[2];
int g_tp_F = 0, g_tp_C = 0;
// which GPU an expert belongs to, [n_layer * E]: IK2_EP_SPLIT = GPU 1's share of the picks (0.5; GPU 0 also holds the
// attention, the dense weights and the KV cache). With IK2_WARM's profile each layer's experts are dealt by how often
// they are picked, so the two GPUs' shares come out as asked; without it by a hash of the expert.
std::vector<uint8_t> g_ep_own;
bool g_flash = true;   // IK2_FLASH=0: the prefill's attention (FP16 KV) through the logits in memory and cuBLAS, not fused
int g_n_sm = 0;
bool g_group = true;   // IK2_GROUP=0: 2 .. 8 tokens' experts a slot at a time, their attention a head at a time
bool g_group_exp = true, g_group_attn = true;   // (IK2_GROUP=1: the experts grouped only, 2: the attention only)
FILE* g_trace = nullptr;   // IK2_TRACE=FILE: each layer's picks, records of int32 (layer, T, K, T x K experts)

Prof g_pf;
size_t device_allocated = 0;  // Single-GPU allocations charged against an explicit VRAM budget.
// Captured graphs point at the active cache. Exchange its live rows with another
// slot between requests, leaving every recorded device address valid.
struct SlotStorage {
    using Region = SlotRegion;
    std::unique_ptr<PackedSlots> packed;
    std::vector<Region> regions;
    std::vector<uint8_t*> parked;   // host_park: slot i's pinned slab, locked when that slot is first parked
    std::vector<uint8_t> valid;     // host_park: parked[i] holds slot i's rows (0: nothing kept for that slot)
    uint8_t* scratch = nullptr;
    static constexpr size_t tile = 4 << 20;
    bool host_park = false;   // IK2_SLOT_PARK_MIB: the parked caches live in pinned host RAM, not in VRAM
    size_t per_cache = 0;     // bytes one slot's cache takes
    size_t budget = 0;        // pinned host bytes we may lock
    size_t pinned = 0;        // locked so far
    bool said_full = false;

    void add(void* ptr, size_t rows, size_t stride, size_t page = 1) {
        regions.push_back({static_cast<uint8_t*>(ptr), (rows + page - 1) / page * page, stride, page});
    }
    // A slot's pinned slab, locked the first time that slot is parked.  This has to be lazy: a 262,144-token
    // cache is 4.5 GiB, so the 32 slots a server wants for its conversations are 142 GiB - more than a machine
    // with two of these instances has.  nullptr = this slot's cache does not fit what IK2_SLOT_PARK_MIB allows:
    // it is dropped, and that conversation starts over when the engine selects it again.
    uint8_t* slab(int slot) {
        if (parked[slot]) return parked[slot];
        if (per_cache > budget - pinned) {
            if (!said_full) {
                said_full = true;
                std::fprintf(stderr,
                             "conversation slots: IK2_SLOT_PARK_MIB reached (%.1f of %zu MiB pinned): the caches that "
                             "do not fit are dropped and their conversations start over when selected again\n",
                             pinned / 1048576., budget >> 20);
            }
            return nullptr;
        }
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&parked[slot]), per_cache, cudaHostAllocPortable);
        if (err != cudaSuccess) {
            parked[slot] = nullptr;
            (void) cudaGetLastError();
            if (!said_full) {
                said_full = true;
                std::fprintf(stderr,
                             "conversation slots: pinned host allocation failed (%.1f of %zu MiB pinned, %s): the "
                             "caches that do not fit are dropped and their conversations start over when selected again\n",
                             pinned / 1048576., budget >> 20, cudaGetErrorString(err));
            }
            return nullptr;
        }
        pinned += per_cache;
        return parked[slot];
    }
    bool kept(int slot) const { return packed ? packed->kept(slot) : !host_park || valid[slot] != 0; }
    void discard(int slot) {
        if (packed) packed->discard(slot);
        else if (host_park) valid[slot] = 0;
    }
    static void download(uint8_t* dst, const uint8_t* src, size_t n) {
        CU(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, g_s));
    }
    static void upload(uint8_t* dst, const uint8_t* src, size_t n) {
        CU(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, g_s));
    }
    static void sync() { CU(cudaStreamSynchronize(g_s)); }

    void allocate(int slots, size_t park_mib, size_t disk_mib) {
        if (disk_mib) {
            packed = std::make_unique<PackedSlots>(regions, slots, park_mib << 20, disk_mib << 20,
                                                   tintero::prefix_directory(), env_enabled("IK2_SLOT_TRACE"));
            return;
        }
        size_t bytes = 0;
        for (const Region& r : regions) bytes += r.rows * r.stride;
        per_cache = bytes;
        budget = park_mib * size_t{1048576};
        parked.assign(slots, nullptr);
        valid.assign(slots, 0);
        // VRAM parking needs slots - 1 spare caches: the active slot's live copy already sits in VRAM. Pinned host
        // parking keeps every slot's cache in host RAM, the active one included (its slab is where exchange() and
        // preserve() stage the live rows), locked as the slots are used.
        host_park = park_mib > 0 && budget >= bytes;
        if (park_mib > 0 && !host_park && slots > 1)
            die("conversation slot park: one cache is " + std::to_string((bytes >> 20) + 1) +
                " MiB, IK2_SLOT_PARK_MIB is " + std::to_string(park_mib));
        if (host_park) {
            slab(0);
            std::fprintf(stderr,
                         "conversation slots: %d, %.1f MiB per cache, up to %.1f GiB pinned host RAM (locked as "
                         "slots are parked)\n",
                         slots, bytes / 1048576., budget / 1073741824.);
        } else {
            for (int i = 1; i < slots; ++i) parked[i] = dalloc<uint8_t>(bytes);
            scratch = dalloc<uint8_t>(tile);
            std::fprintf(stderr, "conversation slots: %d, %.1f MiB per cache, %.1f MiB for exchanges\n",
                         slots, bytes / 1048576., tile / 1048576.);
        }
    }
    bool exchange(int from, int to, size_t outgoing, size_t incoming) {
        if (packed) {
            auto zero = [](uint8_t* dst, size_t n) { CU(cudaMemsetAsync(dst, 0, n, g_s)); };
            return packed->exchange(from, to, outgoing, incoming, download, upload, zero, sync);
        }
        if (host_park) {
            // The active slot's live rows go out to its own pinned slab over PCIe and the incoming slot's come back
            // the same way.  No swap: parked[i] is slot i's rows throughout (the VRAM path reaches that invariant by
            // moving its slots - 1 slabs).
            uint8_t* stored = parked[to];
            if (!valid[to]) incoming = 0;      // (dropped for want of budget: nothing to bring back)
            uint8_t* saved = slab(from);
            if (!saved) outgoing = 0;          // (no room to keep this one: its conversation starts over)
            size_t off = 0;
            for (const Region& r : regions) {
                const size_t a = r.bytes(outgoing), b = r.bytes(incoming);
                if (a) CU(cudaMemcpyAsync(saved + off, r.active, a, cudaMemcpyDeviceToHost, g_s));
                if (b) CU(cudaMemcpyAsync(r.active, stored + off, b, cudaMemcpyHostToDevice, g_s));
                if (!incoming && r.rows == 1) CU(cudaMemsetAsync(r.active, 0, r.stride, g_s));
                off += r.rows * r.stride;
            }
            CU(cudaStreamSynchronize(g_s));
            valid[from] = saved ? 1 : 0;
            return incoming != 0;
        }
        uint8_t* stored = parked[to];
        auto copy = [](uint8_t* dst, const uint8_t* src, size_t n) {
            CU(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, g_s));
        };
        for (const Region& r : regions) {
            const size_t a = r.bytes(outgoing), b = r.bytes(incoming), both = std::min(a, b);
            for (size_t i = 0; i < both; i += tile) {
                const size_t n = std::min(tile, both - i);
                copy(scratch, r.active + i, n);
                copy(r.active + i, stored + i, n);
                copy(stored + i, scratch, n);
            }
            if (a > b) copy(stored + b, r.active + b, a - b);
            if (b > a) copy(r.active + a, stored + a, b - a);
            // A fresh conversation has zero convolution history. KV rows are written before use.
            if (!incoming && r.rows == 1) CU(cudaMemsetAsync(r.active, 0, r.stride, g_s));
            stored += r.rows * r.stride;
        }
        CU(cudaStreamSynchronize(g_s));
        std::swap(parked[from], parked[to]);
        return incoming != 0;
    }
    // Fork the active history in place. The victim's backing allocation now holds the original.
    void preserve(int from, int to, size_t length) {
        if (packed) {
            packed->discard(to);
            packed->save(from, length, download, sync);
            return;
        }
        // The rows go to the fork's new home: on the host path the slab of the slot that gives up the active cache
        // (from) - it is the one that becomes parked - and on the VRAM path parked[to], which the swap below then
        // moves onto from's index. (The receiving slot's own slab turns stale; its next park overwrites it.)
        uint8_t* dst = host_park ? slab(from) : parked[to];
        if (!dst) {
            valid[from] = 0;
            return;
        }
        for (const Region& r : regions) {
            const size_t n = r.bytes(length);
            if (n) CU(cudaMemcpyAsync(dst, r.active, n, host_park ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, g_s));
            dst += r.rows * r.stride;
        }
        CU(cudaStreamSynchronize(g_s));
        if (host_park) valid[from] = 1;
        else std::swap(parked[from], parked[to]);
    }
};

// Y [T][N] (ldy) = X [T][K] FP16 . W [N][K]^T FP16, F32 sums
void gemm16(const uint16_t* W, int N, int Kd, const uint16_t* X, int T, float* Y, int ldy, float beta) {
#ifdef STRATA_USE_HIP
    static const bool wmma = getenv("IK2_DENSE_WMMA") && atoi(getenv("IK2_DENSE_WMMA"));
    if (wmma && beta == 0.f && T >= 32 && N >= 128 && Kd % 32 == 0) {
        k::rdna3_dense_gemm(W, N, Kd, X, T, Y, ldy, g_s);
        return;
    }
#endif
    const float one = 1.0f;
    CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, Kd, &one, W, CUDA_R_16F, Kd, X, CUDA_R_16F, Kd, &beta, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

uint8_t* g_stage = nullptr;   // a raw tensor on its way to its FP16 decode
size_t g_stage_bytes = 0;

bool g_dense_q8 = false;
// The KV cache in FP16 (IK2_KV=fp8: E4M3, half the bytes).  Against ref/inkling2.py over 48 tokens FP16 kept every
// top-1 token (KL mean 8.5e-4) and FP8 changed 5 (KL 8.3e-3): Inkling's router is full of near-ties, so FP8's 1.5% in
// layer 0's attention output already moves 7 of 48 tokens' experts.  The full layers' cache is 32 KB a token in FP16.
#ifdef STRATA_USE_HIP
bool fused_router(int experts, int picks, int rows) {
    static const bool enabled = getenv("IK2_FUSED_ROUTER") && atoi(getenv("IK2_FUSED_ROUTER"));
    // One workgroup per row under-utilizes wide RDNA3 GPUs on single-token decode.
    return enabled && experts == 128 && picks == 8 && rows >= 16 && rows <= 64;
}
#endif
KVPrecision g_kv_precision = KVPrecision::f16;
bool packed_cache(bool sliding) {
    return g_kv_precision == KVPrecision::fp4 || (!sliding && g_kv_precision == KVPrecision::fp4_global);
}
bool byte_cache(bool sliding) {
    return g_kv_precision == KVPrecision::fp4 || g_kv_precision == KVPrecision::fp4_global || g_kv_precision == KVPrecision::fp8 ||
           (!sliding && g_kv_precision == KVPrecision::fp8_global);
}
size_t kv_row_bytes(size_t elements, bool sliding) {
    if (packed_cache(sliding))
        return elements / 32 * sizeof(k::Fp4KvBlock);
    return elements * (byte_cache(sliding) ? 1 : sizeof(uint16_t));
}
const char* kv_format_name() {
    switch (g_kv_precision) {
        case KVPrecision::f16: return "f16";
        case KVPrecision::fp8: return "fp8";
        case KVPrecision::fp4: return "fp4";
        case KVPrecision::fp4_global: return "fp4-global";
        case KVPrecision::fp8_global: return "fp8-global";
    }
    std::abort();
}
bool g_kv_managed = false;
bool g_managed_experts = false;
size_t g_kv_room = 0;

std::vector<PrefillTail> prefill_tails;
size_t parked_bytes = 0;
bool tails_parked = false;

void place_tails(bool host) {
    if (prefill_tails.empty() || tails_parked == host) return;
    CU(cudaStreamSynchronize(g_s));
    for (auto tail : prefill_tails)
        CU(cudaMemPrefetchAsync(tail.begin, tail.bytes, host ? cudaCpuDeviceId : 0, g_s));
    CU(cudaStreamSynchronize(g_s));
    tails_parked = host;
    std::fprintf(stderr, "scratch tails: %.3f GiB moved to %s\n", double(parked_bytes) / (1ULL << 30),
                 host ? "host" : "GPU");
}
template <class T> T* kv_alloc(size_t n, bool sliding) {
    if (sliding || !g_kv_managed) return dalloc<T>(n);
    T* ptr = nullptr;
    CU(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}
// Q8_0 blocks (2 bytes of FP16 scale, 32 int8 values) taken apart into m.q8 / m.q8d on the device; false if the
// matrix cannot be kept so (another type, or K not a multiple of 128)
bool upload_planar(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values) {
    if (m.type != k::kQ8_0 || m.K % 128) return false;
    size_t n = 0;
    for (size_t v : part_values) n += v;
    std::vector<int8_t> q(n);
    std::vector<uint16_t> d(n / 32);
    size_t b = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const uint8_t* p = parts[i];
        for (size_t j = 0; j < part_values[i] / 32; ++j, ++b, p += 34) {
            std::memcpy(&d[b], p, 2);
            std::memcpy(&q[b * 32], p + 2, 32);
        }
    }
    m.q8 = dalloc<int8_t>(n);
    m.q8d = dalloc<uint16_t>(n / 32);
    CU(cudaMemcpy(m.q8, q.data(), n, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(m.q8d, d.data(), n / 32 * 2, cudaMemcpyHostToDevice));
    return true;
}

Mat load_mat(const Shards& S, const std::string& n, int N, int Kd) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != (uint64_t) N * Kd) die(n + ": " + std::to_string(t->elements()) + " values");
    if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
        die(n + ": type " + t->type_name() + " not read here");
    Mat m;
    m.type = (int) t->type, m.N = N, m.K = Kd;
    const size_t nb = tensor_bytes(*t);
    if (g_dense_q8) {
        if (upload_planar(m, {S.data(n)}, {(size_t) N * Kd})) return m;
        m.raw = dalloc<uint8_t>(nb);
        CU(cudaMemcpy(m.raw, S.data(n), nb, cudaMemcpyHostToDevice));
        return m;
    }
    if (nb > g_stage_bytes) {
        if (g_stage) CU(cudaFree(g_stage));
        g_stage_bytes = nb;
        CU(cudaMalloc(&g_stage, nb));
    }
    CU(cudaMemcpy(g_stage, S.data(n), nb, cudaMemcpyHostToDevice));
    m.f16 = dalloc<uint16_t>((size_t) N * Kd);
    k::decode_f16(m.type, g_stage, (size_t) N * Kd, m.f16, g_s);
    CU(cudaStreamSynchronize(g_s));
    return m;
}

// out [tokens][out_ld] += scale * B (A x), x [tokens][in]: the adapter's two GEMMs, added to the
// projection's own output, which the caller has just written.
static void add_lora_delta(const LoraRef& p, const float* x, int tokens, float* low, float* out, int out_ld) {
    if (!p.rank) return;   // (a layer without this target: no launch, and the resident path's graph is unchanged)
    const float one = 1, zero = 0;
    CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, p.rank, tokens, p.in,
                   &one, p.a, p.in, x, p.in, &zero, low, p.rank));
    CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, p.out, tokens, p.rank,
                   &p.scale, p.b, p.rank, low, p.rank, &one, out, out_ld));
}

// A call site's deltas in argument order: at a rank of 8 the two dots are a few thousand multiplies a group, so
// the launch of a GEMM pair (five groups a visit, and their sync) cost far more than the arithmetic did.
// Across stacked adapters, layer idx runs sequentially on g_s so two adapters targeting the same output never race;
// within one slice idx, every job writes a distinct target slice and jobs sharing (rank, half) batch in one launch.
void add_lora_deltas(std::initializer_list<LoraDelta> list, int tokens, float* low) {
    size_t max_depth = 0;
    for (const LoraDelta& d : list)
        if (d.p && d.p->size() > max_depth) max_depth = d.p->size();
    if (!max_depth) return;
    struct Entry {
        const LoraRef* ref;
        const float* x;
        float* out;
        int out_ld;
    };
    Entry items[k::LoraRows::kMax];
    for (size_t idx = 0; idx < max_depth; ++idx) {
        int n = 0;
        for (const LoraDelta& d : list) {
            if (!d.p || idx >= d.p->size()) continue;
            const LoraRef& ref = (*d.p)[idx];
            if (!ref.rank || ref.scale == 0.0f) continue;
            if (n < k::LoraRows::kMax) {
                items[n++] = {&ref, d.x, d.out, d.out_ld};
            } else if (!ref.half && ref.rank > 8) {
                add_lora_delta(ref, d.x, tokens, low, d.out, d.out_ld);
            } else {
                k::LoraRows single;
                single.half = ref.half;
                single.job[single.n++] = {ref.a, ref.b, d.x, d.out, ref.scale, ref.in, ref.out, d.out_ld};
                k::lora_rows(single, ref.rank, tokens, g_s);
            }
        }
        bool done[k::LoraRows::kMax] = {};
        for (int i = 0; i < n; ++i) {
            if (done[i]) continue;
            const Entry& ei = items[i];
            if (!ei.ref->half && ei.ref->rank > 8) {
                add_lora_delta(*ei.ref, ei.x, tokens, low, ei.out, ei.out_ld);
                done[i] = true;
                continue;
            }
            k::LoraRows rows;
            rows.half = ei.ref->half;
            const int rank = ei.ref->rank;
            for (int j = i; j < n; ++j) {
                if (done[j]) continue;
                const Entry& ej = items[j];
                if (ej.ref->rank == rank && ej.ref->half == rows.half) {
                    rows.job[rows.n++] = {ej.ref->a, ej.ref->b, ej.x, ej.out, ej.ref->scale, ej.ref->in, ej.ref->out, ej.out_ld};
                    done[j] = true;
                }
            }
            k::lora_rows(rows, rank, tokens, g_s);
        }
    }
}

void add_expert_lora(const Layer& layer, bool down, const float* x, const int* tok, const int* eid, int e0,
                     int rows, const int* orow, int b0, int out_dim, float* out, int out_ld) {
    const auto& stack = down ? layer.lora.down : layer.lora.gate_up;
    const float* sc_lo = down ? layer.tab_sc[2] : layer.tab_sc[0];
    const float* sc_hi = down ? nullptr : layer.tab_sc[1];
    for (const k::ExpertLora& p : stack)
        k::lora_expert_rows(x, tok, eid, e0, rows, orow, p, b0, out_dim, out, out_ld, g_s, sc_lo, sc_hi);
}
void add_expert_lora_h16(const Layer& layer, bool down, const uint16_t* x, const int* tok, const int* eid, int e0,
                         int rows, const int* orow, int b0, int out_dim, float* out, int out_ld) {
    const auto& stack = down ? layer.lora.down : layer.lora.gate_up;
    const float* sc_lo = down ? layer.tab_sc[2] : layer.tab_sc[0];
    const float* sc_hi = down ? nullptr : layer.tab_sc[1];
    for (const k::ExpertLora& p : stack)
        k::lora_expert_rows_h16(x, tok, eid, e0, rows, orow, p, b0, out_dim, out, out_ld, g_s, sc_lo, sc_hi);
}

struct SegPack {
    float* dst[6];
    int off[7];
    int n;
};
// (float4 a thread when every width is a multiple of 4 - the segments' lookup unrolled, so the parameters stay in
// the constant bank instead of being copied to local memory for a dynamic index)
__global__ void unpack_segments4_kernel(const float4* __restrict__ src, int T, SegPack p) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int stride4 = p.off[p.n] >> 2;
    if (c4 >= stride4 || t >= T) return;
    const float4 v = src[(size_t) t * stride4 + c4];
    const int col = c4 << 2;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            *(float4*) (p.dst[s] + (size_t) t * w + (col - p.off[s])) = v;
        }
    }
}
__global__ void unpack_segments_kernel(const float* __restrict__ src, int T, SegPack p) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int stride = p.off[p.n];
    if (col >= stride || t >= T) return;
    const float v = src[(size_t) t * stride + col];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            p.dst[s][(size_t) t * w + (col - p.off[s])] = v;
        }
    }
}
void unpack_segments(const float* src, int T, const std::initializer_list<std::pair<float*, int>>& segs, cudaStream_t s) {
    SegPack p{};
    p.n = (int) segs.size();
    int off = 0, idx = 0;
    bool vec = ((uintptr_t) src & 15) == 0;
    p.off[0] = 0;
    for (const auto& sg : segs) {
        p.dst[idx] = sg.first;
        vec = vec && (sg.second & 3) == 0 && ((uintptr_t) sg.first & 15) == 0;
        off += sg.second;
        p.off[++idx] = off;
    }
    if (vec) {
        const dim3 grid((unsigned) ((off / 4 + 255) / 256), (unsigned) T);
        unpack_segments4_kernel<<<grid, 256, 0, s>>>((const float4*) src, T, p);
    } else {
        const dim3 grid((unsigned) ((off + 255) / 256), (unsigned) T);
        unpack_segments_kernel<<<grid, 256, 0, s>>>(src, T, p);
    }
}

struct MatPart {
    std::string name;
    int N = 0;
    std::vector<float> f32;
};

void ensure_stage(size_t nb) {
    if (nb > g_stage_bytes) {
        if (g_stage) CU(cudaFree(g_stage));
        g_stage_bytes = nb;
        CU(cudaMalloc(&g_stage, nb));
    }
}

Mat load_fused_f16(const Shards& S, const std::vector<MatPart>& parts, int Kd) {
    int N_tot = 0;
    for (const auto& pt : parts) N_tot += pt.N;
    Mat m;
    m.N = N_tot;
    m.K = Kd;
    m.f16 = dalloc<uint16_t>((size_t) N_tot * Kd);
    int row = 0;
    for (const auto& pt : parts) {
        if (pt.f32.empty()) {
            const auto* t = S.info(pt.name);
            if (!t) die("no tensor " + pt.name);
            if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
            if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
                die(pt.name + ": type " + t->type_name() + " not read here");
            const size_t nb = tensor_bytes(*t);
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, S.data(pt.name), nb, cudaMemcpyHostToDevice));
            k::decode_f16((int) t->type, g_stage, (size_t) pt.N * Kd, m.f16 + (size_t) row * Kd, g_s);
        } else {
            const size_t nb = pt.f32.size() * 4;
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, pt.f32.data(), nb, cudaMemcpyHostToDevice));
            k::to_f16((const float*) g_stage, pt.f32.size(), m.f16 + (size_t) row * Kd, g_s);
        }
        row += pt.N;
    }
    CU(cudaStreamSynchronize(g_s));
    return m;
}

bool try_load_fused_raw(const Shards& S, const std::vector<MatPart>& parts, int Kd, Mat& out) {
    int ty = -1, N_tot = 0;
    size_t nb_tot = 0;
    for (const auto& pt : parts) {
        if (!pt.f32.empty()) return false;
        const auto* t = S.info(pt.name);
        if (!t) die("no tensor " + pt.name);
        if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
        if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
            die(pt.name + ": type " + t->type_name() + " not read here");
        if (ty < 0) ty = (int) t->type;
        else if (ty != (int) t->type) return false;
        N_tot += pt.N;
        nb_tot += tensor_bytes(*t);
    }
    out = Mat{};
    out.type = ty;
    out.N = N_tot;
    out.K = Kd;
    {
        std::vector<const uint8_t*> ps;
        std::vector<size_t> vs;
        for (const auto& pt : parts) ps.push_back(S.data(pt.name)), vs.push_back((size_t) pt.N * Kd);
        if (upload_planar(out, ps, vs)) return true;
    }
    out.raw = dalloc<uint8_t>(nb_tot);
    size_t off = 0;
    for (const auto& pt : parts) {
        const size_t nb = tensor_bytes(*S.info(pt.name));
        CU(cudaMemcpy(out.raw + off, S.data(pt.name), nb, cudaMemcpyHostToDevice));
        off += nb;
    }
    return true;
}

// one token's product over a dense matrix kept as the GGUF's blocks, or planar
void mv1(const Mat& m, const float* x, float* y) {
#ifndef STRATA_USE_HIP
    if (!m.q8 && !m.raw && !m.f16 && g_head_bitplane.owns_q8_planes()) {
        g_head_bitplane.mv_exact_f32(x, y, g_s);
        return;
    }
#endif
    if (m.q8) k::mv_q8p(m.q8, m.q8d, m.N, m.K, x, y, g_s);
    else k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
}
// ... with up to two short convs on its rows: the planar Q8 product has them as its epilogue (a launch less each;
// those rows of y are then not written), any other matrix gets the product and then the convs
void mv1c(const Mat& m, const float* x, float* y, const k::MvConv& c0, const k::MvConv& c1) {
    if (m.q8) {
        k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, x, y, c0, c1, g_s);
        return;
    }
    k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
    for (const k::MvConv* cv : {&c0, &c1})
        if (cv->n) k::conv4_res(y + cv->r0, cv->hist, cv->w, cv->dyn, cv->heads, 1, cv->n, cv->res, cv->y, g_s);
}

bool g_rec = false;
bool allow_short_batch_products() {
    static const bool verify_only = getenv("IK2_VERIFY_ONLY") && atoi(getenv("IK2_VERIFY_ONLY"));
    return !verify_only || g_rec;
}
uint16_t* g_w16 = nullptr;   // a matrix's FP16 decode for the prompt path's GEMMs (the largest of a layer's)
size_t g_w16_n = 0;          // values it holds
// Y [T][N] = X [T][K] . W^T: one token straight over the blocks (x32), more through an FP16 decode and a GEMM (x16).
// A matrix larger than the decode buffer (the head: its few rows of logits) goes a token at a time over its blocks.
void matmul(const Mat& m, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
#ifndef STRATA_USE_HIP
    if (!m.q8 && !m.raw && !m.f16 && g_head_bitplane.owns_q8_planes()) {
        if (T >= 4 && g_w16_n >= (size_t)m.K) {
            const int rows = (int)(g_w16_n / m.K);
            for (int r = 0; r < m.N; r += rows) {
                const int n = std::min(rows, m.N - r);
                g_head_bitplane.decode_rows_f16(r, n, g_w16, g_s);
                gemm16(g_w16, n, m.K, x16, T, Y + r, ldy);
            }
            return;
        }
        for (int t = 0; t < T; ++t) g_head_bitplane.mv_exact_f32(x32 + (size_t)t * m.K, Y + (size_t)t * ldy, g_s);
        return;
    }
#endif
#ifdef STRATA_USE_HIP
    static const bool planar = getenv("IK2_DENSE_WMMA") && atoi(getenv("IK2_DENSE_WMMA"));
    static const bool selective = getenv("IK2_PREFILL_DENSE") && atoi(getenv("IK2_PREFILL_DENSE")) == 2;
    if (planar && m.q8 && T >= 32 && m.N >= 128 && m.K % 32 == 0 && (!m.f16 || (selective && T < 512))) {
        k::rdna3_planar_gemm(m.q8, m.q8d, m.N, m.K, x16, T, Y, ldy, g_s);
        return;
    }
#endif
    if (m.f16 && (!m.q8 || T > 1)) {
        gemm16(m.f16, m.N, m.K, x16, T, Y, ldy);
        return;
    }
    static const bool use_q8_tile = getenv("IK2_Q8_TILE") && atoi(getenv("IK2_Q8_TILE"));
    if (use_q8_tile && allow_short_batch_products() && m.q8 && T >= 2 && T <= 16 && m.K % 32 == 0) {
        k::q8_tile(m.q8, m.q8d, m.N, m.K, x16, T, Y, ldy, g_s);
        return;
    }
    if (m.q8 && T >= 4 && (size_t)m.N * m.K > g_w16_n && g_w16_n >= (size_t)m.K) {
        const int rows = (int)(g_w16_n / m.K);
        for (int r = 0; r < m.N; r += rows) {
            const int n = std::min(rows, m.N - r);
            k::decode_q8p_f16(m.q8 + (size_t)r * m.K, m.q8d + (size_t)r * (m.K / 32), (size_t)n * m.K, g_w16, g_s);
            gemm16(g_w16, n, m.K, x16, T, Y + r, ldy);
        }
        return;
    }
    if (m.K <= 8192 && (T == 1 || (size_t) m.N * m.K > g_w16_n)) {
        for (int t = 0; t < T; ++t) mv1(m, x32 + (size_t) t * m.K, Y + (size_t) t * ldy);
        return;
    }
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, g_w16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, g_w16, g_s);
    gemm16(g_w16, m.N, m.K, x16, T, Y, ldy);
}

std::vector<float> host_f32(const Shards& S, const std::string& n, size_t expect) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != expect) die(n + ": " + std::to_string(t->elements()) + " values, expected " + std::to_string(expect));
    std::vector<float> v(expect);
    const uint8_t* p = S.data(n);
    if (t->type == 0) {
        std::memcpy(v.data(), p, expect * 4);
    } else if (t->type == 30) {
        for (size_t i = 0; i < expect; ++i) v[i] = bf16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
    } else if (k::block_values((int) t->type)) {
        k::decode_host((int) t->type, p, expect, v.data());
    } else {
        die(n + ": type " + t->type_name());
    }
    return v;
}
float* dev_f32(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
uint16_t* dev_f16(const std::vector<float>& v) {
    const size_t nb = v.size() * 4;
    ensure_stage(nb);
    CU(cudaMemcpy(g_stage, v.data(), nb, cudaMemcpyHostToDevice));
    uint16_t* p = dalloc<uint16_t>(v.size());
    k::to_f16((const float*) g_stage, v.size(), p, g_s);
    CU(cudaStreamSynchronize(g_s));
    return p;
}
// The GGUF can store expanded BF16 in nominal F32 tensors. Only build the
// compact decode copy when every discarded bit is zero.
uint16_t* exact_bf16(const std::vector<float>& values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t word;
        std::memcpy(&word, &values[i], sizeof(word));
        if (word & 0xffffu) return nullptr;
        bits[i] = word >> 16;
    }
    uint16_t* device = dalloc<uint16_t>(bits.size());
    CU(cudaMemcpy(device, bits.data(), bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return device;
}

uint8_t* dev_q8_row(const std::vector<float>& values, int rows, int cols) {
    const auto q8 = ik2::loop_q8::quantize_f32_to_q8_row(values, rows, cols);
    uint8_t* device = dalloc<uint8_t>(q8.size());
    CU(cudaMemcpy(device, q8.data(), q8.size(), cudaMemcpyHostToDevice));
    return device;
}

float* load_f32(const Shards& S, const std::string& n, size_t expect) { return dev_f32(host_f32(S, n, expect)); }
uint16_t* load_f16(const Shards& S, const std::string& n, size_t expect) { return dev_f16(host_f32(S, n, expect)); }

// ---- loading the experts into pinned host memory: pread from the files, several at once

struct Pinned {
    struct Block {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool mapped = false;
        bool registered = false;
        uint8_t* device = nullptr;
    };
    std::vector<Block> blocks;
    ~Pinned() { release(); }

    void release() {
        for (const auto& b : blocks) {
            if (b.mapped) {
                if (b.registered) CU(cudaHostUnregister(b.ptr));
#ifndef _WIN32
                ::munmap(b.ptr, b.bytes);
#endif
            } else if (b.ptr) {
                CU(cudaFreeHost(b.ptr));
            }
        }
        blocks.clear();
    }
};

void read_into_strided(const std::string& path, uint64_t off, int n_exp, size_t exp_bytes, size_t dst_stride,
                       uint8_t* dst) {
#ifdef _WIN32
    ik2::tier::DirectFile df;
    df.open(path, !(getenv("IK2_DIRECT_IO") && !std::atoi(getenv("IK2_DIRECT_IO"))));
    for (int e = 0; e < n_exp; ++e)
        df.pread_exact(off + (uint64_t)e * exp_bytes, exp_bytes, dst + (size_t)e * dst_stride);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    uint64_t advised_off = off;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const ssize_t r = ::pread(fd, ep + done, std::min(chunk, exp_bytes - done), (off_t) (eoff + done));
            if (r <= 0) die("read failed: " + path);
            done += (size_t) r;
        }
        const uint64_t cur_end = eoff + exp_bytes;
        if (cur_end - advised_off >= chunk) {
            ::posix_fadvise(fd, (off_t) advised_off, (off_t) (cur_end - advised_off), POSIX_FADV_DONTNEED);
            advised_off = cur_end;
        }
    }
    const uint64_t total_end = off + (uint64_t) n_exp * exp_bytes;
    if (total_end > advised_off) {
        ::posix_fadvise(fd, (off_t) advised_off, (off_t) (total_end - advised_off), POSIX_FADV_DONTNEED);
    }
    ::close(fd);
#endif
}

void read_and_transcode_strided(const std::string& path, uint64_t off, int n_exp, size_t raw_exp_bytes,
                                size_t dst_stride, uint8_t* dst, Layer& Ly, const std::vector<int>& roles, int C,
                                int F) {
    const size_t nr = roles.size();
    const size_t raw_role_bytes = raw_exp_bytes / nr;
    const int target_type = Ly.ty[roles[0]];
    std::vector<uint8_t> raw_buf(raw_exp_bytes);
#ifdef _WIN32
    ik2::tier::DirectFile df;
    df.open(path, !(getenv("IK2_DIRECT_IO") && !std::atoi(getenv("IK2_DIRECT_IO"))));
    for (int e = 0; e < n_exp; ++e) {
        df.pread_exact(off + (uint64_t)e * raw_exp_bytes, raw_exp_bytes, raw_buf.data());
        size_t dst_role_off = 0;
        for (size_t i = 0; i < nr; ++i) {
            const int r = roles[i];
            const int rows = r < 2 ? F : C;
            const int cols = r < 2 ? C : F;
            const uint8_t* src_r = raw_buf.data() + i * raw_role_bytes;
            uint8_t* dst_r = dst + (size_t)e * dst_stride + dst_role_off;
            if (target_type == k::kNVFP4) {
                Ly.scale[r][e] = ik2::coda::q8_0_to_nvfp4_matrix(src_r, dst_r, rows, cols);
            } else {
                ik2::coda::q8_0_to_iq4_nl_matrix(src_r, dst_r, rows, cols);
            }
            dst_role_off += Ly.eb[r];
        }
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    uint64_t advised_off = off;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        const uint64_t eoff = off + (uint64_t)e * raw_exp_bytes;
        while (done < raw_exp_bytes) {
            const ssize_t r = ::pread(fd, raw_buf.data() + done, std::min(chunk, raw_exp_bytes - done),
                                      (off_t)(eoff + done));
            if (r <= 0) die("read failed: " + path);
            done += (size_t)r;
        }
        size_t dst_role_off = 0;
        for (size_t i = 0; i < nr; ++i) {
            const int r = roles[i];
            const int rows = r < 2 ? F : C;
            const int cols = r < 2 ? C : F;
            const uint8_t* src_r = raw_buf.data() + i * raw_role_bytes;
            uint8_t* dst_r = dst + (size_t)e * dst_stride + dst_role_off;
            if (target_type == k::kNVFP4) {
                Ly.scale[r][e] = ik2::coda::q8_0_to_nvfp4_matrix(src_r, dst_r, rows, cols);
            } else {
                ik2::coda::q8_0_to_iq4_nl_matrix(src_r, dst_r, rows, cols);
            }
            dst_role_off += Ly.eb[r];
        }
        const uint64_t cur_end = eoff + raw_exp_bytes;
        if (cur_end - advised_off >= chunk) {
            ::posix_fadvise(fd, (off_t)advised_off, (off_t)(cur_end - advised_off), POSIX_FADV_DONTNEED);
            advised_off = cur_end;
        }
    }
    const uint64_t total_end = off + (uint64_t)n_exp * raw_exp_bytes;
    if (total_end > advised_off) {
        ::posix_fadvise(fd, (off_t)advised_off, (off_t)(total_end - advised_off), POSIX_FADV_DONTNEED);
    }
    ::close(fd);
#endif
}

struct ExpJob {
    int l;
    std::string name;   // a tensor read whole into pinned memory
    std::vector<int> roles;
};

struct ExpertMappingFailure {
    cudaError_t status = cudaSuccess;
    const char* operation = nullptr;
    int layer = -1;

    std::string message() const {
#ifdef STRATA_USE_HIP
        const char* backend = "HIP";
#else
        const char* backend = "CUDA";
#endif
        return std::string(operation) + " failed for expert layer " + std::to_string(layer) + ": " +
               cudaGetErrorString(status) + " (" + backend + " status " + std::to_string(status) + ")";
    }

    bool can_use_mmap() const {
        return status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
               status == cudaErrorOperatingSystem ||
               (status == cudaErrorInvalidValue && std::strcmp(operation, "cudaHostGetDevicePointer") == 0);
    }
};

ExpertMappingFailure load_pinned_experts(const Shards& S, Model& M, const std::vector<ExpJob>& exp_jobs,
                                        size_t host_total, int threads, bool mapped, Pinned& pin,
                                        const std::vector<bool>& layer_transcoded = {}) {
    const auto& c = M.c;
    const double t_host = now();
    const auto slot_bytes = [&](int l) {
        const auto& ly = M.L[l];
        return ly.eb[0] + ly.eb[1] + ly.eb[2];
    };
    for (int l = 0; l < c.n_layer; ++l) {
        if (l < (int)layer_transcoded.size() && layer_transcoded[l] && M.L[l].ty[0] == k::kNVFP4) {
            for (int r = 0; r < 3; ++r) M.L[l].scale[r].assign(c.E, 1.0f);
        }
    }
    // Pinned host memory: anonymous mappings read into and then registered with CUDA, a layer as soon as its
    // reads are done (323 GiB in ~60 s from VAST); IK2_ALLOC=hostalloc: cudaHostAlloc instead, which pins at
    // ~3 GiB/s (the driver serializes it; 110-190 s)
#ifndef _WIN32
    bool use_mmap_reg = !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc");
    // The portable probe selects an allocator for the ordinary pinned path. GPU-served needs the actual mapped result.
    if (use_mmap_reg && !mapped) {
        const size_t probe_bytes = 2ULL << 20;
        void* mp = ::mmap(nullptr, probe_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp == MAP_FAILED) {
            use_mmap_reg = false;
        } else {
            *((volatile uint8_t*) mp) = 0;
            if (cudaHostRegister(mp, probe_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                use_mmap_reg = false;
            } else {
                CU(cudaHostUnregister(mp));
            }
            ::munmap(mp, probe_bytes);
        }
    }
    pin.blocks.resize(c.n_layer);
    if (use_mmap_reg) {
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t layer_bytes = (size_t) c.E * slot_bytes(l);
            void* p = ::mmap(nullptr, layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                for (int k = 0; k < l; ++k) ::munmap(pin.blocks[k].ptr, pin.blocks[k].bytes);
                pin.blocks.assign(c.n_layer, {});
                use_mmap_reg = false;
                break;
            }
            pin.blocks[l] = {p, layer_bytes, true, false};
        }
    }
#else
    bool use_mmap_reg = false;
    pin.blocks.resize(c.n_layer);
#endif
    // (pinned: the allocations and the reads overlap - a layer's reads start as soon as its buffer exists;
    // IK2_ALLOC_THREADS threads allocate, default 1)
    std::vector<std::atomic<bool>> ready(c.n_layer);
    for (auto& r : ready) r.store(use_mmap_reg);
    std::atomic<bool> stop{false};
    ExpertMappingFailure failure;
    std::mutex failure_lock;
    auto fail_mapping = [&](cudaError_t status, const char* operation, int l) {
        (void)cudaGetLastError();
        stop.store(true);
        std::lock_guard<std::mutex> guard(failure_lock);
        const ExpertMappingFailure current{status, operation, l};
        if (failure.status == cudaSuccess || (failure.can_use_mmap() && !current.can_use_mmap()))
            failure = current;
    };
    auto resolve_device_pointer = [&](int l) {
        if (!mapped) return true;
        auto& block = pin.blocks[l];
        void* device = nullptr;
        const auto status = cudaHostGetDevicePointer(&device, block.ptr, 0);
        if (status != cudaSuccess) {
            fail_mapping(status, "cudaHostGetDevicePointer", l);
            return false;
        }
        block.device = static_cast<uint8_t*>(device);
        return true;
    };
    std::vector<std::thread> alloc_th;
    std::atomic<int> next_alloc{0};
    double t_alloc_end = 0;
    std::atomic<int> alloc_left{use_mmap_reg ? 0 : c.n_layer};
    if (!use_mmap_reg) {
        const int na = std::max(1, getenv("IK2_ALLOC_THREADS") ? std::atoi(getenv("IK2_ALLOC_THREADS")) : 1);
        for (int t = 0; t < na; ++t)
            alloc_th.emplace_back([&]() {
                while (!stop.load()) {
                    const int l = next_alloc++;
                    if (l >= c.n_layer) return;
                    const size_t layer_bytes = (size_t) c.E * slot_bytes(l);
                    void* p = nullptr;
                    const auto status =
                        cudaHostAlloc(&p, layer_bytes, cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0));
                    if (status != cudaSuccess) {
                        if (!mapped) CU(status);
                        fail_mapping(status, "cudaHostAlloc", l);
                        return;
                    }
                    pin.blocks[l] = {p, layer_bytes, false, false};
                    if (!resolve_device_pointer(l)) return;
                    ready[l].store(true, std::memory_order_release);
                    if (--alloc_left == 0) t_alloc_end = now();
                }
            });
    }
    std::vector<std::atomic<int>> jobs_left(c.n_layer);
    for (auto& v : jobs_left) v.store(0);
    for (const auto& J : exp_jobs) ++jobs_left[J.l];
    std::mutex reg_m;
    std::condition_variable reg_cv;
    std::deque<int> reg_q;
    int reg_fail = 0;
    std::thread reg_th;
    if (use_mmap_reg)
        reg_th = std::thread([&]() {   // registers each layer once its reads are done, while the others are read
            for (int done = 0; done < c.n_layer; ++done) {
                int l;
                {
                    std::unique_lock<std::mutex> lk(reg_m);
                    reg_cv.wait(lk, [&] { return !reg_q.empty(); });
                    l = reg_q.front();
                    reg_q.pop_front();
                }
                const auto status = cudaHostRegister(pin.blocks[l].ptr, pin.blocks[l].bytes,
                    cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0));
                if (status == cudaSuccess) {
                    pin.blocks[l].registered = true;
                    if (!resolve_device_pointer(l)) return;
                } else if (mapped) {
                    fail_mapping(status, "cudaHostRegister", l);
                    return;
                } else {
                    (void)cudaGetLastError();
                    ++reg_fail;
                }
            }
        });
    auto layer_read = [&](int l) {
        if (!use_mmap_reg) return;
        {
            std::lock_guard<std::mutex> lk(reg_m);
            reg_q.push_back(l);
        }
        reg_cv.notify_one();
    };
    for (int l = 0; l < c.n_layer; ++l)
        if (jobs_left[l].load() == 0) layer_read(l);
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&]() {
            while (!stop.load()) {
                const int j = next++;
                if (j >= (int) exp_jobs.size()) return;
                const auto& J = exp_jobs[j];
                while (!ready[J.l].load(std::memory_order_acquire) && !stop.load())
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                if (stop.load()) return;
                Layer& Ly = M.L[J.l];
                const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                uint8_t* dst = (uint8_t*) pin.blocks[J.l].ptr + role_off;
                if (J.l < (int)layer_transcoded.size() && layer_transcoded[J.l]) {
                    read_and_transcode_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name), c.E, exp_bytes,
                                               slot_bytes(J.l), dst, Ly, J.roles, c.C, c.F);
                } else {
                    read_into_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name), c.E, exp_bytes,
                                      slot_bytes(J.l), dst);
                }
                if (--jobs_left[J.l] == 0) layer_read(J.l);
            }
        });
    for (auto& t : alloc_th) t.join();
    for (auto& t : th) t.join();
    const double t_alloc = (use_mmap_reg ? 0.0 : t_alloc_end - t_host);
    const double t_read = now() - t_host - t_alloc;   // (the reads left after the last allocation)
    double t_pin = 0;
    if (use_mmap_reg) {
        const double tp0 = now();
        reg_th.join();   // (the layers read last are still registering)
        t_pin = now() - tp0;
        if (reg_fail > 0)
            std::fprintf(stderr, "tintero: warning: cudaHostRegister failed on %d layers (running pageable)\n",
                         reg_fail);
    }
    if (stop.load()) return failure;
    for (int l = 0; l < c.n_layer; ++l) {
        auto& ly = M.L[l];
        auto* buf = static_cast<uint8_t*>(pin.blocks[l].ptr);
        ly.host[0] = buf;
        ly.host[1] = buf + ly.eb[0];
        ly.host[2] = buf + ly.eb[0] + ly.eb[1];
        ly.host_contig = true;
        ly.slot_bytes = slot_bytes(l);
        ly.stride[0] = ly.stride[1] = ly.stride[2] = ly.slot_bytes;
        ly.mapped_experts = pin.blocks[l].device;
    }
    if (use_mmap_reg) {
        std::printf("experts in pinned (mmap+register) memory: %.1f GiB; allocating %.1f s, reading %.1f s "
                    "(%.2f GiB/s), pinning %.1f s\n",
                    host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read, t_pin);
    } else {
        std::printf("experts in pinned memory: %.1f GiB; allocating %.1f s, reading %.1f s (%.2f GiB/s)\n",
                    host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read);
    }
    std::fflush(stdout);
    return {};
}

// --serve: SIGUSR1 asks the request running to stop (its client went away) at its next token or prompt chunk
static_assert(std::atomic<std::sig_atomic_t>::is_always_lock_free);
std::atomic<std::sig_atomic_t> g_cancel{0};
// IK2_STATS=1: per request, how many tokens the prefill's experts each ran ([0] 1, [1] 2, [2] 3-7, [3] 8+)
uint64_t g_cnt_hist[4] = {0, 0, 0, 0};
// IK2_STATS: a request's experts by where they came from: used and already cached / used and prefetched for this
// pass / used and copied after the routing / prefetched and not used
uint64_t g_src_hist[4] = {0, 0, 0, 0};
#ifndef _WIN32
extern "C" void on_usr1(int) { g_cancel = 1; }
#endif

// Speculative decoding: g_taps [8][g_taps_ld][C] gets the drafter's taps of every position a forward call runs (the
// stream at the start of layers 5, 11, .., 41, the final normed hidden); with g_rec each short conv's history and
// inputs are kept, so that a verify window's rejected part can be taken back (rollback()).
float* g_taps = nullptr;
int g_taps_ld = 0, g_final_tap = 7;   // (the final normed hidden: tap 7, a looped model's 3)
// the drafter's tap a visit's stream (at its start) is, or -1
int draft_tap(const Config& c, int l, int vis) {
    if (c.n_pass == 1) return (l % 6 == 5 && l < c.n_layer - 1) ? l / 6 : -1;
    return vis == 5 ? 0 : vis == 23 ? 1 : vis == 41 ? 2 : -1;
}
void conv_rec(Layer& Ly, int which, const float* x, const float* hist, int T, int Cc) {
    if (!g_rec) return;
    CU(cudaMemcpyAsync(Ly.rec_old[which], hist, (size_t) 3 * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
    CU(cudaMemcpyAsync(Ly.rec_x[which], x, (size_t) T * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
}

// The pictures of the request running (GENI): the image encoder's rows (maya-vision's SVE1 records, [n][C] F32), each
// in place of one image token of the prompt - the model reads them as they are, without the embedding's norm.
Pictures g_img;
// the rows of `path` for the image tokens of ids in order; sig[i]: a hash of position i's row (0: a token), the
// kept state's key beside the ids.  -> an error's text, or empty
std::string load_pictures(const std::string& path, const std::vector<int>& ids, int image_token, int C, Pictures& P,
                          std::vector<uint64_t>& sig) {
    FILE* f = tintero::open_utf8_file(path);
    if (!f) return "cannot read the pictures' file";
    for (;;) {
        int32_t h[5];
        if (std::fread(h, 4, 5, f) != 5) break;
        if (h[0] != 0x31455653 || h[1] <= 0 || h[4] != C) {
            std::fclose(f);
            return "the pictures' file is not the image encoder's for this model";
        }
        const size_t at = P.rows.size(), n = (size_t) h[1] * C;
        P.rows.resize(at + n);
        if (std::fread(P.rows.data() + at, 4, n, f) != n) {
            std::fclose(f);
            return "the pictures' file is cut short";
        }
    }
    std::fclose(f);
    const int n_rows = (int) (P.rows.size() / C);
    P.row_at.assign(ids.size(), -1);
    int k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) continue;
        if (k >= n_rows) return "the prompt has more image tokens than its pictures have rows";
        P.row_at[i] = k;
        uint64_t hsh = 1469598103934665603ull;   // FNV-1a over the row's bytes
        const uint8_t* b = (const uint8_t*) (P.rows.data() + (size_t) k * C);
        for (size_t j = 0; j < (size_t) C * 4; ++j) hsh = (hsh ^ b[j]) * 1099511628211ull;
        sig[i] = hsh | 1;
        ++k;
    }
    if (k != n_rows) return "the prompt's image tokens and its pictures' rows do not match";
    P.n = n_rows;
    return "";
}
// the pictures' rows of positions pos0 .. pos0 + T - 1 over their tokens' embeddings in h [T][C]
void place_pictures(float* h, int T, int pos0, int C, cudaStream_t s) {
    if (!g_img.n) return;
    for (int t = 0; t < T;) {
        const int r = g_img.at(pos0 + t);
        if (r < 0) {
            ++t;
            continue;
        }
        int n = 1;
        while (t + n < T && g_img.at(pos0 + t + n) == r + n) ++n;
        CU(cudaMemcpyAsync(h + (size_t) t * C, g_img.rows.data() + (size_t) r * C, (size_t) n * C * 4,
                           cudaMemcpyHostToDevice, s));
        t += n;
    }
}

std::vector<DevCtx> g_dev;
int g_cur = -1;
Work& dev_work(int d) { return g_dev[d].W; }
ExpertCache& dev_cache(int d) { return g_dev[d].EC; }
void use_dev(int d) {
    if (d == g_cur) return;
    if (g_stage) { CU(cudaFree(g_stage)); g_stage = nullptr; g_stage_bytes = 0; }   // (the previous device's)
    CU(cudaSetDevice(d));
    g_cur = d;
    g_s = g_dev[d].s, g_cs = g_dev[d].cs, g_ev = g_dev[d].ev, g_blas = g_dev[d].blas;
}

// IK2_ABLATE=FILE: a direction r (the model's hidden size of raw little-endian floats, made unit length at load) that
// every residual state loses once a write has joined it, y <- y - s r (r . y), s = IK2_ABLATE_SCALE (default 1): the
// normed embedding (pictures included) and each layer visit's attention and MoE results, on every path (prefill, the
// resident token, the block window).  The block bank, the loop's kept stream and its messages are copies of those
// states, so none of them holds r either.  The post convs' histories keep the raw outputs; projecting the sum after
// the conv is what keeps the stream exact.  One GPU only.  Unset: no launch, the paths as before.
std::vector<float*> g_abl_r;   // a device's copy of r; empty: off
float g_abl_s = 1.0f;
// IK2_ABLATE_VISITS=LO:HI: only the writes of visits LO .. HI-1 (the embedding only when LO is 0); default all.
// IK2_ABLATE_MEAN=FILE: 1 + 2 n_visit floats - the embedding's, then each visit's attention and MoE state's target
// component c (the mean over answered harmless prompts): y <- y - s r (r . y - c) instead of to 0.
int g_abl_lo = 0, g_abl_hi = 1 << 30;
std::vector<float> g_abl_c;
int g_abl_vis = -1;   // the visit being run (set by each path's visit loop)
// IK2_ABLATE_PREFILL_ONLY=1: project only while a prompt is read (forward / forward_prefill_sup), not on the tokens
// a request generates (the resident token and block paths)
bool g_abl_active = false;
bool g_abl_decode = true;
bool g_abl_in_decode = false;
bool g_abl_use_srow = false;
// IK2_ABLATE_DECODE_TOKENS=N (the batch server): on generated tokens, project only a request's first N; each decode
// row's strength is read from g_abl_srow (set by the scheduler before every step, so recorded graphs follow it)
int g_abl_tokens = -1;
bool g_abl_keep_norm = false;   // IK2_ABLATE_KEEP_NORM=1: each state keeps its length
// IK2_ABLATE_VISIT_SCALES=LO:HI:S[,LO:HI:S...]: visits LO .. HI-1 use strength S (others IK2_ABLATE_SCALE; the
// embedding too); overrides IK2_ABLATE_VISITS
std::vector<float> g_abl_vs;
float* g_abl_srow = nullptr;     // device [kAblRows]
float* g_abl_srow_h = nullptr;   // pinned mirror
// rows y[0 .. T) ([T][C], on the current GPU's stream); kind 0 the embedding, 1 a visit's attention state, 2 its
// MoE state (the visit: g_abl_vis)
void abl(float* y, int T, int C, int kind) {
    if (!g_abl_active || g_abl_r.empty() || T <= 0 || (g_abl_in_decode && !g_abl_decode)) return;
    if (kind == 0 ? g_abl_lo > 0 : (g_abl_vis < g_abl_lo || g_abl_vis >= g_abl_hi)) return;
    const int site = kind == 0 ? 0 : 1 + 2 * g_abl_vis + (kind - 1);
    const float c = g_abl_c.empty() ? 0.0f : g_abl_c.at((size_t) site);
    const float s = kind != 0 && !g_abl_vs.empty() ? g_abl_vs.at((size_t) g_abl_vis) : g_abl_s;
    if (s == 0.0f) return;
    const float* srow =
        g_abl_in_decode && (g_abl_use_srow || g_abl_tokens >= 0) && T <= kAblRows ? g_abl_srow : nullptr;
    k::project_out(y, g_abl_r[g_cur], s, c, T, C, g_s, srow, g_abl_keep_norm);
}

Cand g_cand;
ik2::HeadProxy g_head_proxy;
tintero::bitplane::HeadBitplane g_head_bitplane;
bool g_kv_vmm_enabled = false;

#ifndef STRATA_USE_HIP
std::vector<qwen4::ElasticBuf> g_kv_vmm_k, g_kv_vmm_v;
std::vector<size_t> g_kv_vmm_row_bytes;
int g_kv_vmm_floor = 4096;
int g_kv_vmm_mapped = 0;
int g_kv_vmm_max_ctx = 0;
size_t g_kv_vmm_headroom = size_t(512) << 20;

size_t kv_storage_rows(const Layer& layer, size_t tokens) {
    return layer.paged_kv ? (tokens + 15) / 16 * 16 : tokens;
}

size_t kv_vmm_short_bytes(const Model& M, int target_ctx) {
    size_t need = 0;
    for (size_t v = 0; v < M.V.size(); ++v) {
        if (v >= g_kv_vmm_row_bytes.size() || !g_kv_vmm_row_bytes[v]) continue;
        const size_t want_b = kv_storage_rows(M.L[M.V[v].l], target_ctx) * g_kv_vmm_row_bytes[v];
        need += g_kv_vmm_k[v].short_of(want_b) + g_kv_vmm_v[v].short_of(want_b);
    }
    return need;
}

bool kv_vmm_map_to(const Model& M, int target_ctx) {
    for (size_t v = 0; v < M.V.size(); ++v) {
        if (v >= g_kv_vmm_row_bytes.size() || !g_kv_vmm_row_bytes[v]) continue;
        const size_t want_b = kv_storage_rows(M.L[M.V[v].l], target_ctx) * g_kv_vmm_row_bytes[v];
        if (!g_kv_vmm_k[v].ensure_mapped(want_b) || !g_kv_vmm_v[v].ensure_mapped(want_b)) return false;
    }
    return true;
}

void ensure_kv_vmm(Model& M, int need_tokens) {
    if (!g_kv_vmm_enabled || need_tokens <= g_kv_vmm_mapped) return;
    const int grow_step = std::max(4096, g_kv_vmm_mapped / 2);
    const int target = std::min(g_kv_vmm_max_ctx, std::max(need_tokens, g_kv_vmm_mapped + grow_step));
    const size_t need = kv_vmm_short_bytes(M, target);
    if (need > 0 && gpu_served && served.vmm_enabled) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t min_free = std::min(g_kv_vmm_headroom / 2, size_t(256) << 20);
            if (free_b < need + min_free) {
                served.shrink_hot_vram(M, (need + min_free) - free_b);
            }
        }
    }
    if (!kv_vmm_map_to(M, target)) {
        if (gpu_served && served.vmm_enabled) {
            served.shrink_hot_vram(M, need + (size_t(64) << 20));
        }
        if (!kv_vmm_map_to(M, target)) {
            die("out of VRAM growing elastic VMM global KV cache");
        }
    }
    g_kv_vmm_mapped = target;
    if (need > 0) {
        std::fprintf(stderr, "tintero: [kv-vmm] grew global KV to %d/%d tok (+%.0f MiB)\n",
                     g_kv_vmm_mapped, g_kv_vmm_max_ctx, need / 1048576.0);
    }
}

void shrink_kv_vmm(Model& M, int keep_tokens) {
    if (!g_kv_vmm_enabled) return;
    const int target = std::clamp(keep_tokens, g_kv_vmm_floor, g_kv_vmm_max_ctx);
    if (target >= g_kv_vmm_mapped) return;
    for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
    size_t freed = 0;
    for (size_t v = 0; v < M.V.size(); ++v) {
        if (v >= g_kv_vmm_row_bytes.size() || !g_kv_vmm_row_bytes[v]) continue;
        const size_t prev = g_kv_vmm_k[v].mapped + g_kv_vmm_v[v].mapped;
        const size_t want_b = kv_storage_rows(M.L[M.V[v].l], target) * g_kv_vmm_row_bytes[v];
        g_kv_vmm_k[v].resize(want_b);
        g_kv_vmm_v[v].resize(want_b);
        const size_t cur = g_kv_vmm_k[v].mapped + g_kv_vmm_v[v].mapped;
        if (prev > cur) freed += (prev - cur);
    }
    g_kv_vmm_mapped = target;
    if (freed > 0) {
        std::fprintf(stderr, "tintero: [kv-vmm] reset freed %.0f MiB (kept %d/%d tok)\n",
                     freed / 1048576.0, g_kv_vmm_mapped, g_kv_vmm_max_ctx);
        if (gpu_served && served.vmm_enabled) {
            served.grow_hot_vram(M, g_kv_vmm_headroom);
        }
    }
}
#endif

int g_kv_slabs_cur = 0;
int g_kv_slabs_max = 0;
std::vector<uint8_t*> g_kv_slab_blocks;   // one contiguous block per slab across all global visits

void ensure_kv_slabs(Model& M, int need_tokens) {
#ifndef STRATA_USE_HIP
    if (g_kv_vmm_enabled) {
        ensure_kv_vmm(M, need_tokens);
        return;
    }
#endif
    if (!g_kv_slabs_max) return;
    const int want = std::min(g_kv_slabs_max, std::max(1, (need_tokens + k::kKvSlabTokens - 1) / k::kKvSlabTokens));
    if (want <= g_kv_slabs_cur) return;
    size_t per_slab_total = 0;
    for (const auto& Vi : M.V) {
        if (Vi.kv_slab_shift <= 0) continue;
        const size_t aligned = (Vi.kv_slab_bytes + 255) & ~size_t(255);
        per_slab_total += aligned * 2;
    }
    const int add_slabs = want - g_kv_slabs_cur;
    const size_t delta_bytes = (size_t)add_slabs * per_slab_total;
    if (!delta_bytes) {
        g_kv_slabs_cur = want;
        return;
    }
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    {
        const auto dxgi = ik2::tier::query_win32_dxgi_vram(0x1002u);
        if (dxgi.budget > 0 && dxgi.avail < delta_bytes + (512ULL << 20)) {
            std::fprintf(stderr,
                         "tintero: [vram-guard] WARNING: DXGI free VRAM %.0f MiB is tight before growing KV by %.0f MiB "
                         "(local %.2f/%.2f GiB) - WDDM shared-memory spill risk\n",
                         dxgi.avail / 1048576.0, delta_bytes / 1048576.0, dxgi.usage / 1073741824.0,
                         dxgi.budget / 1073741824.0);
        }
    }
#endif
    use_dev(0);
    if ((int)g_kv_slab_blocks.size() < g_kv_slabs_max) g_kv_slab_blocks.resize(g_kv_slabs_max, nullptr);
    const int prev_slabs = g_kv_slabs_cur;
    for (int s = prev_slabs; s < want; ++s) {
        uint8_t* block = nullptr;
        CU(cudaMalloc(&block, per_slab_total));
        g_kv_slab_blocks[s] = block;
        device_allocated += per_slab_total;
        size_t off = 0;
        for (auto& Vi : M.V) {
            if (Vi.kv_slab_shift <= 0 || s >= Vi.kv_slabs_max) continue;
            const size_t aligned = (Vi.kv_slab_bytes + 255) & ~size_t(255);
            Vi.kc8_slabs_h[s] = block + off;
            off += aligned;
            Vi.vc8_slabs_h[s] = block + off;
            off += aligned;
        }
    }
    for (auto& Vi : M.V) {
        if (Vi.kv_slab_shift <= 0) continue;
        const int target = std::min(want, Vi.kv_slabs_max);
        if (target <= Vi.kv_slabs_alloc) continue;
        const int added = target - Vi.kv_slabs_alloc;
        CU(cudaMemcpyAsync(Vi.kc8_slabs_d + Vi.kv_slabs_alloc, Vi.kc8_slabs_h.data() + Vi.kv_slabs_alloc,
                           (size_t)added * sizeof(uint8_t*), cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(Vi.vc8_slabs_d + Vi.kv_slabs_alloc, Vi.vc8_slabs_h.data() + Vi.kv_slabs_alloc,
                           (size_t)added * sizeof(uint8_t*), cudaMemcpyHostToDevice, g_s));
        Vi.kv_slabs_alloc = target;
    }
    for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
    g_kv_slabs_cur = want;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    {
        const auto dxgi = ik2::tier::query_win32_dxgi_vram(0x1002u);
        if (dxgi.budget > 0) {
            std::fprintf(stderr,
                         "tintero: [kv-slabs] grew to %d/%d slabs (<=%d tok, +%.0f MiB; DXGI %.2f/%.2f GiB, %.0f MiB free)\n",
                         g_kv_slabs_cur, g_kv_slabs_max, g_kv_slabs_cur * k::kKvSlabTokens, delta_bytes / 1048576.0,
                         dxgi.usage / 1073741824.0, dxgi.budget / 1073741824.0, dxgi.avail / 1048576.0);
        } else {
            std::fprintf(stderr, "tintero: [kv-slabs] grew to %d/%d slabs (<=%d tok, +%.0f MiB)\n",
                         g_kv_slabs_cur, g_kv_slabs_max, g_kv_slabs_cur * k::kKvSlabTokens, delta_bytes / 1048576.0);
        }
    }
#else
    std::fprintf(stderr, "tintero: [kv-slabs] grew to %d/%d slabs (<=%d tok, +%.0f MiB)\n",
                 g_kv_slabs_cur, g_kv_slabs_max, g_kv_slabs_cur * k::kKvSlabTokens, delta_bytes / 1048576.0);
#endif
}

void shrink_kv_slabs(Model& M, int keep_slabs = 1) {
#ifndef STRATA_USE_HIP
    if (g_kv_vmm_enabled) {
        shrink_kv_vmm(M, keep_slabs <= 1 ? g_kv_vmm_floor : keep_slabs * k::kKvSlabTokens);
        return;
    }
#endif
    if (!g_kv_slabs_max) return;
    keep_slabs = std::clamp(keep_slabs, 1, g_kv_slabs_max);
    if (g_kv_slabs_cur <= keep_slabs) return;
    for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
    size_t per_slab_total = 0;
    for (const auto& Vi : M.V) {
        if (Vi.kv_slab_shift <= 0) continue;
        const size_t aligned = (Vi.kv_slab_bytes + 255) & ~size_t(255);
        per_slab_total += aligned * 2;
    }
    use_dev(0);
    size_t freed_bytes = 0;
    for (int s = keep_slabs; s < g_kv_slabs_cur; ++s) {
        if (s < (int)g_kv_slab_blocks.size() && g_kv_slab_blocks[s]) {
            CU(cudaFree(g_kv_slab_blocks[s]));
            g_kv_slab_blocks[s] = nullptr;
            freed_bytes += per_slab_total;
        }
    }
    for (auto& Vi : M.V) {
        if (Vi.kv_slab_shift <= 0 || Vi.kv_slabs_alloc <= keep_slabs) continue;
        const int dropped = Vi.kv_slabs_alloc - keep_slabs;
        for (int s = keep_slabs; s < Vi.kv_slabs_alloc; ++s) {
            Vi.kc8_slabs_h[s] = nullptr;
            Vi.vc8_slabs_h[s] = nullptr;
        }
        CU(cudaMemset(Vi.kc8_slabs_d + keep_slabs, 0, (size_t)dropped * sizeof(uint8_t*)));
        CU(cudaMemset(Vi.vc8_slabs_d + keep_slabs, 0, (size_t)dropped * sizeof(uint8_t*)));
        Vi.kv_slabs_alloc = keep_slabs;
    }
    device_allocated = device_allocated > freed_bytes ? device_allocated - freed_bytes : 0;
    g_kv_slabs_cur = keep_slabs;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    {
        const auto dxgi = ik2::tier::query_win32_dxgi_vram(0x1002u);
        if (dxgi.budget > 0) {
            std::fprintf(stderr,
                         "tintero: [kv-slabs] reset freed %.0f MiB (kept %d/%d slabs; DXGI %.2f/%.2f GiB, %.0f MiB free)\n",
                         freed_bytes / 1048576.0, g_kv_slabs_cur, g_kv_slabs_max,
                         dxgi.usage / 1073741824.0, dxgi.budget / 1073741824.0, dxgi.avail / 1048576.0);
        } else {
            std::fprintf(stderr, "tintero: [kv-slabs] reset freed %.0f MiB (kept %d/%d slabs)\n",
                         freed_bytes / 1048576.0, g_kv_slabs_cur, g_kv_slabs_max);
        }
    }
#else
    std::fprintf(stderr, "tintero: [kv-slabs] reset freed %.0f MiB (kept %d/%d slabs)\n",
                 freed_bytes / 1048576.0, g_kv_slabs_cur, g_kv_slabs_max);
#endif
}

// INFO keys on where the experts are at startup (main fills it before serving; both serve loops print it).
std::string g_expert_info;

// The expert-cache counters a request's DONE reports as differences: VRAM hits and lookups in decode,
// and the expert bytes uploaded to VRAM and read from disk. GPU-served decode (including verify windows
// staged through fast_block) counts its hot-slot hits; otherwise the VRAM cache's hits, summed over the
// GPUs. All host-side counters, read without a sync.
struct ExpertTraffic {
    uint64_t hits = 0, lookups = 0, upload_bytes = 0, disk_bytes = 0;
    static ExpertTraffic now() {
        ExpertTraffic t;
        if (gpu_served) {
            t.hits = served.hits;
            t.lookups = served.hits + served.misses;
            t.upload_bytes = served.miss_bytes + served.stage_bytes;
        } else {
            for (const auto& D : g_dev) {
                t.hits += D.EC.hits;
                t.lookups += D.EC.hits + D.EC.misses;
                t.upload_bytes += D.EC.bytes_up;
            }
        }
        if (g_host_store.active) t.disk_bytes = g_host_store.disk_bytes;
        return t;
    }
};

#include "ik2_batch_pages.cuh"
#include "ik2_batch_serve.cuh"

}  // namespace ik2::engine

int main(int argc, char** argv) {
    using namespace ik2::engine;

    std::string model, toks, dump, draft_path;
    std::vector<std::string> lora_args;
#ifdef TINTERO_HAVE_MONGRELKV
    tintero::mongrelkv::Policy mk_policy;
    std::string mk_hmac_key_file;
#endif
    bool explicit_ctx = false, explicit_chunk = false, wmma_probe_only = false;
    int gen = 16, chunk = 2048, ctx = 262144, threads = 8, n_gpu = 1;
    int cache_slots = getenv("IK2_CACHE_SLOTS") ? std::atoi(getenv("IK2_CACHE_SLOTS")) : 1;
    bool serve = false, serve_maya = true;   // (--serve: Maya's engine protocol; --serve-ik2: the @-line one)
    bool decision = false;                    // --decision: enable System One SCORE (else unknown command)
    std::vector<int> eos_ids;                 // --eos a,b: the tokens a request ends at (Maya's protocol)
    size_t cache_limit = SIZE_MAX, vram_limit = SIZE_MAX, ram_limit = SIZE_MAX;
    bool ram_limit_set = false;
    auto free_for_budget = [&](size_t actual_free) {
        if (vram_limit == SIZE_MAX) return actual_free;
        const size_t charged = std::min(device_allocated, vram_limit);
        return std::min(actual_free, vram_limit - charged);
    };
    auto gib = [](const std::string& value) {
        char* end = nullptr;
        const double bytes = std::strtod(value.c_str(), &end) * 1073741824.0;
        if (*end || !(bytes >= 1 && bytes < double(SIZE_MAX))) die("invalid GiB budget: " + value);
        return size_t(bytes);
    };
    auto gib_or_zero = [](const std::string& value) {
        char* end = nullptr;
        const double bytes = std::strtod(value.c_str(), &end) * 1073741824.0;
        if (*end || !(bytes >= 0 && bytes < double(SIZE_MAX))) die("invalid GiB budget: " + value);
        return size_t(bytes);
    };
    if (const char* env_ram = getenv("IK2_RAM_GB"); env_ram && *env_ram) {
        ram_limit = gib_or_zero(env_ram);
        ram_limit_set = true;
    }
    int image_token = 200054;   // --image-token: Inkling 2's <|unused_200054|>, the template's placeholder of a picture
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value of " + a);
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") {   // (--tokens @FILE: the ids from a file - a long prompt passes a shell's limit)
            toks = next();
            if (!toks.empty() && toks[0] == '@') {
                std::ifstream in(toks.substr(1));
                toks.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                while (!toks.empty() && std::isspace((unsigned char) toks.back())) toks.pop_back();
            }
        }
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str()), explicit_chunk = true;
        else if (a == "--ctx" || a == "--max-context") ctx = std::atoi(next().c_str()), explicit_ctx = true;   // (--max-context: serve/server.py's name)
        else if (a == "--cache-slots") cache_slots = std::atoi(next().c_str());
        else if (a == "--cache-gb") cache_limit = gib(next());
        else if (a == "--vram-gb") vram_limit = gib(next());
        else if (a == "--ram-gb") ram_limit = gib_or_zero(next()), ram_limit_set = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--gpus") n_gpu = std::atoi(next().c_str());
        else if (a == "--draft") draft_path = next();
        else if (a == "--lora") lora_args.push_back(next());
        else if (a == "--serve") serve = true;
        else if (a == "--serve-ik2") serve = true, serve_maya = false;
        else if (a == "--decision") decision = true;
        else if (a == "--eos") {
            const std::string v = next();
            for (const char* p = v.c_str(); *p;) {
                eos_ids.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else if (a == "--image-token") image_token = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else if (a == "--wmma-probe") wmma_probe_only = true;
#ifdef TINTERO_HAVE_MONGRELKV
        else if (a == "--enable-mongrel-kv-dir") mk_policy.allowed_dirs.push_back(next());
        else if (a == "--mongrel-kv-allow-inline") mk_policy.allow_inline_pages = true;
        else if (a == "--mongrel-kv-max-inline-bytes") mk_policy.max_inline_bytes = static_cast<size_t>(std::stoull(next()));
        else if (a == "--mongrel-kv-max-page-bytes") mk_policy.max_page_bytes = static_cast<size_t>(std::stoull(next()));
        else if (a == "--mongrel-kv-hmac-key-file") {
            mk_hmac_key_file = next();
            mk_policy.require_hmac = true;
        }
        else if (a == "--mongrel-kv-require-hmac") mk_policy.require_hmac = true;
        else if (a == "--mongrel-kv-require-system-prompt-sha256") mk_policy.require_system_prompt_sha256 = true;
        else if (a == "--mongrel-kv-system-prompt-sha256") mk_policy.expected_system_prompt_sha256 = next();
        else if (a == "--mongrel-kv-require-base-fingerprint") mk_policy.require_base_fingerprint = true;
        else if (a == "--mongrel-kv-base-fingerprint") mk_policy.expected_base_fingerprint = next();
        else if (a == "--mongrel-kv-expect-oscar-rv-folded") {
            const std::string v = next();
            if (v != "0" && v != "1" && v != "false" && v != "true")
                die("invalid --mongrel-kv-expect-oscar-rv-folded: " + v);
            mk_policy.check_is_oscar_rv_folded = true;
            mk_policy.expected_is_oscar_rv_folded = (v == "1" || v == "true");
        }
        else if (a == "--mongrel-kv-model-fingerprint") mk_policy.expected_model_fingerprint = next();
        else if (a == "--mongrel-kv-tokenizer-fingerprint") mk_policy.expected_tokenizer_fingerprint = next();
        else if (a == "--mongrel-kv-adapter-fingerprint") mk_policy.expected_adapter_fingerprint = next();
#endif
        else die("unknown argument " + a);
    }
    if (wmma_probe_only) return tintero::hip_wmma::run_cli_probe(0);
#ifdef TINTERO_HAVE_MONGRELKV
    if (!mk_hmac_key_file.empty()) {
        std::string err;
        if (!tintero::mongrelkv::load_hmac_key_file(mk_hmac_key_file, mk_policy.hmac_key, err))
            die("MongrelKV HMAC key load failed: " + err);
    }
    if (mk_policy.enabled() && !model.empty()) {
        std::string err;
        const std::filesystem::path model_parent = std::filesystem::path(model).parent_path();
        if (!model_parent.empty() &&
            tintero::mongrelkv::apply_model_dir_base_fingerprint(model_parent.string(), mk_policy, err) !=
                tintero::mongrelkv::Status::Ok) {
            die("MongrelKV model-dir base_fingerprint error: " + err);
        }
    }
#endif
    if (vram_limit != SIZE_MAX && n_gpu != 1) die("--vram-gb requires one GPU");
    g_prof = getenv("IK2_PROF") && std::atoi(getenv("IK2_PROF"));
#ifdef STRATA_USE_HIP
    for (const char* flag : {"IK2_GROUP_MMA", "IK2_WGMMA"}) {
        if (getenv(flag) && std::atoi(getenv(flag))) die(std::string(flag) + " requires CUDA tensor cores");
    }
    if (serve && !draft_path.empty() && getenv("IK2_BLOCK") && !atoi(getenv("IK2_BLOCK")))
        die("--serve with --draft requires block verification");
    if (n_gpu != 1) die("HIP supports one Wave32 RDNA device");
    g_flash = getenv("IK2_FLASH") && std::atoi(getenv("IK2_FLASH"));
    cudaDeviceProp hip_props{};
    CU(cudaGetDeviceProperties(&hip_props, 0));
    if (tintero::hip_wmma::is_rdna4_arch(hip_props.gcnArchName)) {
        const auto probe = tintero::hip_wmma::run_probe(0, /*honor_skip_env=*/true);
        if (probe.status == tintero::hip_wmma::ProbeStatus::Pass) {
            std::fprintf(stderr, "%s\n", tintero::hip_wmma::format_startup_diagnostic(probe).c_str());
        } else if (probe.status == tintero::hip_wmma::ProbeStatus::SkippedByEnv) {
            std::fprintf(stderr, "tintero: RDNA 4 WMMA probe skipped by TINTERO_SKIP_WMMA_PROBE=1 (%s)\n",
                         probe.arch.c_str());
        } else if (!probe.ok()) {
            die(tintero::hip_wmma::format_startup_diagnostic(probe));
        }
    }
    std::fprintf(stderr, "ik2 HIP %s: %s prefill attention\n", hip_props.gcnArchName, g_flash ? "Wave32 WMMA" : "hipBLAS");
#else
    g_flash = !(getenv("IK2_FLASH") && !std::atoi(getenv("IK2_FLASH")));
#endif
    g_mv = !getenv("IK2_MV") || std::atoi(getenv("IK2_MV"));
    g_group = !getenv("IK2_GROUP") || std::atoi(getenv("IK2_GROUP"));
    if (getenv("IK2_GROUP")) {
        const int v = std::atoi(getenv("IK2_GROUP"));
        g_group_exp = v == 1 || v >= 3, g_group_attn = v >= 2;
    }
    g_dense_q8 = getenv("IK2_DENSE") && std::string(getenv("IK2_DENSE")) == "q8";
    if (getenv("IK2_KV")) {
        const std::string kv = getenv("IK2_KV");
        if (kv == "f16" || kv == "fp16") g_kv_precision = KVPrecision::f16;
        else if (kv == "fp8" || kv == "e4m3") g_kv_precision = KVPrecision::fp8;
        else if (kv == "fp8-global") g_kv_precision = KVPrecision::fp8_global;
        else if (kv == "fp4") {
#ifdef STRATA_USE_HIP
            g_kv_precision = KVPrecision::fp4;
#else
            die("IK2_KV=fp4 requires HIP; use fp4-global for CUDA");
#endif
        }
        else if (kv == "fp4-global") g_kv_precision = KVPrecision::fp4_global;
        else die("unknown IK2_KV=" + kv + " (expected f16, fp8, fp8-global, fp4 or fp4-global)");
    }
    if (getenv("IK2_TRACE") && *getenv("IK2_TRACE")) {
        g_trace = std::fopen(getenv("IK2_TRACE"), "wb");
        if (!g_trace) die(std::string("cannot write ") + getenv("IK2_TRACE"));
    }
    if (model.empty() || (toks.empty() && !serve))
        die("usage: tintero --model FIRST.gguf (--tokens 1,2,3 [--gen N] | --serve) [--chunk 2048] [--ctx N] ...");
    const int batch_width = getenv("IK2_BATCH") ? std::atoi(getenv("IK2_BATCH")) : 1;
    if (const char* v = getenv("IK2_SPARSE_DECODE")) {
        if (std::string(v) != "0" && std::string(v) != "1") die("IK2_SPARSE_DECODE expects 0 or 1");
        g_sparse_decode = std::string(v) == "1";
    }
    if (g_sparse_decode) {
        if (batch_width != 1 || (getenv("IK2_SUFFIX") && atoi(getenv("IK2_SUFFIX"))))
            die("IK2_SPARSE_DECODE requires single-stream decode without suffix speculation");
    }
    if (batch_width < 1 || batch_width > 32) die("IK2_BATCH must be between 1 and 32");
    const bool batch_draft = batch_width > 1 && !draft_path.empty();
    if (batch_draft && batch_width > 8) die("batched --draft supports up to eight slots");
    const int batch_draft_cap =
        getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : ik2::draft::kDSparkBlock;
    const int batch_rows = batch_width * (batch_draft ? batch_draft_cap : 1);
    if (batch_width > 1) {
        if (!serve || !serve_maya || (cache_slots != 1 && cache_slots != batch_width))
            die("IK2_BATCH requires --serve without a separate cache-slot count");
        cache_slots = batch_width;
    }
    if (chunk < 1 || ctx < 1) die("--chunk and --ctx must be positive");
    if (cache_slots < 1 || cache_slots > ctx) die("--cache-slots must be between 1 and the total context size");
    if (cache_slots > 1 && (!serve || n_gpu != 1)) die("multiple cache slots require a single-GPU server");
    // IK2_SLOT_PARK_MIB: keep the non-active conversation caches in pinned host RAM instead of VRAM - this port's
    // --conversation-cache-mib. The card holds one context's KV and convolution state; the others wait in RAM and
    // come back over PCIe when the engine selects them (a warm restore, not a re-read of the prompt). The per-slot
    // context stays whole instead of ctx/slots, so N conversations of the full context need one KV in VRAM.
    // 0: the exchange buffers stay in VRAM, one copy per slot (the behaviour without the variable).
    size_t slot_park_mib = 0;
    if (const char* park_env = getenv("IK2_SLOT_PARK_MIB")) {
        while (*park_env && std::isspace(static_cast<unsigned char>(*park_env))) ++park_env;
        if (*park_env && *park_env != '-') {
            errno = 0;
            char* end = nullptr;
            const unsigned long long park_value = std::strtoull(park_env, &end, 10);
            if (end != park_env && (errno == ERANGE || park_value > (~size_t{0} >> 20)))
                die("IK2_SLOT_PARK_MIB is too large");
            if (end != park_env && park_value > 0) slot_park_mib = (size_t) park_value;
        }
    }
    size_t slot_disk_mib = 0;
    if (const char* value = getenv("IK2_SLOT_DISK_MIB"); value && *value) {
        char* end = nullptr;
        errno = 0;
        const auto mib = std::strtoull(value, &end, 10);
        if (errno || *end || *value == '-' || mib > (~size_t{0} >> 20)) die("invalid IK2_SLOT_DISK_MIB");
        slot_disk_mib = size_t(mib);
    }
    if (slot_disk_mib && (cache_slots < 2 || batch_width != 1))
        die("IK2_SLOT_DISK_MIB needs multiple cache slots and IK2_BATCH=1");
    if (slot_park_mib && cache_slots < 2) die("IK2_SLOT_PARK_MIB needs more than one cache slot");
    const bool slot_park_host = (slot_park_mib || slot_disk_mib) && cache_slots > 1 && batch_width == 1;   // (the exchange path)
    const int user_ctx = ctx;
    if (!slot_park_host) ctx /= cache_slots;
    std::vector<int> prompt;
    for (const char* p = toks.c_str(); *p;) {
        prompt.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    const double t_start = now();
#ifdef TINTERO_QWEN4_CUDA
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path mp(model);
        const std::string fn = mp.filename().string();
        const bool is_st =
            (fs::is_directory(mp, ec) && fs::is_regular_file(mp / "config.json", ec) &&
             (fs::is_regular_file(mp / "model.safetensors.index.json", ec) ||
              fs::is_regular_file(mp / "model.safetensors", ec))) ||
            fn == "config.json" || fn == "model.safetensors.index.json" ||
            (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0);
        if (is_st) {
            if (!serve_maya || cache_slots != 1 || batch_width != 1 || !dump.empty())
                die("native Qwen4 safetensors does not support IK2 serving options or layer dumps");
            if (n_gpu != 1)
                die("native Qwen4 safetensors currently requires --gpus 1");
            return qwen4::run(model, draft_path, toks, gen, ctx, serve, eos_ids, lora_args, n_gpu, decision
#ifdef TINTERO_HAVE_MONGRELKV
                              , &mk_policy
#endif
            );
        }
    }
#endif
    Shards S(model);
    const auto* arch = S.get("general.architecture");
    if (decision && (!arch || (arch->s != "qwen4exp" && arch->s != "qwen35")))
        die("--decision is only supported for native qwen4exp/qwen35 models");
    if (decision && !lora_args.empty())
        die("--decision requires a base model without startup --lora (use live LoRA instead)");
    if (arch && arch->s == "nemochonk") {
#ifdef TINTERO_NEMOCHONK
        if (!serve_maya || n_gpu != 1 || cache_slots != 1 || batch_width != 1 || !dump.empty() ||
            !draft_path.empty() || !lora_args.empty())
            die("NemoChonk requires one GPU slot and a text model without draft or LoRA");
        return nemo::run(model, toks, gen, explicit_ctx ? ctx : 4096, serve, eos_ids,
                         {vram_limit, cache_limit, ram_limit, explicit_chunk ? std::min(chunk, nemo::max_chunk) : 128});
#else
        die("native NemoChonk requires a CUDA or HIP build");
#endif
    }
    // qwen35 is the same engine without hyper-connections, experts, PLE or sparse attention.
    if (arch && (arch->s == "qwen4exp" || arch->s == "qwen35")) {
#ifdef TINTERO_QWEN4_CUDA
        if (!serve_maya || cache_slots != 1 || batch_width != 1 || !dump.empty())
            die("native Qwen4 does not support IK2 serving options or layer dumps");
        if (n_gpu != 1 && !(n_gpu == 2 && arch->s == "qwen4exp"))
            die("only Qwen4 MoE supports --gpus 2, other Qwen models require --gpus 1");
        return qwen4::run(model, draft_path, toks, gen, ctx, serve, eos_ids, lora_args, n_gpu, decision
#ifdef TINTERO_HAVE_MONGRELKV
                          , &mk_policy
#endif
        );
#else
        die("native Qwen4 requires a CUDA build");
#endif
    }
    auto live_env = [](const char* primary, const char* alt) -> const char* {
        if (const char* v = getenv(primary); v && *v) return v;
        if (const char* v = getenv(alt); v && *v) return v;
        return nullptr;
    };
    const bool live_lora_want = [&] {
        const char* v = live_env("IK2_LIVE_LORA", "TINTERO_IK2_LIVE_LORA");
        return v && std::atoi(v) != 0;
    }();
    const bool live_lora = serve && serve_maya && live_lora_want;
    if (live_lora_want && !serve) die("live LoRA requires --serve");
    if (live_lora_want && !serve_maya) die("live LoRA requires --serve (Maya/Tintero protocol)");
    if (live_lora && !lora_args.empty()) die("live LoRA requires a base model without startup --lora");
    if (live_lora && n_gpu != 1) die("live LoRA requires a single-GPU server");
    size_t lora_cache_budget = size_t(256) << 20;
    if (live_lora) {
        if (const char* v = live_env("IK2_LORA_CACHE_MIB", "TINTERO_IK2_LORA_CACHE_MIB")) {
            char* end = nullptr;
            errno = 0;
            const long long mib = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || errno == ERANGE || mib < 0 || mib > 16384)
                die("IK2_LORA_CACHE_MIB must be an integer from 0 to 16384");
            lora_cache_budget = size_t(mib) << 20;
        }
    }
    const std::string arch_name = arch ? arch->s : "";
    Model M;
    Config& c = M.c;
    const bool physical_layers = arch && arch->s == "inkling2_loop";
    const std::string a = physical_layers ? "inkling2_loop." : "inkling2.";
    // a key under PR #32187's name, else under llama.cpp master's; a value master writes a visit (an array of equal
    // values) read as one
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const auto* v = S.get(a + k1);
        if (!v && k2) v = S.get(a + k2);
        if (!v) die(std::string("no key ") + a + k1);
        return v->items.empty() ? v->num() : v->items[0].num();
    };
    const int block_count = (int) key("block_count");
    c.C = (int) key("embedding_length");
    c.H = (int) key("attention.head_count");
    c.KV = (int) key("attention.head_count_kv");
    c.D = (int) key("attention.key_length");
    c.E = (int) key("expert_count");
    c.K = (int) key("expert_used_count");
    c.F = (int) key("expert_feed_forward_length");
    c.window = (int) key("attention.sliding_window");
    c.d_rel = (int) key("d_rel", "attention.relative_length");
    c.extent = (int) key("rel_extent", "attention.relative_extent");
    c.extent_swa = S.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;   // (master: the window)
    c.block = (int) key("attn_res.block_size");
    c.n_vocab = (int) key("unpadded_vocab_size", "vocab_size_unpadded");
    c.eps = (float) key("attention.layer_norm_rms_epsilon");
    c.route_scale = (float) key("expert_weights_scale");
    c.qk_clip = (float) key("qk_clip_threshold", "attention.qk_clip");
    c.rel_clip = (float) key("rel_clip_threshold", "attention.relative_clip");
    c.alpha = (float) key("log_scaling_alpha", "attention.log_scale_alpha");
    c.n_floor = (float) key("log_scaling_n_floor", "attention.log_scale_floor");
    c.gate_cap = (float) key("mlp_gate_softcap", "activation.situ_beta");
    c.up_cap = (float) key("mlp_up_softcap", "activation.situ_linear_beta");
    c.logit_cap = (float) key("final_logit_softcapping");
    // inkling2 counts visits; inkling2_loop counts the physical layers once.
    if (physical_layers) c.n_pass = (int) key("loop.count");
    else if (S.get(a + "num_loops")) c.n_pass = (int) key("num_loops");
    if (c.n_pass < 1) die("loop count must be positive");
    const int point_step = prefix_step(getenv("IK2_PREFIX_STEP"), chunk, ctx);
    if (point_step < 0)
        die("IK2_PREFIX_STEP must be zero or a multiple of --chunk below the per-slot context");
    if (point_step && (!serve || n_gpu != 1 || batch_width != 1 || cache_slots > 4 || c.n_pass == 1 ||
                       !draft_path.empty() || live_lora || !lora_args.empty() || env_enabled("IK2_SUFFIX") || g_sparse_decode))
        die("IK2_PREFIX_STEP requires looped Inkling --serve, one GPU, IK2_BATCH=1, at most four cache slots, "
            "no draft, LoRA, suffix or sparse decode");
    if (c.n_pass > 1) {
        c.core0 = (int) key("loop.core_start", "loop.start"), c.core1 = (int) key("loop.core_end", "loop.end"), c.rank = (int) key("loop.gate_rank");
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0)
            die("the looped core must start after the first block and span whole blocks");
    }
    const int n_core = c.core1 - c.core0;
    const int extra_visits = (c.n_pass - 1) * n_core;
    c.n_layer = physical_layers ? block_count : block_count - extra_visits;
    c.n_visit = c.n_layer + extra_visits;
    if (c.core1 > c.n_layer || (physical_layers && S.get(a + "loop.varying") && key("loop.varying")))
        die("unsupported loop configuration");
    {   // the pattern is a visit's; a layer's is its first visit's (the same in every pass)
        const auto* sp = S.get(a + "attention.sliding_window_pattern");
        if (!sp || (int) sp->items.size() != block_count) die("sliding_window_pattern");
        for (int l = 0; l < c.n_layer; ++l)
            c.sliding.push_back(sp->items[physical_layers || l < c.core1 ? l : l + extra_visits].u != 0);
    }
    // (a row of an expert is whole blocks of its type: checked per tensor below; 64 covers NVFP4 and Q8_0)
    if (c.D != 128 || c.H % c.KV || c.C % 64 || c.F % 64) die("unexpected shapes");
    const int n_sliding = (int) std::count(c.sliding.begin(), c.sliding.end(), true);
    std::printf("tintero: %d layers (%d sliding), %d experts (%d a token), width %d, vocab %d; %zu shards\n",
                c.n_layer, n_sliding, c.E, c.K, c.C, c.n_vocab, S.files.size());
    if (c.n_pass > 1) {
        std::printf("looped: layers %d .. %d run %d times - %d layer visits a token; message gates of rank %d\n", c.core0,
                    c.core1 - 1, c.n_pass, c.n_visit, c.rank);
        // if (n_gpu != 1) die("a looped model: one GPU so far (--gpus 1)");
        if (!draft_path.empty() && (c.C != 2304 || c.n_visit != 48)) die("--draft: a looped model other than Inkling-2-Mini");
    }
    const auto default_profile = ik2::usage::profile_path(model);
    const char* warm = getenv("IK2_WARM");
    const char* output = getenv("IK2_POP_OUT");
    g_profile_out = output ? std::filesystem::path(output) : default_profile;
    g_pop_E = c.E;
    auto counts = ik2::usage::read(warm ? std::filesystem::path(warm) : default_profile, c.n_layer, c.E);
    g_tp_F = c.F, g_tp_C = c.C;
    if (n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) {
        const double share = getenv("IK2_EP_SPLIT") ? std::atof(getenv("IK2_EP_SPLIT")) : 0.5;
        g_pop_E_ep = c.E;
        g_ep_own.assign((size_t) c.n_layer * c.E, 0);
        const auto& cnt = counts;
        for (int l = 0; l < c.n_layer; ++l) {
            if (cnt.empty()) {
                for (int e = 0; e < c.E; ++e)
                    g_ep_own[(size_t) l * c.E + e] = ((uint32_t) (e * 2654435761u + l * 40503u) >> 8) % 10000 < share * 10000;
                continue;
            }
            std::vector<int> ord(c.E);
            for (int e = 0; e < c.E; ++e) ord[e] = e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) l * c.E + a] > cnt[(size_t) l * c.E + b]; });
            double got[2] = {0, 0};
            const double want[2] = {1.0 - share, share};
            for (int e : ord) {   // (the GPU furthest below its share takes the next most picked)
                const double v = (double) cnt[(size_t) l * c.E + e] + 1.0;
                const int d = got[0] / want[0] <= got[1] / want[1] ? 0 : 1;
                g_ep_own[(size_t) l * c.E + e] = (uint8_t) d;
                got[d] += v;
            }
        }
    }

    {
        int nd = 0;
        CU(cudaGetDeviceCount(&nd));
        if (n_gpu < 1 || n_gpu > nd) die("--gpus " + std::to_string(n_gpu) + ": " + std::to_string(nd) + " visible");
    }
    g_dev.resize(n_gpu);
    for (int d = 0; d < n_gpu; ++d) {
        CU(cudaSetDevice(d));
#ifndef STRATA_USE_HIP
        if (g_flash && k::cuda_kernel_arch() < 80) g_flash = false;
#endif
        CU(cudaStreamCreate(&g_dev[d].s));
        CU(cudaStreamCreate(&g_dev[d].cs));
        CU(cudaEventCreateWithFlags(&g_dev[d].ev, cudaEventDisableTiming));
        CB(cublasCreate(&g_dev[d].blas));
        CB(cublasSetStream(g_dev[d].blas, g_dev[d].s));
        CB(cublasSetMathMode(g_dev[d].blas, CUBLAS_DEFAULT_MATH));
    }
    g_ep = n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"));
    g_tp = n_gpu == 2 && !g_ep && getenv("IK2_TP") && std::atoi(getenv("IK2_TP"));
    if (const char* p = getenv("IK2_ABLATE"); p && *p) {
        if (n_gpu != 1) die("IK2_ABLATE: one GPU only");
        std::vector<float> r((size_t) c.C);
        FILE* f = std::fopen(p, "rb");
        if (!f) die(std::string("IK2_ABLATE: cannot read ") + p);
        const size_t got = std::fread(r.data(), sizeof(float), r.size() + 1, f);
        std::fclose(f);
        if (got != r.size()) die("IK2_ABLATE: " + std::string(p) + " is not " + std::to_string(c.C) + " floats");
        double n2 = 0.0;
        for (float x : r) n2 += (double) x * x;
        if (!(n2 > 0.0) || !std::isfinite(n2)) die("IK2_ABLATE: a zero or non-finite direction");
        for (float& x : r) x = (float) (x / std::sqrt(n2));
        if (getenv("IK2_ABLATE_SCALE")) g_abl_s = (float) std::atof(getenv("IK2_ABLATE_SCALE"));
        if (!(g_abl_s >= 0.0f) || !std::isfinite(g_abl_s)) die("IK2_ABLATE_SCALE: 0 or a positive number");
        g_abl_r.resize(1);
        g_abl_active = true;
        CU(cudaSetDevice(0));
        device_allocated += r.size() * sizeof(float);
        CU(cudaMalloc(&g_abl_r[0], r.size() * sizeof(float)));
        CU(cudaMemcpy(g_abl_r[0], r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice));
        g_abl_decode = !(getenv("IK2_ABLATE_PREFILL_ONLY") && std::atoi(getenv("IK2_ABLATE_PREFILL_ONLY")));
        if (const char* n = getenv("IK2_ABLATE_DECODE_TOKENS"); n && *n) g_abl_tokens = std::max(0, std::atoi(n));
        g_abl_keep_norm = getenv("IK2_ABLATE_KEEP_NORM") && std::atoi(getenv("IK2_ABLATE_KEEP_NORM"));
        if (const char* v = getenv("IK2_ABLATE_VISIT_SCALES"); v && *v) {
            g_abl_vs.assign((size_t) c.n_visit, 0.0f);
            std::string spec = v;
            for (size_t at = 0; at < spec.size();) {
                const size_t end = std::min(spec.find(',', at), spec.size());
                int lo = 0, hi = 0;
                float sv = 0.0f;
                if (std::sscanf(spec.substr(at, end - at).c_str(), "%d:%d:%f", &lo, &hi, &sv) != 3 || lo < 0 ||
                    hi > c.n_visit || lo >= hi)
                    die("IK2_ABLATE_VISIT_SCALES: LO:HI:S[,LO:HI:S...]");
                for (int i = lo; i < hi; ++i) g_abl_vs[(size_t) i] = sv;
                at = end + 1;
            }
            g_abl_lo = 0, g_abl_hi = c.n_visit;   // (the scales say which visits)
        }
        if (const char* v = getenv("IK2_ABLATE_VISITS"); v && *v) {
            if (std::sscanf(v, "%d:%d", &g_abl_lo, &g_abl_hi) != 2 || g_abl_lo < 0 || g_abl_hi <= g_abl_lo)
                die("IK2_ABLATE_VISITS: LO:HI");
        }
        if (const char* m = getenv("IK2_ABLATE_MEAN"); m && *m) {
            g_abl_c.resize(1 + 2 * (size_t) c.n_visit);
            FILE* fm = std::fopen(m, "rb");
            if (!fm) die(std::string("IK2_ABLATE_MEAN: cannot read ") + m);
            const size_t gm = std::fread(g_abl_c.data(), sizeof(float), g_abl_c.size() + 1, fm);
            std::fclose(fm);
            if (gm != g_abl_c.size()) die("IK2_ABLATE_MEAN: not 1 + 2 n_visit floats");
        }
        device_allocated += kAblRows * sizeof(float);
        CU(cudaMalloc(&g_abl_srow, kAblRows * sizeof(float)));
        CU(cudaMallocHost(&g_abl_srow_h, kAblRows * sizeof(float)));
        for (int i = 0; i < kAblRows; ++i) g_abl_srow_h[i] = 1.0f;   // (until a scheduler says otherwise: all)
        CU(cudaMemcpy(g_abl_srow, g_abl_srow_h, kAblRows * sizeof(float), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "ablate: %s, scale %g, visits %d:%d%s%s, decode tokens %d\n", p, (double) g_abl_s, g_abl_lo,
                     g_abl_hi, g_abl_c.empty() ? "" : ", mean targets", g_abl_decode ? "" : ", prompt only", g_abl_tokens);
    }
    if (dual()) {
        int p01 = 0, p10 = 0;
        CU(cudaDeviceCanAccessPeer(&p01, 0, 1));
        CU(cudaDeviceCanAccessPeer(&p10, 1, 0));
        if (p01 && p10) {
            CU(cudaSetDevice(0));
            CU(cudaDeviceEnablePeerAccess(1, 0));
            CU(cudaSetDevice(1));
            CU(cudaDeviceEnablePeerAccess(0, 0));
        }
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_ep_x, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_cp[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_ep_cp[1], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_done, cudaEventDisableTiming));
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_tp_h[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_tp_h[1], cudaEventDisableTiming));
        std::printf("%s over 2 GPUs (peer access %s)\n", g_tp ? "experts tensor-parallel" : "expert parallel",
                    p01 && p10 ? "on" : "off: copies through the host");
    }
    use_dev(0);
    g_overlap = !getenv("IK2_OVERLAP") || std::atoi(getenv("IK2_OVERLAP"));
    for (auto& e : g_ring) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : g_host_fence_ev) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    // (off by default: on an RTX PRO 6000 node's Xeon 6737P an NVFP4 expert takes 0.73 ms on 7 threads against 0.33 ms
    //  over PCIe, and the lane measured 16.4 against 16.8 tok/s - IK2_CPU=1 to try it)
    if (env_enabled("IK2_CPU")) {
        if (!ik2::cpu::available())
            std::fprintf(stderr, "tintero: warning: IK2_CPU requires AVX-512 support. CPU expert execution is disabled.\n");
        else if (threads > 1 && n_gpu == 1)
            g_pool = new ik2::cpu::Pool(threads - 1);
    }
    if (getenv("IK2_UP_MS")) g_t_up = std::atof(getenv("IK2_UP_MS")) * 1e-3;
    g_cpu_lazy = !getenv("IK2_CPU_LAZY") || std::atoi(getenv("IK2_CPU_LAZY"));
    if (n_gpu > 1 && getenv("IK2_DENSE")) die("IK2_DENSE with --gpus > 1");

    // Do the experts all fit in VRAM beside the dense weights and the K / V cache (Inkling-2-Mini's 14.7 GiB on a 24 GB
    // card)?  Then they all stay there: the dense weights are kept as the GGUF's blocks unless IK2_DENSE says otherwise
    // (half an FP16 copy's bytes, a token's products straight over them) and tokens take the resident path
    // (IK2_FAST=0: off; IK2_GRAPH=0: its launches one by one instead of a CUDA graph a token).
    const bool resident_only = getenv("IK2_RESIDENT_ONLY") && atoi(getenv("IK2_RESIDENT_ONLY"));
    gpu_served = getenv("IK2_GPU_SERVED") && atoi(getenv("IK2_GPU_SERVED"));
    if (gpu_served && (resident_only || n_gpu != 1 || g_pool))
        die("IK2_GPU_SERVED requires one GPU, pinned experts and a partial cache");
    if (gpu_served && batch_width > 1)
        die("IK2_GPU_SERVED requires IK2_BATCH=1 (batched serving requires resident experts)");
    if (resident_only && n_gpu != 1) die("IK2_RESIDENT_ONLY requires one GPU");
    g_graph = !(getenv("IK2_GRAPH") && !std::atoi(getenv("IK2_GRAPH")));
    g_block = !(getenv("IK2_BLOCK") && !std::atoi(getenv("IK2_BLOCK")));
#ifdef STRATA_USE_HIP
    g_attn_mma = getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 0;
    if (g_attn_mma < 0 || g_attn_mma > 3) die("IK2_ATTN_MMA expects 0, 1, 2 or 3");
    g_mma_split = k::attn_decode_mma_blocks(c.KV);
#else
    g_attn_mma = c.H / c.KV <= 8 ? (getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 1) : 0;
    g_mma_split = k::attn_decode_mma_blocks(c.KV);
#endif
    if (n_gpu == 1 && getenv("IK2_KV_MANAGED") && atoi(getenv("IK2_KV_MANAGED"))) {
        int concurrent = 0;
        CU(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0));
        if (!concurrent) die("IK2_KV_MANAGED requires concurrent managed memory");
        g_kv_managed = true;
        std::printf("global KV: on-demand managed pages, sliding KV in VRAM\n");
    }
    const bool use_kv_slabs =
#ifdef STRATA_USE_HIP
        n_gpu == 1 && cache_slots == 1 && batch_width == 1 && byte_cache(false) && !g_kv_managed &&
        ctx > k::kKvSlabTokens && (!getenv("IK2_KV_SLABS") || atoi(getenv("IK2_KV_SLABS")));
#else
        false;
#endif
#ifndef STRATA_USE_HIP
    {
        size_t global_kv_max = 0;
        for (int l = 0; l < c.n_layer; ++l) {
            if (!c.sliding[l]) {
                global_kv_max += (l >= c.core0 && l < c.core1 ? c.n_pass : 1) *
                                 (size_t)ctx * kv_row_bytes(c.KV * c.D, false) * 2;
            }
        }
        const bool vmm_eligible = (n_gpu == 1 && cache_slots == 1 && batch_width == 1 && !g_kv_managed && ctx > 4096);
        const bool vmm_ok = vmm_eligible && qwen4::ElasticBuf::supported(0);
        if (const char* v = getenv("IK2_KV_VMM")) {
            g_kv_vmm_enabled = vmm_ok && std::atoi(v) != 0;
        } else {
            g_kv_vmm_enabled = vmm_ok && (global_kv_max > (size_t(64) << 20));
        }
        if (g_kv_vmm_enabled) {
            g_kv_vmm_floor = std::min(ctx, 4096);
            g_kv_vmm_mapped = g_kv_vmm_floor;
            g_kv_vmm_max_ctx = ctx;
        }
    }
#endif
    const auto query_device_vram = [&](int d, bool log_clamps) -> ik2::memplan::DeviceMemoryInfo {
        use_dev(d);
        size_t fr_q = 0, tot_q = 0;
        CU(cudaMemGetInfo(&fr_q, &tot_q));
        ik2::memplan::DeviceMemoryInfo info{};
        info.free_bytes = fr_q;
        info.total_bytes = tot_q;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        {
            // On Windows WDDM, cudaMemGetInfo can omit VRAM held by other desktop processes or
            // another running instance, which would spill into Shared GPU Memory. Clamp via NVML.
            char pci_id[64] = {};
            if (cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), d) != cudaSuccess) pci_id[0] = '\0';
            const size_t nvml_free = ik2::tier::query_win32_nvml_free_vram(pci_id, (unsigned int)d);
            if (nvml_free > 0 && nvml_free < info.free_bytes) {
                if (log_clamps) {
                    std::fprintf(stderr,
                                 "tintero: [vram-guard] clamping CUDA free VRAM %.2f GiB -> NVML physical free %.2f GiB\n",
                                 info.free_bytes / 1073741824.0, nvml_free / 1073741824.0);
                }
                info.free_bytes = nvml_free;
                info.clamped_nvml = true;
            }
        }
#elif defined(_WIN32) && defined(STRATA_USE_HIP)
        {
            const bool dxgi_clamp = !getenv("IK2_DXGI_CLAMP") || atoi(getenv("IK2_DXGI_CLAMP"));
            const auto dxgi = ik2::tier::query_win32_dxgi_vram(0x1002u);
            if (dxgi.budget > 0) {
                if (log_clamps) {
                    std::printf("DXGI VRAM: budget %.2f GiB, process %.2f GiB, %.2f GiB free (dedicated %.1f GiB)\n",
                                dxgi.budget / 1073741824.0, dxgi.usage / 1073741824.0, dxgi.avail / 1073741824.0,
                                dxgi.dedicated / 1073741824.0);
                }
                if (dxgi_clamp && dxgi.avail < info.free_bytes) {
                    info.free_bytes = dxgi.avail;
                    info.clamped_dxgi = true;
                }
            }
        }
#else
        (void)log_clamps;
#endif
        if (vram_limit != SIZE_MAX) {
            info.free_bytes = std::min(info.free_bytes, vram_limit);
            info.total_bytes = std::min(info.total_bytes, vram_limit);
        }
        return info;
    };
    const auto host_ram_info = ik2::tier::query_host_ram();
    size_t host_ram_budget = ram_limit_set ? ram_limit : ik2::tier::default_host_ram_budget(host_ram_info);
    const bool force_tier_store = getenv("IK2_TIER_STORE") && std::atoi(getenv("IK2_TIER_STORE"));
    std::vector<ik2::memplan::DeviceMemoryInfo> initial_dev_mem(n_gpu);
    for (int d = 0; d < n_gpu; ++d) initial_dev_mem[d] = query_device_vram(d, d == 0);
    use_dev(0);

    const auto transcode_mode = ik2::coda::parse_mode(getenv("IK2_TRANSCODE_CODA"));
    if (transcode_mode == ik2::coda::Mode::Invalid)
        die("IK2_TRANSCODE_CODA expects off, auto, nvfp4 or iq4");

    // two layouts: llama.cpp PR #32187's (ref/inkling2.py's: the short convs folded, gate and up apart) and unsloth's
    // "GGUF_shard_rewrite" one that llama.cpp's master reads (names of its own, the convs' residual and scale outside
    // their weights, gate and up fused - gate's rows first - with one scale): the second's folded here as it loads
    const bool rw = S.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    auto nm = [&](const std::string& b, const char* old_name) -> std::string {
        static const std::map<std::string, std::string> m = {
            {"attn_r.weight", "attn_rel.weight"}, {"attn_r_clip.weight", "attn_rel_clip.weight"},
            {"attn_rel_proj.weight", "attn_rel_bias.weight"}, {"attn_res_score.weight", "attn_res_query.weight"},
            {"ffn_res_score.weight", "ffn_res_query.weight"}, {"output_res_score.weight", "output_res_query.weight"},
            {"attn_q_in_norm.weight", "attn_q_inp_norm.weight"}, {"attn_k_in_norm.weight", "attn_k_inp_norm.weight"},
            {"attn_v_in_norm.weight", "attn_v_inp_norm.weight"}, {"shortconv_k.weight", "attn_k_conv.weight"},
            {"shortconv_v.weight", "attn_v_conv.weight"}, {"shortconv_attn.weight", "attn_post_conv.weight"},
            {"shortconv_mlp.weight", "ffn_post_conv.weight"}, {"shortconv_k_dyn.weight", "attn_k_conv_proj.weight"},
            {"shortconv_v_dyn.weight", "attn_v_conv_proj.weight"}};
        auto it = m.find(old_name);
        return b + (rw && it != m.end() ? it->second : std::string(old_name));
    };

    // the dense weights & expert metadata
    const size_t C = c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D;
    M.L.resize(c.n_layer);
    // a conv's weights [C'][4] with the residual (tap 3: the current token) and the output scale folded in
    auto conv_w = [&](const std::string& b, const char* n, size_t Cc, bool dynamic) -> float* {
        auto w = host_f32(S, nm(b, n), Cc * 4);
        if (rw) {
            const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
            for (size_t i = 0; i < Cc; ++i) {
                for (int j = 0; j < 4; ++j) w[i * 4 + j] *= sc;
                w[i * 4 + 3] += sc;
            }
        }
        return dev_f32(w);
    };
    auto dyn_host = [&](const std::string& b, const char* n) -> std::vector<float> {
        auto w = host_f32(S, nm(b, n), (size_t) c.KV * 4 * C);
        if (rw)
            for (auto& x : w) x *= 1.0f / std::sqrt(9.0f);
        return w;
    };
    std::vector<ik2::ParsedLora> lora_stack;
    int max_lora_rank = 0;
    bool startup_lora_experts = false;
    if (!lora_args.empty()) {
        try {
            lora_stack = ik2::load_lora_stack(lora_args, arch_name, c.n_layer,
                                              {(int) C, (int) HD, (int) KD, c.F, c.E});
        } catch (const std::exception& e) {
            die(e.what());
        }
        // The routed experts' delta is wired on the unfused one-GPU paths (both CUDA and HIP).
        startup_lora_experts = std::any_of(lora_stack.begin(), lora_stack.end(),
                                           [](const ik2::ParsedLora& item) { return item.has_experts(); });
        if (startup_lora_experts) {
#ifdef STRATA_USE_HIP
            if (getenv("IK2_EXPERT_MMA") && std::atoi(getenv("IK2_EXPERT_MMA")))
                die("--lora: the experts' adapter cannot ride the tensor-core decode (IK2_EXPERT_MMA)");
#endif
            if (g_tp || g_ep)
                die("--lora: the routed experts' adapter needs the one-GPU expert paths (IK2_TP / IK2_EP off)");
            // Every expert path that fuses the activation (the grouped block / verify kernels) steps aside for the
            // adapter, so a decode window (--draft, IK2_BATCH > 1) takes the flat per-pick route that applies both
            // expert groups.  Say so once, so a window can never look attention-only in a log.
            std::fprintf(stderr, "expert adapter: block / verify windows and batched slots take the flat expert route"
                                 " (all 7 groups applied)\n");
        }
    }
    std::printf("layout: %s\n", rw ? "GGUF_shard_rewrite tensor layout" : "llama.cpp PR #32187");

    struct RawExpertMeta {
        int ty[3] = {0, 0, 0};
        size_t eb[3] = {0, 0, 0};
        size_t stride[3] = {0, 0, 0};
        std::vector<float> scale[3];
    };
    std::vector<RawExpertMeta> raw_exp_meta(c.n_layer);
    std::vector<ik2::coda::LayerQuantSummary> quant_summary(c.n_layer);
    size_t raw_host_total = 0;
    std::vector<ExpJob> exp_jobs;
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        // the experts: (role tensor, its roles); a fused gate_up is gate's F rows then up's, an expert's 2 F rows
        std::vector<std::pair<std::string, std::vector<int>>> parts;
        if (rw) parts = {{"gate_up", {0, 1}}, {"down", {2}}};
        else parts = {{"gate", {0}}, {"up", {1}}, {"down", {2}}};
        for (const auto& pr : parts) {
            const std::string n = b + "ffn_" + pr.first + "_exps.weight";
            const auto* ti = S.info(n);
            if (!ti) die("no " + n);
            const int nr = (int) pr.second.size();
            if (ti->elements() != (uint64_t) c.E * c.F * C * nr) die(n + ": shape");
            if (!k::block_values((int) ti->type)) die(n + ": type " + ti->type_name() + " not decoded here");
            if (C % k::block_values((int) ti->type) || c.F % k::block_values((int) ti->type))
                die(n + ": a row is not whole " + ti->type_name() + " blocks");
            const size_t per = tensor_bytes(*ti) / c.E;
            std::vector<float> sc;
            const std::string sn = b + "ffn_" + pr.first + "_exps.scale";
            if (S.info(sn)) sc = host_f32(S, sn, c.E);
            else if (ti->type == k::kNVFP4) die(n + ": NVFP4 without its .scale");
            for (int i = 0; i < nr; ++i) {
                const int r = pr.second[i];
                Ly.ty[r] = (int) ti->type;
                Ly.eb[r] = per / nr;
                Ly.stride[r] = per;
                Ly.scale[r] = sc;
                raw_exp_meta[l].ty[r] = Ly.ty[r];
                raw_exp_meta[l].eb[r] = Ly.eb[r];
                raw_exp_meta[l].stride[r] = Ly.stride[r];
                raw_exp_meta[l].scale[r] = sc;
                quant_summary[l].ty[r] = Ly.ty[r];
                quant_summary[l].eb[r] = Ly.eb[r];
            }
            raw_host_total += tensor_bytes(*ti);
            exp_jobs.push_back({l, n, pr.second});
        }
    }
    const auto coda_plan = ik2::coda::detect_coda_plan(quant_summary, c.E, (int)C, c.F, transcode_mode);
    if (!coda_plan.error.empty()) die(coda_plan.error);

    // Validate KV flags early so invalid combinations and memory shortfalls fail before any heavy allocation.
    const bool paged_kv = getenv("IK2_PAGED_KV") && atoi(getenv("IK2_PAGED_KV"));
    std::unique_ptr<BatchPages> batch_pages;
    if (const char* value = getenv("IK2_BATCH_PREFIX"); value && *value && std::strcmp(value, "off")) {
#ifdef STRATA_USE_HIP
        namespace bp = ik2::batch_prefix;
        const auto env = [](const char* key) { const char* p = std::getenv(key); return p ? p : ""; };
        const std::string_view scope = env("TINTERO_PREFIX_SCOPE");
        const std::string_view arch = hip_props.gcnArchName;
        if (scope.size() != 64 || scope.find_first_not_of("0123456789abcdef") != std::string_view::npos)
            die("IK2_BATCH_PREFIX requires a dedicated, authenticated TINTERO_PREFIX_SCOPE worker");
        if (arch.substr(0, arch.find(':')) != "gfx1201" || batch_width < 2 || batch_width > 8 ||
            chunk != bp::chunk || ctx % bp::slab || !slot_park_mib || slot_disk_mib ||
            c.n_visit != bp::visits || !bp::supported_visits(c.sliding, c.core0, c.core1, c.n_pass) ||
            c.C != 2304 || c.KV != 8 || c.D != 128 || c.H != 24 ||
            c.window != bp::chunk || g_kv_precision != KVPrecision::fp8 || g_kv_managed || paged_kv ||
            env_enabled("IK2_KV_SLABS") || !g_flash || g_attn_mma != 3 || !env_enabled("IK2_DECODE_SUBWAVE") ||
            (getenv("IK2_RELB") && !env_enabled("IK2_RELB")) || std::strcmp(env("ROCBLAS_USE_HIPBLASLT"), "0"))
            die("IK2_BATCH_PREFIX requires gfx1201 Mini, IK2_BATCH=2..8, --chunk 1024, 2048-aligned context per "
                "slot, IK2_SLOT_PARK_MIB>0, linear FP8, flash, MMA=3, subwave decode and ROCBLAS_USE_HIPBLASLT=0");
        if (batch_draft || live_lora || !lora_args.empty() || !g_abl_r.empty() || point_step || g_sparse_decode ||
            env_enabled("IK2_SUFFIX") || *env("TINTERO_PREFIX_PERSIST_DIR"))
            die("IK2_BATCH_PREFIX excludes draft, LoRA, ablation, suffix, sparse attention and persistent prefixes");
        try {
            std::ifstream input(env("IK2_BATCH_PREFIX_FILE"));
            bp::Options opts;
            opts.mode = bp::parse_mode(value);
            if (const char* p = getenv("IK2_BATCH_PREFIX_POLICY"); p && std::strcmp(p, "lru"))
                die("IK2_BATCH_PREFIX_POLICY only supports lru");
            if (const char* p = getenv("IK2_BATCH_PREFIX_TTL")) opts.ttl = bp::parse_ttl(p);
            opts.budget = slot_park_mib << 20;
            opts.trace = env_enabled("IK2_SLOT_TRACE");
            if (const char* p = getenv("IK2_BATCH_PREFIX_DEVICE_MIB"))
                opts.pool_pages = bp::pool_pages(p, ctx, batch_width, BatchPages::page_bytes >> 20);
            if (vram_limit != SIZE_MAX && !opts.pool_pages)
                die("use IK2_BATCH_PREFIX_DEVICE_MIB with an explicit --vram-gb limit");
            batch_pages = std::make_unique<BatchPages>(opts, batch_width, input, ctx, c.n_vocab);
        } catch (const std::exception& e) { die(e.what()); }
#else
        die("IK2_BATCH_PREFIX requires HIP on gfx1201");
#endif
    }
#ifdef STRATA_USE_HIP
    if (g_sparse_decode && (!byte_cache(false) || (paged_kv && !packed_cache(false)) || c.D != 128 || g_attn_mma != 3))
        die("IK2_SPARSE_DECODE on HIP requires quantized global KV (fp8/fp4/fp4-global) and IK2_ATTN_MMA=3 with 128-wide heads");
#else
    if (g_sparse_decode && (paged_kv || !byte_cache(false) || c.D != 128 || g_attn_mma != 3))
        die("IK2_SPARSE_DECODE requires token-major quantized global KV (fp8/fp8-global/fp4-global) and IK2_ATTN_MMA=3 with 128-wide heads");
#endif
    if (packed_cache(false) && c.D != 128)
        die("FP4 KV requires 128-wide heads");
    if (paged_kv && (!byte_cache(false) || c.D != 128)) die("IK2_PAGED_KV requires quantized global KV with 128-wide heads");
    const auto* out_w_ti = S.info("output.weight");
    if (!out_w_ti) die("no tensor output.weight");
    c.n_rows = (int) (out_w_ti->elements() / C);

    bool use_head_bitplane = false;
    bool use_head_bitplane_split = false;

    // Precompute drafter VRAM and dense/LoRA estimates used by both coda auto-fit and the pre-load memory check.
    size_t drafter_vram_est = 0;
    if (!draft_path.empty()) {
        try {
            const auto st = ik2::draft::st_open(draft_path);
            bool is_df2 = false;
            size_t raw_st_bytes = 0;
            for (const auto& kv : st.t) {
                raw_st_bytes += static_cast<size_t>(kv.second.end - kv.second.begin);
                if (kv.first.find("dflash") != std::string::npos || kv.first.find("fc.weight") != std::string::npos)
                    is_df2 = true;
            }
            if (is_df2) {
                const char* q = getenv("IK2_DFLASH2_QUANT");
                const std::string qmode = q ? q : "q8";
                if (qmode == "q4") drafter_vram_est = raw_st_bytes * 35 / 100;
                else if (qmode == "bf16") drafter_vram_est = raw_st_bytes;
                else drafter_vram_est = raw_st_bytes * 55 / 100;
            } else {
                const int dctx = getenv("IK2_DRAFT_CTX") ? std::atoi(getenv("IK2_DRAFT_CTX")) : ctx;
                const size_t kv_pos = static_cast<size_t>(std::max(0, std::min(ctx, dctx)));
                const size_t kv_mult = (batch_width == 1 && cache_slots > 1 && !slot_park_host)
                                           ? static_cast<size_t>(cache_slots)
                                           : static_cast<size_t>(batch_width);
                drafter_vram_est = raw_st_bytes + kv_pos * 4096 * kv_mult;
            }
        } catch (...) {
            drafter_vram_est = 0;
        }
    }

    const bool gate_q8 = env_enabled("IK2_GATE_Q8");

    const bool flash_only = g_flash && (!getenv("IK2_RELB") || atoi(getenv("IK2_RELB")));
    const bool use_relb = !getenv("IK2_RELB") || std::atoi(getenv("IK2_RELB"));
    const bool served_arena = !(getenv("IK2_SERVED_ARENA") && !std::atoi(getenv("IK2_SERVED_ARENA")));
    const bool served_overlap = ServedExperts::overlap_enabled();
    const bool served_core_want = c.n_pass > 1 && getenv("IK2_SERVED_CORE") && std::atoi(getenv("IK2_SERVED_CORE"));
    const char* fast_load_env = getenv("IK2_FAST_LOAD");
#ifdef STRATA_USE_HIP
    const bool plan_fast_load = fast_load_env && std::atoi(fast_load_env) != 0;
    constexpr int kMaxSuffix = 512;
#else
    const bool plan_fast_load = !fast_load_env || std::atoi(fast_load_env) != 0;
    constexpr int kMaxSuffix = 128;
#endif
    const char* group_moe_env = getenv("IK2_BATCH_GROUP_MOE");
    const bool plan_batch_group = batch_draft || (batch_width > 1 && group_moe_env && std::atoi(group_moe_env));
    const double ep_share = getenv("IK2_EP_SPLIT") ? std::atof(getenv("IK2_EP_SPLIT")) : 0.5;
    const size_t embd_bytes = S.info("token_embd.weight") ? tensor_bytes(*S.info("token_embd.weight")) : 0;

    auto compute_dense_and_lora_vram = [&](bool dense_q8_flag, bool fast_flag,
                                           std::vector<size_t>& dense_vram_gpu,
                                           std::vector<size_t>& lora_vram_gpu,
                                           int& plan_max_lora_rank) {
        dense_vram_gpu.assign(n_gpu, 0);
        lora_vram_gpu.assign(n_gpu, 0);
        plan_max_lora_rank = 0;
        const bool compact_gates = !gate_q8 && fast_flag && env_enabled("IK2_GATE_BF16");
        auto dense_mat_bytes = [&](const std::string& name) -> size_t {
            const auto* ti = S.info(name);
            if (!ti) return 0;
            return dense_q8_flag ? tensor_bytes(*ti) : static_cast<size_t>(ti->elements()) * sizeof(uint16_t);
        };
        dense_vram_gpu[0] += C * sizeof(float);  // token_embd_norm.weight
        for (int l = 0; l < c.n_layer; ++l) {
            const int ld = dual() ? 0 : l * n_gpu / c.n_layer;
            const std::string b = "blk." + std::to_string(l) + ".";
            size_t lb = 0;
            lb += dense_mat_bytes(b + "attn_q.weight");
            lb += dense_mat_bytes(b + "attn_k.weight");
            lb += dense_mat_bytes(b + "attn_v.weight");
            lb += dense_mat_bytes(nm(b, "attn_r.weight"));
            lb += dense_mat_bytes(b + "attn_gate.weight");
            lb += dense_mat_bytes(b + "attn_output.weight");
            lb += static_cast<size_t>(c.H) * C * sizeof(uint16_t);  // sink16 (or fused)
            if (!c.sliding[l]) lb += 2 * static_cast<size_t>(c.KV) * 4 * C * sizeof(uint16_t);  // sc_k/v_dyn16
            lb += static_cast<size_t>(c.E) * C * sizeof(uint16_t);  // router16
            lb += static_cast<size_t>(c.E) * sizeof(float);         // probs_b
            lb += (c.sliding[l] ? 2 : 4) * C * sizeof(float);       // ffn_norm + attn norms
            lb += (HD + static_cast<size_t>(c.H) * c.d_rel) * sizeof(float);  // q_clip, r_clip
            const int ext = c.sliding[l] ? c.extent_swa : c.extent;
            lb += static_cast<size_t>(ext) * c.d_rel * sizeof(float);  // rel_proj
            if (l > 0) {
                if (const auto* rti = S.info(nm(b, "attn_res_score.weight")))
                    lb += static_cast<size_t>(rti->elements()) * sizeof(float);
            }
            lb += C * sizeof(float);  // ffn_res_score
            lb += (2 * KD + 2 * C) * 4 * sizeof(float);  // shortconvs
            for (int r = 0; r < 3; ++r)
                if (!M.L[l].scale[r].empty()) lb += M.L[l].scale[r].size() * sizeof(float);
            if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {
                const size_t gate_bytes = gate_q8
                                              ? ik2::loop_q8::layer_q8_bytes(c.rank, C)
                                              : (ik2::loop_q8::layer_f32_bytes(c.rank, C) +
                                                 (compact_gates ? ik2::loop_q8::layer_bf16_bytes(c.rank, C) : 0));
                lb += gate_bytes + 4 * C * sizeof(float);
                if (l == c.core1 - 1) lb += static_cast<size_t>(n_core) * 4 * C * sizeof(float);  // lp_query_all
            }
            dense_vram_gpu[ld] += lb;

            for (const ik2::ParsedLora& item : lora_stack) {
                const ik2::LayerLora& L = item.layers[l];
                const ik2::LoraPair* attn[5] = {&L.q, &L.k, &L.v, &L.o, &L.gate};
                const ik2::ExpertPair* exps[2] = {&L.gate_up, &L.down};
                for (int i = 0; i < 5; ++i) {
                    if (!attn[i]->present() || attn[i]->scale == 0.0f) continue;
                    if (!attn[i]->half && attn[i]->rank > 8) plan_max_lora_rank = std::max(plan_max_lora_rank, attn[i]->rank);
                    lora_vram_gpu[ld] += (attn[i]->a->elements() + attn[i]->b->elements()) * (attn[i]->half ? 2 : 4);
                }
                for (int i = 0; i < 2; ++i) {
                    if (!exps[i]->present() || exps[i]->scale == 0.0f) continue;
                    lora_vram_gpu[ld] += (exps[i]->a->elements() + exps[i]->b->elements()) * (exps[i]->half ? 2 : 4);
                }
            }
        }
        const int out_dev = dual() ? 0 : (c.n_layer - 1) * n_gpu / c.n_layer;
        dense_vram_gpu[out_dev] += dense_mat_bytes("output.weight");
        if (dense_q8_flag) dense_vram_gpu[out_dev] += (2 * HD + 2 * KD + static_cast<size_t>(c.H) * c.d_rel) * C * sizeof(uint16_t);
        dense_vram_gpu[out_dev] += 2 * C * sizeof(float);  // output_norm, output_res_score
    };

    auto build_plan_inputs = [&](int d, bool fits_flag, bool gpu_served_flag, bool host_mmap_flag,
                                 bool use_host_store_flag, bool dense_q8_flag, bool fast_flag,
                                 const std::vector<ik2::memplan::LayerMemorySpec>& layer_specs,
                                 const std::vector<size_t>& dense_vram_gpu,
                                 const std::vector<size_t>& lora_vram_gpu,
                                 int plan_max_lora_rank,
                                 bool tc_active, int tc_target, int tc_layers) {
        int plan_suffix = 0;
        if (getenv("IK2_SUFFIX") && n_gpu == 1 && fast_flag && draft_path.empty()) {
            const int sw = std::min({std::max(0, atoi(getenv("IK2_SUFFIX"))), chunk, kMaxSuffix});
            if (sw >= 8) plan_suffix = sw;
        }
        ik2::memplan::MemoryPlanInputs pin_in{};
        pin_in.n_layer = c.n_layer;
        pin_in.n_visit = c.n_visit;
        pin_in.n_pass = c.n_pass;
        pin_in.core0 = c.core0;
        pin_in.core1 = c.core1;
        pin_in.rank = c.rank;
        pin_in.C = c.C;
        pin_in.H = c.H;
        pin_in.KV = c.KV;
        pin_in.D = c.D;
        pin_in.E = c.E;
        pin_in.K = c.K;
        pin_in.F = c.F;
        pin_in.window = c.window;
        pin_in.d_rel = c.d_rel;
        pin_in.extent = c.extent;
        pin_in.extent_swa = c.extent_swa;
        pin_in.block = c.block;
        pin_in.n_vocab = c.n_vocab;
        pin_in.n_rows = c.n_rows;
        pin_in.layers = layer_specs;
        pin_in.n_gpu = n_gpu;
        pin_in.gpu_index = d;
        pin_in.dual_ep = g_ep;
        pin_in.dual_tp = g_tp;
        pin_in.ep_share = ep_share;
        pin_in.dense_vram_bytes = dense_vram_gpu[d];
        pin_in.lora_vram_bytes = lora_vram_gpu[d];
        pin_in.drafter_vram_bytes = (d == 0) ? drafter_vram_est : 0;
        pin_in.embd_bytes = embd_bytes;
        pin_in.ctx = ctx;
        pin_in.user_ctx = user_ctx;
        pin_in.chunk = chunk;
        pin_in.batch_width = batch_width;
        pin_in.batch_rows = batch_rows;
        pin_in.cache_slots = cache_slots;
        pin_in.slot_park_host = slot_park_host;
        pin_in.slot_park_mib = slot_park_mib;
        pin_in.slot_disk_mib = slot_disk_mib;
        pin_in.kv_format = kv_format_name();
        pin_in.kv_row_bytes_sliding = kv_row_bytes(KD, true);
        pin_in.kv_row_bytes_global = kv_row_bytes(KD, false);
        pin_in.kv_managed = g_kv_managed;
        pin_in.kv_paged = paged_kv;
#ifndef STRATA_USE_HIP
        pin_in.kv_vmm_enabled = g_kv_vmm_enabled;
        pin_in.kv_vmm_floor = g_kv_vmm_floor;
        pin_in.kv_vmm_granularity = g_kv_vmm_enabled ? qwen4::ElasticBuf::min_granularity(0) : (size_t(2) << 20);
#endif
        pin_in.kv_slabs_enabled = use_kv_slabs;
        if (batch_pages) {
            pin_in.batch_global_bytes = batch_pages->reserved();
            // The grouped checkpoint store pins host payloads independently of slot exchange.
            pin_in.batch_host_bytes = batch_pages->options.budget;
            pin_in.batch_table_bytes = size_t(ctx / BatchPages::slab) * batch_width * BatchPages::planes * sizeof(void*);
        }
        pin_in.kv_slab_tokens = k::kKvSlabTokens;
        pin_in.dense_q8 = dense_q8_flag;
        pin_in.gate_q8 = gate_q8;
        pin_in.fast_want = fast_flag;
        pin_in.flash_only = flash_only;
        pin_in.use_relb = use_relb;
        pin_in.sparse_decode = g_sparse_decode;
        pin_in.byte_cache_global = byte_cache(false);
#ifdef STRATA_USE_HIP
        pin_in.is_hip = true;
#endif
#ifdef _WIN32
        pin_in.is_windows = true;
#endif
        pin_in.fits_all_experts = fits_flag;
        pin_in.resident_only = resident_only;
        pin_in.gpu_served = gpu_served_flag;
        pin_in.served_arena = served_arena;
        pin_in.served_stage = gpu_served_flag && !(getenv("IK2_SERVED_STAGE") && !std::atoi(getenv("IK2_SERVED_STAGE")));
        pin_in.served_core_pinned = served_core_want;
        pin_in.served_overlap = served_overlap;
        pin_in.use_host_store = use_host_store_flag;
        pin_in.host_mmap = host_mmap_flag;
        pin_in.has_cpu_pool = g_pool != nullptr;
        pin_in.serve_mode = serve;
        pin_in.has_drafter = !draft_path.empty();
        pin_in.managed_experts = g_managed_experts;
        pin_in.use_fast_load = plan_fast_load;
        pin_in.suffix_window = plan_suffix;
        pin_in.max_lora_rank = plan_max_lora_rank;
        pin_in.lora_experts = startup_lora_experts || live_lora;
        if (const char* v = getenv("IK2_RG_SLOTS")) pin_in.rg_slots_want = std::atoi(v);
        const size_t fr_d = initial_dev_mem[d].free_bytes;
        int t_sup_est = ((n_gpu == 1 || dual()) && draft_path.empty() && c.n_pass == 1 && !fast_flag && fr_d >= (20ULL << 30))
                            ? (fr_d >= (60ULL << 30) ? 16384 : 4096)
                            : 0;
        if (t_sup_est > 0 && getenv("IK2_SUP")) t_sup_est = std::max(std::max(batch_rows, chunk), std::atoi(getenv("IK2_SUP")));
        pin_in.t_sup = t_sup_est;
#ifdef STRATA_USE_HIP
        pin_in.head_rows = (plan_suffix >= 32) ? std::min(64, plan_suffix / 16 * 16) : 1;
#else
        pin_in.head_rows = 1;
#endif
        pin_in.batch_group_moe = plan_batch_group;
        pin_in.cand_scratch_ints = k::cand_scratch(c.n_vocab);
        pin_in.transcode_coda = tc_active;
        pin_in.transcode_coda_target = tc_target;
        pin_in.transcode_coda_layers = tc_layers;
        pin_in.vram_limit = vram_limit;
        pin_in.cache_limit = cache_limit;
        pin_in.ram_limit = ram_limit;
        pin_in.ram_limit_set = ram_limit_set;
        pin_in.host_ram_budget = host_ram_budget;
        if (const char* v = getenv("IK2_VRAM_MARGIN_MIB"); v && *v) {
            pin_in.has_vram_margin_override = true;
            pin_in.vram_margin_override = static_cast<size_t>(std::max(0LL, std::atoll(v))) << 20;
        }
        if (const char* v = getenv("IK2_RAM_MARGIN_MIB"); v && *v) {
            pin_in.has_ram_margin_override = true;
            pin_in.ram_margin_override = static_cast<size_t>(std::max(0LL, std::atoll(v))) << 20;
        }
        return pin_in;
    };

    const bool dense_planar_q8 = [&] {
        if ((c.C % 128) != 0 || ((c.H * c.D) % 128) != 0) return false;
        auto is_q8 = [&](const std::string& name) {
            const auto* ti = S.info(name);
            return ti && static_cast<int>(ti->type) == k::kQ8_0;
        };
        if (!is_q8("output.weight")) return false;
        for (int l = 0; l < c.n_layer; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            if (!is_q8(b + "attn_q.weight") || !is_q8(b + "attn_k.weight") || !is_q8(b + "attn_v.weight") ||
                !is_q8(nm(b, "attn_r.weight")) || !is_q8(b + "attn_gate.weight") || !is_q8(b + "attn_output.weight"))
                return false;
        }
        return true;
    }();

    bool fits = false;
    bool transcode_active = false;
    std::vector<bool> layer_transcoded(c.n_layer, false);
    size_t host_total = raw_host_total;
    const char* dense_env = getenv("IK2_DENSE");
    const bool dense_env_set = dense_env && *dense_env;
    const bool dense_q8_requested = g_dense_q8;
    const auto configure_decode = [&] {
        g_dense_q8 =
            ik2::memplan::should_use_dense_q8(dense_q8_requested, dense_env_set, fits, gpu_served, dense_planar_q8);
        g_fast_want = (fits || gpu_served) && g_dense_q8 && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")));
        if (gpu_served && !g_fast_want) die("IK2_GPU_SERVED requires planar dense weights and fast decode");
        if (resident_only && !g_fast_want) die("resident-only loading: the model, KV cache and requested expert budget must fit on the GPU with planar dense weights");
        g_managed_experts = !gpu_served && g_fast_want && g_kv_managed && getenv("IK2_TIER") && atoi(getenv("IK2_TIER"));
    };

    auto apply_coda_metadata = [&](bool enable) {
        transcode_active = enable;
        layer_transcoded.assign(c.n_layer, false);
        host_total = raw_host_total;
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            for (int r = 0; r < 3; ++r) {
                Ly.ty[r] = raw_exp_meta[l].ty[r];
                Ly.eb[r] = raw_exp_meta[l].eb[r];
                Ly.stride[r] = raw_exp_meta[l].stride[r];
                Ly.scale[r] = raw_exp_meta[l].scale[r];
            }
        }
        if (!enable || !coda_plan.eligible()) return;
        for (int l = coda_plan.coda_start; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            layer_transcoded[l] = true;
            for (int r = 0; r < 3; ++r) {
                Ly.ty[r] = coda_plan.target_type;
                Ly.eb[r] = coda_plan.target_role_bytes;
                Ly.stride[r] = coda_plan.target_slot_bytes;
                Ly.scale[r].clear();
            }
        }
        host_total = raw_host_total - coda_plan.savings_bytes;
    };

    if (n_gpu == 1 && !g_pool) {
        size_t exp_b_raw = 0, dense_b = 0, kv_b = 0;
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            if (!k::block_values((int) t.type)) continue;
            if (t.name.find("_exps.weight") != std::string::npos) exp_b_raw += tensor_bytes(t);
            else if (t.name != "token_embd.weight") dense_b += tensor_bytes(t);
        }
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t cap = c.sliding[l]
                                   ? (size_t) std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlockMax))
                                   : (size_t) (use_kv_slabs ? k::kKvSlabTokens
#ifndef STRATA_USE_HIP
                                                            : (g_kv_vmm_enabled ? g_kv_vmm_floor : ctx)
#else
                                                            : ctx
#endif
                                              );
            if ((!g_kv_managed && !(batch_pages && batch_pages->reserved())) || c.sliding[l])
                kv_b += (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * cap * kv_row_bytes(c.KV * c.D, c.sliding[l]) * 2;
        }
        kv_b *= (size_t) (slot_park_host ? 1 : cache_slots);   // parked slots keep their KV in host RAM
        if (batch_pages) kv_b += batch_pages->reserved() +
            size_t(ctx / BatchPages::slab) * batch_width * BatchPages::planes * sizeof(void*);
        const size_t fr0 = initial_dev_mem[0].free_bytes;
        // With resident-only loading the actual post-workspace budget decides how many experts fit.
        const size_t reserve = resident_only ? size_t{256} << 20 : size_t{3} << 29;
        const bool fits_raw = exp_b_raw + dense_b + kv_b + reserve <= fr0 && exp_b_raw <= cache_limit;
        fits = fits_raw;

        bool fits_tc = false;
        if (coda_plan.eligible() && !fits_raw) {
            const bool res_dense_q8 = dense_q8_requested || !getenv("IK2_DENSE");
            const bool res_fast = res_dense_q8 && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")));
            std::vector<size_t> probe_dense, probe_lora;
            int probe_lora_rank = 0;
            compute_dense_and_lora_vram(res_dense_q8, res_fast, probe_dense, probe_lora, probe_lora_rank);
            std::vector<ik2::memplan::LayerMemorySpec> probe_specs(c.n_layer);
            for (int l = 0; l < c.n_layer; ++l) {
                auto& sp = probe_specs[l];
                sp.dev = 0;
                sp.sliding = c.sliding[l];
                sp.is_core = c.n_pass > 1 && l >= c.core0 && l < c.core1;
                sp.visits = sp.is_core ? c.n_pass : 1;
                sp.raw_slot_bytes = raw_exp_meta[l].eb[0] + raw_exp_meta[l].eb[1] + raw_exp_meta[l].eb[2];
                sp.expert_type = raw_exp_meta[l].ty[0];
            }
            auto probe_in = build_plan_inputs(0, true, false, true, false, res_dense_q8, res_fast, probe_specs,
                                              probe_dense, probe_lora, probe_lora_rank, false, 0, 0);
            ik2::memplan::apply_coda_transcode(probe_in, coda_plan.target_type);
            fits_tc = ik2::memplan::can_fit_resident(probe_in, initial_dev_mem[0]);
        }

        if (coda_plan.eligible()) {
            if (transcode_mode == ik2::coda::Mode::Nvfp4 || transcode_mode == ik2::coda::Mode::Iq4Nl) {
                apply_coda_metadata(true);
                if (!fits_raw && fits_tc) fits = true;
            } else if (transcode_mode == ik2::coda::Mode::Auto) {
                if (!fits_raw && fits_tc) {
                    apply_coda_metadata(true);
                    fits = true;
                } else if (gpu_served && !fits_raw) {
                    apply_coda_metadata(true);
                }
            }
        }

        const size_t exp_b = transcode_active ? (exp_b_raw - coda_plan.savings_bytes) : exp_b_raw;
        if (gpu_served && !fits && (host_ram_budget < exp_b || force_tier_store)) {
            std::printf("host RAM budget %.1f GiB < %.1f GiB experts: switching from GPU-served decode to 3-tier VRAM / RAM / disk cache\n",
                        host_ram_budget / 1073741824.0, exp_b / 1073741824.0);
            gpu_served = false;
        }
        configure_decode();
        stage_cold = getenv("IK2_STAGE_COLD") && atoi(getenv("IK2_STAGE_COLD"));
        std::printf("experts %.1f GiB, dense weights %.1f GiB as blocks, K / V cache %.1f GiB, %.1f GiB free: %s\n",
                    exp_b / 1073741824.0, dense_b / 1073741824.0, kv_b / 1073741824.0, fr0 / 1073741824.0,
                    fits ? "every expert stays in VRAM"
                         : (host_ram_budget < exp_b || force_tier_store
                                ? "3-tier VRAM / RAM / disk expert cache"
                                : "the experts in host memory, a cache of them in VRAM"));
    } else if (coda_plan.eligible() &&
               (transcode_mode == ik2::coda::Mode::Nvfp4 || transcode_mode == ik2::coda::Mode::Iq4Nl)) {
        apply_coda_metadata(true);
    }
    if (n_gpu == 1 && g_pool) {
        configure_decode();
    }

    Pinned pin;
    bool host_mmap = getenv("IK2_HOST") ? std::string(getenv("IK2_HOST")) == "mmap" : g_fast_want && !gpu_served;
    if (gpu_served && host_mmap) die("IK2_GPU_SERVED requires IK2_HOST=pinned");

    const bool plan_use_host_store = !host_mmap && !gpu_served && !g_pool && !dual() &&
                                     (host_ram_budget < host_total || force_tier_store);
    if (plan_use_host_store && transcode_active) {
        std::fprintf(stderr,
                     "tintero: IK2_TRANSCODE_CODA disabled on 3-tier disk streaming (reads raw GGUF blocks directly)\n");
        apply_coda_metadata(false);
    }
    if (transcode_active) {
        std::printf("coda transcode: layers %d..%d Q8_0 -> %s (%.2f -> %.2f GiB, saving %.2f GiB; %.2f MiB/expert)\n",
                    coda_plan.coda_start, c.n_layer - 1, ik2::coda::type_name(coda_plan.target_type),
                    coda_plan.raw_coda_bytes / 1073741824.0, coda_plan.transcoded_coda_bytes / 1073741824.0,
                    coda_plan.savings_bytes / 1073741824.0, coda_plan.target_slot_bytes / 1048576.0);
        std::fflush(stdout);
    }

    std::string plan_info;
    // Pre-load VRAM and host RAM feasibility check (runs before pinning experts or uploading weights).
    {
        const bool precheck_enabled = !(getenv("IK2_PRECHECK") && !std::atoi(getenv("IK2_PRECHECK")));
        std::vector<size_t> dense_vram_gpu, lora_vram_gpu;
        int plan_max_lora_rank = 0;
        compute_dense_and_lora_vram(g_dense_q8, g_fast_want, dense_vram_gpu, lora_vram_gpu, plan_max_lora_rank);
        if (transcode_active && coda_plan.target_type == k::kNVFP4) {
            for (int l = coda_plan.coda_start; l < c.n_layer; ++l) {
                const int ld = dual() ? 0 : l * n_gpu / c.n_layer;
                dense_vram_gpu[ld] += 3 * static_cast<size_t>(c.E) * sizeof(float);
            }
        }
        std::vector<ik2::memplan::LayerMemorySpec> layer_specs(c.n_layer);
        for (int l = 0; l < c.n_layer; ++l) {
            auto& sp = layer_specs[l];
            sp.dev = dual() ? 0 : l * n_gpu / c.n_layer;
            sp.sliding = c.sliding[l];
            sp.is_core = c.n_pass > 1 && l >= c.core0 && l < c.core1;
            sp.visits = sp.is_core ? c.n_pass : 1;
            sp.raw_slot_bytes = M.L[l].eb[0] + M.L[l].eb[1] + M.L[l].eb[2];
            sp.expert_type = M.L[l].ty[0];
            sp.transcoded = layer_transcoded[l];
        }

        for (int d = 0; d < n_gpu; ++d) {
            auto pin_in = build_plan_inputs(d, fits, gpu_served, host_mmap, plan_use_host_store, g_dense_q8,
                                            g_fast_want, layer_specs, dense_vram_gpu, lora_vram_gpu,
                                            plan_max_lora_rank, transcode_active,
                                            transcode_active ? coda_plan.target_type : 0,
                                            transcode_active ? coda_plan.n_coda_layers : 0);

#ifndef STRATA_USE_HIP
            if (d == 0 && n_gpu == 1 && !dual() && g_fast_want && g_dense_q8 && (C % 256 == 0) &&
                tintero::bitplane::is_supported_type((int) out_w_ti->type) &&
                tintero::bitplane::HeadBitplane::supported()) {
                int bp_mode = 2;  // 0 = off, 1 = on, 2 = auto
                if (const char* v = getenv("IK2_HEAD_BITPLANE"); v && *v) {
                    std::string s(v);
                    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (s == "0" || s == "off" || s == "false" || s == "no") bp_mode = 0;
                    else if (s == "1" || s == "on" || s == "true" || s == "yes") bp_mode = 1;
                    else bp_mode = 2;
                }
                const bool want_proxy = getenv("IK2_HEAD_PROXY") && std::atoi(getenv("IK2_HEAD_PROXY")) != 0;
                const bool can_split = ((int) out_w_ti->type == tintero::bitplane::kTypeQ8_0) &&
                                       draft_path.empty() && batch_width == 1 && pin_in.suffix_window == 0 && !want_proxy;
                const auto bp_est = tintero::bitplane::estimate_bitplane_bytes(
                    (int) out_w_ti->type, (int) C, can_split ? c.n_rows : c.n_vocab, can_split);
                if (bp_mode == 1) {
                    use_head_bitplane = true;
                    use_head_bitplane_split = can_split;
                    pin_in.head_extra_vram_bytes = bp_est.net_extra;
                } else if (bp_mode == 2 && !want_proxy) {
                    if (can_split) {
                        // Split-plane Q8_0 replaces planar Q8_0 with ~4.4 MiB net VRAM delta.
                        auto probe = pin_in;
                        probe.head_extra_vram_bytes = bp_est.net_extra;
                        const auto probe_chk = ik2::memplan::check_memory_plan(probe, initial_dev_mem[d], host_ram_info, false);
                        if (probe_chk.vram_ok) {
                            use_head_bitplane = true;
                            use_head_bitplane_split = true;
                            pin_in.head_extra_vram_bytes = bp_est.net_extra;
                        }
                    } else if (fits) {
                        // Attached mode needs an extra 4-bit plane (~250 MiB): auto-enable only with >= 512 MiB spare.
                        auto probe = pin_in;
                        probe.head_extra_vram_bytes = bp_est.net_extra;
                        const auto probe_chk = ik2::memplan::check_memory_plan(probe, initial_dev_mem[d], host_ram_info, false);
                        if (probe_chk.vram_ok &&
                            probe_chk.estimate.vram_expert_cache_avail >=
                                probe_chk.estimate.vram_expert_cache_min + (size_t(512) << 20)) {
                            use_head_bitplane = true;
                            use_head_bitplane_split = false;
                            pin_in.head_extra_vram_bytes = bp_est.net_extra;
                        }
                    }
                }
            }
#endif
            if (d == 0) {
                host_ram_budget = ik2::memplan::clamp_auto_host_ram_budget(pin_in, initial_dev_mem[d], host_ram_info);
            }
            const auto chk = ik2::memplan::check_memory_plan(pin_in, initial_dev_mem[d], host_ram_info, d == 0);
            std::printf("%s\n", chk.summary.c_str());
            std::fflush(stdout);
            if (!chk.ok && precheck_enabled) die(chk.error);
            if (serve && serve_maya && precheck_enabled) {
                plan_info = ik2::memplan::plan_info_fields(pin_in, chk, point_step, getenv("IK2_REPORT_PLAN"));
#ifdef STRATA_USE_HIP
                // Optional identity must neither block startup nor consume a prior runtime error.
                if (!plan_info.empty() && hipPeekAtLastError() == hipSuccess) {
                    char pci[64]{};
                    int runtime = 0;
                    if (hipDeviceGetPCIBusId(pci, sizeof(pci), d) == hipSuccess &&
                        hipRuntimeGetVersion(&runtime) == hipSuccess && pci[0] && runtime > 0) {
                        plan_info += std::string(" plan_pci=") + pci + " plan_hip=" + std::to_string(runtime);
                    } else {
                        (void)hipGetLastError();
                    }
                }
#endif
            }
        }
    }

    // Commit to the GPU-served dense layout and work buffers only after all expert mappings are usable.
    if (gpu_served) {
        const auto failure = load_pinned_experts(S, M, exp_jobs, host_total, threads, true, pin, layer_transcoded);
        if (failure.status != cudaSuccess) {
            pin.release();
            if (!failure.can_use_mmap()) die(failure.message());
            std::fprintf(stderr, "tintero: %s; continuing with IK2_GPU_SERVED=0 IK2_HOST=mmap\n",
                         failure.message().c_str());
            gpu_served = false;
            host_mmap = true;
            if (transcode_active) apply_coda_metadata(false);
            configure_decode();
        }
    }

    const double t_dense = now();
    M.embd_norm = load_f32(S, "token_embd_norm.weight", C);   // (on GPU 0, where the embedding rows go)
    std::vector<float> lp_q, lp_kv;   // a looped core's message queries, [2 n_core][C] each
    std::vector<float> lp_all;
    if (c.n_pass > 1 && !physical_layers) {
        lp_q = host_f32(S, "loop_res_query.weight", (size_t) 2 * n_core * C);
        lp_kv = host_f32(S, "loop_kv_res_query.weight", (size_t) 2 * n_core * C);
    }
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.dev = dual() ? 0 : l * n_gpu / c.n_layer;
        use_dev(Ly.dev);
        Ly.sliding = c.sliding[l];
        auto sink_v = host_f32(S, b + "attn_sink_proj.weight", (size_t) c.H * C);
        if (Ly.sliding) {
            std::vector<MatPart> qkv_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {b + "attn_k.weight", (int) KD, {}},
                {b + "attn_v.weight", (int) KD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            if (!g_dense_q8) {
                qkv_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqkvrg = load_fused_f16(S, qkv_parts, (int) C);
            } else {
                if (!try_load_fused_raw(S, qkv_parts, (int) C, Ly.wqkvrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                    Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.sink16 = dev_f16(sink_v);
            }
        } else {
            std::vector<MatPart> qrg_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            auto kd_v = dyn_host(b, "shortconv_k_dyn.weight");
            auto vd_v = dyn_host(b, "shortconv_v_dyn.weight");
            if (!g_dense_q8) {
                qrg_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqrg = load_fused_f16(S, qrg_parts, (int) C);
                Ly.wk_dyn = load_fused_f16(S, {{b + "attn_k.weight", (int) KD, {}}, {"", c.KV * 4, std::move(kd_v)}},
                                           (int) C);
                Ly.wv_dyn = load_fused_f16(S, {{b + "attn_v.weight", (int) KD, {}}, {"", c.KV * 4, std::move(vd_v)}},
                                           (int) C);
            } else {
                if (!try_load_fused_raw(S, qrg_parts, (int) C, Ly.wqrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                Ly.sink16 = dev_f16(sink_v);
                Ly.sc_k_dyn16 = dev_f16(kd_v);
                Ly.sc_v_dyn16 = dev_f16(vd_v);
            }
        }
        Ly.wo = load_mat(S, b + "attn_output.weight", (int) C, (int) HD);
        for (int r = 0; r < 3; ++r)
            if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
        for (const ik2::ParsedLora& item : lora_stack) {
            // an F16 adapter stays F16 in VRAM (half the bytes); its tensors only ever feed the delta kernels
            auto copy = [&](const strata::TensorInfo& t) {
                float* dst = dalloc<float>((t.elements() * (t.type ? 2 : 4) + 3) / 4);
                CU(cudaMemcpy(dst, item.file->tensor_data(t), t.elements() * (t.type ? 2 : 4), cudaMemcpyHostToDevice));
                return dst;
            };
            auto upload = [&](const ik2::LoraPair& pair, std::vector<LoraRef>& dst) {
                if (!pair.present() || pair.scale == 0.0f) return;
                if (!pair.half && pair.rank > 8) max_lora_rank = std::max(max_lora_rank, pair.rank);
                dst.push_back({copy(*pair.a), copy(*pair.b), pair.rank, pair.in, pair.out, pair.scale, pair.half});
            };
            // an expert group is one cudaMemcpy a tensor: the GGUF's expert-major slabs are how the kernel reads it
            auto upload_experts = [&](const ik2::ExpertPair& pair, std::vector<k::ExpertLora>& dst) {
                if (!pair.present() || pair.scale == 0.0f) return;
                dst.push_back({copy(*pair.a), copy(*pair.b), pair.rank, pair.in, pair.out, pair.experts, pair.scale, pair.half});
            };
            const ik2::LayerLora& L = item.layers[l];
            upload(L.q, Ly.lora.q);
            upload(L.k, Ly.lora.k);
            upload(L.v, Ly.lora.v);
            upload(L.gate, Ly.lora.gate);
            upload(L.o, Ly.lora.o);
            upload_experts(L.gate_up, Ly.lora.gate_up);
            upload_experts(L.down, Ly.lora.down);
        }
        Ly.router16 = load_f16(S, b + "ffn_gate_inp.weight", (size_t) c.E * C);
        Ly.probs_b = load_f32(S, b + "exp_probs_b.bias", c.E);
        Ly.ffn_norm = load_f32(S, b + "ffn_norm.weight", C);
        if (Ly.sliding) {
            Ly.attn_norm = load_f32(S, b + "attn_norm.weight", C);
        } else {
            Ly.q_in_norm = load_f32(S, nm(b, "attn_q_in_norm.weight"), C);
            Ly.k_in_norm = load_f32(S, nm(b, "attn_k_in_norm.weight"), C);
            Ly.v_in_norm = load_f32(S, nm(b, "attn_v_in_norm.weight"), C);
        }
        Ly.q_clip = load_f32(S, b + "attn_q_clip.weight", HD);
        Ly.r_clip = load_f32(S, nm(b, "attn_r_clip.weight"), (size_t) c.H * c.d_rel);
        {   // [extent][d_rel]: PR #32187's attn_rel_proj is [d_rel][extent], the rewrite's attn_rel_bias already this
            const int ext = Ly.sliding ? c.extent_swa : c.extent;
            const auto v = host_f32(S, nm(b, "attn_rel_proj.weight"), (size_t) ext * c.d_rel);
            std::vector<float> t(v.size());
            if (rw) {
                t = v;
            } else {
                for (int r = 0; r < c.d_rel; ++r)
                    for (int e = 0; e < ext; ++e) t[(size_t) e * c.d_rel + r] = v[(size_t) r * ext + e];
            }
            Ly.rel_proj = dev_f32(t);
        }
        if (l > 0) {
            const std::string rn = nm(b, "attn_res_score.weight");
            const auto* ti = S.info(rn);
            if (!ti) die(rn);
            Ly.n_res_q = (int) (ti->elements() / C);
            Ly.res_score = load_f32(S, rn, (size_t) Ly.n_res_q * C);
        }
        Ly.ffn_res_score = load_f32(S, nm(b, "ffn_res_score.weight"), C);
        Ly.sc_k = conv_w(b, "shortconv_k.weight", KD, !Ly.sliding);
        Ly.sc_v = conv_w(b, "shortconv_v.weight", KD, !Ly.sliding);
        Ly.sc_attn = conv_w(b, "shortconv_attn.weight", C, false);
        Ly.sc_mlp = conv_w(b, "shortconv_mlp.weight", C, false);
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the core: its later passes' message gates and queries
            static const char* const legacy[4] = {"attn", "k", "v", "mlp"};
            static const char* const per_layer[4] = {"q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"};
            const auto& mod = physical_layers ? per_layer : legacy;
            const bool gate_q8 = env_enabled("IK2_GATE_Q8");
            const bool compact = !gate_q8 && g_fast_want && env_enabled("IK2_GATE_BF16");
            for (int m = 0; m < 4; ++m) {
                const std::string p = b + "loop_" + mod[m] + "_";
                const auto down = host_f32(S, p + "down.weight", (size_t)c.rank * 2 * C);
                if (gate_q8) {
                    Ly.lp_q8[m][0] = dev_q8_row(down, c.rank, 2 * C);
                } else {
                    Ly.lp_down[m] = dev_f32(down);
                    if (compact) Ly.lp_bf[m][0] = exact_bf16(down);
                }
                for (int fg = 0; fg < 2; ++fg) {   // file layout is [C][rank]; Q8_ROW keeps [C][rank], F32/BF16 transposes to [rank][C]
                    const auto w = host_f32(S, p + (fg ? "gain.weight" : "forget.weight"), (size_t) C * c.rank);
                    if (gate_q8) {
                        Ly.lp_q8[m][fg + 1] = dev_q8_row(w, C, c.rank);
                    } else {
                        std::vector<float> t(w.size());
                        for (size_t ch = 0; ch < (size_t) C; ++ch)
                            for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                        (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = dev_f32(t);
                        if (compact) Ly.lp_bf[m][fg + 1] = exact_bf16(t);
                    }
                }
            }
            // loop_res_query: rows 2 i (q's) and 2 i + 1 (the MoE's) of core layer i; loop_kv_res_query: k's and v's
            const size_t i = (size_t) (l - c.core0);
            std::vector<float> q(4 * C);
            if (physical_layers) {
                q = host_f32(S, b + "loop_msg_query.weight", 4 * C);
            } else {
                std::memcpy(q.data(), lp_q.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + C, lp_kv.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + 2 * C, lp_kv.data() + (2 * i + 1) * C, C * 4);
                std::memcpy(q.data() + 3 * C, lp_q.data() + (2 * i + 1) * C, C * 4);
            }
            Ly.lp_query = dev_f32(q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
            if (l == c.core1 - 1) M.lp_query_all = dev_f32(lp_all);
        }
        // Release this layer's dense GGUF pages from host RAM now that they live in VRAM.
        release_layer_dense_pages(S, l);
    }
    // Each visit owns its KV. Sliding layers use ring buffers in both CLI and server mode.
    M.V.resize(c.n_visit);
#ifndef STRATA_USE_HIP
    if (g_kv_vmm_enabled) {
        g_kv_vmm_k.resize(c.n_visit);
        g_kv_vmm_v.resize(c.n_visit);
        g_kv_vmm_row_bytes.assign(c.n_visit, 0);
    }
    const size_t kv_vmm_gran = g_kv_vmm_enabled ? qwen4::ElasticBuf::min_granularity(0) : 0;
#endif
    for (int v = 0; v < c.n_visit; ++v) {
        Visit& Vi = M.V[v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        Layer& Ly = M.L[Vi.l];
        Ly.fp4_kv = packed_cache(Ly.sliding);
        Ly.paged_kv = paged_kv && !Ly.sliding;
        use_dev(Ly.dev);
        Vi.kv_cap = Ly.sliding ? std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlockMax)) : ctx;
        if (byte_cache(Ly.sliding)) {
            if (batch_pages && !Ly.sliding) {
                BatchPages::tables(Vi, batch_width);
            } else if (use_kv_slabs && !Ly.sliding) {
                Vi.kv_slab_shift = k::kKvSlabShift;
                Vi.kv_slabs_max = (Vi.kv_cap + k::kKvSlabTokens - 1) / k::kKvSlabTokens;
                Vi.kv_slab_bytes = (size_t)k::kKvSlabTokens * kv_row_bytes(KD, false);
                Vi.kc8_slabs_h.assign(Vi.kv_slabs_max, nullptr);
                Vi.vc8_slabs_h.assign(Vi.kv_slabs_max, nullptr);
                Vi.kc8_slabs_d = dalloc<uint8_t*>(Vi.kv_slabs_max);
                Vi.vc8_slabs_d = dalloc<uint8_t*>(Vi.kv_slabs_max);
                CU(cudaMemset(Vi.kc8_slabs_d, 0, (size_t)Vi.kv_slabs_max * sizeof(uint8_t*)));
                CU(cudaMemset(Vi.vc8_slabs_d, 0, (size_t)Vi.kv_slabs_max * sizeof(uint8_t*)));
                Vi.kc8_slabs_h[0] = kv_alloc<uint8_t>(Vi.kv_slab_bytes, false);
                Vi.vc8_slabs_h[0] = kv_alloc<uint8_t>(Vi.kv_slab_bytes, false);
                CU(cudaMemcpy(Vi.kc8_slabs_d, &Vi.kc8_slabs_h[0], sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CU(cudaMemcpy(Vi.vc8_slabs_d, &Vi.vc8_slabs_h[0], sizeof(uint8_t*), cudaMemcpyHostToDevice));
                Vi.kv_slabs_alloc = 1;
                Vi.kc8 = Vi.kc8_slabs_h[0];
                Vi.vc8 = Vi.vc8_slabs_h[0];
                g_kv_slabs_cur = 1;
                g_kv_slabs_max = std::max(g_kv_slabs_max, Vi.kv_slabs_max);
#ifndef STRATA_USE_HIP
            } else if (g_kv_vmm_enabled && !Ly.sliding) {
                const size_t rb = kv_row_bytes(KD, false);
                const size_t full_b = kv_storage_rows(Ly, Vi.kv_cap) * rb;
                const size_t init_b = (size_t)g_kv_vmm_floor * rb;
                g_kv_vmm_row_bytes[v] = rb;
                g_kv_vmm_k[v].reserve_vmm(full_b, kv_vmm_gran, 0);
                g_kv_vmm_v[v].reserve_vmm(full_b, kv_vmm_gran, 0);
                if (!g_kv_vmm_k[v].resize(init_b) || !g_kv_vmm_v[v].resize(init_b)) {
                    die("out of VRAM mapping initial elastic VMM global KV cache");
                }
                Vi.kc8 = g_kv_vmm_k[v].as<uint8_t>();
                Vi.vc8 = g_kv_vmm_v[v].as<uint8_t>();
#endif
            } else {
                const size_t slots = Ly.paged_kv ? ((size_t)Vi.kv_cap + 15) / 16 * 16 : Vi.kv_cap;
                Vi.kc8 = kv_alloc<uint8_t>(batch_width * slots * kv_row_bytes(KD, Ly.sliding), Ly.sliding);
                Vi.vc8 = kv_alloc<uint8_t>(batch_width * slots * kv_row_bytes(KD, Ly.sliding), Ly.sliding);
            }
        } else {
#ifndef STRATA_USE_HIP
            if (g_kv_vmm_enabled && !Ly.sliding) {
                const size_t rb = (size_t)KD * sizeof(uint16_t);
                const size_t full_b = (size_t)Vi.kv_cap * rb;
                const size_t init_b = (size_t)g_kv_vmm_floor * rb;
                g_kv_vmm_row_bytes[v] = rb;
                g_kv_vmm_k[v].reserve_vmm(full_b, kv_vmm_gran, 0);
                g_kv_vmm_v[v].reserve_vmm(full_b, kv_vmm_gran, 0);
                if (!g_kv_vmm_k[v].resize(init_b) || !g_kv_vmm_v[v].resize(init_b)) {
                    die("out of VRAM mapping initial elastic VMM global KV cache");
                }
                Vi.kc = g_kv_vmm_k[v].as<uint16_t>();
                Vi.vc = g_kv_vmm_v[v].as<uint16_t>();
            } else
#endif
            {
                Vi.kc = kv_alloc<uint16_t>((size_t)batch_width * Vi.kv_cap * KD, Ly.sliding);
                Vi.vc = kv_alloc<uint16_t>((size_t)batch_width * Vi.kv_cap * KD, Ly.sliding);
            }
        }
        Vi.h_k = dalloc<float>(batch_width * 3 * KD);
        Vi.h_v = dalloc<float>(batch_width * 3 * KD);
        Vi.h_attn = dalloc<float>(batch_width * 3 * C);
        Vi.h_mlp = dalloc<float>(batch_width * 3 * C);
    }
    if (batch_pages) batch_pages->reserve();
    c.n_rows = (int) (S.info("output.weight")->elements() / C);
    if (!lora_stack.empty()) {
        for (const ik2::ParsedLora& item : lora_stack) {
            struct Group {
                const char* name;
                size_t tensors = 0, bytes = 0;
            };
            Group groups[] = {{"attn_q"}, {"attn_k"}, {"attn_v"}, {"attn_output"}, {"attn_gate"},
                              {"ffn_gate_up_exps"}, {"ffn_down_exps"}};
            int exp_layers = 0, item_rank = 0;
            float scale = item.spec.scale;
            const char* dtype = "F32";
            for (const ik2::LayerLora& L : item.layers) {
                const ik2::LoraPair* attn[5] = {&L.q, &L.k, &L.v, &L.o, &L.gate};
                const ik2::ExpertPair* experts[2] = {&L.gate_up, &L.down};
                for (int i = 0; i < 5; ++i)
                    if (attn[i]->present() && attn[i]->scale != 0.0f)
                        groups[i].tensors += 2, scale = attn[i]->scale, item_rank = std::max(item_rank, attn[i]->rank),
                        dtype = attn[i]->half ? "F16" : "F32",
                        groups[i].bytes += (attn[i]->a->elements() + attn[i]->b->elements()) * (attn[i]->half ? 2 : 4);
                for (int i = 0; i < 2; ++i)
                    if (experts[i]->present() && experts[i]->scale != 0.0f)
                        groups[5 + i].tensors += 2, scale = experts[i]->scale,
                        item_rank = std::max(item_rank, experts[i]->rank),
                        dtype = experts[i]->half ? "F16" : "F32",
                        groups[5 + i].bytes += (experts[i]->a->elements() + experts[i]->b->elements()) * (experts[i]->half ? 2 : 4);
                if ((L.gate_up.present() && L.gate_up.scale != 0.0f) || (L.down.present() && L.down.scale != 0.0f))
                    ++exp_layers;
            }
            size_t tensors = 0, bytes = 0;
            std::fprintf(stderr, "loaded LoRA %s (rank %d, scale %.2f, %s in VRAM)\n", item.arg.c_str(), item_rank,
                         scale, dtype);
            for (const Group& g : groups) {
                if (!g.tensors) continue;
                std::fprintf(stderr, "  %-18s %3zu tensors %8.1f MiB\n", g.name, g.tensors, g.bytes / 1048576.0);
                tensors += g.tensors, bytes += g.bytes;
            }
            const size_t expert_bytes = groups[5].bytes + groups[6].bytes;
            std::fprintf(stderr, "  total %zu tensors, %.2f GiB\n", tensors, bytes / 1073741824.0);
            if (exp_layers)
                std::fprintf(stderr, "expert LoRA %d layers, r=%d, %.2f GiB\n", exp_layers, item_rank,
                             expert_bytes / 1073741824.0);
        }
        lora_stack.clear();
    }
    if (use_head_bitplane && (!g_fast_want || !g_dense_q8)) {
        use_head_bitplane = false;
        use_head_bitplane_split = false;
    }
#ifndef STRATA_USE_HIP
    if (use_head_bitplane && use_head_bitplane_split) {
        const auto* ti = S.info("output.weight");
        if (g_head_bitplane.init_q8_split_from_host_raw(S.data("output.weight"), (int) C, c.n_rows, c.n_vocab, g_s)) {
            M.out_w = {};
            M.out_w.type = (int) ti->type;
            M.out_w.N = c.n_rows;
            M.out_w.K = (int) C;
            device_allocated += g_head_bitplane.total_bytes();
            std::printf("LM-head bitplane: exact 2-stage Q8_0 split-plane (%.1f MiB total, +%.1f MiB net vs planar)\n",
                        g_head_bitplane.total_bytes() / 1048576.0,
                        g_head_bitplane.net_extra_bytes() / 1048576.0);
            std::fflush(stdout);
        } else {
            use_head_bitplane = false;
            use_head_bitplane_split = false;
            M.out_w = load_mat(S, "output.weight", c.n_rows, (int) C);
        }
    } else
#endif
    {
        M.out_w = load_mat(S, "output.weight", c.n_rows, (int) C);
    }
    if (g_dense_q8) {   // (a layer's largest; the head's logits go a token at a time over its blocks)
        g_w16_n = (2 * HD + 2 * KD + (size_t) c.H * c.d_rel) * C;
        g_w16 = dalloc<uint16_t>(g_w16_n);
    }
    M.out_norm = load_f32(S, "output_norm.weight", C);
    M.out_res_score = load_f32(S, rw ? "output_res_query.weight" : "output_res_score.weight", C);
    release_gguf_tensors(S, {"token_embd_norm.weight", "output.weight", "output_norm.weight",
                             "output_res_score.weight", "output_res_query.weight",
                             "loop_res_query.weight", "loop_kv_res_query.weight"});
    M.embd = S.data("token_embd.weight");
    M.embd_type = (int) S.info("token_embd.weight")->type;
    if (!k::block_values(M.embd_type)) die("token_embd's type");
    if (g_stage) { CU(cudaFree(g_stage)); g_stage = nullptr; g_stage_bytes = 0; }
    {
        size_t kv_bytes_max = 0, kv_bytes_init = 0;
        for (size_t v = 0; v < M.V.size(); ++v) {
            const auto& Vi = M.V[v];
            const size_t row_b = kv_row_bytes(KD, M.L[Vi.l].sliding) * 2;
            kv_bytes_max += (size_t) Vi.kv_cap * row_b;
#ifndef STRATA_USE_HIP
            if (g_kv_vmm_enabled && v < g_kv_vmm_row_bytes.size() && g_kv_vmm_row_bytes[v]) {
                kv_bytes_init += g_kv_vmm_k[v].mapped + g_kv_vmm_v[v].mapped;
            } else
#endif
            {
                kv_bytes_init += Vi.kv_slab_shift > 0 ? Vi.kv_slab_bytes * 2 : (size_t) Vi.kv_cap * row_b;
            }
        }
        if (batch_pages) {
            std::printf("kv cache: %s, %d slots, %d-row global pages (%zu MiB reserved, %s), "
                        "%.2f GiB logical KV if all slots are full\n",
                        kv_format_name(), batch_width, BatchPages::slab, batch_pages->reserved() >> 20,
                        batch_pages->reserved() ? "fixed pool" : "on demand", kv_bytes_max * batch_width / 1073741824.0);
        } else if (use_kv_slabs)
            std::printf("kv cache: %s%s, 32k on-demand slabs (%.2f GiB initial / %.2f GiB max across %d layer%s)\n",
                        kv_format_name(), paged_kv ? ", 16-token global pages" : "",
                        kv_bytes_init / 1073741824.0, kv_bytes_max / 1073741824.0, c.n_visit,
                        c.n_pass > 1 ? " visits" : "s");
#ifndef STRATA_USE_HIP
        else if (g_kv_vmm_enabled)
            std::printf("kv cache: %s, elastic VMM (%.2f GiB mapped for %d/%d tok, %.2f GiB max across %d layer%s)\n",
                        kv_format_name(), kv_bytes_init / 1073741824.0, g_kv_vmm_mapped, ctx,
                        kv_bytes_max / 1073741824.0, c.n_visit, c.n_pass > 1 ? " visits" : "s");
#endif
        else
            std::printf("kv cache: %s%s (%.2f GiB across %d layer%s)\n", kv_format_name(),
                        paged_kv ? ", 16-token global pages" : "",
                        kv_bytes_max / 1073741824.0, c.n_visit, c.n_pass > 1 ? " visits" : "s");
        std::fflush(stdout);
    }
    size_t fr = 0, tot = 0;
    for (int d = 0; d < n_gpu; ++d) {
        use_dev(d);
        CU(cudaMemGetInfo(&fr, &tot));
        std::printf("dense weights in VRAM: %.1f s; GPU %d: %.1f GiB of %.1f free\n", now() - t_dense, d,
                    fr / 1073741824.0, tot / 1073741824.0);
        std::fflush(stdout);
    }

    std::vector<std::vector<uint8_t>> transcoded_host_bufs(c.n_layer);
    const bool use_host_store = !host_mmap && !gpu_served && !g_pool && !dual() &&
                                (host_ram_budget < host_total || force_tier_store);
    if (use_host_store) {
        std::vector<ik2::tier::DiskExpertLoc> disk_locs((size_t)c.n_layer * c.E);
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            Ly.host_contig = true;
            Ly.slot_bytes = slot_bytes;
            Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = slot_bytes;
        }
        for (const auto& J : exp_jobs) {
            const Layer& Ly = M.L[J.l];
            const int fi = S.file_of(J.name);
            const uint64_t base_off = S.file_offset(J.name);
            const size_t per = tensor_bytes(*S.info(J.name)) / c.E;
            for (int e = 0; e < c.E; ++e) {
                auto& d = disk_locs[(size_t)J.l * c.E + e];
                size_t role_off = 0;
                for (size_t i = 0; i < J.roles.size(); ++i) {
                    const int r = J.roles[i];
                    d.file_idx[r] = fi;
                    d.off[r] = base_off + (uint64_t)e * per + role_off;
                    d.bytes[r] = Ly.eb[r];
                    role_off += Ly.eb[r];
                }
            }
        }
        const bool prefer_direct = !(getenv("IK2_DIRECT_IO") && !std::atoi(getenv("IK2_DIRECT_IO")));
        const int io_threads = std::max(1, std::min(threads, 8));
        auto alloc_pinned = [](size_t bytes) -> uint8_t* {
            void* p = nullptr;
            if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            return static_cast<uint8_t*>(p);
        };
        auto free_pinned = [](uint8_t* p) {
            if (p) CU(cudaFreeHost(p));
        };
        g_host_store.init(S.paths, c.n_layer, c.E, std::move(disk_locs), host_ram_budget, io_threads, prefer_direct,
                          alloc_pinned, free_pinned, wait_host_fence, 32);
        bool any_direct = false;
        for (const auto& f : g_host_store.files) any_direct = any_direct || f.is_direct();
        std::printf("experts 3-tier host store: %.1f GiB pinned RAM cache (%d slots of %d experts, budget %.1f GiB of %.1f GiB avail), disk direct I/O %s (%d threads)\n",
                    g_host_store.total_ram_bytes() / 1073741824.0, g_host_store.total_ram_slots(), c.n_layer * c.E,
                    host_ram_budget / 1073741824.0, host_ram_info.avail / 1073741824.0,
                    any_direct ? "on" : "fallback", io_threads);
        std::fflush(stdout);
    } else if (host_mmap) {
        if (g_pool) die("IK2_HOST=mmap with the CPU lane");
        const bool readahead_all = !fits && host_total + (size_t(2) << 30) <= host_ram_info.avail;
        for (const auto& J : exp_jobs) {
            Layer& Ly = M.L[J.l];
            if (layer_transcoded[J.l]) {
                // Transcoded resident layers are read from S.data() during VRAM upload;
                // non-resident mmap layers are transcoded into transcoded_host_bufs below.
                for (size_t i = 0; i < J.roles.size(); ++i) Ly.host[J.roles[i]] = nullptr;
                continue;
            }
            const uint8_t* p = S.data(J.name);
            for (size_t i = 0; i < J.roles.size(); ++i) Ly.host[J.roles[i]] = p + i * Ly.eb[J.roles[i]];
#ifndef _WIN32
            if (readahead_all) {   // (only read ahead all layers when streaming from mmap and they fit in RAM)
                const size_t pg = strata::GgufFile::os_page_size(), a0 = (size_t) p & ~(pg - 1);
                ::madvise((void*) a0, (size_t) p - a0 + tensor_bytes(*S.info(J.name)), MADV_WILLNEED);
            }
#endif
        }
        if (transcode_active && !fits) {
            const double t_tc = now();
            for (int l = 0; l < c.n_layer; ++l) {
                if (!layer_transcoded[l]) continue;
                Layer& Ly = M.L[l];
                const size_t sb = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
                transcoded_host_bufs[l].resize((size_t)c.E * sb);
                if (Ly.ty[0] == k::kNVFP4) {
                    for (int r = 0; r < 3; ++r) Ly.scale[r].assign(c.E, 1.0f);
                }
                const uint8_t* raw_p[3] = {};
                std::vector<Shards::FileSpan> spans;
                for (const auto& J : exp_jobs) {
                    if (J.l != l) continue;
                    const uint8_t* p = S.data(J.name);
                    for (size_t i = 0; i < J.roles.size(); ++i)
                        raw_p[J.roles[i]] = p + i * raw_exp_meta[l].eb[J.roles[i]];
                    const auto* ti = S.info(J.name);
                    if (ti) {
                        const uint64_t off = S.file_offset(J.name);
                        spans.push_back({S.file_of(J.name), off, off + tensor_bytes(*ti)});
                    }
                }
                const int nt = std::max(1, std::min(threads > 0 ? threads : 8, c.E));
                auto work_fn = [&](int lo, int hi) {
                    for (int e = lo; e < hi; ++e) {
                        uint8_t* dst_e = transcoded_host_bufs[l].data() + (size_t)e * sb;
                        size_t off_r = 0;
                        for (int r = 0; r < 3; ++r) {
                            const uint8_t* src_r = raw_p[r] + (size_t)e * raw_exp_meta[l].stride[r];
                            const int rows = r < 2 ? c.F : (int)C, cols = r < 2 ? (int)C : c.F;
                            if (Ly.ty[r] == k::kNVFP4)
                                Ly.scale[r][e] = ik2::coda::q8_0_to_nvfp4_matrix(src_r, dst_e + off_r, rows, cols);
                            else
                                ik2::coda::q8_0_to_iq4_nl_matrix(src_r, dst_e + off_r, rows, cols);
                            off_r += Ly.eb[r];
                        }
                    }
                };
                if (nt <= 1) {
                    work_fn(0, c.E);
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(nt - 1);
                    for (int t = 0; t < nt; ++t) {
                        const int lo = c.E * t / nt, hi = c.E * (t + 1) / nt;
                        if (t + 1 < nt) workers.emplace_back(work_fn, lo, hi);
                        else work_fn(lo, hi);
                    }
                    for (auto& w : workers) w.join();
                }
                Ly.host[0] = transcoded_host_bufs[l].data();
                Ly.host[1] = Ly.host[0] + Ly.eb[0];
                Ly.host[2] = Ly.host[1] + Ly.eb[1];
                Ly.host_contig = true;
                Ly.slot_bytes = sb;
                Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = sb;
                if (Ly.ty[0] == k::kNVFP4) {
                    use_dev(Ly.dev);
                    for (int r = 0; r < 3; ++r)
                        if (!Ly.tab_sc[r] && !Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
                }
                S.release_spans(spans);
            }
            use_dev(0);
            std::printf("coda transcode (host): %d layers in %.0f ms\n", coda_plan.n_coda_layers,
                        (now() - t_tc) * 1000.0);
        }
        std::printf("experts: read where the files are mapped (IK2_HOST=mmap)\n");
        std::fflush(stdout);
    } else if (!gpu_served) {
        load_pinned_experts(S, M, exp_jobs, host_total, threads, false, pin, layer_transcoded);
        if (transcode_active && coda_plan.target_type == k::kNVFP4) {
            for (int l = 0; l < c.n_layer; ++l) {
                if (!layer_transcoded[l]) continue;
                Layer& Ly = M.L[l];
                use_dev(Ly.dev);
                for (int r = 0; r < 3; ++r)
                    if (!Ly.tab_sc[r] && !Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
            }
            use_dev(0);
        }
    }

    // the drafter (before the expert cache takes what VRAM is left)
    ik2::draft::Drafter* drafter = nullptr;
    uint16_t* draft_head = M.out_w.f16;
    float* draft_mask = nullptr;
    if (!draft_path.empty()) {
        if (n_gpu != 1) die("--draft: one GPU only so far");
        g_final_tap = c.n_pass == 1 ? 7 : 3;
        const double t0 = now();
        try {
            size_t free_before = 0, total = 0;
            if (vram_limit != SIZE_MAX) CU(cudaMemGetInfo(&free_before, &total));
            drafter = ik2::draft::load(draft_path, c.C, ctx, g_blas, g_s, batch_width);
            if (vram_limit != SIZE_MAX) {
                size_t free_after = 0;
                CU(cudaMemGetInfo(&free_after, &total));
                device_allocated += free_before - std::min(free_before, free_after);
            }
            draft_mask = ik2::draft::dflash2_mask(drafter);
#ifdef STRATA_USE_HIP
            if (batch_draft && !draft_mask) die("batched HIP drafting requires DFlash2");
#endif
            if (draft_mask && (g_final_tap != 3 || c.n_vocab != 200058))
                die("DFlash2 requires the Inkling-2-Mini target");
            if (!draft_head && M.out_w.q8 && !draft_mask) {
                const size_t n = (size_t) c.n_rows * c.C;
                draft_head = dalloc<uint16_t>(n);
                k::decode_q8p_f16(M.out_w.q8, M.out_w.q8d, n, draft_head, g_s);
            }
            if (!draft_head && !M.out_w.q8) die("--draft: the output head is neither FP16 nor planar Q8_0");
            ik2::draft::fold(drafter, draft_head, c.n_rows);
        } catch (const std::exception& e) {
            die(e.what());
        }
        if (M.out_w.q8 && (draft_mask || !M.out_w.f16)) {
            ik2::draft::set_head_q8(drafter, M.out_w.q8, M.out_w.q8d);
            CU(cudaStreamSynchronize(g_s));
            if (draft_head && draft_head != M.out_w.f16) {
                CU(cudaFree(draft_head));
                device_allocated -= size_t(c.n_rows) * c.C * sizeof(uint16_t);
            }
            draft_head = nullptr;
        }
        g_taps_ld = std::max({chunk, ik2::draft::kBlockMax, batch_rows});
        g_taps = dalloc<float>((size_t) (g_final_tap + 1) * g_taps_ld * c.C);
        if (batch_width == 1) for (auto& Vi : M.V) {
            const size_t cc[4] = {KD, KD, C, C};
            for (int i = 0; i < 4; ++i) {
                Vi.rec_old[i] = dalloc<float>(3 * cc[i]);
                Vi.rec_x[i] = dalloc<float>((size_t) ik2::draft::kBlockMax * cc[i]);
            }
        }
        std::printf("drafter: %s, %.2f GiB of VRAM, %.1f s\n", draft_path.c_str(),
                    ik2::draft::bytes(drafter) / 1073741824.0, now() - t0);
    }

#ifdef STRATA_USE_HIP
    constexpr int max_suffix_inputs = 512;
#else
    constexpr int max_suffix_inputs = 128;
#endif
    if (getenv("IK2_SUFFIX") && n_gpu == 1 && g_fast_want && !drafter)
        suffix_window = std::min({std::max(0, atoi(getenv("IK2_SUFFIX"))), chunk, max_suffix_inputs});
    if (suffix_window >= 8) {
        for (auto& v : M.V) {
            const size_t cc[] = {KD, KD, C, C};
            for (int j = 0; j < 4; ++j) {
                v.rec_old[j] = dalloc<float>(3 * cc[j]);
                v.rec_x[j] = dalloc<float>((size_t)suffix_window * cc[j]);
            }
        }
        std::printf("suffix verification: up to %d inputs per target forward\n", suffix_window);
    } else
        suffix_window = 0;

    tintero::PersistentPrefixes persistent;
    tintero::PrefixArchive archive;
    PrefixRows prefix_rows;
    if (serve) {
        const std::string layout = std::string("inkling/") + kv_format_name() + "/" + std::to_string(chunk) +
                                   "/" + std::to_string(paged_kv);
        const bool supported = n_gpu == 1 && batch_width == 1 && !use_kv_slabs && !drafter &&
                               !live_lora && lora_args.empty() && g_abl_r.empty();
        const bool scoped = tintero::prefix_identity::scoped_disk();
        if (!point_step && !scoped) {
            persistent.open(S.paths, layout, ctx, c.n_vocab, supported);
        } else if (const char* path = getenv("TINTERO_PREFIX_PERSIST_DIR"); path && *path) {
#ifdef STRATA_USE_HIP
            const std::string device = std::string("hip/") + hip_props.gcnArchName;
            const bool identified = *hip_props.gcnArchName;
            const bool compatible = (!point_step && c.n_pass == 1) ||
                                    prefix_replay_compatible(hip_props.gcnArchName, getenv("ROCBLAS_USE_HIPBLASLT"));
#else
            cudaDeviceProp prop{};
            const auto status = cudaGetDeviceProperties(&prop, 0);
            if (!scoped) CU(status);
            const std::string device = scoped ? tintero::prefix_identity::cuda_device(prop.name, prop.major, prop.minor)
                                              : std::string("cuda/") + prop.name;
            const bool identified = status == cudaSuccess && !device.empty();
            const bool compatible = true;
#endif
            const int coda_type = transcode_active ? coda_plan.target_type : 0;
            if (!supported || (scoped && !identified)) {
                std::fprintf(stderr, "ik2 prefix: disk reuse disabled for this KV or model configuration\n");
            } else if (!compatible) {
                std::fprintf(stderr, "ik2 prefix: disk reuse disabled on gfx1201. Set ROCBLAS_USE_HIPBLASLT=0 "
                                     "on both runs for reproducible prefill. RAM reuse is still available.\n");
            } else if (!point_step) {
                persistent.open(S.paths, prefix_weight_layout(layout + "/" + device, coda_type, g_dense_q8),
                                ctx, c.n_vocab, true);
            } else if (point_step < c.window || (paged_kv && point_step % 16)) {
                std::fprintf(stderr, "ik2 prefix: disk reuse needs a full sliding window and whole KV pages per step\n");
            } else {
                for (const Visit& v : M.V) {
                    const bool local = M.L[v.l].sliding;
                    prefix_rows.add_visit(v.kc8 ? (void*)v.kc8 : (void*)v.kc, v.vc8 ? (void*)v.vc8 : (void*)v.vc,
                                          kv_row_bytes(KD, local), local && v.kv_cap < ctx ? c.window : 0, KD, C);
                }
                archive.open(S.paths, prefix_archive_layout(layout, device, coda_type, g_dense_q8), ctx,
                             prefix_rows.state_bytes(), true, point_step);
            }
        }
    }
    SlotStorage slot_storage;
    if (batch_width == 1 && (cache_slots > 1 || persistent)) {
        for (const Visit& v : M.V) {
            const size_t page = M.L[v.l].paged_kv ? 16 : 1;
            const size_t row = kv_row_bytes(KD, M.L[v.l].sliding);
            slot_storage.add(v.kc8 ? (void*)v.kc8 : (void*)v.kc, v.kv_cap, row, page);
            slot_storage.add(v.vc8 ? (void*)v.vc8 : (void*)v.vc, v.kv_cap, row, page);
            for (auto* h : {v.h_k, v.h_v}) slot_storage.add(h, 1, 3 * KD * sizeof(float));
            for (auto* h : {v.h_attn, v.h_mlp}) slot_storage.add(h, 1, 3 * C * sizeof(float));
        }
        if (drafter)
            for (const auto& span : ik2::draft::cache_spans(drafter))
                slot_storage.add(span.ptr, span.rows, span.row_bytes);
        if (cache_slots > 1) slot_storage.allocate(cache_slots, slot_park_host ? slot_park_mib : 0, slot_disk_mib);
    }
    // the work buffers and the expert cache, a set a GPU
    for (int d = 0; d < n_gpu; ++d) {
    use_dev(d);
    CU(cudaMemGetInfo(&fr, &tot));
    fr = free_for_budget(fr);
    const size_t fr_before_work = fr;
    Work& W = g_dev[d].W;
    W.Tm = std::max(batch_rows, drafter ? std::max(chunk, kBlockMax) : chunk);
    W.ctx = ctx;
    W.nk_max = ctx;
    // Tokens a layer-major prefill pass (every expert not in VRAM streams in once a pass): 16384 when there is room
    // (a pass's scratch is ~280 KB a token: 4.6 GB, taken from the expert cache), else 4096.
    // (a looped model's prompts go through forward(): forward_prefill_sup has no loop yet)
    // ... nor the resident path's models: a pass borrows cache slots, which would evict experts
    W.T_sup = ((n_gpu == 1 || dual()) && draft_path.empty() && c.n_pass == 1 && !g_fast_want && fr >= (20ULL << 30)) ? (fr >= (60ULL << 30) ? 16384 : 4096) : 0;
    // IK2_SUP=N: tokens a layer-major prefill pass (each pass streams every expert not in the cache once)
    if (W.T_sup > 0 && getenv("IK2_SUP")) W.T_sup = std::max(W.Tm, std::atoi(getenv("IK2_SUP")));
    const size_t Tm = W.Tm, S8 = Tm * c.K;
    const size_t T_buf = std::max(Tm, (size_t) W.T_sup), S_buf = T_buf * c.K;
    W.blk_ld = T_buf;
    W.attn_lora_tmp_tokens = T_buf;
    if (max_lora_rank) {
        W.attn_lora_tmp = work_alloc<float>(T_buf * max_lora_rank);
        W.attn_lora_tmp_rank = max_lora_rank;
    }
    for (float** p : {&W.h, &W.r, &W.tmp})
        *p = work_alloc<float>(T_buf * C);
    for (float** p : {&W.res, &W.a, &W.xq, &W.xk, &W.xv})
        *p = work_alloc<float>(Tm * C);
    W.q = work_alloc<float>(Tm * HD), W.gate = work_alloc<float>(Tm * HD), W.o = work_alloc<float>(Tm * HD);
    W.kk = work_alloc<float>(Tm * KD), W.vv = work_alloc<float>(Tm * KD), W.kconv = work_alloc<float>(Tm * KD);
    W.vconv = work_alloc<float>(Tm * KD);
    W.rr = work_alloc<float>(Tm * c.H * c.d_rel), W.sink = work_alloc<float>(Tm * c.H);
    W.dyn =
        work_alloc<float>(2 * Tm * c.KV * 4); // (a full layer's dynamic taps: k's, and on the resident path v's beside)
    W.lg_cap = std::max((size_t) kBlockMax * c.H * (size_t) ctx + (size_t) kBlockMax * c.H * 128 * 130, (size_t) 64 << 20);
    const bool flash_only = g_flash && (!getenv("IK2_RELB") || atoi(getenv("IK2_RELB")));
    if (flash_only && g_fast_want) W.lg_cap = std::max((size_t)64 << 20, (size_t)kBlockMax * c.H * 128 * 130);
#ifdef STRATA_USE_HIP
    if (flash_only && g_fast_want) {
        const size_t flash = std::min<size_t>(Tm, Work::kRelbRows) * c.H * 130 * 16;
        const size_t short_attention = std::max(size_t{8} * c.H * 130 * 128, (size_t)kBlockMax * c.H * 130 * 256);
        const size_t expert = (S8 * std::max<size_t>(C, c.F) * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
        W.lg_cap = std::max({flash, short_attention, expert});
    }
#endif
    W.lg = work_alloc<float>(W.lg_cap, 72ULL << 20);
    W.blocks = work_alloc<float>((size_t)(c.n_layer / c.block + 1) * T_buf * C);
    W.x16 = work_alloc<uint16_t>(Tm * std::max(C, HD)), W.xk16 = work_alloc<uint16_t>(Tm * C),
    W.xv16 = work_alloc<uint16_t>(Tm * C);
    if (W.T_sup > 0 || dual()) W.xq16_sup = work_alloc<uint16_t>(T_buf * C);
    if (!getenv("IK2_RELB") || std::atoi(getenv("IK2_RELB"))) {
        W.relb_ext = std::max(c.extent, c.extent_swa);
        const size_t rows = g_fast_want ? std::min<size_t>(Tm, Work::kRelbRows) : Work::kRelbRows;
        W.relb = work_alloc<float>(rows * c.H * W.relb_ext);
    }
    if (ik2::memplan::needs_kv_f16_unpack_scratch(byte_cache(false), flash_only && W.relb != nullptr)) {
        W.kv_tmp_cap = std::min(ctx, 32768);
        W.kv_k16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
        W.kv_v16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
    }
    if (g_sparse_decode) W.sparse_pages = work_alloc<int>(c.KV * k::kSparsePages);
    W.pos = work_alloc<int>(T_buf);
    W.rlog = work_alloc<float>(T_buf * c.E), W.route_d = work_alloc<int>(S_buf * 2);
    W.ex16 = work_alloc<uint16_t>(T_buf * C),
    W.w16 = work_alloc<uint16_t>((size_t)2 * c.F * C); // (one expert's tokens)
    W.h16 = work_alloc<uint16_t>(std::max({(size_t) kBlockMax * c.K, size_t(64), T_buf, size_t(batch_rows * c.K)}) * c.F);
    W.gu32_bytes = 4 * std::max({Tm * C, // two FP16 limbs per input element
                  S8 * 2 * (size_t) c.F,
                  Tm * std::max<size_t>(2 * HD + 2 * KD + (size_t) c.H * c.d_rel + c.H,
                                        (2 * HD + (size_t) c.H * c.d_rel + c.H) + 2 * (KD + (size_t) c.KV * 4)),
                  T_buf * 2 * (size_t) c.F, (W.lg_cap + 1) / 2});
    W.gu32 = work_alloc<float>(W.gu32_bytes / 4);
    W.qkv = W.gu32;
    W.lg16 = (uint16_t*) W.gu32;
    W.y32 = work_alloc<float>(std::max({(size_t) kBlockMax * c.K, size_t(64), T_buf, size_t(batch_rows * c.K)}) * C);
    if (g_tp)
        W.tp_h = work_alloc<uint16_t>(std::max<size_t>(64, S_buf) *
                                      c.F); // (one expert's tokens; the token path's <= 64 rows)
    W.wtr = work_alloc<float>(S_buf);
    W.sg = work_alloc<float>(S_buf), W.su = work_alloc<float>(S_buf), W.wt = work_alloc<float>(S_buf);
    W.gidx = work_alloc<int>(S_buf), W.inv = work_alloc<int>(S_buf);
    size_t token_entries = S8;
    const char* group_moe = getenv("IK2_BATCH_GROUP_MOE");
    if (batch_draft || (batch_width > 1 && group_moe && std::atoi(group_moe))) {
        W.batch_group_mma = group_moe && std::atoi(group_moe) == 2;
        const size_t entries = size_t(std::min(batch_rows * c.K, k::kGroupRouteSlots)) * k::kGroupMax;
        token_entries = std::max(token_entries, entries);
        W.batch_group_row = work_alloc<int>(entries);
    }
    W.blob = work_alloc<const uint8_t*>(S8), W.tok = work_alloc<int>(token_entries);
    // (the expert adapter's pre-activation rows are sized below, once rg_slots - the widest prompt the
    // grouped route takes - is known: sizing them here read it before its own assignment)
    const bool lora_experts = startup_lora_experts || live_lora;
    if (lora_experts) W.lora_eid = work_alloc<int>(S_buf);   // the sorted rows' expert ids
    for (int i = 0; i < Work::kPackRing; ++i) {
        CU(cudaHostAlloc(&W.pack_h[i], 8192, cudaHostAllocPortable));
        W.pack_d[i] = work_alloc<uint8_t>(8192);
        if (g_pool) CU(cudaHostAlloc(&W.y_h[i], (size_t) 64 * C * 4, cudaHostAllocPortable));
    }
    W.T_host = (int) std::max<size_t>(T_buf, W.T_sup > 0 ? (size_t) ctx : 0);   // (a lent scratch can take up to ctx)
    const size_t S_host = (size_t) W.T_host * c.K;
    for (int i = 0; i < 2; ++i) {
        CU(cudaHostAlloc(&W.gidx_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.inv_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.sg_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.su_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wt_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wtr_h[i], S_host * 4, cudaHostAllocPortable));
    }
    CU(cudaHostAlloc(&W.x_h, (size_t) 8 * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.emb_h, Tm * C * 4, cudaHostAllocPortable));
    if (draft_mask) {
        embed_row(M, ik2::draft::kDFlash2MaskToken, W.tmp, draft_mask);
        CU(cudaStreamSynchronize(g_s));
    }
    CU(cudaEventCreateWithFlags(&W.prefill_inputs_copied, cudaEventDisableTiming));
    CU(cudaHostAlloc(&W.pos_h, (size_t) W.T_host * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.route_h, S_host * 8, cudaHostAllocPortable));
    W.argmax_d = work_alloc<int>(Tm);
    CU(cudaHostAlloc(&W.argmax_h, Tm * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.logits_h, (size_t) c.n_rows * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.cand_h, (size_t) (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    {   // (IK2_RG_SLOTS: the slots - tokens x picks - up to which a prompt's experts go by groups; 0: never)
        // (96 tokens by default: past ~128 the FP16 GEMMs are the faster way)
        const int want = getenv("IK2_RG_SLOTS") ? std::atoi(getenv("IK2_RG_SLOTS")) : 96 * c.K;
        W.rg_slots = std::max(0, std::min(want, (int) std::max<size_t>(64, T_buf)));
        W.rg_groups = c.E + W.rg_slots / k::kGroupMax;
        W.rg_bytes = (size_t) W.rg_groups * (8 + 4 + 8 * k::kGroupMax) + (size_t) W.rg_slots * 16;
        CU(cudaHostAlloc(&W.rg_h, W.rg_bytes, cudaHostAllocPortable));
        W.rg_d = work_alloc<uint8_t>(W.rg_bytes);
    }
    if (lora_experts) {
        // the paths that only ever wrote the activation need its pre-activation rows: one row a pick, so as
        // many rows as the widest of them writes - the grouped prompt route (rg_slots), a decode window
        // (batch_rows x K) and the one-token routes (kGroupRouteSlots, K)
        W.lora_gu_rows = std::max<size_t>(
            {(size_t) W.rg_slots, (size_t) k::kGroupRouteSlots, (size_t) c.K, (size_t) batch_rows * c.K});
        W.lora_gu = work_alloc<float>(W.lora_gu_rows * 2 * c.F);
    }
    W.cand_d = work_alloc<int>(2 + 2 * kCandCap);
    W.cand_part = work_alloc<int>(k::cand_scratch(c.n_vocab));
    const int n_ev = (c.E + Work::kMissBatch - 1) / Work::kMissBatch;
    W.miss_ev.resize(n_ev);
    for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.miss_ev[i], cudaEventDisableTiming));
    for (int r = 0; r < Work::kPfRing; ++r) {
        W.pf_evs[r].resize(n_ev);
        for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.pf_evs[r][i], cudaEventDisableTiming));
    }
    W.cnt.assign(c.E + 1, 0);
    W.start.assign(c.E + 1, 0);
    W.fill.assign(c.E + 1, 0);
    W.hit_exps.reserve(c.E);
    W.miss_exps.reserve(c.E);
    W.slot_ptrs.assign(c.E, nullptr);
    W.seen_stamp.assign(c.E, 0);
    W.gi_stamp.assign(c.E, 0);
    W.seen_late.assign(c.E, 0);
    W.gi_idx.assign(c.E, 0);
#ifdef STRATA_USE_HIP
    if (suffix_window >= 32) W.head_rows = std::min(64, suffix_window / 16 * 16);
#endif
    W.head_rows = std::max({W.head_rows, kBlockMax, batch_rows});
    W.logits = dalloc<float>((size_t) W.head_rows * c.n_rows);
    if (c.n_pass > 1) {
        W.lp_pre = work_alloc<float>(Tm * C);
        W.lp_bank = work_alloc<float>((size_t)(n_core / c.block) * Tm *
                                      C); // (the pass's blocks after its first, its final stream)
        W.lp_msg = work_alloc<float>(4 * Tm * C);
        W.lp_msg_all = dalloc<float>((size_t) n_core * 4 * C * batch_rows);
        W.lp_in = work_alloc<float>(3 * Tm * C);
        W.lp_g = work_alloc<float>(3 * Tm * (2 * (size_t)c.rank + 2));
        W.lp_a = work_alloc<float>(3 * Tm * (size_t)c.rank);
        W.lp_f = work_alloc<float>(env_enabled("IK2_GATE_Q8") ? (2 * (size_t) c.rank * C) : (2 * Tm * C));
    }
    for (auto& Vi : M.V) {   // the conv histories start at zero
        if (M.L[Vi.l].dev != d) continue;
        CU(cudaMemset(Vi.h_k, 0, 3 * KD * 4));
        CU(cudaMemset(Vi.h_v, 0, 3 * KD * 4));
        CU(cudaMemset(Vi.h_attn, 0, 3 * C * 4));
        CU(cudaMemset(Vi.h_mlp, 0, 3 * C * 4));
    }
#ifndef STRATA_USE_HIP
    if (d == 0 && g_fast_want && (M.out_w.q8 || M.out_w.raw) && getenv("IK2_HEAD_PROXY") &&
        std::atoi(getenv("IK2_HEAD_PROXY")) != 0) {
        int proxy_bits = 2;
        if (const char* v = getenv("IK2_HEAD_PROXY_BITS")) proxy_bits = (std::atoi(v) == 1) ? 1 : 2;
        int proxy_k = std::min(c.n_vocab, kCandCap);
        if (const char* v = getenv("IK2_HEAD_PROXY_K")) proxy_k = std::clamp(std::atoi(v), 64, std::min(c.n_vocab, kCandCap));
        if (C % 32 == 0 && C <= 4096) {
            if (g_head_proxy.init(proxy_bits, (int)C, c.n_vocab, proxy_k, g_s,
                                  [&](int r0, int rn, float* d_tmp, cudaStream_t s) {
                                      k::decode_rows_f32(M.out_w.type, M.out_w.raw, M.out_w.q8, M.out_w.q8d,
                                                         r0, rn, (int)C, d_tmp, s);
                                  })) {
                std::printf("LM-head proxy: %d-bit%s, k=%d (%.1f MiB)\n",
                            g_head_proxy.bits, g_head_proxy.use_lut4 ? " LUT4" : "",
                            g_head_proxy.k_cand, g_head_proxy.bytes / 1048576.0);
                std::fflush(stdout);
            }
        }
    }
    if (d == 0 && use_head_bitplane && !use_head_bitplane_split && !g_head_bitplane.ready()) {
        bool ok = false;
        if (M.out_w.q8) {
            ok = g_head_bitplane.init_q8_attached_planar(M.out_w.q8, M.out_w.q8d, (int) C, c.n_rows, c.n_vocab, g_s);
        } else if (M.out_w.raw) {
            ok = g_head_bitplane.init_attached_raw(M.out_w.type, M.out_w.raw, (int) C, c.n_rows, c.n_vocab, g_s);
        }
        if (ok) {
            device_allocated += g_head_bitplane.total_bytes();
            std::printf("LM-head bitplane: exact 2-stage attached (%.1f MiB)\n",
                        g_head_bitplane.total_bytes() / 1048576.0);
            std::fflush(stdout);
        }
    }
#endif
    ExpertCache& EC = g_dev[d].EC;
    CU(cudaMemGetInfo(&fr, &tot));
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
    {
        // On Windows WDDM, cudaMemGetInfo can omit VRAM held by other desktop processes (browser, DWM, etc.),
        // which would silently spill allocations into Shared GPU Memory. Clamp to NVML's real physical free VRAM.
        char pci_id[64] = {};
        if (cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), d) != cudaSuccess) pci_id[0] = '\0';
        const size_t nvml_free = ik2::tier::query_win32_nvml_free_vram(pci_id, (unsigned int)d);
        if (nvml_free > 0 && nvml_free < fr) fr = nvml_free;
    }
#elif defined(_WIN32) && defined(STRATA_USE_HIP)
    {
        // On Windows WDDM, hipMemGetInfo can omit VRAM held by desktop apps (dwm.exe, browsers).
        // Clamp expert-cache sizing to DXGI's local VRAM budget headroom unless IK2_DXGI_CLAMP=0.
        const bool dxgi_clamp = !getenv("IK2_DXGI_CLAMP") || atoi(getenv("IK2_DXGI_CLAMP"));
        const auto dxgi = ik2::tier::query_win32_dxgi_vram(0x1002u);
        if (dxgi_clamp && dxgi.budget > 0 && dxgi.avail < fr) {
            std::fprintf(stderr,
                         "tintero: [vram-guard] clamping HIP free VRAM %.2f GiB -> DXGI local avail %.2f GiB "
                         "(local %.2f/%.2f GiB)\n",
                         fr / 1073741824.0, dxgi.avail / 1073741824.0, dxgi.usage / 1073741824.0,
                         dxgi.budget / 1073741824.0);
            fr = dxgi.avail;
        }
    }
#endif
    fr = free_for_budget(fr);
    // (what is left free: adaptive headroom beside a cache that streams experts in and out, 512 MiB-2 GiB so
    //  12 GB cards keep more room for experts; on Windows WDDM, GPU-served mode also keeps >= 1 GiB of real
    //  physical VRAM free so the compositor/browser never triggers silent eviction into Shared GPU Memory)
    // (--vram-gb simulates a smaller card: its headroom scales with that card's size)
    const size_t card = std::min(tot, vram_limit);
    const size_t stream_room = std::min<size_t>(size_t{2} << 30, std::max<size_t>(size_t{512} << 20, card / 16));
#ifdef _WIN32
    const size_t served_room = std::max<size_t>(stream_room, size_t{1024} << 20);
#else
    const size_t served_room = stream_room;
#endif
    const size_t room = gpu_served ? served_room : (g_fast_want ? (size_t) 256 << 20 : stream_room);
#ifndef STRATA_USE_HIP
    if (d == 0) g_kv_vmm_headroom = room;
#endif
    const size_t budget = std::min(cache_limit, fr > room ? fr - room : (size_t) 0);
    if (gpu_served)
        std::printf("VRAM: %.2f GiB free before work buffers, %.2f GiB after; %.2f GiB headroom, %.2f GiB for experts\n",
                    fr_before_work / 1073741824.0, fr / 1073741824.0, room / 1073741824.0, budget / 1073741824.0);
    EC.tp = g_tp ? d : -1;
    size_t prefill_budget = budget;
    // IK2_SERVED_STAGE (on): GPU-served prompts read the experts already in VRAM where they are and copy the others
    // through a small staging ring, instead of a separate cache of one layer's experts (1 GiB for Mini)
    const bool served_stage = gpu_served && !(getenv("IK2_SERVED_STAGE") && !std::atoi(getenv("IK2_SERVED_STAGE")));
    if (served_stage) {
        prefill_budget = 0;
    } else if (gpu_served) {
        size_t largest = 0;
        for (const Layer& ly : M.L) largest = std::max(largest, (ly.slot_bytes + 255) / 256 * 256);
        prefill_budget = std::min(budget, largest * c.E);
    }
    EC.init(M.L, dual() ? -1 : d, c.n_layer, c.E, prefill_budget);
    if (resident_only && EC.total_slots() != c.n_layer * c.E)
        die("resident-only loading: insufficient VRAM after workspace allocation; reduce --ctx or --chunk");
    std::printf("expert cache, GPU %d: %d slots across %zu pools (%.1f GiB); load %.1f s in all\n", d, EC.total_slots(),
                EC.pools.size(), EC.total_bytes() / 1073741824.0, now() - t_start);
    for (size_t p = 0; p < EC.pools.size(); ++p)
        std::printf("  pool %zu: %d slots of %.1f MiB (%.1f GiB, %d layers)\n", p, EC.pools[p].n_slots,
                    EC.pools[p].slot_bytes / 1048576.0,
                    (double) EC.pools[p].n_slots * EC.pools[p].slot_bytes / 1073741824.0, EC.pools[p].n_layers);
    bool vram_backed_surplus_ram = false;
    if ((!counts.empty() && (!g_fast_want || warm)) || g_ep) {
        // Expert-parallel prefetch starts with uniform popularity on a cold run.
        std::vector<uint64_t> uniform;
        if (counts.empty()) uniform.assign(size_t(c.n_layer) * c.E, 1);
        const auto& cnt = counts.empty() ? uniform : counts;
        const double tw = now();
        const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
        int n = 0;
        for (size_t p = 0; p < EC.pools.size(); ++p) {
            std::vector<int> idx;
            for (int l = 0; l < c.n_layer; ++l)
                if (EC.layer_pool[l] == (int) p && !(host_mmap && fits && layer_transcoded[l]))
                    for (int e = 0; e < c.E; ++e)
                        if (g_ep ? ep_owner(l, e) == d : cnt[l * c.E + e] > 0) idx.push_back(l * c.E + e);
            // the most picked first; the chosen ones then go in least picked first, so that the evictions that
            // start from the oldest take the least picked
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
            const int k = std::min((int) idx.size(), EC.pools[p].n_active);
            if (g_host_store.active && d == 0) {
                std::vector<std::pair<int, int>> warm_items;
                std::vector<uint8_t*> warm_dsts;
                warm_items.reserve(k);
                warm_dsts.reserve(k);
                for (int i = k - 1; i >= 0; --i) {
                    const int l = idx[i] / c.E, e = idx[i] % c.E;
                    uint8_t* dst = EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, false, true);
                    if (!counts.empty())
                        EC.pools[p].freq[EC.loc[idx[i]]] = std::min<uint64_t>(2, cnt[idx[i]]);
                    warm_items.push_back({l, e});
                    warm_dsts.push_back(dst);
                    ++n;
                }
                // warm_items[0 .. surplus-1] are the least-hot VRAM experts (evicted first on pressure).
                // Back them into surplus RAM slots right from the disk bounce buffer at zero extra disk I/O!
                const int surplus = warm_items.empty()
                                        ? 0
                                        : g_host_store.surplus_ram_slots_for_layer(warm_items[0].first, k);
                if (surplus > 0) vram_backed_surplus_ram = true;
                g_host_store.stream_from_disk(
                    warm_items,
                    [&](int i, const uint8_t* hp, size_t bytes) {
                        CU(cudaMemcpyAsync(warm_dsts[i], hp, bytes, cudaMemcpyHostToDevice, g_cs));
                        EC.bytes_up += bytes;
                        if (i < surplus) g_host_store.insert_free_ram(warm_items[i].first, warm_items[i].second, hp, 1);
                    },
                    [&]() { CU(cudaStreamSynchronize(g_cs)); });
            } else {
                for (int i = k - 1; i >= 0; --i) {
                    const int l = idx[i] / c.E, e = idx[i] % c.E;
                    EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true);
                    if (!counts.empty())
                        EC.pools[p].freq[EC.loc[idx[i]]] = std::min<uint64_t>(2, cnt[idx[i]]);
                    ++n;
                }
            }
        }
        CU(cudaStreamSynchronize(g_cs));
        ++EC.tick;   // (taken in the tick the first prefetch uses, they would all count as in use: none evictable)
        // the profile also seeds the prefetch's picture of which experts a pass uses (W.use, as 100k picks a
        // layer): without it the first long-enough request prefetches all 18k experts
        W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
        for (int l = 0; l < c.n_layer; ++l) {
            long double sum = 0;
            for (int e = 0; e < c.E; ++e) sum += cnt[(size_t) l * c.E + e];
            if (sum <= 0) continue;
            for (int e = 0; e < c.E; ++e) {
                W.use[(size_t) l * c.E + e] = (uint64_t) (100000.0L * cnt[(size_t) l * c.E + e] / sum + 0.5L);
                W.use_tot[l] += W.use[(size_t) l * c.E + e];
            }
        }
        std::printf("warm: %d experts (%.1f GiB) copied in %.1f s\n", n, (EC.bytes_up - b0) / 1073741824.0,
                    now() - tw);
        EC.misses = m0, EC.bytes_up = b0;
    }
    if (g_host_store.active && d == 0) {
        const double twr = now();
        const auto wr =
            g_host_store.warm_ram(counts, [&](int l, int e) { return EC.has(l, e); }, vram_backed_surplus_ram);
        std::printf("warm RAM tier: %d experts (%.1f GiB) loaded in %.1f s\n", wr.loaded,
                    wr.bytes / 1073741824.0, now() - twr);
        std::fflush(stdout);
    }
    if (g_fast_want && d == 0) {   // the resident path: every expert in now, and where each is on the device
        auto blocks = [](const Mat& m) { return m.raw || m.q8; };   // (kept as the GGUF's blocks, whole or planar)
        bool all = !EC.pools.empty(), raw = blocks(M.out_w) || g_head_bitplane.owns_q8_planes();
        for (const auto& P : EC.pools) all = all && P.n_active >= P.n_layers * c.E;
        for (const auto& Ly : M.L)
            raw = raw && blocks(Ly.wo) && (Ly.sliding ? blocks(Ly.wqkvrg) : (blocks(Ly.wqrg) && blocks(Ly.wk) && blocks(Ly.wv)));
        if (gpu_served) {
            if (!raw) die("GPU-served expert decode requires dense block weights");
            if (W.use.empty() && counts.size() == (size_t)c.n_layer * c.E) {
                W.use.assign((size_t)c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
                for (int l = 0; l < c.n_layer; ++l) {
                    long double sum = 0;
                    for (int e = 0; e < c.E; ++e) sum += counts[(size_t)l * c.E + e];
                    if (sum <= 0) continue;
                    for (int e = 0; e < c.E; ++e) {
                        W.use[(size_t)l * c.E + e] = (uint32_t)(100000.0L * counts[(size_t)l * c.E + e] / sum + 0.5L);
                        W.use_tot[l] += W.use[(size_t)l * c.E + e];
                    }
                }
            }
            served.init(M, budget - EC.total_bytes(), counts, served_stage, g_kv_vmm_enabled);
            served.init_block_staging(M, W.lg_cap * sizeof(float));
            if (g_block && (drafter || suffix_window)) {
                const int req_wmax = getenv("IK2_DRAFT_WIDTH")
                    ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax)
                    : 5;
                const auto plan = ik2::plan_served_block(served.max_block_tokens, batch_width, req_wmax);
                if (!plan.allow_block) {
                    g_block = false;
                    std::fprintf(stderr,
                                 "GPU-served block verification disabled: per-visit VRAM staging fits at most %d token(s); "
                                 "falling back to single-token / forward path\n",
                                 served.max_block_tokens);
                } else if (plan.wmax_clamped) {
                    std::fprintf(stderr,
                                 "GPU-served block verification: clamping draft width from %d to %d to fit per-visit VRAM staging\n",
                                 req_wmax, plan.clamped_wmax);
                }
            }
            g_fast = true;
        } else if (all && raw) {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            bool use_fast_load = false;
            constexpr size_t kStageBytes = 64ULL << 20;
            uint8_t* stage[2] = {};
            cudaEvent_t stage_done[2] = {};
            bool stage_used[2] = {false, false};
            int stage_idx = 0;
            const int pack_threads = std::max(1, std::min(threads > 0 ? threads : 8, 12));
            const char* fast_load = getenv("IK2_FAST_LOAD");
#ifdef STRATA_USE_HIP
            // Opt in on low-RAM hosts to avoid DMA directly from file-backed pages.
            const std::string arch(hip_props.gcnArchName);
            const bool stage_mmap = fast_load && atoi(fast_load) != 0 &&
                                    (arch.starts_with("gfx1200") || arch.starts_with("gfx1201"));
#else
            const bool stage_mmap = !fast_load || atoi(fast_load) != 0;
#endif
            if (host_mmap && EC.tp < 0 && stage_mmap) {
                if (cudaHostAlloc(&stage[0], kStageBytes, cudaHostAllocDefault) == cudaSuccess &&
                    cudaHostAlloc(&stage[1], kStageBytes, cudaHostAllocDefault) == cudaSuccess) {
                    CU(cudaEventCreateWithFlags(&stage_done[0], cudaEventDisableTiming));
                    CU(cudaEventCreateWithFlags(&stage_done[1], cudaEventDisableTiming));
                    use_fast_load = true;
                } else {
                    (void)cudaGetLastError();
                    if (stage[0]) (void)cudaFreeHost(stage[0]);
                    stage[0] = stage[1] = nullptr;
                }
            }
            std::vector<std::vector<Shards::FileSpan>> exp_spans(c.n_layer);
            if (host_mmap) {
                for (const auto& J : exp_jobs) {
                    const auto* ti = S.info(J.name);
                    if (!ti) continue;
                    const int fi = S.file_of(J.name);
                    const uint64_t off = S.file_offset(J.name);
                    const size_t nb = tensor_bytes(*ti);
                    if (nb > 0) exp_spans[J.l].push_back({fi, off, off + nb});
                }
            }
            auto prefetch_layer_mmap = [&](int layer_idx) {
#ifndef _WIN32
                if (!host_mmap || layer_idx < 0 || layer_idx >= c.n_layer) return;
                const size_t pg = strata::GgufFile::os_page_size();
                for (const auto& J : exp_jobs) {
                    if (J.l != layer_idx) continue;
                    const uint8_t* p = S.data(J.name);
                    const size_t a0 = (size_t) p & ~(pg - 1);
                    ::madvise((void*) a0, (size_t) p - a0 + tensor_bytes(*S.info(J.name)), MADV_WILLNEED);
                }
#else
                (void)layer_idx;
#endif
            };
            // Temporary GPU scratch for load-time Q8_0 -> 4-bit transcoding on resident mmap layers.
            uint8_t* d_tc_q8 = nullptr;
            unsigned int* d_tc_amax = nullptr;
            float* d_tc_scales = nullptr;
            int tc_gpu_chunk_e = 0;
            bool has_mmap_tc = false;
            size_t max_tc_raw_slot = 0;
            if (host_mmap && transcode_active) {
                for (int l = 0; l < c.n_layer; ++l) {
                    if (!layer_transcoded[l]) continue;
                    has_mmap_tc = true;
                    max_tc_raw_slot = std::max(max_tc_raw_slot,
                                               raw_exp_meta[l].eb[0] + raw_exp_meta[l].eb[1] + raw_exp_meta[l].eb[2]);
                }
            }
            if (has_mmap_tc && max_tc_raw_slot > 0) {
                for (int try_e : {4, 2, 1}) {
                    if (cudaMalloc(&d_tc_q8, (size_t)try_e * max_tc_raw_slot) == cudaSuccess) {
                        tc_gpu_chunk_e = try_e;
                        break;
                    }
                    (void)cudaGetLastError();
                    d_tc_q8 = nullptr;
                }
                if (d_tc_q8 && coda_plan.target_type == k::kNVFP4) {
                    if (cudaMalloc(&d_tc_amax, sizeof(unsigned int)) != cudaSuccess ||
                        cudaMalloc(&d_tc_scales, (size_t)3 * c.E * sizeof(float)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        if (d_tc_amax) (void)cudaFree(d_tc_amax);
                        if (d_tc_scales) (void)cudaFree(d_tc_scales);
                        (void)cudaFree(d_tc_q8);
                        d_tc_q8 = nullptr;
                        d_tc_amax = nullptr;
                        d_tc_scales = nullptr;
                        tc_gpu_chunk_e = 0;
                    }
                }
            }
            double t_tc_total = 0.0;
            int n_tc_layers_done = 0;

            prefetch_layer_mmap(0);
            for (int l = 0; l < c.n_layer; ++l) {
                if (l + 1 < c.n_layer) prefetch_layer_mmap(l + 1);
                Layer& ly = M.L[l];
                const size_t pitch = EC.pools[EC.layer_pool[l]].slot_bytes;
                if (host_mmap && layer_transcoded[l]) {
                    const double t_tc0 = now();
                    if (ly.ty[0] == k::kNVFP4) {
                        for (int r = 0; r < 3; ++r) ly.scale[r].assign(c.E, 1.0f);
                    }
                    const uint8_t* raw_p[3] = {};
                    for (const auto& J : exp_jobs) {
                        if (J.l != l) continue;
                        const uint8_t* p = S.data(J.name);
                        for (size_t i = 0; i < J.roles.size(); ++i)
                            raw_p[J.roles[i]] = p + i * raw_exp_meta[l].eb[J.roles[i]];
                    }
                    std::vector<uint8_t*> dst_ptrs(c.E, nullptr);
                    for (int e = 0; e < c.E; ++e) {
                        if (EC.has(l, e)) continue;
                        dst_ptrs[e] = EC.get(ly, l, e, EC.tick, g_cs, nullptr, false, true);
                        ++n;
                    }
                    const size_t raw_eb0 = raw_exp_meta[l].eb[0];
                    const size_t raw_eb1 = raw_exp_meta[l].eb[1];
                    const size_t raw_eb2 = raw_exp_meta[l].eb[2];
                    const size_t raw_slot = raw_eb0 + raw_eb1 + raw_eb2;
                    const size_t active_bytes = ly.eb[0] + ly.eb[1] + ly.eb[2];
                    const size_t raw_role_off[3] = {0, raw_eb0, raw_eb0 + raw_eb1};
                    const size_t dst_role_off[3] = {0, ly.eb[0], ly.eb[0] + ly.eb[1]};

                    if (tc_gpu_chunk_e > 0) {
                        const int chunk_e = use_fast_load
                            ? std::min(tc_gpu_chunk_e, std::max(1, (int)(kStageBytes / raw_slot)))
                            : tc_gpu_chunk_e;
                        std::vector<uint8_t> fallback_buf;
                        if (!use_fast_load) fallback_buf.resize((size_t)chunk_e * raw_slot);
                        for (int e0 = 0; e0 < c.E; e0 += chunk_e) {
                            const int cnt = std::min(chunk_e, c.E - e0);
                            uint8_t* hbuf = nullptr;
                            int b = 0;
                            if (use_fast_load) {
                                b = stage_idx++ & 1;
                                if (stage_used[b]) CU(cudaEventSynchronize(stage_done[b]));
                                hbuf = stage[b];
                            } else {
                                hbuf = fallback_buf.data();
                            }
                            const int nt = std::min(pack_threads, cnt);
                            auto pack_raw = [&](int lo, int hi) {
                                for (int k = lo; k < hi; ++k) {
                                    uint8_t* dp = hbuf + (size_t)k * raw_slot;
                                    for (int r = 0; r < 3; ++r) {
                                        std::memcpy(dp + raw_role_off[r],
                                                    raw_p[r] + (size_t)(e0 + k) * raw_exp_meta[l].stride[r],
                                                    raw_exp_meta[l].eb[r]);
                                    }
                                }
                            };
                            if (nt <= 1) {
                                pack_raw(0, cnt);
                            } else {
                                std::vector<std::thread> workers;
                                workers.reserve(nt - 1);
                                for (int t = 0; t < nt; ++t) {
                                    const int lo = cnt * t / nt, hi = cnt * (t + 1) / nt;
                                    if (t + 1 < nt) workers.emplace_back(pack_raw, lo, hi);
                                    else pack_raw(lo, hi);
                                }
                                for (auto& w : workers) w.join();
                            }
                            CU(cudaMemcpyAsync(d_tc_q8, hbuf, (size_t)cnt * raw_slot, cudaMemcpyHostToDevice, g_cs));
                            if (use_fast_load) {
                                CU(cudaEventRecord(stage_done[b], g_cs));
                                stage_used[b] = true;
                            }
                            for (int i = 0; i < cnt; ++i) {
                                const int e = e0 + i;
                                uint8_t* dst_e = dst_ptrs[e];
                                if (!dst_e) continue;
                                const uint8_t* d_src_e = d_tc_q8 + (size_t)i * raw_slot;
                                if (ly.ty[0] == k::kNVFP4) {
                                    const size_t n_vals = (size_t)c.F * C;
                                    for (int r = 0; r < 3; ++r) {
                                        k::transcode_q8_0_to_nvfp4(d_src_e + raw_role_off[r],
                                                                   dst_e + dst_role_off[r], d_tc_amax,
                                                                   d_tc_scales + (size_t)r * c.E + e, n_vals, g_cs);
                                    }
                                } else {
                                    k::transcode_q8_0_to_iq4_nl(d_src_e, dst_e, (size_t)3 * c.F * C, g_cs);
                                }
                            }
                            if (!use_fast_load) CU(cudaStreamSynchronize(g_cs));
                            EC.bytes_up += (size_t)cnt * active_bytes;
                        }
                        if (ly.ty[0] == k::kNVFP4) {
                            for (int r = 0; r < 3; ++r) {
                                CU(cudaMemcpyAsync(ly.scale[r].data(), d_tc_scales + (size_t)r * c.E,
                                                   (size_t)c.E * sizeof(float), cudaMemcpyDeviceToHost, g_cs));
                            }
                            CU(cudaStreamSynchronize(g_cs));
                        }
                    } else {
                        // Zero-extra-VRAM fallback: transcode on parallel host threads into pinned stage ring.
                        const int chunk_e = use_fast_load ? std::max(1, (int)(kStageBytes / pitch)) : 8;
                        std::vector<uint8_t> fallback_buf;
                        if (!use_fast_load) fallback_buf.resize((size_t)chunk_e * pitch);
                        for (int e0 = 0; e0 < c.E; e0 += chunk_e) {
                            const int cnt = std::min(chunk_e, c.E - e0);
                            uint8_t* hbuf = nullptr;
                            int b = 0;
                            if (use_fast_load) {
                                b = stage_idx++ & 1;
                                if (stage_used[b]) CU(cudaEventSynchronize(stage_done[b]));
                                hbuf = stage[b];
                            } else {
                                hbuf = fallback_buf.data();
                            }
                            const int nt = std::min(pack_threads, cnt);
                            auto tc_host = [&](int lo, int hi) {
                                for (int k = lo; k < hi; ++k) {
                                    const int e = e0 + k;
                                    uint8_t* dst_e = hbuf + (size_t)k * pitch;
                                    for (int r = 0; r < 3; ++r) {
                                        const uint8_t* src_r = raw_p[r] + (size_t)e * raw_exp_meta[l].stride[r];
                                        const int rows = r < 2 ? c.F : (int)C, cols = r < 2 ? (int)C : c.F;
                                        if (ly.ty[r] == k::kNVFP4)
                                            ly.scale[r][e] = ik2::coda::q8_0_to_nvfp4_matrix(src_r, dst_e + dst_role_off[r], rows, cols);
                                        else
                                            ik2::coda::q8_0_to_iq4_nl_matrix(src_r, dst_e + dst_role_off[r], rows, cols);
                                    }
                                }
                            };
                            if (nt <= 1) {
                                tc_host(0, cnt);
                            } else {
                                std::vector<std::thread> workers;
                                workers.reserve(nt - 1);
                                for (int t = 0; t < nt; ++t) {
                                    const int lo = cnt * t / nt, hi = cnt * (t + 1) / nt;
                                    if (t + 1 < nt) workers.emplace_back(tc_host, lo, hi);
                                    else tc_host(lo, hi);
                                }
                                for (auto& w : workers) w.join();
                            }
                            for (int k = 0; k < cnt; ++k) {
                                if (dst_ptrs[e0 + k]) {
                                    CU(cudaMemcpyAsync(dst_ptrs[e0 + k], hbuf + (size_t)k * pitch, active_bytes,
                                                       cudaMemcpyHostToDevice, g_cs));
                                }
                            }
                            if (use_fast_load) {
                                CU(cudaEventRecord(stage_done[b], g_cs));
                                stage_used[b] = true;
                            } else {
                                CU(cudaStreamSynchronize(g_cs));
                            }
                            EC.bytes_up += (size_t)cnt * active_bytes;
                        }
                    }
                    if (!exp_spans[l].empty()) {
                        if (!use_fast_load) CU(cudaStreamSynchronize(g_cs));
                        S.release_spans(exp_spans[l]);
                    }
                    t_tc_total += now() - t_tc0;
                    ++n_tc_layers_done;
                    continue;
                }
                const bool bulk = use_fast_load && pitch <= kStageBytes;
                // Warm profiles can leave holes. Only combine consecutive missing
                // experts that the allocator placed in consecutive physical slots.
                uint8_t* first = nullptr;
                int start = 0, count = 0;
                auto flush = [&] {
                    if (!count) return;
                    const size_t active_bytes = ly.eb[0] + ly.eb[1] + ly.eb[2];
                    const int chunk_e = std::max(1, (int)(kStageBytes / pitch));
                    for (int off_e = 0; off_e < count; off_e += chunk_e) {
                        const int cnt = std::min(chunk_e, count - off_e);
                        const int b = stage_idx++ & 1;
                        if (stage_used[b]) CU(cudaEventSynchronize(stage_done[b]));
                        uint8_t* sbuf = stage[b];
                        const int nt = std::min(pack_threads, cnt);
                        auto pack_range = [&](int lo, int hi) {
                            for (int k = lo; k < hi; ++k) {
                                uint8_t* dst_e = sbuf + (size_t)k * pitch;
                                size_t off = 0;
                                for (int r = 0; r < 3; ++r) {
                                    std::memcpy(dst_e + off,
                                                ly.host[r] + (size_t)(start + off_e + k) * ly.stride[r],
                                                ly.eb[r]);
                                    off += ly.eb[r];
                                }
                            }
                        };
                        if (nt <= 1) {
                            pack_range(0, cnt);
                        } else {
                            std::vector<std::thread> workers;
                            workers.reserve(nt - 1);
                            for (int t = 0; t < nt; ++t) {
                                const int lo = cnt * t / nt, hi = cnt * (t + 1) / nt;
                                if (t + 1 < nt) workers.emplace_back(pack_range, lo, hi);
                                else pack_range(lo, hi);
                            }
                            for (auto& w : workers) w.join();
                        }
                        CU(cudaMemcpyAsync(first + (size_t)off_e * pitch, sbuf, (size_t)cnt * pitch,
                                           cudaMemcpyHostToDevice, g_cs));
                        CU(cudaEventRecord(stage_done[b], g_cs));
                        stage_used[b] = true;
                        EC.bytes_up += (size_t)cnt * active_bytes;
                    }
                    count = 0;
                };
                for (int e = 0; e < c.E; ++e) {
                    if (EC.has(l, e)) continue;
                    uint8_t* dst = EC.get(ly, l, e, EC.tick, g_cs, nullptr, !bulk, true);
                    ++n;
                    if (!bulk) continue;
                    if (count && (e != start + count || dst != first + count * pitch)) flush();
                    if (!count) first = dst, start = e;
                    ++count;
                }
                flush();
                if (host_mmap && !exp_spans[l].empty()) {
                    // Non-bulk copies read directly from the mmapped GGUF on g_cs; wait before
                    // releasing this layer's mapped pages. Bulk copies already packed into stage[].
                    if (!bulk) CU(cudaStreamSynchronize(g_cs));
                    S.release_spans(exp_spans[l]);
                }
            }
            CU(cudaStreamSynchronize(g_cs));
            if (d_tc_q8) CU(cudaFree(d_tc_q8));
            if (d_tc_amax) CU(cudaFree(d_tc_amax));
            if (d_tc_scales) CU(cudaFree(d_tc_scales));
            if (n_tc_layers_done > 0) {
                std::printf("coda transcode (%s): %d layers (%d experts) in %.0f ms\n",
                            tc_gpu_chunk_e > 0 ? "GPU" : "host fallback", n_tc_layers_done,
                            n_tc_layers_done * c.E, t_tc_total * 1000.0);
            }
            if (use_fast_load) {
                CU(cudaEventDestroy(stage_done[0]));
                CU(cudaEventDestroy(stage_done[1]));
                CU(cudaFreeHost(stage[0]));
                CU(cudaFreeHost(stage[1]));
            }
            ++EC.tick;
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& Ly = M.L[l];
                const auto& P = EC.pools[EC.layer_pool[l]];
                std::vector<const uint8_t*> tab(c.E);
                for (int e = 0; e < c.E; ++e) tab[e] = P.data + (size_t) EC.loc[(size_t) l * c.E + e] * P.slot_bytes;
                if (stage_cold)
                    Ly.tier_cold = dalloc<uint8_t>(c.E);
                Ly.tab_blob = dalloc<const uint8_t*>(c.E);
                CU(cudaMemcpy(Ly.tab_blob, tab.data(), (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice));
                Ly.tab_h = tab;
                for (int r = 0; r < 3; ++r)
                    if (!Ly.tab_sc[r] && !Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
            }
            EC.misses = m0, EC.bytes_up = b0;
            g_fast = true;
            std::printf("resident: every expert in VRAM (%d copied in %.1f s); tokens take the resident path%s\n", n,
                        now() - tw, g_graph ? ", one graph replay per decode step" : "");
        } else {
            if (resident_only) die("resident-only loading: the dense matrix layout cannot use the resident decoder");
            std::printf("resident path off: %s\n", all ? "a dense matrix is not kept as blocks" : "the cache does not hold every expert");
        }
    }
    std::fflush(stdout);
    }
    if (!g_profile_out.empty()) {
        g_pop = std::move(counts);
        if (g_pop.empty()) g_pop.resize(size_t(c.n_layer) * c.E);
        if (g_fast && !output) {
            g_pop_device = dalloc<unsigned long long>(g_pop.size());
            CU(cudaMemset(g_pop_device, 0, g_pop.size() * sizeof(*g_pop_device)));
        }
    }
    if (g_sparse_decode) {
        if (!g_fast || g_prof || g_rec || g_trace || host_profile() || !dump.empty())
            die("IK2_SPARSE_DECODE requires the resident decoder without tracing, profiling or dumps");
        std::fprintf(stderr, "sparse decode enabled: 224 x 64 global keys from position 32768; dense prefill\n");
    }
#ifdef STRATA_USE_HIP
    if ((drafter || suffix_window) && g_block) {
        const bool planar = M.out_w.q8 && std::all_of(M.L.begin(), M.L.end(), [](const Layer& ly) {
            return ly.wo.q8 && (ly.sliding ? ly.wqkvrg.q8 != nullptr : ly.wqrg.q8 && ly.wk.q8 && ly.wv.q8);
        });
        if (!planar) {
            g_block = false;
            std::fprintf(stderr, "HIP block verification requires planar Q8 projections and output head; using ordinary verification\n");
        }
    }
    if (serve && drafter && !(g_fast && g_block))
        die("HIP drafter serving requires all experts resident and planar Q8 projections and head");
    // A multi-slot server already verifies sequence rows. A dedicated server
    // can use the same path with all positions mapped to its single KV slot.
    if (batch_width == 1 && getenv("IK2_DRAFT_SEQUENCE_VERIFY") && atoi(getenv("IK2_DRAFT_SEQUENCE_VERIFY"))) {
        const std::string arch(hip_props.gcnArchName);
        if (arch.substr(0, arch.find(':')) != "gfx1201" || !draft_mask || !g_fast || !g_block || g_sparse_decode)
            die("IK2_DRAFT_SEQUENCE_VERIFY requires resident DFlash2 block verification on gfx1201 without sparse decode");
        g_blk.zero_slots = dalloc<int>(kBlockMax);
        CU(cudaMemset(g_blk.zero_slots, 0, kBlockMax * sizeof(int)));
        std::fprintf(stderr, "DFlash2 using sequence verification on one slot\n");
    }
#endif
    // Keep space for allocations made on demand, including the image encoder.
    const size_t reserve =
        (size_t)(getenv("IK2_HEADROOM_MIB") ? std::max(0, atoi(getenv("IK2_HEADROOM_MIB"))) : 1536) << 20;
#ifdef STRATA_USE_HIP
    if (g_fast && getenv("IK2_PREFILL_DENSE") && atoi(getenv("IK2_PREFILL_DENSE"))) {
        std::vector<Mat*> projections;
        size_t elements = 0;
        const bool selective = atoi(getenv("IK2_PREFILL_DENSE")) == 2;
        for (auto& layer : M.L) {
            for (Mat* m : {&layer.wqkvrg, &layer.wqrg, &layer.wk, &layer.wv, &layer.wo}) {
                const bool fused = m == &layer.wqkvrg || m == &layer.wqrg;
                if (m->q8 && !m->f16 && (!selective || fused)) {
                    projections.push_back(m);
                    elements += (size_t)m->N * m->K;
                }
            }
        }
        size_t free_bytes, total_bytes;
        CU(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (elements && elements * sizeof(uint16_t) + reserve <= free_bytes) {
            auto* dst = dalloc<uint16_t>(elements);
            for (auto* m : projections) {
                const size_t n = (size_t)m->N * m->K;
                m->f16 = dst;
                k::decode_q8p_f16(m->q8, m->q8d, n, dst, g_s);
                dst += n;
            }
            CU(cudaStreamSynchronize(g_s));
            std::fprintf(stderr, "prefill dense projections: %zu FP16 matrices, %.0f MiB\n",
                         projections.size(), elements / 524288.0);
        } else {
            std::fprintf(stderr, "prefill dense projections: using per-call dequantization (%.0f MiB available after headroom)\n",
                         free_bytes > reserve ? (free_bytes - reserve) / 1048576.0 : 0.0);
        }
    }
#endif
    if (g_managed_experts) {
        CU(cudaStreamSynchronize(g_s));
        size_t remaining = 0, total = 0;
        CU(cudaMemGetInfo(&remaining, &total));
        g_kv_room = remaining > reserve ? remaining - reserve : 0;
    }
    // the caches' counters, summed over the GPUs
    auto ec_sum = [&](auto f) {
        double v = 0;
        for (auto& D : g_dev) v += (double) f(D.EC);
        return v;
    };

    const bool spec_metrics_on = env_enabled("TINTERO_SPEC_METRICS");
    const bool dflash = ik2::draft::is_dflash2(drafter);
    const char* draft_mode = dflash ? "dflash2" : "mtp";
    const int served_spec_max_ctx =
        gpu_served ? (getenv("IK2_SERVED_SPEC_MAX_CTX") ? std::max(0, atoi(getenv("IK2_SERVED_SPEC_MAX_CTX")))
                                                        : ik2::kServedDefaultSpecMaxCtx)
                   : 0;
    if (serve) {
        // Where each (layer, expert) is, counted once at its fastest place: VRAM (a cache slot on any GPU,
        // or a GPU-served hot slot), else host RAM (the pinned copy or the 3-tier store's RAM slots), else
        // only the model file (IK2_HOST=mmap or the 3-tier store's disk tier).
        const int total = c.n_layer * c.E;
        int vram = 0, ram = 0;
        size_t cache_bytes = 0, pool_bytes = 0;
        if (gpu_served) {
            vram = std::min(total, served.hot_slots);
            ram = total - vram;
            cache_bytes = served.vram_bytes;
            pool_bytes = host_total;
        } else {
            for (const auto& D : g_dev) cache_bytes += D.EC.total_bytes();
            for (int l = 0; l < c.n_layer; ++l) {
                for (int e = 0; e < c.E; ++e) {
                    bool in_vram = false;
                    for (const auto& D : g_dev)
                        in_vram = in_vram || (D.EC.loc.size() == (size_t) total && D.EC.has(l, e));
                    if (in_vram) ++vram;
                    else if (g_host_store.active ? g_host_store.has_in_ram(l, e) : !host_mmap) ++ram;
                }
            }
            if (g_host_store.active) pool_bytes = g_host_store.total_ram_bytes();
            else if (!host_mmap) pool_bytes = host_total;
        }
        char buf[256];
        std::snprintf(buf, sizeof buf, " experts_total=%d experts_vram=%d experts_ram=%d experts_disk=%d expert_cache_mib=%zu",
                      total, vram, ram, total - vram - ram, cache_bytes >> 20);
        g_expert_info = buf;
        if (pool_bytes) g_expert_info += " host_pool_mib=" + std::to_string(pool_bytes >> 20);
        g_expert_info += plan_info;
    }
    if (serve) {
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);   // (Inkling 2's <|endoftext|>)
        }
        // Extract GGUF tokenizer tables before S.files may be closed so native JSON
        // grammar decoding can build its vocabulary index lazily on first use.
        struct Ik2TokMeta {
            std::string model;
            std::vector<std::string> tokens;
            std::vector<int32_t> token_types;
        } tok_meta;
        if (!S.files.empty()) {
            if (const auto* m = S.files[0]->get("tokenizer.ggml.model")) tok_meta.model = m->s;
            strata::MetaValue entries;
            if (S.files[0]->get_full("tokenizer.ggml.tokens", entries)) {
                tok_meta.tokens.reserve(entries.items.size());
                for (const auto& item : entries.items) tok_meta.tokens.push_back(item.s);
            }
            strata::MetaValue types;
            if (S.files[0]->get_full("tokenizer.ggml.token_type", types)) {
                tok_meta.token_types.reserve(types.items.size());
                for (const auto& item : types.items) tok_meta.token_types.push_back(static_cast<int32_t>(item.u));
            }
        }
        std::unique_ptr<tintero::json_grammar::Vocab> grammar_vocab;
        auto ensure_grammar_vocab = [&]() -> const tintero::json_grammar::Vocab& {
            if (!grammar_vocab) {
                if (tok_meta.tokens.empty())
                    throw tintero::json_grammar::SchemaError("model GGUF is missing tokenizer.ggml.tokens");
                grammar_vocab = std::make_unique<tintero::json_grammar::Vocab>(
                    tintero::json_grammar::Vocab::from_gguf(tok_meta.tokens, tok_meta.token_types, tok_meta.model));
                tok_meta.tokens.clear();
                tok_meta.token_types.clear();
            }
            return *grammar_vocab;
        };
        std::vector<uint8_t> embd_owned;
        if (g_fast && host_mmap && !g_managed_experts) {
            const size_t embd_bytes = (size_t) c.n_vocab * (c.C / k::block_values(M.embd_type)) * k::block_bytes(M.embd_type);
            embd_owned.assign(M.embd, M.embd + embd_bytes);
            M.embd = embd_owned.data();
            for (auto& Ly : M.L) Ly.host[0] = Ly.host[1] = Ly.host[2] = nullptr;
            S.by_name.clear();
            S.files.clear();
        }
        // --serve: requests on stdin, a line each - "GEN max_new temperature top_p seed stop,stop ids,ids,..." - and
        // the answer on stdout as "@TOK id" lines then "@END reason prompt_tokens cached_tokens prompt_s gen_s".  The
        // tokens whose state the model holds are kept: a request that starts with them runs only what follows.
        double t_exp = 0;
        // Save short conv histories and sliding KV at the prompt end, optionally also at
        // aligned chunk boundaries. Global rows before a checkpoint stay in place.
        using Snap = PromptSnap;
        struct Conversation {
            std::vector<int> hist;
            std::vector<uint64_t> hist_sig;
            std::vector<float> last;
            std::vector<Snap> snaps;
            tintero::PrefixArchive::Source disk_source;
            int snap_next = 0;
            uint64_t used = 0;
            bool ablate = false;
            uint64_t lora_generation = 0;

            // A branch invalidates later snapshots. Fill holes before replacing a live one.
            Snap& next_snapshot() {
                for (size_t i = 0; i < snaps.size(); ++i) {
                    const int index = (snap_next + int(i)) % int(snaps.size());
                    if (snaps[index].pos < 0) {
                        snap_next = index;
                        break;
                    }
                }
                Snap& sn = snaps[snap_next];
                snap_next = (snap_next + 1) % int(snaps.size());
                return sn;
            }
        };
        std::vector<Conversation> conversations(cache_slots);
        int active_slot = 0;
        uint64_t request_order = 0;
        if (batch_width == 1) for (auto& convo : conversations) convo.snaps.resize(std::max(1, 8 / cache_slots));
        if (point_step)
            std::fprintf(stderr, "ik2 prefix: step=%d chunk=%d interior_limit=%zu per slot\n",
                         point_step, chunk, conversations.front().snaps.size() - 1);
        for (auto& convo : conversations) for (auto& sn : convo.snaps) {
            sn.kv_k.resize(M.V.size());
            sn.kv_v.resize(M.V.size());
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                auto& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                const size_t cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) sn.h.push_back(dalloc<float>(3 * cc[i]));
            }
        }
        auto snap_copy = [&](Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = kv_row_bytes(KD, true);
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i];
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, cudaMemcpyDeviceToDevice, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = Ly.kc8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = Ly.vc8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    const size_t bytes = (size_t)w * row_b;
                    if (save && sn.kv_k[l].size() < bytes) sn.kv_k[l].resize(bytes);
                    if (save && sn.kv_v[l].size() < bytes) sn.kv_v[l].resize(bytes);
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            if (drafter && !dflash) {
                use_dev(0);
                for (const auto& span : ik2::draft::cache_spans(drafter)) {
                    if (span.rows != 1) continue;
                    if (save) sn.draft_rnn.resize(span.row_bytes / sizeof(float));
                    if (!sn.draft_rnn.empty())
                        CU(cudaMemcpyAsync(save ? (void*) sn.draft_rnn.data() : span.ptr,
                                           save ? span.ptr : (const void*) sn.draft_rnn.data(),
                                           span.row_bytes, kv_dir, g_s));
                    break;
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto save_snapshot = [&](Conversation& slot, int pos, const std::vector<float>* logits) {
            Snap& sn = slot.next_snapshot();
            try {
                sn.pos = pos;
                if (logits) sn.logits = *logits;
                else sn.logits.clear();
                snap_copy(sn, true);
            } catch (const std::bad_alloc&) {
                if (!point_step) throw;
                // A window allocation can fail after earlier copies were submitted.
                SlotStorage::sync();
                sn.discard_windows();
                std::fprintf(stderr, "ik2 prefix: skipping optional snapshot, out of host memory\n");
            }
        };
        auto clear_meta = [](Conversation& slot) {
            for (auto& sn : slot.snaps) {
                sn.pos = -1;
                sn.logits.clear();
                sn.draft_rnn.clear();
            }
            slot.hist.clear();
            slot.hist_sig.clear();
            slot.disk_source.reset();
            slot.last.clear();
            slot.used = 0;
            slot.ablate = false;
            slot.lora_generation = 0;
        };
        auto reset = [&](Conversation& slot) {
            clear_meta(slot);
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis);
                use_dev(Ly.dev);
                CU(cudaMemset(Ly.h_k, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_v, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_attn, 0, 3 * C * 4));
                CU(cudaMemset(Ly.h_mlp, 0, 3 * C * 4));
            }
            shrink_kv_slabs(M, 1);
        };

        // Live LoRA registry and per-generation host-RAM LRU prefix archive (single-GPU --serve).
        struct LiveLoraEntry {
            std::vector<LayerLoraRef> layers;
            std::vector<void*> allocs;
            size_t bytes = 0;
            int max_high_rank = 0;
            bool has_experts = false;

            LiveLoraEntry() = default;
            LiveLoraEntry(const LiveLoraEntry&) = delete;
            LiveLoraEntry& operator=(const LiveLoraEntry&) = delete;
            LiveLoraEntry(LiveLoraEntry&& o) noexcept
                : layers(std::move(o.layers)), allocs(std::move(o.allocs)), bytes(o.bytes),
                  max_high_rank(o.max_high_rank), has_experts(o.has_experts) {
                o.bytes = 0;
            }
            LiveLoraEntry& operator=(LiveLoraEntry&& o) noexcept {
                if (this != &o) {
                    release();
                    layers = std::move(o.layers);
                    allocs = std::move(o.allocs);
                    bytes = o.bytes;
                    max_high_rank = o.max_high_rank;
                    has_experts = o.has_experts;
                    o.bytes = 0;
                }
                return *this;
            }
            void release() {
                for (void* p : allocs) {
                    if (p) (void) cudaFree(p);
                }
                allocs.clear();
                layers.clear();
                bytes = 0;
            }
            ~LiveLoraEntry() { release(); }
        };
        struct LiveRegion {
            uint8_t* active = nullptr;
            size_t rows = 0, stride = 0, page = 1;
            size_t bytes(size_t length) const {
                if (rows == 1) return stride;
                return std::min(rows, (length + page - 1) / page * page) * stride;
            }
        };
        std::vector<LiveRegion> live_regions;
        size_t live_snap_conv_bytes = 0;
        if (live_lora && batch_width == 1) {
            for (const Visit& v : M.V) {
                const size_t page = M.L[v.l].paged_kv ? 16 : 1;
                const size_t row = kv_row_bytes(KD, M.L[v.l].sliding);
                const size_t padded = (size_t(v.kv_cap) + page - 1) / page * page;
                live_regions.push_back({v.kc8 ? v.kc8 : (uint8_t*) v.kc, padded, row, page});
                live_regions.push_back({v.vc8 ? v.vc8 : (uint8_t*) v.vc, padded, row, page});
                for (auto* h : {v.h_k, v.h_v}) live_regions.push_back({(uint8_t*) h, 1, 3 * KD * sizeof(float), 1});
                for (auto* h : {v.h_attn, v.h_mlp}) live_regions.push_back({(uint8_t*) h, 1, 3 * C * sizeof(float), 1});
                live_snap_conv_bytes += (2 * 3 * KD + 2 * 3 * C) * sizeof(float);
            }
            if (drafter)
                for (const auto& span : ik2::draft::cache_spans(drafter))
                    live_regions.push_back({(uint8_t*) span.ptr, span.rows, span.row_bytes, 1});
        }
        struct ArchivedPrefix {
            uint64_t lora_generation = 0;
            bool ablate = false;
            std::vector<int> hist;
            std::vector<uint64_t> hist_sig;
            std::vector<float> last;
            std::vector<uint8_t> data;
            int snap_pos = -1;
            std::vector<float> snap_logits;
            std::vector<float> snap_draft_rnn;
            std::vector<uint8_t> snap_conv;
            std::vector<std::vector<uint8_t>> snap_kv_k, snap_kv_v;

            size_t bytes() const {
                size_t b = sizeof(ArchivedPrefix) + hist.capacity() * sizeof(int) +
                           hist_sig.capacity() * sizeof(uint64_t) + last.capacity() * sizeof(float) +
                           data.capacity() + snap_logits.capacity() * sizeof(float) +
                           snap_draft_rnn.capacity() * sizeof(float) + snap_conv.capacity();
                for (const auto& v : snap_kv_k) b += v.capacity();
                for (const auto& v : snap_kv_v) b += v.capacity();
                return b;
            }
        };
        std::map<uint64_t, LiveLoraEntry> live_loras;
        std::list<ArchivedPrefix> live_prefix_archive;
        uint64_t active_lora_generation = 0;
        auto saved_prefix_bytes = [&]() -> size_t {
            size_t b = 0;
            for (const auto& e : live_prefix_archive) b += e.bytes();
            return b;
        };
        auto parse_generation = [](const std::string& text) -> uint64_t {
            if (text.empty()) throw std::invalid_argument("missing LoRA generation");
            for (char ch : text)
                if (ch < '0' || ch > '9') throw std::invalid_argument("invalid LoRA generation: " + text);
            uint64_t val = 0;
            const auto r = std::from_chars(text.data(), text.data() + text.size(), val);
            if (r.ec != std::errc{} || r.ptr != text.data() + text.size())
                throw std::invalid_argument("invalid LoRA generation: " + text);
            return val;
        };
        auto select_live_lora = [&](uint64_t generation) {
            if (generation == active_lora_generation) return;
            if (generation != 0 && !live_loras.count(generation))
                throw std::invalid_argument("unknown LoRA generation");
            use_dev(0);
            CU(cudaStreamSynchronize(g_s));
            destroy_decode_graphs();
            if (generation == 0) {
                for (int l = 0; l < c.n_layer; ++l) M.L[l].lora = {};
            } else {
                const auto& entry = live_loras.at(generation);
                for (int l = 0; l < c.n_layer; ++l) M.L[l].lora = entry.layers[l];
            }
            active_lora_generation = generation;
        };
        auto load_live_lora = [&](uint64_t generation, const std::string& spec_str) {
            if (!generation || live_loras.count(generation))
                throw std::invalid_argument("invalid or duplicate LoRA generation");
            const ik2::LoraSpec spec = ik2::parse_lora_spec(spec_str);
            strata::GgufFile file(spec.path);
            const auto parsed = ik2::layer_lora_pairs(file, arch_name, c.n_layer,
                                                      {(int) C, (int) HD, (int) KD, c.F, c.E}, spec.scale);
            bool has_exp = false;
            size_t needed_bytes = 0;
            int high_rank = 0;
            for (const ik2::LayerLora& L : parsed) {
                for (const ik2::LoraPair* p : {&L.q, &L.k, &L.v, &L.gate, &L.o}) {
                    if (!p->present() || p->scale == 0.0f) continue;
                    const size_t el = p->half ? 2 : 4;
                    needed_bytes += ((p->a->elements() * el + 3) / 4) * 4 + ((p->b->elements() * el + 3) / 4) * 4;
                    if (!p->half && p->rank > 8) high_rank = std::max(high_rank, p->rank);
                }
                for (const ik2::ExpertPair* p : {&L.gate_up, &L.down}) {
                    if (!p->present() || p->scale == 0.0f) continue;
                    has_exp = true;
                    const size_t el = p->half ? 2 : 4;
                    needed_bytes += ((p->a->elements() * el + 3) / 4) * 4 + ((p->b->elements() * el + 3) / 4) * 4;
                }
            }
            if (has_exp) {
#ifdef STRATA_USE_HIP
                if (getenv("IK2_EXPERT_MMA") && std::atoi(getenv("IK2_EXPERT_MMA")))
                    throw std::runtime_error("expert LoRA cannot ride tensor-core decode (IK2_EXPERT_MMA)");
#endif
                if (g_tp || g_ep)
                    throw std::runtime_error("expert LoRA requires single-GPU expert paths (IK2_TP / IK2_EP off)");
            }
            use_dev(0);
            Work& W0 = dev_work(0);
            const size_t extra_tmp = high_rank > W0.attn_lora_tmp_rank
                                         ? W0.attn_lora_tmp_tokens * (size_t) high_rank * sizeof(float)
                                         : 0;
            if (needed_bytes + extra_tmp > 0) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    throw std::runtime_error("could not query GPU memory for live LoRA");
                }
                constexpr size_t kHeadroom = 64ULL << 20;
                if (needed_bytes + extra_tmp + kHeadroom > free_b)
                    throw std::runtime_error("insufficient VRAM for live LoRA (" +
                                             std::to_string((needed_bytes + extra_tmp) >> 20) + " MiB needed, " +
                                             std::to_string(free_b >> 20) + " MiB free)");
            }
            LiveLoraEntry entry;
            entry.layers.resize(c.n_layer);
            entry.max_high_rank = high_rank;
            entry.has_experts = has_exp;
            auto copy_tensor = [&](const strata::TensorInfo& t) -> float* {
                const size_t raw_bytes = t.elements() * (t.type ? 2 : 4);
                const size_t alloc_bytes = ((raw_bytes + 3) / 4) * 4;
                void* dst = nullptr;
                cudaError_t err = cudaMalloc(&dst, alloc_bytes);
                if (err != cudaSuccess) {
                    (void) cudaGetLastError();
                    throw std::runtime_error(std::string("cudaMalloc failed for live LoRA: ") + cudaGetErrorString(err));
                }
                entry.allocs.push_back(dst);
                entry.bytes += alloc_bytes;
                err = cudaMemcpy(dst, file.tensor_data(t), raw_bytes, cudaMemcpyHostToDevice);
                if (err != cudaSuccess) {
                    (void) cudaGetLastError();
                    throw std::runtime_error(std::string("cudaMemcpy failed for live LoRA: ") + cudaGetErrorString(err));
                }
                return static_cast<float*>(dst);
            };
            for (int l = 0; l < c.n_layer; ++l) {
                const ik2::LayerLora& L = parsed[l];
                LayerLoraRef& dst = entry.layers[l];
                auto add_attn = [&](const ik2::LoraPair& pair, std::vector<LoraRef>& out) {
                    if (!pair.present() || pair.scale == 0.0f) return;
                    out.push_back({copy_tensor(*pair.a), copy_tensor(*pair.b), pair.rank, pair.in, pair.out, pair.scale,
                                   pair.half});
                };
                auto add_exp = [&](const ik2::ExpertPair& pair, std::vector<k::ExpertLora>& out) {
                    if (!pair.present() || pair.scale == 0.0f) return;
                    out.push_back({copy_tensor(*pair.a), copy_tensor(*pair.b), pair.rank, pair.in, pair.out,
                                   pair.experts, pair.scale, pair.half});
                };
                add_attn(L.q, dst.q);
                add_attn(L.k, dst.k);
                add_attn(L.v, dst.v);
                add_attn(L.gate, dst.gate);
                add_attn(L.o, dst.o);
                add_exp(L.gate_up, dst.gate_up);
                add_exp(L.down, dst.down);
            }
            if (high_rank > W0.attn_lora_tmp_rank) {
                float* next_tmp = nullptr;
                const cudaError_t err = cudaMalloc(&next_tmp, extra_tmp);
                if (err != cudaSuccess) {
                    (void) cudaGetLastError();
                    throw std::runtime_error(std::string("cudaMalloc failed for LoRA scratch: ") +
                                             cudaGetErrorString(err));
                }
                CU(cudaStreamSynchronize(g_s));
                destroy_decode_graphs();
                if (W0.attn_lora_tmp) (void) cudaFree(W0.attn_lora_tmp);
                W0.attn_lora_tmp = next_tmp;
                W0.attn_lora_tmp_rank = high_rank;
            }
            const size_t loaded_bytes = entry.bytes;
            live_loras.emplace(generation, std::move(entry));
            size_t free_after = 0, total_after = 0;
            if (cudaMemGetInfo(&free_after, &total_after) != cudaSuccess) {
                free_after = 0;
                (void) cudaGetLastError();
            }
            std::fprintf(stderr, "ik2 LoRA %llu loaded: %zu allocation bytes, %zu device bytes free\n",
                         static_cast<unsigned long long>(generation), loaded_bytes, free_after);
        };
        auto unload_live_lora = [&](uint64_t generation) {
            use_dev(0);
            size_t before = 0, after = 0, total = 0;
            if (cudaMemGetInfo(&before, &total) != cudaSuccess) {
                before = 0;
                (void) cudaGetLastError();
            }
            if (active_lora_generation == generation) select_live_lora(0);
            size_t released = 0;
            if (auto it = live_loras.find(generation); it != live_loras.end()) {
                released = it->second.bytes;
                live_loras.erase(it);
            }
            for (int i = 0; i < cache_slots; ++i) {
                if (conversations[i].lora_generation == generation) {
                    if (i == active_slot) reset(conversations[i]);
                    else {
                        clear_meta(conversations[i]);
                        slot_storage.discard(i);
                    }
                }
            }
            live_prefix_archive.remove_if([&](const ArchivedPrefix& e) { return e.lora_generation == generation; });
            if (cudaMemGetInfo(&after, &total) != cudaSuccess) {
                after = 0;
                (void) cudaGetLastError();
            }
            std::fprintf(stderr, "ik2 LoRA %llu unloaded: %zu allocation bytes released, %zu -> %zu device bytes free\n",
                         static_cast<unsigned long long>(generation), released, before, after);
        };
        auto lora_command = [&](const std::string& cmd, std::istringstream& in, auto busy) {
            try {
                if (!live_lora) throw std::invalid_argument("live LoRA is disabled");
                std::string id, encoded, extra;
                if (!(in >> id)) throw std::invalid_argument("missing LoRA generation");
                const uint64_t generation = parse_generation(id);
                if (!generation) throw std::invalid_argument("LoRA generation 0 is reserved");
                if (cmd == "LORA_LOAD") {
                    if (!(in >> encoded) || (in >> extra))
                        throw std::invalid_argument("expected an encoded LoRA spec");
                    load_live_lora(generation, ik2::decode_lora_spec_hex(encoded));
                } else {
                    if (in >> extra) throw std::invalid_argument("unexpected LoRA unload argument");
                    if (busy(generation)) throw std::invalid_argument("LoRA generation is in use");
                    unload_live_lora(generation);
                }
                std::printf("LORA_OK %zu\n", saved_prefix_bytes());
            } catch (const std::exception& e) {
                std::string msg(e.what());
                std::replace(msg.begin(), msg.end(), '\n', ' ');
                std::replace(msg.begin(), msg.end(), '\r', ' ');
                std::printf("LORA_ERR %s\n", msg.c_str());
            }
            std::fflush(stdout);
        };
        if (batch_width > 1) {
            serve_sequences(M, batch_width, ctx, chunk, image_token, eos_ids, drafter, draft_head,
                            slot_park_mib, batch_pages.get(), live_lora, lora_command, select_live_lora,
                            [&](uint64_t id) { return id == 0 || live_loras.count(id); },
                            ensure_grammar_vocab);
            pop_dump();
            return 0;
        }
        auto archive_active_prefix = [&](Conversation& slot) {
            if (!live_lora || lora_cache_budget == 0 || slot.hist.empty()) return;
            const size_t len = slot.hist.size();
            size_t data_bytes = 0;
            for (const LiveRegion& r : live_regions) data_bytes += r.bytes(len);
            int best_snap = -1;
            for (int i = 0; i < (int) slot.snaps.size(); ++i)
                if (slot.snaps[i].pos >= 0 && (best_snap < 0 || slot.snaps[i].pos > slot.snaps[best_snap].pos))
                    best_snap = i;
            ArchivedPrefix entry;
            entry.lora_generation = slot.lora_generation;
            entry.ablate = slot.ablate;
            entry.hist = slot.hist;
            entry.hist_sig = slot.hist_sig;
            entry.last = slot.last;
            size_t approx = sizeof(ArchivedPrefix) + data_bytes + entry.hist.size() * sizeof(int) +
                            entry.hist_sig.size() * sizeof(uint64_t) + entry.last.size() * sizeof(float);
            if (best_snap >= 0) {
                approx += live_snap_conv_bytes + slot.snaps[best_snap].logits.size() * sizeof(float) +
                          slot.snaps[best_snap].draft_rnn.size() * sizeof(float);
                for (const auto& v : slot.snaps[best_snap].kv_k) approx += v.size();
                for (const auto& v : slot.snaps[best_snap].kv_v) approx += v.size();
            }
            live_prefix_archive.remove_if([&](const ArchivedPrefix& e) {
                return e.lora_generation == slot.lora_generation && e.ablate == slot.ablate;
            });
            if (approx > lora_cache_budget) return;
            entry.data.resize(data_bytes);
            use_dev(0);
            size_t off = 0;
            for (const LiveRegion& r : live_regions) {
                const size_t b = r.bytes(len);
                if (b) CU(cudaMemcpyAsync(entry.data.data() + off, r.active, b, cudaMemcpyDeviceToHost, g_s));
                off += b;
            }
            if (best_snap >= 0) {
                const Snap& sn = slot.snaps[best_snap];
                entry.snap_pos = sn.pos;
                entry.snap_logits = sn.logits;
                entry.snap_draft_rnn = sn.draft_rnn;
                entry.snap_kv_k = sn.kv_k;
                entry.snap_kv_v = sn.kv_v;
                entry.snap_conv.resize(live_snap_conv_bytes);
                const size_t cc[4] = {KD, KD, C, C};
                size_t coff = 0;
                for (size_t l = 0; l < M.V.size(); ++l) {
                    for (int i = 0; i < 4; ++i) {
                        const size_t nb_c = 3 * cc[i] * sizeof(float);
                        CU(cudaMemcpyAsync(entry.snap_conv.data() + coff, sn.h[l * 4 + i], nb_c,
                                           cudaMemcpyDeviceToHost, g_s));
                        coff += nb_c;
                    }
                }
            }
            CU(cudaStreamSynchronize(g_s));
            if (entry.bytes() > lora_cache_budget) return;
            while (!live_prefix_archive.empty() && saved_prefix_bytes() + entry.bytes() > lora_cache_budget)
                live_prefix_archive.pop_back();
            live_prefix_archive.push_front(std::move(entry));
        };
        auto restore_archived_prefix = [&](uint64_t generation, bool ablate_mode, Conversation& slot) -> bool {
            if (!live_lora || lora_cache_budget == 0) return false;
            const auto it = std::find_if(live_prefix_archive.begin(), live_prefix_archive.end(),
                                         [&](const ArchivedPrefix& e) {
                                             return e.lora_generation == generation && e.ablate == ablate_mode;
                                         });
            if (it == live_prefix_archive.end()) return false;
            ArchivedPrefix entry = std::move(*it);
            live_prefix_archive.erase(it);
            clear_meta(slot);
            const size_t len = entry.hist.size();
            ensure_kv_slabs(M, (int) len);
            use_dev(0);
            size_t off = 0;
            for (const LiveRegion& r : live_regions) {
                const size_t b = r.bytes(len);
                if (b) CU(cudaMemcpyAsync(r.active, entry.data.data() + off, b, cudaMemcpyHostToDevice, g_s));
                off += b;
            }
            slot.hist = std::move(entry.hist);
            slot.hist_sig = std::move(entry.hist_sig);
            slot.last = std::move(entry.last);
            slot.lora_generation = generation;
            slot.ablate = ablate_mode;
            if (entry.snap_pos >= 0 && !slot.snaps.empty()) {
                Snap& sn = slot.snaps[0];
                sn.pos = entry.snap_pos;
                sn.logits = std::move(entry.snap_logits);
                sn.draft_rnn = std::move(entry.snap_draft_rnn);
                sn.kv_k = std::move(entry.snap_kv_k);
                sn.kv_v = std::move(entry.snap_kv_v);
                const size_t cc[4] = {KD, KD, C, C};
                size_t coff = 0;
                for (size_t l = 0; l < M.V.size(); ++l) {
                    for (int i = 0; i < 4; ++i) {
                        const size_t nb_c = 3 * cc[i] * sizeof(float);
                        CU(cudaMemcpyAsync(sn.h[l * 4 + i], entry.snap_conv.data() + coff, nb_c,
                                           cudaMemcpyHostToDevice, g_s));
                        coff += nb_c;
                    }
                }
                slot.snap_next = slot.snaps.size() > 1 ? 1 : 0;
            } else {
                slot.snap_next = 0;
            }
            CU(cudaStreamSynchronize(g_s));
            return true;
        };
        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                v.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };
        if (resident_only) {
            size_t free_bytes, total_bytes;
            CU(cudaMemGetInfo(&free_bytes, &total_bytes));
            std::printf("resident server: %.0f MiB of VRAM free before graph capture\n", free_bytes / 1048576.0);
        }
#ifndef _WIN32
        std::signal(SIGUSR1, on_usr1);
#endif
        // Maya's protocol (serve/server.py's StrataEngine): "GEN <max_new> [key=value ...] <ids>" in; "PP ..." per
        // prompt pass, "T <id>" per token and "DONE <generated> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel>
        // 0 0 <reused>" out; "STOP" mid-request ends it at the next token (or between the prompt's passes), "QUIT"
        // ends the engine.  The tokens a request ends at: --eos, else the GGUF's eos and <|endoftext|>.
        if (serve_maya) {
            const int has_ablate = g_abl_r.empty() ? 0 : 1;
            // dflash= / mtp=: the drafter the request loop uses (as the Qwen4 engine says it); lookup=: suffix
            // drafts from the conversation (IK2_SUFFIX, or the drafter's adaptive suffix)
            const bool drafts = drafter && g_fast && g_block;   // (the request loop's spec_on)
            const bool adaptive_suffix = !getenv("IK2_SPEC_SUFFIX") || atoi(getenv("IK2_SPEC_SUFFIX"));   // (SpecCtl::suffix_on)
            const int lookup = suffix_window > 0 || (drafts && adaptive_suffix) ? 1 : 0;
            std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d cache_slots=%d ablate=%d ablate_per_request=%d slot_park_mib=%zu slot_disk_mib=%zu live_lora=%d json_grammar=1 dflash=%d mtp=%d lookup=%d%s\n",
                        kv_format_name(), ctx, n_gpu, cache_slots, has_ablate, has_ablate,
                        slot_park_host ? slot_park_mib : 0, slot_disk_mib, live_lora ? 1 : 0, drafts && dflash ? 1 : 0,
                        drafts && !dflash ? 1 : 0, lookup, g_expert_info.c_str());
            std::printf("READY %d stop\n", ctx);
        } else {
            std::printf("@READY ctx %d\n", ctx);
        }
        std::fflush(stdout);
        // stdin on a thread: a STOP while a request runs is seen at once (the request loop looks at g_cancel)
        // (static: the reader thread is detached and may outlive this scope at QUIT)
        static std::mutex in_m;
        static std::condition_variable in_cv;
        static std::deque<std::string> in_q;
        static bool in_eof = false;
        static std::atomic<bool> busy{false};
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    if (busy) g_cancel = 1;
                    continue;
                }
                std::lock_guard<std::mutex> lk(in_m);
                in_q.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_m);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& l) {
            std::unique_lock<std::mutex> lk(in_m);
            in_cv.wait(lk, [&] { return !in_q.empty() || in_eof; });
            if (in_q.empty()) return false;
            l = std::move(in_q.front());
            in_q.pop_front();
            return true;
        };
        std::string line;
        std::mt19937_64 rng(serve_base_seed());
        // speculative decoding (--draft, the resident path): the controller decides each step; IK2_DRAFT_WIDTH the
        // widest window, IK2_DRAFT_ADAPT=0 always that wide
        SpecCtl sctl;
        const bool spec_on = drafter && g_fast && g_block;
        const int max_draft_width = drafter ? ik2::draft::max_block(drafter) : ik2::draft::kDSparkBlock;
#ifdef STRATA_USE_HIP
        const int def_wmax = std::min(ik2::draft::kDSparkBlock, max_draft_width);
#else
        const int def_wmax = std::min(5, max_draft_width);
#endif
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, max_draft_width) : def_wmax;
        if (gpu_served && spec_on)
            sctl.wmax = ik2::plan_served_block(served.max_block_tokens, batch_width, sctl.wmax).clamped_wmax;
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        while (next_line(line)) {
            std::istringstream in(line);
            std::string cmd, stops_s, ids_s, emb_path;
            int max_new = 0;
            SampleCfg sc;
            long long seed = -1;
            in >> cmd;
            if (cmd == "QUIT") {
                if (live_lora) {
                    use_dev(0);
                    CU(cudaStreamSynchronize(g_s));
                    destroy_decode_graphs();
                }
                break;
            }
            if (serve_maya && (cmd == "LORA_LOAD" || cmd == "LORA_UNLOAD")) {
                lora_command(cmd, in, [](uint64_t) { return false; });
                continue;
            }
            // GENI: GEN with the request's pictures - "GENI <max_new> [key=value ...] <pictures file> <ids>", the file
            // the image encoder's rows (SVE1 records back to back), one row an image token of the ids in order
            const bool geni = cmd == "GENI";
            if (cmd != "GEN" && !geni) {   // (Maya's PAUSE / WRAP and the like: not offered in READY, so not sent)
                if (!serve_maya) {
                    std::printf("@END error unknown_command 0 0 0 0\n");
                    std::fflush(stdout);
                }
                continue;
            }
            std::vector<int> stops;
            bool req_ablate = !serve_maya && !g_abl_r.empty();
            std::string ablate_err;
            uint64_t req_lora_gen = 0;
            std::string lora_parse_err;
            std::string json_schema_hex, grammar_err;
            bool grammar_in_think = false;
            int grammar_think_start = -1, grammar_think_end = -1;
            if (serve_maya) {
                stops = eos_ids;
                in >> max_new;
                std::string w;
                while (in >> w) {
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (geni && emb_path.empty() && ids_s.empty() && w.find_first_not_of("0123456789,-") != std::string::npos)
                            emb_path = w;   // (the pictures' file comes before the ids)
                        else
                            ids_s = w;
                        continue;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "seed") seed = std::atoll(v.c_str());
                    else if (k == "stop_token") stops.push_back(std::atoi(v.c_str()));
                    else if (k == "json_schema") json_schema_hex = v;
                    else if (k == "grammar_in_think") {
                        if (v == "0") grammar_in_think = false;
                        else if (v == "1") grammar_in_think = true;
                        else grammar_err = "grammar_in_think: expected 0 or 1";
                    } else if (k == "grammar_think_start") grammar_think_start = std::atoi(v.c_str());
                    else if (k == "grammar_think_end") grammar_think_end = std::atoi(v.c_str());
                    else if (k == "ablate") {
                        if (v == "0") req_ablate = false;
                        else if (v == "1") req_ablate = true;
                        else ablate_err = "IK2_ABLATE: expected ablate=0 or ablate=1";
                    } else if (k == "lora_generation" && live_lora) {
                        try {
                            req_lora_gen = parse_generation(v);
                        } catch (const std::exception& e) {
                            lora_parse_err = e.what();
                        }
                    } else if (k == "cache_salt") {
                        if (!v.empty()) ablate_err = "cache_salt is not supported by Inkling 2";
                    } else if (k.starts_with("mongrel_kv_")) {
                        ablate_err = "mongrel_kv:unsupported_architecture: Inkling 2 does not support MongrelKV";
                    } else sc.read_key(k, v.c_str());
                }
                if (ablate_err.empty() && req_ablate && g_abl_r.empty())
                    ablate_err = "IK2_ABLATE: no refusal direction loaded";
            } else {
                in >> max_new >> sc.temp >> sc.top_p >> seed >> stops_s >> ids_s;
                stops = parse_ints(stops_s);
            }
            const std::vector<int> ids = parse_ints(ids_s);
            std::unique_ptr<tintero::json_grammar::GrammarSession> grammar;
            if (grammar_err.empty() && !json_schema_hex.empty()) {
                try {
                    const std::string schema_json = tintero::json_grammar::hex_decode_schema(json_schema_hex);
                    const auto compiled = tintero::json_grammar::CompiledSchema::compile(schema_json, false);
                    const auto& gvocab = ensure_grammar_vocab();
                    tintero::json_grammar::ThinkConfig tc;
                    tc.think_start_id = grammar_think_start >= 0 ? grammar_think_start : gvocab.find_token_id("<think>");
                    tc.think_end_id = grammar_think_end >= 0 ? grammar_think_end : gvocab.find_token_id("</think>");
                    if (grammar_in_think) tc.mode = tintero::json_grammar::ThinkMode::InThink;
                    else if (grammar_think_start >= 0 || grammar_think_end >= 0)
                        tc.mode = tintero::json_grammar::ThinkMode::Optional;
                    else tc.mode = tintero::json_grammar::ThinkMode::Disabled;
                    grammar = std::make_unique<tintero::json_grammar::GrammarSession>(compiled, gvocab, stops, tc);
                } catch (const std::exception& e) {
                    grammar_err = e.what();
                }
            }
            if (!grammar_err.empty()) {
                std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", grammar_err.c_str(), ids.size());
                std::fflush(stdout);
                continue;
            }
            if (!ablate_err.empty()) {
                std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", ablate_err.c_str(), ids.size());
                std::fflush(stdout);
                continue;
            }
            if (!lora_parse_err.empty()) {
                std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", lora_parse_err.c_str(), ids.size());
                std::fflush(stdout);
                continue;
            }
            if (live_lora && req_lora_gen != 0 && !live_loras.count(req_lora_gen)) {
                std::printf("ERR unknown LoRA generation\nDONE 0 %zu 0 0 cancel 0 0 0\n", ids.size());
                std::fflush(stdout);
                continue;
            }
            if (ids.empty() || (int) ids.size() + max_new > ctx) {
                if (serve_maya)
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n",
                                ids.empty() ? "an empty prompt" :
                                    ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                                ids.size());
                else
                    std::printf("@END error %s %zu 0 0 0\n", ids.empty() ? "empty_prompt" : "context_length", ids.size());
                std::fflush(stdout);
                continue;
            }
            g_img.clear();
            std::vector<uint64_t> sig(ids.size(), 0);
            if (!emb_path.empty()) {
                const std::string err = load_pictures(emb_path, ids, image_token, c.C, g_img, sig);
                if (!err.empty()) {
                    g_img.clear();
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", err.c_str(), ids.size());
                    std::fflush(stdout);
                    continue;
                }
            }
            if (live_lora) {
                select_live_lora(req_lora_gen);
                if (lora_cache_budget == 0) {
                    reset(conversations[active_slot]);
                    conversations[active_slot].lora_generation = req_lora_gen;
                    conversations[active_slot].ablate = req_ablate;
                } else if (cache_slots == 1 &&
                           (conversations[active_slot].lora_generation != req_lora_gen ||
                            conversations[active_slot].ablate != req_ablate)) {
                    archive_active_prefix(conversations[active_slot]);
                    if (!restore_archived_prefix(req_lora_gen, req_ablate, conversations[active_slot])) {
                        reset(conversations[active_slot]);
                        conversations[active_slot].lora_generation = req_lora_gen;
                        conversations[active_slot].ablate = req_ablate;
                    }
                }
            }
            g_cancel = 0;
            busy = true;
            g_abl_active = req_ablate;
            g_abl_use_srow = false;
            if (seed >= 0) rng.seed((uint64_t) seed);
            size_t L = 0, best_reusable = 0;
            int selected = active_slot, restore = -1;
            for (int i = 0; i < cache_slots; ++i) {
                if (slot_storage.packed && i != active_slot && !slot_storage.kept(i) && !conversations[i].hist.empty())
                    clear_meta(conversations[i]);
                const auto& candidate = conversations[i];
                const bool live = (i == active_slot || slot_storage.kept(i)) &&
                                  candidate.ablate == req_ablate &&
                                  (!live_lora || candidate.lora_generation == req_lora_gen);
                size_t shared = 0;
                if (live) {
                    while (shared < candidate.hist.size() && shared < ids.size() && candidate.hist[shared] == ids[shared] &&
                           (shared < candidate.hist_sig.size() ? candidate.hist_sig[shared] : 0) == sig[shared])
                        ++shared;
                }
                // In checkpoint mode a generated tail or an incomplete prefill chunk
                // cannot stand in for the same tokens read by a cold, full chunk.
                const bool can_append = !point_step && live && shared == candidate.hist.size() &&
                                        (shared < ids.size() || !candidate.last.empty());
                const int checkpoint = !live || can_append ? -1 :
                    prefix_checkpoint(candidate.snaps, shared, ids.size(), point_step ? chunk : 1);
                const size_t reusable = can_append ? shared : checkpoint < 0 ? 0 : candidate.snaps[checkpoint].pos;
                const bool preferred = reusable ? candidate.used > conversations[selected].used
                                                : candidate.used < conversations[selected].used;
                if (i == 0 || reusable > best_reusable || (reusable == best_reusable && preferred)) {
                    restore = checkpoint;
                    selected = i;
                    L = point_step ? reusable : shared;
                    best_reusable = reusable;
                }
            }
            if (selected != active_slot) {
                const int previous = active_slot;
                // With no usable checkpoint this slot is only an eviction victim.
                // Drop its packed copy before exchange can read it back from disk.
                if (point_step && !best_reusable && slot_storage.packed) slot_storage.discard(selected);
                const size_t incoming = slot_storage.kept(selected) ? conversations[selected].hist.size() : 0;
                if (!slot_storage.exchange(previous, selected, conversations[previous].hist.size(), incoming)) {
                    clear_meta(conversations[selected]);
                    L = 0;
                    restore = -1;
                }
                if (!slot_storage.kept(previous)) clear_meta(conversations[previous]);
                active_slot = selected;
            }
            if (restore >= 0 && cache_slots > 1 &&
                (!point_step || prefix_needs_fork(conversations[selected].snaps, L, ids.size()))) {
                // Keep both descendants when there is space. With every slot occupied,
                // rewind the matching chat in place so its retry cannot evict a different chat.
                auto empty = std::find_if(conversations.begin(), conversations.end(),
                                          [](const Conversation& c) { return c.hist.empty(); });
                if (empty != conversations.end()) {
                    const int target = (int)(empty - conversations.begin());
                    auto& source = conversations[selected];
                    auto& checkpoint = source.snaps[restore];
                    slot_storage.preserve(selected, target, source.hist.size());
                    snap_copy(checkpoint, false);
                    L = checkpoint.pos;
                    empty->hist.assign(source.hist.begin(), source.hist.begin() + L);
                    empty->hist_sig.assign(source.hist_sig.begin(), source.hist_sig.begin() + std::min(L, source.hist_sig.size()));
                    empty->disk_source.reset();
                    empty->ablate = source.ablate;
                    empty->lora_generation = source.lora_generation;
                    if (L == ids.size() && !checkpoint.logits.empty()) empty->last = checkpoint.logits;
                    else empty->last.clear();
                    for (auto& sn : empty->snaps) { sn.pos = -1; sn.logits.clear(); sn.draft_rnn.clear(); }
                    // An older exact endpoint can fork without running prefill. Keep it
                    // selectable here so a repeat won't rewind the longer source.
                    if (point_step && L == ids.size() && !empty->last.empty())
                        save_snapshot(*empty, (int) L, &empty->last);
                    if (!slot_storage.kept(selected)) clear_meta(source);
                    active_slot = target;
                }
            }
            auto& slot = conversations[active_slot];
            auto& hist = slot.hist;
            auto& hist_sig = slot.hist_sig;
            auto& last = slot.last;
            auto& snaps = slot.snaps;
            if (live_lora && slot.lora_generation != req_lora_gen) {
                reset(slot);
                slot.lora_generation = req_lora_gen;
                L = 0;
                restore = -1;
            }
            if (L < hist.size() || L == ids.size()) {
                // back to the latest snapshot at or before L that leaves a token to run (or an exact prompt-end
                // snapshot that holds the last logits)
                if (L == hist.size() && L == ids.size() && !last.empty() && slot.ablate == req_ablate) {
                    // (the same tokens again: the last logits answer)
                } else if (restore >= 0) {
                    const int sp = snaps[restore].pos;
                    snap_copy(snaps[restore], false);
                    if (sp == (int) ids.size() && !snaps[restore].logits.empty()) {
                        last = snaps[restore].logits;
                    } else {
                        last.clear();
                    }
                    for (auto& sn : snaps)
                        if (sn.pos > sp) { sn.pos = -1; sn.logits.clear(); sn.draft_rnn.clear(); }
                    hist.resize(sp);
                    if (hist_sig.size() > (size_t) sp) hist_sig.resize(sp);
                    L = sp;
                    shrink_kv_slabs(M, std::max(1, (std::max(sp, (int)ids.size()) + k::kKvSlabTokens - 1) / k::kKvSlabTokens));
                } else {
                    reset(slot), L = 0;
                    slot.lora_generation = req_lora_gen;
                }
            }
            slot.ablate = req_ablate;
            const bool persist_text = persistent && emb_path.empty() && !req_ablate;
            const bool persist_points = archive && emb_path.empty() && !req_ablate;
            if (slot.disk_source && slot.disk_source->length > L) slot.disk_source.reset();
            if (persist_points && L < ids.size()) {
                auto hit = archive.load(ids, L, std::cref(prefix_rows));
                if (hit.length) {
                    try {
                        hist.reserve(hit.length);
                        hist_sig.reserve(hit.length);
                    } catch (const std::bad_alloc&) {
                        hit = {};
                        std::fprintf(stderr, "ik2 prefix: skipping disk restore, out of host memory\n");
                    }
                }
                if (hit.length > L && hit.length < ids.size() && hit.length % point_step == 0) {
                    clear_meta(slot);
                    ensure_kv_slabs(M, int(hit.length));
                    Snap& sn = slot.next_snapshot();
                    if (prefix_rows.restore(sn, hit, SlotStorage::upload, SlotStorage::sync)) {
                        snap_copy(sn, false);
                        L = hit.length;
                        hist.assign(ids.begin(), ids.begin() + L);
                        hist_sig.assign(L, 0);
                        slot.disk_source = std::move(hit.source);
                    } else {
                        reset(slot);
                        L = 0;
                    }
                }
            }
            bool loaded = false;
            if (persist_text && L < ids.size()) {
                auto hit = persistent.load(ids, L, [&](size_t n, size_t boundary) {
                    return boundary ? size_t(0) : packed_bytes(slot_storage.regions, n);
                });
                if (hit.length) {
                    clear_meta(slot);
                    L = hit.length;
                    ensure_kv_slabs(M, (int)L);
                    unpack_rows(slot_storage.regions, L, hit.data, SlotStorage::upload, SlotStorage::sync);
                    hist.assign(ids.begin(), ids.begin() + L);
                    hist_sig.assign(L, 0);
                    last = std::move(hit.logits);
                    loaded = true;
                }
            }
            const int cached = (int) L;
            const auto points = prefix_points(int(ids.size()), cached, emb_path.empty() ? point_step : 0,
                                              int(snaps.size()));
            if (live_lora && lora_cache_budget > 0) {
                std::fprintf(stderr, "ik2 live prefix: %d reused, %zu/%zu archived bytes\n",
                             cached, saved_prefix_bytes(), lora_cache_budget);
            }
            const double t0 = now();
            const ExpertTraffic traffic0 = ExpertTraffic::now();
            const uint64_t miss0 = dev_cache(0).misses, bytes0 = dev_cache(0).bytes_up;
            for (auto& v : g_cnt_hist) v = 0;
            for (auto& v : g_src_hist) v = 0;
            bool cancelled = false;
            if (tier_active && ids.size() - L >= (size_t)2 * chunk) replace_expert_pools(M, false);
            if (L < ids.size()) {
                const int T_sup = g_dev[0].W.T_sup;
                const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
                if (T_sup > 0 && (n_gpu == 1 || dual()) && (int) (ids.size() - L) > 64) {
                    BigScratch bs;
                    const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) (ids.size() - L), (int) ids.size(), bs);
                    for (size_t p0 = L; p0 < ids.size(); p0 += T_pass) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(T_pass, ids.size() - p0);
                        ensure_kv_slabs(M, (int)(p0 + n));
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward_prefill_sup(M, ids.data() + p0, n, (int) p0, sub_chunk,
                                            last_c ? OutMode::kLogits : OutMode::kNone, lo, nullptr, t_exp);
                        if (last_c) last = std::move(lo);
                        if (serve_maya) {   // (read, total, ms, tok/s, reused)
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), (int) L);
                            std::fflush(stdout);
                        }
                    }
                    big_end(g_dev[0].W, dev_cache(0), bs);
                } else {
                    for (size_t p0 = L; p0 < ids.size(); p0 += chunk) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(chunk, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        ensure_kv_slabs(M, last_c && max_new > 1 ? std::min(ctx, (int)ids.size() + std::min(max_new - 1, kBlockMax)) : (int)(p0 + n));
                        std::vector<float> lo;
                        forward(M, ids.data() + p0, n, (int) p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                                std::string(), lo, nullptr, t_exp);
                        if (last_c) last = std::move(lo);
                        if (!points.empty() && std::binary_search(points.begin(), points.end(), int(p0 + n)))
                            save_snapshot(slot, int(p0 + n), nullptr);
                        if (drafter) {   // (the drafter's context for these positions, from their taps)
                            ik2::draft::prefill_context(drafter, g_taps, g_taps_ld, n, (int) p0, ids.size());
                            if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                        }
                        if (serve_maya && ids.size() - L > (size_t)chunk) {
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), cached);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            if (cancelled || (point_step && g_cancel)) {
                reset(slot);
                const double elapsed = now() - t0;
                if (spec_metrics_on) tintero::write_spec_metrics(stderr, "ik2", "serve", 0, {});
                if (serve_maya) std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %d\n", ids.size(), elapsed * 1e3, cached);
                else std::printf("@END cancelled %zu %d %.3f %.3f\n", ids.size(), cached, elapsed, 0.0);
                std::fflush(stdout);
                busy = false;
                continue;
            }
            if (L < ids.size() || loaded) {
                hist = ids;
                hist_sig = sig;
                if (persist_text && L < ids.size()) {
                    persistent.save(ids, 0, last, packed_bytes(slot_storage.regions, ids.size()), [&] {
                        return pack_rows(slot_storage.regions, ids.size(), SlotStorage::download, SlotStorage::sync);
                    });
                }
                // Publish only after a complete prefill. Adjacent marks in an
                // unchanged history append rows rather than copying the prefix.
                if (persist_points) for (int pos : points) {
                    auto mark = std::find_if(snaps.begin(), snaps.end(), [pos](const Snap& s) { return s.pos == pos; });
                    if (mark == snaps.end()) continue;
                    slot.disk_source = archive.save(ids, pos, std::cref(prefix_rows), [&](size_t a, size_t b, bool end) {
                        return prefix_rows.capture(*mark, a, b, end, SlotStorage::download, SlotStorage::sync);
                    }, slot.disk_source);
                }
                save_snapshot(slot, (int) hist.size(), &last);
            }
            slot.lora_generation = req_lora_gen;
            if (const char* dump_logits = std::getenv("IK2_SERVE_DUMP_LOGITS");
                dump_logits && *dump_logits && !last.empty()) {
                if (FILE* lf = std::fopen(dump_logits, "wb")) {
                    std::fwrite(last.data(), sizeof(float), last.size(), lf);
                    std::fclose(lf);
                }
            }
            place_decode(M, (int)ids.size());
            slot.used = ++request_order;
            const double t1 = now();
            const ExpertTraffic decode0 = ExpertTraffic::now();
            if (env_enabled("IK2_STATS"))
                std::printf("prefill stats: %zu tokens run, %llu expert copies (%.1f GiB) in %.2f s; experts that ran 1 / 2 / 3-7 / 8+ "
                            "tokens: %llu / %llu / %llu / %llu\n",
                            ids.size() - (size_t) cached, (unsigned long long) (dev_cache(0).misses - miss0),
                            (dev_cache(0).bytes_up - bytes0) / 1073741824.0, t1 - t0,
                            (unsigned long long) g_cnt_hist[0], (unsigned long long) g_cnt_hist[1],
                            (unsigned long long) g_cnt_hist[2], (unsigned long long) g_cnt_hist[3]);
            if (env_enabled("IK2_STATS"))
                std::printf("prefill sources: used and cached %llu, used and prefetched %llu, used and copied after the "
                            "routing %llu, prefetched and unused %llu\n",
                            (unsigned long long) g_src_hist[0], (unsigned long long) g_src_hist[1],
                            (unsigned long long) g_src_hist[2], (unsigned long long) g_src_hist[3]);
            sc.rng = &rng;
            PenaltyHistory penalties;
            penalties.reset(sc, ids);
            const bool greedy = sc.temp <= 0;
            const bool device_greedy = greedy && !sc.penalizes();
            auto pick = [&](const float* logits) -> int {
                if (device_greedy) return std::max_element(logits, logits + c.n_vocab) - logits;
                auto candidates = logit_candidates(logits, c.n_vocab, sc, penalties);
                return pick_weighted(candidates, sc, rng);
            };
            auto pick_cand = [&]() -> int {
                std::vector<std::pair<float, int>> candidates(g_cand.n);
                for (int i = 0; i < g_cand.n; ++i) candidates[i] = {g_cand.val[i], g_cand.idx[i]};
                return pick_weighted(candidates, sc, rng);
            };
            const uint64_t grammar_seed = seed >= 0 ? static_cast<uint64_t>(seed) : 0x54494e5445524fULL;
            auto lazy_constrain = [&](int proposed, const std::vector<float>& cpu_logits, bool was_argmax,
                                      uint64_t pos_idx) -> int {
                if (!grammar) return proposed;
                std::vector<float> lazy_buf;
                return tintero::json_grammar::lazy_check_and_redraw(
                    *grammar, proposed, grammar_seed, pos_idx,
                    [&]() -> const float* {
                        if (cpu_logits.size() >= (size_t) c.n_vocab) return cpu_logits.data();
                        download_last_logits_row(M, 0, 1, was_argmax, lazy_buf);
                        return lazy_buf.data();
                    },
                    [&](const float* masked, int vocab_size, std::mt19937_64& redraw_rng) -> int {
                        auto all_cands = logit_candidates(masked, vocab_size, sc, penalties);
                        std::vector<std::pair<float, int>> valid;
                        valid.reserve(all_cands.size());
                        for (const auto& entry : all_cands) {
                            if (std::isfinite(entry.first)) valid.push_back(entry);
                        }
                        if (valid.empty()) return proposed;
                        return pick_weighted(valid, sc, redraw_rng);
                    });
            };
            // Penalties can move a token into the candidate set, so apply them to the full vocabulary.
            const bool use_cand = !sc.penalizes() && !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
            bool cand = false;
            const char* reason = "length";
            int n_out = 0;
            int greedy_tok = greedy && !last.empty() ? lazy_constrain(pick(last.data()), last, false, 0) : -1;
            int pending_sample = -1;
            RowSampler suffix_sample;
            if (!device_greedy) suffix_sample = [&](const float* logits, int input) {
                penalties.push(input);
                return pick(logits);
            };
            int suffix_at = 0;
            SuffixStats suffix_stats;
            tintero::SpecMetrics draft_metrics, lookup_metrics, suffix_metrics;
            tintero::PendingSpecEmission pending_metrics;
            auto record_window = [&](tintero::SpecMetrics& metrics, const tintero::SpecWindow& window, int emitted) {
                metrics.record(window);
                metrics.emit_prefix(window, emitted);
                pending_metrics.set(metrics, window, emitted);
            };
            if (spec_on) {
                sctl.reset_request(!greedy);
                if (sctl.suffix_on) sctl.sync_suffix(hist.data(), hist.size(), /*verify_prefix=*/true, /*is_prompt=*/true);
            }
            size_t next_placement = hist.size() + kPlacementInterval;
            for (int i = 0; i < max_new; ++i) {
                if (g_managed_experts && hist.size() >= next_placement) {
                    place_decode(M, (int)hist.size());
                    next_placement = hist.size() + kPlacementInterval;
                }
                if (g_cancel) {
                    reason = "cancelled";
                    break;
                }
                const int raw_tok = greedy              ? greedy_tok
                                    : pending_sample >= 0 ? pending_sample
                                    : cand                ? pick_cand()
                                                          : pick(last.data());
                const int tok = (greedy || pending_sample >= 0)
                                    ? raw_tok
                                    : lazy_constrain(raw_tok, last, false, static_cast<uint64_t>(n_out));
                pending_sample = -1;
                if (grammar) grammar->accept_token(tok);
                ++n_out;
                if (spec_metrics_on) pending_metrics.emit();
                std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", tok);
                std::fflush(stdout);
                if (std::find(stops.begin(), stops.end(), tok) != stops.end()) {
                    reason = "stop";
                    break;
                }
                if (i + 1 == max_new) break;
                const GrammarHook ghook{grammar.get(), grammar_seed, static_cast<uint64_t>(n_out), &sc, &penalties};
                if (suffix_window && i >= suffix_at) {
                    ensure_kv_slabs(M, (int)hist.size() + suffix_window + 1);
                    std::vector<int> next;
                    tintero::SpecWindow window;
                    const int n =
                        verify_suffix(M, hist, tok, max_new - i - 1, stops, next, t_exp, suffix_stats, suffix_sample,
                                      spec_metrics_on ? &window : nullptr, grammar ? &ghook : nullptr);
                    if (n) {
                        hist.push_back(tok);
                        for (int j = 0; j < n - 1; ++j) {
                            if (grammar) grammar->accept_token(next[j]);
                            std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                            hist.push_back(next[j]);
                        }
                        std::fflush(stdout);
                        n_out += n - 1;
                        if (spec_metrics_on) record_window(suffix_metrics, window, n - 1);
                        i += n - 1;
                        if (greedy)
                            greedy_tok = next.back();
                        else
                            pending_sample = next.back();
                        last.clear();
                        if (g_cancel) {
                            reason = "cancelled";
                            break;
                        }
                        if (n < 8) suffix_at = i + 16;
                        continue;
                    }
                }
                const int room = std::min(max_new - i - 1, ctx - (int) hist.size());
                const bool allow_spec = spec_on && ik2::served_allow_spec_at_pos(gpu_served, (int) hist.size(), served_spec_max_ctx);
                const int B = allow_spec ? sctl.choose(room) : 1;
                if (B >= 2) {
                    ensure_kv_slabs(M, (int)hist.size() + std::min(sctl.wmax, room));
                    std::vector<int> next;
                    SpecStepMetrics metrics;
                    spec_step(M, drafter, tok, (int) hist.size(), B, sc, stops, next, penalties, &sctl, &hist, room,
                              spec_metrics_on ? &metrics : nullptr, grammar ? &ghook : nullptr);
                    hist.push_back(tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        if (grammar) grammar->accept_token(next[j]);
                        std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                        hist.push_back(next[j]);
                    }
                    std::fflush(stdout);
                    n_out += (int) next.size() - 1;
                    if (spec_metrics_on)
                        record_window(metrics.lookup ? lookup_metrics : draft_metrics, metrics.window, (int) next.size() - 1);
                    i += (int) next.size() - 1;
                    if (greedy) greedy_tok = next.back();
                    else pending_sample = next.back();
                    last.clear();
                    cand = false;
                    if (g_cancel) {
                        reason = "cancelled";
                        break;
                    }
                    continue;
                }
                ensure_kv_slabs(M, (int)hist.size() + 1);
                const double tp0 = now();
                penalties.push(tok);
                if (device_greedy) {
                    std::vector<float> lo;
                    std::vector<int> ag;
                    forward(M, &tok, 1, (int) hist.size(), false, OutMode::kArgmax, std::string(), lo, &ag, t_exp, true);
                    greedy_tok = lazy_constrain(ag[0], lo, true, static_cast<uint64_t>(n_out));
                    last.clear();
                } else {
                    std::vector<float> lo;
                    forward(M, &tok, 1, (int) hist.size(), false, use_cand ? OutMode::kCand : OutMode::kLogits,
                            std::string(), lo, nullptr, t_exp, true);
                    cand = use_cand && g_cand.n >= 0;
                    last = std::move(lo);
                    if (greedy) greedy_tok = lazy_constrain(pick(last.data()), last, false, static_cast<uint64_t>(n_out));
                }
                if (spec_on) {   // (the drafter's context for the token: its taps, row 0)
                    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, (int) hist.size());
                    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                    CU(cudaStreamSynchronize(g_s));
                    sctl.took_plain(now() - tp0, g_last_token_captured);
                }
                hist.push_back(tok);
            }
            if (suffix_stats.forwards)
                std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                             suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
            if (spec_on && env_enabled("IK2_STATS")) {
                const int wtop = std::min(sctl.wmax, kBlockMax);
                const auto& pst = sctl.pace.stats();
                std::fprintf(stderr, "speculative: %llu windows, %llu of %llu drafts accepted (%.2f tok/win), %llu plain; "
                             "pauses %llu (%llu tok, probes %llu/%llu); suffix %llu win (%llu skip, %llu/%llu acc); "
                             "pace %.2f vs %.2f ms/tok; win %.1f ms (2..%d:",
                             (unsigned long long) sctl.steps, (unsigned long long) sctl.accepted,
                             (unsigned long long) sctl.drafted,
                             sctl.steps ? 1.0 + (double) sctl.accepted / sctl.steps : 0.0,
                             (unsigned long long) sctl.plain,
                             (unsigned long long) pst.pauses_triggered, (unsigned long long) pst.paused_tokens,
                             (unsigned long long) pst.probes_succeeded, (unsigned long long) pst.probes_started,
                             (unsigned long long) sctl.suf_steps, (unsigned long long) sctl.suf_skip,
                             (unsigned long long) sctl.suf_accepted, (unsigned long long) sctl.suf_drafted,
                             sctl.pace.spec_ms_per_tok(), sctl.pace.serial_ms_per_tok(),
                             sctl.c[wtop] * 1e3, wtop);
                for (int b = 2; b <= wtop; ++b) std::fprintf(stderr, " %.1f", sctl.c[b] * 1e3);
                std::fprintf(stderr, "), plain %.1f ms\n", sctl.c_plain * 1e3);
            }
            const double decode_end = now();
            if (spec_metrics_on) {
                tintero::write_spec_metrics(stderr, "ik2", "serve", n_out,
                                           {{draft_mode, &draft_metrics}, {"adaptive_suffix", &lookup_metrics},
                                            {"suffix", &suffix_metrics}});
                if (spec_on) tintero::write_spec_pace_metrics(stderr, "ik2", "serve", sctl.pace);
            }
            // Fields 6-7: drafts accepted / offered by the drafter (DFlash2 or MTP, its adaptive suffix windows
            // included) plus IK2_SUFFIX's suffix verification; the two never draft the same token.
            // Fields 9-12: the request's expert-cache decode hits and lookups, then the MiB of experts it
            // uploaded to VRAM and read from disk (prompt and decode).
            const ExpertTraffic traffic1 = ExpertTraffic::now();
            if (serve_maya)
                std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %d %llu %llu %.1f %.1f\n", n_out, ids.size(),
                            (t1 - t0) * 1e3, (decode_end - t1) * 1e3,
                            std::strcmp(reason, "cancelled") == 0 ? "cancel" : reason,
                            (unsigned long long) (sctl.accepted + suffix_stats.accepted),
                            (unsigned long long) (sctl.drafted + suffix_stats.offered), cached,
                            (unsigned long long) (traffic1.hits - decode0.hits),
                            (unsigned long long) (traffic1.lookups - decode0.lookups),
                            (traffic1.upload_bytes - traffic0.upload_bytes) / 1048576.0,
                            (traffic1.disk_bytes - traffic0.disk_bytes) / 1048576.0);
            else
                std::printf("@END %s %zu %d %.3f %.3f\n", reason, ids.size(), cached, t1 - t0, decode_end - t1);
            std::fflush(stdout);
            busy = false;
        }
        pop_dump();
        return 0;
    }
    if ((int) prompt.size() + gen > ctx) die("prompt + gen past --ctx");
    // the prompt
    std::vector<float> logits;
    double t_exp = 0;
    const double tp = now();
    const bool all = !dump.empty();
    const char* prompt_output = getenv("IK2_PREFILL_LOGITS_OUT");
    std::ofstream prompt_logits;
    if (prompt_output) {
        prompt_logits.open(prompt_output, std::ios::binary);
        if (!prompt_logits) die(std::string("cannot write prompt logits to ") + prompt_output);
    }
    const bool all_rows = all || prompt_output;
    int first_best = -1;
    const int T_sup = g_dev[0].W.T_sup;
    const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
    if (T_sup > 0 && (n_gpu == 1 || dual()) && !drafter && !all_rows && (int) prompt.size() > 64) {
        BigScratch bs;
        const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) prompt.size(), (int) prompt.size(), bs);
        if (T_pass != T_sup) std::printf("prefill passes of %d tokens (scratch lent by the expert cache)\n", T_pass);
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += T_pass) {
            const int n = std::min(T_pass, (int) prompt.size() - p0);
            ensure_kv_slabs(M, p0 + n);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = (last && gen > 0) ? OutMode::kArgmax : OutMode::kNone;
            std::vector<float> lo;
            std::vector<int> ag;
            forward_prefill_sup(M, prompt.data() + p0, n, p0, sub_chunk, om, lo, &ag, t_exp);
            if (last && !ag.empty()) first_best = ag[0];
        }
        big_end(g_dev[0].W, dev_cache(0), bs);
    } else {
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += chunk) {
            const int n = std::min(chunk, (int) prompt.size() - p0);
            ensure_kv_slabs(M, p0 + n);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = all_rows ? OutMode::kLogits : (!last ? OutMode::kNone : ((gen > 0 || drafter) ? OutMode::kArgmax : OutMode::kNone));
            std::vector<float> lo;
            std::vector<int> ag;
            forward(M, prompt.data() + p0, n, p0, all_rows, om, dump, lo, &ag, t_exp);
            if (prompt_output) {
                if (lo.size() != (size_t)n * c.n_vocab) die("unexpected number of prompt logits");
                prompt_logits.write(reinterpret_cast<const char*>(lo.data()), lo.size() * sizeof(float));
                if (!prompt_logits) die("writing prompt logits failed");
                if (last) first_best = (int)(std::max_element(lo.end() - c.n_vocab, lo.end()) - (lo.end() - c.n_vocab));
            }
            if (all) logits.insert(logits.end(), lo.begin(), lo.end());
            else if (last && !ag.empty()) first_best = ag[0];
            if (drafter) {
                ik2::draft::prefill_context(drafter, g_taps, g_taps_ld, n, p0, prompt.size());
                if (last) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
            }
        }
    }
    if (prompt_output) {
        prompt_logits.close();
        if (!prompt_logits) die("closing prompt logits failed");
    }
    const double prompt_s = now() - tp;
    std::printf("prompt: %zu tokens in %.2f s (%.1f tok/s); experts %.2f s of it, uploads %.2f s; cache %llu hits, "
                "%llu misses, %.1f GiB copied\n",
                prompt.size(), prompt_s, prompt.size() / prompt_s, t_exp, ec_sum([](ExpertCache& e) { return e.t_up; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.hits; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.misses; }),
                ec_sum([](ExpertCache& e) { return e.bytes_up; }) / 1073741824.0);
    std::fflush(stdout);
    if (all) {
        // log-probabilities of every prompt position
        std::vector<float> lp(logits.size());
        for (size_t t = 0; t < prompt.size(); ++t) {
            const float* r = logits.data() + t * c.n_vocab;
            double m = -1e30, s = 0;
            for (int v = 0; v < c.n_vocab; ++v) m = std::max(m, (double) r[v]);
            for (int v = 0; v < c.n_vocab; ++v) s += std::exp(r[v] - m);
            const double ls = m + std::log(s);
            for (int v = 0; v < c.n_vocab; ++v) lp[t * c.n_vocab + v] = (float) (r[v] - ls);
        }
        FILE* f = std::fopen((dump + "/logprobs.f32").c_str(), "wb");
        std::fwrite(lp.data(), 4, lp.size(), f);
        std::fclose(f);
        const float* r_last = logits.data() + (prompt.size() - 1) * c.n_vocab;
        first_best = (int) (std::max_element(r_last, r_last + c.n_vocab) - r_last);
        logits.clear();
    }
    if (gen) place_decode(M, (int)prompt.size());
    // greedy generation
    g_pf = Prof{};
    std::vector<int> out;
    const double tg = now();
    const uint64_t h0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.hits; }),
                   m0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.misses; }),
                   rh0 = g_host_store.ram_hits,
                   dh0 = g_host_store.disk_hits,
                   db0 = g_host_store.disk_bytes;
    int n_steps = 0;
    const int verify_check = getenv("IK2_VERIFY_CHECK") ? std::atoi(getenv("IK2_VERIFY_CHECK")) : 0;
    const int block_check = getenv("IK2_BLOCK_CHECK") ? std::atoi(getenv("IK2_BLOCK_CHECK")) : 0;
    double t_draft = 0, t_verify = 0;
    const int max_draft_width = drafter ? ik2::draft::max_block(drafter) : ik2::draft::kDSparkBlock;
    std::vector<int> acc_hist(max_draft_width, 0);
    // IK2_FORCE=FILE (comma-separated ids): the tokens fed are these instead of the model's own picks, and how often
    // its pick agrees with the next one is counted - two builds then run the same tokens (a fair speed comparison)
    // and the agreement measures their numerics on real text
    std::vector<int> force;
    int agree = 0;
    if (getenv("IK2_FORCE")) {
        FILE* ff = std::fopen(getenv("IK2_FORCE"), "r");
        if (!ff) die("IK2_FORCE: cannot read the file");
        int v;
        while (std::fscanf(ff, "%d,", &v) == 1) force.push_back(v);
        std::fclose(ff);
    }
    // IK2_LOGITS_OUT=FILE: every generated token's logits [n_vocab] F32 appended there (with IK2_FORCE: two builds'
    // logits over the same tokens, to compare)
    FILE* lo = getenv("IK2_LOGITS_OUT") ? std::fopen(getenv("IK2_LOGITS_OUT"), "wb") : nullptr;
    const bool use_suffix = suffix_window && !lo && force.empty() && !drafter;
    std::vector<int> suffix_hist;
    if (use_suffix) suffix_hist = prompt;
    int suffix_at = 0;
    SuffixStats suffix_stats;
    tintero::SpecMetrics draft_metrics, lookup_metrics, suffix_metrics;
    tintero::PendingSpecEmission pending_metrics;
    int next_placement = kPlacementInterval;
    for (int i = 0, best = first_best; i < gen && !drafter; ++i) {
        if (g_managed_experts && i >= next_placement) {
            place_decode(M, (int)prompt.size() + i);
            next_placement = i + kPlacementInterval;
        }
        const int tok = i < (int) force.size() ? force[i] : best;
        if (i < (int) force.size()) agree += best == force[i];
        out.push_back(tok);
        if (spec_metrics_on) pending_metrics.emit();
        std::printf("%d%s", tok, i + 1 < gen ? "," : "\n");
        std::fflush(stdout);
        if (i + 1 == gen) break;
        if (use_suffix) {
            ensure_kv_slabs(M, (int)suffix_hist.size() + suffix_window + 1);
            std::vector<int> next;
            tintero::SpecWindow window;
            const int n =
                i < suffix_at ? 0 : verify_suffix(M, suffix_hist, tok, gen - i - 1, {}, next, t_exp, suffix_stats, {},
                                                 spec_metrics_on ? &window : nullptr);
            suffix_hist.push_back(tok);
            if (n) {
                for (int j = 0; j < n - 1; ++j) {
                    out.push_back(next[j]);
                    suffix_hist.push_back(next[j]);
                    std::printf("%d,", next[j]);
                }
                i += n - 1;
                if (spec_metrics_on) {
                    suffix_metrics.record(window);
                    suffix_metrics.emit_prefix(window, n - 1);
                    pending_metrics.set(suffix_metrics, window, n - 1);
                }
                best = next.back();
                if (n < 8) suffix_at = i + 16;
                continue;
            }
        }
        ensure_kv_slabs(M, (int)prompt.size() + i + 1);
        std::vector<int> ag;
        if (lo) logits.clear();
        forward(M, &tok, 1, (int) prompt.size() + i, false, lo ? OutMode::kLogits : OutMode::kArgmax, std::string(),
                logits, &ag, t_exp, true);
        if (lo) {
            std::fwrite(logits.data(), sizeof(float), (size_t) c.n_vocab, lo);
            best = (int) (std::max_element(logits.begin(), logits.begin() + c.n_vocab) - logits.begin());
        } else {
            best = ag[0];
        }
    }
    if (lo) std::fclose(lo);
    if (!force.empty())
        std::printf("forced: %d tokens fed, the model's pick agreed with the next one %d times (%.2f%%)\n",
                    (int) std::min<size_t>(force.size(), out.size()), agree,
                    100.0 * agree / std::max<size_t>(1, std::min<size_t>(force.size(), out.size())));

    if (suffix_stats.forwards)
        std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                     suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
    SpecCtl ctl;
    if (drafter && g_fast && g_block && !block_check && !verify_check && !env_enabled("IK2_MARGIN")) {
        // (the resident path: the controller picks plain tokens or a window; greedy, as the CLI's generation is)
#ifdef STRATA_USE_HIP
        const int def_wmax = std::min(ik2::draft::kDSparkBlock, max_draft_width);
#else
        const int def_wmax = std::min(5, max_draft_width);
#endif
        ctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, max_draft_width) : def_wmax;
        if (gpu_served)
            ctl.wmax = ik2::plan_served_block(served.max_block_tokens, batch_width, ctl.wmax).clamped_wmax;
        ctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        std::vector<int> spec_hist = prompt;
        if (ctl.suffix_on) ctl.sync_suffix(spec_hist.data(), spec_hist.size(), /*verify_prefix=*/true, /*is_prompt=*/true);
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        const SampleCfg sc;
        PenaltyHistory penalties;
        std::vector<int> next;
        while ((int) out.size() < gen && P < ctx) {
            const int room = std::min(gen - (int) out.size(), ctx - P);
            const bool allow_spec = ik2::served_allow_spec_at_pos(gpu_served, P, served_spec_max_ctx);
            const int B = allow_spec ? ctl.choose(room) : 1;
            ensure_kv_slabs(M, P + std::max(1, B >= 2 ? std::min(ctl.wmax, room) : 1));
            if (B < 2) {
                const double ts = now();
                std::vector<float> lo;
                std::vector<int> ag;
                forward(M, &anchor, 1, P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp, true);
                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                CU(cudaStreamSynchronize(g_s));
                ctl.took_plain(now() - ts, g_last_token_captured);
                spec_hist.push_back(anchor);
                anchor = ag[0], P += 1;
                out.push_back(anchor);
                continue;
            }
            SpecStepMetrics metrics;
            spec_step(M, drafter, anchor, P, B, sc, std::vector<int>{}, next, penalties, &ctl, &spec_hist, room,
                      spec_metrics_on ? &metrics : nullptr);
            spec_hist.push_back(anchor);
            for (size_t j = 0; j + 1 < next.size(); ++j) spec_hist.push_back(next[j]);
            const size_t before = out.size();
            for (int j = 0; j < (int) next.size() && (int) out.size() < gen; ++j) out.push_back(next[j]);
            if (spec_metrics_on) {
                auto& mode = metrics.lookup ? lookup_metrics : draft_metrics;
                mode.record(metrics.window);
                mode.emit_prefix(metrics.window, (int)(out.size() - before));
            }
            P += (int) next.size();
            anchor = next.back();
        }
        if (env_enabled("IK2_STATS")) {
            const int wtop = std::min(ctl.wmax, kBlockMax);
            const auto& pst = ctl.pace.stats();
            std::fprintf(stderr, "speculative: %llu windows, %llu of %llu drafts accepted (%.2f tok/win), %llu plain; "
                         "pauses %llu (%llu tok, probes %llu/%llu); suffix %llu win (%llu skip, %llu/%llu acc); "
                         "pace %.2f vs %.2f ms/tok; win %.1f ms (2..%d:",
                         (unsigned long long) ctl.steps, (unsigned long long) ctl.accepted,
                         (unsigned long long) ctl.drafted,
                         ctl.steps ? 1.0 + (double) ctl.accepted / ctl.steps : 0.0,
                         (unsigned long long) ctl.plain,
                         (unsigned long long) pst.pauses_triggered, (unsigned long long) pst.paused_tokens,
                         (unsigned long long) pst.probes_succeeded, (unsigned long long) pst.probes_started,
                         (unsigned long long) ctl.suf_steps, (unsigned long long) ctl.suf_skip,
                         (unsigned long long) ctl.suf_accepted, (unsigned long long) ctl.suf_drafted,
                         ctl.pace.spec_ms_per_tok(), ctl.pace.serial_ms_per_tok(),
                         ctl.c[wtop] * 1e3, wtop);
            for (int b = 2; b <= wtop; ++b) std::fprintf(stderr, " %.1f", ctl.c[b] * 1e3);
            std::fprintf(stderr, "), plain %.1f ms\n", ctl.c_plain * 1e3);
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    } else if (drafter) {
        // draft up to width - 1 tokens after the anchor, verify the window in one call, keep the agreeing prefix and the target's next token
        float *raw = dalloc<float>(c.C), *anchor_h = dalloc<float>(c.C);
        auto argmax_row = [&](const float* r) { return (int) (std::max_element(r, r + c.n_vocab) - r); };
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        // IK2_DRAFT_WIDTH: the tokens a step verifies, the anchor and width - 1 drafts (2 .. 16 DFlash2, 2 .. 8 DSpark)
        const int width = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, max_draft_width)
                                                    : std::min(ik2::draft::kDSparkBlock, max_draft_width);
        const bool margin_check = env_enabled("IK2_MARGIN");
        while ((int) out.size() < gen && P < ctx) {
            const int B = std::min(width, ctx - P);
            ensure_kv_slabs(M, P + B);
            const double t0 = now();
            embed_row(M, anchor, raw, anchor_h);
            int dr[ik2::draft::kBlockMax - 1];
            if (B > 1) ik2::draft::propose(drafter, anchor, anchor_h, P, draft_head, c.n_rows, c.n_vocab, dr, B - 1);
            const double t1 = now();
            int tk[ik2::draft::kBlockMax];
            tk[0] = anchor;
            for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
            g_rec = true;
            logits.clear();
            std::vector<int> ag;
            const bool need_logits = n_steps < verify_check || margin_check;
            const bool use_block = g_fast && g_block && !need_logits;
            if (use_block && n_steps < block_check) {
                // (IK2_BLOCK_CHECK=n: the first n windows through both paths, their logits compared; forward()'s
                //  then taken)
                std::vector<float> lb;
                fast_block(M, tk, B, P, OutMode::kLogits, lb, nullptr);
                block_rollback(0);
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
                double mx = 0, kl = 0;
                int dis = 0;
                for (int j = 0; j < B; ++j) {
                    const float* a = logits.data() + (size_t) j * c.n_vocab;
                    const float* b = lb.data() + (size_t) j * c.n_vocab;
                    double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                    for (int v = 0; v < c.n_vocab; ++v) ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) b[v]);
                    for (int v = 0; v < c.n_vocab; ++v) sa += std::exp(a[v] - ma), sb += std::exp(b[v] - mb);
                    for (int v = 0; v < c.n_vocab; ++v) {
                        mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        const double pa = std::exp(a[v] - ma) / sa;
                        if (pa > 0) kl += pa * ((a[v] - ma - std::log(sa)) - (b[v] - mb - std::log(sb)));
                    }
                    dis += argmax_row(a) != argmax_row(b);
                }
                std::printf("block check, step %d (%d tokens at %d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                            n_steps, B, P, mx, kl / B, dis);
                ag.clear();
                for (int j = 0; j < B; ++j) ag.push_back(argmax_row(logits.data() + (size_t) j * c.n_vocab));
            } else if (use_block)
                fast_block(M, tk, B, P, OutMode::kArgmax, logits, &ag);
            else
                forward(M, tk, B, P, true, need_logits ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
                        &ag, t_exp);
            const double verify_end = spec_metrics_on ? now() : 0.0;
            if (n_steps < verify_check) {
                // the same window again through each other path (the convs' history taken back first): the
                // logits' largest difference and the argmax disagreements against the grouped run
                const bool ge = g_group_exp, ga = g_group_attn;
                const int modes[3][2] = {{0, 0}, {1, 0}, {0, 1}};
                const char* names[3] = {"neither grouped", "experts grouped only", "attention grouped only"};
                for (int m = 0; m < 3; ++m) {
                    rollback(M, 0);
                    g_group_exp = modes[m][0], g_group_attn = modes[m][1];
                    std::vector<float> lb;
                    forward(M, tk, B, P, true, OutMode::kLogits, std::string(), lb, nullptr, t_exp);
                    double mx = 0;
                    int dis = 0;
                    for (int j = 0; j < B; ++j) {
                        const float* a = logits.data() + (size_t) j * c.n_vocab;
                        const float* b = lb.data() + (size_t) j * c.n_vocab;
                        for (int v = 0; v < c.n_vocab; ++v) mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        dis += argmax_row(a) != argmax_row(b);
                    }
                    std::printf("verify check, step %d, grouped vs %s: max |dlogit| %.4f, argmax differs in %d of %d rows\n",
                                n_steps, names[m], mx, dis, B);
                }
                g_group_exp = ge, g_group_attn = ga;
                rollback(M, 0);
                logits.clear();
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
            }
            g_rec = false;
            int g[ik2::draft::kBlockMax];
            if (need_logits) {
                for (int j = 0; j < B; ++j) g[j] = argmax_row(logits.data() + (size_t) j * c.n_vocab);
            } else {
                for (int j = 0; j < B; ++j) g[j] = ag[j];
            }
            if (margin_check) {   // the target's top-2 margin at each verified position (near ties flip)
                for (int j = 0; j < B; ++j) {
                    const float* r = logits.data() + (size_t) j * c.n_vocab;
                    float b1 = -1e30f, b2 = -1e30f;
                    int i1 = -1, i2 = -1;
                    for (int v = 0; v < c.n_vocab; ++v) {
                        if (r[v] > b1) b2 = b1, i2 = i1, b1 = r[v], i1 = v;
                        else if (r[v] > b2) b2 = r[v], i2 = v;
                    }
                    if (b1 - b2 < 0.05f)
                        std::printf("near tie at position %d: %d %.4f, %d %.4f\n", P + j, i1, b1, i2, b2);
                }
            }
            int n = 0;
            while (n < B - 1 && dr[n] == g[n]) ++n;
            if (n + 1 < B) {
                if (use_block && n_steps >= block_check) block_rollback(n + 1);
                else rollback(M, n + 1);
            }
            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n + 1, P);
            ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n);
            const size_t before = out.size();
            for (int j = 0; j < n && (int) out.size() < gen; ++j) out.push_back(dr[j]);
            if ((int) out.size() < gen) out.push_back(g[n]);
            anchor = g[n];
            P += n + 1;
            ++n_steps;
            ++acc_hist[n];
            t_draft += t1 - t0;
            t_verify += now() - t1;
            if (spec_metrics_on) {
                const tintero::SpecWindow window{B - 1, n, n < B - 1, (t1 - t0) * 1e3, (verify_end - t1) * 1e3};
                draft_metrics.record(window);
                draft_metrics.emit_prefix(window, (int)(out.size() - before));
            }
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    }
    const double gen_s = now() - tg;
    if (spec_metrics_on) {
        const char* mode = g_fast && g_block ? draft_mode : dflash ? "dflash2_forward" : "mtp_forward";
        tintero::write_spec_metrics(stderr, "ik2", "cli", out.size(),
                                   {{mode, &draft_metrics},
                                    {"adaptive_suffix", &lookup_metrics}, {"suffix", &suffix_metrics}});
        if (drafter && (ctl.steps || ctl.plain))
            tintero::write_spec_pace_metrics(stderr, "ik2", "cli", ctl.pace);
    }
    if (drafter && (ctl.steps || ctl.plain)) {
        const int wtop = std::min(ctl.wmax, kBlockMax);
        std::printf("speculative: %llu windows (%llu drafts, %llu accepted: %.2f tokens a window; accepted drafts:",
                    (unsigned long long) ctl.steps, (unsigned long long) ctl.drafted, (unsigned long long) ctl.accepted,
                    ctl.steps ? 1.0 + (double) ctl.accepted / ctl.steps : 0.0);
        for (int j = 0; j < wtop; ++j) std::printf(" %llu", (unsigned long long) ctl.hist[j]);
        std::printf("), %llu plain tokens; a window %.1f ms (widths 2 .. %d:", (unsigned long long) ctl.plain,
                    ctl.c[wtop] * 1e3, wtop);
        for (int b = 2; b <= wtop; ++b) std::printf(" %.1f", ctl.c[b] * 1e3);
        std::printf("), a plain token %.1f ms\n", ctl.c_plain * 1e3);
    }
    if (drafter && n_steps) {
        std::printf("speculative: %d steps, %.2f tokens a step (accepted drafts: ", n_steps,
                    (double) (out.size() - 1) / n_steps);
        for (int j = 0; j < max_draft_width; ++j)
            std::printf("%d%s", acc_hist[j], j + 1 < max_draft_width ? " " : "");
        std::printf("); drafting %.1f ms a step, verifying %.1f ms\n", t_draft * 1e3 / n_steps, t_verify * 1e3 / n_steps);
    }
    if (g_pool)
        std::printf("CPU lane: %d threads, %llu experts computed on the CPU (%.2f ms each at the end), %llu waited for\n",
                    g_pool->size(), (unsigned long long) g_n_cpu, g_t_cpu * 1e3, (unsigned long long) g_n_wait);
    if (g_prof)
        std::printf("profile (all calls): attention %.2f s, router %.2f s, uploads %.2f s, experts %.2f s, rest %.2f s\n",
                    g_pf.attn, g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
    if (out.size() > 1) {
        const uint64_t gh = (uint64_t)(ec_sum([](ExpertCache& e) { return e.hits; }) - h0);
        const uint64_t gm = (uint64_t)(ec_sum([](ExpertCache& e) { return e.misses; }) - m0);
        std::printf("generation: %d tokens in %.2f s (%.2f tok/s); cache %llu hits, %llu misses in it\n",
                    (int) out.size() - 1, gen_s, (out.size() - 1) / gen_s, (unsigned long long) gh,
                    (unsigned long long) gm);
        if (g_host_store.active) {
            const uint64_t gr = g_host_store.ram_hits - rh0;
            const uint64_t gd = g_host_store.disk_hits - dh0;
            const uint64_t gdb = g_host_store.disk_bytes - db0;
            const double tot_p = std::max(1.0, double(gh + gr + gd));
            std::printf("tiers (decode): vram %llu (%.1f%%), ram %llu (%.1f%%), disk %llu (%.1f%%, %.1f MiB)\n",
                        (unsigned long long)gh, 100.0 * gh / tot_p, (unsigned long long)gr, 100.0 * gr / tot_p,
                        (unsigned long long)gd, 100.0 * gd / tot_p, gdb / 1048576.0);
        } else if (!g_fast && (gh + gm > 0)) {
            const double tot_p = std::max(1.0, double(gh + gm));
            std::printf("tiers (decode): vram %llu (%.1f%%), ram %llu (%.1f%%), disk 0 (0.0%%)\n",
                        (unsigned long long)gh, 100.0 * gh / tot_p, (unsigned long long)gm, 100.0 * gm / tot_p);
        }
    }
    if (gpu_served) {
        const double tot_s = std::max(1.0, double(served.hits + served.misses));
        std::printf("GPU-served experts: vram_hits=%llu (%.1f%%) misses=%llu copies=%llu (%.2f GiB) refills=%llu loop_reuses=%llu",
                    (unsigned long long)served.hits, 100.0 * served.hits / tot_s,
                    (unsigned long long)served.misses, (unsigned long long)served.copies,
                    served.miss_bytes / 1073741824.0,
                    (unsigned long long)served.refills, (unsigned long long)served.loop_reuses);
        if (served.arena_mode)
            std::printf(" direct_promos=%llu d2d_promos=%llu h2d_promos=%llu",
                        (unsigned long long)served.direct_promos,
                        (unsigned long long)served.d2d_promos,
                        (unsigned long long)served.h2d_promos);
        if (served.pruned > 0)
            std::printf(" pruned=%llu", (unsigned long long)served.pruned);
        std::printf("\n");
        if (!served.layer_misses.empty() && M.c.n_pass > 1) {
            uint64_t before = 0, core = 0, after = 0;
            for (int l = 0; l < M.c.n_layer; ++l)
                (l < M.c.core0 ? before : l < M.c.core1 ? core : after) += served.layer_misses[l];
            std::printf("GPU-served misses by layer: %llu before the loop, %llu in it, %llu after it\n",
                        (unsigned long long)before, (unsigned long long)core, (unsigned long long)after);
        }
        if (served.stage)
            std::printf("GPU-served prompts: %llu experts read in VRAM, %llu staged (%.2f GiB)\n",
                        (unsigned long long)served.stage_hits, (unsigned long long)served.stage_misses,
                        served.stage_bytes / 1073741824.0);
    }
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    std::fflush(stdout);
    if (g_trace) std::fclose(g_trace);
    pop_dump();
    g_host_store.release();
    return 0;
}
