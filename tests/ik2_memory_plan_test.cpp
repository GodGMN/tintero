#include "gguf_reader.hpp"
#include "ik2_memory_plan.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ik2::memplan;

namespace {

// Realistic Inkling-2-Mini IQ4_NL geometry (24 physical layers, 48 visits with 3x looped core 6..17).
MemoryPlanInputs make_inkling2_mini_inputs() {
    MemoryPlanInputs in{};
    in.n_layer = 24;
    in.n_visit = 48;
    in.n_pass = 3;
    in.core0 = 6;
    in.core1 = 18;
    in.rank = 128;
    in.C = 2304;
    in.H = 32;
    in.KV = 8;
    in.D = 128;
    in.E = 128;
    in.K = 8;
    in.F = 1152;
    in.window = 1024;
    in.d_rel = 16;
    in.extent = 1024;
    in.extent_swa = 1024;
    in.block = 6;
    in.n_vocab = 200058;
    in.n_rows = 201024;

    // 40 sliding visits + 8 global visits (every 6th layer is global: 5, 11, 17, 23).
    // IQ4_NL expert: 3 * (2304 * 1152 / 32 * 18) = 4,478,976 bytes (~4.27 MiB);
    // Inkling-2-Mini total experts across 24 * 128 = 3,072 experts -> ~14.7 GiB (~5.0 MiB/expert).
    constexpr size_t kExpertBytes = 5120ULL * 1024ULL;  // ~5.0 MiB/expert -> 15.0 GiB total
    in.layers.resize(in.n_layer);
    for (int l = 0; l < in.n_layer; ++l) {
        auto& ly = in.layers[l];
        ly.dev = 0;
        ly.sliding = ((l % 6) != 5);
        ly.is_core = (l >= in.core0 && l < in.core1);
        ly.visits = ly.is_core ? in.n_pass : 1;
        ly.raw_slot_bytes = kExpertBytes;
    }

    in.n_gpu = 1;
    in.gpu_index = 0;
    in.dense_vram_bytes = size_t(2250) << 20;  // ~2.20 GiB planar Q8 dense + head + norms + loop gates
    in.embd_bytes = size_t(470) << 20;

    in.ctx = 32768;
    in.user_ctx = 32768;
    in.chunk = 2048;
    in.batch_width = 1;
    in.batch_rows = 1;
    in.cache_slots = 1;
    in.kv_format = "fp4-global";
    // Sliding: FP8 (1 byte/elem * 8 * 128 = 1024 B); Global: FP4 (1024/32 * 18 = 576 B)
    in.kv_row_bytes_sliding = 1024;
    in.kv_row_bytes_global = 576;
    in.kv_vmm_enabled = true;
    in.kv_vmm_floor = 4096;
    in.byte_cache_global = true;

    in.dense_q8 = true;
    in.fast_want = true;
    in.flash_only = true;
    in.use_relb = true;
    in.is_windows = true;
    in.fits_all_experts = false;
    in.gpu_served = true;
    in.served_arena = true;
    in.served_stage = true;
    in.use_host_store = false;
    in.host_mmap = false;
    in.serve_mode = true;
    in.cand_scratch_ints = 4096;
    return in;
}

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t p = out.size();
    out.resize(p + 4);
    std::memcpy(out.data() + p, &v, 4);
}

void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t p = out.size();
    out.resize(p + 8);
    std::memcpy(out.data() + p, &v, 8);
}

void append_str(std::vector<uint8_t>& out, const std::string& s) {
    append_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}

// Build a synthetic GGUF v3 file with `n_layers` F32 tensors of `layer_bytes` each + 1 sentinel tensor.
bool write_synthetic_gguf(const fs::path& path, int n_layers, size_t layer_bytes) {
    const uint64_t n_tensors = static_cast<uint64_t>(n_layers) + 1;
    std::vector<uint8_t> hdr;
    append_u32(hdr, 0x46554747u);  // "GGUF"
    append_u32(hdr, 3u);           // version 3
    append_u64(hdr, n_tensors);
    append_u64(hdr, 1u);           // 1 KV entry: general.architecture
    append_str(hdr, "general.architecture");
    append_u32(hdr, 8u);           // STRING
    append_str(hdr, "inkling2");

    uint64_t offset = 0;
    for (int l = 0; l < n_layers; ++l) {
        append_str(hdr, "blk." + std::to_string(l) + ".attn_q.weight");
        append_u32(hdr, 1u);                     // ndims
        append_u64(hdr, layer_bytes / 4);        // F32 elements
        append_u32(hdr, 0u);                     // F32
        append_u64(hdr, offset);
        offset += layer_bytes;
    }
    constexpr size_t kSentinelBytes = 4096;
    append_str(hdr, "token_embd.weight");
    append_u32(hdr, 1u);
    append_u64(hdr, kSentinelBytes / 4);
    append_u32(hdr, 0u);
    append_u64(hdr, offset);

    const size_t pad = (32 - (hdr.size() % 32)) % 32;
    hdr.insert(hdr.end(), pad, 0);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::vector<uint8_t> buf(layer_bytes);
    for (int l = 0; l < n_layers; ++l) {
        const uint8_t tag = static_cast<uint8_t>(0x31u + l);
        for (size_t i = 0; i < layer_bytes; ++i) buf[i] = static_cast<uint8_t>(tag ^ (i & 0xFFu));
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    std::vector<uint8_t> sentinel(kSentinelBytes, 0xA5u);
    out.write(reinterpret_cast<const char*>(sentinel.data()), static_cast<std::streamsize>(sentinel.size()));
    out.flush();
    return static_cast<bool>(out);
}

int test_batch_reservations() {
    auto in = make_inkling2_mini_inputs();
    in.batch_width = in.batch_rows = in.cache_slots = 8;
    in.kv_vmm_enabled = false;
    in.kv_format = "fp8";
    in.kv_row_bytes_global = 1024;
    in.chunk = 1024;
    DeviceMemoryInfo dev{30 * kGiB, 32 * kGiB, false, false};
    const auto ordinary = estimate_memory_plan(in, dev);
    const size_t local = size_t(8) * 40 * 2048 * 2 * 1024;
    const size_t global = size_t(8) * 8 * in.ctx * 2 * 1024;
    in.batch_table_bytes = 16 * 8 * (in.ctx / 2048) * sizeof(void*);
    const auto tables = estimate_memory_plan(in, dev);
    if (ordinary.vram_kv_full != local + global || tables.vram_kv_full != ordinary.vram_kv_full ||
        tables.vram_required != ordinary.vram_required + in.batch_table_bytes ||
        tables.ram_required != ordinary.ram_required) {
        std::fprintf(stderr, "page tables must preserve private KV and host accounting\n");
        return 1;
    }

    in.batch_global_bytes = 768 * kMiB;
    in.batch_host_bytes = 512 * kMiB;
    const auto pooled = estimate_memory_plan(in, dev);
    if (pooled.vram_kv_full != local + in.batch_global_bytes || pooled.vram_kv_initial != pooled.vram_kv_full ||
        pooled.vram_required != tables.vram_required - global + in.batch_global_bytes ||
        pooled.vram_expert_cache_avail != tables.vram_expert_cache_avail + global - in.batch_global_bytes ||
        pooled.vram_work != tables.vram_work || pooled.ram_slot_park != 0 ||
        pooled.ram_pinned_work != ordinary.ram_pinned_work + in.batch_host_bytes ||
        pooled.ram_required != ordinary.ram_required + in.batch_host_bytes) {
        std::fprintf(stderr, "expected one fixed pool, private local rings, tables and pinned storage\n");
        return 1;
    }
    dev.free_bytes = pooled.vram_required;
    ik2::tier::HostRamInfo ram{32 * kGiB, pooled.ram_required};
    if (!check_memory_plan(in, dev, ram).ok) return 1;
    --dev.free_bytes;
    --ram.avail;
    const auto short_by_one = check_memory_plan(in, dev, ram);
    if (short_by_one.ok || short_by_one.vram_shortfall != 1 || short_by_one.ram_shortfall != 1) {
        std::fprintf(stderr, "batch preflight must include both ceilings\n");
        return 1;
    }

    for (auto bytes : {&MemoryPlanInputs::batch_global_bytes, &MemoryPlanInputs::batch_table_bytes,
                       &MemoryPlanInputs::batch_host_bytes}) {
        auto huge = in;
        huge.*bytes = std::numeric_limits<size_t>::max();
        try { estimate_memory_plan(huge, dev); return 1; }
        catch (const std::overflow_error&) {}
    }
    auto invalid = [&](const MemoryPlanInputs& bad) {
        try { estimate_memory_plan(bad, dev); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto bad = in;
    bad.n_gpu = 2;
    if (!invalid(bad)) return 1;
    for (auto flag : {&MemoryPlanInputs::kv_managed, &MemoryPlanInputs::kv_paged,
                      &MemoryPlanInputs::kv_vmm_enabled, &MemoryPlanInputs::kv_slabs_enabled,
                      &MemoryPlanInputs::slot_park_host}) {
        bad = in;
        bad.*flag = true;
        if (!invalid(bad)) return 1;
    }
    bad = in;
    bad.batch_width = bad.cache_slots = 1;
    if (!invalid(bad)) return 1;
    in.batch_table_bytes = 0;
    if (!invalid(in)) return 1;
    in.batch_global_bytes = 0;
    const auto host = estimate_memory_plan(in, dev);
    if (host.vram_required != ordinary.vram_required || host.ram_required != pooled.ram_required) return 1;
    in.host_mmap = true;
    if (estimate_memory_plan(in, dev).ram_margin != kDefaultHostPinnedMargin) return 1;
    in.batch_host_bytes = 0;
    if (estimate_memory_plan(in, dev).ram_margin != kDefaultHostMinimalMargin) return 1;
    return 0;
}

int test_memory_plan_scenarios() {
    {
        auto in = make_inkling2_mini_inputs();
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        const auto single = estimate_memory_plan(in, dev);
        in.cache_slots = 3;
        in.slot_park_host = true;
        in.slot_park_mib = 16;
        in.slot_disk_mib = 64;
        const auto packed = estimate_memory_plan(in, dev);
        if (packed.vram_kv_full != single.vram_kv_full || packed.ram_slot_park != (144u << 20)) {
            std::fprintf(stderr, "expected one device cache, two 64 MiB transfers and 16 MiB retained\n");
            return 1;
        }
    }

    // INFO is opt-in. Preserve exact byte counts above 32 bits and the configured chunk.
    {
        auto in = make_inkling2_mini_inputs();
        in.chunk = 1024;
        MemoryCheckResult check{};
        check.vram_required = 8589934593ULL;
        check.ram_required = 17179869189ULL;
        const auto info = [&](const char* flag) { return plan_info_fields(in, check, 2048, flag); };
        if (!info(nullptr).empty() || !info("").empty() || !info("0").empty() || !info("1x").empty() ||
            info("1") != " prefix_step=2048 chunk=1024 plan_vram_bytes=8589934593 plan_ram_bytes=17179869189") {
            std::fprintf(stderr, "expected exact plan fields only with IK2_REPORT_PLAN=1\n");
            return 1;
        }
        in.n_gpu = 2;
        if (!info("1").empty()) return 1;
        in.n_gpu = 1;
        check.ok = false;
        if (!info("1").empty()) return 1;
    }

    // 1a. Healthy RTX 4070 12 GB (Windows) with cuda-12gb-tiered.json (GPU-served, 32K FP4-global).
    {
        auto in = make_inkling2_mini_inputs();
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(18500) << 20};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok) {
            std::fprintf(stderr, "1a expected pass on healthy 4070, got error:\n%s\n", res.error.c_str());
            return 1;
        }
    }

    // 1b. Second instance on RTX 4070 (only 1.2 GiB VRAM free) -> fails fast with shortfall & hints.
    {
        auto in = make_inkling2_mini_inputs();
        DeviceMemoryInfo dev{size_t(1200) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(18500) << 20};
        const auto res = check_memory_plan(in, dev, ram);
        if (res.ok || res.vram_ok || res.vram_shortfall == 0 ||
            res.error.find("--ctx") == std::string::npos ||
            res.error.find("IK2_KV") == std::string::npos ||
            res.error.find("another running Tintero instance") == std::string::npos) {
            std::fprintf(stderr, "1b expected clear VRAM failure for 2nd instance, got ok=%d err:\n%s\n",
                         (int)res.ok, res.error.c_str());
            return 2;
        }
    }

    // 1c. Excessive --ctx 262144 with IK2_KV=f16 on RTX 4070 (even with elastic VMM enabled!) -> fails fast.
    {
        auto in = make_inkling2_mini_inputs();
        in.ctx = 262144;
        in.user_ctx = 262144;
        in.kv_format = "f16";
        in.kv_row_bytes_sliding = 2048;
        in.kv_row_bytes_global = 2048;
        in.byte_cache_global = false;
        in.kv_vmm_enabled = true;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(20) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (res.ok || res.vram_ok ||
            res.error.find("262144") == std::string::npos ||
            res.error.find("IK2_KV=fp8") == std::string::npos) {
            std::fprintf(stderr, "1c expected --ctx 262144 f16 to fail on 4070, got ok=%d err:\n%s\n",
                         (int)res.ok, res.error.c_str());
            return 3;
        }
    }

    // 1d. Same --ctx 262144 with IK2_KV=fp4-global on RTX 4070 -> passes!
    {
        auto in = make_inkling2_mini_inputs();
        in.ctx = 262144;
        in.user_ctx = 262144;
        in.kv_format = "fp4-global";
        in.kv_row_bytes_sliding = 1024;
        in.kv_row_bytes_global = 576;
        in.kv_vmm_enabled = true;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(20) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok) {
            std::fprintf(stderr, "1d expected --ctx 262144 fp4-global to fit on 4070, got error:\n%s\n",
                         res.error.c_str());
            return 4;
        }
    }

    // 1e. Excessive pinned host RAM (--ram-gb 16 on 16 GB PC with 10 GiB avail) -> fails fast with --ram-gb hint.
    {
        auto in = make_inkling2_mini_inputs();
        in.ram_limit = size_t(16) << 30;
        in.ram_limit_set = true;
        in.host_ram_budget = in.ram_limit;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(16) << 30, size_t(10) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (res.ok || !res.vram_ok || res.ram_ok || res.ram_shortfall == 0 ||
            res.error.find("--ram-gb") == std::string::npos) {
            std::fprintf(stderr, "1e expected host RAM failure with --ram-gb hint, got ok=%d err:\n%s\n",
                         (int)res.ok, res.error.c_str());
            return 5;
        }
    }

    // 1f. 3-tier tiered store with 6 GiB RAM budget on 10 GiB avail RAM -> passes (6 + work + 2 GiB <= 10 GiB).
    {
        auto in = make_inkling2_mini_inputs();
        in.gpu_served = false;
        in.use_host_store = true;
        in.host_ram_budget = size_t(6) << 30;
        in.ram_limit = in.host_ram_budget;
        in.ram_limit_set = true;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(16) << 30, size_t(10) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok) {
            std::fprintf(stderr, "1f expected 3-tier 6 GiB RAM budget to pass, got error:\n%s\n", res.error.c_str());
            return 6;
        }
    }

    // 1g. 3-tier with tight explicit --ram-gb 9 on 10 GiB avail -> fails because of 2 GiB safety margin.
    {
        auto in = make_inkling2_mini_inputs();
        in.gpu_served = false;
        in.use_host_store = true;
        in.host_ram_budget = size_t(9) << 30;
        in.ram_limit = in.host_ram_budget;
        in.ram_limit_set = true;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(16) << 30, size_t(10) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (res.ok || res.ram_ok || res.estimate.ram_margin != kDefaultHostPinnedMargin) {
            std::fprintf(stderr, "1g expected 2 GiB host margin to reject --ram-gb 9 on 10 GiB avail\n");
            return 7;
        }
    }

    // 1h. Explicit --ram-gb 0 (pure disk streaming) on 1.2 GiB avail RAM -> allowed (minimal 512 MiB margin).
    {
        auto in = make_inkling2_mini_inputs();
        in.gpu_served = false;
        in.use_host_store = true;
        in.host_ram_budget = 0;
        in.ram_limit = 0;
        in.ram_limit_set = true;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(16) << 30, size_t(1200) << 20};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok || res.estimate.ram_margin != kDefaultHostMinimalMargin) {
            std::fprintf(stderr, "1h expected explicit --ram-gb 0 to pass on 1.2 GiB avail, got error:\n%s\n",
                         res.error.c_str());
            return 8;
        }
    }

    // 1i. Auto mode (ram_limit_set=false) with 1.2 GiB avail RAM -> fails (requires 2 GiB margin).
    {
        auto in = make_inkling2_mini_inputs();
        in.gpu_served = false;
        in.use_host_store = true;
        in.host_ram_budget = 0;
        in.ram_limit_set = false;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(16) << 30, size_t(1200) << 20};
        const auto res = check_memory_plan(in, dev, ram);
        if (res.ok || res.ram_ok) {
            std::fprintf(stderr, "1i expected auto mode on starved 1.2 GiB host to fail\n");
            return 9;
        }
    }

    // 2a. 24 GB RTX 3090 resident (ik2-mini.json: 262K FP8 KV + MTP drafter) -> passes!
    {
        auto in = make_inkling2_mini_inputs();
        in.is_windows = false;
        in.fits_all_experts = true;
        in.gpu_served = false;
        in.host_mmap = true;
        in.use_host_store = false;
        in.use_fast_load = true;
        // Real Inkling-2-Mini UD-Q4_K_XL experts are 14.7 GiB total (~4.90 MiB/expert).
        for (auto& ly : in.layers) ly.raw_slot_bytes = 5017ULL * 1024ULL;
        in.dense_vram_bytes = size_t(2100) << 20;
        in.has_drafter = true;
        in.drafter_vram_bytes = size_t(950) << 20;
        in.ctx = 262144;
        in.user_ctx = 262144;
        in.kv_format = "fp8";
        in.kv_row_bytes_sliding = 1024;
        in.kv_row_bytes_global = 1024;
        in.kv_vmm_enabled = true;
        DeviceMemoryInfo dev{size_t(24400) << 20, size_t(24576) << 20, false, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(16) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok) {
            std::fprintf(stderr, "2a expected 24 GB resident ik2-mini.json to pass, got error:\n%s\n",
                         res.error.c_str());
            return 10;
        }
    }

    // 2b. RX 7900 XTX HIP (24 GiB, 524K FP4-global + MTP drafter) -> passes; 786K -> fails!
    {
        auto in = make_inkling2_mini_inputs();
        in.is_windows = false;
        in.is_hip = true;
        in.fits_all_experts = true;
        in.gpu_served = false;
        in.host_mmap = true;
        in.use_host_store = false;
        in.kv_vmm_enabled = false;
        in.kv_slabs_enabled = true;
        for (auto& ly : in.layers) ly.raw_slot_bytes = 5017ULL * 1024ULL;
        in.dense_vram_bytes = size_t(2100) << 20;
        in.has_drafter = true;
        in.drafter_vram_bytes = size_t(950) << 20;
        in.ctx = 524288;
        in.user_ctx = 524288;
        in.kv_format = "fp4-global";
        in.kv_row_bytes_sliding = 1024;
        in.kv_row_bytes_global = 576;
        DeviceMemoryInfo dev{size_t(24400) << 20, size_t(24576) << 20, false, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(16) << 30};
        const auto ok524 = check_memory_plan(in, dev, ram);
        if (!ok524.ok) {
            std::fprintf(stderr, "2b expected 524K HIP resident to pass, got error:\n%s\n", ok524.error.c_str());
            return 11;
        }
        in.ctx = 786432;
        in.user_ctx = 786432;
        const auto fail786 = check_memory_plan(in, dev, ram);
        if (fail786.ok || fail786.vram_ok) {
            std::fprintf(stderr, "2b expected 786K HIP resident to fail VRAM check\n");
            return 12;
        }
    }

    // 2c. --cache-gb smaller than minimum expert cache -> fails with cache_limit_ok=false.
    {
        auto in = make_inkling2_mini_inputs();
        in.cache_limit = size_t(16) << 20;  // 16 MiB < 24 slots * 5 MiB = 120 MiB
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(20) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (res.ok || res.cache_limit_ok || res.error.find("--cache-gb") == std::string::npos) {
            std::fprintf(stderr, "2c expected --cache-gb failure, got ok=%d err:\n%s\n",
                         (int)res.ok, res.error.c_str());
            return 13;
        }
    }

    // 1l. Bit-plane LM head VRAM accounting: split-plane (~4.4 MiB net) fits comfortably on 12 GB,
    // while attached mode (+253 MiB) increases vram_dense and vram_required by the exact delta.
    {
        auto base = make_inkling2_mini_inputs();
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, true, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(20) << 30};
        const auto res_base = check_memory_plan(base, dev, ram);

        auto split = base;
        split.head_extra_vram_bytes = size_t(4560000);  // ~4.35 MiB net delta for split-plane Q8_0
        const auto res_split = check_memory_plan(split, dev, ram);
        if (!res_split.ok || res_split.estimate.vram_dense != res_base.estimate.vram_dense + split.head_extra_vram_bytes ||
            res_split.vram_required != res_base.vram_required + split.head_extra_vram_bytes) {
            std::fprintf(stderr, "1l expected split-plane bitplane delta to fit on 4070 and match exact vram_dense\n");
            return 12;
        }

        auto attached = base;
        attached.head_extra_vram_bytes = size_t(253) << 20;
        const auto res_att = check_memory_plan(attached, dev, ram);
        if (res_att.vram_required != res_base.vram_required + attached.head_extra_vram_bytes) {
            std::fprintf(stderr, "1l expected attached bitplane delta in vram_required\n");
            return 13;
        }
    }

    // 2d. 16 GB CUDA card with coda transcode (L0..19 4-bit + L20..23 Q8_0 -> 4-bit): 12.81 GiB uniform fits resident.
    {
        auto in = make_inkling2_mini_inputs();
        in.is_windows = false;
        in.H = 24;
        in.rank = 64;
        in.dense_vram_bytes = size_t(1380) << 20;
        in.chunk = 512;
        in.fits_all_experts = true;
        in.gpu_served = false;
        in.host_mmap = true;
        in.use_fast_load = true;
        const size_t sb4 = expert_slot_bytes_for_type(20, in.C, in.F);
        const size_t sb8 = expert_slot_bytes_for_type(8, in.C, in.F);
        for (int l = 0; l < in.n_layer; ++l) {
            in.layers[l].expert_type = l < 20 ? 20 : 8;
            in.layers[l].raw_slot_bytes = l < 20 ? sb4 : sb8;
        }
        DeviceMemoryInfo dev16{size_t(15900) << 20, size_t(16384) << 20, false, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(16) << 30};
        if (can_fit_resident(in, dev16)) {
            std::fprintf(stderr, "2d raw 14.71 GiB experts should not fit resident on 16 GB\n");
            return 14;
        }
        apply_coda_transcode(in, 20);
        const auto res = check_memory_plan(in, dev16, ram);
        if (!res.ok || !res.estimate.uniform_expert_slots ||
            res.estimate.total_expert_bytes != 13759414272ULL ||
            res.estimate.max_expert_slot_bytes != 4478976ULL) {
            std::fprintf(stderr, "2d expected 16 GB resident with coda transcode to pass, got ok=%d err:\n%s\n",
                         (int)res.ok, res.error.c_str());
            return 15;
        }
    }

    // 2e. 12 GB HIP Linux card (e.g. RX 7700 XT) with IK2_GPU_SERVED=1, fixed 32K FP4-global KV, 32 GB RAM -> passes.
    {
        auto in = make_inkling2_mini_inputs();
        in.is_hip = true;
        in.is_windows = false;
        in.kv_vmm_enabled = false;
        in.served_overlap = false;  // HIP default: single-stream hipGraph capture
        DeviceMemoryInfo dev{size_t(11500) << 20, size_t(12) << 30, false, false};
        ik2::tier::HostRamInfo ram{size_t(32) << 30, size_t(20) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok) {
            std::fprintf(stderr, "2e expected 12 GB HIP Linux GPU-served plan to pass, got error:\n%s\n",
                         res.error.c_str());
            return 16;
        }
        if (res.estimate.vram_expert_cache_avail < (size_t(5) << 30)) {
            std::fprintf(stderr, "2e expected >= 5 GiB hot expert VRAM budget on 12 GB HIP Linux, got %.2f GiB\n",
                         res.estimate.vram_expert_cache_avail / 1073741824.0);
            return 17;
        }
    }

    // 2f. 12 GB HIP Windows card (DXGI-clamped) with 16 GB RAM -> falls back to 3-tier HostExpertStore and passes.
    {
        auto in = make_inkling2_mini_inputs();
        in.is_hip = true;
        in.is_windows = true;
        in.kv_vmm_enabled = false;
        in.gpu_served = false;
        in.fast_want = false;
        in.dense_q8 = false;
        in.use_host_store = true;
        in.host_ram_budget = size_t(6) << 30;
        DeviceMemoryInfo dev{size_t(10800) << 20, size_t(12) << 30, false, true};
        ik2::tier::HostRamInfo ram{size_t(16) << 30, size_t(10) << 30};
        const auto res = check_memory_plan(in, dev, ram);
        if (!res.ok || res.summary.find("(DXGI)") == std::string::npos) {
            std::fprintf(stderr, "2f expected 12 GB HIP Windows 3-tier plan to pass with DXGI tag, got ok=%d summary=%s err=%s\n",
                         (int)res.ok, res.summary.c_str(), res.error.c_str());
            return 18;
        }
    }

    // 3a. Default dense Q8 policy in partial-cache / 16 GB / 3-tier fallback.
    {
        // Fallback (!fits && !gpu_served) with planar Q8 weights and no IK2_DENSE override -> Q8 stays on.
        if (!should_use_dense_q8(false, false, false, false, true)) {
            std::fprintf(stderr, "3a expected fallback with planar Q8 weights to enable dense Q8 by default\n");
            return 30;
        }
        // Explicit IK2_DENSE=f16 override disables dense Q8 even when planar Q8 is supported.
        if (should_use_dense_q8(false, true, false, false, true)) {
            std::fprintf(stderr, "3a expected explicit IK2_DENSE=f16 override to disable dense Q8\n");
            return 31;
        }
        // Fallback without planar Q8 support stays FP16 unless IK2_DENSE=q8 was requested.
        if (should_use_dense_q8(false, false, false, false, false)) {
            std::fprintf(stderr, "3a expected non-planar fallback without IK2_DENSE to stay FP16\n");
            return 32;
        }
        if (!should_use_dense_q8(true, true, false, false, false)) {
            std::fprintf(stderr, "3a expected explicit IK2_DENSE=q8 to enable dense Q8\n");
            return 33;
        }
        // Resident (fits) or GPU-served keeps dense blocks enabled by default when IK2_DENSE is unset.
        if (!should_use_dense_q8(false, false, true, false, false) ||
            !should_use_dense_q8(false, false, false, true, false)) {
            std::fprintf(stderr, "3a expected fits/gpu_served without IK2_DENSE to keep dense Q8 enabled\n");
            return 34;
        }
    }

    // 3b. KV FP16 unpack scratch (W.kv_k16 / W.kv_v16) is skipped whenever flash_only is active,
    // even when fast_want == false (16 GB fallback and 3-tier cache), saving 128 MiB at ctx >= 32768.
    {
        if (needs_kv_f16_unpack_scratch(true, true)) {
            std::fprintf(stderr, "3b expected flash_only to skip kv_k16/kv_v16 unpack scratch\n");
            return 35;
        }
        if (!needs_kv_f16_unpack_scratch(true, false)) {
            std::fprintf(stderr, "3b expected non-flash byte KV to allocate kv_k16/kv_v16 unpack scratch\n");
            return 36;
        }
        if (needs_kv_f16_unpack_scratch(false, false) || needs_kv_f16_unpack_scratch(false, true)) {
            std::fprintf(stderr, "3b expected FP16 KV to never allocate kv_k16/kv_v16 unpack scratch\n");
            return 37;
        }

        auto flash_fallback = make_inkling2_mini_inputs();
        flash_fallback.is_windows = false;
        flash_fallback.fits_all_experts = false;
        flash_fallback.gpu_served = false;
        flash_fallback.fast_want = false;
        flash_fallback.use_host_store = true;
        flash_fallback.host_ram_budget = size_t(8) << 30;
        flash_fallback.dense_q8 = true;
        flash_fallback.dense_vram_bytes = size_t(1370) << 20;  // ~1.29 GiB planar Q8 + ~47 MiB g_w16 + norms
        flash_fallback.byte_cache_global = true;
        flash_fallback.flash_only = true;

        auto non_flash_fallback = flash_fallback;
        non_flash_fallback.flash_only = false;  // e.g. IK2_FLASH=0 or HIP default without WMMA flash

        DeviceMemoryInfo dev16{size_t(15600) << 20, size_t(16) << 30, false, false};
        ik2::tier::HostRamInfo ram16{size_t(16) << 30, size_t(12) << 30};
        const auto est_flash = check_memory_plan(flash_fallback, dev16, ram16);
        const auto est_non_flash = check_memory_plan(non_flash_fallback, dev16, ram16);
        constexpr size_t kExpectedKvScratchBytes = size_t(2) * 32768 * (8 * 128) * sizeof(uint16_t);  // 128 MiB
        if (!est_flash.ok || !est_non_flash.ok) {
            std::fprintf(stderr, "3b expected 16 GB 3-tier fallback plans to pass\n");
            return 38;
        }
        if (est_non_flash.estimate.vram_work - est_flash.estimate.vram_work != kExpectedKvScratchBytes) {
            std::fprintf(stderr, "3b expected exact 128 MiB work savings with flash_only, got %zu bytes\n",
                         est_non_flash.estimate.vram_work - est_flash.estimate.vram_work);
            return 39;
        }
        if (est_flash.estimate.vram_expert_cache_avail - est_non_flash.estimate.vram_expert_cache_avail !=
            kExpectedKvScratchBytes) {
            std::fprintf(stderr, "3b expected 128 MiB extra expert cache headroom with flash_only\n");
            return 40;
        }

        // Compare combined dense Q8 + flash_only fallback against FP16 dense + non-flash KV scratch.
        auto fp16_fallback = non_flash_fallback;
        fp16_fallback.dense_q8 = false;
        fp16_fallback.dense_vram_bytes = size_t(2300) << 20;  // ~2.25 GiB decoded FP16 dense weights
        const auto est_fp16 = check_memory_plan(fp16_fallback, dev16, ram16);
        const size_t expected_total_saving =
            (fp16_fallback.dense_vram_bytes - flash_fallback.dense_vram_bytes) + kExpectedKvScratchBytes;
        if (!est_fp16.ok ||
            est_fp16.estimate.vram_required - est_flash.estimate.vram_required != expected_total_saving ||
            est_flash.estimate.vram_expert_cache_avail - est_fp16.estimate.vram_expert_cache_avail !=
                expected_total_saving) {
            std::fprintf(stderr, "3b expected combined dense Q8 + kv scratch savings of %zu bytes\n",
                         expected_total_saving);
            return 41;
        }
    }

    // 4. 16 GiB RAM Linux host with auto-sized 3-tier HostExpertStore:
    // default_host_ram_budget() leaves 2 GiB headroom (matching kDefaultHostPinnedMargin),
    // which falls short by ram_pinned_work (~5.6 MiB) unless clamped before check_memory_plan.
    {
        auto in = make_inkling2_mini_inputs();
        in.is_hip = true;
        in.is_windows = false;
        in.gpu_served = false;
        in.use_host_store = true;
        in.host_mmap = false;
        in.ram_limit_set = false;
        DeviceMemoryInfo dev12{size_t(12) << 30, size_t(12) << 30, false, false};
        ik2::tier::HostRamInfo ram16{size_t(15913) << 20, size_t(14234) << 20};  // ~15.54 GiB total, 13.90 GiB avail
        // Simulate Linux default_host_ram_budget (avail - 2 GiB) portably across host OSes.
        const size_t raw_budget = ram16.avail - kDefaultHostPinnedMargin;
        in.host_ram_budget = raw_budget;
        const auto before = check_memory_plan(in, dev12, ram16);
        if (before.ok || before.ram_shortfall == 0) {
            std::fprintf(stderr, "4 expected un-clamped auto 3-tier budget on 16 GiB Linux to fail by work buffers\n");
            return 42;
        }
        const size_t clamped = clamp_auto_host_ram_budget(in, dev12, ram16);
        const auto after = check_memory_plan(in, dev12, ram16);
        if (!after.ok || clamped >= raw_budget || clamped == 0) {
            std::fprintf(stderr, "4 expected clamped auto 3-tier budget to pass pre-check: %s\n", after.error.c_str());
            return 43;
        }

        // Explicit --ram-gb must NOT be silently clamped.
        auto explicit_in = in;
        explicit_in.ram_limit_set = true;
        explicit_in.ram_limit = raw_budget;
        explicit_in.host_ram_budget = raw_budget;
        const size_t unchanged = clamp_auto_host_ram_budget(explicit_in, dev12, ram16);
        if (unchanged != raw_budget || check_memory_plan(explicit_in, dev12, ram16).ok) {
            std::fprintf(stderr, "4 explicit --ram-gb must not be auto-clamped\n");
            return 44;
        }
    }

    return 0;
}

int test_gguf_page_release_and_rss() {
    constexpr int kLayers = 8;
    constexpr size_t kLayerBytes = size_t(8) << 20;  // 8 MiB/layer -> 64 MiB total
    const fs::path tmp = fs::temp_directory_path() / "ik2_gguf_page_release_test.gguf";
    if (!write_synthetic_gguf(tmp, kLayers, kLayerBytes)) {
        std::fprintf(stderr, "failed to write synthetic GGUF fixture\n");
        return 20;
    }

    auto touch_layer = [](const strata::GgufFile& f, int l, uint64_t& checksum) {
        const auto* ti = f.find("blk." + std::to_string(l) + ".attn_q.weight");
        if (!ti) return false;
        const uint8_t* p = f.tensor_data(*ti);
        const size_t pg = strata::GgufFile::os_page_size();
        const uint8_t tag = static_cast<uint8_t>(0x31u + l);
        for (size_t i = 0; i < kLayerBytes; i += pg) {
            const uint8_t v = p[i];
            if (v != static_cast<uint8_t>(tag ^ (i & 0xFFu))) return false;
            checksum += v;
        }
        return true;
    };

    // Baseline ("before"): touch all layers without releasing GGUF pages.
    size_t rss_before_base = 0, rss_before_peak = 0;
    uint64_t sum_before = 0;
    {
        strata::GgufFile f(tmp.string());
        rss_before_base = ik2::tier::query_process_rss_bytes();
        rss_before_peak = rss_before_base;
        for (int l = 0; l < kLayers; ++l) {
            if (!touch_layer(f, l, sum_before)) {
                fs::remove(tmp);
                return 21;
            }
            rss_before_peak = std::max(rss_before_peak, ik2::tier::query_process_rss_bytes());
        }
    }

    // After: touch each layer and release its mapped pages immediately after upload.
    size_t rss_after_base = 0, rss_after_peak = 0, rss_after_end = 0;
    size_t total_released = 0;
    uint64_t sum_after = 0;
    {
        strata::GgufFile f(tmp.string());
        rss_after_base = ik2::tier::query_process_rss_bytes();
        rss_after_peak = rss_after_base;
        for (int l = 0; l < kLayers; ++l) {
            if (!touch_layer(f, l, sum_after)) {
                fs::remove(tmp);
                return 22;
            }
            // Measure true mid-load peak right before releasing this layer's pages.
            rss_after_peak = std::max(rss_after_peak, ik2::tier::query_process_rss_bytes());
            const auto* ti = f.find("blk." + std::to_string(l) + ".attn_q.weight");
            total_released += f.release_pages(f.data_start() + ti->offset, kLayerBytes);
        }
        rss_after_end = ik2::tier::query_process_rss_bytes();

        // Verify sentinel tensor (token_embd.weight) and previously released layer 0 are still readable & intact.
        const auto* sent = f.find("token_embd.weight");
        if (!sent || f.tensor_data(*sent)[0] != 0xA5u || f.tensor_data(*sent)[4095] != 0xA5u) {
            std::fprintf(stderr, "sentinel tensor corrupted after release_pages\n");
            fs::remove(tmp);
            return 23;
        }
        uint64_t re_sum = 0;
        if (!touch_layer(f, 0, re_sum) || re_sum == 0) {
            std::fprintf(stderr, "released layer 0 failed re-read integrity check\n");
            fs::remove(tmp);
            return 24;
        }
    }

    fs::remove(tmp);

    if (sum_before != sum_after) {
        std::fprintf(stderr, "checksum mismatch between baseline and page-release passes\n");
        return 25;
    }
    const size_t min_expected_release = (kLayers * kLayerBytes) - (kLayers * 2 * strata::GgufFile::os_page_size());
    if (total_released < min_expected_release) {
        std::fprintf(stderr, "release_pages released too few bytes: %zu < %zu\n", total_released, min_expected_release);
        return 26;
    }

#ifndef _WIN32
    const size_t delta_before = rss_before_peak > rss_before_base ? (rss_before_peak - rss_before_base) : 0;
    const size_t delta_after_peak = rss_after_peak > rss_after_base ? (rss_after_peak - rss_after_base) : 0;
    const size_t delta_after_end = rss_after_end > rss_after_base ? (rss_after_end - rss_after_base) : 0;
    std::printf("GGUF 64 MiB RSS delta: without release=%.1f MiB peak, with per-layer release=%.1f MiB peak / %.1f MiB end (advised %.1f MiB)\n",
                delta_before / 1048576.0, delta_after_peak / 1048576.0, delta_after_end / 1048576.0,
                total_released / 1048576.0);
    // Without release, all 64 MiB stay resident; with per-layer release, peak RSS delta must stay well under half.
    if (delta_before < (size_t(48) << 20)) {
        std::fprintf(stderr, "unexpected low baseline RSS delta (%.1f MiB)\n", delta_before / 1048576.0);
        return 27;
    }
    if (delta_after_peak >= (size_t(24) << 20) || delta_after_end >= (size_t(8) << 20)) {
        std::fprintf(stderr, "per-layer release did not keep RSS bounded: peak=%.1f MiB end=%.1f MiB\n",
                     delta_after_peak / 1048576.0, delta_after_end / 1048576.0);
        return 28;
    }
#else
    std::printf("GGUF 64 MiB page release passed on Windows (advised %.1f MiB)\n", total_released / 1048576.0);
#endif
    return 0;
}

}  // namespace

int main() {
    if (int rc = test_batch_reservations(); rc != 0) return rc;
    if (int rc = test_memory_plan_scenarios(); rc != 0) return rc;
    if (int rc = test_gguf_page_release_and_rss(); rc != 0) return rc;
    std::puts("memory pre-check planner and GGUF per-layer page release passed");
    return 0;
}
