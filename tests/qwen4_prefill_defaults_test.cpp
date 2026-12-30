#include "../src/qwen4/prefill_defaults.hpp"

using qwen4::elastic_kv_min_free_bytes;
using qwen4::elastic_pool_keep_free_bytes;
using qwen4::estimate_elastic_kv_ctx;
using qwen4::prefill_defaults;
using qwen4::prefill_plan;
using qwen4::prefill_window_rows;
using qwen4::pick_reserve_step;
using qwen4::prefill_borrow_bytes;
using qwen4::reserve_fits;
using qwen4::reserve_step;

constexpr auto resident = prefill_plan(1024, false, -1, true, true);
static_assert(resident.chunk == 2048 && resident.split);
static_assert(prefill_plan(1024, true, -1, true, true).chunk == 1024);
static_assert(!prefill_plan(1024, true, 1, true, true).split);
static_assert(prefill_plan(1024, false, 0, true, true).chunk == 1024);
static_assert(!prefill_plan(2048, true, 0, true, true).split);
static_assert(prefill_plan(1024, false, -1, true, false).chunk == 1024);
static_assert(!prefill_plan(2048, true, -1, true, false).split);
static_assert(prefill_plan(2048, true, 1, true, false).split);
static_assert(!prefill_plan(2048, true, 1, false, false).split);

static_assert(prefill_window_rows(2048, 2049, true) == 2048);
static_assert(prefill_window_rows(2048, 2048, true) == 2048);
static_assert(prefill_window_rows(2048, 2047, true) == 1024);
static_assert(prefill_window_rows(2048, 1025, true) == 1024);
static_assert(prefill_window_rows(2048, 1024, true) == 1024);
static_assert(prefill_window_rows(2048, 1, true) == 1);
static_assert(prefill_window_rows(2048, 2047, false) == 2047);
static_assert(prefill_window_rows(8192, 2047, true) == 2047);

static_assert(prefill_defaults(4719, 12282, true).chunk == 256);
static_assert(prefill_defaults(4799, 12282, true).reserve_mib == 640);
static_assert(prefill_defaults(4800, 12282, true).reserve_mib == 832);
static_assert(prefill_defaults(4931, 12282, true).window == 1024);
static_assert(prefill_defaults(6399, 12282, true).chunk == 256);
static_assert(prefill_defaults(6400, 12282, true).window == 8192);
static_assert(prefill_defaults(6400, 12282, true).reserve_mib == 640);
static_assert(prefill_defaults(0, 0, true).chunk == 1024);
static_assert(prefill_defaults(4719, 12282, false).chunk == 1024);
static_assert(prefill_defaults(70000, 80000, true).chunk == 2048);

// Windows WDDM defaults: 16 GB+ cards get 1024 MiB reserve; 12 GB cards keep 640/832 MiB.
static_assert(prefill_defaults(14500, 16311, true, true).reserve_mib == 1024);
static_assert(prefill_defaults(10800, 12282, true, true).reserve_mib == 640);
static_assert(prefill_defaults(5200, 12282, true, true).reserve_mib == 832);
static_assert(prefill_defaults(14500, 16311, true, false).reserve_mib == 640);

// Elastic headroom keeps full reserve on WDDM or explicit override, and preserves Linux caps otherwise.
static_assert(elastic_kv_min_free_bytes(640ULL << 20, false, false) == (256ULL << 20));
static_assert(elastic_kv_min_free_bytes(1024ULL << 20, true, false) == (1024ULL << 20));
static_assert(elastic_kv_min_free_bytes(640ULL << 20, true, false) == (640ULL << 20));
static_assert(elastic_kv_min_free_bytes(1280ULL << 20, false, true) == (1280ULL << 20));
static_assert(elastic_pool_keep_free_bytes(640ULL << 20, false, false) == (512ULL << 20));
static_assert(elastic_pool_keep_free_bytes(1024ULL << 20, true, false) == (1024ULL << 20));
static_assert(elastic_pool_keep_free_bytes(1280ULL << 20, false, true) == (1280ULL << 20));

// Low-VRAM reserve steps: prompt buffers shrink first, then headroom unless it must stay.
constexpr std::size_t MiB = std::size_t(1) << 20;
static_assert(reserve_step(0, 1024, 8192, 640 * MiB, false).chunk == 1024);
static_assert(reserve_step(0, 1024, 8192, 640 * MiB, false).headroom == 640 * MiB);
static_assert(reserve_step(1, 1024, 8192, 640 * MiB, false).chunk == 256);
static_assert(reserve_step(1, 1024, 8192, 640 * MiB, false).window == 1024);
static_assert(reserve_step(1, 1024, 8192, 640 * MiB, false).headroom == 640 * MiB);
static_assert(reserve_step(1, 128, 0, 640 * MiB, false).chunk == 128);
static_assert(reserve_step(1, 128, 0, 640 * MiB, false).window == 0);
static_assert(reserve_step(2, 1024, 8192, 640 * MiB, false).headroom == 256 * MiB);
static_assert(reserve_step(2, 1024, 8192, 128 * MiB, false).headroom == 128 * MiB);
static_assert(reserve_step(2, 1024, 8192, 1024 * MiB, true).headroom == 1024 * MiB);
static_assert(reserve_step(2, 1024, 8192, 1024 * MiB, true).chunk == 256);

static_assert(prefill_borrow_bytes(1024, 256 * MiB, 640 * MiB, true) == 606 * MiB);
static_assert(prefill_borrow_bytes(1024, 256 * MiB, 2048 * MiB, true) == 0);
static_assert(prefill_borrow_bytes(1024, 256 * MiB, 640 * MiB, false) == 0);

// ISTA GSQ-RCO IQ3_XXS with its preset (Q8 KV, MTP, prefix reuse) and elastic VMM. From the GGUF: 1858 MiB of
// dense weights without token_embd, and 432 MiB for the largest layer of experts in the cache, which is the MTP
// block's. The reserve is 47 MiB KV floor, 60 recurrent state, 198 draft head state, 152 prefix checkpoints,
// 180 + 260 KiB per chunk token of scratch, and the headroom.
constexpr std::size_t ista_fixed = (47 + 60 + 198 + 152 + 180) * MiB;
constexpr std::size_t ista_reserve[] = {
    ista_fixed + 1024 * (260 << 10) + 640 * MiB,
    ista_fixed + 256 * (260 << 10) + 640 * MiB,
    ista_fixed + 256 * (260 << 10) + 256 * MiB,
};
constexpr std::size_t ista_weights = (1858 + 432) * MiB;
constexpr std::size_t ista_need[] = {
    ista_weights + prefill_borrow_bytes(1024, 256 * MiB, 640 * MiB, true),
    ista_weights + prefill_borrow_bytes(256, 32 * MiB, 640 * MiB, true),
    ista_weights + prefill_borrow_bytes(256, 32 * MiB, 256 * MiB, true),
};
// Free VRAM as the engine saw it in the T4 runs, about 115 MiB under what nvidia-smi showed before the launch.
static_assert(pick_reserve_step(7685 * MiB, ista_reserve, ista_need, 3) == 0);   // idle 8 GB card
static_assert(pick_reserve_step(4500 * MiB, ista_reserve, ista_need, 3) == 0);
static_assert(pick_reserve_step(4285 * MiB, ista_reserve, ista_need, 3) == 1);   // main ran out of memory at 20K tokens
static_assert(pick_reserve_step(3985 * MiB, ista_reserve, ista_need, 3) == 1);   // main ran out of memory at 7K tokens
static_assert(pick_reserve_step(3785 * MiB, ista_reserve, ista_need, 3) == 2);   // read 20K tokens with 20 MiB to spare
static_assert(!reserve_fits(3785 * MiB, ista_reserve[2], ista_need[2]));
static_assert(pick_reserve_step(3585 * MiB, ista_reserve, ista_need, 3) == 2);   // loads, 7K tokens ran out of memory
static_assert(pick_reserve_step(1885 * MiB, ista_reserve, ista_need, 3) == 2);   // nothing fits: smallest reserve
static_assert(reserve_fits(3800 * MiB, ista_reserve[1], ista_need[1]));

// Unsloth UD-Q4_K_M: 2481 MiB dense without token_embd, 562 MiB for the largest layer of experts.
constexpr std::size_t q4_weights = (2481 + 562) * MiB;
constexpr std::size_t q4_need[] = {
    q4_weights + prefill_borrow_bytes(1024, 256 * MiB, 640 * MiB, true),
    q4_weights + prefill_borrow_bytes(256, 32 * MiB, 640 * MiB, true),
    q4_weights + prefill_borrow_bytes(256, 32 * MiB, 256 * MiB, true),
};
static_assert(pick_reserve_step(7685 * MiB, ista_reserve, q4_need, 3) == 0);
static_assert(pick_reserve_step(5000 * MiB, ista_reserve, q4_need, 3) == 1);
static_assert(pick_reserve_step(4400 * MiB, ista_reserve, q4_need, 3) == 2);

// Elastic populated-KV headroom estimate: 12 KiB/token above the 4K floor.
constexpr auto linear_short_bytes = [](int ctx) -> std::size_t {
    return ctx > 4096 ? std::size_t(ctx - 4096) * 12288 : 0;
};
static_assert(estimate_elastic_kv_ctx(4096, 262144, 512 * MiB, 1024 * MiB, 768 * MiB, linear_short_bytes) == 69632);
static_assert(estimate_elastic_kv_ctx(4096, 262144, 1024 * MiB, 3072 * MiB, 768 * MiB, linear_short_bytes) == 262144);
static_assert(estimate_elastic_kv_ctx(4096, 262144, 256 * MiB, 128 * MiB, 768 * MiB, linear_short_bytes) == 4096);
static_assert(estimate_elastic_kv_ctx(4096, 4096, 0, 0, 768 * MiB, linear_short_bytes) == 4096);

int main() {}
