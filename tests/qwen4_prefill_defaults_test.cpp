#include "../src/qwen4/prefill_defaults.hpp"

using qwen4::elastic_kv_min_free_bytes;
using qwen4::elastic_pool_keep_free_bytes;
using qwen4::prefill_defaults;
using qwen4::prefill_plan;
using qwen4::prefill_window_rows;
using qwen4::pick_reserve_step;
using qwen4::prefill_borrow_bytes;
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

// Low-VRAM reserve steps: prompt buffers shrink first, then headroom. An explicit reserve stays.
constexpr std::size_t MiB = std::size_t(1) << 20;
static_assert(reserve_step(0, 1024, 8192, 640 * MiB, false).chunk == 1024);
static_assert(reserve_step(0, 1024, 8192, 640 * MiB, false).headroom == 640 * MiB);
static_assert(reserve_step(1, 1024, 8192, 640 * MiB, false).chunk == 256);
static_assert(reserve_step(1, 1024, 8192, 640 * MiB, false).window == 1024);
static_assert(reserve_step(1, 1024, 8192, 640 * MiB, false).headroom == 640 * MiB);
static_assert(reserve_step(1, 128, 0, 640 * MiB, false).chunk == 128);
static_assert(reserve_step(1, 128, 0, 640 * MiB, false).window == 0);
static_assert(reserve_step(2, 1024, 8192, 640 * MiB, false).headroom == 384 * MiB);
static_assert(reserve_step(3, 1024, 8192, 640 * MiB, false).headroom == 256 * MiB);
static_assert(reserve_step(3, 1024, 8192, 128 * MiB, false).headroom == 128 * MiB);
static_assert(reserve_step(3, 1024, 8192, 1024 * MiB, true).headroom == 1024 * MiB);
static_assert(reserve_step(3, 1024, 8192, 1024 * MiB, true).chunk == 256);

static_assert(prefill_borrow_bytes(1024, 256 * MiB, true) == 916 * MiB);
static_assert(prefill_borrow_bytes(1024, 256 * MiB, false) == 0);

// ISTA GSQ-RCO IQ3_XXS with its preset (Q8 KV, MTP, prefix reuse) and elastic VMM. From the GGUF: 1858 MiB of
// dense weights without token_embd, and 330 MiB for the largest layer of experts. The reserve is 47 MiB KV floor,
// 60 recurrent state, 198 draft head state, 152 prefix checkpoints, 180 + 260 KiB per chunk token of scratch,
// and the headroom.
constexpr std::size_t ista_fixed = (47 + 60 + 198 + 152 + 180) * MiB;
constexpr std::size_t ista_reserve[] = {
    ista_fixed + 1024 * (260 << 10) + 640 * MiB,
    ista_fixed + 256 * (260 << 10) + 640 * MiB,
    ista_fixed + 256 * (260 << 10) + 384 * MiB,
    ista_fixed + 256 * (260 << 10) + 256 * MiB,
};
constexpr std::size_t ista_weights = (1858 + 330) * MiB;
constexpr std::size_t ista_need[] = {
    ista_weights + prefill_borrow_bytes(1024, 256 * MiB, true),
    ista_weights + prefill_borrow_bytes(256, 32 * MiB, true),
    ista_weights + prefill_borrow_bytes(256, 32 * MiB, true),
    ista_weights + prefill_borrow_bytes(256, 32 * MiB, true),
};
static_assert(pick_reserve_step(7800 * MiB, ista_reserve, ista_need, 4) == 0);   // idle 8 GB card
static_assert(pick_reserve_step(4700 * MiB, ista_reserve, ista_need, 4) == 0);
static_assert(pick_reserve_step(4400 * MiB, ista_reserve, ista_need, 4) == 1);
static_assert(pick_reserve_step(3900 * MiB, ista_reserve, ista_need, 4) == 2);
static_assert(pick_reserve_step(3700 * MiB, ista_reserve, ista_need, 4) == 3);
static_assert(pick_reserve_step(2000 * MiB, ista_reserve, ista_need, 4) == 3);   // nothing fits: smallest reserve
static_assert(pick_reserve_step(100 * MiB, ista_reserve, ista_need, 4) == 3);

// Unsloth UD-Q4_K_M: 2481 MiB dense without token_embd, 562 MiB for the largest layer of experts.
constexpr std::size_t q4_weights = (2481 + 562) * MiB;
constexpr std::size_t q4_need[] = {
    q4_weights + prefill_borrow_bytes(1024, 256 * MiB, true),
    q4_weights + prefill_borrow_bytes(256, 32 * MiB, true),
    q4_weights + prefill_borrow_bytes(256, 32 * MiB, true),
    q4_weights + prefill_borrow_bytes(256, 32 * MiB, true),
};
static_assert(pick_reserve_step(7800 * MiB, ista_reserve, q4_need, 4) == 0);
static_assert(pick_reserve_step(5200 * MiB, ista_reserve, q4_need, 4) == 1);
static_assert(pick_reserve_step(4500 * MiB, ista_reserve, q4_need, 4) == 3);

int main() {}
