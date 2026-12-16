#include "../src/qwen4/prefill_defaults.hpp"

using qwen4::elastic_kv_min_free_bytes;
using qwen4::elastic_pool_keep_free_bytes;
using qwen4::prefill_defaults;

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

int main() {}
