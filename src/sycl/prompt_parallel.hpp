#pragma once

#include <cstddef>
#ifdef TINTERO_SYCL_TBB
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#endif

namespace tintero::intel {

#ifdef TINTERO_SYCL_TBB
// Leave CPU capacity for the driver and other work during GPU prefill.
inline oneapi::tbb::task_arena& prompt_arena() {
    static oneapi::tbb::task_arena arena(6);
    return arena;
}
#endif

// Only parallelize independent tokens. Reductions within a token stay ordered.
template<class F>
void for_prompt_tokens(size_t count, const F& fn) {
#ifdef TINTERO_SYCL_TBB
    prompt_arena().execute([&] { oneapi::tbb::parallel_for(size_t(0), count, fn); });
#else
    for (size_t t = 0; t < count; ++t) fn(t);
#endif
}

} // namespace tintero::intel
