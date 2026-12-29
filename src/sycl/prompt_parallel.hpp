#pragma once

#include <cstddef>
#include <memory>
#ifdef TINTERO_SYCL_TBB
#include <iostream>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#endif

namespace tintero::intel {

#ifdef TINTERO_SYCL_TBB
// TBB RML worker threads unload their allocator library concurrently with the
// GPU driver's dlclose at process exit. Join them explicitly from main by
// terminating the arena and finalizing the task scheduler handle before return.
class PromptTasks {
    std::unique_ptr<oneapi::tbb::task_arena> arena_;
    oneapi::tbb::task_scheduler_handle handle_;
    bool closed_ = false;
public:
    PromptTasks() : handle_(oneapi::tbb::attach{}) {}
    ~PromptTasks() { shutdown(); }

    oneapi::tbb::task_arena& arena() {
        if (!arena_) arena_ = std::make_unique<oneapi::tbb::task_arena>(6);
        return *arena_;
    }

    void shutdown() {
        if (closed_) return;
        closed_ = true;
        if (arena_) {
            arena_->terminate();
            arena_.reset();
        }
        if (handle_ && !oneapi::tbb::finalize(handle_, std::nothrow))
            std::cerr << "SYCL prompt TBB finalize failed\n";
    }
};

inline bool& prompt_tasks_used() {
    static bool used = false;
    return used;
}

inline PromptTasks& prompt_tasks() {
    prompt_tasks_used() = true;
    static PromptTasks tasks;
    return tasks;
}

inline void shutdown_prompt_parallel() {
    if (prompt_tasks_used()) prompt_tasks().shutdown();
}
#endif

// Only parallelize independent tokens. Reductions within a token stay ordered.
template<class F>
void for_prompt_tokens(size_t count, const F& fn) {
#ifdef TINTERO_SYCL_TBB
    auto& tasks = prompt_tasks();
    tasks.arena().execute([&] { oneapi::tbb::parallel_for(size_t(0), count, fn); });
#else
    for (size_t t = 0; t < count; ++t) fn(t);
#endif
}

} // namespace tintero::intel
