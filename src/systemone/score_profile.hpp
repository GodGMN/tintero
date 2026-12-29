#pragma once

// Host-side System One SCORE profiling, disabled unless TINTERO_SCORE_PROFILE=1.
//
// Everything here is a no-op when the environment variable is unset: no device
// sync, no timers, no output.  When enabled, phases emit `SPROF ...` lines on
// stderr only (stdout wire protocol stays byte-identical), and optional ROCTx
// ranges are guarded by TINTERO_HAVE_ROCTX.

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#if defined(TINTERO_HAVE_ROCTX)
#include <roctracer/roctx.h>
#endif

namespace systemone::profile {

inline bool enabled() {
    static const bool value = [] {
        const char* v = std::getenv("TINTERO_SCORE_PROFILE");
        return v && v[0] != '\0' && std::string_view(v) != "0";
    }();
    return value;
}

inline double now_us() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count();
}

inline uint64_t next_request_id() {
    static std::atomic<uint64_t> next{0};
    return next.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline uint64_t& current_request_id() {
    thread_local uint64_t id = 0;
    return id;
}

inline void log_line(const char* format, ...) {
    if (!enabled()) return;
    std::fprintf(stderr, "SPROF ");
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::fflush(stderr);
}

class Range {
public:
    explicit Range(const char* name) : active_(enabled()) {
#if defined(TINTERO_HAVE_ROCTX)
        if (active_) roctxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~Range() {
#if defined(TINTERO_HAVE_ROCTX)
        if (active_) roctxRangePop();
#endif
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;

private:
    bool active_;
};

} // namespace systemone::profile
