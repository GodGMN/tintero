#pragma once

#include <stdexcept>
#include <string_view>

namespace nemo {

enum class OverlapMode { off, on, adaptive };

inline OverlapMode parse_overlap(std::string_view value) {
    if (value == "0") return OverlapMode::off;
    if (value == "1") return OverlapMode::on;
    if (value == "auto") return OverlapMode::adaptive;
    throw std::invalid_argument("NEMO_MTP_OVERLAP must be 0, 1 or auto");
}

// Request-local, deterministic feedback. Never use timing or carry decisions
// across a restored prompt. Only controls whether to ask for a second reply.
class MtpOverlap {
    static constexpr int miss_limit = 6;
    static constexpr int recovery_hits = 2;

    OverlapMode mode;
    bool active = true;
    bool productive = false;
    int streak = 0;

public:
    explicit MtpOverlap(OverlapMode mode) : mode(mode) {}

    bool launch(int visible, int remaining, int depth) const {
        if (mode != OverlapMode::adaptive) return mode == OverlapMode::on;
        // Beyond the last HIP graph range, avoid starting a new probe
        // without room for two feedback cycles of full-sized windows.
        // Keep a productive chain running even across the boundary.
        constexpr int probe_windows = 2 * (miss_limit + recovery_hits);
        return active && (visible <= 4096 || productive || remaining >= probe_windows * (depth + 1));
    }

    void observe(bool launched, bool reusable, bool accepted_all) {
        if (mode != OverlapMode::adaptive) return;
        if (active) {
            // At depths two and three a reused window cannot launch its
            // own lookahead. It is not a failed prediction.
            if (!launched) return;
            if (reusable) productive = true;
            streak = reusable ? 0 : streak + 1;
            if (streak >= miss_limit) {
                active = false;
                productive = false;
                streak = 0;
            }
        } else {
            // Serial verification still supplies a signal for re-entry.
            streak = accepted_all ? streak + 1 : 0;
            if (streak >= recovery_hits) {
                active = true;
                streak = 0;
            }
        }
    }
};

} // namespace nemo
