#pragma once

#include <stdexcept>
#include <string_view>

namespace nemo {

enum class OverlapMode { off, on, adaptive };
enum class DraftPolicy { always, adaptive };

inline DraftPolicy parse_draft_policy(std::string_view value) {
    if (value == "always") return DraftPolicy::always;
    if (value == "auto") return DraftPolicy::adaptive;
    throw std::invalid_argument("NEMO_MTP_POLICY must be always or auto");
}

// Decide only at a window boundary. Every submitted draft costs verification,
// including the discarded suffix after a rejection. Lookahead guesses that
// never reached the target do not enter the acceptance rate.
class MtpSelection {
    static constexpr int probe_windows = 8;
    DraftPolicy policy;
    int windows = 0, hits = 0, offered = 0;
    int cooldown = 0, next_pause = 32;
    bool probing = true, weak = false;

public:
    enum class Action { draft, retain_state, target };
    int pauses = 0, skipped = 0, retries = 0;

    explicit MtpSelection(DraftPolicy policy) : policy(policy) {}

    Action next(int remaining) {
        if (!cooldown) {
            if (probing && !windows && pauses) ++retries;
            return Action::draft;
        }
        ++skipped;
        // Avoid collecting states when the budget cannot fit another probe.
        if (remaining < cooldown + probe_windows + 1) return Action::target;
        --cooldown;
        return Action::retain_state;
    }

    bool observe(int accepted, int proposed, int visible) {
        if (policy == DraftPolicy::always) return false;
        hits += accepted;
        offered += proposed;
        ++windows;
        // Use a short probe, then longer samples to avoid oscillation on
        // isolated misses. Long sparse contexts cost more on the B50.
        if (windows < (probing ? probe_windows : 16) && !(probing && windows == 4 && !hits)) return false;
        const int threshold = visible > 16384 ? 5 : 4;
        // After a successful probe tolerate one marginal sample. A collapse
        // below 3/8 still stops drafting at the first sample boundary.
        const bool low = hits*8 < threshold*offered;
        const bool pause = low && (probing || weak || hits*8 < 3*offered);
        weak = low && !pause;
        windows = hits = offered = 0;
        probing = pause;
        if (pause) {
            ++pauses;
            cooldown = next_pause;
            // Even with two unreported four-row windows the next update
            // fits in the worker's 512-row ingest buffer.
            if (next_pause < 128) next_pause *= 2;
        } else {
            next_pause = 32;
        }
        return pause;
    }
};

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
        // Beyond 4 Ki positions, avoid starting a new probe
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
