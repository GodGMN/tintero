#pragma once

#include <string_view>

namespace qwen4 {

// Larger MTP groups have diverged from serial despite overlap and draft
// coverage. Keep their verification on the per-slot exact path.
constexpr int kMaxFastMtpSlots = 2;

constexpr bool strict_draft_verification(bool has_mtp, int requested_slots, const char* setting) {
    if (has_mtp && requested_slots > kMaxFastMtpSlots) return true;
    const std::string_view value = setting ? setting : "";
    if (value.empty()) return has_mtp;  // Preserve the prior DFlash2 default.
    return value != "0";
}

} // namespace qwen4
