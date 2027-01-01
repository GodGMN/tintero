#pragma once

#include <string_view>

namespace qwen4 {

// Larger MTP groups have diverged from serial despite overlap and draft
// coverage. Keep their verification on the per-slot exact path.
constexpr int kMaxFastMtpSlots = 2;

constexpr bool resident_mtp_graph_requested(std::string_view arch, int slots, int graph_setting) {
    return graph_setting == 1 && slots == 1 && arch.substr(0, arch.find(':')) == "gfx1151";
}

constexpr bool strict_draft_verification(bool has_mtp, int requested_slots, const char* setting) {
    if (has_mtp && requested_slots > kMaxFastMtpSlots) return true;
    const std::string_view value = setting ? setting : "";
    if (value.empty()) return has_mtp;  // Preserve the prior DFlash2 default.
    return value != "0";
}

// Grouped gfx1201 verification has its own kernels, checked against serial fast
// verification at two to four slots, so the limit above does not cover it.
constexpr int kMaxGroupedMtpSlots = 4;

// Why an explicit TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1 cannot take effect, or null
// if it can. `unsupported` is what the GPU, the model or the build lacks, if anything.
constexpr const char* grouped_verification_blocker(bool has_mtp, int active_slots, const char* setting,
                                                   const char* unsupported) {
    const std::string_view value = setting ? setting : "";
    if (!has_mtp) return "no MTP head is active";
    if (!value.empty() && value != "0") return "TINTERO_QWEN4_VERIFY_DECODE_MATH asks for exact verification";
    if (active_slots < 2 || active_slots > kMaxGroupedMtpSlots) return "it needs two to four active slots";
    return unsupported;
}

// A round the grouped kernels cannot take (penalties, a wide draft) must not fall
// back to a fast group larger than the limit above.
constexpr bool split_fast_group(bool has_mtp, int rows, bool grouped_kernels) {
    return has_mtp && !grouped_kernels && rows > kMaxFastMtpSlots;
}

} // namespace qwen4
