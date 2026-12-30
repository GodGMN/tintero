#include "../src/qwen4/prefix_windows.hpp"

#include <stdexcept>

static void test_tail_edits() {
    qwen4::PrefixWindows windows;
    int copies = 0;
    const auto download = [&](size_t position) {
        ++copies;
        return std::vector<uint8_t>{static_cast<uint8_t>(position / 1024)};
    };
    using qwen4::backup_prefix_boundary;
    using qwen4::trim_prefix_windows;
    const auto cross = [&](size_t previous, size_t reused, size_t total, size_t shared, size_t next) {
        const size_t boundary = (total - 1) / 1024 * 1024;
        backup_prefix_boundary(windows, previous, reused, boundary, download);
        trim_prefix_windows(windows, shared, next);
        if (shared >= boundary || windows.size() != 1 || windows.begin()->first != previous ||
            windows.begin()->second.at(0) != previous / 1024)
            throw std::runtime_error("lost previous checkpoint after a tail edit");
    };
    backup_prefix_boundary(windows, 0, 0, 10240, download);
    backup_prefix_boundary(windows, 10240, 10240, 10240, download);
    cross(10240, 10240, 11280, 11160, 11562);
    // Keep the backup after a rollback, then rotate it when a later turn advances.
    backup_prefix_boundary(windows, 11264, 10240, 12288, download);
    if (copies != 1 || !windows.contains(10240)) throw std::runtime_error("copied invalid checkpoint");
    cross(21504, 22229, 22570, 22450, 22918);
    backup_prefix_boundary(windows, 22528, 24000, 23552, download);
    trim_prefix_windows(windows, 21504, 21505);
    if (copies != 2 || !windows.contains(21504)) throw std::runtime_error("lost shared checkpoint");
    trim_prefix_windows(windows, 21504, 21504);
    if (!windows.empty()) throw std::runtime_error("checkpoint at the cut has no logits");
    backup_prefix_boundary(windows, 21504, 21504, 22528, download);
    trim_prefix_windows(windows, 21503, 22918);
    if (!windows.empty()) throw std::runtime_error("reused a modified prefix");
    backup_prefix_boundary(windows, 21504, 21504, 22528,
                           [](size_t) -> std::vector<uint8_t> { throw std::bad_alloc(); });
    if (!windows.empty()) throw std::runtime_error("incomplete backup");

    // Multi-chunk continuation (e.g. server-side thinking-budget close): backup preserves
    // the pre-continuation boundary even when the continuation crosses several chunks.
    windows.clear();
    copies = 0;
    backup_prefix_boundary(windows, 19456, 20479, 20480, download);
    trim_prefix_windows(windows, 20479, 20479);
    if (copies != 1 || !windows.contains(19456)) throw std::runtime_error("lost backup after short continuation");
    windows.clear();
    copies = 0;
    backup_prefix_boundary(windows, 20480, 21500, 24576, download);
    trim_prefix_windows(windows, 21500, 21500);
    if (copies != 1 || !windows.contains(20480)) throw std::runtime_error("lost backup after multi-chunk continuation");
}

static void test_live_turn_checkpoint() {
    using qwen4::backup_prefix_boundary;
    using qwen4::live_turn_checkpoint;
    using qwen4::trim_prefix_windows;

    static_assert(live_turn_checkpoint(1024, 1660, 1024) == 0);
    static_assert(live_turn_checkpoint(1024, 2048, 2048) == 0);
    static_assert(live_turn_checkpoint(1024, 2160, 2048) == 2160);
    static_assert(live_turn_checkpoint(0, 1100, 1024) == 1100);
    static_assert(live_turn_checkpoint(2160, 2310, 2048) == 0);
    static_assert(live_turn_checkpoint(2160, 2310, 3072) == 0);
    static_assert(live_turn_checkpoint(2160, 3150, 3072) == 3150);
    static_assert(live_turn_checkpoint(0, 500, 0) == 0);

    // Reproduce a multi-turn append conversation that crosses 2048 during decode:
    // Turn 1: 1350 -> boundary 1024; Turn 4 resumes at 2160 -> refreshes checkpoint to 2160
    // and backs up 1024 in host windows before overwriting the device slot.
    qwen4::PrefixWindows windows;
    int copies = 0;
    const auto download = [&](size_t position) {
        ++copies;
        return std::vector<uint8_t>{static_cast<uint8_t>(position / 1024)};
    };
    size_t saved_boundary = 1024;
    const size_t reused_t4 = 2160;
    const size_t boundary_t4 = (2194 - 1) / 1024 * 1024;
    const size_t live_t4 = live_turn_checkpoint(saved_boundary, reused_t4, boundary_t4);
    if (live_t4 != 2160) throw std::runtime_error("expected live checkpoint at 2160");
    backup_prefix_boundary(windows, saved_boundary, reused_t4, live_t4, download);
    saved_boundary = live_t4;
    if (copies != 1 || windows.size() != 1 || !windows.contains(1024))
        throw std::runtime_error("failed to back up prior boundary before live checkpoint");

    // Turn 5 breaks live resume at shared=2170 (<2194) and restores from saved_boundary=2160
    // while keeping the 1024 host backup intact.
    trim_prefix_windows(windows, 2170, 2344);
    const size_t boundary_t5 = (2344 - 1) / 1024 * 1024;
    backup_prefix_boundary(windows, saved_boundary, 2160, boundary_t5, download);
    if (saved_boundary != 2160 || copies != 1 || !windows.contains(1024))
        throw std::runtime_error("unaligned live boundary clobbered backup on rollback");

    // Turn 6 edits before 2160 (shared=2100): falls back to the 1024 host backup.
    trim_prefix_windows(windows, 2100, 2200);
    if (windows.size() != 1 || !windows.contains(1024))
        throw std::runtime_error("lost 1024 host backup on earlier edit");
}

int main() {
    test_tail_edits();
    test_live_turn_checkpoint();
    using qwen4::can_resume_prompt_end;
    static_assert(can_resume_prompt_end(1024, 1024, 4096, 1024, 128));
    static_assert(can_resume_prompt_end(896, 896, 1023, 1024, 128));
    static_assert(!can_resume_prompt_end(896, 896, 1024, 1024, 128));
    static_assert(!can_resume_prompt_end(897, 897, 1023, 1024, 128));
    static_assert(!can_resume_prompt_end(896, 896, 1023, 1024, 1024));
    static_assert(!can_resume_prompt_end(10, 10, 12, 0, 1));
    static_assert(!can_resume_prompt_end(10, 10, 12, 64, 0));
    static_assert(!can_resume_prompt_end(128, 129, 131, 1024, 128));
    static_assert(!can_resume_prompt_end(128, 128, 128, 1024, 128));
    static_assert(!can_resume_prompt_end(0, 0, 10, 1024, 128));
    using qwen4::next_aligned_span;
    using qwen4::next_prefix_span;
    static_assert(next_prefix_span(0, 4096, 3072, 2048) == 2048);
    static_assert(next_prefix_span(2048, 4096, 3072, 2048) == 1024);
    static_assert(next_prefix_span(3072, 4096, 3072, 2048) == 1024);
    static_assert(next_prefix_span(3072, 8192, 7168, 2048) == 1024);
    static_assert(next_prefix_span(4096, 8192, 7168, 2048) == 2048);
    static_assert(next_prefix_span(4096, 5123, 5120, 2048) == 1024);
    static_assert(next_prefix_span(5120, 5123, 5120, 2048) == 3);
    static_assert(next_prefix_span(0, 1024, 0, 2048) == 1024);
    // Every possible restored boundary must reach the checkpoint exactly,
    // even if the previous prompt stopped halfway through a compute block.
    for (size_t total = 1; total <= 16384; ++total) {
        const size_t checkpoint = (total - 1) / 1024 * 1024;
        for (size_t start = 0; start < total; start += 1024) {
            for (size_t off = start; off < total;) {
                const size_t rows = next_prefix_span(off, total, checkpoint, 2048);
                if (!rows || rows > 2048 || off + rows > total ||
                    (off < checkpoint && off + rows > checkpoint) ||
                    (rows == 2048 && off % 2048) || (off + rows < total && rows % 1024))
                    throw std::runtime_error("invalid adaptive prefill span");
                off += rows;
            }
        }
    }
    static_assert(next_aligned_span(13001, 13033, 1024, 8192) == 32);
    static_assert(next_aligned_span(13288, 13320, 1024, 8192) == 24);
    static_assert(next_aligned_span(13312, 13320, 1024, 8192) == 8);
    static_assert(next_aligned_span(13001, 18001, 1024, 8192) == 311);
    static_assert(next_aligned_span(13312, 18001, 1024, 8192) == 4689);
    static_assert(next_aligned_span(13312, 25000, 1024, 8192) == 8192);
    static_assert(next_aligned_span(13001, 13312, 1024, 8192) == 311);
    using qwen4::prefix_window_plan;
    using Rows = std::vector<size_t>;
    using qwen4::prefix_edit_point;
    if (prefix_edit_point({}, 3, 3999, 1024, 0, 7168) != 3072 ||
        prefix_edit_point({8192, 16384}, 3, 11920, 1024, 8192, 22528) != 11264 ||
        prefix_edit_point({8192, 16384}, 2, 11920, 1024, 8192, 22528) ||
        prefix_edit_point({8192}, 3, 8193, 1024, 0, 15360) ||
        prefix_edit_point({}, 3, 3999, 1024, 3072, 7168) ||
        prefix_edit_point({}, 3, 7424, 1024, 0, 7168) ||
        prefix_edit_point({}, 0, 3999, 1024, 0, 7168))
        throw std::runtime_error("invalid edit checkpoint");
    Rows rows;
    for (size_t i = 1; i <= 15; ++i) rows.push_back(8192 * i);
    if (prefix_window_plan(rows, 3, true) != Rows{57344, 114688, 122880} ||
        prefix_window_plan(rows, 4, true) != Rows{57344, 90112, 114688, 122880} ||
        prefix_window_plan({40, 120, 160, 280, 320}, 3, true) != Rows{160, 280, 320})
        throw std::runtime_error("unexpected checkpoint positions");

    if (prefix_window_plan({0}, 3, true) != Rows{0} ||
        prefix_window_plan(rows, 3, true, rows.back()) != Rows{57344, 90112, 114688} ||
        prefix_window_plan({32, 64}, 3, true, 64) != Rows{32} ||
        prefix_window_plan(rows, 3, true, 114688) != prefix_window_plan(rows, 3, true))
        throw std::runtime_error("device checkpoint overlap");

    rows.clear();
    for (size_t n = 0; n <= 80; ++n) {
        for (size_t k = 0; k <= 16; ++k) {
            const size_t count = std::min(n, k);
            const auto tail = prefix_window_plan(rows, k, false);
            const auto spread = prefix_window_plan(rows, k, true);
            const size_t device = rows.empty() ? 0 : rows.back();
            auto host = prefix_window_plan(rows, k, true, device);
            if (host.size() > k || prefix_window_plan(rows, k, false, device) != tail)
                throw std::runtime_error("host window budget");
            if (k >= 3 && device) {
                if (std::binary_search(host.begin(), host.end(), device))
                    throw std::runtime_error("duplicate device checkpoint");
                host.push_back(device);
                if (host != prefix_window_plan(rows, k + 1, true) ||
                    !std::includes(host.begin(), host.end(), spread.begin(), spread.end()))
                    throw std::runtime_error("lost a checkpoint");
            } else if (host != spread) {
                throw std::runtime_error("short tail changed");
            }
            if (tail != Rows(rows.end() - count, rows.end()) || spread.size() != count ||
                !std::includes(rows.begin(), rows.end(), spread.begin(), spread.end()) ||
                !std::equal(tail.rbegin(), tail.rbegin() + std::min<size_t>(2, count), spread.rbegin()))
                throw std::runtime_error("invalid prefix plan");
        }
        rows.push_back((n + 1) * (n + 1));
    }
}
