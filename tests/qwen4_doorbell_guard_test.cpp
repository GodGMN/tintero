// The doorbell stall guard without a GPU: a thread stands in for the spinning kernel.
#include "../src/qwen4/doorbell_guard.hpp"
#include "../src/qwen4/prefill_defaults.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr uint32_t kRelease = 0xFFFFFFFFu;

// Spins like moe_wait_miss_doorbell_kernel: until the host answers the round or releases it.
uint32_t wait_like_kernel(const std::atomic<uint32_t>& host_done, uint32_t round) {
    uint32_t seen = 0;
    do {
        seen = host_done.load(std::memory_order_acquire);
        std::this_thread::yield();
    } while (seen != round && seen != kRelease);
    return seen;
}

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

void test_watch_releases_a_stuck_round() {
    std::atomic<uint32_t> host_done{0};
    std::atomic<int> first_trips{0}, reminders{0};
    qwen4::DoorbellWatch watch;
    watch.start(80, [&](long long, bool first) {
        if (first) {
            host_done.store(kRelease, std::memory_order_release);
            ++first_trips;
        } else {
            ++reminders;
        }
    }, /*poll_ms=*/5, /*remind_ms=*/40);

    watch.arm();
    watch.touch(qwen4::DoorbellPhase::UploadWait, 7);
    std::atomic<uint32_t> seen{0};
    std::thread kernel([&] { seen = wait_like_kernel(host_done, 42); });
    // The host never answers: only the watch can end the kernel's wait.
    kernel.join();
    check(seen == kRelease, "the stuck kernel left on the release value");
    check(watch.tripped(), "the round is marked as tripped");
    check(first_trips == 1, "one first trip");
    check(watch.phase() == qwen4::DoorbellPhase::UploadWait && watch.layer() == 7, "the report names phase and layer");
    sleep_ms(150);
    check(reminders >= 1, "reminders follow while the round stays armed");
    watch.disarm();
    const int before = reminders;
    sleep_ms(120);
    check(reminders == before, "no calls after disarm");

    // The next round starts clean.
    watch.arm();
    check(!watch.tripped(), "arming clears the trip");
    watch.disarm();
    check(first_trips == 1, "still one first trip");
}

void test_watch_leaves_a_moving_round_alone() {
    std::atomic<int> trips{0};
    qwen4::DoorbellWatch watch;
    watch.start(80, [&](long long, bool) { ++trips; }, 5, 40);
    watch.arm();
    for (int i = 0; i < 30; ++i) {
        sleep_ms(10);
        watch.touch(qwen4::DoorbellPhase::WaitGpu, i);
    }
    watch.disarm();
    check(trips == 0 && !watch.tripped(), "a round that keeps moving is not released");
    // A disarmed watch ignores how old the last progress is.
    sleep_ms(200);
    check(trips == 0, "an idle engine is not a stall");
}

void test_stall_policy() {
    qwen4::DoorbellStallPolicy p;
    check(p.usable(0.0), "usable before any stall");
    p.note_stall(100.0);
    check(!p.usable(100.0) && !p.usable(159.0), "rests after a stall");
    check(p.usable(160.0), "usable again after the rest");
    p.note_stall(1000.0);
    check(!p.off(), "two stalls do not turn it off");
    p.note_stall(2000.0);
    check(!p.off(), "three stalls spread over time do not turn it off");
    check(p.usable(2060.0), "still usable after spread stalls");
    p.note_stall(2100.0);
    p.note_stall(2200.0);
    check(p.off(), "three stalls within ten minutes turn it off");
    check(!p.usable(1e9), "off stays off");
    check(p.stalls() == 5, "stall count");
}

void test_vram_floor() {
    const std::size_t mib = std::size_t(1) << 20;
    check(qwen4::doorbell_min_free_bytes(640 * mib) == 480 * mib, "8-12 GB default reserve: floor stays 480 MiB");
    check(qwen4::doorbell_min_free_bytes(832 * mib) == 624 * mib, "desktop 35B low-free reserve: floor scales to 624 MiB");
    check(qwen4::doorbell_min_free_bytes(1024 * mib) == 768 * mib, "16 GB+ WDDM reserve: floor reaches 768 MiB");
    check(qwen4::doorbell_min_free_bytes(2048 * mib) == 768 * mib, "floor is capped at 768 MiB");
    check(qwen4::doorbell_min_free_bytes(0) == 0, "no reserve, no floor");
    check(qwen4::doorbell_restore_free_bytes(480 * mib) == 736 * mib, "8-12 GB restore target");
    check(qwen4::doorbell_restore_free_bytes(768 * mib) == 1024 * mib, "16 GB+ restore target matches 1024 MiB reserve");
    // Pools grow back until elastic_pool_keep_free_bytes is left, which must stay above the floor.
    for (std::size_t reserve : {256 * mib, 512 * mib, 640 * mib, 832 * mib, 850 * mib, 1024 * mib, 2048 * mib}) {
        check(qwen4::doorbell_min_free_bytes(reserve) < reserve, "floor below the reserve");
        for (bool wddm : {false, true}) {
            for (bool explicit_res : {false, true}) {
                const std::size_t keep_free = qwen4::elastic_pool_keep_free_bytes(reserve, wddm, explicit_res);
                check(qwen4::doorbell_min_free_bytes(keep_free) < keep_free, "floor below elastic pool keep_free");
            }
        }
    }
}

} // namespace

int main() {
    test_watch_releases_a_stuck_round();
    test_watch_leaves_a_moving_round_alone();
    test_stall_policy();
    test_vram_floor();
    if (failures) return 1;
    std::puts("qwen4_doorbell_guard_test: ok");
    return 0;
}
