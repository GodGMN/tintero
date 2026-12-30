#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

namespace qwen4 {

// What the host is doing for the doorbell round in flight. A stall report names it.
enum class DoorbellPhase : int {
    Idle = 0,
    WaitGpu,      // polling for the next layer's doorbell or the end of the graph
    Plan,         // choosing rows for the missed experts
    StageSync,    // waiting for a staging bank or DMA fence on the copy stream
    Fetch,        // reading experts from pinned RAM or disk
    HiddenD2H,    // waiting for the hidden rows the CPU experts need
    CpuExperts,   // evaluating experts on the CPU
    UploadWait,   // waiting for the miss uploads on the copy stream
    Drain,        // waiting for the released graph to finish
};

constexpr const char* doorbell_phase_name(DoorbellPhase p) {
    switch (p) {
        case DoorbellPhase::Idle: return "idle";
        case DoorbellPhase::WaitGpu: return "wait-gpu";
        case DoorbellPhase::Plan: return "plan";
        case DoorbellPhase::StageSync: return "stage-sync";
        case DoorbellPhase::Fetch: return "fetch";
        case DoorbellPhase::HiddenD2H: return "hidden-d2h";
        case DoorbellPhase::CpuExperts: return "cpu-experts";
        case DoorbellPhase::UploadWait: return "upload-wait";
        case DoorbellPhase::Drain: return "drain";
    }
    return "?";
}

// Watches one doorbell round from a second thread. The doorbell kernel spins on the GPU until
// the host answers, and the host answers only after its uploads finish, so a copy the driver
// holds back leaves both waiting for ever. The watch thread makes no driver calls: when the
// round stops moving it calls on_trip, which writes the release value into the mapped doorbell
// so the kernel leaves, and the engine thread then repeats the round another way.
class DoorbellWatch {
public:
    // first is true for the call that trips the round and false for the reminders that follow
    // while the round stays armed. Runs on the watch thread with the round still armed.
    using TripFn = std::function<void(long long idle_ms, bool first)>;

    DoorbellWatch() = default;
    DoorbellWatch(const DoorbellWatch&) = delete;
    DoorbellWatch& operator=(const DoorbellWatch&) = delete;
    ~DoorbellWatch() { stop(); }

    void start(int timeout_ms, TripFn on_trip, int poll_ms = 100, int remind_ms = 10000) {
        stop();
        timeout_ms_ = timeout_ms;
        poll_ms_ = poll_ms;
        remind_ms_ = remind_ms;
        on_trip_ = std::move(on_trip);
        stop_ = false;
        thread_ = std::thread([this] { run(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            armed_ = false;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    bool running() const { return thread_.joinable(); }

    void arm() {
        std::lock_guard<std::mutex> lk(mu_);
        tripped_.store(false, std::memory_order_relaxed);
        touch(DoorbellPhase::WaitGpu, -1);
        armed_ = true;
    }

    // After this returns the watch thread is not inside on_trip and will not call it again
    // for this round, so the caller may reuse the doorbell memory.
    void disarm() {
        std::lock_guard<std::mutex> lk(mu_);
        armed_ = false;
    }

    // The round moved: restart the stall clock.
    void touch(DoorbellPhase phase, int layer) {
        phase_.store(static_cast<int>(phase), std::memory_order_relaxed);
        layer_.store(layer, std::memory_order_relaxed);
        progress_ns_.store(now_ns(), std::memory_order_relaxed);
    }

    bool tripped() const { return tripped_.load(std::memory_order_acquire); }
    DoorbellPhase phase() const { return static_cast<DoorbellPhase>(phase_.load(std::memory_order_relaxed)); }
    int layer() const { return layer_.load(std::memory_order_relaxed); }

private:
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        long long next_remind_ms = 0;
        while (!stop_) {
            cv_.wait_for(lk, std::chrono::milliseconds(poll_ms_), [this] { return stop_; });
            if (stop_) break;
            if (!armed_) continue;
            const long long idle_ms = (now_ns() - progress_ns_.load(std::memory_order_relaxed)) / 1000000;
            if (!tripped_.load(std::memory_order_relaxed)) {
                if (idle_ms < timeout_ms_) continue;
                // Set before the release value is written: a round that saw the release also sees this.
                tripped_.store(true, std::memory_order_release);
                on_trip_(idle_ms, true);
                next_remind_ms = idle_ms + remind_ms_;
            } else if (idle_ms >= next_remind_ms) {
                on_trip_(idle_ms, false);
                next_remind_ms = idle_ms + remind_ms_;
            }
        }
    }

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    TripFn on_trip_;
    int timeout_ms_ = 3000;
    int poll_ms_ = 100;
    int remind_ms_ = 10000;
    bool stop_ = false;
    bool armed_ = false;
    std::atomic<bool> tripped_{false};
    std::atomic<int64_t> progress_ns_{0};
    std::atomic<int> phase_{0};
    std::atomic<int> layer_{-1};
};

// What to do with the doorbell after stalled rounds: rest it for a while after each one, and
// turn it off for the rest of the process when stalls come in a burst.
class DoorbellStallPolicy {
public:
    static constexpr double kRestSeconds = 60.0;
    static constexpr double kBurstSeconds = 600.0;
    static constexpr int kBurstStalls = 3;

    void note_stall(double now_s) {
        ++stalls_;
        recent_[next_] = now_s;
        next_ = (next_ + 1) % kBurstStalls;
        rest_until_ = now_s + kRestSeconds;
        if (stalls_ >= kBurstStalls) {
            double oldest = recent_[0];
            for (double t : recent_) oldest = t < oldest ? t : oldest;
            if (now_s - oldest <= kBurstSeconds) off_ = true;
        }
    }

    bool usable(double now_s) const { return !off_ && now_s >= rest_until_; }
    bool off() const { return off_; }
    long stalls() const { return stalls_; }

private:
    double recent_[kBurstStalls] = {};
    int next_ = 0;
    long stalls_ = 0;
    double rest_until_ = 0.0;
    bool off_ = false;
};

// Free VRAM below which the doorbell is not started under WDDM. Stalls have been seen under
// WDDM with ~1000 MiB of physical VRAM free (near the process DXGI budget) as well as under
// ~450 MiB (GodGMN/tintero#155). The engine grows its expert pools until `headroom_bytes` is
// left, so the floor sits at 3/4 of that headroom, capped at 768 MiB (480 MiB on 8-12 GB
// cards with 640 MiB headroom; 768 MiB on 16 GB+ cards with 1024 MiB headroom).
constexpr std::size_t doorbell_min_free_bytes(std::size_t headroom_bytes) {
    const std::size_t cap = std::size_t(768) << 20;
    const std::size_t scaled = headroom_bytes / 4 * 3;
    return scaled < cap ? scaled : cap;
}

// Free VRAM the engine gives back to when it drops under the floor.
constexpr std::size_t doorbell_restore_free_bytes(std::size_t min_free_bytes) {
    return min_free_bytes + (std::size_t(256) << 20);
}

} // namespace qwen4
