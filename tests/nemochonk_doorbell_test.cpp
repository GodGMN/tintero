// Host unit tests for NemoChonk per-layer doorbell protocol (race-freedom, watchdog recovery,
// hybrid CPU+GPU parity against resident execution) and adaptive CPU/PCIe prefill split planner.

#include "../src/nemochonk/cpu_experts.hpp"
#include "../src/nemochonk/doorbell.cuh"
#include "../src/nemochonk/mxfp4.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Mirrors NemoChonk's 28 routed layers out of 40 total layers.
std::vector<int> synthetic_routed_layers() {
    std::vector<int> out;
    for (int l = 0; l < nemo::layers; ++l) {
        if (l >= 4 && l % 4 != 3) out.push_back(l);
        if (out.size() == 28) break;
    }
    while (out.size() < 28) out.push_back(static_cast<int>(out.size()));
    return out;
}

void test_doorbell_multithread_stress() {
    auto db = std::make_unique<nemo::HostDoorbell>();
    std::memset(db.get(), 0, sizeof(nemo::HostDoorbell));
    const auto routed = synthetic_routed_layers();

    nemo::DoorbellService service;
    service.start(
        db.get(), routed,
        [](int layer, nemo::DoorbellLayerSlot& slot) {
            // Deterministic payload verifying compressed + miss_experts visibility across threads.
            for (int m = 0; m < slot.n_misses; ++m) {
                const float tag = static_cast<float>(layer * 1000 + slot.miss_experts[m]);
                float* dst = slot.cpu_out + static_cast<size_t>(m) * nemo::latent;
                for (int j = 0; j < nemo::latent; ++j) {
                    dst[j] = slot.compressed[j] + tag;
                }
            }
        },
        /*timeout_ms=*/3000, /*poll_ms=*/10);

    std::mt19937 rng(42);
    for (uint32_t seq = 1; seq <= 150; ++seq) {
        service.begin_round(seq);

        int expected_layers = 0;
        int expected_experts = 0;

        // Simulated GPU stream executing layers sequentially and overlapping with DoorbellService.
        std::thread gpu_sim([&] {
            for (size_t idx = 0; idx < routed.size(); ++idx) {
                const int l = routed[idx];
                int nm = 0;
                if (seq == 1) nm = 0;                        // all-hit round (0 misses on every layer)
                else if (seq == 2) nm = nemo::selected;      // all-miss round
                else if (seq == 3) nm = (idx == 27) ? 3 : 0; // miss only on the very last layer
                else if (seq == 4) nm = (idx == 0) ? 2 : 0;  // miss only on the very first layer
                else nm = static_cast<int>(rng() % (nemo::selected + 1));

                if (nm == 0) continue;
                ++expected_layers;
                expected_experts += nm;

                nemo::DoorbellLayerSlot& slot = db->layers[l];
                slot.n_misses = nm;
                for (int m = 0; m < nm; ++m) {
                    slot.miss_experts[m] = static_cast<int>((seq * 17 + l * 7 + m * 13) % nemo::experts);
                    slot.miss_slots[m] = m;
                }
                for (int j = 0; j < nemo::latent; ++j) {
                    slot.compressed[j] = static_cast<float>((seq + l + j) & 255) * 0.25f;
                }
                // Release gpu_seq to wake DoorbellService.
                std::atomic_ref<uint32_t>(slot.gpu_seq).store(seq, std::memory_order_release);

                // Spin like doorbell_wait_kernel until host_done == seq or kDoorbellError.
                uint32_t seen = 0;
                do {
                    seen = std::atomic_ref<uint32_t>(slot.host_done).load(std::memory_order_acquire);
                } while (seen != seq && seen != nemo::kDoorbellError);
                require(seen == seq, "simulated GPU kernel received error instead of seq");

                // Validate every scattered float written by DoorbellService.
                for (int m = 0; m < nm; ++m) {
                    const float tag = static_cast<float>(l * 1000 + slot.miss_experts[m]);
                    const float* out = slot.cpu_out + static_cast<size_t>(m) * nemo::latent;
                    for (int j = 0; j < nemo::latent; ++j) {
                        const float want = slot.compressed[j] + tag;
                        if (out[j] != want) throw std::runtime_error("doorbell payload corruption");
                    }
                }
            }
            std::atomic_ref<uint32_t>(db->finish_seq).store(seq, std::memory_order_release);
        });

        gpu_sim.join();
        const auto res = service.end_round();
        require(!res.error, "unexpected exception in DoorbellService");
        require(!res.tripped, "watchdog tripped unexpectedly during normal round");
        require(res.layers_served == expected_layers, "layers_served count mismatch");
        require(res.cpu_experts == expected_experts, "cpu_experts count mismatch");
    }

    service.stop();
}

void test_doorbell_watchdog_release() {
    auto db = std::make_unique<nemo::HostDoorbell>();
    std::memset(db.get(), 0, sizeof(nemo::HostDoorbell));
    const std::vector<int> routed = {4, 5, 6};

    nemo::DoorbellService service;
    service.start(
        db.get(), routed,
        [](int, nemo::DoorbellLayerSlot&) {},
        /*timeout_ms=*/80, /*poll_ms=*/5);

    service.begin_round(77);

    // Simulate a stuck GPU kernel spinning on layer 5's host_done without ever ringing finish_seq.
    std::atomic<uint32_t> seen{0};
    std::thread stuck_gpu([&] {
        uint32_t v = 0;
        do {
            v = std::atomic_ref<uint32_t>(db->layers[5].host_done).load(std::memory_order_acquire);
            std::this_thread::yield();
        } while (v != 77 && v != nemo::kDoorbellError);
        seen.store(v, std::memory_order_release);
    });

    const auto res = service.end_round();
    stuck_gpu.join();
    require(res.tripped, "watchdog must trip on stalled round");
    require(seen.load() == nemo::kDoorbellError, "stalled kernel must exit on kDoorbellError");
    service.stop();
}

void test_hybrid_mxfp4_doorbell_parity() {
    // Compare all-resident reference execution vs hybrid split (5 resident + 5 cold via DoorbellService)
    // using real MXFP4 weights, capped ReLU^2, and weighted combine + RMSNorm.
    constexpr int kNumExperts = 16;
    constexpr int L = nemo::latent; // 768
    constexpr int H = 512;
    const size_t up_rb = nemo::mxfp4::row_bytes(L);
    const size_t down_rb = nemo::mxfp4::row_bytes(H);
    const size_t up_stride = up_rb * H;
    const size_t down_stride = down_rb * L;

    std::mt19937 rng(9001);
    std::vector<uint8_t> up_all(kNumExperts * up_stride);
    std::vector<uint8_t> down_all(kNumExperts * down_stride);
    for (auto& b : up_all) b = static_cast<uint8_t>(rng());
    for (auto& b : down_all) b = static_cast<uint8_t>(rng());
    for (size_t off = 0; off < up_all.size(); off += 17) up_all[off] = 122;
    for (size_t off = 0; off < down_all.size(); off += 17) down_all[off] = 122;

    std::vector<float> compressed(L), norm_w(L);
    for (int i = 0; i < L; ++i) {
        compressed[i] = (static_cast<int>(rng() % 201) - 100) * 0.005f;
        norm_w[i] = 0.8f + static_cast<float>(i % 17) * 0.02f;
    }

    const int routed_ids[nemo::selected] = {0, 3, 5, 6, 8, 9, 11, 12, 14, 15};
    const float routed_weights[nemo::selected] = {0.42f, 0.35f, 0.31f, 0.28f, 0.25f, 0.22f, 0.19f, 0.17f, 0.15f, 0.14f};
    // Even expert IDs are "resident", odd expert IDs are "cold" (served via DoorbellService).
    const nemo::cpu::LayerDesc desc{39u, 39u, up_rb, down_rb, L, H};

    // 1. All-resident reference (all 10 slots evaluated directly).
    std::vector<float> ref_down(nemo::selected * L, 0.0f);
    {
        nemo::cpu::ExpertJob jobs[nemo::selected];
        for (int s = 0; s < nemo::selected; ++s) {
            const int id = routed_ids[s];
            jobs[s].up = up_all.data() + static_cast<size_t>(id) * up_stride;
            jobs[s].down = down_all.data() + static_cast<size_t>(id) * down_stride;
            jobs[s].nt = 1;
            jobs[s].token[0] = 0;
            jobs[s].slot[0] = s;
        }
        nemo::cpu::run_layer(desc, jobs, nemo::selected, compressed.data(), 1, ref_down.data(), 2, 0);
    }

    // 2. Hybrid doorbell execution: resident jobs run locally while cold jobs run through DoorbellService.
    auto db = std::make_unique<nemo::HostDoorbell>();
    std::memset(db.get(), 0, sizeof(nemo::HostDoorbell));
    nemo::DoorbellService service;
    service.start(
        db.get(), {4},
        [&](int, nemo::DoorbellLayerSlot& slot) {
            nemo::cpu::ExpertJob jobs[nemo::selected];
            for (int m = 0; m < slot.n_misses; ++m) {
                const int id = slot.miss_experts[m];
                jobs[m].up = up_all.data() + static_cast<size_t>(id) * up_stride;
                jobs[m].down = down_all.data() + static_cast<size_t>(id) * down_stride;
                jobs[m].nt = 1;
                jobs[m].token[0] = 0;
                jobs[m].slot[0] = m;
            }
            nemo::cpu::run_layer(desc, jobs, slot.n_misses, slot.compressed, 1, slot.cpu_out, 2, 0);
        });

    std::vector<float> hyb_down(nemo::selected * L, 0.0f);
    service.begin_round(1);

    nemo::DoorbellLayerSlot& slot = db->layers[4];
    int nm = 0;
    nemo::cpu::ExpertJob res_jobs[nemo::selected];
    int nh = 0;
    for (int s = 0; s < nemo::selected; ++s) {
        const int id = routed_ids[s];
        if ((id & 1) == 0) {
            res_jobs[nh].up = up_all.data() + static_cast<size_t>(id) * up_stride;
            res_jobs[nh].down = down_all.data() + static_cast<size_t>(id) * down_stride;
            res_jobs[nh].nt = 1;
            res_jobs[nh].token[0] = 0;
            res_jobs[nh].slot[0] = s;
            ++nh;
        } else {
            slot.miss_experts[nm] = id;
            slot.miss_slots[nm] = s;
            ++nm;
        }
    }
    slot.n_misses = nm;
    std::memcpy(slot.compressed, compressed.data(), L * sizeof(float));
    std::atomic_ref<uint32_t>(slot.gpu_seq).store(1, std::memory_order_release);

    // Compute resident experts concurrently while DoorbellService computes cold experts.
    nemo::cpu::run_layer(desc, res_jobs, nh, compressed.data(), 1, hyb_down.data(), 2, 0);

    while (std::atomic_ref<uint32_t>(slot.host_done).load(std::memory_order_acquire) != 1) {
        std::this_thread::yield();
    }
    for (int m = 0; m < nm; ++m) {
        const int dst_slot = slot.miss_slots[m];
        std::memcpy(hyb_down.data() + static_cast<size_t>(dst_slot) * L,
                    slot.cpu_out + static_cast<size_t>(m) * L, L * sizeof(float));
    }
    std::atomic_ref<uint32_t>(db->finish_seq).store(1, std::memory_order_release);
    const auto res = service.end_round();
    require(!res.error && !res.tripped && res.cpu_experts == nm, "hybrid doorbell round failed");
    service.stop();

    // Weighted combine + RMSNorm parity check.
    auto combine_norm = [&](const std::vector<float>& down_buf) {
        std::vector<float> y(L, 0.0f);
        double ss = 0.0;
        for (int j = 0; j < L; ++j) {
            float acc = 0.0f;
            for (int s = 0; s < nemo::selected; ++s) acc += down_buf[static_cast<size_t>(s) * L + j] * routed_weights[s];
            y[j] = acc;
            ss += static_cast<double>(acc) * static_cast<double>(acc);
        }
        const float r = 1.0f / std::sqrt(static_cast<float>(ss / L) + 1e-5f);
        for (int j = 0; j < L; ++j) y[j] *= r * norm_w[j];
        return y;
    };

    const auto y_ref = combine_norm(ref_down);
    const auto y_hyb = combine_norm(hyb_down);
    for (int j = 0; j < L; ++j) {
        if (!(std::fabs(y_ref[j] - y_hyb[j]) <= 1e-5f * (std::fabs(y_ref[j]) + 1.0f))) {
            throw std::runtime_error("hybrid doorbell output disagrees with all-resident reference");
        }
    }
}

void test_adaptive_prefill_split() {
    constexpr size_t kMxfp4PairBytes = 3342336; // 3.1875 MiB per MXFP4 expert pair

    // Realistic skewed prefill cold miss distribution (many 1-token cold experts, a few hot ones).
    std::vector<nemo::ColdExpert> misses;
    int eid = 0;
    for (int i = 0; i < 40; ++i) misses.push_back({eid++, 1});
    for (int i = 0; i < 20; ++i) misses.push_back({eid++, 2});
    for (int i = 0; i < 10; ++i) misses.push_back({eid++, 4});
    for (int i = 0; i < 8; ++i) misses.push_back({eid++, 8});
    for (int i = 0; i < 4; ++i) misses.push_back({eid++, 24});
    misses.push_back({eid++, 80}); // exceeds kMaxTokens -> must always go to PCIe

    nemo::PrefillSplitConfig slow_pcie{};
    slow_pcie.pcie_gbps = 4.0;
    slow_pcie.cpu_gbps = 20.0;

    nemo::PrefillSplitConfig med_pcie{};
    med_pcie.pcie_gbps = 16.0;
    med_pcie.cpu_gbps = 20.0;

    nemo::PrefillSplitConfig fast_pcie{};
    fast_pcie.pcie_gbps = 64.0;
    fast_pcie.cpu_gbps = 20.0;

    const auto d_slow = nemo::plan_prefill_split(misses, kMxfp4PairBytes, slow_pcie);
    const auto d_med = nemo::plan_prefill_split(misses, kMxfp4PairBytes, med_pcie);
    const auto d_fast = nemo::plan_prefill_split(misses, kMxfp4PairBytes, fast_pcie);

    auto verify_partition = [&](const nemo::PrefillSplitDecision& d) {
        require(d.cpu_experts.size() + d.pcie_experts.size() == misses.size(), "partition must cover all misses");
        int max_cpu_toks = 0;
        int min_pcie_toks = 1000000;
        for (int e : d.cpu_experts) {
            max_cpu_toks = std::max(max_cpu_toks, misses[e].token_count);
            require(misses[e].token_count <= nemo::cpu::kMaxTokens, "CPU expert exceeded kMaxTokens");
        }
        for (int e : d.pcie_experts) {
            min_pcie_toks = std::min(min_pcie_toks, misses[e].token_count);
        }
        if (!d.cpu_experts.empty() && !d.pcie_experts.empty()) {
            require(max_cpu_toks <= min_pcie_toks, "CPU must strictly receive lower-token experts than PCIe");
        }
    };

    verify_partition(d_slow);
    verify_partition(d_med);
    verify_partition(d_fast);

    // Slower PCIe must offload strictly more cold experts to CPU than faster PCIe.
    require(d_slow.cpu_experts.size() > d_med.cpu_experts.size(), "slow PCIe should assign more experts to CPU");
    require(d_med.cpu_experts.size() > d_fast.cpu_experts.size(), "medium PCIe should assign more experts to CPU than fast PCIe");

    // High-token expert (80 tokens) must always go to PCIe.
    for (const auto* d : {&d_slow, &d_med, &d_fast}) {
        require(std::find(d->pcie_experts.begin(), d->pcie_experts.end(), eid - 1) != d->pcie_experts.end(),
                "80-token expert must go to PCIe");
    }

    // Single cold expert (1 token): goes to CPU if CPU is faster than PCIe, else PCIe.
    const std::vector<nemo::ColdExpert> single = {{7, 1}};
    const auto s_cpu = nemo::plan_prefill_split(single, kMxfp4PairBytes, slow_pcie);
    const auto s_pcie = nemo::plan_prefill_split(single, kMxfp4PairBytes, fast_pcie);
    require(s_cpu.cpu_experts.size() == 1 && s_cpu.pcie_experts.empty(), "single cold expert should run on CPU when CPU > PCIe");
    require(s_pcie.cpu_experts.empty() && s_pcie.pcie_experts.size() == 1, "single cold expert should run on PCIe when PCIe > CPU");

    // Disabled CPU (cpu_gbps = 0) sends everything to PCIe.
    nemo::PrefillSplitConfig no_cpu = med_pcie;
    no_cpu.cpu_gbps = 0.0;
    const auto d_nocpu = nemo::plan_prefill_split(misses, kMxfp4PairBytes, no_cpu);
    require(d_nocpu.cpu_experts.empty() && d_nocpu.pcie_experts.size() == misses.size(), "disabled CPU must send all to PCIe");
}

} // namespace

int main() {
    test_doorbell_multithread_stress();
    test_doorbell_watchdog_release();
    test_hybrid_mxfp4_doorbell_parity();
    test_adaptive_prefill_split();
    std::puts("nemochonk_doorbell_test: ok");
    return 0;
}
