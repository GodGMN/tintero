#pragma once

#include "expert_placement.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {

// One worker device on CUDA device 1 with double-buffered staging and separate
// transfer/compute streams. Only routing decisions and activations cross the link;
// the primary stream owns the inputs until the outputs are joined.
class ExpertDevice {
    struct Switch {
        Switch() { check(cudaSetDevice(1), "select device"); }
        ~Switch() { cudaSetDevice(0); }
    };

    static void check(cudaError_t status, const char* op) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Qwen4 GPU 1: ") + op + ": " + cudaGetErrorString(status));
    }

    std::vector<void*> allocations;
    void* allocate(size_t bytes) {
        allocations.push_back(nullptr);
        check(cudaMalloc(&allocations.back(), bytes), "allocate");
        return allocations.back();
    }

    static constexpr int kSlots = 2;

    cudaEvent_t in_ready[kSlots]{};
    cudaEvent_t out_consumed[kSlots]{};
    cudaEvent_t h2d_done[kSlots]{};
    cudaEvent_t in_consumed[kSlots]{};
    cudaEvent_t compute_done[kSlots]{};
    cudaEvent_t out_ready[kSlots]{};
    cudaStream_t xfer_in = nullptr;
    cudaStream_t worker = nullptr;
    cudaStream_t xfer_out = nullptr;
    float* stage_in[kSlots]{};
    float* stage_out[kSlots]{};
    bool use_host = false;
    int width = 0, routes = 0, n_experts = 0;
    int tile = kDefaultRemoteTile;
    int dev_cc_major = 0;
    double dev_bw_gbps = 0.0;
    struct Phase {
        size_t rows = 0, tiles = 0, bytes = 0;
        double input_ms = 0, output_ms = 0, compute_ms = 0, wait_ms = 0;
    } prefill, decode;
    bool profile = false;

    // Each queue belongs to one device. Pair events on the same stream and
    // defer reading them until slot reuse so the two tiles can still overlap.
    struct Timers {
        struct Span {
            cudaEvent_t start = nullptr, stop = nullptr;
            double* total = nullptr;

            cudaError_t collect() {
                if (!total) return cudaSuccess;
                cudaError_t status = cudaEventSynchronize(stop);
                if (status != cudaSuccess) return status;
                float ms = 0;
                status = cudaEventElapsedTime(&ms, start, stop);
                if (status == cudaSuccess) *total += ms;
                total = nullptr;
                return status;
            }
        };
        static constexpr size_t capacity = 256;
        Span spans[capacity]{};
        size_t next = 0;

        void begin(cudaStream_t stream) {
            Span& s = spans[next];
            check(s.collect(), "collect profile events");
            if (!s.start) {
                check(cudaEventCreate(&s.start), "create profile start");
                check(cudaEventCreate(&s.stop), "create profile stop");
            }
            check(cudaEventRecord(s.start, stream), "start profile interval");
        }

        void end(cudaStream_t stream, double& total) {
            Span& s = spans[next];
            check(cudaEventRecord(s.stop, stream), "end profile interval");
            s.total = &total;
            next = (next + 1) % capacity;
        }

        bool finish() {
            bool ok = true;
            for (Span& s : spans) {
                if (s.collect() != cudaSuccess) ok = false;
                if (s.start) cudaEventDestroy(s.start);
                if (s.stop) cudaEventDestroy(s.stop);
            }
            return ok;
        }
    } primary_timers, remote_timers;

    static void report(const char* phase, const Phase& p, bool timed) {
        if (!p.rows) return;
        std::fprintf(stderr, "Qwen4 GPU 1: %s rows=%zu tiles=%zu bytes=%zu\n",
                     phase, p.rows, p.tiles, p.bytes);
        if (timed)
            std::fprintf(stderr, "Qwen4 GPU 1: %s input_ms=%.6f output_ms=%.6f compute_ms=%.6f wait_ms=%.6f\n",
                         phase, p.input_ms, p.output_ms, p.compute_ms, p.wait_ms);
    }

    struct SlotIO {
        float* hidden = nullptr;
        int* ids = nullptr;
        float* weights = nullptr;
        float* output = nullptr;
    } io[kSlots]{};

    struct SharedScratch {
        // Aliased workspace: GEMV uses gate_up + mid, MMA uses slot_out (or mid before down).
        float* gate_up = nullptr;
        float* mid = nullptr;
        float* slot_out = nullptr;
        __half* hidden_half = nullptr;
        __half* mid_half = nullptr;
        int8_t* hidden_q8 = nullptr;
        __half2* hidden_ds = nullptr;
        int8_t* mid_q8 = nullptr;
        __half2* mid_ds = nullptr;
        int* exp_offsets = nullptr;
        int* active_experts = nullptr;
        int* n_active = nullptr;
        int* bucket_tok = nullptr;
        float* bucket_w = nullptr;
        int* bucket_pos = nullptr;
    } scratch{};

public:
    struct Rows {
        float* hidden;
        int* ids;
        float* weights;
        float* gate_up;
        float* mid;
        float* slot_out;
        __half* hidden_half;
        __half* mid_half;
        int8_t* hidden_q8;
        __half2* hidden_ds;
        int8_t* mid_q8;
        __half2* mid_ds;
        int* exp_offsets;
        int* active_experts;
        int* n_active;
        int* bucket_tok;
        float* bucket_w;
        int* bucket_pos;
        float* output;
    };

    ExpertDevice() = default;
    ExpertDevice(const ExpertDevice&) = delete;
    ExpertDevice& operator=(const ExpertDevice&) = delete;

    int cc_major() const { return dev_cc_major; }
    int tile_rows() const { return tile; }
    bool uses_p2p() const { return !use_host; }
    double memory_bw_gbps() const { return dev_bw_gbps; }

    static double query_memory_bw_gbps(int device) {
        int clock_khz = 0, bus_bits = 0;
        if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device) != cudaSuccess ||
            clock_khz <= 0 || bus_bits <= 0) {
            return 0.0;
        }
        return 2.0 * static_cast<double>(clock_khz) * (static_cast<double>(bus_bits) / 8.0) / 1e6;
    }

    ~ExpertDevice() {
        bool timed = profile && primary_timers.finish();
        for (int s = 0; s < kSlots; ++s) {
            if (in_ready[s]) cudaEventDestroy(in_ready[s]);
            if (out_consumed[s]) cudaEventDestroy(out_consumed[s]);
        }
        if (cudaSetDevice(1) == cudaSuccess) {
            if (profile && !remote_timers.finish()) timed = false;
            if (xfer_in) cudaStreamSynchronize(xfer_in);
            if (worker) cudaStreamSynchronize(worker);
            if (xfer_out) cudaStreamSynchronize(xfer_out);
            for (auto ptr : allocations) if (ptr) cudaFree(ptr);
            for (int s = 0; s < kSlots; ++s) {
                if (h2d_done[s]) cudaEventDestroy(h2d_done[s]);
                if (in_consumed[s]) cudaEventDestroy(in_consumed[s]);
                if (compute_done[s]) cudaEventDestroy(compute_done[s]);
                if (out_ready[s]) cudaEventDestroy(out_ready[s]);
            }
            if (xfer_in) cudaStreamDestroy(xfer_in);
            if (worker) cudaStreamDestroy(worker);
            if (xfer_out) cudaStreamDestroy(xfer_out);
        } else {
            timed = false;
        }
        cudaSetDevice(0);
        for (int s = 0; s < kSlots; ++s) {
            if (stage_in[s]) cudaFreeHost(stage_in[s]);
            if (stage_out[s]) cudaFreeHost(stage_out[s]);
        }
        if (prefill.rows || decode.rows)
            std::fprintf(stderr, "Qwen4 GPU 1: %zu prompt and %zu decode expert-layer rows, %zu bytes transferred\n",
                         prefill.rows, decode.rows, prefill.bytes + decode.bytes);
        report("prefill", prefill, timed);
        report("decode", decode, timed);
    }

    size_t init(int columns, int ff, int k, int experts, size_t reserve, bool force_host, int tile_override, bool measure) {
        profile = measure;
        width = columns;
        routes = k;
        n_experts = experts;
        tile = clamp_remote_tile(tile_override);
        int forward = 0, back = 0;
        check(cudaDeviceCanAccessPeer(&forward, 0, 1), "query forward access");
        check(cudaDeviceCanAccessPeer(&back, 1, 0), "query return access");
        check(cudaDeviceGetAttribute(&dev_cc_major, cudaDevAttrComputeCapabilityMajor, 1), "query compute capability");
        dev_bw_gbps = query_memory_bw_gbps(1);
        use_host = force_host || !forward || !back;
        const size_t hidden_bytes = size_t(tile) * width * sizeof(float);
        const size_t route_bytes = size_t(tile) * routes * sizeof(float);
        static_assert(sizeof(int) == sizeof(float));
        for (int s = 0; s < kSlots; ++s) {
            check(cudaEventCreateWithFlags(&in_ready[s], cudaEventDisableTiming), "create input event");
            check(cudaEventCreateWithFlags(&out_consumed[s], cudaEventDisableTiming), "create output consumed event");
            if (use_host) {
                check(cudaHostAlloc(&stage_in[s], hidden_bytes + 2 * route_bytes, cudaHostAllocPortable),
                      "allocate input staging");
                check(cudaHostAlloc(&stage_out[s], hidden_bytes, cudaHostAllocPortable), "allocate output staging");
            }
        }
        Switch guard;
        check(cudaStreamCreateWithFlags(&xfer_in, cudaStreamNonBlocking), "create input transfer stream");
        check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking), "create worker stream");
        check(cudaStreamCreateWithFlags(&xfer_out, cudaStreamNonBlocking), "create output transfer stream");
        for (int s = 0; s < kSlots; ++s) {
            check(cudaEventCreateWithFlags(&h2d_done[s], cudaEventDisableTiming), "create h2d event");
            check(cudaEventCreateWithFlags(&in_consumed[s], cudaEventDisableTiming), "create input consumed event");
            check(cudaEventCreateWithFlags(&compute_done[s], cudaEventDisableTiming), "create compute event");
            check(cudaEventCreateWithFlags(&out_ready[s], cudaEventDisableTiming), "create output event");
            io[s].hidden = static_cast<float*>(allocate(hidden_bytes));
            io[s].ids = static_cast<int*>(allocate(route_bytes));
            io[s].weights = static_cast<float*>(allocate(route_bytes));
            io[s].output = static_cast<float*>(allocate(hidden_bytes));
        }
        const size_t pairs = size_t(tile) * routes;
        const size_t gemv_bytes = 3 * pairs * ff * sizeof(float);
        const size_t mma_slot_bytes = pairs * width * sizeof(float);
        auto* workspace = static_cast<float*>(allocate(std::max(gemv_bytes, mma_slot_bytes)));
        scratch.gate_up = workspace;
        scratch.mid = workspace + 2 * pairs * ff;
        scratch.slot_out = workspace;
        scratch.hidden_half = static_cast<__half*>(allocate(size_t(tile) * width * sizeof(__half)));
        scratch.mid_half = static_cast<__half*>(allocate(pairs * ff * sizeof(__half)));
        scratch.exp_offsets = static_cast<int*>(allocate((size_t(n_experts) + 1) * sizeof(int)));
        scratch.active_experts = static_cast<int*>(allocate(size_t(n_experts) * sizeof(int)));
        scratch.n_active = static_cast<int*>(allocate(sizeof(int)));
        scratch.bucket_tok = static_cast<int*>(allocate(pairs * sizeof(int)));
        scratch.bucket_w = static_cast<float*>(allocate(pairs * sizeof(float)));
        scratch.bucket_pos = static_cast<int*>(allocate(pairs * sizeof(int)));
        if (dev_cc_major >= 8 && (width % 256 == 0) && (ff % 256 == 0)) {
            scratch.hidden_q8 = static_cast<int8_t*>(allocate(size_t(tile) * width * sizeof(int8_t)));
            scratch.hidden_ds = static_cast<__half2*>(allocate(size_t(tile) * (width >> 5) * sizeof(__half2)));
            scratch.mid_q8 = static_cast<int8_t*>(allocate(pairs * ff * sizeof(int8_t)));
            scratch.mid_ds = static_cast<__half2*>(allocate(pairs * (ff >> 5) * sizeof(__half2)));
        }
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query memory");
        if (free <= reserve) throw std::runtime_error("Qwen4 GPU 1: no VRAM left after reserve");
        std::fprintf(stderr, "Qwen4 GPU 1: %zu MiB free after scratch (tile %d, cc %d.x), %zu MiB reserved, %s copies\n",
                     free >> 20, tile, dev_cc_major, reserve >> 20,
                     use_host ? "pinned host" : "cudaMemcpyPeerAsync");
        return free - reserve;
    }

    const unsigned char* upload(const void* data, size_t bytes) {
        Switch guard;
        auto* dst = static_cast<unsigned char*>(allocate(bytes));
        check(cudaMemcpyAsync(dst, data, bytes, cudaMemcpyHostToDevice, worker), "upload expert weights");
        check(cudaStreamSynchronize(worker), "finish expert upload");
        return dst;
    }

    template<class Compute, class Shared>
    void run(cudaStream_t primary, int count, bool prompt, const float* hidden, const int* ids,
             const float* weights, float* output, Compute compute, Shared shared) {
        if (count <= 0) return;
        Phase& phase = prompt ? prefill : decode;
        const int num_tiles = (count + tile - 1) / tile;
        auto collect = [&](int t) {
            const int s = t & 1;
            const int off = t * tile;
            const int n = std::min(tile, count - off);
            const size_t hb = size_t(n) * width * sizeof(float);
            if (profile) primary_timers.begin(primary);
            check(cudaStreamWaitEvent(primary, out_ready[s], 0), "wait for result");
            if (profile) primary_timers.end(primary, phase.wait_ms);
            if (use_host) {
                if (profile) primary_timers.begin(primary);
                check(cudaMemcpyAsync(output + size_t(off) * width, stage_out[s], hb, cudaMemcpyHostToDevice, primary),
                      "read result");
                if (profile) primary_timers.end(primary, phase.output_ms);
            }
            check(cudaEventRecord(out_consumed[s], primary), "record output consumed");
        };
        for (int t = 0; t < num_tiles; ++t) {
            const int s = t & 1;
            const int off = t * tile;
            const int n = std::min(tile, count - off);
            const size_t h = size_t(n) * width, r = size_t(n) * routes;
            const size_t hb = h * sizeof(float), rb = r * sizeof(float);
            const float* src_hidden = hidden + size_t(off) * width;
            const int* src_ids = ids + size_t(off) * routes;
            const float* src_weights = weights + size_t(off) * routes;
            float* dst_output = output + size_t(off) * width;

            if (t >= kSlots) {
                collect(t - kSlots);
                if (profile) primary_timers.begin(primary);
                check(cudaStreamWaitEvent(primary, in_consumed[s], 0), "wait for input slot");
                if (profile) primary_timers.end(primary, phase.wait_ms);
            }
            if (use_host) {
                if (profile) primary_timers.begin(primary);
                check(cudaMemcpyAsync(stage_in[s], src_hidden, hb, cudaMemcpyDeviceToHost, primary), "stage hidden");
                check(cudaMemcpyAsync(stage_in[s] + h, src_ids, rb, cudaMemcpyDeviceToHost, primary), "stage routes");
                check(cudaMemcpyAsync(stage_in[s] + h + r, src_weights, rb, cudaMemcpyDeviceToHost, primary),
                      "stage weights");
                if (profile) primary_timers.end(primary, phase.input_ms);
            }
            check(cudaEventRecord(in_ready[s], primary), "record inputs");
            {
                Switch guard;
                check(cudaStreamWaitEvent(xfer_in, in_ready[s], 0), "wait for inputs");
                if (t >= kSlots) check(cudaStreamWaitEvent(xfer_in, compute_done[s], 0), "wait for compute slot");
                if (profile) remote_timers.begin(xfer_in);
                if (use_host) {
                    check(cudaMemcpyAsync(io[s].hidden, stage_in[s], hb, cudaMemcpyHostToDevice, xfer_in),
                          "read hidden");
                    check(cudaMemcpyAsync(io[s].ids, stage_in[s] + h, rb, cudaMemcpyHostToDevice, xfer_in),
                          "read routes");
                    check(cudaMemcpyAsync(io[s].weights, stage_in[s] + h + r, rb, cudaMemcpyHostToDevice, xfer_in),
                          "read weights");
                } else {
                    check(cudaMemcpyPeerAsync(io[s].hidden, 1, src_hidden, 0, hb, xfer_in), "copy hidden");
                    check(cudaMemcpyPeerAsync(io[s].ids, 1, src_ids, 0, rb, xfer_in), "copy routes");
                    check(cudaMemcpyPeerAsync(io[s].weights, 1, src_weights, 0, rb, xfer_in), "copy weights");
                }
                if (profile) remote_timers.end(xfer_in, phase.input_ms);
                check(cudaEventRecord(h2d_done[s], xfer_in), "record h2d done");
                check(cudaEventRecord(in_consumed[s], xfer_in), "record input consumed");

                check(cudaStreamWaitEvent(worker, h2d_done[s], 0), "wait for h2d");
                if (t >= kSlots) check(cudaStreamWaitEvent(worker, out_ready[s], 0), "wait for output slot");
                Rows view{
                    io[s].hidden, io[s].ids, io[s].weights,
                    scratch.gate_up, scratch.mid, scratch.slot_out,
                    scratch.hidden_half, scratch.mid_half,
                    scratch.hidden_q8, scratch.hidden_ds,
                    scratch.mid_q8, scratch.mid_ds,
                    scratch.exp_offsets, scratch.active_experts, scratch.n_active,
                    scratch.bucket_tok, scratch.bucket_w, scratch.bucket_pos,
                    io[s].output,
                };
                if (profile) remote_timers.begin(worker);
                compute(view, n, worker);
                if (profile) remote_timers.end(worker, phase.compute_ms);
                check(cudaGetLastError(), "launch routed experts");
                check(cudaEventRecord(compute_done[s], worker), "record compute done");

                check(cudaStreamWaitEvent(xfer_out, compute_done[s], 0), "wait for compute");
                if (t >= kSlots) check(cudaStreamWaitEvent(xfer_out, out_consumed[s], 0), "wait for output consumed");
                if (profile) remote_timers.begin(xfer_out);
                if (use_host)
                    check(cudaMemcpyAsync(stage_out[s], io[s].output, hb, cudaMemcpyDeviceToHost, xfer_out),
                          "stage result");
                else
                    check(cudaMemcpyPeerAsync(dst_output, 0, io[s].output, 1, hb, xfer_out), "copy result");
                if (profile) remote_timers.end(xfer_out, phase.output_ms);
                check(cudaEventRecord(out_ready[s], xfer_out), "record result");
            }
            if (t == 0) shared();
            phase.bytes += 2 * (hb + rb);
            phase.rows += n;
            ++phase.tiles;
        }
        for (int t = std::max(0, num_tiles - kSlots); t < num_tiles; ++t) collect(t);
    }
};

} // namespace qwen4
