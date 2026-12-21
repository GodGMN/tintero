#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {

// One worker stream on CUDA device 1. Only the routing decision and activations
// cross the link. The primary stream owns the inputs until the result is joined.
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

    cudaEvent_t ready = nullptr, done = nullptr;
    cudaStream_t worker = nullptr;
    float* staging = nullptr;
    int width = 0, routes = 0;
    size_t transferred = 0;
    size_t prompt_rows = 0, decode_rows = 0;
    static constexpr int tile = 128;

public:
    struct Rows {
        float* hidden;
        int* ids;
        float* weights;
        float* gate_up;
        float* mid;
        float* output;
    } rows{};

    ExpertDevice() = default;
    ExpertDevice(const ExpertDevice&) = delete;
    ExpertDevice& operator=(const ExpertDevice&) = delete;

    ~ExpertDevice() {
        if (ready) cudaEventDestroy(ready);
        if (cudaSetDevice(1) == cudaSuccess) {
            if (worker) cudaStreamSynchronize(worker);
            for (auto ptr : allocations) if (ptr) cudaFree(ptr);
            if (done) cudaEventDestroy(done);
            if (worker) cudaStreamDestroy(worker);
        }
        cudaSetDevice(0);
        if (staging) cudaFreeHost(staging);
        if (prompt_rows || decode_rows)
            std::fprintf(stderr, "Qwen4 GPU 1: %zu prompt and %zu decode expert-layer rows, %zu bytes transferred\n",
                         prompt_rows, decode_rows, transferred);
    }

    size_t init(int columns, int ff, int k, size_t reserve, bool force_host) {
        width = columns;
        routes = k;
        int forward = 0, back = 0;
        check(cudaDeviceCanAccessPeer(&forward, 0, 1), "query forward access");
        check(cudaDeviceCanAccessPeer(&back, 1, 0), "query return access");
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create input event");
        const size_t hidden_bytes = size_t(tile) * width * sizeof(float);
        const size_t route_bytes = size_t(tile) * routes * sizeof(float);
        static_assert(sizeof(int) == sizeof(float));
        if (force_host || !forward || !back)
            check(cudaHostAlloc(&staging, hidden_bytes + 2 * route_bytes, cudaHostAllocPortable), "allocate staging");
        Switch guard;
        check(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking), "create worker stream");
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create output event");
        rows.hidden = static_cast<float*>(allocate(hidden_bytes));
        rows.ids = static_cast<int*>(allocate(route_bytes));
        rows.weights = static_cast<float*>(allocate(route_bytes));
        rows.gate_up = static_cast<float*>(allocate(2 * route_bytes * ff));
        rows.mid = static_cast<float*>(allocate(route_bytes * ff));
        rows.output = static_cast<float*>(allocate(hidden_bytes));
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query memory");
        if (free <= reserve) throw std::runtime_error("Qwen4 GPU 1: no VRAM left after reserve");
        std::fprintf(stderr, "Qwen4 GPU 1: %zu MiB free after scratch, %zu MiB reserved, %s copies\n",
                     free >> 20, reserve >> 20, staging ? "pinned host" : "cudaMemcpyPeerAsync");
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
        for (int off = 0; off < count; off += tile) {
            const int n = std::min(tile, count - off);
            const size_t h = size_t(n) * width, r = size_t(n) * routes;
            const size_t hb = h * sizeof(float), rb = r * sizeof(float);
            if (staging) {
                check(cudaMemcpyAsync(staging, hidden, hb, cudaMemcpyDeviceToHost, primary), "stage hidden");
                check(cudaMemcpyAsync(staging + h, ids, rb, cudaMemcpyDeviceToHost, primary), "stage routes");
                check(cudaMemcpyAsync(staging + h + r, weights, rb, cudaMemcpyDeviceToHost, primary), "stage weights");
            }
            check(cudaEventRecord(ready, primary), "record inputs");
            {
                Switch guard;
                check(cudaStreamWaitEvent(worker, ready, 0), "wait for inputs");
                if (staging) {
                    check(cudaMemcpyAsync(rows.hidden, staging, hb, cudaMemcpyHostToDevice, worker), "read hidden");
                    check(cudaMemcpyAsync(rows.ids, staging + h, rb, cudaMemcpyHostToDevice, worker), "read routes");
                    check(cudaMemcpyAsync(rows.weights, staging + h + r, rb, cudaMemcpyHostToDevice, worker), "read weights");
                } else {
                    check(cudaMemcpyPeerAsync(rows.hidden, 1, hidden, 0, hb, worker), "copy hidden");
                    check(cudaMemcpyPeerAsync(rows.ids, 1, ids, 0, rb, worker), "copy routes");
                    check(cudaMemcpyPeerAsync(rows.weights, 1, weights, 0, rb, worker), "copy weights");
                }
                compute(rows, n, worker);
                check(cudaGetLastError(), "launch routed experts");
                if (staging)
                    check(cudaMemcpyAsync(staging, rows.output, hb, cudaMemcpyDeviceToHost, worker), "stage result");
                else
                    check(cudaMemcpyPeerAsync(output, 0, rows.output, 1, hb, worker), "copy result");
                check(cudaEventRecord(done, worker), "record result");
            }
            if (!off) shared();
            check(cudaStreamWaitEvent(primary, done, 0), "wait for result");
            if (staging)
                check(cudaMemcpyAsync(output, staging, hb, cudaMemcpyHostToDevice, primary), "read result");
            transferred += 2 * (hb + rb);
            (prompt ? prompt_rows : decode_rows) += n;
            hidden += h;
            ids += r;
            weights += r;
            output += h;
        }
    }
};

} // namespace qwen4
