// Measure consecutive GPU timestamps with and without HIP graph replay.
// Build with hipcc -O3 --offload-arch=gfx1201 tools/qwen4_hip_dispatch.hip -o dispatch
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(hipError_t result) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(result));
        std::exit(1);
    }
}

struct Sample {
    long long begin, end;
};

__global__ void stamp(Sample* out, int index, int iterations) {
    const auto begin = wall_clock64();
    // A dependent integer chain changes kernel duration independently of the grid.
    unsigned value = threadIdx.x;
    for (int i = 0; i < iterations; ++i) value = value * 1664525u + 1013904223u;
    asm volatile("" : "+v"(value));
    const auto end = wall_clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) out[index] = {begin, end};
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}

int main() {
    constexpr int count = 256;
    int khz;
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    if (khz <= 0) return 1;
    const double us = 1000.0 / khz;
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Sample* device;
    check(hipMalloc(&device, count * sizeof(Sample)));
    std::vector<Sample> samples(count);
    std::printf("mode,blocks,iterations,round,body_us,between_us,period_us,host_us\n");
    for (int blocks : {1, 128}) {
        for (int iterations : {0, 64, 256}) {
            auto launch = [&] {
                for (int i = 0; i < count; ++i)
                    stamp<<<blocks, 32, 0, stream>>>(device, i, iterations);
                check(hipGetLastError());
            };
            hipGraph_t graph;
            hipGraphExec_t exec;
            check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            launch();
            check(hipStreamEndCapture(stream, &graph));
            check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int round = -8; round < 16; ++round) {
                for (int j = 0; j < 2; ++j) {
                    const bool replay = (round + j) % 2 == 0;
                    check(hipMemsetAsync(device, 0, count * sizeof(Sample), stream));
                    check(hipStreamSynchronize(stream));
                    auto start = std::chrono::steady_clock::now();
                    if (replay) check(hipGraphLaunch(exec, stream));
                    else launch();
                    check(hipStreamSynchronize(stream));
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    if (round < 0) continue;
                    check(hipMemcpy(samples.data(), device, count * sizeof(Sample), hipMemcpyDeviceToHost));
                    std::vector<double> body, between;
                    for (int i = 0; i < count; ++i) {
                        const auto& s = samples[i];
                        if (!s.begin || s.end < s.begin || (i && s.begin < samples[i - 1].end)) {
                            std::fprintf(stderr, "Invalid device timestamps at launch %d\n", i);
                            return 1;
                        }
                        body.push_back((s.end - s.begin) * us);
                        if (i) between.push_back((s.begin - samples[i - 1].end) * us);
                    }
                    std::printf("%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n", replay ? "graph" : "eager",
                                blocks, iterations, round, median(body), median(between),
                                (samples.back().begin - samples.front().begin) * us / (count - 1),
                                std::chrono::duration<double, std::micro>(elapsed).count() / count);
                }
            }
            check(hipGraphExecDestroy(exec));
            check(hipGraphDestroy(graph));
        }
    }
    check(hipFree(device));
    check(hipStreamDestroy(stream));
}
