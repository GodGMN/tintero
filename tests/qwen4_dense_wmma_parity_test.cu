// Parity check for the native RDNA 3 dense projection (qwen4::dense_wmma::launch_gemm in
// src/qwen4/dense_rdna3_wmma.cuh) against a dense reference computed on the host from the same half-rounded
// inputs, so a wrong tile-to-output mapping shows up as a mismatch instead of agreement between two copies
// of one mistake.
//
//   y[m][n] = sum_k w[n][k] * x[m][k]        w: N x K f16, x: M x K f16, y: M x N f32, all row-major
//
// That is the operand shape of the cublasGemmEx(OP_T, OP_N, N, M, K) call the kernel replaces, so the
// reference accumulates the same products in double and the comparison is relative to the reference
// magnitude. Every shape has full and partial tiles on both axes: a tile tail must read zeros and drop its
// stores, not wrap.
//
// A non-finite result is a failure even when it matches a non-finite reference: the tolerance is a relative
// one and NaN would otherwise compare false against every bound and slip through.
//
// main is gated on the opt-in CMake macro and the running device's gcnArchName, then on launch_gemm's own
// refusal, so a build without the matrix core exits 77 instead of passing on a path it never ran.
#include "../src/qwen4/dense_rdna3_wmma.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

struct Shape {
    int M, N, K;
    const char* note;
};

// K stays a multiple of the 32-half staging span, as every projection of the model is; M and N are chosen to
// leave a partial 128-token block and a partial 64-row block in the last blocks on both axes.
constexpr Shape kShapes[] = {
    {2048, 4096, 32, "sixteen token blocks per wide weight tile"},
    {512, 1024, 64, "paired token blocks"},
    {257, 260, 64, "partial mixer output and token tiles"},
    {48, 96, 64, "the 64-token block: a partial token tile in the 4-warp launch"},
    {131, 200, 64, "one 128-token block plus a tail, partial row block"},
    {256, 128, 256, "two full token blocks, two full row blocks"},
    {1024, 512, 512, "the prefill chunk shape the projections use"},
};

// Worst relative deviation and the element it happened at, so a failure names the tile it came from.
struct Diff {
    double worst = 0.0;
    int token = -1, row = -1;
};

double worst_relative(const std::vector<float>& got, const std::vector<double>& ref, int M, int N, Diff& diff) {
    double scale = 0.0;
    for (double v : ref) scale = std::fmax(scale, std::fabs(v));
    for (int t = 0; t < M; ++t) {
        for (int r = 0; r < N; ++r) {
            const double a = got[size_t(t) * N + r], b = ref[size_t(t) * N + r];
            if (!std::isfinite(a) || !std::isfinite(b)) return INFINITY;
            const double rel = std::fabs(a - b) / std::fmax(std::fabs(b), scale * 1e-3);
            if (rel > diff.worst) {
                diff.worst = rel;
                diff.token = t;
                diff.row = r;
            }
        }
    }
    return diff.worst;
}

}  // namespace

// TINTERO_QWEN4_DENSE_WMMA_BENCH=1 times the tile on the largest FP16 projections a prompt chunk of the
// traced model runs (the cublasGemmEx(OP_T, OP_N, N, M, K) shapes from the kernel stats), so the A/B against
// hipBLAS can be read off one binary instead of a whole prefill run. The FLOP counts are the plain
// 2*M*N*K of the product.
static void bench(int M, int N, int K) {
    __half *d_w = nullptr, *d_x = nullptr;
    float* d_y = nullptr;
    check(cudaMalloc(&d_w, size_t(N) * K * sizeof(__half)), "bench weights");
    check(cudaMalloc(&d_x, size_t(M) * K * sizeof(__half)), "bench activations");
    check(cudaMalloc(&d_y, size_t(M) * N * sizeof(float)), "bench output");
    check(cudaMemset(d_w, 0x3C, size_t(N) * K * sizeof(__half)), "fill weights");
    check(cudaMemset(d_x, 0x3C, size_t(M) * K * sizeof(__half)), "fill activations");
    if (!qwen4::dense_wmma::launch_gemm(d_w, d_x, d_y, M, N, K, nullptr)) {
        std::fprintf(stderr, "bench M=%d N=%d K=%d: launch refused\n", M, N, K);
        return;
    }
    check(cudaDeviceSynchronize(), "bench warmup");
    constexpr int kIters = 10;
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event start");
    check(cudaEventCreate(&stop), "event stop");
    check(cudaEventRecord(start), "record start");
    for (int i = 0; i < kIters; ++i) qwen4::dense_wmma::launch_gemm(d_w, d_x, d_y, M, N, K, nullptr);
    check(cudaEventRecord(stop), "record stop");
    check(cudaEventSynchronize(stop), "event sync");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
    const double tflops = 2.0 * double(M) * N * K * kIters / (double(ms) * 1e9);
    std::printf("bench M=%d N=%d K=%d: %.3f ms/tile, %.2f TFLOP/s\n", M, N, K, ms / kIters, tflops);
    check(cudaEventDestroy(start), "event destroy start");
    check(cudaEventDestroy(stop), "event destroy stop");
    check(cudaFree(d_w), "bench free weights");
    check(cudaFree(d_x), "bench free activations");
    check(cudaFree(d_y), "bench free output");
}

static_assert(qwen4::dense_wmma::supported_arch("gfx1151"));
static_assert(qwen4::dense_wmma::supported_arch("gfx1151:xnack-"));
static_assert(qwen4::dense_wmma::supported_arch("gfx1100"));
static_assert(qwen4::dense_wmma::supported_arch("gfx1101"));
static_assert(!qwen4::dense_wmma::supported_arch("gfx11510"));
static_assert(!qwen4::dense_wmma::supported_arch("gfx1150"));

int main() {
    if (!qwen4::dense_wmma::available()) {
        std::printf("dense WMMA dense-projection parity: skipped (no native matrix core on this device)\n");
        return 77;
    }
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;
    for (const Shape& shape : kShapes) {
        const size_t w_count = size_t(shape.N) * shape.K, x_count = size_t(shape.M) * shape.K;
        std::vector<__half> w(w_count), x(x_count);
        for (auto& v : w) v = __float2half_rn(dist(rng));
        for (auto& v : x) v = __float2half_rn(dist(rng));

        std::vector<double> ref(size_t(shape.M) * shape.N, 0.0);
        for (int t = 0; t < shape.M; ++t) {
            for (int r = 0; r < shape.N; ++r) {
                double sum = 0.0;
                for (int k = 0; k < shape.K; ++k) {
                    sum += double(__half2float(w[size_t(r) * shape.K + k])) * double(__half2float(x[size_t(t) * shape.K + k]));
                }
                ref[size_t(t) * shape.N + r] = sum;
            }
        }

        __half *d_w = nullptr, *d_x = nullptr;
        float* d_y = nullptr;
        check(cudaMalloc(&d_w, w_count * sizeof(__half)), "alloc weights");
        check(cudaMalloc(&d_x, x_count * sizeof(__half)), "alloc activations");
        check(cudaMalloc(&d_y, size_t(shape.M) * shape.N * sizeof(float)), "alloc output");
        check(cudaMemcpy(d_w, w.data(), w_count * sizeof(__half), cudaMemcpyHostToDevice), "upload weights");
        check(cudaMemcpy(d_x, x.data(), x_count * sizeof(__half), cudaMemcpyHostToDevice), "upload activations");
        check(cudaMemset(d_y, 0xFF, size_t(shape.M) * shape.N * sizeof(float)), "poison output");

        if (!qwen4::dense_wmma::launch_gemm(d_w, d_x, d_y, shape.M, shape.N, shape.K, nullptr)) {
            std::fprintf(stderr, "shape M=%d N=%d K=%d: launch refused\n", shape.M, shape.N, shape.K);
            return 1;
        }
        std::vector<float> got(size_t(shape.M) * shape.N);
        check(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "download output");
        check(cudaFree(d_w), "free weights");
        check(cudaFree(d_x), "free activations");
        check(cudaFree(d_y), "free output");

        Diff diff;
        const double rel = worst_relative(got, ref, shape.M, shape.N, diff);
        const bool pass = rel <= 1e-3;
        ok = ok && pass;
        std::printf("shape M=%d N=%d K=%d (%s): worst relative %.3g at token %d row %d %s\n",
                    shape.M, shape.N, shape.K, shape.note, rel, diff.token, diff.row, pass ? "ok" : "FAIL");
    }
    std::printf("dense WMMA dense-projection parity: %s\n", ok ? "ok" : "FAILED");
    if (std::getenv("TINTERO_QWEN4_DENSE_WMMA_BENCH")) {
        bench(1024, 12288, 2048);
        bench(1024, 2048, 4096);
        bench(1024, 8192, 2048);
    }
    return ok ? 0 : 1;
}
