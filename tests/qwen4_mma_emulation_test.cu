// Checks the warp-level mma emulation (src/qwen4/mma_emulation.cuh) against a host reference, and on NVIDIA
// also against the PTX instructions it stands in for. Every lane builds its fragments from the PTX register
// layout, so a wrong lane mapping shows up as a mismatch.
#include "../src/qwen4/mma_emulation.cuh"
#include "../src/qwen4/iq_wmma.cuh"
#ifndef STRATA_USE_HIP
#include "../src/ik2/ik2_cuda_mma.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kWarps = 2;   // two warps per block: the lane id must not come from threadIdx.x alone

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

__device__ uint32_t pack_half(const __half* m, int i0, int i1) {
    const uint16_t lo = __half_as_ushort(m[i0]);
    const uint16_t hi = __half_as_ushort(m[i1]);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ uint32_t pack_s8(const int8_t* m, int i0, int stride) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t(uint8_t(m[i0 + i * stride])) << (8 * i);
    return v;
}

// A is 16x16 row-major, B is 16x8 stored as B[k][n], C/D are 16x8 row-major; one problem per warp.
template <bool Native>
__global__ void f16_kernel(const __half* a_all, const __half* b_all, const float* c_all, float* d_all) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const __half* A = a_all + warp * 256;
    const __half* B = b_all + warp * 128;
    const int g = lane >> 2, t = lane & 3;
    uint32_t a[4];
    a[0] = pack_half(A, g * 16 + 2 * t, g * 16 + 2 * t + 1);
    a[1] = pack_half(A, (g + 8) * 16 + 2 * t, (g + 8) * 16 + 2 * t + 1);
    a[2] = pack_half(A, g * 16 + 2 * t + 8, g * 16 + 2 * t + 9);
    a[3] = pack_half(A, (g + 8) * 16 + 2 * t + 8, (g + 8) * 16 + 2 * t + 9);
    const uint32_t b0 = pack_half(B, (2 * t) * 8 + g, (2 * t + 1) * 8 + g);
    const uint32_t b1 = pack_half(B, (2 * t + 8) * 8 + g, (2 * t + 9) * 8 + g);
    const float* C = c_all + warp * 128;
    float c[4] = {C[g * 8 + 2 * t], C[g * 8 + 2 * t + 1], C[(g + 8) * 8 + 2 * t], C[(g + 8) * 8 + 2 * t + 1]};
#ifndef STRATA_USE_HIP
    if constexpr (Native) ik2::k::mma16816(c, a, b0, b1);
    else
#endif
        qwen4::mma_emu::mma16816(c, a, b0, b1);
    float* D = d_all + warp * 128;
    D[g * 8 + 2 * t] = c[0];
    D[g * 8 + 2 * t + 1] = c[1];
    D[(g + 8) * 8 + 2 * t] = c[2];
    D[(g + 8) * 8 + 2 * t + 1] = c[3];
}

// A is 16x32 row-major, B is 32x8 stored as B[k][n].
template <bool Native, bool SplitK = false>
__global__ void s8_kernel(const int8_t* a_all, const int8_t* b_all, const int32_t* c_all, int32_t* d_all) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int8_t* A = a_all + warp * 512;
    const int8_t* B = b_all + warp * 256;
    const int g = lane >> 2, t = lane & 3;
    uint32_t a[4];
    a[0] = pack_s8(A, g * 32 + 4 * t, 1);
    a[1] = pack_s8(A, (g + 8) * 32 + 4 * t, 1);
    a[2] = pack_s8(A, g * 32 + 4 * t + 16, 1);
    a[3] = pack_s8(A, (g + 8) * 32 + 4 * t + 16, 1);
    const uint32_t b0 = pack_s8(B, (4 * t) * 8 + g, 8);
    const uint32_t b1 = pack_s8(B, (4 * t + 16) * 8 + g, 8);
    const int32_t* C = c_all + warp * 128;
    int32_t d[4] = {C[g * 8 + 2 * t], C[g * 8 + 2 * t + 1], C[(g + 8) * 8 + 2 * t], C[(g + 8) * 8 + 2 * t + 1]};
#ifndef STRATA_USE_HIP
    if constexpr (Native) {
        if constexpr (SplitK) {
            ik2::k::mma16816_s8(d, a[0], a[1], b0);
            ik2::k::mma16816_s8(d, a[2], a[3], b1);
        } else {
            ik2::k::mma16832_s8(d, a, b0, b1);
        }
    } else
#endif
    if constexpr (SplitK) {
        qwen4::mma_emu::mma16816_s8(d, a[0], a[1], b0);
        qwen4::mma_emu::mma16816_s8(d, a[2], a[3], b1);
    } else {
        qwen4::mma_emu::mma16832_s8(d, a, b0, b1);
    }
    int32_t* D = d_all + warp * 128;
    D[g * 8 + 2 * t] = d[0];
    D[g * 8 + 2 * t + 1] = d[1];
    D[(g + 8) * 8 + 2 * t] = d[2];
    D[(g + 8) * 8 + 2 * t + 1] = d[3];
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* dev = nullptr;
    check(cudaMalloc(&dev, host.size() * sizeof(T)), "cudaMalloc");
    check(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return dev;
}

template <typename T>
std::vector<T> download(const T* dev, size_t n) {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
}

int failures = 0;

void report(const char* name, double worst, double limit) {
    const bool ok = worst <= limit;
    std::printf("%-28s max error %.3g (limit %.3g) %s\n", name, worst, limit, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

void test_f16(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<__half> a(kWarps * 256), b(kWarps * 128);
    std::vector<float> af(a.size()), bf(b.size()), c(kWarps * 128);
    for (size_t i = 0; i < a.size(); ++i) { a[i] = __float2half(dist(rng)); af[i] = __half2float(a[i]); }
    for (size_t i = 0; i < b.size(); ++i) { b[i] = __float2half(dist(rng)); bf[i] = __half2float(b[i]); }
    for (float& v : c) v = dist(rng);
    std::vector<double> ref(c.size());
    for (int w = 0; w < kWarps; ++w)
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                double s = c[w * 128 + m * 8 + n];
                for (int k = 0; k < 16; ++k) s += double(af[w * 256 + m * 16 + k]) * bf[w * 128 + k * 8 + n];
                ref[w * 128 + m * 8 + n] = s;
            }
    __half* da = upload(a);
    __half* db = upload(b);
    float* dc = upload(c);
    float* dd = upload(std::vector<float>(c.size(), 0.0f));
    auto run = [&](auto kernel, const char* name) {
        kernel<<<1, dim3(32, kWarps)>>>(da, db, dc, dd);
        check(cudaGetLastError(), "launch");
        check(cudaDeviceSynchronize(), name);
        const auto out = download(dd, c.size());
        double worst = 0.0;
        for (size_t i = 0; i < out.size(); ++i) worst = std::max(worst, std::fabs(out[i] - ref[i]));
        report(name, worst, 1e-3);
        return out;
    };
    const auto emu = run(f16_kernel<false>, "mma16816 emulation");
#ifndef STRATA_USE_HIP
    const auto native = run(f16_kernel<true>, "mma16816 PTX");
    double worst = 0.0;
    for (size_t i = 0; i < emu.size(); ++i) worst = std::max(worst, double(std::fabs(emu[i] - native[i])));
    report("mma16816 emulation vs PTX", worst, 1e-3);
#endif
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    cudaFree(dd);
}

void test_s8(std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-128, 127);
    std::vector<int8_t> a(kWarps * 512), b(kWarps * 256);
    std::vector<int32_t> c(kWarps * 128);
    for (auto& v : a) v = int8_t(dist(rng));
    for (auto& v : b) v = int8_t(dist(rng));
    for (auto& v : c) v = dist(rng) * 1000;
    std::vector<int32_t> ref(c.size());
    for (int w = 0; w < kWarps; ++w)
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                int32_t s = c[w * 128 + m * 8 + n];
                for (int k = 0; k < 32; ++k) s += int32_t(a[w * 512 + m * 32 + k]) * b[w * 256 + k * 8 + n];
                ref[w * 128 + m * 8 + n] = s;
            }
    int8_t* da = upload(a);
    int8_t* db = upload(b);
    int32_t* dc = upload(c);
    int32_t* dd = upload(std::vector<int32_t>(c.size(), 0));
    auto run = [&](auto kernel, const char* name) {
        kernel<<<1, dim3(32, kWarps)>>>(da, db, dc, dd);
        check(cudaGetLastError(), "launch");
        check(cudaDeviceSynchronize(), name);
        const auto out = download(dd, c.size());
        double worst = 0.0;
        for (size_t i = 0; i < out.size(); ++i) worst = std::max(worst, std::fabs(double(out[i]) - ref[i]));
        report(name, worst, 0.0);
    };
    run(s8_kernel<false, true>, "mma16816_s8 emulation");
    run(s8_kernel<false>, "mma16832_s8 emulation");
#ifndef STRATA_USE_HIP
    int major = 0, device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
    if (major >= 8) {
        run(s8_kernel<true, true>, "mma16816_s8 PTX");
        run(s8_kernel<true>, "mma16832_s8 PTX");
    }
#endif
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    cudaFree(dd);
}

#if defined(STRATA_USE_HIP) && !defined(QWEN4_NO_RDNA4_WMMA)
__global__ void iq_mid_kernel(const float* values, int8_t* q, __half2* ds, int blocks) {
#if QWEN4_DEVICE_RDNA4_WMMA
    const int block = threadIdx.x / 16;
    if (block >= blocks) return;
    const int row = block * 32 + (threadIdx.x & 15);
    qwen4::store_iq_mid_q8(q + block * 32, ds + block, values[row], values[row + 16]);
#endif
}

void test_iq_mid(std::mt19937& rng) {
    // Include a zero block, ties after FP16 rounding, maxima in either
    // half and a final wave with only its first token active.
    constexpr int blocks = 15;
    std::vector<float> x((blocks + 1) * 32);
    x[32] = -127.0f;
    x[33] = 0.50001f;
    x[63] = -1.49999f;
    x[95] = 254.0f;
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int i = 96; i < blocks * 32; ++i) x[i] = dist(rng);
    auto values = upload(x);
    auto q = upload(std::vector<int8_t>(x.size(), -128));
    auto ds = upload(std::vector<__half2>(blocks + 1, __floats2half2_rn(-1.0f, -1.0f)));
    iq_mid_kernel<<<1, 256>>>(values, q, ds, blocks);
    check(cudaGetLastError(), "IQ Q8 store");
    const auto bytes = download(q, x.size());
    const auto scales = download(ds, blocks + 1);
    int mismatches = 0;
    for (int b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float& v = x[b * 32 + j];
            v = __half2float(__float2half_rn(v));
            amax = std::fmax(amax, std::fabs(v));
        }
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 32; ++j)
            mismatches += bytes[b * 32 + j] != std::nearbyint(x[b * 32 + j] * inv);
        mismatches += __low2float(scales[b]) != __half2float(__float2half_rn(amax * (1.0f / 127.0f)));
        mismatches += __high2float(scales[b]) != 0.0f;
    }
    for (int i = blocks * 32; i < (blocks + 1) * 32; ++i) mismatches += bytes[i] != -128;
    mismatches += __low2float(scales[blocks]) != -1.0f || __high2float(scales[blocks]) != -1.0f;
    report("gfx1201 IQ Q8 mismatches", mismatches, 0);
    check(cudaFree(values), "free input");
    check(cudaFree(q), "free Q8 values");
    check(cudaFree(ds), "free Q8 scales");
}

// Use the production activation loaders and a pair of waves per token
// range, one for each weight scale layout. Check padded tokens too.
template <int TokenTiles, bool Compact = false>
__global__ void iq_tile_kernel(const int8_t* w, const int8_t* x, const float* d, const __half2* dx,
                               float* out, int live) {
#if QWEN4_DEVICE_RDNA4_WMMA
    constexpr int tokens = qwen4::kIqWmmaTokens;
    constexpr int stride = qwen4::kIqWmmaStride;
    __shared__ __align__(16) int8_t sw[32][stride], sx[tokens][stride];
    __shared__ float sd[32][4];
    __shared__ __align__(16) __half sdx[2 * tokens];
    const int tid = threadIdx.x;
    const int token = tid >> 2;
    for (int i = tid; i < 32 * 64; i += blockDim.x) sw[i / 64][i % 64] = w[i];
    if (tid < 32 * 4) sd[tid / 4][tid % 4] = d[tid];
    const auto* q = token < live ? x + token * 64 : nullptr;
    const auto* ds = token < live ? dx + token * 2 : nullptr;
    if constexpr (TokenTiles == 1 || Compact) {
        qwen4::stage_iq_wmma_activation(sx, sdx, q, ds, 0);
    } else {
        qwen4::IqWmmaActivation activation;
        activation.load(q, ds, 0);
        activation.store(sx, sdx);
    }
    __syncthreads();

    const int first = (tid / 64) * 16 * TokenTiles;
    if (first >= tokens) return;
    const int split = (tid / 32) & 1;
    qwen4::IqWmmaTile<TokenTiles> tile{};
    if (split) tile.template add<true>(sw, sd, sx + first, sdx + first);
    else tile.template add<false, Compact>(sw, sd, sx + first, sdx + first);
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < TokenTiles; ++t)
            for (int i = 0; i < 8; ++i)
                out[(split * tokens + first + tile.token(t, i)) * 32 + tile.row(r)] = tile.acc[r][t][i];
#endif
}

void test_iq_tile(std::mt19937& rng) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "get device properties");
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return;
    test_iq_mid(rng);
    std::uniform_int_distribution<int> byte(-128, 127);
    std::vector<int8_t> w(32 * 64), x(64 * 64);
    std::vector<float> d(32 * 4);
    std::vector<__half2> dx(64 * 2);
    for (auto& v : w) v = int8_t(byte(rng));
    for (auto& v : x) v = int8_t(byte(rng));
    for (auto& v : d) v = byte(rng) / 137.0f;
    for (auto& v : dx) v = __floats2half2_rn(byte(rng) / 131.0f, 2.0f);
    auto dw = upload(w), da = upload(x);
    auto dd = upload(d);
    auto ds = upload(dx);
    constexpr int outputs = 2 * 64 * 32;
    auto dy = upload(std::vector<float>(outputs));
    std::vector<float> expected(outputs);
    for (int split = 0; split < 2; ++split)
        for (int t = 0; t < 64; ++t)
            for (int r = 0; r < 32; ++r) {
                float ref = 0;
                for (int s = 0; s < 2; ++s) {
                    int sum[2]{};
                    for (int k = 0; k < 32; ++k)
                        sum[k / 16] += w[r * 64 + s * 32 + k] * x[t * 64 + s * 32 + k];
                    const float a = d[r * 4 + 2 * s], b = d[r * 4 + 2 * s + 1];
                    const float scale = __low2float(dx[t * 2 + s]);
                    ref = split ? std::fma(scale, std::fma(a, float(sum[0]), b * sum[1]), ref)
                                : std::fma(a * scale, float(sum[0] + sum[1]), ref);
                }
                expected[(split * 64 + t) * 32 + r] = ref;
            }
    int mismatches = 0;
    for (int live : {64, 37}) {
        enum Schedule { GateUp, Down, DownIQ4XS };
        for (auto schedule : {GateUp, Down, DownIQ4XS}) {
            check(cudaMemset(dy, 0xff, outputs * sizeof(float)), "clear IQ WMMA output");
            if (schedule == GateUp) iq_tile_kernel<1><<<1, 256>>>(dw, da, dd, ds, dy, live);
            else if (schedule == Down) iq_tile_kernel<2><<<1, 256>>>(dw, da, dd, ds, dy, live);
            else iq_tile_kernel<2, true><<<1, 256>>>(dw, da, dd, ds, dy, live);
            check(cudaGetLastError(), "IQ WMMA launch");
            const auto y = download(dy, outputs);
            for (int i = 0; i < outputs; ++i)
                mismatches += y[i] != ((i / 32) % 64 < live ? expected[i] : 0.0f);
        }
    }
    report("gfx1201 IQ WMMA mismatches", mismatches, 0);
    check(cudaFree(dw), "free weights");
    check(cudaFree(da), "free activations");
    check(cudaFree(dd), "free scales");
    check(cudaFree(ds), "free activation scales");
    check(cudaFree(dy), "free output");
}
#endif

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("no GPU; skipping");
        return 77;
    }
    std::mt19937 rng(1234);
    for (int round = 0; round < 4; ++round) {
        test_f16(rng);
        test_s8(rng);
    }
#if defined(STRATA_USE_HIP) && !defined(QWEN4_NO_RDNA4_WMMA)
    test_iq_tile(rng);
#endif
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("all mma emulation checks passed");
    return 0;
}
