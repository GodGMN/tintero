// Correctness, Python-fixture parity, and bandwidth benchmarks for qwen4::tq1_0 kernels
// (src/qwen4/ternary.cuh) on both CUDA and HIP.
//
// Modes:
//   qwen4_tq1_0_test                    : unit + parity tests (dequant, GEMV FP32, GEMV Q8_1, prefill MMA/WMMA)
//   qwen4_tq1_0_test --fixture <path>   : verify against binary fixture from tools/tq1_0_ref.py
//   qwen4_tq1_0_test --bench            : DRAM-cold bandwidth benchmarks for 5120x17408 and 17408x5120 (M=1,2,4,8)

#include "../src/qwen4/ternary.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace qwen4;
using namespace qwen4::tq1_0;

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        cudaError_t err_ = (expr);                                                                 \
        if (err_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #expr,              \
                         cudaGetErrorString(err_));                                                \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

namespace ref {

// Verbatim ggml dequantize_row_tq1_0 algorithm for bit-exact reference verification.
void dequantize_row_tq1_0(const uint8_t* raw, float* y, int64_t k) {
    static constexpr uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    const int64_t nb = k / kBlockElems;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = raw + size_t(i) * kBlockBytes;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 48;
        const float d = detail::half_bits_to_float(detail::u16_unaligned(blk + 52));
        for (int j = 0; j < 32; j += 32) {
            for (int n = 0; n < 5; ++n) {
                for (int m = 0; m < 32; ++m) {
                    const uint8_t q = static_cast<uint8_t>(qs[j + m] * pow3[n]);
                    const int16_t xi = static_cast<int16_t>((uint16_t(q) * 3u) >> 8);
                    *y++ = static_cast<float>(xi - 1) * d;
                }
            }
        }
        for (int j = 32; j < 48; j += 16) {
            for (int n = 0; n < 5; ++n) {
                for (int m = 0; m < 16; ++m) {
                    const uint8_t q = static_cast<uint8_t>(qs[j + m] * pow3[n]);
                    const int16_t xi = static_cast<int16_t>((uint16_t(q) * 3u) >> 8);
                    *y++ = static_cast<float>(xi - 1) * d;
                }
            }
        }
        for (int n = 0; n < 4; ++n) {
            for (int m = 0; m < 4; ++m) {
                const uint8_t q = static_cast<uint8_t>(qh[m] * pow3[n]);
                const int16_t xi = static_cast<int16_t>((uint16_t(q) * 3u) >> 8);
                *y++ = static_cast<float>(xi - 1) * d;
            }
        }
    }
}

void fill_random_blocks(std::vector<uint8_t>& buf, int nblocks, std::mt19937& rng) {
    buf.resize(size_t(nblocks) * kBlockBytes);
    for (auto& b : buf) b = static_cast<uint8_t>(rng());
    for (int i = 0; i < nblocks; ++i) {
        uint8_t* blk = buf.data() + size_t(i) * kBlockBytes;
        uint16_t d_bits;
        if (i == 0) {
            d_bits = 0x0000u;  // +0.0
        } else if (i == 1) {
            d_bits = 0x8000u;  // -0.0
        } else if (i == 2) {
            d_bits = 0x0001u;  // smallest positive subnormal
        } else if (i == 3) {
            d_bits = 0x8001u;  // smallest negative subnormal
        } else {
            // Finite FP16 in [2^-14, 2) with random sign.
            d_bits = static_cast<uint16_t>((rng() & 0x8000u) | ((1u + (rng() % 15u)) << 10) | (rng() & 1023u));
        }
        blk[52] = static_cast<uint8_t>(d_bits & 0xFFu);
        blk[53] = static_cast<uint8_t>(d_bits >> 8);
    }
}

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2_rel = 0.0;
    int bad_nonfinite = 0;
};

ErrorStats compare_f32(const std::vector<float>& got, const std::vector<double>& want) {
    double scale = 0.0;
    double err_sq = 0.0, ref_sq = 0.0;
    for (double v : want) scale = std::fmax(scale, std::fabs(v));
    const double denom_floor = std::fmax(scale * 1e-3, 1e-6);
    ErrorStats st{};
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = got[i], b = want[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.bad_nonfinite;
            continue;
        }
        const double abs_err = std::fabs(a - b);
        const double rel_err = abs_err / std::fmax(std::fabs(b), denom_floor);
        st.max_abs = std::fmax(st.max_abs, abs_err);
        st.max_rel = std::fmax(st.max_rel, rel_err);
        err_sq += abs_err * abs_err;
        ref_sq += b * b;
    }
    st.l2_rel = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    return st;
}

}  // namespace ref

__global__ void test_value_kernel(const uint8_t* blocks, float* out, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nb * kBlockElems) {
        out[i] = value(blocks + size_t(i / kBlockElems) * kBlockBytes, i % kBlockElems);
    }
}

__global__ void test_unpack16_kernel(const uint8_t* blocks, __half* out, int nb) {
    const int b = blockIdx.x;
    const int g16 = threadIdx.x;
    if (b < nb && g16 < 16) {
        const int k = b * kBlockElems + g16 * 16;
        unpack16(blocks, k, out + k);
    }
}

__global__ void test_unpack_pair_kernel(const uint8_t* blocks, uint32_t* out, int nb) {
    const int b = blockIdx.x;
    const int p = threadIdx.x;
    if (b < nb && p < 128) {
        out[b * 128 + p] = unpack_pair_f16(blocks, b * kBlockElems + p * 2);
    }
}

bool test_dequant_bit_exact(std::mt19937& rng) {
    constexpr int rows = 19;
    constexpr int K = 768;  // 3 blocks/row (odd!) -> exercises odd block offsets & 2-byte alignment
    constexpr int nb_row = K / kBlockElems;
    constexpr int total_blocks = rows * nb_row;
    const size_t rb = row_bytes(K);

    std::vector<uint8_t> h_raw;
    ref::fill_random_blocks(h_raw, total_blocks, rng);
    // Cover all 256 byte values in block 4..9 qs/qh.
    for (int b = 0; b < 256; ++b) {
        h_raw[(4 + b / 48) * kBlockBytes + (b % 48)] = static_cast<uint8_t>(b);
    }

    const size_t elems = size_t(rows) * K;
    std::vector<float> want_f32(elems), host_val(elems), host_row(elems);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rptr = h_raw.data() + size_t(r) * rb;
        ref::dequantize_row_tq1_0(rptr, want_f32.data() + size_t(r) * K, K);
        unpack_row_f32(rptr, host_row.data() + size_t(r) * K, K);
        for (int k = 0; k < K; ++k) {
            host_val[size_t(r) * K + k] = value(rptr + size_t(k / kBlockElems) * kBlockBytes, k % kBlockElems);
        }
    }

    uint8_t* d_raw = nullptr;
    float *d_val = nullptr, *d_dq32 = nullptr;
    __half *d_dq16 = nullptr, *d_u16 = nullptr;
    uint32_t* d_pair = nullptr;
    CHECK(cudaMalloc(&d_raw, h_raw.size()));
    CHECK(cudaMalloc(&d_val, elems * sizeof(float)));
    CHECK(cudaMalloc(&d_dq32, elems * sizeof(float)));
    CHECK(cudaMalloc(&d_dq16, elems * sizeof(__half)));
    CHECK(cudaMalloc(&d_u16, elems * sizeof(__half)));
    CHECK(cudaMalloc(&d_pair, (elems / 2) * sizeof(uint32_t)));
    CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));

    test_value_kernel<<<total_blocks, 256>>>(d_raw, d_val, total_blocks);
    test_unpack16_kernel<<<total_blocks, 16>>>(d_raw, d_u16, total_blocks);
    test_unpack_pair_kernel<<<total_blocks, 128>>>(d_raw, d_pair, total_blocks);
    launch_dequant_f32(d_raw, rb, d_dq32, K, rows);
    launch_dequant_f16(d_raw, rb, d_dq16, K, rows);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    std::vector<float> got_val(elems), got_dq32(elems);
    std::vector<uint16_t> got_dq16(elems), got_u16(elems), got_pair(elems);
    CHECK(cudaMemcpy(got_val.data(), d_val, elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_dq32.data(), d_dq32, elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_dq16.data(), d_dq16, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_u16.data(), d_u16, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_pair.data(), d_pair, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    CHECK(cudaFree(d_raw));
    CHECK(cudaFree(d_val));
    CHECK(cudaFree(d_dq32));
    CHECK(cudaFree(d_dq16));
    CHECK(cudaFree(d_u16));
    CHECK(cudaFree(d_pair));

    int bad_hval = 0, bad_hrow = 0, bad_gval = 0, bad_dq32 = 0, bad_dq16 = 0, bad_u16 = 0, bad_pair = 0;
    for (size_t i = 0; i < elems; ++i) {
        bad_hval += (std::memcmp(&host_val[i], &want_f32[i], 4) != 0);
        bad_hrow += (std::memcmp(&host_row[i], &want_f32[i], 4) != 0);
        bad_gval += (std::memcmp(&got_val[i], &want_f32[i], 4) != 0);
        bad_dq32 += (std::memcmp(&got_dq32[i], &want_f32[i], 4) != 0);
        const __half wh = __float2half_rn(want_f32[i]);
        uint16_t wh_bits;
        std::memcpy(&wh_bits, &wh, 2);
        bad_dq16 += (got_dq16[i] != wh_bits);
        bad_u16 += (got_u16[i] != wh_bits);
        bad_pair += (got_pair[i] != wh_bits);
    }

    const bool ok = !bad_hval && !bad_hrow && !bad_gval && !bad_dq32 && !bad_dq16 && !bad_u16 && !bad_pair;
    std::printf("[%s] dequant bit-exact (%zu weights): h_val=%d h_row=%d g_val=%d dq32=%d dq16=%d u16=%d pair=%d\n",
                ok ? "PASS" : "FAIL", elems, bad_hval, bad_hrow, bad_gval, bad_dq32, bad_dq16, bad_u16, bad_pair);
    return ok;
}

bool test_gemv_and_prefill(std::mt19937& rng) {
    struct Case {
        int N, K, M;
        const char* label;
    };
    const Case cases[] = {
        {256, 1024, 1, "splitk M=1"},
        {1024, 2048, 4, "splitk M=4"},
        {131, 768, 2, "odd nb & tail N M=2"},
        {1539, 1024, 1, "multi-row M=1"},
        {1539, 1024, 3, "multi-row M=3"},
        {1539, 1024, 8, "multi-row M=8"},
        {1539, 1024, 11, "chunked M=11"},
        {8201, 512, 8, "wide-N single-pass M=8"},
        {197, 768, 17, "prefill partial tile M=17"},
        {128, 1024, 64, "prefill full tile M=64"},
        {300, 1024, 131, "prefill multi-tile M=131"},
    };

    std::normal_distribution<float> ndist(0.0f, 1.0f);
    bool all_ok = true;

    for (const auto& c : cases) {
        const size_t rb = row_bytes(c.K);
        const int nb_total = c.N * (c.K / kBlockElems);
        std::vector<uint8_t> h_w;
        ref::fill_random_blocks(h_w, nb_total, rng);

        std::vector<float> h_wf(size_t(c.N) * c.K);
        for (int r = 0; r < c.N; ++r) {
            ref::dequantize_row_tq1_0(h_w.data() + size_t(r) * rb, h_wf.data() + size_t(r) * c.K, c.K);
        }

        std::vector<float> h_x(size_t(c.M) * c.K);
        for (float& v : h_x) v = ndist(rng);

        // Double-precision reference y[m, n] = sum_k w[n, k] * x[m, k]
        std::vector<double> ref_f32(size_t(c.M) * c.N, 0.0);
        std::vector<double> ref_f16(size_t(c.M) * c.N, 0.0);
        for (int m = 0; m < c.M; ++m) {
            for (int n = 0; n < c.N; ++n) {
                double s32 = 0.0, s16 = 0.0;
                const float* wr = h_wf.data() + size_t(n) * c.K;
                const float* xr = h_x.data() + size_t(m) * c.K;
                for (int k = 0; k < c.K; ++k) {
                    const double wk = double(wr[k]);
                    s32 += wk * double(xr[k]);
                    s16 += wk * double(__half2float(__float2half_rn(xr[k])));
                }
                ref_f32[size_t(m) * c.N + n] = s32;
                ref_f16[size_t(m) * c.N + n] = s16;
            }
        }

        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_split = nullptr;
        int8_t* d_xq = nullptr;
        __half2* d_xds = nullptr;
        __half* d_xh = nullptr;
        const size_t y_elems = size_t(c.M) * c.N;
        const size_t split_elems = y_elems * 4;
        CHECK(cudaMalloc(&d_w, h_w.size()));
        CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_y, y_elems * sizeof(float)));
        CHECK(cudaMalloc(&d_xq, h_x.size() * sizeof(int8_t)));
        CHECK(cudaMalloc(&d_xds, size_t(c.M) * (c.K / 32) * sizeof(__half2)));
        CHECK(cudaMalloc(&d_xh, h_x.size() * sizeof(__half)));
        CHECK(cudaMalloc(&d_split, split_elems * sizeof(float)));
        CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> got(y_elems);

        // 1. Exact FP32 GEMV
        launch_gemv(d_w, rb, d_x, d_y, c.K, c.N, c.M);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(got.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
        const auto st_f32 = ref::compare_f32(got, ref_f32);
        const bool ok_f32 = (st_f32.bad_nonfinite == 0 && st_f32.max_rel < 1e-4);

        // 2. Q8_1 __dp4a GEMV (compare against exact host Q8_1 dot AND FP32 ref)
        launch_quantize_q8_1(d_x, d_xq, d_xds, c.K, c.M);
        launch_gemv_q8_1(d_w, rb, d_xq, d_xds, d_y, c.K, c.N, c.M);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(got.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<int8_t> h_xq(h_x.size());
        std::vector<__half2> h_xds(size_t(c.M) * (c.K / 32));
        CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(h_xds.data(), d_xds, h_xds.size() * sizeof(__half2), cudaMemcpyDeviceToHost));
        std::vector<double> ref_q8(y_elems, 0.0);
        for (int m = 0; m < c.M; ++m) {
            for (int n = 0; n < c.N; ++n) {
                double sum = 0.0;
                const float* wr = h_wf.data() + size_t(n) * c.K;
                const int8_t* xqr = h_xq.data() + size_t(m) * c.K;
                const __half2* xdsr = h_xds.data() + size_t(m) * (c.K / 32);
                for (int g = 0; g < c.K / 32; ++g) {
                    const float dx = __half2float(__low2half(xdsr[g]));
                    double gsum = 0.0;
                    for (int j = 0; j < 32; ++j) gsum += double(wr[g * 32 + j]) * double(xqr[g * 32 + j]);
                    sum += double(dx) * gsum;
                }
                ref_q8[size_t(m) * c.N + n] = sum;
            }
        }
        const auto st_q8_exact = ref::compare_f32(got, ref_q8);
        const auto st_q8_f32 = ref::compare_f32(got, ref_f32);
        const bool ok_q8 = (st_q8_exact.bad_nonfinite == 0 && st_q8_exact.max_rel < 2e-4 &&
                            st_q8_f32.bad_nonfinite == 0 && st_q8_f32.l2_rel < 1e-2);

        // 3. Fused tiled prefill GEMM (with and without split-K)
        launch_prefill_f32(d_w, rb, d_x, d_xh, d_y, c.K, c.N, c.M, d_split, split_elems);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(got.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
        const auto st_pf = ref::compare_f32(got, ref_f16);
        const bool ok_pf = (st_pf.bad_nonfinite == 0 && st_pf.max_rel < 1e-3);

        bool ok_q8pf = true;
        double q8pf_exact_rel = 0.0, q8pf_l2 = 0.0;
#ifndef STRATA_USE_HIP
        {
            cudaDeviceProp prop{};
            CHECK(cudaGetDeviceProperties(&prop, 0));
            if (prop.major >= 8) {
                int8_t* d_xq256 = nullptr;
                float* d_xd256 = nullptr;
                CHECK(cudaMalloc(&d_xq256, h_x.size() * sizeof(int8_t)));
                CHECK(cudaMalloc(&d_xd256, size_t(c.M) * (c.K / 256) * sizeof(float)));
                launch_quantize_q8_256(d_x, d_xq256, d_xd256, c.K, c.M);
                CHECK(cudaGetLastError());

                std::vector<int8_t> h_xq256(h_x.size());
                std::vector<float> h_xd256(size_t(c.M) * (c.K / 256));
                CHECK(cudaMemcpy(h_xq256.data(), d_xq256, h_xq256.size(), cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(h_xd256.data(), d_xd256, h_xd256.size() * sizeof(float), cudaMemcpyDeviceToHost));

                std::vector<double> ref_q8_256(y_elems, 0.0);
                for (int m = 0; m < c.M; ++m) {
                    for (int n = 0; n < c.N; ++n) {
                        double sum = 0.0;
                        const float* wr = h_wf.data() + size_t(n) * c.K;
                        const int8_t* xqr = h_xq256.data() + size_t(m) * c.K;
                        const float* xdr = h_xd256.data() + size_t(m) * (c.K / 256);
                        for (int b = 0; b < c.K / 256; ++b) {
                            double bsum = 0.0;
                            for (int j = 0; j < 256; ++j) bsum += double(wr[b * 256 + j]) * double(xqr[b * 256 + j]);
                            sum += double(xdr[b]) * bsum;
                        }
                        ref_q8_256[size_t(m) * c.N + n] = sum;
                    }
                }

                launch_prefill_q8_256(d_w, rb, d_xq256, d_xd256, d_y, c.K, c.N, c.M, d_split, split_elems);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(got.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
                const auto st_exact = ref::compare_f32(got, ref_q8_256);
                const auto st_f32_q256 = ref::compare_f32(got, ref_f32);
                q8pf_exact_rel = st_exact.max_rel;
                q8pf_l2 = st_f32_q256.l2_rel;
                ok_q8pf &= (st_exact.bad_nonfinite == 0 && st_exact.max_rel < 2e-4 &&
                            st_f32_q256.bad_nonfinite == 0 && st_f32_q256.l2_rel < 2e-2);

                CHECK(cudaFree(d_xq256));
                CHECK(cudaFree(d_xd256));
            }
        }
#endif

        const bool ok = ok_f32 && ok_q8 && ok_pf && ok_q8pf;
        all_ok &= ok;
        std::printf("[%s] %-26s (%dx%d, M=%d): f32=%.2e q8=%.2e pf16=%.2e pf8=%.2e(l2=%.2e)\n",
                    ok ? "PASS" : "FAIL", c.label, c.N, c.K, c.M,
                    st_f32.max_rel, st_q8_exact.max_rel, st_pf.max_rel, q8pf_exact_rel, q8pf_l2);

        CHECK(cudaFree(d_w));
        CHECK(cudaFree(d_x));
        CHECK(cudaFree(d_y));
        CHECK(cudaFree(d_xq));
        CHECK(cudaFree(d_xds));
        CHECK(cudaFree(d_xh));
        CHECK(cudaFree(d_split));
    }
    return all_ok;
}

bool test_python_fixture(const char* path) {
    std::ifstream fh(path, std::ios::binary);
    if (!fh) {
        std::fprintf(stderr, "cannot open fixture: %s\n", path);
        return false;
    }
    char magic[4] = {};
    int32_t rows = 0, cols = 0, batch = 0;
    fh.read(magic, 4);
    fh.read(reinterpret_cast<char*>(&rows), 4);
    fh.read(reinterpret_cast<char*>(&cols), 4);
    fh.read(reinterpret_cast<char*>(&batch), 4);
    if (!fh || std::memcmp(magic, "TQ1F", 4) != 0 || rows <= 0 || cols <= 0 || (cols % kBlockElems) != 0 || batch <= 0) {
        std::fprintf(stderr, "invalid TQ1F fixture header in %s\n", path);
        return false;
    }

    const size_t rb = row_bytes(cols);
    const size_t raw_bytes = size_t(rows) * rb;
    const size_t w_elems = size_t(rows) * cols;
    const size_t x_elems = size_t(batch) * cols;
    const size_t y_elems = size_t(batch) * rows;

    std::vector<uint8_t> h_raw(raw_bytes);
    std::vector<float> py_f32(w_elems), h_x(x_elems), py_y(y_elems);
    std::vector<uint16_t> py_f16(w_elems);
    fh.read(reinterpret_cast<char*>(h_raw.data()), raw_bytes);
    fh.read(reinterpret_cast<char*>(py_f32.data()), w_elems * sizeof(float));
    fh.read(reinterpret_cast<char*>(py_f16.data()), w_elems * sizeof(uint16_t));
    fh.read(reinterpret_cast<char*>(h_x.data()), x_elems * sizeof(float));
    fh.read(reinterpret_cast<char*>(py_y.data()), y_elems * sizeof(float));
    if (!fh) {
        std::fprintf(stderr, "truncated fixture: %s\n", path);
        return false;
    }

    uint8_t* d_w = nullptr;
    float *d_dq32 = nullptr, *d_x = nullptr, *d_y = nullptr;
    __half *d_dq16 = nullptr, *d_xh = nullptr;
    int8_t* d_xq = nullptr;
    __half2* d_xds = nullptr;
    CHECK(cudaMalloc(&d_w, raw_bytes));
    CHECK(cudaMalloc(&d_dq32, w_elems * sizeof(float)));
    CHECK(cudaMalloc(&d_dq16, w_elems * sizeof(__half)));
    CHECK(cudaMalloc(&d_x, x_elems * sizeof(float)));
    CHECK(cudaMalloc(&d_xh, x_elems * sizeof(__half)));
    CHECK(cudaMalloc(&d_y, y_elems * sizeof(float)));
    CHECK(cudaMalloc(&d_xq, x_elems * sizeof(int8_t)));
    CHECK(cudaMalloc(&d_xds, size_t(batch) * (cols / 32) * sizeof(__half2)));
    CHECK(cudaMemcpy(d_w, h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_x, h_x.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));

    launch_dequant_f32(d_w, rb, d_dq32, cols, rows);
    launch_dequant_f16(d_w, rb, d_dq16, cols, rows);
    std::vector<float> got_dq32(w_elems), got_gemv(y_elems), got_q8(y_elems), got_pf(y_elems);
    std::vector<uint16_t> got_dq16(w_elems);
    CHECK(cudaMemcpy(got_dq32.data(), d_dq32, w_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_dq16.data(), d_dq16, w_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    launch_gemv(d_w, rb, d_x, d_y, cols, rows, batch);
    CHECK(cudaMemcpy(got_gemv.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));

    launch_quantize_q8_1(d_x, d_xq, d_xds, cols, batch);
    launch_gemv_q8_1(d_w, rb, d_xq, d_xds, d_y, cols, rows, batch);
    CHECK(cudaMemcpy(got_q8.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));

    launch_prefill_f32(d_w, rb, d_x, d_xh, d_y, cols, rows, batch);
    CHECK(cudaMemcpy(got_pf.data(), d_y, y_elems * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK(cudaFree(d_w));
    CHECK(cudaFree(d_dq32));
    CHECK(cudaFree(d_dq16));
    CHECK(cudaFree(d_x));
    CHECK(cudaFree(d_xh));
    CHECK(cudaFree(d_y));
    CHECK(cudaFree(d_xq));
    CHECK(cudaFree(d_xds));

    int bad_f32 = 0, bad_f16 = 0;
    for (size_t i = 0; i < w_elems; ++i) {
        bad_f32 += (std::memcmp(&got_dq32[i], &py_f32[i], 4) != 0);
        bad_f16 += (got_dq16[i] != py_f16[i]);
    }
    std::vector<double> py_y_d(py_y.begin(), py_y.end());
    const auto st_gemv = ref::compare_f32(got_gemv, py_y_d);
    const auto st_q8 = ref::compare_f32(got_q8, py_y_d);
    const auto st_pf = ref::compare_f32(got_pf, py_y_d);

    const bool ok = (bad_f32 == 0 && bad_f16 == 0 &&
                     st_gemv.bad_nonfinite == 0 && st_gemv.max_rel < 1e-4 &&
                     st_q8.bad_nonfinite == 0 && st_q8.l2_rel < 1e-2 &&
                     st_pf.bad_nonfinite == 0 && st_pf.l2_rel < 1e-3);
    std::printf("[%s] Python fixture parity (%dx%d, M=%d): dq_f32_diff=%d dq_f16_diff=%d "
                "gemv_rel=%.2e q8_l2=%.2e prefill_l2=%.2e\n",
                ok ? "PASS" : "FAIL", rows, cols, batch, bad_f32, bad_f16,
                st_gemv.max_rel, st_q8.l2_rel, st_pf.l2_rel);
    return ok;
}

__global__ void bench_read_ceiling_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) sink[idx & 1023u] = acc;
}

template <typename Fn>
double bench_median_us(cudaEvent_t start, cudaEvent_t stop, int warmup, int iters, int trials, Fn fn) {
    for (int i = 0; i < warmup; ++i) fn(i);
    CHECK(cudaDeviceSynchronize());
    std::vector<double> samples;
    samples.reserve(trials);
    for (int t = 0; t < trials; ++t) {
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) fn(i);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(double(ms) * 1e3 / double(iters));
    }
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

void run_benchmarks() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int mem_khz = 0, bus_bits = 0;
    CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, 0));
    CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    const double peak_gbs = 2.0 * double(mem_khz) * 1e3 * (double(bus_bits) / 8.0) / 1e9;
    std::printf("Device: %s (SMs=%d, reported theoretical peak ~%.1f GB/s)\n",
                prop.name, prop.multiProcessorCount, peak_gbs);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    // Measure empirical DRAM ceilings (128 MiB D2D memcpy + 256 MiB pure-read kernel) and warm GPU clocks.
    {
        constexpr size_t kCopyBytes = size_t(128) << 20;
        void *a = nullptr, *b = nullptr;
        uint32_t* sink = nullptr;
        CHECK(cudaMalloc(&a, kCopyBytes));
        CHECK(cudaMalloc(&b, kCopyBytes));
        CHECK(cudaMalloc(&sink, 4096));
        CHECK(cudaMemset(a, 0x11, kCopyBytes));
        CHECK(cudaMemcpy(b, a, kCopyBytes, cudaMemcpyDeviceToDevice));
        CHECK(cudaDeviceSynchronize());
        const double copy_us = bench_median_us(start, stop, 4, 8, 5, [&](int) {
            CHECK(cudaMemcpyAsync(b, a, kCopyBytes, cudaMemcpyDeviceToDevice));
        });
        const double copy_gbs = (2.0 * double(kCopyBytes)) / (copy_us * 1e3);

        const int grid = std::max(64, prop.multiProcessorCount * 6);
        const double read_us = bench_median_us(start, stop, 8, 16, 5, [&](int) {
            bench_read_ceiling_kernel<<<grid, 256>>>(static_cast<const uint4*>(a), sink, kCopyBytes / 16);
        });
        const double read_gbs = double(kCopyBytes) / (read_us * 1e3);
        std::printf("Empirical DRAM ceilings (128 MiB): pure-read %.1f GB/s (%.1f%% peak), D2D memcpy %.1f GB/s\n",
                    read_gbs, 100.0 * read_gbs / peak_gbs, copy_gbs);
        CHECK(cudaFree(a));
        CHECK(cudaFree(b));
        CHECK(cudaFree(sink));
    }

    struct Shape { int N, K; };
    const Shape shapes[] = {
        {5120, 17408},
        {17408, 5120},
    };
    const int cols_list[] = {1, 2, 4, 8};

    for (const auto& s : shapes) {
        const size_t rb = row_bytes(s.K);
        const size_t mat_bytes = size_t(s.N) * rb;
        // Ring of distinct matrices >= 256 MiB so every timed launch streams cold from VRAM (no L2 cheat).
        const int n_bufs = std::max(1, static_cast<int>((size_t(280) << 20) / mat_bytes) + 1);
        const size_t ring_bytes = size_t(n_bufs) * mat_bytes;

        uint8_t* d_ring = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_xd256 = nullptr;
        int8_t *d_xq = nullptr, *d_xq256 = nullptr;
        __half2* d_xds = nullptr;
        __half *d_xh = nullptr, *d_wh = nullptr;
        constexpr int kMaxM = 1024;
        CHECK(cudaMalloc(&d_ring, ring_bytes));
        CHECK(cudaMalloc(&d_x, size_t(kMaxM) * s.K * sizeof(float)));
        CHECK(cudaMalloc(&d_y, size_t(kMaxM) * s.N * sizeof(float)));
        CHECK(cudaMalloc(&d_xq, size_t(8) * s.K * sizeof(int8_t)));
        CHECK(cudaMalloc(&d_xds, size_t(8) * (s.K / 32) * sizeof(__half2)));
        CHECK(cudaMalloc(&d_xq256, size_t(kMaxM) * s.K * sizeof(int8_t)));
        CHECK(cudaMalloc(&d_xd256, size_t(kMaxM) * (s.K / 256) * sizeof(float)));
        CHECK(cudaMalloc(&d_xh, size_t(kMaxM) * s.K * sizeof(__half)));
        CHECK(cudaMalloc(&d_wh, size_t(s.N) * s.K * sizeof(__half)));
        CHECK(cudaMemset(d_ring, 0x55, ring_bytes));
        CHECK(cudaMemset(d_x, 0x3C, size_t(kMaxM) * s.K * sizeof(float)));
        CHECK(cudaMemset(d_xh, 0x3C, size_t(kMaxM) * s.K * sizeof(__half)));
        launch_quantize_q8_1(d_x, d_xq, d_xds, s.K, 8);
        launch_quantize_q8_256(d_x, d_xq256, d_xd256, s.K, kMaxM);
        // Stabilize boost clocks before timing this shape.
        for (int i = 0; i < 128; ++i) {
            launch_gemv_q8_1(d_ring + size_t(i % n_bufs) * mat_bytes, rb, d_xq, d_xds, d_y, s.K, s.N, 1);
        }
        CHECK(cudaDeviceSynchronize());

        std::printf("\n=== Matrix %dx%d (TQ1_0 = %.2f MB, ring = %d x %.2f MB = %.1f MB) ===\n",
                    s.N, s.K, double(mat_bytes) / 1e6, n_bufs, double(mat_bytes) / 1e6, double(ring_bytes) / 1e6);

        constexpr int kWarmup = 16;
        constexpr int kIters = 64;
        constexpr int kTrials = 5;

        for (int M : cols_list) {
            // FP32 GEMV
            const double us_f32 = bench_median_us(start, stop, kWarmup, kIters, kTrials, [&](int i) {
                launch_gemv(d_ring + size_t(i % n_bufs) * mat_bytes, rb, d_x, d_y, s.K, s.N, M);
            });
            const double w_gbs_f32 = double(mat_bytes) / (us_f32 * 1e3);
            const double tot_bytes_f32 = double(mat_bytes) + double(M) * (s.K + s.N) * sizeof(float);
            const double tot_gbs_f32 = tot_bytes_f32 / (us_f32 * 1e3);

            // Q8_1 GEMV (kernel only — activations quantized once per layer in the engine)
            const double us_q8 = bench_median_us(start, stop, kWarmup, kIters, kTrials, [&](int i) {
                launch_gemv_q8_1(d_ring + size_t(i % n_bufs) * mat_bytes, rb, d_xq, d_xds, d_y, s.K, s.N, M);
            });
            const double w_gbs_q8 = double(mat_bytes) / (us_q8 * 1e3);
            const double tot_bytes_q8 = double(mat_bytes) + double(M) * (s.K + (s.K / 32) * 4 + s.N * 4);
            const double tot_gbs_q8 = tot_bytes_q8 / (us_q8 * 1e3);

            std::printf("  M=%d | GEMV-F32: %6.1f us (%5.1f GB/s W, %5.1f GB/s tot) | "
                        "GEMV-Q8_1: %6.1f us (%5.1f GB/s W, %5.1f GB/s tot, %4.1f%% peak)\n",
                        M, us_f32, w_gbs_f32, tot_gbs_f32, us_q8, w_gbs_q8, tot_gbs_q8,
                        100.0 * tot_gbs_q8 / peak_gbs);
        }

        // Dequant -> FP16 bandwidth
        const double us_dq = bench_median_us(start, stop, 8, 16, kTrials, [&](int i) {
            launch_dequant_f16(d_ring + size_t(i % n_bufs) * mat_bytes, rb, d_wh, s.K, s.N);
        });
        const double dq_bytes = double(mat_bytes) + double(s.N) * s.K * sizeof(__half);
        std::printf("  Dequant->FP16: %6.1f us (%6.1f GB/s R+W, %4.1f%% peak)\n",
                    us_dq, dq_bytes / (us_dq * 1e3), 100.0 * (dq_bytes / (us_dq * 1e3)) / peak_gbs);

        // Fused tiled prefill M=64, 128, 1024
        for (int M : {64, 128, 1024}) {
            const int it = (M >= 1024) ? 8 : 16;
            const double us_pf = bench_median_us(start, stop, 4, it, kTrials, [&](int i) {
                launch_prefill(d_ring + size_t(i % n_bufs) * mat_bytes, rb, d_xh, d_y, s.K, s.N, M);
            });
            const double tflops = (2.0 * double(M) * double(s.N) * double(s.K)) / (us_pf * 1e6);
#ifndef STRATA_USE_HIP
            if (prop.major >= 8) {
                const double us_q8d = bench_median_us(start, stop, 4, it, kTrials, [&](int i) {
                    launch_prefill_q8_256(d_ring + size_t(i % n_bufs) * mat_bytes, rb, d_xq256, d_xd256, d_y, s.K, s.N, M);
                });
                const double tflops_q8d = (2.0 * double(M) * double(s.N) * double(s.K)) / (us_q8d * 1e6);
                std::printf("  Prefill M=%4d | FP16: %7.1f us (%5.2f TF/s) | Q8_256 MMA: %7.1f us (%6.2f TF/s)\n",
                            M, us_pf, tflops, us_q8d, tflops_q8d);
                continue;
            }
#endif
            std::printf("  Prefill fused tile M=%4d: %7.1f us (%5.2f TFLOP/s)\n", M, us_pf, tflops);
        }

        CHECK(cudaFree(d_ring));
        CHECK(cudaFree(d_x));
        CHECK(cudaFree(d_y));
        CHECK(cudaFree(d_xq));
        CHECK(cudaFree(d_xds));
        CHECK(cudaFree(d_xq256));
        CHECK(cudaFree(d_xd256));
        CHECK(cudaFree(d_xh));
        CHECK(cudaFree(d_wh));
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("qwen4_tq1_0_test: skipped (no GPU device)\n");
        return 77;
    }

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fixture") == 0 && i + 1 < argc) {
            return test_python_fixture(argv[i + 1]) ? 0 : 1;
        }
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_benchmarks();
            return 0;
        }
    }

    std::mt19937 rng(2026);
    bool ok = true;
    ok &= test_dequant_bit_exact(rng);
    ok &= test_gemv_and_prefill(rng);
    return ok ? 0 : 1;
}
