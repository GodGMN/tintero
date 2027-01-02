// GPU unit test for exact 2-stage bit-plane Top-K (`HeadBitplane::topk_f32`).
// Verifies 0-ULP bit-exact Top-K match (ids + scores + tie-breaking) against
// brute-force exact FP32 dot products across Q8_0 (split & attached), Q6_K, Q4_K,
// and Q5_K for T = 1, 7, 16, padded vocab (n_vocab < n_rows), ties, and NaN rows.

#include "../src/head_bitplane.cuh"
#include "../src/qwen4/top20.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace tintero::bitplane;

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

std::vector<uint8_t> make_random_weights(int type, int n_rows, int n_in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.01f, 0.25f);
    std::uniform_int_distribution<int> ui8(-127, 127);
    std::uniform_int_distribution<int> u6(0, 63);
    std::uniform_int_distribution<int> u4(0, 15);
    std::uniform_int_distribution<int> u5(0, 31);
    std::uniform_int_distribution<int> s6(-32, 31);
    std::uniform_int_distribution<int> s8(-32, 31);

    const size_t rb = type_row_bytes(type, n_in);
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * rb, 0);
    for (int r = 0; r < n_rows; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * rb;
        if (type == kTypeQ8_0) {
            for (int b = 0; b < n_in / 32; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                write_u16_le(blk, f32_to_f16_round_up_host(ud(rng)));
                for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(ui8(rng)));
            }
        } else if (type == kTypeQ6_K) {
            for (int b = 0; b < n_in / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 210u;
                write_u16_le(blk + 208, f32_to_f16_round_up_host(ud(rng) * 0.1f));
                for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(s8(rng)));
                for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>(u4(rng) | (u4(rng) << 4));
                for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>(u6(rng) & 0xFF);
            }
        } else if (type == kTypeQ4_K) {
            for (int b = 0; b < n_in / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 144u;
                write_u16_le(blk, f32_to_f16_round_up_host(ud(rng) * 0.1f));
                write_u16_le(blk + 2, f32_to_f16_round_up_host(ud(rng) * 0.05f));
                for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(u6(rng));
                for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(u4(rng) | (u4(rng) << 4));
            }
        } else if (type == kTypeQ5_K) {
            for (int b = 0; b < n_in / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 176u;
                write_u16_le(blk, f32_to_f16_round_up_host(ud(rng) * 0.1f));
                write_u16_le(blk + 2, f32_to_f16_round_up_host(ud(rng) * 0.05f));
                for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(u6(rng));
                for (int i = 0; i < 32; ++i) blk[16 + i] = static_cast<uint8_t>(u5(rng));
                for (int i = 0; i < 128; ++i) blk[48 + i] = static_cast<uint8_t>(u4(rng) | (u4(rng) << 4));
            }
        }
    }
    // Inject exact duplicate rows (rows 5 and 7 == row 3) to test tie-breaking (lowest id wins).
    if (n_rows > 10) {
        std::memcpy(buf.data() + 5u * rb, buf.data() + 3u * rb, rb);
        std::memcpy(buf.data() + 7u * rb, buf.data() + 3u * rb, rb);
    }
    (void)s6;
    return buf;
}

template <int SRC>
__global__ void brute_force_dots_kernel(detail::ExactWeightSource src, const float* x,
                                        int n_in, int n_vocab, float* logits) {
    const int t = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_vocab) return;
    const float v = detail::exact_dot_dispatch<SRC>(src, row, x + static_cast<size_t>(t) * n_in, n_in, lane);
    if (lane == 0) logits[static_cast<size_t>(t) * n_vocab + row] = v;
}

int test_format(int type, bool split_q8, int n_in, int n_rows, int n_vocab, const char* label) {
    auto h_raw = make_random_weights(type, n_rows, n_in, 9001u + static_cast<uint32_t>(type) * 17u + (split_q8 ? 3u : 0u));

    uint8_t* d_raw = nullptr;
    check(cudaMalloc(&d_raw, h_raw.size()), "alloc raw");
    check(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice), "upload raw");

    HeadBitplane bp;
    bool ok = false;
    if (split_q8) {
        ok = bp.init_q8_split_from_host_raw(h_raw.data(), n_in, n_rows, n_vocab, 0);
    } else {
        ok = bp.init_attached_raw(type, d_raw, n_in, n_rows, n_vocab, 0);
    }
    if (!ok || !bp.prepare_topk()) {
        std::fprintf(stderr, "FAIL %s: init or prepare_topk failed\n", label);
        cudaFree(d_raw);
        return 1;
    }

    const int test_Ts[] = {1, 7, 16};
    const int top_k = 16;
    const int stride = 20;

    std::mt19937 rng(4242u + static_cast<uint32_t>(type));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int T : test_Ts) {
        std::vector<float> h_x(static_cast<size_t>(T) * n_in);
        for (float& v : h_x) v = nd(rng);
        // Inject a NaN row on the last token when T == 16 to verify graceful handling.
        if (T == 16) h_x[15u * n_in + 7] = std::numeric_limits<float>::quiet_NaN();

        float* d_x = nullptr;
        float* d_logits = nullptr;
        qwen4::RankedLogit* d_out = nullptr;
        check(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "alloc x");
        check(cudaMalloc(&d_logits, static_cast<size_t>(T) * n_vocab * sizeof(float)), "alloc logits");
        check(cudaMalloc(&d_out, static_cast<size_t>(T) * stride * sizeof(qwen4::RankedLogit)), "alloc out");
        check(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "upload x");

        if (!bp.topk_f32(d_x, T, top_k, d_out, stride, 0)) {
            std::fprintf(stderr, "FAIL %s T=%d: topk_f32 returned false\n", label, T);
            return 2;
        }

        const detail::ExactWeightSource src{bp.hi_tiled, bp.lo_tiled, bp.d_tiled, bp.ref_q8, bp.ref_q8d, bp.ref_raw};
        const dim3 g_bf(static_cast<unsigned>((n_vocab + 3) / 4), static_cast<unsigned>(T));
        switch (bp.src_kind) {
            case detail::kSrcQ8Split:  brute_force_dots_kernel<detail::kSrcQ8Split><<<g_bf, 128>>>(src, d_x, n_in, n_vocab, d_logits); break;
            case detail::kSrcQ6K:      brute_force_dots_kernel<detail::kSrcQ6K><<<g_bf, 128>>>(src, d_x, n_in, n_vocab, d_logits); break;
            case detail::kSrcQ4K:      brute_force_dots_kernel<detail::kSrcQ4K><<<g_bf, 128>>>(src, d_x, n_in, n_vocab, d_logits); break;
            case detail::kSrcQ5K:      brute_force_dots_kernel<detail::kSrcQ5K><<<g_bf, 128>>>(src, d_x, n_in, n_vocab, d_logits); break;
            default:                   brute_force_dots_kernel<detail::kSrcQ8Raw><<<g_bf, 128>>>(src, d_x, n_in, n_vocab, d_logits); break;
        }
        check(cudaDeviceSynchronize(), "sync");

        std::vector<qwen4::RankedLogit> h_out(static_cast<size_t>(T) * stride);
        std::vector<float> h_logits(static_cast<size_t>(T) * n_vocab);
        check(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(qwen4::RankedLogit), cudaMemcpyDeviceToHost), "dl out");
        check(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost), "dl logits");

        for (int t = 0; t < T; ++t) {
            if (T == 16 && t == 15) {
                for (int k = 0; k < stride; ++k) {
                    if (h_out[static_cast<size_t>(t) * stride + k].id != -1) {
                        std::fprintf(stderr, "FAIL %s NaN row expected id=-1 got %d\n", label,
                                     h_out[static_cast<size_t>(t) * stride + k].id);
                        return 3;
                    }
                }
                continue;
            }
            std::vector<std::pair<float, int>> ref(n_vocab);
            for (int r = 0; r < n_vocab; ++r) ref[r] = {h_logits[static_cast<size_t>(t) * n_vocab + r], r};
            std::partial_sort(ref.begin(), ref.begin() + top_k, ref.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            for (int k = 0; k < top_k; ++k) {
                const auto got = h_out[static_cast<size_t>(t) * stride + k];
                if (got.id != ref[k].second || got.score != ref[k].first) {
                    std::fprintf(stderr,
                                 "FAIL %s T=%d t=%d k=%d: got (id=%d, score=%.8g) expected (id=%d, score=%.8g)\n",
                                 label, T, t, k, got.id, got.score, ref[k].second, ref[k].first);
                    return 4;
                }
            }
            for (int k = top_k; k < stride; ++k) {
                if (h_out[static_cast<size_t>(t) * stride + k].id != -1) {
                    std::fprintf(stderr, "FAIL %s T=%d t=%d tail k=%d expected -1\n", label, T, t, k);
                    return 5;
                }
            }
        }
        cudaFree(d_x);
        cudaFree(d_logits);
        cudaFree(d_out);
    }

    bp.free();
    cudaFree(d_raw);
    std::printf("ok   bitplane topk %s (n_in=%d, n_vocab=%d/%d)\n", label, n_in, n_vocab, n_rows);
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("skip: no CUDA device");
        return 77;
    }
    if (!HeadBitplane::supported()) {
        std::puts("skip: requires CUDA sm_80+");
        return 77;
    }
    if (int rc = test_format(kTypeQ8_0, true, 512, 4112, 4099, "Q8_0 split"); rc != 0) return rc;
    if (int rc = test_format(kTypeQ8_0, false, 512, 4112, 4099, "Q8_0 attached"); rc != 0) return rc;
    if (int rc = test_format(kTypeQ6_K, false, 512, 4112, 4099, "Q6_K attached"); rc != 0) return rc;
    if (int rc = test_format(kTypeQ4_K, false, 512, 4112, 4099, "Q4_K attached"); rc != 0) return rc;
    if (int rc = test_format(kTypeQ5_K, false, 512, 4112, 4099, "Q5_K attached"); rc != 0) return rc;
    // Tiny vocab (< kTopKSeedTiles * 16) edge case
    if (int rc = test_format(kTypeQ6_K, false, 256, 96, 85, "Q6_K tiny"); rc != 0) return rc;
    std::puts("head_bitplane_topk_test: OK");
    return 0;
}
