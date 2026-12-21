// qwen4::iq_lowbit::value against ggml's own dequantize_row_* (ggml/src/ggml-quants.c, MIT License, Copyright (c)
// 2023-2024 The ggml authors), copied below with ggml's block structs: on the host and on the GPU, every weight of
// random blocks must be bit-identical.

#include "../src/qwen4/iq_lowbit.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace qwen4;
using namespace qwen4::iq_lowbit;

namespace ref {

constexpr int QK_K = 256;
using ggml_half = uint16_t;

#pragma pack(push, 1)
struct block_iq2_xxs { ggml_half d; uint16_t qs[QK_K / 8]; };
struct block_iq2_xs { ggml_half d; uint16_t qs[QK_K / 8]; uint8_t scales[QK_K / 32]; };
struct block_iq2_s { ggml_half d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t scales[QK_K / 32]; };
struct block_iq3_s {
    ggml_half d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t signs[QK_K / 8]; uint8_t scales[QK_K / 64];
};
struct block_iq1_m { uint8_t qs[QK_K / 8]; uint8_t qh[QK_K / 16]; uint8_t scales[QK_K / 32]; };
#pragma pack(pop)
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_s) == 110 && sizeof(block_iq1_m) == 56);

static const uint64_t iq2xxs_grid[256] = {Q4_IQ2XXS_GRID};
static const uint64_t iq2xs_grid[512] = {Q4_IQ2XS_GRID};
static const uint64_t iq2s_grid[1024] = {Q4_IQ2S_GRID};
static const uint32_t iq3s_grid[512] = {Q4_IQ3S_GRID};
static const uint64_t iq1s_grid[2048] = {Q4_IQ1S_GRID};
static const uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};
constexpr float IQ1S_DELTA = 0.125f;

static uint8_t ksigns_iq2xs(int i) { return uint8_t(signs8(uint32_t(i))); }
static float fp16(ggml_half h) { return half_bits_to_float(h); }

void dequantize_row_iq2_xxs(const block_iq2_xxs* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    uint32_t aux32[2];
    const uint8_t* aux8 = (const uint8_t*) aux32;
    for (int i = 0; i < nb; i++) {
        const float d = fp16(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs((aux32[1] >> 7 * l) & 127);
                for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void dequantize_row_iq2_xs(const block_iq2_xs* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float db[2];
    for (int i = 0; i < nb; i++) {
        const float d = fp16(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (x[i].qs[4 * ib32 + l] & 511));
                const uint8_t signs = ksigns_iq2xs(x[i].qs[4 * ib32 + l] >> 9);
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void dequantize_row_iq2_s(const block_iq2_s* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float db[2];
    for (int i = 0; i < nb; i++) {
        const float d = fp16(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l / 2];
                const uint8_t* grid = (const uint8_t*) (iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
                for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequantize_row_iq3_s(const block_iq3_s* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = fp16(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dequantize_row_iq1_m(const block_iq1_m* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float delta[4];
    uint16_t idx[4];
    for (int i = 0; i < nb; i++) {
        uint16_t sc[4];
        memcpy(sc, x[i].scales, sizeof sc);
        const uint16_t scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float d = fp16(scale);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
            idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
            idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
            idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
            delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 2; ++l) {
                const int8_t* grid = (const int8_t*) (iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t* grid = (const int8_t*) (iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

}  // namespace ref

template <uint32_t Q>
__global__ void decode_kernel(const uint8_t* blocks, float* out, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nb * 256) out[i] = value<Q>(blocks + size_t(i / 256) * block_bytes(Q), i % 256);
}

template <uint32_t Q>
__global__ void decode8_kernel(const uint8_t* blocks, float* out, int nb) {
    const int b = blockIdx.x;
    const int g8 = threadIdx.x;
    if (b < nb && g8 < 32) {
        float db, w[8];
        decode8<Q>(blocks + size_t(b) * block_bytes(Q), g8, db, w);
        float* dst = out + size_t(b) * 256 + g8 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = db * w[j];
    }
}

template <uint32_t Q>
__global__ void unpack16_kernel(const uint8_t* blocks, __half* out, int nb) {
    const int b = blockIdx.x;
    const int g16 = threadIdx.x;
    if (b < nb && g16 < 16) {
        const int k = b * 256 + g16 * 16;
        unpack16<Q>(blocks, k, out + k);
    }
}

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_));                          \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

template <uint32_t Q, typename Ref>
bool check(const char* name, Ref ref_row, std::mt19937& rng) {
    constexpr int nb = 64, bb = block_bytes(Q);
    std::vector<uint8_t> blocks(size_t(nb) * bb);
    for (auto& b : blocks) b = uint8_t(rng());
    // Finite scales: an FP16 d in [2^-14, 2) with a random sign (IQ1_M keeps it in the top nibbles of its scales).
    for (int i = 0; i < nb; ++i) {
        uint8_t* blk = blocks.data() + size_t(i) * bb;
        const uint16_t d = uint16_t((rng() & 0x8000u) | ((1 + rng() % 15) << 10) | (rng() & 1023u));
        if constexpr (Q == QUANT_IQ1_M) {
            for (int k = 0; k < 4; ++k) blk[48 + 2 * k + 1] = uint8_t((blk[48 + 2 * k + 1] & 0x0F) | (((d >> (4 * k)) & 15) << 4));
        } else {
            blk[0] = uint8_t(d);
            blk[1] = uint8_t(d >> 8);
        }
    }
    std::vector<float> want(size_t(nb) * 256), host(want.size()), dev(want.size()), dev8(want.size());
    std::vector<uint16_t> dev16(want.size());
    ref_row(blocks.data(), want.data(), nb * 256);
    for (int i = 0; i < nb * 256; ++i) host[i] = value<Q>(blocks.data() + size_t(i / 256) * bb, i % 256);
    uint8_t* d_blocks;
    float* d_out;
    float* d_out8;
    __half* d_out16;
    CHECK(cudaMalloc(&d_blocks, blocks.size()));
    CHECK(cudaMalloc(&d_out, dev.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_out8, dev8.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_out16, dev16.size() * sizeof(__half)));
    CHECK(cudaMemcpy(d_blocks, blocks.data(), blocks.size(), cudaMemcpyHostToDevice));
    decode_kernel<Q><<<nb, 256>>>(d_blocks, d_out, nb);
    decode8_kernel<Q><<<nb, 32>>>(d_blocks, d_out8, nb);
    unpack16_kernel<Q><<<nb, 16>>>(d_blocks, d_out16, nb);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(dev.data(), d_out, dev.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(dev8.data(), d_out8, dev8.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(dev16.data(), d_out16, dev16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(d_blocks));
    CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_out8));
    CHECK(cudaFree(d_out16));
    int bad_host = 0, bad_dev = 0, bad_dev8 = 0, bad_dev16 = 0, first = -1;
    for (size_t i = 0; i < want.size(); ++i) {
        const bool h = std::memcmp(&host[i], &want[i], sizeof(float)) != 0;
        const bool g = std::memcmp(&dev[i], &want[i], sizeof(float)) != 0;
        const bool g8 = std::memcmp(&dev8[i], &want[i], sizeof(float)) != 0;
        const __half want_h = __float2half_rn(want[i]);
        uint16_t want_h_bits;
        std::memcpy(&want_h_bits, &want_h, sizeof(uint16_t));
        const bool g16 = dev16[i] != want_h_bits;
        bad_host += h;
        bad_dev += g;
        bad_dev8 += g8;
        bad_dev16 += g16;
        if ((h || g || g8 || g16) && first < 0) first = int(i);
    }
    const bool ok = !bad_host && !bad_dev && !bad_dev8 && !bad_dev16;
    std::printf("[%s] %-7s %d weights: host %d, GPU %d, decode8 %d, unpack16 %d differ from ggml\n",
                ok ? "PASS" : "FAIL", name, nb * 256, bad_host, bad_dev, bad_dev8, bad_dev16);
    if (!ok) {
        std::printf("  first at %d: ggml %.9g host %.9g GPU %.9g decode8 %.9g\n",
                    first, want[first], host[first], dev[first], dev8[first]);
    }
    return ok;
}

#if defined(STRATA_USE_HIP) && !defined(QWEN4_NO_RDNA4_WMMA)
__global__ void check_iq_signs_kernel(unsigned* errors) {
#if QWEN4_DEVICE_RDNA4_WMMA
    // Cover every nonzero magnitude in every byte, including unequal
    // neighbors, and all sign bytes (the upper nibble must be ignored).
    uint32_t grid = 0;
    for (unsigned j = 0; j < 4; ++j)
        grid |= (1u + (blockIdx.x + 31u * j) % 127u) << (8 * j);
    if (sign_u8x4_i8<true>(grid, threadIdx.x) != sign_u8x4_i8(grid, threadIdx.x))
        atomicAdd(errors, 1u);
#endif
}

__global__ void check_iq3_groups_kernel(const uint8_t* blocks, unsigned* errors) {
#if QWEN4_DEVICE_RDNA4_WMMA
    const uint8_t* blk = blocks + blockIdx.x * block_bytes(QUANT_IQ3_S);
    const int group = threadIdx.x;
    const auto g = decode32_iq3_s(blk, group);
    for (int i = 0; i < 4; ++i) {
        float db, delta;
        int32_t a, b;
        decode8_i8<QUANT_IQ3_S>(blk, group * 4 + i, db, a, b, delta);
        if (__float_as_uint(g.scale) != __float_as_uint(db) || g.w[2 * i] != a || g.w[2 * i + 1] != b)
            atomicAdd(errors, 1u);
    }
#endif
}

bool check_iq3_groups() {
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) return true;
    constexpr int nb = 128, bb = block_bytes(QUANT_IQ3_S);
    std::vector<uint8_t> data(nb * bb);
    for (int i = 0; i < nb; ++i) {
        auto* blk = data.data() + i * bb;
        blk[0] = uint8_t(i);
        blk[1] = (i & 1) ? 0xbc : 0x3c;
        for (int j = 0; j < 4; ++j) blk[106 + j] = uint8_t(17 * i + 31 * j);
        for (int j = 0; j < 64; ++j) {
            // Odd multiplier permutes all 512 indices x 16 sign nibbles.
            const int v = ((i * 64 + j) * 1237) & 8191;
            blk[2 + j] = uint8_t(v);
            blk[66 + j / 8] |= ((v >> 8) & 1) << (j % 8);
            blk[74 + j / 2] |= (v >> 9) << (4 * (j % 2));
        }
    }
    uint8_t* blocks;
    unsigned* errors;
    CHECK(cudaMalloc(&blocks, data.size()));
    CHECK(cudaMemcpy(blocks, data.data(), data.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&errors, sizeof(unsigned)));
    CHECK(cudaMemset(errors, 0, sizeof(unsigned)));
    check_iq_signs_kernel<<<127, 256>>>(errors);
    CHECK(cudaGetLastError());
    check_iq3_groups_kernel<<<nb, 8>>>(blocks, errors);
    CHECK(cudaGetLastError());
    unsigned bad;
    CHECK(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(errors));
    CHECK(cudaFree(blocks));
    std::printf("[%s] IQ signs and IQ3_S decode32 vs decode8, %u mismatches\n", bad ? "FAIL" : "PASS", bad);
    return bad == 0;
}
#endif

// Every combination of four IQ4_NL indices, with unrelated data in the high nibbles.
__global__ void check_iq4_pack_kernel(unsigned* errors) {
    const unsigned indices = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t q = 0xa0f03080u, expected = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned idx = (indices >> (4 * i)) & 15u;
        q |= idx << (8 * i);
        expected |= uint32_t(uint8_t(kIQ4NLValues[idx])) << (8 * i);
    }
    if (uint32_t(pack_iq4nl_4(q)) != expected) atomicAdd(errors, 1u);
}

bool check_iq4_pack() {
    unsigned* errors;
    CHECK(cudaMalloc(&errors, sizeof(unsigned)));
    CHECK(cudaMemset(errors, 0, sizeof(unsigned)));
    check_iq4_pack_kernel<<<256, 256>>>(errors);
    CHECK(cudaGetLastError());
    unsigned bad;
    CHECK(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(errors));
    std::printf("[%s] IQ4_XS  65536 packed groups, %u differ from the IQ4_NL table\n", bad ? "FAIL" : "PASS", bad);
    return bad == 0;
}

int main() {
    std::mt19937 rng(1234);
    bool ok = check_iq4_pack();
#if defined(STRATA_USE_HIP) && !defined(QWEN4_NO_RDNA4_WMMA)
    ok &= check_iq3_groups();
#endif
    ok &= check<QUANT_IQ2_XXS>("IQ2_XXS", [](const uint8_t* b, float* y, int k) {
        ref::dequantize_row_iq2_xxs(reinterpret_cast<const ref::block_iq2_xxs*>(b), y, k);
    }, rng);
    ok &= check<QUANT_IQ2_XS>("IQ2_XS", [](const uint8_t* b, float* y, int k) {
        ref::dequantize_row_iq2_xs(reinterpret_cast<const ref::block_iq2_xs*>(b), y, k);
    }, rng);
    ok &= check<QUANT_IQ2_S>("IQ2_S", [](const uint8_t* b, float* y, int k) {
        ref::dequantize_row_iq2_s(reinterpret_cast<const ref::block_iq2_s*>(b), y, k);
    }, rng);
    ok &= check<QUANT_IQ3_S>("IQ3_S", [](const uint8_t* b, float* y, int k) {
        ref::dequantize_row_iq3_s(reinterpret_cast<const ref::block_iq3_s*>(b), y, k);
    }, rng);
    ok &= check<QUANT_IQ1_M>("IQ1_M", [](const uint8_t* b, float* y, int k) {
        ref::dequantize_row_iq1_m(reinterpret_cast<const ref::block_iq1_m*>(b), y, k);
    }, rng);
    return ok ? 0 : 1;
}
