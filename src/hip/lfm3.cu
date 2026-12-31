#include "lfm3.hpp"
#include "ik2/gguf_reader.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tintero::lfm3 {
namespace {

constexpr uint32_t kTypeF32 = 0;
constexpr uint32_t kTypeQ8_0 = 8;

void check_hip(hipError_t status, const char* what) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string("LFM3: HIP ") + what + ": " + hipGetErrorString(status));
}

// Exact IEEE binary16 -> float conversion (same value as __half2float).
__host__ __device__ __forceinline__ float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) & 1u;
    const uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) {
            union { uint32_t u; float f; } cvt;
            cvt.u = sign << 31;
            return cvt.f;
        }
        const float v = static_cast<float>(mant) * 5.9604644775390625e-8f; // mant * 2^-24
        return sign ? -v : v;
    }
    uint32_t bits;
    if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

__device__ __forceinline__ float unpack_row_elem(uint32_t type, const uint8_t* row, int j) {
    if (type == kTypeQ8_0) {
        const uint8_t* block = row + static_cast<size_t>(j >> 5) * 34;
        const uint16_t h = static_cast<uint16_t>(block[0] | (static_cast<uint16_t>(block[1]) << 8));
        const float scale = half_bits_to_float(h);
        return scale * static_cast<float>(static_cast<int8_t>(block[2 + (j & 31)]));
    }
    const uint8_t* p = row + static_cast<size_t>(j) * 4;
    union { uint32_t u; float f; } cvt;
    cvt.u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    return cvt.f;
}

__device__ __forceinline__ float load_weight_elem(uint32_t type, const uint8_t* w,
                                                  size_t row_bytes, int row, int k) {
    const uint8_t* base = w + static_cast<size_t>(row) * row_bytes;
    if (type == kTypeQ8_0) {
        const uint8_t* block = base + static_cast<size_t>(k >> 5) * 34;
        const uint16_t h = static_cast<uint16_t>(block[0] | (static_cast<uint16_t>(block[1]) << 8));
        const float scale = half_bits_to_float(h);
        return scale * static_cast<float>(static_cast<int8_t>(block[2 + (k & 31)]));
    }
    const uint8_t* p = base + static_cast<size_t>(k) * 4;
    union { uint32_t u; float f; } cvt;
    cvt.u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    return cvt.f;
}

// ---------------------------------------------------------------------------
// Kernels

constexpr int kGemmBM = 64;
constexpr int kGemmBN = 64;
constexpr int kGemmBK = 32;
constexpr int kGemmThreads = 256;

// C[M, rows] = A[M, width] * W[rows, width]^T with weights dequantized in-kernel.
// Blocks tile 64 tokens x 64 rows so every weight tile is reused by up to 64
// tokens; the BK=32 chunks match Q8_0 block boundaries.  Accumulation order is
// fixed (k ascending, one FP32 accumulator per output).
__global__ __launch_bounds__(kGemmThreads) void gemm_kernel(
    const float* __restrict__ A, const uint8_t* __restrict__ W, uint32_t type,
    int width, int rows, size_t row_bytes, float* __restrict__ C, int M) {
    __shared__ float sA[kGemmBM][kGemmBK + 1];
    __shared__ float sB[kGemmBN][kGemmBK + 1];
    const int tid = threadIdx.x;
    const int ty = tid >> 4; // 0..15
    const int tx = tid & 15; // 0..15
    const int row0 = blockIdx.x * kGemmBN;
    const int tok0 = blockIdx.y * kGemmBM;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < width; k0 += kGemmBK) {
        for (int idx = tid; idx < kGemmBM * kGemmBK; idx += kGemmThreads) {
            const int t = idx / kGemmBK;
            const int k = idx % kGemmBK;
            const int gt = tok0 + t;
            const int gk = k0 + k;
            sA[t][k] = (gt < M && gk < width) ? A[static_cast<size_t>(gt) * width + gk] : 0.0f;
        }
        for (int idx = tid; idx < kGemmBN * kGemmBK; idx += kGemmThreads) {
            const int r = idx / kGemmBK;
            const int k = idx % kGemmBK;
            const int gr = row0 + r;
            const int gk = k0 + k;
            float v = 0.0f;
            if (gr < rows && gk < width) v = load_weight_elem(type, W, row_bytes, gr, gk);
            sB[r][k] = v;
        }
        __syncthreads();
        // Out-of-range rows/tokens are zero-padded in shared memory, so the
        // inner loop is branch-free (adding 0.0f leaves the accumulator exact).
#pragma unroll 4
        for (int kk = 0; kk < kGemmBK; ++kk) {
            float a[4];
            float b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[ty + i * 16][kk];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[tx + j * 16][kk];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + ty + i * 16;
        if (gt >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = row0 + tx + j * 16;
            if (gr < rows) C[static_cast<size_t>(gt) * rows + gr] = acc[i][j];
        }
    }
}

constexpr int kNormThreads = 256;

__global__ __launch_bounds__(kNormThreads) void rms_norm_kernel(
    const float* __restrict__ src, const float* __restrict__ gamma, float* __restrict__ dst,
    int width, float eps) {
    __shared__ float sums[kNormThreads];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x = src + static_cast<size_t>(t) * width;
    float partial = 0.0f;
    for (int j = tid; j < width; j += kNormThreads) {
        const float v = x[j];
        partial += v * v;
    }
    sums[tid] = partial;
    __syncthreads();
    for (int s = kNormThreads / 2; s > 0; s >>= 1) {
        if (tid < s) sums[tid] += sums[tid + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sums[0] / static_cast<float>(width) + eps);
    float* y = dst + static_cast<size_t>(t) * width;
    for (int j = tid; j < width; j += kNormThreads) y[j] = (x[j] * inv) * gamma[j];
}

__global__ __launch_bounds__(kNormThreads) void rms_norm_add_kernel(
    const float* __restrict__ src, const float* residual,
    const float* __restrict__ gamma, float* dst, int width, float eps) {
    // residual and dst alias when the residual update is done in place
    // (hidden.ptr is passed for both), so neither parameter is __restrict__.
    __shared__ float sums[kNormThreads];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x = src + static_cast<size_t>(t) * width;
    float partial = 0.0f;
    for (int j = tid; j < width; j += kNormThreads) {
        const float v = x[j];
        partial += v * v;
    }
    sums[tid] = partial;
    __syncthreads();
    for (int s = kNormThreads / 2; s > 0; s >>= 1) {
        if (tid < s) sums[tid] += sums[tid + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sums[0] / static_cast<float>(width) + eps);
    float* y = dst + static_cast<size_t>(t) * width;
    const float* r = residual + static_cast<size_t>(t) * width;
    for (int j = tid; j < width; j += kNormThreads) y[j] = r[j] + (x[j] * inv) * gamma[j];
}

__global__ __launch_bounds__(128) void qk_norm_kernel(
    float* __restrict__ qbuf, float* __restrict__ kbuf,
    const float* __restrict__ qgamma, const float* __restrict__ kgamma,
    int heads, int kv_heads, int dim, float eps) {
    __shared__ float sums[128];
    const int group = blockIdx.x;
    const int t = group / (heads + kv_heads);
    const int hg = group % (heads + kv_heads);
    const bool query = hg < heads;
    const int local_h = query ? hg : hg - heads;
    const int width = heads * dim;
    const int kv_width = kv_heads * dim;
    float* x = query ? qbuf + static_cast<size_t>(t) * width + static_cast<size_t>(local_h) * dim
                     : kbuf + static_cast<size_t>(t) * kv_width + static_cast<size_t>(local_h) * dim;
    const float* gamma = query ? qgamma : kgamma;
    const int tid = threadIdx.x;
    float partial = 0.0f;
    for (int j = tid; j < dim; j += 128) {
        const float v = x[j];
        partial += v * v;
    }
    sums[tid] = partial;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sums[tid] += sums[tid + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sums[0] / static_cast<float>(dim) + eps);
    for (int j = tid; j < dim; j += 128) x[j] = (x[j] * inv) * gamma[j];
}

__global__ void rope_kernel(float* __restrict__ qbuf, float* __restrict__ kbuf,
                            const float* __restrict__ inv_freq, int pairs,
                            int tokens, int heads, int kv_heads, int dim) {
    const int half = dim / 2;
    const size_t total = static_cast<size_t>(tokens) * (heads + kv_heads) * pairs;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = static_cast<int>(idx % pairs);
    const size_t tmp = idx / pairs;
    const int hg = static_cast<int>(tmp % (heads + kv_heads));
    const int t = static_cast<int>(tmp / (heads + kv_heads));
    const bool query = hg < heads;
    const int local_h = query ? hg : hg - heads;
    float* x = query ? qbuf + static_cast<size_t>(t) * heads * dim + static_cast<size_t>(local_h) * dim
                     : kbuf + static_cast<size_t>(t) * kv_heads * dim + static_cast<size_t>(local_h) * dim;
    const float angle = static_cast<float>(t) * inv_freq[p];
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float a = x[p];
    const float b = x[p + half];
    x[p] = a * c - b * s;
    x[p + half] = b * c + a * s;
}

struct WorkItem {
    int q_base;
    int q_count;
    int k1_start;
    int k1_end;
    int k2_start;
    int k2_end;
};

constexpr int kAttnQPT = 16;
constexpr int kAttnBK = 16;
constexpr int kAttnThreads = kAttnQPT * 32;

// One warp per query token; all warps in a block share one head and a common
// key union so each loaded key tile is reused by up to 16 queries.  Online
// softmax accumulates in a fixed key order; no cross-query state exists.
// qbuf and out alias (attention writes its result back into qbuf), so neither
// parameter is __restrict__.
__global__ __launch_bounds__(kAttnThreads) void attention_kernel(
    const float* qbuf, const float* __restrict__ kbuf,
    const float* __restrict__ vbuf, const float* __restrict__ gate,
    float* out, const WorkItem* __restrict__ work,
    int heads, int kv_heads, int dim, int window, int full_flag) {
    __shared__ float sK[kAttnBK * 128];
    __shared__ float sV[kAttnBK * 128];
    const int bid = blockIdx.x;
    const int wi = bid / heads;
    const int h = bid - wi * heads;
    const WorkItem w = work[wi];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool active = warp < w.q_count;
    const int t = w.q_base + (active ? warp : 0);
    const int repeat = heads / kv_heads;
    const int kvh = h / repeat;
    const int R = (dim + 31) >> 5;
    const float scale = 1.0f / sqrtf(static_cast<float>(dim));
    const float neg_inf = -INFINITY;

    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const float* qp = qbuf + static_cast<size_t>(t) * (heads * dim) + static_cast<size_t>(h) * dim;
        for (int r = 0; r < R; ++r) {
            const int d = lane + r * 32;
            if (d < dim) qreg[r] = qp[d];
        }
    }
    float m = neg_inf;
    float l = 0.0f;

    for (int seg = 0; seg < 2; ++seg) {
        const int istart = seg == 0 ? w.k1_start : w.k2_start;
        const int iend = seg == 0 ? w.k1_end : w.k2_end;
        for (int k0 = istart; k0 < iend; k0 += kAttnBK) {
            int nk = iend - k0;
            if (nk > kAttnBK) nk = kAttnBK;
            const int kv_plane = kv_heads * dim;
            for (int idx = threadIdx.x; idx < nk * dim * 2; idx += kAttnThreads) {
                const bool is_v = idx >= nk * dim;
                const int rem = is_v ? idx - nk * dim : idx;
                const int kk = rem / dim;
                const int d = rem - kk * dim;
                const int gk = k0 + kk;
                const float* src = (is_v ? vbuf : kbuf) +
                                   static_cast<size_t>(gk) * kv_plane +
                                   static_cast<size_t>(kvh) * dim;
                const float val = src[d];
                if (is_v) sV[kk * dim + d] = val;
                else sK[kk * dim + d] = val;
            }
            __syncthreads();
            for (int kk = 0; kk < nk; ++kk) {
                const int k = k0 + kk;
                const bool allowed = full_flag ? true : (k <= t && (t - k) < window);
                float partial = 0.0f;
                if (active && allowed) {
                    for (int r = 0; r < R; ++r) {
                        const int d = lane + r * 32;
                        if (d < dim) partial += qreg[r] * sK[kk * dim + d];
                    }
                }
                // Every lane of the 32-lane warp participates in the shuffle;
                // inactive or disallowed lanes carry a neutral 0.0f partial.
                for (int off = 16; off > 0; off >>= 1)
                    partial += __shfl_xor_sync(0xffffffffffffffffull, partial, off);
                if (!(active && allowed)) continue;
                const float score = partial * scale;
                if (score > m) {
                    const float alpha = (m == neg_inf) ? 0.0f : expf(m - score);
                    l = l * alpha + 1.0f;
                    for (int r = 0; r < R; ++r) {
                        const int d = lane + r * 32;
                        const float vv = (d < dim) ? sV[kk * dim + d] : 0.0f;
                        acc[r] = acc[r] * alpha + vv;
                    }
                    m = score;
                } else {
                    const float wt = expf(score - m);
                    l += wt;
                    for (int r = 0; r < R; ++r) {
                        const int d = lane + r * 32;
                        const float vv = (d < dim) ? sV[kk * dim + d] : 0.0f;
                        acc[r] += wt * vv;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        const float g = 1.0f / (1.0f + expf(-gate[static_cast<size_t>(t) * heads + h]));
        const float inv = (l > 0.0f) ? g / l : 0.0f;
        float* op = out + static_cast<size_t>(t) * (heads * dim) + static_cast<size_t>(h) * dim;
        for (int r = 0; r < R; ++r) {
            const int d = lane + r * 32;
            if (d < dim) op[d] = acc[r] * inv;
        }
    }
}

__global__ void shortconv_kernel(const float* __restrict__ linear,
                                 const float* __restrict__ convw, float* __restrict__ out,
                                 int T, int dim, int k) {
    const size_t total = static_cast<size_t>(T) * dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / dim);
    const int c = static_cast<int>(idx % dim);
    const float* row = linear + static_cast<size_t>(t) * (3 * dim);
    float sum = 0.0f;
    for (int tap = 0; tap < k; ++tap) {
        const int s = t - (k - 1) + tap;
        if (s >= 0) {
            const float* lr = linear + static_cast<size_t>(s) * (3 * dim);
            const float g = lr[c] * lr[2 * dim + c];
            sum += convw[static_cast<size_t>(c) * k + tap] * g;
        }
    }
    out[idx] = row[dim + c] * sum;
}

__global__ void silu_mul_kernel(float* __restrict__ gate, const float* __restrict__ up,
                                size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float x = gate[idx];
    const float u = up[idx];
    gate[idx] = (x / (1.0f + expf(-x))) * u;
}

__global__ void embed_kernel(const uint8_t* __restrict__ W, uint32_t type, size_t row_bytes,
                             const int* __restrict__ tokens, float* __restrict__ out,
                             int T, int dim) {
    const size_t total = static_cast<size_t>(T) * dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / dim);
    const int j = static_cast<int>(idx % dim);
    const uint8_t* row = W + static_cast<size_t>(tokens[t]) * row_bytes;
    out[idx] = unpack_row_elem(type, row, j);
}

__global__ void gather_kernel(const float* __restrict__ src, const int* __restrict__ slots,
                              float* __restrict__ out, int S, int dim) {
    const size_t total = static_cast<size_t>(S) * dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int s = static_cast<int>(idx / dim);
    const int j = static_cast<int>(idx % dim);
    out[idx] = src[static_cast<size_t>(slots[s]) * dim + j];
}

int64_t meta_int(const strata::GgufFile& file, const std::string& key) {
    const auto* v = file.get(key);
    if (!v || !v->is_num() || v->type == strata::MetaType::F32 || v->type == strata::MetaType::F64)
        throw std::runtime_error("LFM3: missing or non-integer metadata " + key);
    return static_cast<int64_t>(v->u);
}

double meta_num(const strata::GgufFile& file, const std::string& key) {
    const auto* v = file.get(key);
    if (!v || !v->is_num()) throw std::runtime_error("LFM3: missing numeric metadata " + key);
    return v->num();
}

double meta_num_or(const strata::GgufFile& file, const std::string& key, double fallback) {
    const auto* v = file.get(key);
    if (!v) return fallback;
    if (!v->is_num()) throw std::runtime_error("LFM3: non-numeric metadata " + key);
    return v->num();
}

std::vector<int64_t> meta_ints(const strata::GgufFile& file, const std::string& key) {
    const auto* v = file.get(key);
    if (!v) throw std::runtime_error("LFM3: missing metadata " + key);
    std::vector<int64_t> out;
    if (v->type == strata::MetaType::ARRAY) {
        out.reserve(v->items.size());
        for (const auto& item : v->items) {
            if (item.type == strata::MetaType::BOOL) out.push_back(item.u ? 1 : 0);
            else if (item.is_num()) out.push_back(static_cast<int64_t>(item.u));
            else throw std::runtime_error("LFM3: non-integer array metadata " + key);
        }
        if (out.size() != v->count)
            throw std::runtime_error("LFM3: array metadata too long for " + key);
    } else if (v->is_num() && v->type != strata::MetaType::F32 && v->type != strata::MetaType::F64) {
        out.push_back(static_cast<int64_t>(v->u));
    } else {
        throw std::runtime_error("LFM3: expected integer array metadata " + key);
    }
    return out;
}

void write_f32_file(const std::filesystem::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("LFM3: cannot open dump file " + path.string());
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!out) throw std::runtime_error("LFM3: write failed for " + path.string());
}

template <typename T>
struct DevBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuffer() = default;
    DevBuffer(const DevBuffer&) = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;
    ~DevBuffer() {
        if (ptr) (void)hipFree(ptr);
    }
    void ensure(size_t n) {
        if (n <= count) return;
        if (ptr) {
            check_hip(hipFree(ptr), "hipFree");
            ptr = nullptr;
            count = 0;
        }
        check_hip(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "hipMalloc");
        count = n;
    }
    size_t bytes() const { return count * sizeof(T); }
};

struct Weight {
    const strata::TensorInfo* info = nullptr;
    const uint8_t* host = nullptr;
    uint8_t* device = nullptr;
    uint32_t type = 0;
    size_t width = 0;
    size_t rows = 1;
    size_t row_bytes = 0;
    size_t total_bytes = 0;

    Weight() = default;
    Weight(const Weight&) = delete;
    Weight& operator=(const Weight&) = delete;
    ~Weight() {
        if (device) (void)hipFree(device);
    }
};

enum class Kind { Conv, Full, Swa };

struct Layer {
    Kind kind = Kind::Conv;
    const Weight* attn_norm = nullptr;
    const Weight* post_attn_norm = nullptr;
    const Weight* ffn_norm = nullptr;
    const Weight* post_ffn_norm = nullptr;
    const Weight* ffn_gate = nullptr;
    const Weight* ffn_up = nullptr;
    const Weight* ffn_down = nullptr;
    const Weight* conv = nullptr;
    const Weight* in_proj = nullptr;
    const Weight* out_proj = nullptr;
    const Weight* q = nullptr;
    const Weight* k = nullptr;
    const Weight* v = nullptr;
    const Weight* o = nullptr;
    const Weight* gate = nullptr;
    const Weight* q_norm = nullptr;
    const Weight* k_norm = nullptr;
};

void check_project_weight(const Weight& w, size_t width, size_t rows, const std::string& what) {
    if (w.width != width || w.rows != rows)
        throw std::runtime_error("LFM3: " + what + " has shape " + std::to_string(w.width) + "x" +
                                 std::to_string(w.rows) + ", expected " + std::to_string(width) + "x" +
                                 std::to_string(rows));
    if (w.type != kTypeQ8_0 && w.type != kTypeF32)
        throw std::runtime_error("LFM3: " + what + " must be Q8_0 or F32");
    if (w.type == kTypeQ8_0 && w.width % 32)
        throw std::runtime_error("LFM3: " + what + " Q8_0 width must be a multiple of 32");
    if (w.rows > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        w.width > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("LFM3: " + what + " dimensions exceed int range");
}

void check_vector_weight(const Weight& w, size_t n, const std::string& what) {
    if (w.row_bytes * w.rows != n * sizeof(float))
        throw std::runtime_error("LFM3: " + what + " must have " + std::to_string(n) + " F32 values");
    if (w.info->type != kTypeF32)
        throw std::runtime_error("LFM3: " + what + " must be F32");
}

} // namespace

struct Lfm3Engine::Impl {
    std::string path;
    std::unique_ptr<strata::GgufFile> file;
    std::string device_name;
    size_t global_mem_bytes = 0;
    std::unordered_map<std::string, std::unique_ptr<Weight>> weights;
    std::vector<Layer> layers;
    const Weight* token_embd = nullptr;
    const Weight* output_norm = nullptr;
    const Weight* rope_freqs = nullptr;

    size_t dim = 0, ff = 0, n_layers = 0, heads = 0, kv_heads = 0, head_dim = 0;
    size_t vocab = 0, context_length = 0;
    size_t conv_kernel = 0, window = 0;
    float norm_eps = 0.0f;
    float rope_full = 0.0f, rope_swa = 0.0f;
    size_t active_pairs_full = 0, active_pairs_swa = 0;

    DevBuffer<float> inv_freq_full, inv_freq_swa;
    DevBuffer<float> hidden, norm, linear, up, mixout, qbuf, kbuf, vbuf, gatebuf, slot_hidden, logits;
    DevBuffer<int> tokens_dev, slots_dev;
    DevBuffer<WorkItem> full_work, swa_work;

    std::filesystem::path dump_logits_dir, dump_hidden_dir;
    std::string current_rid;
    int current_set = 0;
    bool memory_report = false;
    size_t weights_bytes = 0;
    size_t peak_scratch_bytes = 0;

    size_t scratch_bytes() const {
        size_t total = 0;
        auto add = [&](const auto& buf) { total += buf.bytes(); };
        add(hidden); add(norm); add(linear); add(up); add(mixout);
        add(qbuf); add(kbuf); add(vbuf); add(gatebuf); add(slot_hidden); add(logits);
        add(tokens_dev); add(slots_dev); add(full_work); add(swa_work);
        return total;
    }

    void init_device() {
        int count = 0;
        const hipError_t status = hipGetDeviceCount(&count);
        if (status != hipSuccess)
            throw std::runtime_error(std::string("LFM3: no usable HIP GPU (this engine has no CPU mode): ") +
                                     hipGetErrorString(status));
        if (count <= 0)
            throw std::runtime_error("LFM3: no usable HIP GPU (this engine has no CPU mode): hipGetDeviceCount returned 0");
        check_hip(hipSetDevice(0), "hipSetDevice");
        hipDeviceProp_t prop{};
        check_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
        device_name = prop.name;
        global_mem_bytes = static_cast<size_t>(prop.totalGlobalMem);
    }

    explicit Impl(const std::string& path_) : path(path_) {
        const auto* logits_dir = std::getenv("TINTERO_LFM3_DUMP_LOGITS_DIR");
        if (logits_dir && *logits_dir) dump_logits_dir = logits_dir;
        const auto* hidden_dir = std::getenv("TINTERO_LFM3_DUMP_HIDDEN_DIR");
        if (hidden_dir && *hidden_dir) dump_hidden_dir = hidden_dir;
        const auto* report = std::getenv("TINTERO_LFM3_MEMORY_REPORT");
        memory_report = report && *report && std::string_view(report) != "0";

        init_device();
        file = std::make_unique<strata::GgufFile>(path);
        const auto* arch = file->get("general.architecture");
        if (!arch || arch->type != strata::MetaType::STRING || arch->s != "lfm3")
            throw std::runtime_error("LFM3: expected a GGUF with general.architecture=lfm3");
        if (file->get("split.count") && meta_int(*file, "split.count") > 1)
            throw std::runtime_error("LFM3: split GGUF is not supported");

        n_layers = static_cast<size_t>(meta_int(*file, "lfm3.block_count"));
        dim = static_cast<size_t>(meta_int(*file, "lfm3.embedding_length"));
        ff = static_cast<size_t>(meta_int(*file, "lfm3.feed_forward_length"));
        heads = static_cast<size_t>(meta_int(*file, "lfm3.attention.head_count"));
        head_dim = static_cast<size_t>(meta_int(*file, "lfm3.attention.key_length"));
        const auto value_length = static_cast<size_t>(meta_int(*file, "lfm3.attention.value_length"));
        if (value_length != head_dim) throw std::runtime_error("LFM3: key/value head lengths differ");
        const int64_t context_length_i = meta_int(*file, "lfm3.context_length");
        conv_kernel = static_cast<size_t>(meta_int(*file, "lfm3.shortconv.l_cache"));
        const int64_t window_i = meta_int(*file, "lfm3.attention.sliding_window");
        context_length = static_cast<size_t>(context_length_i);
        window = static_cast<size_t>(window_i);
        norm_eps = static_cast<float>(meta_num(*file, "lfm3.attention.layer_norm_rms_epsilon"));
        rope_full = static_cast<float>(meta_num(*file, "lfm3.rope.freq_base"));
        rope_swa = static_cast<float>(meta_num_or(*file, "lfm3.rope.freq_base_swa", rope_full));
        if (window_i <= 0 || window_i > context_length_i ||
            window_i > static_cast<int64_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("LFM3: invalid lfm3.attention.sliding_window metadata");
        if (!n_layers || !dim || !ff || !heads || !head_dim || !context_length || !conv_kernel ||
            !window || !(norm_eps > 0.0f) || !(rope_full > 0.0f) || !(rope_swa > 0.0f))
            throw std::runtime_error("LFM3: invalid model hyperparameters");
        if (head_dim > 128 || head_dim % 2)
            throw std::runtime_error("LFM3: unsupported head_dim (must be even and <= 128)");

        // Map every tensor; upload only tensors referenced by the LFM3 text backbone.
        std::unordered_map<std::string, const strata::TensorInfo*> infos;
        for (const auto& t : file->tensors()) infos.emplace(t.name, &t);
        if (infos.find("output.weight") != infos.end())
            throw std::runtime_error("LFM3: unsupported untied output.weight (tied token_embd head required)");
        for (const auto& [name, info] : infos) {
            (void)info;
            if (name.find("shortconv") != std::string::npos &&
                name.find("bias") != std::string::npos)
                throw std::runtime_error("LFM3: unsupported shortconv bias tensor " + name);
        }

        auto upload = [&](const std::string& name) -> const Weight* {
            auto it = weights.find(name);
            if (it != weights.end()) return it->second.get();
            const auto found = infos.find(name);
            if (found == infos.end())
                throw std::runtime_error("LFM3: missing tensor " + name);
            const auto* info = found->second;
            if (info->shape.empty()) throw std::runtime_error("LFM3: tensor has zero dimensions: " + name);
            int elems = 0, bytes = 0;
            if (!strata::block_geometry(info->type, elems, bytes))
                throw std::runtime_error("LFM3: unsupported tensor type for " + name + " (" +
                                         info->type_name() + ")");
            if (info->shape[0] % uint64_t(elems))
                throw std::runtime_error("LFM3: unsupported row width for " + name);
            auto w = std::make_unique<Weight>();
            w->info = info;
            w->host = file->tensor_data(*info);
            w->type = info->type;
            w->width = static_cast<size_t>(info->shape[0]);
            w->rows = 1;
            for (size_t i = 1; i < info->shape.size(); ++i) {
                if (!info->shape[i] || w->rows > std::numeric_limits<size_t>::max() / info->shape[i])
                    throw std::runtime_error("LFM3: invalid tensor shape for " + name);
                w->rows *= static_cast<size_t>(info->shape[i]);
            }
            w->row_bytes = w->width / size_t(elems) * size_t(bytes);
            if (w->rows > std::numeric_limits<size_t>::max() / w->row_bytes)
                throw std::runtime_error("LFM3: tensor size overflow for " + name);
            w->total_bytes = w->rows * w->row_bytes;
            const auto available = file->file_size() - file->data_start();
            if (info->offset > available || w->total_bytes > available - info->offset)
                throw std::runtime_error("LFM3: tensor extends past end of GGUF: " + name);
            check_hip(hipMalloc(reinterpret_cast<void**>(&w->device), w->total_bytes), "hipMalloc(weight)");
            check_hip(hipMemcpy(w->device, w->host, w->total_bytes, hipMemcpyHostToDevice),
                      "hipMemcpy(weight)");
            const Weight* ptr = w.get();
            weights.emplace(name, std::move(w));
            return ptr;
        };

        token_embd = upload("token_embd.weight");
        if (token_embd->width != dim)
            throw std::runtime_error("LFM3: token_embd width mismatch");
        if (token_embd->type != kTypeQ8_0 && token_embd->type != kTypeF32)
            throw std::runtime_error("LFM3: token_embd must be Q8_0 or F32");
        if (token_embd->type == kTypeQ8_0 && token_embd->width % 32)
            throw std::runtime_error("LFM3: token_embd Q8_0 width must be a multiple of 32");
        if (head_dim * heads != dim) throw std::runtime_error("LFM3: embedding_length != heads*head_dim");
        vocab = token_embd->rows;
        output_norm = upload("output_norm.weight");
        check_vector_weight(*output_norm, dim, "output_norm.weight");

        if (infos.find("rope_freqs.weight") == infos.end())
            throw std::runtime_error("LFM3: rope_freqs.weight is required (partial RoPE mask)");
        rope_freqs = upload("rope_freqs.weight");
        check_vector_weight(*rope_freqs, head_dim / 2, "rope_freqs.weight");

        const auto layer_types_kv = meta_ints(*file, "lfm3.attention.head_count_kv");
        const auto swa_pattern = meta_ints(*file, "lfm3.attention.sliding_window_pattern");
        if (layer_types_kv.size() != n_layers)
            throw std::runtime_error("LFM3: attention.head_count_kv length mismatch");
        if (swa_pattern.size() != n_layers)
            throw std::runtime_error("LFM3: attention.sliding_window_pattern length mismatch");
        kv_heads = 0;
        for (int64_t v : layer_types_kv)
            if (v > 0) {
                kv_heads = static_cast<size_t>(v);
                break;
            }
        if (!kv_heads || heads % kv_heads)
            throw std::runtime_error("LFM3: invalid attention head counts");

        active_pairs_full = head_dim / 2;
        {
            const auto* host = reinterpret_cast<const float*>(rope_freqs->host);
            size_t active = 0;
            while (active < head_dim / 2 && host[active] == 1.0f) ++active;
            for (size_t p = active; p < head_dim / 2; ++p)
                if (!(host[p] >= 1e10f))
                    throw std::runtime_error("LFM3: unsupported rope_freqs.weight (expected 1.0 run then >= 1e10)");
            if (!active) throw std::runtime_error("LFM3: rope_freqs.weight disables every RoPE pair");
            active_pairs_full = active;
        }
        active_pairs_swa = head_dim / 2;
        {
            std::vector<float> freq_full(head_dim / 2, 0.0f), freq_swa(head_dim / 2, 0.0f);
            for (size_t p = 0; p < active_pairs_full; ++p)
                freq_full[p] = std::pow(rope_full, -float(p) / float(head_dim / 2));
            for (size_t p = 0; p < active_pairs_swa; ++p)
                freq_swa[p] = std::pow(rope_swa, -float(p) / float(head_dim / 2));
            inv_freq_full.ensure(freq_full.size());
            inv_freq_swa.ensure(freq_swa.size());
            check_hip(hipMemcpy(inv_freq_full.ptr, freq_full.data(), freq_full.size() * sizeof(float),
                                hipMemcpyHostToDevice), "hipMemcpy(inv_freq_full)");
            check_hip(hipMemcpy(inv_freq_swa.ptr, freq_swa.data(), freq_swa.size() * sizeof(float),
                                hipMemcpyHostToDevice), "hipMemcpy(inv_freq_swa)");
        }

        layers.reserve(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Layer l;
            l.attn_norm = upload(p + "attn_norm.weight");
            l.post_attn_norm = upload(p + "post_attention_norm.weight");
            l.ffn_norm = upload(p + "ffn_norm.weight");
            l.post_ffn_norm = upload(p + "post_ffw_norm.weight");
            check_vector_weight(*l.attn_norm, dim, p + "attn_norm.weight");
            check_vector_weight(*l.post_attn_norm, dim, p + "post_attention_norm.weight");
            check_vector_weight(*l.ffn_norm, dim, p + "ffn_norm.weight");
            check_vector_weight(*l.post_ffn_norm, dim, p + "post_ffw_norm.weight");
            l.ffn_gate = upload(p + "ffn_gate.weight");
            l.ffn_up = upload(p + "ffn_up.weight");
            l.ffn_down = upload(p + "ffn_down.weight");
            check_project_weight(*l.ffn_gate, dim, ff, p + "ffn_gate.weight");
            check_project_weight(*l.ffn_up, dim, ff, p + "ffn_up.weight");
            check_project_weight(*l.ffn_down, ff, dim, p + "ffn_down.weight");

            const int64_t lkv = layer_types_kv[i];
            const bool is_swa = swa_pattern[i] != 0;
            if (lkv == 0) {
                l.kind = Kind::Conv;
                l.conv = upload(p + "shortconv.conv.weight");
                l.in_proj = upload(p + "shortconv.in_proj.weight");
                l.out_proj = upload(p + "shortconv.out_proj.weight");
                check_vector_weight(*l.conv, dim * conv_kernel, p + "shortconv.conv.weight");
                if (l.conv->width != conv_kernel || l.conv->rows != dim)
                    throw std::runtime_error("LFM3: conv weight shape mismatch: " + p + "shortconv.conv.weight");
                check_project_weight(*l.in_proj, dim, 3 * dim, p + "shortconv.in_proj.weight");
                check_project_weight(*l.out_proj, dim, dim, p + "shortconv.out_proj.weight");
            } else {
                if (static_cast<size_t>(lkv) != kv_heads)
                    throw std::runtime_error("LFM3: per-layer KV head count mismatch at layer " + std::to_string(i));
                l.kind = is_swa ? Kind::Swa : Kind::Full;
                l.q = upload(p + "attn_q.weight");
                l.k = upload(p + "attn_k.weight");
                l.v = upload(p + "attn_v.weight");
                l.o = upload(p + "attn_output.weight");
                l.gate = upload(p + "attn_gate.weight");
                l.q_norm = upload(p + "attn_q_norm.weight");
                l.k_norm = upload(p + "attn_k_norm.weight");
                check_project_weight(*l.q, dim, heads * head_dim, p + "attn_q.weight");
                check_project_weight(*l.k, dim, kv_heads * head_dim, p + "attn_k.weight");
                check_project_weight(*l.v, dim, kv_heads * head_dim, p + "attn_v.weight");
                check_project_weight(*l.o, heads * head_dim, dim, p + "attn_output.weight");
                check_project_weight(*l.gate, dim, heads, p + "attn_gate.weight");
                check_vector_weight(*l.q_norm, head_dim, p + "attn_q_norm.weight");
                check_vector_weight(*l.k_norm, head_dim, p + "attn_k_norm.weight");
            }
            layers.push_back(l);
        }
        check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize(load)");
        weights_bytes = 0;
        for (const auto& [name, w] : weights) weights_bytes += w->total_bytes;
        if (memory_report) {
            std::cerr << "LFM3 HIP device=" << device_name
                      << " global_mem_bytes=" << global_mem_bytes
                      << " weights_bytes=" << weights_bytes << '\n';
        }
    }

    void run_gemm(const Weight& w, const float* A, int M, float* C) {
        const int width = static_cast<int>(w.width);
        const int rows = static_cast<int>(w.rows);
        const dim3 grid(static_cast<unsigned>((rows + kGemmBN - 1) / kGemmBN),
                        static_cast<unsigned>((M + kGemmBM - 1) / kGemmBM));
        gemm_kernel<<<grid, kGemmThreads>>>(A, w.device, w.type, width, rows,
                                            w.row_bytes, C, M);
        check_hip(hipGetLastError(), "gemm launch");
    }

    void launch_rms_norm(const float* src, const float* gamma, float* dst, int T, int width, float eps) {
        rms_norm_kernel<<<T, kNormThreads>>>(src, gamma, dst, width, eps);
        check_hip(hipGetLastError(), "rms_norm launch");
    }

    void launch_rms_norm_add(const float* src, const float* residual, const float* gamma,
                             float* dst, int T, int width, float eps) {
        rms_norm_add_kernel<<<T, kNormThreads>>>(src, residual, gamma, dst, width, eps);
        check_hip(hipGetLastError(), "rms_norm_add launch");
    }

    void build_work_items(const std::vector<int>& q_lens, int T, int state_len,
                          std::vector<WorkItem>& full_items, std::vector<WorkItem>& swa_items) {
        full_items.clear();
        auto add_segment = [&](int start, int len, bool is_state) {
            for (int off = 0; off < len; off += kAttnQPT) {
                WorkItem wi{};
                wi.q_base = start + off;
                wi.q_count = std::min(kAttnQPT, len - off);
                if (is_state) {
                    wi.k1_start = 0;
                    wi.k1_end = T;
                    wi.k2_start = 0;
                    wi.k2_end = 0;
                } else {
                    wi.k1_start = 0;
                    wi.k1_end = state_len;
                    wi.k2_start = start;
                    wi.k2_end = start + len;
                }
                full_items.push_back(wi);
            }
        };
        add_segment(0, state_len, true);
        int cursor = state_len;
        for (int q : q_lens) {
            add_segment(cursor, q, false);
            cursor += q;
        }
        swa_items.clear();
        for (int off = 0; off < T; off += kAttnQPT) {
            const int qc = std::min(kAttnQPT, T - off);
            const int qlast = off + qc - 1;
            int kstart = off + 1 - static_cast<int>(window);
            if (kstart < 0) kstart = 0;
            int kend = qlast + 1;
            if (kend > T) kend = T;
            swa_items.push_back(WorkItem{off, qc, kstart, kend, 0, 0});
        }
    }

    void forward(const std::vector<int>& tokens, int state_len_i, const std::vector<int>& q_lens,
                 const std::vector<int>& slots, std::vector<float>& logits_out);
};

void Lfm3Engine::Impl::forward(const std::vector<int>& tokens, int state_len_i,
                               const std::vector<int>& q_lens, const std::vector<int>& slots,
                               std::vector<float>& logits_out) {
    const auto forward_start = std::chrono::steady_clock::now();
    const size_t T = tokens.size();
    const size_t S = slots.size();
    const size_t state_len = static_cast<size_t>(state_len_i);
    if (T == 0 || state_len == 0 || state_len > T || S == 0 || S > 256)
        throw std::invalid_argument("LFM3: invalid set dimensions");
    size_t qsum = 0;
    for (int q : q_lens) {
        if (q < 1) throw std::invalid_argument("LFM3: non-positive q_len");
        qsum += static_cast<size_t>(q);
    }
    if (qsum != T - state_len) throw std::invalid_argument("LFM3: q_lens do not partition suffix");
    for (size_t s = 0; s < S; ++s) {
        if (slots[s] < 0 || static_cast<size_t>(slots[s]) < state_len ||
            static_cast<size_t>(slots[s]) >= T)
            throw std::invalid_argument("LFM3: slot outside suffix");
    }

    const int Ti = static_cast<int>(T);
    const int Si = static_cast<int>(S);
    const int dimi = static_cast<int>(dim);
    const int ffi = static_cast<int>(ff);
    const int headsi = static_cast<int>(heads);
    const int kv_heads_i = static_cast<int>(kv_heads);
    const int head_dim_i = static_cast<int>(head_dim);
    const int conv_k_i = static_cast<int>(conv_kernel);
    const int window_i = static_cast<int>(window);
    const size_t linear_cols = std::max(3 * dim, ff);

    std::vector<WorkItem> full_items, swa_items;
    build_work_items(q_lens, Ti, state_len_i, full_items, swa_items);

    hidden.ensure(T * dim);
    norm.ensure(T * dim);
    linear.ensure(T * linear_cols);
    up.ensure(T * ff);
    mixout.ensure(T * dim);
    qbuf.ensure(T * dim);
    kbuf.ensure(T * kv_heads * head_dim);
    vbuf.ensure(T * kv_heads * head_dim);
    gatebuf.ensure(T * heads);
    slot_hidden.ensure(S * dim);
    logits.ensure(S * vocab);
    tokens_dev.ensure(T);
    slots_dev.ensure(S);
    full_work.ensure(full_items.size());
    swa_work.ensure(swa_items.size());

    const size_t scratch_now = scratch_bytes();
    if (scratch_now > peak_scratch_bytes) peak_scratch_bytes = scratch_now;

    check_hip(hipMemcpy(tokens_dev.ptr, tokens.data(), T * sizeof(int), hipMemcpyHostToDevice),
              "hipMemcpy(tokens)");
    check_hip(hipMemcpy(slots_dev.ptr, slots.data(), S * sizeof(int), hipMemcpyHostToDevice),
              "hipMemcpy(slots)");
    check_hip(hipMemcpy(full_work.ptr, full_items.data(), full_items.size() * sizeof(WorkItem),
                        hipMemcpyHostToDevice), "hipMemcpy(full_work)");
    check_hip(hipMemcpy(swa_work.ptr, swa_items.data(), swa_items.size() * sizeof(WorkItem),
                        hipMemcpyHostToDevice), "hipMemcpy(swa_work)");

    {
        const size_t total = T * dim;
        const int blocks = static_cast<int>((total + 255) / 256);
        embed_kernel<<<blocks, 256>>>(token_embd->device, token_embd->type, token_embd->row_bytes,
                                      tokens_dev.ptr, hidden.ptr, Ti, dimi);
        check_hip(hipGetLastError(), "embed launch");
    }

    const bool dump_hidden = !dump_hidden_dir.empty();
    std::vector<float> hidden_dump;
    auto record_hidden = [&](const float* src) {
        if (!dump_hidden) return;
        const size_t total = S * dim;
        const int blocks = static_cast<int>((total + 255) / 256);
        gather_kernel<<<blocks, 256>>>(src, slots_dev.ptr, slot_hidden.ptr, Si, dimi);
        check_hip(hipGetLastError(), "gather launch");
        std::vector<float> host(total);
        check_hip(hipMemcpy(host.data(), slot_hidden.ptr, total * sizeof(float), hipMemcpyDeviceToHost),
                  "hipMemcpy(hidden dump)");
        hidden_dump.insert(hidden_dump.end(), host.begin(), host.end());
    };

    for (size_t li = 0; li < layers.size(); ++li) {
        const Layer& layer = layers[li];
        launch_rms_norm(hidden.ptr, reinterpret_cast<const float*>(layer.attn_norm->device),
                        norm.ptr, Ti, dimi, norm_eps);
        if (layer.kind == Kind::Conv) {
            run_gemm(*layer.in_proj, norm.ptr, Ti, linear.ptr);
            {
                const size_t total = T * dim;
                const int blocks = static_cast<int>((total + 255) / 256);
                shortconv_kernel<<<blocks, 256>>>(linear.ptr,
                                                  reinterpret_cast<const float*>(layer.conv->device),
                                                  qbuf.ptr, Ti, dimi, conv_k_i);
                check_hip(hipGetLastError(), "shortconv launch");
            }
            run_gemm(*layer.out_proj, qbuf.ptr, Ti, mixout.ptr);
        } else {
            run_gemm(*layer.q, norm.ptr, Ti, qbuf.ptr);
            run_gemm(*layer.k, norm.ptr, Ti, kbuf.ptr);
            run_gemm(*layer.v, norm.ptr, Ti, vbuf.ptr);
            run_gemm(*layer.gate, norm.ptr, Ti, gatebuf.ptr);
            {
                const int groups = Ti * (headsi + kv_heads_i);
                qk_norm_kernel<<<groups, 128>>>(
                    qbuf.ptr, kbuf.ptr,
                    reinterpret_cast<const float*>(layer.q_norm->device),
                    reinterpret_cast<const float*>(layer.k_norm->device),
                    headsi, kv_heads_i, head_dim_i, norm_eps);
                check_hip(hipGetLastError(), "qk_norm launch");
            }
            const bool full = layer.kind == Kind::Full;
            {
                const int pairs = static_cast<int>(full ? active_pairs_full : active_pairs_swa);
                const size_t total = T * size_t(heads + kv_heads) * size_t(pairs);
                const int blocks = static_cast<int>((total + 255) / 256);
                rope_kernel<<<blocks, 256>>>(qbuf.ptr, kbuf.ptr,
                                             (full ? inv_freq_full : inv_freq_swa).ptr,
                                             pairs, Ti, headsi, kv_heads_i, head_dim_i);
                check_hip(hipGetLastError(), "rope launch");
            }
            {
                const auto& items = full ? full_items : swa_items;
                const int blocks = static_cast<int>(items.size() * heads);
                attention_kernel<<<blocks, kAttnThreads>>>(
                    qbuf.ptr, kbuf.ptr, vbuf.ptr, gatebuf.ptr, qbuf.ptr,
                    (full ? full_work : swa_work).ptr,
                    headsi, kv_heads_i, head_dim_i, window_i, full ? 1 : 0);
                check_hip(hipGetLastError(), "attention launch");
            }
            run_gemm(*layer.o, qbuf.ptr, Ti, mixout.ptr);
        }
        launch_rms_norm_add(mixout.ptr, hidden.ptr,
                            reinterpret_cast<const float*>(layer.post_attn_norm->device),
                            hidden.ptr, Ti, dimi, norm_eps);

        launch_rms_norm(hidden.ptr, reinterpret_cast<const float*>(layer.ffn_norm->device),
                        norm.ptr, Ti, dimi, norm_eps);
        run_gemm(*layer.ffn_gate, norm.ptr, Ti, linear.ptr);
        run_gemm(*layer.ffn_up, norm.ptr, Ti, up.ptr);
        {
            const size_t total = T * ff;
            const int blocks = static_cast<int>((total + 255) / 256);
            silu_mul_kernel<<<blocks, 256>>>(linear.ptr, up.ptr, total);
            check_hip(hipGetLastError(), "silu_mul launch");
        }
        run_gemm(*layer.ffn_down, linear.ptr, Ti, mixout.ptr);
        launch_rms_norm_add(mixout.ptr, hidden.ptr,
                            reinterpret_cast<const float*>(layer.post_ffn_norm->device),
                            hidden.ptr, Ti, dimi, norm_eps);
        record_hidden(hidden.ptr);
    }

    launch_rms_norm(hidden.ptr, reinterpret_cast<const float*>(output_norm->device),
                    norm.ptr, Ti, dimi, norm_eps);
    record_hidden(norm.ptr);

    {
        const size_t total = S * dim;
        const int blocks = static_cast<int>((total + 255) / 256);
        gather_kernel<<<blocks, 256>>>(norm.ptr, slots_dev.ptr, slot_hidden.ptr, Si, dimi);
        check_hip(hipGetLastError(), "gather launch");
    }
    run_gemm(*token_embd, slot_hidden.ptr, Si, logits.ptr);

    const size_t total_logits = S * vocab;
    std::vector<float> host_logits(total_logits);
    check_hip(hipMemcpy(host_logits.data(), logits.ptr, total_logits * sizeof(float),
                        hipMemcpyDeviceToHost), "hipMemcpy(logits)");

    if (!dump_logits_dir.empty()) {
        std::filesystem::create_directories(dump_logits_dir);
        const auto p = dump_logits_dir / ("set-" + current_rid + "-" + std::to_string(current_set) + ".f32");
        write_f32_file(p, host_logits);
    }
    if (dump_hidden) {
        std::filesystem::create_directories(dump_hidden_dir);
        const auto p = dump_hidden_dir / ("hidden-" + current_rid + "-" + std::to_string(current_set) + ".f32");
        write_f32_file(p, hidden_dump);
    }
    if (memory_report) {
        const double set_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - forward_start).count();
        std::cerr << "LFM3 SET rid=" << current_rid << " set=" << current_set
                  << " tokens=" << T << " slots=" << S << " set_ms=" << set_ms
                  << " scratch_bytes=" << peak_scratch_bytes
                  << " weights_bytes=" << weights_bytes
                  << " total_device_bytes=" << (peak_scratch_bytes + weights_bytes)
                  << '\n';
    }
    logits_out = std::move(host_logits);
}

int Lfm3Engine::context_length_from_gguf(const std::string& model_path) {
    strata::GgufFile file(model_path);
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->type != strata::MetaType::STRING || arch->s != "lfm3")
        throw std::runtime_error("LFM3: expected a GGUF with general.architecture=lfm3");
    const int64_t ctx = meta_int(file, "lfm3.context_length");
    if (ctx <= 0 || ctx > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("LFM3: invalid lfm3.context_length metadata");
    return static_cast<int>(ctx);
}

Lfm3Engine::Lfm3Engine(const std::string& model_path) : impl_(std::make_unique<Impl>(model_path)) {}
Lfm3Engine::~Lfm3Engine() = default;

int Lfm3Engine::vocab() const { return static_cast<int>(impl_->vocab); }
int Lfm3Engine::context() const { return static_cast<int>(impl_->context_length); }
int Lfm3Engine::layers() const { return static_cast<int>(impl_->n_layers); }
int Lfm3Engine::parameters_width() const { return static_cast<int>(impl_->dim); }

void Lfm3Engine::score_set(const std::string& rid, int set_index,
                           const std::vector<int>& tokens, int state_len,
                           const std::vector<int>& q_lens,
                           const std::vector<int>& slots,
                           const std::vector<std::vector<int>>& candidate_ids,
                           int vocab_in,
                           std::vector<std::vector<float>>& logits_out) {
    if (vocab_in != vocab()) throw std::invalid_argument("LFM3: vocabulary mismatch");
    if (slots.size() != candidate_ids.size()) throw std::invalid_argument("LFM3: slot/candidate mismatch");
    impl_->current_rid = rid;
    impl_->current_set = set_index;
    std::vector<float> full;
    impl_->forward(tokens, state_len, q_lens, slots, full);
    if (full.size() != slots.size() * impl_->vocab)
        throw std::runtime_error("LFM3: short logits buffer");
    logits_out.clear();
    logits_out.reserve(slots.size());
    for (size_t s = 0; s < slots.size(); ++s) {
        std::vector<float> row;
        row.reserve(candidate_ids[s].size());
        const float* base = full.data() + s * impl_->vocab;
        for (int id : candidate_ids[s]) {
            if (id < 0 || static_cast<size_t>(id) >= impl_->vocab)
                throw std::runtime_error("LFM3: candidate id out of range");
            row.push_back(base[id]);
        }
        logits_out.push_back(std::move(row));
    }
}

} // namespace tintero::lfm3
