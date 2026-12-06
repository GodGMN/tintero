#include "gpu_engine.hpp"
#include "top20.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../ik2/ik2_cuda_mma.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace qwen4 {
namespace {

constexpr int kMaxPrefillChunk = 2048;
constexpr int kDefaultPrefillChunk = 1024;
// Up to this many tokens run through the decode kernels, which read each weight row once
// for all of them. A draft being verified is this short.
constexpr int kSmallBatch = 4;
constexpr int kMaxTopExperts = 16;

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::string_view(v) != "0";
}

void check_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4 GPU: ") + op + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* op) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Qwen4 cuBLAS: ") + op + " failed (code " + std::to_string(int(st)) + ")");
    }
}

// A few threads that run one indexed loop at a time. The caller takes part.
class ParallelFor {
public:
    ParallelFor() {
        const unsigned n = std::clamp(std::thread::hardware_concurrency(), 2u, 8u) - 1;
        for (unsigned i = 0; i < n; ++i) workers_.emplace_back([this] { work(); });
    }
    ~ParallelFor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : workers_) t.join();
    }
    void run(size_t count, const std::function<void(size_t)>& body) {
        if (count < 2) {
            for (size_t i = 0; i < count; ++i) body(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            body_ = &body;
            count_ = count;
            next_ = 0;
            busy_ = workers_.size();
            ++round_;
        }
        wake_.notify_all();
        drain();
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [this] { return busy_ == 0; });
    }

private:
    void drain() {
        for (size_t i; (i = next_.fetch_add(1)) < count_;) (*body_)(i);
    }
    void work() {
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || round_ != seen; });
                if (stop_) return;
                seen = round_;
            }
            drain();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --busy_;
            }
            idle_.notify_one();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_, idle_;
    const std::function<void(size_t)>* body_ = nullptr;
    size_t count_ = 0, round_ = 0, busy_ = 0;
    std::atomic<size_t> next_{0};
    bool stop_ = false;
};

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    GpuBuf() = default;
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    ~GpuBuf() { free(); }

    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    void alloc(size_t n) {
        if (n == 0) return;
        if (n <= bytes) return;
        free();
        check_cuda(cudaMalloc(&ptr, n), "cudaMalloc");
        bytes = n;
    }
    void zero(cudaStream_t s = nullptr) {
        if (ptr && bytes) check_cuda(cudaMemsetAsync(ptr, 0, bytes, s), "cudaMemsetAsync");
    }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

// ---------------------------------------------------------------------------
// Device math & quantized dot product primitives
// ---------------------------------------------------------------------------

__device__ __constant__ int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float load_half_u8(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float load_bf16_u8(const uint8_t* p) {
    uint32_t bits = (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f to +0.0f
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// One weight a lane a step, for the formats dot_quant_rows has no wider loop for.
template <Quant Q>
__device__ __forceinline__ float dot_quant_row_bytewise(const uint8_t* __restrict__ row,
                                                        const float* __restrict__ x,
                                                        int K, int lane, int start_b, int stride_b) {
    float sum = 0.0f;
    if constexpr (Q == QUANT_F16) {
        const __half* w = reinterpret_cast<const __half*>(row);
        for (int i = start_b * 32 + lane; i < K; i += stride_b * 32) {
            sum = fmaf(__half2float(w[i]), x[i], sum);
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = K >> 5;
        const int lo_idx = 6 + (lane & 15);
        const int lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3);
        const int hi_shift = lane & 7;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 22;
            const float d = load_half_u8(blk);
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            sum = fmaf(d * static_cast<float>((low | (high << 4)) - 16), x[(b << 5) + lane], sum);
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = K >> 5;
        const int q_idx = 2 + (lane & 15);
        const int q_shift = (lane >> 4) << 2;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 18;
            const float d = load_half_u8(blk);
            const int idx = (blk[q_idx] >> q_shift) & 15;
            sum = fmaf(d * static_cast<float>(kIQ4NLValues[idx]), x[(b << 5) + lane], sum);
        }
    } else {
        static_assert(Q == QUANT_Q5_K);
        const int nb = K >> 8;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 176;
            const float d = load_half_u8(blk);
            const float dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t hm = blk[16 + lane];
            const uint8_t* qs = blk + 48;
            const float* xb = x + (b << 8);

            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));

            uint8_t q01 = qs[lane];
            uint8_t q23 = qs[32 + lane];
            uint8_t q45 = qs[64 + lane];
            uint8_t q67 = qs[96 + lane];

            sum = fmaf(fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        -m0), xb[lane],       sum);
            sum = fmaf(fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1), xb[32  + lane], sum);
            sum = fmaf(fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2), xb[64  + lane], sum);
            sum = fmaf(fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3), xb[96  + lane], sum);
            sum = fmaf(fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4), xb[128 + lane], sum);
            sum = fmaf(fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5), xb[160 + lane], sum);
            sum = fmaf(fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6), xb[192 + lane], sum);
            sum = fmaf(fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7), xb[224 + lane], sum);
        }
    }
    return warp_reduce_sum(sum);
}

// The dot products of one weight row with NT activation vectors, reading the row once.
// The lane-0 results are complete. Formats without a multi-vector loop read the row NT times.
template <Quant Q, int NT>
__device__ __forceinline__ void dot_quant_rows(const uint8_t* __restrict__ row, const float* const* __restrict__ xs,
                                               int K, int lane, int start_b, int stride_b, float out[NT]) {
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

    if constexpr (Q == QUANT_F32) {
        const float* w = reinterpret_cast<const float*>(row);
        for (int i = start_b * 32 + lane; i < K; i += stride_b * 32) {
            const float wi = w[i];
            #pragma unroll
            for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][i], sum[t]);
        }
    } else if constexpr (Q == QUANT_BF16) {
        if (K & 127) {
            for (int i = start_b * 32 + lane; i < K; i += stride_b * 32) {
                const float wi = load_bf16_u8(row + size_t(i) * 2);
                #pragma unroll
                for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][i], sum[t]);
            }
        } else {
            const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
            for (int i = start_b * 128 + lane * 4; i < K; i += stride_b * 128) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float wi = __uint_as_float(uint32_t(w[i + c]) << 16);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][i + c], sum[t]);
                }
            }
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = K >> 5;
        if (nb & 7) {
            for (int b = start_b; b < nb; b += stride_b) {
                const uint8_t* blk = row + size_t(b) * 34;
                const float wi = load_half_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
                #pragma unroll
                for (int t = 0; t < NT; ++t) sum[t] = fmaf(wi, xs[t][(b << 5) + lane], sum[t]);
            }
        } else {
            const int side = lane >> 2, at = (lane & 3) * 8;
            for (int group = start_b; group < (nb >> 3); group += stride_b) {
                const int b = group * 8 + side;
                const uint8_t* blk = row + size_t(b) * 34;
                const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + at);
                const int base = (b << 5) + at;
                float acc[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t pair = q[i];
                    const float w0 = static_cast<float>(static_cast<int8_t>(pair & 255));
                    const float w1 = static_cast<float>(static_cast<int8_t>(pair >> 8));
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        acc[t] = fmaf(w0, xs[t][base + 2 * i], acc[t]);
                        acc[t] = fmaf(w1, xs[t][base + 2 * i + 1], acc[t]);
                    }
                }
                const float d = load_half_u8(blk);
                #pragma unroll
                for (int t = 0; t < NT; ++t) sum[t] = fmaf(d, acc[t], sum[t]);
            }
        }
    } else if constexpr (Q == QUANT_Q4_K) {
        const int nb = K >> 8;
        const int pair = lane >> 3, at = (lane & 7) * 4;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 144;
            const uint8_t* sc = blk + 4;
            const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * lane);
            const int lo = (b << 8) + 64 * pair + at, hi = lo + 32;
            float qx_lo[NT], qx_hi[NT], x_lo[NT], x_hi[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) qx_lo[t] = qx_hi[t] = x_lo[t] = x_hi[t] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float ql = static_cast<float>((q >> (8 * i)) & 15);
                const float qh = static_cast<float>((q >> (8 * i + 4)) & 15);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float l = xs[t][lo + i], h = xs[t][hi + i];
                    qx_lo[t] = fmaf(ql, l, qx_lo[t]);
                    qx_hi[t] = fmaf(qh, h, qx_hi[t]);
                    x_lo[t] += l;
                    x_hi[t] += h;
                }
            }
            int s_lo, m_lo, s_hi, m_hi;
            if (pair < 2) {
                s_lo = sc[2 * pair] & 63;
                m_lo = sc[2 * pair + 4] & 63;
                s_hi = sc[2 * pair + 1] & 63;
                m_hi = sc[2 * pair + 5] & 63;
            } else {
                s_lo = (sc[2 * pair + 4] & 15) | ((sc[2 * pair - 4] >> 6) << 4);
                m_lo = (sc[2 * pair + 4] >> 4) | ((sc[2 * pair] >> 6) << 4);
                s_hi = (sc[2 * pair + 5] & 15) | ((sc[2 * pair - 3] >> 6) << 4);
                m_hi = (sc[2 * pair + 5] >> 4) | ((sc[2 * pair + 1] >> 6) << 4);
            }
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                sum[t] = fmaf(d * s_lo, qx_lo[t], sum[t]);
                sum[t] = fmaf(d * s_hi, qx_hi[t], sum[t]);
                sum[t] = fmaf(-dmin * m_lo, x_lo[t], sum[t]);
                sum[t] = fmaf(-dmin * m_hi, x_hi[t], sum[t]);
            }
        }
    } else if constexpr (Q == QUANT_Q6_K) {
        // A block holds 256 weights: 128 bytes of low nibbles, 64 bytes of two-bit tops and 16
        // scales. A lane takes one 32-bit span of nibbles, in two 16-bit loads because blocks
        // are 210 bytes long: four weights of one 32-weight group in the low nibbles and four
        // of the group two further on in the high ones.
        const int nb = K >> 8;
        const int half = lane >> 4, sub = (lane >> 3) & 1, at = (lane & 7) * 4;
        const int first = 4 * half + sub, second = first + 2;
        for (int b = start_b; b < nb; b += stride_b) {
            const uint8_t* blk = row + size_t(b) * 210;
            const uint16_t* lo = reinterpret_cast<const uint16_t*>(blk + 64 * half + 32 * sub + at);
            const uint16_t* hi = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * half + at);
            const uint32_t nibbles = uint32_t(lo[0]) | uint32_t(lo[1]) << 16;
            const uint32_t tops = uint32_t(hi[0]) | uint32_t(hi[1]) << 16;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float s_first = static_cast<float>(sc[2 * first + (at >> 4)]);
            const float s_second = static_cast<float>(sc[2 * second + (at >> 4)]);
            const int x_first = (b << 8) + 32 * first + at, x_second = (b << 8) + 32 * second + at;
            float acc_first[NT], acc_second[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc_first[t] = acc_second[t] = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int q1 = int((nibbles >> (8 * c)) & 15) | int(((tops >> (8 * c + 2 * sub)) & 3) << 4);
                const int q2 = int((nibbles >> (8 * c + 4)) & 15) | int(((tops >> (8 * c + 2 * sub + 4)) & 3) << 4);
                const float w1 = static_cast<float>(q1 - 32), w2 = static_cast<float>(q2 - 32);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc_first[t] = fmaf(w1, xs[t][x_first + c], acc_first[t]);
                    acc_second[t] = fmaf(w2, xs[t][x_second + c], acc_second[t]);
                }
            }
            const float d = load_half_u8(blk + 208);
            #pragma unroll
            for (int t = 0; t < NT; ++t) sum[t] = fmaf(d, fmaf(s_first, acc_first[t], s_second * acc_second[t]), sum[t]);
        }
    } else {
        #pragma unroll
        for (int t = 0; t < NT; ++t) out[t] = dot_quant_row_bytewise<Q>(row, xs[t], K, lane, start_b, stride_b);
        return;
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(sum[t]);
}

// One row with one vector. With start_b and stride_b, the warps of a block share the row:
// warp w of n passes (w, n). The lane-0 result is complete.
template <Quant Q>
__device__ __forceinline__ float dot_quant_row_strided(const uint8_t* __restrict__ row, const float* __restrict__ x,
                                                       int K, int lane, int start_b, int stride_b) {
    const float* xs[1] = {x};
    float out[1];
    dot_quant_rows<Q, 1>(row, xs, K, lane, start_b, stride_b, out);
    return out[0];
}

template <Quant Q>
__device__ __forceinline__ float dot_quant_row_warp(const uint8_t* __restrict__ row, const float* __restrict__ x,
                                                    int K, int lane) {
    return dot_quant_row_strided<Q>(row, x, K, lane, 0, 1);
}

template <Quant Q, int NT>
__device__ __forceinline__ void dot_quant_row_warp_multi(const uint8_t* __restrict__ row,
                                                         const float* const* __restrict__ xs,
                                                         int K, int lane, float out[NT]) {
    dot_quant_rows<Q, NT>(row, xs, K, lane, 0, 1, out);
}

// y[t][row] = w[row] . x[t] for M <= NT tokens. blockDim.y warps share each row.
template <Quant Q, int NT>
__global__ void gemv_quant_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                        const float* __restrict__ x, float* __restrict__ y,
                                        int K, int N, int M) {
    const int row = blockIdx.x;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_quant_rows<Q, NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) total += sm[i][threadIdx.x];
        y[size_t(threadIdx.x) * N + row] = total;
    }
}

template <Quant Q>
__global__ void gemv_quant_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const float sum = dot_quant_row_warp<Q>(w + size_t(row) * row_bytes, x, K, threadIdx.x);
    if (threadIdx.x == 0) y[row] = sum;
}

// Multi-warp split-K GEMV (1 block = 1 row, blockDim.y warps splitting K) for small-N matrices.
template <Quant Q>
__global__ void gemv_quant_splitk_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const float partial = dot_quant_row_strided<Q>(w + size_t(row) * row_bytes, x, K, lane, warp, nwarps);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = partial;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        y[row] = tot;
    }
}

// Conditional GEMV for QSA idx_q_proj inside CUDA Graph (skips work while pools <= top_pools).
template <Quant Q>
__global__ void gemv_quant_qsa_cond_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int K, int N, const int* __restrict__ d_pos,
                                           int pool_size, int top_pools) {
    if ((*d_pos + 1) / pool_size <= top_pools) return;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const float partial = dot_quant_row_strided<Q>(w + size_t(row) * row_bytes, x, K, lane, warp, nwarps);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = partial;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += sm[i];
        y[row] = tot;
    }
}

// Fused shared expert gate + up + SwiGLU (same quant type)
template <Quant Q>
__global__ void shexp_fused_gate_up_swiglu_kernel(const uint8_t* __restrict__ wg, size_t g_rb,
                                                  const uint8_t* __restrict__ wu, size_t u_rb,
                                                  const float* __restrict__ x, float* __restrict__ out,
                                                  int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nwarps = blockDim.y;
    const float pg = dot_quant_row_strided<Q>(wg + size_t(row) * g_rb, x, K, lane, warp, nwarps);
    const float pu = dot_quant_row_strided<Q>(wu + size_t(row) * u_rb, x, K, lane, warp, nwarps);
    __shared__ float smg[8], smu[8];
    if (lane == 0) { smg[warp] = pg; smu[warp] = pu; }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float g = 0.0f, u = 0.0f;
        for (int i = 0; i < nwarps; ++i) { g += smg[i]; u += smu[i]; }
        out[row] = (g * d_sigmoid(g)) * u;
    }
}

template <Quant Q>
__global__ void dequant_to_f32_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                      float* __restrict__ out, int K, int N) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const uint8_t* src = w + size_t(row) * row_bytes;
    float* dst = out + size_t(row) * K;

    if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = lane; i < K; i += 32) dst[i] = wf[i];
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = lane; i < K; i += 32) dst[i] = __half2float(wh[i]);
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = lane; i < K; i += 32) dst[i] = load_bf16_u8(src + size_t(i) * 2);
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 34;
            dst[(b << 5) + lane] = load_half_u8(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = K >> 5;
        const int lo_idx = 6 + (lane & 15);
        const int lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3);
        const int hi_shift = lane & 7;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            dst[(b << 5) + lane] = load_half_u8(blk) * static_cast<float>((low | (high << 4)) - 16);
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = K >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 18;
            dst[(b << 5) + lane] = load_half_u8(blk) * static_cast<float>(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]);
        }
    } else if constexpr (Q == QUANT_Q4_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 144;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + 16;
            float* ob = dst + (b << 8);
            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));
            uint8_t q01 = qs[lane], q23 = qs[32 + lane], q45 = qs[64 + lane], q67 = qs[96 + lane];
            ob[lane]       = fmaf(s0, float(q01 & 15), -m0);
            ob[32  + lane] = fmaf(s1, float(q01 >> 4), -m1);
            ob[64  + lane] = fmaf(s2, float(q23 & 15), -m2);
            ob[96  + lane] = fmaf(s3, float(q23 >> 4), -m3);
            ob[128 + lane] = fmaf(s4, float(q45 & 15), -m4);
            ob[160 + lane] = fmaf(s5, float(q45 >> 4), -m5);
            ob[192 + lane] = fmaf(s6, float(q67 & 15), -m6);
            ob[224 + lane] = fmaf(s7, float(q67 >> 4), -m7);
        }
    } else if constexpr (Q == QUANT_Q5_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 176;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t hm = blk[16 + lane];
            const uint8_t* qs = blk + 48;
            float* ob = dst + (b << 8);
            float s0 = d * float(sc[0] & 63), m0 = dmin * float(sc[4] & 63);
            float s1 = d * float(sc[1] & 63), m1 = dmin * float(sc[5] & 63);
            float s2 = d * float(sc[2] & 63), m2 = dmin * float(sc[6] & 63);
            float s3 = d * float(sc[3] & 63), m3 = dmin * float(sc[7] & 63);
            float s4 = d * float((sc[8]  & 15) | ((sc[0] >> 6) << 4)), m4 = dmin * float((sc[8]  >> 4) | ((sc[4] >> 6) << 4));
            float s5 = d * float((sc[9]  & 15) | ((sc[1] >> 6) << 4)), m5 = dmin * float((sc[9]  >> 4) | ((sc[5] >> 6) << 4));
            float s6 = d * float((sc[10] & 15) | ((sc[2] >> 6) << 4)), m6 = dmin * float((sc[10] >> 4) | ((sc[6] >> 6) << 4));
            float s7 = d * float((sc[11] & 15) | ((sc[3] >> 6) << 4)), m7 = dmin * float((sc[11] >> 4) | ((sc[7] >> 6) << 4));
            uint8_t q01 = qs[lane], q23 = qs[32 + lane], q45 = qs[64 + lane], q67 = qs[96 + lane];
            ob[lane]       = fmaf(s0, float((q01 & 15) | ((hm & 1) << 4)),        -m0);
            ob[32  + lane] = fmaf(s1, float((q01 >> 4) | (((hm >> 1) & 1) << 4)), -m1);
            ob[64  + lane] = fmaf(s2, float((q23 & 15) | (((hm >> 2) & 1) << 4)), -m2);
            ob[96  + lane] = fmaf(s3, float((q23 >> 4) | (((hm >> 3) & 1) << 4)), -m3);
            ob[128 + lane] = fmaf(s4, float((q45 & 15) | (((hm >> 4) & 1) << 4)), -m4);
            ob[160 + lane] = fmaf(s5, float((q45 >> 4) | (((hm >> 5) & 1) << 4)), -m5);
            ob[192 + lane] = fmaf(s6, float((q67 & 15) | (((hm >> 6) & 1) << 4)), -m6);
            ob[224 + lane] = fmaf(s7, float((q67 >> 4) | (((hm >> 7) & 1) << 4)), -m7);
        }
    } else {
        static_assert(Q == QUANT_Q6_K);
        const int nb = K >> 8;
        const int half_lane = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = load_half_u8(blk + 208);
            float* ob = dst + (b << 8);
            const uint8_t l0 = ql[lane], l1 = ql[32 + lane], h0 = qh[lane];
            const uint8_t l2 = ql[64 + lane], l3 = ql[96 + lane], h1 = qh[32 + lane];
            ob[lane]       = d * float(sc[0  + half_lane] * (((l0 & 15) | (((h0 >> 0) & 3) << 4)) - 32));
            ob[32  + lane] = d * float(sc[2  + half_lane] * (((l1 & 15) | (((h0 >> 2) & 3) << 4)) - 32));
            ob[64  + lane] = d * float(sc[4  + half_lane] * (((l0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32));
            ob[96  + lane] = d * float(sc[6  + half_lane] * (((l1 >> 4) | (((h0 >> 6) & 3) << 4)) - 32));
            ob[128 + lane] = d * float(sc[8  + half_lane] * (((l2 & 15) | (((h1 >> 0) & 3) << 4)) - 32));
            ob[160 + lane] = d * float(sc[10 + half_lane] * (((l3 & 15) | (((h1 >> 2) & 3) << 4)) - 32));
            ob[192 + lane] = d * float(sc[12 + half_lane] * (((l2 >> 4) | (((h1 >> 4) & 3) << 4)) - 32));
            ob[224 + lane] = d * float(sc[14 + half_lane] * (((l3 >> 4) | (((h1 >> 6) & 3) << 4)) - 32));
        }
    }
}

template <Quant Q> struct QTag { static constexpr Quant value = Q; };

template <typename F>
void dispatch_quant(uint32_t type, F&& f) {
    switch (type) {
        case QUANT_F32:  f(QTag<QUANT_F32>{});  break;
        case QUANT_F16:  f(QTag<QUANT_F16>{});  break;
        case QUANT_BF16: f(QTag<QUANT_BF16>{}); break;
        case QUANT_Q5_0: f(QTag<QUANT_Q5_0>{}); break;
        case QUANT_Q8_0: f(QTag<QUANT_Q8_0>{}); break;
        case QUANT_Q4_K: f(QTag<QUANT_Q4_K>{}); break;
        case QUANT_Q5_K: f(QTag<QUANT_Q5_K>{}); break;
        case QUANT_Q6_K: f(QTag<QUANT_Q6_K>{}); break;
        case QUANT_IQ4_NL: f(QTag<QUANT_IQ4_NL>{}); break;
        default: throw std::runtime_error("Qwen4 GPU: unsupported quant type " + std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// Packed weight rows as FP16, for the tensor-core kernels of a prefill chunk
// ---------------------------------------------------------------------------
//
// MmaRows<Q>::pair returns two consecutive weights of a row as packed halves.

template <Quant Q> struct MmaRows { static constexpr bool supported = false; };

__device__ __forceinline__ uint32_t pack_halves(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    uint32_t bits;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

template <> struct MmaRows<QUANT_F32> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const float* w = reinterpret_cast<const float*>(row) + k;
        return pack_halves(w[0], w[1]);
    }
};

template <> struct MmaRows<QUANT_F16> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        uint32_t bits;
        memcpy(&bits, row + size_t(k) * 2, sizeof(bits));
        return bits;
    }
};

template <> struct MmaRows<QUANT_BF16> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        return pack_halves(load_bf16_u8(row + size_t(k) * 2), load_bf16_u8(row + size_t(k) * 2 + 2));
    }
};

template <> struct MmaRows<QUANT_Q8_0> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 5) * 34;
        const float d = load_half_u8(block);
        const int8_t* q = reinterpret_cast<const int8_t*>(block) + 2 + (k & 31);
        return pack_halves(d * q[0], d * q[1]);
    }
};

template <> struct MmaRows<QUANT_IQ4_NL> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 5) * 18;
        const float d = load_half_u8(block);
        const int j = k & 31;
        const int shift = j < 16 ? 0 : 4;
        const uint8_t* q = block + 2 + (j & 15);
        return pack_halves(d * kIQ4NLValues[(q[0] >> shift) & 15], d * kIQ4NLValues[(q[1] >> shift) & 15]);
    }
};

// Q4_K rows are unpacked sixteen weights at a time, in unpack16.
template <> struct MmaRows<QUANT_Q4_K> { static constexpr bool supported = true; };

template <> struct MmaRows<QUANT_Q5_K> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 176;
        const uint8_t* scales = block + 4;
        const int group = (k & 255) >> 5, lane = k & 31;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        const float d = load_half_u8(block) * scale;
        const float m = load_half_u8(block + 2) * minimum;
        const uint8_t* low = block + 48 + 32 * (group >> 1) + lane;
        const uint8_t* high = block + 16 + lane;
        const int shift = 4 * (group & 1);
        const int q0 = ((low[0] >> shift) & 15) | (((high[0] >> group) & 1) << 4);
        const int q1 = ((low[1] >> shift) & 15) | (((high[1] >> group) & 1) << 4);
        return pack_halves(d * q0 - m, d * q1 - m);
    }
};

template <> struct MmaRows<QUANT_Q6_K> {
    static constexpr bool supported = true;
    static __device__ __forceinline__ uint32_t pair(const uint8_t* row, int k) {
        const uint8_t* block = row + size_t(k >> 8) * 210;
        const int group = (k & 255) >> 5, lane = k & 31;
        const uint8_t* low = block + 64 * (group >> 2) + 32 * (group & 1) + lane;
        const uint8_t* high = block + 128 + 32 * (group >> 2) + lane;
        const int low_shift = 4 * ((group & 3) >> 1), high_shift = 2 * (group & 3);
        const float d = load_half_u8(block + 208) * static_cast<int8_t>(block[192 + 2 * group + (lane >> 4)]);
        const int q0 = ((low[0] >> low_shift) & 15) | (((high[0] >> high_shift) & 3) << 4);
        const int q1 = ((low[1] >> low_shift) & 15) | (((high[1] >> high_shift) & 3) << 4);
        return pack_halves(d * (q0 - 32), d * (q1 - 32));
    }
};

template <Quant Q> constexpr bool mma_rows_supported() { return MmaRows<Q>::supported; }

__global__ void float_to_half_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}


// mid[bucket][row] = silu(gate[row] . x) * (up[row] . x) for every token routed to the expert.
// ---------------------------------------------------------------------------
// Utility & Embedding kernels
// ---------------------------------------------------------------------------

__global__ void inc_pos_kernel(int* __restrict__ d_pos) {
    *d_pos += 1;
}

template <Quant Q>
__global__ void embed_broadcast_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                                       const int* __restrict__ tokens, float* __restrict__ residual,
                                       int width, int streams, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tok = tokens[m];
    const uint8_t* src = table + size_t(tok) * row_bytes;
    float* dst_base = residual + size_t(m) * streams * width;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = tid; i < width; i += blockDim.x) {
            float v = wf[i];
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = tid; i < width; i += blockDim.x) {
            float v = __half2float(wh[i]);
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = tid; i < width; i += blockDim.x) {
            float v = load_bf16_u8(src + size_t(i) * 2);
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = width >> 5;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 34;
            float v = load_half_u8(blk) * float(static_cast<int8_t>(blk[2 + lane]));
            const int i = (b << 5) + lane;
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_Q5_0) {
        const int nb = width >> 5;
        const int lo_idx = 6 + (lane & 15), lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3), hi_shift = lane & 7;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            float v = load_half_u8(blk) * float((low | (high << 4)) - 16);
            const int i = (b << 5) + lane;
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = width >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 18;
            float v = load_half_u8(blk) * float(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]);
            const int i = (b << 5) + lane;
            for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
        }
    } else if constexpr (Q == QUANT_Q4_K || Q == QUANT_Q5_K) {
        constexpr int bb = (Q == QUANT_Q4_K) ? 144 : 176;
        constexpr int qoff = (Q == QUANT_Q4_K) ? 16 : 48;
        const int nb = width >> 8;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * bb;
            const float d = load_half_u8(blk), dmin = load_half_u8(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + qoff;
            const uint8_t hm = (Q == QUANT_Q5_K) ? blk[16 + lane] : 0;
            for (int g = 0; g < 8; ++g) {
                int s = (g < 4) ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
                int mn = (g < 4) ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
                int q = (qs[32 * (g >> 1) + lane] >> (4 * (g & 1))) & 15;
                if constexpr (Q == QUANT_Q5_K) q |= ((hm >> g) & 1) << 4;
                float v = d * float(s) * float(q) - dmin * float(mn);
                const int i = (b << 8) + (g << 5) + lane;
                for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
            }
        }
    } else {
        static_assert(Q == QUANT_Q6_K);
        const int nb = width >> 8;
        const int half_lane = lane >> 4;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = load_half_u8(blk + 208);
            for (int g = 0; g < 8; ++g) {
                int packed = ql[64 * (g >> 2) + 32 * (g & 1) + lane];
                int low = (packed >> (4 * ((g & 3) >> 1))) & 15;
                int high = (qh[32 * (g >> 2) + lane] >> (2 * (g & 3))) & 3;
                float v = d * float(sc[2 * g + half_lane]) * float((low | (high << 4)) - 32);
                const int i = (b << 8) + (g << 5) + lane;
                for (int st = 0; st < streams; ++st) dst_base[st * width + i] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hyper-Connection Mixer & Residual Combine kernels
// ---------------------------------------------------------------------------

// With block_out, first adds the output of the block before this mixer to the residual:
// residual[stream] += scatter[stream] * block_out. A decode step runs about a thousand small
// kernels, each costing a few microseconds whatever it does, so the mixers fold steps together.
__global__ void hc_rmsnorm_kernel(float* __restrict__ residual, const float* __restrict__ gamma,
                                  float* __restrict__ normalized, int width, int streams, float eps,
                                  const float* __restrict__ block_out, const float* __restrict__ scatter) {
    const int m = blockIdx.y;
    const int st = blockIdx.x;
    const size_t base = (size_t(m) * streams + st) * width;
    float* x = residual + base;
    const float* g = gamma + size_t(st) * width;
    float* y = normalized + base;

    float sq = 0.0f;
    if (block_out) {
        const float weight = scatter[m * streams + st];
        const float* out = block_out + size_t(m) * width;
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const float v = fmaf(weight, out[i], x[i]);
            x[i] = v;
            sq = fmaf(v, v, sq);
        }
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            float v = x[i];
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x < (blockDim.x >> 5)) total = smem[threadIdx.x];
    total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(total / float(width) + eps);
    __syncthreads();
    const float s = inv_rms;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        y[i] = x[i] * s * g[i];
    }
}

__global__ void hc_low_act_kernel(float* __restrict__ down_out, float* __restrict__ low_out,
                                  float* __restrict__ scatter_out, int rank, int streams,
                                  int down_stride, bool has_scatter_in_down, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * down_stride;
    if (idx >= total) return;
    const int m = idx / down_stride;
    const int c = idx % down_stride;
    const float mean = 1.0f / float(streams);
    float v = down_out[idx];
    if (c < rank) {
        v *= mean;
        v *= d_sigmoid(v);
        low_out[m * rank + c] = v;
    } else if (has_scatter_in_down && c < rank + streams) {
        scatter_out[m * streams + (c - rank)] = 2.0f * d_sigmoid(v * mean);
    }
}

__global__ void hc_scatter_act_kernel(float* __restrict__ scatter, int streams, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * streams) return;
    const float mean = 1.0f / float(streams);
    scatter[idx] = 2.0f * d_sigmoid(scatter[idx] * mean);
}

__global__ void hc_reduce_streams_kernel(const float* __restrict__ normalized, const float* __restrict__ gate,
                                         float* __restrict__ hidden, int width, int streams, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * width) return;
    const int m = idx / width;
    const int i = idx % width;
    const float mean = 1.0f / float(streams);
    const size_t base = size_t(m) * streams * width;
    float sum = 0.0f;
    for (int st = 0; st < streams; ++st) {
        const size_t off = base + size_t(st) * width + i;
        sum = fmaf(normalized[off], d_sigmoid(gate[off]), sum);
    }
    hidden[idx] = sum * mean;
}

__global__ void hc_combine_kernel(float* __restrict__ residual, const float* __restrict__ block_out,
                                  const float* __restrict__ scatter, int width, int streams, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * streams * width;
    if (idx >= total) return;
    const int m = idx / (streams * width);
    const int rem = idx % (streams * width);
    const int st = rem / width;
    const int i = rem % width;
    residual[idx] += scatter[m * streams + st] * block_out[m * width + i];
}

// The mixer's low-rank projection of up to NT tokens with its activations applied:
// rows below `rank` feed the gate projection, the rest weigh the block output per stream.
template <Quant Q, int NT>
__global__ void hc_down_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ x,
                               float* __restrict__ low, float* __restrict__ scatter,
                               int K, int M, int rank, int streams) {
    const int row = blockIdx.x;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = x + size_t(min(t, M - 1)) * K;
    float partial[NT];
    dot_quant_rows<Q, NT>(w + size_t(row) * row_bytes, xs, K, threadIdx.x, threadIdx.y, blockDim.y, partial);
    __shared__ float sm[8][NT];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) sm[threadIdx.y][t] = partial[t];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < M) {
        const int m = threadIdx.x;
        float v = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) v += sm[i][m];
        const float mean = 1.0f / float(streams);
        if (row < rank) {
            v *= mean;
            low[m * rank + row] = v * d_sigmoid(v);
        } else {
            scatter[m * streams + (row - rank)] = 2.0f * d_sigmoid(v * mean);
        }
    }
}

// The mixer's gate projection and the gated mean over streams: one warp per hidden channel.
template <Quant Q, int NT>
__global__ void hc_up_reduce_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ low,
                                    const float* __restrict__ normalized, float* __restrict__ hidden,
                                    int K, int width, int streams, int M) {
    const int i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= width) return;
    const float* xs[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xs[t] = low + size_t(min(t, M - 1)) * K;
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
    for (int st = 0; st < streams; ++st) {
        float gate[NT];
        dot_quant_rows<Q, NT>(w + (size_t(st) * width + i) * row_bytes, xs, K, threadIdx.x, 0, 1, gate);
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < M) sum[t] = fmaf(normalized[(size_t(t) * streams + st) * width + i], d_sigmoid(gate[t]), sum[t]);
            }
        }
    }
    if (threadIdx.x == 0) {
        const float mean = 1.0f / float(streams);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < M) hidden[size_t(t) * width + i] = sum[t] * mean;
        }
    }
}

// Calls f with the smallest supported token count that holds M, as a compile-time constant.
template <typename F>
void with_token_count(int M, F&& f) {
    if (M <= 1) f(std::integral_constant<int, 1>{});
    else if (M == 2) f(std::integral_constant<int, 2>{});
    else if (M == 3) f(std::integral_constant<int, 3>{});
    else f(std::integral_constant<int, 4>{});
}

// ---------------------------------------------------------------------------
// PLE kernels (100% GPU-resident state + hash + gather + dilated causal conv)
// ---------------------------------------------------------------------------

__global__ void ple_init_prev_kernel(int64_t* __restrict__ ple_prev, int count, int64_t eos) {
    const int i = threadIdx.x;
    if (i < count) ple_prev[i] = eos;
}

__global__ void ple_hash_update_kernel(const int* __restrict__ tokens, int M,
                                       int64_t* __restrict__ ple_prev,
                                       const int64_t* __restrict__ mults,
                                       const int64_t* __restrict__ offsets,
                                       const int64_t* __restrict__ vocabs,
                                       int64_t* __restrict__ out_indices,
                                       int dilation, int heads_per_ngram, int n_heads, int64_t eos,
                                       int64_t* __restrict__ after_first = nullptr) {
    if (threadIdx.x != 0) return;
    for (int m = 0; m < M; ++m) {
        if (after_first && m == 1) {
            for (int k = 0; k < dilation - 1; ++k) after_first[k] = ple_prev[k];
        }
        const int tok = tokens[m];
        uint64_t mixed = static_cast<uint64_t>(tok) * static_cast<uint64_t>(mults[0]);
        bool cut = false;
        int64_t* idx_m = out_indices + size_t(m) * n_heads;
        for (int back = 1; back < dilation; ++back) {
            int64_t prev = ple_prev[back - 1];
            cut = cut || (prev == eos);
            mixed ^= static_cast<uint64_t>(cut ? eos : prev) * static_cast<uint64_t>(mults[back]);
            for (int g = 0; g < heads_per_ngram; ++g) {
                const int h = (back - 1) * heads_per_ngram + g;
                idx_m[h] = offsets[h] + static_cast<int64_t>(mixed % static_cast<uint64_t>(vocabs[h]));
            }
        }
        for (int k = dilation - 2; k > 0; --k) ple_prev[k] = ple_prev[k - 1];
        if (dilation > 1) ple_prev[0] = static_cast<int64_t>(tok);
    }
}

template <Quant Q>
__global__ void ple_gather_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                                  const int64_t* __restrict__ indices, float* __restrict__ out,
                                  int head_dim, int n_heads, int width, float table_scale) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= n_heads) return;
    const int64_t row_idx = indices[size_t(m) * n_heads + h];
    const uint8_t* src = table + size_t(row_idx) * row_bytes;
    float* dst = out + size_t(m) * width + size_t(h) * head_dim;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    if constexpr (Q == QUANT_Q5_0) {
        const int nb = head_dim >> 5;
        const int lo_idx = 6 + (lane & 15), lo_shift = (lane >> 4) << 2;
        const int hi_idx = 2 + (lane >> 3), hi_shift = lane & 7;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 22;
            const int low = (blk[lo_idx] >> lo_shift) & 15;
            const int high = (blk[hi_idx] >> hi_shift) & 1;
            dst[(b << 5) + lane] = load_half_u8(blk) * float((low | (high << 4)) - 16) * table_scale;
        }
    } else if constexpr (Q == QUANT_IQ4_NL) {
        const int nb = head_dim >> 5;
        const int q_idx = 2 + (lane & 15), q_shift = (lane >> 4) << 2;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 18;
            dst[(b << 5) + lane] = load_half_u8(blk) * float(kIQ4NLValues[(blk[q_idx] >> q_shift) & 15]) * table_scale;
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const int nb = head_dim >> 5;
        for (int b = warp; b < nb; b += nwarps) {
            const uint8_t* blk = src + size_t(b) * 34;
            dst[(b << 5) + lane] = load_half_u8(blk) * float(static_cast<int8_t>(blk[2 + lane])) * table_scale;
        }
    } else if constexpr (Q == QUANT_F16) {
        const __half* wh = reinterpret_cast<const __half*>(src);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = __half2float(wh[i]) * table_scale;
    } else if constexpr (Q == QUANT_BF16) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = load_bf16_u8(src + size_t(i) * 2) * table_scale;
    } else if constexpr (Q == QUANT_F32) {
        const float* wf = reinterpret_cast<const float*>(src);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = wf[i] * table_scale;
    }
}

__global__ void ple_gate_conv_add_kernel(float* __restrict__ residual,
                                         const float* __restrict__ key,
                                         const float* __restrict__ value,
                                         const float* __restrict__ norm_key,
                                         const float* __restrict__ norm_query,
                                         const float* __restrict__ norm_conv,
                                         const float* __restrict__ conv_w,
                                         float* __restrict__ hist_buf,
                                         int width, int streams, int kernel_sz, int dilation,
                                         int hist_cap, const int* __restrict__ d_pos, int pos_offset, float eps) {
    const int pos = *d_pos + pos_offset;
    const int st = blockIdx.x;
    const int start = st * width;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float smem_k[8], smem_q[8], smem_dot[8], smem_v[8];
    __shared__ float s_kn, s_qn, s_gate, s_vn;

    float ksq = 0.0f, qsq = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float kv = key[start + i];
        float qv = residual[start + i];
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    ksq = warp_reduce_sum(ksq);
    qsq = warp_reduce_sum(qsq);
    if (lane == 0) { smem_k[warp] = ksq; smem_q[warp] = qsq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < nwarps; ++w) { tk += smem_k[w]; tq += smem_q[w]; }
        s_kn = rsqrtf(tk / float(width) + eps);
        s_qn = rsqrtf(tq / float(width) + eps);
    }
    __syncthreads();

    float dot = 0.0f;
    const float kn = s_kn, qn = s_qn;
    for (int i = tid; i < width; i += blockDim.x) {
        float a = key[start + i] * kn * norm_key[start + i];
        float b = residual[start + i] * qn * norm_query[start + i];
        dot = fmaf(a, b, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int w = 0; w < nwarps; ++w) td += smem_dot[w];
        td *= rsqrtf(float(width));
        float sr = (td == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(td), 1e-6f)), td);
        s_gate = d_sigmoid(sr);
    }
    __syncthreads();

    const float gate = s_gate;
    float vsq = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float gv = value[i] * gate;
        vsq = fmaf(gv, gv, vsq);
    }
    vsq = warp_reduce_sum(vsq);
    if (lane == 0) smem_v[warp] = vsq;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int w = 0; w < nwarps; ++w) tv += smem_v[w];
        s_vn = rsqrtf(tv / float(width) + eps);
    }
    __syncthreads();

    const float vn = s_vn;
    const size_t hidden_size = size_t(streams) * width;
    const int cur_slot = pos % hist_cap;
    float* cur_norm = hist_buf + size_t(cur_slot) * hidden_size + start;
    for (int i = tid; i < width; i += blockDim.x) {
        float gv = value[i] * gate;
        cur_norm[i] = gv * vn * norm_conv[start + i];
    }
    __syncthreads();

    for (int i = tid; i < width; i += blockDim.x) {
        float cval = 0.0f;
        const int gidx = start + i;
        for (int k = 0; k < kernel_sz; ++k) {
            const int back = (kernel_sz - 1 - k) * dilation;
            if (back <= pos) {
                const int slot = (pos - back) % hist_cap;
                cval = fmaf(conv_w[gidx * kernel_sz + k], hist_buf[size_t(slot) * hidden_size + gidx], cval);
            }
        }
        float gv = value[i] * gate;
        residual[gidx] += gv + cval * d_sigmoid(cval);
    }
}

// ---------------------------------------------------------------------------
// Recurrent GatedDeltaNet kernels (single-token decode + register-resident chunk prefill)
// ---------------------------------------------------------------------------

__global__ void recurrent_conv_silu_decode_kernel(float* __restrict__ qkv, float* __restrict__ conv_state,
                                                  const float* __restrict__ conv_w,
                                                  int channels, int taps, const int* __restrict__ d_pos) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int next_slot = (*d_pos) % taps;
    conv_state[size_t(next_slot) * channels + c] = qkv[c];
    const int new_next = (next_slot + 1) % taps;
    float sum = 0.0f;
    for (int t = 0; t < taps; ++t) {
        const int slot = (new_next + t) % taps;
        sum = fmaf(conv_state[size_t(slot) * channels + c], conv_w[c * taps + t], sum);
    }
    qkv[c] = sum * d_sigmoid(sum);
}

__global__ void recurrent_conv_silu_chunk_kernel(float* __restrict__ qkv_base, size_t qkv_stride,
                                                 float* __restrict__ conv_state,
                                                 const float* __restrict__ conv_w,
                                                 int channels, int taps, int start_pos, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float buf[8];
    float w[8];
    for (int t = 0; t < taps; ++t) {
        buf[t] = conv_state[size_t(t) * channels + c];
        w[t] = conv_w[c * taps + t];
    }
    int cur = start_pos % taps;
    for (int m = 0; m < M; ++m) {
        float* qkv_m = qkv_base + size_t(m) * qkv_stride;
        buf[cur] = qkv_m[c];
        int next = (cur + 1 == taps) ? 0 : (cur + 1);
        float sum = 0.0f;
        int slot = next;
        for (int t = 0; t < taps; ++t) {
            sum = fmaf(buf[slot], w[t], sum);
            slot = (slot + 1 == taps) ? 0 : (slot + 1);
        }
        qkv_m[c] = sum * d_sigmoid(sum);
        cur = next;
    }
    for (int t = 0; t < taps; ++t) {
        conv_state[size_t(t) * channels + c] = buf[t];
    }
}

__global__ void recurrent_l2_norm_chunk_kernel(float* __restrict__ qkv_base, size_t qkv_stride,
                                               int dim, int key_heads, float eps) {
    const int m = blockIdx.y;
    const int idx = blockIdx.x;
    float* vec = qkv_base + size_t(m) * qkv_stride + size_t(idx) * dim;
    const int lane = threadIdx.x;
    float sq = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = vec[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    const float scale = rsqrtf(__shfl_sync(0xffffffff, sq, 0) + eps);
    for (int i = lane; i < dim; i += 32) vec[i] *= scale;
}

__global__ void recurrent_deltanet_decode_kernel(const float* __restrict__ qkv,
                                                 const float* __restrict__ z,
                                                 const float* __restrict__ beta,
                                                 const float* __restrict__ alpha,
                                                 const float* __restrict__ dt,
                                                 const float* __restrict__ ssm_a,
                                                 const float* __restrict__ ssm_norm,
                                                 float* __restrict__ state_mem,
                                                 float* __restrict__ output,
                                                 int dim, int key_heads, int value_heads, float eps) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int key_width = key_heads * dim;
    const int kh = head % key_heads;
    const float* q_g = qkv + kh * dim;
    const float* k_g = qkv + key_width + kh * dim;
    const float* v_g = qkv + 2 * key_width + head * dim;
    const float* z_g = z + head * dim;

    __shared__ float sq[256];
    __shared__ float sk[256];
    __shared__ float sout[256];

    for (int i = tid; i < dim; i += blockDim.x) {
        sq[i] = q_g[i];
        sk[i] = k_g[i];
    }
    __syncthreads();

    const float decay = expf(ssm_a[head] * d_softplus(alpha[head] + dt[head]));
    const float update = d_sigmoid(beta[head]);
    const float q_scale = rsqrtf(float(dim));
    const size_t head_state_off = size_t(head) * dim * dim;

    if (dim == 128) {
        const float4 kv = reinterpret_cast<const float4*>(sk)[lane];
        const float4 qv = reinterpret_cast<const float4*>(sq)[lane];
        for (int j = warp; j < 128; j += 8) {
            float4* row_ptr = reinterpret_cast<float4*>(state_mem + head_state_off + size_t(j) * 128);
            float4 rv = row_ptr[lane];
            rv.x *= decay; rv.y *= decay; rv.z *= decay; rv.w *= decay;
            float pred = rv.x * kv.x + rv.y * kv.y + rv.z * kv.z + rv.w * kv.w;
            pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
            const float delta = (v_g[j] - pred) * update;
            rv.x = fmaf(delta, kv.x, rv.x);
            rv.y = fmaf(delta, kv.y, rv.y);
            rv.z = fmaf(delta, kv.z, rv.z);
            rv.w = fmaf(delta, kv.w, rv.w);
            row_ptr[lane] = rv;
            float val = rv.x * qv.x + rv.y * qv.y + rv.z * qv.z + rv.w * qv.w;
            val = warp_reduce_sum(val);
            if (lane == 0) sout[j] = val * q_scale;
        }
    } else {
        for (int j = warp; j < dim; j += 8) {
            float* row = state_mem + head_state_off + size_t(j) * dim;
            float pred = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                float r = row[i] * decay;
                row[i] = r;
                pred = fmaf(r, sk[i], pred);
            }
            pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
            const float delta = (v_g[j] - pred) * update;
            float val = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                float r = fmaf(delta, sk[i], row[i]);
                row[i] = r;
                val = fmaf(r, sq[i], val);
            }
            val = warp_reduce_sum(val);
            if (lane == 0) sout[j] = val * q_scale;
        }
    }
    __syncthreads();

    __shared__ float s_inv_rms;
    __shared__ float sm_rms[8];
    float ssq = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float v = sout[j];
        ssq = fmaf(v, v, ssq);
    }
    ssq = warp_reduce_sum(ssq);
    if (lane == 0) sm_rms[warp] = ssq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_rms[w];
        s_inv_rms = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    float* out_h = output + head * dim;
    for (int j = tid; j < dim; j += blockDim.x) {
        out_h[j] = sout[j] * inv_rms * ssm_norm[j] * d_sigmoid(z_g[j]);
    }
}

// Register-resident chunk GatedDeltaNet prefill: loads each state row ONCE across all M tokens!
__global__ void recurrent_deltanet_chunk_kernel(const float* __restrict__ qkv_base, size_t qkv_stride,
                                                const float* __restrict__ beta_base, size_t ba_stride,
                                                const float* __restrict__ alpha_base, size_t alpha_stride,
                                                const float* __restrict__ dt,
                                                const float* __restrict__ ssm_a,
                                                float* __restrict__ state_mem,
                                                float* __restrict__ raw_out,
                                                int dim, int key_heads, int value_heads, int M,
                                                float* __restrict__ after_first = nullptr) {
    // after_first receives the state as the first token left it, to undo the tokens after it.
    // Each state row walks the tokens in order. Blocks along y share the rows of a head.
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const int key_width = key_heads * dim;
    const int val_width = value_heads * dim;
    const int kh = head % key_heads;
    const float a_h = ssm_a[head];
    const float dt_h = dt[head];
    const float q_scale = rsqrtf(float(dim));
    const size_t head_state_off = size_t(head) * dim * dim;

    // Precompute decay[m] and update[m] for this head in shared memory.
    __shared__ float s_decay[kMaxPrefillChunk];
    __shared__ float s_update[kMaxPrefillChunk];
    for (int m = tid; m < M; m += blockDim.x) {
        const float al = alpha_base[size_t(m) * alpha_stride + head];
        const float bt = beta_base[size_t(m) * ba_stride + head];
        s_decay[m] = expf(a_h * d_softplus(al + dt_h));
        s_update[m] = d_sigmoid(bt);
    }
    __syncthreads();

    if (dim == 128) {
        for (int j = blockIdx.y * nwarps + warp; j < 128; j += gridDim.y * nwarps) {
            float4* row_ptr = reinterpret_cast<float4*>(state_mem + head_state_off + size_t(j) * 128);
            float4 rv = row_ptr[lane];
            for (int m = 0; m < M; ++m) {
                const float* qkv_m = qkv_base + size_t(m) * qkv_stride;
                const float4 qv = reinterpret_cast<const float4*>(qkv_m + kh * 128)[lane];
                const float4 kv = reinterpret_cast<const float4*>(qkv_m + key_width + kh * 128)[lane];
                const float vj = qkv_m[2 * key_width + head * 128 + j];
                const float decay = s_decay[m];
                const float update = s_update[m];

                rv.x *= decay; rv.y *= decay; rv.z *= decay; rv.w *= decay;
                float pred = rv.x * kv.x + rv.y * kv.y + rv.z * kv.z + rv.w * kv.w;
                pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
                const float delta = (vj - pred) * update;
                rv.x = fmaf(delta, kv.x, rv.x);
                rv.y = fmaf(delta, kv.y, rv.y);
                rv.z = fmaf(delta, kv.z, rv.z);
                rv.w = fmaf(delta, kv.w, rv.w);
                float val = rv.x * qv.x + rv.y * qv.y + rv.z * qv.z + rv.w * qv.w;
                val = warp_reduce_sum(val);
                if (lane == 0) raw_out[size_t(m) * val_width + head * 128 + j] = val * q_scale;
                if (after_first && m == 0) {
                    reinterpret_cast<float4*>(after_first + head_state_off + size_t(j) * 128)[lane] = rv;
                }
            }
            row_ptr[lane] = rv;
        }
    } else {
        for (int j = blockIdx.y * nwarps + warp; j < dim; j += gridDim.y * nwarps) {
            float* row = state_mem + head_state_off + size_t(j) * dim;
            for (int m = 0; m < M; ++m) {
                const float* qkv_m = qkv_base + size_t(m) * qkv_stride;
                const float* q_g = qkv_m + kh * dim;
                const float* k_g = qkv_m + key_width + kh * dim;
                const float vj = qkv_m[2 * key_width + head * dim + j];
                const float decay = s_decay[m];
                const float update = s_update[m];
                float pred = 0.0f;
                for (int i = lane; i < dim; i += 32) {
                    float r = row[i] * decay;
                    row[i] = r;
                    pred = fmaf(r, k_g[i], pred);
                }
                pred = __shfl_sync(0xffffffff, warp_reduce_sum(pred), 0);
                const float delta = (vj - pred) * update;
                float val = 0.0f;
                for (int i = lane; i < dim; i += 32) {
                    float r = fmaf(delta, k_g[i], row[i]);
                    row[i] = r;
                    val = fmaf(r, q_g[i], val);
                }
                val = warp_reduce_sum(val);
                if (lane == 0) raw_out[size_t(m) * val_width + head * dim + j] = val * q_scale;
                if (after_first && m == 0) {
                    float* copy = after_first + head_state_off + size_t(j) * dim;
                    for (int i = lane; i < dim; i += 32) copy[i] = row[i];
                }
            }
        }
    }
}

__global__ void recurrent_rmsnorm_gate_chunk_kernel(float* __restrict__ out,
                                                    const float* __restrict__ z_base, size_t z_stride,
                                                    const float* __restrict__ ssm_norm,
                                                    int dim, int value_heads, float eps) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int val_width = value_heads * dim;

    float* oh = out + size_t(m) * val_width + head * dim;
    const float* zh = z_base + size_t(m) * z_stride + head * dim;

    float sq = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float v = oh[j];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    __shared__ float s_inv;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w];
        s_inv = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int j = tid; j < dim; j += blockDim.x) {
        oh[j] = oh[j] * inv * ssm_norm[j] * d_sigmoid(zh[j]);
    }
}

// ---------------------------------------------------------------------------
// Attention + 100% GPU-Side QSA Sparse Indexer & Radix Top-K kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ void apply_norm_rope_warp(float* head, const float* norm,
                                                     const float* rope_freq, int dim,
                                                     int pairs, int pos, float eps, int lane) {
    float sq = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = head[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sq, 0) / float(dim) + eps);
    for (int i = lane; i < dim; i += 32) {
        head[i] = (head[i] * inv_rms) * norm[i];
    }
    __syncwarp();
    for (int i = lane; i < pairs; i += 32) {
        const float theta = float(pos) * rope_freq[i];
        float s, c;
        sincosf(theta, &s, &c);
        const float x = head[i];
        const float y = head[i + pairs];
        head[i] = c * x - s * y;
        head[i + pairs] = s * x + c * y;
    }
}

__global__ void attn_k_store_chunk_kernel(float* __restrict__ k, const float* __restrict__ v,
                                          const float* __restrict__ k_norm, const float* __restrict__ rope_freq,
                                          __half* __restrict__ k_cache, __half* __restrict__ v_cache,
                                          int kv_heads, int head_dim, int pairs,
                                          const int* __restrict__ d_pos, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= kv_heads) return;
    const int pos = *d_pos + m;
    const int lane = threadIdx.x;
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    float* kh = k + size_t(m) * kv_stride + size_t(h) * head_dim;
    const float* vh = v + size_t(m) * kv_stride + size_t(h) * head_dim;
    apply_norm_rope_warp(kh, k_norm, rope_freq, head_dim, pairs, pos, eps, lane);
    __syncwarp();
    const size_t dst_off = size_t(pos) * kv_stride + size_t(h) * head_dim;
    for (int i = lane; i < head_dim; i += 32) {
        k_cache[dst_off + i] = __float2half_rn(kh[i]);
        v_cache[dst_off + i] = __float2half_rn(vh[i]);
    }
}

__global__ void attn_q_norm_rope_chunk_kernel(float* __restrict__ qg, const float* __restrict__ q_norm,
                                              const float* __restrict__ rope_freq,
                                              int heads, int head_dim, int pairs,
                                              const int* __restrict__ d_pos, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= heads) return;
    const int pos = *d_pos + m;
    const size_t qg_stride = size_t(2) * heads * head_dim;
    float* qh = qg + size_t(m) * qg_stride + size_t(h) * 2 * head_dim;
    apply_norm_rope_warp(qh, q_norm, rope_freq, head_dim, pairs, pos, eps, threadIdx.x);
}

__global__ void qsa_pool_update_kernel(const float* __restrict__ raw_k, float* __restrict__ pool_sum,
                                       const float* __restrict__ idx_k_norm, const float* __restrict__ rope_freq,
                                       __half* __restrict__ pooled_keys,
                                       int dim, int pairs, int pool_size,
                                       const int* __restrict__ d_pos, int pos_offset, float eps) {
    const int pos = *d_pos + pos_offset;
    const int lane = threadIdx.x;
    for (int i = lane; i < dim; i += 32) {
        pool_sum[i] += __half2float(__float2half_rn(raw_k[i]));
    }
    __syncwarp();
    const int length = pos + 1;
    if (length % pool_size == 0) {
        const float inv_p = 1.0f / float(pool_size);
        for (int i = lane; i < dim; i += 32) pool_sum[i] *= inv_p;
        __syncwarp();
        apply_norm_rope_warp(pool_sum, idx_k_norm, rope_freq, dim, pairs, length - pool_size, eps, lane);
        __syncwarp();
        const int pool_idx = length / pool_size - 1;
        __half* dst = pooled_keys + size_t(pool_idx) * dim;
        for (int i = lane; i < dim; i += 32) {
            dst[i] = __float2half_rn(pool_sum[i]);
            pool_sum[i] = 0.0f;
        }
    }
}

__global__ void qsa_q_norm_rope_kernel(float* __restrict__ iq, const float* __restrict__ idx_q_norm,
                                       const float* __restrict__ rope_freq,
                                       int index_heads, int dim, int pairs,
                                       const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools, float eps) {
    // blockIdx.y is the token within a prefill chunk.
    const int pos = *d_pos + pos_offset + blockIdx.y;
    if ((pos + 1) / pool_size <= top_pools) return;
    const int h = blockIdx.x;
    if (h >= index_heads) return;
    apply_norm_rope_warp(iq + (size_t(blockIdx.y) * index_heads + h) * dim, idx_q_norm, rope_freq, dim, pairs, pos,
                         eps, threadIdx.x);
}

// The pooled index keys of a prefill chunk. Sums carry across tokens, so one warp walks the chunk.
__global__ void qsa_pool_update_chunk_kernel(const float* __restrict__ raw_k, float* __restrict__ pool_sum,
                                             const float* __restrict__ idx_k_norm, const float* __restrict__ rope_freq,
                                             __half* __restrict__ pooled_keys,
                                             int dim, int pairs, int pool_size,
                                             const int* __restrict__ d_pos, int M, float eps,
                                             float* __restrict__ after_first = nullptr) {
    const int lane = threadIdx.x;
    for (int m = 0; m < M; ++m) {
        if (after_first && m == 1) {
            for (int i = lane; i < dim; i += 32) after_first[i] = pool_sum[i];
            __syncwarp();
        }
        const float* raw = raw_k + size_t(m) * dim;
        for (int i = lane; i < dim; i += 32) {
            pool_sum[i] += __half2float(__float2half_rn(raw[i]));
        }
        __syncwarp();
        const int length = *d_pos + m + 1;
        if (length % pool_size) continue;
        const float inv_p = 1.0f / float(pool_size);
        for (int i = lane; i < dim; i += 32) pool_sum[i] *= inv_p;
        __syncwarp();
        apply_norm_rope_warp(pool_sum, idx_k_norm, rope_freq, dim, pairs, length - pool_size, eps, lane);
        __syncwarp();
        __half* dst = pooled_keys + size_t(length / pool_size - 1) * dim;
        for (int i = lane; i < dim; i += 32) {
            dst[i] = __float2half_rn(pool_sum[i]);
            pool_sum[i] = 0.0f;
        }
        __syncwarp();
    }
}

__global__ void qsa_score_pools_chunk_kernel(const float* __restrict__ iq, const __half* __restrict__ pooled_keys,
                                             float* __restrict__ scores, const int* __restrict__ d_pos,
                                             int pool_size, int top_pools, int index_heads, int dim,
                                             int score_stride) {
    const int m = blockIdx.y;
    const int pools = (*d_pos + m + 1) / pool_size;
    if (pools <= top_pools) return;
    const int lane = threadIdx.x;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;
    iq += size_t(m) * index_heads * dim;
    scores += size_t(m) * score_stride;
    for (int p = warp_id; p < pools; p += total_warps) {
        const __half* pk = pooled_keys + size_t(p) * dim;
        float total = 0.0f;
        for (int h = 0; h < index_heads; ++h) {
            const float* qh = iq + size_t(h) * dim;
            float dot = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                dot = fmaf(qh[i], __half2float(pk[i]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0 && dot > 0.0f) total += dot;
        }
        if (lane == 0) scores[p] = total;
    }
}

// Fixed-grid grid-stride QSA pool scoring (100% CUDA Graph compatible!)
__global__ void qsa_score_pools_kernel(const float* __restrict__ iq, const __half* __restrict__ pooled_keys,
                                       float* __restrict__ scores,
                                       const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools, int index_heads, int dim) {
    const int pos = *d_pos + pos_offset;
    const int pools = (pos + 1) / pool_size;
    if (pools <= top_pools) return;
    const int lane = threadIdx.x;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int total_warps = gridDim.x * blockDim.y;
    for (int p = warp_id; p < pools; p += total_warps) {
        const __half* pk = pooled_keys + size_t(p) * dim;
        float total = 0.0f;
        for (int h = 0; h < index_heads; ++h) {
            const float* qh = iq + size_t(h) * dim;
            float dot = 0.0f;
            for (int i = lane; i < dim; i += 32) {
                dot = fmaf(qh[i], __half2float(pk[i]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0 && dot > 0.0f) total += dot;
        }
        if (lane == 0) scores[p] = total;
    }
}

// Exact GPU-side 4-pass 8-bit Radix Top-K pool selection with tie-breaking (smaller pool index wins)
// and strictly ascending output order. ZERO host syncs, 100% CUDA Graph compatible!
// Each block selects for one token of a prefill chunk. Decode launches one block.
__global__ void qsa_topk_select_kernel(const float* __restrict__ scores,
                                       const int* __restrict__ d_pos, int pos_offset,
                                       int pool_size, int top_pools,
                                       int* __restrict__ selected_pos,
                                       int* __restrict__ d_visible,
                                       int* __restrict__ d_use_selected,
                                       int score_stride = 0, int selected_stride = 0) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos = *d_pos + pos_offset + blockIdx.x;
    scores += size_t(blockIdx.x) * score_stride;
    selected_pos += size_t(blockIdx.x) * selected_stride;
    d_visible += blockIdx.x;
    d_use_selected += blockIdx.x;
    const int length = pos + 1;
    const int pools = length / pool_size;

    if (pool_size <= 0 || pools <= top_pools) {
        if (tid == 0) {
            *d_visible = length;
            *d_use_selected = 0;
        }
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_warp_counts[8];
    __shared__ int s_warp_offsets[8];
    __shared__ int s_chunk_total;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = top_pools;
    }
    __syncthreads();

    // 4-pass 8-bit radix selection to find the exact K-th largest ordered float key
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int p = tid; p < pools; p += 256) {
            const uint32_t k = float_to_ordered_u32(scores[p]);
            if ((k & msk) == pref) {
                atomicAdd(&hist[(k >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const int cnt = static_cast<int>(hist[b]);
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    s_mask = msk | (0xffu << shift);
                    s_rem = rem;
                    break;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int rem_eq = s_rem;

    // Single ascending pass: take all key > threshold and the first rem_eq with key == threshold
    int eq_seen = 0;
    int out_seen = 0;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = 0; base < pools; base += 256) {
        const int p = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (p < pools) {
            const uint32_t k = float_to_ordered_u32(scores[p]);
            is_gt = (k > threshold);
            is_eq = (k == threshold);
        }

        // Block exclusive prefix sum of is_eq
        const uint32_t eq_ballot = __ballot_sync(0xffffffff, is_eq);
        const int eq_in_warp = __popc(eq_ballot & lane_mask);
        if (lane == 0) s_warp_counts[warp] = __popc(eq_ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                s_warp_offsets[w] = acc;
                acc += s_warp_counts[w];
            }
            s_chunk_total = acc;
        }
        __syncthreads();
        const int eq_rank = eq_seen + s_warp_offsets[warp] + eq_in_warp;
        eq_seen += s_chunk_total;
        __syncthreads();

        const bool take = is_gt || (is_eq && (eq_rank < rem_eq));

        // Block exclusive prefix sum of take
        const uint32_t take_ballot = __ballot_sync(0xffffffff, take);
        const int take_in_warp = __popc(take_ballot & lane_mask);
        if (lane == 0) s_warp_counts[warp] = __popc(take_ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                s_warp_offsets[w] = acc;
                acc += s_warp_counts[w];
            }
            s_chunk_total = acc;
        }
        __syncthreads();
        if (take) {
            const int out_pool = out_seen + s_warp_offsets[warp] + take_in_warp;
            const int out_base = out_pool * pool_size;
            const int src_base = p * pool_size;
            for (int j = 0; j < pool_size; ++j) {
                selected_pos[out_base + j] = src_base + j;
            }
        }
        out_seen += s_chunk_total;
        __syncthreads();
    }

    const int tail_start = pools * pool_size;
    const int tail_len = length - tail_start;
    const int sel_base = top_pools * pool_size;
    for (int j = tid; j < tail_len; j += 256) {
        selected_pos[sel_base + j] = tail_start + j;
    }
    if (tid == 0) {
        *d_visible = sel_base + tail_len;
        *d_use_selected = 1;
    }
}

// Online-softmax GQA FlashDecoding kernel (reads visible & use_selected from GPU scalars!)
__global__ void gqa_attention_decode_kernel(const float* __restrict__ qg,
                                            const __half* __restrict__ k_cache,
                                            const __half* __restrict__ v_cache,
                                            const int* __restrict__ selected_pos,
                                            const int* __restrict__ d_visible,
                                            const int* __restrict__ d_use_selected,
                                            float* __restrict__ out,
                                            int heads, int kv_heads, int head_dim) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = 8;

    const int visible = *d_visible;
    const bool use_sel = (*d_use_selected != 0);

    const float* q_ptr = qg + size_t(h) * 2 * head_dim;
    const float* g_ptr = q_ptr + head_dim;
    const int kv_h = h / (heads / kv_heads);
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    const size_t kv_head_off = size_t(kv_h) * head_dim;
    const float scale = rsqrtf(float(head_dim));

    __shared__ float sq[256];
    for (int i = tid; i < head_dim; i += blockDim.x) sq[i] = q_ptr[i];
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const int elems_per_lane = head_dim >> 5;

    for (int j = warp; j < visible; j += nwarps) {
        const int pos = use_sel ? selected_pos[j] : j;
        const __half* kp = k_cache + size_t(pos) * kv_stride + kv_head_off;
        const __half* vp = v_cache + size_t(pos) * kv_stride + kv_head_off;

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                dot = fmaf(sq[i], __half2float(kp[i]), dot);
            }
        }
        dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                acc[e] = acc[e] * alpha + p * __half2float(vp[i]);
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];

    if (lane == 0) {
        sm_m[warp] = m_val;
        sm_l[warp] = l_val;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems_per_lane) sm_acc[warp][(e << 5) + lane] = acc[e];
    }
    __syncthreads();

    float* out_h = out + size_t(h) * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        }
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float factor = expf(sm_m[w] - gm);
                num = fmaf(sm_acc[w][i], factor, num);
                den = fmaf(sm_l[w], factor, den);
            }
        }
        out_h[i] = (num / den) * d_sigmoid(g_ptr[i]);
    }
}

// Batched dense causal GQA prefill kernel (when all M tokens in chunk have pools <= top_pools)
__global__ void gqa_attention_dense_chunk_kernel(const float* __restrict__ qg,
                                                 const __half* __restrict__ k_cache,
                                                 const __half* __restrict__ v_cache,
                                                 float* __restrict__ out,
                                                 int heads, int kv_heads, int head_dim, int start_pos) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int visible = start_pos + m + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = 8;

    const size_t qg_stride = size_t(2) * heads * head_dim;
    const float* q_ptr = qg + size_t(m) * qg_stride + size_t(h) * 2 * head_dim;
    const float* g_ptr = q_ptr + head_dim;
    const int kv_h = h / (heads / kv_heads);
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    const size_t kv_head_off = size_t(kv_h) * head_dim;
    const float scale = rsqrtf(float(head_dim));

    __shared__ float sq[256];
    for (int i = tid; i < head_dim; i += blockDim.x) sq[i] = q_ptr[i];
    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;
    const int elems_per_lane = head_dim >> 5;

    for (int pos = warp; pos < visible; pos += nwarps) {
        const __half* kp = k_cache + size_t(pos) * kv_stride + kv_head_off;
        const __half* vp = v_cache + size_t(pos) * kv_stride + kv_head_off;

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                dot = fmaf(sq[i], __half2float(kp[i]), dot);
            }
        }
        dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                const int i = (e << 5) + lane;
                acc[e] = acc[e] * alpha + p * __half2float(vp[i]);
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][256];

    if (lane == 0) {
        sm_m[warp] = m_val;
        sm_l[warp] = l_val;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems_per_lane) sm_acc[warp][(e << 5) + lane] = acc[e];
    }
    __syncthreads();

    float* out_h = out + size_t(m) * heads * head_dim + size_t(h) * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float gm = -1e30f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        }
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float factor = expf(sm_m[w] - gm);
                num = fmaf(sm_acc[w][i], factor, num);
                den = fmaf(sm_l[w], factor, den);
            }
        }
        out_h[i] = (num / den) * d_sigmoid(g_ptr[i]);
    }
}

// ---------------------------------------------------------------------------
// MoE Routing + Decode Fused Kernels + Batched Grouped Prefill Kernels
// ---------------------------------------------------------------------------

__global__ void moe_route_topk_batch_kernel(const float* __restrict__ logits, int n_experts, int k_used,
                                            int* __restrict__ out_ids, float* __restrict__ out_weights) {
    // One block of 256 threads per token. Each thread ranks one expert: the experts with a
    // larger logit, or an equal logit and a lower index, come before it.
    const int m = blockIdx.x;
    const float* row_logits = logits + size_t(m) * n_experts;
    int* dst_ids = out_ids + size_t(m) * k_used;
    float* dst_w = out_weights + size_t(m) * k_used;

    __shared__ float s_val[256];
    __shared__ float s_top[kMaxTopExperts];
    const int tid = threadIdx.x;
    if (tid < 256) s_val[tid] = tid < n_experts ? row_logits[tid] : -INFINITY;
    __syncthreads();
    if (tid < n_experts) {
        const float mine = s_val[tid];
        int rank = 0;
        for (int e = 0; e < n_experts; ++e) {
            const float other = s_val[e];
            rank += other > mine || (other == mine && e < tid);
        }
        if (rank < k_used) {
            dst_ids[rank] = tid;
            s_top[rank] = mine;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float max_l = s_top[0];
        float vals[kMaxTopExperts];
        float sum = 0.0f;
        for (int slot = 0; slot < k_used; ++slot) {
            vals[slot] = expf(s_top[slot] - max_l);
            sum += vals[slot];
        }
        for (int slot = 0; slot < k_used; ++slot) dst_w[slot] = vals[slot] / sum;
    }
}

// Group M*k_used token-expert assignments by expert ID on GPU (1 block, zero host sync)
__global__ void moe_bucket_tokens_kernel(const int* __restrict__ exp_ids, const float* __restrict__ exp_w,
                                         int M, int k_used, int n_experts,
                                         int* __restrict__ exp_offsets,
                                         int* __restrict__ bucket_tok,
                                         float* __restrict__ bucket_w,
                                         int* __restrict__ bucket_pos) {
    __shared__ int counts[256];
    __shared__ int cursor[256];
    const int tid = threadIdx.x;
    if (tid < n_experts) counts[tid] = 0;
    __syncthreads();

    const int total = M * k_used;
    for (int i = tid; i < total; i += blockDim.x) {
        atomicAdd(&counts[exp_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            exp_offsets[e] = acc;
            cursor[e] = acc;
            acc += counts[e];
        }
        exp_offsets[n_experts] = acc;
    }
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        const int e = exp_ids[i];
        const int dst = atomicAdd(&cursor[e], 1);
        bucket_tok[dst] = i / k_used;
        bucket_w[dst] = exp_w[i];
        if (bucket_pos) bucket_pos[i] = dst;
    }
}

__global__ void moe_init_shared_out_kernel(float* __restrict__ out,
                                           const float* __restrict__ sh_out,
                                           const float* __restrict__ sh_logit,
                                           int width, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * width) return;
    const int m = idx / width;
    out[idx] = sh_out[idx] * d_sigmoid(sh_logit[m]);
}

template <Quant Q>
__global__ void moe_fused_gate_up_swiglu_kernel(const uint8_t* __restrict__ gate_up_exps,
                                                size_t row_bytes, size_t expert_bytes,
                                                const float* __restrict__ hidden,
                                                const int* __restrict__ exp_ids,
                                                float* __restrict__ moe_mid,
                                                int K, int ff_dim, int k_used,
        const int* __restrict__ slot_of) {
    // blockIdx.y counts the routed experts of every token in the step.
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int exp = exp_ids[slot];
    hidden += size_t(slot / k_used) * K;
    const uint8_t* base = gate_up_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes;
    const float g = dot_quant_row_warp<Q>(base + size_t(row) * row_bytes, hidden, K, threadIdx.x);
    const float u = dot_quant_row_warp<Q>(base + size_t(row + ff_dim) * row_bytes, hidden, K, threadIdx.x);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
}

template <Quant Q>
__global__ void moe_sep_gate_up_swiglu_kernel(const uint8_t* __restrict__ gate_exps, size_t g_row_bytes, size_t g_exp_bytes,
                                              const uint8_t* __restrict__ up_exps, size_t u_row_bytes, size_t u_exp_bytes,
                                              const float* __restrict__ hidden,
                                              const int* __restrict__ exp_ids,
                                              float* __restrict__ moe_mid,
                                              int K, int ff_dim, int k_used,
        const int* __restrict__ slot_of) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int slot = blockIdx.y;
    if (row >= ff_dim) return;
    const int exp = exp_ids[slot];
    hidden += size_t(slot / k_used) * K;
    const float g = dot_quant_row_warp<Q>(gate_exps + size_t(slot_of ? slot_of[exp] : exp) * g_exp_bytes + size_t(row) * g_row_bytes, hidden, K, threadIdx.x);
    const float u = dot_quant_row_warp<Q>(up_exps + size_t(slot_of ? slot_of[exp] : exp) * u_exp_bytes + size_t(row) * u_row_bytes, hidden, K, threadIdx.x);
    if (threadIdx.x == 0) moe_mid[size_t(slot) * ff_dim + row] = (g * d_sigmoid(g)) * u;
}

template <Quant Q>
__global__ void moe_down_reduce_kernel(const uint8_t* __restrict__ down_exps,
                                       size_t row_bytes, size_t expert_bytes,
                                       const float* __restrict__ moe_mid,
                                       const int* __restrict__ exp_ids,
                                       const float* __restrict__ exp_weights,
                                       const float* __restrict__ shexp_out,
                                       const float* __restrict__ shexp_logit,
                                       float* __restrict__ out,
                                       int ff_dim, int width, int k_used,
        const int* __restrict__ slot_of) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int m = blockIdx.y;   // token within the step
    exp_ids += m * k_used;
    exp_weights += m * k_used;
    moe_mid += size_t(m) * k_used * ff_dim;
    float acc = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const int exp = exp_ids[slot];
        const uint8_t* w_row = down_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes + size_t(row) * row_bytes;
        const float v = dot_quant_row_warp<Q>(w_row, moe_mid + size_t(slot) * ff_dim, ff_dim, threadIdx.x);
        if (threadIdx.x == 0) acc = fmaf(v, exp_weights[slot], acc);
    }
    if (threadIdx.x == 0) {
        const float sg = d_sigmoid(shexp_logit[m]);
        out[size_t(m) * width + row] = fmaf(shexp_out[size_t(m) * width + row], sg, acc);
    }
}

// Grouped MoE Prefill: reads each active expert's weight row ONCE per up to 4 tokens!
template <Quant Q>
__global__ void moe_grouped_fused_gate_up_kernel(const uint8_t* __restrict__ gate_up_exps,
                                                 size_t row_bytes, size_t expert_bytes,
                                                 const float* __restrict__ hidden,
                                                 const int* __restrict__ exp_offsets,
                                                 const int* __restrict__ bucket_tok,
                                                 float* __restrict__ moe_mid,
                                                 int K, int ff_dim,
        const int* __restrict__ slot_of) {
    const int exp = blockIdx.y;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const uint8_t* base = gate_up_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes;
    const uint8_t* g_row = base + size_t(row) * row_bytes;
    const uint8_t* u_row = base + size_t(row + ff_dim) * row_bytes;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if (rem >= 4) {
            const float* xs[4] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
                hidden + size_t(bucket_tok[t + 2]) * K,
                hidden + size_t(bucket_tok[t + 3]) * K,
            };
            float g[4], u[4];
            dot_quant_row_warp_multi<Q, 4>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 4>(u_row, xs, K, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
            }
            t += 4;
        } else if (rem >= 2) {
            const float* xs[2] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
            };
            float g[2], u[2];
            dot_quant_row_warp_multi<Q, 2>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 2>(u_row, xs, K, lane, u);
            if (lane == 0) {
                moe_mid[size_t(t + 0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                moe_mid[size_t(t + 1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
            }
            t += 2;
        } else {
            const float* x0 = hidden + size_t(bucket_tok[t]) * K;
            const float g = dot_quant_row_warp<Q>(g_row, x0, K, lane);
            const float u = dot_quant_row_warp<Q>(u_row, x0, K, lane);
            if (lane == 0) moe_mid[size_t(t) * ff_dim + row] = (g * d_sigmoid(g)) * u;
            t += 1;
        }
    }
}

template <Quant Q>
__global__ void moe_grouped_sep_gate_up_kernel(const uint8_t* __restrict__ gate_exps, size_t g_rb, size_t g_eb,
                                               const uint8_t* __restrict__ up_exps, size_t u_rb, size_t u_eb,
                                               const float* __restrict__ hidden,
                                               const int* __restrict__ exp_offsets,
                                               const int* __restrict__ bucket_tok,
                                               float* __restrict__ moe_mid,
                                               int K, int ff_dim,
        const int* __restrict__ slot_of) {
    const int exp = blockIdx.y;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ff_dim) return;
    const int lane = threadIdx.x;
    const uint8_t* g_row = gate_exps + size_t(slot_of ? slot_of[exp] : exp) * g_eb + size_t(row) * g_rb;
    const uint8_t* u_row = up_exps + size_t(slot_of ? slot_of[exp] : exp) * u_eb + size_t(row) * u_rb;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if (rem >= 4) {
            const float* xs[4] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
                hidden + size_t(bucket_tok[t + 2]) * K,
                hidden + size_t(bucket_tok[t + 3]) * K,
            };
            float g[4], u[4];
            dot_quant_row_warp_multi<Q, 4>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 4>(u_row, xs, K, lane, u);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) moe_mid[size_t(t + k) * ff_dim + row] = (g[k] * d_sigmoid(g[k])) * u[k];
            }
            t += 4;
        } else if (rem >= 2) {
            const float* xs[2] = {
                hidden + size_t(bucket_tok[t + 0]) * K,
                hidden + size_t(bucket_tok[t + 1]) * K,
            };
            float g[2], u[2];
            dot_quant_row_warp_multi<Q, 2>(g_row, xs, K, lane, g);
            dot_quant_row_warp_multi<Q, 2>(u_row, xs, K, lane, u);
            if (lane == 0) {
                moe_mid[size_t(t + 0) * ff_dim + row] = (g[0] * d_sigmoid(g[0])) * u[0];
                moe_mid[size_t(t + 1) * ff_dim + row] = (g[1] * d_sigmoid(g[1])) * u[1];
            }
            t += 2;
        } else {
            const float* x0 = hidden + size_t(bucket_tok[t]) * K;
            const float g = dot_quant_row_warp<Q>(g_row, x0, K, lane);
            const float u = dot_quant_row_warp<Q>(u_row, x0, K, lane);
            if (lane == 0) moe_mid[size_t(t) * ff_dim + row] = (g * d_sigmoid(g)) * u;
            t += 1;
        }
    }
}

template <Quant Q>
__global__ void moe_grouped_down_scatter_kernel(const uint8_t* __restrict__ down_exps,
                                                size_t row_bytes, size_t expert_bytes,
                                                const float* __restrict__ moe_mid,
                                                const int* __restrict__ exp_offsets,
                                                const int* __restrict__ bucket_tok,
                                                const float* __restrict__ bucket_w,
                                                float* __restrict__ out,
                                                int ff_dim, int width,
        const int* __restrict__ slot_of) {
    const int exp = blockIdx.y;
    const int start = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (start == end) return;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= width) return;
    const int lane = threadIdx.x;
    const uint8_t* w_row = down_exps + size_t(slot_of ? slot_of[exp] : exp) * expert_bytes + size_t(row) * row_bytes;

    for (int t = start; t < end; ) {
        const int rem = end - t;
        if (rem >= 4) {
            const float* xs[4] = {
                moe_mid + size_t(t + 0) * ff_dim,
                moe_mid + size_t(t + 1) * ff_dim,
                moe_mid + size_t(t + 2) * ff_dim,
                moe_mid + size_t(t + 3) * ff_dim,
            };
            float v[4];
            dot_quant_row_warp_multi<Q, 4>(w_row, xs, ff_dim, lane, v);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    atomicAdd(&out[size_t(bucket_tok[t + k]) * width + row], v[k] * bucket_w[t + k]);
                }
            }
            t += 4;
        } else if (rem >= 2) {
            const float* xs[2] = {
                moe_mid + size_t(t + 0) * ff_dim,
                moe_mid + size_t(t + 1) * ff_dim,
            };
            float v[2];
            dot_quant_row_warp_multi<Q, 2>(w_row, xs, ff_dim, lane, v);
            if (lane == 0) {
                atomicAdd(&out[size_t(bucket_tok[t + 0]) * width + row], v[0] * bucket_w[t + 0]);
                atomicAdd(&out[size_t(bucket_tok[t + 1]) * width + row], v[1] * bucket_w[t + 1]);
            }
            t += 2;
        } else {
            const float v = dot_quant_row_warp<Q>(w_row, moe_mid + size_t(t) * ff_dim, ff_dim, lane);
            if (lane == 0) atomicAdd(&out[size_t(bucket_tok[t]) * width + row], v * bucket_w[t]);
            t += 1;
        }
    }
}

// ---- Routed experts of a prefill chunk as tiled products on tensor cores ----
//
// A block multiplies a tile of 64 weight rows by up to 64 of the tokens routed to one
// expert. For every 32 columns its threads unpack the weights and copy the activations
// into shared memory as FP16, once for the whole tile, and each warp then multiplies its
// 16 rows by the token groups.
constexpr int kTileRows = 64, kTileTokens = 64, kTileColumns = 32;
// Rows of the staged tiles are 72 bytes apart: at 64, the threads of a warp would write the
// same few shared-memory banks.
constexpr int kTileStride = kTileColumns + 4;

// Sixteen consecutive weights of a row as FP16. k is a multiple of 16.
template <Quant Q>
__device__ __forceinline__ void unpack16(const uint8_t* row, int k, __half* out) {
    if constexpr (Q == QUANT_Q4_K) {
        const uint8_t* block = row + size_t(k >> 8) * 144;
        const uint8_t* scales = block + 4;
        const int group = (k & 255) >> 5;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        const float d = load_half_u8(block) * scale;
        const float m = load_half_u8(block + 2) * minimum;
        // A byte holds a weight of the even group in its low nibble and one of the odd group above it.
        const uint64_t* q = reinterpret_cast<const uint64_t*>(block + 16 + 32 * (group >> 1) + (k & 16));
        const int shift = 4 * (group & 1);
        #pragma unroll
        for (int word = 0; word < 2; ++word) {
            const uint64_t bits = q[word] >> shift;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[word * 8 + i] = __float2half_rn(fmaf(d, static_cast<float>((bits >> (8 * i)) & 15), -m));
            }
        }
    } else if constexpr (Q == QUANT_Q8_0) {
        const uint8_t* block = row + size_t(k >> 5) * 34;
        const float d = load_half_u8(block);
        const uint16_t* q = reinterpret_cast<const uint16_t*>(block + 2 + (k & 16));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t pair = q[i];
            out[2 * i] = __float2half_rn(d * static_cast<float>(static_cast<int8_t>(pair & 255)));
            out[2 * i + 1] = __float2half_rn(d * static_cast<float>(static_cast<int8_t>(pair >> 8)));
        }
    } else if constexpr (Q == QUANT_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row) + k;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = __float2half_rn(__uint_as_float(uint32_t(w[i]) << 16));
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t pair = MmaRows<Q>::pair(row, k + 2 * i);
            memcpy(out + 2 * i, &pair, sizeof(pair));
        }
    }
}

// A thread's share of a staged tile: 16 consecutive weights of one row, or activations of one token.
constexpr int kStageSpan = kTileColumns / 2;

template <Quant Q>
__device__ __forceinline__ void stage_weights(const uint8_t* row, int k, bool live, __half* out) {
    if (live) {
        #pragma unroll
        for (int i = 0; i < kStageSpan; i += 16) unpack16<Q>(row, k + i, out + i);
    } else {
        #pragma unroll
        for (int i = 0; i < kStageSpan; ++i) out[i] = __float2half_rn(0.0f);
    }
}

__device__ __forceinline__ void stage_activations(const __half* x, __half* out) {
    uint64_t* dst = reinterpret_cast<uint64_t*>(out);
    if (x) {
        const uint64_t* src = reinterpret_cast<const uint64_t*>(x);
        #pragma unroll
        for (int i = 0; i < kStageSpan / 4; ++i) dst[i] = src[i];
    } else {
        #pragma unroll
        for (int i = 0; i < kStageSpan / 4; ++i) dst[i] = 0;
    }
}

__device__ __forceinline__ uint32_t shared_pair(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// One m16n8k16 step of a warp: its 16 rows of `weights` times eight tokens of `tokens`.
__device__ __forceinline__ void tile_fragment(const __half (*weights)[kTileStride], int row, int column, int tig,
                                              uint32_t a[4]) {
    a[0] = shared_pair(&weights[row][column + 2 * tig]);
    a[1] = shared_pair(&weights[row + 8][column + 2 * tig]);
    a[2] = shared_pair(&weights[row][column + 2 * tig + 8]);
    a[3] = shared_pair(&weights[row + 8][column + 2 * tig + 8]);
}

// mid[bucket][row] = silu(gate[row] . x) * (up[row] . x) for every token routed to the expert.
template <Quant Q>
__global__ void moe_tile_gate_up_kernel(const uint8_t* __restrict__ gate_exps, const uint8_t* __restrict__ up_exps,
                                        size_t row_bytes, size_t expert_bytes,
                                        const __half* __restrict__ hidden,
                                        const int* __restrict__ exp_offsets, const int* __restrict__ bucket_tok,
                                        __half* __restrict__ mid, int K, int ff_dim,
                                        const int* __restrict__ slot_of) {
    const int expert = blockIdx.y;
    const int start = exp_offsets[expert];
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kTileRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int stage_row = tid >> 1, stage_half = (tid & 1) * kStageSpan;   // what this thread unpacks and copies

    __shared__ __half s_gate[kTileRows][kTileStride], s_up[kTileRows][kTileStride];
    __shared__ __half s_x[kTileTokens][kTileStride];

    for (int t0 = 0; t0 < count; t0 += kTileTokens) {
        const int tokens = min(kTileTokens, count - t0);
        const int groups = (tokens + 7) / 8;
        const int token = t0 + stage_row;
        const __half* x = token < count ? hidden + size_t(bucket_tok[start + token]) * K : nullptr;
        const bool live_row = row0 + stage_row < ff_dim;
        const uint8_t* gate = gate_exps + base + size_t(row0 + stage_row) * row_bytes;
        const uint8_t* up = up_exps + base + size_t(row0 + stage_row) * row_bytes;
        float cg[8][4] = {}, cu[8][4] = {};
        for (int k = 0; k < K; k += kTileColumns) {
            stage_weights<Q>(gate, k + stage_half, live_row, &s_gate[stage_row][stage_half]);
            stage_weights<Q>(up, k + stage_half, live_row, &s_up[stage_row][stage_half]);
            stage_activations(x ? x + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
            __syncthreads();
            #pragma unroll
            for (int column = 0; column < kTileColumns; column += 16) {
                uint32_t ag[4], au[4];
                tile_fragment(s_gate, warp * 16 + group, column, tig, ag);
                tile_fragment(s_up, warp * 16 + group, column, tig, au);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g >= groups) break;
                    const uint32_t b0 = shared_pair(&s_x[g * 8 + group][column + 2 * tig]);
                    const uint32_t b1 = shared_pair(&s_x[g * 8 + group][column + 2 * tig + 8]);
                    ik2::k::mma16816(cg[g], ag, b0, b1);
                    ik2::k::mma16816(cu[g], au, b0, b1);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t0 + g * 8 + 2 * tig + (i & 1);
                const int row = row0 + warp * 16 + group + (i >> 1) * 8;
                if (idx >= count || row >= ff_dim) continue;
                const float v = cg[g][i];
                mid[size_t(start + idx) * ff_dim + row] = __float2half_rn(v * d_sigmoid(v) * cu[g][i]);
            }
        }
    }
}

// out[bucket][row] = down[row] . mid[bucket]. The caller sums the slots of each token.
template <Quant Q>
__global__ void moe_tile_down_kernel(const uint8_t* __restrict__ down_exps, size_t row_bytes, size_t expert_bytes,
                                     const __half* __restrict__ mid, const int* __restrict__ exp_offsets,
                                     float* __restrict__ out, int ff_dim, int width,
                                     const int* __restrict__ slot_of) {
    const int expert = blockIdx.y;
    const int start = exp_offsets[expert];
    const int count = exp_offsets[expert + 1] - start;
    if (count <= 0) return;
    const int row0 = blockIdx.x * kTileRows;
    const size_t base = size_t(slot_of ? slot_of[expert] : expert) * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int stage_row = tid >> 1, stage_half = (tid & 1) * kStageSpan;

    __shared__ __half s_down[kTileRows][kTileStride];
    __shared__ __half s_x[kTileTokens][kTileStride];

    for (int t0 = 0; t0 < count; t0 += kTileTokens) {
        const int tokens = min(kTileTokens, count - t0);
        const int groups = (tokens + 7) / 8;
        const int token = t0 + stage_row;
        const __half* x = token < count ? mid + size_t(start + token) * ff_dim : nullptr;
        const bool live_row = row0 + stage_row < width;
        const uint8_t* down = down_exps + base + size_t(row0 + stage_row) * row_bytes;
        float c[8][4] = {};
        for (int k = 0; k < ff_dim; k += kTileColumns) {
            stage_weights<Q>(down, k + stage_half, live_row, &s_down[stage_row][stage_half]);
            stage_activations(x ? x + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
            __syncthreads();
            #pragma unroll
            for (int column = 0; column < kTileColumns; column += 16) {
                uint32_t a[4];
                tile_fragment(s_down, warp * 16 + group, column, tig, a);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g >= groups) break;
                    ik2::k::mma16816(c[g], a, shared_pair(&s_x[g * 8 + group][column + 2 * tig]),
                                     shared_pair(&s_x[g * 8 + group][column + 2 * tig + 8]));
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t0 + g * 8 + 2 * tig + (i & 1);
                const int row = row0 + warp * 16 + group + (i >> 1) * 8;
                if (idx < count && row < width) out[size_t(start + idx) * width + row] = c[g][i];
            }
        }
    }
}

// y[m][row] = w[row] . x[m] for a tile of 64 rows and up to 64 tokens, like the expert tiles.
// Unlike dequantizing the matrix for cuBLAS, this costs about the same for 8 tokens as for 64.
// A block walks its columns in sequence, so a matrix with few rows would keep few threads
// busy: blocks along z split the columns and write partial sums for linear_sum_kernel.
template <Quant Q>
__global__ void linear_tile_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const __half* __restrict__ x,
                                   float* __restrict__ out, int K, int N, int M) {
    const int row0 = blockIdx.x * kTileRows, t0 = blockIdx.y * kTileTokens;
    const int span = K / gridDim.z, k_begin = blockIdx.z * span;
    const int tokens = min(kTileTokens, M - t0);
    const int groups = (tokens + 7) / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int stage_row = tid >> 1, stage_half = (tid & 1) * kStageSpan;
    const bool live_row = row0 + stage_row < N;
    const uint8_t* weights = w + size_t(row0 + stage_row) * row_bytes;
    const __half* in = stage_row < tokens ? x + size_t(t0 + stage_row) * K : nullptr;

    __shared__ __half s_w[kTileRows][kTileStride];
    __shared__ __half s_x[kTileTokens][kTileStride];
    float c[8][4] = {};
    for (int k = k_begin; k < k_begin + span; k += kTileColumns) {
        stage_weights<Q>(weights, k + stage_half, live_row, &s_w[stage_row][stage_half]);
        stage_activations(in ? in + k + stage_half : nullptr, &s_x[stage_row][stage_half]);
        __syncthreads();
        #pragma unroll
        for (int column = 0; column < kTileColumns; column += 16) {
            uint32_t a[4];
            tile_fragment(s_w, warp * 16 + group, column, tig, a);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g >= groups) break;
                ik2::k::mma16816(c[g], a, shared_pair(&s_x[g * 8 + group][column + 2 * tig]),
                                 shared_pair(&s_x[g * 8 + group][column + 2 * tig + 8]));
            }
        }
        __syncthreads();
    }
    float* y = out + size_t(blockIdx.z) * M * N;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = t0 + g * 8 + 2 * tig + (i & 1);
            const int row = row0 + warp * 16 + group + (i >> 1) * 8;
            if (m < M && row < N) y[size_t(m) * N + row] = c[g][i];
        }
    }
}

__global__ void linear_sum_kernel(const float* __restrict__ parts, float* __restrict__ y, size_t n, int count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0.0f;
    for (int z = 0; z < count; ++z) sum += parts[size_t(z) * n + i];
    y[i] = sum;
}

// Sum each token's routed experts in routing order, then the shared expert.
__global__ void moe_sum_slots_kernel(const float* __restrict__ slot_out, const int* __restrict__ bucket_pos,
                                     const float* __restrict__ exp_w, const float* __restrict__ sh_out,
                                     const float* __restrict__ sh_logit, float* __restrict__ out,
                                     int width, int k_used, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * width) return;
    const int m = idx / width, column = idx - m * width;
    float sum = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        const int pair = m * k_used + slot;
        sum = fmaf(slot_out[size_t(bucket_pos[pair]) * width + column], exp_w[pair], sum);
    }
    out[idx] = fmaf(sh_out[idx], d_sigmoid(sh_logit[m]), sum);
}

// ---- Attention for a prefill chunk on tensor cores ----
//
// One block serves one query position and one KV head. The query heads that share the
// KV head, at most eight, are the columns of the product.

__device__ __forceinline__ uint32_t load_half_pair(const __half* p) {
    uint32_t bits = 0;
    if (p) memcpy(&bits, p, sizeof(bits));
    return bits;
}

// scores[m][head][j] = q[m][head] . key[j] * scale over the visible keys of query m.
__global__ void attn_mma_scores_kernel(const __half* __restrict__ qg, const __half* __restrict__ k_cache,
                                       const int* __restrict__ selected, const int* __restrict__ visible,
                                       const int* __restrict__ use_selected, float* __restrict__ scores,
                                       int heads, int kv_heads, int head_dim, int selected_stride, int cap) {
    const int kv_head = blockIdx.x, m = blockIdx.y;
    const int count = visible[m];
    const int* sel = use_selected[m] ? selected + size_t(m) * selected_stride : nullptr;
    const int group = threadIdx.x >> 2, tig = threadIdx.x & 3;
    const int per_kv = heads / kv_heads;
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    // Columns past the heads of this KV head stay zero.
    const __half* q = group < per_kv ? qg + (size_t(m) * heads + kv_head * per_kv + group) * 2 * head_dim : nullptr;
    const float scale = rsqrtf(float(head_dim));
    float* out = scores + (size_t(m) * heads + kv_head * per_kv) * cap;

    // Blocks along z share the key tiles of one query.
    for (int j0 = (blockIdx.z * blockDim.y + threadIdx.y) * 16; j0 < count; j0 += gridDim.z * blockDim.y * 16) {
        const __half* key[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = j0 + group + half * 8;
            key[half] = j < count ? k_cache + size_t(sel ? sel[j] : j) * kv_stride + size_t(kv_head) * head_dim
                                  : nullptr;
        }
        float c[4] = {};
        for (int k = 0; k < head_dim; k += 16) {
            const int col = k + 2 * tig;
            const uint32_t a[4] = {load_half_pair(key[0] ? key[0] + col : nullptr),
                                   load_half_pair(key[1] ? key[1] + col : nullptr),
                                   load_half_pair(key[0] ? key[0] + col + 8 : nullptr),
                                   load_half_pair(key[1] ? key[1] + col + 8 : nullptr)};
            ik2::k::mma16816(c, a, load_half_pair(q ? q + col : nullptr), load_half_pair(q ? q + col + 8 : nullptr));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = j0 + group + (i >> 1) * 8;
            const int head = 2 * tig + (i & 1);
            if (j < count && head < per_kv) out[size_t(head) * cap + j] = c[i] * scale;
        }
    }
}

// Softmax over the visible keys of one query head. Entries up to the next multiple of 16 are zero.
__global__ void attn_softmax_kernel(const float* __restrict__ scores, const int* __restrict__ visible,
                                    __half* __restrict__ probs, int heads, int cap) {
    const int head = blockIdx.x, m = blockIdx.y;
    const int count = visible[m];
    const float* row = scores + (size_t(m) * heads + head) * cap;
    __half* out = probs + (size_t(m) * heads + head) * cap;
    __shared__ float reduce[32];
    __shared__ float peak, denom;

    float best = -INFINITY;
    for (int j = threadIdx.x; j < count; j += blockDim.x) best = fmaxf(best, row[j]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, offset));
    if ((threadIdx.x & 31) == 0) reduce[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        float value = reduce[0];
        for (int w = 1; w < blockDim.x / 32; ++w) value = fmaxf(value, reduce[w]);
        peak = value;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int j = threadIdx.x; j < count; j += blockDim.x) sum += expf(row[j] - peak);
    sum = warp_reduce_sum(sum);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) reduce[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float value = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) value += reduce[w];
        denom = value;
    }
    __syncthreads();

    const float inv = 1.0f / denom;
    const int padded = (count + 15) & ~15;
    for (int j = threadIdx.x; j < padded; j += blockDim.x) {
        out[j] = __float2half_rn(j < count ? expf(row[j] - peak) * inv : 0.0f);
    }
}

// out[m][head] = sigmoid(gate) * sum_j probs[m][head][j] * value[j].
__global__ void attn_mma_values_kernel(const __half* __restrict__ probs, const __half* __restrict__ v_cache,
                                       const int* __restrict__ selected, const int* __restrict__ visible,
                                       const int* __restrict__ use_selected, const float* __restrict__ qg,
                                       float* __restrict__ out, int heads, int kv_heads, int head_dim,
                                       int selected_stride, int cap) {
    const int kv_head = blockIdx.x, m = blockIdx.y;
    const int count = visible[m];
    const int* sel = use_selected[m] ? selected + size_t(m) * selected_stride : nullptr;
    const int group = threadIdx.x >> 2, tig = threadIdx.x & 3;
    const int per_kv = heads / kv_heads;
    const size_t kv_stride = size_t(kv_heads) * head_dim;
    const __half* p = group < per_kv ? probs + (size_t(m) * heads + kv_head * per_kv + group) * cap : nullptr;
    const __half* values = v_cache + size_t(kv_head) * head_dim;

    for (int dim0 = (blockIdx.z * blockDim.y + threadIdx.y) * 16; dim0 < head_dim; dim0 += gridDim.z * blockDim.y * 16) {
        const int dim = dim0 + group;
        float c[4] = {};
        for (int j0 = 0; j0 < count; j0 += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                __half v[2][2] = {};   // [key][row]
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int j = j0 + 2 * tig + part * 8 + n;
                    if (j >= count) continue;
                    const __half* row = values + size_t(sel ? sel[j] : j) * kv_stride + dim;
                    v[n][0] = row[0];
                    v[n][1] = row[8];
                }
                const __half2 top = __halves2half2(v[0][0], v[1][0]);
                const __half2 bottom = __halves2half2(v[0][1], v[1][1]);
                memcpy(&a[part * 2], &top, 4);
                memcpy(&a[part * 2 + 1], &bottom, 4);
            }
            ik2::k::mma16816(c, a, load_half_pair(p ? p + j0 + 2 * tig : nullptr),
                             load_half_pair(p ? p + j0 + 2 * tig + 8 : nullptr));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (2 * tig + (i & 1) >= per_kv) continue;
            const int head = kv_head * per_kv + 2 * tig + (i & 1);
            const int d = dim + (i >> 1) * 8;
            const float gate = qg[(size_t(m) * heads + head) * 2 * head_dim + head_dim + d];
            out[(size_t(m) * heads + head) * head_dim + d] = c[i] * d_sigmoid(gate);
        }
    }
}

// ---- MTP draft head ----

// The MTP block reads, for each hyper-connection stream, the normalized embedding of the
// token followed by the normalized residual the main model left at the previous position.
__global__ void mtp_input_kernel(const float* __restrict__ embed, const float* __restrict__ h,
                                 const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                 float* __restrict__ out, int width, int streams, float eps) {
    const int stream = blockIdx.x, m = blockIdx.y;
    const size_t row = size_t(m) * streams + stream;
    const float* e = embed + row * width;
    const float* r = h + row * width;
    float e_sq = 0.0f, r_sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        e_sq = fmaf(e[i], e[i], e_sq);
        r_sq = fmaf(r[i], r[i], r_sq);
    }
    __shared__ float sums[2][8];
    e_sq = warp_reduce_sum(e_sq);
    r_sq = warp_reduce_sum(r_sq);
    if ((threadIdx.x & 31) == 0) {
        sums[0][threadIdx.x >> 5] = e_sq;
        sums[1][threadIdx.x >> 5] = r_sq;
    }
    __syncthreads();
    float e_total = 0.0f, r_total = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) {
        e_total += sums[0][w];
        r_total += sums[1][w];
    }
    const float e_scale = rsqrtf(e_total / float(width) + eps);
    const float r_scale = rsqrtf(r_total / float(width) + eps);
    float* dst = out + row * 2 * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[i] = e[i] * e_scale * enorm[i];
        dst[width + i] = r[i] * r_scale * hnorm[size_t(stream) * width + i];
    }
}

// The first index of the largest logit.
__global__ void argmax_kernel(const float* __restrict__ logits, int n, int* __restrict__ result) {
    float best = -INFINITY;
    int at = n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (logits[i] > best) {
            best = logits[i];
            at = i;
        }
    }
    __shared__ float s_best[1024];
    __shared__ int s_at[1024];
    s_best[threadIdx.x] = best;
    s_at[threadIdx.x] = at;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            const float other = s_best[threadIdx.x + step];
            const int other_at = s_at[threadIdx.x + step];
            if (other > s_best[threadIdx.x] || (other == s_best[threadIdx.x] && other_at < s_at[threadIdx.x])) {
                s_best[threadIdx.x] = other;
                s_at[threadIdx.x] = other_at;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = s_at[0];
}

__global__ void swiglu_inplace_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g * d_sigmoid(g)) * up[i];
    }
}

__global__ void add_scaled_kernel(float* __restrict__ acc, const float* __restrict__ src, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] = fmaf(src[i], scale, acc[i]);
}

__global__ void add_sigmoid_scaled_kernel(float* __restrict__ acc, const float* __restrict__ src,
                                          const float* __restrict__ logit_ptr, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] = fmaf(src[i], d_sigmoid(logit_ptr[0]), acc[i]);
}

void launch_gemv(const TensorView& tv, const uint8_t* w_ptr, const float* d_x, float* d_y, cudaStream_t s) {
    const int N = tv.rows;
    const int K = tv.width;
    // Use split-K multi-warp per row for small-N projections to saturate all SMs!
    if (N <= 1024 && K >= 1024) {
        const int nwarps = (K >= 4096 || N <= 256) ? 8 : 4;
        dispatch_quant(tv.type, [&](auto tag) {
            gemv_quant_splitk_kernel<decltype(tag)::value><<<N, dim3(32, nwarps), 0, s>>>(
                w_ptr, tv.row_bytes, d_x, d_y, K, N);
        });
        return;
    }
    const int warps = (N >= 16384) ? 8 : 4;
    const int blocks = (N + warps - 1) / warps;
    dispatch_quant(tv.type, [&](auto tag) {
        gemv_quant_kernel<decltype(tag)::value><<<blocks, dim3(32, warps), 0, s>>>(w_ptr, tv.row_bytes, d_x, d_y, K, N);
    });
}

// With half_ws, more than kSmallBatch tokens go through the tiled tensor-core kernel, with the
// activations rounded to FP16 there. Otherwise the matrix is dequantized for cuBLAS.
void launch_linear(cublasHandle_t cublas, const TensorView& tv, const float* d_x, float* d_y,
                   int M, GpuBuf& dequant_ws, GpuBuf& stage_ws, cudaStream_t s, GpuBuf* half_ws = nullptr) {
    const uint8_t* w_ptr = tv.data;
    if (!tv.on_gpu) {
        stage_ws.alloc(tv.total_bytes);
        check_cuda(cudaMemcpyAsync(stage_ws.ptr, tv.host, tv.total_bytes, cudaMemcpyHostToDevice, s), "stage dense tensor");
        w_ptr = stage_ws.as<uint8_t>();
    }
    if (M == 1) {
        launch_gemv(tv, w_ptr, d_x, d_y, s);
        return;
    }
    const int K = tv.width;
    const int N = tv.rows;
    if (M <= kSmallBatch) {
        const int warps = (N <= 1024 && K >= 1024) ? ((K >= 4096 || N <= 256) ? 8 : 4) : 1;
        dispatch_quant(tv.type, [&](auto tag) {
            using Q = decltype(tag);
            if (M == 2) {
                gemv_quant_multi_kernel<Q::value, 2><<<N, dim3(32, warps), 0, s>>>(w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
            } else if (M == 3) {
                gemv_quant_multi_kernel<Q::value, 3><<<N, dim3(32, warps), 0, s>>>(w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
            } else {
                gemv_quant_multi_kernel<Q::value, 4><<<N, dim3(32, warps), 0, s>>>(w_ptr, tv.row_bytes, d_x, d_y, K, N, M);
            }
        });
        return;
    }
    if (half_ws && K % kTileColumns == 0) {
        bool done = false;
        dispatch_quant(tv.type, [&](auto tag) {
            using Q = decltype(tag);
            if constexpr (mma_rows_supported<Q::value>()) {
                const size_t count = size_t(M) * K, outputs = size_t(M) * N;
                const int row_tiles = (N + kTileRows - 1) / kTileRows, token_tiles = (M + kTileTokens - 1) / kTileTokens;
                // Enough blocks to fill the GPU, each with a power-of-two share of the columns.
                int split = 1;
                while (row_tiles * token_tiles * split < 768 && (K / kTileColumns) % (2 * split) == 0) split *= 2;
                half_ws->alloc(count * sizeof(__half) + (split > 1 ? outputs * split * sizeof(float) : 0));
                __half* half = half_ws->as<__half>();
                float* parts = reinterpret_cast<float*>(half_ws->as<uint8_t>() + ((count * sizeof(__half) + 15) & ~size_t(15)));
                float_to_half_kernel<<<(count + 255) / 256, 256, 0, s>>>(d_x, half, count);
                linear_tile_kernel<Q::value><<<dim3(row_tiles, token_tiles, split), kTileRows * 2, 0, s>>>(
                    w_ptr, tv.row_bytes, half, split > 1 ? parts : d_y, K, N, M);
                if (split > 1) {
                    linear_sum_kernel<<<(outputs + 255) / 256, 256, 0, s>>>(parts, d_y, outputs, split);
                }
                done = true;
            }
        });
        if (done) return;
    }
    const float* d_wf = nullptr;
    if (tv.type == QUANT_F32) {
        d_wf = reinterpret_cast<const float*>(w_ptr);
    } else {
        dequant_ws.alloc(size_t(N) * K * sizeof(float));
        const int blocks = (N + 3) / 4;
        dispatch_quant(tv.type, [&](auto tag) {
            dequant_to_f32_kernel<decltype(tag)::value><<<blocks, dim3(32, 4), 0, s>>>(
                w_ptr, tv.row_bytes, dequant_ws.as<float>(), K, N);
        });
        d_wf = dequant_ws.as<float>();
    }
    const float alpha = 1.0f, beta = 0.0f;
    check_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, d_wf, K, d_x, K, &beta, d_y, N),
                 "cublasSgemm linear");
}

// ---------------------------------------------------------------------------
// Per-layer descriptor & GPU model implementation
// ---------------------------------------------------------------------------

struct GpuMixer {
    const float* d_gamma = nullptr;
    TensorView down;
    TensorView up;
    TensorView inject;
    bool merged = false;
    bool has_inject = false;
    int width = 0;
    int streams = 0;
    int rank = 0;
    float eps = 0.0f;

    void init(Weights& w, const std::string& prefix, bool block, int width_, int streams_, int rank_, float eps_) {
        width = width_;
        streams = streams_;
        rank = rank_;
        eps = eps_;
        d_gamma = w.device_f32(prefix + "_norm.weight");
        merged = block && w.has(prefix + "_down_inject.weight");
        has_inject = block;
        down = w.view(merged ? (prefix + "_down_inject.weight") : (prefix + "_down.weight"));
        up = w.view(prefix + "_up.weight");
        if (block && !merged) inject = w.view(prefix + "_inject.weight");
    }
};

struct GpuLayer {
    int id = 0;
    bool is_recurrent = false;
    bool has_ple = false;
    GpuMixer attn_mixer;
    GpuMixer ffn_mixer;

    bool qkv_merged = false;
    bool ba_merged = false;
    TensorView attn_qkv_gate, attn_qkv, attn_gate;
    TensorView ssm_beta_alpha, ssm_beta, ssm_alpha;
    TensorView ssm_out;
    const float* d_ssm_dt = nullptr;
    const float* d_ssm_a = nullptr;
    const float* d_ssm_norm = nullptr;
    const float* d_ssm_conv = nullptr;
    GpuBuf d_conv_state;
    GpuBuf d_ssm_state;
    GpuBuf d_ssm_state_first;   // after the first token of a verified pair

    TensorView attn_q, attn_k, attn_v, attn_o;
    TensorView idx_k_proj, idx_q_proj;
    const float* d_q_norm = nullptr;
    const float* d_k_norm = nullptr;
    const float* d_idx_q_norm = nullptr;
    const float* d_idx_k_norm = nullptr;
    int pool_size = 0;
    int top_pools = 0;
    int index_heads = 0;
    int index_dim = 0;
    GpuBuf d_k_cache;
    GpuBuf d_v_cache;
    GpuBuf d_pooled_keys;
    GpuBuf d_pool_sum;
    GpuBuf d_pool_sum_first;    // after the first token of a verified pair

    TensorView ple_key, ple_value;
    const float* d_ple_norm_key = nullptr;
    const float* d_ple_norm_query = nullptr;
    const float* d_ple_norm_conv = nullptr;
    const float* d_ple_conv = nullptr;
    GpuBuf d_ple_hist;

    TensorView gate_inp;
    bool moe_fused = false;
    TensorView gate_up_exps, gate_exps, up_exps, down_exps;
    TensorView gate_shexp, up_shexp, gate_inp_shexp, down_shexp;

    // With an expert cache, the pool row that holds each expert. Null when the layer is resident.
    GpuBuf d_slot_of;
    std::vector<int> h_slot_of;
    std::vector<size_t> expert_host_bytes;   // gate, up, down as stored in the file
    const int* slot_of() const { return d_slot_of.as<int>(); }
};

} // namespace

struct GpuModel::Impl {
    Weights& weights;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    // CUDA Graph for single-token decode (zero host syncs, zero launch overhead!)
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool can_use_graph = false;
    bool d_pos_dirty = true;

    int width = 0;
    int streams = 0;
    int rank = 0;
    int vocab = 0;
    int n_layers = 0;
    int max_ctx = 0;
    int pos = 0;
    float eps = 0.0f;

    int ssm_dim = 0, ssm_key_heads = 0, ssm_val_heads = 0, ssm_taps = 0;
    int attn_heads = 0, attn_kv_heads = 0, attn_head_dim = 0, rope_pairs = 0;
    int n_experts = 0, k_used = 0, ff_dim = 0, sh_ff_dim = 0;

    // MTP draft head: block n_layers of `layers`, with its own embedding, projection and output.
    bool has_mtp = false;
    TensorView mtp_eh_proj, mtp_token_embd, mtp_output;
    const float* d_mtp_enorm = nullptr;
    const float* d_mtp_hnorm = nullptr;
    GpuMixer mtp_head;
    GpuBuf d_last_residual;   // the residual the main model left for each token of its last pass
    GpuBuf d_mtp_h;           // residual rows the next MTP pass reads, one a token
    GpuBuf d_mtp_cat, d_draft_id;
    std::vector<int> mtp_backlog;   // verified tokens the MTP block has not read yet
    // State as the first token of a two-token verification left it.
    GpuBuf d_ple_prev_first;
    int verify_start = 0, verify_count = 0;
    std::vector<int> verify_tokens;
    bool verifying = false;

    bool has_any_ple = false;
    bool ple_gpu_gather = false;
    TensorView ple_table;
    float ple_table_scale = 1.0f;
    int ple_kernel = 0, ple_heads_per_ngram = 0, ple_head_dim = 0, ple_n_heads = 0, ple_dilation = 0, ple_hist_cap = 0;
    int64_t ple_eos = 0;
    GpuBuf d_ple_mults, d_ple_offsets, d_ple_vocabs, d_ple_prev;

    TensorView token_embd;
    TensorView output_w;
    GpuMixer head_mixer;
    GpuBuf d_rope_freq;
    std::vector<GpuLayer> layers;

    // GPU scalar control state (for CUDA Graph execution across all positions)
    GpuBuf d_pos;
    GpuBuf d_visible;
    GpuBuf d_use_selected;

    // Scratch buffers
    GpuBuf d_tokens;
    GpuBuf d_residual;
    GpuBuf d_norm;
    GpuBuf d_down_out;
    GpuBuf d_low;
    GpuBuf d_scatter;
    GpuBuf d_gate;
    GpuBuf d_hidden;
    GpuBuf d_block_out;

    GpuBuf d_qkv_gate, d_qkv, d_z, d_ba, d_beta, d_alpha, d_ssm_in;
    GpuBuf d_qg, d_k, d_v, d_attn_in, d_idx_k, d_idx_q, d_pool_scores, d_selected_pos;
    GpuBuf d_ple_indices, d_ple_emb, d_ple_key, d_ple_val;

    GpuBuf d_router_logits, d_exp_ids, d_exp_w, d_moe_mid;
    GpuBuf d_exp_offsets, d_bucket_tok, d_bucket_w, d_bucket_pos;
    GpuBuf d_hidden_half, d_moe_mid_half, d_moe_slot_out;
    GpuBuf d_chunk_pool_scores, d_chunk_selected, d_chunk_visible, d_chunk_use_selected;
    GpuBuf d_attn_scores, d_attn_probs, d_qg_half;
    GpuBuf d_step_scores, d_step_probs, d_step_qg_half;
    GpuBuf d_shexp_g, d_shexp_u, d_shexp_logit, d_shexp_out;

    GpuBuf d_logits;
    GpuBuf d_dequant_ws;
    GpuBuf d_dense_stage;

    // TINTERO_QWEN4_PROFILE=1 synchronizes after each stage and reports where the time goes.
    enum Stage { kPle, kMixer, kRecurrent, kAttention, kCombine, kMoe, kExpertUpload, kHead, kDraft, kStages };
    bool profile = env_flag("TINTERO_QWEN4_PROFILE");
    int prefill_chunk = kDefaultPrefillChunk;
    // Tensor cores serve a prefill chunk and the attention of a decode step, with activations
    // rounded to FP16 or TF32. TINTERO_QWEN4_FP32=1 keeps the FP32 kernels.
    bool tensor_cores = !env_flag("TINTERO_QWEN4_FP32");
    double stage_ms[2][kStages] = {};
    long profiled_tokens[2] = {};
    std::chrono::steady_clock::time_point stage_start;

    void tick(Stage stage, int M) {
        if (!profile) return;
        check_cuda(cudaStreamSynchronize(stream), "profile sync");
        const auto now = std::chrono::steady_clock::now();
        stage_ms[M > 1][stage] += std::chrono::duration<double, std::milli>(now - stage_start).count();
        stage_start = now;
    }

    void report_profile() const {
        if (cache.rows && cache.hits + cache.misses) {
            std::fprintf(stderr, "qwen4 expert cache: %ld hits, %ld misses (%.1f%% hit), %ld misses while decoding\n", cache.hits, cache.misses,
                         100.0 * cache.hits / double(cache.hits + cache.misses), cache.decode_misses);
        }
        static const char* names[kStages] = {"ple", "mixer", "recurrent", "attention", "combine", "moe", "upload", "head", "draft"};
        for (int mode = 0; mode < 2; ++mode) {
            if (!profiled_tokens[mode]) continue;
            double total = 0;
            for (double ms : stage_ms[mode]) total += ms;
            std::fprintf(stderr, "qwen4 profile, %s: %ld tokens, %.3f ms/token\n",
                         mode ? "prefill" : "decode", profiled_tokens[mode], total / profiled_tokens[mode]);
            for (int i = 0; i < kStages; ++i) {
                std::fprintf(stderr, "  %-10s %8.3f ms/token %5.1f%%\n", names[i],
                             stage_ms[mode][i] / profiled_tokens[mode], 100 * stage_ms[mode][i] / total);
            }
        }
    }

    Impl(Weights& w, int requested_ctx) : weights(w) {
        check_cuda(cudaStreamCreate(&stream), "create stream");
        check_cublas(cublasCreate(&cublas), "create cublas");
        check_cublas(cublasSetStream(cublas, stream), "set cublas stream");
        // The dense products of a prompt chunk go through cuBLAS. TF32 rounds their inputs to
        // ten mantissa bits and runs them on tensor cores.
        if (tensor_cores) check_cublas(cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH), "set cublas math mode");

        width = static_cast<int>(w.integer("qwen4exp.embedding_length"));
        streams = static_cast<int>(w.integer("qwen4exp.hyper_connection.count"));
        rank = static_cast<int>(w.integer("qwen4exp.hyper_connection.low_rank"));
        eps = w.number("qwen4exp.attention.layer_norm_rms_epsilon");
        const int trained_ctx = static_cast<int>(w.integer("qwen4exp.context_length"));
        max_ctx = (requested_ctx > 0) ? std::min(requested_ctx, trained_ctx) : std::min(8192, trained_ctx);

        const auto emb_dims = w.dims("token_embd.weight");
        vocab = static_cast<int>(emb_dims.at(1));

        n_layers = static_cast<int>(w.integer("qwen4exp.block_count"));
        if (w.has("qwen4exp.nextn_predict_layers")) {
            n_layers -= static_cast<int>(w.integer("qwen4exp.nextn_predict_layers"));
        }

        attn_heads = static_cast<int>(w.integer("qwen4exp.attention.head_count"));
        attn_kv_heads = static_cast<int>(w.integer("qwen4exp.attention.head_count_kv"));
        attn_head_dim = static_cast<int>(w.integer("qwen4exp.attention.key_length"));
        const int rope_dim = static_cast<int>(w.integer("qwen4exp.rope.dimension_count"));
        rope_pairs = rope_dim / 2;
        const float rope_base = w.number("qwen4exp.rope.freq_base");

        ssm_dim = static_cast<int>(w.integer("qwen4exp.ssm.state_size"));
        ssm_key_heads = static_cast<int>(w.integer("qwen4exp.ssm.group_count"));
        ssm_val_heads = static_cast<int>(w.integer("qwen4exp.ssm.time_step_rank"));
        ssm_taps = static_cast<int>(w.integer("qwen4exp.ssm.conv_kernel"));

        n_experts = static_cast<int>(w.integer("qwen4exp.expert_count"));
        k_used = static_cast<int>(w.integer("qwen4exp.expert_used_count"));
        ff_dim = static_cast<int>(w.integer("qwen4exp.expert_feed_forward_length"));
        sh_ff_dim = w.has("qwen4exp.expert_shared_feed_forward_length")
            ? static_cast<int>(w.integer("qwen4exp.expert_shared_feed_forward_length")) : ff_dim;

        std::vector<int64_t> recurrent_flags;
        if (w.has("qwen4exp.attention.recurrent_layers")) {
            recurrent_flags = w.integers("qwen4exp.attention.recurrent_layers");
        } else {
            const int iv = w.has("qwen4exp.full_attention_interval") ? int(w.integer("qwen4exp.full_attention_interval")) : 4;
            for (int i = 0; i < n_layers; ++i) recurrent_flags.push_back((i + 1) % iv != 0);
        }
        int n_attn = 0, n_rec = 0;
        for (int i = 0; i < n_layers; ++i) {
            if (recurrent_flags[i]) ++n_rec; else ++n_attn;
        }
        // The MTP head is one more attention block after the main ones.
        const std::string mtp_prefix = "blk." + std::to_string(n_layers) + ".";
        has_mtp = w.has(mtp_prefix + "nextn.eh_proj.weight");
        if (has_mtp) ++n_attn;
        if (const char* v = std::getenv("TINTERO_QWEN4_PREFILL_CHUNK")) {
            prefill_chunk = std::clamp(std::atoi(v), 1, kMaxPrefillChunk);
        }
        const size_t kv_bytes = size_t(n_attn) * 2 * size_t(max_ctx) * attn_kv_heads * attn_head_dim * sizeof(__half);
        const size_t rec_bytes = size_t(n_rec) * size_t(ssm_val_heads) * ssm_dim * ssm_dim * sizeof(float);
        // Working memory, measured on the 35B model: about 1.3 GiB at 512 tokens a chunk and
        // 2.5 GiB at 2,048.
        const size_t scratch = (size_t(1500) << 20) + size_t(prefill_chunk) * (size_t(800) << 10);
        const size_t reserve = kv_bytes + rec_bytes + scratch;

        w.prepare_gpu(reserve);

        token_embd = w.view("token_embd.weight");
        output_w = w.view(w.has("output.weight") ? "output.weight" : "token_embd.weight");
        head_mixer.init(w, "output_hc", false, width, streams, rank, eps);

        std::vector<float> h_rope(rope_pairs);
        const float step = std::pow(rope_base, -2.0f / float(rope_dim));
        for (int i = 0; i < rope_pairs; ++i) h_rope[i] = std::pow(step, float(i));
        d_rope_freq.alloc(h_rope.size() * sizeof(float));
        check_cuda(cudaMemcpy(d_rope_freq.ptr, h_rope.data(), h_rope.size() * sizeof(float), cudaMemcpyHostToDevice), "upload rope freq");

        std::vector<int64_t> ple_layers;
        if (w.has("qwen4exp.ple.layers")) ple_layers = w.integers("qwen4exp.ple.layers");
        std::vector<int64_t> compress_ratios;
        if (w.has("qwen4exp.attention.compress_ratios")) compress_ratios = w.integers("qwen4exp.attention.compress_ratios");

        if (!ple_layers.empty()) {
            has_any_ple = true;
            ple_table = w.view("per_layer_token_embd.weight");
            ple_gpu_gather = ple_table.on_gpu &&
                (ple_table.type == QUANT_Q5_0 || ple_table.type == QUANT_IQ4_NL ||
                 ple_table.type == QUANT_Q8_0 || ple_table.type == QUANT_F16 ||
                 ple_table.type == QUANT_BF16 || ple_table.type == QUANT_F32);
            if (w.has("per_layer_token_embd.scale")) ple_table_scale = w.tensor("per_layer_token_embd.scale").at(0);
            ple_kernel = static_cast<int>(w.integer("qwen4exp.ple.conv_kernel"));
            ple_heads_per_ngram = static_cast<int>(w.integer("qwen4exp.ple.heads_per_ngram"));
            const auto mults = w.integers("qwen4exp.ple.layer_multipliers");
            const auto offsets = w.integers("qwen4exp.ple.head_offsets");
            const auto vocabs = w.integers("qwen4exp.ple.head_vocab_sizes");
            ple_eos = w.integer("qwen4exp.ple.eos_token_id");
            ple_n_heads = static_cast<int>(offsets.size());
            ple_head_dim = width / ple_n_heads;
            ple_dilation = static_cast<int>(mults.size());
            ple_hist_cap = (ple_kernel - 1) * ple_dilation + 1;

            d_ple_mults.alloc(mults.size() * sizeof(int64_t));
            d_ple_offsets.alloc(offsets.size() * sizeof(int64_t));
            d_ple_vocabs.alloc(vocabs.size() * sizeof(int64_t));
            d_ple_prev.alloc(std::max(1, ple_dilation - 1) * sizeof(int64_t));
            check_cuda(cudaMemcpy(d_ple_mults.ptr, mults.data(), mults.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "upload ple mults");
            check_cuda(cudaMemcpy(d_ple_offsets.ptr, offsets.data(), offsets.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "upload ple offsets");
            check_cuda(cudaMemcpy(d_ple_vocabs.ptr, vocabs.data(), vocabs.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "upload ple vocabs");
        }

        bool all_gpu = token_embd.on_gpu && output_w.on_gpu && head_mixer.down.on_gpu && head_mixer.up.on_gpu;
        if (has_any_ple && !ple_gpu_gather) all_gpu = false;

        if (has_mtp) {
            recurrent_flags.resize(n_layers);
            recurrent_flags.push_back(0);
            // Sparse like the main attention layers when the head ships an indexer.
            int64_t ratio = 0;
            if (w.has(mtp_prefix + "indexer.k_proj.weight")) {
                for (int i = 0; i < n_layers && i < static_cast<int>(compress_ratios.size()); ++i) {
                    if (compress_ratios[i] > 0) ratio = compress_ratios[i];
                }
            }
            compress_ratios.resize(n_layers, 0);
            compress_ratios.push_back(ratio);
        }

        int max_sel_pos = 4096;
        int max_idx_k = 256, max_idx_q = 1024;
        const int n_blocks = n_layers + (has_mtp ? 1 : 0);
        layers.resize(n_blocks);
        for (int i = 0; i < n_blocks; ++i) {
            GpuLayer& L = layers[i];
            L.id = i;
            L.is_recurrent = (recurrent_flags[i] != 0);
            L.has_ple = (!ple_layers.empty() && ple_layers[0] == i);
            const std::string p = "blk." + std::to_string(i) + ".";
            L.attn_mixer.init(w, p + "hc_attn", true, width, streams, rank, eps);
            L.ffn_mixer.init(w, p + "hc_ffn", true, width, streams, rank, eps);
            all_gpu = all_gpu && L.attn_mixer.down.on_gpu && L.attn_mixer.up.on_gpu
                              && L.ffn_mixer.down.on_gpu && L.ffn_mixer.up.on_gpu;
            if (!L.attn_mixer.merged) all_gpu = all_gpu && L.attn_mixer.inject.on_gpu;
            if (!L.ffn_mixer.merged) all_gpu = all_gpu && L.ffn_mixer.inject.on_gpu;

            if (L.has_ple) {
                L.ple_key = w.view(p + "ple_key.weight");
                L.ple_value = w.view(p + "ple_value.weight");
                L.d_ple_norm_key = w.device_f32(p + "ple_norm_key.weight");
                L.d_ple_norm_query = w.device_f32(p + "ple_norm_query.weight");
                L.d_ple_norm_conv = w.device_f32(p + "ple_norm_conv.weight");
                L.d_ple_conv = w.device_f32(p + "ple_conv1d.weight");
                L.d_ple_hist.alloc(size_t(ple_hist_cap) * streams * width * sizeof(float));
                all_gpu = all_gpu && L.ple_key.on_gpu && L.ple_value.on_gpu;
            }

            if (L.is_recurrent) {
                L.qkv_merged = w.has(p + "attn_qkv_gate.weight");
                if (L.qkv_merged) {
                    L.attn_qkv_gate = w.view(p + "attn_qkv_gate.weight");
                    all_gpu = all_gpu && L.attn_qkv_gate.on_gpu;
                } else {
                    L.attn_qkv = w.view(p + "attn_qkv.weight");
                    L.attn_gate = w.view(p + "attn_gate.weight");
                    all_gpu = all_gpu && L.attn_qkv.on_gpu && L.attn_gate.on_gpu;
                }
                L.ba_merged = w.has(p + "ssm_beta_alpha.weight");
                if (L.ba_merged) {
                    L.ssm_beta_alpha = w.view(p + "ssm_beta_alpha.weight");
                    all_gpu = all_gpu && L.ssm_beta_alpha.on_gpu;
                } else {
                    L.ssm_beta = w.view(p + "ssm_beta.weight");
                    L.ssm_alpha = w.view(p + "ssm_alpha.weight");
                    all_gpu = all_gpu && L.ssm_beta.on_gpu && L.ssm_alpha.on_gpu;
                }
                L.ssm_out = w.view(p + "ssm_out.weight");
                all_gpu = all_gpu && L.ssm_out.on_gpu;
                L.d_ssm_dt = w.device_f32(p + "ssm_dt.bias");
                L.d_ssm_a = w.device_f32(p + "ssm_a");
                L.d_ssm_norm = w.device_f32(p + "ssm_norm.weight");
                L.d_ssm_conv = w.device_f32(p + "ssm_conv1d.weight");
                const int channels = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
                L.d_conv_state.alloc(size_t(ssm_taps) * channels * sizeof(float));
                L.d_ssm_state.alloc(size_t(ssm_val_heads) * ssm_dim * ssm_dim * sizeof(float));
            } else {
                L.attn_q = w.view(p + "attn_q.weight");
                L.attn_k = w.view(p + "attn_k.weight");
                L.attn_v = w.view(p + "attn_v.weight");
                L.attn_o = w.view(p + "attn_output.weight");
                all_gpu = all_gpu && L.attn_q.on_gpu && L.attn_k.on_gpu && L.attn_v.on_gpu && L.attn_o.on_gpu;
                L.d_q_norm = w.device_f32(p + "attn_q_norm.weight");
                L.d_k_norm = w.device_f32(p + "attn_k_norm.weight");
                L.d_k_cache.alloc(size_t(max_ctx) * attn_kv_heads * attn_head_dim * sizeof(__half));
                L.d_v_cache.alloc(size_t(max_ctx) * attn_kv_heads * attn_head_dim * sizeof(__half));
                L.pool_size = (i < static_cast<int>(compress_ratios.size())) ? static_cast<int>(compress_ratios[i]) : 0;
                if (L.pool_size > 0) {
                    const int budget = static_cast<int>(w.integer("qwen4exp.attention.indexer.top_k"));
                    L.top_pools = budget / L.pool_size;
                    L.index_heads = static_cast<int>(w.integer("qwen4exp.attention.indexer.head_count"));
                    L.index_dim = static_cast<int>(w.integer("qwen4exp.attention.indexer.key_length"));
                    L.idx_k_proj = w.view(p + "indexer.k_proj.weight");
                    L.idx_q_proj = w.view(p + "indexer.q_proj.weight");
                    all_gpu = all_gpu && L.idx_k_proj.on_gpu && L.idx_q_proj.on_gpu;
                    L.d_idx_q_norm = w.device_f32(p + "indexer.q_norm.weight");
                    L.d_idx_k_norm = w.device_f32(p + "indexer.k_norm.weight");
                    const int max_pools = (max_ctx + L.pool_size - 1) / L.pool_size;
                    L.d_pooled_keys.alloc(size_t(max_pools) * L.index_dim * sizeof(__half));
                    L.d_pool_sum.alloc(size_t(L.index_dim) * sizeof(float));
                    max_idx_k = std::max(max_idx_k, L.index_dim);
                    max_idx_q = std::max(max_idx_q, L.index_heads * L.index_dim);
                    max_sel_pos = std::max(max_sel_pos, L.top_pools * L.pool_size + L.pool_size + 16);
                }
            }

            L.gate_inp = w.view(p + "ffn_gate_inp.weight");
            L.moe_fused = w.has(p + "ffn_gate_up_exps.weight");
            if (L.moe_fused) {
                L.gate_up_exps = w.view(p + "ffn_gate_up_exps.weight");
                all_gpu = all_gpu && L.gate_up_exps.on_gpu;
            } else {
                L.gate_exps = w.view(p + "ffn_gate_exps.weight");
                L.up_exps = w.view(p + "ffn_up_exps.weight");
                all_gpu = all_gpu && L.gate_exps.on_gpu && L.up_exps.on_gpu;
            }
            L.down_exps = w.view(p + "ffn_down_exps.weight");
            L.gate_shexp = w.view(p + "ffn_gate_shexp.weight");
            L.up_shexp = w.view(p + "ffn_up_shexp.weight");
            L.gate_inp_shexp = w.view(p + "ffn_gate_inp_shexp.weight");
            L.down_shexp = w.view(p + "ffn_down_shexp.weight");
            all_gpu = all_gpu && L.gate_inp.on_gpu && L.down_exps.on_gpu
                              && L.gate_shexp.on_gpu && L.up_shexp.on_gpu
                              && L.gate_inp_shexp.on_gpu && L.down_shexp.on_gpu;
        }

        if (has_mtp) {
            mtp_eh_proj = w.view(mtp_prefix + "nextn.eh_proj.weight");
            d_mtp_enorm = w.device_f32(mtp_prefix + "nextn.enorm.weight");
            d_mtp_hnorm = w.device_f32(mtp_prefix + "nextn.hnorm.weight");
            mtp_head.init(w, mtp_prefix + "nextn.hc_head", false, width, streams, rank, eps);
            mtp_token_embd = w.view(w.has("mtp.token_embd.weight") ? "mtp.token_embd.weight" : "token_embd.weight");
            mtp_output = w.view(w.has("mtp.output.weight") ? "mtp.output.weight" : "output.weight");
            if (mtp_eh_proj.width != 2 * width || mtp_eh_proj.rows != width) {
                throw std::runtime_error("Qwen4 GPU: unexpected MTP projection shape");
            }
            all_gpu = false;   // Drafting verifies two tokens a step, outside the one-token graph.
        }
        if (const size_t bytes = w.expert_cache_bytes()) {
            init_expert_cache(bytes);
            all_gpu = false;   // The host picks cache rows between the router and the experts.
        }
        can_use_graph = all_gpu && !profile && !env_flag("TINTERO_QWEN4_NO_GRAPH");

        const int M = prefill_chunk;
        const int ch = streams * width;
        const int ssm_ch = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
        const int ssm_vw = ssm_val_heads * ssm_dim;

        if (has_mtp) {
            const size_t rows = static_cast<size_t>(std::max(M, kSmallBatch));
            d_last_residual.alloc(rows * ch * sizeof(float));
            d_mtp_h.alloc(rows * ch * sizeof(float));
            d_mtp_h.zero(stream);
            d_mtp_cat.alloc(rows * 2 * ch * sizeof(float));
            d_draft_id.alloc(sizeof(int));
            if (has_any_ple) d_ple_prev_first.alloc(d_ple_prev.bytes);
            for (GpuLayer& L : layers) {
                if (L.is_recurrent) L.d_ssm_state_first.alloc(L.d_ssm_state.bytes);
                if (L.pool_size > 0) L.d_pool_sum_first.alloc(L.d_pool_sum.bytes);
            }
        }

        int step_cap = 0;
        for (const GpuLayer& L : layers) {
            if (L.pool_size > 0) step_cap = std::max(step_cap, ((L.top_pools + 1) * L.pool_size + 15) & ~15);
        }
        d_step_scores.alloc(size_t(attn_heads) * step_cap * sizeof(float));
        d_step_probs.alloc(size_t(attn_heads) * step_cap * sizeof(__half));
        d_step_qg_half.alloc(size_t(attn_heads) * 2 * attn_head_dim * sizeof(__half));

        d_pos.alloc(sizeof(int));
        d_visible.alloc(sizeof(int));
        d_use_selected.alloc(sizeof(int));

        d_tokens.alloc(size_t(M) * sizeof(int));
        d_residual.alloc(size_t(M) * ch * sizeof(float));
        d_norm.alloc(size_t(M) * ch * sizeof(float));
        d_down_out.alloc(size_t(M) * (rank + streams) * sizeof(float));
        d_low.alloc(size_t(M) * rank * sizeof(float));
        d_scatter.alloc(size_t(M) * streams * sizeof(float));
        d_gate.alloc(size_t(M) * ch * sizeof(float));
        d_hidden.alloc(size_t(M) * width * sizeof(float));
        d_block_out.alloc(size_t(M) * width * sizeof(float));

        d_qkv_gate.alloc(size_t(M) * (ssm_ch + ssm_vw) * sizeof(float));
        d_qkv.alloc(size_t(M) * ssm_ch * sizeof(float));
        d_z.alloc(size_t(M) * ssm_vw * sizeof(float));
        d_ba.alloc(size_t(M) * 2 * ssm_val_heads * sizeof(float));
        d_beta.alloc(size_t(M) * ssm_val_heads * sizeof(float));
        d_alpha.alloc(size_t(M) * ssm_val_heads * sizeof(float));
        d_ssm_in.alloc(size_t(M) * ssm_vw * sizeof(float));

        d_qg.alloc(size_t(M) * 2 * attn_heads * attn_head_dim * sizeof(float));
        d_k.alloc(size_t(M) * attn_kv_heads * attn_head_dim * sizeof(float));
        d_v.alloc(size_t(M) * attn_kv_heads * attn_head_dim * sizeof(float));
        d_attn_in.alloc(size_t(M) * attn_heads * attn_head_dim * sizeof(float));
        d_idx_k.alloc(size_t(M) * max_idx_k * sizeof(float));
        d_idx_q.alloc(size_t(M) * max_idx_q * sizeof(float));
        d_pool_scores.alloc(size_t(max_ctx / 2 + 16) * sizeof(float));
        d_selected_pos.alloc(size_t(max_sel_pos) * sizeof(int));

        if (has_any_ple) {
            d_ple_indices.alloc(size_t(M) * ple_n_heads * sizeof(int64_t));
            d_ple_emb.alloc(size_t(M) * width * sizeof(float));
            d_ple_key.alloc(size_t(M) * ch * sizeof(float));
            d_ple_val.alloc(size_t(M) * width * sizeof(float));
        }

        d_router_logits.alloc(size_t(M) * n_experts * sizeof(float));
        d_exp_ids.alloc(size_t(M) * k_used * sizeof(int));
        d_exp_w.alloc(size_t(M) * k_used * sizeof(float));
        d_moe_mid.alloc(size_t(M) * k_used * ff_dim * sizeof(float));
        d_exp_offsets.alloc(size_t(n_experts + 1) * sizeof(int));
        d_bucket_tok.alloc(size_t(M) * k_used * sizeof(int));
        d_bucket_w.alloc(size_t(M) * k_used * sizeof(float));
        d_bucket_pos.alloc(size_t(M) * k_used * sizeof(int));
        d_shexp_g.alloc(size_t(M) * sh_ff_dim * sizeof(float));
        d_shexp_u.alloc(size_t(M) * sh_ff_dim * sizeof(float));
        d_shexp_logit.alloc(size_t(M) * sizeof(float));
        d_shexp_out.alloc(size_t(M) * width * sizeof(float));
        d_logits.alloc(size_t(kSmallBatch) * vocab * sizeof(float));

        reset();
    }

    ~Impl() {
        report_profile();
        if (h_route_ids) cudaFreeHost(h_route_ids);
        if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
        if (decode_graph) cudaGraphDestroy(decode_graph);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    struct PrefixState {
        GpuBuf data;
        int position = 0;
    };
    PrefixState prompt_end, chunk_boundary;

    // KV and completed index pools are append-only below pos. Everything else
    // that can be overwritten by decode fits in a fixed-size snapshot.
    template<class Visit>
    void prefix_buffers(Visit visit) {
        visit(d_ple_prev.ptr, d_ple_prev.bytes);
        if (has_mtp) visit(d_mtp_h.ptr, size_t(streams) * width * sizeof(float));
        for (auto& layer : layers) {
            for (GpuBuf* buf : {&layer.d_conv_state, &layer.d_ssm_state,
                                &layer.d_pool_sum, &layer.d_ple_hist}) {
                visit(buf->ptr, buf->bytes);
            }
        }
    }

    void transfer_prefix(GpuBuf& buffer, bool save) {
        size_t offset = 0;
        prefix_buffers([&](void* live, size_t bytes) {
            if (!bytes) return;
            void* saved = buffer.as<uint8_t>() + offset;
            check_cuda(cudaMemcpyAsync(save ? saved : live, save ? live : saved, bytes,
                                       cudaMemcpyDeviceToDevice, stream), "copy prefix state");
            offset += bytes;
        });
    }

    size_t save_prefix(PrefixPoint point) {
        auto& state = point == PrefixPoint::PromptEnd ? prompt_end : chunk_boundary;
        size_t bytes = 0;
        prefix_buffers([&](void*, size_t n) { bytes += n; });
        state.data.alloc(bytes);
        transfer_prefix(state.data, true);
        check_cuda(cudaStreamSynchronize(stream), "save prefix");
        state.position = pos;
        return prompt_end.data.bytes + chunk_boundary.data.bytes;
    }

    int restore_prefix(PrefixPoint point) {
        auto& state = point == PrefixPoint::PromptEnd ? prompt_end : chunk_boundary;
        transfer_prefix(state.data, false);
        pos = state.position;
        d_pos_dirty = true;
        mtp_backlog.clear();
        verify_count = 0;
        verifying = false;
        combine_pending = false;
        return pos;
    }

    void reset() {
        combine_pending = false;
        mtp_backlog.clear();
        verifying = false;
        if (has_mtp) d_mtp_h.zero(stream);
        pos = 0;
        d_pos.zero(stream);
        d_pos_dirty = false;
        if (has_any_ple) {
            ple_init_prev_kernel<<<1, 32, 0, stream>>>(d_ple_prev.as<int64_t>(), std::max(1, ple_dilation - 1), ple_eos);
        }
        for (auto& L : layers) {
            if (L.is_recurrent) {
                L.d_conv_state.zero(stream);
                L.d_ssm_state.zero(stream);
            } else if (L.pool_size > 0) {
                L.d_pool_sum.zero(stream);
            }
            if (L.has_ple) L.d_ple_hist.zero(stream);
        }
    }

    // Dense products of mid-sized token batches use the tiled kernel: dequantizing every
    // matrix for cuBLAS only pays off for long chunks.
    GpuBuf d_linear_half;
    GpuBuf* tile_ws(int M) { return tensor_cores && M > kSmallBatch && M <= 2 * kTileTokens ? &d_linear_half : nullptr; }

    // run_combine leaves the residual update to the next mixer, which reads the residual anyway.
    bool combine_pending = false;

    void run_mixer_read(const GpuMixer& mx, int M) {
        hc_rmsnorm_kernel<<<dim3(streams, M), 256, 0, stream>>>(
            d_residual.as<float>(), mx.d_gamma, d_norm.as<float>(), width, streams, eps,
            combine_pending ? d_block_out.as<float>() : nullptr, d_scatter.as<float>());
        combine_pending = false;
        const int down_rows = mx.down.rows;
        if (M <= kSmallBatch && mx.down.on_gpu && mx.up.on_gpu && (mx.merged || !mx.has_inject || down_rows == rank)) {
            dispatch_quant(mx.down.type, [&](auto tag) {
                with_token_count(M, [&](auto nt) {
                    hc_down_kernel<decltype(tag)::value, decltype(nt)::value><<<down_rows, dim3(32, 8), 0, stream>>>(
                        mx.down.data, mx.down.row_bytes, d_norm.as<float>(), d_low.as<float>(), d_scatter.as<float>(),
                        mx.down.width, M, rank, streams);
                });
            });
            if (mx.has_inject && !mx.merged) {
                launch_linear(cublas, mx.inject, d_norm.as<float>(), d_scatter.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
                hc_scatter_act_kernel<<<(M * streams + 255) / 256, 256, 0, stream>>>(d_scatter.as<float>(), streams, M);
            }
            dispatch_quant(mx.up.type, [&](auto tag) {
                with_token_count(M, [&](auto nt) {
                    hc_up_reduce_kernel<decltype(tag)::value, decltype(nt)::value><<<(width + 3) / 4, dim3(32, 4), 0, stream>>>(
                        mx.up.data, mx.up.row_bytes, d_low.as<float>(), d_norm.as<float>(), d_hidden.as<float>(),
                        mx.up.width, width, streams, M);
                });
            });
            return;
        }
        launch_linear(cublas, mx.down, d_norm.as<float>(), d_down_out.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        const int n_tot = M * down_rows;
        hc_low_act_kernel<<<(n_tot + 255) / 256, 256, 0, stream>>>(
            d_down_out.as<float>(), d_low.as<float>(), d_scatter.as<float>(),
            rank, streams, down_rows, mx.merged, M);
        if (mx.has_inject && !mx.merged) {
            launch_linear(cublas, mx.inject, d_norm.as<float>(), d_scatter.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            hc_scatter_act_kernel<<<(M * streams + 255) / 256, 256, 0, stream>>>(d_scatter.as<float>(), streams, M);
        }
        launch_linear(cublas, mx.up, d_low.as<float>(), d_gate.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        const int hw = M * width;
        hc_reduce_streams_kernel<<<(hw + 255) / 256, 256, 0, stream>>>(
            d_norm.as<float>(), d_gate.as<float>(), d_hidden.as<float>(), width, streams, M);
    }

    void run_combine(int) { combine_pending = true; }

    // Apply a pending residual update now, for a reader other than a mixer.
    void flush_combine(int M) {
        if (!combine_pending) return;
        combine_pending = false;
        const int tot = M * streams * width;
        hc_combine_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_residual.as<float>(), d_block_out.as<float>(), d_scatter.as<float>(), width, streams, M);
    }

    void run_ple(GpuLayer& L, int M) {
        ple_hash_update_kernel<<<1, 32, 0, stream>>>(
            d_tokens.as<int>(), M, d_ple_prev.as<int64_t>(),
            d_ple_mults.as<int64_t>(), d_ple_offsets.as<int64_t>(), d_ple_vocabs.as<int64_t>(),
            d_ple_indices.as<int64_t>(), ple_dilation, ple_heads_per_ngram, ple_n_heads, ple_eos,
            verifying && M > 1 ? d_ple_prev_first.as<int64_t>() : nullptr);

        if (ple_gpu_gather) {
            dispatch_quant(ple_table.type, [&](auto tag) {
                ple_gather_kernel<decltype(tag)::value><<<dim3(ple_n_heads, M), 128, 0, stream>>>(
                    ple_table.data, ple_table.row_bytes, d_ple_indices.as<int64_t>(),
                    d_ple_emb.as<float>(), ple_head_dim, ple_n_heads, width, ple_table_scale);
            });
        } else {
            std::vector<int64_t> h_idx(size_t(M) * ple_n_heads);
            check_cuda(cudaMemcpyAsync(h_idx.data(), d_ple_indices.ptr, h_idx.size() * sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, stream), "copy ple indices");
            check_cuda(cudaStreamSynchronize(stream), "sync ple indices");
            Vec h_emb(size_t(M) * width);
            for (int m = 0; m < M; ++m) {
                float* emb_m = h_emb.data() + size_t(m) * width;
                for (int h = 0; h < ple_n_heads; ++h) {
                    Vec row = weights.row("per_layer_token_embd.weight", h_idx[size_t(m) * ple_n_heads + h]);
                    for (int j = 0; j < ple_head_dim; ++j) emb_m[h * ple_head_dim + j] = row[j] * ple_table_scale;
                }
            }
            check_cuda(cudaMemcpyAsync(d_ple_emb.ptr, h_emb.data(), h_emb.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream), "upload ple emb");
        }

        launch_linear(cublas, L.ple_key, d_ple_emb.as<float>(), d_ple_key.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        launch_linear(cublas, L.ple_value, d_ple_emb.as<float>(), d_ple_val.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));

        const int ch = streams * width;
        for (int m = 0; m < M; ++m) {
            ple_gate_conv_add_kernel<<<streams, 256, 0, stream>>>(
                d_residual.as<float>() + size_t(m) * ch,
                d_ple_key.as<float>() + size_t(m) * ch,
                d_ple_val.as<float>() + size_t(m) * width,
                L.d_ple_norm_key, L.d_ple_norm_query, L.d_ple_norm_conv, L.d_ple_conv,
                L.d_ple_hist.as<float>(),
                width, streams, ple_kernel, ple_dilation, ple_hist_cap, d_pos.as<int>(), m, eps);
        }
    }

    void run_recurrent(GpuLayer& L, int M, int start_pos_host) {
        const int ssm_ch = 2 * ssm_key_heads * ssm_dim + ssm_val_heads * ssm_dim;
        const int ssm_vw = ssm_val_heads * ssm_dim;

        if (L.qkv_merged) {
            launch_linear(cublas, L.attn_qkv_gate, d_hidden.as<float>(), d_qkv_gate.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        } else {
            launch_linear(cublas, L.attn_qkv, d_hidden.as<float>(), d_qkv.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            launch_linear(cublas, L.attn_gate, d_hidden.as<float>(), d_z.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        }
        if (L.ba_merged) {
            launch_linear(cublas, L.ssm_beta_alpha, d_hidden.as<float>(), d_ba.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        } else {
            launch_linear(cublas, L.ssm_beta, d_hidden.as<float>(), d_beta.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            launch_linear(cublas, L.ssm_alpha, d_hidden.as<float>(), d_alpha.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        }

        if (M == 1) {
            float* qkv_0 = L.qkv_merged ? d_qkv_gate.as<float>() : d_qkv.as<float>();
            const float* z_0 = L.qkv_merged ? (qkv_0 + ssm_ch) : d_z.as<float>();
            const float* b_0 = L.ba_merged ? d_ba.as<float>() : d_beta.as<float>();
            const float* a_0 = L.ba_merged ? (b_0 + ssm_val_heads) : d_alpha.as<float>();

            recurrent_conv_silu_decode_kernel<<<(ssm_ch + 255) / 256, 256, 0, stream>>>(
                qkv_0, L.d_conv_state.as<float>(), L.d_ssm_conv, ssm_ch, ssm_taps, d_pos.as<int>());
            recurrent_l2_norm_chunk_kernel<<<dim3(2 * ssm_key_heads, 1), 32, 0, stream>>>(
                qkv_0, ssm_ch, ssm_dim, ssm_key_heads, eps);
            recurrent_deltanet_decode_kernel<<<ssm_val_heads, 256, 0, stream>>>(
                qkv_0, z_0, b_0, a_0, L.d_ssm_dt, L.d_ssm_a, L.d_ssm_norm,
                L.d_ssm_state.as<float>(), d_ssm_in.as<float>(),
                ssm_dim, ssm_key_heads, ssm_val_heads, eps);
        } else {
            float* qkv_base = L.qkv_merged ? d_qkv_gate.as<float>() : d_qkv.as<float>();
            const size_t qkv_stride = L.qkv_merged ? size_t(ssm_ch + ssm_vw) : size_t(ssm_ch);
            const float* z_base = L.qkv_merged ? (qkv_base + ssm_ch) : d_z.as<float>();
            const size_t z_stride = L.qkv_merged ? size_t(ssm_ch + ssm_vw) : size_t(ssm_vw);
            const float* b_base = L.ba_merged ? d_ba.as<float>() : d_beta.as<float>();
            const size_t b_stride = L.ba_merged ? size_t(2 * ssm_val_heads) : size_t(ssm_val_heads);
            const float* a_base = L.ba_merged ? (d_ba.as<float>() + ssm_val_heads) : d_alpha.as<float>();
            const size_t a_stride = b_stride;

            recurrent_conv_silu_chunk_kernel<<<(ssm_ch + 255) / 256, 256, 0, stream>>>(
                qkv_base, qkv_stride, L.d_conv_state.as<float>(), L.d_ssm_conv, ssm_ch, ssm_taps, start_pos_host, M);
            recurrent_l2_norm_chunk_kernel<<<dim3(2 * ssm_key_heads, M), 32, 0, stream>>>(
                qkv_base, qkv_stride, ssm_dim, ssm_key_heads, eps);
            recurrent_deltanet_chunk_kernel<<<dim3(ssm_val_heads, (ssm_dim + 7) / 8), 256, 0, stream>>>(
                qkv_base, qkv_stride, b_base, b_stride, a_base, a_stride,
                L.d_ssm_dt, L.d_ssm_a, L.d_ssm_state.as<float>(), d_ssm_in.as<float>(),
                ssm_dim, ssm_key_heads, ssm_val_heads, M,
                verifying && M > 1 ? L.d_ssm_state_first.as<float>() : nullptr);
            recurrent_rmsnorm_gate_chunk_kernel<<<dim3(ssm_val_heads, M), 128, 0, stream>>>(
                d_ssm_in.as<float>(), z_base, z_stride, L.d_ssm_norm, ssm_dim, ssm_val_heads, eps);
        }
        launch_linear(cublas, L.ssm_out, d_ssm_in.as<float>(), d_block_out.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
    }

    // The tensor-core attention kernels need sparse selection, which bounds the visible keys,
    // and at most eight query heads for each KV head.
    bool attention_mma_fits(const GpuLayer& L) const {
        return tensor_cores && L.pool_size > 0 && attn_heads % attn_kv_heads == 0 &&
               attn_heads <= 8 * attn_kv_heads && attn_head_dim % 16 == 0;
    }

    // FP16 tensor-core attention for a prefill chunk. The keys, values, queries and index keys
    // of the chunk are already computed. Returns false when the layer needs the FP32 kernels.
    bool run_attention_mma(GpuLayer& L, int M, int start_pos_host) {
        if (M < 2 || !attention_mma_fits(L)) return false;
        const int selected_stride = (L.top_pools + 1) * L.pool_size;
        const int cap = (selected_stride + 15) & ~15;
        const int score_stride = max_ctx / L.pool_size + 1;
        const size_t rows = size_t(M) * attn_heads;
        d_chunk_selected.alloc(size_t(M) * selected_stride * sizeof(int));
        d_chunk_visible.alloc(size_t(M) * sizeof(int));
        d_chunk_use_selected.alloc(size_t(M) * sizeof(int));
        d_attn_scores.alloc(rows * cap * sizeof(float));
        d_attn_probs.alloc(rows * cap * sizeof(__half));
        d_qg_half.alloc(rows * 2 * attn_head_dim * sizeof(__half));

        qsa_pool_update_chunk_kernel<<<1, 32, 0, stream>>>(
            d_idx_k.as<float>(), L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
            L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, d_pos.as<int>(), M, eps,
            verifying ? L.d_pool_sum_first.as<float>() : nullptr);
        const int pools = (start_pos_host + M) / L.pool_size;
        if (pools > L.top_pools) {
            d_chunk_pool_scores.alloc(size_t(M) * score_stride * sizeof(float));
            launch_linear(cublas, L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            qsa_q_norm_rope_kernel<<<dim3(L.index_heads, M), 32, 0, stream>>>(
                d_idx_q.as<float>(), L.d_idx_q_norm, d_rope_freq.as<float>(),
                L.index_heads, L.index_dim, rope_pairs, d_pos.as<int>(), 0, L.pool_size, L.top_pools, eps);
            qsa_score_pools_chunk_kernel<<<dim3(std::clamp(pools / 64, 1, 32), M), dim3(32, 4), 0, stream>>>(
                d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), d_chunk_pool_scores.as<float>(),
                d_pos.as<int>(), L.pool_size, L.top_pools, L.index_heads, L.index_dim, score_stride);
        }
        qsa_topk_select_kernel<<<M, 256, 0, stream>>>(
            d_chunk_pool_scores.as<float>(), d_pos.as<int>(), 0, L.pool_size, L.top_pools,
            d_chunk_selected.as<int>(), d_chunk_visible.as<int>(), d_chunk_use_selected.as<int>(),
            score_stride, selected_stride);

        const size_t qg_count = rows * 2 * attn_head_dim;
        float_to_half_kernel<<<(qg_count + 255) / 256, 256, 0, stream>>>(
            d_qg.as<float>(), d_qg_half.as<__half>(), qg_count);
        // A few queries, as when verifying a draft, spread over more blocks each.
        const bool few = M <= kSmallBatch;
        attn_mma_scores_kernel<<<dim3(attn_kv_heads, M, few ? 16 : 1), dim3(32, 8), 0, stream>>>(
            d_qg_half.as<__half>(), L.d_k_cache.as<__half>(), d_chunk_selected.as<int>(),
            d_chunk_visible.as<int>(), d_chunk_use_selected.as<int>(), d_attn_scores.as<float>(),
            attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
        attn_softmax_kernel<<<dim3(attn_heads, M), 256, 0, stream>>>(
            d_attn_scores.as<float>(), d_chunk_visible.as<int>(), d_attn_probs.as<__half>(), attn_heads, cap);
        attn_mma_values_kernel<<<dim3(attn_kv_heads, M, few ? attn_head_dim / 16 : 1), dim3(32, few ? 1 : 8), 0, stream>>>(
            d_attn_probs.as<__half>(), L.d_v_cache.as<__half>(), d_chunk_selected.as<int>(),
            d_chunk_visible.as<int>(), d_chunk_use_selected.as<int>(), d_qg.as<float>(), d_attn_in.as<float>(),
            attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
        return true;
    }

    // While verifying a draft: the pooled-key sum as the first token left it.
    void keep_pool_sum(GpuLayer& L) {
        if (!verifying) return;
        check_cuda(cudaMemcpyAsync(L.d_pool_sum_first.ptr, L.d_pool_sum.ptr, L.d_pool_sum.bytes,
                                   cudaMemcpyDeviceToDevice, stream), "keep pooled-key sum");
    }

    void run_attention(GpuLayer& L, int M, int start_pos_host, bool graph_mode) {
        launch_linear(cublas, L.attn_q, d_hidden.as<float>(), d_qg.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        launch_linear(cublas, L.attn_k, d_hidden.as<float>(), d_k.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        launch_linear(cublas, L.attn_v, d_hidden.as<float>(), d_v.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));

        attn_k_store_chunk_kernel<<<dim3(attn_kv_heads, M), 32, 0, stream>>>(
            d_k.as<float>(), d_v.as<float>(), L.d_k_norm, d_rope_freq.as<float>(),
            L.d_k_cache.as<__half>(), L.d_v_cache.as<__half>(),
            attn_kv_heads, attn_head_dim, rope_pairs, d_pos.as<int>(), eps);

        attn_q_norm_rope_chunk_kernel<<<dim3(attn_heads, M), 32, 0, stream>>>(
            d_qg.as<float>(), L.d_q_norm, d_rope_freq.as<float>(),
            attn_heads, attn_head_dim, rope_pairs, d_pos.as<int>(), eps);

        if (L.pool_size > 0) {
            launch_linear(cublas, L.idx_k_proj, d_hidden.as<float>(), d_idx_k.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        }

        if (M == 1) {
            if (L.pool_size > 0) {
                qsa_pool_update_kernel<<<1, 32, 0, stream>>>(
                    d_idx_k.as<float>(), L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                    L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, d_pos.as<int>(), 0, eps);

                if (graph_mode) {
                    const int N = L.idx_q_proj.rows;
                    const int K = L.idx_q_proj.width;
                    const int nwarps = (K >= 4096 || N <= 256) ? 8 : 4;
                    dispatch_quant(L.idx_q_proj.type, [&](auto tag) {
                        gemv_quant_qsa_cond_kernel<decltype(tag)::value><<<N, dim3(32, nwarps), 0, stream>>>(
                            L.idx_q_proj.data, L.idx_q_proj.row_bytes, d_hidden.as<float>(), d_idx_q.as<float>(),
                            K, N, d_pos.as<int>(), L.pool_size, L.top_pools);
                    });
                } else if ((start_pos_host + 1) / L.pool_size > L.top_pools) {
                    launch_linear(cublas, L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), 1, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
                }

                qsa_q_norm_rope_kernel<<<L.index_heads, 32, 0, stream>>>(
                    d_idx_q.as<float>(), L.d_idx_q_norm, d_rope_freq.as<float>(),
                    L.index_heads, L.index_dim, rope_pairs, d_pos.as<int>(), 0, L.pool_size, L.top_pools, eps);
                qsa_score_pools_kernel<<<256, dim3(32, 4), 0, stream>>>(
                    d_idx_q.as<float>(), L.d_pooled_keys.as<__half>(), d_pool_scores.as<float>(),
                    d_pos.as<int>(), 0, L.pool_size, L.top_pools, L.index_heads, L.index_dim);
            }
            qsa_topk_select_kernel<<<1, 256, 0, stream>>>(
                d_pool_scores.as<float>(), d_pos.as<int>(), 0, L.pool_size, L.top_pools,
                d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>());
            if (attention_mma_fits(L)) {
                // Buffers of its own, allocated at start: the decode graph keeps their addresses.
                const int selected_stride = (L.top_pools + 1) * L.pool_size;
                const int cap = (selected_stride + 15) & ~15;
                const size_t qg_count = size_t(attn_heads) * 2 * attn_head_dim;
                float_to_half_kernel<<<(qg_count + 255) / 256, 256, 0, stream>>>(
                    d_qg.as<float>(), d_step_qg_half.as<__half>(), qg_count);
                // One query: spread its key tiles and value columns over many blocks.
                attn_mma_scores_kernel<<<dim3(attn_kv_heads, 1, 16), dim3(32, 8), 0, stream>>>(
                    d_step_qg_half.as<__half>(), L.d_k_cache.as<__half>(), d_selected_pos.as<int>(),
                    d_visible.as<int>(), d_use_selected.as<int>(), d_step_scores.as<float>(),
                    attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
                attn_softmax_kernel<<<dim3(attn_heads, 1), 256, 0, stream>>>(
                    d_step_scores.as<float>(), d_visible.as<int>(), d_step_probs.as<__half>(), attn_heads, cap);
                attn_mma_values_kernel<<<dim3(attn_kv_heads, 1, attn_head_dim / 16), dim3(32, 1), 0, stream>>>(
                    d_step_probs.as<__half>(), L.d_v_cache.as<__half>(), d_selected_pos.as<int>(),
                    d_visible.as<int>(), d_use_selected.as<int>(), d_qg.as<float>(), d_attn_in.as<float>(),
                    attn_heads, attn_kv_heads, attn_head_dim, selected_stride, cap);
            } else {
                gqa_attention_decode_kernel<<<attn_heads, 256, 0, stream>>>(
                    d_qg.as<float>(), L.d_k_cache.as<__half>(), L.d_v_cache.as<__half>(),
                    d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>(),
                    d_attn_in.as<float>(), attn_heads, attn_kv_heads, attn_head_dim);
            }
        } else if (run_attention_mma(L, M, start_pos_host)) {
        } else {
            const bool any_sparse = (L.pool_size > 0) && ((start_pos_host + M) / L.pool_size > L.top_pools);
            if (!any_sparse) {
                if (L.pool_size > 0) {
                    for (int m = 0; m < M; ++m) {
                        qsa_pool_update_kernel<<<1, 32, 0, stream>>>(
                            d_idx_k.as<float>() + size_t(m) * L.index_dim,
                            L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                            L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, d_pos.as<int>(), m, eps);
                        if (m == 0) keep_pool_sum(L);
                    }
                }
                gqa_attention_dense_chunk_kernel<<<dim3(attn_heads, M), 256, 0, stream>>>(
                    d_qg.as<float>(), L.d_k_cache.as<__half>(), L.d_v_cache.as<__half>(),
                    d_attn_in.as<float>(), attn_heads, attn_kv_heads, attn_head_dim, start_pos_host);
            } else {
                launch_linear(cublas, L.idx_q_proj, d_hidden.as<float>(), d_idx_q.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
                const size_t qg_stride = size_t(2) * attn_heads * attn_head_dim;
                const size_t out_stride = size_t(attn_heads) * attn_head_dim;
                for (int m = 0; m < M; ++m) {
                    qsa_pool_update_kernel<<<1, 32, 0, stream>>>(
                        d_idx_k.as<float>() + size_t(m) * L.index_dim,
                        L.d_pool_sum.as<float>(), L.d_idx_k_norm, d_rope_freq.as<float>(),
                        L.d_pooled_keys.as<__half>(), L.index_dim, rope_pairs, L.pool_size, d_pos.as<int>(), m, eps);
                    if (m == 0) keep_pool_sum(L);
                    float* iq_m = d_idx_q.as<float>() + size_t(m) * L.index_heads * L.index_dim;
                    qsa_q_norm_rope_kernel<<<L.index_heads, 32, 0, stream>>>(
                        iq_m, L.d_idx_q_norm, d_rope_freq.as<float>(),
                        L.index_heads, L.index_dim, rope_pairs, d_pos.as<int>(), m, L.pool_size, L.top_pools, eps);
                    qsa_score_pools_kernel<<<256, dim3(32, 4), 0, stream>>>(
                        iq_m, L.d_pooled_keys.as<__half>(), d_pool_scores.as<float>(),
                        d_pos.as<int>(), m, L.pool_size, L.top_pools, L.index_heads, L.index_dim);
                    qsa_topk_select_kernel<<<1, 256, 0, stream>>>(
                        d_pool_scores.as<float>(), d_pos.as<int>(), m, L.pool_size, L.top_pools,
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>());
                    gqa_attention_decode_kernel<<<attn_heads, 256, 0, stream>>>(
                        d_qg.as<float>() + size_t(m) * qg_stride,
                        L.d_k_cache.as<__half>(), L.d_v_cache.as<__half>(),
                        d_selected_pos.as<int>(), d_visible.as<int>(), d_use_selected.as<int>(),
                        d_attn_in.as<float>() + size_t(m) * out_stride,
                        attn_heads, attn_kv_heads, attn_head_dim);
                }
            }
        }
        launch_linear(cublas, L.attn_o, d_attn_in.as<float>(), d_block_out.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
    }

    void run_moe(GpuLayer& L, int M) {
        launch_linear(cublas, L.gate_inp, d_hidden.as<float>(), d_router_logits.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        launch_linear(cublas, L.gate_inp_shexp, d_hidden.as<float>(), d_shexp_logit.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));

        if (M == 1 && L.gate_shexp.on_gpu && L.up_shexp.on_gpu && L.gate_shexp.type == L.up_shexp.type) {
            const int nwarps = (width >= 4096 || sh_ff_dim <= 256) ? 8 : 4;
            dispatch_quant(L.gate_shexp.type, [&](auto tag) {
                shexp_fused_gate_up_swiglu_kernel<decltype(tag)::value><<<sh_ff_dim, dim3(32, nwarps), 0, stream>>>(
                    L.gate_shexp.data, L.gate_shexp.row_bytes,
                    L.up_shexp.data, L.up_shexp.row_bytes,
                    d_hidden.as<float>(), d_shexp_g.as<float>(), width, sh_ff_dim);
            });
        } else {
            launch_linear(cublas, L.gate_shexp, d_hidden.as<float>(), d_shexp_g.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            launch_linear(cublas, L.up_shexp, d_hidden.as<float>(), d_shexp_u.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            const int n_sh = M * sh_ff_dim;
            swiglu_inplace_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(d_shexp_g.as<float>(), d_shexp_u.as<float>(), n_sh);
        }
        launch_linear(cublas, L.down_shexp, d_shexp_g.as<float>(), d_shexp_out.as<float>(), M, d_dequant_ws, d_dense_stage, stream, tile_ws(M));

        moe_route_topk_batch_kernel<<<M, 256, 0, stream>>>(
            d_router_logits.as<float>(), n_experts, k_used, d_exp_ids.as<int>(), d_exp_w.as<float>());

        if (cache.rows && L.slot_of()) {
            tick(kMoe, M);
            cache_routed_experts(L, M);
            tick(kExpertUpload, M);
        }

        if (M <= kSmallBatch) {
            if (L.moe_fused) {
                dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                    moe_fused_gate_up_swiglu_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, k_used * M), dim3(32, 4), 0, stream>>>(
                        L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                        d_hidden.as<float>(), d_exp_ids.as<int>(), d_moe_mid.as<float>(), width, ff_dim, k_used, L.slot_of());
                });
            } else {
                dispatch_quant(L.gate_exps.type, [&](auto tag) {
                    moe_sep_gate_up_swiglu_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, k_used * M), dim3(32, 4), 0, stream>>>(
                        L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                        L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                        d_hidden.as<float>(), d_exp_ids.as<int>(), d_moe_mid.as<float>(), width, ff_dim, k_used, L.slot_of());
                });
            }
            dispatch_quant(L.down_exps.type, [&](auto tag) {
                moe_down_reduce_kernel<decltype(tag)::value><<<dim3((width + 3) / 4, M), dim3(32, 4), 0, stream>>>(
                    L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                    d_moe_mid.as<float>(), d_exp_ids.as<int>(), d_exp_w.as<float>(),
                    d_shexp_out.as<float>(), d_shexp_logit.as<float>(), d_block_out.as<float>(),
                    ff_dim, width, k_used, L.slot_of());
            });
        } else {
            // Grouped MoE Prefill: bucket tokens by expert on GPU, read each active expert once per 4 tokens!
            moe_bucket_tokens_kernel<<<1, 256, 0, stream>>>(
                d_exp_ids.as<int>(), d_exp_w.as<float>(), M, k_used, n_experts,
                d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_bucket_w.as<float>(), d_bucket_pos.as<int>());
            if (run_moe_mma(L, M)) return;
            const int tot = M * width;
            moe_init_shared_out_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                d_block_out.as<float>(), d_shexp_out.as<float>(), d_shexp_logit.as<float>(), width, M);

            if (L.moe_fused) {
                dispatch_quant(L.gate_up_exps.type, [&](auto tag) {
                    moe_grouped_fused_gate_up_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, n_experts), dim3(32, 4), 0, stream>>>(
                        L.gate_up_exps.data, L.gate_up_exps.row_bytes, L.gate_up_exps.expert_bytes,
                        d_hidden.as<float>(), d_exp_offsets.as<int>(), d_bucket_tok.as<int>(),
                        d_moe_mid.as<float>(), width, ff_dim, L.slot_of());
                });
            } else {
                dispatch_quant(L.gate_exps.type, [&](auto tag) {
                    moe_grouped_sep_gate_up_kernel<decltype(tag)::value><<<dim3((ff_dim + 3) / 4, n_experts), dim3(32, 4), 0, stream>>>(
                        L.gate_exps.data, L.gate_exps.row_bytes, L.gate_exps.expert_bytes,
                        L.up_exps.data, L.up_exps.row_bytes, L.up_exps.expert_bytes,
                        d_hidden.as<float>(), d_exp_offsets.as<int>(), d_bucket_tok.as<int>(),
                        d_moe_mid.as<float>(), width, ff_dim, L.slot_of());
                });
            }
            dispatch_quant(L.down_exps.type, [&](auto tag) {
                moe_grouped_down_scatter_kernel<decltype(tag)::value><<<dim3((width + 3) / 4, n_experts), dim3(32, 4), 0, stream>>>(
                    L.down_exps.data, L.down_exps.row_bytes, L.down_exps.expert_bytes,
                    d_moe_mid.as<float>(), d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_bucket_w.as<float>(),
                    d_block_out.as<float>(), ff_dim, width, L.slot_of());
            });
        }
    }

    // ---- Expert cache for cards that cannot hold every routed expert ----
    //
    // One row holds the gate, up and down matrices of one expert of one layer. All layers
    // share the rows. A clock hand picks the row to replace.
    struct ExpertCache {
        GpuBuf pool;
        size_t row_bytes = 0;
        std::vector<int> owner;      // row -> layer * n_experts + expert, or -1
        std::vector<int> row_of;     // layer * n_experts + expert -> row, or -1
        std::vector<uint8_t> recent;
        std::vector<uint32_t> stamp; // the call that last asked for the row
        uint32_t call = 0;
        int rows = 0, hand = 0;
        long hits = 0, misses = 0, decode_misses = 0;
        static constexpr int kStagingRows = 64;
        void* staging = nullptr;     // pinned
        struct Miss { int expert, row; };
        std::vector<Miss> missed;
        ParallelFor copiers;
        ~ExpertCache() { if (staging) cudaFreeHost(staging); }
    } cache;
    int* h_route_ids = nullptr;   // pinned
    size_t route_ids_capacity = 0;

    static std::vector<TensorView*> expert_tensors(GpuLayer& L) {
        if (L.moe_fused) return {&L.gate_up_exps, &L.down_exps};
        return {&L.gate_exps, &L.up_exps, &L.down_exps};
    }

    void init_expert_cache(size_t bytes) {
        for (GpuLayer& L : layers) {
            if (L.down_exps.on_gpu) continue;   // already resident: the MTP block
            size_t total = 0;
            for (TensorView* view : expert_tensors(L)) total += view->expert_bytes;
            cache.row_bytes = std::max(cache.row_bytes, total);
        }
        cache.rows = static_cast<int>(std::min<size_t>(bytes / cache.row_bytes, layers.size() * n_experts));
        if (cache.rows < n_experts) {
            throw std::runtime_error("Qwen4 GPU: not enough GPU memory for one layer of experts");
        }
        cache.pool.alloc(size_t(cache.rows) * cache.row_bytes);
        check_cuda(cudaMallocHost(&cache.staging, ExpertCache::kStagingRows * cache.row_bytes), "allocate expert staging");
        cache.owner.assign(cache.rows, -1);
        cache.recent.assign(cache.rows, 0);
        cache.stamp.assign(cache.rows, 0);
        cache.row_of.assign(layers.size() * n_experts, -1);
        for (GpuLayer& L : layers) {
            if (L.down_exps.on_gpu) continue;
            // The kernels address an expert as data + row * expert_bytes.
            size_t offset = 0;
            for (TensorView* view : expert_tensors(L)) {
                L.expert_host_bytes.push_back(view->expert_bytes);
                view->data = cache.pool.as<uint8_t>() + offset;
                offset += view->expert_bytes;
                view->expert_bytes = cache.row_bytes;
                view->on_gpu = true;
            }
            L.h_slot_of.assign(n_experts, 0);
            L.d_slot_of.alloc(size_t(n_experts) * sizeof(int));
        }
        std::fprintf(stderr, "tintero: Qwen4 expert cache: %d of %d experts, %.2f GiB\n", cache.rows,
                     static_cast<int>(layers.size()) * n_experts, double(cache.rows) * cache.row_bytes / double(size_t(1) << 30));
    }

    // Bring the experts the router picked for M tokens into the cache.
    void cache_routed_experts(GpuLayer& L, int M) {
        const size_t count = size_t(M) * k_used;
        if (count > route_ids_capacity) {
            if (h_route_ids) cudaFreeHost(h_route_ids);
            check_cuda(cudaMallocHost(&h_route_ids, count * sizeof(int)), "allocate routed expert ids");
            route_ids_capacity = count;
        }
        check_cuda(cudaMemcpyAsync(h_route_ids, d_exp_ids.ptr, count * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream), "copy routed experts");
        check_cuda(cudaStreamSynchronize(stream), "sync routed experts");
        ++cache.call;
        cache.missed.clear();
        for (size_t i = 0; i < count; ++i) {
            const int expert = h_route_ids[i];
            const int key = L.id * n_experts + expert;
            int row = cache.row_of[key];
            if (row >= 0) {
                if (cache.stamp[row] != cache.call) ++cache.hits;
                cache.recent[row] = 1;
                cache.stamp[row] = cache.call;
                continue;
            }
            for (;;) {
                row = cache.hand;
                cache.hand = (cache.hand + 1) % cache.rows;
                if (cache.stamp[row] == cache.call) continue;
                if (!cache.recent[row]) break;
                cache.recent[row] = 0;
            }
            if (cache.owner[row] >= 0) cache.row_of[cache.owner[row]] = -1;
            cache.owner[row] = key;
            cache.row_of[key] = row;
            cache.recent[row] = 1;
            cache.stamp[row] = cache.call;
            ++cache.misses;
            if (M <= kSmallBatch) ++cache.decode_misses;
            L.h_slot_of[expert] = row;
            cache.missed.push_back({expert, row});
        }
        if (cache.missed.empty()) return;

        // cudaMemcpy straight from the file mapping is slow. The copy workers gather each
        // expert into pinned staging memory, a batch at a time, and the batch goes up from there.
        const std::vector<TensorView*> tensors = expert_tensors(L);
        const size_t batch = ExpertCache::kStagingRows;
        for (size_t first = 0; first < cache.missed.size(); first += batch) {
            if (first) check_cuda(cudaStreamSynchronize(stream), "sync staged experts");
            const size_t n = std::min(batch, cache.missed.size() - first);
            // A decode step usually misses one expert in a layer, so the workers share pieces of it.
            constexpr size_t kPiece = size_t(256) << 10;
            const size_t pieces = (cache.row_bytes + kPiece - 1) / kPiece;
            cache.copiers.run(n * pieces, [&](size_t job) {
                const size_t i = job / pieces;
                const size_t begin = (job % pieces) * kPiece, end = std::min(begin + kPiece, cache.row_bytes);
                uint8_t* staging = static_cast<uint8_t*>(cache.staging) + i * cache.row_bytes;
                size_t offset = 0;   // of the tensor within the row
                for (size_t t = 0; t < tensors.size(); ++t) {
                    const size_t bytes = L.expert_host_bytes[t];
                    const size_t from = std::max(begin, offset), to = std::min(end, offset + bytes);
                    if (from < to) {
                        const uint8_t* source = tensors[t]->host + size_t(cache.missed[first + i].expert) * bytes;
                        std::memcpy(staging + from, source + (from - offset), to - from);
                    }
                    offset += bytes;
                }
            });
            for (size_t i = 0; i < n; ++i) {
                check_cuda(cudaMemcpyAsync(cache.pool.as<uint8_t>() + size_t(cache.missed[first + i].row) * cache.row_bytes,
                                           static_cast<uint8_t*>(cache.staging) + i * cache.row_bytes, cache.row_bytes,
                                           cudaMemcpyHostToDevice, stream), "upload expert");
            }
        }
        check_cuda(cudaMemcpyAsync(L.d_slot_of.ptr, L.h_slot_of.data(), size_t(n_experts) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream), "upload expert rows");
        // The next layer reuses the staging memory.
        check_cuda(cudaStreamSynchronize(stream), "sync staged experts");
    }

    // FP16 tensor-core path for a prefill chunk. Returns false when the layer needs the FP32 kernels.
    bool run_moe_mma(GpuLayer& L, int M) {
        const TensorView& gate = L.moe_fused ? L.gate_up_exps : L.gate_exps;
        const TensorView& up = L.moe_fused ? L.gate_up_exps : L.up_exps;
        const TensorView& down = L.down_exps;
        if (!tensor_cores || M < 8 || width % kTileColumns || ff_dim % kTileColumns || gate.type != up.type ||
            gate.row_bytes != up.row_bytes || gate.expert_bytes != up.expert_bytes) {
            return false;
        }
        bool supported = true;
        dispatch_quant(gate.type, [&](auto tag) { supported &= mma_rows_supported<decltype(tag)::value>(); });
        dispatch_quant(down.type, [&](auto tag) { supported &= mma_rows_supported<decltype(tag)::value>(); });
        if (!supported) return false;

        const size_t pairs = size_t(M) * k_used;
        d_hidden_half.alloc(size_t(M) * width * sizeof(__half));
        d_moe_mid_half.alloc(pairs * ff_dim * sizeof(__half));
        d_moe_slot_out.alloc(pairs * width * sizeof(float));
        const size_t hidden_count = size_t(M) * width;
        float_to_half_kernel<<<(hidden_count + 255) / 256, 256, 0, stream>>>(
            d_hidden.as<float>(), d_hidden_half.as<__half>(), hidden_count);

        const dim3 block(kTileRows * 2);
        const uint8_t* up_data = L.moe_fused ? up.data + size_t(ff_dim) * up.row_bytes : up.data;
        dispatch_quant(gate.type, [&](auto tag) {
            using Q = decltype(tag);
            if constexpr (mma_rows_supported<Q::value>()) {
                moe_tile_gate_up_kernel<Q::value><<<dim3((ff_dim + kTileRows - 1) / kTileRows, n_experts), block, 0, stream>>>(
                    gate.data, up_data, gate.row_bytes, gate.expert_bytes, d_hidden_half.as<__half>(),
                    d_exp_offsets.as<int>(), d_bucket_tok.as<int>(), d_moe_mid_half.as<__half>(), width, ff_dim, L.slot_of());
            }
        });
        dispatch_quant(down.type, [&](auto tag) {
            using Q = decltype(tag);
            if constexpr (mma_rows_supported<Q::value>()) {
                moe_tile_down_kernel<Q::value><<<dim3((width + kTileRows - 1) / kTileRows, n_experts), block, 0, stream>>>(
                    down.data, down.row_bytes, down.expert_bytes, d_moe_mid_half.as<__half>(),
                    d_exp_offsets.as<int>(), d_moe_slot_out.as<float>(), ff_dim, width, L.slot_of());
            }
        });
        const int total = M * width;
        moe_sum_slots_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_moe_slot_out.as<float>(), d_bucket_pos.as<int>(), d_exp_w.as<float>(), d_shexp_out.as<float>(),
            d_shexp_logit.as<float>(), d_block_out.as<float>(), width, k_used, M);
        return true;
    }

    // Pure GPU forward sequence for M=1 decode (capturable into a single CUDA Graph!)
    void launch_decode_body_gpu() {
        dispatch_quant(token_embd.type, [&](auto tag) {
            embed_broadcast_kernel<decltype(tag)::value><<<1, 256, 0, stream>>>(
                token_embd.data, token_embd.row_bytes, d_tokens.as<int>(), d_residual.as<float>(), width, streams, 1);
        });
        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            if (L.has_ple) {
                flush_combine(1);
                run_ple(L, 1);
            }
            run_mixer_read(L.attn_mixer, 1);
            if (L.is_recurrent) run_recurrent(L, 1, 0);
            else run_attention(L, 1, 0, true);
            run_combine(1);

            run_mixer_read(L.ffn_mixer, 1);
            run_moe(L, 1);
            run_combine(1);
        }
        run_mixer_read(head_mixer, 1);
        launch_gemv(output_w, output_w.data, d_hidden.as<float>(), d_logits.as<float>(), stream);
        inc_pos_kernel<<<1, 1, 0, stream>>>(d_pos.as<int>());
    }

    GpuBuf top_keys[2], ranked;

    Vec read_logits(int rows, CandidateRows* compact) {
        if (!compact) {
            Vec full(size_t(rows) * vocab);
            check_cuda(cudaMemcpyAsync(full.data(), d_logits.ptr, full.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "copy logits");
            check_cuda(cudaStreamSynchronize(stream), "sync logits");
            return full;
        }
        const size_t scratch = top20_scratch_bytes(rows, vocab);
        top_keys[0].alloc(scratch);
        top_keys[1].alloc(scratch);
        std::vector<RankedLogit> host(rows * shortlist);
        ranked.alloc(host.size() * sizeof(RankedLogit));
        select_top20(d_logits.as<float>(), rows, vocab, top_keys[0].as<uint64_t>(),
                     top_keys[1].as<uint64_t>(), ranked.as<RankedLogit>(), stream);
        check_cuda(cudaMemcpyAsync(host.data(), ranked.ptr, host.size() * sizeof(RankedLogit), cudaMemcpyDeviceToHost, stream), "copy top20");
        check_cuda(cudaStreamSynchronize(stream), "sync top20");
        compact->assign(rows, {});
        for (int row = 0; row < rows; ++row) {
            // The host only validates a second MTP row if it accepts the draft.
            // Non-finite scores sort first, so an empty row records that error.
            if (host[row * shortlist].id < 0) continue;
            for (int j = 0; j < std::min(vocab, shortlist); ++j) {
                const auto entry = host[row * shortlist + j];
                (*compact)[row].emplace_back(entry.score, entry.id);
            }
        }
        return {};
    }

    Vec step_decode(int token, CandidateRows* compact = nullptr) {
        if (pos >= max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
        if (token < 0 || token >= vocab) throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");

        if (d_pos_dirty) {
            check_cuda(cudaMemcpyAsync(d_pos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice, stream), "sync d_pos");
            d_pos_dirty = false;
        }
        check_cuda(cudaMemcpyAsync(d_tokens.ptr, &token, sizeof(int), cudaMemcpyHostToDevice, stream), "upload token");

        if (can_use_graph) {
            if (!decode_graph_exec) {
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin graph capture");
                launch_decode_body_gpu();
                check_cuda(cudaStreamEndCapture(stream, &decode_graph), "end graph capture");
                check_cuda(cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0), "instantiate graph");
            }
            check_cuda(cudaGraphLaunch(decode_graph_exec, stream), "launch decode graph");
            ++pos;
            return read_logits(1, compact);
        }
        return run_chunk(&token, 1, true, compact);
    }

    Vec run_chunk(const int* tokens, int M, bool need_logits, CandidateRows* compact = nullptr) {
        if (M <= 0) return {};
        if (pos + M > max_ctx) throw std::runtime_error("Qwen4 GPU: sequence exceeds allocated context length");
        for (int m = 0; m < M; ++m) {
            if (tokens[m] < 0 || tokens[m] >= vocab) throw std::runtime_error("Qwen4 GPU: token ID outside vocabulary");
        }
        const int start_pos = pos;
        check_cuda(cudaMemcpyAsync(d_pos.ptr, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload start_pos");
        check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(M) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload tokens");

        if (token_embd.on_gpu) {
            dispatch_quant(token_embd.type, [&](auto tag) {
                embed_broadcast_kernel<decltype(tag)::value><<<M, 256, 0, stream>>>(
                    token_embd.data, token_embd.row_bytes, d_tokens.as<int>(), d_residual.as<float>(), width, streams, M);
            });
        } else {
            Vec h_res(size_t(M) * streams * width);
            for (int m = 0; m < M; ++m) {
                Vec emb = weights.row("token_embd.weight", tokens[m]);
                for (int st = 0; st < streams; ++st) {
                    std::memcpy(h_res.data() + (size_t(m) * streams + st) * width, emb.data(), size_t(width) * sizeof(float));
                }
            }
            check_cuda(cudaMemcpyAsync(d_residual.ptr, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "upload host emb");
        }

        if (profile) {
            check_cuda(cudaStreamSynchronize(stream), "profile sync");
            stage_start = std::chrono::steady_clock::now();
            profiled_tokens[M > 1] += M;
        }
        for (int i = 0; i < n_layers; ++i) {
            GpuLayer& L = layers[i];
            if (L.has_ple) {
                flush_combine(M);
                run_ple(L, M);
                tick(kPle, M);
            }

            run_mixer_read(L.attn_mixer, M);
            tick(kMixer, M);
            if (L.is_recurrent) { run_recurrent(L, M, start_pos); tick(kRecurrent, M); }
            else { run_attention(L, M, start_pos, false); tick(kAttention, M); }
            run_combine(M);
            tick(kCombine, M);

            run_mixer_read(L.ffn_mixer, M);
            tick(kMixer, M);
            run_moe(L, M);
            tick(kMoe, M);
            run_combine(M);
            tick(kCombine, M);
        }

        flush_combine(M);
        pos += M;
        d_pos_dirty = true;
        const int ch = streams * width;
        if (has_mtp) {
            check_cuda(cudaMemcpyAsync(d_last_residual.ptr, d_residual.ptr, size_t(M) * ch * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "keep residual rows");
        }

        // Logits of the last token, or of every token while verifying a draft.
        Vec out_logits;
        if (need_logits) {
            const int rows = verifying ? M : 1;
            if (M > rows) {
                check_cuda(cudaMemcpyAsync(d_residual.ptr, d_residual.as<float>() + size_t(M - 1) * ch,
                                           size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "select last residual");
            }
            run_mixer_read(head_mixer, rows);
            launch_linear(cublas, output_w, d_hidden.as<float>(), d_logits.as<float>(), rows, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            out_logits = read_logits(rows, compact);
            tick(kHead, M);
        }

        if (has_mtp && !verifying) {
            // Prompt tokens: the MTP block reads each with the residual of the token before it.
            // Row 0 of d_mtp_h holds the residual of the last token of the previous pass.
            if (M > 1) {
                check_cuda(cudaMemcpyAsync(d_mtp_h.as<float>() + ch, d_last_residual.ptr, size_t(M - 1) * ch * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream), "shift residual rows");
            }
            run_mtp(tokens, M, start_pos, false);
            check_cuda(cudaMemcpyAsync(d_mtp_h.ptr, d_last_residual.as<float>() + size_t(M - 1) * ch,
                                       size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "keep last residual");
            tick(kDraft, M);
        }
        return out_logits;
    }

    // One pass of the MTP block over M tokens at positions start_pos.., reading d_mtp_h.
    // Returns the token it predicts after the last one, or -1 when want_draft is false.
    int run_mtp(const int* tokens, int M, int start_pos, bool want_draft) {
        const int ch = streams * width;
        check_cuda(cudaMemcpyAsync(d_pos.ptr, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "upload MTP position");
        check_cuda(cudaMemcpyAsync(d_tokens.ptr, tokens, size_t(M) * sizeof(int), cudaMemcpyHostToDevice, stream), "upload MTP tokens");
        d_pos_dirty = true;
        dispatch_quant(mtp_token_embd.type, [&](auto tag) {
            embed_broadcast_kernel<decltype(tag)::value><<<M, 256, 0, stream>>>(
                mtp_token_embd.data, mtp_token_embd.row_bytes, d_tokens.as<int>(), d_residual.as<float>(), width, streams, M);
        });
        mtp_input_kernel<<<dim3(streams, M), 256, 0, stream>>>(
            d_residual.as<float>(), d_mtp_h.as<float>(), d_mtp_enorm, d_mtp_hnorm, d_mtp_cat.as<float>(), width, streams, eps);
        if (M * streams <= kSmallBatch || M > kSmallBatch) {
            launch_linear(cublas, mtp_eh_proj, d_mtp_cat.as<float>(), d_residual.as<float>(), M * streams,
                          d_dequant_ws, d_dense_stage, stream, tile_ws(M * streams));
        } else {
            for (int m = 0; m < M; ++m) {
                launch_linear(cublas, mtp_eh_proj, d_mtp_cat.as<float>() + size_t(m) * 2 * ch,
                              d_residual.as<float>() + size_t(m) * ch, streams, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
            }
        }

        GpuLayer& L = layers[n_layers];
        const bool was_verifying = verifying;
        verifying = false;   // Nothing the MTP block reads is ever undone.
        run_mixer_read(L.attn_mixer, M);
        run_attention(L, M, start_pos, false);
        run_combine(M);
        run_mixer_read(L.ffn_mixer, M);
        run_moe(L, M);
        run_combine(M);
        flush_combine(M);
        verifying = was_verifying;
        if (!want_draft) return -1;

        if (M > 1) {
            check_cuda(cudaMemcpyAsync(d_residual.ptr, d_residual.as<float>() + size_t(M - 1) * ch,
                                       size_t(ch) * sizeof(float), cudaMemcpyDeviceToDevice, stream), "select last MTP residual");
        }
        run_mixer_read(mtp_head, 1);
        launch_linear(cublas, mtp_output, d_hidden.as<float>(), d_logits.as<float>(), 1, d_dequant_ws, d_dense_stage, stream, tile_ws(M));
        argmax_kernel<<<1, 1024, 0, stream>>>(d_logits.as<float>(), vocab, d_draft_id.as<int>());
        int id = -1;
        check_cuda(cudaMemcpyAsync(&id, d_draft_id.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream), "copy draft");
        check_cuda(cudaStreamSynchronize(stream), "sync draft");
        return id;
    }

    // The token the MTP head expects after `token`, which the main model has not read yet.
    int draft(int token) {
        std::vector<int> tokens = mtp_backlog;
        tokens.push_back(token);
        mtp_backlog.clear();
        const int M = static_cast<int>(tokens.size());
        if (profile) {
            check_cuda(cudaStreamSynchronize(stream), "profile sync");
            stage_start = std::chrono::steady_clock::now();
        }
        const int id = run_mtp(tokens.data(), M, pos - (M - 1), true);
        tick(kDraft, 1);
        return id;
    }

    // Read `count` tokens and return the logits after each. keep() must follow.
    Vec verify(const int* tokens, int count, CandidateRows* compact) {
        if (count < 1 || count > 2) throw std::invalid_argument("Qwen4 GPU: a verified step holds one or two tokens");
        verifying = true;
        verify_start = pos;
        verify_count = count;
        verify_tokens.assign(tokens, tokens + count);
        Vec logits = run_chunk(tokens, count, true, compact);
        verifying = false;
        return logits;
    }

    // Keep the first `kept` tokens of the verified step and undo the rest.
    void keep(int kept) {
        if (kept < 1 || kept > verify_count) throw std::invalid_argument("Qwen4 GPU: invalid number of verified tokens");
        const int ch = streams * width;
        if (kept < verify_count) {
            for (GpuLayer& L : layers) {
                if (L.is_recurrent) {
                    check_cuda(cudaMemcpyAsync(L.d_ssm_state.ptr, L.d_ssm_state_first.ptr, L.d_ssm_state.bytes,
                                               cudaMemcpyDeviceToDevice, stream), "restore recurrent state");
                } else if (L.pool_size > 0 && L.id < n_layers) {
                    check_cuda(cudaMemcpyAsync(L.d_pool_sum.ptr, L.d_pool_sum_first.ptr, L.d_pool_sum.bytes,
                                               cudaMemcpyDeviceToDevice, stream), "restore pooled-key sum");
                }
            }
            if (has_any_ple) {
                check_cuda(cudaMemcpyAsync(d_ple_prev.ptr, d_ple_prev_first.ptr, d_ple_prev.bytes,
                                           cudaMemcpyDeviceToDevice, stream), "restore PLE window");
            }
            pos = verify_start + kept;
            d_pos_dirty = true;
        }
        // The MTP block still has to read the kept tokens after the first, then the next one.
        check_cuda(cudaMemcpyAsync(d_mtp_h.ptr, d_last_residual.ptr, size_t(kept) * ch * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream), "queue residual rows");
        mtp_backlog.assign(verify_tokens.begin() + 1, verify_tokens.begin() + kept);
    }

    Vec prefill(const std::vector<int>& tokens, bool need_logits) {
        if (tokens.empty()) return {};
        const int total = static_cast<int>(tokens.size());
        Vec out;
        for (int off = 0; off < total; off += prefill_chunk) {
            const int chunk = std::min(prefill_chunk, total - off);
            const bool is_last = (off + chunk == total);
            out = run_chunk(tokens.data() + off, chunk, need_logits && is_last);
        }
        return out;
    }
};

GpuModel::GpuModel(Weights& weights, int max_context) : impl_(std::make_unique<Impl>(weights, max_context)) {}
GpuModel::~GpuModel() = default;
size_t GpuModel::save_prefix(PrefixPoint point) { return impl_->save_prefix(point); }
int GpuModel::restore_prefix(PrefixPoint point) { return impl_->restore_prefix(point); }
void GpuModel::reset() { impl_->reset(); }
Vec GpuModel::step(int token, bool logits, CandidateRows* compact) {
    if (logits && impl_->can_use_graph) return impl_->step_decode(token, compact);
    return impl_->run_chunk(&token, 1, logits, compact);
}
Vec GpuModel::prefill_chunk(const int* tokens, int count, bool logits, CandidateRows* compact) {
    if (count <= 0) return {};
    if (count == 1 && logits && impl_->can_use_graph) return impl_->step_decode(tokens[0], compact);
    Vec out;
    for (int off = 0; off < count; off += impl_->prefill_chunk) {
        const int chunk = std::min(impl_->prefill_chunk, count - off);
        const bool is_last = (off + chunk == count);
        out = impl_->run_chunk(tokens + off, chunk, logits && is_last, compact);
    }
    return out;
}
Vec GpuModel::prefill(const std::vector<int>& tokens, bool logits) { return impl_->prefill(tokens, logits); }
bool GpuModel::has_draft() const { return impl_->has_mtp; }
int GpuModel::draft(int token) { return impl_->draft(token); }
Vec GpuModel::verify(const int* tokens, int count, CandidateRows* compact) { return impl_->verify(tokens, count, compact); }
void GpuModel::keep(int kept) { impl_->keep(kept); }
int GpuModel::max_context() const { return impl_->max_ctx; }
int GpuModel::position() const { return impl_->pos; }
int GpuModel::prefill_chunk_size() const { return impl_->prefill_chunk; }

} // namespace qwen4
