#pragma once

// Native RDNA 3 matrix-core product for the large FP16 dense projections of a Qwen4 prefill chunk,
// -DTINTERO_QWEN4_RDNA3_WMMA=ON (the default); TINTERO_QWEN4_DENSE_WMMA=0 uses hipBLAS instead.
//
//   y[m][n] = sum_k w[n][k] * x[m][k]        w: N x K f16, x: M x K f16, y: M x N f32, all row-major
//
// That is the operand shape of the cublasGemmEx(OP_T, OP_N, N, M, K) call in dense_base_linear, whose
// hipBLAS counterpart on gfx1100 is an FMA MT64x32x8 kernel: measured whole-model traces show it as the
// dominant single kernel of a prefill chunk. The tiling here is the one the MoE expert tiles already run on
// hardware (moe_tile_gate_up_kernel / moe_tile_down_kernel): a block stages 64 weight rows and up to 128
// tokens as 16-value shared-memory lines 72 bytes apart, and every warp hands the line of its own row and
// of its own token straight to qwen4::mma_emu::wmma_product_16, so no cross-lane repack is needed.
//
// Numerics: the operands are the same halves hipBLAS receives (weights dequantized to FP16 by
// get_f16_weight, activations rounded to FP16 by launch_float_to_half), the accumulation is FP32 in the
// hardware product, and every output element is one FP32 write, so only the summation order differs.
// BF16 tensors are deliberately not routed here: they keep the BF16 hipBLAS product that dense_base_linear
// selects for them, because converting the operands to FP16 would narrow the exponent range.

#if defined(STRATA_USE_HIP)
#include "mma_rdna3_wmma.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace qwen4::dense_wmma {

#if defined(STRATA_USE_HIP)

// Weight rows (N) per block, columns of K staged per step, and the shared-memory line stride in halves.
// The 4-half pad keeps the staged lines off the bank pattern a 32-half stride would create, as in the MoE
// tiles: 36 halves is 72 bytes, so every line start stays 8-byte aligned for the staging stores.
constexpr int kRows = 64;
constexpr int kColumns = 32;
constexpr int kStride = kColumns + 4;

// One thread stages 16 contiguous halves (32 bytes) of a row: 128 threads cover the 64 weight rows, and
// 2 * kTokens threads cover the tokens, so a block is 4 warps for 64 tokens or 8 warps for 128.
// The four 64-bit stores below are what the compiler fuses into the two 128-bit global loads this kernel
// runs on, so a 16-byte aligned row (K a multiple of the 32-half span) is a hard requirement of the tile and
// launch_gemm refuses anything else instead of faulting on a misaligned vector load.
__device__ __forceinline__ void stage_16(const void* row, int k, __half* dst) {
    const uint64_t* src = row ? reinterpret_cast<const uint64_t*>(static_cast<const __half*>(row) + k) : nullptr;
    uint64_t* out = reinterpret_cast<uint64_t*>(dst);
    if (src) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = src[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = 0;
    }
}

template <int Warps, int Group = 1, bool Bf16 = false>
__global__ void __launch_bounds__(Warps * 32) dense_gemm_kernel(const __half* __restrict__ w,
                                                               const __half* __restrict__ x,
                                                               float* __restrict__ y,
                                                               int M, int N, int K, int stride = 0) {
    if (!stride) stride = K;
    constexpr int kTokens = (Warps / 4) * 64;   // 64 tokens per four warps
    __shared__ __align__(16) __half s_w[kRows][kStride];
    __shared__ __align__(16) __half s_x[kTokens][kStride];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int row0 = blockIdx.x * kRows, tok0 = blockIdx.y * kTokens;
    // Reuse a weight tile across adjacent token blocks. The wide projections
    // exceed the 8060S cache when the grid visits every output row first.
    if constexpr (Group > 1) {
        const int index = blockIdx.y * gridDim.x + blockIdx.x;
        row0 = ((index / Group) % gridDim.x) * kRows;
        tok0 = ((blockIdx.y & ~(Group - 1)) + (index & (Group - 1))) * kTokens;
    }
    const int stage_row = tid >> 1, stage_half = (tid & 1) * (kColumns / 2);
    const bool stage_weight = tid < 2 * kRows;
    const int w_row = row0 + (stage_row & (kRows - 1));
    const int t_row = tok0 + stage_row;
    const void* w_src = (Group > 1 || (stage_weight && w_row < N)) ? w + size_t(w_row) * stride : nullptr;
    const void* x_src = (Group > 1 || t_row < M) ? x + size_t(t_row) * stride : nullptr;

    // Four warps cover the 64 weight rows; the next four (128-token blocks) take the second token half.
    const int row_group = warp & 3;
    const int tok_part = (warp >> 2) * 64;
    const int tile_row = row_group * 16 + (lane & 15);

#if QWEN4_HAS_RDNA3_WMMA
    qwen4::mma_emu::WmmaFloat8 c[4] = {};
    for (int k = 0; k < K; k += kColumns) {
        if (stage_weight) stage_16(w_src, k + stage_half, &s_w[stage_row][stage_half]);
        stage_16(x_src, k + stage_half, &s_x[stage_row][stage_half]);
        __syncthreads();
        #pragma unroll
        for (int column = 0; column < kColumns; column += 16) {
            const __half* w_col = &s_w[tile_row][column];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const __half* x_col = &s_x[tok_part + g * 16 + (lane & 15)][column];
                if constexpr (Bf16) qwen4::mma_emu::wmma_product_16_bf16(w_col, x_col, c[g]);
                else qwen4::mma_emu::wmma_product_16(w_col, x_col, c[g]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = tok0 + tok_part + g * 16 + (lane & 15);
            const int row = row0 + row_group * 16 + 2 * i + (lane >> 4);
            if (Group > 1 || (token < M && row < N)) y[size_t(token) * N + row] = c[g][i];
        }
    }
#endif
    // On unsupported targets nothing above runs and the body is empty: the launcher below refuses every other device,
    // where the arch-specific device pass compiles this kernel with QWEN4_HAS_RDNA3_WMMA == 0.
}

// Eight wave32s cover 128 tokens x 64 output rows with K-step 64.
// Targets narrow/tall projections like hc_down (N=260, K=8192) and shexp_gate/up (N=512, K=2048).
template <bool Bf16 = false>
__global__ void __launch_bounds__(256, 2) narrow_k64_gemm_kernel(const __half* __restrict__ w,
                                                              const __half* __restrict__ x,
                                                              float* __restrict__ y,
                                                              int M, int N, int K, int stride = 0) {
#if defined(__gfx1151__) || defined(__gfx1100__)
    if (!stride) stride = K;
    constexpr int kS = 72;
    __shared__ __align__(16) __half s_w[64][kS];
    __shared__ __align__(16) __half s_x[128][kS];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * 64, tok0 = blockIdx.y * 128;
    const int r_load = tid >> 2, col = (tid & 3) * 16;
    const int w_row = row0 + r_load;
    const __half* w_src = (w_row < N) ? (w + size_t(w_row) * stride) : nullptr;
    const __half* x_src0 = (tok0 + r_load < M) ? (x + size_t(tok0 + r_load) * stride) : nullptr;
    const __half* x_src1 = (tok0 + 64 + r_load < M) ? (x + size_t(tok0 + 64 + r_load) * stride) : nullptr;
    const int row_group = wave & 3;
    const int tok_part = (wave >> 2) * 64;
    const int tile_row = row_group * 16 + (lane & 15);
    qwen4::mma_emu::WmmaFloat8 c[4] = {};
    for (int k = 0; k < K; k += 64) {
        stage_16(w_src, k + col, &s_w[r_load][col]);
        stage_16(x_src0, k + col, &s_x[r_load][col]);
        stage_16(x_src1, k + col, &s_x[64 + r_load][col]);
        __syncthreads();
        #pragma unroll 2
        for (int s = 0; s < 64; s += 16) {
            const __half* w_col = &s_w[tile_row][s];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const __half* x_col = &s_x[tok_part + g * 16 + (lane & 15)][s];
                if constexpr (Bf16) qwen4::mma_emu::wmma_product_16_bf16(w_col, x_col, c[g]);
                else qwen4::mma_emu::wmma_product_16(w_col, x_col, c[g]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = tok0 + tok_part + g * 16 + (lane & 15);
            const int row = row0 + row_group * 16 + 2 * i + (lane >> 4);
            if (token < M && row < N) y[size_t(token) * N + row] = c[g][i];
        }
    }
#else
    (void)w; (void)x; (void)y; (void)M; (void)N; (void)K; (void)stride;
#endif
}

// Eight wave32s cover two token bands by four output bands (128x256). Each wave reuses
// four fragments of each operand across sixteen 16x16 products per K slice.
template <int Step, bool Tail = false, bool Bf16 = false>
__global__ void __launch_bounds__(256) wide_gemm_kernel(const __half* __restrict__ w,
                                                        const __half* __restrict__ x,
                                                        float* __restrict__ y,
                                                        int N, int K, int stride, int M = 0) {
#if defined(__gfx1151__) || defined(__gfx1100__)
    static_assert(Step == 32 || Step == 64);
    constexpr int pitch = Step + 8;
    __shared__ __align__(16) __half weights[256][pitch];
    __shared__ __align__(16) __half tokens[128][pitch];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int token0 = blockIdx.x * 128, row0 = blockIdx.y * 256;
    const int row_band = (wave % 4) * 64, token_band = (wave / 4) * 64;
    constexpr int rows_per_load = 256 * 16 / Step;
    const int first = tid / (Step / 16), col = (tid % (Step / 16)) * 16;
    qwen4::mma_emu::WmmaFloat8 acc[4][4] = {};
    for (int k = 0; k < K; k += Step) {
        #pragma unroll
        for (int r = 0; r < 256; r += rows_per_load)
            stage_16(w + size_t(row0 + first + r) * stride, k + col, &weights[first + r][col]);
        #pragma unroll
        for (int t = 0; t < 128; t += rows_per_load) {
            const int tok = token0 + first + t;
            const __half* src = (!Tail || tok < M) ? x + size_t(tok) * stride : nullptr;
            stage_16(src, k + col, &tokens[first + t][col]);
        }
        __syncthreads();
        #pragma unroll 2
        for (int slice = 0; slice < Step; slice += 16) {
            using Frag = std::conditional_t<Bf16, qwen4::mma_emu::WmmaBf16, qwen4::mma_emu::WmmaHalf16>;
            Frag a_frag[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                __builtin_memcpy(&a_frag[r], &weights[row_band + r * 16 + lane % 16][slice], sizeof(Frag));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                Frag b_frag;
                __builtin_memcpy(&b_frag, &tokens[token_band + t * 16 + lane % 16][slice], sizeof(Frag));
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if constexpr (Bf16) acc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[r], b_frag, acc[t][r]);
                    else acc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag[r], b_frag, acc[t][r]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int token = token0 + token_band + t * 16 + lane % 16;
        if constexpr (Tail) {
            if (token >= M) continue;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = row0 + row_band + r * 16 + 2 * i + lane / 16;
                y[size_t(token) * N + row] = acc[t][r][i];
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)N; (void)K; (void)stride; (void)M;
#endif
}

constexpr bool wide_shape(int M, int N, int K, int step) {
    return (step == 32 || step == 64) && M >= 256 && M % 128 == 0 &&
           N >= 1024 && N % 256 == 0 && K > 0 && K % step == 0;
}

constexpr bool supported_arch(std::string_view arch) {
    arch = arch.substr(0, arch.find(':'));
    return arch == "gfx1100" || arch == "gfx1151";
}

// Use the launch stream's device, not the thread's current device: the latter can differ on mixed HIP systems.
inline bool available(cudaStream_t stream = nullptr, bool* is_gfx1151 = nullptr, bool* is_gfx1100 = nullptr) {
#if defined(QWEN4_MMA_RDNA3_WMMA)
    hipDevice_t device = 0;
    const hipError_t status = stream ? hipStreamGetDevice(stream, &device) : hipGetDevice(&device);
    if (status != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool supported = false, gfx1151 = false, gfx1100 = false;
    if (cached_device != device) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) return false;
        supported = supported_arch(properties.gcnArchName);
        gfx1151 = supported && std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0;
        gfx1100 = supported && std::strncmp(properties.gcnArchName, "gfx1100", 7) == 0;
        cached_device = device;
    }
    if (is_gfx1151) *is_gfx1151 = gfx1151;
    if (is_gfx1100) *is_gfx1100 = gfx1100;
    return supported;
#else
    (void)stream;
    if (is_gfx1151) *is_gfx1151 = false;
    if (is_gfx1100) *is_gfx1100 = false;
    return false;
#endif
}

inline int product_rows(int rows, bool is_rdna3) {
    static const bool split = [] {
        const char* value = std::getenv("TINTERO_QWEN4_HALO_SPLIT_DENSE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return is_rdna3 && split && rows > 2048 ? 2048 : rows;
}

// y = w^T x with the exact strides of the dense projection, or false when this device, shape or alignment
// does not fit the tile and the caller must keep its hipBLAS product.
template <bool Bf16 = false>
inline bool launch_gemm_impl(const void* w, const void* x, float* y, int M, int N, int K, cudaStream_t s,
                             int stride = 0, int wide_step = 0, bool tail = false) {
    if (!stride) stride = K;
    if (stride < K || stride % kColumns) return false;
    bool is_gfx1151 = false, is_gfx1100 = false;
    if (!available(s, &is_gfx1151, &is_gfx1100)) return false;
    if (M < 1 || N < 1 || K < kColumns || (K % kColumns) != 0) return false;
    // Rows are 32-byte aligned once K is a multiple of the 32-half staging span, and the staging stores are
    // 8 bytes wide, so 16-byte aligned operands and outputs cover every load and store below.
    if ((reinterpret_cast<uintptr_t>(w) & 15) || (reinterpret_cast<uintptr_t>(x) & 15) ||
        (reinterpret_cast<uintptr_t>(y) & 3)) {
        return false;
    }
    const bool use_rdna3_wide = is_gfx1151 || is_gfx1100;
    if (use_rdna3_wide && wide_step == 0) {
        static const int default_step = [] {
            const char* v = std::getenv("TINTERO_QWEN4_HALO_WIDE");
            if (v && std::strcmp(v, "0") == 0) return 0;
            if (v && std::strcmp(v, "32") == 0) return 32;
            if (v && std::strcmp(v, "64") == 0) return 64;
            return -1;
        }();
        static const bool halo_prefill = [] {
            const char* v = std::getenv("TINTERO_QWEN4_HALO_PREFILL");
            return v && *v && std::strcmp(v, "0") != 0;
        }();
        wide_step = default_step >= 0 ? default_step : (is_gfx1100 || halo_prefill ? 64 : 0);
        tail = true;
    }
    const int rows = M;
    const int step = product_rows(rows, use_rdna3_wide);
    const __half* w_halves = static_cast<const __half*>(w);
    const __half* x_halves = static_cast<const __half*>(x);
    for (int offset = 0; offset < rows;) {
        M = rows - offset < step ? rows - offset : step;
        if (use_rdna3_wide && tail && (wide_step == 32 || wide_step == 64) && M >= 256 && M % 128 &&
            N >= 1024 && N % 256 == 0 && K % wide_step == 0) {
            const dim3 grid((M + 127) / 128, N / 256);
            if (wide_step == 64)
                wide_gemm_kernel<64, true, Bf16><<<grid, 256, 0, s>>>(w_halves, x_halves, y, N, K, stride, M);
            else
                wide_gemm_kernel<32, true, Bf16><<<grid, 256, 0, s>>>(w_halves, x_halves, y, N, K, stride, M);
        } else if (use_rdna3_wide && wide_shape(M, N, K, wide_step)) {
            const dim3 grid(M / 128, N / 256);
            if (wide_step == 64)
                wide_gemm_kernel<64, false, Bf16><<<grid, 256, 0, s>>>(w_halves, x_halves, y, N, K, stride);
            else
                wide_gemm_kernel<32, false, Bf16><<<grid, 256, 0, s>>>(w_halves, x_halves, y, N, K, stride);
        } else if (is_gfx1100 && M >= 256 && N <= 512 && K >= 512 && K % 64 == 0) {
            narrow_k64_gemm_kernel<Bf16><<<dim3((N + kRows - 1) / kRows, (M + 127) / 128), 256, 0, s>>>(
                w_halves, x_halves, y, M, N, K, stride);
        } else if (use_rdna3_wide && M % 2048 == 0 && N % kRows == 0 && N >= 4096) {
            dense_gemm_kernel<8, 16, Bf16><<<dim3(N / kRows, M / 128), 256, 0, s>>>(w_halves, x_halves, y, M, N, K, stride);
        } else if (use_rdna3_wide && M % 256 == 0 && N % kRows == 0 && N >= 1024) {
            dense_gemm_kernel<8, 2, Bf16><<<dim3(N / kRows, M / 128), 256, 0, s>>>(w_halves, x_halves, y, M, N, K, stride);
        } else if (use_rdna3_wide && M >= 256 && N <= 320) {
            dense_gemm_kernel<4, 1, Bf16><<<dim3((N + kRows - 1) / kRows, (M + 63) / 64), 128, 0, s>>>(
                w_halves, x_halves, y, M, N, K, stride);
        } else if (M > 64) {
            dense_gemm_kernel<8, 1, Bf16><<<dim3((N + kRows - 1) / kRows, (M + 127) / 128), 256, 0, s>>>(
                w_halves, x_halves, y, M, N, K, stride);
        } else {
            dense_gemm_kernel<4, 1, Bf16><<<dim3((N + kRows - 1) / kRows, (M + 63) / 64), 128, 0, s>>>(
                w_halves, x_halves, y, M, N, K, stride);
        }
        offset += M;
        x_halves += size_t(M) * stride;
        y += size_t(M) * N;
    }
    return true;
}

inline bool launch_gemm(const void* w, const void* x, float* y, int M, int N, int K, cudaStream_t s,
                        int stride = 0, int wide_step = 0, bool tail = false) {
    return launch_gemm_impl<false>(w, x, y, M, N, K, s, stride, wide_step, tail);
}

inline bool launch_gemm_bf16(const void* w, const void* x, float* y, int M, int N, int K, cudaStream_t s,
                             int stride = 0, int wide_step = 0, bool tail = false) {
    return launch_gemm_impl<true>(w, x, y, M, N, K, s, stride, wide_step, tail);
}

#else  // CUDA and every other backend keep their own product: no tile, no dead kernels.

inline bool available(cudaStream_t = nullptr) { return false; }
inline bool launch_gemm(const void*, const void*, float*, int, int, int, cudaStream_t, int = 0, int = 0, bool = false) { return false; }
inline bool launch_gemm_bf16(const void*, const void*, float*, int, int, int, cudaStream_t, int = 0, int = 0, bool = false) { return false; }

#endif  // STRATA_USE_HIP

}  // namespace qwen4::dense_wmma
