// Research-only gfx1201 variants. Requires the existing route schedule and
// the production IQ codebooks. Keep the original GGUF layout in every trial.
#pragma once

namespace nemo::iq_trial {

// Group-major, K16-major. Move the gathers from every output row tile to
// one pass per projection. Padded slots get a safe value but never scatter.
template<int Cols>
__global__ void gather(const int* groups, const int8_t* src, const half* scale,
                       int8_t* dst, half* ds) {
    if (blockIdx.y >= groups[0]) return;
    constexpr int fanout = Cols == latent ? selected : 1;
    const int lane = threadIdx.x, t = threadIdx.y;
    const int g = blockIdx.y, k = blockIdx.x * 256 + lane * 8;
    const int slot = max(0, groups[1+16*g+t]);
    const int offset = slot/fanout*Cols + k;
    reinterpret_cast<uint2*>(dst)[g*(Cols*2) + k/16*32 + (lane%2)*16 + t] =
        reinterpret_cast<const uint2*>(src)[offset/8];
    if (lane%4 == 0) ds[g*(Cols/2) + k/32*16 + t] = scale[offset/32];
}

// Slices are still the logical lanes of the serial dot. Preserve the
// original reduction tree unless explicitly merging the two half-dots.
template<int Type, int Cols, int Waves, bool Packed, bool Loop, bool Merge = false>
__global__ void partials(const int* groups, const uint8_t* const* routed,
                      const int8_t* x, const half* scales, float* y,
                      const int8_t* packed, const half* ds) {
#if defined(__gfx1201__)
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr int fanout = Cols == latent ? selected : 1;
    constexpr int stride = Cols/256*expert_block<Type>;
    constexpr int slices = 16/Waves, halves = Merge ? 1 : 2;
    const int lane = threadIdx.x, wave = threadIdx.y, upper = lane/16;
    const int row = blockIdx.x*16 + lane%16;
    const int end = groups[0];
    __shared__ float part[Waves][halves][8][32];
    for (int group = blockIdx.y; group < end; group += gridDim.y) {
        const int* slots = groups+1+group*16;
        if (slots[4] < 0) {
            if (wave < 4) {
                if (slots[1] < 0) project_expert_tile<Type, 1, Cols>(slots, routed, x, scales, y);
                else if (slots[2] < 0) project_expert_tile<Type, 2, Cols>(slots, routed, x, scales, y);
                else project_expert_tile<Type, 4, Cols>(slots, routed, x, scales, y);
            }
            if constexpr (!Loop) return;
            continue;
        }
        const uint8_t* p = routed[slots[0]] + row*stride;
        const int input = max(0,slots[lane%16])/fanout*Cols;
        float sum[slices][halves][8] = {};
        #pragma unroll 1
        for (int b = 0; b < Cols; b += 256, p += expert_block<Type>) {
            #pragma unroll
            for (int g = 0; g < slices; ++g) {
                const int k = wave*2 + upper + g*2*Waves;
                uint32_t a, c;
                float d, minus = 0;
                unpack_expert<Type,true>(p, k, a, c, d, minus);
                WmmaBytes act;
                float factor[8];
                if constexpr (Packed) {
                    const int kk = b + (k/2)*16;
                    __builtin_memcpy(&act, packed+(group*Cols+kk)*16+lane*8, 8);
                    const half* s = ds+group*(Cols/2)+kk/32*16+upper*8;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) factor[t] = __half2float(s[t]);
                } else {
                    const int i = input + b + k*8;
                    __builtin_memcpy(&act, x+i, 8);
                    const float scale = __half2float(scales[i/32]);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t)
                        factor[t] = __shfl_sync(0xffffffff, scale, t+upper*8);
                }
                #pragma unroll
                for (int r = 0; r < halves; ++r) {
                    const WmmaBytes masked = (Merge || upper == r) ? act : WmmaBytes{};
                    const WmmaDots dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, masked, true, WmmaBytes{int(a),int(c)}, WmmaDots{}, false);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t)
                        sum[g][r][t] += factor[t] * (d * dots[t]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < halves; ++r) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int delta = slices/2; delta; delta /= 2) {
                    #pragma unroll
                    for (int j = 0; j < delta; ++j) sum[j][r][t] += sum[j+delta][r][t];
                }
                part[wave][r][t][lane] = sum[0][r][t];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int t = wave; t < 8; t += Waves) {
            float z[2] = {};
            #pragma unroll
            for (int r = 0; r < halves; ++r) {
                float v[Waves];
                #pragma unroll
                for (int j = 0; j < Waves; ++j) v[j] = part[j][r][t][lane];
                #pragma unroll
                for (int delta = Waves/2; delta; delta /= 2) {
                    #pragma unroll
                    for (int j = 0; j < delta; ++j) v[j] += v[j+delta];
                }
                z[r] = v[0];
            }
            const int slot = slots[t+upper*8];
            if (slot >= 0) y[slot*rows+row] = Merge ? z[0] : z[0]+z[1];
        }
        if constexpr (!Loop) return;
        __syncthreads();
    }
#endif
}

// An independent, numerically different path. Each integer product spans
// exactly one shared weight scale (16 for IQ2_XS, 32 for XXS) and never
// crosses a Q8 activation scale. One wave owns all K for 16x16 outputs.
template<int Type, int Cols, bool Packed>
__global__ void full_dot(const int* groups, const uint8_t* const* routed,
                         const int8_t* x, const half* scales, float* y) {
#if defined(__gfx1201__)
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr int fanout = Cols == latent ? selected : 1;
    constexpr int stride = Cols/256*expert_block<Type>;
    constexpr int width_k = Type == 17 ? 16 : 32;
    const int lane = threadIdx.x, upper = lane/16, group = blockIdx.y;
    if (group >= groups[0]) return;
    const int* slots = groups+1+group*16;
    const int row = blockIdx.x*16 + lane%16;
    const uint8_t* p = routed[slots[0]] + row*stride;
    const int input = max(0, slots[lane%16])/fanout*Cols;
    float sum[8] = {};
    #pragma unroll 1
    for (int b = 0; b < Cols; b += 256, p += expert_block<Type>) {
        #pragma unroll 4
        for (int k = 0; k < 256; k += width_k) {
            WmmaDots dot{};
            float d, minus = 0;
            #pragma unroll
            for (int j = 0; j < width_k; j += 16) {
                uint32_t a, c;
                unpack_expert<Type,true>(p, (k+j)/8+upper, a, c, d, minus);
                WmmaBytes act;
                const int i = Packed ? (group*Cols+b+k+j)*16+lane*8 : input+b+k+j+upper*8;
                __builtin_memcpy(&act, x+i, 8);
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, act, true, WmmaBytes{int(a),int(c)}, dot, false);
            }
            const float s = Packed ? 0.f : __half2float(scales[(input+b+k)/32]);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float f = Packed ? __half2float(scales[group*(Cols/2)+(b+k)/32*16+upper*8+t])
                                       : __shfl_sync(0xffffffff, s, t+upper*8);
                sum[t] += f * (d * dot[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int slot = slots[t+upper*8];
        if (slot >= 0) y[slot*rows+row] = sum[t];
    }
#endif
}
} // namespace nemo::iq_trial
