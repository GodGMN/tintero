// Private gfx1201 experiment. Reuse an IQ fragment over 1, 2 or 4
// consecutive route tiles of the SAME expert. No change to weight storage.
#pragma once

namespace nemo::reuse {
constexpr int probe_flag = 1024, pair_flag = 2048, quad_flag = 4096, best_flag = 8192;
constexpr int methods = 7, rounds = 6;
using iq_trial::ok;

// group_routes already knows the first tile and length for every expert.
// Append two compact job lists after the largest possible padded schedule.
// A job encodes (first tile << 3) | number of tiles. The original slot
// array stays intact for gather, relu_pack and the final scatter.
__host__ __device__ inline int bound(int count) { return (count+experts*15)/16; }
__host__ __device__ inline int offset(int count, int width) {
    return 1+16*bound(count)+(width == 4 ? 1+bound(count) : 0);
}

template<int Width>
__device__ __forceinline__ void emit_jobs(int* jobs, int first, int tiles, int e) {
    const int size = tiles/Width + __popc(unsigned(tiles%Width));
    int out = exclusive_count(size);
    if (e == experts-1) jobs[0] = out+size;
    while (tiles) {
        const int n = tiles >= Width ? Width : tiles >= 2 ? 2 : 1;
        jobs[++out] = (first<<3) | n;
        first += n;
        tiles -= n;
    }
}

#include "reuse_schedule.inc"

template<int Type, int Cols, int N, int Unroll>
__device__ __forceinline__ void dot(const int* groups, const uint8_t* const* routes,
                                  const int8_t* x, const half* scales, float* y, int first) {
#if defined(__gfx1201__)
    static_assert(Type==16 || Type==17 || (Type==18 && Cols==hidden));
    constexpr int rows = Cols == latent ? hidden : latent;
    constexpr int stride = Cols/256*expert_block<Type>, width = Type==17 ? 16 : 32;
    const int lane = threadIdx.x, upper = lane/16;
    const int row = blockIdx.x*16 + lane%16;
    const int* slots = groups+1+first*16;
    const uint8_t* p = routes[slots[0]] + row*stride;
    x += first*Cols*16 + lane*8;
    scales += first*(Cols/2) + upper*8;
    float sum[N][8] = {};
    #pragma unroll 1
    for (int b = 0; b < Cols; b += 256, p += expert_block<Type>) {
        #pragma unroll Unroll
        for (int k = 0; k < 256; k += width) {
            WmmaDots dots[N]{};
            float d, minus = 0;
            #pragma unroll
            for (int j = 0; j < width; j += 16) {
                uint32_t a, c;
                unpack_expert<Type,true>(p,(k+j)/8+upper,a,c,d,minus);
                const WmmaBytes weight{int(a),int(c)};
                #pragma unroll
                for (int g = 0; g < N; ++g) {
                    WmmaBytes act;
                    __builtin_memcpy(&act,x+(g*Cols+b+k+j)*16,8);
                    dots[g] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true,act,true,weight,dots[g],false);
                }
            }
            #pragma unroll
            for (int g = 0; g < N; ++g)
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float f = __half2float(scales[g*(Cols/2)+(b+k)/32*16+t]);
                    sum[g][t] += f * (d * dots[g][t]);
                }
        }
    }
    #pragma unroll
    for (int g = 0; g < N; ++g)
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int slot = slots[g*16+t+upper*8];
            if (slot >= 0) y[slot*rows+row] = sum[g][t];
        }
#endif
}

template<int Type, int Cols, int Width, int U>
__global__ void shared_dot(const int* groups, const uint8_t* const* routes,
                           const int8_t* x, const half* scales, float* y, const int* jobs) {
    if (blockIdx.y >= jobs[0]) return;
    const int job = jobs[1+blockIdx.y], first = job>>3, n = job&7;
    if constexpr (Width==4) {
        if (n==4) return dot<Type,Cols,4,U>(groups,routes,x,scales,y,first);
    }
    if (n==2) return dot<Type,Cols,2,U>(groups,routes,x,scales,y,first);
    dot<Type,Cols,1,4>(groups,routes,x,scales,y,first);
}

template<int Type, int Cols>
void launch(int id, const Projections& mv, float* dst, int count,
            const uint8_t* const* routes, const int* groups) {
    constexpr int rows = Cols == latent ? hidden : latent;
    auto& w = iq_trial::scratch;
    if (!id) {
        iq_trial::full_dot<Type,Cols,true><<<dim3(rows/16,bound(count)),32,0,mv.stream>>>(
            groups,routes,w.packed,w.ds,dst);
        return;
    }
    auto run = [&]<int Width, int U>() {
        const int jobs = Width == 2 ? (count+experts*31)/32 : bound(count);
        shared_dot<Type,Cols,Width,U><<<dim3(rows/16,jobs),32,0,mv.stream>>>(
            groups,routes,iq_trial::scratch.packed,iq_trial::scratch.ds,dst,groups+offset(count,Width));
    };
    switch (id) {
    case 1: run.template operator()<2,1>(); break;
    case 2: run.template operator()<2,2>(); break;
    case 3: run.template operator()<2,4>(); break;
    case 4: run.template operator()<4,1>(); break;
    case 5: run.template operator()<4,2>(); break;
    case 6: run.template operator()<4,4>(); break;
    default: throw std::runtime_error("invalid reuse variant");
    }
}
} // namespace nemo::reuse
