// Optional follow-up. Eliminate the intermediate Q8 write and read
// between relu_quantize and gather<4096> in the IQ7 down projection.
#pragma once
namespace nemo {
__global__ void relu_pack(const int* groups, const float* up, int8_t* dst, half* scales) {
    const int group = blockIdx.y;
    if (group >= groups[0]) return;
    const int tid = threadIdx.x, row = tid/8, lane = tid%8;
    const int slot = groups[1+group*16+row];
    const int index = max(0, slot)*hidden + blockIdx.x*32 + lane*4;
    float f[4];
    __builtin_memcpy(f, up+index, sizeof(f));
    float a = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = activation(f[j]);
        a = fmaxf(a, fabsf(f[j]));
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
    uint32_t word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = a == 0 ? 0 : __float2int_rn(f[j] * (127.f / a));
        word |= (uint32_t(q) & 255) << (j*8);
    }
    __shared__ uint32_t out[128];
    out[(lane/2)*32 + 2*row + lane%2] = word;
    if (!lane) scales[group*(hidden/2)+blockIdx.x*16+row] = __float2half(a/127);
    __syncthreads();
    reinterpret_cast<uint32_t*>(dst)[group*(hidden*4)+blockIdx.x*128+tid] = out[tid];
}
} // namespace nemo
