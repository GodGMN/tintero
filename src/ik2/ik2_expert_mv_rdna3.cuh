// Recompute a projection when the wave sum loses twelve bits relative to a partial dot.
template <bool Padded>
__device__ __noinline__ float rdna3_iq4nl_precise_dot(const uint8_t* row, const float* x, int K) {
    const int lane = threadIdx.x & 31;
    double dot = 0;
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* block = row + b * 18;
        const int nibble = (block[2 + (lane & 15)] >> (lane < 16 ? 0 : 4)) & 15;
        const float w = h2f(*(const uint16_t*)block) * d_iq4nl[nibble];
        dot += (double)w * x[b * (Padded ? 36 : 32) + lane];
    }
    for (int d = 16; d; d /= 2) dot += __shfl_xor(dot, d, 32);
    return (float)dot;
}

template <bool Padded>
__device__ __forceinline__ float rdna3_iq4nl_gate_sum(float local, const uint8_t* row, const float* x, int K) {
    const float sum = wsum(local);
    if (__any(fabsf(local) > 4096.f * fabsf(sum))) return rdna3_iq4nl_precise_dot<Padded>(row, x, K);
    return sum;
}

// A wave decodes eight GGUF blocks per step and reuses the weights across picks of the same expert.
// GuOnly (single pick only) writes the pre-activation gate and up sums (gu [slot][2 N], F32) instead of
// their activation: an expert adapter's delta goes between them and the SwiGLU.
template <bool Gate, int Type, int Rows, int Waves, int FixedK, int Members, bool GuOnly = false>
__device__ __forceinline__ void rdna3_expert_picks(int slot, const uint8_t* const* blobs, size_t offset, const int* tokens,
                                const float* x, const uint16_t* h, int runtime_k, int N, const float* gates,
                                const float* ups, float gate_cap, float up_cap, uint16_t* hidden, float* output) {
    const int K = FixedK ? FixedK : runtime_k;
    const int lane = threadIdx.x & 31, word = lane & 3;
    const int first = (blockIdx.x * Waves + threadIdx.x / 32) * Rows;
    if (first >= N || !blobs[slot]) return;
    constexpr int bytes = Type == kIQ4_NL ? 18 : 34;
    const size_t stride = (size_t)(K / 32) * bytes;
    const uint8_t* weights = blobs[slot] + (Gate ? 0 : offset) + first * stride;
    size_t input[Members];
#pragma unroll
    for (int j = 0; j < Members; ++j) input[j] = (size_t)(Gate ? tokens[slot + j] : slot + j) * K;
    float sums[Members][Rows][Gate ? 2 : 1] = {};
#if defined(__gfx1201__)
    // A wave covers eight blocks per step. Expose all nine gate/up steps
    // and the shorter down projection, including its partial final step.
    constexpr int unroll = Type == kIQ4_NL && Members == 1 && Waves == 2 &&
                           Rows == (Gate ? 1 : 2) && FixedK == (Gate ? 2304 : 1152) ? 9 : 2;
#pragma unroll unroll
#else
#pragma unroll 2
#endif
    for (int b = lane / 4; b < K / 32; b += 8) {
        float4 lo[Members], hi[Members];
#pragma unroll
        for (int j = 0; j < Members; ++j) {
            const size_t k = input[j] + b * 32 + 4 * word;
            if constexpr (Gate) {
                lo[j] = *(const float4*)(x + k);
                hi[j] = *(const float4*)(x + k + 16);
            } else {
                const uint2 left = *(const uint2*)(h + k), right = *(const uint2*)(h + k + 16);
                const float2 a = u32_to_f2(left.x), b2 = u32_to_f2(left.y);
                const float2 c = u32_to_f2(right.x), d = u32_to_f2(right.y);
                lo[j] = make_float4(a.x, a.y, b2.x, b2.y);
                hi[j] = make_float4(c.x, c.y, d.x, d.y);
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int m = 0; m < (Gate ? 2 : 1); ++m) {
                const uint8_t* block = weights + r * stride + b * bytes + m * offset;
                uint32_t low, high;
                __builtin_memcpy(&low, block + 2 + word * 4, sizeof(low));
                if constexpr (Type == kIQ4_NL) {
                    high = iq4nl_lut4(low, true);
                    low = iq4nl_lut4(low, false);
                } else {
                    __builtin_memcpy(&high, block + 18 + word * 4, sizeof(high));
                }
#pragma unroll
                for (int j = 0; j < Members; ++j) {
                    const float dot = dot_u32_f4(low, lo[j]) + dot_u32_f4(high, hi[j]);
                    sums[j][r][m] += h2f(*(const uint16_t*)block) * dot;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Members; ++j) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if constexpr (Gate) {
                float a, b;
                if constexpr (Type == kIQ4_NL) {
                    a = rdna3_iq4nl_gate_sum<false>(sums[j][r][0], weights + r * stride, x + input[j], K);
                    b = rdna3_iq4nl_gate_sum<false>(sums[j][r][1], weights + r * stride + offset, x + input[j], K);
                } else {
                    a = wsum(sums[j][r][0]);
                    b = wsum(sums[j][r][1]);
                }
                if (lane == 0) {
                    if constexpr (GuOnly) {   // the raw sums: gate first, up after it (swiglu_cap_f32's layout)
                        static_assert(Members == 1, "GuOnly keeps one pick per wave");
                        output[(size_t)(slot + j) * 2 * N + first + r] = a;
                        output[(size_t)(slot + j) * 2 * N + N + first + r] = b;
                    } else {
                        const float g = a * (gates ? gates[slot + j] : 1.f), u = b * (ups ? ups[slot + j] : 1.f);
                        hidden[(size_t)(slot + j) * N + first + r] =
                            f2h(gate_cap * tanhf(g / gate_cap) * (1.f / (1.f + expf(-g))) * up_cap * tanhf(u / up_cap));
                    }
                }
            } else {
                const float a = wsum(sums[j][r][0]);
                if (lane == 0) output[(size_t)(slot + j) * N + first + r] = a;
            }
        }
    }
}

template <bool Gate, int Type, int Rows, int Waves, int FixedK, bool GuOnly = false>
__global__ void rdna3_expert_token(const uint8_t* const* blobs, size_t offset, const int* tokens,
                                const float* x, const uint16_t* h, int runtime_k, int N, const float* gates,
                                const float* ups, float gate_cap, float up_cap, uint16_t* hidden, float* output) {
    rdna3_expert_picks<Gate, Type, Rows, Waves, FixedK, 1, GuOnly>(blockIdx.y, blobs, offset, tokens, x, h, runtime_k, N,
                                                                 gates, ups, gate_cap, up_cap, hidden, output);
}

template <bool Gate, int Type, int Rows, int Waves, int FixedK, bool GuOnly = false>
void launch_rdna3_expert(const uint8_t* const* blobs, int slots, size_t offset, const int* tokens,
                         const float* x, const uint16_t* h, int K, int N, const float* gates, const float* ups,
                         float gate_cap, float up_cap, uint16_t* hidden, float* output, cudaStream_t stream) {
    constexpr int rows_per_block = Waves * Rows;
    rdna3_expert_token<Gate, Type, Rows, Waves, FixedK, GuOnly><<<dim3((N + rows_per_block - 1) / rows_per_block, slots), Waves * 32, 0, stream>>>(
        blobs, offset, tokens, x, h, K, N, gates, ups, gate_cap, up_cap, hidden, output);
}

constexpr int kVerifyGroup = 4;

// A descriptor names a contiguous run in the expert-sorted pick array.
template <bool Gate, int Type>
__global__ void rdna3_expert_group(const int* groups, const uint8_t* const* blobs, size_t offset, const int* tokens,
                                  const float* x, const uint16_t* h, const float* sg, const float* su,
                                  float gcap, float ucap, uint16_t* hidden, float* output) {
    const int desc = groups[blockIdx.y];
    if (desc < 0) return;
    // With multiple picks per wave, a second gate row can change the rounded SwiGLU result on gfx1100.
    constexpr int rows = Gate ? 1 : 4;
    constexpr int K = Gate ? 2304 : 1152, N = Gate ? 1152 : 2304;
    auto project = [&]<int Members>() {
        rdna3_expert_picks<Gate, Type, rows, 4, K, Members>(desc / kVerifyGroup, blobs, offset, tokens, x, h, K, N,
                                                           sg, su, gcap, ucap, hidden, output);
    };
    switch (desc % kVerifyGroup) {
        case 0: project.template operator()<1>(); break;
        case 1: project.template operator()<2>(); break;
        case 2: project.template operator()<3>(); break;
        case 3: project.template operator()<4>(); break;
    }
}

template <int Type>
void launch_verify_groups(int G, const int* groups, const uint8_t* const* blobs, const int* tokens,
                          size_t up, size_t down, const float* x, const float* sg, const float* su,
                          float gcap, float ucap, uint16_t* h, float* y, cudaStream_t stream) {
    rdna3_expert_group<true, Type><<<dim3(1152 / 4, G), 128, 0, stream>>>(
        groups, blobs, up, tokens, x, nullptr, sg, su, gcap, ucap, h, nullptr);
    rdna3_expert_group<false, Type><<<dim3(2304 / 16, G), 128, 0, stream>>>(
        groups, blobs, down, nullptr, nullptr, h, nullptr, nullptr, 0, 0, nullptr, y);
}

template <bool Gate, int Type, bool GuOnly = false>
void dispatch_rdna3_expert(const uint8_t* const* blobs, int slots, size_t offset, const int* tokens,
                           const float* x, const uint16_t* h, int K, int N, const float* gates, const float* ups,
                           float gate_cap, float up_cap, uint16_t* hidden, float* output, cudaStream_t stream) {
    constexpr int width = Gate ? 2304 : 1152;
    constexpr int rows = Type == kIQ4_NL ? (Gate ? 2 : 4) : (Gate ? 1 : 2);
    constexpr int waves = Type == kIQ4_NL ? 2 : 4;
    if constexpr (Type == kIQ4_NL && !GuOnly) {
        if (slots == 8 && K == width && N == (Gate ? 1152 : 2304) && is_gfx1201()) {
            launch_rdna3_expert<Gate, Type, Gate ? 1 : 2, 2, width>(blobs, slots, offset, tokens, x, h, K, N, gates,
                                                                    ups, gate_cap, up_cap, hidden, output, stream);
            return;
        }
    }
    if (K == width && N % rows == 0)
        launch_rdna3_expert<Gate, Type, rows, waves, width, GuOnly>(blobs, slots, offset, tokens, x, h, K, N, gates, ups,
                                                                  gate_cap, up_cap, hidden, output, stream);
    else
        launch_rdna3_expert<Gate, Type, 2, 4, 0, GuOnly>(blobs, slots, offset, tokens, x, h, K, N, gates, ups,
                                                        gate_cap, up_cap, hidden, output, stream);
}

bool rdna3_token_mv_enabled(int type) {
    static const bool iq4 = getenv("IK2_IQ4_MV") && atoi(getenv("IK2_IQ4_MV"));
    static const bool q8 = getenv("IK2_Q8_MV") && atoi(getenv("IK2_Q8_MV"));
    return (type == kIQ4_NL && iq4) || (type == kQ8_0 && q8);
}

template <bool Gate, bool GuOnly = false>
bool try_rdna3_expert(int type, const uint8_t* const* blobs, int slots, size_t offset, const int* tokens,
                      const float* x, const uint16_t* h, int K, int N, const float* gates, const float* ups,
                      float gate_cap, float up_cap, uint16_t* hidden, float* output, cudaStream_t stream) {
    if (K % 32 || N % 2 || (Gate ? ((uintptr_t)x & 15) : ((uintptr_t)h & 7))) return false;
    if (!rdna3_token_mv_enabled(type)) return false;
    if (type == kIQ4_NL)
        dispatch_rdna3_expert<Gate, kIQ4_NL, GuOnly>(blobs, slots, offset, tokens, x, h, K, N, gates, ups,
                                                     gate_cap, up_cap, hidden, output, stream);
    else if (type == kQ8_0 && !(Gate && K == 32))
        dispatch_rdna3_expert<Gate, kQ8_0, GuOnly>(blobs, slots, offset, tokens, x, h, K, N, gates, ups,
                                                   gate_cap, up_cap, hidden, output, stream);
    else return false;
    check(Gate ? "rdna3_expert_gate_up" : "rdna3_expert_down");
    return true;
}
