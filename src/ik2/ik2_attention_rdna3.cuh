// One wave streams tiles of 16 keys against a KV head’s queries. Decode packs heads, prefill packs tokens.
// WMMA computes QK and PV. The softmax statistics, relative bias and partial outputs are FP32.
using AttnHalf2 = _Float16 __attribute__((ext_vector_type(2)));
using AttnHalf16 = _Float16 __attribute__((ext_vector_type(16)));
using AttnFloat8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t fp4_half_bits(unsigned code) {
    const unsigned m = code & 7;
    const unsigned bits = m > 1 ? 0x3800u + (m << 9) : m * 0x3800u;
    return (uint16_t)(bits | ((code & 8) << 12));
}

template <class KV>
__device__ __forceinline__ AttnHalf16 cache_fragment(const KV* ptr) {
    AttnHalf16 out;
    if constexpr (sizeof(KV) == 2) {
        __builtin_memcpy(&out, ptr, sizeof(out));
    } else {
        using BytePairs = uint16_t __attribute__((ext_vector_type(8)));
        using HalfPairs = uint32_t __attribute__((ext_vector_type(8)));
        BytePairs bytes;
        HalfPairs halves;
        __builtin_memcpy(&bytes, ptr, sizeof(bytes));
#if defined(__gfx1201__)
        // Convert both pairs from each dword without extracting individual bytes.
        // Finite E4M3 values are exact in FP16. NaNs stay NaNs inside WMMA.
        using Words = uint32_t __attribute__((ext_vector_type(4)));
        const Words words = __builtin_bit_cast(Words, bytes);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(words[i], false);
            const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(words[i], true);
            halves[2 * i] = __builtin_bit_cast(uint32_t, __builtin_convertvector(lo, AttnHalf2));
            halves[2 * i + 1] = __builtin_bit_cast(uint32_t, __builtin_convertvector(hi, AttnHalf2));
        }
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) halves[i] = e4m3fnx2_to_h2_u32(bytes[i]);
#endif
        out = __builtin_bit_cast(AttnHalf16, halves);
    }
    return out;
}

template <bool Prefill, bool Block = false, int Waves = 1, bool StageKV = (Waves > 1), bool Paged = false, bool Packed = false, bool Sparse = false, class KV>
__global__ void rdna3_attn_part(const uint16_t* q, const float* r, const KV* kc, const KV* vc, int ring,
                               int H, int Hkv, const int* pos, int qpos, float qscale, const float* proj,
                               int dr, int extent, int window, float* scratch, int Tq, int q_ld, const float* bias, int r_ld = 0, const int* selected = nullptr, bool packed_pages = false,
                               int slab_shift = 0, uint8_t* const* k_slabs = nullptr, uint8_t* const* v_slabs = nullptr) {
    static_assert(Waves == 1 || Prefill || Block);
    const int lane = threadIdx.x & 31, l = lane & 15, hi = lane >> 4;
    // gfx1201 can read the interleaved K rows directly from LDS. Keep QK and
    // softmax in the original order, but consume PV in native accumulator order.
#if defined(__gfx1201__)
    constexpr bool native = true;
    const int key_row = 2 * (l & 7) + (l >> 3);
#else
    constexpr bool native = false;
    const int key_row = l;
#endif
    // A row of K spans 256 bytes. XOR its low row bits into the fragment
    // index to spread simultaneous reads across LDS banks. Apply the same
    // permutation to the transposed V stores within each 16-feature group.
    const auto lds_index = [](int row, int col) { return native ? col ^ (row & 7) : col; };
    const auto output_row = [&](int i) { return native ? 8 * hi + i : 2 * i + hi; };
    const int wave = threadIdx.x >> 5;
    const int split = blockIdx.y, splits = gridDim.y, tile = (blockIdx.z * Waves + wave) * 16;
    const int group = H / Hkv, kv_head = Prefill ? blockIdx.x / group : blockIdx.x;
    // In a verification block a column is a (token, head) pair sharing this KV head.
    const int queries = Prefill ? max(0, min(16, Tq - tile)) : Block ? max(0, min(16, Tq * group - tile)) : group;
    const auto token = [&](int col) { return Prefill ? tile + col : Block ? (tile + col) / group : 0; };
    const auto head = [&](int col) { return Prefill ? (int)blockIdx.x : kv_head * group + (Block ? (tile + col) % group : col); };
    const int query_l = token(l), head_l = head(l);
    const int pos0 = pos ? *pos : qpos;
    const int end = pos0 + (Block ? Tq : (Waves > 1 ? min(Tq, (int)(blockIdx.z + 1) * Waves * 16) : token(queries - 1) + 1));
    const int start = max(0, pos0 + (Block ? 0 : (Waves > 1 ? (int)blockIdx.z * Waves * 16 : token(0))) + 1 - window);
    const size_t query_row = (size_t)query_l * H + head_l;
    const auto row_offset = [&](int token) -> size_t {
        if constexpr (Packed)
            if (packed_pages) return kv_page_head(token, kv_head, Hkv) * 128;
        return ((size_t)(ring ? token % ring : token) * Hkv + kv_head) * 128;
    };
    // CIRU hip_attn_decode.hip and hip_attn_prefill.hip (Copyright 2026 Ciru,
    // Apache-2.0) keep query fragments in registers across streamed key tiles.
    // With staged FP8, keep the query across key tiles even for one decode wave.
    constexpr bool staged_fp8 = native && StageKV && sizeof(KV) == 1 && !Packed && !Paged;
    constexpr bool register_q = Waves > 1 || Packed || staged_fp8;
    __shared__ AttnHalf16 query[register_q ? 1 : 16][8];
    alignas(16) __shared__ float rel_q[Prefill ? 1 : Waves][Prefill ? 1 : 16][Prefill ? 1 : 32];
    __shared__ _Float16 values[StageKV ? 1 : 16][136];
    __shared__ AttnHalf16 keys[StageKV ? 16 : 1][8];
    __shared__ AttnHalf16 columns[StageKV ? 128 : 1];
    __shared__ AttnHalf2 fp4_lut[Packed ? 256 : 1];
    if constexpr (Packed) {
        for (int c = threadIdx.x; c < 256; c += Waves * 32) {
            const uint32_t pair_bits = (uint32_t)fp4_half_bits(c & 15) | ((uint32_t)fp4_half_bits(c >> 4) << 16);
            fp4_lut[c] = __builtin_bit_cast(AttnHalf2, pair_bits);
        }
    }
    AttnHalf16 query_reg[register_q ? 8 : 1];
#pragma unroll
    for (int d = register_q ? 0 : hi; d < 8; d += register_q ? 1 : 2) {
        AttnHalf16 fragment = {};
        if (l < queries)
            __builtin_memcpy(&fragment, q + (size_t)query_l * q_ld + head_l * 128 + d * 16, sizeof(fragment));
        if constexpr (!register_q) query[l][d] = fragment;
        else query_reg[d] = fragment;
    }
    if constexpr (!Prefill) {
        if (r && dr > 0 && dr <= 32) {
            for (int j = hi; j < dr; j += 2)
                rel_q[wave][l][j] = (l < queries) ? r[(size_t)query_l * r_ld + head_l * dr + j] : 0.0f;
        }
    }
    if constexpr (Waves == 1 || Packed) __syncthreads();
    auto fragment = [&](const KV* cache, size_t offset) {
        if constexpr (Packed) {
            const auto& block = reinterpret_cast<const Fp4KvBlock*>(cache)[offset / 32];
            const _Float16 s = __builtin_bit_cast(_Float16, block.scale);
            const AttnHalf2 sv = {s, s};
            uint32_t w0, w1;
            const uint8_t* p = block.pairs + ((offset & 16) >> 1);
            __builtin_memcpy(&w0, p, 4);
            __builtin_memcpy(&w1, p + 4, 4);
            AttnHalf2 out2[8];
            out2[0] = fp4_lut[w0 & 0xffu] * sv;
            out2[1] = fp4_lut[(w0 >> 8) & 0xffu] * sv;
            out2[2] = fp4_lut[(w0 >> 16) & 0xffu] * sv;
            out2[3] = fp4_lut[w0 >> 24] * sv;
            out2[4] = fp4_lut[w1 & 0xffu] * sv;
            out2[5] = fp4_lut[(w1 >> 8) & 0xffu] * sv;
            out2[6] = fp4_lut[(w1 >> 16) & 0xffu] * sv;
            out2[7] = fp4_lut[w1 >> 24] * sv;
            AttnHalf16 result;
            __builtin_memcpy(&result, out2, sizeof(result));
            return result;
        } else return cache_fragment(cache + offset);
    };
    float m = -INFINITY, sum = 0;
    AttnFloat8 out[8] = {};
    static_assert(!Sparse || (!Prefill && !Paged && StageKV));
    const int span = Sparse ? kSparsePages * kSparsePageSize : end;
    for (int offset = (Paged ? start / 16 * 16 : start) + 16 * split; offset < span; offset += 16 * splits) {
        int key = offset;
        if constexpr (Sparse) {
            key = selected[kv_head * kSparsePages + offset / kSparsePageSize] * kSparsePageSize + offset % kSparsePageSize;
            if (key >= end) continue;
        }
        const KV* kc_tile = kc;
        const KV* vc_tile = vc;
        int tile_key = key;
        if constexpr (sizeof(KV) == 1) {
            if (slab_shift > 0) {
                const int slab = key >> slab_shift;
                kc_tile = k_slabs[slab];
                vc_tile = v_slabs[slab];
                tile_key = key & ((1 << slab_shift) - 1);
            }
        }
        const int base_slot = (ring && !slab_shift) ? (tile_key % ring) : tile_key;
        auto tile_row_offset = [&](int dt) -> size_t {
            if constexpr (Packed)
                if (packed_pages) return kv_page_head(tile_key + dt, kv_head, Hkv) * 128;
            int s = base_slot + dt;
            if (ring && s >= ring) s -= ring;
            return ((size_t)s * Hkv + kv_head) * 128;
        };
        const int key_l = key + l;
        const size_t off = tile_row_offset(l);
        const size_t page = Paged ? kv_page_base(tile_key, kv_head, Hkv) : 0;
        AttnFloat8 dot = {};
        if constexpr (StageKV) {
            // Consecutive work-items load consecutive 16-feature fragments. All query waves share
            // these keys and the transposed values, including the final partial tile.
            for (int f = threadIdx.x; f < 128; f += Waves * 32) {
                const int t = f >> 3, d = f & 7, kp = key + t;
                const size_t src = Paged ? page + t * 128 + d * 16 :
                    tile_row_offset(t) + d * 16;
                AttnHalf16 k = {};
                if (kp < end) k = fragment(kc_tile, src);
                keys[t][lds_index(t, d)] = k;
                if constexpr (Paged) {
                    AttnHalf16 v = fragment(vc_tile, page + f * 16);
                    if (key + 16 > end) {
#pragma unroll
                        for (int i = 0; i < 16; ++i) if (key + i >= end) v[i] = 0;
                    }
                    columns[f] = v;
                } else {
                    AttnHalf16 v = {};
                    if (kp < end) v = fragment(vc_tile, src);
                    // Swap the two eight-token halves for alternating groups of
                    // four fragments so their transposed stores hit different LDS banks.
                    const int slot = staged_fp8 ? t ^ ((d & 4) << 1) : t;
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        reinterpret_cast<_Float16*>(columns)[(d * 16 + lds_index(d, i)) * 16 + slot] = v[i];
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            if constexpr (!StageKV) {
                AttnHalf16 k = {};
                if (key_l < end) k = fragment(kc_tile, (Paged ? page + l * 128 : off) + d * 16);
                dot = ik2::wmma_f16(k, register_q ? query_reg[d] : query[l][d], dot);
            } else {
                const AttnHalf16 k = keys[key_row][lds_index(key_row, d)];
                dot = ik2::wmma_f16<native>(k, register_q ? query_reg[d] : query[l][d], dot);
            }
        }
        if constexpr (!StageKV && !Paged) {
#pragma unroll
            for (int d = hi; d < 8; d += 2) {
                AttnHalf16 v = {};
                if (key_l < end) v = fragment(vc_tile, off + d * 16);
                __builtin_memcpy(&values[l][d * 16], &v, sizeof(v));
            }
            __syncthreads();
        }
        float new_max = m;
        // A whole tile before the relative extent and inside the window needs only the scaled QK score.
        const int first_query = pos0 + token(0), last_query = pos0 + token(max(0, queries - 1));
        if (key + 15 <= first_query - extent && last_query - key < window) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot[i] *= qscale;
                new_max = fmaxf(new_max, dot[i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int distance = pos0 + query_l - (key + 2 * i + hi);
                float v = -INFINITY;
                if (l < queries && distance >= 0 && distance < window) {
                    v = dot[i] * qscale;
                    if (distance < extent) {
                        if constexpr (Prefill) v += bias[query_row * extent + distance];
                        else if (r && dr > 0 && dr <= 32 && (dr & 3) == 0 && (((uintptr_t)proj & 15) == 0)) {
                            const float4* rp = (const float4*)rel_q[wave][l];
                            const float4* pp = (const float4*)(proj + distance * dr);
                            for (int j = 0; j < dr / 4; ++j) {
                                const float4 rv = rp[j], pv = pp[j];
                                v = fmaf(rv.x, pv.x, fmaf(rv.y, pv.y, fmaf(rv.z, pv.z, fmaf(rv.w, pv.w, v))));
                            }
                        } else for (int j = 0; j < dr; ++j) v += r[(size_t)query_l * r_ld + head_l * dr + j] * proj[distance * dr + j];
                    }
                }
                dot[i] = v;
                new_max = fmaxf(new_max, v);
            }
        }
        new_max = fmaxf(new_max, __shfl_xor(new_max, 16, 32));
        if (__any(new_max != m)) {
            const float rescale = m == -INFINITY ? 0.f : expf(m - new_max);
            sum *= rescale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float factor = __shfl(rescale, output_row(i), 32);
#pragma unroll
                for (int d = 0; d < 8; ++d) out[d][i] *= factor;
            }
        }
        m = new_max;
        AttnHalf16 prob;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = dot[i] == -INFINITY ? 0.f : expf(dot[i] - m);
            sum += v;
            const float peer = __shfl_xor(v, 16, 32);
            prob[2 * i] = (_Float16)(hi ? peer : v);
            prob[2 * i + 1] = (_Float16)(hi ? v : peer);
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            AttnHalf16 value;
            if constexpr (Paged && !StageKV) {
                value = fragment(vc_tile, page + (16 * d + l) * 16);
                if (key + 16 > end) {
#pragma unroll
                    for (int t = 0; t < 16; ++t) if (key + t >= end) value[t] = 0;
                }
            } else if constexpr (!StageKV) {
#pragma unroll
                for (int t = 0; t < 16; ++t) value[t] = values[t][16 * d + l];
            } else {
                value = columns[16 * d + (Paged ? l : lds_index(d, l))];
                if constexpr (staged_fp8) {
                    if (d & 4) value = __builtin_shufflevector(value, value, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
                }
            }
            out[d] = ik2::wmma_f16<native>(prob, value, out[d]);
        }
        if constexpr (!Paged || StageKV) __syncthreads();
    }
    sum += __shfl_xor(sum, 16, 32);
    if (lane < queries) {
        float* part = scratch + (query_row * splits + split) * 130;
        part[0] = m;
        part[1] = sum;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int dest = output_row(i);
        if (dest < queries) {
            const size_t row = (size_t)token(dest) * H + head(dest);
            float* part = scratch + (row * splits + split) * 130;
#pragma unroll
            for (int d = 0; d < 8; ++d) part[2 + 16 * d + l] = out[d][i];
        }
    }
}

template <bool Packed, class KV>
__device__ __forceinline__ auto subwave_fragment(const KV* cache, size_t offset) {
    if constexpr (Packed) {
        // Keep the FP32 product for scalar attention. WMMA rounds fragments to FP16.
        using Float16 = float __attribute__((ext_vector_type(16)));
        const auto& block = reinterpret_cast<const Fp4KvBlock*>(cache)[offset / 32];
        const float scale = h2f(block.scale);
        Float16 out;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned pair = block.pairs[(offset % 32) / 2 + j];
            out[2*j] = fp4_value(pair & 15) * scale;
            out[2*j+1] = fp4_value(pair >> 4) * scale;
        }
        return out;
    } else return cache_fragment(cache + offset);
}

// Sixteen independent online softmax reductions per workgroup. Eight adjacent lanes cover a 128-wide
// head for one key. Each lane reads 16 consecutive KV elements without rounding the FP32 query.
template <class KV, bool Paged = false, bool Sequences = false, bool Packed = false>
__global__ void rdna3_decode_split(const float* q, const float* r, const KV* kc, const KV* vc, int ring,
                                   int H, int Hkv, const int* position, float scale, const float* proj,
                                   int dr, int extent, int window, float* scratch, const int* slots = nullptr,
                                   size_t stride = 0, int ld = 0,
                                   int slab_shift = 0, uint8_t* const* k_slabs = nullptr, uint8_t* const* v_slabs = nullptr) {
    if constexpr (Sequences) {
        const int t = blockIdx.z;
        q += size_t(t) * ld;
        r += size_t(t) * ld;
        sequence_slot(kc, vc, k_slabs, v_slabs, slab_shift, slots[t] * stride);
        position += t;
        scratch += (size_t)t * H * gridDim.y * 130;
    }
    constexpr int lanes = 8, streams = 128 / lanes;
    const int h = blockIdx.x, split = blockIdx.y, splits = gridDim.y, tid = threadIdx.x;
    const int stream = tid / lanes, channel = (tid % lanes) * 16;
    const int pos = *position, first = max(0, pos + 1 - window);
    const int span = (pos + 1 - first + splits - 1) / splits;
    const int start = first + split * span, end = min(pos + 1, start + span);
    const int kvh = h / (H / Hkv);
    float query[16], output[16] = {};
    __builtin_memcpy(query, q + h * 128 + channel, sizeof(query));
    float maximum = -INFINITY, sum = 0;
    for (int key = start + stream; key < end; key += streams) {
        int slot = ring ? key % ring : key;
        const KV* kbase = kc;
        const KV* vbase = vc;
        if constexpr (sizeof(KV) == 1) {
            if (slab_shift > 0) {
                const int slab = slot >> slab_shift;
                kbase = k_slabs[slab];
                vbase = v_slabs[slab];
                slot &= (1 << slab_shift) - 1;
            }
        }
        const size_t page = Paged ? kv_page_base(slot, kvh, Hkv) : 0;
        const size_t off = (Paged ? page + (slot % 16) * 128 : ((size_t)slot * Hkv + kvh) * 128) + channel;
        const auto keys = subwave_fragment<Packed>(kbase, off);
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) dot += (float)keys[i] * query[i];
#pragma unroll
        for (int step = lanes / 2; step; step /= 2) dot += __shfl_xor(dot, step, lanes);
        float score = dot * scale;
        if (pos - key < extent) {
            const float* bias = proj + (size_t)(pos - key) * dr;
            float b = 0;
            for (int j = tid % lanes; j < dr; j += lanes) b += r[h * dr + j] * bias[j];
#pragma unroll
            for (int step = lanes / 2; step; step /= 2) b += __shfl_xor(b, step, lanes);
            score += b;
        }
        if constexpr (sizeof(KV) == 1) {
            // At magnitude 16 the FP32 score spacing reaches 2^-19. Refine these scores before softmax.
            if (fabsf(score) >= 16.f) {
                double precise = 0;
#pragma unroll
                for (int i = 0; i < 16; ++i) precise += (double)keys[i] * query[i];
                precise *= scale;
                if (pos - key < extent) {
                    const float* bias = proj + (size_t)(pos - key) * dr;
                    for (int j = tid % lanes; j < dr; j += lanes)
                        precise += (double)r[h * dr + j] * bias[j];
                }
#pragma unroll
                for (int step = lanes / 2; step; step /= 2) precise += __shfl_xor(precise, step, lanes);
                score = (float)precise;
            }
        }
        const float next = fmaxf(maximum, score);
        const float beta = expf(score - next), alpha = expf(maximum - next);
        sum = sum * alpha + beta;
        maximum = next;
        decltype(subwave_fragment<Packed>(vbase, off)) values;
        if constexpr (Paged && !Packed) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                values[i] = __builtin_bit_cast(_Float16, e4m3fn_to_f16(vbase[page + (channel + i) * 16 + slot % 16]));
        } else values = subwave_fragment<Packed>(vbase, off);
#pragma unroll
        for (int i = 0; i < 16; ++i) output[i] = output[i] * alpha + (float)values[i] * beta;
    }
    __shared__ float maxes[streams], sums[streams], outputs[streams][128], factors[streams];
    if (tid % lanes == 0) {
        maxes[stream] = maximum;
        sums[stream] = sum;
    }
    __builtin_memcpy(&outputs[stream][channel], output, sizeof(output));
    __syncthreads();
    float* part = scratch + ((size_t)h * splits + split) * 130;
    if (tid < streams) {
        float m = maxes[tid];
#pragma unroll
        for (int step = streams / 2; step; step /= 2) m = fmaxf(m, __shfl_xor(m, step, streams));
        const float f = maxes[tid] == -INFINITY ? 0.f : expf(maxes[tid] - m);
        factors[tid] = f;
        float total = sums[tid] * f;
#pragma unroll
        for (int step = streams / 2; step; step /= 2) total += __shfl_xor(total, step, streams);
        if (tid == 0) { part[0] = m; part[1] = total; }
    }
    __syncthreads();
    float value = 0;
#pragma unroll
    for (int i = 0; i < streams; ++i) value += outputs[i][tid] * factors[i];
    part[2 + tid] = value;
}
