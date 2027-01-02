#include "mtp_worker.hpp"
#include "kernels.cuh"
#include <algorithm>
#include <charconv>
#include <string_view>
#include <cstdlib>

// Standalone HIP draft process. Only the target accepts tokens and updates
// the sampling state. All device allocations live until the process exits.
namespace {
using namespace nemo;
constexpr int batch = mtp_batch;
constexpr int max_drafts = 7;
template <class T> T setting(const char* name, T fallback, T minimum, T maximum) {
    const char* value = std::getenv(name);
    if (!value)
        return fallback;
    T n = 0;
    const auto* end = value + std::string_view(value).size();
    auto result = std::from_chars(value, end, n);
    if (result.ec != std::errc{} || result.ptr != end || !(n >= minimum && n <= maximum))
        throw std::invalid_argument(std::string("invalid ") + name);
    return n;
}

void check_hip(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}
template <class T> T* alloc(size_t n) {
    void* p;
    check_hip(cudaMalloc(&p, n * sizeof(T)));
    return (T*)p;
}
__global__ void normrow(const float* in, float* dst, const float* w, int d, int step) {
    int off = blockIdx.x * step;
    float ss = 0;
    for (int i = threadIdx.x; i < d; i += 256)
        ss += in[off + i] * in[off + i];
    float scale = rsqrtf(sum_block(ss) / d + 1e-5f);
    for (int i = threadIdx.x; i < d; i += 256)
        dst[off + i] = in[off + i] * scale * w[i];
}

// Keep the FP32 FMA order of normrow. Every 256-thread reduction
// normalizes one vector before each wave writes its Q8 blocks.
struct DraftRow {
    float values[width/256];
    float ss = 0;

    __device__ void put(int i, float v) {
        values[i] = v;
        ss = fmaf(v, v, ss);
    }

    __device__ void store(int base, const float* gain, float* dst, int8_t* q, half* scales) const {
        const float r = rsqrtf(sum_block(ss) / width + 1e-5f);
        #pragma unroll
        for (int i = 0; i < width/256; ++i) {
            const int j = threadIdx.x + 256*i;
            const float v = values[i] * r * gain[j];
            if (dst) dst[base+j] = v;
            quantize_value(v, q, scales, base+j);
        }
    }
};

// One block per half of the concatenation. Only the embedding half
// appends to history, including when a rejected suffix is overwritten.
__global__ void join_quant(const uint8_t* emb, const int* ids, const float* states, const float* en,
                           const float* hn, int8_t* q, half* scales, int* history) {
    const int row = blockIdx.x / 2;
    const bool state = blockIdx.x % 2;
    const int token = ids[row];
    if (history && !state && !threadIdx.x) history[row] = token;
    DraftRow input;
    #pragma unroll
    for (int i = 0; i < width/256; ++i) {
        const int j = threadIdx.x + 256*i;
        const auto* p = emb + (size_t(token)*width + j)/32 * 34;
        input.put(i, state ? states[row*width + j] : float(int8_t(p[2+j%32])) * iq::ld_half_aligned2(p));
    }
    input.store(blockIdx.x*width, state ? hn : en, nullptr, q, scales);
}

struct DraftResidual {
    float* add_to = nullptr;
    const float* routed = nullptr;
    const float* shared = nullptr;
    GreedyKey* winner = nullptr;
};

__global__ void norm_quant(const float* x, float* dst, const float* w, int8_t* q, half* scales,
                           DraftResidual skip = {}) {
    const int base = blockIdx.x * width;
    if (skip.winner && !threadIdx.x) *skip.winner = 0;
    DraftRow input;
    #pragma unroll
    for (int i = 0; i < width/256; ++i) {
        const int j = base + threadIdx.x + 256*i;
        if (skip.add_to) skip.add_to[j] += x[j] + 0.f;
        input.put(i, skip.routed ? x[j] + (skip.routed[j] + skip.shared[j]) : x[j]);
    }
    input.store(base, w, dst, q, scales);
}

__global__ void join_tokens(const uint8_t* emb, const int* ids, const float* states, float* dst) {
    int i = blockIdx.x * 256 + threadIdx.x, row = i / width, j = i % width;
    const uint8_t* p = emb + (size_t(ids[row]) * width + j) / 32 * 34;
    dst[2 * row * width + j] = float((int8_t)p[2 + j % 32]) * __half2float(*reinterpret_cast<const half*>(p));
    dst[(2 * row + 1) * width + j] = states[i];
}
__global__ void mat(const float* w, const float* x, float* y) {
    int r = blockIdx.x * 4 + threadIdx.y;
    float z = 0;
    for (int i = threadIdx.x; i < width; i += 32)
        z += w[r * width + i] * x[i];
    z = sum_warp(z);
    if (!threadIdx.x)
        y[r] = z;
}
__global__ void prepare_routes(const int* ids, const uint8_t** ptrs, Weight up, Weight down) {
    int j = threadIdx.x;
    ptrs[j] = up.data + ids[j] * up.stride;
    ptrs[j + selected] = down.data + ids[j] * down.stride;
}
__global__ void add(float* x, const float* y, const float* z) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] += y[i] + (z ? z[i] : 0.f);
}
// Shortlist one row per eight vocabulary entries, then rescore the winners
// with the original Q8 head alongside the recent context.
struct ProxyBlock {
    uint32_t codes[64];
    float scale[32];
};

__global__ void pack_proxy(const uint8_t* output, ProxyBlock* proxy) {
    const int lane = threadIdx.x;
    const auto* p = output + size_t(blockIdx.x*32+lane)*34;
    const auto* q = reinterpret_cast<const int8_t*>(p+2);
    uint32_t a = 0, b = 0;
    float sum = 0, norm = 0;
    for (int i = 0; i < 32; ++i) {
        const int x = q[i];
        // Signed levels -3, -1, 1, 3 with a fitted scale per Q8 block.
        const int code = (x >= 0 ? 2 : 0) + (x >= 48 || (x < 0 && x > -48));
        const int v = 2*code-3;
        sum += x*v;
        norm += v*v;
        (i < 16 ? a : b) |= uint32_t(code) << ((i%4)*8 + (i%16)/4*2);
    }
    auto& block = proxy[blockIdx.x];
    block.codes[2*lane] = a;
    block.codes[2*lane+1] = b;
    block.scale[lane] = iq::ld_half_aligned2(p)*sum/norm;
}

__global__ void shortlist(const ProxyBlock* proxy, const int8_t* x, const half* scales, int* ids,
                          int tiles, const int* recent, int count) {
    if (blockIdx.x >= tiles) {
        const int i = (blockIdx.x-tiles)*256 + threadIdx.y*32 + threadIdx.x;
        if (i < count) ids[tiles+i] = recent[i];
        return;
    }
    const int lane = threadIdx.x, row = blockIdx.x*8 + threadIdx.y;
    float sum = 0;
    #pragma unroll
    for (int k = 0; k < width/32; k += 32) {
        const auto& block = proxy[row*(width/1024) + k/32];
        int dot = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t code = (block.codes[2*lane+i/4] >> (2*(i%4))) & 0x03030303u;
            uint32_t v = (code*2 + 0x7d7d7d7du) ^ 0x80808080u;
            dot = dot4(v, x + (k+lane)*32 + 4*i, dot);
        }
        sum += block.scale[lane] * __half2float(scales[k+lane]) * dot;
    }
    sum = sum_warp(sum);
    __shared__ float score[8];
    if (!lane) score[threadIdx.y] = sum;
    __syncthreads();
    if (!threadIdx.y && !lane) {
        int best = 0;
        for (int i = 1; i < 8; ++i) if (score[i] > score[best]) best = i;
        ids[blockIdx.x] = row+best;
    }
}

// Score the frequent vocabulary prefix and the latest token IDs in one pass.
// Duplicate IDs have identical scores, so no host-side deduplication is needed.
__global__ void draft_vocab(const uint8_t* output, const int8_t* x, const half* scales, int rows, const int* recent,
                            int count, GreedyKey* best, float* scores) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows + count)
        return;
    const int id = row < rows ? row : recent[row - rows];
    float sum[1] = {};
    dense_rows<1, 8>(output, id, width, x, scales, sum);
    if (!threadIdx.x) {
        if (scores)
            scores[row] = sum[0];
        atomicMax(best, greedy_key(sum[0], id));
    }
}
__global__ void unpack_id(const GreedyKey* key, int* id) { *id = ~unsigned(*key); }
// Use the score gap between two distinct tokens. Repeated IDs in the
// history would otherwise make even an unambiguous prediction look tied.
__global__ void draft_gap(const float* scores, int* id, const int* recent, int rows, int count, float* result,
                          const GreedyKey* best) {
    const int chosen = best ? int(~unsigned(*best)) : *id;
    if (best && !threadIdx.x) *id = chosen;
    float first = -INFINITY, second = -INFINITY;
    for (int i = threadIdx.x; i < rows + count; i += blockDim.x) {
        int token = i < rows ? i : recent[i - rows];
        if (token == chosen)
            first = fmaxf(first, scores[i]);
        else
            second = fmaxf(second, scores[i]);
    }
    __shared__ float top[8], other[8];
    first = max_warp(first);
    second = max_warp(second);
    if (!(threadIdx.x & 31)) {
        top[threadIdx.x / 32] = first;
        other[threadIdx.x / 32] = second;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < 8; ++i) {
            first = fmaxf(first, top[i]);
            second = fmaxf(second, other[i]);
        }
        *result = first - second;
    }
}

// The draft head stores its two expert matrices separately. The other
// blocks can quantize the latent vector while the first picks the routes.
__global__ void route_quant(DecodeRoutes routes, const uint8_t* down, const float* compressed,
                            int8_t* q, half* scales) {
    if (!blockIdx.x) {
        choose_decode<1>(routes, down);
        return;
    }
    static_assert(latent % 128 == 0);
    const int i = (blockIdx.x-1)*128 + threadIdx.y*32 + threadIdx.x;
    quantize_value(compressed[i], q, scales, i);
}

struct Head : MtpWeights {
    const bool fused = setting("NEMO_MTP_FUSED", 0, 0, 1);
    const float margin = setting("NEMO_MTP_MIN_GAP", 0.f, 0.f, 100.f);
    void finish() { check_hip(cudaDeviceSynchronize()); }

    float* fp(std::string name, int n, int rows = 1) {
        auto dst = alloc<float>(n * rows);
        check_hip(cudaMemcpy(dst, tensor(name, 0, n, rows), n * rows * sizeof(float), cudaMemcpyHostToDevice));
        return dst;
    }
    Weight load(std::string name, int cols, int rows, int count = 1, int keep = 0) {
        int t = count > 1 ? 39 : 8;
        const auto* bytes = tensor(name, t, cols, rows, count);
        if (keep)
            rows = keep;
        size_t stride = size_t(rows) * cols / 32 * (t == 39 ? 17 : 34);
        auto dst = alloc<uint8_t>(stride * count);
        check_hip(cudaMemcpy(dst, bytes, stride * count, cudaMemcpyHostToDevice));
        return {dst, t, cols, rows, count, stride};
    }
    Projections mv;
    const int rows = setting("NEMO_MTP_HIP_ROWS", 32768, 256, vocab);
    const int recent = setting("NEMO_MTP_RECENT", 0, 0, 1048576);
    int* history;
    const bool screen = setting("NEMO_MTP_SHORTLIST", 0, 0, 1);
    ProxyBlock* proxy = nullptr;
    int* candidates = nullptr;
    GreedyKey* winner;
    half* kv;
    float *kk, *vv, *ix;
    const uint8_t** ptrs;
    IndexScratch* hist;
    Weight emb, eh, key, value, query, proj, idx_k, idx_q, up, down, compress, expand, up_ex, down_ex, output;
    float *en, *hn, *an, *kn, *kb, *qn, *qb, *iw, *fn, *rn, *router, *bias, *ln, *on;
    int *tokens, *routes, *indices, *proposals;
    float *states, *concat, *x, *a, *scores, *scratch, *temp, *weights;

    Head(const char* path, int ctx) : MtpWeights(path) {
        mv.fast_decode = true;
        emb = load("token_embd", width, vocab);

        output = load("output", width, vocab, 1, recent ? vocab : rows);
        if (screen) {
            if (rows%8) throw std::invalid_argument("proxy rows must be divisible by 8");
            proxy = alloc<ProxyBlock>(rows*(width/1024));
            candidates = alloc<int>(rows/8 + std::min(ctx, recent));
            pack_proxy<<<rows*(width/1024),32>>>(output.data, proxy);
        }
        history = alloc<int>(ctx);
        winner = alloc<GreedyKey>(1);
        en = fp("nextn.enorm", width);
        hn = fp("nextn.hnorm", width);
        eh = load("nextn.eh_proj", 2 * width, width);
        an = fp("attn_norm", width);
        key = load("attn_k", width, 256);
        value = load("attn_v", width, 256);
        query = load("attn_q", width, 4096);
        proj = load("attn_output", 4096, width);
        idx_k = load("indexer.attn_k", width, 128);
        idx_q = load("indexer.attn_q_b", width, 512);
        kn = fp("indexer.k_norm", 128);
        kb = fp("indexer.k_norm.bias", 128);
        qn = fp("indexer.q_norm", width);
        qb = fp("indexer.q_norm.bias", width);
        iw = fp("indexer.proj", width, 4);
        fn = fp("ffn_norm", width);
        rn = fp("ffn_pre_exp_norm", width);
        up = load("ffn_up_shexp", width, hidden);
        down = load("ffn_down_shexp", hidden, width);
        router = fp("ffn_gate_inp", width, experts);
        bias = fp("exp_probs_b.bias", experts);
        compress = load("ffn_latent_down", width, latent);
        expand = load("ffn_latent_up", latent, width);
        up_ex = load("ffn_up_exps", latent, hidden, experts);
        down_ex = load("ffn_down_exps", hidden, latent, experts);
        ln = fp("ffn_routed_norm", latent);
        on = fp("nextn.shared_head_norm", width);
        tokens = alloc<int>(batch);
        proposals = alloc<int>(max_drafts);

        mv.q = alloc<int8_t>(batch * width * 2);
        mv.scales = alloc<half>(batch * width * 2 / 32);
        kv = alloc<half>(size_t(ctx) * 640);
        kk = alloc<float>(batch * 256);
        vv = alloc<float>(batch * 256);
        ix = alloc<float>(batch * 128);
        ptrs = alloc<const uint8_t*>(selected * 2);
        hist = alloc<IndexScratch>(1);

        routes = alloc<int>(selected);
        indices = alloc<int>(index_limit);
        states = alloc<float>(batch * width);
        concat = fused ? nullptr : alloc<float>(batch * 2 * width);
        x = alloc<float>(batch * width);
        a = alloc<float>(batch * width);

        scores = alloc<float>(std::max(ctx, 16 * index_limit));
        scratch = alloc<float>(std::max(vocab, rows + std::min(ctx, recent)));
        temp = alloc<float>(selected * hidden);
        weights = alloc<float>(selected);
    }

    void update(int pos, int n, const int* ids, const float* h) {
        check_hip(cudaMemcpy(tokens, ids, n * sizeof(int), cudaMemcpyHostToDevice));
        check_hip(cudaMemcpy(states, h, n * width * sizeof(float), cudaMemcpyHostToDevice));
        ingest(pos, n);
    }
    void ingest(int pos, int n, const int* next = nullptr, const float* hidden = nullptr) {
        mv.verifying = n >= 2 && n <= 4;
        if (fused) {
            join_quant<<<2*n,256>>>(emb.data, next ? next : tokens, hidden ? hidden : states, en, hn,
                mv.q, mv.scales, recent ? history + pos : nullptr);
            mv.apply(eh, x, n, nullptr, 1);
            norm_quant<<<n,256>>>(x, a, an, mv.q, mv.scales);
            if (n <= 4) {
                dispatch_rows(n, [&]<int N>() {
                    project_group<N,8><<<640/4,dim3(32,4)>>>(mv.q, mv.scales,
                        DecodeTarget{key.data, kk, 256}, DecodeTarget{value.data, vv, 256},
                        DecodeTarget{idx_k.data, ix, 128}, DecodeTarget{}, DecodeTarget{}, DecodeTarget{}, DecodeTarget{});
                });
            } else {
                mv.apply(key, kk, n, nullptr, 1);
                mv.apply(value, vv, n, nullptr, 1);
                mv.apply(idx_k, ix, n, nullptr, 1);
            }
            store_kv_decode<<<n,128>>>(kv, kk, vv, ix, kn, kb, pos, nullptr);
            return;
        }
        if (recent)
            check_hip(cudaMemcpyAsync(history + pos, tokens, n * sizeof(int), cudaMemcpyDeviceToDevice));
        join_tokens<<<n * width / 256, 256>>>(emb.data, tokens, states, concat);
        normrow<<<n, 256>>>(concat, concat, en, width, 2 * width);
        normrow<<<n, 256>>>(concat + width, concat + width, hn, width, 2 * width);
        mv(eh, concat, x, n);
        normrow<<<n, 256>>>(x, a, an, width, width);
        auto input = mv.prepare(a, width, n);
        input(key, kk);
        input(value, vv);
        input(idx_k, ix);
        layer_norm<<<n, 128>>>(ix, kn, kb, 128);
        store_kv<<<n, 256>>>(kv, kk, vv, ix, pos);
    }
    void predict(int pos, int n, int step, bool evaluate) {
        auto in = a + (n - 1) * width, residual = x + (n - 1) * width;
        int length = pos + n;
        mv(query, in, scratch, 1);
        if (length > index_limit) {
            mat<<<1, dim3(32, 4)>>>(iw, in, weights);
            layer_norm<<<1, 256>>>(in, qn, qb, width);
            mv(idx_q, in, temp, 1);
            index_scores_decode<<<512, 256>>>(temp, weights, kv, scores, length, nullptr);
            if (length > IndexScratch::threshold)
                select_decode(scores, indices, hist, length, nullptr, nullptr);
            else
                select_keys(scores, indices, length - 1, length, 1);
        }
        // Index selection has finished. The split-KV reduction can reuse
        // its temporary storage on the same stream.
        static_assert(sizeof(IndexScratch) >= 256 * index_limit * sizeof(half));
        split_kv_decode(scratch, kv, indices, length, scores, reinterpret_cast<half*>(hist), temp);
        mv(proj, temp, in, 1);
        if (fused) {
            norm_quant<<<1,256>>>(residual, residual, rn, mv.q, mv.scales, DraftResidual{.add_to = in});
            router_compress<1><<<(experts+latent)/4,dim3(32,4)>>>(router, residual, scratch,
                compress.data, mv.q, mv.scales, scratch + experts);
            DecodeRoutes pick{scratch, bias, route_scale, routes, weights, ptrs,
                              up_ex.data, up_ex.stride, down_ex.stride};
            route_quant<<<1+latent/128,dim3(32,4)>>>(pick, down_ex.data, scratch + experts, mv.q, mv.scales);
            mv.apply(up_ex, temp, selected, ptrs, selected);
            relu_quantize<<<selected * hidden / 256, 256>>>(temp, mv.q, mv.scales);
            mv.apply(down_ex, scratch, selected, ptrs + selected, 1);
            combine_decode<<<1,256>>>(scratch, weights, ln, mv.q, mv.scales);
            mv.apply(expand, residual, 1, nullptr, 1);
            norm_quant<<<1,256>>>(in, nullptr, fn, mv.q, mv.scales);
            mv.apply(up, temp, 1, nullptr, 1);
            relu_quantize<<<hidden / 256, 256>>>(temp, mv.q, mv.scales);
            mv.apply(down, scratch, 1, nullptr, 1);
            norm_quant<<<1,256>>>(in, in, on, mv.q, mv.scales,
                DraftResidual{.routed = residual, .shared = scratch, .winner = winner});
        } else {
            add<<<width / 256, 256>>>(in, residual, nullptr);
            normrow<<<1, 256>>>(residual, residual, rn, width, width);
            mat<<<experts / 4, dim3(32, 4)>>>(router, residual, scratch);
            choose<<<1, experts>>>(scratch, bias, route_scale, routes, weights);
            prepare_routes<<<1, selected>>>(routes, ptrs, up_ex, down_ex);
            mv(compress, residual, scratch, 1);
            mv(up_ex, scratch, temp, selected, ptrs, selected);
            relu_squared<<<selected * hidden / 256, 256>>>(temp);
            mv(down_ex, temp, scratch, selected, ptrs + selected);
            combine<<<1, 256>>>(scratch, weights, ln, temp);
            mv(expand, temp, residual, 1);
            normrow<<<1, 256>>>(in, scratch, fn, width, width);
            mv(up, scratch, temp, 1);
            relu_squared<<<hidden / 256, 256>>>(temp);
            mv(down, temp, scratch, 1);
            add<<<width / 256, 256>>>(in, residual, scratch);
            normrow<<<1, 256>>>(in, in, on, width, width);
            quantize<<<width / 256, 256>>>(in, mv.q, mv.scales, width);
            check_hip(cudaMemsetAsync(winner, 0, sizeof(GreedyKey)));
        }
        const int count = std::min(recent, length);
        const int* ids = count ? history + length - count : nullptr;
        int prefix = rows, extra = count;
        if (screen) {
            const int copied = fused ? count : 0;
            shortlist<<<rows/8+(copied+255)/256,dim3(32,8)>>>(proxy, mv.q, mv.scales, candidates, rows/8, ids, copied);
            if (!fused && count) check_hip(cudaMemcpyAsync(candidates+rows/8, ids, count*sizeof(int), cudaMemcpyDeviceToDevice));
            ids = candidates;
            prefix = 0;
            extra += rows/8;
        }
        draft_vocab<<<(prefix + extra + 3) / 4, dim3(32, 4)>>>(
            output.data, mv.q, mv.scales, prefix, ids, extra, winner, evaluate ? scratch : nullptr);
        if (!evaluate || !fused) unpack_id<<<1, 1>>>(winner, proposals + step);
        if (evaluate)
            draft_gap<<<1, 256>>>(scratch, proposals + step, ids, prefix, extra, scores, fused ? winner : nullptr);
    }
    // Keep the worker frame fixed-size. A trailing -1 ends a short chain.
    void reply(int start, int count, int pad = 0) {
        int ids[max_drafts];
        std::fill_n(ids, max_drafts, -1);
        check_hip(cudaMemcpy(ids, proposals + start, count * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i)
            if (ids[i] < 0 || ids[i] >= vocab)
                throw std::runtime_error("invalid MTP prediction");
        count += pad;
        if (std::fwrite(ids, sizeof(int), count, stdout) != size_t(count) || std::fflush(stdout))
            throw std::runtime_error("cannot send MTP predictions");
    }

    // Only the first proposal consumes target states. Reuse the normalized
    // head output and the predicted ID directly on the GPU for later steps.
    void chain(int pos, int n, int depth, bool ahead) {
        int total = ahead ? 2 * depth + 1 : depth;
        for (int step = 0; step < total; ++step) {
            const bool evaluate = !ahead && margin > 0 && step + 1 < depth;
            predict(pos, n, step, evaluate);
            if (evaluate) {
                float gap;
                check_hip(cudaMemcpy(&gap, scores, sizeof(float), cudaMemcpyDeviceToHost));
                if (gap < margin) {
                    reply(0, step + 1, depth - step - 1);
                    return;
                }
            }
            // Flush immediately so the target can verify while the draft continues.
            if (step + 1 == depth)
                reply(0, depth);
            if (step + 1 == total)
                break;
            pos += n;
            if (fused) {
                ingest(pos, 1, proposals + step, a + (n - 1) * width);
            } else {
                check_hip(cudaMemcpyAsync(tokens, proposals + step, sizeof(int), cudaMemcpyDeviceToDevice));
                check_hip(cudaMemcpyAsync(states, a + (n - 1) * width, width * sizeof(float), cudaMemcpyDeviceToDevice));
                ingest(pos, 1);
            }
            n = 1;
        }
        if (ahead)
            reply(depth, depth + 1);
    }
};
} // namespace

int main(int argc, char** argv) { return nemo::serve_mtp<Head, max_drafts>(argc, argv); }
