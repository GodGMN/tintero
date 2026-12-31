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
constexpr int batch = 512;
int setting(const char* name, int fallback, int minimum, int maximum) {
    const char* value = std::getenv(name);
    if (!value)
        return fallback;
    int n = 0;
    const auto* end = value + std::string_view(value).size();
    auto result = std::from_chars(value, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < minimum || n > maximum)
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
// Score the frequent vocabulary prefix and the latest token IDs in one pass.
// Duplicate IDs have identical scores, so no host-side deduplication is needed.
__global__ void draft_vocab(const uint8_t* output, const int8_t* x, const half* scales, int rows, const int* recent,
                            int count, GreedyKey* best) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows + count)
        return;
    const int id = row < rows ? row : recent[row - rows];
    const uint8_t* w = output + size_t(id) * (width / 32 * 34);
    const int lane = threadIdx.x;
    float sum = 0;
#pragma unroll 4
    for (int i = lane * 8; i < width; i += 256) {
        const auto* part = w + (i / 32) * 34;
        const auto* p = part + 2 + i % 32;
        const int dot = dot4(load4(p + 4), x + i + 4, dot4(load4(p), x + i));
        sum += __half2float(scales[i / 32]) * (iq::ld_half_aligned2(part) * dot);
    }
    const float score = sum_warp(sum);
    if (!lane)
        atomicMax(best, greedy_key(score, id));
}
__global__ void unpack_id(const GreedyKey* key, int* id) { *id = ~unsigned(*key); }
struct Head : MtpWeights {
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
        emb = load("token_embd", width, vocab);

        output = load("output", width, vocab, 1, recent ? vocab : rows);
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
        proposals = alloc<int>(7);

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
        concat = alloc<float>(batch * 2 * width);
        x = alloc<float>(batch * width);
        a = alloc<float>(batch * width);

        scores = alloc<float>(std::max(ctx, 16 * index_limit));
        scratch = alloc<float>(vocab);
        temp = alloc<float>(selected * hidden);
        weights = alloc<float>(selected);
    }

    void update(int pos, int n, const int* ids, const float* h) {
        check_hip(cudaMemcpy(tokens, ids, n * sizeof(int), cudaMemcpyHostToDevice));
        check_hip(cudaMemcpy(states, h, n * width * sizeof(float), cudaMemcpyHostToDevice));
        ingest(pos, n);
    }
    void ingest(int pos, int n) {
        mv.verifying = n == 2;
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
    void predict(int pos, int n, int step) {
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

        const int count = std::min(recent, length);
        quantize<<<width / 256, 256>>>(in, mv.q, mv.scales, width);
        check_hip(cudaMemsetAsync(winner, 0, sizeof(GreedyKey)));
        draft_vocab<<<(rows + count + 3) / 4, dim3(32, 4)>>>(output.data, mv.q, mv.scales, rows,
                                                             history + length - count, count, winner);
        unpack_id<<<1, 1>>>(winner, proposals + step);
    }
    void reply(int start, int count) {
        int ids[4];
        check_hip(cudaMemcpy(ids, proposals + start, count * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i)
            if (ids[i] < 0 || ids[i] >= vocab)
                throw std::runtime_error("invalid MTP prediction");
        if (std::fwrite(ids, sizeof(int), count, stdout) != size_t(count) || std::fflush(stdout))
            throw std::runtime_error("cannot send MTP predictions");
    }

    // Only the first proposal consumes target states. Reuse the normalized
    // head output and the predicted ID directly on the GPU for later steps.
    void chain(int pos, int n, int depth, bool ahead) {
        int total = ahead ? 2 * depth + 1 : depth;
        for (int step = 0; step < total; ++step) {
            predict(pos, n, step);
            // Flush immediately so the target can verify while the draft continues.
            if (step + 1 == depth)
                reply(0, depth);
            if (step + 1 == total)
                break;
            check_hip(cudaMemcpyAsync(tokens, proposals + step, sizeof(int), cudaMemcpyDeviceToDevice));
            check_hip(cudaMemcpyAsync(states, a + (n - 1) * width, width * sizeof(float), cudaMemcpyDeviceToDevice));
            pos += n;
            n = 1;
            ingest(pos, n);
        }
        if (ahead)
            reply(depth, depth + 1);
    }
};
} // namespace

int main(int argc, char** argv) { return nemo::serve_mtp<Head>(argc, argv); }
