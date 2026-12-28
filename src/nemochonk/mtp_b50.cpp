// Optional oneAPI worker. Only the draft head runs here. The HIP target owns
// sampling, stop conditions, and all decisions about which tokens to emit.
#include "model.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>
#include <cstdlib>
#include <numeric>
#include <iostream>

namespace {
using namespace nemo;
namespace s = sycl;
using Half = s::half;
constexpr int batch = 512;

struct Device {
    s::queue q;
    std::vector<void*> allocations;
    Device()
        : q(s::gpu_selector_v, [](s::exception_list errors) {
              for (auto error : errors) std::rethrow_exception(error);
          }, s::property::queue::in_order{}) {
        auto dev = q.get_device();
        auto name = dev.get_info<s::info::device::name>();
        if (dev.get_backend() != s::backend::ext_oneapi_level_zero || name.find("B50") == name.npos)
            throw std::runtime_error("expected Level Zero B50, got " + name);
        std::cerr << "NemoChonk MTP: " << name << '\n';
    }
    template <class T> T* alloc(size_t count) {
        auto ptr = s::malloc_device<T>(count, q);
        if (!ptr) throw std::bad_alloc();
        allocations.push_back(ptr);
        return ptr;
    }
    ~Device() {
        q.wait();
        for (auto p : allocations) s::free(p, q);
    }
};

// Q8_0 blocks split into separate arrays for aligned, contiguous row reads.
// MXFP4 expert weights expand once and stay in device memory.
struct Matrix {
    int cols, rows;
    const int8_t* bytes;
    const Half* scales;
    const Half* expanded;
};

struct Head : Device {
    strata::GgufFile file;
    float route_scale;
    const uint8_t* tensor(std::string name, int format, int cols, int rows = 1, int count = 1) {
        if (name != "output" && name != "token_embd") name = "blk.40." + name;
        if (!name.ends_with(".bias")) name += ".weight";
        auto t = file.find(name);
        size_t elements = size_t(cols) * rows * count;
        size_t size = format == 0 ? elements * 4 : elements / 32 * (format == 8 ? 34 : 17);
        auto available = file.file_size() - file.data_start();
        if (!t || t->type != unsigned(format) || t->offset > available || size > available - t->offset ||
            t->shape.empty() || t->shape.size() > 4)
            throw std::runtime_error("invalid MTP tensor " + name);
        int dims[] = {cols, rows, count, 1};
        for (size_t i = 0; i < 4; ++i)
            if ((i < t->shape.size() ? t->shape[i] : 1) != uint64_t(dims[i]))
                throw std::runtime_error("invalid MTP shape " + name);
        return file.tensor_data(*t);
    }

    float* fp(std::string name, int n, int rows = 1) {
        auto dst = alloc<float>(n * rows);
        q.memcpy(dst, tensor(name, 0, n, rows), n * rows * sizeof(float)).wait_and_throw();
        return dst;
    }
    Matrix load(std::string name, int cols, int rows, int count = 1) {
        bool mx = count > 1;
        size_t n = size_t(cols) * rows * count, blocks = n / 32;
        size_t length = blocks * (mx ? 17 : 34);
        auto data = tensor(name, mx ? 39 : 8, cols, rows, count);
        auto tmp = s::malloc_device<uint8_t>(length, q);
        if (!tmp) throw std::bad_alloc();
        q.memcpy(tmp, data, length);
        Matrix m{cols, rows};
        if (mx) {
            auto out = alloc<Half>(n);
            q.parallel_for(s::range<1>(n / 2), [=](s::id<1> id) {
                size_t block = id[0] / 16, j = id[0] % 16;
                auto p = tmp + block * 17;
                float scale = s::ldexp(1.f, int(p[0]) - 127);
                constexpr float lut[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
                for (int h = 0; h < 2; ++h) {
                    int v = p[1 + j] >> (4 * h);
                    out[block * 32 + j + h * 16] = (v & 8 ? -scale : scale) * lut[v & 7];
                }
            });
            m.expanded = out;
        } else {
            auto bytes = alloc<int8_t>(n);
            auto scales = alloc<Half>(blocks);
            q.parallel_for(s::range<1>(blocks), [=](s::id<1> id) {
                auto p = tmp + id[0] * 34;
                scales[id[0]] = *reinterpret_cast<const Half*>(p);
                for (int i = 0; i < 32; ++i) bytes[id[0] * 32 + i] = int8_t(p[2 + i]);
            });
            m.bytes = bytes;
            m.scales = scales;
        }
        q.wait_and_throw();
        s::free(tmp, q);
        return m;
    }

    // One subgroup per output row. The router and index projection are F32.
    void mv(Matrix m, const float* x, float* y, int n = 1, const int* ids = nullptr, const float* f32 = nullptr,
            bool activation = false, const int* row_ids = nullptr) {
        q.parallel_for(s::nd_range<1>(n * m.rows * 16, 64),
                       [=](s::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            int row = item.get_global_linear_id() / 16, lane = item.get_local_linear_id() % 16;
            int t = row / m.rows;
            int r = row_ids ? row_ids[row] : row % m.rows;
            int off = ((ids ? ids[t] * m.rows : 0) + r) * m.cols;
            auto in = x + (ids && m.cols == latent ? 0 : t * m.cols);
            float sum = 0;
            if (m.bytes) {
                for (int i = lane * 8; i < m.cols; i += 128) {
                    const auto packed = *reinterpret_cast<const s::vec<int8_t, 8>*>(m.bytes + off + i);
                    const auto v = *reinterpret_cast<const s::float8*>(in + i);
                    float partial = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) partial += v[j] * float(packed[j]);
                    sum += partial * float(m.scales[(off + i) / 32]);
                }
            } else {
                for (int i = lane; i < m.cols; i += 16) {
                    int j = off + i;
                    sum += in[i] * (f32 ? f32[j] : float(m.expanded[j]));
                }
            }
            sum = s::reduce_over_group(item.get_sub_group(), sum, s::plus<float>());
            if (!lane) {
                if (activation) {
                    sum = 16 * s::tanh(s::fmax(0.f, sum) / 16);
                    sum *= sum;
                }
                y[row] = sum;
            }
        });
    }

    void norm(float* x, const float* gain, int d, int n = 1, const float* bias = nullptr, int stride = 0) {
        q.parallel_for(s::nd_range<1>(256 * n, 256), [=](s::nd_item<1> it) {
            int j = it.get_local_linear_id();
            auto row = x + it.get_group_linear_id() * (stride ? stride : d);
            float mean = 0, ss = 0;
            if (bias) {
                for (int i = j; i < d; i += 256) mean += row[i];
                mean = s::reduce_over_group(it.get_group(), mean, s::plus<float>()) / d;
            }
            for (int i = j; i < d; i += 256) {
                float a = row[i] - mean;
                ss += a * a;
            }
            float inv =
                s::rsqrt(s::reduce_over_group(it.get_group(), ss, s::plus<float>()) / d + (bias ? 1e-6f : 1e-5f));
            for (int i = j; i < d; i += 256) row[i] = (row[i] - mean) * inv * gain[i] + (bias ? bias[i] : 0);
        });
    }

    Matrix emb, eh, key, value, query, proj, idx_k, idx_q, up, down, compress, expand, up_ex, down_ex, output;
    float *en, *hn, *an, *kn, *kb, *qn, *qb, *iw, *fn, *rn, *router, *bias, *ln, *on;
    int *tokens, *routes, *indices, *proposals;
    float *states, *concat, *x, *a, *keys, *values, *index, *scores, *scratch, *temp, *weights;

    Head(const char* path, int ctx) : file(path) {
        auto require = [&](std::string key, int value) {
            auto m = file.get("nemochonk." + key);
            if (!m || !m->is_num() || m->num() != value) throw std::runtime_error("invalid MTP " + key);
        };
        auto arch = file.get("general.architecture");
        if (!arch || arch->s != "nemochonk") throw std::runtime_error("expected NemoChonk MTP");
        require("nextn_predict_layers", 1);
        require("block_count", 41);
        require("embedding_length", width);
        require("attention.head_count", 16);
        require("attention.key_length", 256);
        require("attention.value_length", 256);
        require("attention.indexer.head_count", 4);
        require("attention.indexer.key_length", 128);
        require("moe_latent_size", latent);
        require("expert_gating_func", 2);
        require("expert_count", experts);
        require("expert_used_count", selected);
        require("attention.indexer.top_k", index_limit);
        auto bias_space = file.get("nemochonk.router_bias_space");
        auto normalized = file.get("nemochonk.expert_weights_norm");
        if (!bias_space || bias_space->s != "score" || !normalized || !normalized->u)
            throw std::runtime_error("unsupported MTP routing");
        auto scale = file.get("nemochonk.expert_weights_scale");
        if (!scale || !scale->is_num() || !(scale->num() > 0) || !std::isfinite(scale->num()))
            throw std::runtime_error("missing expert scale");
        route_scale = scale->num();
        emb = load("token_embd", width, vocab);
        output = load("output", width, vocab);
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
        shortlist = alloc<int>(bins);
        const char* mode = std::getenv("NEMO_MTP_VOCAB");
        if (!mode || std::string_view(mode) == "shortlist") {
            quant = alloc<int>(width/4);
            deltas = alloc<float>(width/32);
            pack_output();
        } else if (std::string_view(mode) != "q8") {
            throw std::runtime_error("NEMO_MTP_VOCAB must be shortlist or q8");
        }
        routes = alloc<int>(selected);
        indices = alloc<int>(index_limit);
        states = alloc<float>(batch * width);
        concat = alloc<float>(batch * 2 * width);
        x = alloc<float>(batch * width);
        a = alloc<float>(batch * width);
        keys = alloc<float>(ctx * 256);
        values = alloc<float>(ctx * 256);
        index = alloc<float>(ctx * 128);
        scores = alloc<float>(std::max(ctx, 16 * index_limit));
        scratch = alloc<float>(vocab);
        temp = alloc<float>(selected * hidden);
        weights = alloc<float>(selected);
    }

    // KV depends only on the incoming target states and shifted token ids.
    // Prompt updates can therefore skip attention, experts and the LM head.
    void update(int pos, int n, const int* ids, const float* h) {
        q.memcpy(tokens, ids, n * sizeof(int));
        q.memcpy(states, h, n * width * sizeof(float));
        ingest(pos, n);
    }

    void ingest(int pos, int n) {
        auto e = emb;
        auto dst = concat;
        auto src = states;
        auto tok = tokens;
        q.parallel_for(s::range<1>(n * width), [=](s::id<1> id) {
            int j = id[0], row = j / width, i = s::min(tok[row], vocab - 1) * width + j % width;
            dst[row * width + j] = float(e.bytes[i]) * float(e.scales[i / 32]);
            dst[row * width + j + width] = src[j];
        });
        norm(concat, en, width, n, nullptr, width * 2);
        norm(concat + width, hn, width, n, nullptr, width * 2);
        mv(eh, concat, x, n);
        q.memcpy(a, x, n * width * sizeof(float));
        norm(a, an, width, n);
        mv(key, a, keys + pos * 256, n);
        mv(value, a, values + pos * 256, n);
        mv(idx_k, a, index + pos * 128, n);
        norm(index + pos * 128, kn, 128, n, kb);
    }

    void select(float* in, int n) {
        mv({width, 4}, in, weights, 1, nullptr, iw);
        norm(in, qn, width, 1, qb);
        mv(idx_q, in, temp);
        auto k = index, query_index = temp, w = weights, out = scores;
        q.parallel_for(s::nd_range<1>(n * 16, 16), [=](s::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int p = it.get_group_linear_id(), j = it.get_local_linear_id();
            float sum = 0;
            for (int h = 0; h < 4; ++h) {
                float dot = 0;
                for (int i = j; i < 128; i += 16) dot += k[p * 128 + i] * query_index[h * 128 + i];
                sum += s::fmax(0.f, s::reduce_over_group(it.get_sub_group(), dot, s::plus<float>())) * w[h];
            }
            if (!j) out[p] = sum;
        });
        std::vector<float> rank(n);
        std::vector<int> order(n);
        q.memcpy(rank.data(), scores, n * sizeof(float)).wait_and_throw();
        std::iota(order.begin(), order.end(), 0);
        std::nth_element(order.begin(), order.begin() + index_limit, order.end(),
                         [&](int i, int j) { return rank[i] > rank[j] || (rank[i] == rank[j] && i < j); });
        std::sort(order.begin(), order.begin() + index_limit);
        q.memcpy(indices, order.data(), index_limit * sizeof(int)).wait_and_throw();
    }

    void attend(float* in, int n) {
        mv(query, in, scratch);
        if (n > index_limit) select(in, n);
        int count = std::min(n, index_limit);
        auto list = indices;
        auto k = keys, v = values, queries = scratch, dot = scores, result = temp;
        q.parallel_for(s::nd_range<1>(16 * count * 16, 128), [=](s::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int row = it.get_global_linear_id() / 16, j = it.get_local_linear_id() % 16;
            int p = n > index_limit ? list[row % count] : row % count;
            float sum = 0;
            for (int i = j; i < 256; i += 16) sum += k[p * 256 + i] * queries[row / count * 256 + i];
            sum = s::reduce_over_group(it.get_sub_group(), sum, s::plus<float>());
            if (!j) dot[row] = sum / 16;
        });
        q.parallel_for(s::nd_range<1>(4096, 256), [=](s::nd_item<1> it) {
            int head = it.get_group_linear_id(), j = it.get_local_linear_id();
            auto d = dot + count * head;
            float peak = -INFINITY;
            for (int i = j; i < count; i += 256) peak = s::fmax(peak, d[i]);
            peak = s::reduce_over_group(it.get_group(), peak, s::maximum<float>());
            float total = 0;
            for (int i = j; i < count; i += 256) total += (d[i] = s::exp(d[i] - peak));
            total = s::reduce_over_group(it.get_group(), total, s::plus<float>());
            s::group_barrier(it.get_group());
            float sum = 0;
            for (int i = 0; i < count; ++i) sum += d[i] * v[(n > index_limit ? list[i] : i) * 256 + j];
            result[head * 256 + j] = sum / total;
        });
        mv(proj, temp, in);
    }

    void moe(float* residual, float* routed) {
        norm(routed, rn, width);
        mv({width, experts}, routed, scratch, 1, nullptr, router);
        auto logits = scratch, b = bias, w = weights;
        auto ids = routes;
        float scale = route_scale;
        q.parallel_for(s::nd_range<1>(experts, experts), [=](s::nd_item<1> it) {
            int j = it.get_local_linear_id();
            float prob = 1.f / (1.f + s::exp(-logits[j])), score = prob + b[j], total = 0;
            for (int i = 0; i < selected; ++i) {
                float best = s::reduce_over_group(it.get_group(), score, s::maximum<float>());
                int id = s::reduce_over_group(it.get_group(), score == best ? j : experts, s::minimum<int>());
                float p = s::group_broadcast(it.get_group(), prob, s::min(id, experts - 1));
                if (j == id) score = -INFINITY;
                if (j == i) {
                    ids[i] = s::min(id, experts - 1);
                    w[j] = p;
                }
                total += p;
            }
            if (j < selected) w[j] *= scale / s::fmax(total, 6.103515625e-5f);
        });
        mv(compress, routed, scratch);
        mv(up_ex, scratch, temp, selected, ids, nullptr, true);
        mv(down_ex, temp, scratch, selected, ids);
        auto mixed = temp;
        q.parallel_for(s::range<1>(latent), [=](s::id<1> j) {
            float sum = 0;
            for (int i = 0; i < selected; ++i) sum += logits[i * latent + j[0]] * w[i];
            mixed[j[0]] = sum;
        });
        norm(temp, ln, latent);
        mv(expand, temp, routed);
        q.memcpy(scratch, residual, width * sizeof(float));
        norm(scratch, fn, width);
        mv(up, scratch, temp, 1, nullptr, nullptr, true);
        mv(down, temp, scratch);
        q.parallel_for(s::range<1>(width), [=](s::id<1> j) { residual[j[0]] += routed[j[0]] + logits[j[0]]; });
    }

    // Eight weights per word. Low nibbles hold the first four, high
    // nibbles the next four, so each unpack gives a signed byte dot.
    // Keep the original matrix for the final scoring pass.
    void pack_output() {
        auto dst = packed_output = alloc<uint32_t>(vocab * width / 8);
        auto src = output.bytes;
        q.parallel_for(s::range<1>(vocab * width / 8), [=](s::id<1> id) {
            uint32_t bits = 0;
            for (int j = 0; j < 8; ++j) {
                int w = src[id[0]*8+j];
                int v = (w*7 + (w < 0 ? -63 : 63))/127;
                bits |= uint32_t(v & 15) << ((j%4)*8 + (j/4)*4);
            }
            dst[id[0]] = bits;
        }).wait_and_throw();
    }

    static constexpr int bins = 2048;
    static_assert(vocab == bins * 128 && bins % 128 == 0 && width % (32 * 16) == 0);
    uint32_t* packed_output = nullptr;
    int* shortlist = nullptr;

    // Quantize only the shortlist query. One lane handles one 32-weight
    // block per iteration. The common factor of 16 from shifting both
    // nibbles to the high bits does not affect the ranking.
    int* quant = nullptr;
    float* deltas = nullptr;
    void coarse_project(const float* in) {
        auto vec = quant;
        auto gain = deltas;
        q.parallel_for(s::nd_range<1>(width, 32), [=](s::nd_item<1> it) {
            int i = it.get_global_linear_id();
            float peak = s::reduce_over_group(it.get_group(), s::fabs(in[i]), s::maximum<float>());
            float d = s::fmax(peak, 1.e-12f)/127;
            reinterpret_cast<int8_t*>(vec)[i] = int8_t(s::rint(in[i]/d));
            if (i%32 == 0) gain[i/32] = d;
        });
        auto scales = output.scales;
        auto packed = packed_output;
        auto out = scratch;
        q.parallel_for(s::nd_range<1>(vocab*16, 128),
                       [=](s::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int row = it.get_global_linear_id()/16, lane = it.get_local_linear_id()%16;
            int off = row*width/32;
            float sum = 0;
#pragma unroll 3
            for (int i = lane; i < width/32; i += 16) {
                auto p = reinterpret_cast<const s::uint4*>(packed)[off+i];
                auto x = reinterpret_cast<const s::int8*>(vec)[i];
                int dot = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int lo = (p[j] << 4) & 0xf0f0f0f0u, hi = p[j] & 0xf0f0f0f0u;
                    dot = s::ext::oneapi::dot_acc(lo, int(x[2*j]), dot);
                    dot = s::ext::oneapi::dot_acc(hi, int(x[2*j+1]), dot);
                }
                sum += float(dot)*gain[i]*float(scales[off+i]);
            }
            sum = s::reduce_over_group(it.get_sub_group(), sum, s::plus<float>());
            if (!lane) out[row] = sum;
        });
    }

    // Interleave vocabulary IDs to spread related tokens across bins.
    void winners(int count, int groups, int* dst, const int* ids = nullptr) {
        auto logits = scratch;
        q.parallel_for(s::nd_range<1>(groups*128, 128), [=](s::nd_item<1> it) {
            int j = it.get_local_linear_id(), g = it.get_group_linear_id();
            int top = g + groups*j;
            for (int i = top+groups*128; i < count; i += groups*128) {
                if (logits[i] > logits[top] ||
                    (ids && logits[i] == logits[top] && ids[i] < ids[top])) top = i;
            }
            float peak = s::reduce_over_group(it.get_group(), logits[top], s::maximum<float>());
            int token = ids ? ids[top] : top;
            int id = s::reduce_over_group(it.get_group(), logits[top] == peak ? token : vocab, s::minimum<int>());
            // A non-finite bin must never index past the weight matrix.
            if (!j) dst[g] = !ids && id == vocab ? g : id;
        });
    }

    void vocabulary(const float* in, int* best) {
        if (packed_output) coarse_project(in);
        else mv(output, in, scratch);
        winners(vocab, bins, shortlist);
        Matrix candidates = output;
        candidates.rows = bins;
        mv(candidates, in, scratch, 1, nullptr, nullptr, false, shortlist);
        winners(bins, 1, best, shortlist);
    }

    void predict(int pos, int n, int step) {
        auto in = a + (n - 1) * width, shortcut = x + (n - 1) * width;
        attend(in, pos + n);
        q.parallel_for(s::range<1>(width), [=](s::id<1> j) { in[j[0]] += shortcut[j[0]]; });
        moe(in, shortcut);
        norm(in, on, width);
        vocabulary(in, proposals + step);
    }

    void reply(int start, int count) {
        int ids[4];
        q.memcpy(ids, proposals + start, count*sizeof(int)).wait_and_throw();
        for (int i = 0; i < count; ++i)
            if (ids[i] < 0 || ids[i] >= vocab) throw std::runtime_error("invalid MTP prediction");
        if (std::fwrite(ids, sizeof(int), count, stdout) != size_t(count) || std::fflush(stdout))
            throw std::runtime_error("cannot send MTP predictions");
    }

    // Only the first proposal consumes target states. Reuse the normalized
    // head output and the predicted ID directly on the B50 for later steps.
    void chain(int pos, int n, int depth, bool ahead) {
        int total = ahead ? 2*depth+1 : depth;
        for (int step = 0; step < total; ++step) {
            predict(pos, n, step);
            // Flush immediately so HIP can verify while the B50 continues.
            if (step + 1 == depth) reply(0, depth);
            if (step + 1 == total) break;
            q.memcpy(tokens, proposals + step, sizeof(int));
            q.memcpy(states, a + (n-1)*width, width*sizeof(float));
            pos += n;
            n = 1;
            ingest(pos, n);
        }
        if (ahead) reply(depth, depth+1);
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("expected MTP GGUF and context");
    int ctx = std::stoi(argv[2]);
    if (ctx < 1 || ctx > 1048576) throw std::runtime_error("invalid MTP context");
    Head head(argv[1], ctx);
    // Protocol -4 supports a second, asynchronous lookahead reply.
    int msg[3], end = 0;
    auto status = [](int code) {
        if (std::fwrite(&code, sizeof(int), 1, stdout) != 1 || std::fflush(stdout))
            throw std::runtime_error("cannot send MTP status");
    };
    status(-4);
    std::vector<int> ids(batch);
    std::vector<float> states(batch * width);
    while (std::fread(msg, sizeof(msg), 1, stdin) == 1) {
        auto [pos, n, request] = msg;
        if (request < -3 || request > 3) throw std::runtime_error("invalid MTP depth");
        bool ahead = request < 0;
        int depth = std::abs(request);
        if (n < 1 || n > batch || pos < 0 || pos > end || pos > ctx - n ||
            (ahead ? 2*depth+1 : depth) > ctx - pos - n ||
            std::fread(ids.data(), sizeof(int), n, stdin) != size_t(n) ||
            std::fread(states.data(), sizeof(float) * width, n, stdin) != size_t(n))
            throw std::runtime_error("invalid MTP update");
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= vocab) throw std::runtime_error("invalid MTP id");
        head.update(pos, n, ids.data(), states.data());
        if (depth) head.chain(pos, n, depth, ahead);
        else {
            head.q.wait_and_throw();
            status(-1);
        }
        // Later requests replace every speculative KV entry with a target
        // state, starting at or before this boundary.
        end = pos + n;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "NemoChonk MTP: " << e.what() << '\n';
    return 1;
}
