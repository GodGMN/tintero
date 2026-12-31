#include "lfm3.hpp"
#include "intel_device.hpp"
#include "projection.hpp"
#include "ik2/gguf_reader.hpp"
#include "qwen4/weight_codec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace tintero::lfm3 {
namespace {

using tintero::intel::DeviceBuffer;

struct Weight {
    const strata::TensorInfo* info = nullptr;
    const uint8_t* host = nullptr;
    uint32_t type = 0;
    size_t width = 0;
    size_t rows = 1;
    size_t row_bytes = 0;
    size_t total_bytes = 0;
    std::optional<DeviceBuffer<uint8_t>> device;

    const uint8_t* data() const {
        if (!device) throw std::logic_error("LFM3 weight not uploaded: " + info->name);
        return device->data();
    }
    size_t bytes() const { return device->size(); }
};

enum class Kind { Conv, Full, Swa };

struct Layer {
    Kind kind = Kind::Conv;
    // Common
    const Weight* attn_norm = nullptr;
    const Weight* post_attn_norm = nullptr;
    const Weight* ffn_norm = nullptr;
    const Weight* post_ffn_norm = nullptr;
    const Weight* ffn_gate = nullptr;
    const Weight* ffn_up = nullptr;
    const Weight* ffn_down = nullptr;
    // Conv
    const Weight* conv = nullptr;
    const Weight* in_proj = nullptr;
    const Weight* out_proj = nullptr;
    // Attention
    const Weight* q = nullptr;
    const Weight* k = nullptr;
    const Weight* v = nullptr;
    const Weight* o = nullptr;
    const Weight* gate = nullptr;
    const Weight* q_norm = nullptr;
    const Weight* k_norm = nullptr;
};

int64_t meta_int(const strata::GgufFile& file, const std::string& key) {
    const auto* v = file.get(key);
    if (!v || !v->is_num() || v->type == strata::MetaType::F32 || v->type == strata::MetaType::F64)
        throw std::runtime_error("LFM3: missing or non-integer metadata " + key);
    return static_cast<int64_t>(v->u);
}

double meta_num(const strata::GgufFile& file, const std::string& key) {
    const auto* v = file.get(key);
    if (!v || !v->is_num()) throw std::runtime_error("LFM3: missing numeric metadata " + key);
    return v->num();
}

double meta_num_or(const strata::GgufFile& file, const std::string& key, double fallback) {
    const auto* v = file.get(key);
    if (!v) return fallback;
    if (!v->is_num()) throw std::runtime_error("LFM3: non-numeric metadata " + key);
    return v->num();
}

std::vector<int64_t> meta_ints(const strata::GgufFile& file, const std::string& key) {
    const auto* v = file.get(key);
    if (!v) throw std::runtime_error("LFM3: missing metadata " + key);
    std::vector<int64_t> out;
    if (v->type == strata::MetaType::ARRAY) {
        out.reserve(v->items.size());
        for (const auto& item : v->items) {
            if (item.type == strata::MetaType::BOOL) out.push_back(item.u ? 1 : 0);
            else if (item.is_num()) out.push_back(static_cast<int64_t>(item.u));
            else throw std::runtime_error("LFM3: non-integer array metadata " + key);
        }
        if (out.size() != v->count)
            throw std::runtime_error("LFM3: array metadata too long for " + key);
    } else if (v->is_num() && v->type != strata::MetaType::F32 && v->type != strata::MetaType::F64) {
        out.push_back(static_cast<int64_t>(v->u));
    } else {
        throw std::runtime_error("LFM3: expected integer array metadata " + key);
    }
    return out;
}

void check_project_weight(const Weight& w, size_t width, size_t rows, const std::string& what) {
    if (w.width != width || w.rows != rows)
        throw std::runtime_error("LFM3: " + what + " has shape " + std::to_string(w.width) + "x" +
                                 std::to_string(w.rows) + ", expected " + std::to_string(width) + "x" +
                                 std::to_string(rows));
    if (w.type != qwen4::QUANT_Q8_0 && w.type != qwen4::QUANT_F32)
        throw std::runtime_error("LFM3: " + what + " must be Q8_0 or F32");
}

void check_vector_weight(const Weight& w, size_t n, const std::string& what) {
    if (w.row_bytes * w.rows != n * sizeof(float))
        throw std::runtime_error("LFM3: " + what + " must have " + std::to_string(n) + " F32 values");
    if (w.info->type != qwen4::QUANT_F32)
        throw std::runtime_error("LFM3: " + what + " must be F32");
}

sycl::queue make_gpu_queue() {
    try {
        return tintero::intel::make_queue(false);
    } catch (const std::exception& e) {
        // The shared selector suggests --cpu, which this engine rejects.
        std::string cause = e.what();
        if (const auto at = cause.find(" or use --cpu for validation"); at != std::string::npos)
            cause.erase(at, std::string(" or use --cpu for validation").size());
        throw std::runtime_error("LFM3: no usable Intel GPU (this engine has no CPU mode): " + cause);
    }
}

void launch_rms_norm(sycl::queue& q, const float* src, const float* gamma, float* dst,
                     size_t tokens, size_t width, float eps) {
    const size_t lanes = 32;
    q.parallel_for(sycl::nd_range<1>(tokens * lanes, lanes),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t t = item.get_group(0);
        const size_t lane = item.get_local_id(0);
        const float* x = src + t * width;
        const float* g = gamma;
        float sum = 0.0f;
        for (size_t j = lane; j < width; j += lanes) {
            const float v = x[j];
            sum += v * v;
        }
        const float energy = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(energy / float(width) + eps);
        float* y = dst + t * width;
        for (size_t j = lane; j < width; j += lanes) y[j] = (x[j] * inv) * g[j];
    });
}

void launch_rms_norm_add(sycl::queue& q, const float* src, const float* residual,
                         const float* gamma, float* dst, size_t tokens, size_t width, float eps) {
    const size_t lanes = 32;
    q.parallel_for(sycl::nd_range<1>(tokens * lanes, lanes),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t t = item.get_group(0);
        const size_t lane = item.get_local_id(0);
        const float* x = src + t * width;
        float sum = 0.0f;
        for (size_t j = lane; j < width; j += lanes) {
            const float v = x[j];
            sum += v * v;
        }
        const float energy = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(energy / float(width) + eps);
        float* y = dst + t * width;
        const float* r = residual + t * width;
        for (size_t j = lane; j < width; j += lanes) y[j] = r[j] + (x[j] * inv) * gamma[j];
    });
}

void launch_embed(sycl::queue& q, const uint8_t* weight, uint32_t type, size_t row_bytes,
                  const int* token_ids, float* out, size_t tokens, size_t width) {
    const size_t lanes = 32;
    q.parallel_for(sycl::nd_range<1>(tokens * lanes, lanes),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t t = item.get_group(0);
        const size_t lane = item.get_local_id(0);
        const auto* row = weight + size_t(token_ids[t]) * row_bytes;
        float* y = out + t * width;
        if (type == qwen4::QUANT_Q8_0) {
            for (size_t j = lane; j < width; j += lanes)
                y[j] = qwen4::unpack<qwen4::QUANT_Q8_0>(row, static_cast<int>(j));
        } else if (type == qwen4::QUANT_F32) {
            for (size_t j = lane; j < width; j += lanes)
                y[j] = qwen4::unpack<qwen4::QUANT_F32>(row, static_cast<int>(j));
        } else {
            for (size_t j = lane; j < width; j += lanes) y[j] = 0.0f;
        }
    });
}

void launch_qk_norm(sycl::queue& q, float* qbuf, float* kbuf,
                    const float* qgamma, const float* kgamma,
                    size_t tokens, size_t heads, size_t kv_heads, size_t dim, float eps) {
    const size_t lanes = 32;
    const size_t groups = tokens * (heads + kv_heads);
    q.parallel_for(sycl::nd_range<1>(groups * lanes, lanes),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t t = item.get_group(0) / (heads + kv_heads);
        const size_t h = item.get_group(0) % (heads + kv_heads);
        const size_t lane = item.get_local_id(0);
        const bool query = h < heads;
        const size_t local_h = query ? h : h - heads;
        const size_t width = heads * dim;
        const size_t kv_width = kv_heads * dim;
        float* x = query ? qbuf + t * width + local_h * dim
                         : kbuf + t * kv_width + local_h * dim;
        const float* gamma = query ? qgamma : kgamma;
        float sum = 0.0f;
        for (size_t j = lane; j < dim; j += lanes) {
            const float v = x[j];
            sum += v * v;
        }
        const float energy = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(energy / float(dim) + eps);
        for (size_t j = lane; j < dim; j += lanes) x[j] = (x[j] * inv) * gamma[j];
    });
}

void launch_rope(sycl::queue& q, float* qbuf, float* kbuf, const float* inv_freq,
                 const int64_t* active, size_t active_pairs,
                 size_t tokens, size_t heads, size_t kv_heads, size_t dim) {
    const size_t lanes = 32;
    const size_t half = dim / 2;
    const size_t groups = tokens * (heads + kv_heads);
    q.parallel_for(sycl::nd_range<1>(groups * lanes, lanes),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t t = item.get_group(0) / (heads + kv_heads);
        const size_t h = item.get_group(0) % (heads + kv_heads);
        const size_t lane = item.get_local_id(0);
        const bool query = h < heads;
        const size_t local_h = query ? h : h - heads;
        const size_t width = heads * dim;
        const size_t kv_width = kv_heads * dim;
        float* x = query ? qbuf + t * width + local_h * dim
                         : kbuf + t * kv_width + local_h * dim;
        for (size_t p = lane; p < half; p += lanes) {
            if (!active[p]) continue;
            const float angle = float(t) * inv_freq[p];
            const float c = sycl::cos(angle);
            const float s = sycl::sin(angle);
            const float a = x[p];
            const float b = x[p + half];
            x[p] = a * c - b * s;
            x[p + half] = b * c + a * s;
        }
    });
}

void launch_attention(sycl::queue& q, const float* qbuf, const float* kbuf, const float* vbuf,
                      const float* gate, float* out,
                      const int* scope_start, const int* scope_end,
                      size_t tokens, size_t state_len,
                      size_t heads, size_t kv_heads, size_t dim,
                      bool full, size_t window) {
    const size_t lanes = 32;
    const size_t groups = tokens * heads;
    const float scale = 1.0f / sycl::sqrt(float(dim));
    const size_t q_width = heads * dim;
    const size_t kv_width = kv_heads * dim;
    const size_t repeat = heads / kv_heads;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    q.parallel_for(sycl::nd_range<1>(groups * lanes, lanes),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t t = item.get_group(0) / heads;
        const size_t h = item.get_group(0) % heads;
        const size_t lane = item.get_local_id(0);
        const size_t kvh = h / repeat;
        const float* qv = qbuf + t * q_width + h * dim;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m = neg_inf;
        float l = 0.0f;

        auto process = [&](size_t start, size_t end) {
            for (size_t k = start; k < end; ++k) {
                const float* kv = kbuf + k * kv_width + kvh * dim;
                float partial = 0.0f;
                for (size_t j = lane, r = 0; j < dim; j += lanes, ++r)
                    partial += qv[j] * kv[j];
                const float dot = sycl::reduce_over_group(item.get_sub_group(), partial, sycl::plus<float>());
                const float score = dot * scale;
                const float* vv = vbuf + k * kv_width + kvh * dim;
                if (score > m) {
                    const float alpha = (m == neg_inf) ? 0.0f : sycl::exp(m - score);
                    l = l * alpha + 1.0f;
                    size_t r = 0;
                    for (size_t j = lane; j < dim; j += lanes, ++r)
                        acc[r] = acc[r] * alpha + vv[j];
                    m = score;
                } else {
                    const float w = sycl::exp(score - m);
                    l += w;
                    size_t r = 0;
                    for (size_t j = lane; j < dim; j += lanes, ++r)
                        acc[r] += w * vv[j];
                }
            }
        };

        if (full) {
            if (t < state_len) {
                process(0, tokens);
            } else {
                const size_t ss = static_cast<size_t>(scope_start[t]);
                const size_t se = static_cast<size_t>(scope_end[t]);
                process(0, state_len);
                process(ss, se);
            }
        } else {
            const size_t start = t + 1 > window ? t + 1 - window : 0;
            process(start, t + 1);
        }
        const float g = 1.0f / (1.0f + sycl::exp(-gate[t * heads + h]));
        const float inv = (l > 0.0f) ? g / l : 0.0f;
        float* dst = out + t * q_width + h * dim;
        size_t r = 0;
        for (size_t j = lane; j < dim; j += lanes, ++r) dst[j] = acc[r] * inv;
    });
}

void launch_gather(sycl::queue& q, const float* src, const int* slots, float* out,
                   size_t count, size_t width) {
    q.parallel_for(sycl::nd_range<1>(count * 32, 32),
                   [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const size_t s = item.get_group(0);
        const size_t lane = item.get_local_id(0);
        const float* row = src + size_t(slots[s]) * width;
        float* dst = out + s * width;
        for (size_t j = lane; j < width; j += 32) dst[j] = row[j];
    });
}

size_t choose_chunk(size_t remaining) {
    static constexpr size_t allowed[] = {256, 128, 64, 32, 16, 8, 5, 4, 3, 2, 1};
    for (size_t n : allowed)
        if (n <= remaining) return n;
    return 1;
}

void write_f32_file(const std::filesystem::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("LFM3: cannot open dump file " + path.string());
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!out) throw std::runtime_error("LFM3: write failed for " + path.string());
}

} // namespace

struct Lfm3Engine::Impl {
    std::string path;
    std::unique_ptr<strata::GgufFile> file;
    sycl::queue queue = make_gpu_queue();
    std::unordered_map<std::string, std::unique_ptr<Weight>> weights;
    std::vector<Layer> layers;
    const Weight* token_embd = nullptr;
    const Weight* output_norm = nullptr;
    const Weight* rope_freqs = nullptr;

    size_t dim = 0, ff = 0, n_layers = 0, heads = 0, kv_heads = 0, head_dim = 0;
    size_t vocab = 0, context_length = 0;
    size_t conv_kernel = 0, window = 0;
    float norm_eps = 0.0f;
    float rope_full = 0.0f, rope_swa = 0.0f;
    size_t active_pairs_full = 0, active_pairs_swa = 0;

    std::optional<DeviceBuffer<float>> inv_freq_full, inv_freq_swa;
    std::optional<DeviceBuffer<int64_t>> active_full, active_swa;

    std::optional<DeviceBuffer<float>> hidden, norm, linear, up, mixout, qbuf, kbuf, vbuf,
        gatebuf, slot_hidden, logits;
    std::optional<DeviceBuffer<int>> tokens_dev, slots_dev, scope_start, scope_end;

    std::filesystem::path dump_logits_dir, dump_hidden_dir;
    std::string current_rid;
    int current_set = 0;
    bool memory_report = false;
    size_t weights_bytes = 0;
    size_t peak_scratch_bytes = 0;

    size_t scratch_bytes() const {
        size_t total = 0;
        auto add = [&](const auto& buf) {
            if (buf) total += buf->size() * sizeof(*buf->data());
        };
        add(hidden); add(norm); add(linear); add(up); add(mixout);
        add(qbuf); add(kbuf); add(vbuf); add(gatebuf); add(slot_hidden); add(logits);
        add(tokens_dev); add(slots_dev); add(scope_start); add(scope_end);
        return total;
    }

    explicit Impl(const std::string& path_) : path(path_) {
        const auto* logits_dir = std::getenv("TINTERO_LFM3_DUMP_LOGITS_DIR");
        if (logits_dir && *logits_dir) dump_logits_dir = logits_dir;
        const auto* hidden_dir = std::getenv("TINTERO_LFM3_DUMP_HIDDEN_DIR");
        if (hidden_dir && *hidden_dir) dump_hidden_dir = hidden_dir;
        const auto* report = std::getenv("TINTERO_LFM3_MEMORY_REPORT");
        memory_report = report && *report && std::string_view(report) != "0";

        file = std::make_unique<strata::GgufFile>(path);
        const auto* arch = file->get("general.architecture");
        if (!arch || arch->type != strata::MetaType::STRING || arch->s != "lfm3")
            throw std::runtime_error("LFM3: expected a GGUF with general.architecture=lfm3");
        if (file->get("split.count") && meta_int(*file, "split.count") > 1)
            throw std::runtime_error("LFM3: split GGUF is not supported");

        n_layers = static_cast<size_t>(meta_int(*file, "lfm3.block_count"));
        dim = static_cast<size_t>(meta_int(*file, "lfm3.embedding_length"));
        ff = static_cast<size_t>(meta_int(*file, "lfm3.feed_forward_length"));
        heads = static_cast<size_t>(meta_int(*file, "lfm3.attention.head_count"));
        head_dim = static_cast<size_t>(meta_int(*file, "lfm3.attention.key_length"));
        const auto value_length = static_cast<size_t>(meta_int(*file, "lfm3.attention.value_length"));
        if (value_length != head_dim) throw std::runtime_error("LFM3: key/value head lengths differ");
        const int64_t context_length_i = meta_int(*file, "lfm3.context_length");
        conv_kernel = static_cast<size_t>(meta_int(*file, "lfm3.shortconv.l_cache"));
        const int64_t window_i = meta_int(*file, "lfm3.attention.sliding_window");
        context_length = static_cast<size_t>(context_length_i);
        window = static_cast<size_t>(window_i);
        norm_eps = static_cast<float>(meta_num(*file, "lfm3.attention.layer_norm_rms_epsilon"));
        rope_full = static_cast<float>(meta_num(*file, "lfm3.rope.freq_base"));
        rope_swa = static_cast<float>(meta_num_or(*file, "lfm3.rope.freq_base_swa", rope_full));
        if (window_i <= 0 || window_i > context_length_i ||
            window_i > static_cast<int64_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("LFM3: invalid lfm3.attention.sliding_window metadata");
        if (!n_layers || !dim || !ff || !heads || !head_dim || !context_length || !conv_kernel ||
            !window || !(norm_eps > 0.0f) || !(rope_full > 0.0f) || !(rope_swa > 0.0f))
            throw std::runtime_error("LFM3: invalid model hyperparameters");
        if (head_dim > 128 || head_dim % 2)
            throw std::runtime_error("LFM3: unsupported head_dim (must be even and <= 128)");

        const auto device = queue.get_device();
        if (!device.is_gpu() || device.get_info<sycl::info::device::vendor_id>() != 0x8086)
            throw std::runtime_error("LFM3: Intel GPU required");
        if (!tintero::intel::supports_subgroup32(device))
            throw std::runtime_error("LFM3: SYCL device lacks 32-lane subgroups");

        // Map every tensor; upload only tensors referenced by the LFM3 text backbone.
        std::unordered_map<std::string, const strata::TensorInfo*> infos;
        for (const auto& t : file->tensors()) infos.emplace(t.name, &t);
        if (infos.find("output.weight") != infos.end())
            throw std::runtime_error("LFM3: unsupported untied output.weight (tied token_embd head required)");
        for (const auto& [name, info] : infos) {
            (void)info;
            if (name.find("shortconv") != std::string::npos &&
                name.find("bias") != std::string::npos)
                throw std::runtime_error("LFM3: unsupported shortconv bias tensor " + name);
        }

        auto upload = [&](const std::string& name) -> const Weight* {
            auto it = weights.find(name);
            if (it != weights.end()) return it->second.get();
            const auto found = infos.find(name);
            if (found == infos.end())
                throw std::runtime_error("LFM3: missing tensor " + name);
            const auto* info = found->second;
            if (info->shape.empty()) throw std::runtime_error("LFM3: tensor has zero dimensions: " + name);
            int elems = 0, bytes = 0;
            if (!strata::block_geometry(info->type, elems, bytes))
                throw std::runtime_error("LFM3: unsupported tensor type for " + name + " (" +
                                         info->type_name() + ")");
            if (info->shape[0] % uint64_t(elems))
                throw std::runtime_error("LFM3: unsupported row width for " + name);
            auto w = std::make_unique<Weight>();
            w->info = info;
            w->host = file->tensor_data(*info);
            w->type = info->type;
            w->width = static_cast<size_t>(info->shape[0]);
            w->rows = 1;
            for (size_t i = 1; i < info->shape.size(); ++i) {
                if (!info->shape[i] || w->rows > std::numeric_limits<size_t>::max() / info->shape[i])
                    throw std::runtime_error("LFM3: invalid tensor shape for " + name);
                w->rows *= static_cast<size_t>(info->shape[i]);
            }
            w->row_bytes = w->width / size_t(elems) * size_t(bytes);
            if (w->rows > std::numeric_limits<size_t>::max() / w->row_bytes)
                throw std::runtime_error("LFM3: tensor size overflow for " + name);
            w->total_bytes = w->rows * w->row_bytes;
            const auto available = file->file_size() - file->data_start();
            if (info->offset > available || w->total_bytes > available - info->offset)
                throw std::runtime_error("LFM3: tensor extends past end of GGUF: " + name);
            w->device.emplace(queue, w->total_bytes);
            queue.memcpy(w->device->data(), w->host, w->total_bytes).wait_and_throw();
            const Weight* ptr = w.get();
            weights.emplace(name, std::move(w));
            return ptr;
        };

        token_embd = upload("token_embd.weight");
        if (token_embd->width != dim)
            throw std::runtime_error("LFM3: token_embd width mismatch");
        if (token_embd->type != qwen4::QUANT_Q8_0 && token_embd->type != qwen4::QUANT_F32)
            throw std::runtime_error("LFM3: token_embd must be Q8_0 or F32");
        if (head_dim * heads != dim) throw std::runtime_error("LFM3: embedding_length != heads*head_dim");
        vocab = token_embd->rows;
        output_norm = upload("output_norm.weight");
        check_vector_weight(*output_norm, dim, "output_norm.weight");

        // The partial-RoPE mask is required: without it every pair would rotate on
        // the full layers and the logits would be silently wrong.
        if (infos.find("rope_freqs.weight") == infos.end())
            throw std::runtime_error("LFM3: rope_freqs.weight is required (partial RoPE mask)");
        rope_freqs = upload("rope_freqs.weight");
        check_vector_weight(*rope_freqs, head_dim / 2, "rope_freqs.weight");

        const auto layer_types_kv = meta_ints(*file, "lfm3.attention.head_count_kv");
        const auto swa_pattern = meta_ints(*file, "lfm3.attention.sliding_window_pattern");
        if (layer_types_kv.size() != n_layers)
            throw std::runtime_error("LFM3: attention.head_count_kv length mismatch");
        if (swa_pattern.size() != n_layers)
            throw std::runtime_error("LFM3: attention.sliding_window_pattern length mismatch");
        kv_heads = 0;
        for (int64_t v : layer_types_kv)
            if (v > 0) {
                kv_heads = static_cast<size_t>(v);
                break;
            }
        if (!kv_heads || heads % kv_heads)
            throw std::runtime_error("LFM3: invalid attention head counts");

        // Determine partial-RoPE active pairs from rope_freqs.weight (full layers only).
        active_pairs_full = head_dim / 2;
        if (rope_freqs) {
            const auto* host = reinterpret_cast<const float*>(rope_freqs->host);
            // Accept only the mask form: a leading run of factor 1.0 (rotating pairs)
            // followed by factors >= 1e10 (disabled pairs). Any other factor would
            // change the frequencies, which this engine does not implement.
            size_t active = 0;
            while (active < head_dim / 2 && host[active] == 1.0f) ++active;
            for (size_t p = active; p < head_dim / 2; ++p)
                if (!(host[p] >= 1e10f))
                    throw std::runtime_error("LFM3: unsupported rope_freqs.weight (expected 1.0 run then >= 1e10)");
            if (!active) throw std::runtime_error("LFM3: rope_freqs.weight disables every RoPE pair");
            active_pairs_full = active;
        }
        active_pairs_swa = head_dim / 2;
        auto make_freq = [&](size_t pairs, bool full) {
            std::vector<float> freq(head_dim / 2, 0.0f);
            std::vector<int64_t> active(head_dim / 2, 0);
            const float base = full ? rope_full : rope_swa;
            const size_t limit = full ? pairs : head_dim / 2;
            for (size_t p = 0; p < limit; ++p) {
                freq[p] = std::pow(base, -float(p) / float(head_dim / 2));
                active[p] = 1;
            }
            return std::make_pair(freq, active);
        };
        auto [freq_full, act_full_v] = make_freq(active_pairs_full, true);
        auto [freq_swa, act_swa_v] = make_freq(active_pairs_swa, false);
        inv_freq_full.emplace(queue, freq_full.size());
        inv_freq_swa.emplace(queue, freq_swa.size());
        active_full.emplace(queue, act_full_v.size());
        active_swa.emplace(queue, act_swa_v.size());
        queue.memcpy(inv_freq_full->data(), freq_full.data(), freq_full.size() * sizeof(float));
        queue.memcpy(inv_freq_swa->data(), freq_swa.data(), freq_swa.size() * sizeof(float));
        queue.memcpy(active_full->data(), act_full_v.data(), act_full_v.size() * sizeof(int64_t));
        queue.memcpy(active_swa->data(), act_swa_v.data(), act_swa_v.size() * sizeof(int64_t));
        queue.wait_and_throw();

        layers.reserve(n_layers);
        for (size_t i = 0; i < n_layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Layer l;
            l.attn_norm = upload(p + "attn_norm.weight");
            l.post_attn_norm = upload(p + "post_attention_norm.weight");
            l.ffn_norm = upload(p + "ffn_norm.weight");
            l.post_ffn_norm = upload(p + "post_ffw_norm.weight");
            check_vector_weight(*l.attn_norm, dim, p + "attn_norm.weight");
            check_vector_weight(*l.post_attn_norm, dim, p + "post_attention_norm.weight");
            check_vector_weight(*l.ffn_norm, dim, p + "ffn_norm.weight");
            check_vector_weight(*l.post_ffn_norm, dim, p + "post_ffw_norm.weight");
            l.ffn_gate = upload(p + "ffn_gate.weight");
            l.ffn_up = upload(p + "ffn_up.weight");
            l.ffn_down = upload(p + "ffn_down.weight");
            check_project_weight(*l.ffn_gate, dim, ff, p + "ffn_gate.weight");
            check_project_weight(*l.ffn_up, dim, ff, p + "ffn_up.weight");
            check_project_weight(*l.ffn_down, ff, dim, p + "ffn_down.weight");

            const int64_t lkv = layer_types_kv[i];
            const bool is_swa = swa_pattern[i] != 0;
            if (lkv == 0) {
                l.kind = Kind::Conv;
                l.conv = upload(p + "shortconv.conv.weight");
                l.in_proj = upload(p + "shortconv.in_proj.weight");
                l.out_proj = upload(p + "shortconv.out_proj.weight");
                check_vector_weight(*l.conv, dim * conv_kernel, p + "shortconv.conv.weight");
                if (l.conv->width != conv_kernel || l.conv->rows != dim)
                    throw std::runtime_error("LFM3: conv weight shape mismatch: " + p + "shortconv.conv.weight");
                check_project_weight(*l.in_proj, dim, 3 * dim, p + "shortconv.in_proj.weight");
                check_project_weight(*l.out_proj, dim, dim, p + "shortconv.out_proj.weight");
            } else {
                if (static_cast<size_t>(lkv) != kv_heads)
                    throw std::runtime_error("LFM3: per-layer KV head count mismatch at layer " + std::to_string(i));
                l.kind = is_swa ? Kind::Swa : Kind::Full;
                l.q = upload(p + "attn_q.weight");
                l.k = upload(p + "attn_k.weight");
                l.v = upload(p + "attn_v.weight");
                l.o = upload(p + "attn_output.weight");
                l.gate = upload(p + "attn_gate.weight");
                l.q_norm = upload(p + "attn_q_norm.weight");
                l.k_norm = upload(p + "attn_k_norm.weight");
                check_project_weight(*l.q, dim, heads * head_dim, p + "attn_q.weight");
                check_project_weight(*l.k, dim, kv_heads * head_dim, p + "attn_k.weight");
                check_project_weight(*l.v, dim, kv_heads * head_dim, p + "attn_v.weight");
                check_project_weight(*l.o, heads * head_dim, dim, p + "attn_output.weight");
                check_project_weight(*l.gate, dim, heads, p + "attn_gate.weight");
                check_vector_weight(*l.q_norm, head_dim, p + "attn_q_norm.weight");
                check_vector_weight(*l.k_norm, head_dim, p + "attn_k_norm.weight");
            }
            layers.push_back(l);
        }
        queue.wait_and_throw();
        weights_bytes = 0;
        for (const auto& [name, w] : weights) weights_bytes += w->total_bytes;
        if (memory_report) {
            const auto& dev = queue.get_device();
            std::cerr << "LFM3 SYCL device=" << dev.get_info<sycl::info::device::name>()
                      << " global_mem_bytes=" << dev.get_info<sycl::info::device::global_mem_size>()
                      << " weights_bytes=" << weights_bytes << '\n';
        }
    }

    void ensure(std::optional<DeviceBuffer<float>>& buf, size_t count) {
        if (buf && buf->size() >= count) return;
        queue.wait_and_throw();
        buf.emplace(queue, count);
    }
    void ensure(std::optional<DeviceBuffer<int>>& buf, size_t count) {
        if (buf && buf->size() >= count) return;
        queue.wait_and_throw();
        buf.emplace(queue, count);
    }

    void project_tokens(const Weight& w, const DeviceBuffer<float>& input, size_t tokens,
                        DeviceBuffer<float>& output) {
        const size_t in_offset = 0;
        project_tokens_raw(w, input.data() + in_offset, tokens, output.data());
    }

    void project_tokens_raw(const Weight& w, const float* input, size_t tokens, float* output) {
        size_t off = 0;
        while (off < tokens) {
            const size_t n = choose_chunk(tokens - off);
            const auto* in_ptr = input + off * w.width;
            auto* out_ptr = output + off * w.rows;
            const std::span<const uint8_t> weights_span{w.data(), w.bytes()};
            if (n == 1) {
                tintero::intel::Routes r{};
                r.count = 1;
                r.separate_inputs = false;
                r.subgroup32 = true;
                r.tokens = 1;
                r.prompt = false;
                r.ids[0] = 0;
                tintero::intel::project_raw(queue, w.type, w.width, weights_span, in_ptr, w.width,
                                             {out_ptr, w.rows}, w.rows, r);
            } else {
                tintero::intel::Routes r{};
                r.count = n;
                r.separate_inputs = true;
                r.subgroup32 = true;
                r.tokens = n;
                r.prompt = true;
                for (size_t i = 0; i < n; ++i) r.ids[i] = 0;
                tintero::intel::project_raw(queue, w.type, w.width, weights_span, in_ptr, n * w.width,
                                             {out_ptr, n * w.rows}, w.rows, r);
            }
            off += n;
        }
    }

    void forward(const std::vector<int>& tokens, int state_len, const std::vector<int>& q_lens,
                 const std::vector<int>& slots, std::vector<float>& logits_out);
};

void Lfm3Engine::Impl::forward(const std::vector<int>& tokens, int state_len_i,
                               const std::vector<int>& q_lens, const std::vector<int>& slots,
                               std::vector<float>& logits_out) {
    const auto forward_start = std::chrono::steady_clock::now();
    const size_t T = tokens.size();
    const size_t S = slots.size();
    const size_t state_len = static_cast<size_t>(state_len_i);
    if (T == 0 || state_len == 0 || state_len > T || S == 0 || S > 256)
        throw std::invalid_argument("LFM3: invalid set dimensions");
    size_t qsum = 0;
    for (int q : q_lens) {
        if (q < 1) throw std::invalid_argument("LFM3: non-positive q_len");
        qsum += static_cast<size_t>(q);
    }
    if (qsum != T - state_len) throw std::invalid_argument("LFM3: q_lens do not partition suffix");
    for (size_t s = 0; s < S; ++s) {
        if (slots[s] < 0 || static_cast<size_t>(slots[s]) < state_len ||
            static_cast<size_t>(slots[s]) >= T)
            throw std::invalid_argument("LFM3: slot outside suffix");
    }

    const size_t linear_cols = std::max(3 * dim, ff);
    ensure(hidden, T * dim);
    ensure(norm, T * dim);
    ensure(linear, T * linear_cols);
    ensure(up, T * ff);
    ensure(mixout, T * dim);
    ensure(qbuf, T * dim);
    ensure(kbuf, T * kv_heads * head_dim);
    ensure(vbuf, T * kv_heads * head_dim);
    ensure(gatebuf, T * heads);
    ensure(slot_hidden, S * dim);
    ensure(logits, S * vocab);
    ensure(tokens_dev, T);
    ensure(slots_dev, S);
    ensure(scope_start, T);
    ensure(scope_end, T);

    const size_t scratch_now = scratch_bytes();
    if (scratch_now > peak_scratch_bytes) peak_scratch_bytes = scratch_now;
    queue.memcpy(tokens_dev->data(), tokens.data(), T * sizeof(int));
    queue.memcpy(slots_dev->data(), slots.data(), S * sizeof(int));
    std::vector<int> starts(T, 0), ends(T, T);
    size_t cursor = state_len;
    for (int q : q_lens) {
        const size_t end = cursor + static_cast<size_t>(q);
        for (size_t t = cursor; t < end; ++t) {
            starts[t] = static_cast<int>(cursor);
            ends[t] = static_cast<int>(end);
        }
        cursor = end;
    }
    queue.memcpy(scope_start->data(), starts.data(), T * sizeof(int));
    queue.memcpy(scope_end->data(), ends.data(), T * sizeof(int));
    queue.wait_and_throw();

    launch_embed(queue, token_embd->data(), token_embd->type, token_embd->row_bytes,
                 tokens_dev->data(), hidden->data(), T, dim);

    const bool dump_hidden = !dump_hidden_dir.empty();
    std::vector<float> hidden_dump;
    auto record_hidden = [&](const float* src) {
        if (!dump_hidden) return;
        launch_gather(queue, src, slots_dev->data(), slot_hidden->data(), S, dim);
        std::vector<float> host(S * dim);
        queue.copy(slot_hidden->data(), host.data(), host.size()).wait_and_throw();
        hidden_dump.insert(hidden_dump.end(), host.begin(), host.end());
    };

    for (size_t li = 0; li < layers.size(); ++li) {
        const Layer& layer = layers[li];
        launch_rms_norm(queue, hidden->data(), reinterpret_cast<const float*>(layer.attn_norm->data()),
                        norm->data(), T, dim, norm_eps);
        if (layer.kind == Kind::Conv) {
            project_tokens_raw(*layer.in_proj, norm->data(), T, linear->data());
            // g = b * x_tilde in norm_ (the in-proj input is no longer needed).
            const size_t row_width = dim;
            float* linear_ptr = linear->data();
            float* norm_ptr = norm->data();
            queue.parallel_for(sycl::range<1>(T * row_width), [=](sycl::id<1> id) {
                const size_t t = id / row_width, c = id % row_width;
                const float* row = linear_ptr + t * (3 * row_width);
                norm_ptr[t * row_width + c] = row[c] * row[2 * row_width + c];
            });
            const auto* gw = reinterpret_cast<const float*>(layer.conv->data());
            const size_t k = conv_kernel;
            const size_t width = dim;
            const float* g_ptr = norm->data();
            const float* linear_ptr2 = linear->data();
            float* qbuf_ptr = qbuf->data();
            queue.parallel_for(sycl::range<1>(T * width), [=](sycl::id<1> id) {
                const size_t t = id / width, c = id % width;
                float sum = 0.0f;
                for (size_t tap = 0; tap < k; ++tap) {
                    const ptrdiff_t s = static_cast<ptrdiff_t>(t) -
                                        static_cast<ptrdiff_t>(k - 1) + static_cast<ptrdiff_t>(tap);
                    if (s >= 0) sum += gw[c * k + tap] * g_ptr[size_t(s) * width + c];
                }
                const float gate_c = linear_ptr2[t * (3 * width) + width + c];
                qbuf_ptr[t * width + c] = gate_c * sum;
            });
            project_tokens_raw(*layer.out_proj, qbuf->data(), T, mixout->data());
        } else {
            project_tokens_raw(*layer.q, norm->data(), T, qbuf->data());
            project_tokens_raw(*layer.k, norm->data(), T, kbuf->data());
            project_tokens_raw(*layer.v, norm->data(), T, vbuf->data());
            project_tokens_raw(*layer.gate, norm->data(), T, gatebuf->data());
            launch_qk_norm(queue, qbuf->data(), kbuf->data(),
                           reinterpret_cast<const float*>(layer.q_norm->data()),
                           reinterpret_cast<const float*>(layer.k_norm->data()),
                           T, heads, kv_heads, head_dim, norm_eps);
            const bool full = layer.kind == Kind::Full;
            const auto& invf = full ? *inv_freq_full : *inv_freq_swa;
            const auto& active = full ? *active_full : *active_swa;
            launch_rope(queue, qbuf->data(), kbuf->data(), invf.data(), active.data(),
                        full ? active_pairs_full : active_pairs_swa,
                        T, heads, kv_heads, head_dim);
            launch_attention(queue, qbuf->data(), kbuf->data(), vbuf->data(), gatebuf->data(),
                             qbuf->data(), scope_start->data(), scope_end->data(),
                             T, state_len, heads, kv_heads, head_dim, full, window);
            project_tokens_raw(*layer.o, qbuf->data(), T, mixout->data());
        }
        launch_rms_norm_add(queue, mixout->data(), hidden->data(),
                            reinterpret_cast<const float*>(layer.post_attn_norm->data()),
                            hidden->data(), T, dim, norm_eps);

        launch_rms_norm(queue, hidden->data(), reinterpret_cast<const float*>(layer.ffn_norm->data()),
                        norm->data(), T, dim, norm_eps);
        project_tokens_raw(*layer.ffn_gate, norm->data(), T, linear->data());
        project_tokens_raw(*layer.ffn_up, norm->data(), T, up->data());
        {
            const size_t count = T * ff;
            float* linear_ptr3 = linear->data();
            const float* up_ptr = up->data();
            queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
                const float x = linear_ptr3[id];
                const float u = up_ptr[id];
                linear_ptr3[id] = (x / (1.0f + sycl::exp(-x))) * u;
            });
        }
        project_tokens_raw(*layer.ffn_down, linear->data(), T, mixout->data());
        launch_rms_norm_add(queue, mixout->data(), hidden->data(),
                            reinterpret_cast<const float*>(layer.post_ffn_norm->data()),
                            hidden->data(), T, dim, norm_eps);

        record_hidden(hidden->data());
    }

    launch_rms_norm(queue, hidden->data(), reinterpret_cast<const float*>(output_norm->data()),
                    norm->data(), T, dim, norm_eps);
    record_hidden(norm->data());

    launch_gather(queue, norm->data(), slots_dev->data(), slot_hidden->data(), S, dim);
    project_tokens_raw(*token_embd, slot_hidden->data(), S, logits->data());

    const size_t total_logits = S * vocab;
    std::vector<float> host_logits(total_logits);
    queue.copy(logits->data(), host_logits.data(), total_logits).wait_and_throw();

    if (!dump_logits_dir.empty()) {
        std::filesystem::create_directories(dump_logits_dir);
        const auto p = dump_logits_dir / ("set-" + current_rid + "-" + std::to_string(current_set) + ".f32");
        write_f32_file(p, host_logits);
    }
    if (dump_hidden) {
        std::filesystem::create_directories(dump_hidden_dir);
        const auto p = dump_hidden_dir / ("hidden-" + current_rid + "-" + std::to_string(current_set) + ".f32");
        write_f32_file(p, hidden_dump);
    }
    if (memory_report) {
        const double set_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - forward_start).count();
        std::cerr << "LFM3 SET rid=" << current_rid << " set=" << current_set
                  << " tokens=" << T << " slots=" << S << " set_ms=" << set_ms
                  << " scratch_bytes=" << peak_scratch_bytes
                  << " weights_bytes=" << weights_bytes
                  << " total_device_bytes=" << (peak_scratch_bytes + weights_bytes)
                  << '\n';
    }
    logits_out = std::move(host_logits);
}

// ---------------------------------------------------------------------------

Lfm3Engine::Lfm3Engine(const std::string& model_path) : impl_(std::make_unique<Impl>(model_path)) {}
Lfm3Engine::~Lfm3Engine() = default;

int Lfm3Engine::context_length_from_gguf(const std::string& model_path) {
    strata::GgufFile file(model_path);
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->type != strata::MetaType::STRING || arch->s != "lfm3")
        throw std::runtime_error("LFM3: expected a GGUF with general.architecture=lfm3");
    const int64_t ctx = meta_int(file, "lfm3.context_length");
    if (ctx <= 0 || ctx > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("LFM3: invalid lfm3.context_length metadata");
    return static_cast<int>(ctx);
}

int Lfm3Engine::vocab() const { return static_cast<int>(impl_->vocab); }
int Lfm3Engine::context() const { return static_cast<int>(impl_->context_length); }
int Lfm3Engine::layers() const { return static_cast<int>(impl_->n_layers); }
int Lfm3Engine::parameters_width() const { return static_cast<int>(impl_->dim); }

void Lfm3Engine::score_set(const std::string& rid, int set_index,
                           const std::vector<int>& tokens, int state_len,
                           const std::vector<int>& q_lens,
                           const std::vector<int>& slots,
                           const std::vector<std::vector<int>>& candidate_ids,
                           int vocab_in,
                           std::vector<std::vector<float>>& logits_out) {
    if (vocab_in != vocab()) throw std::invalid_argument("LFM3: vocabulary mismatch");
    if (slots.size() != candidate_ids.size()) throw std::invalid_argument("LFM3: slot/candidate mismatch");
    impl_->current_rid = rid;
    impl_->current_set = set_index;
    std::vector<float> full;
    impl_->forward(tokens, state_len, q_lens, slots, full);
    if (full.size() != slots.size() * impl_->vocab)
        throw std::runtime_error("LFM3: short logits buffer");
    logits_out.clear();
    logits_out.reserve(slots.size());
    for (size_t s = 0; s < slots.size(); ++s) {
        std::vector<float> row;
        row.reserve(candidate_ids[s].size());
        const float* base = full.data() + s * impl_->vocab;
        for (int id : candidate_ids[s]) {
            if (id < 0 || static_cast<size_t>(id) >= impl_->vocab)
                throw std::runtime_error("LFM3: candidate id out of range");
            row.push_back(base[id]);
        }
        logits_out.push_back(std::move(row));
    }
}

} // namespace tintero::lfm3
