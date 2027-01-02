#include "vision_encoder.hpp"

#include "../ik2/gguf_reader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {
namespace {

void check_cuda(cudaError_t st, const char* what) {
    if (st != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(st));
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(st)) + ")");
}

float f16_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

float bf16_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

int64_t meta_int(const strata::GgufFile& gg, const char* key, int64_t fallback = -1) {
    const auto* v = gg.get(key);
    if (!v || !v->is_num()) return fallback;
    return static_cast<int64_t>(v->num());
}

std::string meta_str(const strata::GgufFile& gg, const char* key) {
    const auto* v = gg.get(key);
    return v && v->type == strata::MetaType::STRING ? v->s : std::string();
}

std::vector<float> meta_f32s(const strata::GgufFile& gg, const char* key) {
    strata::MetaValue full;
    if (!gg.get_full(key, full) || full.type != strata::MetaType::ARRAY) return {};
    std::vector<float> out;
    out.reserve(full.items.size());
    for (const auto& item : full.items) out.push_back(static_cast<float>(item.num()));
    return out;
}

struct DeviceBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DeviceBuf() = default;
    explicit DeviceBuf(size_t n) { alloc(n); }
    ~DeviceBuf() { reset(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    void reset() {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
    }
    void alloc(size_t n) {
        reset();
        bytes = n;
        if (n) check_cuda(cudaMalloc(&ptr, n), "cudaMalloc");
    }
    template <class T>
    T* as() { return static_cast<T*>(ptr); }
};

void upload_f32(const strata::GgufFile& gg, const strata::TensorInfo& t, DeviceBuf& dst) {
    const uint8_t* src = gg.tensor_data(t);
    const size_t n = t.elements();
    std::vector<float> host(n);
    if (t.type == 0) {
        std::memcpy(host.data(), src, n * 4);
    } else if (t.type == 1) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) host[i] = f16_to_f32(h[i]);
    } else if (t.type == 30) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) host[i] = bf16_to_f32(b[i]);
    } else {
        throw std::runtime_error("vision tensor " + t.name + " is not F16/F32/BF16");
    }
    dst.alloc(n * 4);
    check_cuda(cudaMemcpy(dst.ptr, host.data(), n * 4, cudaMemcpyHostToDevice), "upload f32");
}

const strata::TensorInfo& need(const strata::GgufFile& gg, const std::string& name) {
    const auto* t = gg.find(name);
    if (!t) throw std::runtime_error("mmproj is missing " + name);
    return *t;
}

__global__ void add_bias_f32(float* x, const float* bias, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = rows * cols;
    if (i < n) x[i] += bias[i % cols];
}

__global__ void add_f32(float* x, const float* y, size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void layer_norm_kernel(const float* x, const float* w, const float* b, float* y,
                                  int rows, int cols, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + size_t(row) * cols;
    float* yr = y + size_t(row) * cols;
    float mean = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) mean += xr[i];
    __shared__ float buf[32];
    for (int offset = 16; offset > 0; offset >>= 1) mean += __shfl_down_sync(0xffffffff, mean, offset);
    if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = mean;
    __syncthreads();
    if (threadIdx.x < 32) {
        mean = threadIdx.x < (blockDim.x + 31) / 32 ? buf[threadIdx.x] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) mean += __shfl_down_sync(0xffffffff, mean, offset);
    }
    __shared__ float s_mean, s_inv;
    if (threadIdx.x == 0) s_mean = mean / cols;
    __syncthreads();
    float var = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float d = xr[i] - s_mean;
        var += d * d;
    }
    for (int offset = 16; offset > 0; offset >>= 1) var += __shfl_down_sync(0xffffffff, var, offset);
    if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        var = threadIdx.x < (blockDim.x + 31) / 32 ? buf[threadIdx.x] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) var += __shfl_down_sync(0xffffffff, var, offset);
    }
    if (threadIdx.x == 0) s_inv = rsqrtf(var / cols + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        yr[i] = (xr[i] - s_mean) * s_inv * w[i] + b[i];
}

__global__ void gelu_tanh_kernel(float* x, size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

__global__ void im2col_patch_kernel(const float* img, float* col, int width, int height,
                                    int patch, int grid_w, int grid_h) {
    const int patches = grid_w * grid_h;
    const int k = 3 * patch * patch;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= patches * k) return;
    const int p = i / k;
    const int kk = i % k;
    const int kw = kk % patch;
    const int kh = (kk / patch) % patch;
    const int ic = kk / (patch * patch);
    const int px = p % grid_w;
    const int py = p / grid_w;
    const int x = px * patch + kw;
    const int y = py * patch + kh;
    col[size_t(p) * k + kk] = img[(ic * height + y) * width + x];
}

__global__ void raster_to_merge_kernel(const float* raster, float* merged, int grid_w, int grid_h, int dim) {
    const int tokens = grid_w * grid_h;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * dim) return;
    const int tok = i / dim;
    const int c = i % dim;
    const int merge_w = grid_w / 2;
    const int block = tok / 4;
    const int inner = tok % 4;
    const int by = block / merge_w;
    const int bx = block % merge_w;
    const int py = by * 2 + inner / 2;
    const int px = bx * 2 + inner % 2;
    merged[i] = raster[(size_t(py) * grid_w + px) * dim + c];
}

__global__ void rope_vision_kernel(float* qk, const int* pos_y, const int* pos_x, int tokens,
                                   int heads, int dim, float theta_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = tokens * heads * (dim / 2);
    if (i >= n) return;
    const int pair = i % (dim / 2);
    const int head = (i / (dim / 2)) % heads;
    const int tok = i / ((dim / 2) * heads);
    const int sections = dim / 4;  // d_head/4 * 2? wait: sections are d_head/4 each, 4 sections, n_dims = d_head/2
    // Vision RoPE: n_dims = dim/2, sections = {dim/4, dim/4, dim/4, dim/4} but those count pairs?
    // llama.cpp: n_dims = d_head/2 for vision, sections [d_head/4 x 4], sect_dims = d_head.
    // pair index 0..dim/2-1. sector = pair % sect_dims.
    const int sect_dims = dim;  // 4 * (dim/4)
    const int sector = pair % sect_dims;
    const int sec0 = dim / 4;
    float theta_base;
    if (sector < sec0) theta_base = float(pos_y[tok]);
    else if (sector < sec0 * 2) theta_base = float(pos_x[tok]);
    else if (sector < sec0 * 3) theta_base = float(pos_y[tok]);
    else theta_base = float(pos_x[tok]);
    // Independent sections reset theta at each section start. Frequency index inside the section:
    int local = sector;
    if (sector >= sec0 * 3) local = sector - sec0 * 3;
    else if (sector >= sec0 * 2) local = sector - sec0 * 2;
    else if (sector >= sec0) local = sector - sec0;
    const float freq = powf(theta_scale, float(local));  // theta_scale = freq_base^(-2/n_dims)? 
    // Standard: theta_scale = freq_base ^ (-2/n_dims), n_dims = dim/2, so -2/(dim/2) = -4/dim.
    // After `local` steps, freq = theta_scale^local, matching ggml_mrope_cache_init which multiplies
    // theta_t/h/w/e by theta_scale each pair, resetting at section starts.
    const float theta = theta_base * freq;
    const float c = cosf(theta), s = sinf(theta);
    float* row = qk + (size_t(tok) * heads + head) * dim;
    const int n_offset = dim / 2;
    const float x0 = row[pair];
    const float x1 = row[pair + n_offset];
    row[pair] = x0 * c - x1 * s;
    row[pair + n_offset] = x0 * s + x1 * c;
}

// The kernel above used a wrong frequency formula. Keep a second kernel that matches ggml.
__global__ void rope_vision_ggml_kernel(float* qk, const int* pos_y, const int* pos_x, int tokens,
                                        int heads, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = dim / 2;
    const int n = tokens * heads * pairs;
    if (i >= n) return;
    const int pair = i % pairs;
    const int head = (i / pairs) % heads;
    const int tok = i / (pairs * heads);
    const int n_dims = dim / 2;
    const float theta_scale = powf(10000.f, -2.0f / n_dims);
    const int sections[4] = {dim / 4, dim / 4, dim / 4, dim / 4};
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w = sections[1] + sections[0];
    const int sec_e = sections[2] + sec_w;
    const int sector = pair % sect_dims;
    int local = sector;
    float p;
    if (sector < sections[0]) {
        p = float(pos_y[tok]);
        local = sector;
    } else if (sector < sec_w) {
        p = float(pos_x[tok]);
        local = sector - sections[0];
    } else if (sector < sec_w + sections[2]) {
        p = float(pos_y[tok]);
        local = sector - sec_w;
    } else {
        p = float(pos_x[tok]);
        local = sector - sec_e;
    }
    float theta = p;
    for (int k = 0; k < local; ++k) theta *= theta_scale;
    // ggml starts theta = p and multiplies by theta_scale AFTER writing the pair, so pair local uses
    // p * theta_scale^local. The loop above does that.
    const float c = cosf(theta), s = sinf(theta);
    float* row = qk + (size_t(tok) * heads + head) * dim;
    const float x0 = row[pair];
    const float x1 = row[pair + n_dims];
    row[pair] = x0 * c - x1 * s;
    row[pair + n_dims] = x0 * s + x1 * c;
}

__global__ void extract_head_kernel(const float* src, float* dst, int tokens, int heads, int dim, int head) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * dim) return;
    const int tok = i / dim;
    const int c = i % dim;
    dst[i] = src[(size_t(tok) * heads + head) * dim + c];
}

__global__ void scatter_head_kernel(const float* src, float* dst, int tokens, int heads, int dim, int head) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * dim) return;
    const int tok = i / dim;
    const int c = i % dim;
    dst[(size_t(tok) * heads + head) * dim + c] = src[i];
}

__global__ void softmax_rows_kernel(float* scores, int n, float scale) {
    const int row = blockIdx.x;
    if (row >= n) return;
    float* r = scores + size_t(row) * n;
    float m = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i] * scale);
    for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, offset));
    __shared__ float buf[32];
    if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < (blockDim.x + 31) / 32 ? buf[threadIdx.x] : -1e30f;
        for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, offset));
    }
    __shared__ float s_max, s_sum;
    if (threadIdx.x == 0) s_max = m;
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(r[i] * scale - s_max);
        r[i] = e;
        sum += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffff, sum, offset);
    if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = threadIdx.x < (blockDim.x + 31) / 32 ? buf[threadIdx.x] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (threadIdx.x == 0) s_sum = sum;
    __syncthreads();
    const float inv = s_sum > 0.f ? 1.f / s_sum : 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}

void attention_heads(cublasHandle_t cublas, const float* q, const float* k, const float* v, float* out,
                     int tokens, int heads, int dim, float scale, float* qh, float* kh, float* vh,
                     float* scores, float* oh) {
    const int hd = tokens * dim;
    const float alpha = 1.f, beta = 0.f;
    for (int head = 0; head < heads; ++head) {
        extract_head_kernel<<<(hd + 255) / 256, 256>>>(q, qh, tokens, heads, dim, head);
        extract_head_kernel<<<(hd + 255) / 256, 256>>>(k, kh, tokens, heads, dim, head);
        extract_head_kernel<<<(hd + 255) / 256, 256>>>(v, vh, tokens, heads, dim, head);
        check_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, tokens, tokens, dim, &alpha, kh, dim, qh, dim,
                                 &beta, scores, tokens),
                     "vision attn qk");
        softmax_rows_kernel<<<tokens, 256>>>(scores, tokens, scale);
        check_cublas(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, tokens, tokens, &alpha, vh, dim, scores,
                                 tokens, &beta, oh, dim),
                     "vision attn ov");
        scatter_head_kernel<<<(hd + 255) / 256, 256>>>(oh, out, tokens, heads, dim, head);
    }
}

__global__ void flash_attn_kernel(const float* q, const float* k, const float* v, float* out,
                                  int tokens, int heads, int dim, float scale) {
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    if (tok >= tokens || head >= heads) return;
    const float* qh = q + (size_t(tok) * heads + head) * dim;
    float* oh = out + (size_t(tok) * heads + head) * dim;
    extern __shared__ float smem[];
    float* acc = smem;  // dim
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc[i] = 0.f;
    __shared__ float m_i, l_i, m_new, alpha, beta, p;
    if (threadIdx.x == 0) {
        m_i = -1e30f;
        l_i = 0.f;
    }
    __syncthreads();
    for (int t = 0; t < tokens; ++t) {
        const float* kh = k + (size_t(t) * heads + head) * dim;
        float dot = 0.f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) dot += qh[i] * kh[i];
        for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_down_sync(0xffffffff, dot, offset);
        __shared__ float red[32];
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            dot = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
            for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (threadIdx.x == 0) {
            const float score = dot * scale;
            m_new = fmaxf(m_i, score);
            alpha = expf(m_i - m_new);
            beta = expf(score - m_new);
            p = beta;
            l_i = l_i * alpha + beta;
            m_i = m_new;
        }
        __syncthreads();
        const float* vh = v + (size_t(t) * heads + head) * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) acc[i] = acc[i] * alpha + p * vh[i];
        __syncthreads();
    }
    const float inv = l_i > 0.f ? 1.f / l_i : 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) oh[i] = acc[i] * inv;
}

void gemm_f32(cublasHandle_t cublas, int n, int m, int k, const float* w, const float* x, float* y) {
    // y[m, n] = x[m, k] * W[n, k]^T. Weights stored as GGUF [k, n] with k fastest = column-major [k, n].
    const float alpha = 1.f, beta = 0.f;
    check_cublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, k, x, k, &beta, y, n),
                 "vision gemm");
}

}  // namespace

struct VisionEncoder::Impl {
    VisionPrepConfig prep;
    int n_embd = 1152;
    int n_ff = 4304;
    int n_head = 16;
    int n_layer = 27;
    int patch = 16;
    int merge = 2;
    int proj = 2048;
    int pos_side = 0;
    float eps = 1e-6f;
    size_t weights = 0;
    size_t work = 0;

    DeviceBuf patch0, patch1, patch_bias, pos_embd, post_w, post_b;
    DeviceBuf mm0_w, mm0_b, mm1_w, mm1_b;
    struct Layer {
        DeviceBuf ln1_w, ln1_b, qkv_w, qkv_b, o_w, o_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
    };
    std::vector<Layer> layers;
    cublasHandle_t cublas = nullptr;
    DeviceBuf img, col, hidden, norm, qkv, attn, ff, merged, pos_interp, pos_merge;
    DeviceBuf attn_q, attn_k, attn_v, attn_scores, attn_out;
    DeviceBuf pos_y, pos_x;

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
    }
};

VisionEncoder::VisionEncoder(const std::string& mmproj, int max_tokens) : impl_(std::make_unique<Impl>()) {
    strata::GgufFile gg(mmproj);
    if (meta_str(gg, "clip.projector_type") != "qwen3vl_merger")
        throw std::runtime_error("internal vision encoder requires clip.projector_type=qwen3vl_merger");
    auto& m = *impl_;
    m.n_layer = int(meta_int(gg, "clip.vision.block_count", 27));
    m.n_embd = int(meta_int(gg, "clip.vision.embedding_length", 1152));
    m.n_ff = int(meta_int(gg, "clip.vision.feed_forward_length", 4304));
    m.n_head = int(meta_int(gg, "clip.vision.attention.head_count", 16));
    m.patch = int(meta_int(gg, "clip.vision.patch_size", 16));
    m.merge = int(meta_int(gg, "clip.vision.spatial_merge_size", 2));
    m.proj = int(meta_int(gg, "clip.vision.projection_dim", 2048));
    if (m.merge != 2 || m.proj != 2048 || m.n_embd % m.n_head)
        throw std::runtime_error("unsupported Qwen4 vision geometry");
    const int patch_area = m.patch * m.patch * m.merge * m.merge;
    m.prep.patch_size = m.patch;
    m.prep.merge = m.merge;
    m.prep.min_tokens = 8;
    m.prep.max_tokens = max_tokens > 0 ? max_tokens : 4096;
    const int64_t min_px = meta_int(gg, "clip.vision.image_min_pixels", -1);
    const int64_t max_px = meta_int(gg, "clip.vision.image_max_pixels", -1);
    if (min_px > 0) m.prep.min_tokens = int(min_px / patch_area);
    if (max_tokens <= 0 && max_px > 0) m.prep.max_tokens = int(max_px / patch_area);
    auto mean = meta_f32s(gg, "clip.vision.image_mean");
    auto stdv = meta_f32s(gg, "clip.vision.image_std");
    if (mean.size() >= 3 && stdv.size() >= 3) {
        for (int i = 0; i < 3; ++i) {
            m.prep.mean[i] = mean[i];
            m.prep.std[i] = stdv[i];
        }
    }
    const auto* eps = gg.get("clip.vision.attention.layer_norm_epsilon");
    if (eps && eps->is_num()) m.eps = float(eps->num());

    upload_f32(gg, need(gg, "v.patch_embd.weight"), m.patch0);
    upload_f32(gg, need(gg, "v.patch_embd.weight.1"), m.patch1);
    upload_f32(gg, need(gg, "v.patch_embd.bias"), m.patch_bias);
    const auto& pos = need(gg, "v.position_embd.weight");
    upload_f32(gg, pos, m.pos_embd);
    m.pos_side = int(std::lround(std::sqrt(double(pos.shape.size() > 1 ? pos.shape[1] : pos.elements() / m.n_embd))));
    if (gg.find("v.post_ln.weight")) {
        upload_f32(gg, need(gg, "v.post_ln.weight"), m.post_w);
        upload_f32(gg, need(gg, "v.post_ln.bias"), m.post_b);
    }
    upload_f32(gg, need(gg, "mm.0.weight"), m.mm0_w);
    upload_f32(gg, need(gg, "mm.0.bias"), m.mm0_b);
    upload_f32(gg, need(gg, "mm.2.weight"), m.mm1_w);
    upload_f32(gg, need(gg, "mm.2.bias"), m.mm1_b);

    m.layers.resize(m.n_layer);
    for (int il = 0; il < m.n_layer; ++il) {
        auto name = [&](const char* stem, const char* wb) {
            return "v.blk." + std::to_string(il) + "." + stem + "." + wb;
        };
        auto& L = m.layers[il];
        upload_f32(gg, need(gg, name("ln1", "weight")), L.ln1_w);
        upload_f32(gg, need(gg, name("ln1", "bias")), L.ln1_b);
        upload_f32(gg, need(gg, name("attn_qkv", "weight")), L.qkv_w);
        upload_f32(gg, need(gg, name("attn_qkv", "bias")), L.qkv_b);
        upload_f32(gg, need(gg, name("attn_out", "weight")), L.o_w);
        upload_f32(gg, need(gg, name("attn_out", "bias")), L.o_b);
        upload_f32(gg, need(gg, name("ln2", "weight")), L.ln2_w);
        upload_f32(gg, need(gg, name("ln2", "bias")), L.ln2_b);
        upload_f32(gg, need(gg, name("ffn_up", "weight")), L.up_w);
        upload_f32(gg, need(gg, name("ffn_up", "bias")), L.up_b);
        upload_f32(gg, need(gg, name("ffn_down", "weight")), L.down_w);
        upload_f32(gg, need(gg, name("ffn_down", "bias")), L.down_b);
        m.weights += L.ln1_w.bytes + L.ln1_b.bytes + L.qkv_w.bytes + L.qkv_b.bytes + L.o_w.bytes + L.o_b.bytes +
                     L.ln2_w.bytes + L.ln2_b.bytes + L.up_w.bytes + L.up_b.bytes + L.down_w.bytes + L.down_b.bytes;
    }
    m.weights += m.patch0.bytes + m.patch1.bytes + m.patch_bias.bytes + m.pos_embd.bytes + m.post_w.bytes +
                 m.post_b.bytes + m.mm0_w.bytes + m.mm0_b.bytes + m.mm1_w.bytes + m.mm1_b.bytes;
    check_cublas(cublasCreate(&m.cublas), "cublasCreate vision");
}

VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::projection_dim() const { return impl_->proj; }
int VisionEncoder::max_tokens() const { return impl_->prep.max_tokens; }
size_t VisionEncoder::weight_bytes() const { return impl_->weights; }
size_t VisionEncoder::work_bytes() const { return impl_->work; }

void VisionEncoder::warmup() {
    // Allocate work buffers for the largest square picture under the token cap.
    const int side_tokens = int(std::sqrt(double(impl_->prep.max_tokens)));
    const int side = std::max(impl_->patch * impl_->merge, side_tokens * impl_->patch * impl_->merge);
    VisionImage img;
    img.width = side;
    img.height = side;
    img.chw.assign(size_t(side) * side * 3, 0.f);
    // encode_file needs a real file; run the device path through a synthetic encode.
    auto& m = *impl_;
    const int grid_w = img.width / m.patch, grid_h = img.height / m.patch;
    const int patches = grid_w * grid_h;
    m.img.alloc(img.chw.size() * 4);
    m.col.alloc(size_t(patches) * 3 * m.patch * m.patch * 2);
    m.hidden.alloc(size_t(patches) * m.n_embd * 4);
    m.work = m.img.bytes + m.col.bytes + m.hidden.bytes;
}

VisionEncodeResult VisionEncoder::encode_file(const std::string& path) {
    auto& m = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    VisionImage image = vision_preprocess_file(path, m.prep);
    const int grid_w = image.width / m.patch;
    const int grid_h = image.height / m.patch;
    if (grid_w % 2 || grid_h % 2) throw std::runtime_error("vision grid is not divisible by the 2x2 merger");
    const int patches = grid_w * grid_h;
    const int tokens = patches / 4;
    const int dim = m.n_embd;
    const int heads = m.n_head;
    const int d_head = dim / heads;
    const int k_patch = 3 * m.patch * m.patch;

    m.img.alloc(image.chw.size() * 4);
    check_cuda(cudaMemcpy(m.img.ptr, image.chw.data(), image.chw.size() * 4, cudaMemcpyHostToDevice), "upload image");
    m.col.alloc(size_t(patches) * k_patch * 4);
    im2col_patch_kernel<<<(patches * k_patch + 255) / 256, 256>>>(m.img.as<float>(), m.col.as<float>(), image.width,
                                                                image.height, m.patch, grid_w, grid_h);

    DeviceBuf patch_a(size_t(patches) * dim * 4), patch_b(size_t(patches) * dim * 4);
    gemm_f32(m.cublas, dim, patches, k_patch, m.patch0.as<float>(), m.col.as<float>(), patch_a.as<float>());
    gemm_f32(m.cublas, dim, patches, k_patch, m.patch1.as<float>(), m.col.as<float>(), patch_b.as<float>());
    add_f32<<<(size_t(patches) * dim + 255) / 256, 256>>>(patch_a.as<float>(), patch_b.as<float>(),
                                                        size_t(patches) * dim);
    add_bias_f32<<<(patches * dim + 255) / 256, 256>>>(patch_a.as<float>(), m.patch_bias.as<float>(), patches, dim);

    // Interpolate learned positions on the host, then merge 2x2 like the patch tokens.
    std::vector<float> pos_host(size_t(patches) * dim);
    std::vector<float> table(m.pos_embd.bytes / 4);
    check_cuda(cudaMemcpy(table.data(), m.pos_embd.ptr, m.pos_embd.bytes, cudaMemcpyDeviceToHost), "download pos");
    const int src_h = m.pos_side, src_w = m.pos_side;
    const float sf0 = grid_w > 1 && src_w > 1 ? float(grid_w - 1) / float(src_w - 1) : float(grid_w) / src_w;
    const float sf1 = grid_h > 1 && src_h > 1 ? float(grid_h - 1) / float(src_h - 1) : float(grid_h) / src_h;
    for (int y = 0; y < grid_h; ++y) {
        const float fy = float(y) / sf1;
        int y0 = int(std::floor(fy)), y1 = y0 + 1;
        y0 = std::max(0, std::min(y0, src_h - 1));
        y1 = std::max(0, std::min(y1, src_h - 1));
        float dy = fy - float(y0);
        dy = std::max(0.f, std::min(dy, 1.f));
        for (int x = 0; x < grid_w; ++x) {
            const float fx = float(x) / sf0;
            int x0 = int(std::floor(fx)), x1 = x0 + 1;
            x0 = std::max(0, std::min(x0, src_w - 1));
            x1 = std::max(0, std::min(x1, src_w - 1));
            float dx = fx - float(x0);
            dx = std::max(0.f, std::min(dx, 1.f));
            float* dst = pos_host.data() + (size_t(y) * grid_w + x) * dim;
            const float* p00 = table.data() + (size_t(y0) * src_w + x0) * dim;
            const float* p01 = table.data() + (size_t(y0) * src_w + x1) * dim;
            const float* p10 = table.data() + (size_t(y1) * src_w + x0) * dim;
            const float* p11 = table.data() + (size_t(y1) * src_w + x1) * dim;
            for (int c = 0; c < dim; ++c) {
                const float a0 = p00[c] * (1 - dx) + p01[c] * dx;
                const float a1 = p10[c] * (1 - dx) + p11[c] * dx;
                dst[c] = a0 * (1 - dy) + a1 * dy;
            }
        }
    }
    m.pos_interp.alloc(pos_host.size() * 4);
    check_cuda(cudaMemcpy(m.pos_interp.ptr, pos_host.data(), pos_host.size() * 4, cudaMemcpyHostToDevice), "upload pos");
    add_f32<<<(size_t(patches) * dim + 255) / 256, 256>>>(patch_a.as<float>(), m.pos_interp.as<float>(),
                                                        size_t(patches) * dim);

    m.hidden.alloc(size_t(patches) * dim * 4);
    raster_to_merge_kernel<<<(patches * dim + 255) / 256, 256>>>(patch_a.as<float>(), m.hidden.as<float>(), grid_w,
                                                               grid_h, dim);

    std::vector<int> hy(patches), hx(patches);
    int ptr = 0;
    for (int ty = 0; ty < grid_h / 2; ++ty)
        for (int tx = 0; tx < grid_w / 2; ++tx)
            for (int iy = 0; iy < 2; ++iy)
                for (int ix = 0; ix < 2; ++ix) {
                    hy[ptr] = ty * 2 + iy;
                    hx[ptr] = tx * 2 + ix;
                    ++ptr;
                }
    m.pos_y.alloc(patches * 4);
    m.pos_x.alloc(patches * 4);
    check_cuda(cudaMemcpy(m.pos_y.ptr, hy.data(), patches * 4, cudaMemcpyHostToDevice), "pos y");
    check_cuda(cudaMemcpy(m.pos_x.ptr, hx.data(), patches * 4, cudaMemcpyHostToDevice), "pos x");

    m.norm.alloc(size_t(patches) * dim * 4);
    m.qkv.alloc(size_t(patches) * dim * 3 * 4);
    m.attn.alloc(size_t(patches) * dim * 4);
    m.ff.alloc(size_t(patches) * m.n_ff * 4);
    m.attn_q.alloc(size_t(patches) * d_head * 4);
    m.attn_k.alloc(size_t(patches) * d_head * 4);
    m.attn_v.alloc(size_t(patches) * d_head * 4);
    m.attn_out.alloc(size_t(patches) * d_head * 4);
    m.attn_scores.alloc(size_t(patches) * patches * 4);
    for (int il = 0; il < m.n_layer; ++il) {
        auto& L = m.layers[il];
        layer_norm_kernel<<<patches, 256>>>(m.hidden.as<float>(), L.ln1_w.as<float>(), L.ln1_b.as<float>(),
                                            m.norm.as<float>(), patches, dim, m.eps);
        gemm_f32(m.cublas, dim * 3, patches, dim, L.qkv_w.as<float>(), m.norm.as<float>(), m.qkv.as<float>());
        add_bias_f32<<<(patches * dim * 3 + 255) / 256, 256>>>(m.qkv.as<float>(), L.qkv_b.as<float>(), patches,
                                                             dim * 3);
        float* q = m.qkv.as<float>();
        float* k = q + size_t(patches) * dim;
        float* v = k + size_t(patches) * dim;
        // QKV is stored as [patches, 3*dim] with q,k,v contiguous per token, not three planes.
        // The GEMM wrote rows of 3*dim. Split into planes for attention.
        DeviceBuf qplane(size_t(patches) * dim * 4), kplane(size_t(patches) * dim * 4),
            vplane(size_t(patches) * dim * 4);
        // Split on device with a small kernel via strided copy: use cudaMemcpy2D.
        check_cuda(cudaMemcpy2D(qplane.ptr, dim * 4, m.qkv.ptr, dim * 3 * 4, dim * 4, patches, cudaMemcpyDeviceToDevice),
                   "split q");
        check_cuda(cudaMemcpy2D(kplane.ptr, dim * 4, static_cast<char*>(m.qkv.ptr) + dim * 4, dim * 3 * 4, dim * 4,
                                patches, cudaMemcpyDeviceToDevice),
                   "split k");
        check_cuda(cudaMemcpy2D(vplane.ptr, dim * 4, static_cast<char*>(m.qkv.ptr) + dim * 8, dim * 3 * 4, dim * 4,
                                patches, cudaMemcpyDeviceToDevice),
                   "split v");
        rope_vision_ggml_kernel<<<(patches * heads * (d_head / 2) + 255) / 256, 256>>>(
            qplane.as<float>(), m.pos_y.as<int>(), m.pos_x.as<int>(), patches, heads, d_head);
        rope_vision_ggml_kernel<<<(patches * heads * (d_head / 2) + 255) / 256, 256>>>(
            kplane.as<float>(), m.pos_y.as<int>(), m.pos_x.as<int>(), patches, heads, d_head);
        attention_heads(m.cublas, qplane.as<float>(), kplane.as<float>(), vplane.as<float>(), m.attn.as<float>(),
                        patches, heads, d_head, 1.f / std::sqrt(float(d_head)), m.attn_q.as<float>(),
                        m.attn_k.as<float>(), m.attn_v.as<float>(), m.attn_scores.as<float>(), m.attn_out.as<float>());
        gemm_f32(m.cublas, dim, patches, dim, L.o_w.as<float>(), m.attn.as<float>(), m.norm.as<float>());
        add_bias_f32<<<(patches * dim + 255) / 256, 256>>>(m.norm.as<float>(), L.o_b.as<float>(), patches, dim);
        add_f32<<<(size_t(patches) * dim + 255) / 256, 256>>>(m.hidden.as<float>(), m.norm.as<float>(),
                                                            size_t(patches) * dim);

        layer_norm_kernel<<<patches, 256>>>(m.hidden.as<float>(), L.ln2_w.as<float>(), L.ln2_b.as<float>(),
                                            m.norm.as<float>(), patches, dim, m.eps);
        gemm_f32(m.cublas, m.n_ff, patches, dim, L.up_w.as<float>(), m.norm.as<float>(), m.ff.as<float>());
        add_bias_f32<<<(patches * m.n_ff + 255) / 256, 256>>>(m.ff.as<float>(), L.up_b.as<float>(), patches, m.n_ff);
        gelu_tanh_kernel<<<(size_t(patches) * m.n_ff + 255) / 256, 256>>>(m.ff.as<float>(), size_t(patches) * m.n_ff);
        gemm_f32(m.cublas, dim, patches, m.n_ff, L.down_w.as<float>(), m.ff.as<float>(), m.norm.as<float>());
        add_bias_f32<<<(patches * dim + 255) / 256, 256>>>(m.norm.as<float>(), L.down_b.as<float>(), patches, dim);
        add_f32<<<(size_t(patches) * dim + 255) / 256, 256>>>(m.hidden.as<float>(), m.norm.as<float>(),
                                                            size_t(patches) * dim);
    }

    if (m.post_w.ptr) {
        layer_norm_kernel<<<patches, 256>>>(m.hidden.as<float>(), m.post_w.as<float>(), m.post_b.as<float>(),
                                            m.norm.as<float>(), patches, dim, m.eps);
        check_cuda(cudaMemcpy(m.hidden.ptr, m.norm.ptr, size_t(patches) * dim * 4, cudaMemcpyDeviceToDevice),
                   "post ln");
    }

    m.merged.alloc(size_t(tokens) * dim * 4 * 4);
    // Concatenate 4 consecutive merged tokens: hidden is already in 2x2 block order.
    check_cuda(cudaMemcpy(m.merged.ptr, m.hidden.ptr, size_t(patches) * dim * 4, cudaMemcpyDeviceToDevice),
               "merger pack");
    const int merged_dim = dim * 4;
    DeviceBuf mm_h(size_t(tokens) * merged_dim * 4);
    gemm_f32(m.cublas, merged_dim, tokens, merged_dim, m.mm0_w.as<float>(), m.merged.as<float>(), mm_h.as<float>());
    add_bias_f32<<<(tokens * merged_dim + 255) / 256, 256>>>(mm_h.as<float>(), m.mm0_b.as<float>(), tokens, merged_dim);
    gelu_tanh_kernel<<<(size_t(tokens) * merged_dim + 255) / 256, 256>>>(mm_h.as<float>(), size_t(tokens) * merged_dim);
    DeviceBuf out(size_t(tokens) * m.proj * 4);
    gemm_f32(m.cublas, m.proj, tokens, merged_dim, m.mm1_w.as<float>(), mm_h.as<float>(), out.as<float>());
    add_bias_f32<<<(tokens * m.proj + 255) / 256, 256>>>(out.as<float>(), m.mm1_b.as<float>(), tokens, m.proj);
    check_cuda(cudaDeviceSynchronize(), "vision encode sync");

    VisionEncodeResult result;
    result.tokens = tokens;
    result.nx = grid_w / 2;
    result.ny = grid_h / 2;
    result.width = m.proj;
    result.rows.resize(size_t(tokens) * m.proj);
    check_cuda(cudaMemcpy(result.rows.data(), out.ptr, result.rows.size() * 4, cudaMemcpyDeviceToHost), "download rows");
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    m.work = m.img.bytes + m.col.bytes + m.hidden.bytes + m.norm.bytes + m.qkv.bytes + m.attn.bytes + m.ff.bytes +
             m.attn_scores.bytes;
    return result;
}

void VisionEncoder::write_sve1(const std::string& path, const VisionEncodeResult& result) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    const int32_t hdr[5] = {0x31455653, result.tokens, result.nx, result.ny, result.width};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(result.rows.data()), result.rows.size() * sizeof(float));
}

}  // namespace qwen4
