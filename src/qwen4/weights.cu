#include "weights.hpp"
#include "dense_quant.hpp"
#include "expert_placement.hpp"
#include "device_arch.cuh"
#include "draft_vocab.hpp"
#include "hadamard.hpp"
#include "nvfp4.cuh"
#include "safetensors_loader.hpp"
#include "weight_file.hpp"
#include "lora.hpp"
#include "prefill_defaults.hpp"
#include "../ik2/gguf_reader.hpp"
#include "../ik2/ik2_host_store.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <regex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace qwen4 {
namespace {

#ifndef STRATA_USE_HIP
__global__ void probe_weights_sm120a_fp4_kernel(int* out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    *out = 1;
#else
    *out = 0;
#endif
}

bool weights_sm120a_fp4_compiled() {
    int* d_flag = nullptr;
    int h_flag = 0;
    if (cudaMalloc(&d_flag, sizeof(int)) != cudaSuccess) return false;
    probe_weights_sm120a_fp4_kernel<<<1, 1>>>(d_flag);
    if (cudaMemcpy(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) h_flag = 0;
    cudaFree(d_flag);
    return h_flag != 0;
}
#endif

template <Quant type>
__global__ void matvec(const uint8_t* weights, size_t row_bytes, const float* x, float* y,
                       int columns, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const auto* data = weights + size_t(row) * row_bytes;
    float sum = 0;
    for (int i = threadIdx.x; i < columns; i += 32) {
        sum = fmaf(unpack<type>(data, i), x[i], sum);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (!threadIdx.x) y[row] = sum;
}

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Qwen4: ") + op + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data) cudaFree(data); }
    void reserve(size_t n) {
        if (n <= size_) return;
        if (data) {
            check(cudaFree(data), "free workspace");
            data = nullptr;
            size_ = 0;
        }
        check(cudaMalloc(&data, n), "allocate GPU weights or workspace");
        size_ = n;
    }
    size_t size() const { return size_; }
    void* data = nullptr;
private:
    size_t size_ = 0;
};

int parse_block_index(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    try {
        return std::stoi(name.substr(4, dot - 4));
    } catch (...) {
        return -1;
    }
}

bool is_routed_expert_tensor(const std::string& name) {
    return name.find("_exps.weight") != std::string::npos;
}

uint16_t float_to_fp16_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

void quantize_f32_to_q8_0(const float* src, int rows, int width, std::vector<uint8_t>& out) {
    const int nb = width / 32;
    const size_t rb = size_t(nb) * 34;
    out.resize(size_t(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        const float* x = src + size_t(r) * width;
        uint8_t* dst = out.data() + size_t(r) * rb;
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + size_t(b) * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* blk = dst + size_t(b) * 34;
            const uint16_t db = float_to_fp16_bits(d);
            std::memcpy(blk, &db, 2);
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(xb[j] * id)), -127, 127);
                blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
}

void quantize_f32_to_iq4_nl(const float* src, int rows, int width, std::vector<uint8_t>& out) {
    static constexpr int8_t kIQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    const int nb = width / 32;
    const size_t rb = size_t(nb) * 18;
    out.resize(size_t(rows) * rb);
    auto nearest_idx = [&](float scaled) -> uint8_t {
        int best = 0;
        float best_err = std::fabs(scaled - float(kIQ4NL[0]));
        for (int k = 1; k < 16; ++k) {
            const float err = std::fabs(scaled - float(kIQ4NL[k]));
            if (err < best_err) { best_err = err; best = k; }
        }
        return static_cast<uint8_t>(best);
    };
    for (int r = 0; r < rows; ++r) {
        const float* x = src + size_t(r) * width;
        uint8_t* dst = out.data() + size_t(r) * rb;
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + size_t(b) * 32;
            float max_neg = 0.0f, max_pos = 0.0f;
            for (int j = 0; j < 32; ++j) {
                if (xb[j] < 0.0f) max_neg = std::max(max_neg, -xb[j]);
                else max_pos = std::max(max_pos, xb[j]);
            }
            const float d = std::max(max_neg / 127.0f, max_pos / 113.0f);
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* blk = dst + size_t(b) * 18;
            const uint16_t db = float_to_fp16_bits(d);
            std::memcpy(blk, &db, 2);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = nearest_idx(xb[j] * id);
                const uint8_t hi = nearest_idx(xb[j + 16] * id);
                blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

} // namespace

struct Weights::Impl {
    Impl(const std::string& path, const std::string& draft_path, const std::vector<std::string>& lora_args) {
        if (st::is_safetensors_model_path(path)) {
            st_model = st::load_qwen4_safetensors(path);
            this->arch = st_model->arch;
            file_paths = st_model->shard_paths;
            for (const auto& [name, lt] : st_model->tensors) {
                tensors.emplace(name, Tensor{lt.info, lt.data, lt.width, lt.rows, lt.row_bytes,
                                             lt.shape1, lt.shape2, lt.total_bytes, lt.file_idx, lt.file_offset, nullptr});
            }
            if (!draft_path.empty()) {
                files.push_back(std::make_unique<strata::GgufFile>(draft_path));
                const strata::GgufFile* draft_file = files.back().get();
                const auto* draft_arch = draft_file->get("general.architecture");
                if (draft_arch && draft_arch->s == "dflash") {
                    dflash_file = draft_file;
                } else {
                    throw std::runtime_error("Qwen4: safetensors checkpoints currently support DFlash2 GGUF drafters");
                }
                const int fi = static_cast<int>(file_paths.size());
                file_paths.push_back(draft_file->path());
                const size_t available = draft_file->file_size() - draft_file->data_start();
                for (const auto& t : draft_file->tensors()) {
                    int block_elems = 0, block_bytes = 0;
                    if (!strata::block_geometry(t.type, block_elems, block_bytes)) {
                        throw std::runtime_error("Qwen4: unsupported draft type for " + t.name + ": " + t.type_name());
                    }
                    const auto width = t.shape.front();
                    const auto row_bytes = product(width / block_elems, block_bytes, t.name);
                    size_t rows = 1;
                    for (size_t i = 1; i < t.shape.size(); ++i) rows = product(rows, t.shape[i], t.name);
                    const auto bytes = product(row_bytes, rows, t.name);
                    if (t.offset > available || bytes > available - t.offset) {
                        throw std::runtime_error("Qwen4: draft tensor extends past end of GGUF: " + t.name);
                    }
                    const int s1 = t.shape.size() > 1 ? static_cast<int>(t.shape[1]) : 1;
                    const int s2 = t.shape.size() > 2 ? static_cast<int>(t.shape[2]) : 1;
                    const std::string name = "dflash." + t.name;
                    const uint64_t f_off = draft_file->data_start() + t.offset;
                    tensors.emplace(name, Tensor{&t, draft_file->tensor_data(t), static_cast<int>(width), rows,
                                                 row_bytes, s1, s2, bytes, fi, f_off, nullptr});
                }
                if (tensors.count("dflash.selector_hidden.weight") == 0) {
                    throw std::runtime_error("Qwen4: DFlash drafter is missing selector_hidden.weight (DFlash2 required)");
                }
            }
            if (!lora_args.empty()) {
                throw std::runtime_error("Qwen4: LoRA adapters are not yet supported on NVFP4 safetensors checkpoints");
            }
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes, matvec<QUANT_F32>), "load native CUDA kernel for this GPU");
            return;
        }

        files.push_back(std::make_unique<strata::GgufFile>(path));
        const auto* arch = files[0]->get("general.architecture");
        if (!arch || (arch->s != "qwen4exp" && arch->s != "qwen35"))
            throw std::runtime_error("Qwen4: expected a qwen4exp or qwen35 GGUF");
        this->arch.name = arch->s;
        const auto listed = [&](const char* field) {
            const auto* value = files[0]->get(this->arch.key(field));
            return value && value->type == strata::MetaType::ARRAY && value->count > 0;
        };
        this->arch.hyper_connections = files[0]->get(this->arch.key("hyper_connection.count")) != nullptr;
        this->arch.moe = files[0]->get(this->arch.key("expert_count")) != nullptr;
        this->arch.ple = listed("ple.layers");
        this->arch.qsa = listed("attention.compress_ratios");
        this->arch.silu_recurrent_gate = this->arch.name == "qwen35";
        if (this->arch.hyper_connections != this->arch.moe)
            throw std::runtime_error("Qwen4: " + this->arch.name + " with hyper-connections but no experts, or the reverse");
        if (this->arch.dense() && (this->arch.ple || this->arch.qsa))
            throw std::runtime_error("Qwen4: " + this->arch.name + " dense blocks with PLE or sparse attention");
        hadamard = HadamardPlan(*files[0]);
        if (!hadamard.empty() && !this->arch.dense())
            throw std::runtime_error("Qwen4: prism.hadamard weights are only supported in dense blocks");
        if (!hadamard.empty() && !lora_args.empty())
            throw std::runtime_error("Qwen4: LoRA adapters cannot be applied to prism.hadamard weights");

        for (const auto& shard_path : resolve_shard_paths(path, *files[0])) {
            files.push_back(std::make_unique<strata::GgufFile>(shard_path));
        }

        // The draft head ships as a GGUF of its own: either an MTP head (qwen4exp, one extra block
        // numbered after the main ones) or a DFlash2 drafter (dflash, prefixed with "dflash.").
        const strata::GgufFile* draft_file = nullptr;
        if (!draft_path.empty()) {
            files.push_back(std::make_unique<strata::GgufFile>(draft_path));
            draft_file = files.back().get();
            const auto* draft_arch = draft_file->get("general.architecture");
            if (this->arch.dense()) {
                throw std::runtime_error("Qwen4: " + this->arch.name + " takes no draft head");
            } else if (draft_arch && draft_arch->s == "qwen4exp") {
                draft_blocks = 1;
            } else if (draft_arch && draft_arch->s == "dflash") {
                dflash_file = draft_file;
            } else {
                throw std::runtime_error("Qwen4: expected a qwen4exp MTP or dflash DFlash2 GGUF");
            }
        }

        for (size_t fi = 0; fi < files.size(); ++fi) {
            const auto& f = files[fi];
            file_paths.push_back(f->path());
            const size_t available = f->file_size() - f->data_start();
            for (const auto& t : f->tensors()) {
                int block_elems = 0, block_bytes = 0;
                if (!strata::block_geometry(t.type, block_elems, block_bytes)) {
                    throw std::runtime_error("Qwen4: unsupported type for " + t.name + ": " + t.type_name());
                }
                const auto width = t.shape.front();
                if (!width || width > uint64_t(INT32_MAX) || width % block_elems != 0) {
                    throw std::runtime_error("Qwen4: invalid row width for " + t.name);
                }
                const auto row_bytes = product(width / block_elems, block_bytes, t.name);
                size_t rows = 1;
                for (size_t i = 1; i < t.shape.size(); ++i) rows = product(rows, t.shape[i], t.name);
                const auto bytes = product(row_bytes, rows, t.name);
                if (t.offset > available || bytes > available - t.offset) {
                    throw std::runtime_error("Qwen4: tensor extends past end of GGUF: " + t.name);
                }
                const int s1 = t.shape.size() > 1 ? static_cast<int>(t.shape[1]) : 1;
                const int s2 = t.shape.size() > 2 ? static_cast<int>(t.shape[2]) : 1;
                std::string name = t.name;
                if (f.get() == dflash_file) {
                    name = "dflash." + t.name;
                } else if (f.get() == draft_file && t.name.rfind("blk.", 0) != 0) {
                    name = "mtp." + t.name;
                }
                const uint64_t f_off = f->data_start() + t.offset;
                if (!tensors.emplace(name, Tensor{&t, f->tensor_data(t), static_cast<int>(width), rows, row_bytes, s1, s2, bytes, static_cast<int>(fi), f_off, nullptr}).second) {
                    throw std::runtime_error("Qwen4: tensor appears twice: " + name);
                }
            }
        }
        if (dflash_file && tensors.count("dflash.selector_hidden.weight") == 0) {
            throw std::runtime_error("Qwen4: DFlash drafter is missing selector_hidden.weight (DFlash2 required)");
        }
        if (!lora_args.empty()) startup_lora.host = read_lora(lora_args);
        cudaFuncAttributes attributes{};
        check(cudaFuncGetAttributes(&attributes, matvec<QUANT_F32>), "load native CUDA kernel for this GPU");
    }

    struct Adapter {
        LoraAdapters host;
        std::map<std::string, std::vector<LoraPair>> device;
        std::vector<std::unique_ptr<DeviceBuffer>> buffers;
    };

    LoraAdapters read_lora(const std::vector<std::string>& lora_args) const {
        const auto* auxiliary = meta_get(arch.key("nextn_predict_layers"));
        const int64_t blocks = as_integer(metadata(arch.key("block_count")), arch.key("block_count"));
        const int64_t draft = auxiliary ? as_integer(*auxiliary, arch.key("nextn_predict_layers")) : 0;
        if (draft < 0 || draft >= blocks) throw std::runtime_error("Qwen4: invalid number of prediction layers");
        return load_lora_adapters(lora_args, blocks - draft, [&](const std::string& name) -> const std::vector<uint64_t>* {
            if (name.ends_with(".ffn_gate_exps.weight") || name.ends_with(".ffn_up_exps.weight")) {
                const auto prefix = name.substr(0, name.find('.', 4) + 1);
                if (tensors.count(prefix + "ffn_gate_up_exps.weight"))
                    throw std::runtime_error("target " + name + " requires separate gate and up base tensors");
            }
            const auto it = tensors.find(name);
            return it == tensors.end() ? nullptr : &it->second.info->shape;
        });
    }

    const Tensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Qwen4: missing tensor " + name);
        return it->second;
    }
    Tensor& get_mut(const std::string& name) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Qwen4: missing tensor " + name);
        return it->second;
    }
    const strata::MetaValue* meta_get(const std::string& key) const {
        if (st_model) {
            auto it = st_model->meta.find(key);
            return it == st_model->meta.end() ? nullptr : &it->second;
        }
        return files.empty() ? nullptr : files[0]->get(key);
    }
    const strata::MetaValue& metadata(const std::string& key) const {
        const auto* value = meta_get(key);
        if (!value) throw std::runtime_error("Qwen4: missing metadata " + key);
        return *value;
    }
    const strata::MetaValue& draft_metadata(const std::string& key) const {
        if (!dflash_file) throw std::runtime_error("Qwen4: no DFlash2 draft model loaded");
        const auto* value = dflash_file->get(key);
        if (!value) throw std::runtime_error("Qwen4: missing DFlash2 metadata " + key);
        return *value;
    }

    // The tensors left in the file mapping are read on demand: a few table rows per token and
    // every expert the cache misses. Cold, each read waits for the disk. Two threads read them
    // through once in the background, the embedding table and the experts.
    std::vector<std::thread> warmers;
    std::atomic<bool> stop_warming{false};

    void warm_host_tensors() {
        // Never speculatively touch the 13+ GiB PLE embedding table: tokens read tiny random
        // slices of it, and scanning the whole table thrashes memory-constrained cgroups.
        // Only warm mmap routed experts when the user explicitly disabled the tiered host store
        // (TINTERO_QWEN4_HOST_CACHE_MIB=0) and opted into warming via TINTERO_QWEN4_WARM_EXPERTS=1.
        const char* warm_env = std::getenv("TINTERO_QWEN4_WARM_EXPERTS");
        if (!warm_env || warm_env[0] == '\0' || std::strcmp(warm_env, "0") == 0) return;
        std::vector<const Tensor*> experts;
        for (const auto& [name, t] : tensors) {
            if (t.gpu_data || !t.data) continue;
            const int blk = parse_block_index(name);
            if (blk >= total_exp_layers || (size_t(blk) < remote.size() && remote[blk])) continue;
            if (is_routed_expert_tensor(name)) experts.push_back(&t);
        }
        if (experts.empty()) return;
        std::sort(experts.begin(), experts.end(), [](const Tensor* a, const Tensor* b) { return a->data < b->data; });
        warmers.emplace_back([this, list = std::move(experts)] {
            constexpr size_t kPage = 4096;
            unsigned sum = 0;
            for (const Tensor* t : list) {
                for (size_t offset = 0; offset < t->total_bytes; offset += kPage) {
                    if ((offset & ((size_t(1) << 20) - 1)) == 0 && stop_warming.load(std::memory_order_relaxed)) return;
                    sum += static_cast<const volatile uint8_t*>(t->data)[offset];
                }
            }
            (void)sum;
        });
    }

    ~Impl() {
        stop_warming = true;
        for (auto& t : warmers) t.join();
    }

    struct Upload {
        uint8_t* dst;
        const uint8_t* src;
        size_t bytes;
        int file_idx;
        uint64_t file_offset;
    };
    struct Nvfp4Upload {
        uint8_t* dst;
        const st::Nvfp4ExpertGroup* group;
    };
    std::vector<Upload> uploads;
    std::vector<Nvfp4Upload> nvfp4_uploads;
    std::unique_ptr<st::LoadedModel> st_model;
    size_t expert_cache = 0;
    std::vector<bool> remote;
    Arch arch;
    HadamardPlan hadamard;
    int draft_blocks = 0;
    const strata::GgufFile* dflash_file = nullptr;

    // cudaMemcpy from the file mapping runs at about 100 MB/s. Workers read pieces in
    // file-offset order through DirectFile (O_DIRECT / FILE_FLAG_NO_BUFFERING when available,
    // avoiding OS/cgroup page-cache bloat for weights that stay GPU-resident) into pinned
    // staging buffers and upload them to the GPU.
    void flush_uploads() {
        constexpr size_t kChunk = size_t(32) << 20;
        struct Piece {
            uint8_t* dst;
            const uint8_t* src;
            size_t bytes;
            int file_idx;
            uint64_t file_offset;
        };
        std::vector<Piece> pieces;
        for (const Upload& u : uploads) {
            for (size_t off = 0; off < u.bytes; off += kChunk) {
                pieces.push_back({u.dst + off, u.src + off, std::min(kChunk, u.bytes - off),
                                  u.file_idx, u.file_offset + off});
            }
        }
        uploads.clear();
        if (pieces.empty()) return;
        std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) {
            if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
            return a.file_offset < b.file_offset;
        });

        // Open DirectFile handles so GPU-resident dense weights bypass the OS page cache.
        std::vector<ik2::tier::DirectFile> direct_files(file_paths.size());
        for (size_t fi = 0; fi < file_paths.size(); ++fi) {
            try {
                direct_files[fi].open(file_paths[fi], true);
            } catch (...) {
                direct_files[fi].close();
            }
        }

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t workers = std::min<size_t>(pieces.size(), std::clamp<unsigned>(hw, 2, 12));
        std::atomic<size_t> next{0};
        std::atomic<int> failed{cudaSuccess};
        auto work = [&] {
            void* staging = nullptr;
            cudaStream_t stream = nullptr;
            cudaError_t status = cudaMallocHost(&staging, kChunk);
            if (status == cudaSuccess) status = cudaStreamCreate(&stream);
            while (status == cudaSuccess && failed.load() == cudaSuccess) {
                const size_t i = next.fetch_add(1);
                if (i >= pieces.size()) break;
                const Piece& p = pieces[i];
                bool read_ok = false;
                if (p.file_idx >= 0 && static_cast<size_t>(p.file_idx) < direct_files.size() &&
                    direct_files[p.file_idx].is_open()) {
                    try {
                        direct_files[p.file_idx].pread_exact(p.file_offset, p.bytes, static_cast<uint8_t*>(staging));
                        read_ok = true;
                    } catch (...) {
                        read_ok = false;
                    }
                }
                if (!read_ok) {
                    std::memcpy(staging, p.src, p.bytes);
                }
                status = cudaMemcpyAsync(p.dst, staging, p.bytes, cudaMemcpyHostToDevice, stream);
                if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
            }
            if (status != cudaSuccess) failed.store(status);
            if (stream) cudaStreamDestroy(stream);
            if (staging) cudaFreeHost(staging);
        };
        std::vector<std::thread> pool;
        for (size_t i = 1; i < workers; ++i) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        check(static_cast<cudaError_t>(failed.load()), "upload Qwen4 tensors to GPU");

        if (!nvfp4_uploads.empty()) {
            struct ExpBatch {
                uint8_t* dst;
                const st::Nvfp4ExpertGroup* grp;
                int e0;
                int count;
            };
            constexpr int kBatch = 16;
            size_t max_eb = 0;
            std::vector<ExpBatch> batches;
            for (const auto& u : nvfp4_uploads) {
                max_eb = std::max(max_eb, u.group->expert_bytes);
                const int ne = static_cast<int>(u.group->experts.size());
                for (int e0 = 0; e0 < ne; e0 += kBatch) {
                    const int cnt = std::min(kBatch, ne - e0);
                    batches.push_back({u.dst + size_t(e0) * u.group->expert_bytes, u.group, e0, cnt});
                }
            }
            nvfp4_uploads.clear();
            const unsigned hw2 = std::thread::hardware_concurrency();
            const size_t n_workers = std::min<size_t>(batches.size(), std::clamp<unsigned>(hw2, 2, 8));
            const size_t stage_bytes = size_t(kBatch) * max_eb;
            std::atomic<size_t> next_b{0};
            std::atomic<int> fail2{cudaSuccess};
            auto nv_work = [&] {
                void* staging = nullptr;
                cudaStream_t stream = nullptr;
                cudaError_t st = cudaMallocHost(&staging, stage_bytes);
                if (st == cudaSuccess) st = cudaStreamCreate(&stream);
                while (st == cudaSuccess && fail2.load() == cudaSuccess) {
                    const size_t bi = next_b.fetch_add(1);
                    if (bi >= batches.size()) break;
                    const ExpBatch& b = batches[bi];
                    const size_t eb = b.grp->expert_bytes;
                    auto* dst_h = static_cast<uint8_t*>(staging);
                    for (int j = 0; j < b.count; ++j) {
                        b.grp->pack_expert(b.e0 + j, dst_h + size_t(j) * eb);
                    }
                    st = cudaMemcpyAsync(b.dst, staging, size_t(b.count) * eb, cudaMemcpyHostToDevice, stream);
                    if (st == cudaSuccess) st = cudaStreamSynchronize(stream);
                }
                if (st != cudaSuccess) fail2.store(st);
                if (stream) cudaStreamDestroy(stream);
                if (staging) cudaFreeHost(staging);
            };
            std::vector<std::thread> nv_pool;
            for (size_t i = 1; i < n_workers; ++i) nv_pool.emplace_back(nv_work);
            nv_work();
            for (auto& t : nv_pool) t.join();
            check(static_cast<cudaError_t>(fail2.load()), "upload Qwen4 NVFP4 experts to GPU");
        }
    }

    struct GpuOverride {
        uint32_t type = 0;
        size_t row_bytes = 0;
        size_t total_bytes = 0;
    };

    bool try_upload_quantized_tensor(const std::string& name, Tensor& t, uint32_t dst_type, size_t& budget) {
        if (t.gpu_data != nullptr) return true;
        if (t.width == 0 || (t.width % 32) != 0 || t.shape2 != 1) return false;
        const bool to_nvfp4 = (dst_type == QUANT_NVFP4);
        if (to_nvfp4 && ((t.width % 256) != 0 || t.shape1 < 256)) return false;
        const size_t new_rb = to_nvfp4
            ? nvfp4::fp4_row_bytes(int(t.width))
            : size_t(t.width / 32) * (dst_type == QUANT_Q8_0 ? 34u : 18u);
        const size_t new_bytes = to_nvfp4
            ? nvfp4::expert_bytes(int(t.shape1), int(t.width))
            : size_t(t.shape1) * new_rb;
        if (new_bytes >= t.total_bytes || new_bytes > budget) return false;
        std::vector<uint8_t> qbytes;
        if (to_nvfp4 && is_bf16_or_f16(t.info->type) && t.data != nullptr) {
            quantize_bf16_f16_to_nvfp4_parallel(t.data, t.info->type, int(t.shape1), int(t.width), qbytes);
        } else if (dst_type == QUANT_Q8_0 && is_bf16_or_f16(t.info->type) && t.data != nullptr) {
            quantize_bf16_f16_to_q8_0_parallel(t.data, t.info->type, int(t.shape1), int(t.width), qbytes);
        } else {
            Vec f32(size_t(t.rows) * t.width);
            unpack_rows(t, 0, t.rows, f32);
            if (to_nvfp4) {
                qbytes.resize(new_bytes);
                nvfp4::quantize_f32_to_nvfp4_expert(f32.data(), int(t.shape1), int(t.width), qbytes.data());
            } else if (dst_type == QUANT_Q8_0) {
                quantize_f32_to_q8_0(f32.data(), int(t.shape1), int(t.width), qbytes);
            } else {
                quantize_f32_to_iq4_nl(f32.data(), int(t.shape1), int(t.width), qbytes);
            }
        }
        auto buf = std::make_unique<DeviceBuffer>();
        buf->reserve(new_bytes);
        check(cudaMemcpy(buf->data, qbytes.data(), new_bytes, cudaMemcpyHostToDevice), "upload quantized dense tensor");
        t.gpu_data = static_cast<const uint8_t*>(buf->data);
        gpu_bytes += new_bytes;
        budget -= new_bytes;
        gpu_buffers.push_back(std::move(buf));
        gpu_overrides[name] = {dst_type, new_rb, new_bytes};
        return true;
    }

    bool try_upload_tensor(const std::string& name, Tensor& t, size_t& budget) {
        if (t.gpu_data != nullptr) return true;
        if (t.total_bytes > budget) return false;
        auto buf = std::make_unique<DeviceBuffer>();
        buf->reserve(t.total_bytes);
        if (st_model && t.info->type == QUANT_NVFP4) {
            nvfp4_uploads.push_back({static_cast<uint8_t*>(buf->data), &st_model->nvfp4_groups.at(name)});
        } else {
            uploads.push_back({static_cast<uint8_t*>(buf->data), t.data, t.total_bytes, t.file_idx, t.file_offset});
        }
        t.gpu_data = static_cast<const uint8_t*>(buf->data);
        gpu_bytes += t.total_bytes;
        budget -= t.total_bytes;
        gpu_buffers.push_back(std::move(buf));
        return true;
    }

    static void upload_lora(Adapter& adapter, size_t& budget) {
        for (const auto& [name, stack] : adapter.host.projections) {
            auto& device_stack = adapter.device[name];
            for (auto pair : stack) {
                for (auto* factor : {&pair.a, &pair.b}) {
                    if (factor->bytes > budget)
                        throw std::runtime_error("Qwen4: LoRA factors exceed VRAM budget at " + name);
                    auto buf = std::make_unique<DeviceBuffer>();
                    buf->reserve(factor->bytes);
                    check(cudaMemcpy(buf->data, factor->data, factor->bytes, cudaMemcpyHostToDevice), "upload LoRA factor");
                    factor->data = static_cast<const uint8_t*>(buf->data);
                    budget -= factor->bytes;
                    adapter.buffers.push_back(std::move(buf));
                }
                device_stack.push_back(pair);
            }
        }
    }

    int prepare_gpu(std::span<const size_t> reserve, std::span<const size_t> borrow, size_t resident_extra,
                    bool skip_mtp, size_t secondary_budget,
                    const RemotePlacementConfig* secondary_cost) {
        if (gpu_prepared) return reserve_step;
        if (reserve.empty() || reserve.size() != borrow.size())
            throw std::invalid_argument("Qwen4: prepare_gpu needs one borrow size per reserve candidate");
        size_t free_mem = 0, total_mem = 0;
        check(cudaMemGetInfo(&free_mem, &total_mem), "query available GPU memory");
        bool vram_capped = false;
        if (const char* vcap = std::getenv("TINTERO_QWEN4_VRAM_CAP_MIB"); vcap && *vcap) {
            char* end = nullptr;
            const double cap_bytes = std::strtod(vcap, &end) * double(1 << 20);
            if (end != vcap && *end == '\0' && std::isfinite(cap_bytes) && cap_bytes > 0 &&
                cap_bytes < static_cast<double>(std::numeric_limits<size_t>::max())) {
                vram_capped = static_cast<size_t>(cap_bytes) < free_mem;
                free_mem = std::min<size_t>(free_mem, static_cast<size_t>(cap_bytes));
            }
        }

        const auto* nextn = meta_get(arch.key("nextn_predict_layers"));
        const int embedded_draft = (nextn && nextn->is_num()) ? static_cast<int>(nextn->u) : 0;
        const int total_blocks_in_file = static_cast<int>(as_integer(metadata(arch.key("block_count")), arch.key("block_count")));
        const int n_blocks = total_blocks_in_file + draft_blocks;
        const int trunk_blocks = total_blocks_in_file - embedded_draft;
        const bool drop_mtp = (dflash_file != nullptr) || skip_mtp;
        const int active_blocks = drop_mtp ? trunk_blocks : n_blocks;
        total_exp_layers = active_blocks;

        // Priority 1: all dense 2D weights, norms, biases, attention, recurrent, shared experts, output head,
        // and (optionally) token_embd and the MTP block's experts.
        // Skip routed experts and the large PLE embedding table for later priority passes.
        std::vector<std::string> dense_names;
        std::vector<std::vector<std::string>> expert_by_layer(active_blocks);
        std::vector<std::string> mtp_expert_names;
        std::string ple_embd_name;

        const char* host_embd_env = std::getenv("TINTERO_QWEN4_HOST_EMBD");
        const bool host_embd_force_on = host_embd_env && host_embd_env[0] != '\0' && std::strcmp(host_embd_env, "0") != 0;
        const bool host_embd_force_off = host_embd_env && std::strcmp(host_embd_env, "0") == 0;
        const bool has_separate_output = tensors.count("output.weight") > 0;
        const char* mtp_res_env = std::getenv("TINTERO_QWEN4_MTP_RESIDENT");
        const bool want_mtp_resident = !(mtp_res_env && std::strcmp(mtp_res_env, "0") == 0);

        size_t total_trunk_exp_bytes = 0;
        size_t total_dense_bytes = 0;
        size_t mtp_exp_bytes = 0;
        size_t token_embd_bytes = tensors.count("token_embd.weight") ? get("token_embd.weight").total_bytes : 0;

        for (auto& kv : tensors) {
            const std::string& name = kv.first;
            if (name == "per_layer_token_embd.weight") {
                ple_embd_name = name;
            } else if (is_routed_expert_tensor(name)) {
                const int blk = parse_block_index(name);
                if (blk < 0 || blk >= active_blocks) continue;
                if (blk < trunk_blocks) {
                    expert_by_layer[blk].push_back(name);
                    total_trunk_exp_bytes += kv.second.total_bytes;
                } else {
                    mtp_expert_names.push_back(name);
                    mtp_exp_bytes += kv.second.total_bytes;
                }
            } else {
                // Skip auxiliary MTP/vision tensors not needed by the text transformer
                if (name.rfind("v.", 0) == 0 || name.rfind("mm.", 0) == 0) continue;
                const int blk = parse_block_index(name);
                if (blk >= active_blocks) continue;
                if (drop_mtp && (name.find("nextn.") != std::string::npos || name.rfind("mtp.", 0) == 0)) continue;
                dense_names.push_back(name);
                total_dense_bytes += kv.second.total_bytes;
            }
        }

        // The expert cache holds whole experts in rows as wide as the largest one, and never fewer rows than one
        // layer has experts.
        const auto layer_floor = [&](const std::vector<std::string>& names) {
            size_t expert = 0, experts = 0;
            for (const auto& n : names) {
                const Tensor& t = get(n);
                experts = std::max(experts, size_t(std::max(t.shape2, 1)));
                expert += t.total_bytes / size_t(std::max(t.shape2, 1));
            }
            return experts * ((expert + 255) & ~size_t(255));
        };

        const bool embd_may_stay_on_host = !host_embd_force_off && has_separate_output &&
            (host_embd_force_on || token_embd_bytes >= (size_t(64) << 20));
        const size_t min_dense_bytes = total_dense_bytes - (embd_may_stay_on_host ? token_embd_bytes : 0);

        size_t cache_limit = std::numeric_limits<size_t>::max();
        if (const char* mib = std::getenv("TINTERO_QWEN4_EXPERT_CACHE_MIB")) {
            char* end = nullptr;
            const double bytes = std::strtod(mib, &end) * double(1 << 20);
            if (end == mib || *end != '\0' || !std::isfinite(bytes) || bytes < 1 ||
                bytes >= static_cast<double>(std::numeric_limits<size_t>::max())) {
                throw std::runtime_error("TINTERO_QWEN4_EXPERT_CACHE_MIB must be positive and in range. "
                                         "Unset it for automatic sizing.");
            }
            cache_limit = static_cast<size_t>(bytes);
        }

        if (secondary_budget) {
            if (trunk_blocks <= 0 || trunk_blocks != active_blocks)
                throw std::invalid_argument("Qwen4 secondary experts require a trunk without a draft head");
            std::vector<size_t> bytes(trunk_blocks);
            size_t min_layer_bytes = std::numeric_limits<size_t>::max();
            for (int l = 0; l < trunk_blocks; ++l) {
                for (const auto& name : expert_by_layer[l]) bytes[l] += get(name).total_bytes;
                if (bytes[l] > 0) min_layer_bytes = std::min(min_layer_bytes, bytes[l]);
            }
            if (min_layer_bytes == std::numeric_limits<size_t>::max() || min_layer_bytes > secondary_budget)
                throw std::runtime_error("Qwen4 GPU 1: not enough memory for one layer of routed experts");

            if (secondary_cost != nullptr) {
                size_t all_max_layer = layer_floor(mtp_expert_names);
                for (const auto& names : expert_by_layer) all_max_layer = std::max(all_max_layer, layer_floor(names));
                std::vector<size_t> base_need(borrow.begin(), borrow.end());
                for (size_t& n : base_need) n = min_dense_bytes + (all_max_layer ? all_max_layer + n : 0);
                const int base_step = pick_reserve_step(free_mem, reserve.data(), base_need.data(),
                                                        static_cast<int>(reserve.size()));
                const size_t base_budget = free_mem > reserve[base_step] ? (free_mem - reserve[base_step]) : 0;
                const size_t base_after_dense = base_budget > total_dense_bytes ? (base_budget - total_dense_bytes) : 0;
                const size_t base_resident = base_after_dense > resident_extra ? (base_after_dense - resident_extra) : 0;
                const size_t resident_cap = std::min(base_resident, cache_limit);
                const size_t cache_cap = std::min(
                    base_budget > min_dense_bytes ? (base_budget - min_dense_bytes) : 0, cache_limit);

                RemotePlacementConfig cfg = *secondary_cost;
                cfg.gpu0_expert_budget = (total_trunk_exp_bytes <= resident_cap) ? resident_cap : cache_cap;
                const RemotePlacementPlan plan = plan_remote_experts(bytes, secondary_budget, cfg);
                remote = plan.remote;
                if (plan.remote_layers == 0) {
                    std::fprintf(stderr,
                                 "Qwen4 GPU 1: keeping all routed expert layers on GPU 0 "
                                 "(estimated step %.1f us on GPU 0, hit rate %.1f%%, %s link)\n",
                                 plan.baseline_step_us, plan.baseline_hit_rate * 100.0,
                                 cfg.p2p ? "P2P" : "pinned host");
                } else {
                    std::fprintf(stderr,
                                 "Qwen4 GPU 1: selected %zu/%d routed expert layers (%zu MiB) "
                                 "(estimated step %.1f us -> %.1f us, GPU 0 hit rate %.1f%% -> %.1f%%, %s link)\n",
                                 plan.remote_layers, trunk_blocks, plan.remote_bytes >> 20,
                                 plan.baseline_step_us, plan.estimated_step_us,
                                 plan.baseline_hit_rate * 100.0, plan.estimated_hit_rate * 100.0,
                                 cfg.p2p ? "P2P" : "pinned host");
                }
            } else {
                remote = place_remote_experts(bytes, secondary_budget);
            }
            for (int l = 0; l < trunk_blocks; ++l) {
                if (!remote[l]) continue;
                total_trunk_exp_bytes -= bytes[l];
                expert_by_layer[l].clear();
            }
        }

        size_t max_layer_bytes = layer_floor(mtp_expert_names);
        for (const auto& names : expert_by_layer) max_layer_bytes = std::max(max_layer_bytes, layer_floor(names));

        // Pick the reserve before placing anything. A card that holds every expert passes the first test too.
        std::vector<size_t> need(borrow.begin(), borrow.end());
        for (size_t& n : need) n = min_dense_bytes + (max_layer_bytes ? max_layer_bytes + n : 0);
        reserve_step = pick_reserve_step(free_mem, reserve.data(), need.data(), static_cast<int>(reserve.size()));
        reserve_tight = !reserve_fits(free_mem, reserve[reserve_step], need[reserve_step]);
        const size_t reserve_bytes = reserve[reserve_step];
        size_t budget = free_mem > reserve_bytes ? (free_mem - reserve_bytes) : 0;

        const size_t initial_budget = budget;
        upload_lora(startup_lora, budget);
        gpu_bytes += initial_budget - budget;

        // Check whether routed experts will overflow VRAM into the expert cache.
        const size_t approx_after_dense = budget > total_dense_bytes ? (budget - total_dense_bytes) : 0;
        const size_t approx_resident_budget = approx_after_dense > resident_extra ? (approx_after_dense - resident_extra) : 0;
        const bool experts_will_cache = (total_trunk_exp_bytes > std::min(approx_resident_budget, cache_limit));

        // Keep large untied token_embd.weight on host when experts use the VRAM cache:
        // decode/verify only reads M rows (4-32 KiB) per step, freeing up to ~1 GiB VRAM for hot experts!
        const bool keep_embd_on_host = !host_embd_force_off && has_separate_output &&
            (host_embd_force_on || (experts_will_cache && token_embd_bytes >= (size_t(64) << 20)));
        if (keep_embd_on_host) {
            dense_names.erase(std::remove_if(dense_names.begin(), dense_names.end(), [](const std::string& n) {
                return n == "token_embd.weight" || n == "mtp.token_embd.weight";
            }), dense_names.end());
        }

        // Keep MTP block's routed experts GPU-resident when budget leaves enough room for the trunk cache,
        // otherwise place them in expert_by_layer so the expert cache serves them.
        const size_t dense_bytes_actual = [&]() {
            size_t s = 0;
            for (const auto& n : dense_names) s += get(n).total_bytes;
            return s;
        }();
        const bool mtp_exps_resident = !mtp_expert_names.empty() && want_mtp_resident &&
            (budget > dense_bytes_actual + mtp_exp_bytes + (size_t(1536) << 20));
        if (mtp_exps_resident) {
            for (const auto& n : mtp_expert_names) dense_names.push_back(n);
        } else {
            for (const auto& n : mtp_expert_names) {
                const int blk = parse_block_index(n);
                if (blk >= 0 && blk < active_blocks) expert_by_layer[blk].push_back(n);
            }
        }

        std::sort(dense_names.begin(), dense_names.end(), [&](const std::string& a, const std::string& b) {
            const Tensor& ta = get(a);
            const Tensor& tb = get(b);
            if (ta.file_idx != tb.file_idx) return ta.file_idx < tb.file_idx;
            return ta.file_offset < tb.file_offset;
        });
        const int model_width = static_cast<int>(as_integer(metadata(arch.key("embedding_length")), arch.key("embedding_length")));
        bool has_quantized_experts = false;
        if (arch.moe) {
            for (const auto& layer : expert_by_layer) {
                for (const auto& name : layer) {
                    if (is_non_float_quant(get(name).info->type)) {
                        has_quantized_experts = true;
                        break;
                    }
                }
                if (has_quantized_experts) break;
            }
            if (!has_quantized_experts) {
                for (const auto& name : mtp_expert_names) {
                    if (is_non_float_quant(get(name).info->type)) {
                        has_quantized_experts = true;
                        break;
                    }
                }
            }
        } else {
            for (const auto& name : dense_names) {
                if (name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_down.weight")) {
                    if (is_non_float_quant(get(name).info->type)) {
                        has_quantized_experts = true;
                        break;
                    }
                }
            }
        }
        const bool quant_dense_q8 = should_quant_dense_q8(
            model_width, has_quantized_experts,
            !startup_lora.host.projections.empty(), !hadamard.empty(),
            std::getenv("TINTERO_QWEN4_QUANT_DENSE_Q8"),
            std::getenv("TINTERO_QWEN4_KEEP_BF16_KV_PROJ"),
            std::getenv("TINTERO_QWEN4_FP32"),
            std::getenv("TINTERO_QWEN4_DENSE_Q8"));
        const bool quant_kv_q8 = experts_will_cache && !env_flag_on("TINTERO_QWEN4_KEEP_BF16_KV_PROJ") &&
            !env_is_false(std::getenv("TINTERO_QWEN4_QUANT_DENSE_Q8"));
        const bool compact_mtp = experts_will_cache && env_flag_on("TINTERO_QWEN4_QUANT_MTP_IQ4");
        bool quant_dense_nvfp4 = false;
#ifndef STRATA_USE_HIP
        {
            int dev_id = 0, cc_maj = 0;
            if (cudaGetDevice(&dev_id) == cudaSuccess) {
                cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev_id);
            }
            const bool sm120a_ok = (cc_maj >= 12) && weights_sm120a_fp4_compiled();
            const bool has_nvfp4_exps = (st_model != nullptr && !st_model->nvfp4_groups.empty());
            const char* env_dn = std::getenv("TINTERO_QWEN4_DENSE_NVFP4");
            if (env_dn && env_dn[0] != '\0') {
                quant_dense_nvfp4 = env_is_true(env_dn) && sm120a_ok && quant_dense_q8;
            } else {
                quant_dense_nvfp4 = sm120a_ok && has_nvfp4_exps && quant_dense_q8;
            }
        }
#endif
        const bool quant_hc_nvfp4 = quant_dense_nvfp4 && !env_is_false(std::getenv("TINTERO_QWEN4_HC_NVFP4"));
        auto rollback_gpu = [&]() {
            uploads.clear();
            for (auto& kv : tensors) kv.second.gpu_data = nullptr;
            gpu_overrides.clear();
            gpu_buffers.clear();
            gpu_bytes = 0;
            gpu_exp_layers = 0;
            expert_cache = 0;
        };
        size_t cache_floor = 0;
        for (const auto& layer : expert_by_layer) cache_floor = std::max(cache_floor, layer_floor(layer));

        int n_hc_q8 = 0, n_kv_q8 = 0, n_dense_q8 = 0, n_mtp_iq4 = 0, n_hc_fp4 = 0, n_dense_fp4 = 0;
        size_t quant_saved_bytes = 0;
        for (const auto& name : dense_names) {
            Tensor& t = get_mut(name);
            const int blk = parse_block_index(name);
            const bool is_mtp_dense = compact_mtp && t.shape2 == 1 && t.shape1 >= 64 && t.width >= 256 && (t.width % 32 == 0) &&
                (t.info->type == QUANT_BF16 || t.info->type == QUANT_F16 || t.info->type == QUANT_Q8_0) &&
                ((blk >= trunk_blocks && name.find(".hc_") == std::string::npos && !name.ends_with(".ffn_gate_inp.weight")) ||
                 name.rfind("nextn.eh_proj.weight", 0) == 0 || name.rfind("mtp.eh_proj.weight", 0) == 0);
            if (is_mtp_dense && try_upload_quantized_tensor(name, t, QUANT_IQ4_NL, budget)) {
                ++n_mtp_iq4;
                quant_saved_bytes += t.total_bytes - gpu_overrides[name].total_bytes;
                continue;
            }
            const DenseQuantClass cls = classify_dense_q8_tensor(name, t.info->type, t.shape1, t.width, t.shape2);
            const bool allow_nvfp4 = (cls == DenseQuantClass::DenseProj && quant_dense_nvfp4) ||
                                     (cls == DenseQuantClass::HyperConnection && quant_hc_nvfp4);
            if (allow_nvfp4 &&
                t.shape2 == 1 && t.shape1 >= 256 && (t.width % 256 == 0) &&
                try_upload_quantized_tensor(name, t, QUANT_NVFP4, budget)) {
                if (cls == DenseQuantClass::HyperConnection) ++n_hc_fp4;
                else ++n_dense_fp4;
                quant_saved_bytes += t.total_bytes - gpu_overrides[name].total_bytes;
                continue;
            }
            const bool is_legacy_kv_bf16 = quant_kv_q8 && t.info->type == QUANT_BF16 && t.shape2 == 1 && (t.width % 32 == 0) &&
                (name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight"));
            const bool is_st_bf16_head = st_model && quant_dense_q8 && name == "output.weight" &&
                t.info->type == QUANT_BF16 && t.shape2 == 1 && (t.width % 32 == 0) &&
                !env_flag_on("TINTERO_QWEN4_KEEP_BF16_HEAD");
            if (((quant_dense_q8 && cls != DenseQuantClass::None) || is_legacy_kv_bf16 || is_st_bf16_head) &&
                try_upload_quantized_tensor(name, t, QUANT_Q8_0, budget)) {
                if (cls == DenseQuantClass::HyperConnection) ++n_hc_q8;
                else if (cls == DenseQuantClass::AttnKv || is_legacy_kv_bf16) ++n_kv_q8;
                else ++n_dense_q8;
                quant_saved_bytes += t.total_bytes - gpu_overrides[name].total_bytes;
                continue;
            }
            if (!try_upload_tensor(name, t, budget)) {
                rollback_gpu();
                const size_t dense_needed = dense_bytes_actual > quant_saved_bytes
                    ? (dense_bytes_actual - quant_saved_bytes) : dense_bytes_actual;
                throw GpuBudgetError(free_mem, total_mem, reserve_bytes, dense_needed, cache_floor, vram_capped);
            }
        }
        if (n_hc_q8 > 0 || n_kv_q8 > 0 || n_dense_q8 > 0 || n_mtp_iq4 > 0 || n_hc_fp4 > 0 || n_dense_fp4 > 0) {
            std::fprintf(stderr, "tintero: Qwen4 load-time quant: %d HC + %d dense->NVFP4, %d HC + %d attn_kv + %d dense->Q8_0, %d MTP->IQ4_NL (saved %.1f MiB VRAM)\n",
                         n_hc_fp4, n_dense_fp4, n_hc_q8, n_kv_q8, n_dense_q8, n_mtp_iq4, double(quant_saved_bytes) / double(1 << 20));
        }

        // Priority 2: the routed experts, when all of them fit. Otherwise they stay in the file
        // mapping and the engine keeps the ones in use in a cache of `expert_cache_bytes`.
        size_t expert_bytes = 0;
        for (const auto& layer : expert_by_layer) {
            for (const auto& name : layer) expert_bytes += get(name).total_bytes;
        }
        gpu_exp_layers = mtp_exps_resident ? (active_blocks - trunk_blocks) : 0;
        const size_t resident_budget = budget > resident_extra ? budget - resident_extra : 0;
        if (expert_bytes <= std::min(resident_budget, cache_limit)) {
            for (int blk = 0; blk < active_blocks; ++blk) {
                for (const auto& name : expert_by_layer[blk]) {
                    if (!try_upload_tensor(name, get_mut(name), budget)) {
                        rollback_gpu();
                        const size_t dense_needed = dense_bytes_actual > quant_saved_bytes
                            ? (dense_bytes_actual - quant_saved_bytes) : dense_bytes_actual;
                        throw GpuBudgetError(free_mem, total_mem, reserve_bytes, dense_needed, cache_floor, vram_capped);
                    }
                }
                if (!expert_by_layer[blk].empty()) ++gpu_exp_layers;
            }
        } else {
            if (budget < cache_floor) {
                rollback_gpu();
                const size_t dense_needed = dense_bytes_actual > quant_saved_bytes
                    ? (dense_bytes_actual - quant_saved_bytes) : dense_bytes_actual;
                throw GpuBudgetError(free_mem, total_mem, reserve_bytes, dense_needed, cache_floor, vram_capped);
            }
            if (cache_limit < cache_floor) {
                throw std::runtime_error("TINTERO_QWEN4_EXPERT_CACHE_MIB is below one layer of experts (" +
                                         std::to_string((cache_floor + (size_t(1) << 20) - 1) >> 20) +
                                         " MiB for this model). Raise it or unset it for automatic sizing.");
            }
            expert_cache = std::min(budget, cache_limit);
            budget -= expert_cache;
            std::fprintf(stderr,
                         "tintero: Qwen4 VRAM budget: %zu MiB free%s, %zu MiB reserved, %zu MiB expert cache "
                         "(one layer of experts is %zu MiB)\n",
                         free_mem >> 20, vram_capped ? " (TINTERO_QWEN4_VRAM_CAP_MIB)" : "", reserve_bytes >> 20,
                         expert_cache >> 20, cache_floor >> 20);
        }

        // Priority 3: upload the PLE table when all experts fit in VRAM and enough
        // headroom remains for KV cache, DFlash2/bitplane, and graphs.
        if (!ple_embd_name.empty()) {
            const char* ple_vram_env = std::getenv("TINTERO_QWEN4_PLE_VRAM");
            const bool ple_vram_off = ple_vram_env && std::strcmp(ple_vram_env, "0") == 0;
            const bool ple_vram_on = ple_vram_env && ple_vram_env[0] != '\0' && !ple_vram_off;
            const size_t ple_bytes = get(ple_embd_name).total_bytes;
            const size_t min_headroom = ple_vram_on ? (size_t(1) << 30) : (size_t(3) << 30);
            if (!ple_vram_off && !expert_cache && budget > ple_bytes + min_headroom) {
                try_upload_tensor(ple_embd_name, get_mut(ple_embd_name), budget);
            }
        }

        flush_uploads();
        if (st_model) {
            // Release large temporary merged/permuted host buffers (attn_qkv_gate, ssm_out, hc_*_down_inject)
            // once their GPU copies are resident, keeping tiny 1D norms/biases/conv1d available for device_f32().
            for (auto& [tname, t] : tensors) {
                if (t.gpu_data != nullptr && t.total_bytes >= (size_t(1) << 20)) {
                    st_model->release_synth_buf(tname);
                    if (t.file_idx < 0) t.data = nullptr;
                }
            }
        }
        warm_host_tensors();
        gpu_prepared = true;
        std::fprintf(stderr, "tintero: Qwen4 GPU weights loaded: %.2f GiB on GPU (%d/%d MoE expert layers GPU-resident, embd on %s, PLE on %s%s)\n",
                     double(gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
                     gpu_exp_layers, total_exp_layers,
                     (tensors.count("token_embd.weight") && get("token_embd.weight").gpu_data != nullptr) ? "GPU" : "host",
                     (!ple_embd_name.empty() && get(ple_embd_name).gpu_data != nullptr) ? "GPU" : "host-mmap",
                     (drop_mtp && embedded_draft > 0) ? ", embedded MTP skipped" : "");
        return reserve_step;
    }

    const float* device_f32(const std::string& name) {
        auto it = f32_cache.find(name);
        if (it != f32_cache.end()) return static_cast<const float*>(it->second->data);
        const Tensor& t = get(name);
        const size_t elems = product(t.width, t.rows, name);
        Vec host(elems);
        unpack_rows(t, 0, t.rows, host);
        auto buf = std::make_unique<DeviceBuffer>();
        buf->reserve(elems * sizeof(float));
        check(cudaMemcpy(buf->data, host.data(), elems * sizeof(float), cudaMemcpyHostToDevice), "upload F32 tensor");
        const float* ptr = static_cast<const float*>(buf->data);
        gpu_bytes += elems * sizeof(float);
        f32_cache.emplace(name, std::move(buf));
        return ptr;
    }

    const uint8_t* on_device_legacy(const Tensor& t, const uint8_t* host, size_t bytes, bool dense) {
        if (t.gpu_data != nullptr) {
            return t.gpu_data + (host - t.data);
        }
        if (!initialized) {
            size_t free, total;
            check(cudaMemGetInfo(&free, &total), "query available GPU memory");
            cache_left = std::min<size_t>(free / 2, size_t(4) << 30);
            initialized = true;
        }
        const auto found = dense_buffers.find(t.info);
        if (found != dense_buffers.end()) return static_cast<const uint8_t*>(found->second->data);
        DeviceBuffer* dest = &staging;
        if (dense && bytes <= cache_left) {
            auto buffer = std::make_unique<DeviceBuffer>();
            buffer->reserve(bytes);
            check(cudaMemcpy(buffer->data, host, bytes, cudaMemcpyHostToDevice), "cache dense matrix");
            dest = buffer.get();
            dense_buffers.emplace(t.info, std::move(buffer));
            cache_left -= bytes;
        } else {
            dest->reserve(bytes);
            check(cudaMemcpy(dest->data, host, bytes, cudaMemcpyHostToDevice), "stage matrix");
        }
        return static_cast<const uint8_t*>(dest->data);
    }

    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::vector<std::string> file_paths;
    std::unordered_map<std::string, Tensor> tensors;
    Adapter startup_lora;
    std::map<uint64_t, Adapter> live_loras;
    const Adapter* active_lora = &startup_lora;
    std::vector<std::unique_ptr<DeviceBuffer>> gpu_buffers;
    std::unordered_map<std::string, GpuOverride> gpu_overrides;
    std::unordered_map<std::string, std::unique_ptr<DeviceBuffer>> f32_cache;
    std::unordered_map<const strata::TensorInfo*, std::unique_ptr<DeviceBuffer>> dense_buffers;
    DeviceBuffer staging, input, output;
    bool initialized = false;
    bool gpu_prepared = false;
    int reserve_step = 0;
    bool reserve_tight = false;
    size_t cache_left = 0;
    size_t gpu_bytes = 0;
    int gpu_exp_layers = 0;
    int total_exp_layers = 0;
};

Weights::Weights(const std::string& path, const std::string& draft_path, const std::vector<std::string>& lora_args)
    : impl_(std::make_unique<Impl>(path, draft_path, lora_args)) {}
Weights::~Weights() = default;

const HadamardPlan& Weights::hadamard() const {
    return impl_->hadamard;
}

#include "weight_accessors.inc"

void Weights::check_draft_tokenizer() const {
    if (impl_->st_model) return;
    const auto& tokens = impl_->metadata("tokenizer.ggml.tokens");
    if (impl_->metadata("tokenizer.ggml.pre").s != "qwen4" ||
        tokens.type != strata::MetaType::ARRAY || tokens.elem != strata::MetaType::STRING ||
        tokens.count != DraftVocab::tokens)
        throw std::invalid_argument("draft vocabulary requires the Qwen4 tokenizer");
    strata::MetaValue entries;
    impl_->files[0]->get_full("tokenizer.ggml.tokens", entries);
    // FNV-1a over the ordered token spellings, delimited by a non-UTF-8 byte.
    // Same-size vocabularies with a different ID assignment are incompatible.
    uint64_t hash = 14695981039346656037ULL;
    for (const auto& entry : entries.items) {
        for (unsigned char c : entry.s) hash = (hash ^ c) * 1099511628211ULL;
        hash = (hash ^ 0xff) * 1099511628211ULL;
    }
    if (hash != 0xbd0c60744edf9fb7ULL)
        throw std::invalid_argument("draft vocabulary token ID mapping does not match the model");
}

Weights::TokenizerMetadata Weights::tokenizer_metadata() const {
    TokenizerMetadata out;
    if (impl_->st_model || impl_->files.empty()) return out;
    if (const auto* m = impl_->files[0]->get("tokenizer.ggml.model")) {
        out.model = m->s;
    }
    strata::MetaValue entries;
    if (impl_->files[0]->get_full("tokenizer.ggml.tokens", entries)) {
        out.tokens.reserve(entries.items.size());
        for (const auto& item : entries.items) out.tokens.push_back(item.s);
    }
    strata::MetaValue types;
    if (impl_->files[0]->get_full("tokenizer.ggml.token_type", types)) {
        out.token_types.reserve(types.items.size());
        for (const auto& item : types.items) out.token_types.push_back(static_cast<int32_t>(item.u));
    }
    return out;
}

bool Weights::has_dflash() const {
    return impl_->dflash_file != nullptr;
}

bool Weights::draft_has(const std::string& key) const {
    return impl_->dflash_file && impl_->dflash_file->get(key) != nullptr;
}

int64_t Weights::draft_integer(const std::string& key) const {
    return as_integer(impl_->draft_metadata(key), key);
}

float Weights::draft_number(const std::string& key) const {
    const auto& value = impl_->draft_metadata(key);
    if (!value.is_num()) throw std::runtime_error("Qwen4: expected number for " + key);
    if (value.type == strata::MetaType::F32 || value.type == strata::MetaType::F64) return value.f;
    return static_cast<float>(as_integer(value, key));
}

bool Weights::draft_bool(const std::string& key, bool fallback) const {
    if (!impl_->dflash_file) return fallback;
    const auto* value = impl_->dflash_file->get(key);
    if (!value) return fallback;
    if (value->type == strata::MetaType::BOOL) return value->u != 0;
    return as_integer(*value, key) != 0;
}

std::vector<int64_t> Weights::draft_integers(const std::string& key) const {
    const auto& meta = impl_->draft_metadata(key);
    if (meta.type != strata::MetaType::ARRAY) throw std::runtime_error("Qwen4: expected array for " + key);
    strata::MetaValue full;
    const auto* array = &meta;
    if (meta.items.size() != meta.count) {
        impl_->dflash_file->get_full(key, full);
        array = &full;
    }
    std::vector<int64_t> out;
    out.reserve(array->items.size());
    const bool is_bool = array->elem == strata::MetaType::BOOL;
    for (const auto& item : array->items) out.push_back(is_bool ? int64_t(item.u != 0) : as_integer(item, key));
    return out;
}

Vec Weights::mul(const std::string& name, const Vec& input, int expert) {
    const auto& t = impl_->get(name);
    const auto& shape = t.info->shape;
    if (input.size() != size_t(t.width)) throw std::runtime_error("Qwen4: input width mismatch for " + name);
    Vec rotated;
    if (const HadamardTransform* transform = impl_->hadamard.find(name)) {
        rotated.resize(input.size());
        impl_->hadamard.apply(*transform, input.data(), rotated.data(), 1);
    }
    const Vec& x = rotated.empty() ? input : rotated;
    if ((expert == -1 && shape.size() > 2) ||
        (expert != -1 && (expert < 0 || shape.size() != 3 || uint64_t(expert) >= shape[2]))) {
        throw std::runtime_error("Qwen4: invalid expert selection for " + name);
    }
    const auto rows = shape.size() > 1 ? shape[1] : 1;
    if (rows > uint64_t(INT32_MAX)) throw std::runtime_error("Qwen4: too many output rows for " + name);
    if (t.info->type == QUANT_NVFP4) {
        if (expert < 0 || !impl_->st_model) throw std::runtime_error("Qwen4: NVFP4 mul requires expert index");
        const auto& grp = impl_->st_model->nvfp4_groups.at(name);
        std::vector<uint8_t> slab(grp.expert_bytes);
        grp.pack_expert(expert, slab.data());
        Vec result(rows);
        for (size_t r = 0; r < rows; ++r) {
            result[r] = nvfp4::dot_nvfp4_f32_ref(slab.data(), static_cast<int>(rows), t.width, static_cast<int>(r), x.data());
        }
        return result;
    }
    const size_t bytes = rows * t.row_bytes;
    const auto* host = t.data + (expert < 0 ? 0 : size_t(expert) * bytes);
    const auto* device = impl_->on_device_legacy(t, host, bytes, expert == -1);
    Vec result(rows);
    impl_->input.reserve(x.size() * sizeof(float));
    impl_->output.reserve(rows * sizeof(float));
    auto* dx = static_cast<float*>(impl_->input.data);
    auto* dy = static_cast<float*>(impl_->output.data);
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy matvec input");
    uint32_t mul_type = t.info->type;
    size_t mul_rb = t.row_bytes;
    if (const auto ov = impl_->gpu_overrides.find(name); ov != impl_->gpu_overrides.end() && t.gpu_data != nullptr) {
        mul_type = ov->second.type;
        mul_rb = ov->second.row_bytes;
    }
    dispatch(mul_type, [&](auto format) {
        matvec<decltype(format)::value><<<(rows + 3) / 4, dim3(32, 4)>>>(
            device, mul_rb, dx, dy, t.width, static_cast<int>(rows));
    });
    check(cudaGetLastError(), "launch matvec");
    check(cudaMemcpy(result.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost), "read matvec output");
    if (const auto it = impl_->active_lora->host.projections.find(name); it != impl_->active_lora->host.projections.end()) {
        add_lora_reference(it->second, x, result, expert, [](uint32_t type, const uint8_t* row, const Vec& input) {
            float val = 0.0f;
            dispatch(type, [&](auto format) {
                for (size_t i = 0; i < input.size(); ++i)
                    val = std::fma(unpack<decltype(format)::value>(row, static_cast<int>(i)), input[i], val);
            });
            return val;
        });
    }
    return result;
}

int Weights::prepare_gpu(std::span<const size_t> reserve, std::span<const size_t> borrow, size_t resident_extra,
                         bool skip_mtp, size_t secondary_budget,
                         const RemotePlacementConfig* secondary_cost) {
    return impl_->prepare_gpu(reserve, borrow, resident_extra, skip_mtp, secondary_budget, secondary_cost);
}

bool Weights::secondary_experts(int layer) const {
    return size_t(layer) < impl_->remote.size() && impl_->remote[layer];
}

TensorView Weights::view(const std::string& name) const {
    const Tensor& t = impl_->get(name);
    TensorView tv;
    tv.host = t.data;
    tv.data = t.gpu_data ? t.gpu_data : t.data;
    tv.type = t.info->type;
    tv.width = t.width;
    tv.rows = t.shape1;
    tv.experts = t.shape2;
    tv.row_bytes = t.row_bytes;
    tv.expert_bytes = (tv.type == QUANT_NVFP4) ? nvfp4::expert_bytes(tv.rows, tv.width)
                                               : static_cast<size_t>(t.shape1) * t.row_bytes;
    tv.total_bytes = t.total_bytes;
    if (impl_->st_model && tv.type == QUANT_NVFP4) {
        auto git = impl_->st_model->nvfp4_groups.find(name);
        if (git != impl_->st_model->nvfp4_groups.end()) tv.nvfp4_group = &git->second;
    }
    if (const auto ov = impl_->gpu_overrides.find(name); ov != impl_->gpu_overrides.end() && t.gpu_data != nullptr) {
        tv.type = ov->second.type;
        tv.row_bytes = ov->second.row_bytes;
        tv.expert_bytes = (tv.type == QUANT_NVFP4) ? ov->second.total_bytes
                                                   : static_cast<size_t>(t.shape1) * ov->second.row_bytes;
        tv.total_bytes = ov->second.total_bytes;
    }
    tv.file_idx = t.file_idx;
    tv.file_offset = t.file_offset;
    tv.on_gpu = (t.gpu_data != nullptr);
    if (const auto it = impl_->active_lora->device.find(name); it != impl_->active_lora->device.end()) tv.lora = &it->second;
    return tv;
}

const float* Weights::device_f32(const std::string& name) {
    return impl_->device_f32(name);
}

void Weights::load_lora(uint64_t generation, const std::string& spec) {
    if (!impl_->hadamard.empty())
        throw std::invalid_argument("LoRA adapters cannot be applied to prism.hadamard weights");
    if (!generation || impl_->live_loras.count(generation))
        throw std::invalid_argument("invalid or duplicate LoRA generation");
    Impl::Adapter adapter;
    adapter.host = impl_->read_lora({spec});
    if (impl_->gpu_prepared) {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query LoRA memory");
        Impl::upload_lora(adapter, free);
    }
    impl_->live_loras.emplace(generation, std::move(adapter));
}

void Weights::select_lora(uint64_t generation) {
    impl_->active_lora = generation ? &impl_->live_loras.at(generation) : &impl_->startup_lora;
}

size_t Weights::unload_lora(uint64_t generation) {
    const auto found = impl_->live_loras.find(generation);
    if (found == impl_->live_loras.end()) return 0;
    if (&found->second == impl_->active_lora) throw std::logic_error("cannot unload the active LoRA");
    size_t bytes = 0;
    for (const auto& buffer : found->second.buffers) bytes += buffer->size();
    impl_->live_loras.erase(found);
    return bytes;
}

std::pair<int, int> Weights::lora_ranks(uint64_t generation) const {
    const auto& host = impl_->live_loras.at(generation).host;
    return {host.dense_rank, host.expert_rank};
}

size_t Weights::gpu_bytes_used() const { return impl_->gpu_bytes; }
int Weights::dense_lora_rank() const { return impl_->active_lora->host.dense_rank; }
int Weights::expert_lora_rank() const { return impl_->active_lora->host.expert_rank; }
size_t Weights::expert_cache_bytes() const { return impl_->expert_cache; }
bool Weights::reserve_tight() const { return impl_->reserve_tight; }
int Weights::gpu_expert_layers() const { return impl_->gpu_exp_layers; }
int Weights::total_expert_layers() const { return impl_->total_exp_layers; }
const std::vector<std::string>& Weights::shard_paths() const { return impl_->file_paths; }

void pack_nvfp4_expert_group(const void* nvfp4_group, int expert, uint8_t* dst) {
    static_cast<const st::Nvfp4ExpertGroup*>(nvfp4_group)->pack_expert(expert, dst);
}

} // namespace qwen4
