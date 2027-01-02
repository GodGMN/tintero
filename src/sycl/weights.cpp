#include "attention_block.hpp"
#include "intel_device.hpp"
#include "host_vocabulary.hpp"
#include "projection.hpp"
#include "recurrent.hpp"
#include "qwen4/recurrent.hpp"
#include "qwen4/weight_file.hpp"

#include <array>
#include <cmath>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <iostream>
#include <list>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace qwen4 {

using tintero::intel::DeviceBuffer;

struct Weights::Impl {
    Arch arch;
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::unordered_map<std::string, Tensor> tensors;
#ifdef __linux__
    const Tensor* ple_table = nullptr;
    size_t page_size = 0;
#endif
    std::optional<sycl::queue> queue, shared_queue;
    std::optional<sycl::event> shared_done;
    using HostAllocator = sycl::usm_allocator<float, sycl::usm::alloc::host>;
    std::optional<std::vector<float, HostAllocator>> mixer_input;
    Vec mixer_fallback;
    std::optional<std::vector<float, HostAllocator>> decode_output;
    std::optional<DeviceBuffer<float>> shared_logit, shared_hidden, shared_output;
    bool subgroup32 = false, bmg_tiles = false;
    bool host_usm = false;
    bool half_attention = false;
    bool mtp = false, resident_projections = false;
    std::optional<DeviceBuffer<float>> mix_factors;
    bool xmx = false, xmx8 = false;
    std::optional<DeviceBuffer<sycl::half>> split_scores, sparse_values;
    std::optional<DeviceBuffer<int>> host_positions;
    size_t xmx_calls = 0, xmx_launches = 0;

    // Cache one matrix per entry, including only the selected slices of routed experts.
    // Copy directly from the file mapping. Keeping host mirrors would exhaust small systems.
    struct Entry {
        const uint8_t* key;
        DeviceBuffer<uint8_t> buffer;
    };
    std::optional<DeviceBuffer<tintero::intel::ExpertGroup>> expert_groups;
    std::optional<DeviceBuffer<float>> expert_scales;
    std::optional<DeviceBuffer<float>> input, output, gate, up, activated;
    // qwen35's separate GatedDeltaNet output gate projection.
    std::optional<DeviceBuffer<float>> gate_z;
    bool qwen35 = false, cpu_mode = false, scalar_reference = false, allow_host = false;
    bool started = false;
    std::string backend;
    // Static layers without an Intel GPU path, decided before READY.
    std::vector<std::string> host_layer_list;
    // Runtime invocations that actually took a host path (not a layer count).
    size_t host_calls = 0;
    using Candidate = TargetTiles::Winner;
    std::optional<tintero::intel::HostVocabulary> host_vocab;
    std::optional<DeviceBuffer<Candidate>> maxima;
    std::optional<DeviceBuffer<const uint8_t*>> draft_pages;
    std::optional<DeviceBuffer<uint8_t>> transient;
    struct Resident {
        DeviceBuffer<uint8_t> buffer;
        bool interleaved_iq = false;
        Resident(sycl::queue& queue, size_t bytes) : buffer(queue, bytes) {}
    };
    std::unordered_map<const uint8_t*, Resident> resident;
    std::unordered_map<const uint8_t*, DeviceBuffer<uint8_t>> pinned;
    // Some converters store BF16 router values in FP32 containers.
    // The file view stays untouched. Only omit low words proven to be zero.
    std::unordered_set<const uint8_t*> compact_routers;
    std::list<Entry> cache;
    std::unordered_map<const uint8_t*, std::list<Entry>::iterator> index;
    size_t budget = 0, cached = 0, chunk = 0;
    size_t hits = 0, misses = 0, staged_bytes = 0;

    Impl(const std::string& path, SyclOptions options) {
        files.push_back(std::make_unique<strata::GgufFile>(path));
        const auto* architecture = files[0]->get("general.architecture");
        if (!architecture || (architecture->s != "qwen4exp" && architecture->s != "qwen35"))
            throw std::runtime_error("Expected a qwen4exp or qwen35 GGUF");
        arch.name = architecture->s;
        qwen35 = arch.name == "qwen35";
        cpu_mode = options.cpu;
        scalar_reference = options.scalar_reference;
        allow_host = options.allow_host_layers;
        const auto listed = [&](const char* field) {
            const auto* value = files[0]->get(arch.key(field));
            return value && value->type == strata::MetaType::ARRAY && value->count > 0;
        };
        arch.hyper_connections = files[0]->get(arch.key("hyper_connection.count")) != nullptr;
        arch.moe = files[0]->get(arch.key("expert_count")) != nullptr;
        arch.ple = listed("ple.layers");
        arch.qsa = listed("attention.compress_ratios");
        arch.silu_recurrent_gate = arch.name == "qwen35";
        if (arch.hyper_connections != arch.moe)
            throw std::runtime_error("Qwen4: " + arch.name + " with hyper-connections but no experts, or the reverse");
        if (arch.dense() && (arch.ple || arch.qsa))
            throw std::runtime_error("Qwen4: " + arch.name + " dense blocks with PLE or sparse attention");
        if (qwen35 && files[0]->get("prism.hadamard.version"))
            throw std::runtime_error("SYCL does not support prism.hadamard weights");
        if (files[0]->get("split.count")) {
            const auto count = as_integer(metadata("split.count"), "split.count");
            if (count < 1 || count > 99999) throw std::runtime_error("Invalid GGUF shard count");
        }
        for (const auto& shard : resolve_shard_paths(path, *files[0]))
            files.push_back(std::make_unique<strata::GgufFile>(shard));
        for (size_t i = 0; i < files.size(); ++i) {
            const auto& file = *files[i];
            const auto* part = file.get("split.no");
            const auto* count = file.get("split.count");
            if ((part && part->u != i) || (count && count->u != files.size()))
                throw std::runtime_error("Inconsistent GGUF shard metadata: " + file.path());
            for (const auto& t : file.tensors()) {
                int elems, bytes;
                const auto width = t.shape.front();
                if (!strata::block_geometry(t.type, elems, bytes) || !width ||
                    width > INT32_MAX || width % elems)
                    throw std::runtime_error("Unsupported tensor or row width: " + t.name);
                const size_t stride = product(width / elems, bytes, t.name);
                size_t rows = 1;
                for (size_t j = 1; j < t.shape.size(); ++j)
                    rows = product(rows, t.shape[j], t.name);
                const auto size = product(rows, stride, t.name);
                const auto available = file.file_size() - file.data_start();
                if (t.offset > available || size > available - t.offset)
                    throw std::runtime_error("Tensor extends past end of GGUF: " + t.name);
                if (!tensors.emplace(t.name, Tensor{&t, file.tensor_data(t), int(width), rows,
                                                    stride, 1, 1, size}).second)
                    throw std::runtime_error("Duplicate tensor: " + t.name);
            }
        }
        if (qwen35 && options.mtp)
            throw std::invalid_argument("SYCL MTP requires a qwen4exp MoE model");
        if (qwen35 && options.host_vocab)
            throw std::invalid_argument("--host-vocab requires a qwen4exp model");
        if (options.preload_projections) options.preload_experts = true;
        if (!arch.moe && options.preload_experts && !options.preload_projections)
            throw std::invalid_argument("Dense SYCL models have no routed experts; use --preload-projections");
        if (options.mtp && (options.scalar_reference || options.cpu || !options.preload_experts))
            throw std::invalid_argument("SYCL MTP requires an Intel GPU and --preload-experts");
        if (options.host_vocab && (options.cpu || options.scalar_reference || !options.preload_experts))
            throw std::invalid_argument("--host-vocab requires an Intel GPU and --preload-experts");
        if (options.scalar_reference) {
            backend = "scalar";
            started = true;
            if (qwen35) std::cerr << "SYCL scalar-reference backend=scalar arch=qwen35 host_layers=n/a"
                                  << " host_calls=0 allow_host_layers=" << int(allow_host) << '\n';
            return;
        }
#ifdef __linux__
        // PLE probes unrelated rows of a large, file-backed hash table.
        // Avoid bringing unrelated pages into RAM on each cache miss.
        if (const auto it = tensors.find("per_layer_token_embd.weight"); it != tensors.end()) {
            const auto& table = it->second;
            const auto page = ::sysconf(_SC_PAGESIZE);
            if (page > 0) {
                ple_table = &table;
                page_size = size_t(page);
                const auto offset = reinterpret_cast<uintptr_t>(table.data) % size_t(page);
                ::madvise(const_cast<uint8_t*>(table.data) - offset, table.total_bytes + offset, MADV_RANDOM);
            }
        }
#endif
        queue.emplace(tintero::intel::make_queue(options.cpu));
        const auto device = queue->get_device();
        subgroup32 = tintero::intel::supports_subgroup32(device);
        host_usm = device.has(sycl::aspect::usm_host_allocations);
        if (subgroup32 && host_usm)
            decode_output.emplace(HostAllocator(*queue));
        half_attention = device.has(sycl::aspect::fp16) &&
            device.get_info<sycl::info::device::max_work_group_size>() >= SyclAttentionState::dim;
        bmg_tiles = options.preload_experts && subgroup32 && half_attention &&
                    tintero::intel::supports_bmg_tiles(device);
        if (options.host_vocab) {
#ifdef TINTERO_SYCL_TBB
            if (!bmg_tiles || !tintero::intel::HostVocabulary::supported())
                throw std::invalid_argument("--host-vocab requires BMG G21 and an AVX-512 host");
            host_vocab.emplace();
#else
            throw std::invalid_argument("--host-vocab requires a SYCL build with TBB");
#endif
        }
        if (options.xmx) {
            if (!half_attention || !tintero::intel::supports_xmx_attention(device))
                throw std::runtime_error("--xmx requires Intel GPU FP16 joint_matrix support for 4x16x16");
            xmx = true;
            xmx8 = tintero::intel::supports_xmx_attention(device, 8);
        }
        const size_t memory = device.get_info<sycl::info::device::global_mem_size>();
        const size_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
        constexpr size_t mib = 1u << 20;
        const size_t cap = options.preload_experts ? memory / 8 * 7 : memory / 4 * 3;
        budget = std::min(options.cache_mib, cap / mib) * mib;
        chunk = std::min(64 * mib, max_alloc);
        backend = backend_label(device.get_backend());
        // For a qwen35 MoE checkpoint, --preload-experts reduces the remaining
        // projection budget before static and runtime cache-fit decisions.
        const bool preload_before_fit = qwen35 && arch.moe && options.preload_experts;
        if (preload_before_fit) preload(max_alloc, options.max_context, options.preload_projections);
        if (qwen35) {
            classify_qwen35();
            if (!cpu_mode && !allow_host && !host_layer_list.empty())
                throw std::runtime_error("SYCL qwen35 layers without an Intel GPU path: " + host_layer_text() +
                                         "; refusing to start (use --allow-host-layers)");
        }
        started = true;
        std::cerr << "SYCL " << (options.cpu ? "CPU " : "Intel GPU ")
                  << device.get_info<sycl::info::device::name>() << " backend=" << backend
                  << " cache_mib=" << budget / mib;
        if (qwen35)
            std::cerr << " arch=qwen35 host_layers=" << host_layer_list.size()
                      << " host_layer_list=" << host_layer_text()
                      << " host_calls=0 allow_host_layers=" << int(allow_host);
        std::cerr << '\n';
        mtp = options.mtp;
        if (mtp && !(subgroup32 && half_attention))
            throw std::runtime_error("SYCL MTP requires 32-lane subgroups and device FP16 attention");
        if (options.preload_experts && !preload_before_fit)
            preload(max_alloc, options.max_context, options.preload_projections);
    }

    bool compact(const Tensor& t) const {
        return t.info->type == QUANT_F32 && compact_routers.contains(t.data);
    }

    uint32_t device_type(const Tensor& t) const {
        return compact(t) ? QUANT_BF16 : t.info->type;
    }

    size_t device_size(const Tensor& t) const {
        return compact(t) ? t.total_bytes / 2 : t.total_bytes;
    }

    static const char* backend_label(sycl::backend backend) {
        switch (backend) {
            case sycl::backend::ext_oneapi_level_zero: return "level_zero";
            case sycl::backend::opencl: return "opencl";
            case sycl::backend::ext_oneapi_cuda: return "cuda";
            case sycl::backend::ext_oneapi_hip: return "hip";
            case sycl::backend::ext_oneapi_native_cpu: return "native_cpu";
            default: return "unknown";
        }
    }

    const Tensor* find_tensor(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool shape_ok(const std::string& name, size_t columns, size_t rows) const {
        const auto* t = find_tensor(name);
        return t && t->info->shape.size() == 2 && t->width > 0 &&
               size_t(t->width) == columns && t->rows == rows;
    }

    bool tensor_elements(const std::string& name, size_t count) const {
        const auto* t = find_tensor(name);
        return t && t->width > 0 && t->rows > 0 && size_t(t->width) * t->rows == count;
    }

    std::string host_layer_text() const {
        if (host_layer_list.empty()) return "none";
        std::string text;
        for (size_t i = 0; i < host_layer_list.size(); ++i) {
            if (i) text += ',';
            text += host_layer_list[i];
        }
        return text;
    }

    // Decide all qwen35 layer device paths from static metadata, tensors and
    // cache fit before READY or the first request.
    void classify_qwen35() {
        host_layer_list.clear();
        if (!qwen35) return;
        const auto meta_int = [&](const char* field) {
            return as_integer(metadata(arch.key(field)), arch.key(field));
        };
        const int64_t blocks = meta_int("block_count");
        const auto* nextn = files[0]->get(arch.key("nextn_predict_layers"));
        const int64_t drafts = nextn ? as_integer(*nextn, arch.key("nextn_predict_layers")) : 0;
        if (blocks < 1 || blocks > INT32_MAX || drafts < 0 || drafts >= blocks)
            throw std::runtime_error("Invalid Qwen4 block count");
        const int layer_count = int(blocks - drafts);
        std::vector<int64_t> recurrent_layers;
        if (const auto* meta = files[0]->get(arch.key("attention.recurrent_layers"))) {
            if (meta->type != strata::MetaType::ARRAY)
                throw std::runtime_error("Invalid Qwen4 layer attention types");
            strata::MetaValue full;
            const auto* array = meta;
            if (meta->items.size() != meta->count) {
                files[0]->get_full(arch.key("attention.recurrent_layers"), full);
                array = &full;
            }
            const bool flags = array->elem == strata::MetaType::BOOL;
            for (const auto& item : array->items)
                recurrent_layers.push_back(flags ? int64_t(item.u != 0)
                                                 : as_integer(item, arch.key("attention.recurrent_layers")));
            if (recurrent_layers.size() < size_t(layer_count))
                throw std::runtime_error("missing Qwen4 layer attention types");
        } else {
            const int64_t interval = files[0]->get(arch.key("full_attention_interval"))
                ? meta_int("full_attention_interval") : 4;
            if (interval <= 0) throw std::runtime_error("Invalid Qwen4 attention interval");
            for (int i = 0; i < layer_count; ++i) recurrent_layers.push_back((i + 1) % interval != 0);
        }
        const size_t width = size_t(meta_int("embedding_length"));
        const size_t ff = size_t(meta_int("feed_forward_length"));
        if (!width || width > INT32_MAX || !ff || ff > INT32_MAX)
            throw std::runtime_error("Invalid Qwen4 dense dimensions");
        const bool has_device = queue.has_value();
        const int64_t attn_heads = meta_int("attention.head_count");
        const int64_t attn_kv_heads = meta_int("attention.head_count_kv");
        const int64_t attn_head_dim = meta_int("attention.key_length");
        const bool attention_base = has_device && half_attention && !arch.qsa &&
            attn_heads > 0 && attn_kv_heads > 0 && attn_heads % attn_kv_heads == 0 &&
            attn_head_dim == int64_t(SyclAttentionState::dim);
        const int64_t ssm_dim = meta_int("ssm.state_size");
        const int64_t ssm_keys = meta_int("ssm.group_count");
        const int64_t ssm_heads = meta_int("ssm.time_step_rank");
        const int64_t ssm_inner = meta_int("ssm.inner_size");
        const int64_t ssm_taps = meta_int("ssm.conv_kernel");
        const bool recurrent_base = has_device && ssm_dim == int64_t(SyclDeltaState::dim) &&
            ssm_taps == 4 && ssm_keys > 0 && ssm_heads > 0 && ssm_heads % ssm_keys == 0 &&
            ssm_inner == ssm_heads * ssm_dim && ssm_heads * ssm_dim <= INT32_MAX;
        for (int i = 0; i < layer_count; ++i) {
            const std::string prefix = "blk." + std::to_string(i) + ".";
            const bool recurrent = recurrent_layers[i] != 0;
            bool layer_ok = false;
            if (!recurrent) {
                if (attention_base) {
                    const size_t heads = size_t(attn_heads), kv = size_t(attn_kv_heads);
                    const size_t dim = size_t(attn_head_dim);
                    const size_t attn_width = heads * dim, kv_width = kv * dim;
                    const Tensor* q = find_tensor(prefix + "attn_q.weight");
                    const Tensor* k = find_tensor(prefix + "attn_k.weight");
                    const Tensor* v = find_tensor(prefix + "attn_v.weight");
                    const Tensor* out = find_tensor(prefix + "attn_output.weight");
                    layer_ok = shape_ok(prefix + "attn_q.weight", width, 2 * attn_width) &&
                        shape_ok(prefix + "attn_k.weight", width, kv_width) &&
                        shape_ok(prefix + "attn_v.weight", width, kv_width) &&
                        shape_ok(prefix + "attn_output.weight", attn_width, width) &&
                        tensor_elements(prefix + "attn_q_norm.weight", dim) &&
                        tensor_elements(prefix + "attn_k_norm.weight", dim) &&
                        fits(std::array{q, k, v, out});
                }
                if (!layer_ok) host_layer_list.push_back(prefix + "attention");
            } else {
                if (recurrent_base) {
                    const size_t keys = size_t(ssm_keys), heads = size_t(ssm_heads);
                    const size_t dim = size_t(ssm_dim), value_width = heads * dim;
                    const size_t channels = 2 * keys * dim + value_width;
                    const Tensor* qkv = nullptr;
                    const Tensor* qgate = nullptr;
                    bool qkv_ok = false;
                    if (const Tensor* merged = find_tensor(prefix + "attn_qkv_gate.weight")) {
                        if (shape_ok(prefix + "attn_qkv_gate.weight", width, channels + value_width)) {
                            qkv = merged;
                            qkv_ok = true;
                        }
                    } else if (shape_ok(prefix + "attn_qkv.weight", width, channels) &&
                               shape_ok(prefix + "attn_gate.weight", width, value_width)) {
                        qkv = find_tensor(prefix + "attn_qkv.weight");
                        qgate = find_tensor(prefix + "attn_gate.weight");
                        qkv_ok = true;
                    }
                    const Tensor* ba = nullptr;
                    const Tensor* alpha = nullptr;
                    bool ba_ok = false;
                    if (const Tensor* merged = find_tensor(prefix + "ssm_beta_alpha.weight")) {
                        if (shape_ok(prefix + "ssm_beta_alpha.weight", width, 2 * heads)) {
                            ba = merged;
                            ba_ok = true;
                        }
                    } else if (shape_ok(prefix + "ssm_beta.weight", width, heads) &&
                               shape_ok(prefix + "ssm_alpha.weight", width, heads)) {
                        ba = find_tensor(prefix + "ssm_beta.weight");
                        alpha = find_tensor(prefix + "ssm_alpha.weight");
                        ba_ok = true;
                    }
                    const Tensor* out = find_tensor(prefix + "ssm_out.weight");
                    const bool params = tensor_elements(prefix + "ssm_conv1d.weight", 4 * channels) &&
                        tensor_elements(prefix + "ssm_dt.bias", heads) &&
                        tensor_elements(prefix + "ssm_a", heads) &&
                        tensor_elements(prefix + "ssm_norm.weight", dim);
                    if (qkv_ok && ba_ok && shape_ok(prefix + "ssm_out.weight", value_width, width) && params) {
                        std::vector<const Tensor*> chain{qkv, ba, out};
                        if (qgate) chain.insert(chain.begin() + 1, qgate);
                        if (alpha) chain.insert(chain.end() - 1, alpha);
                        layer_ok = fits(chain);
                    }
                }
                if (!layer_ok) host_layer_list.push_back(prefix + "recurrent");
            }
            if (!arch.moe) {
                bool ffn_ok = false;
                if (has_device && shape_ok(prefix + "ffn_gate.weight", width, ff) &&
                    shape_ok(prefix + "ffn_up.weight", width, ff) &&
                    shape_ok(prefix + "ffn_down.weight", ff, width)) {
                    const Tensor* gate = find_tensor(prefix + "ffn_gate.weight");
                    const Tensor* up = find_tensor(prefix + "ffn_up.weight");
                    const Tensor* down = find_tensor(prefix + "ffn_down.weight");
                    ffn_ok = fits(std::array{gate, up, down});
                }
                if (!ffn_ok) host_layer_list.push_back(prefix + "ffn");
            }
        }
    }

    // Scan each eligible router once. A nonzero low word anywhere in a
    // matrix keeps that entire router on the ordinary FP32 path.
    void plan_routers() {
        if (!bmg_tiles) return;
        for (const auto& [name, t] : tensors) {
            if (name.ends_with(".ffn_gate_inp.weight") && t.info->type == QUANT_F32 &&
                t.info->shape.size() == 2 && t.width == 2048 && t.rows == 256 &&
                t.total_bytes <= std::min(budget, chunk) && tintero::intel::router_words({t.data, t.total_bytes}))
                compact_routers.insert(t.data);
        }
        if (!compact_routers.empty()) std::cerr << "SYCL compact_routers=" << compact_routers.size() << '\n';
    }

    // Include every projection that can enter the cache. Counting
    // unused draft weights without MTP gives a conservative upper bound.
    size_t projection_bytes(int context, std::vector<const Tensor*>* plan) const {
        const auto* top = files.front()->get(arch.key("attention.indexer.top_k"));
        const bool dense = context > 0 && top && context <= as_integer(*top, "attention.indexer.top_k");
        size_t required = 0;
        for (const auto& [name, t] : tensors) {
            if (t.info->shape.size() != 2 && !name.ends_with("ffn_gate_inp_shexp.weight")) continue;
            if (name == "per_layer_token_embd.weight" || name.ends_with("_conv1d.weight") ||
                (name == "token_embd.weight" && tensors.contains("output.weight")) ||
                (dense && name.ends_with("indexer.q_proj.weight"))) continue;
            const auto bytes = device_size(t);
            if (bytes > SIZE_MAX - required) throw std::runtime_error("SYCL projection size overflow");
            required += bytes;
            if (plan) plan->push_back(&t);
        }
        return required;
    }

    // Only the optional prediction layer can spill to pinned USM.
    // Its matrices retain their original precision.
    void plan_draft(int layer, size_t required) {
        if (required <= budget) return;
        const auto prefix = "blk." + std::to_string(layer) + ".";
        const auto excess = required - budget;
        size_t placed = 0;
        if (host_usm) {
            for (const char* suffix : {"nextn.eh_proj.weight", "nextn.hc_head_up.weight",
                                       "nextn.hc_head_down.weight", "indexer.k_proj.weight"}) {
                if (!tensors.contains(prefix + suffix)) continue;
                const auto& t = get(prefix + suffix);
                if (t.info->shape.size() != 2 || t.total_bytes > chunk) continue;
                auto& w = pinned.try_emplace(t.data, *queue, t.total_bytes, sycl::usm::alloc::host).first->second;
                std::memcpy(w.data(), t.data, t.total_bytes);
                if (pack_dense(t)) tintero::intel::pack_dense(*queue, w, t.info->type);
                placed += t.total_bytes;
                if (placed >= excess) break;
            }
        }
        if (placed < excess)
            throw std::runtime_error("Insufficient SYCL cache for MTP and resident target projections");
        std::cerr << "SYCL mtp_pinned_bytes=" << placed << '\n';
    }

    // Read expert tensors in physical file order. A single device allocation per
    // tensor avoids thousands of small allocations and unaligned disk accesses.
    void preload(size_t max_alloc, int context, bool eager) {
        const auto blocks = as_integer(metadata(arch.key("block_count")), arch.key("block_count"));
        const auto* auxiliary = files.front()->get(arch.key("nextn_predict_layers"));
        const auto drafts = auxiliary ? as_integer(*auxiliary, arch.key("nextn_predict_layers")) : 0;
        if (blocks < 1 || blocks > INT32_MAX || drafts < 0 || drafts >= blocks)
            throw std::runtime_error("Invalid Qwen4 block count");
        if (mtp && drafts != 1) throw std::runtime_error("SYCL MTP requires one embedded prediction layer");
        auto unused_draft = [&](const std::string& name) {
            if (!drafts || mtp || !name.starts_with("blk.")) return false;
            const auto end = name.find('.', 4);
            return std::stoi(name.substr(4, end - 4)) >= blocks - drafts;
        };
        size_t required = 0;
        std::vector<const Tensor*> selected;
        for (const auto& file : files) {
            const size_t first = selected.size();
            for (const auto& info : file->tensors()) {
                if (info.shape.size() != 3 || !info.name.ends_with("_exps.weight")) continue;
                if (unused_draft(info.name)) continue;
                const auto& t = get(info.name);
                if (t.total_bytes > max_alloc || t.total_bytes > budget - required)
                    throw std::runtime_error("Experts exceed SYCL allocation or --cache-mib limit");
                required += t.total_bytes;
                selected.push_back(&t);
            }
            std::sort(selected.begin() + first, selected.end(), [](const Tensor* a, const Tensor* b) {
                return a->info->offset < b->info->offset;
            });
        }
        if (arch.moe && selected.empty()) throw std::runtime_error("No routed expert tensors found");
        budget -= required;
        plan_routers();
        std::vector<const Tensor*> projections;
        if (mtp || bmg_tiles || eager) {
            const size_t bytes = projection_bytes(context, eager ? &projections : nullptr);
            if (mtp) plan_draft(int(blocks - drafts), bytes);
            resident_projections = mtp || bytes <= budget;
            if (eager && !resident_projections)
                throw std::runtime_error("Projections exceed remaining SYCL --cache-mib limit");
        }
        const auto max_group = queue->get_device().get_info<sycl::info::device::max_work_group_size>();
        for (const auto* t : selected) {
            auto& entry = resident.try_emplace(t->data, *queue, t->total_bytes).first->second;
            auto& dst = entry.buffer;
            if (dst.size() != t->total_bytes) throw std::runtime_error("Conflicting expert lengths");
            for (size_t offset = 0; offset < t->total_bytes; offset += chunk) {
                queue->memcpy(dst.data() + offset, t->data + offset,
                              std::min(chunk, t->total_bytes - offset)).wait_and_throw();
            }
            // Keep each expert intact even when mul() selects just one of
            // them. Other shapes retain their original GGUF layout.
            const auto rows = t->info->shape[1];
            const auto tile = tintero::intel::iq_tile_rows(t->info->type);
            entry.interleaved_iq = subgroup32 && max_group >= 256 && tile && rows % tile == 0 &&
                (t->width == 512 || t->width == 2048) &&
                rows * t->row_bytes <= chunk && t->total_bytes <= UINT32_MAX;
            if (entry.interleaved_iq) tintero::intel::interleave_iq(*queue, dst, t->width, t->info->type);
        }
        if (eager) {
            // Populate the same entries as mul(), including row-aligned
            // vocabulary slices. The first request can use the warm path.
            std::sort(projections.begin(), projections.end(), [](const Tensor* a, const Tensor* b) {
                return a->info->offset < b->info->offset;
            });
            for (const auto* t : projections) {
                if (unused_draft(t->info->name)) continue;
                const size_t bytes = (chunk / t->row_bytes) * t->row_bytes;
                if (!bytes) throw std::runtime_error("Row exceeds SYCL chunk size: " + t->info->name);
                for (size_t pos = 0; pos < t->total_bytes; pos += bytes)
                    matrix(*t, t->data + pos, std::min(bytes, t->total_bytes - pos));
            }
            queue->wait_and_throw();
            std::cerr << "SYCL preloaded_projection_bytes=" << cached << '\n';
        }
        std::cerr << "SYCL resident_expert_bytes=" << required << " remaining_cache_bytes=" << budget << '\n';
    }

    // Only reformat a complete, cacheable dense matrix. Resident experts
    // and streamed chunks always keep their own layout.
    bool packed_mixer(const Tensor& t) const {
        if (!bmg_tiles || t.info->type != QUANT_Q8_0 || t.info->shape.size() != 2 ||
            t.total_bytes > std::min(budget, chunk)) return false;
        const auto& name = t.info->name;
        const bool down = t.width == 8192 && t.rows == 260 &&
            (name.ends_with("hc_attn_down_inject.weight") || name.ends_with("hc_ffn_down_inject.weight"));
        const bool up = t.width == 256 && t.rows == 8192 &&
            (name.ends_with("hc_attn_up.weight") || name.ends_with("hc_ffn_up.weight"));
        return (down || up) && !pinned.contains(t.data);
    }

    bool packed_shared(const Tensor& t) const {
        if (!bmg_tiles || t.info->type != QUANT_Q8_0 || t.info->shape.size() != 2 ||
            t.total_bytes > std::min(budget, chunk)) return false;
        const auto& name = t.info->name;
        const bool down = t.width == 512 && t.rows == 2048 && name.ends_with("down_shexp.weight");
        const bool up = t.width == 2048 && t.rows == 512 &&
            (name.ends_with("gate_shexp.weight") || name.ends_with("up_shexp.weight"));
        return (down || up) && !pinned.contains(t.data);
    }

    bool packed_output(const Tensor& t) const {
        // Each 64 MiB slice packs independently. Avoid repacking on each
        // token when the projection cache has to stream the vocabulary.
        // Dense qwen35 models often tie token_embd as the output head.
        const auto& name = t.info->name;
        const bool output = name == "output.weight" ||
            (qwen35 && name == "token_embd.weight" && !tensors.contains("output.weight"));
        return resident_projections && bmg_tiles && subgroup32 && t.width == 2048 &&
               t.info->type == QUANT_Q6_K && t.info->shape.size() == 2 &&
               output && t.total_bytes > chunk;
    }

    bool packed_block_output(const Tensor& t) const {
        if (!resident_projections || !bmg_tiles || !subgroup32 || t.width != 4096 || t.rows != 2048 ||
            t.info->type != QUANT_Q6_K || t.info->shape.size() != 2 || t.total_bytes > chunk) return false;
        const auto& name = t.info->name;
        return name.ends_with(".ssm_out.weight") || name.ends_with(".attn_output.weight");
    }

    bool pack_dense(const Tensor& t) const {
        const auto type = t.info->type;
        const bool tiled = bmg_tiles && (type == QUANT_Q5_K || type == QUANT_Q4_K);
        return subgroup32 && (tiled || type == QUANT_IQ4_XS) && t.info->shape.size() == 2 &&
               t.rows % 4 == 0 && t.total_bytes <= std::min(budget, chunk);
    }

    const DeviceBuffer<uint8_t>& matrix(const Tensor& t) {
        return matrix(t, t.data, t.total_bytes);
    }

    const DeviceBuffer<uint8_t>& matrix(const Tensor& t, const uint8_t* data, size_t bytes) {
        const bool pack_router = compact(t);
        if (pack_router) {
            if (data != t.data || bytes != t.total_bytes)
                throw std::logic_error("Expected a complete SYCL router");
            bytes /= 2;
        }
        if (auto hit = index.find(data); hit != index.end()) {
            if (hit->second->buffer.size() != bytes)
                throw std::runtime_error("Conflicting GGUF matrix lengths");
            ++hits;
            cache.splice(cache.begin(), cache, hit->second);
            return hit->second->buffer;
        }
        if (!pinned.empty()) {
            if (const auto it = pinned.find(data); it != pinned.end()) {
                if (it->second.size() != bytes) throw std::runtime_error("Conflicting pinned matrix lengths");
                return it->second;
            }
        }
        ++misses;
        staged_bytes += bytes;
        if (bytes > budget) {
            if (!transient || transient->size() != bytes) transient.emplace(*queue, bytes);
            queue->memcpy(transient->data(), data, bytes).wait_and_throw();
            return *transient;
        }
        // A resident mixer can still be reading its two cached matrices.
        if (cached > budget - bytes) queue->wait_and_throw();
        while (cached > budget - bytes) {
            cached -= cache.back().buffer.size();
            index.erase(cache.back().key);
            cache.pop_back();
        }
        DeviceBuffer<uint8_t> buffer(*queue, bytes);
        if (pack_router) {
            std::vector<uint16_t> high(bytes / 2);
            if (!tintero::intel::router_words({data, t.total_bytes}, high))
                throw std::runtime_error("SYCL router storage is no longer exact");
            queue->memcpy(buffer.data(), high.data(), bytes).wait_and_throw();
        } else if (packed_mixer(t) || packed_shared(t)) {
            if (!transient || transient->size() < bytes) transient.emplace(*queue, bytes);
            queue->memcpy(transient->data(), data, bytes).wait_and_throw();
            if (packed_shared(t)) tintero::intel::pack_q8_shared(*queue, *transient, buffer, t.width);
            else tintero::intel::pack_q8_mixer(*queue, *transient, buffer, t.width);
        } else queue->memcpy(buffer.data(), data, bytes).wait_and_throw();
        if (packed_output(t) || packed_block_output(t))
            tintero::intel::pack_q6_tiles(*queue, buffer, t.width);
        if (pack_dense(t)) tintero::intel::pack_dense(*queue, buffer, t.info->type);
        cache.push_front({data, std::move(buffer)});
        index.emplace(data, cache.begin());
        cached += bytes;
        return cache.front().buffer;
    }

    void reserve(std::optional<DeviceBuffer<float>>& buffer, size_t count) {
        if (buffer && buffer->size() >= count) return;
        // A subsequent projection can grow scratch borrowed by the mixer.
        if (buffer) queue->wait_and_throw();
        buffer.emplace(*queue, count);
    }

    // Small decode results can be written straight to host USM.
    // Wait for their producer before the host reads or reuses them.
    float* decode_target(size_t batch, size_t count, size_t max_batch = 1) {
        if (batch > max_batch || !decode_output) return nullptr;
        if (decode_output->size() < count) decode_output->resize(count);
        return decode_output->data();
    }

    void read_result(Vec& result, const float* src, bool on_host) {
        if (on_host) {
            queue->wait_and_throw();
            std::copy_n(src, result.size(), result.data());
        } else {
            queue->copy(src, result.data(), result.size()).wait_and_throw();
        }
    }

    void prepare_input(PromptInput x) {
        if (!x.resident) reserve(input, x.size());
        else if (!input || input->size() < x.size())
            throw std::logic_error("Invalid resident mixer input size");
    }

    // A chain must fit even on a cold cache. Touch every matrix in order
    // before submitting any work, so that later misses cannot evict its inputs.
    template<class Range>
    bool fits(const Range& chain) const {
        size_t available = budget;
        for (const auto* t : chain) {
            const size_t bytes = device_size(*t);
            if (bytes > std::min(available, chunk)) return false;
            available -= bytes;
        }
        return true;
    }

    static void check_projection(const Tensor& t, size_t columns, size_t rows) {
        if (t.info->shape.size() != 2 || size_t(t.width) != columns || t.rows != rows)
            throw std::runtime_error("Invalid SYCL projection: " + t.info->name);
    }

    bool bf16_attention(const Tensor& t) const {
        return bmg_tiles && subgroup32 && t.info->type == QUANT_BF16 && t.info->shape.size() == 2 &&
               t.width == 2048 && t.rows == 512;
    }

    sycl::event project_to(const Tensor& t, const DeviceBuffer<uint8_t>& w,
                           const DeviceBuffer<float>& src, std::span<float> dst, size_t batch = 1) {
        if (packed_block_output(t)) {
            if (!(batch == 1 || Weights::is_prompt_batch(batch)) || src.size() < batch * 4096 ||
                dst.size() < batch * 2048 || w.size() != t.total_bytes)
                throw std::invalid_argument("Invalid Q6_K block projection buffers");
            return tintero::intel::project_q6_tiles(*queue, t.width, w.data(), src.data(), dst.data(),
                                                     t.rows, t.rows, batch);
        }
        if (bf16_attention(t) && (batch == 1 || Weights::is_prompt_batch(batch)) &&
            src.size() >= batch * 2048 && dst.size() >= batch * 512 && w.size() == t.total_bytes)
            return tintero::intel::project_bf16_rows(*queue, batch, src.data(), w.data(), dst.data());
        return tintero::intel::project(*queue, device_type(t), t.width, {w.data(), w.size()}, src, dst, t.rows,
                                        {.count = batch, .separate_inputs = batch > 1,
                                         .subgroup32 = subgroup32, .tokens = batch,
                                         .prompt = batch > 1, .packed_dense = pack_dense(t),
                                         .packed_q8 = packed_mixer(t), .shared_q8 = packed_shared(t)});
    }

    void project(const Tensor& t, const DeviceBuffer<uint8_t>& w,
                 const DeviceBuffer<float>& src, DeviceBuffer<float>& dst, size_t batch = 1) {
        project_to(t, w, src, {dst.data(), dst.size()}, batch);
    }

    // Both attention paths have already checked the matrix dimensions
    // and reserved the same input and two independent scratch buffers.
    void project_kv(const Tensor& key, const DeviceBuffer<uint8_t>& wk,
                    const Tensor& value, const DeviceBuffer<uint8_t>& wv, size_t batch) {
        if (bf16_attention(key) && bf16_attention(value)) {
            tintero::intel::project_bf16_rows(*queue, batch, input->data(), wk.data(), up->data(),
                                              wv.data(), activated->data());
        } else {
            project(key, wk, *input, *up, batch);
            project(value, wv, *input, *activated, batch);
        }
    }

    void project_result(const Tensor& t, const DeviceBuffer<uint8_t>& w,
                        const DeviceBuffer<float>& src, Vec& result, size_t batch) {
        if (auto* host = decode_target(batch, result.size())) {
            project_to(t, w, src, {host, result.size()});
            read_result(result, host, true);
        } else {
            project(t, w, src, *output, batch);
            read_result(result, output->data(), false);
        }
    }

    bool cached_matrix(const Tensor& t) const {
        auto hit = index.find(t.data);
        return hit != index.end() && hit->second->buffer.size() == device_size(t);
    }

    // Only use after checking every matrix in the chain. A miss could evict
    // a buffer still referenced by an earlier asynchronous projection.
    const DeviceBuffer<uint8_t>& cached_weights(const Tensor& t) {
        auto entry = index.at(t.data);
        ++hits;
        cache.splice(cache.begin(), cache, entry);
        return entry->buffer;
    }

    void project_cached(const Tensor& t, const DeviceBuffer<float>& src, DeviceBuffer<float>& dst, size_t batch = 1) {
        project(t, cached_weights(t), src, dst, batch);
    }

    // Append the shared expert gate to the router projection. Only the
    // routed scores cross PCIe. The extra row stays on the device until
    // the final mixture consumes it, with fixed_dot's exact reduction.
    sycl::event project_router(const uint8_t* weights, const uint8_t* shared, const float* x, float* scores) {
        auto* scalar = shared_logit->data();
        return queue->parallel_for(sycl::nd_range<1>(257 * 256, 256),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const unsigned lane = it.get_local_id(0), row = it.get_group(0);
            constexpr unsigned stride = 2048 * sizeof(float);
            const auto* p = row == 256 ? shared : weights + row * stride;
            float sum = 0;
#pragma unroll 8
            for (unsigned j = lane; j < 2048; j += 256) {
                const float v = unpack<QUANT_F32>(p, j);
                sum += v * x[j];
            }
            const float dot = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            if (!lane) {
                if (row == 256) *scalar = dot;
                else scores[row] = dot;
            }
        });
    }

    // One subgroup owns matching Q8 rows from both shared-expert matrices.
    // Reuse each input and write only the activated product.
    template<unsigned batch>
    void shared_swiglu(const Tensor& gate_tensor, const Tensor& up_tensor, float* y) {
        const auto* wg = cached_weights(gate_tensor).data();
        const auto* wu = cached_weights(up_tensor).data();
        const auto* x = input->data();
        if (packed_shared(gate_tensor)) {
            tintero::intel::shared_swiglu_q8(*queue, wg, wu, x, y, batch);
            return;
        }
        queue->parallel_for(sycl::nd_range<1>(512 * 32, 32),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const unsigned lane = it.get_local_id(0), row = it.get_group(0);
            const auto* g = wg + row * (2048 / 32 * 34);
            const auto* u = wu + row * (2048 / 32 * 34);
            float gate[batch]{}, up[batch]{};
#pragma unroll 8
            for (unsigned i = lane; i < 2048; i += 32) {
                const float gv = unpack<QUANT_Q8_0>(g, i), uv = unpack<QUANT_Q8_0>(u, i);
#pragma unroll
                for (unsigned t = 0; t < batch; ++t) {
                    const float v = x[t * 2048 + i];
                    gate[t] += gv * v;
                    up[t] += uv * v;
                }
            }
#pragma unroll
            for (unsigned t = 0; t < batch; ++t) {
                const float a = sycl::reduce_over_group(it.get_sub_group(), gate[t], sycl::plus<float>());
                const float b = sycl::reduce_over_group(it.get_sub_group(), up[t], sycl::plus<float>());
                if (!lane) y[t * 512 + row] = (a / (1.0f + sycl::exp(-a))) * b;
            }
        });
    }

    // The router and the shared expert can read the mixed input
    // independently. Capture the producer before submitting the router.
    std::optional<sycl::event> shared_input() const {
        if (!resident_projections || !bmg_tiles) return std::nullopt;
        return queue->ext_oneapi_get_last_event();
    }

    // Only borrow cached weights. Private outputs remain valid even
    // if the routed expert scratch must grow before the queue drains.
    void start_shared(Router& router, size_t batch, const std::optional<sycl::event>& producer) {
        if (batch > draft_batch || !subgroup32 || resident.empty()) return;
        const auto& sg = get(router.prefix + "gate_shexp.weight");
        const auto& su = get(router.prefix + "up_shexp.weight");
        const auto& sd = get(router.prefix + "down_shexp.weight");
        const auto& ss = get(router.prefix + "gate_inp_shexp.weight");
        const auto ready = [&](const Tensor& t, size_t columns, size_t rows) {
            return t.info->shape.size() <= 2 && size_t(t.width) == columns &&
                   t.rows == rows && cached_matrix(t);
        };
        if (packed_shared(sg) != packed_shared(su) ||
            sg.info->type != QUANT_Q8_0 || su.info->type != QUANT_Q8_0 ||
            !ready(sg, 2048, 512) || !ready(su, 2048, 512) || !ready(sd, 512, 2048) ||
            !ready(ss, 2048, 1)) return;
        reserve(shared_hidden, draft_batch * 512);
        reserve(shared_output, draft_batch * 2048);
        if (producer && router.shared_logit && packed_shared(sg) && packed_shared(sd)) {
            // Use the same context for the device USM pointers. Only the
            // combined expert output needs the result of this queue.
            if (!shared_queue)
                shared_queue.emplace(queue->get_context(), queue->get_device(), tintero::intel::rethrow_async,
                                     sycl::property::queue::in_order{});
            router.pending = this;
            shared_queue->ext_oneapi_submit_barrier({*producer});
            tintero::intel::shared_swiglu_q8(*shared_queue, cached_weights(sg).data(), cached_weights(su).data(),
                                             input->data(), shared_hidden->data(), batch);
            shared_done = tintero::intel::shared_down_q8(*shared_queue, cached_weights(sd).data(),
                                                         shared_hidden->data(), shared_output->data(), batch);
            router.shared_output = shared_output->data();
            return;
        }
        if (batch == 1) shared_swiglu<1>(sg, su, shared_hidden->data());
        else if (batch == 2) shared_swiglu<2>(sg, su, shared_hidden->data());
        else if (batch == 3) shared_swiglu<3>(sg, su, shared_hidden->data());
        else if (batch == 4) shared_swiglu<4>(sg, su, shared_hidden->data());
        else shared_swiglu<5>(sg, su, shared_hidden->data());
        project_cached(sd, *shared_hidden, *shared_output, batch);
        if (!router.shared_logit) {
            reserve(shared_logit, draft_batch);
            project_cached(ss, *input, *shared_logit, batch);
            router.shared_logit = shared_logit->data();
        }
        router.shared_output = shared_output->data();
        router.pending = this;
    }

    ~Impl() {
        if (xmx) std::cerr << "SYCL xmx_attention_calls=" << xmx_calls << " xmx_attention_launches=" << xmx_launches << '\n';
        if (qwen35 && started) {
            if (scalar_reference)
                std::cerr << "SYCL qwen35 scalar_reference=1 host_layers=n/a host_calls=" << host_calls << '\n';
            else
                std::cerr << "SYCL qwen35 host_layers=" << host_layer_list.size()
                          << " host_calls=" << host_calls << '\n';
        }
        if (queue)
            std::cerr << "SYCL weights cache_hits=" << hits << " misses=" << misses
                      << " cached_bytes=" << cached << " staged_bytes=" << staged_bytes << '\n';
    }

    // A qwen35 layer that has no Intel GPU path must not run silently on
    // the host. The static list was checked at load; this is the runtime
    // call counter for fallbacks that execute.
    void note_host_layer(const std::string& description) {
        if (!qwen35) return;
        const bool explicit_mode = scalar_reference || cpu_mode;
        if (!explicit_mode && !allow_host) {
            std::cerr << "SYCL qwen35 runtime host call refused: " << description << '\n';
            throw std::runtime_error("SYCL qwen35 layer " + description +
                                     " has no Intel GPU path; refusing host execution (use --allow-host-layers)");
        }
        ++host_calls;
        if (!explicit_mode)
            std::cerr << "SYCL qwen35 host call: " << description << '\n';
    }

    const Tensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const strata::MetaValue* meta_get(const std::string& key) const {
        return files.empty() ? nullptr : files[0]->get(key);
    }

    const strata::MetaValue& metadata(const std::string& key) const {
        const auto* value = meta_get(key);
        if (!value) throw std::runtime_error("Missing metadata: " + key);
        return *value;
    }
};

Weights::Router::~Router() {
    // A fallback or an exception can skip the final output read. Finish
    // use of the borrowed input before it can be resized or destroyed.
    if (pending) {
        if (pending->shared_queue) pending->shared_queue->wait();
        pending->shared_done.reset();
        pending->queue->wait();
    }
}

Weights::Weights(const std::string& path, SyclOptions options)
    : impl_(std::make_unique<Impl>(path, options)) {}
Weights::~Weights() = default;

#include "qwen4/weight_accessors.inc"

bool Weights::can_batch() const {
    return impl_->subgroup32 && impl_->half_attention &&
           (impl_->arch.moe ? !impl_->resident.empty() : true);
}

void Weights::synchronize() {
    if (impl_->shared_queue) impl_->shared_queue->wait_and_throw();
    if (impl_->queue) impl_->queue->wait_and_throw();
}

void Weights::note_host_layer(const std::string& description) {
    impl_->note_host_layer(description);
}

size_t Weights::host_layers() const { return impl_->host_layer_list.size(); }

std::vector<std::string> Weights::host_layer_list() const { return impl_->host_layer_list; }

size_t Weights::host_calls() const { return impl_->host_calls; }

bool Weights::allow_host_layers() const { return impl_->allow_host; }

bool Weights::mtp_enabled() const { return impl_->mtp; }

void Weights::prefetch_ple_row(int64_t index) const {
#ifdef __linux__
    const auto* t = impl_->ple_table;
    if (!t || index < 0 || size_t(index) >= t->rows) return;
    const auto* row = t->data + size_t(index) * t->row_bytes;
    const auto offset = reinterpret_cast<uintptr_t>(row) % impl_->page_size;
    // Best effort only. The regular row lookup still validates and reads the data.
    ::madvise(const_cast<uint8_t*>(row) - offset, offset + t->row_bytes, MADV_WILLNEED);
#else
    (void)index;
#endif
}

void Weights::append_kv(const std::string& prefix, const Vec& x, AttentionState& state, size_t batch) {
    constexpr size_t dim = SyclAttentionState::dim;
    if (!impl_->mtp || state.head_dim != dim || (batch != 1 && !is_prompt_batch(batch)) || x.size() % batch)
        throw std::logic_error("Invalid SYCL MTP attention inputs");
    const auto& key = impl_->get(prefix + "attn_k.weight");
    const auto& value = impl_->get(prefix + "attn_v.weight");
    const size_t width = dim * state.kv_heads;
    Impl::check_projection(key, x.size() / batch, width);
    Impl::check_projection(value, x.size() / batch, width);
    if (!impl_->fits(std::array{&key, &value})) throw std::runtime_error("SYCL MTP attention exceeds cache");
    auto& q = *impl_->queue;
    if (!state.device) state.device = std::make_shared<SyclAttentionState>(q, state);
    state.device->reserve(q, state, 0, batch);
    const auto& wk = impl_->matrix(key);
    const auto& wv = impl_->matrix(value);
    impl_->reserve(impl_->input, x.size());
    impl_->reserve(impl_->up, batch * width);
    impl_->reserve(impl_->activated, batch * width);
    try {
        q.copy(x.data(), impl_->input->data(), x.size());
        impl_->project_kv(key, wk, value, wv, batch);
        state.device->append(q, state, state.positions, batch, impl_->up->data(), impl_->activated->data());
        q.wait_and_throw();
    } catch (...) {
        q.wait();
        throw;
    }
}

bool Weights::attention_block(const std::string& prefix, PromptInput x,
                              std::span<std::vector<int>> selections, AttentionState& state, Vec& output,
                              std::span<Vec> partial_pools) {
    constexpr size_t dim = SyclAttentionState::dim;
    if (!impl_->half_attention || state.head_dim != dim) return false;
    const size_t batch = selections.size();
    if (batch != 1 && (!is_prompt_batch(batch) || !can_batch() || x.size() % batch)) return false;
    const auto& query = impl_->get(prefix + "attn_q.weight");
    const auto& key = impl_->get(prefix + "attn_k.weight");
    const auto& value = impl_->get(prefix + "attn_v.weight");
    const auto& out = impl_->get(prefix + "attn_output.weight");
    if (!impl_->fits(std::array{&query, &key, &value, &out})) return false;
    const size_t width = dim * state.heads, kv_width = dim * state.kv_heads;
    Impl::check_projection(query, x.size() / batch, 2 * width);
    Impl::check_projection(key, x.size() / batch, kv_width);
    Impl::check_projection(value, x.size() / batch, kv_width);
    Impl::check_projection(out, width, x.size() / batch);

    const size_t index_dim = state.index_k_norm.size();
    const auto* ik = state.pool_size ? &impl_->get(prefix + "indexer.k_proj.weight") : nullptr;
    const auto* iq = ik && (state.positions + int(batch)) / state.pool_size > state.top_pools
        ? &impl_->get(prefix + "indexer.q_proj.weight") : nullptr;
    if (ik) Impl::check_projection(*ik, x.size() / batch, index_dim);
    if (iq) Impl::check_projection(*iq, x.size() / batch, index_dim * state.index_heads);
    const size_t nkeys = ik ? index_dim * batch : 0;
    const size_t nqueries = iq ? nkeys * state.index_heads : 0;
    const size_t count = nkeys + nqueries;
    // A cold chain must fit before borrowing any cached buffers. Smaller
    // caches retain the two independent indexer projections.
    const bool paired = ik && (iq ? impl_->fits(std::array{ik, iq, &query, &key, &value, &out})
                                  : impl_->fits(std::array{ik, &query, &key, &value, &out}));
    if (x.resident && ((!paired && ik && batch == 1) || !impl_->input || impl_->input->size() < x.size()))
        return false;
    Vec index, single_keys, single_queries;
    float* host = nullptr;
    if (paired) {
        if (batch <= draft_batch) host = impl_->decode_target(1, count);
        if (!host) {
            index.resize(count);
            impl_->reserve(impl_->output, count);
        }
    } else if (ik) {
        auto get = [&](const Tensor& t, Vec& y) {
            if (batch == 1) {
                y = mul(t.info->name, x.host);
                return true;
            }
            return mul_batch(t.info->name, x, y);
        };
        if (!get(*ik, single_keys) || (iq && !get(*iq, single_queries))) return false;
    }

    auto& q = *impl_->queue;
    if (!state.device) state.device = std::make_shared<SyclAttentionState>(q, state);
    const auto* wik = paired ? &impl_->matrix(*ik) : nullptr;
    const auto* wiq = paired && iq ? &impl_->matrix(*iq) : nullptr;
    const auto& wq = impl_->matrix(query);
    const auto& wk = impl_->matrix(key);
    const auto& wv = impl_->matrix(value);
    const auto& wo = impl_->matrix(out);
    if (!x.resident) impl_->reserve(impl_->input, std::max(x.size(), width * batch));
    impl_->reserve(impl_->gate, batch * 2 * width);
    impl_->reserve(impl_->up, batch * kv_width);
    impl_->reserve(impl_->activated, batch * kv_width);
    // Keep host selection rows alive through the final queue wait.
    std::vector<int> packed;
    output.resize(x.size());
    try {
        if (!x.resident) q.memcpy(impl_->input->data(), x.host.data(), x.size() * sizeof(float));
        std::optional<sycl::event> ready;
        if (paired) {
            auto* dst = host ? host : impl_->output->data();
            ready = impl_->project_to(*ik, *wik, *impl_->input, {dst, nkeys}, batch);
            if (iq) ready = impl_->project_to(*iq, *wiq, *impl_->input, {dst + nkeys, nqueries}, batch);
            if (!host) ready = q.copy(dst, index.data(), count);
        }
        impl_->project(query, wq, *impl_->input, *impl_->gate, batch);
        impl_->project_kv(key, wk, value, wv, batch);

        // Wait just for the indexer, then update the host pools while
        // the in-order queue computes the full Q, K and V projections.
        if (ready) {
            ready->wait_and_throw();
            auto* dst = host ? host : index.data();
            index_positions(state, {dst, nkeys}, {dst + nkeys, nqueries}, selections, partial_pools);
        } else if (ik) {
            index_positions(state, single_keys, single_queries, selections, partial_pools);
        }
        // Attention can be wider than all residual streams together.
        // Q, K and V are the last readers of the resident mixer output.
        // Only now may reserve wait for them and replace that allocation.
        if (x.resident) impl_->reserve(impl_->input, width * batch);
        size_t max_selected = 0, visible = 0;
        for (size_t t = 0; t < batch; ++t) {
            const size_t n = selections[t].size();
            max_selected = std::max(max_selected, n);
            visible = std::max(visible, n ? n : size_t(state.positions) + t + 1);
        }
        // A short sparse batch borrows host USM until project_result
        // completes. Disjoint slices keep earlier runs valid on the queue.
        constexpr size_t max_pitch = 2048 + 3;
        const bool stage = max_selected && impl_->bmg_tiles && impl_->host_usm && impl_->xmx &&
                           batch <= draft_batch && visible >= 2048 && visible <= max_pitch;
        int* table = nullptr;
        if (stage) {
            if (!impl_->host_positions)
                impl_->host_positions.emplace(q, draft_batch * max_pitch, sycl::usm::alloc::host);
            table = impl_->host_positions->data();
        } else if (max_selected && batch > 1) {
            packed.resize(batch * visible);
            table = packed.data();
        }
        if (table) {
            for (size_t t = 0; t < batch; ++t) {
                const auto& row = selections[t];
                auto* dst = table + t * visible;
                std::copy(row.begin(), row.end(), dst);
                if (stage) std::fill(dst + row.size(), dst + visible, 0);
            }
        }
        state.device->reserve(q, state, max_selected ? batch * visible : 0, batch);
        size_t full = 0;
        sycl::half* split = nullptr;
        sycl::half* gathered = nullptr;
        if (impl_->xmx && visible >= tintero::intel::xmx_tile &&
            (state.heads / state.kv_heads) % tintero::intel::xmx_heads == 0) {
            constexpr auto tile = tintero::intel::xmx_tile;
            full = visible / tile * tile;
            const size_t count = batch * 2 * full * state.heads;
            if (!impl_->split_scores || impl_->split_scores->size() < count)
                impl_->split_scores.emplace(q, 2 * count);
            split = impl_->split_scores->data();
            // One 2 MiB strip buffer per sparse query at the B50 preset.
            // Longer prompt runs still load the selected rows by index.
            if (max_selected && (batch == 1 || (batch <= draft_batch && impl_->subgroup32 && visible >= 256))) {
                const size_t elements = batch * full * kv_width;
                if (!impl_->sparse_values || impl_->sparse_values->size() < elements)
                    impl_->sparse_values.emplace(q, elements);
                gathered = impl_->sparse_values->data();
            }
        }
        impl_->reserve(impl_->output, std::max(x.size(), batch * visible * state.heads));

        // A run shares its dense/sparse layout and full matrix tile count.
        // Partial tails remain causal and keep the original summation order.
        constexpr size_t tile = tintero::intel::xmx_tile;
        auto length = [&](size_t t) {
            return selections[t].empty() ? size_t(state.positions) + t + 1 : selections[t].size();
        };
        for (size_t t = 0; t < batch;) {
            const bool sparse = !selections[t].empty();
            const size_t tiled = full ? length(t) / tile * tile : 0;
            size_t end = t + 1;
            while (end < batch && !selections[end].empty() == sparse &&
                   (!full || length(end) / tile * tile == tiled)) ++end;
            const int* ids = sparse ? (table ? table + t * visible : selections[t].data()) : nullptr;
            state.device->attend(q, state, state.positions + t, end - t, visible, ids,
                                 impl_->gate->data() + t * 2 * width, impl_->up->data() + t * kv_width,
                                 impl_->activated->data() + t * kv_width, impl_->input->data() + t * width,
                                 impl_->output->data(), split, tiled, sparse ? gathered : nullptr,
                                 impl_->subgroup32, impl_->xmx8, stage);
            if (tiled) {
                impl_->xmx_calls += end - t;
                ++impl_->xmx_launches;
            }
            t = end;
        }
        impl_->project_result(out, wo, *impl_->input, output, batch);
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

void commit_recurrent(RecurrentState& state, size_t keep) {
    if (!state.device_memory) throw std::logic_error("No SYCL recurrent state to restore");
    state.device_memory->select_prefix(keep);
}

bool Weights::recurrent_block(const std::string& prefix, PromptInput x,
                              size_t key_heads, size_t heads, float eps,
                              std::shared_ptr<SyclDeltaState>& state, Vec& output, size_t batch, bool verify) {
    constexpr size_t dim = SyclDeltaState::dim;
    if (batch != 1 && (!is_prompt_batch(batch) || !can_batch() || x.size() % batch)) return false;
    if (!impl_->queue || !heads || !key_heads || heads % key_heads ||
        !has(prefix + "ssm_out.weight")) return false;
    // qwen4exp merges QKV with its output gate and beta with alpha.
    // qwen35 stores separate attn_qkv/attn_gate and ssm_beta/ssm_alpha.
    // Keep qwen4exp's exact requirement so its fallback behaviour is unchanged.
    const bool qwen35_gate = impl_->arch.silu_recurrent_gate;
    if (!qwen35_gate && (!has(prefix + "attn_qkv_gate.weight") ||
                         !has(prefix + "ssm_beta_alpha.weight"))) return false;
    const bool merged_qkv = has(prefix + "attn_qkv_gate.weight");
    const bool merged_ba = has(prefix + "ssm_beta_alpha.weight");
    if (!merged_qkv && (!has(prefix + "attn_qkv.weight") || !has(prefix + "attn_gate.weight"))) return false;
    if (!merged_ba && (!has(prefix + "ssm_beta.weight") || !has(prefix + "ssm_alpha.weight"))) return false;
    const auto& qkv = impl_->get(merged_qkv ? prefix + "attn_qkv_gate.weight" : prefix + "attn_qkv.weight");
    const Tensor* qgate = merged_qkv ? nullptr : &impl_->get(prefix + "attn_gate.weight");
    const auto& ba = impl_->get(merged_ba ? prefix + "ssm_beta_alpha.weight" : prefix + "ssm_beta.weight");
    const Tensor* alpha_w = merged_ba ? nullptr : &impl_->get(prefix + "ssm_alpha.weight");
    const auto& out = impl_->get(prefix + "ssm_out.weight");
    const size_t width = product(heads, dim, prefix);
    if (width > INT32_MAX) return false;
    const size_t channels = 2 * key_heads * dim + width;
    if (!qwen35_gate) {
        if (!impl_->fits(std::array{&qkv, &ba, &out})) return false;
    } else {
        std::vector<const Tensor*> chain{&qkv, &ba, &out};
        if (qgate) chain.insert(chain.begin() + 1, qgate);
        if (alpha_w) chain.insert(chain.end() - 1, alpha_w);
        if (!impl_->fits(chain)) return false;
    }
    Impl::check_projection(qkv, x.size() / batch, merged_qkv ? channels + width : channels);
    if (qgate) Impl::check_projection(*qgate, x.size() / batch, width);
    Impl::check_projection(ba, x.size() / batch, merged_ba ? 2 * heads : heads);
    if (alpha_w) Impl::check_projection(*alpha_w, x.size() / batch, heads);
    Impl::check_projection(out, width, x.size() / batch);
    auto& q = *impl_->queue;
    if (!state) {
        Vec params;
        auto append = [&](const char* suffix, size_t n) {
            Vec v = tensor(prefix + suffix);
            if (v.size() != n) throw std::runtime_error("Invalid recurrent parameter: " + prefix + suffix);
            params.insert(params.end(), v.begin(), v.end());
        };
        append("ssm_conv1d.weight", 4 * channels);
        append("ssm_dt.bias", heads);
        append("ssm_a", heads);
        append("ssm_norm.weight", dim);
        state = std::make_shared<SyclDeltaState>(q, width * dim, channels, params);
    }
    if (state->memory.size() != width * dim || state->channels != channels)
        throw std::runtime_error("Inconsistent SYCL recurrent state");

    const auto& wq = impl_->matrix(qkv);
    const auto* wg = qgate ? &impl_->matrix(*qgate) : nullptr;
    const auto& wb = impl_->matrix(ba);
    const auto* wa = alpha_w ? &impl_->matrix(*alpha_w) : nullptr;
    const auto& wo = impl_->matrix(out);
    impl_->prepare_input(x);
    impl_->reserve(impl_->gate, batch * qkv.rows);
    if (wg) impl_->reserve(impl_->gate_z, batch * qgate->rows);
    impl_->reserve(impl_->up, batch * (ba.rows + (alpha_w ? alpha_w->rows : 0)));
    impl_->reserve(impl_->activated, batch * width);
    impl_->reserve(impl_->output, batch > 1 ? std::max(x.size(), batch * channels) : x.size());
    output.resize(x.size());
    try {
        if (!x.resident) q.copy(x.host.data(), impl_->input->data(), x.size());
        impl_->project(qkv, wq, *impl_->input, *impl_->gate, batch);
        if (wg) impl_->project(*qgate, *wg, *impl_->input, *impl_->gate_z, batch);
        if (merged_ba) {
            impl_->project(ba, wb, *impl_->input, *impl_->up, batch);
        } else {
            // Keep beta and alpha in two heads-wide token-major buffers.
            const size_t count = batch * ba.rows;
            impl_->project_to(ba, wb, *impl_->input, {impl_->up->data(), count}, batch);
            impl_->project_to(*alpha_w, *wa, *impl_->input, {impl_->up->data() + count, count}, batch);
        }
        const float* z_gate = wg ? impl_->gate_z->data() : nullptr;
        float* alpha_gate = alpha_w ? impl_->up->data() + batch * ba.rows : nullptr;
        const size_t qkv_stride = wg ? channels : channels + width;
        const bool silu_gate = impl_->arch.silu_recurrent_gate;
        if (!silu_gate) {
            // Keep the qwen4exp kernel sequence and expressions unchanged.
            if (verify) {
                state->prefill<true>(q, key_heads, heads, eps, batch, impl_->gate->data(), impl_->up->data(),
                                     impl_->output->data(), impl_->activated->data());
            } else if (batch > 1) {
                state->prefill(q, key_heads, heads, eps, batch, impl_->gate->data(), impl_->up->data(),
                               impl_->output->data(), impl_->activated->data());
            } else {
                state->step(q, key_heads, heads, eps, impl_->gate->data(), impl_->up->data(),
                            impl_->activated->data());
            }
        } else if (verify) {
            throw std::logic_error("SYCL MTP verification is unavailable for qwen35");
        } else if (batch > 1) {
            state->prefill_qwen35(q, key_heads, heads, eps, batch, impl_->gate->data(), impl_->up->data(),
                                  impl_->output->data(), impl_->activated->data(),
                                  z_gate, alpha_gate, qkv_stride);
        } else {
            state->step_qwen35(q, key_heads, heads, eps, impl_->gate->data(), impl_->up->data(),
                               impl_->activated->data(), alpha_gate, z_gate);
        }
        impl_->project_result(out, wo, *impl_->activated, output, batch);
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

bool Weights::delta_step(std::shared_ptr<SyclDeltaState>& state, const Vec& qkv,
                         size_t key_heads, const Vec& decay, const Vec& update,
                         Vec& output) {
    if (!impl_->queue) return false;
    constexpr size_t dim = SyclDeltaState::dim;
    const size_t heads = decay.size();
    if (!heads || !key_heads || update.size() != heads || heads % key_heads ||
        output.size() != product(heads, dim, "delta output") ||
        qkv.size() != 2 * key_heads * dim + output.size())
        throw std::runtime_error("Invalid SYCL delta dimensions");
    auto& q = *impl_->queue;
    const size_t cells = product(output.size(), dim, "delta state");
    if (!state) state = std::make_shared<SyclDeltaState>(q, cells);
    if (state->memory.size() != cells) throw std::runtime_error("Invalid SYCL delta state");
    auto& input = impl_->input;
    auto& result = impl_->output;
    const size_t n = qkv.size() + 2 * heads;
    if (!input || input->size() < n) input.emplace(q, n);
    if (!result || result->size() < output.size()) result.emplace(q, output.size());
    auto* x = input->data();
    auto* y = result->data();
    auto* d = x + qkv.size();
    auto* u = d + heads;
    try {
        q.memcpy(x, qkv.data(), qkv.size() * sizeof(float));
        q.memcpy(d, decay.data(), heads * sizeof(float));
        q.memcpy(u, update.data(), heads * sizeof(float));
        state->update(q, key_heads, output.size(), x, d, u, y);
        q.memcpy(output.data(), y, output.size() * sizeof(float)).wait_and_throw();
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

// Host normalization writes directly into reusable transfer storage.
// Both prompt and decode wait for the upload before returning.
std::span<float> Weights::mixer_input(size_t count) {
    auto& buffer = impl_->mixer_input;
    if (impl_->host_usm) {
        if (!buffer) buffer.emplace(Impl::HostAllocator(*impl_->queue));
        buffer->resize(count);
        return *buffer;
    }
    impl_->mixer_fallback.resize(count);
    return impl_->mixer_fallback;
}

Weights::PendingMix::~PendingMix() {
    // An early return or exception skipped the dependent readback.
    if (owner) owner->impl_->queue->wait();
}

std::span<const float> Weights::PendingMix::after_projection(const Vec& fallback) {
    if (!owner) return fallback;
    auto* data = owner->impl_->mix_factors->data();
    owner = nullptr;
    return {data, fallback.size()};
}

// A cold or partially evicted mixer goes through mul(), which populates the
// cache. Once both matrices are present the entire chain can run in order.
bool Weights::mix_streams(const std::string& down, const std::string& up,
                          std::span<const float> x, size_t width, size_t batch, Vec& result, bool keep_hidden,
                          PendingMix* pending) {
    if (pending && keep_hidden && batch <= draft_batch && width == 2048 && x.size() == 4 * width * batch &&
        impl_->bmg_tiles && impl_->host_usm) {
        auto& buffer = impl_->mix_factors;
        if (!buffer) buffer.emplace(*impl_->queue, 4 * draft_batch, sycl::usm::alloc::host);
        if (!mix(down, up, x, width, batch, result, true, nullptr, buffer->data())) return false;
        pending->owner = this;
        return true;
    }
    return mix(down, up, x, width, batch, result, keep_hidden, nullptr);
}

bool Weights::mix(const std::string& down, const std::string& up, std::span<const float> x,
                  size_t width, size_t batch, Vec& result, bool keep_hidden, Router* router,
                  float* deferred_factors) {
    if (batch != 1 && (!is_prompt_batch(batch) || !can_batch() || x.size() % batch)) return false;
    if (!impl_->queue || !width || x.empty() || x.size() % width) return false;
    const auto& a = impl_->get(down);
    const auto& b = impl_->get(up);
    const size_t channels = x.size() / batch;
    if (channels % width) return false;
    const size_t streams = channels / width;
    const size_t stride = width + streams;
    const size_t rank = b.width;
    if (a.info->shape.size() != 2 || b.info->shape.size() != 2 ||
        size_t(a.width) != channels || a.rows != rank + streams || b.rows != channels ||
        !impl_->cached_matrix(a) || !impl_->cached_matrix(b)) return false;
    auto& q = *impl_->queue;
    const Tensor* gate = nullptr;
    const Tensor* shared = nullptr;
    if (router) {
        gate = &impl_->get(router->prefix + "gate_inp.weight");
        if (!keep_hidden || batch != 1 || !impl_->decode_output || !impl_->cached_matrix(*gate) ||
            gate->info->shape.size() != 2 || size_t(gate->width) != width) return false;
        router->logits.resize(gate->rows);
        if (width == 2048 && gate->rows == 256 && gate->info->type == QUANT_F32 &&
            impl_->half_attention && has(router->prefix + "gate_inp_shexp.weight")) {
            const auto& t = impl_->get(router->prefix + "gate_inp_shexp.weight");
            if (t.info->type == QUANT_F32 && t.info->shape.size() <= 2 && t.width == 2048 &&
                t.rows == 1 && impl_->cached_matrix(t)) {
                if (!impl_->shared_logit) impl_->shared_logit.emplace(q, 1);
                shared = &t;
            }
        }
    }
    // Swap scratch roles for resident batches so the mixed hidden
    // vectors land directly in the next projection's input buffer.
    auto& input = keep_hidden ? impl_->output : impl_->input;
    auto& low = impl_->gate;
    auto& gates = impl_->up;
    auto& output = keep_hidden ? impl_->input : impl_->output;
    impl_->reserve(input, x.size());
    impl_->reserve(low, batch * a.rows);
    impl_->reserve(impl_->activated, batch * rank);
    impl_->reserve(gates, x.size());
    // Attention also reuses this buffer for the unprojected head outputs.
    impl_->reserve(output, batch * (keep_hidden ? std::max(channels, stride) : stride));
    result.resize(batch * (keep_hidden ? streams : stride));
    const float mean = 1.0f / streams;
    const auto* src = input->data();
    auto* l = low->data();
    auto* active = impl_->activated->data();
    const auto* g = gates->data();
    auto* host = keep_hidden ? nullptr : impl_->decode_target(batch, batch * stride);
    auto* dst = host ? host : output->data();
    auto* host_factors = keep_hidden && !gate && !deferred_factors ? impl_->decode_target(batch, streams) : nullptr;
    auto* logits = gate ? impl_->decode_target(1, gate->rows + streams) : nullptr;
    auto* factors = host_factors ? host_factors : dst + batch * width;
    if (deferred_factors) factors = deferred_factors;
    else if (gate) factors = logits + gate->rows;
    try {
        q.memcpy(input->data(), x.data(), x.size() * sizeof(float));
        if (batch == 1 && impl_->subgroup32 && impl_->half_attention && streams == 4 && width == 2048 &&
            rank == 256 && a.info->type == QUANT_Q8_0 && b.info->type == QUANT_Q8_0 &&
            impl_->packed_mixer(a) == impl_->packed_mixer(b)) {
            const auto* wa = impl_->cached_weights(a).data();
            const auto* wb = impl_->cached_weights(b).data();
            tintero::intel::mix_q8(q, wa, wb, src, active, factors, dst, impl_->packed_mixer(a));
        } else if (batch >= 2 && batch <= draft_batch && width == 2048 && streams == 4 &&
                   rank == 256 && impl_->packed_mixer(a) && impl_->packed_mixer(b)) {
            const auto* wa = impl_->cached_weights(a).data();
            tintero::intel::mix_q8_down(q, wa, src, active, factors, batch);
            const auto* wb = impl_->cached_weights(b).data();
            tintero::intel::mix_q8_up(q, wb, active, src, dst, batch);
        } else {
            impl_->project_cached(a, *input, *low, batch);
            q.parallel_for(sycl::range<1>(batch * a.rows), [=](sycl::id<1> id) {
                const size_t t = id[0] / (rank + streams), i = id[0] % (rank + streams);
                const float v = l[id[0]] * mean;
                const float s = 1.0f / (1.0f + sycl::exp(-v));
                if (i < rank) active[t * rank + i] = v * s;
                else factors[t * streams + i - rank] = 2.0f * s;
            });
            impl_->project_cached(b, *impl_->activated, *gates, batch);
            q.parallel_for(sycl::range<1>(batch * width), [=](sycl::id<1> id) {
                const size_t t = id[0] / width, col = id[0] % width;
                float sum = 0;
                for (size_t s = 0; s < streams; ++s) {
                    const size_t i = t * channels + s * width + col;
                    sum += src[i] * (1.0f / (1.0f + sycl::exp(-g[i])));
                }
                dst[t * width + col] = sum * mean;
            });
        }
        if (deferred_factors) return true;
        if (gate) {
            const auto& w = impl_->cached_weights(*gate);
            if (shared) {
                const auto* scalar = impl_->cached_weights(*shared).data();
                auto* shared_score = impl_->shared_logit->data();
                const auto producer = impl_->shared_input();
                auto ready = impl_->compact(*gate)
                    ? tintero::intel::project_compact_router(q, w.data(), scalar, dst, logits, shared_score)
                    : impl_->project_router(w.data(), scalar, dst, logits);
                router->shared_logit = shared_score;
                impl_->start_shared(*router, 1, producer);
                ready.wait_and_throw();
                std::copy_n(logits, router->logits.size(), router->logits.data());
            } else {
                tintero::intel::project(q, impl_->device_type(*gate), width, {w.data(), w.size()}, *output,
                                        {logits, gate->rows}, gate->rows,
                                        {.subgroup32 = true, .packed_dense = impl_->pack_dense(*gate)});
                impl_->read_result(router->logits, logits, true);
            }
            std::copy_n(factors, streams, result.data());
        } else {
            impl_->read_result(result, keep_hidden ? factors : dst, host || host_factors);
        }
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

// Keep the mixed vector on the in-order queue. The recurrent output
// occupies the first width host floats, followed by the injection factors.
// The output readback synchronizes both writes.
Vec Weights::mix_recurrent(int layer, const std::string& down, const std::string& up,
                           std::span<const float> normalized, size_t width, RecurrentState& state, Vec& inject) {
    if (!state.device_memory || !impl_->decode_output || !width || normalized.size() % width) return {};
    const auto prefix = "blk." + std::to_string(layer) + ".";
    if (!has(prefix + "attn_qkv_gate.weight") || !has(prefix + "ssm_beta_alpha.weight")) return {};
    const auto& qkv = impl_->get(prefix + "attn_qkv_gate.weight");
    const auto& ba = impl_->get(prefix + "ssm_beta_alpha.weight");
    const auto& out = impl_->get(prefix + "ssm_out.weight");
    if (!impl_->cached_matrix(qkv) || !impl_->cached_matrix(ba) || !impl_->cached_matrix(out)) return {};

    // Size all shared scratch before the mixer borrows any of it.
    impl_->reserve(impl_->gate, qkv.rows);
    impl_->reserve(impl_->up, ba.rows);
    impl_->reserve(impl_->activated, out.width);
    const size_t streams = normalized.size() / width;
    auto* factors = impl_->decode_target(1, width + streams) + width;
    if (!mix(down, up, normalized, width, 1, inject, true, nullptr, factors)) return {};
    try {
        const Vec empty;
        Vec output = recurrent_batch(*this, layer, PromptInput(empty, width), state, 1);
        if (output.empty()) {
            impl_->queue->wait_and_throw();
            return {};
        }
        std::copy_n(factors, streams, inject.data());
        return output;
    } catch (...) {
        impl_->queue->wait();
        throw;
    }
}

void Weights::download_mixer(Vec& hidden, size_t count) {
    if (!impl_->input || count > impl_->input->size()) throw std::logic_error("Invalid mixer input size");
    hidden.resize(count);
    impl_->queue->copy(impl_->input->data(), hidden.data(), count).wait_and_throw();
}

bool Weights::mul_batch(const std::string& name, PromptInput x, Vec& result) {
    return mul_batch(name, x, result, nullptr);
}

bool Weights::mul_batch(const std::string& name, PromptInput x, Vec& result, Router* router) {
    const auto& matrix = impl_->get(name);
    const size_t batch = x.size() / matrix.width;
    if (!is_prompt_batch(batch) || x.size() % matrix.width || !can_batch() || !impl_->fits(std::array{&matrix}))
        return false;
    // The indexer query is first needed at the dense-to-sparse boundary.
    // Stage it before submission so a cold miss does not serialize the chunk.
    const auto& weights = impl_->matrix(matrix);
    auto& q = *impl_->queue;
    result.resize(batch * matrix.rows);
    impl_->prepare_input(x);
    impl_->reserve(impl_->output, result.size());
    try {
        if (!x.resident) q.copy(x.host.data(), impl_->input->data(), x.size());
        auto* host = router ? impl_->decode_target(batch, result.size(), draft_batch) : nullptr;
        const auto producer = router && x.resident && batch <= draft_batch ? impl_->shared_input() : std::nullopt;
        auto ready = [&] {
            // The compact router and the shared logit use the same
            // inputs. Return the scores to the CPU while the expert runs.
            if (host && impl_->compact(matrix) && has(router->prefix + "gate_inp_shexp.weight")) {
                const auto& t = impl_->get(router->prefix + "gate_inp_shexp.weight");
                if (t.info->type == QUANT_F32 && t.info->shape.size() <= 2 && t.width == 2048 &&
                    t.rows == 1 && impl_->cached_matrix(t)) {
                    impl_->reserve(impl_->shared_logit, draft_batch);
                    auto* shared = impl_->shared_logit->data();
                    router->shared_logit = shared;
                    return tintero::intel::project_compact_router(
                        q, weights.data(), impl_->cached_weights(t).data(), impl_->input->data(), host, shared, batch);
                }
            }
            if (host) return impl_->project_to(matrix, weights, *impl_->input, {host, result.size()}, batch);
            impl_->project(matrix, weights, *impl_->input, *impl_->output, batch);
            return q.copy(impl_->output->data(), result.data(), result.size());
        }();
        if (router && matrix.width == 2048) impl_->start_shared(*router, batch, producer);
        ready.wait_and_throw();
        if (host) std::copy_n(host, result.size(), result.data());
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

Vec Weights::swiglu_ffn_batch(int layer, PromptInput hidden, size_t n) {
    const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
    if (!impl_->qwen35 || !is_prompt_batch(n) || !can_batch() || !hidden.size() || hidden.size() % n) return {};
    const auto& gate = impl_->get(prefix + "gate.weight");
    const auto& up = impl_->get(prefix + "up.weight");
    const auto& down = impl_->get(prefix + "down.weight");
    const size_t width = hidden.size() / n;
    if (gate.info->shape.size() != 2 || up.info->shape.size() != 2 || down.info->shape.size() != 2 ||
        size_t(gate.width) != width || size_t(up.width) != width || gate.rows != up.rows ||
        size_t(down.width) != size_t(gate.rows) || down.rows != width) return {};
    if (!impl_->fits(std::array{&gate, &up, &down})) return {};
    const size_t ff = gate.rows;
    auto& q = *impl_->queue;
    impl_->prepare_input(hidden);
    impl_->reserve(impl_->gate, n * ff);
    impl_->reserve(impl_->up, n * ff);
    impl_->reserve(impl_->activated, n * ff);
    impl_->reserve(impl_->output, n * width);
    Vec result(n * width);
    try {
        if (!hidden.resident) q.copy(hidden.host.data(), impl_->input->data(), hidden.size());
        impl_->project(gate, impl_->matrix(gate), *impl_->input, *impl_->gate, n);
        impl_->project(up, impl_->matrix(up), *impl_->input, *impl_->up, n);
        const auto* g = impl_->gate->data();
        const auto* u = impl_->up->data();
        auto* a = impl_->activated->data();
        q.parallel_for(sycl::range<1>(n * ff), [=](sycl::id<1> id) {
            const float v = g[id[0]];
            a[id[0]] = (v / (1.0f + sycl::exp(-v))) * u[id[0]];
        });
        impl_->project(down, impl_->matrix(down), *impl_->activated, *impl_->output, n);
        impl_->read_result(result, impl_->output->data(), false);
    } catch (...) {
        q.wait();
        throw;
    }
    return result;
}

Vec Weights::dense_ffn(int layer, const Vec& hidden) {
    const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
    if (!impl_->qwen35 || !impl_->queue || hidden.empty()) return {};
    const auto& gate = impl_->get(prefix + "gate.weight");
    const auto& up = impl_->get(prefix + "up.weight");
    const auto& down = impl_->get(prefix + "down.weight");
    const size_t width = hidden.size();
    if (gate.info->shape.size() != 2 || up.info->shape.size() != 2 || down.info->shape.size() != 2 ||
        size_t(gate.width) != width || size_t(up.width) != width || gate.rows != up.rows ||
        size_t(down.width) != size_t(gate.rows) || down.rows != width) return {};
    if (!impl_->fits(std::array{&gate, &up, &down})) return {};
    const size_t ff = gate.rows;
    auto& q = *impl_->queue;
    impl_->reserve(impl_->input, width);
    impl_->reserve(impl_->gate, ff);
    impl_->reserve(impl_->up, ff);
    impl_->reserve(impl_->activated, ff);
    impl_->reserve(impl_->output, width);
    Vec result(width);
    try {
        q.copy(hidden.data(), impl_->input->data(), width);
        impl_->project(gate, impl_->matrix(gate), *impl_->input, *impl_->gate, 1);
        impl_->project(up, impl_->matrix(up), *impl_->input, *impl_->up, 1);
        const auto* g = impl_->gate->data();
        const auto* u = impl_->up->data();
        auto* a = impl_->activated->data();
        q.parallel_for(sycl::range<1>(ff), [=](sycl::id<1> id) {
            const float v = g[id[0]];
            a[id[0]] = (v / (1.0f + sycl::exp(-v))) * u[id[0]];
        });
        impl_->project(down, impl_->matrix(down), *impl_->activated, *impl_->output, 1);
        impl_->read_result(result, impl_->output->data(), false);
    } catch (...) {
        q.wait();
        throw;
    }
    return result;
}

Weights::ExpertBatch Weights::expert_batch(const std::string& prefix, PromptInput x,
                                           const std::vector<int>& ids, const Vec& scales, Vec& output,
                                           size_t batch, const Router* router) {
    using tintero::intel::Routes;
    Routes routes;
    if (impl_->resident.empty() || ids.size() > routes.ids.size() || ids.empty() ||
        (batch != 1 && (!is_prompt_batch(batch) || !can_batch())) ||
        ids.size() % batch || ids.size() / batch > Routes::max_active || x.size() % batch) return ExpertBatch::none;
    const size_t width = x.size() / batch;
    routes.tokens = batch;
    routes.subgroup32 = impl_->subgroup32;
    routes.count = ids.size();
    std::copy(ids.begin(), ids.end(), routes.ids.begin());
    const bool fused = has(prefix + "gate_up_exps.weight");
    const auto& gate = impl_->get(prefix + (fused ? "gate_up_exps.weight" : "gate_exps.weight"));
    const auto& up = fused ? gate : impl_->get(prefix + "up_exps.weight");
    const auto& down = impl_->get(prefix + "down_exps.weight");
    const size_t hidden = down.width;
    const size_t gate_rows = hidden * (fused ? 2 : 1);
    auto validate = [&](const Tensor& t, size_t width, size_t rows) {
        const auto& shape = t.info->shape;
        if (shape.size() != 3 || shape[0] != width || shape[1] != rows ||
            !routes.count || rows > INT32_MAX)
            throw std::runtime_error("Invalid routed expert dimensions: " + t.info->name);
        for (int id : ids)
            if (id < 0 || size_t(id) >= shape[2])
                throw std::runtime_error("Invalid routed expert index: " + t.info->name);
    };
    validate(gate, width, gate_rows);
    validate(up, width, gate_rows);
    validate(down, hidden, width);

    auto& q = *impl_->queue;
    if (scales.size() != ids.size()) throw std::runtime_error("Invalid routing scales");
    const size_t count = hidden * routes.count;
    output.resize(x.size());
    impl_->prepare_input(x);
    impl_->reserve(impl_->output, width * routes.count);
    impl_->reserve(impl_->gate, gate_rows * routes.count);
    if (!fused) impl_->reserve(impl_->up, count);
    impl_->reserve(impl_->activated, count);
    // When all four shared-expert matrices are cached, reuse the routed
    // input and scratch space before returning a single combined vector.
    const auto& sg = impl_->get(prefix + "gate_shexp.weight");
    const auto& su = impl_->get(prefix + "up_shexp.weight");
    const auto& sd = impl_->get(prefix + "down_shexp.weight");
    const auto& ss = impl_->get(prefix + "gate_inp_shexp.weight");
    auto ready = [&](const Tensor& t, size_t columns, size_t rows) {
        return t.info->shape.size() <= 2 && size_t(t.width) == columns &&
               t.rows == rows && impl_->cached_matrix(t);
    };
    const size_t shared_width = sd.width;
    const bool shared = ready(sg, width, shared_width) && ready(su, width, shared_width) &&
                        ready(sd, shared_width, width) && ready(ss, width, 1);
    if ((batch > 1 || x.resident) && !shared) return ExpertBatch::none;
    if (shared) {
        impl_->reserve(impl_->gate, batch * std::max(width, shared_width));
        impl_->reserve(impl_->up, batch * shared_width);
        impl_->reserve(impl_->activated, batch * shared_width);
    }
    auto project = [&](const Tensor& t, const auto& input, auto& output) {
        const auto& entry = impl_->resident.at(t.data);
        routes.interleaved_iq = entry.interleaved_iq;
        const auto& w = entry.buffer;
        tintero::intel::project(q, t.info->type, t.width, {w.data(), w.size()},
                                *input, *output, t.info->shape[1], routes);
    };

    tintero::intel::ExpertGroups groups;
    // The in-order queue keeps intermediate activations on device until down is done.
    try {
        if (batch == 1 && !x.resident) q.memcpy(impl_->input->data(), x.host.data(), x.size() * sizeof(float));
        // Large prompt route tables and mixture weights exceed the B50's
        // kernel parameter limit. Short batches of scales still fit
        // in the kernel arguments, even at full fanout.
        if (batch > draft_batch) {
            if (!impl_->expert_scales) impl_->expert_scales.emplace(q, Routes::capacity);
            q.copy(scales.data(), impl_->expert_scales->data(), scales.size());
        }
        if (batch > 1 && gate.info->shape[2] <= 256 && up.info->shape[2] <= 256 &&
            down.info->shape[2] <= 256) {
            if (!impl_->expert_groups) impl_->expert_groups.emplace(q, Routes::capacity);
            groups.upload(q, routes, *impl_->expert_groups);
        }
        auto* g = impl_->gate->data();
        auto* a = impl_->activated->data();
        auto activate = [&](size_t n, size_t stride, bool packed) {
            const auto* u = packed ? g + stride : impl_->up->data();
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const size_t j = packed ? i + (i / stride) * stride : i;
                a[i] = (g[j] / (1.0f + sycl::exp(-g[j]))) * u[j];
            });
        };
        const bool pair = !fused && batch <= draft_batch && width == 2048 && hidden == 512 &&
            routes.count == batch * Routes::max_active && gate.info->type == up.info->type &&
            impl_->resident.at(gate.data).interleaved_iq && impl_->resident.at(up.data).interleaved_iq;
        if (pair && batch == 1) {
            tintero::intel::expert_swiglu(q, gate.info->type, impl_->resident.at(gate.data).buffer.data(),
                                          impl_->resident.at(up.data).buffer.data(), impl_->input->data(), a,
                                          std::span(ids).first<Routes::max_active>());
        } else if (pair && impl_->bmg_tiles && routes.four_slot_groups && !routes.grouped.empty()) {
            tintero::intel::expert_gate_up(q, gate.info->type, impl_->resident.at(gate.data).buffer.data(),
                                           impl_->resident.at(up.data).buffer.data(), impl_->input->data(),
                                           g, impl_->up->data(), routes.grouped);
            activate(count, hidden, false);
        } else {
            project(gate, impl_->input, impl_->gate);
            if (!fused) project(up, impl_->input, impl_->up);
            activate(count, hidden, fused);
        }
        routes.separate_inputs = true;
        project(down, impl_->activated, impl_->output);
        const float* logit = nullptr;
        const float* shared_values = g;
        if (router && router->shared_output) {
            if (impl_->shared_done) {
                impl_->shared_done->wait_and_throw();
                impl_->shared_done.reset();
            }
            shared_values = router->shared_output;
            logit = router->shared_logit;
        } else if (shared) {
            if (batch <= draft_batch && impl_->subgroup32 && width == 2048 && shared_width == 512 &&
                impl_->packed_shared(sg) == impl_->packed_shared(su) &&
                sg.info->type == QUANT_Q8_0 && su.info->type == QUANT_Q8_0) {
                if (batch == 1) impl_->shared_swiglu<1>(sg, su, a);
                else if (batch == 2) impl_->shared_swiglu<2>(sg, su, a);
                else if (batch == 3) impl_->shared_swiglu<3>(sg, su, a);
                else if (batch == 4) impl_->shared_swiglu<4>(sg, su, a);
                else impl_->shared_swiglu<5>(sg, su, a);
            } else {
                impl_->project_cached(sg, *impl_->input, *impl_->gate, batch);
                impl_->project_cached(su, *impl_->input, *impl_->up, batch);
                activate(batch * shared_width, shared_width, false);
            }
            impl_->project_cached(sd, *impl_->activated, *impl_->gate, batch);
            if (router && router->shared_logit) {
                logit = router->shared_logit;
            } else {
                impl_->project_cached(ss, *impl_->input, *impl_->up, batch);
                logit = impl_->up->data();
            }
        }
        // Short batches write to host USM. Larger ones reuse the now-dead input.
        const auto* routed = impl_->output->data();
        auto* host = impl_->decode_target(batch, x.size(), draft_batch);
        auto* sum = host ? host : impl_->input->data();
        const size_t active = routes.count / batch;
        auto accumulate = [&](auto factors) {
            if constexpr (!std::is_pointer_v<decltype(factors)>)
                std::copy(scales.begin(), scales.end(), factors.begin());
            q.parallel_for(sycl::range<1>(x.size()), [=](sycl::id<1> id) {
                constexpr bool single = std::is_same_v<decltype(factors), std::array<float, Routes::max_active>>;
                const size_t token = single ? 0 : id[0] / width;
                const size_t col = single ? id[0] : id[0] % width;
                float value = 0;
                for (size_t i = 0; i < active; ++i) {
                    const size_t slot = token * active + i;
                    value += routed[slot * width + col] * factors[slot];
                }
                if (logit) value += shared_values[id[0]] * (1.0f / (1.0f + sycl::exp(-logit[token])));
                sum[id[0]] = value;
            });
        };
        if (impl_->bmg_tiles && active == 8 && width == 2048 && batch <= draft_batch) {
            tintero::intel::mix_experts(q, routed, scales, shared_values, logit, sum);
        } else if (batch == 1) accumulate(std::array<float, Routes::max_active>{});
        else if (batch <= draft_batch) accumulate(std::array<float, draft_batch * Routes::max_active>{});
        else accumulate(impl_->expert_scales->data());
        impl_->read_result(output, sum, host != nullptr);
    } catch (...) {
        q.wait();
        throw;
    }
    return shared ? ExpertBatch::complete : ExpertBatch::routed;
}

// Host-side page IDs are valid for one speculative block. Resolve
// device addresses separately each time, after checking the cache.
Weights::DraftVocabulary Weights::draft_vocabulary(const std::string& name, size_t limit,
                                                    std::span<const int> recent,
                                                    const TargetTiles& previous) const {
    DraftVocabulary result{limit, {}};
    if (recent.empty()) return result;
    const auto& t = impl_->get(name);
    constexpr size_t prefix = 16384;
    const auto chunk = impl_->chunk / t.row_bytes;
    if (t.info->type != QUANT_Q6_K || t.width != 2048 || t.rows <= limit ||
        !impl_->bmg_tiles || chunk < prefix || limit < prefix) return result;
    return {prefix, tintero::intel::select_draft_pages(recent, prefix, t.rows, chunk, previous), true};
}

// A cached vocabulary projection can reduce each tile on the GPU and
// return all partial maxima in one copy. Cold and streaming projections
// retain the regular chunked path so no in-flight weights can be evicted.
int Weights::greedy(const std::string& name, const Vec& x, const DraftVocabulary* draft,
                    float* tile_gap, TargetTiles* target) {
    int id;
    project_greedy(name, x, {&id, 1}, draft, tile_gap, target);
    return id;
}

void Weights::greedy_batch(const std::string& name, const Vec& x, std::span<int> ids,
                           TargetTiles& target) {
    // The target always checks the entire vocabulary, including rejected drafts.
    project_greedy(name, x, ids, nullptr, nullptr, &target);
}

void Weights::project_greedy(const std::string& name, const Vec& x, std::span<int> ids, const DraftVocabulary* draft,
                             float* tile_gap, TargetTiles* target) {
    if (target) {
        target->best.clear();
        target->rows = ids.size();
        target->last = 0;
    }
    if (tile_gap) *tile_gap = std::numeric_limits<float>::infinity();
    const auto& t = impl_->get(name);
    const size_t tokens = ids.size();
    if ((tokens != 1 && (!is_prompt_batch(tokens) || tokens > verification_limit)) ||
        t.info->shape.size() != 2 || !t.rows || t.rows > INT32_MAX ||
        x.size() != tokens * size_t(t.width))
        throw std::runtime_error("Invalid vocabulary projection: " + name);
    const size_t draft_vocab = draft ? draft->rows : 0;
    const size_t rows = draft_vocab ? std::min(t.rows, draft_vocab) : t.rows;
    const size_t batch = impl_->chunk / t.row_bytes;
    const auto cached = [&] {
        if (!impl_->queue || !batch || (tokens > 1 && !can_batch())) return false;
        for (size_t r = 0; r < rows; r += batch)
            if (!impl_->index.contains(t.data + r * t.row_bytes)) return false;
        return true;
    };
    if (!cached()) {
        for (size_t i = 0; i < tokens; ++i) {
            const auto first = x.begin() + i * t.width;
            const auto logits = tokens == 1 ? mul(name, x) : mul(name, Vec(first, first + t.width));
            const auto end = logits.begin() + rows;
            if (!std::all_of(logits.begin(), end, [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("Invalid Qwen4 logits");
            ids[i] = int(std::max_element(logits.begin(), end) - logits.begin());
        }
        return;
    }

    constexpr size_t page = tintero::intel::draft_page;
    std::vector<const uint8_t*> pages;
    if (draft && !draft->pages.empty()) {
        if (tokens != 1 || rows > batch || t.info->type != QUANT_Q6_K || t.width != 2048 ||
            draft->pages.size() > tintero::intel::max_draft_pages)
            throw std::invalid_argument("Invalid SYCL draft vocabulary");
        pages.reserve(draft->pages.size());
        for (const int row : draft->pages) {
            if (row < 0 || size_t(row) < rows || size_t(row) + page > t.rows)
                throw std::invalid_argument("Invalid SYCL draft page");
            const size_t start = size_t(row) / batch * batch;
            if (impl_->packed_output(t) && (row - start) % 4)
                throw std::invalid_argument("Misaligned packed Q6_K draft page");
            const auto it = impl_->index.find(t.data + start * t.row_bytes);
            if (it == impl_->index.end()) break;
            const auto& buffer = it->second->buffer;
            if ((row - start + page) * t.row_bytes > buffer.size())
                throw std::invalid_argument("Split SYCL draft page");
            pages.push_back(buffer.data() + (row - start) * t.row_bytes);
        }
        if (!pages.empty() && !impl_->draft_pages)
            impl_->draft_pages.emplace(*impl_->queue, tintero::intel::max_draft_pages);
    }
    const size_t extra = pages.size() * page;
    constexpr size_t tile = tintero::intel::vocabulary_tile;
    const bool alternatives = tile_gap && draft && draft->adaptive;
    auto& q = *impl_->queue;
    impl_->reserve(impl_->input, x.size());
    const size_t available = std::min(batch, t.rows);
    impl_->reserve(impl_->output, tokens * std::max(available, std::min(batch, rows) + extra));
    const size_t capacity = (alternatives ? 2 : 1) * tokens * ((rows + extra) / tile + rows / batch + 1);
    if (!impl_->maxima || impl_->maxima->size() < capacity) impl_->maxima.emplace(q, capacity);
    auto* partial = impl_->maxima->data();
    const auto* logits = impl_->output->data();
    std::vector<Impl::Candidate> scratch;
    auto& best = target ? target->best : scratch;
    best.resize(capacity);
    size_t offset = 0;
    using Host = tintero::intel::HostVocabulary;
    auto* host = impl_->host_vocab && !draft && tokens <= Host::max_batch && rows == Host::rows &&
                 batch == Host::chunk && t.row_bytes == Host::stride && impl_->packed_output(t)
        ? &*impl_->host_vocab : nullptr;
    // The first use of each width still runs the entire search on the
    // device. Check every host score before enabling a shorter GPU prefix.
    const size_t cut = host ? Host::prefix : rows;
    const bool check = host && !host->checked[tokens];
    const size_t gpu_rows = check ? rows : cut;
    if (check) host->reference.resize((rows - cut) * tokens);
    try {
        q.memcpy(impl_->input->data(), x.data(), x.size() * sizeof(float));
        for (size_t start = 0; start < gpu_rows; start += batch) {
            // Keep cache keys and allocation sizes identical to a full projection.
            const size_t count = std::min(batch, t.rows - start);
            const auto& w = impl_->matrix(t, t.data + start * t.row_bytes, count * t.row_bytes);
            const size_t count_rows = std::min(batch, gpu_rows - start);
            // Extra pages apply only to a single input and a single prefix
            // chunk. The compact order is ascending, so ties still favor
            // the lowest token ID. Convert the winning row back on the host.
            const size_t n = count_rows + extra;
            const bool packed = impl_->pack_dense(t);
            const size_t pitch = packed ? (count_rows + 3) / 4 * 4 : count_rows;
            const size_t stride = impl_->compact(t) ? t.row_bytes / 2 : t.row_bytes;
            const bool interleaved = impl_->packed_output(t);
            if (interleaved) {
                tintero::intel::project_q6_tiles(q, t.width, w.data(), impl_->input->data(), impl_->output->data(),
                                                  count_rows, count, tokens);
            } else {
                tintero::intel::project(q, impl_->device_type(t), t.width, {w.data(), pitch * stride}, *impl_->input,
                                        *impl_->output, pitch, {.count = tokens, .separate_inputs = tokens > 1,
                                                               .subgroup32 = impl_->subgroup32, .tokens = tokens,
                                                               .prompt = tokens > 1, .packed_dense = packed});
            }
            if (extra) {
                auto* ptrs = impl_->draft_pages->data();
                q.copy(pages.data(), ptrs, pages.size());
                if (interleaved) {
                    tintero::intel::project_q6_tiles(q, t.width, nullptr, impl_->input->data(),
                                                      impl_->output->data() + count_rows, extra, extra, 1, ptrs);
                } else {
                    tintero::intel::project_draft_pages(q, ptrs, pages.size(), impl_->input->data(),
                                                         impl_->output->data() + count_rows);
                }
            }
            if (check && start + n > cut) {
                const size_t first = std::max(cut, start);
                for (size_t i = 0; i < tokens; ++i)
                    q.copy(logits + i * pitch + (first - start),
                           host->reference.data() + i * (rows - cut) + (first - cut), start + n - first);
            }
            const size_t groups = (n + tile - 1) / tile;
            tintero::intel::vocabulary_peaks(q, logits, pitch, tokens, start, n,
                                              partial + offset * tokens, alternatives);
            offset += alternatives ? 2 * groups : groups;
        }
        // A copy to pageable memory can block. Submit it only after
        // evaluating the tail concurrently with the queued device work.
        const size_t device_peaks = offset * tokens;
        if (host) {
            host->project({t.data + cut * t.row_bytes, (rows - cut) * t.row_bytes}, x);
            if (!check) offset += host->peaks(cut, tokens, std::span(best).subspan(device_peaks));
        }
        q.copy(partial, best.data(), device_peaks).wait_and_throw();
        if (check) {
            if (std::memcmp(host->scores.data(), host->reference.data(), host->reference.size() * sizeof(float))) {
                std::cerr << "SYCL host vocabulary mismatch, reverting to full GPU projection\n";
                impl_->host_vocab.reset();
            } else {
                host->checked[tokens] = true;
                std::cerr << "SYCL host_vocab_verified=" << rows - cut << " batch=" << tokens << '\n';
            }
        }
    } catch (...) {
        q.wait();
        throw;
    }
    best.resize(offset * tokens);
    // Tiles are ordered by token ID. Keep the first maximum across ties.
    for (size_t token = 0; token < tokens; ++token) {
        auto winner = best[token];
        for (size_t i = 0; i < offset; ++i) {
            const auto candidate = best[i * tokens + token];
            if (candidate.id < 0) continue; // Confidence only. A singleton has no runner-up.
            if (!std::isfinite(candidate.score)) throw std::runtime_error("Invalid Qwen4 logits");
            if (candidate.score > winner.score) winner = candidate;
        }
        ids[token] = winner.id;
        if (extra && size_t(winner.id) >= rows) {
            const size_t row = size_t(winner.id) - rows;
            ids[token] = draft->pages[row / page] + int(row % page);
        }
        if (tile_gap) {
            // Only draft scheduling uses this gap. A singleton tile
            // adds zero probability mass for its missing runner-up.
            float other = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < offset; ++i) {
                const auto entry = best[i * tokens + token];
                if (entry.id != winner.id) other = std::max(other, entry.score);
            }
            if (alternatives && std::isfinite(other)) {
                // With a varying number of tiles, several close runners-up
                // should lower confidence more than one isolated competitor.
                constexpr float temperature = 1.5f;
                float sum = 0;
                for (size_t i = 0; i < offset; ++i) {
                    const auto e = best[i * tokens + token];
                    if (e.id != winner.id) sum += std::exp((e.score - other) / temperature);
                }
                other += temperature * std::log(sum);
            }
            *tile_gap = winner.score - other;
        }
    }
}

Vec Weights::mul(const std::string& name, const Vec& x, int expert) {
    const auto& t = impl_->get(name);
    const auto& dims = t.info->shape;
    if (x.size() != size_t(t.width) ||
        (expert == -1 ? dims.size() > 2 : expert < 0 || dims.size() != 3 || size_t(expert) >= dims[2]))
        throw std::runtime_error("Invalid input or expert for " + name);
    const size_t rows = dims.size() > 1 ? dims[1] : 1;
    if (rows > INT32_MAX) throw std::runtime_error("Too many rows in " + name);
    const auto* data = t.data + size_t(std::max(0, expert)) * rows * t.row_bytes;
    Vec result(rows);
    if (!impl_->queue) {
        dispatch(t.info->type, [&](auto format) {
            for (size_t r = 0; r < rows; ++r) {
                double sum = 0;
                for (int i = 0; i < t.width; ++i)
                    sum += double(unpack<decltype(format)::value>(data + r * t.row_bytes, i)) * x[i];
                result[r] = float(sum);
            }
        });
        return result;
    }

    const size_t batch = impl_->chunk / t.row_bytes;
    if (!batch) throw std::runtime_error("Row exceeds SYCL chunk size: " + name);
    auto& queue = *impl_->queue;
    auto& input = impl_->input;
    auto& output = impl_->output;
    if (!input || input->size() < x.size()) input.emplace(queue, x.size());
    if (!output || output->size() < std::min(batch, rows)) output.emplace(queue, std::min(batch, rows));
    // Small single-chunk projections (including the sparse indexer)
    // can use the same host USM readback as the fused blocks.
    auto* host = rows <= 2048 && rows <= batch ? impl_->decode_target(1, rows) : nullptr;
    try {
        queue.memcpy(input->data(), x.data(), x.size() * sizeof(float));
        const auto fixed = impl_->resident.find(t.data);
        for (size_t start = 0; start < rows; start += batch) {
            const auto n = std::min(batch, rows - start);
            const auto bytes = n * t.row_bytes;
            const auto* src = data + start * t.row_bytes;
            const auto* device = fixed == impl_->resident.end()
                ? impl_->matrix(t, src, bytes).data()
                : fixed->second.buffer.data() + (src - t.data);
            const bool interleaved = fixed != impl_->resident.end() && fixed->second.interleaved_iq;
            const auto count = impl_->compact(t) ? bytes / 2 : bytes;
            if (impl_->packed_output(t) || impl_->packed_block_output(t)) {
                tintero::intel::project_q6_tiles(queue, t.width, device, input->data(), host ? host : output->data(),
                                                  n, n, 1);
            } else {
                tintero::intel::project(queue, impl_->device_type(t), x.size(), {device, count}, *input,
                                         {host ? host : output->data(), n}, n,
                                         {.subgroup32 = impl_->subgroup32, .interleaved_iq = interleaved,
                                          .packed_dense = impl_->pack_dense(t),
                                          .packed_q8 = impl_->packed_mixer(t), .shared_q8 = impl_->packed_shared(t)});
            }
            if (host) impl_->read_result(result, host, true);
            else queue.memcpy(result.data() + start, output->data(), n * sizeof(float)).wait_and_throw();
        }
    } catch (...) {
        // Drain pending copies before the caller can release x or result.
        queue.wait();
        throw;
    }
    return result;
}

} // namespace qwen4
