#include "intel_device.hpp"
#include "projection.hpp"
#include "qwen4/weight_file.hpp"

#include <cmath>
#include <iostream>
#include <list>
#include <optional>
#include <unordered_map>

namespace qwen4 {

using tintero::intel::DeviceBuffer;

struct Weights::Impl {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::unordered_map<std::string, Tensor> tensors;
    std::optional<sycl::queue> queue;

    // Cache one matrix per entry, including only the selected slices of routed experts.
    // Copy directly from the file mapping. Keeping host mirrors would exhaust small systems.
    struct Entry {
        const uint8_t* key;
        DeviceBuffer<uint8_t> buffer;
    };
    std::optional<DeviceBuffer<float>> input, output;
    std::optional<DeviceBuffer<uint8_t>> transient;
    std::unordered_map<const uint8_t*, DeviceBuffer<uint8_t>> resident;
    std::list<Entry> cache;
    std::unordered_map<const uint8_t*, std::list<Entry>::iterator> index;
    size_t budget = 0, cached = 0, chunk = 0;
    size_t hits = 0, misses = 0, staged_bytes = 0;

    Impl(const std::string& path, SyclOptions options) {
        files.push_back(std::make_unique<strata::GgufFile>(path));
        if (metadata("general.architecture").s != "qwen4exp")
            throw std::runtime_error("Expected a qwen4exp GGUF");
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
        if (options.scalar_reference) return;
        queue.emplace(tintero::intel::make_queue(options.cpu));
        const auto device = queue->get_device();
        const size_t memory = device.get_info<sycl::info::device::global_mem_size>();
        const size_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
        constexpr size_t mib = 1u << 20;
        const size_t cap = options.preload_experts ? memory / 8 * 7 : memory / 4 * 3;
        budget = std::min(options.cache_mib, cap / mib) * mib;
        chunk = std::min(64 * mib, max_alloc);
        std::cerr << "SYCL " << (options.cpu ? "CPU " : "Intel GPU ")
                  << device.get_info<sycl::info::device::name>() << " cache_mib=" << budget / mib << '\n';
        if (options.preload_experts) preload(max_alloc);
    }

    // Read expert tensors in physical file order. A single device allocation per
    // tensor avoids thousands of small allocations and unaligned disk accesses.
    void preload(size_t max_alloc) {
        const auto blocks = as_integer(metadata("qwen4exp.block_count"), "qwen4exp.block_count");
        const auto* auxiliary = files.front()->get("qwen4exp.nextn_predict_layers");
        const auto drafts = auxiliary ? as_integer(*auxiliary, "qwen4exp.nextn_predict_layers") : 0;
        if (blocks < 1 || blocks > INT32_MAX || drafts < 0 || drafts >= blocks)
            throw std::runtime_error("Invalid Qwen4 block count");
        size_t required = 0;
        std::vector<const Tensor*> selected;
        for (const auto& file : files) {
            const size_t first = selected.size();
            for (const auto& info : file->tensors()) {
                if (info.shape.size() != 3 || !info.name.ends_with("_exps.weight")) continue;
                if (drafts && info.name.starts_with("blk.")) {
                    const auto end = info.name.find('.', 4);
                    if (std::stoi(info.name.substr(4, end - 4)) >= blocks - drafts) continue;
                }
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
        if (selected.empty()) throw std::runtime_error("No routed expert tensors found");
        for (const auto* t : selected) {
            auto& dst = resident.try_emplace(t->data, *queue, t->total_bytes).first->second;
            if (dst.size() != t->total_bytes) throw std::runtime_error("Conflicting expert lengths");
            for (size_t offset = 0; offset < t->total_bytes; offset += chunk) {
                queue->memcpy(dst.data() + offset, t->data + offset,
                              std::min(chunk, t->total_bytes - offset)).wait_and_throw();
            }
        }
        budget -= required;
        std::cerr << "SYCL resident_expert_bytes=" << required << " remaining_cache_bytes=" << budget << '\n';
    }

    const DeviceBuffer<uint8_t>& matrix(const uint8_t* data, size_t bytes) {
        if (auto hit = index.find(data); hit != index.end()) {
            if (hit->second->buffer.size() != bytes)
                throw std::runtime_error("Conflicting GGUF matrix lengths");
            ++hits;
            cache.splice(cache.begin(), cache, hit->second);
            return hit->second->buffer;
        }
        ++misses;
        staged_bytes += bytes;
        if (bytes > budget) {
            if (!transient || transient->size() != bytes) transient.emplace(*queue, bytes);
            queue->memcpy(transient->data(), data, bytes).wait_and_throw();
            return *transient;
        }
        while (cached > budget - bytes) {
            cached -= cache.back().buffer.size();
            index.erase(cache.back().key);
            cache.pop_back();
        }
        DeviceBuffer<uint8_t> buffer(*queue, bytes);
        queue->memcpy(buffer.data(), data, bytes).wait_and_throw();
        cache.push_front({data, std::move(buffer)});
        index.emplace(data, cache.begin());
        cached += bytes;
        return cache.front().buffer;
    }

    ~Impl() {
        if (queue)
            std::cerr << "SYCL weights cache_hits=" << hits << " misses=" << misses
                      << " cached_bytes=" << cached << " staged_bytes=" << staged_bytes << '\n';
    }

    const Tensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const strata::MetaValue& metadata(const std::string& key) const {
        const auto* value = files[0]->get(key);
        if (!value) throw std::runtime_error("Missing metadata: " + key);
        return *value;
    }
};

Weights::Weights(const std::string& path, SyclOptions options)
    : impl_(std::make_unique<Impl>(path, options)) {}
Weights::~Weights() = default;

#include "qwen4/weight_accessors.inc"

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
    queue.memcpy(input->data(), x.data(), x.size() * sizeof(float)).wait_and_throw();
    const auto fixed = impl_->resident.find(t.data);
    for (size_t start = 0; start < rows; start += batch) {
        const auto n = std::min(batch, rows - start);
        const auto bytes = n * t.row_bytes;
        const auto* src = data + start * t.row_bytes;
        const auto* device = fixed == impl_->resident.end()
            ? impl_->matrix(src, bytes).data()
            : fixed->second.data() + (src - t.data);
        tintero::intel::project(queue, t.info->type, x.size(), {device, bytes}, *input, *output, n).wait_and_throw();
        queue.memcpy(result.data() + start, output->data(), n * sizeof(float)).wait_and_throw();
    }
    return result;
}

} // namespace qwen4
