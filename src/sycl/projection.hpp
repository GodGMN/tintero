#pragma once

#include "qwen4/weights.hpp"
#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>
#endif
#include <array>
#include <cstdint>
#include <stdexcept>
#include <span>
#include <utility>
#include <vector>

namespace tintero::intel {

// Owned USM, on the device unless explicitly placed in pinned host memory.
// The caller waits for submissions before reuse or destruction.
template<class T>
class DeviceBuffer {
    sycl::context context_;
    size_t size_;
    T* data_;
public:
    DeviceBuffer(sycl::queue& queue, size_t count, sycl::usm::alloc kind = sycl::usm::alloc::device)
        : context_(queue.get_context()), size_(count), data_(sycl::malloc<T>(count, queue, kind)) {
        if (!data_) throw std::runtime_error("SYCL device allocation failed. Try a smaller --cache-mib.");
    }
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : context_(std::move(other.context_)), size_(other.size_), data_(std::exchange(other.data_, nullptr)) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data_) sycl::free(data_, context_); }
    T* data() const { return data_; }
    size_t size() const { return size_; }
};

// A single token passes its expert IDs as kernel arguments. A prompt
// can share one device table between the gate, up and down projections.
struct ExpertGroup {
    uint16_t slots[8];
    uint32_t id;
};

// A tile occupies exactly as much space as the original GGUF rows.
// The permutation applies only to resident expert matrices.
constexpr unsigned iq_tile_rows(uint32_t type) {
    switch (type) {
        case qwen4::QUANT_IQ2_XXS:
        case qwen4::QUANT_IQ2_XS:
        case qwen4::QUANT_IQ3_XXS: return 2;
        case qwen4::QUANT_IQ2_S:
        case qwen4::QUANT_IQ3_S: return 4;
        default: return 0;
    }
}

void interleave_iq(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, size_t width, uint32_t type);

inline bool supports_bmg_tiles(sycl::device device) {
#ifdef SYCL_EXT_INTEL_GRF_SIZE
    namespace ex = sycl::ext::oneapi::experimental;
    return device.is_gpu() && device.ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21);
#else
    return false;
#endif
}

// A router may use two bytes per FP32 value only if every low word is
// zero. Pass an empty output to check eligibility before planning VRAM.
bool router_words(std::span<const uint8_t> data, std::span<uint16_t> high = {});

// A 256 x 2,048 high-word router with one additional FP32 row for
// the shared expert. Each output buffer is contiguous by token.
sycl::event project_compact_router(sycl::queue& queue, const uint8_t* weights, const uint8_t* gate,
                                   const float* input, float* scores, float* gate_score, size_t batch = 1);

// Four-stream Q8 mixers keep the exact GGUF byte count. Both decode
// and prompt kernels consume the same cached permutation.
void pack_q8_mixer(sycl::queue& queue, const DeviceBuffer<uint8_t>& input,
                   DeviceBuffer<uint8_t>& output, unsigned width);

// Single token, four 2,048-channel residual streams, rank 256.
// Both Q8_0 projections and the activation use the same in-order queue.
void mix_q8(sycl::queue& queue, const uint8_t* down, const uint8_t* up, const float* x,
            float* active, float* factors, float* hidden, bool packed = false);

// Four interleaved rows per work-group, with 8,192 channels, rank 256
// and four injection factors. Inputs and outputs are contiguous by token.
void mix_q8_down(sycl::queue& queue, const uint8_t* down, const float* input, float* active,
                 float* factors, size_t batch);

// Fold four interleaved gates directly into one output per channel.
void mix_q8_up(sycl::queue& queue, const uint8_t* up, const float* active,
               const float* input, float* hidden, size_t batch);

// Four successive Q8_0 blocks interleaved by lane, followed by the
// original half scales. One contiguous row per shared-expert channel.
void pack_q8_shared(sycl::queue& queue, const DeviceBuffer<uint8_t>& input,
                    DeviceBuffer<uint8_t>& output, size_t width);

sycl::event shared_swiglu_q8(sycl::queue& queue, const uint8_t* gate, const uint8_t* up,
                             const float* input, float* output, size_t batch);

sycl::event shared_down_q8(sycl::queue& queue, const uint8_t* down, const float* input,
                           float* output, size_t batch);

// Group each lane's eight IQ4_XS, Q4_K or Q5_K codes in place.
void pack_dense(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, uint32_t type);

struct Routes {
    static constexpr size_t max_active = 8;
    static constexpr size_t capacity = max_active * qwen4::Weights::prompt_batch;
    std::array<int, capacity> ids{};
    size_t count = 1;
    bool separate_inputs = false;
    bool subgroup32 = false;
    size_t tokens = 1;    // Contiguous groups of routes, one per input token.
    bool prompt = false;  // Dense projection shared across a full input batch.
    bool interleaved_iq = false;
    bool packed_dense = false;
    bool packed_q8 = false;
    bool shared_q8 = false;
    std::span<const ExpertGroup> grouped{};
    bool four_slot_groups = false;
};

// The chunk can have more than 256 slots, so use 16-bit indices. Slot zero
// can only occur first, so later zeroes signal the end of the group.
// Keep this host storage alive until the in-order queue finishes the copy.
struct ExpertGroups {
    std::array<ExpertGroup, Routes::capacity> entries;

    void upload(sycl::queue& queue, Routes& routes, DeviceBuffer<ExpertGroup>& buffer) {
        static_assert(Routes::capacity <= UINT16_MAX);
        if (routes.count > entries.size() || buffer.size() < routes.count)
            throw std::invalid_argument("Invalid SYCL route capacity");
        std::array<uint16_t, 256> pending{}, used{};
        routes.four_slot_groups = routes.tokens <= qwen4::Weights::draft_batch;
        const unsigned mask = routes.four_slot_groups ? 3 : 7;
        size_t jobs = 0;
        for (size_t i = 0; i < routes.count; ++i) {
            const int id = routes.ids[i];
            if (id < 0 || id >= 256) throw std::invalid_argument("Invalid grouped expert ID");
            if (!used[id]) {
                pending[id] = uint16_t(jobs);
                entries[jobs++] = {{}, uint32_t(id)};
            }
            entries[pending[id]].slots[used[id]] = uint16_t(i);
            used[id] = (used[id] + 1) & mask;
        }
        queue.copy(entries.data(), buffer.data(), jobs);
        routes.grouped = {buffer.data(), jobs};
    }
};

// BMG G21, row-major 512 by 2048 BF16. An optional second
// matrix shares the submission and writes to a separate buffer.
sycl::event project_bf16_rows(sycl::queue& queue, size_t count, const float* input,
                               const uint8_t* a, float* first, const uint8_t* b = nullptr, float* second = nullptr);

// Four interleaved rows per tile, in the same space as the GGUF
// input. A 4,096-wide block output has 2,048 rows. A 2,048-wide
// vocabulary can end with one to three rows left in GGUF order.
// For a vocabulary slice, physical gives the allocation's row count,
// rows the requested prefix. Draft pages start on tile boundaries.
void pack_q6_tiles(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, unsigned width);
sycl::event project_q6_tiles(sycl::queue& queue, unsigned width, const uint8_t* data,
                             const float* x, float* y, unsigned rows, unsigned physical,
                             unsigned tokens, const uint8_t* const* pages = nullptr);

// Each tile returns the lowest ID with the highest score. Adaptive
// proposals also need the best alternative, even in the winning tile.
// The second plane is for confidence only and has no selectable IDs.
constexpr size_t vocabulary_tile = 1024;
void vocabulary_peaks(sycl::queue& queue, const float* logits, size_t pitch, size_t tokens,
                      size_t first, size_t rows, qwen4::Weights::TargetTiles::Winner* peaks,
                      bool alternatives);

// Additional 16-row spans of the cached Q6_K vocabulary for draft
// logits only. The target still projects every row in the original order.
constexpr size_t draft_page = 16, max_draft_pages = 2048;
std::vector<int> select_draft_pages(std::span<const int> recent, size_t prefix,
                                    size_t rows, size_t chunk,
                                    const qwen4::Weights::TargetTiles& previous = {});
void project_draft_pages(sycl::queue& queue, const uint8_t* const* pages, size_t count,
                         const float* input, float* logits);

// Two to five inputs with eight 2,048 x 512 IQ experts each. The two
// matrices share the layout and the validated groups of up to four slots.
void expert_gate_up(sycl::queue& queue, uint32_t type, const uint8_t* gate, const uint8_t* up,
                    const float* x, float* g, float* u, std::span<const ExpertGroup> groups);

// One input and eight 2,048 x 512 gate/up pairs. Both resident matrices
// must use the same interleaved IQ layout and validated expert IDs.
void expert_swiglu(sycl::queue& queue, uint32_t type, const uint8_t* gate, const uint8_t* up,
                   const float* x, float* y, std::span<const int, Routes::max_active> experts);

// Mix eight routed outputs of width 2,048 per token. A null logit
// skips the shared output. Capture the route weights before returning.
void mix_experts(sycl::queue& queue, const float* routed, std::span<const float> scales,
                 const float* shared, const float* logit, float* output);

// One row-major matrix per expert. The default selects a single dense matrix.
// Output must be USM accessible from the queue until the event completes.
sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    std::span<float> output, size_t rows, const Routes& routes = {});

// Same projection over an arbitrary device input slice. Used by the LFM3 engine
// so it can batch token chunks without copying them into a new allocation.
sycl::event project_raw(sycl::queue& queue, uint32_t type, size_t width,
                        std::span<const uint8_t> weights, const float* input, size_t input_count,
                        std::span<float> output, size_t rows, const Routes& routes = {});

inline sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                           std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                           DeviceBuffer<float>& output, size_t rows, const Routes& routes = {}) {
    return project(queue, type, width, weights, input, {output.data(), output.size()}, rows, routes);
}

} // namespace tintero::intel
