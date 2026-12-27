#pragma once

#include "projection.hpp"
#include "qwen4/weights.hpp"
#include <optional>

namespace qwen4 {

// One layer of one sequence. Split projections use only the delta matrix.
// Merged projections also keep their four-tap convolution and parameters here.
struct SyclDeltaState {
    using Buffer = tintero::intel::DeviceBuffer<float>;
    static constexpr size_t dim = 128;
    Buffer memory;
    std::optional<Buffer> history, parameters;
    size_t channels = 0, slot = 0;
    // For four-token verification the final matrix stays in memory. Keep
    // the other three prefixes on the device so rejection is a pointer change.
    std::optional<Buffer> prefixes;
    float* matrix;
    float* taps = nullptr;
    float* window = nullptr;

    SyclDeltaState(sycl::queue& q, size_t cells) : memory(q, cells), matrix(memory.data()) {
        q.fill(memory.data(), 0.0f, cells).wait_and_throw();
    }

    SyclDeltaState(sycl::queue& q, size_t cells, size_t n, const Vec& params)
        : SyclDeltaState(q, cells) {
        channels = n;
        history.emplace(q, 4 * n);
        taps = history->data();
        parameters.emplace(q, params.size());
        q.fill(history->data(), 0.0f, 4 * n).wait_and_throw();
        q.memcpy(parameters->data(), params.data(), params.size() * sizeof(float)).wait_and_throw();
    }

    void step(sycl::queue& q, size_t key_heads, size_t heads, float eps,
              float* qkv, float* beta, float* output) {
        const size_t n = channels;
        const size_t current = slot;
        slot = (slot + 1) % 4;
        auto* past = taps;
        const auto* kernel = parameters->data();
        const auto* dt = kernel + 4 * n;
        const auto* a = dt + heads;
        const auto* norm = a + heads;
        auto* alpha = beta + heads;
        const auto* z = qkv + n;

        // Each channel owns its ring slots. The final tap reads the current
        // raw projection, while Q and K are normalized after the convolution.
        q.parallel_for(sycl::nd_range<1>(n, dim), [=](sycl::nd_item<1> item) {
            const size_t i = item.get_global_id(0);
            past[current * n + i] = qkv[i];
            float v = 0;
            for (size_t t = 0; t < 4; ++t)
                v += past[((current + t + 1) % 4) * n + i] * kernel[i * 4 + t];
            v *= 1.0f / (1.0f + sycl::exp(-v));
            if (item.get_group(0) < 2 * key_heads) {
                const float energy = sycl::reduce_over_group(item.get_group(), v * v, sycl::plus<float>());
                v *= 1.0f / sycl::sqrt(energy + eps);
            }
            qkv[i] = v;
            if (i < heads) {
                const float u = alpha[i] + dt[i];
                alpha[i] = sycl::exp(a[i] * (sycl::fmax(u, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(u)))));
                beta[i] = 1.0f / (1.0f + sycl::exp(-beta[i]));
            }
        });
        update(q, key_heads, heads * dim, qkv, alpha, beta, output);
        q.parallel_for(sycl::nd_range<1>(heads * dim, dim), [=](sycl::nd_item<1> item) {
            const size_t i = item.get_global_id(0);
            const float v = output[i] * (1.0f / sycl::sqrt(float(dim)));
            const float energy = sycl::reduce_over_group(item.get_group(), v * v, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(energy / dim + eps);
            output[i] = v * (inv * norm[item.get_local_id(0)] * (1.0f / (1.0f + sycl::exp(-z[i]))));
        });
    }

    // A window holds the previous three raw projections and four new
    // ones. Any accepted prefix ends in a complete four-tap ring.
    void select_prefix(size_t keep) {
        if (!window || !keep || keep > 4)
            throw std::logic_error("Invalid SYCL recurrent prefix");
        matrix = keep == 4 ? memory.data() : prefixes->data() + (keep - 1) * memory.size();
        taps = window + (keep - 1) * channels;
        slot = 0;
    }

    // All prompt chunks contain a multiple of four tokens. Read raw QKV
    // projections without overwriting earlier taps, then commit the last
    // four samples to the ring. Its next write position stays unchanged.
    template<bool verify = false>
    void prefill(sycl::queue& q, size_t key_heads, size_t heads, float eps, size_t batch,
                 const float* qkv, float* beta, float* filtered, float* output) {
        const size_t n = channels, width = heads * dim, stride = n + width;
        const size_t current = slot;
        auto* past = taps;
        auto* initial = matrix;
        auto* final = memory.data();
        float* saved = nullptr;
        if constexpr (verify) {
            if (batch != 4) throw std::logic_error("Expected four SYCL verification inputs");
            if (!prefixes) prefixes.emplace(q, 3 * memory.size() + 14 * n);
            saved = prefixes->data();
            // Ping-pong windows so reading an earlier prefix never races its replacement.
            auto* first = saved + 3 * memory.size();
            window = window == first ? first + 7 * n : first;
            select_prefix(4);
        } else {
            matrix = final;
        }
        auto* next = window;
        const auto* kernel = parameters->data();
        const auto* dt = kernel + 4 * n;
        const auto* a = dt + heads;
        const auto* norm = a + heads;
        auto* alpha = beta + heads;
        q.parallel_for(sycl::nd_range<1>(batch * n, dim), [=](sycl::nd_item<1> item) {
            const size_t index = item.get_global_id(0), pos = index / n, i = index % n;
            // Collect the four samples before the dot product. Interleaving
            // selection with accumulation changed rounding on the B50.
            float taps[4];
            float v = 0;
#pragma unroll
            for (size_t t = 0; t < 4; ++t) {
                const size_t j = pos + t;
                const float raw = j < 3 ? past[((current + j + 1) % 4) * n + i]
                                        : qkv[(j - 3) * stride + i];
                taps[t] = raw;
            }
            for (size_t t = 0; t < 4; ++t) v += taps[t] * kernel[i * 4 + t];
            v *= 1.0f / (1.0f + sycl::exp(-v));
            if (i < 2 * key_heads * dim) {
                const float energy = sycl::reduce_over_group(item.get_group(), v * v, sycl::plus<float>());
                v *= 1.0f / sycl::sqrt(energy + eps);
            }
            filtered[index] = v;
            if (i < heads) {
                const size_t j = pos * 2 * heads + i;
                const float u = alpha[j] + dt[i];
                alpha[j] = sycl::exp(a[i] * (sycl::fmax(u, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(u)))));
                beta[j] = 1.0f / (1.0f + sycl::exp(-beta[j]));
            }
        });
        q.parallel_for(sycl::range<1>(4 * n), [=](sycl::id<1> id) {
            const size_t pos = id[0] / n, i = id[0] % n;
            if constexpr (verify) {
                if (pos < 3) next[pos * n + i] = past[((current + pos + 1) % 4) * n + i];
                next[(3 + pos) * n + i] = qkv[pos * stride + i];
            } else {
                past[((current + pos) % 4) * n + i] = qkv[(batch - 4 + pos) * stride + i];
            }
        });

        // One subgroup owns a state row for the full chunk. The two
        // reductions per token keep the same FP32 channel order as decode.
        constexpr size_t lanes = 32;
        q.parallel_for(sycl::nd_range<1>(width * lanes, lanes),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = item.get_group(0), lane = item.get_local_id(0), h = row / dim;
            const auto* values = initial + row * dim;
            float state[dim / lanes];
            for (size_t j = 0; j < dim / lanes; ++j) state[j] = values[lane + j * lanes];
#pragma unroll 1
            for (size_t pos = 0; pos < batch; ++pos) {
                const auto* input = filtered + pos * n;
                const auto* query = input + (h % key_heads) * dim;
                const auto* key = query + key_heads * dim;
                const size_t control = pos * 2 * heads + h;
                float prediction = 0;
                for (size_t j = 0; j < dim / lanes; ++j) {
                    state[j] *= alpha[control];
                    prediction += state[j] * key[lane + j * lanes];
                }
                prediction = sycl::reduce_over_group(item.get_sub_group(), prediction, sycl::plus<float>());
                const float delta = (input[2 * key_heads * dim + row] - prediction) * beta[control];
                float sum = 0;
                for (size_t j = 0; j < dim / lanes; ++j) {
                    const size_t i = lane + j * lanes;
                    state[j] += delta * key[i];
                    sum += state[j] * query[i];
                }
                sum = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
                if (!lane) output[pos * width + row] = sum;
                if constexpr (verify) {
                    if (pos < 3) {
                        auto* prefix = saved + (pos * width + row) * dim;
                        for (size_t j = 0; j < dim / lanes; ++j) prefix[lane + j * lanes] = state[j];
                    }
                }
            }
            for (size_t j = 0; j < dim / lanes; ++j) final[row * dim + lane + j * lanes] = state[j];
        });

        q.parallel_for(sycl::nd_range<1>(batch * width, dim), [=](sycl::nd_item<1> item) {
            const size_t i = item.get_global_id(0);
            const float v = output[i] * (1.0f / sycl::sqrt(float(dim)));
            const float energy = sycl::reduce_over_group(item.get_group(), v * v, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(energy / dim + eps);
            const float z = qkv[(i / width) * stride + n + i % width];
            output[i] = v * (inv * norm[item.get_local_id(0)] * (1.0f / (1.0f + sycl::exp(-z))));
        });
    }

    void update(sycl::queue& q, size_t key_heads, size_t width, const float* x,
                const float* d, const float* u, float* y) {
        constexpr size_t lanes = 32;
        auto* active = matrix;
        // A group owns a full state row and retains the decayed values across
        // both reductions. Each lane loads four entries and writes them once.
        q.parallel_for(sycl::nd_range<1>(width * lanes, lanes), [=](sycl::nd_item<1> item) {
            const size_t row = item.get_group(0);
            const size_t lane = item.get_local_id(0);
            const size_t h = row / dim;
            const auto* query = x + (h % key_heads) * dim;
            const auto* key = query + key_heads * dim;
            auto* values = active + row * dim;
            float local[dim / lanes];
            float prediction = 0;
            for (size_t j = 0; j < dim / lanes; ++j) {
                const size_t i = lane + j * lanes;
                local[j] = values[i] * d[h];
                prediction += local[j] * key[i];
            }
            prediction = sycl::reduce_over_group(item.get_group(), prediction, sycl::plus<float>());
            const float delta = (x[2 * key_heads * dim + row] - prediction) * u[h];
            float sum = 0;
            for (size_t j = 0; j < dim / lanes; ++j) {
                const size_t i = lane + j * lanes;
                const float value = local[j] + delta * key[i];
                values[i] = value;
                sum += value * query[i];
            }
            sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            if (lane == 0) y[row] = sum;
        });
    }
};

} // namespace qwen4
