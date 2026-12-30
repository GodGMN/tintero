#pragma once

#include "projection.hpp"
#include "qwen4/weights.hpp"
#include <algorithm>
#include <array>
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
    // A verified row update is state = state * decay + delta * key.
    // Keep these FP32 operands until we know the accepted prefix. Replay
    // them on the next read, preserving both operations in their original
    // order. This avoids copying an entire matrix for every proposal.
    std::array<std::optional<Buffer>, 2> prefixes;
    unsigned next_prefix = 0;
    float* taps = nullptr;
    float* window = nullptr;

    struct Updates {
        float* keys = nullptr;
        float* decay = nullptr;
        float* delta = nullptr;
        size_t length = 0;

        template<size_t rows, size_t N>
        void replay(float (&values)[rows][N], size_t row, size_t lane, size_t heads, size_t key_heads) const {
            static_assert(N * 32 == dim);
            const size_t h = row / dim;
#pragma unroll 1
            for (unsigned t = 0; t < length; ++t) {
                const auto* key = keys + (t * key_heads + h % key_heads) * dim;
                const float a = decay[t * heads + h];
#pragma unroll
                for (unsigned r = 0; r < rows; ++r) {
                    const float d = delta[t * heads * dim + row + r];
#pragma unroll
                    for (unsigned j = 0; j < N; ++j) {
                        values[r][j] *= a;
                        values[r][j] += d * key[lane + j * 32];
                    }
                }
            }
        }
    } pending;

    SyclDeltaState(sycl::queue& q, size_t cells) : memory(q, cells) {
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

    // Keep the preceding three raw projections and all new projections.
    // Each accepted prefix ends in a complete four-tap ring.
    void select_prefix(size_t keep) {
        if (!window || !keep || keep > pending.length)
            throw std::logic_error("Invalid SYCL recurrent prefix");
        pending.length = keep;
        taps = window + (keep - 1) * channels;
        slot = 0;
    }

    // Full prompt chunks have a multiple of four tokens. Read raw QKV
    // projections without overwriting earlier taps, then commit the last
    // four samples to the ring. Its next write position stays unchanged.
    template<bool verify = false>
    void prefill(sycl::queue& q, size_t key_heads, size_t heads, float eps, size_t batch,
                 const float* qkv, float* beta, float* filtered, float* output) {
        const size_t n = channels, width = heads * dim, stride = n + width;
        const size_t current = slot;
        auto* past = taps;
        auto* state_data = memory.data();
        const auto previous = pending;
        pending.length = 0;
        if constexpr (verify) {
            if (batch > Weights::verification_limit || !Weights::is_prompt_batch(batch))
                throw std::logic_error("Invalid SYCL verification length");
            // Alternate buffers. The convolution can write the new keys
            // while the preceding set of updates is still awaiting replay.
            // Grow only the inactive buffer. The previous window and
            // pending updates must survive until this batch reads them.
            const size_t capacity = std::max(batch, Weights::draft_batch);
            const size_t size = (capacity + 3) * n + capacity * (key_heads * dim + width + heads);
            auto& target = prefixes[next_prefix];
            if (!target || target->size() < size) {
                // A preceding submission can still be replaying this buffer.
                if (target) q.wait_and_throw();
                target.emplace(q, size);
            }
            window = target->data();
            next_prefix ^= 1;
            pending.keys = window + (capacity + 3) * n;
            pending.decay = pending.keys + capacity * key_heads * dim;
            pending.delta = pending.decay + capacity * heads;
            pending.length = batch;
            select_prefix(batch);
        } else if (batch < 4 || batch % 4) {
            throw std::logic_error("Invalid SYCL prompt length");
        }
        const auto current_updates = pending;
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
            if constexpr (verify) {
                if (i >= key_heads * dim && i < 2 * key_heads * dim)
                    current_updates.keys[pos * key_heads * dim + (i - key_heads * dim)] = v;
            }
            if (i < heads) {
                const size_t j = pos * 2 * heads + i;
                const float u = alpha[j] + dt[i];
                alpha[j] = sycl::exp(a[i] * (sycl::fmax(u, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(u)))));
                if constexpr (verify) current_updates.decay[pos * heads + i] = alpha[j];
                beta[j] = 1.0f / (1.0f + sycl::exp(-beta[j]));
            }
        });
        // Even a two-token verification must preserve three preceding taps.
        q.parallel_for(sycl::range<1>((verify && batch > 4 ? batch : 4) * n), [=](sycl::id<1> id) {
            const size_t pos = id[0] / n, i = id[0] % n;
            if constexpr (verify) {
                if (pos < 3) next[pos * n + i] = past[((current + pos + 1) % 4) * n + i];
                if (pos < batch) next[(3 + pos) * n + i] = qkv[pos * stride + i];
            } else {
                past[((current + pos) % 4) * n + i] = qkv[(batch - 4 + pos) * stride + i];
            }
        });

        // A subgroup can reuse the query, key and controls
        // across adjacent rows. Preserve the FP32 order within each row.
        auto submit = [&]<unsigned rows>() {
            constexpr unsigned lanes = 32, columns = dim / lanes;
            static_assert(dim % rows == 0);
            q.parallel_for(sycl::nd_range<1>(width / rows * lanes, lanes),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const size_t row = item.get_group(0) * rows, lane = item.get_local_id(0), h = row / dim;
                auto* values = state_data + row * dim;
                float state[rows][columns];
#pragma unroll
                for (unsigned r = 0; r < rows; ++r)
                    for (unsigned j = 0; j < columns; ++j)
                        state[r][j] = values[r * dim + lane + j * lanes];
                auto store = [&] {
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r)
                        for (unsigned j = 0; j < columns; ++j)
                            values[r * dim + lane + j * lanes] = state[r][j];
                };
                if (previous.length) {
                    previous.replay(state, row, lane, heads, key_heads);
                    // Later proposals must remain private until accepted.
                    if constexpr (verify) store();
                }
#pragma unroll 1
                for (size_t pos = 0; pos < batch; ++pos) {
                    const auto* input = filtered + pos * n;
                    const auto* query = input + (h % key_heads) * dim;
                    const auto* key = query + key_heads * dim;
                    const size_t control = pos * 2 * heads + h;
                    float prediction[rows]{}, delta[rows], sum[rows]{};
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        for (unsigned j = 0; j < columns; ++j) {
                            state[r][j] *= alpha[control];
                            prediction[r] += state[r][j] * key[lane + j * lanes];
                        }
                    }
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        const float p = sycl::reduce_over_group(item.get_sub_group(), prediction[r],
                                                                sycl::plus<float>());
                        delta[r] = (input[2 * key_heads * dim + row + r] - p) * beta[control];
                    }
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        for (unsigned j = 0; j < columns; ++j) {
                            const size_t i = lane + j * lanes;
                            state[r][j] += delta[r] * key[i];
                            sum[r] += state[r][j] * query[i];
                        }
                    }
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        const float v = sycl::reduce_over_group(item.get_sub_group(), sum[r], sycl::plus<float>());
                        if (!lane) {
                            output[pos * width + row + r] = v;
                            if constexpr (verify) current_updates.delta[pos * width + row + r] = delta[r];
                        }
                    }
                }
                if constexpr (!verify) store();
            });
        };
        if (tintero::intel::supports_bmg_tiles(q.get_device()))
            submit.template operator()<2>();
        else
            submit.template operator()<1>();

        q.parallel_for(sycl::nd_range<1>(batch * width, dim), [=](sycl::nd_item<1> item) {
            const size_t i = item.get_global_id(0);
            const float v = output[i] * (1.0f / sycl::sqrt(float(dim)));
            const float energy = sycl::reduce_over_group(item.get_group(), v * v, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(energy / dim + eps);
            const float z = qkv[(i / width) * stride + n + i % width];
            output[i] = v * (inv * norm[item.get_local_id(0)] * (1.0f / (1.0f + sycl::exp(-z))));
        });
    }

    // qwen35 dense GatedDeltaNet: separate gate/beta/alpha projections and
    // a SiLU output gate. qwen4exp keeps the original methods above unchanged.
    void step_qwen35(sycl::queue& q, size_t key_heads, size_t heads, float eps,
                     float* qkv, float* beta, float* output,
                     float* alpha_gate = nullptr, const float* z_gate = nullptr) {
        const size_t n = channels;
        const size_t current = slot;
        slot = (slot + 1) % 4;
        auto* past = taps;
        const auto* kernel = parameters->data();
        const auto* dt = kernel + 4 * n;
        const auto* a = dt + heads;
        const auto* norm = a + heads;
        auto* alpha = alpha_gate ? alpha_gate : beta + heads;
        const auto* z = z_gate ? z_gate : qkv + n;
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
            const float gate = z[i];
            output[i] = v * (inv * norm[item.get_local_id(0)] *
                             (1.0f / (1.0f + sycl::exp(-gate))) * gate);
        });
    }

    // qwen35 verification is unreachable because MTP is refused for qwen35;
    // this is the ordinary prompt-chunk path only.
    void prefill_qwen35(sycl::queue& q, size_t key_heads, size_t heads, float eps, size_t batch,
                        const float* qkv, float* beta, float* filtered, float* output,
                        const float* z_gate = nullptr, float* alpha_gate = nullptr,
                        size_t qkv_stride = 0) {
        const size_t n = channels, width = heads * dim, stride = qkv_stride ? qkv_stride : n + width;
        auto* alpha = alpha_gate ? alpha_gate : beta + heads;
        const size_t control_stride = alpha_gate ? heads : 2 * heads;
        if (batch < 4 || batch % 4) throw std::logic_error("Invalid SYCL prompt length");
        const size_t current = slot;
        auto* past = taps;
        auto* state_data = memory.data();
        const auto previous = pending;
        pending.length = 0;
        const auto* kernel = parameters->data();
        const auto* dt = kernel + 4 * n;
        const auto* a = dt + heads;
        const auto* norm = a + heads;
        q.parallel_for(sycl::nd_range<1>(batch * n, dim), [=](sycl::nd_item<1> item) {
            const size_t index = item.get_global_id(0), pos = index / n, i = index % n;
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
                const size_t j = pos * control_stride + i;
                const float u = alpha[j] + dt[i];
                alpha[j] = sycl::exp(a[i] * (sycl::fmax(u, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(u)))));
                beta[j] = 1.0f / (1.0f + sycl::exp(-beta[j]));
            }
        });
        q.parallel_for(sycl::range<1>(4 * n), [=](sycl::id<1> id) {
            const size_t pos = id[0] / n, i = id[0] % n;
            past[((current + pos) % 4) * n + i] = qkv[(batch - 4 + pos) * stride + i];
        });
        auto submit = [&]<unsigned rows>() {
            constexpr unsigned lanes = 32, columns = dim / lanes;
            static_assert(dim % rows == 0);
            q.parallel_for(sycl::nd_range<1>(width / rows * lanes, lanes),
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const size_t row = item.get_group(0) * rows, lane = item.get_local_id(0), h = row / dim;
                auto* values = state_data + row * dim;
                float state[rows][columns];
#pragma unroll
                for (unsigned r = 0; r < rows; ++r)
                    for (unsigned j = 0; j < columns; ++j)
                        state[r][j] = values[r * dim + lane + j * lanes];
                auto store = [&] {
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r)
                        for (unsigned j = 0; j < columns; ++j)
                            values[r * dim + lane + j * lanes] = state[r][j];
                };
                if (previous.length) previous.replay(state, row, lane, heads, key_heads);
#pragma unroll 1
                for (size_t pos = 0; pos < batch; ++pos) {
                    const auto* input = filtered + pos * n;
                    const auto* query = input + (h % key_heads) * dim;
                    const auto* key = query + key_heads * dim;
                    const size_t control = pos * control_stride + h;
                    float prediction[rows]{}, delta[rows], sum[rows]{};
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        for (unsigned j = 0; j < columns; ++j) {
                            state[r][j] *= alpha[control];
                            prediction[r] += state[r][j] * key[lane + j * lanes];
                        }
                    }
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        const float p = sycl::reduce_over_group(item.get_sub_group(), prediction[r],
                                                                sycl::plus<float>());
                        delta[r] = (input[2 * key_heads * dim + row + r] - p) * beta[control];
                    }
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        for (unsigned j = 0; j < columns; ++j) {
                            const size_t i = lane + j * lanes;
                            state[r][j] += delta[r] * key[i];
                            sum[r] += state[r][j] * query[i];
                        }
                    }
#pragma unroll
                    for (unsigned r = 0; r < rows; ++r) {
                        const float v = sycl::reduce_over_group(item.get_sub_group(), sum[r], sycl::plus<float>());
                        if (!lane) output[pos * width + row + r] = v;
                    }
                }
                store();
            });
        };
        if (tintero::intel::supports_bmg_tiles(q.get_device()))
            submit.template operator()<2>();
        else
            submit.template operator()<1>();

        q.parallel_for(sycl::nd_range<1>(batch * width, dim), [=](sycl::nd_item<1> item) {
            const size_t i = item.get_global_id(0);
            const float v = output[i] * (1.0f / sycl::sqrt(float(dim)));
            const float energy = sycl::reduce_over_group(item.get_group(), v * v, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(energy / dim + eps);
            const size_t token = i / width, col = i % width;
            const float gate = z_gate ? z_gate[token * width + col]
                                      : qkv[token * stride + n + col];
            output[i] = v * (inv * norm[item.get_local_id(0)] *
                             (1.0f / (1.0f + sycl::exp(-gate))) * gate);
        });
    }

    void update(sycl::queue& q, size_t key_heads, size_t width, const float* x,
                const float* d, const float* u, float* y) {
        constexpr size_t lanes = 32;
        const auto previous = pending;
        pending.length = 0;
        auto* active = memory.data();
        // A group owns a full state row and retains the decayed values across
        // both reductions. Each lane loads four entries and writes them once.
        auto evaluate = [=](sycl::nd_item<1> item, auto group) {
            const size_t row = item.get_group(0);
            const size_t lane = item.get_local_id(0);
            const size_t h = row / dim;
            const auto* query = x + (h % key_heads) * dim;
            const auto* key = query + key_heads * dim;
            auto* values = active + row * dim;
            float rows[1][dim / lanes];
            auto& local = rows[0];
            for (size_t j = 0; j < dim / lanes; ++j) local[j] = values[lane + j * lanes];
            if (previous.length) previous.replay(rows, row, lane, width / dim, key_heads);
            float prediction = 0;
            for (size_t j = 0; j < dim / lanes; ++j) {
                const size_t i = lane + j * lanes;
                local[j] *= d[h];
                prediction += local[j] * key[i];
            }
            prediction = sycl::reduce_over_group(group, prediction, sycl::plus<float>());
            const float delta = (x[2 * key_heads * dim + row] - prediction) * u[h];
            float sum = 0;
            for (size_t j = 0; j < dim / lanes; ++j) {
                const size_t i = lane + j * lanes;
                const float value = local[j] + delta * key[i];
                values[i] = value;
                sum += value * query[i];
            }
            sum = sycl::reduce_over_group(group, sum, sycl::plus<float>());
            if (lane == 0) y[row] = sum;
        };
        const sycl::nd_range<1> tasks(width * lanes, lanes);
        if (tintero::intel::supports_bmg_tiles(q.get_device())) {
            // A whole row fits in one B50 subgroup. Use the same
            // reduction as the short verification kernel above.
            q.parallel_for(tasks, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                evaluate(item, item.get_sub_group());
            });
        } else {
            q.parallel_for(tasks, [=](sycl::nd_item<1> item) { evaluate(item, item.get_group()); });
        }
    }
};

} // namespace qwen4
