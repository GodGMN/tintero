#include "projection.hpp"
#include "qwen4/weight_codec.hpp"
#include "ik2/gguf_reader.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace tintero::intel {

// Each subgroup reads four IQ2_S or IQ3_S blocks at the same column. A whole
// work-group owns the four rows, so a barrier permits an in-place transpose
// from [row, block, field] to [block, field, row] without a staging buffer.
template<qwen4::Quant quant>
static void pack_quartets(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, size_t width) {
    constexpr unsigned bytes = qwen4::iq_lowbit::block_bytes(quant);
    constexpr bool three = quant == qwen4::QUANT_IQ3_S;
    if ((width != 512 && width != 2048) || weights.size() % (4 * (width / 256) * bytes))
        throw std::invalid_argument("Invalid IQ row quartet");
    const unsigned blocks = width / 256;
    const auto range = sycl::nd_range<1>(weights.size() / (4 * bytes) * 32, blocks * 32);
    auto* data = weights.data();
    queue.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned block = item.get_local_id(0) / 32, lane = item.get_local_id(0) % 32;
        auto* rows = data + item.get_group(0) * (4 * bytes * blocks);
        uint64_t codes = 0, scales = 0;
        uint32_t signs = 0;
        uint16_t factors = 0;
        uint8_t high = 0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            const auto* p = rows + (r * blocks + block) * bytes;
            uint16_t d;
            if constexpr (three) {
                uint16_t code;
                std::memcpy(&code, p + 2 + 2 * lane, 2);
                codes |= uint64_t(code) << (16 * r);
                factors |= ((p[106 + lane / 8] >> (4 * (lane / 4 % 2))) & 15) << (4 * r);
            } else {
                codes |= uint64_t(p[2 + lane]) << (8 * r);
                factors |= ((p[74 + lane / 4] >> (4 * (lane / 2 % 2))) & 15) << (4 * r);
            }
            // One bit plane for each four-channel word of each row.
            // Expansion in the dot product now needs just a shift and mask.
            const unsigned mask = p[(three ? 74 : 34) + lane];
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                signs |= ((mask >> j) & 0x11u) << (8 * j + r);
            std::memcpy(&d, p, 2);
            scales |= uint64_t(d) << (16 * r);
            high |= ((p[66 + lane / 4] >> (2 * (lane % 4))) & 3) << (2 * r);
        }
        sycl::group_barrier(item.get_group());
        auto* dst = rows + block * (4 * bytes);
        // IQ2_S has four one-byte codes, leaving the upper word for signs.
        if constexpr (!three) codes |= uint64_t(signs) << 32;
        std::memcpy(dst + 8 * lane, &codes, 8);
        constexpr unsigned aux = three ? 384 : 256;
        if constexpr (three) std::memcpy(dst + 256 + 4 * lane, &signs, 4);
        // Combine the high bits for four rows in one byte per lane and
        // their four scale nibbles in one short per 32 or 16 channels.
        dst[aux + lane] = high;
        if (lane % (three ? 4 : 2) == 0)
            std::memcpy(dst + aux + 32 + (three ? lane / 2 : lane), &factors, 2);
        if (!lane) std::memcpy(dst + (bytes - 2) * 4, &scales, 8);
    }).wait_and_throw();
}

// A single load per lane fetches the two grid codes. Pairs of
// two-byte aligned XXS blocks now have aligned 32-bit sign words.
template<qwen4::Quant quant>
static void pack_pairs(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, size_t width) {
    constexpr bool two = quant == qwen4::QUANT_IQ2_XXS;
    constexpr bool xs = quant == qwen4::QUANT_IQ2_XS;
    constexpr unsigned codes = two ? 32 : 64;
    constexpr unsigned bytes = 2 + codes + (xs ? 8 : 32);
    static_assert(bytes == (quant == qwen4::QUANT_IQ3_XXS ? 98 : qwen4::iq_lowbit::block_bytes(quant)));
    if ((width != 512 && width != 2048) || weights.size() % (2 * (width / 256) * bytes))
        throw std::invalid_argument("Invalid IQ row pair");
    const unsigned blocks = width / 256;
    const auto range = sycl::nd_range<1>(weights.size() / (2 * bytes) * 32, blocks * 32);
    auto* data = weights.data();
    queue.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned block = item.get_local_id(0) / 32, lane = item.get_local_id(0) % 32;
        auto* rows = data + item.get_group(0) * (2 * bytes * blocks);
        uint32_t indices = 0, scales = 0;
        uint8_t aux[2];
#pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            const auto* p = rows + (r * blocks + block) * bytes;
            uint16_t d;
            std::memcpy(&d, p, 2);
            scales |= uint32_t(d) << (16 * r);
            if constexpr (two) {
                indices |= uint32_t(p[2 + 8 * (lane / 4) + lane % 4]) << (8 * r);
                aux[r] = p[6 + 8 * (lane / 4) + lane % 4];
            } else {
                uint16_t code;
                std::memcpy(&code, p + 2 + 2 * lane, 2);
                indices |= uint32_t(code) << (16 * r);
                aux[r] = p[66 + (xs ? lane / 4 : lane)];
            }
        }
        sycl::group_barrier(item.get_group());
        auto* dst = rows + block * (2 * bytes);
        constexpr unsigned size = two ? 2 : 4;
        std::memcpy(dst + size * lane, &indices, size);
        if constexpr (xs) {
            if (lane % 4 == 0) std::memcpy(dst + 2 * codes + lane / 2, aux, 2);
        } else {
            for (unsigned r = 0; r < 2; ++r)
                dst[2 * codes + 8 * (lane / 4) + 4 * r + lane % 4] = aux[r];
        }
        if (!lane) std::memcpy(dst + (bytes - 2) * 2, &scales, 4);
    }).wait_and_throw();
}

void interleave_iq(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, size_t width, uint32_t type) {
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto quant = decltype(format)::value;
        if constexpr (iq_tile_rows(quant) == 2) pack_pairs<quant>(queue, weights, width);
        else if constexpr (iq_tile_rows(quant) == 4) pack_quartets<quant>(queue, weights, width);
        else throw std::invalid_argument("Invalid interleaved IQ type");
    });
}

static unsigned iq4_factor(uint32_t first, uint32_t second, unsigned group) {
    return ((second >> (4 * group)) & 15) | (((first >> (16 + 2 * group)) & 3) << 4);
}

static void pack_iq4_xs(sycl::queue& queue, DeviceBuffer<uint8_t>& weights) {
    constexpr unsigned bytes = 136;
    if (weights.size() % bytes) throw std::invalid_argument("Incomplete IQ4_XS block");
    auto* data = weights.data();
    queue.parallel_for(sycl::nd_range<1>(weights.size() / bytes * 32, 32),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        auto* p = data + it.get_group(0) * bytes;
        const unsigned lane = it.get_local_id(0);
        uint32_t word = 0;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned v = (p[8 + 16 * j + lane % 16] >> (4 * (lane / 16))) & 15;
            word |= v << (4 * j);
        }
        // Keep d in the low 16 bits. Factors 0 and 1 follow it, and
        // factors 3..7 start at bit 0 of the second word. The two
        // high ends hold the remaining 4 + 2 bits of factor 2.
        uint32_t first, second;
        std::memcpy(&first, p, 4);
        std::memcpy(&second, p + 4, 4);
        uint32_t low = first & 0xffff, high = 0;
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const unsigned s = iq4_factor(first, second, g);
            if (g < 3) low |= s << (16 + 6 * g);
            if (g > 2) high |= s << (6 * (g - 3));
            if (g == 2) high |= (s >> 4) << 30;
        }
        sycl::group_barrier(it.get_group());
        if (!lane) {
            std::memcpy(p, &low, 4);
            std::memcpy(p + 4, &high, 4);
        }
        std::memcpy(p + 8 + 4 * lane, &word, 4);
    }).wait_and_throw();
}

// The GGUF low and high bit planes are convenient on disk. A decode
// subgroup instead reads one word and (for Q5_K) one byte per lane.
// Both FP16 scales and all sixteen unsigned six-bit factors are exact.
template<bool q5>
static void pack_k(sycl::queue& queue, DeviceBuffer<uint8_t>& weights) {
    constexpr unsigned bytes = q5 ? 176 : 144;
    if (weights.size() % bytes) throw std::invalid_argument("Incomplete K block");
    auto* data = weights.data();
    queue.parallel_for(sycl::nd_range<1>(weights.size() / bytes * 32, 32),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        auto* p = data + it.get_group(0) * bytes;
        const unsigned lane = it.get_local_id(0);
        const auto* low = p + (q5 ? 48 : 16);
        const unsigned high = q5 ? p[16 + lane] : 0;
        uint64_t codes = 0;
        uint32_t scales[3]{};
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            unsigned v = (low[32 * (g / 2) + lane] >> (4 * (g % 2))) & 15;
            if constexpr (q5) v |= ((high >> g) & 1) << 4;
            codes |= uint64_t(v) << ((q5 ? 5 : 4) * g);
            const unsigned a0 = p[4 + g % 4], z0 = p[8 + g % 4], az = p[12 + g % 4];
            const unsigned a = g < 4 ? a0 & 63 : (az & 15) | ((a0 >> 6) << 4);
            const unsigned z = g < 4 ? z0 & 63 : (az >> 4) | ((z0 >> 6) << 4);
            // Five factors per word. Store the last minimum in the spare pairs of bits.
            if (g < 5) {
                scales[0] |= a << (6 * g);
                scales[1] |= z << (6 * g);
            } else {
                scales[2] |= a << (6 * (g - 5));
                if (g < 7) scales[2] |= z << (18 + 6 * (g - 5));
                else {
                    for (unsigned i = 0; i < 3; ++i) scales[i] |= ((z >> (2 * i)) & 3) << 30;
                }
            }
        }
        sycl::group_barrier(it.get_group());
        if (!lane) std::memcpy(p + 4, scales, sizeof(scales));
        const auto word = uint32_t(codes);
        std::memcpy(p + 16 + 4 * lane, &word, sizeof(word));
        if constexpr (q5) p[144 + lane] = codes >> 32;
    }).wait_and_throw();
}

bool router_words(std::span<const uint8_t> data, std::span<uint16_t> high) {
    if (data.empty() || data.size() % 4 || (!high.empty() && high.size() != data.size() / 4))
        return false;
    uint32_t bits = 0;
    for (size_t i = 0; i < data.size() / 4; ++i) {
        uint32_t word;
        std::memcpy(&word, data.data() + 4 * i, 4);
        bits |= word;
        if (!high.empty()) high[i] = word >> 16;
    }
    return !(bits & 0xffffu);
}

void pack_dense(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, uint32_t type) {
    switch (type) {
        case qwen4::QUANT_IQ4_XS: return pack_iq4_xs(queue, weights);
        case qwen4::QUANT_Q4_K: return pack_k<false>(queue, weights);
        case qwen4::QUANT_Q5_K: return pack_k<true>(queue, weights);
        default: throw std::invalid_argument("Unsupported packed dense type");
    }
}

void pack_q8_shared(sycl::queue& queue, const DeviceBuffer<uint8_t>& input,
                    DeviceBuffer<uint8_t>& output, size_t width) {
    constexpr unsigned size = 2048 * 512;
    const auto* src = input.data();
    auto* dst = output.data();
    if ((width != 512 && width != 2048) || input.size() < size / 32 * 34 ||
        output.size() != size / 32 * 34 || src == dst)
        throw std::invalid_argument("Invalid SYCL Q8 shared storage");
    const unsigned cols = width, stride = cols / 32 * 34;
    queue.parallel_for(sycl::range<1>(size / 4), [=](sycl::id<1> id) {
        const unsigned block = id[0] / 32, lane = id[0] % 32;
        const unsigned row = block / (cols / 128), j = block % (cols / 128);
        const auto* in = src + block * 136;
        auto* out = dst + row * stride;
        uint32_t codes = 0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) codes |= uint32_t(in[r * 34 + 2 + lane]) << (8 * r);
        std::memcpy(out + j * 128 + lane * 4, &codes, 4);
        if (lane < 4) std::memcpy(out + cols + j * 8 + lane * 2, in + lane * 34, 2);
    }).wait_and_throw();
}

namespace {
template<unsigned width, unsigned n, bool fused>
sycl::event shared_rows(sycl::queue& queue, const uint8_t* data, const uint8_t* up, const float* x,
                        float* y, size_t tiles) {
    constexpr unsigned rows = width == 2048 ? 512 : 2048, stride = width / 32 * 34;
    constexpr unsigned height = width == 512 && n >= 4 ? 2 : 1, matrices = fused ? 2 : 1;
    return queue.parallel_for(sycl::nd_range<1>(tiles * rows / height * 32, 32),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned lane = it.get_local_id(0), idx = it.get_group(0);
        const unsigned start = idx / (rows / height) * n, row = idx % (rows / height) * height;
        float sums[matrices][height][n]{};
#pragma unroll 2
        for (unsigned j = 0; j < width; j += 128) {
#pragma unroll
            for (unsigned m = 0; m < matrices; ++m) {
#pragma unroll
                for (unsigned r = 0; r < height; ++r) {
                    const auto* p = (m ? up : data) + (row + r) * stride;
                    sycl::vec<int8_t, 4> codes;
                    sycl::half4 scales;
                    std::memcpy(&codes, p + j + 4 * lane, 4);
                    std::memcpy(&scales, p + width + j / 16, 8);
                    const auto w = codes.convert<float>() * scales.convert<float>();
#pragma unroll
                    for (unsigned k = 0; k < 4; ++k) {
#pragma unroll
                        for (unsigned t = 0; t < n; ++t)
                            sums[m][r][t] += w[k] * x[(start + t) * width + j + k * 32 + lane];
                    }
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < n; ++t) {
#pragma unroll
            for (unsigned r = 0; r < height; ++r) {
                const auto sg = it.get_sub_group();
                float v = sycl::reduce_over_group(sg, sums[0][r][t], sycl::plus<float>());
                if constexpr (fused) {
                    const float u = sycl::reduce_over_group(sg, sums[1][r][t], sycl::plus<float>());
                    v = (v / (1.0f + sycl::exp(-v))) * u;
                }
                if (!lane) y[(start + t) * rows + row + r] = v;
            }
        }
    });
}

template<unsigned width, bool fused = false>
sycl::event shared_q8(sycl::queue& q, const uint8_t* data, const float* x, float* y, size_t batch,
                      const uint8_t* up = nullptr) {
    auto submit = [&]<unsigned n>() { return shared_rows<width, n, fused>(q, data, up, x, y, batch / n); };
    if (batch == 1) return submit.template operator()<1>();
    if (batch == 2) return submit.template operator()<2>();
    if (batch == 3) return submit.template operator()<3>();
    if (batch == 4) return submit.template operator()<4>();
    if (batch == 5) return submit.template operator()<5>();
    if constexpr (!fused) {
        if (batch && batch % 8 == 0) return submit.template operator()<8>();
    }
    throw std::invalid_argument("Invalid shared SYCL Q8 batch");
}
} // namespace

sycl::event shared_swiglu_q8(sycl::queue& queue, const uint8_t* gate, const uint8_t* up,
                             const float* input, float* output, size_t batch) {
    return shared_q8<2048, true>(queue, gate, input, output, batch, up);
}

sycl::event shared_down_q8(sycl::queue& queue, const uint8_t* down, const float* input,
                           float* output, size_t batch) {
    return shared_q8<512>(queue, down, input, output, batch);
}

// Four adjacent down rows or one channel from each of the four up
// streams. A lane reads four signed bytes and four half scales.
void pack_q8_mixer(sycl::queue& queue, const DeviceBuffer<uint8_t>& input,
                   DeviceBuffer<uint8_t>& output, unsigned width) {
    const auto* src = input.data();
    auto* dst = output.data();
    auto submit = [&]<unsigned cols, unsigned rows>() {
        constexpr unsigned bytes = rows * (cols / 32 * 34);
        if (input.size() < bytes || output.size() != bytes || src == dst)
            throw std::invalid_argument("Invalid SYCL Q8 mixer storage");
        constexpr unsigned span = cols * 4;
        constexpr unsigned stride = cols / 32 * 34;
        constexpr unsigned step = cols == 256 ? 2048 : 1;
        return queue.parallel_for(sycl::range<1>(rows / 4 * cols), [=](sycl::id<1> id) {
            const unsigned j = id[0] % cols, tile = id[0] / cols;
            const unsigned row = tile * (step == 1 ? 4 : 1);
            auto* p = dst + tile * 4 * stride;
            uint32_t codes = 0;
            uint64_t scales = 0;
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
                const auto* block = src + (row + r * step) * stride + j / 32 * 34;
                codes |= uint32_t(block[2 + j % 32]) << (8 * r);
                if (j % 32 == 0) {
                    uint16_t scale;
                    std::memcpy(&scale, block, 2);
                    scales |= uint64_t(scale) << (16 * r);
                }
            }
            std::memcpy(p + 4 * j, &codes, 4);
            if (j % 32 == 0) std::memcpy(p + span + 8 * (j / 32), &scales, 8);
        });
    };
    if (width == 8192) submit.template operator()<8192, 260>().wait_and_throw();
    else if (width == 256) submit.template operator()<256, 8192>().wait_and_throw();
    else throw std::invalid_argument("Invalid SYCL Q8 mixer width");
}

namespace {

// Decode a weight once for all prompt columns. Each accumulator follows
// exactly the same channel order and lane reduction as a single input.
template<size_t N>
struct Dots {
    float sums[N] = {};
    void add(float weight, const float* x, size_t width, size_t i) {
#pragma unroll
        for (size_t t = 0; t < N; ++t) sums[t] += weight * x[t * width + i];
    }
};

// Each lane consumes eight values per Q6_K block in column order. Reuse
// the half scale and packed low/high bits across groups of 32 columns.
template<size_t N>
void q6_block(const uint8_t* p, const float* x, size_t width, size_t lane, Dots<N>& sum) {
    const float d = qwen4::half_at(p + 208);
    for (int half = 0; half < 2; ++half) {
        const int lo0 = p[half * 64 + lane];
        const int lo1 = p[half * 64 + 32 + lane];
        const int hi = p[128 + half * 32 + lane];
        // Each pair of signed scales covers one group of 32 columns.
        // Block stride is 210 bytes, so use unaligned word loads.
        const auto* scales = p + 192 + 8 * half;
        uint32_t first, second;
        std::memcpy(&first, scales, 4);
        std::memcpy(&second, scales + 4, 4);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int group = half * 4 + g;
            const int low = ((g % 2 ? lo1 : lo0) >> (4 * (g / 2))) & 15;
            const int high = (hi >> (2 * g)) & 3;
            const int s = int8_t((g < 2 ? first : second) >> (16 * (g % 2) + 8 * (lane / 16)));
            sum.add(d * s * ((low | (high << 4)) - 32), x, width, group * 32 + lane);
        }
    }
}

template<size_t N = 1>
Dots<N> q6_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    Dots<N> sum;
    for (size_t b = 0; b < width / 256; ++b)
        q6_block(data + b * 210, x + b * 256, width, lane, sum);
    return sum;
}

#ifdef SYCL_EXT_INTEL_GRF_SIZE
// Each subgroup verifies several tokens against four adjacent vocabulary
// rows. A 64 MiB chunk can end mid-tile. Back up the last read and store
// only its new rows so that no access crosses the allocation boundary.
template<unsigned columns>
sycl::event q6_rows(sycl::queue& queue, const uint8_t* data, const float* x, float* y, unsigned rows) {
    constexpr unsigned height = 4, width = 2048, blocks = width / 256, bytes = blocks * 210;
    auto kernel = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned lane = it.get_local_id(0), start = it.get_group(0) * height;
        const unsigned row = sycl::min(start, rows - height);
        Dots<columns> sum[height];
#pragma unroll 1
        for (unsigned b = 0; b < blocks; ++b) {
#pragma unroll
            for (unsigned r = 0; r < height; ++r)
                q6_block(data + (row + r) * bytes + b * 210, x + b * 256, width, lane, sum[r]);
        }
#pragma unroll
        for (unsigned r = 0; r < height; ++r) {
#pragma unroll
            for (unsigned t = 0; t < columns; ++t) {
                const float v = sycl::reduce_over_group(it.get_sub_group(), sum[r].sums[t], sycl::plus<float>());
                if (!lane && row + r >= start) y[t * rows + row + r] = v;
            }
        }
    };
    const sycl::nd_range<1> tasks((rows + height - 1) / height * 32, 32);
    if constexpr (columns >= 3) {
        namespace ex = sycl::ext::oneapi::experimental;
        return queue.parallel_for(tasks, ex::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
    } else {
        return queue.parallel_for(tasks, kernel);
    }
}
#endif

// XXS sign/scale words have only two-byte alignment. Two halfword
// loads avoid the cost of assembling four separate bytes on the B50.
uint32_t xxs_aux(const uint8_t* p) {
    uint16_t lo, hi;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 2, sizeof(hi));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Negation cannot carry into a neighbouring byte because all
// magnitudes are nonzero. Odd magnitudes keep their low bit.
template<bool odd = false>
uint32_t apply_sign_mask(uint32_t grid, uint32_t mask) {
    if constexpr (odd) return grid ^ (mask * 254u);
    return (grid ^ (mask * 255u)) + mask;
}

uint32_t signed_grid(uint32_t grid, uint32_t signs) {
    const uint32_t mask = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return apply_sign_mask(grid, mask);
}

uint32_t even_parity(uint32_t signs) {
    return signs | ((sycl::popcount(signs) & 1u) << 7);
}

// Each lane owns an eight-weight code. Read its scale, signs and grid
// indices once, then expand both packed words in channel order.
template<qwen4::Quant quant>
std::array<float, 8> iq_values(const uint8_t* p, unsigned lane) {
    using namespace qwen4::iq_lowbit;
    const unsigned group = lane / 4;
    const unsigned sub = lane % 4;
    std::array<float, 8> values;
    uint32_t lo, hi, signs = 0;
    float d, delta = 0;
    if constexpr (quant == qwen4::QUANT_IQ3_S) {
        const unsigned h = p[66 + group] >> (2 * sub);
        uint16_t codes;
        std::memcpy(&codes, p + 2 + 2 * lane, sizeof(codes));
        lo = h_iq3s_grid[(codes & 255) | ((h & 1) << 8)];
        hi = h_iq3s_grid[(codes >> 8) | ((h & 2) << 7)];
        signs = p[74 + lane];
        const unsigned sc = (p[106 + group / 2] >> (4 * (group % 2))) & 15;
        d = qwen4::half_at(p) * float(1 + 2 * sc);
    } else if constexpr (quant == qwen4::QUANT_IQ3_XXS) {
        const uint32_t aux = xxs_aux(p + 66 + group * 4);
        signs = even_parity((aux >> (7 * sub)) & 127);
        lo = qwen4::q4_iq3xxs_grid_at(p[2 + 2 * lane]);
        hi = qwen4::q4_iq3xxs_grid_at(p[3 + 2 * lane]);
        d = qwen4::half_at(p) * (0.5f + float(aux >> 28)) * 0.5f;
    } else {
        uint64_t grid;
        if constexpr (quant == qwen4::QUANT_IQ2_S) {
            const unsigned h = (p[66 + group] >> (2 * sub)) & 3;
            grid = h_iq2s_grid[p[2 + lane] | (h << 8)];
            signs = p[34 + lane];
            const unsigned sc = (p[74 + group] >> (4 * (sub / 2))) & 15;
            d = qwen4::half_at(p) * (0.5f + float(sc)) * 0.25f;
        } else if constexpr (quant == qwen4::QUANT_IQ2_XS) {
            const uint32_t code = u16_at(p + 2 + 2 * lane);
            grid = h_iq2xs_grid[code & 511];
            signs = even_parity(code >> 9);
            const unsigned sc = (p[66 + group] >> (4 * (sub / 2))) & 15;
            d = qwen4::half_at(p) * (0.5f + float(sc)) * 0.25f;
        } else if constexpr (quant == qwen4::QUANT_IQ2_XXS) {
            const auto* q = p + 2 + group * 8;
            const uint32_t aux = xxs_aux(q + 4);
            grid = h_iq2xxs_grid[q[sub]];
            signs = even_parity((aux >> (7 * sub)) & 127);
            d = qwen4::half_at(p) * (0.5f + float(aux >> 28)) * 0.25f;
        } else {
            static_assert(quant == qwen4::QUANT_IQ1_M);
            // IQ1_M stores the half scale in four high nibbles.
            const auto* sc = p + 48;
            const uint16_t bits = (sc[1] >> 4) | (sc[3] & 0xf0) |
                                  ((sc[5] & 0xf0) << 4) | ((sc[7] & 0xf0) << 8);
            const unsigned s = u16_at(sc + 2 * (group / 2));
            d = half_bits_to_float(bits) * float(1 + 2 * ((s >> (3 * ((lane / 2) % 4))) & 7));
            const unsigned h = p[32 + lane / 2] >> (4 * (lane % 2));
            grid = h_iq1s_grid[p[lane] | ((h & 7) << 8)];
            delta = (h & 8) ? -0.125f : 0.125f;
        }
        lo = uint32_t(grid);
        hi = uint32_t(grid >> 32);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t word = k ? hi : lo;
        if constexpr (quant != qwen4::QUANT_IQ1_M)
            word = signed_grid(word, signs >> (4 * k));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = float(int8_t(word >> (8 * j)));
            if constexpr (quant == qwen4::QUANT_IQ1_M) v += delta;
            values[4 * k + j] = d * v;
        }
    }
    return values;
}

// Four aligned loads per lane for IQ2_S, five for IQ3_S. Preserve the
// order of scale multiplication and expansion used by the GGUF projection.
template<qwen4::Quant quant, class Table>
std::array<std::array<float, 8>, 4> iq_s_quartet(const uint8_t* p, unsigned lane, const Table& table) {
    using namespace qwen4::iq_lowbit;
    static_assert([] {
        for (auto v : h_iq3s_grid)
            if ((v & 0x01010101u) != 0x01010101u) return false;
        return true;
    }());
    constexpr bool three = quant == qwen4::QUANT_IQ3_S;
    constexpr unsigned aux = three ? 384 : 256;
    uint64_t codes, scales;
    uint32_t signs = 0;
    uint16_t factors;
    const unsigned high = p[aux + lane];
    std::memcpy(&codes, p + 8 * lane, 8);
    if constexpr (three) std::memcpy(&signs, p + 256 + 4 * lane, 4);
    else signs = codes >> 32;
    std::memcpy(&factors, p + aux + 32 + 2 * (three ? lane / 4 : lane / 2), 2);
    std::memcpy(&scales, p + (block_bytes(quant) - 2) * 4, 8);
    std::array<std::array<float, 8>, 4> values;
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        const unsigned h = high >> (2 * r);
        const uint16_t code = codes >> ((three ? 16 : 8) * r);
        const unsigned sc = (factors >> (4 * r)) & 15;
        const float scale = half_bits_to_float(uint16_t(scales >> (16 * r)));
        uint32_t lo, hi;
        float d;
        if constexpr (three) {
            lo = table[(code & 255) | ((h & 1) << 8)];
            hi = table[(code >> 8) | ((h & 2) << 7)];
            d = scale * float(1 + 2 * sc);
        } else {
            const uint64_t grid = table[(code & 255) | ((h & 3) << 8)];
            lo = uint32_t(grid);
            hi = uint32_t(grid >> 32);
            d = scale * (0.5f + float(sc)) * 0.25f;
        }
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            const uint32_t mask = (signs >> (r + 4 * k)) & 0x01010101u;
            const uint32_t word = apply_sign_mask<three>(k ? hi : lo, mask);
            const auto v = sycl::bit_cast<sycl::vec<int8_t, 4>>(word).template convert<float>();
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) values[r][4 * k + j] = d * v[j];
        }
    }
    return values;
}

template<qwen4::Quant quant>
std::array<std::array<float, 8>, 2> iq_pair(const uint8_t* p, unsigned lane) {
    using namespace qwen4::iq_lowbit;
    constexpr bool two = quant == qwen4::QUANT_IQ2_XXS;
    constexpr bool xs = quant == qwen4::QUANT_IQ2_XS;
    constexpr unsigned off = two ? 64 : 128;
    const unsigned group = lane / 4, sub = lane % 4;
    uint32_t indices = 0, factors = 0, scales;
    constexpr unsigned bytes = two ? 2 : 4;
    std::memcpy(&indices, p + bytes * lane, bytes);
    if constexpr (xs) std::memcpy(&factors, p + off + 2 * group, 2);
    std::memcpy(&scales, p + off + (xs ? 16 : 64), 4);
    std::array<std::array<float, 8>, 2> out;
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        const unsigned code = indices >> ((two ? 8 : 16) * r);
        uint32_t mask, sc;
        if constexpr (xs) {
            mask = even_parity((code >> 9) & 127);
            sc = (factors >> (8 * r + 4 * (sub / 2))) & 15;
        } else {
            uint32_t aux;
            std::memcpy(&aux, p + off + 8 * group + 4 * r, 4);
            mask = even_parity((aux >> (7 * sub)) & 127);
            sc = aux >> 28;
        }
        uint32_t lo, hi;
        float d = half_bits_to_float(uint16_t(scales >> (16 * r))) * (0.5f + float(sc));
        if constexpr (quant == qwen4::QUANT_IQ3_XXS) {
            lo = qwen4::q4_iq3xxs_grid_at(uint8_t(code));
            hi = qwen4::q4_iq3xxs_grid_at(uint8_t(code >> 8));
            d *= 0.5f;
        } else {
            const auto grid = xs ? h_iq2xs_grid[code & 511] : h_iq2xxs_grid[code & 255];
            lo = uint32_t(grid);
            hi = uint32_t(grid >> 32);
            d *= 0.25f;
        }
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            const auto word = signed_grid(k ? hi : lo, mask >> (4 * k));
            const auto v = sycl::bit_cast<sycl::vec<int8_t, 4>>(word).template convert<float>();
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) out[r][4 * k + j] = d * v[j];
        }
    }
    return out;
}

template<qwen4::Quant quant>
struct IQGrid {
    auto operator[](unsigned index) const {
        if constexpr (quant == qwen4::QUANT_IQ3_S) return qwen4::iq_lowbit::h_iq3s_grid[index];
        else return qwen4::iq_lowbit::h_iq2s_grid[index];
    }
};

template<qwen4::Quant quant, class Table = IQGrid<quant>>
auto iq_tile(const uint8_t* p, unsigned lane, const Table& table = {}) {
    static_assert(iq_tile_rows(quant));
    if constexpr (iq_tile_rows(quant) == 2) return iq_pair<quant>(p, lane);
    else return iq_s_quartet<quant>(p, lane, table);
}

// Reuse each activation across adjacent rows in tiled IQ projections.
// Keep separate accumulators so neither the dot order nor the subgroup
// reduction changes. Single-row projections also use this helper.
template<qwen4::Quant quant, size_t Rows, bool interleaved = false, size_t N>
std::array<Dots<N>, Rows> iq_dot(const uint8_t* p, size_t stride,
                                 const std::array<const float*, N>& inputs,
                                 size_t width, unsigned lane) {
    constexpr int bytes = quant == qwen4::QUANT_IQ3_XXS ? 98 : qwen4::iq_lowbit::block_bytes(quant);
    std::array<Dots<N>, Rows> sums;
    static_assert(!interleaved || Rows == iq_tile_rows(quant));
#pragma unroll 1
    for (unsigned base = 0; base < width; base += 256, p += interleaved ? Rows * bytes : bytes) {
        std::array<std::array<float, 8>, Rows> weights;
        if constexpr (interleaved) weights = iq_tile<quant>(p, lane);
        else {
#pragma unroll
            for (size_t r = 0; r < Rows; ++r) weights[r] = iq_values<quant>(p + r * stride, lane);
        }
#pragma unroll
        for (size_t t = 0; t < N; ++t) {
            // The eight contiguous channels owned by this lane are shared
            // by every row. Individual routes can have unaligned inputs.
            const float* src = inputs[t] + base + lane * 8;
            sycl::float8 xs;
            if constexpr (Rows == 1 || (interleaved && Rows == 2)) {
#pragma unroll
                for (size_t j = 0; j < 8; ++j) xs[j] = src[j];
            } else if constexpr (interleaved) {
                std::memcpy(&xs, src, sizeof(xs));
            } else {
                // Tiled IQ inputs start on a float8 boundary. Blocks
                // contain 256 channels and each lane advances by eight.
                std::memcpy(&xs, std::assume_aligned<sizeof(xs)>(src), sizeof(xs));
            }
#pragma unroll
            for (size_t j = 0; j < 8; ++j) {
#pragma unroll
                for (size_t r = 0; r < Rows; ++r) sums[r].sums[t] += weights[r][j] * xs[j];
            }
        }
    }
    return sums;
}

// The signed six-bit factor times a grid value fits in twelve magnitude
// bits. Multiplying this integer by a binary16 scale is exact in FP32.
constexpr auto scaled_iq4 = [] {
    constexpr int grid[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                              1,   13,  25,  38,  53,  69,  89, 113};
    std::array<float, 64 * 16> table;
    for (int i = 0; i < 64 * 16; ++i) table[i] = (i / 16 - 32) * grid[i % 16];
    return table;
}();

// Each lane owns one channel in each of the eight 32-channel groups.
template<qwen4::Quant quant, bool packed = false, class Table = decltype(scaled_iq4)>
std::array<float, 8> k_values(const uint8_t* p, size_t lane, const Table& table = scaled_iq4) {
    std::array<float, 8> w;
    const float d = qwen4::half_at(p + (quant == qwen4::QUANT_Q6_K ? 208 : 0));
    if constexpr (quant == qwen4::QUANT_Q6_K) {
        // Each 128-channel half has four groups sharing the same high byte.
#pragma unroll
        for (size_t g = 0; g < 8; ++g) {
            const int lo = (p[(g / 4) * 64 + (g % 2) * 32 + lane] >> (4 * ((g / 2) % 2))) & 15;
            const int hi = (p[128 + (g / 4) * 32 + lane] >> (2 * (g % 4))) & 3;
            const int scale = int8_t(p[192 + 2 * g + lane / 16]);
            w[g] = d * scale * ((lo | (hi << 4)) - 32);
        }
    } else if constexpr (quant == qwen4::QUANT_IQ4_XS) {
        uint32_t first, second, codes;
        std::memcpy(&first, p, 4);
        std::memcpy(&second, p + 4, 4);
        if constexpr (packed) std::memcpy(&codes, p + 8 + 4 * lane, 4);
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            unsigned s;
            if constexpr (packed) {
                if (g == 2) s = (first >> 28) | ((second >> 30) << 4);
                else if (g < 2) s = (first >> (16 + 6 * g)) & 63;
                else s = (second >> (6 * (g - 3))) & 63;
            } else s = iq4_factor(first, second, g);
            const unsigned v = packed ? (codes >> (4 * g)) & 15
                                      : (p[8 + 16 * g + lane % 16] >> (4 * (lane / 16))) & 15;
            w[g] = d * table[s * 16 + v];
        }
    } else if constexpr (packed) {
        constexpr bool q5 = quant == qwen4::QUANT_Q5_K;
        static_assert(q5 || quant == qwen4::QUANT_Q4_K);
        const float m = qwen4::half_at(p + 2);
        uint32_t scales[3], lo;
        std::memcpy(scales, p + 4, sizeof(scales));
        std::memcpy(&lo, p + 16 + 4 * lane, 4);
        const unsigned hi = q5 ? p[144 + lane] : 0;
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const int a = g < 5 ? (scales[0] >> (6 * g)) & 63 : (scales[2] >> (6 * (g - 5))) & 63;
            const int z = g < 5 ? (scales[1] >> (6 * g)) & 63 :
                          g < 7 ? (scales[2] >> (18 + 6 * (g - 5))) & 63 :
                          (scales[0] >> 30) | ((scales[1] >> 30) << 2) | ((scales[2] >> 30) << 4);
            int q;
            if constexpr (q5) {
                // Only code 6 crosses from the 32-bit word into the high byte.
                q = g < 6 ? (lo >> (5 * g)) & 31 : g == 6 ? (lo >> 30) | ((hi & 7) << 2) : hi >> 3;
            } else q = (lo >> (4 * g)) & 15;
            w[g] = d * a * q - m * z;
        }
    } else {
        constexpr bool q5 = quant == qwen4::QUANT_Q5_K;
        static_assert(q5 || quant == qwen4::QUANT_Q4_K);
        const float m = qwen4::half_at(p + 2);
        uint32_t scales[3];
        std::memcpy(scales, p + 4, sizeof(scales));
        const auto* low = p + (q5 ? 48 : 16);
        const int high = q5 ? p[16 + lane] : 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            // Q4_K and Q5_K share the same six-bit scales and minima.
            const int shift = 8 * (g % 4);
            const int a0 = (scales[0] >> shift) & 255;
            const int z0 = (scales[1] >> shift) & 255;
            const int az = (scales[2] >> shift) & 255;
            const int a = g < 4 ? a0 & 63 : (az & 15) | ((a0 >> 6) << 4);
            const int z = g < 4 ? z0 & 63 : (az >> 4) | ((z0 >> 6) << 4);
            int q = (low[(g / 2) * 32 + lane] >> (4 * (g % 2))) & 15;
            if constexpr (q5) q |= ((high >> g) & 1) << 4;
            w[g] = d * a * q - m * z;
        }
    }
    return w;
}

template<size_t N = 1, bool packed = false>
Dots<N> iq4_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    Dots<N> sum;
    for (size_t base = 0; base < width; base += 256) {
        const auto w = k_values<qwen4::QUANT_IQ4_XS, packed>(data + (base / 256) * 136, lane);
#pragma unroll
        for (int g = 0; g < 8; ++g) sum.add(w[g], x, width, base + g * 32 + lane);
    }
    return sum;
}

template<qwen4::Quant quant, size_t lanes = 32, size_t N = 1, bool packed = false>
Dots<N> block_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr bool q5 = quant == qwen4::QUANT_Q5_K;
    static_assert(q8 || ((q5 || quant == qwen4::QUANT_Q4_K) && lanes == 32));
    constexpr size_t block = q8 ? 32 : 256;
    constexpr size_t bytes = q8 ? 34 : (q5 ? 176 : 144);
    Dots<N> sum;
#pragma unroll 4
    for (size_t b = lane / 32; b < width / block; b += lanes / 32) {
        const auto* p = data + b * bytes;
        if constexpr (q8) {
            const float d = qwen4::half_at(p);
            sum.add(d * static_cast<int8_t>(p[2 + lane % 32]), x, width, b * block + lane % 32);
        } else {
            const auto w = k_values<quant, packed>(p, lane);
#pragma unroll
            for (int g = 0; g < 8; ++g) sum.add(w[g], x, width, b * block + g * 32 + lane);
        }
    }
    return sum;
}

#ifdef SYCL_EXT_INTEL_GRF_SIZE
// Stage the 4 KiB scale grid once for 16 subgroups. A single input uses
// two rows with more unrolling. With two or three inputs reuse each load
// across four rows and request the large register file.
template<unsigned N>
sycl::event local_iq4(sycl::queue& q, const uint8_t* data, const float* inputs, float* y,
                      unsigned width, unsigned rows, unsigned stride) {
    constexpr unsigned lanes = 512;
    constexpr unsigned height = N == 1 ? 2 : 4;
    constexpr unsigned unroll = N == 1 ? 4 : 1;
    const sycl::nd_range<1> range(rows / height * 32, lanes);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> table(scaled_iq4.size(), h);
        auto kernel = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const unsigned lane = it.get_local_id(0) % 32;
            const unsigned row = it.get_global_id(0) / 32 * height;
#pragma unroll
            for (unsigned i = it.get_local_id(0); i < scaled_iq4.size(); i += lanes) table[i] = scaled_iq4[i];
            sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
            Dots<N> sums[height];
#pragma unroll unroll
            for (unsigned b = 0; b < width / 256; ++b) {
                std::array<float, 8> weights[height];
#pragma unroll
                for (unsigned r = 0; r < height; ++r)
                    weights[r] = k_values<qwen4::QUANT_IQ4_XS, true>(data + (row + r) * stride + b * 136, lane, table);
#pragma unroll
                for (unsigned g = 0; g < 8; ++g) {
#pragma unroll
                    for (unsigned t = 0; t < N; ++t) {
                        float x = inputs[t * width + b * 256 + g * 32 + lane];
#pragma unroll
                        for (unsigned r = 0; r < height; ++r) sums[r].sums[t] += weights[r][g] * x;
                    }
                }
            }
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                sycl::vec<float, height> values;
#pragma unroll
                for (unsigned r = 0; r < height; ++r)
                    values[r] = sycl::reduce_over_group(it.get_sub_group(), sums[r].sums[t], sycl::plus<float>());
                if (!lane) std::memcpy(y + t * rows + row, &values, height * sizeof(float));
            }
        };
        if constexpr (N == 1) h.parallel_for(range, kernel);
        else {
            namespace ex = sycl::ext::oneapi::experimental;
            h.parallel_for(range, ex::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
        }
    });
}
#endif

#ifdef SYCL_EXT_INTEL_GRF_SIZE
// Four adjacent rows share each activation. A short tail or verification
// uses up to 20 FP32 accumulators per lane, a full tile uses 32.
template<qwen4::Quant quant, bool packed = false, size_t columns = 8>
sycl::event k_prompt(sycl::queue& queue, const uint8_t* data, const float* inputs, float* y,
                     size_t width, size_t rows, size_t stride, size_t tokens) {
    namespace ex = sycl::ext::oneapi::experimental;
    constexpr size_t height = 4;
    constexpr size_t bytes = quant == qwen4::QUANT_Q4_K ? 144 : quant == qwen4::QUANT_Q5_K ? 176 :
                             quant == qwen4::QUANT_Q6_K ? 210 : 136;
    return queue.parallel_for(sycl::nd_range<2>({tokens / columns, rows / height * 32}, {1, 32}),
                              ex::properties{sycl::ext::intel::experimental::grf_size<256>},
                              [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t row = it.get_group(1) * height, lane = it.get_local_id(1), start = it.get_group(0) * columns;
        Dots<columns> acc[height];
        for (size_t base = 0; base < width; base += 256) {
            std::array<std::array<float, 8>, height> w;
#pragma unroll
            for (size_t r = 0; r < height; ++r)
                w[r] = k_values<quant, packed>(data + (row + r) * stride + (base / 256) * bytes, lane);
#pragma unroll
            for (size_t g = 0; g < 8; ++g) {
#pragma unroll
                for (size_t t = 0; t < columns; ++t) {
                    const float x = inputs[(start + t) * width + base + g * 32 + lane];
#pragma unroll
                    for (size_t r = 0; r < height; ++r) acc[r].sums[t] += w[r][g] * x;
                }
            }
        }
#pragma unroll
        for (size_t t = 0; t < columns; ++t) {
            sycl::float4 values;
#pragma unroll
            for (size_t r = 0; r < height; ++r)
                values[r] = sycl::reduce_over_group(it.get_sub_group(), acc[r].sums[t], sycl::plus<float>());
            if (!lane) {
                auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                    sycl::access::decorated::no>(y + (start + t) * rows + row);
                values.store(0, dst);
            }
        }
    });
}
#endif

template<unsigned width>
std::array<float, 4> mixer_values(const uint8_t* p, unsigned j) {
    uint64_t scales;
    uint32_t codes;
    std::memcpy(&scales, p + 4 * width + 8 * (j / 32), 8);
    std::memcpy(&codes, p + 4 * j, 4);
    const auto v = sycl::bit_cast<sycl::vec<int8_t, 4>>(codes).convert<float>();
    const auto d = sycl::bit_cast<sycl::vec<sycl::half, 4>>(scales).convert<float>();
    return {d[0] * v[0], d[1] * v[1], d[2] * v[2], d[3] * v[3]};
}

// Each of the eight subgroups publishes one partial per row and input.
// Keep the FP32 work-group reduction tree (distances 4, 2, 1) with just
// one barrier for all dots. Only lanes [0, height * N) return a result.
template<size_t N, int dimensions, size_t height>
float reduce_wide(sycl::nd_item<dimensions> it, unsigned lane, const Dots<N> (&acc)[height],
                  sycl::local_accessor<float, 1> partials) {
    constexpr unsigned groups = 8;
    const auto sg = it.get_sub_group();
#pragma unroll
    for (unsigned r = 0; r < height; ++r) {
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            const float v = sycl::reduce_over_group(sg, acc[r].sums[t], sycl::plus<float>());
            if (sg.leader()) partials[(r * N + t) * groups + lane / 32] = v;
        }
    }
    sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
    if (lane >= height * N) return 0.0f;
    const unsigned i = lane * groups;
    const float a = partials[i] + partials[i + 4];
    const float b = partials[i + 1] + partials[i + 5];
    const float c = partials[i + 2] + partials[i + 6];
    const float d = partials[i + 3] + partials[i + 7];
    return (a + c) + (b + d);
}

// A small batch fills a single tile of the interleaved Q8_0 down
// projection. Fixed geometry keeps all weight offsets in 32 bits.
template<size_t N>
void mixer_down(sycl::queue& queue, const uint8_t* down, const float* x,
                float* active, float* factors) {
    constexpr unsigned channels = 8192, rows = 260, lanes = 256, groups = 8;
    constexpr unsigned stride = channels / 32 * 34;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(4 * N * groups, h);
        h.parallel_for(sycl::nd_range<1>(rows / 4 * lanes, lanes),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const unsigned block = it.get_group(0), lane = it.get_local_id(0);
            const auto* w = down + block * (4 * stride);
            Dots<N> acc[4];
#pragma unroll 8
            for (unsigned j = lane; j < channels; j += lanes) {
                const auto weights = mixer_values<channels>(w, j);
#pragma unroll
                for (unsigned t = 0; t < N; ++t) {
                    const float v = x[t * channels + j];
#pragma unroll
                    for (unsigned r = 0; r < 4; ++r) acc[r].sums[t] += weights[r] * v;
                }
            }
            const float dot = reduce_wide(it, lane, acc, partials);
            if (lane < 4 * N) {
                const unsigned row = block * 4 + lane / N, token = lane % N;
                const float v = dot * 0.25f;
                const float s = 1.0f / (1.0f + sycl::exp(-v));
                if (row < 256) active[token * 256 + row] = v * s;
                else factors[token * 4 + row - 256] = 2.0f * s;
            }
        });
    });
}

// All streams at one channel share a subgroup. The first N lanes
// each fold one token, in the same order as the general mixer loop.
template<unsigned N>
void mixer_up(sycl::queue& queue, const uint8_t* up, const float* active,
              const float* input, float* hidden) {
    constexpr unsigned width = 2048, rank = 256, stride = rank / 32 * 34;
    queue.parallel_for(sycl::nd_range<1>(width * 32, 32),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned col = it.get_group(0), lane = it.get_local_id(0);
        const auto* weights = up + col * (4 * stride);
        Dots<N> sums[4];
        constexpr unsigned steps = N <= 3 ? 4 : 1;
#pragma unroll steps
        for (unsigned j = lane; j < rank; j += 32) {
            const auto v = mixer_values<rank>(weights, j);
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                const float x = active[t * rank + j];
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) sums[r].sums[t] += v[r] * x;
            }
        }
        float gates[4]{};
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                const float dot = sycl::reduce_over_group(it.get_sub_group(), sums[r].sums[t], sycl::plus<float>());
                if (lane == t) gates[r] = dot;
            }
        }
        if (lane < N) {
            float sum = 0;
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
                const float gate = 1.0f / (1.0f + sycl::exp(-gates[r]));
                sum = sycl::fma(input[(lane * 4 + r) * width + col], gate, sum);
            }
            hidden[lane * width + col] = sum * 0.25f;
        }
    });
}

enum class Wide { dense, mixer, router, control };

// Wide mixers, expert routers and recurrent controls split each dot
// across 256 lanes. Reuse each activation across adjacent rows without
// changing channel order or the BMG G21 single-token reduction tree.
template<qwen4::Quant quant, size_t N, Wide mode = Wide::dense>
sycl::event wide_prompt(sycl::queue& queue, const uint8_t* data, const float* inputs, float* y,
                        size_t columns, size_t count, size_t bytes, size_t tiles,
                        const uint8_t* shared = nullptr, float* shared_score = nullptr) {
    constexpr bool router = mode == Wide::router, control = mode == Wide::control;
    constexpr size_t height = (router && N > 1) || control ? 2 : 4, lanes = 256;
    const size_t width = router || control ? 2048 : columns, rows = router ? 256 : count;
    const size_t stride = router || control ? 4096 : bytes;
    const sycl::nd_range<2> range({tiles, (rows / height + router) * lanes}, {1, lanes});
    constexpr size_t groups = lanes / 32;
    return queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> partials(height * N * groups, cgh);
        cgh.parallel_for(range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = it.get_group(1) * height, start = it.get_group(0) * N, lane = it.get_local_id(1);
            if constexpr (router) {
                if (row == rows) {
                    Dots<N> sum[1];
#pragma unroll 4
                    for (unsigned j = lane; j < 2048; j += lanes)
                        sum[0].add(qwen4::unpack<qwen4::QUANT_F32>(shared, j), inputs, 2048, j);
                    const float dot = reduce_wide(it, lane, sum, partials);
                    if (lane < N) shared_score[lane] = dot;
                    return;
                }
            }
            Dots<N> acc[height];
            constexpr unsigned steps = router && N == 1 ? 8 : height == 2 ? 4 : 2;
#pragma unroll steps
            for (size_t j = lane; j < width; j += lanes) {
                std::array<float, height> w;
                if constexpr (mode == Wide::mixer) w = mixer_values<8192>(data + row * stride, j);
                else {
#pragma unroll
                    for (size_t r = 0; r < height; ++r)
                        w[r] = qwen4::unpack<quant>(data + (row + r) * stride, int(j));
                }
#pragma unroll
                for (size_t t = 0; t < N; ++t) {
                    const float x = inputs[(start + t) * width + j];
#pragma unroll
                    for (size_t r = 0; r < height; ++r) acc[r].sums[t] += w[r] * x;
                }
            }
            const float dot = reduce_wide(it, lane, acc, partials);
            if (lane < height * N) y[(start + lane % N) * rows + row + lane / N] = dot;
        });
    });
}

// Adjacent dense rows share the input channels. Each lane keeps
// the same channel order and subgroup reduction as the single-row path.
template<qwen4::Quant quant, bool packed, unsigned height>
void dense_tile(sycl::sub_group group, unsigned lane, unsigned row, const uint8_t* data,
                const float* x, float* y, size_t width, size_t stride) {
    constexpr size_t bytes = quant == qwen4::QUANT_Q4_K ? 144 : quant == qwen4::QUANT_Q5_K ? 176 : 136;
    float sums[height] = {};
    constexpr unsigned blocks_per_step = quant == qwen4::QUANT_IQ4_XS && packed ? 4 : 1;
#pragma unroll blocks_per_step
    for (unsigned b = 0; b < width / 256; ++b) {
        float xs[8];
#pragma unroll
        for (size_t j = 0; j < 8; ++j) xs[j] = x[b * 256 + j * 32 + lane];
#pragma unroll
        for (size_t r = 0; r < height; ++r) {
            const auto offset = static_cast<uint32_t>((row + r) * stride + b * bytes);
            const auto w = k_values<quant, packed>(data + offset, lane);
#pragma unroll
            for (size_t j = 0; j < 8; ++j) sums[r] += w[j] * xs[j];
        }
    }
#pragma unroll
    for (size_t r = 0; r < height; ++r) {
        const float v = sycl::reduce_over_group(group, sums[r], sycl::plus<float>());
        if (!lane) y[row + r] = v;
    }
}

template<qwen4::Quant quant, bool packed = false>
sycl::event dense_rows(sycl::queue& queue, const uint8_t* data, const float* x, float* y,
                       size_t width, size_t rows, size_t stride) {
    constexpr size_t height = quant == qwen4::QUANT_IQ4_XS && !packed ? 4 : 2;
    return queue.parallel_for(sycl::nd_range<1>(rows / height * 32, 32),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned lane = it.get_local_id(0), row = it.get_group(0) * height;
        dense_tile<quant, packed, height>(it.get_sub_group(), lane, row, data, x, y, width, stride);
    });
}

enum class MixStage { none, down, up };

// The wide mixer uses eight subgroups per dot product. Share each
// activation across four outputs without changing that reduction tree.
// Narrow mixers and shared experts use one subgroup for a pair of rows.
template<unsigned width, unsigned lanes, unsigned height, MixStage stage = MixStage::none, bool packed = false>
sycl::event q8_rows(sycl::queue& queue, const uint8_t* data, const float* x, float* y, size_t rows,
                    float* factors = nullptr, const float* residual = nullptr) {
    // The up projection owns the same channel in all four streams.
    constexpr unsigned step = stage == MixStage::up || (packed && width == 256) ? 2048 : 1;
    constexpr unsigned stride = width / 32 * 34;
    return queue.parallel_for(sycl::nd_range<1>(rows / height * lanes, lanes),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned lane = it.get_local_id(0), row = it.get_group(0) * (step == 1 ? height : 1);
        float sums[height] = {};
        constexpr unsigned steps = packed && width == 256 ? 4 : 8;
#pragma unroll steps
        for (unsigned j = lane; j < width; j += lanes) {
            const float v = x[j];
            if constexpr (packed) {
                static_assert(height == 4 && (width == 256 || width == 8192));
                const auto w = mixer_values<width>(data + it.get_group(0) * (4 * stride), j);
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) sums[r] += w[r] * v;
            } else {
#pragma unroll
                for (unsigned r = 0; r < height; ++r)
                    sums[r] += qwen4::unpack<qwen4::QUANT_Q8_0>(data + (row + r * step) * stride, j) * v;
            }
        }
        float hidden = 0;
#pragma unroll
        for (unsigned r = 0; r < height; ++r) {
            float dot;
            if constexpr (lanes == 32)
                dot = sycl::reduce_over_group(it.get_sub_group(), sums[r], sycl::plus<float>());
            else
                dot = sycl::reduce_over_group(it.get_group(), sums[r], sycl::plus<float>());
            if (!lane) {
                if constexpr (stage == MixStage::down) {
                    const float v = dot * 0.25f;
                    const float s = 1.0f / (1.0f + sycl::exp(-v));
                    if (row < 256) y[row + r] = v * s;
                    else factors[r] = 2.0f * s;
                } else if constexpr (stage == MixStage::up) {
                    hidden += residual[row + r * step] * (1.0f / (1.0f + sycl::exp(-dot)));
                } else {
                    y[row + r * step] = dot;
                }
            }
        }
        if constexpr (stage == MixStage::up) {
            if (!lane) y[row] = hidden * 0.25f;
        }
    });
}

// The common single-token projections have fixed channel counts. Keep
// their packed GGUF rows and the lane order used by the general kernels.
template<qwen4::Quant quant, size_t width, size_t lanes>
sycl::event fixed_dot(sycl::queue& queue, const uint8_t* data, const float* x, float* y, size_t rows) {
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr bool q6 = quant == qwen4::QUANT_Q6_K;
    static_assert(q8 || q6 || quant == qwen4::QUANT_F32 || quant == qwen4::QUANT_BF16);
    constexpr size_t stride = q8 ? width / 32 * 34 : q6 ? width / 256 * 210 :
                              width * (quant == qwen4::QUANT_F32 ? 4 : 2);
    return queue.parallel_for(sycl::nd_range<1>(rows * lanes, lanes),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t row = it.get_group(0);
        const unsigned lane = it.get_local_id(0);
        const auto* p = data + row * stride;
        float sum = 0;
        if constexpr (q6) {
            sum = q6_dot(p, x, width, lane).sums[0];
        } else {
#pragma unroll 8
            for (unsigned j = lane; j < width; j += lanes)
                sum += qwen4::unpack<quant>(p, int(j)) * x[j];
        }
        if constexpr (lanes == 32)
            sum = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
        else
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (!lane) y[row] = sum;
    });
}

// The first work-group dimension covers independent column tiles in a prompt chunk.
template<qwen4::Quant quant, size_t n, bool mixer_up = false, bool packed = false>
bool dense_prompt(sycl::queue& queue, const uint8_t* data, const float* inputs, float* y,
                  size_t input_width, size_t rows, size_t row_bytes, size_t tiles, sycl::event& done) {
    // The rank-256 Q8_0 mixer has exactly eight 34-byte blocks per row.
    static_assert(!mixer_up || quant == qwen4::QUANT_Q8_0);
    const size_t width = mixer_up ? 256 : input_width;
    const size_t stride = mixer_up ? 8 * 34 : row_bytes;
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr bool control = quant == qwen4::QUANT_F32 || quant == qwen4::QUANT_BF16;
    if constexpr (q8 || control) {
        const bool wide = q8 ? width >= 4096 && rows <= 512 : width >= 2048 && rows <= 256;
        if (wide && queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256) {
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            if constexpr (n <= 8) {
                namespace ex = sycl::ext::oneapi::experimental;
                if (rows % 4 == 0 &&
                    queue.get_device().ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21)) {
                    done = wide_prompt<quant, n>(queue, data, inputs, y, width, rows, stride, tiles);
                    return true;
                }
            }
#endif
            done = queue.parallel_for(sycl::nd_range<2>({tiles, rows * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
                const size_t row = it.get_group(1), lane = it.get_local_id(1), start = it.get_group(0) * n;
                const auto* p = data + row * stride;
                Dots<n> acc;
                if constexpr (q8) acc = block_dot<quant, 256, n>(p, inputs + start * width, width, lane);
                else for (size_t j = lane; j < width; j += 256)
                    acc.add(qwen4::unpack<quant>(p, int(j)), inputs + start * width, width, j);
#pragma unroll
                for (size_t t = 0; t < n; ++t) {
                    float v = sycl::reduce_over_group(it.get_group(), acc.sums[t], sycl::plus<float>());
                    if (!lane) y[(start + t) * rows + row] = v;
                }
            });
            return true;
        }
        // Reuse a column load across four adjacent output rows.
        // Odd shapes use the generic per-slot kernel below.
        constexpr size_t height = 4;
        if (rows % height) return false;
        const sycl::nd_range<2> range({tiles, rows / height * 32}, {1, 32});
        auto kernel = [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            constexpr bool interleaved = mixer_up && packed;
            const size_t row = it.get_group(1) * (interleaved ? 1 : height);
            const size_t lane = it.get_local_id(1), start = it.get_group(0) * n;
            Dots<n> acc[height];
            for (size_t j = lane; j < width; j += 32) {
                std::array<float, height> w;
                if constexpr (interleaved) w = mixer_values<256>(data + row * 4 * stride, j);
                else {
#pragma unroll
                    for (size_t r = 0; r < height; ++r)
                        w[r] = qwen4::unpack<quant>(data + (row + r) * stride, int(j));
                }
#pragma unroll
                for (size_t t = 0; t < n; ++t) {
                    const float x = inputs[(start + t) * width + j];
#pragma unroll
                    for (size_t r = 0; r < height; ++r) acc[r].sums[t] += w[r] * x;
                }
            }
#pragma unroll
            for (size_t r = 0; r < height; ++r) {
#pragma unroll
                for (size_t t = 0; t < n; ++t) {
                    float v = sycl::reduce_over_group(it.get_sub_group(), acc[r].sums[t], sycl::plus<float>());
                    if (!lane) y[(start + t) * rows + row + r * (interleaved ? 2048 : 1)] = v;
                }
            }
        };
#ifdef SYCL_EXT_INTEL_GRF_SIZE
        if constexpr (q8 && n == 16) {
            namespace ex = sycl::ext::oneapi::experimental;
            done = queue.parallel_for(range, ex::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
        } else
#endif
        {
            done = queue.parallel_for(range, kernel);
        }
        return true;
    }
    if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                  quant == qwen4::QUANT_Q6_K || quant == qwen4::QUANT_IQ4_XS) {
        done = queue.parallel_for(sycl::nd_range<2>({tiles, rows * 32}, {1, 32}),
                                  [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = it.get_group(1), lane = it.get_local_id(1), start = it.get_group(0) * n;
            const auto* p = data + row * stride;
            Dots<n> acc;
            if constexpr (quant == qwen4::QUANT_Q6_K) acc = q6_dot<n>(p, inputs + start * width, width, lane);
            else if constexpr (quant == qwen4::QUANT_IQ4_XS)
                acc = iq4_dot<n, packed>(p, inputs + start * width, width, lane);
            else acc = block_dot<quant, 32, n, packed>(p, inputs + start * width, width, lane);
#pragma unroll
            for (size_t t = 0; t < n; ++t) {
                float v = sycl::reduce_over_group(it.get_sub_group(), acc.sums[t], sycl::plus<float>());
                if (!lane) y[(start + t) * rows + row] = v;
            }
        });
        return true;
    }
    return false;
}

} // namespace

void vocabulary_peaks(sycl::queue& queue, const float* logits, size_t pitch, size_t tokens,
                      size_t first, size_t rows, qwen4::Weights::TargetTiles::Winner* peaks,
                      bool alternatives) {
    constexpr size_t lanes = 128, tile = vocabulary_tile;
    const size_t groups = (rows + tile - 1) / tile;
    const sycl::nd_range<2> tasks({tokens, groups * lanes}, {1, lanes});
    auto reduce = [&]<bool second>() {
        queue.parallel_for(tasks, [=](sycl::nd_item<2> it) {
            const size_t token = it.get_group(0), group = it.get_group(1), lane = it.get_local_id(1);
            const float inf = std::numeric_limits<float>::infinity();
            float score = -inf, next = -inf;
            int id = INT32_MAX;
            for (size_t j = group * tile + lane; j < rows && j < (group + 1) * tile; j += lanes) {
                // A non-finite value must reach the host even when it would lose.
                const float v = logits[token * pitch + j];
                const float value = sycl::isfinite(v) ? v : inf;
                if (value > score) {
                    if constexpr (second) next = score;
                    score = value;
                    id = int(first + j);
                } else if constexpr (second) {
                    next = sycl::max(next, value);
                }
            }
            const float peak = sycl::reduce_over_group(it.get_group(), score, sycl::maximum<float>());
            const int winner = sycl::reduce_over_group(it.get_group(), score == peak ? id : INT32_MAX,
                                                       sycl::minimum<int>());
            if (!lane) peaks[group * tokens + token] = {peak, winner};
            if constexpr (second) {
                // Remove only the winning ID. An equal score is still an alternative.
                const float other = sycl::reduce_over_group(it.get_group(), id == winner ? next : score,
                                                            sycl::maximum<float>());
                if (!lane) peaks[(groups + group) * tokens + token] = {other, -1};
            }
        });
    };
    if (alternatives) reduce.template operator()<true>();
    else reduce.template operator()<false>();
}

std::vector<int> select_draft_pages(std::span<const int> recent, size_t prefix,
                                    size_t rows, size_t chunk,
                                    const qwen4::Weights::TargetTiles& previous) {
    std::vector<int> pages;
    if (chunk < draft_page || prefix > chunk || prefix % draft_page) return pages;
    constexpr size_t candidates = 64;
    pages.reserve(recent.size() + candidates);
    auto include = [&](int id) {
        if (id < 0 || size_t(id) < prefix || size_t(id) >= rows) return;
        // A 64 MiB cache entry ends partway through a draft page.
        // Align to its own start and skip incomplete pages at either end.
        const size_t start = size_t(id) / chunk * chunk;
        const size_t row = start + (id - start) / draft_page * draft_page;
        if (row + draft_page <= std::min(rows, start + chunk)) pages.push_back(int(row));
    };
    for (int id : recent) include(id);
    // Another tile may have contained a strong alternative. Reuse its
    // winner without a second vocabulary projection. Ignore rows after
    // rejection, including high scores on an uncommitted continuation.
    if (previous.last < previous.rows) {
        std::vector<qwen4::Weights::TargetTiles::Winner> peaks;
        peaks.reserve(previous.best.size() / previous.rows);
        for (size_t i = previous.last; i < previous.best.size(); i += previous.rows) {
            const auto peak = previous.best[i];
            if (peak.id >= 0 && size_t(peak.id) >= prefix && size_t(peak.id) < rows)
                peaks.push_back(peak);
        }
        const auto end = peaks.begin() + std::min(candidates, peaks.size());
        std::partial_sort(peaks.begin(), end, peaks.end(), [](const auto& a, const auto& b) {
            return a.score == b.score ? a.id < b.id : a.score > b.score;
        });
        for (auto it = peaks.begin(); it != end; ++it) include(it->id);
    }
    // A script or topic may concentrate tokens far outside the prefix.
    // Cover one contiguous 16K range if it accounts for at least 30%
    // of the recent history. Count repetitions and break ties by ID.
    if (recent.size() >= 4) {
        constexpr size_t window = 16384;
        std::vector<int> high;
        high.reserve(recent.size());
        for (int id : recent)
            if (id >= 0 && size_t(id) >= prefix && size_t(id) < rows) high.push_back(id);
        const size_t threshold = (3 * recent.size() + 9) / 10;
        if (high.size() >= threshold) {
            std::sort(high.begin(), high.end());
            size_t best = 0, start = 0, right = 0;
            for (size_t left = 0; left < high.size(); ++left) {
                while (right < high.size() && size_t(high[right] - high[left]) < window) ++right;
                if (right - left > best) {
                    best = right - left;
                    start = size_t(high[left]);
                }
            }
            if (best >= threshold) {
                const size_t end = std::min(rows, start + window);
                for (size_t row = start; row < end; row += draft_page) include(int(row));
            }
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    if (pages.size() > max_draft_pages) pages.resize(max_draft_pages);
    return pages;
}

sycl::event project_compact_router(sycl::queue& queue, const uint8_t* weights, const uint8_t* gate,
                                   const float* input, float* scores, float* gate_score, size_t batch) {
    auto submit = [&]<size_t n>() {
        return wide_prompt<qwen4::QUANT_BF16, n, Wide::router>(
            queue, weights, input, scores, 2048, 256, 4096, 1, gate, gate_score);
    };
    if (batch == 1) return submit.template operator()<1>();
    if (batch == 2) return submit.template operator()<2>();
    if (batch == 3) return submit.template operator()<3>();
    if (batch == 4) return submit.template operator()<4>();
    if (batch == 5) return submit.template operator()<5>();
    throw std::invalid_argument("Invalid SYCL router batch");
}

// Four rows occupy 6,720 bytes for the vocabulary and 13,440 for a
// block output. Each 256-channel block contributes six planes of
// 32 words, 16 words of signed factors and four FP16 scales.
template<unsigned blocks>
void pack_q6_blocks(sycl::queue& queue, DeviceBuffer<uint8_t>& weights) {
    constexpr unsigned size = blocks * 210, tile_bytes = size * 4;
    if (weights.size() % size) throw std::invalid_argument("Invalid Q6_K output stride");
    auto* data = weights.data();
    const unsigned tiles = weights.size() / tile_bytes;
    if (!tiles) return;
    queue.parallel_for(sycl::nd_range<1>(tiles * blocks * 32, blocks * 32),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned block = item.get_local_id(0) / 32, lane = item.get_local_id(0) % 32;
        auto* tile = data + item.get_group(0) * tile_bytes;
        uint32_t codes[6]{}, scales = 0;
        uint64_t halves = 0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            const auto* p = tile + r * size + block * 210;
#pragma unroll
            for (unsigned k = 0; k < 6; ++k) {
                // Flip the sign bit of each unsigned six-bit code.
                const uint32_t byte = p[k * 32 + lane] ^ (k >= 4 ? 0xaa : 0);
                codes[k] |= byte << (r * 8);
            }
            if (lane < 16)
                scales |= unsigned(p[192 + lane % 8 * 2 + lane / 8]) << (8 * r);
            if (!lane) {
                uint16_t scale;
                std::memcpy(&scale, p + 208, 2);
                halves |= uint64_t(scale) << (16 * r);
            }
        }
        // Every old field is now private to one lane. Reuse the tile in place.
        sycl::group_barrier(item.get_group());
#pragma unroll
        for (unsigned k = 0; k < 6; ++k)
            std::memcpy(tile + block * 768 + (k * 32 + lane) * 4, &codes[k], 4);
        if (lane < 16) std::memcpy(tile + blocks * 768 + block * 64 + lane * 4, &scales, 4);
        if (!lane) std::memcpy(tile + blocks * 832 + block * 8, &halves, 8);
    }).wait_and_throw();
}

void pack_q6_tiles(sycl::queue& queue, DeviceBuffer<uint8_t>& weights, unsigned width) {
    if (width == 2048) return pack_q6_blocks<8>(queue, weights);
    if (width == 4096 && weights.size() == 2048 * 16 * 210) return pack_q6_blocks<16>(queue, weights);
    throw std::invalid_argument("Invalid Q6_K tile dimensions");
}

template<unsigned width, unsigned N, bool indirect = false>
sycl::event q6_tile(sycl::queue& queue, const uint8_t* data, const float* input, float* output,
                   unsigned rows, unsigned physical, unsigned tokens, const uint8_t* const* pages) {
    constexpr unsigned blocks = width / 256, bytes = blocks * 210;
    static_assert(draft_page % 4 == 0);
    const unsigned packed = physical / 4 * 4;
    const unsigned tasks = (std::min(packed, rows) + 3) / 4 + (rows > packed ? rows - packed : 0);
    const sycl::nd_range<2> range({tokens / N, tasks * 32}, {1, 32});
    auto kernel = [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned first = it.get_group(0) * N, index = it.get_group(1), lane = it.get_local_id(1);
        const auto* x = input + first * width;
        auto* y = output + first * rows;
        const unsigned row = index * 4;
        if constexpr (width == 2048 && !indirect) {
            if (row >= packed) {
                const unsigned tail = packed + (index - packed / 4);
                const auto dots = q6_dot<N>(data + tail * bytes, x, width, lane);
#pragma unroll
                for (unsigned t = 0; t < N; ++t) {
                    const float sum = sycl::reduce_over_group(it.get_sub_group(), dots.sums[t], sycl::plus<float>());
                    if (!lane) y[t * rows + tail] = sum;
                }
                return;
            }
        }
        const auto* tile = indirect ? pages[row / draft_page] + (row % draft_page) * bytes : data + row * bytes;
        Dots<N> dots[4];
#pragma unroll 1
        for (unsigned b = 0; b < blocks; ++b) {
            sycl::half4 hf;
            std::memcpy(&hf, tile + blocks * 832 + b * 8, 8);
            const auto d = hf.convert<float>() * 0.25f;
            uint32_t words[6];
#pragma unroll
            for (unsigned k = 0; k < 6; ++k)
                std::memcpy(words + k, tile + b * 768 + k * 128 + lane * 4, 4);
            const auto* scales = tile + blocks * 768 + b * 64 + lane / 16 * 32;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                uint32_t packed_scale;
                std::memcpy(&packed_scale, scales + 4 * j, 4);
                const unsigned k = j % 4;
                const uint32_t word = words[j / 4 * 2 + k % 2];
                const uint32_t lo = k < 2 ? word << 2 : word >> 2;
                const uint32_t hi = words[4 + j / 4] << (6 - 2 * k);
                // Each byte represents four times the signed code. The
                // product with its int8 factor fits int16, and multiplying
                // by the FP16 scale divided by four is exact in FP32.
                const uint32_t q = (lo & 0x3c3c3c3cu) | (hi & 0xc0c0c0c0u);
                using Bytes = sycl::vec<int8_t, 4>;
                const auto values = sycl::bit_cast<Bytes>(q).convert<int16_t>();
                const auto factors = sycl::bit_cast<Bytes>(packed_scale).convert<int16_t>();
                const auto weights = d * (factors * values).convert<float>();
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) dots[r].add(weights[r], x, width, b * 256 + j * 32 + lane);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                const float sum = sycl::reduce_over_group(it.get_sub_group(), dots[r].sums[t], sycl::plus<float>());
                if (!lane && (width == 4096 || row + r < rows)) y[t * rows + row + r] = sum;
            }
        }
    };
#ifdef SYCL_EXT_INTEL_GRF_SIZE
    if constexpr (N >= 4) {
        namespace ex = sycl::ext::oneapi::experimental;
        return queue.parallel_for(range, ex::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
    } else
#endif
    {
        return queue.parallel_for(range, kernel);
    }
}

sycl::event project_q6_tiles(sycl::queue& queue, unsigned width, const uint8_t* data,
                             const float* x, float* y, unsigned rows, unsigned physical,
                             unsigned tokens, const uint8_t* const* pages) {
    const bool vocab = width == 2048;
    if (!rows || rows > physical || !tokens || (!pages && !data) ||
        (!vocab && (width != 4096 || rows != 2048 || physical != rows || pages)) ||
        (pages && (tokens != 1 || rows % draft_page)))
        throw std::invalid_argument("Invalid Q6_K tile slice");
    if (pages) return q6_tile<2048, 1, true>(queue, nullptr, x, y, rows, physical, 1, pages);
    auto run = [&]<unsigned n>() {
        if (vocab) return q6_tile<2048, n>(queue, data, x, y, rows, physical, tokens, nullptr);
        return q6_tile<4096, n>(queue, data, x, y, rows, physical, tokens, nullptr);
    };
    if (tokens == 1) return run.template operator()<1>();
    if (tokens == 2) return run.template operator()<2>();
    if (tokens == 3) return run.template operator()<3>();
    if (tokens == 5) return run.template operator()<5>();
    // Longer prompts and verified continuations can reuse each
    // unpacked weight across eight inputs in the large-register kernel.
    if (!(tokens % 8)) return run.template operator()<8>();
    if (!(tokens % 4)) return run.template operator()<4>();
    throw std::invalid_argument("Invalid Q6_K verification size");
}

// Common BF16 indexer and attention K/V matrices. A subgroup
// reads a row once and shares it across up to eight query positions.
template<unsigned N, bool paired>
static sycl::event bf16_rows(sycl::queue& queue, const uint8_t* a, const float* input, float* first,
                              const uint8_t* b, float* second, size_t tiles) {
    constexpr unsigned width = 2048, rows = 512, jobs = paired ? rows * 2 : rows;
    return queue.parallel_for(sycl::nd_range<1>(tiles * jobs * 32, 32),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned lane = it.get_local_id(0), job = it.get_group(0);
        const unsigned base = job / jobs * N, row = job % rows;
        const bool other = paired && job % jobs >= rows;
        const auto* w = (other ? b : a) + row * (width * 2);
        auto* out = other ? second : first;
        Dots<N> sums;
#pragma unroll 8
        for (unsigned j = lane; j < width; j += 32) {
            const float weight = qwen4::unpack<qwen4::QUANT_BF16>(w, j);
#pragma unroll
            for (unsigned t = 0; t < N; ++t) sums.sums[t] += weight * input[(base + t) * width + j];
        }
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            const float dot = sycl::reduce_over_group(it.get_sub_group(), sums.sums[t], sycl::plus<float>());
            if (!lane) out[(base + t) * rows + row] = dot;
        }
    });
}

sycl::event project_bf16_rows(sycl::queue& queue, size_t count, const float* input,
                               const uint8_t* a, float* first, const uint8_t* b, float* second) {
    if ((b == nullptr) != (second == nullptr))
        throw std::invalid_argument("Incomplete paired BF16 projection");
    auto submit = [&]<unsigned N>() {
        return b ? bf16_rows<N, true>(queue, a, input, first, b, second, count / N)
                 : bf16_rows<N, false>(queue, a, input, first, b, second, count / N);
    };
    if (count == 1) return submit.template operator()<1>();
    if (count == 2) return submit.template operator()<2>();
    if (count == 3) return submit.template operator()<3>();
    if (count == 4) return submit.template operator()<4>();
    if (count == 5) return submit.template operator()<5>();
    if (count && !(count % 8)) return submit.template operator()<8>();
    throw std::invalid_argument("Invalid SYCL BF16 row count");
}

void project_draft_pages(sycl::queue& queue, const uint8_t* const* pages, size_t count,
                         const float* input, float* logits) {
    constexpr unsigned width = 2048, stride = width / 256 * 210;
    queue.parallel_for(sycl::nd_range<1>(count * draft_page * 32, 32),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned row = it.get_group(0), lane = it.get_local_id(0);
        const auto* p = pages[row / draft_page] + (row % draft_page) * stride;
        const float sum = q6_dot(p, input, width, lane).sums[0];
        const float result = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
        if (!lane) logits[row] = result;
    });
}

void mix_q8_down(sycl::queue& queue, const uint8_t* down, const float* input, float* active,
                 float* factors, size_t batch) {
    if (batch == 2) mixer_down<2>(queue, down, input, active, factors);
    else if (batch == 3) mixer_down<3>(queue, down, input, active, factors);
    else if (batch == 4) mixer_down<4>(queue, down, input, active, factors);
    else if (batch == 5) mixer_down<5>(queue, down, input, active, factors);
    else throw std::invalid_argument("Invalid SYCL Q8 down batch");
}

void mix_q8_up(sycl::queue& queue, const uint8_t* up, const float* active,
               const float* input, float* hidden, size_t batch) {
    if (batch == 2) mixer_up<2>(queue, up, active, input, hidden);
    else if (batch == 3) mixer_up<3>(queue, up, active, input, hidden);
    else if (batch == 4) mixer_up<4>(queue, up, active, input, hidden);
    else if (batch == 5) mixer_up<5>(queue, up, active, input, hidden);
    else throw std::invalid_argument("Invalid SYCL Q8 mixer batch");
}

void mix_q8(sycl::queue& queue, const uint8_t* down, const uint8_t* up, const float* x,
            float* active, float* factors, float* hidden, bool packed) {
    if (packed) {
        mixer_down<1>(queue, down, x, active, factors);
        mixer_up<1>(queue, up, active, x, hidden);
        return;
    }
    // The last down group produces the four injection factors. The up
    // kernel combines matching channels in the original stream order.
    q8_rows<8192, 256, 4, MixStage::down>(queue, down, x, active, 260, factors);
    q8_rows<256, 32, 4, MixStage::up>(queue, up, active, hidden, 8192, nullptr, x);
}

// Dynamic indexing of the eight captured IDs puts the whole array
// in private memory on BMG. Select between constant indices instead.
template<typename T, size_t N>
static unsigned expert_id(const std::array<T, N>& ids, unsigned slot) {
    if constexpr (N == 8) {
        const unsigned a = slot & 1 ? ids[1] : ids[0];
        const unsigned b = slot & 1 ? ids[3] : ids[2];
        const unsigned c = slot & 1 ? ids[5] : ids[4];
        const unsigned d = slot & 1 ? ids[7] : ids[6];
        return slot & 4 ? (slot & 2 ? d : c) : (slot & 2 ? b : a);
    } else {
        return unsigned(ids[slot]);
    }
}

void expert_gate_up(sycl::queue& queue, uint32_t type, const uint8_t* gate, const uint8_t* up,
                    const float* x, float* g, float* u, std::span<const ExpertGroup> groups) {
    if (!iq_tile_rows(type) || groups.empty()) throw std::invalid_argument("Invalid paired IQ projection");
    const auto* jobs = groups.data();
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto quant = decltype(format)::value;
        if constexpr (iq_tile_rows(quant)) {
            constexpr unsigned rows = 512, width = 2048, height = iq_tile_rows(quant);
            constexpr unsigned bytes = quant == qwen4::QUANT_IQ3_XXS ? 98 : qwen4::iq_lowbit::block_bytes(quant);
            constexpr unsigned stride = width / 256 * bytes;
            // Adjacent jobs process gate and up without doubling the
            // number of live accumulators in a subgroup.
            const sycl::nd_range<2> tasks({groups.size() * 2, rows / height * 32}, {1, 32});
            queue.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const unsigned job = it.get_group(0), row = it.get_group(1) * height, lane = it.get_local_id(1);
                const auto task = jobs[job / 2];
                const auto* p = (job % 2 ? up : gate) + (task.id * rows + row) * stride;
                auto* dst = job % 2 ? u : g;
                auto evaluate = [&]<size_t count>() {
                    std::array<const float*, count> columns;
#pragma unroll
                    for (unsigned i = 0; i < count; ++i)
                        columns[i] = x + (unsigned(task.slots[i]) / Routes::max_active) * width;
                    const auto sums = iq_dot<quant, height, true>(p, stride, columns, width, lane);
#pragma unroll
                    for (unsigned i = 0; i < count; ++i) {
                        sycl::vec<float, height> result;
#pragma unroll
                        for (unsigned r = 0; r < height; ++r)
                            result[r] = sycl::reduce_over_group(it.get_sub_group(), sums[r].sums[i],
                                                               sycl::plus<float>());
                        if (!lane) std::memcpy(dst + task.slots[i] * rows + row, &result, height * sizeof(float));
                    }
                };
                if (task.slots[3]) evaluate.template operator()<4>();
                else if (task.slots[2]) evaluate.template operator()<3>();
                else if (task.slots[1]) evaluate.template operator()<2>();
                else evaluate.template operator()<1>();
            });
        }
    });
}

void expert_swiglu(sycl::queue& queue, uint32_t type, const uint8_t* gate, const uint8_t* up,
                   const float* x, float* y, std::span<const int, Routes::max_active> experts) {
    if (!iq_tile_rows(type)) throw std::invalid_argument("Invalid SYCL IQ SwiGLU type");
    std::array<unsigned, Routes::max_active> ids;
    std::copy(experts.begin(), experts.end(), ids.begin());
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto quant = decltype(format)::value;
        if constexpr (iq_tile_rows(quant)) {
            constexpr unsigned rows = 512, width = 2048, height = iq_tile_rows(quant);
            constexpr unsigned bytes = quant == qwen4::QUANT_IQ3_XXS ? 98 : qwen4::iq_lowbit::block_bytes(quant);
            constexpr unsigned stride = width / 256 * bytes;
            auto evaluate = [=](sycl::nd_item<2> it, const auto& grid) {
                const unsigned slot = it.get_group(0), row = it.get_global_id(1) / 32 * height;
                const unsigned lane = it.get_local_id(1) % 32;
                const unsigned base = (expert_id(ids, slot) * rows + row) * stride;
                float g[height]{}, u[height]{};
                // Expand one tile at a time. Both dots share the activation
                // loads and retain the channel order of separate projections.
#pragma unroll 1
                for (unsigned j = 0; j < width; j += 256) {
                    auto apply = [&](const uint8_t* p, float (&sums)[height]) {
                        const auto weights = iq_tile<quant>(p, lane, grid);
#pragma unroll
                        for (unsigned i = 0; i < 8; ++i) {
                            const float v = x[j + lane * 8 + i];
#pragma unroll
                            for (unsigned r = 0; r < height; ++r) sums[r] += weights[r][i] * v;
                        }
                    };
                    const unsigned offset = base + j / 256 * bytes * height;
                    apply(gate + offset, g);
                    apply(up + offset, u);
                }
#pragma unroll
                for (unsigned r = 0; r < height; ++r) {
                    const float a = sycl::reduce_over_group(it.get_sub_group(), g[r], sycl::plus<float>());
                    const float b = sycl::reduce_over_group(it.get_sub_group(), u[r], sycl::plus<float>());
                    if (!lane) y[slot * rows + row + r] = (a / (1.0f + sycl::exp(-a))) * b;
                }
            };
            constexpr unsigned tiles = rows / height;
            if constexpr (quant == qwen4::QUANT_IQ3_S || quant == qwen4::QUANT_IQ2_S) {
                // Both projections use the same grid. Stage it once for
                // 16 subgroups, each responsible for its own four rows.
                if (supports_bmg_tiles(queue.get_device())) {
                    constexpr unsigned lanes = 16 * 32;
                    constexpr unsigned entries = quant == qwen4::QUANT_IQ3_S ? 512 : 1024;
                    using Value = decltype(IQGrid<quant>{}[0]);
                    queue.submit([&](sycl::handler& h) {
                        sycl::local_accessor<Value, 1> grid(entries, h);
                        const sycl::nd_range<2> tasks({Routes::max_active, tiles * 32}, {1, lanes});
                        h.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#pragma unroll
                            for (unsigned i = it.get_local_id(1); i < entries; i += lanes)
                                grid[i] = IQGrid<quant>{}[i];
                            sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group);
                            evaluate(it, grid);
                        });
                    });
                    return;
                }
            }
            const sycl::nd_range<2> tasks({Routes::max_active, tiles * 32}, {1, 32});
            queue.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                evaluate(it, IQGrid<quant>{});
            });
        }
    });
}

void mix_experts(sycl::queue& queue, const float* routed, std::span<const float> scales,
                 const float* shared, const float* logit, float* output) {
    constexpr unsigned width = 2048, active = 8;
    auto submit = [&]<unsigned n>() {
        std::array<float, active * n> weights;
        std::copy(scales.begin(), scales.end(), weights.begin());
        queue.parallel_for(sycl::range<1>(n * width), [=](sycl::id<1> id) {
            const unsigned token = id[0] / width, col = id[0] % width;
            // Keep each weight at a constant register index. Explicit FMA
            // prevents reassociation of the first two products on BMG.
            auto dot = [&](unsigned t) {
                float value = 0;
#pragma unroll
                for (unsigned i = 0; i < active; ++i) {
                    const unsigned k = t * active + i;
                    value = sycl::fma(routed[k * width + col], weights[k], value);
                }
                return value;
            };
            float value;
            if (n == 1 || token == 0) value = dot(0);
            else if (n == 2 || token == 1) value = dot(1);
            else if (n == 3 || token == 2) value = dot(2);
            else if (n == 4 || token == 3) value = dot(3);
            else value = dot(4);
            if (logit) value += shared[id[0]] * (1.0f / (1.0f + sycl::exp(-logit[token])));
            output[id[0]] = value;
        });
    };
    switch (scales.size()) {
        case active: return submit.template operator()<1>();
        case 2 * active: return submit.template operator()<2>();
        case 3 * active: return submit.template operator()<3>();
        case 4 * active: return submit.template operator()<4>();
        case 5 * active: return submit.template operator()<5>();
        default: throw std::invalid_argument("Invalid SYCL mixture size");
    }
}

sycl::event project_raw(sycl::queue& queue, uint32_t type, size_t width,
                        std::span<const uint8_t> weights, const float* input, size_t input_count,
                        std::span<float> output, size_t rows, const Routes& routes) {
    int block, bytes;
    if (!strata::block_geometry(type, block, bytes) || !rows || rows > INT32_MAX ||
        !width || width > INT32_MAX || width % block ||
        !routes.count || routes.count > routes.ids.size() ||
        !routes.tokens || routes.count % routes.tokens || routes.count / routes.tokens > Routes::max_active ||
        (routes.tokens > 1 && !routes.subgroup32) ||
        input_count < width * (routes.separate_inputs ? routes.count : routes.tokens) ||
        output.size() < rows * routes.count || input == output.data())
        throw std::invalid_argument("Invalid SYCL matrix format or dimensions");
    const size_t stride = width / block * bytes;
    if (weights.size() % stride || (weights.size() / stride) % rows)
        throw std::invalid_argument("Invalid SYCL matrix length");
    const size_t matrices = weights.size() / stride / rows;
    for (size_t i = 0; i < routes.count; ++i)
        if (routes.ids[i] < 0 || size_t(routes.ids[i]) >= matrices)
            throw std::invalid_argument("Invalid SYCL expert index");
    const auto* data = weights.data();
    const float* inputs = input;
    float* y = output.data();
    sycl::event done;
    if (routes.shared_q8) {
        const size_t n = routes.tokens;
        const bool valid = (width == 2048 && rows == 512) || (width == 512 && rows == 2048);
        if (!valid || type != qwen4::QUANT_Q8_0 || !routes.subgroup32 || routes.packed_dense ||
            routes.interleaved_iq || routes.packed_q8 || matrices != 1 || routes.count != n ||
            (n > 1 && (!routes.prompt || !routes.separate_inputs || !qwen4::Weights::is_prompt_batch(n))))
            throw std::invalid_argument("Invalid SYCL Q8 shared projection");
        if (width == 2048) return shared_q8<2048>(queue, data, inputs, y, n);
        return shared_down_q8(queue, data, inputs, y, n);
    }
    if (routes.packed_q8) {
        constexpr auto q8 = qwen4::QUANT_Q8_0;
        const size_t n = routes.tokens;
        const bool down = width == 8192 && rows == 260;
        const bool up = width == 256 && rows == 8192;
        if (type != q8 || !routes.subgroup32 || routes.interleaved_iq || routes.packed_dense ||
            matrices != 1 || routes.count != n || (!down && !up))
            throw std::invalid_argument("Invalid packed SYCL Q8 mixer");
        if (!routes.prompt && n == 1) {
            if (down) return q8_rows<8192, 256, 4, MixStage::none, true>(queue, data, inputs, y, rows);
            return q8_rows<256, 32, 4, MixStage::none, true>(queue, data, inputs, y, rows);
        }
        if (!routes.prompt || !routes.separate_inputs || !qwen4::Weights::is_prompt_batch(n))
            throw std::invalid_argument("Invalid packed SYCL Q8 prompt");
        auto submit = [&]<size_t N>() {
            if constexpr (N <= 8) {
                if (down) return wide_prompt<q8, N, Wide::mixer>(queue, data, inputs, y, width, rows, stride, n / N);
            }
            dense_prompt<q8, N, true, true>(queue, data, inputs, y, width, rows, stride, n / N, done);
            return done;
        };
        if (n == 2) return submit.template operator()<2>();
        if (n == 3) return submit.template operator()<3>();
        if (n == 4) return submit.template operator()<4>();
        if (n == 5) return submit.template operator()<5>();
        if (up && n >= 16) return submit.template operator()<16>();
        return submit.template operator()<8>();
    }
    if (routes.packed_dense) {
        if (!routes.subgroup32 || routes.interleaved_iq || matrices != 1 ||
            rows % 4 || weights.size() > UINT32_MAX || routes.count != routes.tokens)
            throw std::invalid_argument("Invalid packed dense matrix");
        auto submit = [&]<qwen4::Quant quant>() {
            if (!routes.prompt && routes.tokens == 1) {
#ifdef SYCL_EXT_INTEL_GRF_SIZE
                if constexpr (quant == qwen4::QUANT_IQ4_XS) {
                    if (rows % 32 == 0 && supports_bmg_tiles(queue.get_device()))
                        return local_iq4<1>(queue, data, inputs, y, width, rows, stride);
                }
#endif
                return dense_rows<quant, true>(queue, data, inputs, y, width, rows, stride);
            }
            const auto n = routes.tokens;
            if (!routes.prompt || !routes.separate_inputs || !qwen4::Weights::is_prompt_batch(n))
                throw std::invalid_argument("Invalid packed dense prompt");
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            if (supports_bmg_tiles(queue.get_device())) {
                if constexpr (quant == qwen4::QUANT_IQ4_XS) {
                    if (rows % 64 == 0 && n == 2) return local_iq4<2>(queue, data, inputs, y, width, rows, stride);
                    if (rows % 64 == 0 && n == 3) return local_iq4<3>(queue, data, inputs, y, width, rows, stride);
                }
                if (n == 2) return k_prompt<quant, true, 2>(queue, data, inputs, y, width, rows, stride, n);
                if (n == 3) return k_prompt<quant, true, 3>(queue, data, inputs, y, width, rows, stride, n);
                if (n == 4) return k_prompt<quant, true, 4>(queue, data, inputs, y, width, rows, stride, n);
                if (n == 5) return k_prompt<quant, true, 5>(queue, data, inputs, y, width, rows, stride, n);
                return k_prompt<quant, true>(queue, data, inputs, y, width, rows, stride, n);
            }
#endif
            if (n == 2) dense_prompt<quant, 2, false, true>(queue, data, inputs, y, width, rows, stride, 1, done);
            else if (n == 3) dense_prompt<quant, 3, false, true>(queue, data, inputs, y, width, rows, stride, 1, done);
            else if (n == 5) dense_prompt<quant, 5, false, true>(queue, data, inputs, y, width, rows, stride, 1, done);
            else dense_prompt<quant, 4, false, true>(queue, data, inputs, y, width, rows, stride, n / 4, done);
            return done;
        };
        switch (type) {
            case qwen4::QUANT_IQ4_XS: return submit.template operator()<qwen4::QUANT_IQ4_XS>();
            case qwen4::QUANT_Q4_K: return submit.template operator()<qwen4::QUANT_Q4_K>();
            case qwen4::QUANT_Q5_K: return submit.template operator()<qwen4::QUANT_Q5_K>();
            default: throw std::invalid_argument("Unsupported packed dense type");
        }
    }
    const size_t fanout = routes.separate_inputs ? 1 : routes.count / routes.tokens;
    const bool grouped = routes.tokens > 1 && !routes.grouped.empty() && rows % 2 == 0 &&
        matrices <= 256 && std::has_single_bit(fanout) && width <= UINT32_MAX / Routes::capacity &&
        reinterpret_cast<uintptr_t>(inputs) % sizeof(sycl::float8) == 0;
    if (routes.interleaved_iq) {
        const auto tile = iq_tile_rows(type);
        if (!tile || rows % tile || !routes.subgroup32 || routes.prompt || weights.size() > UINT32_MAX ||
            (width != 512 && width != 2048))
            throw std::invalid_argument("Invalid interleaved IQ matrix");
        if (!grouped) {
            // The common case passes eight expert IDs by value. Split
            // ungrouped prompt batches at the Level Zero parameter limit.
            auto submit = [&]<qwen4::Quant quant, size_t limit>() {
                constexpr unsigned h = iq_tile_rows(quant);
                const unsigned nr = rows, step = stride, w = width;
                const bool separate = routes.separate_inputs;
                for (size_t first = 0; first < routes.count; first += limit) {
                    std::array<int, limit> ids{};
                    const size_t count = std::min(limit, routes.count - first);
                    std::copy_n(routes.ids.begin() + first, count, ids.begin());
                    const sycl::nd_range<2> tasks({count, rows / h * 32}, {1, 32});
                    done = queue.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                        const unsigned slot = first + it.get_group(0), row = h * it.get_group(1);
                        const unsigned lane = it.get_local_id(1);
                        const auto* p = data + (expert_id(ids, it.get_group(0)) * nr + row) * step;
                        const size_t column = limit == Routes::max_active ? (separate ? slot : 0) : slot / fanout;
                        const auto* x = inputs + column * w;
                        auto sums = iq_dot<quant, h, true>(p, step, std::array{x}, w, lane);
#pragma unroll
                        for (unsigned r = 0; r < h; ++r) {
                            const float v = sycl::reduce_over_group(it.get_sub_group(), sums[r].sums[0],
                                                                    sycl::plus<float>());
                            if (!lane) y[size_t(slot) * nr + row + r] = v;
                        }
                    });
                }
            };
            qwen4::dispatch(type, [&](auto format) {
                constexpr auto quant = decltype(format)::value;
                if constexpr (iq_tile_rows(quant)) {
                    if (routes.tokens == 1) submit.template operator()<quant, Routes::max_active>();
                    else submit.template operator()<quant, 128>();
                }
            });
            return done;
        }
    }
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto quant = decltype(format)::value;
        if (routes.prompt) {
            const size_t n = routes.tokens;
            if (!routes.subgroup32 || !routes.separate_inputs || routes.count != n ||
                !qwen4::Weights::is_prompt_batch(n) || matrices != 1)
                throw std::invalid_argument("Invalid SYCL prompt projection");
            if constexpr (quant == qwen4::QUANT_Q6_K) {
                // A 64 MiB Q6_K vocabulary chunk has 39,945 rows at this
                // width. Use single rows for small chunks and other devices.
                constexpr unsigned channels = 2048, bytes = channels / 256 * 210;
                if (n <= qwen4::Weights::draft_batch && width == channels && weights.size() <= UINT32_MAX) {
                    auto submit = [&]<unsigned columns>() {
#ifdef SYCL_EXT_INTEL_GRF_SIZE
                        if (rows >= 4 && supports_bmg_tiles(queue.get_device()))
                            return q6_rows<columns>(queue, data, inputs, y, rows);
#endif
                        return queue.parallel_for(sycl::nd_range<1>(rows * 32, 32),
                                                  [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                            const unsigned row = it.get_group(0), lane = it.get_local_id(0);
                            const auto sums = q6_dot<columns>(data + row * bytes, inputs, channels, lane);
#pragma unroll
                            for (unsigned t = 0; t < columns; ++t) {
                                const float dot = sycl::reduce_over_group(it.get_sub_group(), sums.sums[t],
                                                                          sycl::plus<float>());
                                if (!lane) y[t * rows + row] = dot;
                            }
                        });
                    };
                    if (n == 2) done = submit.template operator()<2>();
                    else if (n == 3) done = submit.template operator()<3>();
                    else if (n == 4) done = submit.template operator()<4>();
                    else done = submit.template operator()<5>();
                    return;
                }
            }
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                          quant == qwen4::QUANT_Q6_K || quant == qwen4::QUANT_IQ4_XS) {
                namespace ex = sycl::ext::oneapi::experimental;
                if (rows % 4 == 0 &&
                    queue.get_device().ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21)) {
                    if (n == 2) done = k_prompt<quant, false, 2>(queue, data, inputs, y, width, rows, stride, n);
                    else if (n == 3) done = k_prompt<quant, false, 3>(queue, data, inputs, y, width, rows, stride, n);
                    else if (n == 4) done = k_prompt<quant, false, 4>(queue, data, inputs, y, width, rows, stride, n);
                    else if (n == 5) done = k_prompt<quant, false, 5>(queue, data, inputs, y, width, rows, stride, n);
                    else done = k_prompt<quant>(queue, data, inputs, y, width, rows, stride, n);
                    return;
                }
            }
#endif
            auto submit = [&]<size_t columns>() {
                return dense_prompt<quant, columns>(queue, data, inputs, y, width, rows, stride, n / columns, done);
            };
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            // A 4x16 Q8 tile requires 64 accumulators per lane. Keep
            // the 256-lane mixer reduction on its original small tiles.
            if constexpr (quant == qwen4::QUANT_Q8_0) {
                namespace ex = sycl::ext::oneapi::experimental;
                if (n >= 16 && rows % 4 == 0 && !(width >= 4096 && rows <= 512) &&
                    queue.get_device().ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21)) {
                    if (width == 256) {
                        if (dense_prompt<quant, 16, true>(queue, data, inputs, y, width, rows, stride, n / 16, done))
                            return;
                    } else if (submit.template operator()<16>()) return;
                }
            }
#endif
            constexpr bool small_tile = quant == qwen4::QUANT_Q8_0 || quant == qwen4::QUANT_BF16 ||
                                        quant == qwen4::QUANT_F32;
            if (n == 2 ? submit.template operator()<2>() :
                n == 3 ? submit.template operator()<3>() :
                n == 4 ? submit.template operator()<4>() :
                n == 5 ? submit.template operator()<5>() :
                (n == 8 || small_tile) ? submit.template operator()<8>() : submit.template operator()<16>()) return;
        }
        // Routers, recurrent controls and wide Q8 mixers have too few
        // rows for one subgroup per row. Split their columns across 256 lanes.
        constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
        if constexpr (q8 || quant == qwen4::QUANT_F32 || quant == qwen4::QUANT_BF16) {
            const bool wide = q8 ? width >= 4096 && rows <= 512 : width >= 2048 && rows <= 256;
            if (routes.subgroup32 && wide && routes.count == 1 &&
                queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256) {
                const auto* first = data + size_t(routes.ids[0]) * rows * stride;
                constexpr size_t channels = q8 ? 8192 : 2048;
                if (width == channels) {
                    // Recurrent controls and indexer keys share each
                    // input between two rows without changing reduction order.
                    if constexpr (quant == qwen4::QUANT_BF16) {
                        if ((rows == 64 || rows == 128) && supports_bmg_tiles(queue.get_device())) {
                            done = wide_prompt<quant, 1, Wide::control>(
                                queue, first, inputs, y, width, rows, stride, 1);
                            return;
                        }
                    }
                    if (q8 && rows % 4 == 0)
                        done = q8_rows<8192, 256, 4>(queue, first, inputs, y, rows);
                    else
                        done = fixed_dot<quant, channels, 256>(queue, first, inputs, y, rows);
                    return;
                }
                done = queue.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> item) {
                    const size_t row = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const auto* p = first + row * stride;
                    float sum = 0;
                    if constexpr (q8) {
                        sum = block_dot<quant, 256>(p, inputs, width, lane).sums[0];
                    } else {
#pragma unroll 4
                        for (size_t j = lane; j < width; j += 256)
                            sum += qwen4::unpack<quant>(p, int(j)) * inputs[j];
                    }
                    const float dot = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
                    if (lane == 0) y[row] = dot;
                });
                return;
            }
        }
        constexpr size_t lanes = 32;
        auto dot = [=](const uint8_t* p, const float* x, size_t lane) {
            float sum = 0;
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                          quant == qwen4::QUANT_Q8_0) {
                sum = block_dot<quant>(p, x, width, lane).sums[0];
            } else if constexpr (quant == qwen4::QUANT_Q6_K) {
                sum = q6_dot(p, x, width, lane).sums[0];
            } else if constexpr (quant == qwen4::QUANT_IQ4_XS) {
                sum = iq4_dot(p, x, width, lane).sums[0];
            } else if constexpr (quant == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(quant)) {
                sum = iq_dot<quant, 1>(p, 0, std::array{x}, width, lane)[0].sums[0];
            } else {
                for (size_t i = lane; i < width; i += lanes)
                    sum += qwen4::unpack<quant>(p, int(i)) * x[i];
            }
            return sum;
        };
        // Resolve a single matrix on the host. Dense kernels need neither
        // the routing array nor a second work-group dimension.
        if (routes.subgroup32 && routes.count == 1) {
            const auto* first = data + size_t(routes.ids[0]) * rows * stride;
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                          quant == qwen4::QUANT_IQ4_XS) {
                constexpr size_t height = quant == qwen4::QUANT_IQ4_XS ? 4 : 2;
                // Block offsets within a chunk fit in a 32-bit register.
                if (rows % height == 0 && rows * stride <= UINT32_MAX) {
                    done = dense_rows<quant>(queue, first, inputs, y, width, rows, stride);
                    return;
                }
            }
            if constexpr (q8) {
                if ((width == 256 || width == 512) && rows % 2 == 0 && rows * stride <= UINT32_MAX) {
                    done = width == 256 ? q8_rows<256, 32, 2>(queue, first, inputs, y, rows)
                                        : q8_rows<512, 32, 2>(queue, first, inputs, y, rows);
                    return;
                }
            }
            if constexpr (q8 || quant == qwen4::QUANT_Q6_K || quant == qwen4::QUANT_BF16) {
                constexpr size_t channels = q8 ? 256 : 2048;
                if (width == channels) {
                    done = fixed_dot<quant, channels, lanes>(queue, first, inputs, y, rows);
                    return;
                }
            }
            done = queue.parallel_for(sycl::nd_range<1>(rows * lanes, lanes),
                                      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const size_t row = item.get_group(0);
                const size_t lane = item.get_local_id(0);
                const float sum = dot(first + row * stride, inputs, lane);
                const float value = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
                if (!lane) y[row] = value;
            });
            return;
        }
        const sycl::nd_range<2> range({rows * lanes, routes.count}, {lanes, 1});
        // Only a multi-token expert projection needs the full routing table.
        // Leave the common single-token kernel's argument footprint unchanged.
        if (routes.tokens > 1) {
            if constexpr (quant == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(quant)) {
                if (grouped) {
                    const unsigned shift = std::countr_zero(fanout);
                    const auto* groups = routes.grouped.data();
                    const size_t jobs = routes.grouped.size();
                    auto submit = [&]<size_t height, bool interleaved = false, bool small = false>(auto... properties) {
                        const sycl::nd_range<2> tasks({jobs, (rows / height) * lanes}, {1, lanes});
                        done = queue.parallel_for(tasks, properties..., [=](sycl::nd_item<2> it)
                                                      [[sycl::reqd_sub_group_size(32)]] {
                            const size_t row = height * it.get_group(1), lane = it.get_local_id(1);
                            const auto task = groups[it.get_group(0)];
                            const auto* p = data + (task.id * rows + row) * stride;
                            auto slot = [=](size_t i) { return size_t(task.slots[i]); };
                            auto evaluate = [&]<size_t count>() {
                                std::array<const float*, count> columns;
#pragma unroll
                                for (size_t i = 0; i < count; ++i)
                                    columns[i] = inputs + (unsigned(slot(i)) >> shift) * unsigned(width);
                                auto sums = iq_dot<quant, height, interleaved>(p, stride, columns, width, lane);
#pragma unroll
                                for (size_t i = 0; i < count; ++i) {
                                    sycl::vec<float, height> results;
#pragma unroll
                                    for (size_t r = 0; r < height; ++r)
                                        results[r] = sycl::reduce_over_group(
                                            it.get_sub_group(), sums[r].sums[i], sycl::plus<float>());
                                    if (!lane) {
                                        auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                            sycl::access::decorated::no>(
                                            y + slot(i) * rows + row);
                                        results.store(0, dst);
                                    }
                                }
                            };
                            // Specialize odd group sizes as well. Loading extra columns
                            // from slot zero wastes input bandwidth on sparse experts.
                            if constexpr (!small) {
                                if (slot(7)) return evaluate.template operator()<8>();
                                if (slot(6)) return evaluate.template operator()<7>();
                                if (slot(5)) return evaluate.template operator()<6>();
                                if (slot(4)) return evaluate.template operator()<5>();
                            }
                            if (slot(3)) evaluate.template operator()<4>();
                            else if (slot(2)) evaluate.template operator()<3>();
                            else if (slot(1)) evaluate.template operator()<2>();
                            else evaluate.template operator()<1>();
                        });
                    };
                    // The host splits short batches into groups of four.
                    // Avoid reserving registers for five to eight columns.
                    if (routes.four_slot_groups) {
                        if constexpr (iq_tile_rows(quant)) {
                            if (routes.interleaved_iq) {
                                submit.template operator()<iq_tile_rows(quant), true, true>();
                                return;
                            }
                        }
                        submit.template operator()<2, false, true>();
                        return;
                    }
#ifdef SYCL_EXT_INTEL_GRF_SIZE
                    // Four rows need up to 32 accumulators per lane plus
                    // decoded weights. Use the larger register file on BMG G21.
                    namespace ex = sycl::ext::oneapi::experimental;
                    if (rows % 4 == 0 && queue.get_device().ext_oneapi_architecture_is(
                            ex::architecture::intel_gpu_bmg_g21)) {
                        const auto props = ex::properties{sycl::ext::intel::experimental::grf_size<256>};
                        if constexpr (iq_tile_rows(quant)) {
                            if (routes.interleaved_iq) {
                                submit.template operator()<iq_tile_rows(quant), true>(props);
                                return;
                            }
                        }
                        submit.template operator()<4>(props);
                        return;
                    }
#endif
                    if constexpr (iq_tile_rows(quant)) {
                        if (routes.interleaved_iq) {
                            submit.template operator()<iq_tile_rows(quant), true>();
                            return;
                        }
                    }
                    submit.template operator()<2>();
                    return;
                }
            }
            // Keep each submission below the Level Zero parameter limit.
            constexpr size_t limit = 128;
            for (size_t first = 0; first < routes.count; first += limit) {
                std::array<int, limit> ids{};
                const size_t count = std::min(limit, routes.count - first);
                std::copy_n(routes.ids.begin() + first, count, ids.begin());
                const sycl::nd_range<2> part({rows * lanes, count}, {lanes, 1});
                done = queue.parallel_for(part, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t row = item.get_group(0), slot = first + item.get_group(1);
                    const size_t lane = item.get_local_id(0);
                    const auto* p = data + (size_t(ids[item.get_group(1)]) * rows + row) * stride;
                    const float sum = dot(p, inputs + slot / fanout * width, lane);
                    float v = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
                    if (!lane) y[slot * rows + row] = v;
                });
            }
            return;
        }
        std::array<int, Routes::max_active> ids;
        std::copy_n(routes.ids.begin(), ids.size(), ids.begin());
        const bool separate = routes.separate_inputs;
        // The embedded predictor routes a single token through eight
        // Q4_K experts. Gate and up share an input, down reads one per slot.
        if constexpr (quant == qwen4::QUANT_Q4_K) {
            const bool gate = !separate && width == 2048 && rows == 512;
            const bool down = separate && width == 512 && rows == 2048;
            if ((gate || down) && routes.subgroup32 && routes.count == Routes::max_active &&
                routes.tokens == 1 && matrices <= 256 && supports_bmg_tiles(queue.get_device())) {
                auto submit = [&]<unsigned columns>() {
                    constexpr unsigned nr = columns == 2048 ? 512 : 2048;
                    constexpr unsigned step = columns / 256 * 144;
                    const sycl::nd_range<2> tasks({Routes::max_active, nr / 2 * lanes}, {1, lanes});
                    return queue.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                        const unsigned slot = it.get_group(0), row = 2 * it.get_group(1);
                        const auto* w = data + expert_id(ids, slot) * nr * step;
                        const auto* x = inputs + (columns == 512 ? slot * columns : 0);
                        dense_tile<quant, false, 2>(it.get_sub_group(), it.get_local_id(1), row,
                                                   w, x, y + slot * nr, columns, step);
                    });
                };
                done = gate ? submit.template operator()<2048>() : submit.template operator()<512>();
                return;
            }
        }
        if constexpr (quant == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(quant)) {
            // A decode subgroup loads each activation once for two adjacent
            // rows. Consecutive groups traverse the same expert's weights.
            if (routes.subgroup32 && rows % 2 == 0 &&
                reinterpret_cast<uintptr_t>(inputs) % sizeof(sycl::float8) == 0) {
                const sycl::nd_range<2> tasks({routes.count, rows / 2 * lanes}, {1, lanes});
                done = queue.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t slot = it.get_group(0), row = 2 * it.get_group(1);
                    const unsigned lane = it.get_local_id(1);
                    const auto* p = data + (size_t(ids[slot]) * rows + row) * stride;
                    const auto* x = inputs + (separate ? slot * width : 0);
                    const auto sums = iq_dot<quant, 2>(p, stride, std::array{x}, width, lane);
#pragma unroll
                    for (size_t r = 0; r < 2; ++r) {
                        const float v = sycl::reduce_over_group(it.get_sub_group(), sums[r].sums[0],
                                                                sycl::plus<float>());
                        if (!lane) y[slot * rows + row + r] = v;
                    }
                });
                return;
            }
        }
        auto project_row = [=](sycl::nd_item<2> item, auto group) {
            const size_t row = item.get_group(0);
            const size_t lane = item.get_local_id(0);
            const size_t slot = item.get_group(1);
            const auto* p = data + (size_t(ids[slot]) * rows + row) * stride;
            const auto* x = inputs + (separate ? slot * width : 0);
            const float sum = dot(p, x, lane);
            const float value = sycl::reduce_over_group(group, sum, sycl::plus<float>());
            if (lane == 0) y[slot * rows + row] = value;
        };
        // One subgroup per row avoids a work-group barrier on Battlemage.
        if constexpr (quant != qwen4::QUANT_Q8_0) {
            if (routes.subgroup32) {
                done = queue.parallel_for(range, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
                    project_row(item, item.get_sub_group());
                });
                return;
            }
        }
        done = queue.parallel_for(range, [=](sycl::nd_item<2> item) {
            project_row(item, item.get_group());
        });
    });
    return done;
}

sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    std::span<float> output, size_t rows, const Routes& routes) {
    return project_raw(queue, type, width, weights, input.data(), input.size(), output, rows, routes);
}

} // namespace tintero::intel
