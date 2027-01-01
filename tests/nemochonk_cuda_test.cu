#ifndef STRATA_USE_HIP
#include "../src/nemochonk/doorbell.cuh"
#endif
#include "../src/nemochonk/kernels.cuh"

#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T> struct Buffer {
    T* data;
    explicit Buffer(size_t size) { check(cudaMallocManaged(&data, size*sizeof(T))); }
    ~Buffer() { (void)cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Expected dots were computed with dequantize_row_* from ggml b13468, then
// accumulated in double. Every 32-value input group has a known exact int8 scale.
void projection(int type, int block, int scale, std::array<double, 6> expected) {
    constexpr int cols = 512;
    const size_t stride = block*(type == 8 ? 16 : 2);
    Buffer<uint8_t> data(2*stride);
    Buffer<float> x(cols*3), y(6);
    Buffer<int8_t> q(cols*3);
    Buffer<half> scales(cols*3/32);
    uint32_t state = type;
    for (size_t j = 0; j < 2*stride; ++j) {
        state = 1664525u*state + 1013904223u;
        data.data[j] = state >> 24;
    }
    for (size_t j = 0; j < 2*stride; j += block) {
        auto* d = reinterpret_cast<half*>(data.data+j+scale);
        if (type == 29) {
            // IQ1_M stores the FP16 scale in four separate high nibbles.
            for (int k = 0; k < 4; ++k) {
                auto& byte = data.data[j+49+2*k];
                byte = (byte & 15) | (((0x1400 >> (4*k)) & 15) << 4);
            }
        } else d[0] = __float2half(1.f/1024);
        if (type == 10) d[1] = __float2half(1.f/512);
    }
    for (int t = 0; t < 3; ++t)
        for (int i = 0; i < cols; ++i)
            x.data[t*cols+i] = (i%32 == 0 ? 127 : (i*37+49*t)%255-127) * (.5f*(1<<t));
    nemo::Weight w{data.data, type, cols, 2, 1, 2*stride};
    nemo::Projections mv{q.data, scales.data};
    auto compare = [&](int batch) {
        mv(w, x.data, y.data, batch);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < 2*batch; ++i)
            if (!(std::abs(y.data[i] - expected[i]) < .001)) {
                std::cerr << "type " << type << " at " << i << " got " << y.data[i] << " expected " << expected[i] << '\n';
                throw std::runtime_error("incorrect quantized projection");
            }
    };
    for (int batch : {3, 1}) compare(batch);
#ifdef STRATA_USE_HIP
    if (type != 10) {
        mv.shared_iq = mv.fast_decode = mv.verifying = true;
        for (int batch : {1, 2, 3}) compare(batch);
        mv.shared_iq = mv.fast_decode = mv.verifying = false;
    }
    if (type == 18 || type == 21) {
        Buffer<nemo::PackedIQ3> packed(4);
        if (type == 18) nemo::repack_iq3<18><<<4,32>>>(data.data, packed.data);
        else nemo::repack_iq3<21><<<4,32>>>(data.data, packed.data);
        w = {reinterpret_cast<const uint8_t*>(packed.data), -type, cols, 2, 1, 4*sizeof(nemo::PackedIQ3)};
        compare(3);
        mv.fast_decode = mv.verifying = true;
        for (int batch : {1, 2, 3}) compare(batch);
    }
#endif
}

#ifdef STRATA_USE_HIP
template<int Tile>
void schedule_test(int n) {
    constexpr int experts = nemo::experts;
    const int count = n*nemo::selected;
    Buffer<int> ids(count), groups(1+count*Tile);
    // Include a hot expert, singletons, empty bins and the last bin.
    for (int i = 0; i < count; ++i)
        ids.data[i] = i%nemo::selected ? i%experts : experts-1;
    nemo::group_routes<Tile><<<1,experts>>>(ids.data, count, groups.data);
    check(cudaDeviceSynchronize());
    const int tiles = groups.data[0];
    if (tiles <= 0 || tiles > std::min(count, (count + experts*(Tile-1))/Tile))
        throw std::runtime_error("invalid expert tile count");
    std::vector<bool> seen(count);
    int total = 0;
    for (int i = 0; i < tiles; ++i) {
        const int* slots = groups.data + 1 + i*Tile;
        for (int t = 0; t < Tile; ++t) {
            const int slot = slots[t];
            if (t && slot == -1) continue;
            if (slot < 0 || slot >= count || seen[slot] || ids.data[slot] != ids.data[slots[0]])
                throw std::runtime_error("invalid grouped expert route");
            seen[slot] = true;
            ++total;
        }
    }
    if (total != count) throw std::runtime_error("missing grouped expert route");
}

template<int Cols>
void grouped_projection_test(int type, int block) {
    constexpr int rows = Cols == nemo::latent ? nemo::hidden : nemo::latent;
    constexpr int fanout = Cols == nemo::latent ? nemo::selected : 1;
    constexpr int count = 11*nemo::selected, inputs = count/fanout*Cols, bins = 13;
    const size_t stride = rows*Cols/256*block;
    Buffer<uint8_t> data(bins*stride);
    Buffer<const uint8_t*> routes(count);
    Buffer<int> ids(count), groups(1+count*16);
    Buffer<int8_t> q(inputs);
    Buffer<half> scales(inputs/32);
    Buffer<float> ref(count*rows), out(count*rows);
    std::mt19937 rng(392);
    for (size_t j = 0; j < bins*stride; ++j) data.data[j] = rng();
    for (size_t j = 0; j < bins*stride; j += block) {
        auto* d = reinterpret_cast<half*>(data.data+j+(type == 10 ? 80 : 0));
        if (type == 29) {
            for (int k = 0; k < 4; ++k) {
                auto& byte = data.data[j+49+2*k];
                byte = (byte & 15) | (((0x1400 >> (4*k)) & 15) << 4);
            }
        } else d[0] = __float2half((1+rng()%1000)/31271.f);
        if (type == 10) d[1] = __float2half(1.f/512);
    }
    for (int i = 0; i < inputs; ++i) q.data[i] = int(rng()%255)-127;
    for (int i = 0; i < inputs/32; ++i) scales.data[i] = __float2half((1+rng()%100)/317.f);
    // Exercise every adaptive boundary, including singletons after full
    // WMMA tiles. Scatter slots so output order differs from tile order.
    constexpr int sizes[bins] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 17};
    static_assert(std::accumulate(sizes, sizes+bins, 0) == count);
    int* next = ids.data;
    for (int i = 0; i < bins; ++i) next = std::fill_n(next, sizes[i], i);
    std::shuffle(ids.data, ids.data+count, rng);
    for (int i = 0; i < count; ++i) routes.data[i] = data.data + ids.data[i]*stride;
    nemo::Weight w{data.data, type, Cols, rows, bins, stride};
    nemo::Projections mv{q.data, scales.data};
    mv.apply(w, ref.data, count, routes.data, fanout);
    auto compare = [&]<int Tile>() {
        check(cudaMemset(out.data, 0xff, count*rows*sizeof(float)));
        nemo::group_routes<Tile><<<1,nemo::experts>>>(ids.data, count, groups.data);
        mv.project_routes<Tile, Cols>(type, out.data, count, routes.data, groups.data);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref.data, out.data, count*rows*sizeof(float)))
            throw std::runtime_error("grouped expert projection differs");
    };
    compare.template operator()<2>();
    if constexpr (Cols == nemo::latent) {
        if (type == 16 || type == 17) {
            // The input ends on a partial 512-thread block. Use the same
            // shuffled routes for singleton and paired activations.
            Buffer<float> input(inputs);
            for (int j = 0; j < inputs; ++j) input.data[j] = (int(rng()%201)-100)*0.01f;
            Buffer<int8_t> in_q(inputs+32), in_ref(inputs+32);
            Buffer<half> in_d(inputs/32+1), in_ds(inputs/32+1);
            for (auto* p : {in_q.data, in_ref.data}) std::fill_n(p, inputs+32, -128);
            for (auto* p : {in_d.data, in_ds.data}) std::fill_n(p, inputs/32+1, __float2half(-1.0f));
            nemo::quantize<<<inputs/256,256>>>(input.data, in_ref.data, in_ds.data, inputs);
            nemo::group_routes<2,true><<<1+(inputs+nemo::experts-1)/nemo::experts,nemo::experts>>>(
                ids.data, count, groups.data, input.data, in_q.data, in_d.data);
            check(cudaDeviceSynchronize());
            if (std::memcmp(in_q.data, in_ref.data, inputs+32) ||
                std::memcmp(in_d.data, in_ds.data, (inputs/32+1)*sizeof(half)))
                throw std::runtime_error("routed input quantization differs");
            Buffer<int8_t> ref_q(count*rows), fused_q(count*rows);
            Buffer<half> ref_s(count*rows/32), fused_s(count*rows/32);
            nemo::relu_quantize<<<count*rows/256,256>>>(ref.data, ref_q.data, ref_s.data);
            auto run = [&]<int Type>() {
                nemo::project_iq_up_quant<Type><<<dim3(rows/32,count),dim3(8,32)>>>(
                    groups.data, routes.data, q.data, scales.data, fused_q.data, fused_s.data);
            };
            if (type == 16) run.template operator()<16>();
            else run.template operator()<17>();
            check(cudaDeviceSynchronize());
            if (std::memcmp(ref_q.data, fused_q.data, count*rows) ||
                std::memcmp(ref_s.data, fused_s.data, count*rows/32*sizeof(half)))
                throw std::runtime_error("fused expert activation differs");
        }
    }
    compare.template operator()<4>();
    compare.template operator()<8>();
    int device = 0;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&props, device));
    if (type != 10 && (std::string(props.gcnArchName).starts_with("gfx1201") || std::string(props.gcnArchName).starts_with("gfx1151"))) {
        mv.fast_decode = true;
        compare.template operator()<16>();
        if (std::string(props.gcnArchName).starts_with("gfx1151")) {
            mv.shared_iq = true;
            compare.template operator()<16>();
        }
        if constexpr (Cols == nemo::hidden) {
            // Compare ungrouped verification and a partial final WMMA tile
            // against the same dense matrix applied one vector at a time.
            for (int n : {8, 16, 19}) {
                Buffer<float> dense(n*rows);
                mv.verifying = n <= 16;
                mv.apply(w, dense.data, n, nullptr, 1);
                for (int t = 0; t < n; ++t) {
                    nemo::Projections serial{q.data+t*Cols, scales.data+t*Cols/32};
                    serial.apply(w, out.data+t*rows, 1, nullptr, 1);
                }
                check(cudaDeviceSynchronize());
                if (std::memcmp(dense.data, out.data, n*rows*sizeof(float)))
                    throw std::runtime_error("dense IQ verification differs from serial");
            }
        }
        for (int batch : {1, 2}) {
            mv.verifying = batch == 2;
            check(cudaMemset(out.data, 0xff, count*rows*sizeof(float)));
            for (int first = 0; first < count; first += batch*nemo::selected) {
                const int offset = first/fanout*Cols;
                mv.q = q.data + offset;
                mv.scales = scales.data + offset/32;
                const int size = std::min(count-first, batch*nemo::selected);
                mv.apply(w, out.data + first*rows, size, routes.data + first, fanout);
            }
            check(cudaDeviceSynchronize());
            if (std::memcmp(ref.data, out.data, count*rows*sizeof(float)))
                throw std::runtime_error("decode expert projection differs");
        }
    }
}

__global__ void select_test_scores(const float* scores, nemo::GreedyKey* winner) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    atomicMax(winner, nemo::greedy_key(scores[i], i));
}

void greedy_test() {
    Buffer<float> scores(nemo::vocab);
    Buffer<nemo::GreedyKey> winner(1);
    auto compare = [&](int expected) {
        check(cudaMemset(winner.data, 0, sizeof(nemo::GreedyKey)));
        select_test_scores<<<nemo::vocab/256,256>>>(scores.data, winner.data);
        check(cudaDeviceSynchronize());
        if (~unsigned(*winner.data) != unsigned(expected))
            throw std::runtime_error("greedy token ordering differs");
    };
    std::fill_n(scores.data, nemo::vocab, -INFINITY);
    compare(0);
    scores.data[nemo::vocab-1] = -1.f;
    compare(nemo::vocab-1);
    scores.data[33] = -1.f;
    compare(33);
    scores.data[32] = -0.f;
    scores.data[256] = 0.f;
    compare(32);
    scores.data[1] = NAN;
    scores.data[513] = scores.data[nemo::vocab-1] = INFINITY;
    compare(513);
    scores.data[0] = NAN;
    compare(0);

    constexpr int n = nemo::width, rows = 256, stride = n/256*210;
    Buffer<uint8_t> data(rows*stride);
    Buffer<float3> streams(n);
    Buffer<float> gains(n), read(3), x(n);
    Buffer<int8_t> q(n);
    Buffer<half> scales(n/32);
    std::mt19937 rng(26);
    for (int i = 0; i < rows*stride; ++i) data.data[i] = rng();
    for (int i = 208; i < rows*stride; i += 210)
        *reinterpret_cast<half*>(data.data+i) = __float2half((1+rng()%127)/4096.f);
    std::fill_n(gains.data, n, 1.f);
    std::fill_n(read.data, 3, 0.25f);
    nemo::Projections mv{q.data, scales.data};
    for (float scale : {1.f, 0.f}) {
        for (int i = 0; i < n; ++i)
            streams.data[i] = make_float3(scale*(int(rng()%2049)-1024), scale*i, -scale);
        nemo::read_streams<<<1,256>>>(streams.data, read.data, gains.data, x.data);
        mv({data.data, 14, n, rows, 1, rows*stride}, x.data, scores.data, 1);
        check(cudaMemset(winner.data, 0xff, sizeof(nemo::GreedyKey)));
        nemo::read_decode<true><<<1,256>>>(streams.data, read.data, gains.data, nullptr,
            nullptr, nullptr, nullptr, q.data, scales.data, nullptr, nullptr, winner.data);
        nemo::project_dense_greedy<14><<<rows/4,dim3(32,4)>>>(data.data, q.data, scales.data, winner.data);
        check(cudaDeviceSynchronize());
        const auto best = std::max_element(scores.data, scores.data+rows);
        if (~unsigned(*winner.data) != unsigned(best-scores.data))
            throw std::runtime_error("fused vocabulary projection differs");
    }
}

void fusion_test() {
    constexpr int n = nemo::width;
    Buffer<float3> streams(n);
    Buffer<float> gains(2*n), selectors(6), ref(2*n), result(2*n);
    Buffer<int8_t> q(2*n), fused(2*n);
    Buffer<half> scales(2*n/32), fused_scales(2*n/32);
    std::mt19937 rng(193);
    auto sample = [&] { return (int(rng()%2049)-1024)/317.f; };
    for (int i = 0; i < n; ++i) streams.data[i] = make_float3(sample(), sample(), sample());
    for (int i = 0; i < 2*n; ++i) gains.data[i] = i < 32 ? 0.f : sample();
    for (int i = 0; i < 6; ++i) selectors.data[i] = sample();
    for (int i = 0; i < 2; ++i)
        nemo::read_streams<<<1,256>>>(streams.data, selectors.data+3*i, gains.data+n*i, ref.data+n*i);
    nemo::read_decode<<<2,256>>>(streams.data, selectors.data, gains.data, result.data,
                                 selectors.data+3, gains.data+n, result.data+n);
    check(cudaDeviceSynchronize());
    if (std::memcmp(ref.data, result.data, 2*n*sizeof(float)))
        throw std::runtime_error("fused stream reads differ");
    for (bool sparse : {false, true}) {
        nemo::quantize<<<n/256,256>>>(ref.data, q.data, scales.data, n);
        if (sparse) {
            check(cudaMemcpy(result.data, ref.data, n*sizeof(float), cudaMemcpyDeviceToDevice));
            nemo::layer_norm<<<1,256>>>(result.data, gains.data+n, gains.data, n);
            nemo::quantize<<<n/256,256>>>(result.data, q.data+n, scales.data+n/32, n);
        }
        check(cudaMemset(result.data+n, 0xff, n*sizeof(float)));
        nemo::read_decode<true><<<2,256>>>(streams.data, selectors.data, gains.data, nullptr,
            selectors.data+3, gains.data+n, result.data+n, fused.data, fused_scales.data,
            sparse ? gains.data+n : nullptr, sparse ? gains.data : nullptr);
        check(cudaDeviceSynchronize());
        int size = sparse ? 2*n : n;
        if (std::memcmp(q.data, fused.data, size) ||
            std::memcmp(scales.data, fused_scales.data, size/32*sizeof(half)) ||
            std::memcmp(ref.data+n, result.data+n, n*sizeof(float)))
            throw std::runtime_error("mixed decode input differs");
    }
    check(cudaMemcpy(result.data, ref.data, n*sizeof(float), cudaMemcpyDeviceToDevice));
    nemo::relu_squared<<<2*n/256,256>>>(ref.data);
    nemo::quantize<<<2*n/256,256>>>(ref.data, q.data, scales.data, 2*n);
    nemo::relu_quantize<<<2*n/256,256>>>(result.data, fused.data, fused_scales.data);
    check(cudaDeviceSynchronize());
    if (std::memcmp(q.data, fused.data, 2*n) ||
        std::memcmp(scales.data, fused_scales.data, 2*n/32*sizeof(half)))
        throw std::runtime_error("fused activation quantization differs");

    auto check_quantized = [&](int count) {
        nemo::quantize<<<count/256,256>>>(ref.data, q.data, scales.data, count);
        check(cudaDeviceSynchronize());
        if (std::memcmp(q.data, fused.data, count) ||
            std::memcmp(scales.data, fused_scales.data, count/32*sizeof(half)))
            throw std::runtime_error("fused Q6_K input differs");
    };
    for (int i = 0; i < 64*nemo::heads; ++i) ref.data[i] = result.data[i] = sample();
    nemo::norm_heads<<<nemo::heads,64>>>(ref.data, gains.data);
    nemo::norm_heads<true><<<nemo::heads,64>>>(result.data, gains.data, fused.data, fused_scales.data);
    check_quantized(64*nemo::heads);
    Buffer<float> down(2*nemo::latent*nemo::selected), weights(2*nemo::selected);
    for (int trial = 0; trial < 64; ++trial) {
        std::generate_n(down.data, 2*nemo::latent*nemo::selected, sample);
        std::generate_n(weights.data, 2*nemo::selected, sample);
        if (!trial) std::fill_n(weights.data, nemo::selected, 0.f);
        nemo::combine<<<2,256>>>(down.data, weights.data, gains.data, ref.data);
        nemo::combine_decode<<<2,256>>>(down.data, weights.data, gains.data, fused.data, fused_scales.data);
        check_quantized(2*nemo::latent);
    }

    // Make every lane sensitive to which of the first two squares is
    // rounded before the FMA. Random inputs can hide this in the block sum.
    for (int i = 0; i < n; ++i) {
        const float x = i < 256 ? 1.f/37 : i < 512 ? 8.f/41 : 0.f;
        streams.data[i] = make_float3(x, 0.f, 0.f);
    }
    selectors.data[0] = 1.f;
    std::fill_n(gains.data, n, 1.f);
    nemo::read_streams<<<1,256>>>(streams.data, selectors.data, gains.data, ref.data);
    nemo::read_decode<<<1,256>>>(streams.data, selectors.data, gains.data, result.data, nullptr, nullptr, nullptr);
    check(cudaDeviceSynchronize());
    if (std::memcmp(ref.data, result.data, n*sizeof(float)))
        throw std::runtime_error("stream reduction order differs");
}

// Split the independent Q6_K and Q8_0 projections into uneven groups.
void decode_outputs_test() {
    constexpr int n = nemo::channels;
    Buffer<float> input(n), history(3*n), copy(3*n), filter(4*n), ref(n), out(n);
    std::mt19937 rng(816);
    auto sample = [&] { return (int(rng()%2049)-1024)/317.f; };
    std::generate_n(input.data, n, sample);
    std::generate_n(history.data, 3*n, sample);
    std::generate_n(filter.data, 4*n, sample);
    std::copy_n(history.data, 3*n, copy.data);
    for (int step = 0; step < 4; ++step) {
        float* q = input.data;
        float* k = q + nemo::width;
        float* v = k + 9216;
        nemo::convolution<<<n/256,256>>>(history.data, filter.data, q, k, v, ref.data, 1);
        nemo::l2_queries_keys<<<nemo::heads*4,128>>>(ref.data);
        nemo::convolution<true><<<n/128,128>>>(copy.data, filter.data, q, k, v, out.data, 1);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref.data, out.data, n*sizeof(float)) ||
            std::memcmp(history.data, copy.data, 3*n*sizeof(float)))
            throw std::runtime_error("fused convolution differs");
        std::generate_n(input.data, n, sample);
    }

    // Compare every intermediate history against serial decode. Leave a
    // gap between snapshots to model the intervening recurrent state.
    constexpr int steps = 16, stride = 3*n+128;
    Buffer<float> batch(steps*n), mixed(steps*n), snapshots(stride*steps);
    std::generate_n(batch.data, steps*n, sample);
    float* queries = batch.data;
    float* keys = queries + steps*nemo::width;
    float* values = keys + steps*9216;
    constexpr int h = nemo::heads, w = nemo::width;
    Buffer<uint16_t> weights(4*h*w);
    std::generate_n(weights.data, 4*h*w, [&] {
        float value = sample();
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return uint16_t(bits >> 16);
    });
    Buffer<float> gates(steps*4*h), expected(steps*4*h);
    nemo::RecurrentGates projections{weights.data, weights.data+h*w, queries,
                                    gates.data, gates.data+steps*h};
    nemo::project_bf16<1><<<dim3(h/4,steps),dim3(32,4)>>>(weights.data, w, h, queries, expected.data, steps);
    nemo::project_bf16<1><<<dim3(3*h/4,steps),dim3(32,4)>>>(weights.data+h*w, w, 3*h, queries,
                                                           expected.data+steps*h, steps);
    nemo::convolution<true><<<n/128+steps*h,128>>>(copy.data, filter.data, queries, keys, values,
                                                  mixed.data, steps, snapshots.data, stride, projections);
    check(cudaDeviceSynchronize());
    if (std::memcmp(expected.data, gates.data, steps*4*h*sizeof(float)))
        throw std::runtime_error("fused recurrent gates differ from BF16 projections");
    for (int i = 0; i < steps; ++i) {
        nemo::convolution<<<n/256,256>>>(history.data, filter.data, queries+i*nemo::width,
                                         keys+i*9216, values+i*4608, ref.data, 1);
        nemo::l2_queries_keys<<<nemo::heads*4,128>>>(ref.data);
        check(cudaDeviceSynchronize());
        const float* saved = i+1 == steps ? copy.data : snapshots.data+i*stride;
        if (std::memcmp(ref.data, mixed.data+i*n, n*sizeof(float)) ||
            std::memcmp(history.data, saved, 3*n*sizeof(float)))
            throw std::runtime_error("verification convolution differs from serial decode");
    }

    Buffer<half> cache(1280), fused(1280);
    Buffer<int> position(1);
    *position.data = 1;
    for (int i = 0; i < 2; ++i) {
        float* k = input.data + i*640;
        std::copy_n(k+512, 128, ref.data);
        std::copy_n(k+512, 128, out.data);
        nemo::layer_norm<<<1,128>>>(ref.data, filter.data, filter.data+128, 128);
        nemo::store_kv<<<1,256>>>(cache.data, k, k+256, ref.data, i);
        nemo::store_kv_decode<<<1,128>>>(fused.data, k, k+256, out.data, filter.data, filter.data+128,
                                        0, i ? position.data : nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(cache.data, fused.data, (i+1)*640*sizeof(half)))
            throw std::runtime_error("fused index key write differs");
    }
}

void grouped_projection_test(nemo::Projections mv, nemo::Weight q6, nemo::Weight q8,
                             float* x, const float* ref, float* result) {
    auto slice = [](nemo::Weight part, int start, int count) {
        part.data += start * (part.stride/part.rows);
        part.stride = count * (part.stride/part.rows);
        part.rows = count;
        return part;
    };
    nemo::Layer b;
    b.q = slice(q6, 0, 8);
    b.k = slice(q6, 8, 12);
    b.v = slice(q6, 20, 4);
    b.index_k = b.alpha = slice(q8, 0, 24);
    b.index_proj = b.beta = slice(q8, 24, 8);
    b.index_q = slice(q8, 4, 12);
    mv.q_capacity = 2*nemo::width-1;
    if (mv.can_group(b, 1, true)) throw std::runtime_error("short mixed workspace");
    mv.q_capacity++;
    // A distinct second input catches reuse of the first input's scales.
    Buffer<float> index(12);
    nemo::Projections other{mv.q+nemo::width, mv.scales+nemo::width/32};
    other(b.index_q, x+nemo::width, index.data, 1);
    enum Mode { dense, sparse, recurrent };
    for (Mode mode : {dense, sparse, recurrent}) {
        if (mode == recurrent) {
            b.conv.data = q6.data;
            b.gate = slice(q6, 24, 8);
        }
        std::fill_n(result, 76, 0.f);
        if (!mv.can_group(b, 1, mode == sparse)) throw std::runtime_error("expected grouped Q6_K");
        mv.grouped_decode(b, result, result+8, result+20, result+24, result+32,
                          mode != dense ? result+56 : nullptr, mode == sparse ? result+64 : nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref, result, (mode == recurrent ? 32 : 24)*sizeof(float)) ||
            std::memcmp(ref+32, result+32, (mode == dense ? 24 : 32)*sizeof(float)) ||
            (mode == sparse && std::memcmp(index.data, result+64, 12*sizeof(float))) ||
            (mode == dense && !std::all_of(result+56, result+64, [](float f) { return f == 0; })))
            throw std::runtime_error("grouped Q6_K and Q8_0 differ");
    }
    if (mv.can_group(b, 2, false)) throw std::runtime_error("grouped decode accepted multiple tokens");
    b.gate.type = 8;
    if (mv.can_group(b, 1, false)) throw std::runtime_error("grouped mixed weight types");

    Buffer<float> router(nemo::experts*nemo::width), logits(nemo::experts), scores(nemo::experts);
    std::mt19937 rng(315);
    for (int i = 0; i < nemo::experts*nemo::width; ++i) router.data[i] = (int(rng()%2049)-1024)/7373.f;
    b.router.data = reinterpret_cast<const uint8_t*>(router.data);
    b.up = slice(q6, 0, 24);
    b.compress = slice(q6, 24, 8);
    Buffer<float> routed(nemo::width), expected(8), shared(nemo::width);
    for (int i = 0; i < nemo::width; ++i) routed.data[i] = x[nemo::width-1-i];
    mv(b.compress, routed.data, expected.data, 1);
    mv.q_capacity = 2*nemo::width-1;
    if (mv.paired_decode(b, 1, shared.data, routed.data, result))
        throw std::runtime_error("paired FFN accepted a short workspace");
    mv.q_capacity = 2*nemo::width;
    if (mv.paired_decode(b, 2, shared.data, routed.data, result))
        throw std::runtime_error("paired FFN accepted multiple tokens");
    nemo::route_logits<<<nemo::experts/4,dim3(32,4)>>>(routed.data, router.data, logits.data);
    check(cudaDeviceSynchronize());
    for (bool route : {false, true}) {
        std::copy_n(x, nemo::width, shared.data);
        check(cudaMemset(result, 0xff, 24*sizeof(float)));
        if (!mv.paired_decode(b, 1, shared.data, routed.data, result, route ? scores.data : nullptr))
            throw std::runtime_error("expected paired FFN");
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref, result, 24*sizeof(float)) || std::memcmp(expected.data, shared.data, 8*sizeof(float)) ||
            (route && std::memcmp(logits.data, scores.data, nemo::experts*sizeof(float))))
            throw std::runtime_error("paired FFN or router logits differ");
    }
    b.compress.type = 8;
    if (mv.paired_decode(b, 1, x, routed.data, result)) throw std::runtime_error("paired mixed FFN");
}
#endif

// Shared Q6_K / Q8_0 inputs, including a partial tile and a six-block Q6_K
// row. Compare every output bit with a fresh quantization for each projection.
void shared_input_test(int cols) {
    constexpr int rows = 32;
#ifdef STRATA_USE_HIP
    constexpr int batch = 512;
#else
    constexpr int batch = 33;
#endif
    const size_t q6_bytes = size_t(rows)*cols/256*210, q8_bytes = size_t(rows)*cols/32*34;
    Buffer<uint8_t> data(q6_bytes + q8_bytes);
    Buffer<float> x(cols*batch), ref(rows*batch*2), result(rows*batch*2);
    const size_t capacity = size_t(cols)*(batch + (batch+15)/16*16);
    Buffer<int8_t> q(capacity);
    Buffer<half> scales(capacity/32);
#ifdef STRATA_USE_HIP
    int device = 0;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&props, device));
    const bool wmma = (std::string(props.gcnArchName).starts_with("gfx1201") || std::string(props.gcnArchName).starts_with("gfx1151"));
    const size_t weight_bytes = size_t(rows)*cols*5/4;
    Buffer<uint8_t> scratch(weight_bytes);
#endif
    std::mt19937 rng(71);
    for (size_t j = 0; j < q6_bytes + q8_bytes; ++j) data.data[j] = rng();
    for (size_t j = 208; j < q6_bytes; j += 210)
        *reinterpret_cast<half*>(data.data+j) = __float2half((rng()%127 + 1)/4096.f);
    for (size_t j = q6_bytes; j < q6_bytes + q8_bytes; j += 34)
        *reinterpret_cast<half*>(data.data+j) = __float2half((rng()%127 + 1)/4096.f);
    for (int i = 0; i < cols*batch; ++i) x.data[i] = (int(rng()%2049) - 1024)/317.f;
    nemo::Weight q6{data.data, 14, cols, rows, 1, q6_bytes};
    nemo::Weight q8{data.data + q6_bytes, 8, cols, rows, 1, q8_bytes};
    nemo::Projections mv{q.data, scales.data};
    for (int n : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33
#ifdef STRATA_USE_HIP
                  , 383, 384, 385, 401, 495, 511, batch
#endif
                  }) {
#ifdef STRATA_USE_HIP
        mv.fast_decode = false;
        mv.verifying = false;
#endif
        mv(q6, x.data, ref.data, n);
        mv(q8, x.data, ref.data + n*rows, n);
#ifdef STRATA_USE_HIP
        mv.fast_decode = true;
        mv.verifying = n >= 2 && n <= 4;
#endif
        auto input = mv.prepare(x.data, cols, n);
        input(q6, result.data);
        input(q8, result.data + n*rows);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref.data, result.data, 2*n*rows*sizeof(float)))
            throw std::runtime_error("shared input projection differs");
#ifdef STRATA_USE_HIP
        if (wmma && n >= 8) {
            // Exact fit for the original and transposed views. The intervening
            // Q8_0 uses the original view and the second Q6_K reuses the tile.
            mv.q_capacity = size_t(cols)*(n + (n+15)/16*16);
            mv.weight_scratch = scratch.data;
            mv.weight_capacity = weight_bytes;
            check(cudaMemset(scratch.data, 0xff, weight_bytes));
            auto tiled = mv.prepare(x.data, cols, n);
            check(cudaMemset(result.data, 0xff, 2*n*rows*sizeof(float)));
            tiled(q6, result.data);
            tiled(q8, result.data + n*rows);
            check(cudaDeviceSynchronize());
            if (std::memcmp(ref.data, result.data, 2*n*rows*sizeof(float)))
                throw std::runtime_error("WMMA mixed projection differs");
            auto untouched = [&] {
                return std::all_of(scratch.data, scratch.data+weight_bytes, [](uint8_t v) { return v == 255; });
            };
            if (untouched() != (n < 384)) throw std::runtime_error("unexpected Q6_K packing decision");
            // A one-byte short workspace must use the original weight layout
            // even when the transposed activation is already available.
            mv.weight_capacity = weight_bytes-1;
            check(cudaMemset(scratch.data, 0xff, weight_bytes));
            check(cudaMemset(result.data, 0xff, n*rows*sizeof(float)));
            tiled(q6, result.data);
            check(cudaDeviceSynchronize());
            if (!untouched() || std::memcmp(ref.data, result.data, n*rows*sizeof(float)))
                throw std::runtime_error("WMMA shared projection differs");
            mv.q_capacity = 0;
        }
#endif
        if (n == 1) {
            // Tile 8 with a single live token exercises the generic Q6_K path.
            nemo::project<14,8><<<dim3(rows/4,1),dim3(32,4)>>>(
                q6.data, cols, rows, q6_bytes/rows, q.data, scales.data, result.data, 1, nullptr, 1);
            check(cudaDeviceSynchronize());
            if (std::memcmp(ref.data, result.data, rows*sizeof(float)))
                throw std::runtime_error("Q6_K decode differs from generic projection");
#ifdef STRATA_USE_HIP
            if (cols == nemo::width) grouped_projection_test(mv, q6, q8, x.data, ref.data, result.data);
            auto residual = [&]<int Cols>() {
                if (!wmma || cols != Cols) return;
                Buffer<float3> separate(rows), fused(rows);
                Buffer<half> mix(9);
                auto sample = [&] { return (int(rng()%2049)-1024)/317.f; };
                for (int i = 0; i < 9; ++i) mix.data[i] = __float2half(sample());
                for (int i = 0; i < rows; ++i)
                    separate.data[i] = fused.data[i] = make_float3(sample(),sample(),sample());
                const float* shared = Cols == nemo::latent ? x.data+3 : nullptr;
                nemo::write_streams<<<1,rows>>>(separate.data, mix.data, x.data,
                    shared ? shared : ref.data, shared ? ref.data : nullptr);
                nemo::project_dense_residual<Cols,1,14><<<rows/4,dim3(32,4)>>>(
                    q6.data, q.data, scales.data, fused.data, reinterpret_cast<const uint8_t*>(mix.data), 1, x.data, shared);
                check(cudaDeviceSynchronize());
                if (std::memcmp(separate.data, fused.data, rows*sizeof(float3)))
                    throw std::runtime_error("fused Q6_K residual differs");
            };
            residual.template operator()<nemo::latent>();
            residual.template operator()<1536>();
            residual.template operator()<nemo::hidden>();
            residual.template operator()<12288>();
#endif
        }
    }
}

void index_test() {
    constexpr int stride = 131072;
    Buffer<float> scores(stride);
    Buffer<int> ids(nemo::index_limit);
    std::mt19937 rng(13);
    for (int n : {2049, 2055, 3329, 4096, 4100, 65537, stride}) {
        for (int bins : {1, 21, 1000000}) {
            for (int j = 0; j < n; ++j) scores.data[j] = int(rng()%bins) - bins/2;
            nemo::index_keys<<<1,256>>>(scores.data, ids.data, n-1, stride);
            check(cudaDeviceSynchronize());
            std::vector<int> expected(n);
            std::iota(expected.begin(), expected.end(), 0);
            std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) {
                return scores.data[a] > scores.data[b];
            });
            expected.resize(nemo::index_limit);
            std::sort(expected.begin(), expected.end());
            if (!std::equal(expected.begin(), expected.end(), ids.data))
                throw std::runtime_error("incorrect sparse attention mask");
        }
    }
}

#ifdef STRATA_USE_HIP
void check_index_scores(int stride, int queries, int tail) {
    constexpr int first = 5;
    const int pos = stride-queries-tail;
    Buffer<float> q((queries+first)*512), weights((queries+first)*4);
    Buffer<half> kv(stride*640);
    Buffer<float> reference(queries*stride), tiled(queries*stride);
    std::mt19937 rng(71);
    auto sample = [&] { return (int(rng()%2049)-1024)/317.f; };
    for (int i = 0; i < (queries+first)*512; ++i) q.data[i] = sample();
    for (int i = 0; i < (queries+first)*4; ++i) weights.data[i] = sample();
    for (int i = 0; i < stride; ++i)
        for (int j = 512; j < 640; ++j) kv.data[i*640+j] = __float2half(sample());
    check(cudaMemset(reference.data, 0xff, queries*stride*sizeof(float)));
    check(cudaMemset(tiled.data, 0xff, queries*stride*sizeof(float)));
    nemo::index_scores<<<dim3((stride+7)/8,queries),dim3(32,8)>>>(
        q.data+first*512, weights.data+first*4, kv.data, reference.data, pos, stride);
    nemo::score_index_tile(q.data+first*512, weights.data+first*4, kv.data, tiled.data,
                           pos, stride, queries, nullptr);
    check(cudaDeviceSynchronize());
    if (std::memcmp(reference.data, tiled.data, queries*stride*sizeof(float)))
        throw std::runtime_error("tiled index scores differ");
}

void index_score_test() {
    // Include a split batch whose visible prefix ends before its stride.
    // The byte comparison also checks untouched causal and tail sentinels.
    check_index_scores(2051, 6, 0);
    check_index_scores(16417, 13, 0);
    check_index_scores(65536, 320, 192);
    check_index_scores(256000, 81, 0);
}

void cached_index_test() {
    constexpr int stride = 332800, batch = 5;
    Buffer<float> scores(batch*stride);
    Buffer<int> ref(batch*nemo::index_limit), result(batch*nemo::index_limit);
    Buffer<nemo::IndexScratch> scratch(1);
    std::mt19937 rng(37);
    for (int bins : {1, 17, 1000000}) {
        for (int i = 0; i < batch*stride; ++i)
            scores.data[i] = int(rng()%bins) - bins/2;
        // Include ties across the cutoff, both signed zeros and incomplete rows.
        for (int i = 0; i < stride; i += 29) scores.data[i] = -0.f;
        for (int n : {2049, 2053, 2713, 4096, 4097, 8192, 8193, 16384, 16385, 32769, 49120, 256000, stride}) {
            for (int tokens : {1, batch}) {
                const int size = tokens*nemo::index_limit;
                std::fill_n(ref.data, size, -1);
                std::fill_n(result.data, size, -1);
                nemo::index_keys<<<tokens,256>>>(scores.data, ref.data, n-tokens, stride);
                nemo::select_keys(scores.data, result.data, n-tokens, stride, tokens);
                check(cudaDeviceSynchronize());
                if (!std::equal(ref.data, ref.data+size, result.data))
                    throw std::runtime_error("cached index selection differs at " + std::to_string(n));
                if (tokens == 1 && n > nemo::IndexScratch::threshold && n <= nemo::IndexScratch::limit) {
                    std::fill_n(result.data, size, -1);
                    nemo::select_decode(scores.data, result.data, scratch.data, n, nullptr, nullptr);
                    check(cudaDeviceSynchronize());
                    if (!std::equal(ref.data, ref.data+size, result.data))
                        throw std::runtime_error("parallel index selection differs at " + std::to_string(n));
                }
            }
        }
    }
}

void decode_index_test(int rows) {
    constexpr int stride = nemo::IndexScratch::limit;
    Buffer<half> kv(stride*640);
    Buffer<float> query(rows*512), weights(rows*4), scores(rows*stride), reference(rows*stride);
    Buffer<int> ids(rows*nemo::index_limit), ref(rows*nemo::index_limit), position(rows);
    Buffer<nemo::IndexScratch> scratch(rows);
    std::mt19937 rng(217);
    auto sample = [&] { return (int(rng()%2049)-1024)/317.f; };
    for (int i = 0; i < stride; ++i)
        for (int j = 512; j < 640; ++j) kv.data[i*640+j] = __float2half(sample());
    std::generate_n(query.data, rows*512, sample);
    std::generate_n(weights.data, rows*4, sample);

    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    nemo::index_scores_decode<<<dim3(512,rows),256,0,stream>>>(query.data, weights.data, kv.data,
                                                   scores.data, stride, position.data);
    nemo::select_decode(scores.data, ids.data, scratch.data, stride, stream, position.data, rows);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    for (int n : {32769, 65536, 65537, stride, 32771}) {
        for (int i = 0; i < rows; ++i) position.data[i] = n-rows+i;
        // A shorter replay must ignore stale histograms and out-of-range keys.
        if (n == 32771) std::fill_n(weights.data, rows*4, 0.f);
        std::fill_n(scores.data, rows*stride, 1.e30f);
        std::fill_n(reference.data, rows*stride, 1.e30f);
        check(cudaGraphLaunch(exec, nullptr));
        nemo::score_index_rows(query.data, weights.data, kv.data, reference.data, n-rows, stride, rows, nullptr, nullptr);
        nemo::index_keys<<<rows,256>>>(reference.data, ref.data, n-rows, stride);
        check(cudaDeviceSynchronize());
        if (std::memcmp(scores.data, reference.data, rows*stride*sizeof(float)) ||
            !std::equal(ref.data, ref.data+rows*nemo::index_limit, ids.data))
            throw std::runtime_error("decode index graph differs at " + std::to_string(n));
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(stream));
}

void graph_index_test() {
    constexpr int stride = 256000, rows = 4;
    Buffer<half> kv(stride*640);
    Buffer<float> query(rows*512), weights(rows*4), scores(rows*stride);
    Buffer<int> ids(rows*nemo::index_limit), ref(rows*nemo::index_limit), position(rows);
    std::fill_n(query.data, rows*512, 0.f);
    std::fill_n(weights.data, rows*4, 1.f);
    check(cudaMemset(kv.data, 0, stride*640*sizeof(half)));
    check(cudaDeviceSynchronize());
    // Include repeated scores at the cutoff and a fully tied query.
    for (int i = 0; i < stride; ++i) kv.data[i*640+512] = __float2half(float(i%31));
    for (int i = 1; i < rows; ++i) query.data[i*512] = float(i);

    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    // Simulate a workspace that can process only two verification rows at once.
    for (int i = 0; i < rows; i += 2) {
        nemo::score_index_rows(query.data+i*512, weights.data+i*4, kv.data, scores.data+i*stride,
                               0, stride, 2, stream, position.data+i);
        nemo::select_keys(scores.data+i*stride, ids.data+i*nemo::index_limit,
                          0, stride, 2, stream, position.data+i);
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    for (int n : {16385, 65537, stride, 32771}) {
        std::iota(position.data, position.data+rows, n-rows);
        // Future keys would win selection if replay used the captured bound.
        std::fill_n(scores.data, rows*stride, 1000.f);
        check(cudaGraphLaunch(exec, nullptr));
        nemo::index_keys<<<rows,256>>>(scores.data, ref.data, n-rows, stride);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < rows; ++t)
            for (int p = 0; p < stride; ++p)
                if (scores.data[t*stride+p] != (p <= position.data[t] ? float(t*(p%31)) : 1000.f))
                    throw std::runtime_error("graph score outside causal prefix");
        if (!std::equal(ref.data, ref.data+rows*nemo::index_limit, ids.data))
            throw std::runtime_error("graph index selection differs at " + std::to_string(n));
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(stream));
}

void attention_prefill_test() {
    constexpr int context = 65536, batch = 512, channels = 16*256;
    Buffer<float> query(batch*channels), ref(batch*channels), result(batch*channels);
    Buffer<float> scratch(batch*16*(nemo::index_limit+1));
    Buffer<half> kv(context*640);
    Buffer<int> ids(batch*nemo::index_limit);
    std::mt19937 rng(113);
    auto sample = [&] { return (int(rng()%2049)-1024)/317.f; };
    for (int i = 0; i < context*640; ++i) kv.data[i] = __float2half(sample());
    for (int i = 0; i < batch*channels; ++i)
        query.data[i] = i%channels < 256 ? 0.f : sample();
    for (auto [pos, n] : {std::pair{0,37}, {513,129}, {2040,17}, {2048,8}, {2713,37}, {context-batch,batch}}) {
        for (int t = 0; t < n; ++t) {
            // Select a different sorted subset per query including its last key.
            int visible = pos+t+1;
            for (int k = 0; k < nemo::index_limit; ++k)
                ids.data[t*nemo::index_limit+k] = (k+1)*visible/nemo::index_limit-1;
        }
        nemo::attention<<<dim3(16,n),256>>>(query.data, kv.data, ids.data, pos, ref.data);
        nemo::attention_prefill(query.data, kv.data, ids.data, pos, n, scratch.data, result.data, nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref.data, result.data, n*channels*sizeof(float)))
            throw std::runtime_error("prefill attention differs at " + std::to_string(pos));
    }
}

void split_kv_test() {
    constexpr int context = 4096, channels = 16*256;
    Buffer<float> query(channels), dots(16*nemo::index_limit), ref(channels), result(channels);
    Buffer<half> kv(context*640), values(nemo::index_limit*256);
    Buffer<int> ids(nemo::index_limit);
    Buffer<int> position(1);
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    nemo::split_kv_decode(query.data, kv.data, ids.data, nemo::index_limit, dots.data, values.data,
                          result.data, stream, position.data);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    std::mt19937 rng(29);
    for (int i = 0; i < context*640; ++i)
        kv.data[i] = __float2half((int(rng()%2049)-1024)/333.f);
    for (int n : {32, 33, 63, 64, 65, 127, 256, 511, 870, 1024, 2047, 2048, 2049, 2713, 4096}) {
        for (int i = 0; i < channels; ++i)
            query.data[i] = i < 256 ? 0.f : (int(rng()%2049)-1024)/500.f;
        // The zero head exercises ties. Include the last visible row and
        // leave holes in the selected rows above the sparse threshold.
        for (int i = 0; i < nemo::index_limit; ++i)
            ids.data[i] = n > nemo::index_limit ? (i+1)*n/nemo::index_limit-1 : 0;
        nemo::attention<<<dim3(16,1),256>>>(query.data, kv.data, ids.data, n-1, ref.data);
        nemo::split_kv_decode(query.data, kv.data, ids.data, n, dots.data, values.data, result.data);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref.data, result.data, channels*sizeof(float)))
            throw std::runtime_error("split KV attention differs at " + std::to_string(n));
        if (n <= nemo::index_limit) {
            *position.data = n-1;
            std::fill_n(result.data, channels, 0.f);
            check(cudaGraphLaunch(exec, nullptr));
            check(cudaDeviceSynchronize());
            if (std::memcmp(ref.data, result.data, channels*sizeof(float)))
                throw std::runtime_error("replayed attention differs at " + std::to_string(n));
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(stream));
}

template<int N>
void route_decode_test() {
    using namespace nemo;
    constexpr int stride = hidden/256*210;
    Buffer<uint8_t> slots(experts*12), down(width*stride);
    Buffer<float> scores(N*experts), bias(experts), ref(N*width), result(N*width);
    Buffer<float> weights(N*selected), expected_weights(N*selected);
    Buffer<int> ids(N*selected), expected_ids(N*selected);
    Buffer<const uint8_t*> pointers(2*N*selected), expected_ptrs(2*N*selected);
    Buffer<int8_t> q(N*hidden);
    Buffer<half> scales(N*hidden/32);
    std::mt19937 rng(77);
    for (int i = 0; i < width*stride; ++i) down.data[i] = rng();
    for (int j = 208; j < width*stride; j += 210)
        *reinterpret_cast<half*>(down.data+j) = __float2half((rng()%127+1)/4096.f);
    for (int i = 0; i < N*hidden; ++i) q.data[i] = int(rng()%255)-127;
    for (int i = 0; i < N*hidden/32; ++i) scales.data[i] = __float2half((rng()%127+1)/512.f);
    for (int t = 0; t < N; ++t)
        project<14,1><<<width/4,dim3(32,4)>>>(down.data, hidden, width, stride, q.data+t*hidden,
            scales.data+t*hidden/32, ref.data+t*width, 1, nullptr, 1);
    check(cudaDeviceSynchronize());
    DecodeRoutes routes{scores.data, bias.data, 3.16f, ids.data, weights.data, pointers.data, slots.data, 4, 8};
    for (int trial = 0; trial < 32; ++trial) {
        for (int i = 0; i < experts; ++i) {
            scores.data[i] = (int(rng()%2049)-1024)/317.f;
            bias.data[i] = (int(rng()%513)-256)/1024.f;
            // Ties within a lane, across waves, and with distinct unbiased probabilities.
            if (trial == 0) scores.data[i] = bias.data[i] = 0;
            if (trial == 1) {
                scores.data[i] = 0.f;
                bias.data[i] = i%47 ? -2.f : 2.f; // Eleven tied winners across all four waves.
            }
            if (trial == 2) scores.data[i] = -20.f; // Exercise the normalization floor.
            if (trial == 3) {
                scores.data[i] = i%2 ? 100.f : 0.f;
                bias.data[i] = i%2 ? -.5f : 0.f;
            }
        }
        for (int i = experts; i < N*experts; ++i) scores.data[i] = (int(rng()%2049)-1024)/317.f;
        choose<<<N,experts>>>(scores.data, bias.data, routes.scale, expected_ids.data, expected_weights.data);
        resident_routes<<<1,128>>>(expected_ids.data, expected_ptrs.data, slots.data, 4, 8, N*selected);
        project_router_down<N><<<N+width/4,dim3(32,4)>>>(down.data, q.data, scales.data, result.data, routes);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref.data, result.data, N*width*sizeof(float)) ||
            std::memcmp(ids.data, expected_ids.data, N*selected*sizeof(int)) ||
            std::memcmp(weights.data, expected_weights.data, N*selected*sizeof(float)) ||
            !std::equal(pointers.data, pointers.data+2*N*selected, expected_ptrs.data))
            throw std::runtime_error("decode router differs at trial " + std::to_string(trial));
    }
}

void route_prefill_test() {
    using namespace nemo;
    constexpr int batch = 512;
    Buffer<float> x(batch*width), w(experts*width), bias(experts);
    Buffer<float> ref(batch*experts), result(batch*experts + (experts+batch)*width + 1);
    Buffer<int> ids(batch*selected), expected_ids(batch*selected);
    Buffer<float> weights(batch*selected), expected_weights(batch*selected);
    std::mt19937 rng(37);
    for (int i = 0; i < batch*width; ++i) x.data[i] = (int(rng()%2049)-1024)/1997.f;
    for (int i = 0; i < experts*width; ++i) w.data[i] = (int(rng()%2049)-1024)/7373.f;
    // Include a tied token and identical rows on opposite sides of a tile.
    std::fill_n(x.data, width, 0.f);
    std::copy_n(w.data + 7*width, width, w.data + 8*width);
    for (int i = 0; i < experts; ++i) bias.data[i] = i == 7 || i == 8 ? 1.f : 0.f;
    for (int n : {8, 11, 31, 32, 37, 127, 128, 129, 135, 512}) {
        route_logits<<<dim3(experts/4,n),dim3(32,4)>>>(x.data, w.data, ref.data);
        choose<<<n,experts>>>(ref.data, bias.data, 3.16f, expected_ids.data, expected_weights.data);
        const int capacity = n*experts + (experts+(n+7)/8*8)*width;
        for (int limit : {capacity, n*experts}) {
            check(cudaMemset(result.data, 0xff, (limit+1)*sizeof(float)));
            route_prefill(x.data, w.data, result.data, limit, n, nullptr);
            choose<<<n,experts>>>(result.data, bias.data, 3.16f, ids.data, weights.data);
            check(cudaDeviceSynchronize());
            if (!std::isnan(result.data[limit]) ||
                std::memcmp(result.data, ref.data, n*experts*sizeof(float)) ||
                std::memcmp(ids.data, expected_ids.data, n*selected*sizeof(int)) ||
                std::memcmp(weights.data, expected_weights.data, n*selected*sizeof(float)))
                throw std::runtime_error("batched routing differs at " + std::to_string(n));
        }
    }
    Buffer<uint16_t> compact(experts*width);
    for (int i = 0; i < experts*width; ++i) {
        uint32_t bits;
        std::memcpy(&bits, w.data+i, sizeof(bits));
        compact.data[i] = bits >> 16;
        bits &= 0xffff0000u;
        std::memcpy(w.data+i, &bits, sizeof(bits));
    }
    for (int n : {11, 37, 129}) {
        route_logits<<<dim3(experts/4,n),dim3(32,4)>>>(x.data, w.data, ref.data);
        route_prefill(x.data, compact.data, result.data, batch*experts + (experts+batch)*width, n, nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(result.data, ref.data, n*experts*sizeof(float)))
            throw std::runtime_error("compact router differs");
    }
}
#endif

void route_test() {
    Buffer<float> scores(nemo::experts), bias(nemo::experts), weights(nemo::selected);
    Buffer<int> ids(nemo::selected);
    for (int j = 0; j < nemo::experts; ++j) {
        scores.data[j] = 0;
        bias.data[j] = j % 53 == 0 ? 1 : 0;
    }
    nemo::choose<<<1,nemo::experts>>>(scores.data, bias.data, 3.16f, ids.data, weights.data);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < nemo::selected; ++i)
        if (ids.data[i] != i*53 || std::abs(weights.data[i]-.316f) > 1e-6f)
            throw std::runtime_error("incorrect router tie break or biased probability");
}

void resident_test() {
    constexpr int count = 13*nemo::selected;
    Buffer<int> ids(count);
    Buffer<uint8_t> slots(nemo::experts*12);
    Buffer<const uint8_t*> pointers(2*count);
    for (int i = 0; i < count; ++i) ids.data[i] = (i*511) % nemo::experts;
    nemo::resident_routes<<<2,128>>>(ids.data, pointers.data, slots.data, 4, 8, count);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) {
        const int id = ids.data[i];
        if (pointers.data[i] != slots.data + id*4 ||
            pointers.data[count+i] != slots.data + nemo::experts*4 + id*8)
            throw std::runtime_error("incorrect resident expert addresses");
    }
}

#ifdef STRATA_USE_HIP
void prefill_recurrent_test() {
    constexpr int n = 513, channels = nemo::channels, heads = nemo::heads;
    Buffer<float> q(n*nemo::width), k(n*9216), v(n*4608), filter(channels*4);
    Buffer<float> history(3*channels), copy(3*channels), ref(n*channels), mixed(n*channels);
    Buffer<float> a(n*heads), b(n*heads*3), ga(n*heads), gb(n*heads*3);
    Buffer<float> dt(heads), decay(heads), gate(n*1536), y(n*1536), out(n*1536);
    Buffer<float> state(nemo::state_size), saved(nemo::state_size);
    std::mt19937 rng(418);
    auto fill = [&](float* p, int count) {
        for (int i = 0; i < count; ++i) p[i] = (int(rng()%201)-100)*.001f;
    };
    fill(q.data, n*nemo::width);
    fill(k.data, n*9216);
    fill(v.data, n*4608);
    fill(filter.data, channels*4);
    fill(a.data, n*heads);
    fill(b.data, n*heads*3);
    fill(dt.data, heads);
    fill(decay.data, heads);
    fill(gate.data, n*1536);
    fill(history.data, 3*channels);
    fill(state.data, nemo::state_size);
    std::copy_n(history.data, 3*channels, copy.data);
    std::copy_n(state.data, nemo::state_size, saved.data);
    for (int tokens : {8, 9, 15, 16, 511, 512, 513}) {
        std::copy_n(a.data, tokens*heads, ga.data);
        std::copy_n(b.data, tokens*heads*3, gb.data);
        nemo::convolution<<<channels/256,256>>>(history.data, filter.data, q.data, k.data, v.data, ref.data, tokens);
        nemo::l2_queries_keys<<<dim3(heads*4,tokens),128>>>(ref.data);
        constexpr int tile = nemo::conv_tile;
        nemo::prefill_conv<<<dim3(channels/128+tile,(tokens+tile-1)/tile),128>>>(
            copy.data, filter.data, q.data, k.data, v.data, mixed.data, tokens, ga.data, gb.data, dt.data, decay.data);
        nemo::recurrent<<<dim3(heads,16),dim3(32,4)>>>(state.data, ref.data, a.data, b.data, dt.data,
            decay.data, gate.data, y.data, tokens);
        nemo::recurrent<true><<<dim3(heads,16),dim3(32,4)>>>(saved.data, mixed.data, ga.data, gb.data,
            nullptr, nullptr, gate.data, out.data, tokens);
        check(cudaDeviceSynchronize());
        if (std::memcmp(history.data, copy.data, 3*channels*sizeof(float)) ||
            std::memcmp(ref.data, mixed.data, tokens*channels*sizeof(float)))
            throw std::runtime_error("tiled GDP convolution differs");
        if (std::memcmp(state.data, saved.data, nemo::state_size*sizeof(float)) ||
            std::memcmp(y.data, out.data, tokens*1536*sizeof(float)))
            throw std::runtime_error("prepared GDP gates differ");
    }
}

void recurrent_quant_test() {
    constexpr int size = nemo::state_size, stride = size + 256, rows = 8;
    Buffer<float> state(size), copy(size), history(rows*stride), saved(rows*stride);
    Buffer<float> mixed(rows*nemo::channels), a(rows*nemo::heads), b(rows*nemo::heads*3);
    Buffer<float> dt(nemo::heads), decay(nemo::heads), gate(rows*1536), y(rows*1536), weight(1536);
    Buffer<int8_t> ref(rows*1536 + 64), got(rows*1536 + 64);
    Buffer<half> scales(rows*48 + 16), fused(rows*48 + 16);
    std::mt19937 rng(847);
    auto fill = [&](float* p, int count) {
        for (int i = 0; i < count; ++i) p[i] = (int(rng()%201)-100)*.001f;
    };
    fill(mixed.data, rows*nemo::channels);
    fill(a.data, rows*nemo::heads);
    fill(b.data, rows*nemo::heads*3);
    fill(dt.data, nemo::heads);
    fill(decay.data, nemo::heads);
    fill(gate.data, rows*1536);
    fill(weight.data, 1536);
    std::fill_n(gate.data, 64, 0.0f);
    for (int n = 1; n <= rows; ++n) {
        fill(state.data, size);
        std::copy_n(state.data, size, copy.data);
        for (auto* p : {history.data, saved.data}) std::fill_n(p, rows*stride, -123.0f);
        for (auto* p : {ref.data, got.data}) std::fill_n(p, rows*1536 + 64, -128);
        for (auto* p : {scales.data, fused.data}) std::fill_n(p, rows*48 + 16, __float2half(-1.0f));
        nemo::recurrent<<<dim3(nemo::heads,16), dim3(32,4)>>>(state.data, mixed.data, a.data, b.data,
            dt.data, decay.data, gate.data, y.data, n, n > 1 ? history.data : nullptr, stride);
        nemo::norm_heads<true><<<n*nemo::heads,64>>>(y.data, weight.data, ref.data, scales.data);
        nemo::recurrent_quant<<<nemo::heads,1024>>>(copy.data, mixed.data, a.data, b.data, dt.data,
            decay.data, gate.data, weight.data, got.data, fused.data, n, n > 1 ? saved.data : nullptr, stride);
        check(cudaDeviceSynchronize());
        if (std::memcmp(state.data, copy.data, size*sizeof(float)) ||
            std::memcmp(history.data, saved.data, rows*stride*sizeof(float)))
            throw std::runtime_error("fused GDP changed recurrent state or rollback history");
        if (std::memcmp(ref.data, got.data, rows*1536 + 64) ||
            std::memcmp(scales.data, fused.data, (rows*48 + 16)*sizeof(half)))
            throw std::runtime_error("fused GDP changed quantized output or scales");
    }
}
#endif

void recurrent_test() {
    constexpr int n = 7;
    Buffer<float> state(nemo::state_size), mixed(n*nemo::channels), a(n*nemo::heads), b(n*nemo::heads*3);
    Buffer<float> dt(nemo::heads), decay(nemo::heads), gate(n*1536), y(n*1536);
    std::mt19937 rng(5);
    auto fill = [&](float* p, int count) {
        for (int i = 0; i < count; ++i) p[i] = (int(rng()%201)-100)*.001f;
    };
    fill(state.data, nemo::state_size);
    fill(mixed.data, n*nemo::channels);
    fill(a.data, n*nemo::heads);
    fill(b.data, n*nemo::heads*3);
    fill(dt.data, nemo::heads);
    fill(decay.data, nemo::heads);
    fill(gate.data, n*1536);
    std::vector<double> ref(state.data, state.data + nemo::state_size);
    auto run = [&](int start, int count) {
        nemo::recurrent<<<dim3(nemo::heads,16), dim3(32,4)>>>(
            state.data, mixed.data+start*nemo::channels, a.data+start*nemo::heads, b.data+start*nemo::heads*3,
            dt.data, decay.data, gate.data+start*1536, y.data+start*1536, count);
    };
    run(0, 3);
    run(3, n-3);
    check(cudaDeviceSynchronize());
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < 1536; ++j) {
            const int h = j/64;
            const float* q = mixed.data + t*nemo::channels + h*128;
            double* s = ref.data() + j*128;
            double g = std::exp(decay.data[h] * std::log1p(std::exp(a.data[t*24+h] + dt.data[h])));
            for (int i = 0; i < 128; ++i) s[i] *= g;
            for (int step = 0; step < 3; ++step) {
                const float* k = q + (step+1)*nemo::width;
                double v = mixed.data[t*nemo::channels+4*nemo::width+step*1536+j];
                double delta = (v - std::inner_product(k,k+128,s,0.0)) / (1 + std::exp(-b.data[(3*t+step)*24+h]));
                for (int i = 0; i < 128; ++i) s[i] += delta*k[i];
            }
            double z = gate.data[t*1536+j];
            double target = std::inner_product(q,q+128,s,0.0) / std::sqrt(128.) * z / (1+std::exp(-z));
            if (!(std::abs(y.data[t*1536+j] - target) < 1e-7)) throw std::runtime_error("incorrect GDP output");
        }
    }
    for (int i = 0; i < nemo::state_size; ++i)
        if (!(std::abs(state.data[i]-ref[i]) < 1e-6)) throw std::runtime_error("incorrect GDP state");
}

#ifndef STRATA_USE_HIP
void sparse_w2_case(int type, int rows, int cols, int experts_batch) {
    const int blk_bytes = nemo::sparse_w2_detail::row_block_bytes(type);
    const int scale_off = (type == 10) ? 80 : 0;
    const size_t raw_stride = size_t(rows) * size_t(cols / 256) * size_t(blk_bytes);
    const size_t col_stride = nemo::sparse_w2_bytes(type, rows, cols);

    Buffer<uint8_t> raw(raw_stride * size_t(experts_batch));
    Buffer<uint8_t> col_gpu(col_stride * size_t(experts_batch));
    Buffer<const uint8_t*> routes(static_cast<size_t>(experts_batch));
    Buffer<float> x(size_t(experts_batch) * size_t(cols));
    Buffer<float> y1(size_t(experts_batch) * size_t(rows));
    Buffer<float> y2(size_t(experts_batch) * size_t(rows));

    uint32_t state = uint32_t(type * 7919 + rows * 31 + cols);
    for (size_t j = 0; j < raw_stride * size_t(experts_batch); ++j) {
        state = 1664525u * state + 1013904223u;
        raw.data[j] = static_cast<uint8_t>(state >> 24);
    }
    for (int e = 0; e < experts_batch; ++e) {
        uint8_t* raw_e = raw.data + size_t(e) * raw_stride;
        for (size_t j = 0; j < raw_stride; j += size_t(blk_bytes)) {
            auto* d = reinterpret_cast<half*>(raw_e + j + scale_off);
            d[0] = __float2half(1.f / 1024.f);
            if (type == 10) d[1] = __float2half(1.f / 512.f);
        }
        std::vector<uint8_t> col_host(col_stride);
        nemo::repack_w2_col_major(type, raw_e, col_host.data(), rows, cols);
        nemo::repack_w2_col_major_gpu(type, raw_e, col_gpu.data + size_t(e) * col_stride, rows, cols);
        check(cudaDeviceSynchronize());
        if (std::memcmp(col_host.data(), col_gpu.data + size_t(e) * col_stride, col_stride) != 0)
            throw std::runtime_error("GPU sparse W2 repacker mismatch vs host repacker");
        routes.data[e] = col_gpu.data + size_t(e) * col_stride;
    }

    std::mt19937 rng(uint32_t(type * 131 + rows));
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    std::uniform_real_distribution<float> act(0.05f, 3.0f);
    for (int e = 0; e < experts_batch; ++e) {
        float* xe = x.data + size_t(e) * size_t(cols);
        for (int c = 0; c < cols; ++c) {
            if (e == 0) {
                // All-zero input vector
                xe[c] = (c % 5 == 0) ? -0.0f : 0.0f;
            } else if (e == experts_batch - 1) {
                // 100% dense vector (prefill stress)
                const float f = 16.0f * std::tanh(act(rng) * 0.25f / 16.0f);
                xe[c] = f * f;
            } else {
                // Realistic 84%-zero ReLU^2 activation
                const float pre = (prob(rng) < 0.84f) ? -act(rng) : act(rng);
                const float f = 16.0f * std::tanh(std::max(pre, 0.0f) / 16.0f);
                xe[c] = f * f;
            }
        }
    }

    nemo::Weight w{col_gpu.data, type, cols, rows, experts_batch, col_stride};
    nemo::sparse_w2_project(w, x.data, y1.data, experts_batch, routes.data);
    nemo::sparse_w2_project(w, x.data, y2.data, experts_batch, routes.data);
    check(cudaDeviceSynchronize());

    // Determinism check: repeated runs must be bit-identical.
    if (std::memcmp(y1.data, y2.data, size_t(experts_batch) * size_t(rows) * sizeof(float)) != 0)
        throw std::runtime_error("non-deterministic sparse W2 GPU output");

    std::vector<double> ref(static_cast<size_t>(rows));
    std::vector<float> host_got(static_cast<size_t>(rows));
    for (int e = 0; e < experts_batch; ++e) {
        const uint8_t* raw_e = raw.data + size_t(e) * raw_stride;
        const uint8_t* col_e = col_gpu.data + size_t(e) * col_stride;
        const float* xe = x.data + size_t(e) * size_t(cols);
        const float* ye = y1.data + size_t(e) * size_t(rows);
        nemo::dense_w2_gemv_host_fp64(type, raw_e, rows, cols, xe, ref.data());
        nemo::sparse_w2_gemv_host(type, col_e, rows, cols, xe, host_got.data());
        for (int r = 0; r < rows; ++r) {
            if (e == 0 && ye[r] != 0.0f)
                throw std::runtime_error("sparse W2 GPU all-zero input produced non-zero output");
            if (!(std::abs(double(ye[r]) - ref[size_t(r)]) < 1e-4)) {
                std::cerr << "sparse_w2 type=" << type << " rows=" << rows << " e=" << e << " r=" << r
                          << " got=" << ye[r] << " ref=" << ref[size_t(r)] << '\n';
                throw std::runtime_error("sparse W2 GPU parity vs FP64 exceeded 1e-4");
            }
            if (!(std::abs(ye[r] - host_got[size_t(r)]) < 1e-4f)) {
                std::cerr << "sparse_w2 host/gpu delta type=" << type << " got=" << ye[r]
                          << " host=" << host_got[size_t(r)] << '\n';
                throw std::runtime_error("sparse W2 GPU vs host sparse mismatch");
            }
        }
    }

    // A verify window or prompt chunk uses another warp split than a decode step. Every row must keep its bits,
    // also when the rows are scattered to other output slots.
    for (int copies : {2, 4, 8, 13}) {
        const int n = experts_batch * copies;
        Buffer<const uint8_t*> wide_routes(static_cast<size_t>(n));
        Buffer<int> slots(static_cast<size_t>(n));
        Buffer<float> wide_x(size_t(n) * size_t(cols)), wide_y(size_t(n) * size_t(rows));
        for (int i = 0; i < n; ++i) {
            wide_routes.data[i] = routes.data[i % experts_batch];
            slots.data[i] = n - 1 - i;
            std::memcpy(wide_x.data + size_t(i) * size_t(cols), x.data + size_t(i % experts_batch) * size_t(cols),
                        size_t(cols) * sizeof(float));
        }
        for (const int* out : {static_cast<const int*>(nullptr), static_cast<const int*>(slots.data)}) {
            nemo::sparse_w2_project(w, wide_x.data, wide_y.data, n, wide_routes.data, nullptr, out);
            check(cudaDeviceSynchronize());
            for (int i = 0; i < n; ++i)
                if (std::memcmp(wide_y.data + size_t(out ? out[i] : i) * size_t(rows),
                                y1.data + size_t(i % experts_batch) * size_t(rows), size_t(rows) * sizeof(float)))
                    throw std::runtime_error("sparse W2 GPU result depends on the batch size");
        }
    }

    // Also verify single-matrix (routes == nullptr) dispatch path.
    nemo::sparse_w2_project(w, x.data + cols, y2.data, 1, nullptr);
    check(cudaDeviceSynchronize());
    nemo::dense_w2_gemv_host_fp64(type, raw.data, rows, cols, x.data + cols, ref.data());
    for (int r = 0; r < rows; ++r)
        if (!(std::abs(double(y2.data[r]) - ref[size_t(r)]) < 1e-4))
            throw std::runtime_error("sparse W2 GPU single-matrix parity exceeded 1e-4");
}

void sparse_w2_test() {
    for (int type : {10, 16, 17, 18}) {
        sparse_w2_case(type, 7, 512, 3);
        sparse_w2_case(type, nemo::latent, nemo::hidden, nemo::selected);
    }
}

void mxfp4_projection_test() {
    constexpr int cols = 512;
    constexpr int rows = 4;
    const size_t row_stride = nemo::mxfp4::row_bytes(cols);
    Buffer<uint8_t> data(rows * row_stride);
    Buffer<float> x(cols * 3), y(rows * 3), y_f32(rows);
    Buffer<int8_t> q(cols * 3);
    Buffer<half> scales(cols * 3 / 32);
    uint32_t state = 39u;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            uint8_t* blk = data.data + r * row_stride + b * 17;
            state = 1664525u * state + 1013904223u;
            blk[0] = static_cast<uint8_t>(122 + ((state >> 24) % 9));
            for (int j = 0; j < 16; ++j) {
                state = 1664525u * state + 1013904223u;
                blk[1 + j] = static_cast<uint8_t>(state >> 24);
            }
        }
    }
    for (int t = 0; t < 3; ++t)
        for (int i = 0; i < cols; ++i)
            x.data[t * cols + i] = (i % 32 == 0 ? 127 : (i * 37 + 49 * t) % 255 - 127) * (0.25f * (1 << t));

    nemo::Weight w{data.data, 39, cols, rows, 1, rows * row_stride};
    nemo::Projections mv{q.data, scales.data};
    for (int batch : {3, 1}) {
        mv(w, x.data, y.data, batch);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < batch; ++t) {
            for (int r = 0; r < rows; ++r) {
                const double ref = nemo::mxfp4::dot_row_f64(data.data + r * row_stride, x.data + t * cols, cols);
                if (!(std::abs(double(y.data[t * rows + r]) - ref) < 1e-3 * (std::abs(ref) + 1.0)))
                    throw std::runtime_error("incorrect MXFP4 quantized projection");
            }
        }
    }

    // Direct FP32-activation GEMV kernel check.
    nemo::mxfp4::gemv_mxfp4_f32_kernel<<<dim3((rows + 3) / 4, 1), dim3(32, 4)>>>(
        data.data, cols, rows, row_stride, x.data, y_f32.data);
    check(cudaDeviceSynchronize());
    for (int r = 0; r < rows; ++r) {
        const double ref = nemo::mxfp4::dot_row_f64(data.data + r * row_stride, x.data, cols);
        if (!(std::abs(double(y_f32.data[r]) - ref) < 1e-4 * (std::abs(ref) + 1.0)))
            throw std::runtime_error("incorrect MXFP4 FP32 GEMV");
    }

    // Grouped multi-token prefill kernel check (3 tokens sharing one MXFP4 expert).
    Buffer<nemo::mxfp4::GroupedTile> tile(1);
    tile.data[0].w = data.data;
    tile.data[0].count = 3;
    for (int t = 0; t < 3; ++t) {
        tile.data[0].in_idx[t] = t;
        tile.data[0].out_slot[t] = 2 - t;
    }
    nemo::quantize<<<(3 * cols) / 256, 256>>>(x.data, q.data, scales.data, 3 * cols);
    nemo::mxfp4::project_mxfp4_grouped_kernel<<<dim3((rows + 3) / 4, 1), dim3(32, 4)>>>(
        tile.data, cols, rows, row_stride, q.data, scales.data, y.data);
    check(cudaDeviceSynchronize());
    for (int t = 0; t < 3; ++t) {
        const int slot = 2 - t;
        for (int r = 0; r < rows; ++r) {
            const double ref = nemo::mxfp4::dot_row_f64(data.data + r * row_stride, x.data + t * cols, cols);
            if (!(std::abs(double(y.data[slot * rows + r]) - ref) < 1e-3 * (std::abs(ref) + 1.0)))
                throw std::runtime_error("incorrect MXFP4 grouped prefill projection");
        }
    }
}

void doorbell_hybrid_parity_test() {
    // End-to-end GPU doorbell parity: 5 resident MXFP4 experts on GPU + 5 cold MXFP4 experts on CPU
    // through mapped HostDoorbell + DoorbellService vs 100% GPU-resident execution.
    constexpr int kExperts = 16;
    const size_t up_rb = nemo::mxfp4::row_bytes(nemo::latent);
    const size_t down_rb = nemo::mxfp4::row_bytes(nemo::hidden);
    const size_t up_stride = up_rb * nemo::hidden;
    const size_t down_stride = down_rb * nemo::latent;
    const size_t pair_bytes = up_stride + down_stride;

    std::mt19937 rng(1337);
    std::vector<uint8_t> host_up(kExperts * up_stride);
    std::vector<uint8_t> host_down(kExperts * down_stride);
    for (auto& b : host_up) b = static_cast<uint8_t>(rng());
    for (auto& b : host_down) b = static_cast<uint8_t>(rng());
    for (size_t off = 0; off < host_up.size(); off += 17) host_up[off] = 121;
    for (size_t off = 0; off < host_down.size(); off += 17) host_down[off] = 121;

    // Upload all 16 experts to VRAM slots (for resident reference and resident subset).
    Buffer<uint8_t> vram_slots(kExperts * pair_bytes);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(vram_slots.data + e * pair_bytes, host_up.data() + e * up_stride, up_stride);
        std::memcpy(vram_slots.data + e * pair_bytes + up_stride, host_down.data() + e * down_stride, down_stride);
    }

    Buffer<float> compressed(nemo::latent);
    for (int i = 0; i < nemo::latent; ++i) compressed.data[i] = (int(rng() % 201) - 100) * 0.005f;
    Buffer<int> routed_ids(nemo::selected), row_of(nemo::experts);
    const int chosen[nemo::selected] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::copy(chosen, chosen + nemo::selected, routed_ids.data);
    Buffer<float> up_buf(nemo::selected * nemo::hidden);
    Buffer<float> down_ref(nemo::selected * nemo::latent), down_hyb(nemo::selected * nemo::latent);
    Buffer<int8_t> q_buf(nemo::selected * nemo::hidden);
    Buffer<half> sc_buf(nemo::selected * nemo::hidden / 32);
    Buffer<nemo::MoeLayerPlan> plan(1);

    nemo::Weight w_up{nullptr, 39, nemo::latent, nemo::hidden, kExperts, up_stride};
    nemo::Weight w_down{nullptr, 39, nemo::hidden, nemo::latent, kExperts, down_stride};

    nemo::HostDoorbell* db_host = nullptr;
    nemo::HostDoorbell* db_dev = nullptr;
    check(cudaHostAlloc(&db_host, sizeof(nemo::HostDoorbell), cudaHostAllocMapped));
    std::memset(db_host, 0, sizeof(nemo::HostDoorbell));
    check(cudaHostGetDevicePointer(&db_dev, db_host, 0));

    // 1. All-resident GPU reference (every chosen expert present in row_of).
    std::fill(row_of.data, row_of.data + nemo::experts, -1);
    for (int e = 0; e < kExperts; ++e) row_of.data[e] = e;
    nemo::doorbell_plan_and_ring_kernel<<<1, 256>>>(
        routed_ids.data, row_of.data, vram_slots.data, up_stride, down_stride,
        compressed.data, plan.data, &db_dev->layers[4], 1);
    nemo::quantize<<<nemo::latent / 256, 256>>>(compressed.data, q_buf.data, sc_buf.data, nemo::latent);
    nemo::launch_project_hits<false>(w_up, plan.data, q_buf.data, sc_buf.data, up_buf.data);
    nemo::relu_squared_hits_kernel<<<dim3(nemo::hidden / 256, nemo::selected), 256>>>(up_buf.data, plan.data);
    nemo::quantize_hits_kernel<<<dim3(nemo::hidden / 256, nemo::selected), 256>>>(up_buf.data, q_buf.data, sc_buf.data, plan.data);
    nemo::launch_project_hits<true>(w_down, plan.data, q_buf.data, sc_buf.data, down_ref.data);
    check(cudaDeviceSynchronize());
    if (plan.data->n_hits != nemo::selected || plan.data->n_misses != 0)
        throw std::runtime_error("all-resident doorbell plan mismatch");

    // 2. Hybrid CPU+GPU doorbell: even experts resident on GPU, odd experts cold on CPU.
    for (int e = 0; e < kExperts; ++e) row_of.data[e] = (e & 1) ? -1 : e;
    std::fill(down_hyb.data, down_hyb.data + nemo::selected * nemo::latent, 0.0f);
    nemo::DoorbellService service;
    const nemo::cpu::LayerDesc desc{39u, 39u, up_rb, down_rb, nemo::latent, nemo::hidden};
    service.start(db_host, {4}, [&](int, nemo::DoorbellLayerSlot& slot) {
        nemo::cpu::ExpertJob jobs[nemo::selected];
        for (int m = 0; m < slot.n_misses; ++m) {
            const int id = slot.miss_experts[m];
            jobs[m].up = host_up.data() + size_t(id) * up_stride;
            jobs[m].down = host_down.data() + size_t(id) * down_stride;
            jobs[m].nt = 1;
            jobs[m].token[0] = 0;
            jobs[m].slot[0] = m;
        }
        nemo::cpu::run_layer(desc, jobs, slot.n_misses, slot.compressed, 1, slot.cpu_out, 2, 0);
    });

    service.begin_round(2);
    nemo::doorbell_plan_and_ring_kernel<<<1, 256>>>(
        routed_ids.data, row_of.data, vram_slots.data, up_stride, down_stride,
        compressed.data, plan.data, &db_dev->layers[4], 2);
    nemo::quantize<<<nemo::latent / 256, 256>>>(compressed.data, q_buf.data, sc_buf.data, nemo::latent);
    nemo::launch_project_hits<false>(w_up, plan.data, q_buf.data, sc_buf.data, up_buf.data);
    nemo::relu_squared_hits_kernel<<<dim3(nemo::hidden / 256, nemo::selected), 256>>>(up_buf.data, plan.data);
    nemo::quantize_hits_kernel<<<dim3(nemo::hidden / 256, nemo::selected), 256>>>(up_buf.data, q_buf.data, sc_buf.data, plan.data);
    nemo::launch_project_hits<true>(w_down, plan.data, q_buf.data, sc_buf.data, down_hyb.data);
    nemo::doorbell_wait_kernel<<<1, 32>>>(plan.data, &db_dev->layers[4], 2);
    nemo::doorbell_scatter_kernel<<<dim3((nemo::latent / 4 + 255) / 256, nemo::selected), 256>>>(
        plan.data, &db_dev->layers[4], down_hyb.data);
    nemo::doorbell_finish_kernel<<<1, 1>>>(&db_dev->finish_seq, 2);
    const auto res = service.end_round();
    check(cudaDeviceSynchronize());
    service.stop();
    check(cudaFreeHost(db_host));

    if (res.error || res.tripped || res.cpu_experts != 5)
        throw std::runtime_error("GPU doorbell service round failed");
    for (int s = 0; s < nemo::selected; ++s) {
        double max_abs = 0.0, max_ref = 0.0;
        for (int j = 0; j < nemo::latent; ++j) {
            const double a = down_ref.data[s * nemo::latent + j];
            const double b = down_hyb.data[s * nemo::latent + j];
            max_abs = std::max(max_abs, std::abs(a - b));
            max_ref = std::max(max_ref, std::abs(a));
        }
        if (!(max_abs / (max_ref + 1e-3) < 0.015))
            throw std::runtime_error("hybrid CPU+GPU doorbell output disagrees with GPU-resident reference");
    }
}
#endif
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    projection(8, 34, 0, {81.69482421875, 84.83984375, 30.7197265625, -94.904296875, -176.009765625, -374.826171875});
    projection(14, 210, 208, {739.18896484375, 294.58740234375, 885.0263671875, -2053.0908203125, 3320.615234375, 803.310546875});
    projection(10, 84, 80, {-3.54736328125, 3.29638671875, 39.162109375, 4.125, 38.85546875, 53.6171875});
    projection(16, 66, 0, {6.02301025390625, -59.4375, -36.9349365234375, 197.3260498046875, -97.747314453125, 253.58740234375});
    projection(17, 74, 0, {-43.90032958984375, -60.9559326171875, -166.312744140625, -75.7705078125, -188.8916015625, 395.894287109375});
    projection(18, 98, 0, {35.578857421875, -167.6884765625, 36.265625, 17.4365234375, -525.431640625, -226.208984375});
    for (int cols : {768, 1536, 3072, 4096, 12288}) shared_input_test(cols);
    index_test();
#ifdef STRATA_USE_HIP
    projection(19, 50, 0, {2.61407470703125, 1.06475830078125, -0.0943603515625, -21.2943115234375, -36.483154296875, -11.367431640625});
    projection(21, 110, 0, {-53.27685546875, 107.47021484375, -90.7568359375, 401.0322265625, -265.466796875, 438.134765625});
    projection(22, 82, 0, {37.26312255859375, -56.6763916015625, 150.3814697265625, -90.0985107421875, 22.34765625, -43.977783203125});
    projection(29, 56, 0, {-9.06524658203125, 2.78656005859375, 11.8675537109375, -5.8397216796875, 43.140380859375, -39.983642578125});
    schedule_test<2>(32);
    schedule_test<4>(129);
    schedule_test<8>(512);
    schedule_test<16>(512);
    schedule_test<16>(2048);
    for (auto [type, block] : {std::pair{10,84}, {16,66}, {17,74}, {18,98}, {19,50}, {21,110}, {22,82}, {29,56}}) {
        grouped_projection_test<nemo::latent>(type, block);
        grouped_projection_test<nemo::hidden>(type, block);
    }
    greedy_test();
    fusion_test();
    prefill_recurrent_test();
    recurrent_quant_test();
    decode_outputs_test();
    route_decode_test<1>();
    route_decode_test<2>();
    route_prefill_test();
    index_score_test();
    cached_index_test();
    for (int rows : {1, 2}) decode_index_test(rows);
    graph_index_test();
    attention_prefill_test();
    split_kv_test();
#endif
    route_test();
    resident_test();
    recurrent_test();
#ifdef STRATA_USE_HIP
    std::cout << "NemoChonk GPU tests passed\n";
#else
    sparse_w2_test();
    mxfp4_projection_test();
    doorbell_hybrid_parity_test();
    std::cout << "NemoChonk CUDA tests passed\n";
#endif
}
