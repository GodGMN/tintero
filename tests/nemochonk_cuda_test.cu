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
    ~Buffer() { cudaFree(data); }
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
        d[0] = __float2half(1.f/1024);
        if (type == 10) d[1] = __float2half(1.f/512);
    }
    for (int t = 0; t < 3; ++t)
        for (int i = 0; i < cols; ++i)
            x.data[t*cols+i] = (i%32 == 0 ? 127 : (i*37+49*t)%255-127) * (.5f*(1<<t));
    nemo::Weight w{data.data, type, cols, 2, 1, 2*stride};
    nemo::Projections mv{q.data, scales.data};
    for (int batch : {3, 1}) {
        mv(w, x.data, y.data, batch);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < 2*batch; ++i)
            if (!(std::abs(y.data[i] - expected[i]) < .001)) {
                std::cerr << "type " << type << " at " << i << " got " << y.data[i] << " expected " << expected[i] << '\n';
                throw std::runtime_error("incorrect quantized projection");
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
    index_test();
    route_test();
    recurrent_test();
    sparse_w2_test();
    std::cout << "NemoChonk CUDA tests passed\n";
}
