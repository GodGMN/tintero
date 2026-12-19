#include "../src/glimmer/kernels.cuh"
#include "../src/glimmer/mma.cuh"

#include <iostream>
#include <random>

using namespace glimmer;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <typename T> struct Managed {
    T* p;
    explicit Managed(size_t count) { check(cudaMallocManaged(&p, sizeof(T) * count)); }
    ~Managed() { cudaFree(p); }
};

void test_projection(int cols) {
    constexpr int rows = 32;
    const int blocks = cols / 256;
    Managed<uint8_t> weights(rows * blocks * 144);
    Managed<float> input(batch * cols), ref(batch * rows), actual(batch * rows);
    Managed<int8_t> quant(batch * cols);
    Managed<half2> ds(batch * cols / 32);
    std::mt19937 gen(344);
    for (int i = 0; i < rows * blocks; ++i) {
        auto* p = weights.p + i * 144;
        for (int j = 0; j < 144; ++j) p[j] = gen() & 255;
        const half scale = 0.001f, bias = 0.002f;
        memcpy(p, &scale, 2);
        memcpy(p + 2, &bias, 2);
    }
    for (int i = 0; i < cols * batch; ++i) input.p[i] = (int(gen() % 2001) - 1000) * 0.001f;
    using namespace tintero::q4k;
    quantize_to_q8_1_kernel<float><<<cols * batch / 128, dim3(32, 4)>>>(input.p, quant.p, ds.p, cols * batch / 32);
    gemv_q4k_q8_1_multi_rows_kernel<16>
        <<<rows / 8, dim3(32, 8)>>>(weights.p, blocks * 144, quant.p, ds.p, ref.p, cols, rows);
    projection<16><<<rows / 16, dim3(32, 4)>>>(weights.p, quant.p, ds.p, actual.p, cols, rows);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < batch * rows; ++i) {
        if (!(std::abs(ref.p[i] - actual.p[i]) < 0.002f))
            throw std::runtime_error("MMA differs from DP4A at " + std::to_string(i));
    }
    std::vector<float> expected(actual.p, actual.p + batch * rows);
    projection<8><<<rows / 16, dim3(32, 4)>>>(weights.p, quant.p, ds.p, actual.p, cols, rows);
    check(cudaDeviceSynchronize());
    if (!std::equal(actual.p, actual.p + 8 * rows, expected.begin()))
        throw std::runtime_error("8 and 16 token projections differ");
    for (int i = 0; i < batch; ++i) {
        single_projection<<<rows / 8, dim3(32, 8)>>>(weights.p, quant.p + i * cols, ds.p + i * cols / 32,
                                                     actual.p + i * rows, cols);
    }
    check(cudaDeviceSynchronize());
    if (!std::equal(actual.p, actual.p + batch * rows, expected.begin()))
        throw std::runtime_error("single and batched projections differ");
}

void test_window() {
    constexpr int capacity = window + batch, kv = 256;
    Managed<half> cache(2 * capacity * kv);
    Managed<float> query(batch * queries), output(batch * queries);
    std::fill_n(query.p, batch * queries, 0.f);
    std::fill_n(cache.p, capacity * kv, half(0.f));
    for (int p = 0; p < capacity; ++p) std::fill_n(cache.p + (capacity + p) * kv, kv, half(float(p % 2)));
    // A speculative block wrapped over slot zero. Rejected slots are poisoned.
    std::fill_n(cache.p + capacity * kv, batch * kv, half(100.f));
    std::fill_n(cache.p + capacity * kv, kv, half(0.f));
    attend<<<dim3(queries / head, 1), dim3(32, 8)>>>(query.p, cache.p, nullptr, output.p, capacity, capacity, kv, true,
                                                     false);
    check(cudaDeviceSynchronize());
    for (int j = 0; j < queries; ++j)
        if (output.p[j] != 0.5f) throw std::runtime_error("local attention saw stale speculative tokens");
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, projection<8>));
    if (attr.ptxVersion < 80) return 77;
    for (int cols : {256, 4096, width, ffn, taps * width}) test_projection(cols);
    test_window();
    std::cout << "Glimmer projections and wrapped local attention passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
