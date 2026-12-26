// Isolated GPU experiment. Requires one visible gfx1201 and a Nano DMix GGUF.
// Use the production Q6_K packing code and grid, varying only the projection.
#include "q6_waves.hip"

#include <bit>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

static void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t count) { check(hipMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(ptr); }
};

static void run(const nemo::Weight& w) {
    const int cols = w.cols, rows = w.rows;
    const int weights = cols * rows, inputs = 512 * cols;
    Buffer<uint8_t> raw(w.bytes()), packed(weights);
    Buffer<float2> factors(weights / 32);
    Buffer<int8_t> q(inputs), x(inputs);
    Buffer<half> scales(inputs / 32), ds(inputs / 32);
    Buffer<float> y(513 * rows);
    std::mt19937 rng(42);
    std::vector<int8_t> activations(inputs);
    std::vector<uint16_t> fp16(inputs / 32);
    for (auto& a : activations) a = int(rng() % 255) - 127;
    for (auto& s : fp16) s = 0x1000 + rng() % 0x1800; // positive, finite, variable scales
    check(hipMemcpy(raw.ptr, w.data, w.bytes(), hipMemcpyHostToDevice));
    check(hipMemcpy(q.ptr, activations.data(), inputs, hipMemcpyHostToDevice));
    check(hipMemcpy(scales.ptr, fp16.data(), fp16.size()*2, hipMemcpyHostToDevice));

    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int n : {384, 385, 511, 512}) {
        const int tiles = (n+15)/16;
        const dim3 grid((tiles+1)/2, rows/16, 2);
        auto launch = [&](char which) {
            if (which == 'P') {
                nemo::pack_q6_input<<<dim3(cols/256,tiles),dim3(32,16)>>>(
                    q.ptr, scales.ptr, x.ptr, ds.ptr, cols, n);
                nemo::pack_q6_weights<<<dim3(cols/256,rows/16),dim3(32,8)>>>(
                    raw.ptr, w.stride/rows, reinterpret_cast<uint4*>(packed.ptr), factors.ptr);
            } else if (which == 'A') {
                nemo::project_q6_wmma<true><<<grid,dim3(32,8)>>>(
                    packed.ptr, cols, rows, 0, x.ptr, ds.ptr, y.ptr, n, factors.ptr);
            } else {
                nemo::q6_paired<<<grid,dim3(32,4)>>>(
                    packed.ptr, cols, rows, 0, x.ptr, ds.ptr, y.ptr, n, factors.ptr);
            }
            check(hipGetLastError());
        };
        launch('P');
        std::vector<uint32_t> out(513 * rows), reference;
        for (char which : {'A', 'B'}) {
            check(hipMemset(y.ptr, 0xff, out.size()*4));
            launch(which);
            check(hipMemcpy(out.data(), y.ptr, out.size()*4, hipMemcpyDeviceToHost));
            for (int i = 0; i < int(out.size()); ++i) {
                const bool valid = i < n*rows ? std::isfinite(std::bit_cast<float>(out[i])) : out[i] == 0xffffffffu;
                if (!valid || (which == 'B' && reference[i] != out[i])) {
                    std::fprintf(stderr, "%dx%d n=%d %c at %d: %08x\n", cols, rows, n, which, i, out[i]);
                    throw std::runtime_error("invalid output, tail overwrite or FP32 mismatch");
                }
            }
            if (which == 'A') reference = out;
        }
        for (int pass = -1; pass < 5; ++pass) {
            int order = 0;
            for (char which : std::string_view("PABBA")) {
                constexpr int repeats = 8;
                check(hipEventRecord(start));
                for (int i = 0; i < repeats; ++i) launch(which);
                check(hipEventRecord(stop));
                check(hipEventSynchronize(stop));
                float ms = 0;
                check(hipEventElapsedTime(&ms, start, stop));
                if (pass >= 0) std::printf("%d,%d,%d,%d,%d,%c,%.6f\n", cols, rows, n, pass, order, which, ms/repeats);
                ++order;
            }
        }
        std::fflush(stdout);
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    strata::GgufFile file(argv[1]);
    nemo::Model model(file);
    int devices = 0;
    check(hipGetDeviceCount(&devices));
    if (devices != 1) throw std::runtime_error("isolate one gfx1201");
    hipDeviceProp_t info{};
    check(hipGetDeviceProperties(&info, 0));
    if (!std::string_view(info.gcnArchName).starts_with("gfx1201")) return 2;
    std::puts("cols,rows,tokens,pass,order,kernel,mean_ms");
    for (auto [cols, rows] : {std::pair{3072,9216}, {3072,4608}, {3072,4096}, {4096,3072}}) {
        nemo::Weight first;
        model.visit_dense([&](const nemo::Weight& w) {
            if (!first.data && w.type == 14 && w.cols == cols && w.rows == rows && w.count == 1) first = w;
        });
        if (!first.data) throw std::runtime_error("missing dense Q6_K shape");
        run(first);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
