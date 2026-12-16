// GPU checks of the prism.hadamard kernels against the host reference, and against NumPy when
// given the directory written by qwen4_hadamard_reference.py. --bench prints the kernel cost.

#include "../src/qwen4/hadamard.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace qwen4;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Device {
    T* data = nullptr;
    size_t count = 0;
    explicit Device(size_t n) : count(n) { check(cudaMalloc(&data, n * sizeof(T))); }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        check(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    std::vector<T> host() const {
        check(cudaDeviceSynchronize());
        check(cudaGetLastError());
        std::vector<T> out(count);
        check(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

// IEEE binary16, round to nearest even.
uint16_t to_half(float value) {
    const uint16_t sign = std::signbit(value) ? 0x8000 : 0;
    const double a = std::fabs(double(value));
    if (a == 0) return sign;
    int e;
    const double m = std::frexp(a, &e);
    if (e - 1 < -14) return sign | uint16_t(std::nearbyint(std::ldexp(a, 24)));
    int n = int(std::nearbyint(std::ldexp(m, 11)));
    if (n == 2048) {
        n = 1024;
        ++e;
    }
    return sign | uint16_t((e + 14) << 10) | uint16_t(n - 1024);
}

float from_half(uint16_t bits) {
    const int e = (bits >> 10) & 31, m = bits & 1023;
    const double a = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return float(bits & 0x8000 ? -a : a);
}

double max_error(const std::vector<float>& a, const std::vector<float>& b) {
    double error = a.size() == b.size() ? 0 : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double d = std::fabs(double(a[i]) - b[i]);
        error = std::isnan(d) ? INFINITY : std::max(error, d);
    }
    return error;
}

std::vector<float> random_vector(size_t n, uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist;
    std::vector<float> out(n);
    for (float& v : out) v = dist(gen);
    return out;
}

// The folded inputs of a dense qwen35 layer, with the head geometry of its gated delta net.
HadamardMeta layer_meta(const std::string& sign_mode) {
    HadamardMeta meta;
    meta.present = true;
    meta.version = 1;
    meta.block_size = 1024;
    meta.transform = "normalized-sylvester-walsh-hadamard";
    meta.axis = "input-last-dimension";
    meta.sign_mode = sign_mode;
    meta.weight_names = {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.3.attn_output.weight", "blk.0.ffn_down.weight"};
    meta.weight_widths = {5120, 6144, 6144, 17408};
    if (sign_mode != "identity") {
        meta.sign_widths = {5120, 6144, 17408};
        std::mt19937 gen(7);
        for (int i = 0; i < 5120 + 6144 + 17408; ++i) meta.sign_values.push_back(gen() & 1 ? 1 : -1);
    }
    meta.gdn_v_grouped = true;
    meta.gdn_value_heads = 48;
    meta.gdn_key_heads = 16;
    return meta;
}

void check_kernels(const std::string& sign_mode, int rows) {
    const HadamardPlan plan(layer_meta(sign_mode));
    const HadamardGpu gpu(plan);
    for (const auto& [name, host_t] : plan.transforms()) {
        const HadamardInput& t = *gpu.find(name);
        const std::string label = sign_mode + " " + name + " rows " + std::to_string(rows);
        const size_t n = size_t(rows) * t.width;
        const std::vector<float> x = random_vector(n, uint32_t(t.width + rows));
        std::vector<float> want(n);
        plan.apply(host_t, x.data(), want.data(), rows);

        Device<float> src(x), dst(n);
        hadamard_apply(t, src.data, dst.data, rows, nullptr);
        const std::vector<float> got = dst.host();
        expect(max_error(got, want) < 1e-5, label + ": FP32");

        if (t.permuted()) {
            bool threw = false;
            try {
                hadamard_apply(t, src.data, src.data, rows, nullptr);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            expect(threw, label + ": a permuted input in place is refused");
        } else {
            hadamard_apply(t, src.data, src.data, rows, nullptr);
            expect(src.host() == got, label + ": in place");
        }

        std::vector<uint16_t> half(n);
        std::vector<float> rounded(n), want_half(n);
        for (size_t i = 0; i < n; ++i) rounded[i] = from_half(half[i] = to_half(x[i]));
        plan.apply(host_t, rounded.data(), want_half.data(), rows);
        Device<uint16_t> src16(half), dst16(n);
        hadamard_apply(t, reinterpret_cast<const __half*>(src16.data), reinterpret_cast<__half*>(dst16.data), rows, nullptr);
        const std::vector<uint16_t> got16 = dst16.host();
        std::vector<float> got_half(n);
        for (size_t i = 0; i < n; ++i) got_half[i] = from_half(got16[i]);
        // The reference stays in FP32: half an FP16 step at the largest magnitudes, about 8.
        expect(max_error(got_half, want_half) < 2.5e-3, label + ": FP16");

        if (t.permuted()) continue;
        const std::vector<float> up = random_vector(n, uint32_t(t.width + rows + 1));
        std::vector<float> act(n);
        for (size_t i = 0; i < n; ++i) act[i] = x[i] / (1.0f + std::exp(-x[i])) * up[i];
        plan.apply(host_t, act.data(), want.data(), rows);
        Device<float> gate(x), up_dev(up);
        hadamard_swiglu(t, gate.data, up_dev.data, dst.data, rows, nullptr);
        const std::vector<float> swiglu = dst.host();
        expect(max_error(swiglu, want) < 1e-5, label + ": SwiGLU");
        hadamard_swiglu(t, gate.data, up_dev.data, gate.data, rows, nullptr);
        expect(gate.host() == swiglu, label + ": SwiGLU in place");

        const float eps = 1e-6f;
        std::vector<float> gamma = random_vector(t.width, 99), normed(n);
        for (int row = 0; row < rows; ++row) {
            double sq = 0;
            for (int i = 0; i < t.width; ++i) sq += double(x[size_t(row) * t.width + i]) * x[size_t(row) * t.width + i];
            const double scale = 1.0 / std::sqrt(sq / t.width + eps);
            for (int i = 0; i < t.width; ++i)
                normed[size_t(row) * t.width + i] = float(x[size_t(row) * t.width + i] * scale * gamma[i]);
        }
        plan.apply(host_t, normed.data(), want.data(), rows);
        Device<float> xs(x), gamma_dev(gamma), plain(n);
        hadamard_rmsnorm(t, xs.data, gamma_dev.data, eps, dst.data, plain.data, rows, nullptr);
        const std::vector<float> rms = dst.host();
        expect(max_error(rms, want) < 2e-5, label + ": RMSNorm");
        expect(max_error(plain.host(), normed) < 2e-5, label + ": RMSNorm unrotated output");
        hadamard_rmsnorm(t, xs.data, gamma_dev.data, eps, xs.data, nullptr, rows, nullptr);
        expect(xs.host() == rms, label + ": RMSNorm in place");
    }
}

std::vector<float> tensor(const strata::GgufFile& file, const std::string& name) {
    const strata::TensorInfo* info = file.find(name);
    if (!info || info->type != 0) throw std::runtime_error("missing F32 tensor " + name);
    size_t count = 1;
    for (const uint64_t d : info->shape) count *= d;
    std::vector<float> out(count);
    std::memcpy(out.data(), file.tensor_data(*info), count * sizeof(float));
    return out;
}

void check_reference(const std::string& dir, const char* sign_mode) {
    const strata::GgufFile file(dir + "/hadamard-" + sign_mode + ".gguf");
    const HadamardPlan plan(file);
    const HadamardGpu gpu(plan);
    for (const auto& [name, t] : plan.transforms()) {
        const std::vector<float> x = tensor(file, "test." + name + ".x");
        const std::vector<float> want = tensor(file, "test." + name + ".rotated");
        const std::vector<float> folded = tensor(file, name);
        const std::vector<float> product = tensor(file, "test." + name + ".product");
        const size_t rows = x.size() / t.width, out = folded.size() / t.width;
        Device<float> src(x), dst(x.size());
        hadamard_apply(*gpu.find(name), src.data, dst.data, int(rows), nullptr);
        const std::vector<float> got = dst.host();
        double product_error = 0;
        for (size_t row = 0; row < rows; ++row)
            for (size_t o = 0; o < out; ++o) {
                double sum = 0;
                for (int i = 0; i < t.width; ++i) sum += double(folded[o * t.width + i]) * got[row * t.width + i];
                product_error = std::max(product_error, std::fabs(sum - product[row * out + o]));
            }
        const double error = max_error(got, want);
        std::printf("%-13s %-25s width %5d  |T - numpy| %.2e  |W_f·T(x) - W·x| %.2e\n", sign_mode, name.c_str(), t.width,
                    error, product_error);
        expect(error < 2e-5, std::string(sign_mode) + " " + name + ": T(x) matches NumPy");
        expect(product_error < 2e-3, std::string(sign_mode) + " " + name + ": W·x = W_f·T(x)");
    }
}

template<class Run>
void time_kernel(const char* what, int width, int rows, Run run) {
    const int calls = rows == 1 ? 4000 : 400;
    for (int i = 0; i < 20; ++i) run();
    check(cudaDeviceSynchronize());
    // Queued back to back: the cost inside a decode or prefill step.
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) run();
    check(cudaDeviceSynchronize());
    const double queued = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls;
    // Launched alone and waited for.
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
        run();
        check(cudaDeviceSynchronize());
    }
    const double alone = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls;
    std::printf("| %-24s | %5d | %3d | %8.2f | %8.2f | %7.1f |\n", what, width, rows, queued, alone,
                double(rows) * width * 8 / queued * 1e-3);
}

void bench() {
    const HadamardPlan plan(layer_meta("explicit-post"));
    const HadamardGpu gpu(plan);
    std::printf("| kernel                   | width | rows | us queued | us alone | GB/s |\n|---|---|---|---|---|---|\n");
    const struct { const char* name; const char* label; } cases[] = {
        {"blk.0.attn_qkv.weight", "apply FP32"},
        {"blk.3.attn_output.weight", "apply FP32"},
        {"blk.0.ssm_out.weight", "apply FP32, permuted"},
        {"blk.0.ffn_down.weight", "apply FP32"},
    };
    for (const int rows : {1, 512}) {
        for (const auto& c : cases) {
            const HadamardInput& t = *gpu.find(c.name);
            const size_t n = size_t(rows) * t.width;
            Device<float> a(random_vector(n, 1)), b(random_vector(n, 2)), out(n), plain(n), gamma(random_vector(t.width, 3));
            Device<uint16_t> a16(n), out16(n);
            check(cudaMemset(a16.data, 0, n * 2));
            time_kernel(c.label, t.width, rows, [&] { hadamard_apply(t, a.data, out.data, rows, nullptr); });
            if (t.permuted()) continue;
            time_kernel("apply FP32 in place", t.width, rows, [&] { hadamard_apply(t, out.data, out.data, rows, nullptr); });
            time_kernel("apply FP16", t.width, rows, [&] {
                hadamard_apply(t, reinterpret_cast<const __half*>(a16.data), reinterpret_cast<__half*>(out16.data), rows, nullptr);
            });
            time_kernel("SwiGLU + T", t.width, rows, [&] { hadamard_swiglu(t, a.data, b.data, out.data, rows, nullptr); });
            time_kernel("RMSNorm + T", t.width, rows,
                        [&] { hadamard_rmsnorm(t, a.data, gamma.data, 1e-6f, out.data, nullptr, rows, nullptr); });
            time_kernel("RMSNorm + T + unrotated", t.width, rows,
                        [&] { hadamard_rmsnorm(t, a.data, gamma.data, 1e-6f, out.data, plain.data, rows, nullptr); });
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        std::string dir;
        bool run_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--bench")) run_bench = true;
            else dir = argv[i];
        }
        for (const char* sign_mode : {"identity", "explicit", "explicit-post"}) {
            for (const int rows : {1, 7, 512}) check_kernels(sign_mode, rows);
            if (!dir.empty()) check_reference(dir, sign_mode);
        }
        if (run_bench) bench();
    } catch (const std::exception& error) {
        std::printf("FAIL %s\n", error.what());
        return 1;
    }
    if (!failures) std::printf("ok\n");
    return failures != 0;
}
