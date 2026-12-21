#include "../src/qwen4/q6_head_rdna4.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
static T* upload(const std::vector<T>& data) {
    T* p;
    check(hipMalloc(&p, data.size() * sizeof(T)));
    check(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

constexpr int vocab = 38, k = 2048, row_bytes = 8 * 210;
constexpr float sentinel = 1234567.0f;

// Independent byte-wise Q6_K decode. Preserve both the per-lane FMA
// order and the Wave32 reduction tree of the original projection.
static float reference(const uint8_t* row, const int8_t* x, const __half2* ds) {
    float sums[32] = {};
    for (int b = 0; b < 8; ++b) {
        const auto* w = row + b * 210;
        __half d;
        std::memcpy(&d, w + 208, sizeof(d));
        for (int lane = 0; lane < 32; ++lane) {
            for (int part : {0, 2}) {
                const int sub = (lane / 8) % 2 + part;
                const int group = (lane / 16) * 4 + sub;
                const int start = 32 * group + 4 * (lane % 8);
                int dot = 0;
                for (int i = start; i < start + 4; ++i) {
                    const int low = w[i / 128 * 64 + i % 64] >> (part * 2);
                    const int high = w[128 + i / 128 * 32 + i % 32] >> (sub * 2);
                    const int q = (low & 15) + 16 * (high & 3) - 32;
                    dot += q * x[b * 256 + i];
                }
                const float scale = __half2float(d) * static_cast<int8_t>(w[192 + start / 16]);
                sums[lane] = std::fma(scale * __low2float(ds[b * 8 + group]), float(dot), sums[lane]);
            }
        }
    }
    for (int delta = 16; delta; delta /= 2)
        for (int i = 0; i < delta; ++i) sums[i] += sums[i + delta];
    return sums[0];
}

int main() {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1201", 7)) return 77;
    std::mt19937 rng(627);
    std::vector<uint8_t> weights(vocab * row_bytes);
    for (auto& v : weights) v = rng();
    for (int i = 208; i < int(weights.size()); i += 210) {
        const __half d = __float2half(float(int(rng() % 201) - 100) * 0.0007f);
        std::memcpy(weights.data() + i, &d, sizeof(d));
    }
    std::vector<int8_t> x(16 * k);
    for (auto& v : x) v = int(rng() % 255) - 127;
    std::vector<__half2> ds(x.size() / 32);
    for (auto& v : ds) v = __floats2half2_rn(float(rng() % 127) * 0.001f, -1.0f);
    auto* w = upload(weights);
    auto* q = upload(x);
    auto* scales = upload(ds);
    qwen4::q6_head::Pair* packed;
    check(hipMalloc(&packed, 16 * 8 * 32 * sizeof(*packed)));
    for (int m : {16, 12, 15}) {
        const int stride = m == 12 ? 12 : 16;
        const int split = (m + 1) / 2;
        std::vector<float> result(m * vocab + 128, sentinel);
        auto* y = upload(result);
        using namespace qwen4::q6_head;
        pack<<<8, dim3(32, split)>>>(q, scales, packed, 0, split, stride);
        pack<<<8, dim3(32, stride - split)>>>(q + split * k, scales + split * 64, packed, split, m - split, stride);
        if (stride == 12) project<3><<<vocab / 2, dim3(32, 4)>>>(w, row_bytes, packed, y, vocab, m);
        else project<4><<<vocab / 2, dim3(32, 4)>>>(w, row_bytes, packed, y, vocab, m);
        check(hipGetLastError());
        check(hipMemcpy(result.data(), y, result.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < int(result.size()); ++i) {
            const int t = i / vocab;
            const float ref = t < m ? reference(weights.data() + i % vocab * row_bytes,
                                                 x.data() + t * k, ds.data() + t * 64) : sentinel;
            if (std::memcmp(&ref, &result[i], sizeof(float))) {
                std::fprintf(stderr, "M=%d output[%d] got %a expected %a\n", m, i, result[i], ref);
                return 1;
            }
        }
        check(hipFree(y));
    }
    check(hipFree(packed));
    check(hipFree(scales));
    check(hipFree(q));
    check(hipFree(w));
}
