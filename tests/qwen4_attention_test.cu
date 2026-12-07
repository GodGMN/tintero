#include "../src/qwen4/attention_splitkv.cuh"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kDim = 256;
constexpr int kHeads = 2;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <typename T>
struct Buffer {
    T* data = nullptr;

    explicit Buffer(size_t size) { check(cudaMallocManaged(&data, size * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Case {
    const char* name;
    int visible;
    int splits;
    std::vector<int> selected;
    int nonfinite_value = -1;
    bool compare_cpu = true;
};

bool matches(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) ||
           (std::isnan(a) && std::isnan(b));
}

float value_at(int pos, int d) {
    return float((3 * pos + d) % 17 - 8) * 0.125f;
}

bool compare(const Case& test, const std::vector<float>& scores) {
    const int slots = kHeads * test.splits;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Buffer<__half> keys(scores.size() * kDim), values(scores.size() * kDim);
    Buffer<float> qg(kHeads * 2 * kDim), maxima(slots), sums(slots), partials(slots * kDim);
    Buffer<float> out(kHeads * kDim);
    Buffer<int> selected(std::max(size_t(1), test.selected.size())), visible(1), use_selected(1);
    std::copy(test.selected.begin(), test.selected.end(), selected.data);
    *visible.data = test.visible;
    *use_selected.data = !test.selected.empty();
    std::fill_n(qg.data, kHeads * 2 * kDim, 0.0f);
    qg.data[0] = 16.0f;
    qg.data[2 * kDim] = -16.0f;
    for (size_t pos = 0; pos < scores.size(); ++pos) {
        std::fill_n(keys.data + pos * kDim, kDim, __float2half(0.0f));
        keys.data[pos * kDim] = __float2half(scores[pos]);
        for (int d = 0; d < kDim; ++d) {
            values.data[pos * kDim + d] = __float2half(int(pos) == test.nonfinite_value ? nan : value_at(pos, d));
        }
    }

    auto run = [&]<bool Skip>() {
        std::fill_n(partials.data, slots * kDim, nan);
        qwen4::attn_splitkv_decode_kernel<qwen4::KvMode::F16, Skip>
            <<<dim3(1, 1, test.splits), 256>>>(
                qg.data, keys.data, values.data, nullptr, nullptr, selected.data,
                visible.data, use_selected.data, maxima.data, sums.data, partials.data,
                kHeads, 1, int(test.selected.size()), test.splits);
        check(cudaGetLastError());
        qwen4::attn_splitkv_reduce_kernel<<<kHeads, kDim>>>(
            maxima.data, sums.data, partials.data, qg.data, out.data, kHeads, test.splits);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
    };

    run.operator()<false>();
    const std::vector<float> legacy_m(maxima.data, maxima.data + slots);
    const std::vector<float> legacy_l(sums.data, sums.data + slots);
    const std::vector<float> legacy_o(partials.data, partials.data + slots * kDim);
    const std::vector<float> legacy_out(out.data, out.data + kHeads * kDim);
    run.operator()<true>();
    if (!std::equal(legacy_m.begin(), legacy_m.end(), maxima.data, matches) ||
        !std::equal(legacy_l.begin(), legacy_l.end(), sums.data, matches) ||
        !std::equal(legacy_o.begin(), legacy_o.end(), partials.data, matches) ||
        !std::equal(legacy_out.begin(), legacy_out.end(), out.data, matches)) {
        std::fprintf(stderr, "%s: split states or attention output differ\n", test.name);
        return false;
    }
    if (!test.compare_cpu) return true;

    for (int head = 0; head < kHeads; ++head) {
        double den = 0.0;
        double num[kDim] = {};
        for (int j = 0; j < test.visible; ++j) {
            const int pos = test.selected.empty() ? j : test.selected[j];
            const double weight = std::exp(head == 0 ? double(scores[pos]) : -double(scores[pos]));
            den += weight;
            for (int d = 0; d < kDim; ++d) num[d] += weight * value_at(pos, d);
        }
        for (int d = 0; d < kDim; ++d) {
            const double expected = den > 0.0 ? 0.5 * num[d] / den : 0.0;
            if (!(std::abs(out.data[head * kDim + d] - expected) < 1e-6)) {
                std::fprintf(stderr, "%s: output differs from CPU attention at head %d, dimension %d\n",
                             test.name, head, d);
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;

    std::vector<float> scores(35, -1.0f);
    scores[0] = scores[8] = 2.0f;
    scores[16] = 4.0f;
    scores[25] = 1.0f;
    const int inf = int(scores.size());
    scores.push_back(INFINITY);
    const int neg_inf = int(scores.size());
    scores.push_back(-INFINITY);
    const int nan = int(scores.size());
    scores.push_back(std::numeric_limits<float>::quiet_NaN());

    std::vector<int> selected;
    for (int pos = 34; pos >= 0; --pos) {
        if (pos % 6 != 0) selected.push_back(pos);
    }
    selected.push_back(inf);
    const std::vector<Case> cases = {
        {"dense ties and rising maxima", 35, 2, {}},
        {"noncontiguous selected keys and masked tail", 29, 1, selected, inf},
        {"empty splits between visible keys", 3, qwen4::kAttnSplitKVMax, {16, 8, 2}},
        {"all splits empty", 0, qwen4::kAttnSplitKVMax, {}},
        {"repeated infinite maxima", 18, 1, std::vector<int>(18, inf), -1, false},
        {"nonfinite keys after finite history", 18, 1,
         {0, 1, 2, 3, 4, 5, 6, 7, neg_inf, 9, 10, 11, 12, 13, 14, 15, nan, 17}, -1, false},
        {"nonfinite values with an unchanged finite maximum", 16, 1, {}, 0, false},
    };
    for (const Case& test : cases) {
        if (!compare(test, scores)) return 1;
    }
    std::puts("split-KV attention matches with identity rescaling enabled and disabled");
}
