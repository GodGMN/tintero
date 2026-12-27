#include "../src/qwen4/mtp_argmax.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr int vocab = 248320;
    float *scores, *prob;
    int* id;
    check(cudaMalloc(&scores, vocab * sizeof(float)));
    check(cudaMalloc(&id, sizeof(int)));
    check(cudaMalloc(&prob, sizeof(float)));
    auto verify = [&](const std::vector<float>& logits) {
        const auto best = std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (float x : logits) sum += std::exp(double(x) - *best);
        check(cudaMemcpy(scores, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (bool gate : {false, true}) {
            qwen4::mtp_argmax_kernel<<<1, 1024>>>(scores, int(logits.size()), id, gate ? prob : nullptr);
            int winner;
            check(cudaMemcpy(&winner, id, sizeof(int), cudaMemcpyDeviceToHost));
            if (winner != best - logits.begin()) std::exit(1);
            if (gate) {
                float p;
                check(cudaMemcpy(&p, prob, sizeof(float), cudaMemcpyDeviceToHost));
                std::printf("n=%zu id=%d p=%.9g expected=%.9g\n", logits.size(), winner, p, 1 / sum);
                if (!(std::abs(p * sum - 1) < 1e-5)) std::exit(1);
            }
        }
    };
    verify({1000, 1000, 999});
    verify({-1000, -998, -1001});
    std::vector<float> logits(vocab, -10);
    verify(logits);
    logits.back() = 4;
    verify(logits);
    logits[1024] = 4;
    verify(logits);
    check(cudaFree(scores));
    check(cudaFree(id));
    check(cudaFree(prob));
}
