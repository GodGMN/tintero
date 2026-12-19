// Inkling expert shapes. Keep identical inputs across kernel variants.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-metal.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main() {
    auto backend = ggml_backend_metal_init();
    if (!backend) return 1;
    for (int shared : {0, 4, 8}) {
        std::printf("# shared %d\n", shared);
        for (int k : {1152, 2304}) {
            for (int n : {2, 3, 4}) {
                auto ctx = ggml_init({8 << 20, nullptr, true});
                auto graph = ggml_new_graph(ctx);
                auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, k, 2304, 128);
                auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, k == 1152 ? 8 : 1, n);
                auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, n);
                auto y = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_build_forward_expand(graph, y);
                auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (!buffer) return 2;
                std::vector<unsigned char> packed(ggml_nbytes(w)/128);
                std::vector<float> input(ggml_nelements(x)), output(ggml_nelements(y)), reference;
                std::vector<int32_t> routes(8*n);
                // Exercise full FP32 mantissas and the entire UE4M3 scale range.
                std::mt19937 random(431 + shared + k + n);
                for (auto & value : input) value = (int(random() >> 1) - 1073741824) / 536870912.0f;
                for (int i = 0; i < 8*n; ++i) {
                    const int rank = (i%8 + 3*(i/8))%8;
                    routes[i] = rank*13 + (rank < shared ? 0 : i/8);
                    for (size_t j = 0; j < packed.size(); ++j)
                        packed[j] = random() & (j%36 < 4 ? 127 : 255);
                    ggml_backend_tensor_set(w, packed.data(), packed.size()*routes[i], packed.size());
                }
                ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
                // Warm both pipelines before alternating ABBA and BAAB. Clock ramp
                // and pipeline compilation can dominate a short, isolated dispatch.
                for (int v = 0; v < 10; ++v) {
                    const char * tile = "0110010110"[v] == '1' ? "1" : "0";
                    setenv("TINTERO_NVFP4", tile, 1);
                    // Make missing writes visible even if the previous kernel was correct.
                    std::memset(output.data(), 0xff, ggml_nbytes(y));
                    ggml_backend_tensor_set(y, output.data(), 0, ggml_nbytes(y));
                    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 3;
                    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
                    if (!v) reference = output;
                    if (std::memcmp(reference.data(), output.data(), ggml_nbytes(y))) {
                        std::fprintf(stderr, "mismatch k=%d n=%d tile=%s\n", k, n, tile);
                        size_t diff = 0;
                        for (size_t j = 0; j < output.size(); ++j) {
                            if (output[j] != reference[j] && diff++ < 3)
                                std::fprintf(stderr, "%zu %a %a\n", j, output[j], reference[j]);
                        }
                        std::fprintf(stderr, "%zu differences\n", diff);
                        ggml_backend_buffer_free(buffer);
                        ggml_free(ctx);
                        ggml_backend_free(backend);
                        return 4;
                    }
                    if (v < 2) {
                        for (int j = 0; j < 80; ++j)
                            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) return 5;
                        ggml_backend_synchronize(backend);
                        continue;
                    }
                    std::vector<double> times;
                    for (int trial = 0; trial < 9; ++trial) {
                        const auto start = std::chrono::steady_clock::now();
                        for (int j = 0; j < 5; ++j)
                            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) return 5;
                        ggml_backend_synchronize(backend);
                        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/5);
                    }
                    std::sort(times.begin(), times.end());
                    std::printf("%d %d %s %.2f\n", k, n, tile, times[4]);
                    std::fflush(stdout);
                }
                ggml_backend_buffer_free(buffer);
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
}
