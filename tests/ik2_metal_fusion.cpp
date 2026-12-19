// Run twice with TINTERO_METAL_FUSE=0 and 1 and compare binary stdout.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-metal.h>

#include <cstdio>
#include <vector>

int main() {
    auto backend = ggml_backend_metal_init();
    if (!backend) return 1;
    for (bool gate : {false, true}) {
        for (int n : {257, 2304, 9216, 2304 * 128}) {
            auto ctx = ggml_init({8 << 20, nullptr, true});
            auto graph = ggml_new_graph(ctx);
            auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            auto y = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            auto out = gate ? ggml_mul(ctx, y, ggml_sigmoid(ctx, x))
                            : ggml_scale(ctx, ggml_add(ctx, x, y), 0.33333334f);
            ggml_build_forward_expand(graph, out);
            auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) return 2;
            std::vector<float> a(n), b(n);
            for (int i = 0; i < n; ++i) {
                a[i] = ((i * 197) % 65537 - 32768) / 1024.0f;
                b[i] = ((i * 137) % 8191 - 4095) / 333.0f;
            }
            ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(y, b.data(), 0, ggml_nbytes(y));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 3;
            ggml_backend_tensor_get(out, a.data(), 0, ggml_nbytes(out));
            if (std::fwrite(a.data(), sizeof(float), n, stdout) != size_t(n)) return 4;
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
}
