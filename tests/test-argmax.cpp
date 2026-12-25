#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

static bool test_argmax(ggml_backend_t backend, int ncols) {
    constexpr int nrows = 6;
    std::vector<float> data(ncols*nrows, -INFINITY);
    std::fill_n(data.data(), ncols, -FLT_MAX);
    data[2*ncols] = 1.0f;
    data[3*ncols - 1] = 1.0f;
    data[4*ncols - 1] = 2.0f;
    data[4*ncols + ncols/2] = -FLT_MAX;
    data[5*ncols] = 3.0f;

    const int32_t expected[nrows] = {
        ncols - 1, ncols - 1, ncols - 1, ncols - 1, ncols/2, 0,
    };

    ggml_init_params params = { 4*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * out = ggml_argmax(ctx, input);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_tensor_set(input, data.data(), 0, data.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    int32_t got[nrows];
    ggml_backend_tensor_get(out, got, 0, sizeof(got));
    bool ok = true;
    for (int row = 0; row < nrows; ++row) {
        if (got[row] != expected[row]) {
            fprintf(stderr, "%s: ncols=%d row=%d expected=%d got=%d\n",
                    ggml_backend_name(backend), ncols, row, expected[row], got[row]);
            ok = false;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool test_backend(ggml_backend_t backend) {
    GGML_ASSERT(backend != nullptr);
    bool ok = true;
    for (int ncols : {1, 7, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2051}) {
        ok = test_argmax(backend, ncols) && ok;
    }
    printf("%s: %s\n", ggml_backend_name(backend), ok ? "OK" : "FAIL");
    ggml_backend_free(backend);
    return ok;
}

int main() {
    bool ok = test_backend(ggml_backend_cpu_init());
#ifdef GGML_USE_CUDA
    const int ndevices = ggml_backend_cuda_get_device_count();
    for (int device = 0; device < ndevices; ++device) {
        ok = test_backend(ggml_backend_cuda_init(device, nullptr, nullptr)) && ok;
    }
    if (ndevices == 0) {
        printf("GPU tests skipped: no CUDA/ROCm device\n");
    }
#else
    printf("GPU tests skipped: built without CUDA/ROCm\n");
#endif
    return ok ? 0 : 1;
}
