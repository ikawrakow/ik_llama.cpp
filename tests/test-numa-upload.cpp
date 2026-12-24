// Upload from a sharded weight whose original was released, without CUDA or a NUMA topology:
// the node copies are plain vectors and the destination is a CPU backend buffer.
#undef NDEBUG
#include "ggml-numa-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cassert>
#include <cstring>
#include <vector>

int main() {
    constexpr int rows = 64;

    ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
    assert(ctx);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2*rows, 4);
    const size_t unit  = rows*w->nb[1];
    const size_t bytes = ggml_nbytes(w);

    // The original is deliberately stale. Only the owner has valid bytes.
    std::vector<unsigned char> host(bytes), expected(bytes), n0(bytes), n1(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        expected[i] = 1 + i%251;
        (i%unit < unit/2 ? n0 : n1)[i] = expected[i];
    }
    w->data = host.data();
    ggml_tensor * up = ggml_view_3d(ctx, w, 16, rows, 4, w->nb[1], w->nb[2], unit);
    ggml_numa_copies copies = {{n0.data(), n1.data()}, 0};
    w->data_numa = &copies;
    ggml_numa_tensor_set_shard_unit(w, rows);
    assert(ggml_numa_tensor_shard_unit(up) == rows);
    ggml_tensor * inputs[2] = {up, w};
    assert(ggml_numa_any_sharded(inputs, 2) && !ggml_numa_any_sharded(inputs, 0));

    ggml_backend_t backend = ggml_backend_cpu_init();
    assert(backend);
    ggml_context * dctx = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    ggml_tensor * dst = ggml_new_tensor_1d(dctx, GGML_TYPE_I8, (int64_t) host.size());
    ggml_tensor * dup = ggml_new_tensor_1d(dctx, GGML_TYPE_I8, (int64_t) ggml_nbytes(up));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(dctx, backend);
    assert(buf);

    // Verify both the uploaded bytes and the untouched destination outside the request.
    auto check = [&](ggml_tensor * d, ggml_tensor * src, size_t offset, size_t request, size_t length) {
        std::vector<unsigned char> out(ggml_nbytes(d), 0xEE);
        ggml_backend_tensor_set(d, out.data(), 0, out.size());
        assert(ggml_numa_upload_sharded(backend, d, src, offset, request));
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(d, out.data(), 0, out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            const bool in = i >= offset && i < offset + length;
            assert(out[i] == (in ? expected[(src == up ? unit : 0) + i] : 0xEE));
        }
    };
    check(dst, w, 0, bytes, bytes);                         // whole tensor
    check(dst, w, 2*unit, 4*unit + 512, 4*unit + 512);     // experts plus padding
    check(dst, w, unit/2 - 7, 19, 19);                     // across the owner boundary
    check(dup, up, 0, ggml_nbytes(up), ggml_nbytes(up));   // strided view
    check(dup, up, 6*unit, 2*unit, unit);                  // last up expert, clipped

    // Direct placement keeps every row in the original buffer.
    memcpy(host.data(), expected.data(), bytes);
    copies.data[0] = copies.data[1] = w->data;
    check(dst, w, 0, bytes, bytes);
    check(dup, up, 0, ggml_nbytes(up), ggml_nbytes(up));
    check(dup, up, 6*unit, 2*unit, unit);

    // Ordinary tensors and full replicas stay on the backend's standard path.
    assert(!ggml_numa_upload_sharded(backend, dst, dup, 0, 16));
    ggml_numa_tensor_set_shard_unit(w, 0);
    assert(!ggml_numa_any_sharded(inputs, 2));
    assert(!ggml_numa_upload_sharded(backend, dst, up, 0, 16));
    w->data_numa = nullptr;

    ggml_backend_buffer_free(buf);
    ggml_free(dctx);
    ggml_backend_free(backend);
    ggml_free(ctx);
}
