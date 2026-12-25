// Upload from a sharded weight whose original was released, without CUDA or a NUMA topology: the node copies are
// plain vectors and the destination is a CPU backend buffer. Runs with 2 to GGML_NUMA_MAX_NODES copies, and checks
// that ggml_numa_owner_rows partitions a weight's rows between that many nodes.
#undef NDEBUG
#include "ggml-numa-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cassert>
#include <cstring>
#include <vector>

// the nodes' ranges are contiguous, cover every row, end on multiples of 16 except the last, and are within
// 16 rows of rows/n; with two nodes the boundary is ggml_numa_owner_boundary
static void check_owner_rows() {
    for (int64_t rows : {16, 32, 48, 64, 96, 768, 1000, 2880, 4096, 5120, 14336}) {
        for (int n = 2; n <= GGML_NUMA_MAX_NODES; ++n) {
            int64_t prev = 0;
            for (int k = 0; k < n; ++k) {
                int64_t r0, r1;
                ggml_numa_owner_rows(rows, k, n, &r0, &r1);
                assert(r0 == prev && r0 <= r1);
                assert(k == n - 1 ? r1 == rows : r1 % 16 == 0);
                assert(r1 - r0 >= rows / n - 16 && r1 - r0 <= rows / n + 16);
                prev = r1;
            }
        }
        int64_t r0, r1;
        ggml_numa_owner_rows(rows, 0, 2, &r0, &r1);
        assert(r1 == ggml_numa_owner_boundary(rows));
    }
}

static void check_upload(int n) {
    constexpr int rows = 64;

    ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
    assert(ctx);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2*rows, 4);
    const size_t unit  = rows*w->nb[1];
    const size_t bytes = ggml_nbytes(w);

    // The original is deliberately stale. Only the owner has valid bytes.
    ggml_backend_t backend = ggml_backend_cpu_init();
    assert(backend);
    w->buffer = ggml_backend_alloc_buffer(backend, 2*bytes);
    assert(w->buffer);
    ggml_backend_buffer_set_usage(w->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    w->data = ggml_backend_buffer_get_base(w->buffer);
    memset(w->data, 0, bytes);
    std::vector<unsigned char> expected(bytes);
    std::vector<std::vector<unsigned char>> node(n, std::vector<unsigned char>(bytes));
    for (size_t i = 0; i < bytes; ++i) {
        expected[i] = 1 + i%251;
        const int64_t row = (int64_t) ((i % unit) / w->nb[1]);
        for (int k = 0; k < n; ++k) {
            int64_t r0, r1;
            ggml_numa_owner_rows(rows, k, n, &r0, &r1);
            if (row >= r0 && row < r1) node[k][i] = expected[i];
        }
    }
    ggml_tensor * up = ggml_view_3d(ctx, w, 16, rows, 4, w->nb[1], w->nb[2], unit);
    ggml_numa_copies copies = {{nullptr}, 0};
    assert(!ggml_numa_has_owners(up));
    w->data_numa = &copies;
    // Check shared bases, replicas and missing entries through a nonzero view offset.
    for (void * a : { (void *) nullptr, w->data, (void *) node[0].data() }) {
        for (void * b : { (void *) nullptr, w->data, (void *) node[1].data() }) {
            copies.data[0] = a;
            copies.data[1] = b;
            assert(ggml_numa_has_owners(up) == (ggml_numa_tensor_data(up, 0) != ggml_numa_tensor_data(up, 1)));
        }
    }
    copies.data[0] = copies.data[1] = w->data;
    ggml_numa_tensor_set_shard_unit(w, rows);
    assert(ggml_numa_has_owners(w) && ggml_numa_has_owners(up));
    for (int k = 0; k < n; ++k) {
        copies.data[k] = node[k].data();
    }
    assert(ggml_numa_tensor_shard_unit(up) == rows);
    ggml_tensor * inputs[2] = {up, w};
    assert(ggml_numa_any_sharded(inputs, 2) && !ggml_numa_any_sharded(inputs, 0));

    ggml_context * dctx = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    ggml_tensor * dst = ggml_new_tensor_1d(dctx, GGML_TYPE_I8, (int64_t) bytes);
    ggml_tensor * dup = ggml_new_tensor_1d(dctx, GGML_TYPE_I8, (int64_t) ggml_nbytes(up));
    ggml_tensor * targets[] = { ggml_dup_tensor(dctx, w), ggml_dup_tensor(dctx, w) };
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
    for (int k = 0; k < n - 1; ++k) {                      // across each owner boundary
        int64_t r0, r1;
        ggml_numa_owner_rows(rows, k, n, &r0, &r1);
        if (r1 > 0) check(dst, w, r1*w->nb[1] - 7, 19, 19);
    }
    check(dup, up, 0, ggml_nbytes(up), ggml_nbytes(up));   // strided view
    check(dup, up, 6*unit, 2*unit, unit);                  // last up expert, clipped

    // Stand in for registered host weights with a CPU buffer.
    ggml_tensor op = {};
    op.op = GGML_OP_MUL_MAT_ID;
    op.ne[2] = 2;
    op.src[0] = targets[0];
    ggml_tensor * weights[] = { w, up };
    auto can_copy = [&](int count) {
        return ggml_numa_can_copy_experts(&op, weights, targets, count, ggml_backend_cpu_buffer_type());
    };
    assert(!can_copy(1)); // separate owners

    // Direct placement keeps every row in the original buffer.
    memcpy(w->data, expected.data(), bytes);
    for (int k = 0; k < n; ++k) {
        copies.data[k] = w->data;
    }
    check(dst, w, 0, bytes, bytes);
    check(dup, up, 0, ggml_nbytes(up), ggml_nbytes(up));
    check(dup, up, 6*unit, 2*unit, unit);

    assert(can_copy(1));
    op.ne[2] = 1;
    assert(!can_copy(1)); // no padding after the final expert
    op.ne[2] = 2;
    assert(!can_copy(2)); // unrelated shard
    op.op = GGML_OP_MOE_FUSED_UP_GATE;
    assert(can_copy(1));  // merged gate/up
    op.src[1] = targets[1];
    assert(!can_copy(1)); // missing gate
    assert(!can_copy(2)); // strided gate
    ggml_tensor gate = *w;
    gate.data = (char *) w->data + bytes;
    ggml_numa_copies gate_copies = {};
    gate_copies.shard_unit = rows;
    for (int k = 0; k < n; ++k) gate_copies.data[k] = gate.data;
    gate.data_numa = &gate_copies;
    weights[1] = &gate;
    assert(can_copy(2));
    targets[1]->nb[2] += 4;
    assert(!can_copy(2));
    targets[1]->nb[2] = gate.nb[2];
    gate_copies.data[n-1] = node[n-1].data();
    assert(!can_copy(2));

    // Ordinary tensors and full replicas stay on the backend's standard path.
    assert(!ggml_numa_upload_sharded(backend, dst, dup, 0, 16));
    ggml_numa_tensor_set_shard_unit(w, 0);
    assert(!ggml_numa_any_sharded(inputs, 2));
    assert(!ggml_numa_upload_sharded(backend, dst, up, 0, 16));
    w->data_numa = nullptr;

    ggml_backend_buffer_free(w->buffer);
    ggml_backend_buffer_free(buf);
    ggml_free(dctx);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

int main() {
    check_owner_rows();
    for (int n = 2; n <= GGML_NUMA_MAX_NODES; ++n) {
        check_upload(n);
    }
}
