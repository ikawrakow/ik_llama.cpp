// --numa shard on every allowed node: each node computes the rows it owns of a sharded weight (ggml_numa_owner_rows)
// and reads them from its own copy. Each node's copy holds only those rows and the original holds none: every
// other row has NaN block scales, so a read outside a node's rows shows in the result. Checks MUL_MAT,
// FUSED_UP_GATE, MUL_MAT_ID and MOE_FUSED_UP_GATE (separate and merged up/gate) against the same graph on plain
// weights, for teams of one and two workers per node and an uneven team. Needs two or more NUMA nodes; skips
// otherwise. Restrict it to some nodes to test fewer (e.g. numactl --cpunodebind=0-2).

#undef NDEBUG
#include "ggml.h"
#include "ggml-numa.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int     K        = 1024; // columns; a dense Q8_0 weight of 1024 rows is over 1 MiB
static constexpr int     ROWS     = 1024; // dense rows
static constexpr int     EROWS    = 128;  // rows of one expert (of one half for merged up/gate)
static constexpr int     N_EXPERT = 8;
static constexpr int     N_USED   = 2;
static constexpr int     N_TOK    = 3;
static constexpr ggml_type WTYPE  = GGML_TYPE_Q8_0;

static std::mt19937 rng(42);

static void fill_f32(ggml_tensor * t) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = u(rng);
}

// a weight and its plain reference, with the same quantized values
static void fill_weight(ggml_tensor * w, ggml_tensor * ref) {
    const int64_t rows = ggml_nrows(w);
    std::vector<float> f((size_t) (rows * K));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & x : f) x = u(rng);
    ggml_quantize_chunk(WTYPE, f.data(), w->data, 0, rows, K, nullptr, nullptr);
    memcpy(ref->data, w->data, ggml_nbytes(w));
}

// NaN in the scale of every Q8_0 block of row `row` (of the 2D or 3D tensor layout) in `data`
static void poison_row(const ggml_tensor * w, char * data, int64_t slab, int64_t row) {
    const size_t bs = ggml_type_size(WTYPE);
    char * p = data + slab*w->nb[2] + row*w->nb[1];
    for (int64_t b = 0; b < K / ggml_blck_size(WTYPE); ++b) {
        const uint16_t nan = 0x7E00;
        memcpy(p + b*bs, &nan, sizeof(nan));
    }
}

// Per-node copies of sharded weight w: node k keeps the rows it owns of each unit of `unit` rows, the original
// keeps none.
struct sharded {
    std::vector<std::vector<char>> copies;
};

static void shard(ggml_tensor * w, int64_t unit, int n, sharded & s) {
    s.copies.assign(n, std::vector<char>((const char *) w->data, (const char *) w->data + ggml_nbytes(w)));
    void * node_data[GGML_NUMA_MAX_NODES] = { nullptr };
    for (int k = 0; k < n; ++k) {
        int64_t r0, r1;
        ggml_numa_owner_rows(unit, k, n, &r0, &r1);
        for (int64_t slab = 0; slab < w->ne[2]; ++slab) {
            for (int64_t row = 0; row < w->ne[1]; ++row) {
                const int64_t u = row % unit;
                if (u < r0 || u >= r1) poison_row(w, s.copies[k].data(), slab, row);
            }
        }
        node_data[k] = s.copies[k].data();
    }
    for (int64_t slab = 0; slab < w->ne[2]; ++slab) {
        for (int64_t row = 0; row < w->ne[1]; ++row) poison_row(w, (char *) w->data, slab, row);
    }
    ggml_numa_tensor_set_copies(w, node_data);
    ggml_numa_tensor_set_shard_unit(w, unit);
}

// out and ref agree (relative to ref's largest value) and out has no NaN
static bool same(const char * what, int nt, const ggml_tensor * out, const ggml_tensor * ref) {
    const float * a = (const float *) out->data;
    const float * b = (const float *) ref->data;
    float max_ref = 0.0f, max_diff = 0.0f;
    for (int64_t i = 0; i < ggml_nelements(ref); ++i) {
        if (std::isnan(a[i])) {
            fprintf(stderr, "test-numa-compute: %s, %d threads: NaN at %lld (a read outside the owned rows)\n",
                    what, nt, (long long) i);
            return false;
        }
        max_ref  = std::fmax(max_ref, std::fabs(b[i]));
        max_diff = std::fmax(max_diff, std::fabs(a[i] - b[i]));
    }
    if (max_diff > 1e-5f * max_ref) {
        fprintf(stderr, "test-numa-compute: %s, %d threads: max difference %g (largest value %g)\n",
                what, nt, max_diff, max_ref);
        return false;
    }
    return true;
}

int main() {
    // The first ggml_init initializes g_state, including its NUMA fields.
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_SHARD);
    if (!ggml_numa_shard_active()) {
        printf("test-numa-compute: skipped, needs two or more NUMA nodes\n");
        return 77;
    }
    const int n = ggml_numa_node_count();

    ggml_context * ctx = ggml_init({(size_t) 128 << 20, nullptr, false});
    assert(ctx);

    // inputs
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N_TOK);
    ggml_tensor * xe  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N_TOK);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, N_TOK);
    fill_f32(x);
    fill_f32(xe);
    for (int t = 0; t < N_TOK; ++t) {
        for (int j = 0; j < N_USED; ++j) ((int32_t *) ids->data)[t*N_USED + j] = (t*N_USED + j) % N_EXPERT;
    }

    // sharded weights and their plain references
    struct weight { ggml_tensor * w, * ref; int64_t unit; sharded s; };
    auto make = [&](int64_t rows, int64_t slabs, int64_t unit) {
        weight r;
        r.w    = slabs > 1 ? ggml_new_tensor_3d(ctx, WTYPE, K, rows, slabs) : ggml_new_tensor_2d(ctx, WTYPE, K, rows);
        r.ref  = slabs > 1 ? ggml_new_tensor_3d(ctx, WTYPE, K, rows, slabs) : ggml_new_tensor_2d(ctx, WTYPE, K, rows);
        r.unit = unit;
        fill_weight(r.w, r.ref);
        return r;
    };
    weight dense   = make(ROWS, 1, ROWS);
    weight up      = make(ROWS, 1, ROWS);
    weight gate    = make(ROWS, 1, ROWS);
    weight exps    = make(EROWS, N_EXPERT, EROWS);
    weight up_e    = make(EROWS, N_EXPERT, EROWS);
    weight gate_e  = make(EROWS, N_EXPERT, EROWS);
    weight merged  = make(2*EROWS, N_EXPERT, EROWS);   // gate/up in one tensor: the unit is one half
    for (weight * w : {&dense, &up, &gate, &exps, &up_e, &gate_e, &merged}) {
        shard(w->w, w->unit, n, w->s);
    }

    struct op { const char * name; ggml_tensor * out, * ref; };
    const op ops[] = {
        {"mul_mat",           ggml_mul_mat(ctx, dense.w, x), ggml_mul_mat(ctx, dense.ref, x)},
        {"fused_up_gate",     ggml_fused_up_gate(ctx, up.w, gate.w, x, GGML_UNARY_OP_SILU),
                              ggml_fused_up_gate(ctx, up.ref, gate.ref, x, GGML_UNARY_OP_SILU)},
        {"mul_mat_id",        ggml_mul_mat_id(ctx, exps.w, xe, ids), ggml_mul_mat_id(ctx, exps.ref, xe, ids)},
        {"mul_mat_id merged", ggml_mul_mat_id(ctx, merged.w, xe, ids), ggml_mul_mat_id(ctx, merged.ref, xe, ids)},
        {"moe_up_gate",       ggml_moe_up_gate(ctx, up_e.w, gate_e.w, xe, ids, GGML_UNARY_OP_SILU),
                              ggml_moe_up_gate(ctx, up_e.ref, gate_e.ref, xe, ids, GGML_UNARY_OP_SILU)},
        {"moe_up_gate merged", ggml_moe_up_gate(ctx, merged.w, nullptr, xe, ids, GGML_UNARY_OP_SILU),
                              ggml_moe_up_gate(ctx, merged.ref, nullptr, xe, ids, GGML_UNARY_OP_SILU)},
    };

    bool ok = true;
    for (int nt : {n, 2*n, 2*n + 1}) {
        for (const op & o : ops) {
            for (ggml_tensor * t : {o.out, o.ref}) {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, t);
                assert(ggml_graph_compute_with_ctx(ctx, gf, nt) == GGML_STATUS_SUCCESS);
            }
            ok &= same(o.name, nt, o.out, o.ref);
        }
    }

    for (weight * w : {&dense, &up, &gate, &exps, &up_e, &gate_e, &merged}) {
        ggml_numa_tensor_clear_copies(w->w);
    }
    ggml_free(ctx);
    if (!ok) return 1;
    printf("test-numa-compute: OK on %d nodes\n", n);
    return 0;
}
