// CUDA fusion test: DeepSeek-V4 sqrt-softplus top-k router (+ expert_weights_scale).
//
// CUDA vs CPU (tolerance), raw CUDA results to argv[1]. The router fusion itself is not bitwise identical on exact
// ties of the selection value (random inputs practically never have them); the scale fusion is. Bitwise check of
// the scale fusion: run with it disabled and with the default, then `cmp`:
//
//   GGML_CUDA_FUSE_TOPK_SCALE=0 ./test-cuda-router-fusion /tmp/off.bin
//   ./test-cuda-router-fusion /tmp/on.bin
//   cmp /tmp/off.bin /tmp/on.bin && echo BITWISE-IDENTICAL

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

struct sk_inputs {
    std::vector<std::pair<ggml_tensor *, std::vector<char>>> data;
};

// build(ctx) creates the graph inputs (registered via add_input) and returns the outputs
using build_fn = std::function<std::vector<ggml_tensor *>(ggml_context *, std::function<void(ggml_tensor *, int)>)>;

// kind: 0 = uniform f32 [-2,2], 1 = q8_0 weights from uniform f32, 2 = i32 ids in [0, n) (n via ne of tensor op_params trick)
static std::vector<std::vector<float>> run(ggml_backend_t backend, const build_fn & build, uint32_t seed) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, int>> inputs;
    auto outs = build(ctx, [&](ggml_tensor * t, int kind) { inputs.push_back({t, kind}); });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (auto * o : outs) {
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
    }
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(galloc, gf);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    for (auto & [t, kind] : inputs) {
        if (kind == 0) {
            std::vector<float> v(ggml_nelements(t));
            for (auto & f : v) f = ud(rng);
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else if (kind == 1) {
            std::vector<float> v(ggml_nelements(t));
            for (auto & f : v) f = ud(rng);
            std::vector<char> q(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr, nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        } else {
            // ids: per row a permutation prefix of [0, kind) (kind = number of distinct ids)
            std::vector<int32_t> v(ggml_nelements(t));
            for (int64_t r = 0; r < ggml_nrows(t); ++r) {
                std::vector<int32_t> p(kind);
                for (int k = 0; k < kind; ++k) p[k] = k;
                std::shuffle(p.begin(), p.end(), rng);
                for (int64_t k = 0; k < t->ne[0]; ++k) v[r*t->ne[0] + k] = p[k % kind];
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        }
    }

    ggml_backend_graph_compute(backend, gf);

    std::vector<std::vector<float>> res;
    for (auto * o : outs) {
        GGML_ASSERT(ggml_is_contiguous(o)); // outputs are copied with ggml_nbytes into nelements-sized vectors
        std::vector<float> v(ggml_nelements(o));
        if (o->type == GGML_TYPE_I32) {
            std::vector<int32_t> iv(v.size());
            ggml_backend_tensor_get(o, iv.data(), 0, ggml_nbytes(o));
            for (size_t k = 0; k < v.size(); ++k) v[k] = (float) iv[k];
        } else {
            ggml_backend_tensor_get(o, v.data(), 0, ggml_nbytes(o));
        }
        res.push_back(std::move(v));
    }
    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(inbuf);
    ggml_free(ctx);
    return res;
}

int main(int argc, char ** argv) {
    // CPU_ONLY=1: CPU backend on both sides (no GPU), to check the test itself
    const char * cpu_only = getenv("CPU_ONLY");
    ggml_backend_t cuda = cpu_only && atoi(cpu_only) ? ggml_backend_cpu_init() : ggml_backend_cuda_init(0, nullptr, nullptr);
    ggml_backend_t cpu  = ggml_backend_cpu_init();
    if (!cuda || !cpu) {
        fprintf(stderr, "backend init failed\n");
        return 1;
    }
    FILE * fout = argc > 1 ? fopen(argv[1], "wb") : nullptr;

    struct named_case { std::string name; build_fn build; double tol; };
    std::vector<named_case> cases;

    // router: sqrt_softplus -> +bias -> top_k -> get_rows -> sum_rows -> div -> reshape -> scale
    for (int nt : {1, 3, 8, 32}) {
        for (int n_expert : {256, 128}) {
            for (int n_used : {6, 8}) {
                cases.push_back({"router nt=" + std::to_string(nt) + " ne=" + std::to_string(n_expert) + " used=" + std::to_string(n_used),
                    [=](ggml_context * ctx, std::function<void(ggml_tensor *, int)> in) {
                        ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, nt); in(logits, 0);
                        ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);     in(bias, 0);
                        ggml_tensor * l2     = ggml_scale(ctx, logits, 1.0f);
                        ggml_tensor * probs  = ggml_sqrt_softplus(ctx, l2);
                        ggml_tensor * sel    = ggml_add(ctx, probs, bias);
                        ggml_tensor * ids    = ggml_top_k(ctx, sel, n_used);
                        ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, nt), ids);
                        w = ggml_reshape_2d(ctx, w, n_used, nt);
                        ggml_tensor * wsum   = ggml_sum_rows(ctx, w);
                        w = ggml_div(ctx, w, wsum);
                        w = ggml_reshape_3d(ctx, w, 1, n_used, nt);
                        w = ggml_scale(ctx, w, 2.5f);
                        // ids is a non-contiguous VIEW of the argsort result: read it through a CONT
                        // (ggml_nbytes of the view spans n_expert*nt elements, not n_used*nt)
                        return std::vector<ggml_tensor *>{w, ggml_cont(ctx, ids)};
                    }, 1e-5});
            }
        }
    }

    int n_fail = 0;
    uint32_t seed = 4321;
    for (const auto & c : cases) {
        auto g = run(cuda, c.build, seed);
        auto r = run(cpu,  c.build, seed);
        ++seed;
        double max_rel = 0;
        for (size_t o = 0; o < g.size(); ++o) {
            double max_ref = 0, max_abs = 0;
            for (size_t k = 0; k < g[o].size(); ++k) {
                max_ref = std::max(max_ref, (double) std::fabs(r[o][k]));
                double d = std::fabs((double) g[o][k] - r[o][k]);
                if (!std::isfinite(g[o][k])) d = INFINITY;
                max_abs = std::max(max_abs, d);
            }
            max_rel = std::max(max_rel, max_abs / std::max(1.0, max_ref));
            if (fout) fwrite(g[o].data(), sizeof(float), g[o].size(), fout);
        }
        const bool ok = max_rel <= c.tol;
        if (!ok) ++n_fail;
        printf("%-4s %-50s max_rel_err=%.3g\n", ok ? "OK" : "FAIL", c.name.c_str(), max_rel);
    }
    if (fout) fclose(fout);
    printf("%zu cases, %d failed\n", cases.size(), n_fail);

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    return n_fail == 0 ? 0 : 1;
}
