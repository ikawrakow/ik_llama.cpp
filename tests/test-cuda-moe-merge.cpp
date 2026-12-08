// CUDA fusion test: MoE merge ADD(a, b) -> MUL_MULTI_ADD [-> ADD(shared expert)] in one kernel.
//
// CUDA vs CPU (tolerance), and bitwise against a second CUDA backend with -cuda fusion=0 (separate kernels).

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

// byte comparison: float == would treat +0 and -0 as equal
static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0);
}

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
    (void) argc; (void) argv;
    ggml_backend_t cuda  = ggml_backend_cuda_init(0, nullptr, nullptr);
    ggml_backend_t cuda0 = ggml_backend_cuda_init(0, "fusion=0", nullptr);
    ggml_backend_t cpu   = ggml_backend_cpu_init();
    if (!cuda || !cuda0 || !cpu) {
        fprintf(stderr, "backend init failed\n");
        return 1;
    }

    struct named_case { std::string name; build_fn build; double tol; };
    std::vector<named_case> cases;

    // MoE merge: experts = a + b; moe = mul_multi_add(experts, w [, scales, ids]); out = moe + shexp
    for (int nt : {1, 2, 5, 32}) {
        for (int ne0 : {5120, 4096}) {
            for (int variant = 0; variant < 4; ++variant) {
                const bool final_add = variant & 1, scaled = variant & 2;
                cases.push_back({"moemerge nt=" + std::to_string(nt) + " ne0=" + std::to_string(ne0) +
                        " final_add=" + std::to_string(final_add) + " scaled=" + std::to_string(scaled),
                    [=](ggml_context * ctx, std::function<void(ggml_tensor *, int)> in) {
                        const int n_used = 6, n_expert = 64;
                        ggml_tensor * a  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, n_used, nt); in(a, 0);
                        ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, n_used, nt); in(b, 0);
                        ggml_tensor * w  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, nt);   in(w, 0);
                        ggml_tensor * sh = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);         in(sh, 0);
                        ggml_tensor * a2 = ggml_scale(ctx, a, 1.0f);   // graph nodes, as in the model
                        ggml_tensor * b2 = ggml_scale(ctx, b, 1.0f);
                        ggml_tensor * sh2 = ggml_scale(ctx, sh, 1.0f);
                        ggml_tensor * e  = ggml_add(ctx, a2, b2);
                        ggml_tensor * r  = ggml_mul_multi_add(ctx, e, w);
                        if (scaled) {
                            ggml_tensor * sc  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);       in(sc, 0);
                            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, nt);     in(ids, n_expert);
                            r->src[2] = sc;
                            r->src[3] = ids;
                        }
                        ggml_tensor * out = final_add ? ggml_add(ctx, r, sh2) : r;
                        return std::vector<ggml_tensor *>{out};
                    }, 1e-4});
            }
        }
    }

    int n_fail = 0;
    uint32_t seed = 4321;
    for (const auto & c : cases) {
        auto g  = run(cuda,  c.build, seed);
        auto g0 = run(cuda0, c.build, seed);
        auto r  = run(cpu,   c.build, seed);
        ++seed;
        bool bitwise = g.size() == g0.size();
        for (size_t o = 0; bitwise && o < g.size(); ++o) {
            bitwise = same_bits(g[o], g0[o]);
        }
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
        }
        const bool ok = max_rel <= c.tol && bitwise;
        if (!ok) ++n_fail;
        printf("%-4s %-50s max_rel_err=%.3g  fusion=0: %s\n", ok ? "OK" : "FAIL", c.name.c_str(), max_rel, bitwise ? "bitwise" : "DIFFERS");
    }
    printf("%zu cases, %d failed\n", cases.size(), n_fail);

    ggml_backend_free(cuda);
    ggml_backend_free(cuda0);
    ggml_backend_free(cpu);
    return n_fail == 0 ? 0 : 1;
}
