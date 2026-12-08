// CUDA fusion test: mul_multi_add + fused_rms_norm in one kernel, and the register-cached fused_rms_norm.
//
// Runs the shapes of DeepSeek-V4 decode/small batches on CUDA and on the CPU backend and prints
// max abs / relative error vs CPU. The CUDA results are also compared bitwise against a second CUDA backend
// with -cuda fusion=0 (separate mul_multi_add and fused_rms_norm kernels).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// byte comparison: float == would treat +0 and -0 as equal
static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0);
}

struct sk_case {
    int  kind;      // 0: mul_multi_add + fused_rms_norm, 1: fused_rms_norm only
    int  ncols;
    int  nused;     // kind 0: hc streams
    int  nrows;     // tokens
    bool mm_out;    // kind 0: mul_multi_add result is a graph output too
};

static std::vector<float> run_case(ggml_backend_t backend, const sk_case & c, uint32_t seed,
        std::vector<float> * mm_result) {
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = nullptr, * w = nullptr, * mm = nullptr, * out = nullptr;
    ggml_tensor * gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.ncols);
    if (c.kind == 0) {
        x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.ncols, c.nused, c.nrows);
        w  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, c.nused, c.nrows, 1);
        mm = ggml_mul_multi_add(ctx, x, w);
        out = ggml_fused_rms_norm(ctx, mm, gamma, 1e-6f);
        if (c.mm_out) ggml_set_output(mm);
    } else {
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.ncols, c.nrows);
        out = ggml_fused_rms_norm(ctx, x, gamma, 1e-6f);
    }
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    if (mm && c.mm_out) ggml_build_forward_expand(gf, mm);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    (void) inbuf;
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(galloc, gf);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    auto fill = [&](ggml_tensor * t) {
        std::vector<float> v(ggml_nelements(t));
        for (auto & f : v) f = ud(rng);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    };
    fill(x);
    fill(gamma);
    if (w) fill(w);

    ggml_backend_graph_compute(backend, gf);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    if (mm_result) {
        mm_result->clear();
        if (mm && c.mm_out) {
            mm_result->resize(ggml_nelements(mm));
            ggml_backend_tensor_get(mm, mm_result->data(), 0, ggml_nbytes(mm));
        }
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

    std::vector<sk_case> cases;
    for (int nrows : {1, 2, 3, 8, 17, 32}) {
        for (int ncols : {4096, 5120, 7168, 1280, 512, 288}) {
            for (int nused : {4, 1, 8}) {
                cases.push_back({0, ncols, nused, nrows, false});
                cases.push_back({0, ncols, nused, nrows, true});
            }
            cases.push_back({1, ncols, 0, nrows, false});
        }
        cases.push_back({1, 128, 0, nrows, false});   // below 256: original path
        cases.push_back({1, 16384, 0, nrows, false}); // npt > 8: original path
    }

    int n_fail = 0;
    uint32_t seed = 1234;
    for (const auto & c : cases) {
        std::vector<float> mm_gpu, mm_gpu0, mm_cpu;
        auto g  = run_case(cuda,  c, seed, &mm_gpu);
        auto g0 = run_case(cuda0, c, seed, &mm_gpu0);
        auto r  = run_case(cpu,   c, seed, &mm_cpu);
        const bool bitwise = same_bits(g, g0) && same_bits(mm_gpu, mm_gpu0);
        ++seed;
        double max_abs = 0, max_ref = 0;
        for (size_t k = 0; k < g.size(); ++k) {
            max_abs = std::max(max_abs, (double) std::fabs(g[k] - r[k]));
            max_ref = std::max(max_ref, (double) std::fabs(r[k]));
            if (!std::isfinite(g[k])) max_abs = INFINITY;
        }
        double mm_abs = 0;
        for (size_t k = 0; k < mm_gpu.size() && k < mm_cpu.size(); ++k) {
            mm_abs = std::max(mm_abs, (double) std::fabs(mm_gpu[k] - mm_cpu[k]));
        }
        const bool ok = max_abs <= 1e-4*std::max(1.0, max_ref) && mm_abs <= 1e-4 && mm_gpu.size() == mm_cpu.size() && bitwise;
        if (!ok) ++n_fail;
        printf("%-4s kind=%d ncols=%5d nused=%d nrows=%2d mm_out=%d  max_abs=%.3g (ref max %.3g) mm_abs=%.3g  fusion=0: %s\n",
                ok ? "OK" : "FAIL", c.kind, c.ncols, c.nused, c.nrows, (int) c.mm_out, max_abs, max_ref, mm_abs,
                bitwise ? "bitwise" : "DIFFERS");
    }
    printf("%zu cases, %d failed\n", cases.size(), n_fail);

    ggml_backend_free(cuda);
    ggml_backend_free(cuda0);
    ggml_backend_free(cpu);
    return n_fail == 0 ? 0 : 1;
}
