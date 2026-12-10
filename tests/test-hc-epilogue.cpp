// Correctness check for the DeepSeek-V4 HC pre-mix chain on CUDA:
//   rms_norm (no weight, op_params[1] = 1) -> mul_mat(hc_fn [K x 24]) -> hc_pre (S = 4, Sinkhorn)
// With -cuda dsv4-hc=1 the CUDA backend runs this as k_rms_norm_mul_mat_partial + k_rms_norm_mul_mat_final_hc
// (fused warp epilogue). A SCALE(1.0) between the mul_mat and hc_pre prevents the epilogue fusion, so the same
// backend then runs partial + k_rms_norm_mul_mat_final + k_hc_pre.
//
// Usage:
//   test-hc-epilogue [out.bin [ref.bin]]
//     - always: compares CUDA against the CPU backend (tolerance check, prints max abs error)
//     - always: compares the fused epilogue bitwise against the two-kernel path
//     - out.bin: writes the raw CUDA outputs (mixes + hc_pre for every case) to this file
//     - ref.bin: compares the CUDA outputs bitwise against an earlier dump

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct hc_case {
    int   K;      // flattened hidden size (n_embd * hc)
    int   nt;     // tokens
    int   iters;
    float clamp;
    float xscale; // input magnitude
};

struct hc_result {
    std::vector<float> mixes;
    std::vector<float> out;
};

static hc_result run_case(ggml_backend_t backend, const hc_case & c, uint32_t seed, bool split_epilogue = false) {
    const int S = 4;
    const int N = S*(S + 2);

    ggml_init_params ip = { /*.mem_size =*/ 64*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.nt);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, N);
    ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    ggml_tensor * bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);

    ggml_tensor * normed = ggml_rms_norm(ctx, x, 1e-6f);
    normed->op_params[1] = 1; // as in build_hc_pre: allows the CUDA rms_norm + mul_mat fusion
    ggml_tensor * mixes  = ggml_mul_mat(ctx, w, normed);
    // x*1.0f is exact: same hc_pre input, but the epilogue fusion does not apply
    ggml_tensor * hc_in  = split_epilogue ? ggml_scale(ctx, mixes, 1.0f) : mixes;
    ggml_tensor * out    = ggml_hc_pre(ctx, hc_in, scale, bias, S, c.iters, 1e-6f, c.clamp);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) c.K*c.nt), hw((size_t) c.K*N), hs(3), hb(N);
    for (auto & v : hx) v = c.xscale*nd(rng);
    for (auto & v : hw) v = nd(rng)/std::sqrt((float) c.K) * 4.0f;
    for (auto & v : hs) v = 0.5f + 0.5f*std::fabs(nd(rng));
    for (auto & v : hb) v = 0.5f*nd(rng);
    ggml_backend_tensor_set(x,     hx.data(), 0, hx.size()*sizeof(float));
    ggml_backend_tensor_set(w,     hw.data(), 0, hw.size()*sizeof(float));
    ggml_backend_tensor_set(scale, hs.data(), 0, hs.size()*sizeof(float));
    ggml_backend_tensor_set(bias,  hb.data(), 0, hb.size()*sizeof(float));

    ggml_backend_graph_compute(backend, gf);

    hc_result r;
    r.mixes.resize(ggml_nelements(mixes));
    r.out.resize(ggml_nelements(out));
    ggml_backend_tensor_get(mixes, r.mixes.data(), 0, r.mixes.size()*sizeof(float));
    ggml_backend_tensor_get(out,   r.out.data(),   0, r.out.size()*sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

int main(int argc, char ** argv) {
#ifndef GGML_USE_CUDA
    (void) argc; (void) argv;
    printf("test-hc-epilogue: built without CUDA, skipping\n");
    return 0;
#else
    const char * out_path = argc > 1 ? argv[1] : nullptr;
    const char * ref_path = argc > 2 ? argv[2] : nullptr;

    ggml_backend_t cuda = ggml_backend_cuda_init(0, "dsv4-hc=1", nullptr);
    ggml_backend_t cpu  = ggml_backend_cpu_init();
    if (!cuda || !cpu) {
        fprintf(stderr, "backend init failed\n");
        return 1;
    }

    const hc_case cases[] = {
        { 20480,  1, 20, 0.0f,  1.0f },  // DeepSeek-V4.1-Flash decode
        { 20480,  1, 20, 0.0f, 30.0f },  // large activations
        { 20480,  1,  2, 0.0f,  1.0f },  // iters == 2 (one loop round; CPU hc_pre asserts iters > 1)
        { 20480,  1, 20, 2.0f,  1.0f },  // clamp active
        { 20480,  3, 20, 0.0f,  1.0f },  // small batch
        { 20480, 32, 20, 0.0f,  1.0f },  // fusion limit (x->ne[1] <= 32)
        { 16384,  2, 20, 0.0f,  1.0f },  // K = 4*4096
        {  1000,  2,  7, 0.0f,  1.0f },  // K not a multiple of the chunk size
        { 40000,  1, 20, 0.0f,  1.0f },  // n_chunks > 8*32: second load round in the fused reduction
    };

    std::vector<float> dump;
    bool ok = true;
    for (size_t i = 0; i < sizeof(cases)/sizeof(cases[0]); ++i) {
        const hc_case & c = cases[i];
        hc_result g = run_case(cuda, c, 1234 + (uint32_t) i);
        hc_result s = run_case(cuda, c, 1234 + (uint32_t) i, true);
        hc_result h = run_case(cpu,  c, 1234 + (uint32_t) i);
        const bool bitwise = g.mixes.size() == s.mixes.size() && g.out.size() == s.out.size() &&
            memcmp(g.mixes.data(), s.mixes.data(), g.mixes.size()*sizeof(float)) == 0 &&
            memcmp(g.out.data(),   s.out.data(),   g.out.size()*sizeof(float)) == 0;

        double emix = 0.0, eout = 0.0;
        bool finite = true;
        for (size_t k = 0; k < g.mixes.size(); ++k) {
            emix = std::max(emix, (double) std::fabs(g.mixes[k] - h.mixes[k]) / (1.0 + std::fabs(h.mixes[k])));
            finite = finite && std::isfinite(g.mixes[k]);
        }
        for (size_t k = 0; k < g.out.size(); ++k) {
            eout = std::max(eout, (double) std::fabs(g.out[k] - h.out[k]));
            finite = finite && std::isfinite(g.out[k]);
        }
        const bool pass = finite && emix < 1e-3 && eout < 2e-3 && bitwise;
        ok = ok && pass;
        printf("case %zu: K=%5d nt=%2d iters=%2d clamp=%.1f  max rel err mixes %.3e  max abs err hc_pre %.3e  fused==two-kernel %s  %s\n",
                i, c.K, c.nt, c.iters, c.clamp, emix, eout, bitwise ? "bitwise" : "DIFFERS", pass ? "OK" : "FAIL");

        dump.insert(dump.end(), g.mixes.begin(), g.mixes.end());
        dump.insert(dump.end(), g.out.begin(),   g.out.end());
    }

    if (out_path) {
        FILE * f = fopen(out_path, "wb");
        if (!f || fwrite(dump.data(), sizeof(float), dump.size(), f) != dump.size()) {
            fprintf(stderr, "cannot write %s\n", out_path);
            ok = false;
        }
        if (f) fclose(f);
    }
    if (ref_path) {
        std::vector<float> ref(dump.size());
        FILE * f = fopen(ref_path, "rb");
        size_t n = f ? fread(ref.data(), sizeof(float), ref.size(), f) : 0;
        if (f) fclose(f);
        if (n != ref.size()) {
            fprintf(stderr, "cannot read %s (or size mismatch)\n", ref_path);
            ok = false;
        } else {
            size_t ndiff = 0, first = 0;
            for (size_t k = 0; k < dump.size(); ++k) {
                if (memcmp(&dump[k], &ref[k], sizeof(float)) != 0) {
                    if (ndiff++ == 0) first = k;
                }
            }
            if (ndiff == 0) {
                printf("bitwise identical to %s (%zu floats)\n", ref_path, dump.size());
            } else {
                printf("NOT bitwise identical to %s: %zu of %zu floats differ, first at %zu (%.9g vs %.9g)\n",
                        ref_path, ndiff, dump.size(), first, dump[first], ref[first]);
                ok = false;
            }
        }
    }

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
#endif
}
