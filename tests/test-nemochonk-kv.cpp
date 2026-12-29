// Run with a NemoChonk GGUF as argv[1] or LLAMACPP_TEST_MODELFILE.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using graph_sizes = std::vector<int64_t>;

// Every token requests logits, so each output tensor gives the width of one graph.
static int record_graph_size(ggml_tensor * t, bool ask, void * data) {
    if (ask && std::strcmp(t->name, "result_output") == 0) {
        static_cast<graph_sizes *>(data)->push_back(t->ne[1]);
    }
    return 0;
}

static bool test_nemochonk_kv(llama_context * ctx, graph_sizes & sizes) {
    llama_pos pos[5] = {};
    auto decode = [&](const char * ids, const graph_sizes & expected = {}) {
        sizes.clear();
        const int n = (int) std::strlen(ids);
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            const llama_seq_id seq = ids[i] - '0';
            batch.token[i]     = 1 + pos[seq];
            batch.pos[i]       = pos[seq]++;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i]    = 1;
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            std::fprintf(stderr, "decode(%s) returned %d\n", ids, rc);
        }
        if (rc == 0 && !expected.empty() && sizes != expected) {
            std::fprintf(stderr, "decode(%s) expected graph sizes", ids);
            for (auto size : expected) {
                std::fprintf(stderr, " %lld", (long long) size);
            }
            std::fprintf(stderr, ", got");
            for (auto size : sizes) {
                std::fprintf(stderr, " %lld", (long long) size);
            }
            std::fprintf(stderr, "\n");
            return false;
        }
        return rc == 0;
    };

    if (!decode("000011122", {4, 3, 2}) || !decode("0000000011", {8, 2})) {
        return false;
    }

    auto fragment_cache = [&]() {
        llama_synchronize(ctx);
        llama_kv_cache_clear(ctx);
        std::fill_n(pos, 5, 0);

        // Remove sequence 4 to leave gaps of 4, 4 and 3 cells separated by sequence 3.
        if (!decode("4444") || !decode("3333333") || !decode("4444") ||
                !decode("3333333") || !decode("444") || !decode("3333333")) {
            return false;
        }
        llama_synchronize(ctx);
        if (!llama_kv_cache_seq_rm(ctx, 4, -1, -1)) {
            return false;
        }
        auto view = llama_kv_cache_view_init(ctx, 1);
        llama_kv_cache_view_update(ctx, &view);
        const bool fragmented = view.n_cells == 32 && view.used_cells == 21 && view.max_contiguous == 4;
        llama_kv_cache_view_free(&view);
        return fragmented;
    };

    const auto ubatch = llama_n_ubatch(ctx);
    auto check_recovery = [&]() {
        return llama_get_kv_cache_used_cells(ctx) == 30 && llama_n_ubatch(ctx) == ubatch &&
               decode("1") && decode("2") && llama_get_kv_cache_used_cells(ctx) == 32;
    };

    // The six-token run must split both when another sequence follows and
    // when it is the only sequence left in the batch.
    return fragment_cache() && decode("011111122", {1, 3, 3, 2}) && check_recovery() &&
           fragment_cache() && decode("000111111", {3, 3, 3}) && check_recovery();
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : std::getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || !*path) {
        std::fprintf(stderr, "Skipping NemoChonk KV test without a model\n");
        return 77;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.n_seq_max = 5;
    mp.n_ubatch = 32;
    mp.flash_attn = false;
    mp.repack_tensors = false;
    llama_model * model = llama_model_load_from_file(path, mp);
    int rc = 1;
    if (model) {
        char arch[64] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        if (std::strcmp(arch, "nemochonk") != 0) {
            std::fprintf(stderr, "Skipping fragmented KV test for %s\n", arch);
            rc = 77;
        } else {
            graph_sizes sizes;
            auto cp = llama_context_default_params();
            cp.cb_eval = record_graph_size;
            cp.cb_eval_user_data = &sizes;
            cp.n_ctx = cp.n_batch = cp.n_ubatch = 32;
            cp.n_seq_max = 5;
            cp.flash_attn = false;
            cp.defrag_thold = -1;
            if (auto * ctx = llama_init_from_model(model, cp)) {
                rc = test_nemochonk_kv(ctx, sizes) ? 0 : 1;
                llama_free(ctx);
            }
        }
        llama_free_model(model);
    }
    llama_backend_free();
    return rc;
}
