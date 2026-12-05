#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static constexpr int vocab = 256;
static constexpr int shared_prefix = 19;
static constexpr double tolerance = 1e-4;

struct item {
    int seq, pos, tok;
};

using logits = std::vector<std::vector<std::vector<float>>>;

static void quiet(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static llama_context * context(llama_model * model, int ub, bool fused, bool single = false, bool all = false) {
    auto p = llama_context_default_params();
    p.n_ctx = 256;
    p.n_batch = 128;
    p.n_ubatch = ub;
    p.n_seq_max = single ? 1 : 2;
    p.n_threads = 4;
    p.n_threads_batch = 4;
    p.flash_attn = true;
    p.offload_kqv = false;
    p.type_k = GGML_TYPE_F16;
    p.type_v = GGML_TYPE_F16;
    p.idx_type_k = GGML_TYPE_F16;
    p.fused_idx_topk = fused;
    p.logits_all = all;
    auto c = llama_init_from_model(model, p);
    if (!c) {
        throw std::runtime_error("context init failed");
    }
    return c;
}

static std::vector<std::vector<float>> eval(llama_context * c, const std::vector<item> & items) {
    auto b = llama_batch_init(items.size(), 0, 1);
    b.n_tokens = items.size();
    for (size_t i = 0; i < items.size(); ++i) {
        b.token[i] = items[i].tok;
        b.pos[i] = items[i].pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = items[i].seq;
        b.logits[i] = 1;
    }
    int rc = llama_decode(c, b);
    llama_batch_free(b);
    if (rc) {
        throw std::runtime_error("decode failed: " + std::to_string(rc));
    }
    std::vector<std::vector<float>> rows;
    for (size_t i = 0; i < items.size(); ++i) {
        auto l = llama_get_logits_ith(c, i);
        if (!l) {
            throw std::runtime_error("missing logits");
        }
        rows.emplace_back(l, l + vocab);
    }
    return rows;
}

static std::vector<std::vector<float>> single_eval(llama_context * c, std::vector<item> items) {
    for (auto & x : items) {
        x.seq = 0;
    }
    return eval(c, items);
}

static item token(int seq, int pos) {
    return {seq, pos, 3 + (pos*37 + (pos < shared_prefix ? 0 : seq)*71)%240};
}

static double difference(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != vocab || b.size() != vocab) {
        throw std::runtime_error("missing logits row");
    }
    double worst = 0;
    for (int j = 0; j < vocab; ++j) {
        if (!std::isfinite(a[j]) || !std::isfinite(b[j])) {
            throw std::runtime_error("nonfinite logits");
        }
        worst = std::max(worst, double(std::abs(a[j] - b[j])));
    }
    return worst;
}

static void compare(const logits & ref, const logits & out, const std::string & tag) {
    double worst = 0;
    int mismatches = 0;
    for (size_t s = 0; s < ref.size(); ++s) {
        for (size_t p = 0; p < ref[s].size(); ++p) {
            const auto & a = ref[s][p];
            const auto & b = out[s][p];
            worst = std::max(worst, difference(a, b));
            if (std::max_element(a.begin(), a.end()) - a.begin() !=
                std::max_element(b.begin(), b.end()) - b.begin()) {
                ++mismatches;
            }
        }
    }
    printf("RESULT %s max_abs=%.9g argmax_mismatch=%d\n", tag.c_str(), worst, mismatches);
    if (worst >= tolerance || mismatches) {
        throw std::runtime_error("parallel logits differ from isolated sequences");
    }
}

static void numerical_tests(llama_model * model) {
    constexpr int length = 128;
    for (int ub : {32, 7}) {
        for (bool fused : {true, false}) {
            for (int kind = 0; kind < 4; ++kind) {
                auto c = context(model, ub, fused);
                auto r0 = context(model, ub, fused, true);
                auto r1 = context(model, ub, fused, true);
                llama_context * refs[] = {r0, r1};
                logits out(2, std::vector<std::vector<float>>(length));
                logits matched(2, std::vector<std::vector<float>>(length));
                std::vector<item> order;
                if (kind == 0) {
                    for (int p = 0; p < length; ++p) {
                        order.push_back(token(0, p));
                        order.push_back(token(1, p));
                    }
                } else if (kind == 1) {
                    for (int sid = 0; sid < 2; ++sid) {
                        for (int p = 0; p < length; ++p) {
                            order.push_back(token(sid, p));
                        }
                    }
                } else if (kind == 2) {
                    for (int p = 0; p < shared_prefix; ++p) {
                        order.push_back(token(0, p));
                    }
                    for (int p = 0; p < length; ++p) {
                        if (p >= shared_prefix) {
                            order.push_back(token(0, p));
                        }
                        order.push_back(token(1, p));
                    }
                } else {
                    for (int p = 0; p < shared_prefix; ++p) {
                        auto row = eval(c, {token(0, p)})[0];
                        out[0][p] = out[1][p] = row;
                        for (int sid = 0; sid < 2; ++sid) {
                            matched[sid][p] = single_eval(refs[sid], {token(sid, p)})[0];
                        }
                    }
                    llama_kv_cache_seq_cp(c, 0, 1, 0, -1);
                    for (int p = shared_prefix; p < length; ++p) {
                        order.push_back(token(0, p));
                        order.push_back(token(1, p));
                    }
                }
                size_t chunk = kind == 1 ? 13 : ((kind == 0 || kind == 3) ? 2 : 11);
                for (size_t start = 0; start < order.size(); start += chunk) {
                    std::vector<item> batch(order.begin() + start, order.begin() + std::min(order.size(), start + chunk));
                    auto rows = eval(c, batch);
                    for (size_t i = 0; i < batch.size(); ++i) {
                        out[batch[i].seq][batch[i].pos] = rows[i];
                    }
                    for (int sid = 0; sid < 2; ++sid) {
                        std::vector<item> only;
                        for (const auto & x : batch) {
                            if (x.seq == sid) {
                                only.push_back(x);
                            }
                        }
                        if (!only.empty()) {
                            auto rows_ref = single_eval(refs[sid], only);
                            for (size_t i = 0; i < only.size(); ++i) {
                                matched[sid][only[i].pos] = rows_ref[i];
                            }
                        }
                    }
                }
                compare(matched, out, "ub" + std::to_string(ub) + (fused ? "-fused" : "-plain") + "-layout" + std::to_string(kind));
                llama_free(c);
                llama_free(r0);
                llama_free(r1);
            }
        }
    }
}

static void checkpoint_test(llama_model * model) {
    auto c = context(model, 32, true);
    auto a = context(model, 32, true, true);
    auto b = context(model, 32, true, true);
    for (int p = 0; p < 24; ++p) {
        eval(c, {token(0, p), token(1, p)});
        single_eval(a, {token(0, p)});
        single_eval(b, {token(1, p)});
    }
    auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    auto size = llama_state_seq_get_size(c, 0, flags);
    std::vector<uint8_t> bytes(size);
    if (llama_state_seq_get_data(c, bytes.data(), size, 0, flags) != size) {
        throw std::runtime_error("checkpoint save failed");
    }
    for (int p = 24; p < 40; ++p) {
        eval(c, {token(1, p)});
        single_eval(b, {token(1, p)});
    }
    for (int p = 24; p < 36; ++p) {
        eval(c, {token(0, p)});
    }
    if (llama_state_seq_set_data(c, bytes.data(), size, 0, flags) != size) {
        throw std::runtime_error("checkpoint restore refused");
    }
    double worst = 0;
    for (int p = 24; p < 40; ++p) {
        worst = std::max(worst, difference(eval(c, {token(0, p)})[0], single_eval(a, {token(0, p)})[0]));
    }
    for (int p = 40; p < 48; ++p) {
        worst = std::max(worst, difference(eval(c, {token(1, p)})[0], single_eval(b, {token(1, p)})[0]));
    }
    llama_kv_cache_seq_rm(c, 0, -1, -1);
    bool refused = llama_state_seq_set_data(c, bytes.data(), size, 0, flags) == 0;
    printf("CHECKPOINT max_abs=%.9g missing_cells_refused=%d\n", worst, refused);
    if (worst >= tolerance || !refused) {
        throw std::runtime_error("partial checkpoint regression");
    }
    llama_free(c);
    llama_free(a);
    llama_free(b);
}

static void null_logits_test(llama_model * model) {
    for (bool all : {false, true}) {
        auto c = context(model, 32, true, false, all);
        auto ref = context(model, 32, true, true);
        auto batch = llama_batch_init(4, 0, 1);
        batch.n_tokens = 4;
        auto original = batch.logits;
        batch.logits = nullptr;
        for (int i = 0; i < 4; ++i) {
            batch.token[i] = 11 + i;
            batch.pos[i] = i/2;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 1 - i%2;
        }
        auto expected = single_eval(ref, {{0, 0, 12}, {0, 1, 14}})[1];
        if (llama_decode(c, batch)) {
            throw std::runtime_error("null logits decode failed");
        }
        auto actual = llama_get_logits_ith(c, 3);
        if (!actual) {
            throw std::runtime_error("null logits output missing");
        }
        double worst = difference(expected, std::vector<float>(actual, actual + vocab));
        if (all) {
            for (int i = 0; i < 4; ++i) {
                if (!llama_get_logits_ith(c, i)) {
                    throw std::runtime_error("logits_all output missing");
                }
            }
        }
        printf("NULL_LOGITS all=%d max_abs=%.9g\n", all, worst);
        if (worst >= tolerance) {
            throw std::runtime_error("regroup changed implicit logits selection");
        }
        batch.logits = original;
        llama_batch_free(batch);
        llama_free(c);
        llama_free(ref);
    }
}

static void position_guard_test(llama_model * model) {
#if defined(__unix__) || defined(__APPLE__)
    auto c = context(model, 32, true);
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) {
        throw std::runtime_error("page size unavailable");
    }
    void * region = mmap(nullptr, 2*page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        throw std::runtime_error("mmap failed");
    }
    if (mprotect((char *) region + page, page, PROT_NONE)) {
        munmap(region, 2*page);
        throw std::runtime_error("mprotect failed");
    }
    auto batch = llama_batch_init(4, 0, 1);
    batch.n_tokens = 4;
    auto original = batch.pos;
    batch.pos = (llama_pos *) ((char *) region + page - 4*sizeof(llama_pos));
    for (int i = 0; i < 4; ++i) {
        batch.token[i] = 11 + i;
        batch.pos[i] = i/2;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = i%2;
        batch.logits[i] = 1;
    }
    int rc = llama_decode(c, batch);
    batch.pos = original;
    llama_batch_free(batch);
    munmap(region, 2*page);
    llama_free(c);
    if (rc) {
        throw std::runtime_error("guarded position decode failed");
    }
    puts("POSITION_GUARD passed");
#else
    (void) model;
    puts("POSITION_GUARD skipped: requires POSIX virtual memory");
#endif
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <synthetic-qwen4-fixture.gguf>\n", argv[0]);
        return 2;
    }
    try {
        llama_log_set(quiet, nullptr);
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        auto model = llama_model_load_from_file(argv[1], mp);
        if (!model || llama_n_vocab(model) != vocab) {
            throw std::runtime_error("expected a generated Qwen4 fixture with vocabulary 256");
        }
        numerical_tests(model);
        checkpoint_test(model);
        null_logits_test(model);
        position_guard_test(model);
        llama_free_model(model);
        llama_backend_free();
        puts("PASS");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
