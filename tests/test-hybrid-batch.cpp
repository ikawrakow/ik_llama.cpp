#include "llama-hybrid-batch.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static bool check(const char * ids, std::initializer_list<uint32_t> expected,
                  uint32_t limit = 32, llm_arch arch = LLM_ARCH_NEMOCHONK) {
    const uint32_t n = (uint32_t) std::strlen(ids);
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (uint32_t i = 0; i < n; ++i) {
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = ids[i] - '0';
    }

    uint32_t offset = 0;
    for (uint32_t want : expected) {
        const uint32_t got = llama_hybrid_chunk_size(batch, offset, std::min(n - offset, limit), arch);
        if (got != want) {
            std::fprintf(stderr, "%s at offset %u: expected %u tokens, got %u\n", ids, offset, want, got);
            llama_batch_free(batch);
            return false;
        }
        offset += got;
    }
    llama_batch_free(batch);
    return offset == n;
}

int main() {
    const bool ok =
        check("000011122",  {4, 3, 2}) &&
        check("0000000011", {8, 2}) &&
        check("011111122",  {1, 6, 2}) &&
        check("000011122",  {3, 1, 3, 2}, 3) &&
        check("0000",       {4}) &&
        check("0123",       {4}) &&
        check("0101",       {1, 1, 2}) &&
        check("0011",       {2, 2}, 32, LLM_ARCH_QWEN4EXP) &&
        check("0011",       {1, 1, 2}, 32, LLM_ARCH_QWEN3NEXT);
    return ok ? 0 : 1;
}
