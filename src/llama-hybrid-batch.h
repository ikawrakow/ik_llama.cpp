#pragma once

#include "llama.h"
#include "llama-arch.h"

#include <unordered_set>

// The hybrid builder accepts one sequence or one token per distinct sequence.
// Only mixed windows with repeated primary IDs need to be split.
inline uint32_t llama_hybrid_chunk_size(const llama_batch & batch, uint32_t offset, uint32_t count, llm_arch arch) {
    if (count < 2 || !batch.n_seq_id || !batch.seq_id) {
        return count;
    }
    for (uint32_t i = offset; i < offset + count; ++i) {
        if (batch.n_seq_id[i] <= 0 || !batch.seq_id[i]) {
            return count;
        }
    }

    const llama_seq_id first = batch.seq_id[offset][0];
    uint32_t run = 1;
    while (run < count && batch.seq_id[offset + run][0] == first) {
        ++run;
    }
    if (run == count) {
        return count;
    }

    // A longer first run already proves that the window contains repeats.
    if (run == 1) {
        std::unordered_set<llama_seq_id> seen;
        seen.reserve(count);
        for (uint32_t i = offset; i < offset + count; ++i) {
            if (!seen.insert(batch.seq_id[i][0]).second) {
                return 1;
            }
        }
        return count;
    }

    return arch == LLM_ARCH_NEMOCHONK || arch == LLM_ARCH_QWEN4EXP ? run : 1;
}
