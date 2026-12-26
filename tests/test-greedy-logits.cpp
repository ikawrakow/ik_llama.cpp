// llama_sample_token_greedy_logits returns the index std::max_element gives, also with equal values, NaN and infinities.

#undef NDEBUG
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    for (int n : {1, 7, 1023, 1024, 1025, 5000, 32000}) {
        for (int rep = 0; rep < 200; ++rep) {
            std::vector<float> logits(n);
            for (auto & x : logits) {
                x = rep % 2 ? normal(rng) : std::round(normal(rng)); // rounded: many equal maxima
            }
            switch (rep % 6) {
                case 1: logits[rng() % n] = NAN; break;
                case 2: logits[0]         = NAN; break;
                case 3: logits[rng() % n] = INFINITY; break;
                case 4: std::fill(logits.begin(), logits.end(), -INFINITY); break;
                default: break;
            }
            const llama_token expected = std::max_element(logits.begin(), logits.end()) - logits.begin();
            assert(llama_sample_token_greedy_logits(nullptr, logits.data(), n) == expected);
        }
    }
    printf("test-greedy-logits: OK\n");
    return 0;
}
