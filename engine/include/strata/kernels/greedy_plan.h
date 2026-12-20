#pragma once

// One zero-initialized row per simultaneous pick. Reuse only in stream order.
typedef struct strata_greedy_row {
    unsigned long long best;
    int done;
    int reserved;
} strata_greedy_row;

// C and C++ callers pass compute capability as major * 10 + minor.
// The scratch area holds one int32 token ID per CUDA block.
static inline int strata_greedy_blocks(int sm, int vocab, int scratch_words) {
    if (vocab < 65536) return 1;
    int blocks = sm == 120 ? 128 : (sm == 86 ? 256 : 1);
    return scratch_words >= blocks ? blocks : 1;
}
