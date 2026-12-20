#pragma once
#include "parallel_top1.cuh"

namespace strata::greedy {

// The first word remains the sticky activation error flag. One result per
// verification row (current token and at most three MTP proposals) follows.
// Work stays on the device. Zero the full packet at the start of a step.
struct Q38Readout {
    static constexpr int vocab = 248320;
    static constexpr int max_rows = 4;
    int words[1 + max_rows];
    strata_greedy_row work[max_rows];

    static constexpr bool supports(int sm, int n) {
#ifdef STRATA_HAS_PARALLEL_GREEDY
        return n == vocab && (sm == 86 || sm == 120);
#else
        return false;
#endif
    }

#ifdef STRATA_HAS_PARALLEL_GREEDY
    static void launch(const float* logits, int rows, Q38Readout* device, cudaStream_t s) {
        checked_select<vocab, 64>(logits, rows, device->words, device->work, s);
    }
#endif
};

}  // namespace strata::greedy
