#pragma once
#include "../../../../include/strata/kernels/bf16_gemv.hpp"

namespace strata::kernels {
#ifdef STRATA_Q4_LITE
// Both PLE projections must use the same SG16 reduction as the window.
bool qwen4_ple_window_supported(void* stream);

#endif
/// Qwen4 indexer K (128 rows) and Q (512 rows) over the same 2048-wide input.
#ifdef STRATA_Q4_LITE
struct Qwen4IndexPair {
    const float* x;
    const uint16_t *key, *query;
    float *k, *q;
};
bool qwen4_indexer_supported(const Qwen4IndexPair& pair, int tokens, void* stream);
bool qwen4_indexer_pair(const float* x, const uint16_t* key, const uint16_t* query,
                        float* k, float* q, int tokens, void* stream);
#endif
}
