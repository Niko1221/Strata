#pragma once
#include "../../../../include/strata/kernels/bf16_gemv.hpp"

namespace strata::kernels {
/// Qwen4 indexer K (128 rows) and Q (512 rows) over the same 2048-wide input.
bool qwen4_indexer_pair(const float* x, const uint16_t* key, const uint16_t* query,
                        float* k, float* q, int tokens, void* stream);
}
