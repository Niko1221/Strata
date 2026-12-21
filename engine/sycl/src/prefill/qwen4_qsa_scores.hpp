#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::prefill::qwen4_qsa {

// Reuse the same packed projections across selection batches in one chunk.
// The output holds only one batch of scores at a time.
struct ScorePlan {
    const float *keys, *query, *dead;
    const int32_t* steps;
    int64_t blocks, rows, stride;
    void* key_buffer;
    size_t key_bytes;
    void* query_buffer;
    size_t query_bytes;
    float* scores;
};

#ifdef STRATA_HAS_QWEN4_QSA_PACKED
bool prepare_scores(sycl::queue&, const ScorePlan&);
bool score_blocks(sycl::queue&, const ScorePlan&, int64_t begin, int64_t count, int64_t completed);
// The final argument is the largest cell count in this batch.
bool select_blocks(sycl::queue&, const float*, const int32_t*, int64_t rows, int64_t stride, int64_t cap,
                   int32_t* ids, int64_t cells);
#else
inline bool prepare_scores(sycl::queue&, const ScorePlan&) { return false; }
inline bool score_blocks(sycl::queue&, const ScorePlan&, int64_t, int64_t, int64_t) { return false; }
inline bool select_blocks(sycl::queue&, const float*, const int32_t*, int64_t, int64_t, int64_t, int32_t*, int64_t) {
    return false;
}
#endif

} // namespace strata::prefill::qwen4_qsa
