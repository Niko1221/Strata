// strata/core/defer_fold.hpp - pancake STRATA_VERIFY_DEFER_CPU: the late fold's arithmetic and the finite check's record, header-only.
//
// A deferred layer l combines without the CPU's expert rows; layer l+1 adds them to the residual (verify.cpp record_window late_add,
// kernels::defer_add_rows).  This header holds (1) the host reference of that fold, the one the parity test compares the GPU kernel
// with, and (2) the layout of the record STRATA_VERIFY_DEFER_CHECK=1 writes when a value is not finite.  No GPU, no engine state.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::core::defer_fold {

/// The finite check's record: kFinWords int32 words, written by the first thread that sees a non-finite value.
enum FinWord : int {
    kFinState = 0,    ///< 0 nothing found, 1 found (an atomic claim: the other words are written by the one that won it)
    kFinLayer = 1,    ///< the layer whose CPU rows these are (the deferred one)
    kFinKind = 2,     ///< kFinWeights, kFinRows or kFinResidual
    kFinToken = 3,    ///< token of the window
    kFinIndex = 4,    ///< expert entry j (weights, rows) or hyper-connection stream c (residual)
    kFinColumn = 5,   ///< column d (rows, residual); 0 for a weight
    kFinBits = 6,     ///< the value's float bits
    kFinWords = 8
};
enum FinKind : int { kFinWeights = 1, kFinRows = 2, kFinResidual = 3 };

inline const char* fin_kind_name(int kind) {
    return kind == kFinWeights ? "a routing weight" : kind == kFinRows ? "a CPU expert row (the pool's output)"
                                                                       : kind == kFinResidual ? "the residual after the fold" : "unknown";
}

/// 2 * sigmoid(x / hc) as the fused read computes it (fused_gr.cu): the pending write's coefficient.  expf here, __expf on the card:
/// the two differ by a few ulp, which the test's bound covers.
inline float write_coef(float inject, int hc) { return 2.0f * (1.0f / (1.0f + std::exp(-(inject / (float) hc)))); }

/// The fold for one token: s[d] = sum_j w[j] * parts[j][d] in the combine's order (the first product rounded, then one fma per expert),
/// then R[c][d] = fma(s[d], coef[c], R[c][d]) for every stream c.  parts: k rows of n_embd; R: hc rows of n_embd.
inline void fold_token(const float* parts, const float* w, const float* inject, float* R, int64_t n_embd, int k, int hc) {
    for (int64_t d = 0; d < n_embd; ++d) {
        float s = parts[d] * w[0];
        for (int j = 1; j < k; ++j) s = std::fma(parts[(int64_t) j * n_embd + d], w[j], s);
        for (int c = 0; c < hc; ++c) R[(int64_t) c * n_embd + d] = std::fma(s, write_coef(inject[c], hc), R[(int64_t) c * n_embd + d]);
    }
}

/// The record of a window the check found nothing wrong in is all zeros; this tells a caller (the host report, the test) whether
/// the check fired.
inline bool fin_found(const int32_t* rec) { return rec[kFinState] != 0; }

inline float fin_value(const int32_t* rec) {
    float f;
    std::memcpy(&f, &rec[kFinBits], sizeof f);
    return f;
}

}  // namespace strata::core::defer_fold
