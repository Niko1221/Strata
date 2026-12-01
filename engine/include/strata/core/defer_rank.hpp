// strata/core/defer_rank.hpp - pancake STRATA_VERIFY_DEFER_CPU's split of a layer's CPU rows into "on time" and "late", header-only.
//
// With STRATA_VERIFY_DEFER_CPU a deferred layer's CPU entries are of two kinds: HEAVY ones join their own layer (its combine waits for
// them) and the others join one layer late (record_window late_add).  An entry is heavy when its routing weight is >=
// STRATA_VERIFY_DEFER_CPU_BELOW (default 0.1), or, with STRATA_VERIFY_DEFER_CPU_TOP=N (KTransformers' rank guard, off by default),
// when it is among its token's top N entries by weight.  Two places must agree on the rule: the host pool, which computes the heavy
// experts first and raises the partial flag after them (expert_source.cpp), and the GPU's row copy (copy_rows_by_weight, which repeats
// the rule in a kernel).  Both use the rank defined here: the entries of the same token with a larger weight, ties broken by the
// lower index.  Host-only reference and the knob parsers; no GPU, no engine state.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

/// STRATA_VERIFY_DEFER_CPU_TOP: the number of top-weight entries per token that stay on time; 0 (unset, empty, not a number, >= 64) = off.
inline int defer_top_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0;
    char* end = nullptr;
    const long t = std::strtol(v, &end, 10);
    return end != v && *end == '\0' && t > 0 && t < 64 ? (int) t : 0;
}
inline int defer_top() {
    static const int top = defer_top_parse(std::getenv("STRATA_VERIFY_DEFER_CPU_TOP"));
    return top;
}

/// The rule.  w: the routing weights of the window's entries (token t's k entries at w[t*k .. t*k+k)); i: the entry; heavy: the weight
/// threshold (> 0); top: the rank guard (0 off).
inline bool defer_heavy_entry(const float* w, int64_t i, int k, float heavy, int top) {
    if (w[i] >= heavy) return true;
    if (top <= 0 || k <= 0) return false;
    const int64_t t0 = (i / k) * k;
    int rank = 0;
    for (int64_t m = t0; m < t0 + k; ++m)
        if (w[m] > w[i] || (w[m] == w[i] && m < i)) ++rank;
    return rank < top;
}

/// STRATA_VERIFY_DEFER_CPU_FOLD=<n> (0 / unset: off): a layer with at least one heavy job and at most n light jobs runs them all in one
/// pool pass and raises the partial flag after it: no second pass (its start, its gate/up -> down chain on one or two experts, the first
/// pass's idle tail), but post(l) also waits for the light rows.  Exact with respect to the split: the GPU picks its rows by the weight
/// rule above, not by when the pool wrote them, and a row's value does not depend on the pass that computed it (the pool cuts every
/// phase by output rows).  A layer with no heavy job stays one pass with the partial flag first (folding it would only make post(l) wait).
inline int defer_fold_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0;
    char* end = nullptr;
    const long f = std::strtol(v, &end, 10);
    return end != v && *end == '\0' && f > 0 && f < 1024 ? (int) f : 0;
}
inline int defer_fold_width() {
    static const int fold = defer_fold_parse(std::getenv("STRATA_VERIFY_DEFER_CPU_FOLD"));
    return fold;
}
inline bool defer_fold_light(int heavy_jobs, int light_jobs, int fold) {
    return fold > 0 && heavy_jobs > 0 && light_jobs > 0 && light_jobs <= fold;
}

/// STRATA_VERIFY_DEFER_CPU_BELOW=<w>: the weight threshold.  Unset or empty: kDeferBelowDefault.  A number above 0: that value; >= 1 means
/// every CPU row joins late (no split, no partial flag).  Anything else (not a number, <= 0, NaN): `ok` false and the default.
inline constexpr float kDeferBelowDefault = 0.1f;
inline float defer_below_parse(const char* v, bool* given, bool* ok) {
    *given = v != nullptr && v[0] != '\0';
    *ok = true;
    if (!*given) return kDeferBelowDefault;
    char* end = nullptr;
    const float f = std::strtof(v, &end);
    if (end == v || *end != '\0' || !(f > 0.0f)) {   // (NaN fails > 0)
        *ok = false;
        return kDeferBelowDefault;
    }
    return f;
}

}  // namespace strata::core
