// engine/src/inkling2/hip/ink_hip_cap.h
// Pure host/device logic of the ink-cap switch (STRATA_INK_GQA_SHARED) (no HIP calls, no globals): host unit test tests/core/ink_hip_cap_test.cpp.
//
//   STRATA_INK_GQA_SHARED=1      (default off, NOT bit-exact: reduction order)  one K/V read for the 3 query heads of a GQA group (and, in a verify window,
//                                for up to 4 rows): split-KV decode / tree-verify attention of the GLOBAL visits.
//   STRATA_INK_GQA_SPLITS=N      max KV splits of that kernel (4..32, default 16);  STRATA_INK_GQA_CHUNK=T  tokens per split (64..8192, default 256).
//
// No code of any fork is used.  The idea is flash decoding (split-KV with a log-sum-exp merge).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::inkling2::cap {

// ---- model constants (read from the code: config.json values in inkling2_loop / ink_hip_backend, pack sizes in terminal/strata_control/inkling_fit.py) ----
inline constexpr int kExperts = 128;        // routed experts per layer, no shared expert
inline constexpr int kTopK = 8;
inline constexpr int kVisits = 48;          // 24 stored layers, the 12 core layers run 3 times
inline constexpr int kGlobalVisits = 8;     // global layers 5, 11, 17, 23; 11 and 17 are in the loop
inline constexpr int kMaxRows = 16;         // kTreeMaxM

// "1" switches a flag on; unset, empty, or anything else leaves it off.
inline bool flag_on(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// A whole non-negative number in [lo, hi]; anything else (unset, empty, text, sign, out of range) returns def.
inline int parse_range(const char* v, int lo, int hi, int def) noexcept {
    if (v == nullptr || v[0] == '\0') return def;
    long n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 1000000) return def;
        n = n * 10 + (*p - '0');
    }
    return (n >= lo && n <= hi) ? static_cast<int>(n) : def;
}

// ---- split-KV geometry shared by the kernels and the tests ---------------------------------------------------------------------------------------------
inline constexpr int kGqaSplitsDefault = 16;
inline constexpr int kGqaChunkDefault = 256;

// Splits a row group uses for a prefix of `len` keys: ceil(len / chunk) clamped to 1..n_cfg (a function of the prefix length only, so the device decides it
// per step inside a captured graph).
constexpr int gqa_n_eff(int len, int n_cfg, int chunk) noexcept {
    const int n = (len + chunk - 1) / chunk;
    return n < 1 ? 1 : (n > n_cfg ? n_cfg : n);
}

// Keys per split: ceil(len / n_eff) rounded up to a whole 64-token KV page.
constexpr int gqa_split_chunk(int len, int n_eff) noexcept {
    const int c = (len + n_eff - 1) / n_eff;
    return (c + 63) / 64 * 64;
}

struct KeyRange { int beg; int end; };
constexpr KeyRange gqa_split_range(int len, int n_eff, int sp) noexcept {
    const int c = gqa_split_chunk(len, n_eff);
    const int beg = sp * c;
    const int e = beg + c;
    return KeyRange{beg < len ? beg : len, e < len ? e : len};
}

}  // namespace strata::inkling2::cap
