// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_r9700_env.hpp - strata-q4-lite's STRATA_R9700_Q4 request (pure, no GPU headers, so it is unit-tested).
// strata-q4-lite keeps the switch OFF unless it is set: unset -> off, STRATA_R9700_Q4=1 -> fast, + STRATA_R9700_Q4_EXACT=1 ->
// exact, STRATA_R9700_Q4_EXACT=1 alone -> exact. (The main `strata` engine defaults to exact on a validated R9700 instead:
// strata/core/r9700_q4.hpp. On strata-q4-lite EXACT measured 4-8% slower than stock on the R9700, so no default here.)
#pragma once

namespace strata::q4lite::r9700 {

inline bool env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

// -1 = off, 1 = exact, 2 = fast
inline int resolve_mode(const char* q, const char* ex) {
    const bool req = env_truthy(q);
    const bool exact = env_truthy(ex);
    if (!req && !exact) return -1;
    return exact ? 1 : 2;
}

}  // namespace strata::q4lite::r9700
