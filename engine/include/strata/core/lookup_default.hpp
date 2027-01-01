// The default of --lookup-max-t (the owner's #4040 decision): 12 where the pr-nv2 runs measured it, 0 everywhere else.
// Header-only so a test can pin every condition.  Metal holds 8 rows in its windows (metal/src/engine/window.cpp MAXT) and has
// no 12-row verify window: "metal window: window size out of range" ended the first Qwen serve request there, so a Metal
// build keeps the option off.  (SYCL's generate.cpp has no such default at all.)
#pragma once

namespace strata::core {

struct LookupDefaultIn {
    bool env_off = false;             ///< STRATA_LOOKUP_MAX_T=0
    bool narrow_window = false;       ///< kVerifyMaxT == kVerifyNarrowT (the 8-row build)
    bool metal_build = false;         ///< STRATA_GPU_METAL
    bool exclude_wide_lookup = false; ///< Architectures whose greedy text diverges past 5 rows (RX 7000 / Strix Halo)
    bool serve = false;
    bool multi_gpu = false;
    bool layer_split = false;
    bool batch = false;               ///< --batch above 1
    bool dflash2 = false;
    bool lookup_chain = false;
    bool suffix_draft = false;        ///< --suffix-draft above 0
    bool spec_at_least_2 = false;
#ifdef STRATA_Q4_LITE
    int max_verify_long_t = 12;       ///< E9: build kVerifyLongT capacity (12 keeps legacy callers unchanged)
    bool experts_spilling = false;    ///< E9: clamp back to 12 when hot expert pool spills (>25% off-GPU)
#endif
};

inline int default_lookup_max_t(const LookupDefaultIn& in) {
    const bool ok = !in.env_off && !in.metal_build && !in.exclude_wide_lookup && in.serve && !in.multi_gpu &&
                    !in.layer_split && !in.batch && !in.dflash2 && !in.lookup_chain && in.suffix_draft &&
                    in.spec_at_least_2;
    if (!ok) return 0;
#ifdef STRATA_Q4_LITE
    if (in.experts_spilling) return 12;
    if (in.max_verify_long_t >= 32) return 32;
    if (in.max_verify_long_t >= 24) return 24;
    if (in.max_verify_long_t >= 16) return 16;
#endif
    return 12;
}

// TP2 records one verify group. Unlike single-GPU lookup, it cannot
// split a longer window into two groups of at most verify_rows each.
inline int tp2_lookup_cap(bool tp2_active, int lookup_max_t, int verify_rows) {
    return tp2_active && lookup_max_t > verify_rows ? verify_rows : lookup_max_t;
}

/// --draft dflash2 with a given --lookup-max-t: DFlash2's block, and the buffer its taps land in, hold `drafter_rows` rows, and a
/// round hands it every row its window accepted.  A window past that ended the request with "dflash2: draft rows out of range"
/// (HTTP 400, ..), so the lookup window stops at the drafter's rows.
inline int dflash2_lookup_cap(bool dflash2, int lookup_max_t, int drafter_rows) {
    return dflash2 && lookup_max_t > drafter_rows ? drafter_rows : lookup_max_t;
}

}  // namespace strata::core
