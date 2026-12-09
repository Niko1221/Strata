// engine/src/inkling2/hip/ink_hip_cap.h
// Pure host/device logic of the ink-cap switches (no HIP calls, no globals): host unit test tests/core/ink_hip_cap_test.cpp.
//
//   STRATA_INK_VERIFY_ECAP=<n>   (LOSSY, default off)  verify-window expert cap: each DRAFT row of a DFlash 2 verify window adds at most n experts that
//                                row 0 and the rows before it do not already read; the other entries of that row become weight-0 duplicates of an expert
//                                that is read anyway.  Row 0 is never touched.  Name and rule after STRATA_VERIFY_ECAP of the Qwen engine
//                                (engine/include/strata/core/verify_ecap.hpp); here the cost is HBM reads of the expert union, not PCIe.
//   STRATA_INK_GQA_SHARED=1      (default off, NOT bit-exact: reduction order)  one K/V read for the 3 query heads of a GQA group (and, in a verify window,
//                                for up to 4 rows): split-KV decode / tree-verify attention of the GLOBAL visits.
//   STRATA_INK_GQA_SPLITS=N      max KV splits of that kernel (4..32, default 16);  STRATA_INK_GQA_CHUNK=T  tokens per split (64..8192, default 256).
//   STRATA_INK_DF2_KV_COST=x     (default off; changes only the window size)  long-context term of the DFlash 2 window cost model (the shipped model has none).
//
// No code of any fork is used.  Papers the ideas come from: MoE-Spec arXiv 2602.16052 (per-layer expert budget in the verify window, lossy), EVICT arXiv 2605.00342
// (draft-tree truncation by a profiled verify cost, lossless), flash decoding (split-KV with a log-sum-exp merge).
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

// ---- STRATA_INK_VERIFY_ECAP ----------------------------------------------------------------------------------------------------------------------
// -1 unset or empty (off), -2 not a whole number in 0..7 (off, one line printed), else the number of NEW experts one draft row may add.
inline int verify_ecap_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    long n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 1000) return -2;
        n = n * 10 + (*p - '0');
    }
    return (n >= 0 && n < kTopK) ? static_cast<int>(n) : -2;
}

// The rule.  ids[M * k]: the routed experts of every row of the window, rows in window order, entries in routing order (rank 0 first).  Row 0 reads all
// of its k experts.  Each later row, in order, walks its entries: an expert that is already read by an earlier row (or by this row) costs nothing and is
// kept; a new expert is read only while the row has added fewer than `cap` new experts; every other entry is DROPPED (drop[i] = true).
// A dropped entry reads nothing of its own: the device kernel keeps its slot but gives it the weight 0 and the expert id of row 0's rank-0 entry (an
// expert that is read anyway), the convention of the halo turbo tail skip (k_halo_turbo_tail_skip); there is no renormalisation (the Qwen ECAP
// behaviour).  Returns the number of dropped entries; cap < 0 drops nothing.  Writes `read[kExperts]` (the union actually read) when read != nullptr.
inline int verify_ecap_drop(const int32_t* ids, int M, int k, int cap, bool* drop, bool* read = nullptr) noexcept {
    bool local[kExperts];
    bool* rd = read != nullptr ? read : local;
    for (int e = 0; e < kExperts; ++e) rd[e] = false;
    for (int i = 0; i < M * k; ++i) drop[i] = false;
    if (M <= 0 || k <= 0) return 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[j];
        if (e >= 0 && e < kExperts) rd[e] = true;
    }
    if (cap < 0) {
        for (int i = k; i < M * k; ++i) {
            const int32_t e = ids[i];
            if (e >= 0 && e < kExperts) rd[e] = true;
        }
        return 0;
    }
    int dropped = 0;
    for (int t = 1; t < M; ++t) {
        int added = 0;
        for (int j = 0; j < k; ++j) {
            const int i = t * k + j;
            const int32_t e = ids[i];
            if (e < 0 || e >= kExperts) continue;       // not an expert: nothing to read, nothing to drop
            if (rd[e]) continue;
            if (added < cap) { rd[e] = true; ++added; }
            else { drop[i] = true; ++dropped; }
        }
    }
    return dropped;
}

// ---- the verify-read model (uniform routing; real routing is correlated across adjacent tokens, so this is the pessimistic union) -------------------------
// Expected number of distinct experts one layer visit reads for M rows that each route k of E experts uniformly without replacement.
inline double expected_union(int M, int E = kExperts, int k = kTopK) noexcept {
    if (M <= 0) return 0.0;
    return E * (1.0 - std::pow(1.0 - static_cast<double>(k) / E, static_cast<double>(M)));
}

// Bytes of experts one verify window reads per token-visit set (all 48 visits), with `grouped` = every distinct expert once (the grouped bucket path,
// B >= 7 on the generic gfx1100 path) or `!grouped` = one read per (row, rank) entry (the direct path, B <= 6: no dedupe except by cache).
inline double window_expert_bytes(int M, double expert_bytes, bool grouped, int visits = kVisits) noexcept {
    const double entries = grouped ? expected_union(M) : static_cast<double>(M) * kTopK;
    return visits * entries * expert_bytes;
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

// ---- STRATA_INK_DF2_KV_COST: long-context term of the window cost model --------------------------------------------------------------------------------
// The shipped model (ink_hip_backend df2_draft): rate(mb) = E[tokens](mb) / (1 + ratio * (1 - (15/16)^mb)), cost in units of one plain step; it has no term for
// the verify attention, which on the generic gfx1100 path (k3_flash_swa_gqa_tree, grid (n_head, rows), no key split) walks the whole committed prefix once PER
// ROW.  The added term, in plain-step units: kvc * (pos / 32768) * (1 + slope * (mb - 1)), where kvc is what reading the 32K-deep global KV once costs
// relative to a plain step (the third-party SQ-10 curve gives about 6.4 ms of 11.8 ms = 0.54 per 32K; a parameter to be fitted on the box, not a measurement
// of ours) and slope = 1 when every row re-reads the prefix (shipped tree kernel), smaller with STRATA_INK_GQA_SHARED=1 (kSharedRowSlope: a guess).
inline constexpr double kSharedRowSlope = 0.25;
inline double kv_cost_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0.0;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(x > 0.0) || x > 100.0) return 0.0;
    return x;
}
inline double kv_cost_term(int mb, int pos, double kvc, bool shared) noexcept {
    if (kvc <= 0.0 || mb < 1 || pos <= 0) return 0.0;
    const double slope = shared ? kSharedRowSlope : 1.0;
    return kvc * (static_cast<double>(pos) / 32768.0) * (1.0 + slope * (mb - 1));
}

// The window size the (extended) model picks: mb in [mb_lo, want] maximising pref_p[mb - 1] / (1 + ratio * (1 - (15/16)^mb) + kv term).  Same loop as df2_draft.
inline int pick_window(const double* pref_p, int want, int mb_lo, double ratio, double plain_mul, int pos, double kvc, bool shared) noexcept {
    int best = want < 3 ? want : 3;
    double best_rate = -1.0;
    for (int mb = 1; mb <= want; ++mb) {
        if (mb < mb_lo && plain_mul <= 0.0) continue;
        const double e_tok = pref_p[mb - 1];
        const double exp_frac = 1.0 - std::pow(15.0 / 16.0, static_cast<double>(mb));
        double rate = e_tok / (1.0 + ratio * exp_frac + kv_cost_term(mb, pos, kvc, shared));
        if (mb < mb_lo) rate *= plain_mul;
        if (rate > best_rate) { best_rate = rate; best = mb; }
    }
    return best;
}

}  // namespace strata::inkling2::cap
