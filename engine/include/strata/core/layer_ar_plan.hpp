// include/strata/core/layer_ar_plan.hpp - opt-in per-layer zero-doorbell all-resident execution for
// partial-VRAM decode windows (`STRATA_VERIFY_LAYER_AR=1`, default off).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// In partial-VRAM decode (e.g., 24 GB / 16 GB / 32 GB 64K-128K context where some layers hold 100% of
// their experts in VRAM while other layers spill to host RAM/PCIe), whole-stage `all_resident_` drops to
// false and forces EVERY layer through host doorbell spin barriers (`doorbell_publish*` + `flagA` / `flagB`
// / `flag` + `copy_rows_from_mapped` + `moe_hit_add`) and disables PDL.
//
// When `STRATA_VERIFY_LAYER_AR=1` is opted in:
//   * `build_layer_ar_schedule()` scans `h_res_` once per window (via `refresh_ar()`) and builds a 64-bit
//     bitmask `mask` of layers in `[lb, le)` whose `n_expert` experts are 100% resident (`>= 0`).
//   * Fully resident layers run `resident_plan` (keeping `native_router_topk_logits` unchanged for 0-ULP
//     bit-exactness against `AR=0`) and write grouped VRAM experts directly into `parts_out` with ZERO
//     doorbells, ZERO host spins, ZERO `moe_hit_add`, and opt-out per-layer `PdlScope`
//     (`STRATA_VERIFY_LAYER_AR_PDL`, default on when `STRATA_VERIFY_LAYER_AR=1`, `=0` for ablation).
//   * Non-resident (partial) layers receive dense sequential ring ordinals `1 .. n_partial * G`, composing
//     cleanly with stock host doorbell, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_DEVICE_PCIE_FILL=1`, and
//     `STRATA_BATCH_U70=1`.
//   * PLE safety (eliminates Bug 2A): when `!ar_on` and layer `0` (or `lb`) is resident, solo `run()` /
//     `pl_launch()` pre-gather `h_ple_` before `cudaGraphLaunch` so layer 1's `copy_from_mapped(ple_, m_ple_)`
//     never races with a skipped layer-0 doorbell. (Batch `stage_batch()` already gathers `h_ple_` before launch.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core {

inline constexpr int kLayerArMaxLayers = 64;

/// Opt-in `STRATA_VERIFY_LAYER_AR` (default off: unset / empty / 0 -> false).
inline bool verify_layer_ar_env_on(const char* env) noexcept {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

/// Optional ablation switch `STRATA_VERIFY_LAYER_AR_PDL` (default on when `STRATA_VERIFY_LAYER_AR=1`;
/// set `=0` to disable per-layer `PdlScope` on resident layers while keeping per-layer zero-doorbell).
inline bool verify_layer_ar_pdl_env_on(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return true;
    return std::atoi(env) != 0;
}

struct LayerArSchedule {
    bool active = false;                                ///< true iff eligible && resident_count > 0
    uint64_t mask = 0;                                  ///< bit (l - lb) == 1 iff layer l is 100% resident
    int resident_count = 0;                             ///< number of 100%-resident layers in [lb, le)
    int n_partial = 0;                                  ///< number of non-resident layers in [lb, le)
    int64_t lb = 0;                                     ///< stage first layer (inclusive)
    int64_t le = 0;                                     ///< stage last layer (exclusive)
    int64_t partial_layers[kLayerArMaxLayers] = {};     ///< dense partial ordinal p -> absolute layer l
    int8_t pord[kLayerArMaxLayers] = {};                ///< (l - lb) -> dense partial ordinal p, or -1 if resident

    bool layer_is_ar(int64_t l) const noexcept {
        if (!active || l < lb || l >= le) return false;
        return ((mask >> (uint64_t) (l - lb)) & 1ull) != 0ull;
    }

    bool resident(bool global, int64_t layer) const noexcept {
        return global || layer_is_ar(layer);
    }

    int partial_ordinal(int64_t l) const noexcept {
        if (!active || l < lb || l >= le) return -1;
        return (int) pord[(size_t) (l - lb)];
    }

    /// 1-based doorbell ring ordinal for partial layer `l`, group `grp` of `G`. Returns 0 for resident layers.
    uint32_t ring_for(int64_t l, int grp, int G) const noexcept {
        if (G <= 0 || l < lb || l >= le) return 0u;
        if (!active) return (uint32_t) ((l - lb) * (int64_t) G + grp + 1);
        const int p = partial_ordinal(l);
        if (p < 0) return 0u;
        return (uint32_t) ((int64_t) p * (int64_t) G + grp + 1);
    }

    /// Total host doorbell steps for this stage and group count `G`.
    int64_t step_count(int G) const noexcept {
        if (G <= 0 || le <= lb) return 0;
        if (!active) return (le - lb) * (int64_t) G;
        return (int64_t) n_partial * (int64_t) G;
    }

    /// Absolute layer index served at host step `k` (`0 <= k < step_count(G)`).
    int64_t layer_for_step(int64_t k, int G) const noexcept {
        if (G <= 0 || k < 0) return -1;
        const int64_t idx = G > 1 ? (k / G) : k;
        if (!active) {
            const int64_t l = lb + idx;
            return l < le ? l : -1;
        }
        if (idx >= n_partial) return -1;
        return partial_layers[(size_t) idx];
    }
};

/// Strict eligibility predicate for `STRATA_VERIFY_LAYER_AR=1`.
inline bool layer_ar_eligible(bool env_on, bool is_metal, bool ar_on, bool always_publish, bool peer_autonomous,
                              bool has_remote, bool has_bal, bool loop_on, bool cyclic, bool has_h_res,
                              bool has_d_res, bool has_cache_base, int64_t lb, int64_t le,
                              int64_t n_expert) noexcept {
    const int64_t span = le - lb;
    return env_on && !is_metal && !ar_on && !always_publish && !peer_autonomous && !has_remote && !has_bal &&
           !loop_on && !cyclic && has_h_res && has_d_res && has_cache_base && lb >= 0 && span > 0 &&
           span <= kLayerArMaxLayers && n_expert > 0;
}

/// Build the per-layer residency bitmask and dense partial-layer schedule from `h_res[l * n_expert + e]`.
/// Stays inactive (`active == false`) when ineligible or when zero layers in `[lb, le)` are 100% resident.
inline LayerArSchedule build_layer_ar_schedule(bool eligible, const int32_t* h_res, int64_t lb, int64_t le,
                                               int64_t n_expert) noexcept {
    LayerArSchedule s{};
    s.lb = lb;
    s.le = le;
    for (int i = 0; i < kLayerArMaxLayers; ++i) s.pord[i] = -1;
    if (!eligible || h_res == nullptr || lb < 0 || le <= lb || (le - lb) > kLayerArMaxLayers || n_expert <= 0) {
        return s;
    }
    uint64_t mask = 0;
    int res_cnt = 0;
    int part_cnt = 0;
    for (int64_t l = lb; l < le; ++l) {
        const int32_t* row = h_res + l * n_expert;
        bool all_in = true;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (row[e] < 0) {
                all_in = false;
                break;
            }
        }
        const size_t rel = (size_t) (l - lb);
        if (all_in) {
            mask |= (1ull << rel);
            ++res_cnt;
            s.pord[rel] = -1;
        } else {
            s.pord[rel] = (int8_t) part_cnt;
            s.partial_layers[(size_t) part_cnt] = l;
            ++part_cnt;
        }
    }
    if (res_cnt == 0) {
        for (int i = 0; i < kLayerArMaxLayers; ++i) {
            s.pord[i] = -1;
            s.partial_layers[i] = 0;
        }
        return s;
    }
    s.active = true;
    s.mask = mask;
    s.resident_count = res_cnt;
    s.n_partial = part_cnt;
    return s;
}

/// Solo `run()` / `pl_launch()` PLE pre-gather rule (eliminates Bug 2A):
/// returns true iff `layer_ar` is active, whole-stage `ar_on` is false, PLE is enabled on this stage, and
/// layer 0 (or this stage's first layer `lb`) is resident (so no `wait_flag_ge(m_flag_, 1)` precedes layer 1).
inline bool layer_ar_pre_gather_ple(const LayerArSchedule& s, bool ar_on, bool do_ple) noexcept {
    return s.active && !ar_on && do_ple && (s.layer_is_ar(0) || s.layer_is_ar(s.lb));
}

/// Encode active 64-bit `layer_ar` mask into the batch CUDA graph key (no-op when inactive: byte-identical key).
/// Every base `bkey` element (`hbase`, `rows[0..S-1]`, `ar_off`) is `>= 0`; pushing a negative sentinel `-1`
/// before `(lo, hi)` makes the encoding strictly injective across all active/inactive keys, window widths `S`,
/// and 64-bit masks (including masks whose lower/upper 32-bit halves equal `-1`).
inline void append_layer_ar_bkey(std::vector<int>& key, const LayerArSchedule& s) {
    if (!s.active) return;
    key.push_back(-1);
    key.push_back((int) (uint32_t) (s.mask & 0xffffffffull));
    key.push_back((int) (uint32_t) ((s.mask >> 32) & 0xffffffffull));
}

/// True when cached solo window graphs captured under `(captured_active, captured_mask)` must be invalidated
/// because the active per-layer residency schedule changed.
inline bool layer_ar_solo_graphs_stale(bool captured_valid, bool captured_active, uint64_t captured_mask,
                                       const LayerArSchedule& cur) noexcept {
    if (!captured_valid) return false;
    return captured_active != cur.active || (cur.active && captured_mask != cur.mask);
}

/// Per-layer `PdlScope` decision for `record_window()`.
/// Preserves `window_pdl_on` verbatim when already true; enables PDL on individual 100%-resident layers when
/// `STRATA_VERIFY_LAYER_AR=1`, `STRATA_VERIFY_LAYER_AR_PDL != 0`, `pdl_supported`, and `G == 1`.
inline bool layer_ar_pdl_for_layer(bool window_pdl_on, bool layer_ar_pdl_env_on, bool pdl_supported, int G,
                                   const LayerArSchedule& s, int64_t l) noexcept {
    if (window_pdl_on) return true;
    return s.active && layer_ar_pdl_env_on && pdl_supported && G == 1 && s.layer_is_ar(l);
}

/// Pack `(steps, k)` for `Verifier::b_state_` into a single lock-free `uint64_t` atomic
/// (`high32 = steps`, `low32 = k`) so external-serve `batch_serve()` / `batch_poll()` never observe
/// a torn `(new_steps, old_k)` pair across window transitions when `layer_ar_.step_count(1)` changes
/// (`S1 < S2` or `S1 > S2`).
inline uint64_t batch_state_pack(int64_t steps, int64_t k) noexcept {
    const uint32_t hi = steps > 0 ? (steps <= 0xffffffffll ? (uint32_t) steps : 0xffffffffu) : 0u;
    const uint32_t lo = k > 0 ? (k <= 0xffffffffll ? (uint32_t) k : 0xffffffffu) : 0u;
    return ((uint64_t) hi << 32) | (uint64_t) lo;
}
inline int64_t batch_state_steps(uint64_t st) noexcept { return (int64_t) (uint32_t) (st >> 32); }
inline int64_t batch_state_k(uint64_t st) noexcept { return (int64_t) (uint32_t) (st & 0xffffffffull); }

}  // namespace strata::core
