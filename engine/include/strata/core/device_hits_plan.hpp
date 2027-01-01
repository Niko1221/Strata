// include/strata/core/device_hits_plan.hpp - partial-VRAM on-device hit planning and tail-skip weight renormalization.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// In hybrid VRAM+RAM decode with --pcie-frac 0 (zero PCIe expert staging), every GPU-computed expert of a verify window
// comes from the on-device VRAM cache (`res_layer[e] >= 0`), while the CPU worker pool computes the missed experts
// (`res_layer[e] < 0`) into mapped `m_ymiss_`.  Building the VRAM hit plan on the device (`resident_hits_plan`, matching
// `expert_pool_dispatch_multi`'s exact layout when `fetches == 0`) eliminates the per-layer host-spin barriers on
// `m_flagA_` and `m_flagB_`, the mapped `m_plan_` copy, and the three empty PCIe staging kernel launches (`fetch_blobs`,
// `rebase_ptrs`, `grouped`), letting GPU VRAM hits overlap 100% with CPU RAM misses while keeping bitwise-identical
// expert assignments to `--pcie-frac 0`.
//
// Also provides the reference contract for `STRATA_ROUTE_TAIL_RENORM=1`, which renormalizes each token's remaining
// routing weights to preserve its router weight sum when `STRATA_ROUTE_TAIL_SKIP > 0` drops low-rank missed experts.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

inline bool device_hits_env_on(const char* env) {
    return env != nullptr && std::atoi(env) != 0;
}

inline bool device_pcie_fill_env_on(const char* env) {
    return env != nullptr && std::atoi(env) != 0;
}

/// Opt-in `STRATA_BATCH_U70` (default off): extends `STRATA_DEVICE_PCIE_FILL` (U70 on-device lookup+fill +
/// `doorbell_publish_skip` + `h_dev_skip_[k]`) to batch windows (`batch_rec == true`).
inline bool batch_u70_env_on(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

/// Resolve solo vs batch U70 enablement from (`STRATA_DEVICE_PCIE_FILL`, `STRATA_BATCH_U70`):
///   - Both unset / "0"              -> solo=false, batch=false (stock)
///   - PCIE_FILL=1, BATCH_U70 unset  -> solo=true,  batch=false (solo-only behavior)
///   - PCIE_FILL=1, BATCH_U70=1      -> solo=true,  batch=true
///   - PCIE_FILL unset, BATCH_U70=1  -> solo=false, batch=true
///   - PCIE_FILL=0, BATCH_U70=1      -> solo=false, batch=false (explicit disable respected)
inline void resolve_pcie_fill_modes(const char* pcie_fill_env, const char* batch_u70_env, bool& solo_on,
                                    bool& batch_on) {
    const bool pf_set = (pcie_fill_env != nullptr && pcie_fill_env[0] != '\0');
    const bool pf_explicit_off = pf_set && std::atoi(pcie_fill_env) == 0;
    solo_on = pf_set && !pf_explicit_off;
    batch_on = !pf_explicit_off && batch_u70_env_on(batch_u70_env);
}

/// Optional `STRATA_DEVICE_PCIE_FILL_MAX_M` cutoff (`<= per` staging slots) for the empirical `M*` crossover
/// against Copy-Engine DMA (`pcie_mode == 0`). Unset, empty, or negative uses the full staging capacity `per`.
inline int device_pcie_fill_max_m_env(const char* env, int per) {
    if (per <= 0) return 0;
    if (env == nullptr || env[0] == '\0') return per;
    const int m = std::atoi(env);
    if (m < 0) return per;
    return m < per ? m : per;
}

// A split verification window gives each group half the allocated staging slots.
// Apply the user's cap to each capacity independently.
struct DevicePcieFillLimits { int single, split; };
inline DevicePcieFillLimits device_pcie_fill_limits(const char* env, int slots) {
    return {device_pcie_fill_max_m_env(env, slots), device_pcie_fill_max_m_env(env, slots / 2)};
}

/// Strict eligibility predicate for `STRATA_DEVICE_PCIE_FILL=1` / `STRATA_BATCH_U70=1` (fixed-placement pinned
/// PCIe-only miss groups, `pcie_mode == 2`, single-stage full model, zero adaptive fetch/eviction, zero CPU-mixed
/// share, no peer/remote GPU). Defaults (`batch_u70_on = false`, `solo_env_on = true`) keep 19-arg callers identical.
inline bool device_pcie_fill_eligible(bool env_on, bool ar_on, bool always_publish, bool batch_rec, bool tree_rec,
                                      bool loop_on, bool no_pcie_share, bool pcie_only_share, int pcie_mode,
                                      bool has_remote, bool has_adapt_gate, bool has_bal, bool has_peer,
                                      bool single_stage, bool has_d_res, bool has_cache_base, bool has_host_alias,
                                      bool has_skip, int tail_skip_rank, bool batch_u70_on = false,
                                      bool solo_env_on = true) {
    const bool mode_ok = batch_rec ? batch_u70_on : solo_env_on;
    return env_on && mode_ok && !ar_on && !always_publish && !tree_rec && !loop_on && !no_pcie_share &&
           pcie_only_share && pcie_mode == 2 && !has_remote && !has_adapt_gate && !has_bal && !has_peer &&
           single_stage && has_d_res && has_cache_base && has_host_alias && has_skip && tail_skip_rank == 0;
}

/// Host reference of `kernels::resident_plan_pcie` (matching `expert_pool_dispatch_multi` verbatim on pinned
/// PCIe-only fixed-placement groups with `M <= max_m` distinct misses).
/// Returns `true` when the device can execute the group without host coordination (`*skip = ring`); returns `false`
/// (clean fallback to host doorbell, `*skip = 0`) on any out-of-range id, unpinned miss (`host_alias_layer[e] == 0`),
/// or `M > max_m` overflow.
inline bool build_device_pcie_fill_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer,
                                        int n_expert, uintptr_t cache_base, const unsigned long long* slot_off,
                                        long long blob, const unsigned long long* host_alias_layer, int max_m,
                                        int32_t* plan, long long capx, long long dst2_off) {
    if (n_entries < 0 || n_entries > capx || k <= 0 || n_expert <= 0 || max_m < 0 || res_layer == nullptr ||
        host_alias_layer == nullptr || plan == nullptr) {
        return false;
    }
    int32_t* counts = plan;
    int32_t* start = plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(plan + ptr_off);
    unsigned long long* ptr2 = ptr + capx;
    int32_t* start2 = plan + ptr_off + 4 * capx;
    unsigned long long* dst2 = reinterpret_cast<unsigned long long*>(plan + dst2_off);

    // Pass 1: validate every entry id, verify all missed experts are pinned (`host_alias_layer[e] != 0`),
    // and count distinct missed experts `n_miss`.
    int n_miss = 0;
    for (int i = 0; i < n_entries; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) return false;
        if (res_layer[e] < 0) {
            if (host_alias_layer[e] == 0ull) return false;
            bool seen = false;
            for (int j = 0; j < i; ++j) {
                if (ids[j] == e) { seen = true; break; }
            }
            if (!seen) ++n_miss;
        }
    }
    if (n_miss > max_m) return false;

    // Pass 2: VRAM hit groups in first-occurrence routing order.
    int groups = 0;
    int entries = 0;
    for (int i = 0; i < n_entries; ++i) {
        const int32_t e = ids[i];
        const int32_t slot = res_layer[e];
        if (slot < 0) continue;
        bool seen = false;
        for (int j = 0; j < i; ++j) {
            if (ids[j] == e) { seen = true; break; }
        }
        if (seen) continue;
        ptr[groups] = (unsigned long long) cache_base +
                      (slot_off != nullptr ? slot_off[slot] : (unsigned long long) slot * (unsigned long long) blob);
        start[groups] = entries;
        for (int m = i; m < n_entries; ++m) {
            if (ids[m] == e) {
                dst[entries] = m;
                tok[entries] = m / k;
                ++entries;
            }
        }
        ++groups;
    }
    start[groups] = entries;

    // Pass 3: pinned PCIe miss groups in first-occurrence routing order, continuing dst/tok after VRAM hits.
    int fetches = 0;
    for (int i = 0; i < n_entries; ++i) {
        const int32_t e = ids[i];
        if (res_layer[e] >= 0) continue;
        bool seen = false;
        for (int j = 0; j < i; ++j) {
            if (ids[j] == e) { seen = true; break; }
        }
        if (seen) continue;
        ptr2[fetches] = host_alias_layer[e];
        start2[fetches] = entries;
        dst2[fetches] = 0ull;   // fixed placement: staging slot only, never a VRAM cache slot
        for (int m = i; m < n_entries; ++m) {
            if (ids[m] == e) {
                dst[entries] = m;
                tok[entries] = m / k;
                ++entries;
            }
        }
        ++fetches;
    }
    start2[fetches] = entries;
    counts[0] = groups;
    counts[1] = entries;
    counts[2] = fetches;
    return true;
}

inline bool route_tail_renorm_env_on(const char* env) {
    return env != nullptr && std::atoi(env) != 0;
}

/// Host reference of `kernels::resident_hits_plan` (and `expert_pool_dispatch_multi` when `fetches == 0`):
/// groups distinct resident experts (`0 <= e < n_expert && res_layer[e] >= 0`) in first-occurrence routing order,
/// emits their ascending entry indices into `dst[0..hit_entries)` and token indices into `tok[0..hit_entries)`,
/// writes `counts = {hit_groups, hit_entries, 0}`, `start[hit_groups] = hit_entries`, and `start2[0] = hit_entries`.
inline void build_device_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                                   uintptr_t cache_base, const unsigned long long* slot_off, long long blob,
                                   int32_t* plan, long long capx) {
    int32_t* counts = plan;
    int32_t* start = plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(plan + ptr_off);
    int32_t* start2 = plan + ptr_off + 4 * capx;

    int groups = 0;
    int entries = 0;
    for (int i = 0; i < n_entries; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) continue;
        const int32_t slot = res_layer[e];
        if (slot < 0) continue;
        bool seen = false;
        for (int j = 0; j < i; ++j) {
            if (ids[j] == e) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        ptr[groups] = (unsigned long long) cache_base +
                      (slot_off != nullptr ? slot_off[slot] : (unsigned long long) slot * (unsigned long long) blob);
        start[groups] = entries;
        for (int m = i; m < n_entries; ++m) {
            if (ids[m] == e) {
                dst[entries] = m;
                tok[entries] = m / k;
                ++entries;
            }
        }
        ++groups;
    }
    start[groups] = entries;
    start2[0] = entries;
    counts[0] = groups;
    counts[1] = entries;
    counts[2] = 0;
}

/// Host reference of `kernels::route_tail_renorm`: for a window of `n_tok` rows (`k` routed experts per row), any
/// non-resident expert (`0 <= e < n_expert && res_layer[e] < 0`) that EVERY token in the window routes only at
/// rank `>= tail_rank` has its routing weight zeroed, and each token's remaining weights are rescaled so their sum
/// equals the token's original router weight sum.
inline void renormalize_tail_skipped_weights(const int32_t* ids, float* weights, const int32_t* res_layer,
                                             int n_tok, int k, int n_expert, int tail_rank) {
    if (tail_rank <= 0 || n_tok <= 0 || k <= 0) return;
    const int n = n_tok * k;
    auto is_skipped = [&](int idx) -> bool {
        const int32_t e = ids[idx];
        if (e < 0 || e >= n_expert || res_layer[e] >= 0) return false;
        int min_r = k;
        for (int j = 0; j < n; ++j) {
            if (ids[j] == e) min_r = std::min(min_r, j % k);
        }
        return min_r >= tail_rank;
    };
    for (int t = 0; t < n_tok; ++t) {
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        bool skipped_mask[32] = {};
        for (int r = 0; r < k; ++r) {
            const float w = weights[t * k + r];
            orig_sum += w;
            const bool sk = r < 32 ? is_skipped(t * k + r) : false;
            if (r < 32) skipped_mask[r] = sk;
            if (!sk) kept_sum += w;
        }
        if (kept_sum > 0.0f && kept_sum < orig_sum) {
            const float scale = orig_sum / kept_sum;
            for (int r = 0; r < k; ++r) {
                weights[t * k + r] = (r < 32 && skipped_mask[r]) ? 0.0f : (weights[t * k + r] * scale);
            }
        }
    }
}

}  // namespace strata::core
