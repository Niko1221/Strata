// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of a verify window routes that low is neither copied nor
// computed.  The value when the variable is NOT set is 0 (off) on every backend (owner decision 2026-11-19, engine 0.1.63; 0.1.42 to 0.1.62
// set rank 7 at the serve start-up on CUDA and on HIP gfx1200/gfx1201 where it applied).  STRATA_ROUTE_TAIL_SKIP=7 turns it on, 1 to 9 pick a
// rank (only 7 is measured).  Header-only so a test can pin the rule.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// The rank when STRATA_ROUTE_TAIL_SKIP is not set.
constexpr int kTailSkipUnsetRank = 0;

/// Maximum window entries (`n_tok * k`) handled by `compute_route_tail_skip` without heap allocation.
constexpr int kTailSkipMaxEntries = 256;

/// Per-entry expert placement tier for progressive SSD-aware tail skip.
constexpr uint8_t kTailTierGpu = 0;
constexpr uint8_t kTailTierRam = 1;
constexpr uint8_t kTailTierFile = 2;

/// The rank an environment text means: not set -> kTailSkipUnsetRank; a whole number from 1 to 9 -> itself; anything else (0, empty, text,
/// a number outside 1..9) -> 0, as before.
inline int tail_skip_rank_from_text(const char* text) {
    if (text == nullptr) return kTailSkipUnsetRank;
    const int r = std::atoi(text);
    return r > 0 && r < 10 ? r : 0;
}

/// The rank (0-based) of entry `i` by router weight among its token's `k` entries: heavier first, tie to lower index.
inline int route_weight_rank(const float* w, int i, int k) {
    const float wi = w[i];
    const int base = i - i % k;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        rank += (wj > wi || (wj == wi && base + j < i)) ? 1 : 0;
    }
    return rank;
}

/// Sum the `k` router weights of the token starting at `base` into `wsum`; returns true iff `base + k <= n` and every
/// weight in the token is finite and non-negative with a positive finite sum.
inline bool route_token_weight_sum(const float* w, int base, int k, int n, float& wsum) {
    wsum = 0.0f;
    if (base < 0 || base + k > n) return false;
    bool ok = true;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        ok = ok && (wj - wj == 0.0f) && wj >= 0.0f;
        wsum += wj;
    }
    return ok && (wsum > 0.0f) && (wsum - wsum == 0.0f);
}

/// Derive `(ram_cap, static_single, static_budget, ssd_scale)` for progressive SSD-aware `STRATA_ROUTE_TAIL_SKIP=R`
/// when a fraction `file_frac` in `(0, 1]` of off-GPU experts sit on disk (`kTailTierFile`).
/// Built from a single conservative constant (`kHalf = 0.5f`, zero per-model tuning):
/// - Independent expert outputs combine in L2 (`E[||dh||^2] ~ sum w_i^2`), so Pass 1 bounds both single-expert
///   (`w_i^2 <= ssd_scale * w_R^2`) and cumulative (`sum w_i^2 <= ssd_scale * W_tail2`) dropped SSD energy alongside
///   the flat-token linear caps `w_i <= static_single * W_sum` and `sum w_i <= static_budget * W_sum`.
/// - RAM tail drops (`rank >= R`) tighten smoothly via `ram_cap = (1 - f)^2 / (R + 1)` and back off after SSD drops
///   (`ssd_used + cum_ram <= static_budget * W_sum` and `ssd_used2 + cum_ram2 <= W_tail2`).
inline void route_ssd_tail_params(int rank, int k, float file_frac, float& ram_cap,
                                  float& static_single, float& static_budget, float& ssd_scale) {
    constexpr float kHalf = 0.5f;
    const float f = file_frac < 0.0f ? 0.0f : (file_frac > 1.0f ? 1.0f : file_frac);
    const float u = 1.0f - f;
    const float tail = (float) (k - rank) / (float) k;
    ram_cap = (u * u) / (float) (rank + 1);
    ssd_scale = 1.0f + kHalf * f;
    static_budget = kHalf * ssd_scale * tail;
    if (static_budget > kHalf) static_budget = kHalf;
    static_single = (kHalf + tail) / (float) k;
    if (static_single > static_budget) static_single = static_budget;
}

/// Whether entry `i` is dropped: its expert misses the GPU (`miss`) and every entry of the window naming that expert
/// is in its token's tail (`tail[j] != 0`).
inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && tail[j] == 0) drop = false;
    return drop;
}

/// Compute per-entry drop flags (`drop_out[0..n)`) for a verify window of `n` entries (`k` routed experts per token).
/// - When `file_frac <= 0` or `weights == nullptr`, executes the exact rank-only rule (`min_rank >= tail_rank` using
///   slot order `i % k`), bit-identical to the legacy rule.
/// - When `file_frac > 0` and `weights != nullptr`, progressively shifts a unified per-token linear + L2 energy budget
///   from fast RAM misses (`rank >= tail_rank`) to slow SSD misses (`rank > 0`, lightest first), always keeping rank 0
///   and rescuing any expert shared with a non-tail occurrence in another token of the window.
inline void compute_route_tail_skip(const int32_t* ids, const float* weights, const uint8_t* entry_tier,
                                    int n, int k, int tail_rank, float file_frac, uint8_t* drop_out) {
    for (int i = 0; i < n; ++i) drop_out[i] = 0;
    if (tail_rank <= 0 || tail_rank >= k || n <= 0 || k <= 0 || n > kTailSkipMaxEntries) return;

    uint8_t tail[kTailSkipMaxEntries];
    if (!(file_frac > 0.0f) || weights == nullptr) {
        for (int i = 0; i < n; ++i) tail[i] = ((i % k) >= tail_rank) ? 1 : 0;
    } else {
        float ram_cap = 0.0f, static_single = 0.0f, static_budget = 0.0f, ssd_scale = 0.0f;
        route_ssd_tail_params(tail_rank, k, file_frac, ram_cap, static_single, static_budget, ssd_scale);
        int rk[kTailSkipMaxEntries];
        for (int i = 0; i < n; ++i) {
            rk[i] = route_weight_rank(weights, i, k);
            tail[i] = 0;
        }
        for (int base = 0; base + k <= n; base += k) {
            float wsum = 0.0f;
            if (!route_token_weight_sum(weights, base, k, n, wsum)) continue;
            float wtail2 = 0.0f, wr = 0.0f;
            for (int j = 0; j < k; ++j) {
                const float wj = weights[base + j];
                if (rk[base + j] >= tail_rank) wtail2 = std::fmaf(wj, wj, wtail2);
                if (rk[base + j] == tail_rank) wr = wj;
            }
            const float ssd_budget = static_budget * wsum;
            const float file_single = static_single * wsum;
            const float ssd_budget2 = ssd_scale * wtail2;
            const float ssd_single2 = ssd_scale * (wr * wr);
            // Pass 1: SSD misses (rank > 0), lightest first, bounded in linear weight and L2 energy.
            for (int j = 0; j < k; ++j) {
                const int i = base + j;
                const float wi = weights[i];
                if (entry_tier[i] != kTailTierFile || rk[i] == 0 || !(wi <= file_single && wi * wi <= ssd_single2))
                    continue;
                float cum_ssd = wi, cum_ssd2 = wi * wi;
                for (int q = 0; q < k; ++q) {
                    const int idx = base + q;
                    if (idx != i && entry_tier[idx] == kTailTierFile) {
                        const float wq = weights[idx];
                        if (wq < wi || (wq == wi && idx > i)) {
                            cum_ssd += wq;
                            cum_ssd2 = std::fmaf(wq, wq, cum_ssd2);
                        }
                    }
                }
                if (cum_ssd <= ssd_budget && cum_ssd2 <= ssd_budget2) tail[i] = 1;
            }
            // Pass 2: RAM misses (rank >= R), lightest first, tightened by (1-f)^2 and backed off after SSD drops.
            for (int j = 0; j < k; ++j) {
                const int i = base + j;
                const float wi = weights[i];
                if (entry_tier[i] != kTailTierRam || rk[i] < tail_rank || !(wi <= ram_cap * wsum)) continue;
                float ssd_used = 0.0f, ssd_used2 = 0.0f;
                float cum_ram = wi, cum_ram2 = wi * wi;
                for (int q = 0; q < k; ++q) {
                    const int idx = base + q;
                    const uint8_t tj = entry_tier[idx];
                    const float wq = weights[idx];
                    if (tj == kTailTierFile && tail[idx] != 0) {
                        ssd_used += wq;
                        ssd_used2 = std::fmaf(wq, wq, ssd_used2);
                    } else if (idx != i && tj == kTailTierRam && (wq < wi || (wq == wi && idx > i))) {
                        cum_ram += wq;
                        cum_ram2 = std::fmaf(wq, wq, cum_ram2);
                    }
                }
                if (!(ssd_used > 0.0f) || (ssd_used + cum_ram <= ssd_budget && ssd_used2 + cum_ram2 <= wtail2))
                    tail[i] = 1;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        const bool miss = entry_tier[i] != kTailTierGpu;
        drop_out[i] = route_tail_drop(ids, tail, n, i, miss) ? 1 : 0;
    }
}

}  // namespace strata::core
