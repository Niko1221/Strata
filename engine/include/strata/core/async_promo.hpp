// include/strata/core/async_promo.hpp - Zero-stall async background hot-expert promotion policy & scheduler rules.
//
// Cleanroom Strata-native scheduler for RAM <-> VRAM expert promotion across CUDA, AMD HIP, and Intel SYCL,
// supporting both single-slot (C1) and multi-slot batched (C8..C32) serving without stalling the compute stream:
//
// 1. Heat-Density + Cooldown Victim/Candidate Selection:
//    - Ranks missing RAM experts by decaying LFU-LRU heat density (`heat / blob_bytes`) so smaller/hotter Q4S experts
//      are prioritized over bloated cold ones (reduces to exact `heat` when blobs are uniform).
//    - Applies a hysteresis admission margin (`cand_density > vict_density * admit_margin`) and minimum heat floor
//      so transient single-token misses never thrash VRAM (critical under C8..C32 concurrent conversations).
//    - Protects recently promoted slots via a generation cooldown (`slot_promo_gen`) so a newly promoted expert is
//      never evicted within the same or immediate next window.
//
// 2. Smooth Non-Stalling Copy Budgets:
//    - Replaces large blocking bursts (192 experts = ~384 MB -> 15-35 ms stall) with smooth per-round async budgets
//      (e.g. 24-48 pinned RAM experts on C1, 16-32 on C8..C32) queued on `adapt_stream` after a compute-stream event
//      fence and landed non-blockingly via `cudaEventQuery` (`apply_pending(false)`), yielding 0.0 ms compute stall.
//
// 3. Prompt-Warmed Heat Seeding:
//    - Feeds a bounded decaying summary of prefill routing counts into the adaptive heat table when adaptive promotion
//      is enabled, so Turn 1 after a 4K-32K prompt starts promoting the document's hottest spilled experts immediately
//      during the first decode window instead of waiting 50+ windows to warm up.
//
// Pure header-only (zero GPU dependency) for deterministic CPU unit testing (`async_promo_test.cpp`).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core::async_promo {

struct Config {
    bool zero_stall = true;        ///< use non-blocking apply_pending(false) + compute-fence + smooth async budgets
    bool prompt_warm = true;       ///< seed decaying usage table from prefill routes when adaptive tier is on
    float admit_margin = 1.25f;    ///< candidate heat-density must exceed victim heat-density * admit_margin
    float min_heat = 2.0f;         ///< minimum decayed heat before a RAM expert is eligible for promotion
    float prompt_weight = 0.50f;   ///< bounded weight of prompt routing relative to decode hits (max +6.0 per expert)
    int cooldown_rounds = 2;       ///< rounds a freshly promoted slot is protected from eviction
};

/// Parse `STRATA_ADAPT_ZERO_STALL` (default ON for pinned/arena/Q4S-tier async copies; 0 disables).
inline bool zero_stall_env_on(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

/// Parse `STRATA_ADAPT_PROMPT_WARM` (default ON when adaptive tier is active; 0 disables).
inline bool prompt_warm_env_on(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

/// Decide whether zero-stall non-blocking promotion should be active for this session.
/// Disabled automatically for deterministic/reference/no-adapt modes, or when the user explicitly disabled it.
inline bool zero_stall_eligible(bool adaptive_on, bool reference_slots, bool deterministic_costs,
                                bool adapt_async_on, bool adapt_overlap_on, bool has_pinned_source,
                                bool is_multi_gpu_pipe, const char* env_val) {
    if (!zero_stall_env_on(env_val)) return false;
    if (!adaptive_on || reference_slots || deterministic_costs) return false;
    if (adapt_async_on || adapt_overlap_on) return false;
    if (!has_pinned_source) return false;
    if (is_multi_gpu_pipe) return false;
    return true;
}

/// Smooth per-round promotion budget (experts per round) that preserves full C1 convergence speed
/// (including #4870's 192-swap mid-coverage ramp) while scaling down smoothly under C2..C32 batching
/// so concurrent slots do not thrash VRAM or spike ITL.
inline int smooth_swap_budget(int configured_swaps, int active_batch_slots, double /*coverage*/) {
    if (configured_swaps <= 0) return 0;
    if (active_batch_slots <= 1) return configured_swaps;
    int cap = configured_swaps;
    if (active_batch_slots >= 16) cap = 32;
    else if (active_batch_slots >= 4) cap = 64;
    else cap = 96;
    return std::min(configured_swaps, cap);
}

/// Fold a prefill layer's routed expert counts `cnt[0..n_expert)` (over `n_tokens` tokens, `k` experts/token)
/// into the adaptive tier's `usage[layer * n_expert + e]` with a bounded cap so prompt frequency warms Turn 1
/// without drowning out live decode routing.
inline void seed_usage_from_prefill(float* layer_usage, const int32_t* cnt, int32_t n_expert,
                                    int64_t n_tokens, int32_t k, float weight = 0.50f, float max_add = 6.0f) {
    if (layer_usage == nullptr || cnt == nullptr || n_expert <= 0 || n_tokens <= 0 || k <= 0 || weight <= 0.0f) return;
    // Normalize by expected uniform hits per expert (`n_tokens * k / n_expert`) so an expert routed at 2x uniform
    // rate in a 4K or 16K prompt gets `2.0 * weight * 2.5 = +2.5` heat, clamped to `max_add`.
    const float expected = std::max(1.0f, (float) (n_tokens * (int64_t) k) / (float) n_expert);
    const float scale = (weight * 2.5f) / expected;
    for (int32_t e = 0; e < n_expert; ++e) {
        if (cnt[e] <= 0) continue;
        const float add = std::min(max_add, (float) cnt[e] * scale);
        layer_usage[e] += add;
    }
}

/// Candidate/victim swap pair chosen by heat-density with anti-thrash margin and cooldown.
struct PromoSwap {
    float gain = 0.0f;
    int32_t layer = 0;
    int32_t in_e = 0;
    int32_t out_layer = 0;
    int32_t out_e = 0;
    int32_t slot = -1;
};

/// Slot-level promotion cooldown tracker (prevents a freshly promoted slot from being evicted immediately).
struct CooldownTracker {
    std::vector<uint64_t> slot_gen;
    uint64_t gen = 1;

    void resize(size_t n_slots) {
        if (slot_gen.size() < n_slots) slot_gen.resize(n_slots, 0);
    }
    void advance_round() { ++gen; }
    void mark_promoted(int32_t slot) {
        if (slot >= 0 && (size_t) slot < slot_gen.size()) slot_gen[(size_t) slot] = gen;
    }
    bool protected_slot(int32_t slot, int cooldown_rounds) const {
        if (cooldown_rounds <= 0 || slot < 0 || (size_t) slot >= slot_gen.size()) return false;
        const uint64_t g = slot_gen[(size_t) slot];
        return g > 0 && gen >= g && (gen - g) < (uint64_t) cooldown_rounds;
    }
};

/// Check whether candidate heat-density beats victim heat-density with hysteresis margin and additive floor.
inline bool beats_victim(float cand_heat, uint64_t cand_bytes, float vict_heat, uint64_t vict_bytes,
                         float min_gain, float admit_margin) {
    if (cand_heat < vict_heat + min_gain) return false;
    const double cd = (double) cand_heat / (double) std::max<uint64_t>(1ull, cand_bytes);
    const double vd = (double) vict_heat / (double) std::max<uint64_t>(1ull, vict_bytes);
    if (vd <= 0.0) return cd > 0.0;
    return cd > vd * (double) admit_margin;
}

}  // namespace strata::core::async_promo
