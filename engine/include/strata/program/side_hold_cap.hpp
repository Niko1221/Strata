// Dynamic in-place side-request hold prefix planner (#12460).
// Pure header-only policy so it can be unit-tested on CPU with no GPU or model.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace strata::program::side_hold {

inline constexpr int64_t kDefaultMinPrefix = 4096;
inline constexpr int64_t kDefaultAutoMaxPrefix = 16384;
inline constexpr int64_t kSafetyMarginTokens = 32;

struct PlanInput {
    int64_t live_tokens = 0;           ///< Length of the currently live long conversation
    int64_t side_prompt_tokens = 0;    ///< Prompt length `n` of the incoming side request
    int64_t side_max_new = 0;          ///< Max new tokens requested (`max_new`)
    int64_t max_cells = 0;             ///< Session KV cell capacity (`ss.max_cells`)
    int64_t configured_cap = 0;        ///< --conversation-cache-side-prefix N (0 = auto up to 16,384)
    uint64_t bytes_per_cell_total = 0; ///< Sum of KV + index bytes per cell across owned QSA layers
    uint64_t fixed_state_bytes = 0;    ///< Running state + draft KV bytes
    std::optional<uint64_t> avail_ram; ///< Available host RAM bytes (nullopt = unknown)
    uint64_t ram_floor_bytes = 0;      ///< Minimum free RAM floor to keep beside the saved prefix
};

struct PlanResult {
    bool hold = false;
    int64_t save_upto = 0;
    uint64_t est_bytes = 0;
    const char* reason = "ok";
};

inline int64_t round_up_64(int64_t x) noexcept {
    if (x <= 0) return 0;
    return ((x + 63) / 64) * 64;
}

struct EligibilityInput {
    bool enabled = false;
    bool single_stage = false;
    bool tp2_active = false;
    int64_t batch = 0;
    int64_t prompt_cache = 0;
    bool has_req_imgs = false;
    bool has_live_imgs = false;
    bool live_ok = false;
    int64_t live_tokens = 0;
    bool from_live = false;
    int64_t resume = 0;
    bool swapped_parked = false;
    bool has_incoming = false;
    bool borrow = false;
    int64_t slot_source = -1;
    bool shared_kv = false;
    int64_t prompt_tokens = 0;
    int64_t max_new = 0;
    bool want_cvec = true;
    bool cvec_cached = true;
    bool loop_match = true;
    bool q4_lite = false;
};

// #12875: want_cvec != cvec_cached is intentionally allowed because SidePreserve saves/restores
// long_cvec, zeroes [0, save_upto), and cvec_set_enabled only flips the device flag between requests.
inline bool can_side_hold(const EligibilityInput& in) noexcept {
    if (!in.enabled || !in.single_stage || in.tp2_active || in.batch != 0 || in.prompt_cache <= 0) return false;
    if (in.has_req_imgs || in.has_live_imgs || !in.live_ok || in.live_tokens < kDefaultMinPrefix) return false;
    if (in.from_live || in.resume != 0 || in.slot_source >= 0 || in.shared_kv || !in.loop_match) return false;
    if (in.q4_lite) return !in.swapped_parked && in.max_new > 0;
    if (in.has_incoming || in.borrow || in.prompt_tokens >= kDefaultMinPrefix) return false;
    // Non-q4_lite holds a fixed 4096-token prefix and drops the hold past 4064; keep mixed-mode
    // long replies on the normal park path without changing same-mode behavior.
    if (in.want_cvec != in.cvec_cached) {
        constexpr int64_t kFixedLimit = kDefaultMinPrefix - kSafetyMarginTokens;
        if (in.prompt_tokens <= 0 || in.max_new <= 0 || in.max_new > kFixedLimit - in.prompt_tokens) return false;
    }
    return true;
}

inline PlanResult plan_side_hold(const PlanInput& in) noexcept {
    PlanResult r{};
    if (in.live_tokens < kDefaultMinPrefix) { r.reason = "live_too_short"; return r; }
    if (in.side_prompt_tokens <= 0 || in.side_max_new <= 0) { r.reason = "unbounded_side"; return r; }
    if (in.side_prompt_tokens > INT64_MAX - in.side_max_new - kSafetyMarginTokens) { r.reason = "overflow"; return r; }

    const int64_t cap_cfg = in.configured_cap > 0 ? in.configured_cap : kDefaultAutoMaxPrefix;
    // Never save more than half the live chat (except for 4096..8191 chats keeping the 4096 floor) or session max_cells.
    const int64_t max_useful = std::max<int64_t>(kDefaultMinPrefix, in.live_tokens / 2);
    int64_t eff_cap = std::min<int64_t>(cap_cfg, max_useful);
    if (in.max_cells > 0) eff_cap = std::min<int64_t>(eff_cap, in.max_cells);
    eff_cap = std::min<int64_t>(eff_cap, in.live_tokens);
    if (eff_cap < kDefaultMinPrefix) { r.reason = "cap_too_small"; return r; }

    const int64_t need_end = in.side_prompt_tokens + in.side_max_new;
    const int64_t need_upto = need_end + kSafetyMarginTokens;
    if (need_upto > eff_cap) { r.reason = "exceeds_cap"; return r; }

    const int64_t want = std::min<int64_t>(eff_cap, std::max<int64_t>(kDefaultMinPrefix, round_up_64(need_upto)));
    const uint64_t kv_bytes = in.bytes_per_cell_total > 0 && (uint64_t) want > UINT64_MAX / in.bytes_per_cell_total
                                  ? UINT64_MAX
                                  : (uint64_t) want * in.bytes_per_cell_total;
    const uint64_t est = kv_bytes > UINT64_MAX - in.fixed_state_bytes ? UINT64_MAX : kv_bytes + in.fixed_state_bytes;
    r.est_bytes = est;

    // Physical RAM admission guard for prefixes above 4096 (or whenever avail_ram is known).
    if (in.avail_ram.has_value()) {
        const uint64_t total_need = est > UINT64_MAX - in.ram_floor_bytes ? UINT64_MAX : est + in.ram_floor_bytes;
        if (*in.avail_ram < total_need) { r.reason = "ram_short"; return r; }
    }

    r.hold = true;
    r.save_upto = want;
    r.reason = "ok";
    return r;
}

}  // namespace strata::program::side_hold
