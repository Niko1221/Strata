#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// Parse STRATA_COALESCE_COLD_DF2 (opt-in, default OFF: pauses DFlash2 prompt taps for the
/// pre-tail prefix [q, min(r, max(0, prompt_len - 2047))) so sp.run_multi can batch cold prompts).
inline bool coalesce_cold_df2_enabled(const char* env) {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

struct CoReadDf2SplitPlan {
    bool split = false;
    int64_t df2_tail_first = 0;
    int64_t multi_n = 0;
    int64_t tail_pos = 0;
    int64_t tail_n = 0;
};

/// Plan how a lead prompt range [q, r) of a prompt of length `prompt_len` splits around the
/// DFlash2 tap window [max(0, prompt_len - df2_tap_window), prompt_len).
inline CoReadDf2SplitPlan co_read_df2_plan(bool enabled, bool use_df2, bool multi_gpu, bool sparse_kv,
                                           bool has_tap_layers, int64_t prompt_len, int64_t q, int64_t r,
                                           int64_t df2_tap_window = 2047) {
    CoReadDf2SplitPlan plan{};
    plan.df2_tail_first = std::max<int64_t>(0, prompt_len - std::max<int64_t>(0, df2_tap_window));
    plan.multi_n = std::max<int64_t>(0, r - q);
    plan.tail_pos = r;
    plan.tail_n = 0;
    if (enabled && use_df2 && !multi_gpu && !sparse_kv && has_tap_layers && q < r && q < plan.df2_tail_first) {
        const int64_t split_end = std::min<int64_t>(r, plan.df2_tail_first);
        plan.split = true;
        plan.multi_n = split_end - q;
        plan.tail_pos = split_end;
        plan.tail_n = r - split_end;
    }
    return plan;
}

template<class Request>
bool co_read_contains(const std::vector<const Request*>& followers, int slot) {
    return std::any_of(followers.begin(), followers.end(), [slot](const Request* r) { return r->slot == slot; });
}

template<class Request, class Slots>
std::vector<const Request*> co_read_followers(const std::vector<Request>& requests, const Slots& slots, int lead) {
    std::vector<const Request*> followers;
    for (const Request& r : requests) {
        if (r.slot < 0 || r.slot >= (int) slots.size() || r.slot == lead ||
            slots[r.slot].active || slots[r.slot].partial || co_read_contains(followers, r.slot))
            continue;
        followers.push_back(&r);
    }
    return followers;
}

template<class Slot, class Request>
bool slot_kv_reclaimable(const Slot& slot, int index, int skip, const std::vector<const Request*>* followers) {
    return index != skip && !slot.active && !slot.cached && !slot.co_pending &&
           (!followers || !co_read_contains(*followers, index));
}

template<class Sync, class Clean>
bool co_read_fence(std::size_t stages, Sync sync, Clean clean, std::string& err) {
    // Preserve pending GPU errors, but still drain later stages even if an earlier one failed.
    bool ok = clean();
    for (std::size_t i = 0; i < stages; ++i)
        if (!sync(i)) ok = false;
    if (!clean() || !ok) {
        err = "co-read: GPU error synchronizing prompt stages";
        return false;
    }
    return true;
}

}  // namespace strata::core
