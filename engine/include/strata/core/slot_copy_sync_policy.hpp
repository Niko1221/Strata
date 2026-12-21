// include/strata/core/slot_copy_sync_policy.hpp - when direct_slot_copy() may replace device sync with targeted stream sync.
//
// Host-only policy helper: no GPU or OS calls. Callers supply the observed session/runtime flags.
#pragma once

namespace strata::core {

/// Opt-in, default OFF: unset, empty, or starting with '0' stays OFF (matches STRATA_SLOT_COPY_DIRECT).
inline bool slot_copy_stream_sync_enabled(const char* v) {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

struct SlotCopySyncInputs {
    bool flag_on = false;
    bool metal = false;
    bool single_stage = false;          // !split_same && stages.empty() && bslot_ss.size() == 1
    bool shared_kv_same_arena = false;  // main and slot share the same SharedKvArena
    bool gdn_defer_any = false;         // main.gdn_defer || slot.gdn_defer
    bool use_mtp = false;
    bool slot_kv_elastic = false;
};

/// True only when every operation inside direct_slot_copy() runs on the thread's private copy stream
/// (single device, shared KV on one arena so no legacy-stream residency refresh runs, no deferred GDN flush/reset,
/// and no MTP or elastic KV).
inline bool slot_copy_targeted_sync_allowed(const SlotCopySyncInputs& in) {
    return in.flag_on && !in.metal && in.single_stage && in.shared_kv_same_arena &&
           !in.gdn_defer_any && !in.use_mtp && !in.slot_kv_elastic;
}

}  // namespace strata::core
