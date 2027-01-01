// include/strata/program/batch_direct_slot.hpp - opt-in direct-slot batch admission contract.
//
// STRATA_BATCH_DIRECT_SLOT=1 (default off): in --serve --batch N (N >= 2), eliminate the redundant
// (B+1)-th main SessionState and main MTP KV arena by keeping a zero-VRAM metadata-only template
// for Verifier::init() and targeting the admitted batch slot's SessionState and slot drafter directly
// during prompt prefill, short-read prompt windows, and admission first-token verification.
//
// Pure C++17 (no GPU headers) so every eligibility guard, slot-selection rule, ingress/egress
// lifecycle transition, deferred-GDN distinctness invariant, and VRAM savings formula is tested
// deterministically on CPU.
#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include <algorithm>
#include <cstdint>

namespace strata::program::batch_direct_slot {

/// Strict opt-in parser for STRATA_BATCH_DIRECT_SLOT: only the exact string "1" enables it.
/// Unset, empty, "0", or any other value leaves the stock path untouched.
inline bool env_enabled(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

/// Startup configuration evaluated before main SessionState allocation.
struct Config {
    bool env_on = false;                  ///< STRATA_BATCH_DIRECT_SLOT=1
    bool serve = false;                   ///< --serve mode
    int batch = 0;                        ///< requested/resolved --batch slot count
    bool metal = false;                   ///< Metal backend (window owns slot state)
    bool split_same = false;              ///< multiple layer-split stages sharing one GPU
    int pipeline_windows = 0;             ///< --pipeline-windows (uses solo ver_b + PlSnap)
    bool batch_concurrent_read = false;   ///< STRATA_BATCH_CONCURRENT_READ=1
    bool piped_concurrent = false;        ///< STRATA_PIPED_CONCURRENT=1
    bool df2_requested = false;           ///< DFlash2 drafter active or requested
    bool kv_grow = false;                 ///< --kv-grow elastic main KV
    bool mtp_room = false;                ///< STRATA_MTP_ROOM_MIN active
    bool prefill_head_alias = false;      ///< --prefill-head-alias
    bool cyclic_loop = false;             ///< cyclic looped layer split
    bool spec_prob = false;               ///< STRATA_SPEC_PROB=1 (run_slot_rows does not consume spec_q_)
    bool shared_kv_pool = false;          ///< STRATA_SHARED_KV_POOL=1 (slots share arena/scratch owned by main_ss)
    bool slot_slim = false;               ///< STRATA_SLOT_SLIM=1 (slim slots borrow RoPE/scratch from main_ss)
    bool slot_kv_elastic = false;         ///< STRATA_SLOT_KV_ELASTIC=1 (VMM slot pools map lazily on copy_to_slot)
    bool mtp_enabled = false;             ///< --mtp loaded with --spec >= 2
    bool batch_mtp = false;               ///< per-slot MTP drafters enabled
};

struct Decision {
    bool active = false;                  ///< skip redundant main SessionState allocation
    bool skip_mtp_kv = false;             ///< also skip main MtpDrafter private KV arena
    const char* decline_reason = nullptr; ///< non-null only when env_on && !active
};

/// Evaluates startup eligibility. Never enables when env_on is false.
inline Decision evaluate(const Config& c) noexcept {
    Decision d{};
    if (!c.env_on) return d;
    if (!c.serve) { d.decline_reason = "it needs --serve"; return d; }
    if (c.batch < 2) { d.decline_reason = "it needs --batch 2 or more"; return d; }
    if (c.metal) { d.decline_reason = "Metal batch windows own slot state directly"; return d; }
    if (c.split_same) { d.decline_reason = "it needs each stage of a layer split on its own GPU"; return d; }
    if (c.pipeline_windows > 0) { d.decline_reason = "it does not combine with --pipeline-windows"; return d; }
    if (c.batch_concurrent_read) {
        d.decline_reason = "STRATA_BATCH_CONCURRENT_READ reads into a separate main session concurrently";
        return d;
    }
    if (c.piped_concurrent) {
        d.decline_reason = "STRATA_PIPED_CONCURRENT reads into a separate main session concurrently";
        return d;
    }
    if (c.df2_requested) { d.decline_reason = "it does not combine with DFlash2 yet"; return d; }
    if (c.kv_grow) { d.decline_reason = "it does not combine with --kv-grow"; return d; }
    if (c.mtp_room) { d.decline_reason = "it does not combine with STRATA_MTP_ROOM_MIN"; return d; }
    if (c.prefill_head_alias) { d.decline_reason = "it does not combine with --prefill-head-alias"; return d; }
    if (c.cyclic_loop) { d.decline_reason = "it does not combine with a cyclic layer split"; return d; }
    if (c.spec_prob) { d.decline_reason = "it does not combine with STRATA_SPEC_PROB"; return d; }
    if (c.shared_kv_pool) { d.decline_reason = "it does not combine with STRATA_SHARED_KV_POOL"; return d; }
    if (c.slot_slim) { d.decline_reason = "it does not combine with STRATA_SLOT_SLIM"; return d; }
    if (c.slot_kv_elastic) { d.decline_reason = "it does not combine with STRATA_SLOT_KV_ELASTIC"; return d; }
    d.active = true;
    d.skip_mtp_kv = c.mtp_enabled && c.batch_mtp;
    return d;
}

/// Exact permanent pre-cache VRAM savings accounted at startup.
struct Savings {
    uint64_t main_session_bytes = 0;
    uint64_t main_mtp_kv_bytes = 0;
    uint64_t total_bytes = 0;
};

inline Savings estimate_savings(uint64_t main_session_bytes, uint64_t main_mtp_kv_bytes, bool skip_mtp_kv) noexcept {
    Savings s{};
    s.main_session_bytes = main_session_bytes;
    s.main_mtp_kv_bytes = skip_mtp_kv ? main_mtp_kv_bytes : 0;
    s.total_bytes = s.main_session_bytes + s.main_mtp_kv_bytes;
    return s;
}

/// Deferred-GDN safety invariant (verify.cpp init_slots): the metadata-only template pointer passed
/// to Verifier::init() must be strictly distinct from every real batch slot session pointer.
inline bool meta_session_distinct_from_slots(const void* meta_ss, const void* const* slot_ss, int n_slots) noexcept {
    if (meta_ss == nullptr || slot_ss == nullptr || n_slots < 2) return false;
    for (int i = 0; i < n_slots; ++i) {
        if (slot_ss[i] == nullptr || slot_ss[i] == meta_ss) return false;
        for (int j = 0; j < i; ++j) {
            if (slot_ss[i] == slot_ss[j]) return false;
        }
    }
    return true;
}

/// Selects the real session owning transient scratch buffers (`moe` / `block`) inside Verifier::record_window()
/// fallback paths: routes to `slot0` ONLY when `ss_meta_only == true` (never dereferences null arenas on a
/// metadata-only template, and preserves default-OFF identity and STRATA_SLOT_SLIM=1 safety when
/// `ss_meta_only == false`).
inline const void* select_scratch_session(bool batch_rec, bool ss_meta_only, const void* ss, const void* slot0) noexcept {
    (void) batch_rec;
    if (ss_meta_only && slot0 != nullptr) return slot0;
    return ss;
}

/// Protects the active direct-prefill target slot from being overwritten as a pad row by interleaved
/// batch_step() (STRATA_BATCH_FIXED_GRAPH + SELF_COMMIT) or pump() (--batch-groups >= 2).
inline bool slot_protected_from_pad(bool direct_slot_on, int slot, int direct_slot, bool co_held) noexcept {
    return co_held || (direct_slot_on && slot >= 0 && slot == direct_slot);
}

/// Price prefill exactly once. Ordinary sessions are ready before carving slots.
/// A direct-slot main session has no QSA state until after admission. Wait for
/// the first real slot so the estimator also sees the streamed KV layout.
template <class Session>
inline const Session* admission_session(bool direct, const Session& main, const Session* first_slot) noexcept {
    if (direct) return first_slot;
    return first_slot ? nullptr : &main;
}

/// Resolves per-slot pinned host KV bytes for STRATA_SLOT_RAM_RESERVE_GIB before slot carving:
/// when direct-slot skips main session allocation, qsa_kv_host_bytes() is still 0, so use the
/// analytic per-slot host KV byte count instead.
inline uint64_t resolve_slot_host_kv_bytes(bool direct_slot_on, uint64_t allocated_host_bytes,
                                           uint64_t analytic_slot_host_bytes) noexcept {
    return direct_slot_on ? analytic_slot_host_bytes : allocated_host_bytes;
}

/// The RAM the engine still takes after the slots are carved.  Where the arena, the --conversation-cache-mib budget and
/// the reserve all fit, both are counted.  On a tighter box the arena alone is, as long as the available RAM covers
/// `arena_need`, what its load asks for (UINT64_MAX: no arena is loaded).  The cache then parks within the RAM left.
inline uint64_t slot_ram_later_bytes(uint64_t available, uint64_t arena, uint64_t conversation_cache, uint64_t reserve,
                                     uint64_t arena_need) noexcept {
    if (available >= arena + conversation_cache + reserve) return arena + conversation_cache;
    return available >= arena_need ? arena : 0;
}

/// Resolves Verifier::commit_deferred() for both solo and batch windows so STOP/cancel logic
/// agrees with batch_self_commits() under STRATA_BATCH_SELF_COMMIT=1 / STRATA_ONE_TOKEN_COMMIT=0 / STRATA_QFUSE=1.
inline bool commit_is_deferred(int last_t, bool last_batch, bool batch_self_commits, bool solo_self_commits,
                               bool next_deferred) noexcept {
    if (last_t < 1) return false;
    const bool self = last_batch ? batch_self_commits : solo_self_commits;
    return !self && next_deferred;
}

/// Validates that a direct slot-to-slot transfer supplies a live token prefix at least `upto` tokens long
/// when copying live state (`!has_checkpoint`), preventing stale/empty `bs[direct_slot].ids` during BYIELD.
inline bool slot_transfer_ids_valid(bool has_checkpoint, size_t src_ids_len, int64_t upto) noexcept {
    if (upto < 0) return false;
    if (has_checkpoint) return true;
    return src_ids_len >= (size_t) upto;
}

/// Under STRATA_BATCH_DIRECT_SLOT=1 with --batch-mtp, slot_mtp[b] must NEVER retain `coupled_active_ = true`
/// when entering batch decode (`can_draft_slots()` rejects coupled slots). Coupled draft sampling is therefore
/// allowed only during a solo GEN request (`admit_slot < 0`) and MUST be reset to greedy on scope exit.
inline bool slot_draft_sampling_coupled_allowed(bool skip_mtp_kv, int admit_slot, bool req_greedy,
                                                float req_temp, float min_temp) noexcept {
    if (skip_mtp_kv && admit_slot >= 0) return false;
    return !req_greedy && req_temp > 0.0f && req_temp >= min_temp;
}

/// Maximum rows a single-slot verify window may run via Verifier::run_slot_rows.
inline int direct_window_cap(int spec_s, int ver_max_t, int verify_max_t_compile,
                             int verify_narrow_t_compile, bool multi_gpu) noexcept {
    const int hw_cap = multi_gpu ? verify_narrow_t_compile : verify_max_t_compile;
    const int cap = (std::min)({spec_s, ver_max_t, hw_cap});
    return (std::max)(1, cap);
}

/// Minimal per-slot view used for solo-GEN target selection and ingress planning.
struct SlotView {
    bool active = false;
    bool cached = false;
    bool partial = false;
    bool co_pending = false;
};

/// Deterministic idle-slot selector for a solo GEN/GENI arriving while --batch N is active.
/// Priority:
///   1. preferred_source if valid and idle (zero-copy in-place prefix reuse),
///   2. lowest-index completely free idle slot (!cached && !partial && !co_pending),
///   3. lowest-index idle slot without partial/co_pending protection,
///   4. lowest-index idle slot (caller hoists park_slot before overwrite),
///   5. -1 if all slots are active (caller must drain at least one slot first).
inline int select_solo_slot(const SlotView* slots, int n_slots, int preferred_source = -1) noexcept {
    if (slots == nullptr || n_slots <= 0) return -1;
    if (preferred_source >= 0 && preferred_source < n_slots && !slots[preferred_source].active)
        return preferred_source;
    for (int b = 0; b < n_slots; ++b)
        if (!slots[b].active && !slots[b].cached && !slots[b].partial && !slots[b].co_pending) return b;
    for (int b = 0; b < n_slots; ++b)
        if (!slots[b].active && !slots[b].partial && !slots[b].co_pending) return b;
    for (int b = 0; b < n_slots; ++b)
        if (!slots[b].active) return b;
    return -1;
}

enum class IngressAction : int {
    Invalid = 0,
    ZeroFresh,
    ReuseSlotInPlace,
    CheckpointSlotInPlace,
    CopyFromOtherSlot,
    RestoreParked,
    BorrowParked,
};

struct IngressInput {
    int target_slot = -1;
    int n_slots = 0;
    const SlotView* slots = nullptr;
    int slot_source = -1;
    bool slot_has_checkpoint = false;
    bool has_incoming_parked = false;
    bool has_borrow_parked = false;
};

struct IngressPlan {
    int target_slot = -1;
    IngressAction action = IngressAction::Invalid;
    int source_slot = -1;
    bool park_target_before_write = false;
    bool invalidate_target_cache_first = false;
    bool clear_target_partial = false;
};

/// Computes the exact state-preparation plan for writing a request into `target_slot`.
/// Enforces the hoisted-park invariant: whenever `target_slot` holds a cached conversation that
/// will be overwritten (anything other than pure in-place live extension of `target_slot`),
/// `park_target_before_write` is true so the outgoing conversation is preserved before any
/// device write, checkpoint rewind, or session_zero touches `target_slot`.
inline IngressPlan plan_ingress(const IngressInput& in) noexcept {
    IngressPlan p{};
    if (in.slots == nullptr || in.n_slots <= 0 || in.target_slot < 0 || in.target_slot >= in.n_slots)
        return p;
    const SlotView& dst = in.slots[in.target_slot];
    if (dst.active) return p;   // never overwrite a currently decoding slot

    p.target_slot = in.target_slot;
    if (in.has_incoming_parked) {
        p.action = IngressAction::RestoreParked;
        p.park_target_before_write = dst.cached;
        p.invalidate_target_cache_first = true;
        p.clear_target_partial = true;
        return p;
    }
    if (in.has_borrow_parked) {
        p.action = IngressAction::BorrowParked;
        p.park_target_before_write = dst.cached;
        p.invalidate_target_cache_first = true;
        p.clear_target_partial = true;
        return p;
    }
    if (in.slot_source >= 0 && in.slot_source < in.n_slots) {
        p.source_slot = in.slot_source;
        if (in.slot_source == in.target_slot && !in.slot_has_checkpoint) {
            // Pure in-place continuation of target_slot's live KV/GDN/PLE state: zero copy, zero park.
            p.action = IngressAction::ReuseSlotInPlace;
            p.park_target_before_write = false;
            p.invalidate_target_cache_first = false;
            p.clear_target_partial = dst.partial;
            return p;
        }
        if (in.slot_source == in.target_slot && in.slot_has_checkpoint) {
            // Rewind target_slot in place to its checkpoint: park outgoing live tail first, zero KV copy.
            p.action = IngressAction::CheckpointSlotInPlace;
            p.park_target_before_write = dst.cached;
            p.invalidate_target_cache_first = true;
            p.clear_target_partial = true;
            return p;
        }
        // Prefix lives in another slot: park target_slot first, then copy source_slot -> target_slot.
        p.action = IngressAction::CopyFromOtherSlot;
        p.park_target_before_write = dst.cached;
        p.invalidate_target_cache_first = true;
        p.clear_target_partial = true;
        return p;
    }
    p.action = IngressAction::ZeroFresh;
    p.park_target_before_write = dst.cached;
    p.invalidate_target_cache_first = true;
    p.clear_target_partial = true;
    return p;
}

struct EgressPlan {
    bool skip_copy_to_slot = false;
    bool skip_park_slot = false;
    bool keep_cached_on_end = false;
    bool clear_slot_cache_on_end = false;
};

/// Computes egress actions at BADM or solo request end under direct-slot mode.
inline EgressPlan plan_egress(bool direct_active, bool is_badm, bool cont, bool cancelled, bool nonfinite,
                              bool prompt_cache_on, bool req_ckpt, bool has_images) noexcept {
    EgressPlan e{};
    if (!direct_active) return e;
    if (is_badm && cont) {
        // State is already resident in target_slot and outgoing cache was parked at ingress.
        e.skip_copy_to_slot = true;
        e.skip_park_slot = true;
        return e;
    }
    // Solo GEN finished, or BADM ended at token 1 / cancelled / nonfinite.
    e.skip_copy_to_slot = true;
    e.skip_park_slot = true;
    e.keep_cached_on_end = !cancelled && !nonfinite && prompt_cache_on && req_ckpt && !has_images;
    e.clear_slot_cache_on_end = !e.keep_cached_on_end;
    return e;
}


/// Returns true iff every row in [0, S) belongs to the same non-negative slot index.
inline bool is_single_slot_layout(const int* rows, int S) noexcept {
    if (rows == nullptr || S < 1 || rows[0] < 0) return false;
    for (int t = 1; t < S; ++t)
        if (rows[t] != rows[0]) return false;
    return true;
}

/// True iff Verifier should route this batch layout through its O(1) reusable single-slot
/// graph cache (keyed by (S, hbase, ar_off) instead of per-slot ID).
/// Default-OFF when direct_slot_reuse_on == false; never used during deferred-commit
/// pipelined launches (staging_deferred == true) so in-flight deferred groups never alias.
inline bool use_single_slot_graph_cache(bool direct_slot_reuse_on, bool staging_deferred,
                                        const int* rows, int S) noexcept {
    return direct_slot_reuse_on && !staging_deferred && is_single_slot_layout(rows, S);
}

/// Slot-agnostic key for the O(1) reusable single-slot graph cache.
/// At most one executable per (rows, hbase, ar_off) is retained across all B batch slots.
struct SingleSlotGraphKey {
    int rows = 0;
    int hbase = 0;
    int ar_off = 0;

    bool operator==(const SingleSlotGraphKey& o) const noexcept {
        return rows == o.rows && hbase == o.hbase && ar_off == o.ar_off;
    }
    bool operator!=(const SingleSlotGraphKey& o) const noexcept { return !(*this == o); }
    bool operator<(const SingleSlotGraphKey& o) const noexcept {
        if (rows != o.rows) return rows < o.rows;
        if (hbase != o.hbase) return hbase < o.hbase;
        return ar_off < o.ar_off;
    }
};

inline SingleSlotGraphKey make_single_slot_graph_key(int S, int hbase, bool ar_off) noexcept {
    return SingleSlotGraphKey{S, hbase, ar_off ? 1 : 0};
}

enum class SingleSlotGraphAction : int {
    Hit = 0,              ///< Cached executable already bound to want_slot: launch directly.
    InstantiateFresh = 1, ///< No cached executable yet for this key: capture and instantiate.
    UpdateInPlace = 2,    ///< Cached executable belongs to another slot: sync, capture, try update; destroy-before-instantiate on mismatch.
};

/// Pure state-transition decision for a single-slot graph cache entry.
inline SingleSlotGraphAction plan_single_slot_graph_action(bool has_exec, int cached_slot, int want_slot) noexcept {
    if (!has_exec) return SingleSlotGraphAction::InstantiateFresh;
    if (cached_slot == want_slot) return SingleSlotGraphAction::Hit;
    return SingleSlotGraphAction::UpdateInPlace;
}

struct SingleSlotGraphTransitionResult {
    bool ok = false;
    bool cache_hit = false;
    bool updated_in_place = false;
    bool destroyed_prior = false;
    bool instantiated_new = false;
};

/// Executes the O(1) single-slot graph cache state machine with strict leak/order invariants:
///   - Hit: 0 captures, 0 syncs, 0 allocations.
///   - InstantiateFresh: capture -> instantiate -> warm_upload -> destroy_graph.
///   - UpdateInPlace: sync_stream -> capture -> try_update; on topology mismatch/rejection,
///     destroy_exec(old) BEFORE instantiate_exec(new) so peak VRAM stays 1x rather than 2x.
///   - If sync_stream or capture fails, the prior cached executable and slot remain intact.
///   - RAII guarantees destroy_graph(graph) on every exit path (zero graph leaks).
template <typename ExecT, typename GraphT,
          typename SyncFn, typename CaptureFn, typename DestroyGraphFn,
          typename TryUpdateFn, typename DestroyExecFn, typename InstantiateFn,
          typename OnUpdateFn, typename UploadFn>
inline SingleSlotGraphTransitionResult execute_single_slot_graph_transition(
    ExecT& cached_exec, int& cached_slot, int want_slot,
    SyncFn&& sync_stream,
    CaptureFn&& capture_graph,
    DestroyGraphFn&& destroy_graph,
    TryUpdateFn&& try_update,
    DestroyExecFn&& destroy_exec,
    InstantiateFn&& instantiate_exec,
    OnUpdateFn&& on_update_success,
    UploadFn&& warm_upload) {
    SingleSlotGraphTransitionResult r{};
    const SingleSlotGraphAction act =
        plan_single_slot_graph_action(cached_exec != ExecT{}, cached_slot, want_slot);
    if (act == SingleSlotGraphAction::Hit) {
        r.ok = true;
        r.cache_hit = true;
        return r;
    }
    if (act == SingleSlotGraphAction::UpdateInPlace) {
        if (!sync_stream()) return r;
    }
    GraphT graph = GraphT{};
    struct GraphGuard {
        GraphT& g;
        DestroyGraphFn& fn;
        ~GraphGuard() {
            if (g != GraphT{}) {
                fn(g);
                g = GraphT{};
            }
        }
    } guard{graph, destroy_graph};
    if (!capture_graph(graph)) return r;

    if (act == SingleSlotGraphAction::UpdateInPlace) {
        if (try_update(cached_exec, graph)) {
            cached_slot = want_slot;
            on_update_success();
            warm_upload(cached_exec);
            r.ok = true;
            r.updated_in_place = true;
            return r;
        }
        destroy_exec(cached_exec);
        cached_exec = ExecT{};
        cached_slot = -1;
        r.destroyed_prior = true;
    }

    if (!instantiate_exec(cached_exec, graph)) {
        cached_exec = ExecT{};
        cached_slot = -1;
        return r;
    }
    cached_slot = want_slot;
    warm_upload(cached_exec);
    r.ok = true;
    r.instantiated_new = true;
    return r;
}

}  // namespace strata::program::batch_direct_slot

#pragma pop_macro("max")
#pragma pop_macro("min")
