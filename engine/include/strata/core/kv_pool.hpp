// include/strata/core/kv_pool.hpp - --kv-pool: unified shared resident VRAM KV, slabbed host KV,
// and elastic VMM idx_pooled + gdn_state pool across solo + batch sessions.
//
// Opt-in (--kv-pool). When disabled, kv_pool_enabled() is false and all legacy paths run unchanged.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/vmm.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

struct QsaState;
struct SessionState;

struct KvPoolConfig {
    bool enabled = false;
    int64_t max_cells = 0;           ///< per-session virtual context ceiling (e.g. 262144)
    int64_t budget_tokens = 0;       ///< shared host KV token budget (default: max_cells)
    int64_t kv_resident_cells = 0;   ///< shared resident VRAM KV window (e.g. 20480)
    int max_owners = 1;              ///< 1 (solo ss) + batch_slots (<= kKvSharedMaxOwners)
    int kv_format = strata::kernels::kKvInt8;
    int64_t slab_tokens = 2048;      ///< host KV slab granularity in tokens (power of 2, multiple of page_size)
    int64_t vmm_budget_chunks = 0;   ///< 0 = auto-compute from budget_tokens + max_owners
};

struct KvPoolStats {
    int64_t used_slabs = 0;
    int64_t budget_slabs = 0;
    int64_t slab_tokens = 0;
    int64_t used_vmm_chunks = 0;
    int64_t budget_vmm_chunks = 0;
    uint64_t used_host_bytes = 0;
    uint64_t budget_host_bytes = 0;
    uint64_t used_vram_vmm_bytes = 0;
    uint64_t budget_vram_vmm_bytes = 0;
    uint64_t shared_resident_vram_bytes = 0;
    uint64_t preemptions = 0;
    uint64_t idle_evictions = 0;
    uint64_t admission_waits = 0;
};

struct KvPoolNeed {
    int64_t extra_slabs = 0;
    int64_t extra_vmm_chunks = 0;
    int64_t target_slabs = 0;
    int64_t target_idx_chunks_per_layer = 0;
    bool need_gdn = false;
};

class KvPoolManager {
public:
    KvPoolManager() = default;
    ~KvPoolManager();
    KvPoolManager(const KvPoolManager&) = delete;
    KvPoolManager& operator=(const KvPoolManager&) = delete;

    /// Initialize shared resident VRAM pools, VA reservations, and budgets for `g`.
    bool init(const ModelGeometry& g, const KvPoolConfig& cfg, std::string& err);
    void shutdown();

    bool initialized() const { return init_; }
    const KvPoolConfig& config() const { return cfg_; }
    int64_t n_qsa() const { return n_qsa_; }
    int64_t n_gdn() const { return n_gdn_; }
    int64_t n_slots() const { return n_slots_; }
    int64_t n_pages() const { return n_pages_; }
    int64_t slab_blocks() const { return slab_blocks_; }
    int32_t slab_shift() const { return slab_shift_; }
    int32_t slab_mask() const { return slab_mask_; }
    int64_t max_slabs_per_owner() const { return max_slabs_per_owner_; }
    uint64_t gdn_bytes() const { return gdn_bytes_; }
    uint64_t gdn_vmm_bytes() const { return gdn_vmm_bytes_; }
    int64_t gdn_vmm_chunks() const { return gdn_vmm_chunks_; }
    /// Dynamic VRAM budget (bytes) to keep reserved when --expert-cache auto sizes the cache.
    uint64_t vram_reserve_bytes() const { return (uint64_t) budget_vmm_chunks_ * vmm_gran_; }

    /// Attach a QsaState for `(owner, qi)` to the shared VRAM pool, VMM idx_pooled VA, and host slab table.
    /// `page_table` must already be allocated at a fixed device address for this owner.
    bool attach_qsa(int owner, int qi, QsaState& st, std::string& err);

    /// Attach a SessionState's `gdn_state` for `owner` to its fixed VMM VA reservation (initially unmapped).
    bool attach_gdn(int owner, SessionState& ss, std::string& err);

    /// Reset all shared resident VRAM pools & registered owners' page tables.
    void reset_all_resident(void* stream = nullptr);

    /// Compute how many extra host slabs and VMM chunks `owner` would need to hold `need_tokens`.
    KvPoolNeed compute_need(int owner, int64_t need_tokens) const;

    /// True if `owner` can grow to `need_tokens` within current free budget (without evicting others).
    bool can_fit(int owner, int64_t need_tokens) const;
    /// True if a single request of `need_tokens` could EVER fit in the pool's total budget (ignoring current usage).
    bool can_ever_fit(int64_t need_tokens) const;

    /// Invalidate `owner`'s resident VRAM entries and trim any excess slabs/idx chunks beyond `keep_tokens`,
    /// keeping up to `keep_tokens` of already-mapped host slabs and VMM chunks for immediate reuse (avoids
    /// cudaFreeHost + cudaHostAlloc churn between consecutive uncached requests).
    void reset_owner_for_reuse(int owner, int64_t keep_tokens, void* stream = nullptr);

    /// Read and clear the zero-copy per-owner host overflow flag set by resolve_shared_kernel on resident-pool overflow.
    bool consume_overflow_owner(int owner);
    /// Read and clear all per-owner overflow flags, returning a bitmask (bit `ow` set iff owner `ow` overflowed).
    uint32_t consume_overflow_mask();
    /// Convenience wrapper: true if any owner overflowed (clears all flags).
    bool consume_overflow() { return consume_overflow_mask() != 0u; }

    /// Ensure `owner` has mapped GDN state, mapped idx_pooled chunks, and allocated host KV slabs for `need_tokens`.
    /// Newly mapped idx_pooled chunks are zeroed on `stream`. If `gdn_zero` is true and GDN was newly mapped,
    /// zeroes `gdn_state` on `stream`. Returns false without partial leaks if budget or allocation fails.
    bool ensure_owner(int owner, int64_t need_tokens, std::string& err, bool gdn_zero = true, void* stream = nullptr);

    /// Release ALL dynamic memory held by `owner` (GDN VMM block, idx_pooled VMM chunks, host KV slabs),
    /// and invalidate `owner`'s entries in the shared resident VRAM pool. Returns freed slab count.
    int64_t release_owner(int owner, void* stream = nullptr);

    /// Zero-copy ownership transfer from `from_owner` to `to_owner` keeping `[0, keep_tokens)`.
    /// Releases any prior state in `to_owner` and trims excess slabs/chunks beyond `keep_tokens`.
    /// Also transfers resident VRAM KV entries via `kv_stream_shared_transfer_owner`.
    bool transfer_owner(int from_owner, int to_owner, int64_t keep_tokens, std::string& err, void* stream = nullptr);

    /// Query mapped state of an owner.
    bool gdn_mapped(int owner) const;
    int64_t idx_chunks_mapped(int owner) const;
    int64_t host_slabs_mapped(int owner) const;
    int64_t mapped_tokens(int owner) const { return host_slabs_mapped(owner) * cfg_.slab_tokens; }
    uint64_t idx_mapped_bytes_per_layer(int owner) const { return (uint64_t) idx_chunks_mapped(owner) * vmm_gran_; }

    /// Access the shared resident map for QSA layer `qi`.
    const strata::kernels::SharedKvStreamMap* shared_map(int qi) const;
    /// Access the shared VRAM pool pointers for QSA layer `qi`.
    strata::kernels::QsaAttnPools shared_vram_pools(int qi, int32_t* page_table) const;

    /// Summed streaming counters across all QSA layers.
    strata::kernels::KvStreamCounters aggregate_stream_counters() const;

    KvPoolStats stats() const;
    void record_preemption() { ++preemptions_; }
    void record_idle_eviction() { ++idle_evictions_; }
    void record_admission_wait() { ++admission_waits_; }

    struct HostKvSpan {
        uint8_t* ptr = nullptr;
        size_t len = 0;
    };
    /// Host-side copy helpers for conversation snapshots (slabbed host KV <-> flat buffer / zero-copy spans).
    bool owner_host_kv_spans(int owner, int qi, int64_t n_blocks, int run_idx, size_t bytes,
                             std::vector<HostKvSpan>& out) const;
    bool copy_owner_host_kv_out(int owner, int qi, int64_t n_blocks, int run_idx, uint8_t* dst_host, size_t bytes) const;
    bool copy_owner_host_kv_in(int owner, int qi, int64_t n_blocks, int run_idx, const uint8_t* src_host, size_t bytes);

private:
    struct SlabBundle {
        uint8_t* cpu_base = nullptr;     ///< cudaHostAlloc pointer (all n_qsa layers packed)
        uint8_t* dev_base = nullptr;     ///< cudaHostGetDevicePointer UVA pointer
        size_t total_bytes = 0;
        std::vector<strata::kernels::KvHostSlab> layer_slabs; ///< size n_qsa_
    };

    struct SharedLayer {
        void* vram_buf = nullptr;        ///< single cudaMalloc for shared KV arrays + SharedKvStreamMap arrays
        uint64_t vram_bytes = 0;
        uint16_t* k_pool = nullptr;
        uint16_t* v_pool = nullptr;
        int8_t* k_q = nullptr;
        int8_t* v_q = nullptr;
        uint16_t* k_scale = nullptr;
        uint16_t* v_scale = nullptr;
        uint8_t* k_q4 = nullptr;
        uint8_t* v_q4 = nullptr;
        strata::kernels::SharedKvStreamMap map{};
    };

    struct OwnerState {
        VmmBlock gdn_vmm;
        std::vector<std::unique_ptr<VmmRange>> idx_vmm;         ///< size n_qsa_
        int64_t idx_chunks = 0;                                 ///< chunks mapped per layer (same across all n_qsa_)
        std::vector<SlabBundle*> bundles;                       ///< size max_slabs_per_owner_ (nullptr = unmapped)
        int64_t slabs_mapped = 0;                               ///< count of non-null entries in bundles
        strata::kernels::KvHostSlab* d_slab_buf = nullptr;      ///< single contiguous device buffer [n_qsa_ * max_slabs_per_owner_]
        std::vector<strata::kernels::KvHostSlab> h_slab_buf;    ///< matching contiguous host mirror
        std::vector<strata::kernels::KvHostSlab*> d_slabs;      ///< size n_qsa_, slices into d_slab_buf
        bool gdn_attached = false;
        bool resident_dirty = false;
    };

    SlabBundle* alloc_bundle(std::string& err);
    void free_bundle(SlabBundle* b);
    bool upload_owner_slab_tables(int owner, std::string& err, void* stream = nullptr);
    void recount_usage();

    bool init_ = false;
    ModelGeometry g_{};
    strata::kernels::QsaShapes sh_{};
    KvPoolConfig cfg_{};
    int64_t n_qsa_ = 0;
    int64_t n_gdn_ = 0;
    int64_t n_pages_ = 0;
    int64_t n_slots_ = 0;
    int64_t pooled_rows_ = 0;
    int64_t slab_blocks_ = 0;
    int32_t slab_shift_ = 0;
    int32_t slab_mask_ = 0;
    int64_t max_slabs_per_owner_ = 0;
    int64_t budget_slabs_ = 0;
    int64_t budget_vmm_chunks_ = 0;
    uint64_t vmm_gran_ = 0;
    uint64_t gdn_bytes_ = 0;
    uint64_t gdn_vmm_bytes_ = 0;
    int64_t gdn_vmm_chunks_ = 0;
    uint64_t idx_layer_va_bytes_ = 0;
    int run_count_ = 0;
    uint64_t run_block_bytes_[4] = {};
    uint64_t slab_layer_bytes_ = 0;
    uint64_t slab_bundle_bytes_ = 0;

    int64_t used_slabs_ = 0;
    int64_t used_vmm_chunks_ = 0;
    uint64_t shared_resident_vram_bytes_ = 0;
    uint64_t preemptions_ = 0;
    uint64_t idle_evictions_ = 0;
    uint64_t admission_waits_ = 0;

    std::vector<SharedLayer> layers_;
    std::vector<std::unique_ptr<OwnerState>> owners_;
    int32_t* h_overflow_ = nullptr;   ///< pinned mapped host array [kKvSharedMaxOwners] (written per-owner on overflow)
    int32_t* d_overflow_ = nullptr;   ///< device alias of h_overflow_
};

/// Process-global active KV pool (null when --kv-pool is off).
void kv_pool_set_active(KvPoolManager* mgr);
KvPoolManager* kv_pool_active();
inline bool kv_pool_enabled() { return kv_pool_active() != nullptr; }

/// Session/QSA allocation context: set around session_init for a pooled session (owner >= 0, lean=true for batch slots).
void kv_pool_set_init_context(int owner, bool batch_lean);
int kv_pool_init_owner();
bool kv_pool_init_lean();

/// Preemption victim selection policy for --kv-pool decode-time growth.
enum class KvPoolPreemptPolicy {
    cheapest = 0,
    lifo = 1,
};

struct KvPoolPreemptCandidate {
    int slot = -1;
    uint64_t admit_seq = 0;
    int64_t pos = 0;
    int64_t recompute_cost = 1;   ///< tokens re-read on resume (pos - cached_prefix, >= 1)
    int64_t cached_prefix = 0;    ///< prefix tokens restorable from prompt/conversation cache
    int64_t slabs = 0;            ///< host KV slabs freed if preempted
    int64_t vmm_chunks = 0;       ///< VMM chunks freed if preempted (GDN + idx_pooled)
    int64_t produced = 0;         ///< tokens produced since admission/resume
    int preempt_count = 0;        ///< prior preemptions of this request
    bool is_grower = false;       ///< true iff slot == growing slot
};

struct KvPoolPreemptDecision {
    int victim = -1;
    const char* reason = "none";  ///< "lifo", "cheapest", "cheapest_multi", "fallback_lifo"
};

/// Pure victim selector for --kv-pool decode-time preemption.
/// Selects among active batch slots (including the grower itself) using:
/// - `lifo`: newest-first (`admit_seq` desc, tie-break highest `slot`).
/// - `cheapest`: lowest `recompute_cost` among unguarded slots that can free `(short_slabs, short_vmm)`
///   (or multi-victim cheapest non-growers if cheaper than preempting the grower / if no single candidate suffices).
///   Guarded slots: `max_preempts > 0 && preempt_count >= max_preempts` (aging) or
///   `preempt_count > 0 && resume_guard > 0 && produced < resume_guard` (resume guard).
///   Fallback when every candidate is guarded: newest-first (`lifo`).
inline KvPoolPreemptDecision kv_pool_pick_victim(
    const std::vector<KvPoolPreemptCandidate>& cands,
    int64_t short_slabs,
    int64_t short_vmm,
    KvPoolPreemptPolicy policy,
    int64_t resume_guard,
    int max_preempts) {
    if (cands.empty()) return {-1, "none"};
    auto is_hard_capped = [&](const KvPoolPreemptCandidate& c) -> bool {
        return max_preempts > 0 && c.preempt_count >= max_preempts;
    };
    auto pick_lifo_eligible = [&]() -> int {
        const KvPoolPreemptCandidate* best = nullptr;
        for (const auto& c : cands) {
            if (is_hard_capped(c)) continue;
            if (!best || c.admit_seq > best->admit_seq || (c.admit_seq == best->admit_seq && c.slot > best->slot)) {
                best = &c;
            }
        }
        return best ? best->slot : -1;
    };
    if (policy == KvPoolPreemptPolicy::lifo) {
        const int v = pick_lifo_eligible();
        return {v, v >= 0 ? "lifo" : "max_preempts"};
    }
    auto is_guarded = [&](const KvPoolPreemptCandidate& c) -> bool {
        if (is_hard_capped(c)) return true;
        if (c.preempt_count > 0 && resume_guard > 0 && c.produced < resume_guard) return true;
        return false;
    };
    auto cheaper = [](const KvPoolPreemptCandidate* a, const KvPoolPreemptCandidate* b) -> bool {
        if (a->recompute_cost != b->recompute_cost) return a->recompute_cost < b->recompute_cost;
        if (a->admit_seq != b->admit_seq) return a->admit_seq > b->admit_seq;
        return a->slot > b->slot;
    };
    std::vector<const KvPoolPreemptCandidate*> unguarded;
    unguarded.reserve(cands.size());
    for (const auto& c : cands) {
        if (!is_guarded(c)) unguarded.push_back(&c);
    }
    if (unguarded.empty()) {
        const int v = pick_lifo_eligible();
        return {v, v >= 0 ? "fallback_lifo" : "max_preempts"};
    }
    // 1. Cheapest single unguarded candidate that resolves the shortfall on its own.
    const KvPoolPreemptCandidate* best_single = nullptr;
    for (const auto* c : unguarded) {
        const bool satisfies = c->is_grower || (c->slabs >= short_slabs && c->vmm_chunks >= short_vmm);
        if (!satisfies) continue;
        if (!best_single || cheaper(c, best_single)) best_single = c;
    }
    // 2. Cheapest multi-victim set of unguarded non-growers that contribute to the shortfall.
    //    Wins if no single candidate suffices, or if preempting multiple cheap non-growers costs
    //    strictly less than preempting the growing slot itself.
    std::vector<const KvPoolPreemptCandidate*> contribs;
    contribs.reserve(unguarded.size());
    for (const auto* c : unguarded) {
        if (c->is_grower) continue;
        if ((short_slabs > 0 && c->slabs > 0) || (short_vmm > 0 && c->vmm_chunks > 0)) {
            contribs.push_back(c);
        }
    }
    std::sort(contribs.begin(), contribs.end(), cheaper);
    if (!contribs.empty() && (!best_single || best_single->is_grower)) {
        int64_t sum_slabs = 0, sum_vmm = 0, sum_cost = 0;
        bool multi_meets = false;
        for (const auto* c : contribs) {
            sum_slabs += c->slabs;
            sum_vmm += c->vmm_chunks;
            sum_cost += c->recompute_cost;
            if (sum_slabs >= short_slabs && sum_vmm >= short_vmm) {
                multi_meets = true;
                break;
            }
        }
        if (multi_meets && (!best_single || sum_cost < best_single->recompute_cost)) {
            return {contribs[0]->slot, "cheapest_multi"};
        }
    }
    if (best_single) {
        return {best_single->slot, "cheapest"};
    }
    if (!contribs.empty()) {
        return {contribs[0]->slot, "cheapest_multi"};
    }
    const int v = pick_lifo_eligible();
    return {v, v >= 0 ? "fallback_lifo" : "max_preempts"};
}

}  // namespace strata::core
