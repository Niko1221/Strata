// Strata conversation cache v2, Route A — S1 (single-store / single-branch explicit SAVE+RESTORE).
//
// Immutable page-aligned K/V segments + append-only branch log + immutable manifest generations behind a dual-slot
// head + content-addressed full state blobs.  After a usable prefix exists, an append writes only the touched 4-cell
// pages (bounded page overlap, later version wins) plus optional state blobs; no published payload byte is rewritten.
//
// CPU-only: uses SavedConversation / ConversationKv / ConversationBuffer / SessionKvSource and no CUDA call.
// Prototype scope (S1) excludes v2 spill, branch/rewind API, compaction, and multi-branch pressure.
#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_provenance.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core::delta {

inline constexpr uint64_t kCacheAbi = 1;
// Chain/commit identifiers stay on the S1 derivation so an existing S1 store remains readable.  The manifest and
// branch-log layout have their own versions (Gate B format v2).
inline constexpr uint64_t kFormatVersion = 1;
inline constexpr uint32_t kManifestVersion = 2;
inline constexpr uint32_t kLogVersion = 2;

using strata::core::StoreId;
using strata::core::ChainPoint;
using strata::core::StoreProvenance;

struct StoreIdentity {
    // model = sampled model fingerprint.  config for v1 adoption must be the v1 SessionConfig fingerprint (including
    // engine version); for a new v2 base it is the semantic config fingerprint without engine version.
    SessionFileIdentity files;
    uint64_t cache_abi = kCacheAbi;
    uint64_t geometry_digest = 0;
    uint64_t loop_key = 0;
    bool cvec = true;
};

// Geometry identity: 18 geometry values, layer carve, each K/V layer's format/heads/head_dim/page_size/idx_dim, and
// whether the indexer is present.  Token counts are deliberately absent.
uint64_t store_geometry_digest(const SavedConversation& image);
uint64_t store_identity_digest(const StoreIdentity& identity);
StoreIdentity store_identity_for(const SavedConversation& image, const SessionFileIdentity& files,
                                 uint64_t cache_abi = kCacheAbi);

enum class StoreError { none, invalid, storage, memory, io, foreign };
const char* store_error_name(StoreError error);

struct StoreStatus {
    StoreError error = StoreError::none;
    bool published = false;              // a head slot made a new generation visible
    bool dir_flush_unsupported = false;  // POSIX folder fsync returned EINVAL
    bool foreign_identity = false;       // structurally valid store owned by another identity
    bool corrupt = false;                // head/manifest/log/payload structurally invalid
    bool plan_stale = false;             // a planned file disappeared/moved before fds were opened
    bool gc_skipped = false;             // GC aborted on a root parse failure and deleted nothing
    bool head_demoted = false;           // the append/plan has an explicitly demoted head
    bool writer_busy = false;            // .wlock was not obtained within the bounded wait
    uint64_t wlock_wait_ms = 0;
};

struct CheckpointInfo {
    uint64_t tokens = 0;
    uint64_t token_chain_hash = 0;
    uint64_t kv_chain_id = 0;
    StoreId state_id;
    uint64_t used = 0;
    uint32_t flags = 0;
    bool has_state = false;
};

struct OpenOptions {
    bool adopt_legacy = true;          // copy-on-adopt a v1 file at `path` when no v2 head exists
    bool sweep = false;                // delete unreferenced files under the exclusive lock
    uint64_t temp_grace_seconds = 3600;
    uint64_t min_free_bytes = 0;       // free-space reservation before a one-time v1 base copy
    uint64_t capacity_bytes = 0;       // 0 = unlimited; the base copy is refused if it would exceed this
};
// Public bit values for BranchInfo.flags (the store keeps the same values internally).
inline constexpr uint32_t kBranchFlagDefault = 1;
inline constexpr uint32_t kBranchFlagPinned = 2;
inline constexpr uint32_t kBranchFlagRetired = 4;

struct BranchInfo {
    StoreId id;
    StoreId parent_branch;
    uint64_t fork_tokens = 0;
    uint64_t head_tokens = 0;
    uint64_t token_chain_hash = 0;
    uint64_t kv_chain_id = 0;
    uint64_t head_commit_id = 0;
    uint64_t log_bytes = 0;
    uint32_t flags = 0;
    uint32_t head_flags = 0;           // kHeadDemoted
    uint32_t log_entry_bytes = 0;      // 128 for a retained S1 branch, 192 for a v2 branch
    bool default_branch = false;
    bool head_demoted = false;
    uint64_t anchor_tokens = 0;
    StoreId anchor_state_id;
    std::vector<CheckpointInfo> checkpoints;
};
struct OpenResult {
    bool exists = false;
    bool legacy_base = false;          // the base is a copy of a v1 session
    bool foreign_identity = false;     // structurally valid but another identity owns it
    uint32_t manifest_version = 0;
    StoreId store_id;
    uint64_t committed_tokens = 0;
    bool cvec = true;
    uint64_t loop_key = 0;
    std::vector<int32_t> head_ids;
    std::vector<ConversationImageKey> head_images;
    uint64_t token_chain_hash = 0;
    uint64_t kv_chain_id = 0;
    uint64_t head_commit_id = 0;       // pass back as AppendInput.base_image_id
    uint64_t base_image_id = 0;        // same value (GO name)
    uint64_t base_bytes = 0;           // copy-on-adopt base size (kv_base counter)
    uint64_t head_seq = 0;
    StoreId branch;
    StoreId base_id;                   // v1 base id when legacy_base
    uint32_t default_branch_index = 0;
    std::vector<BranchInfo> branches;
    std::vector<CheckpointInfo> checkpoints;
    uint64_t physical_bytes = 0;
};

bool store_open(const std::string& path, const StoreIdentity& identity, bool write, const OpenOptions& options,
                OpenResult& out, std::string& error, StoreStatus* status = nullptr);

// Structural probe: reads both head slots and the active/previous manifest without matching a StoreIdentity.  It never
// decides foreign identity; B2 adopt calls store_open (identity match) after this probe.  A broken head/manifest/log
// is corrupt only when no slot parses.
struct StoreProbe {
    bool exists = false;
    bool corrupt = false;
    StoreId store_id;
    uint32_t manifest_version = 0;
    uint32_t branch_count = 0;
    std::string reason;
};
bool store_probe(const std::string& path, StoreProbe& out, std::string& error);

// Rename (never delete) a recognized store directory out of the way.  Returns the quarantine path.
bool store_quarantine(const std::string& path, const std::string& reason, std::string& moved_to,
                      std::string& error);

// Store-locked lifecycle for the spill manager: take .wlock exclusive (wait for a writer) then .lock exclusive,
// then delete/rename the whole store and sidecar.  A dropped/evicted/quarantined store cannot leave a writer in
// flight or resurrect on restart.
bool store_remove_locked(const std::string& path, bool remove_sidecar, std::string& error,
                         StoreStatus* status = nullptr);
bool store_quarantine_locked(const std::string& path, const std::string& quarantine_dir, const std::string& reason,
                             std::string& moved_to, std::string& error, StoreStatus* status = nullptr);

// SPM3 sidecar: an index hint, never the authority.  Its store_id must match the store's manifest; a mismatched
// sidecar is quarantined separately and the store is untouched.
struct SidecarV2 {
    StoreId store_id;
    uint64_t epoch = 0;
    uint64_t bytes = 0;
    uint64_t head_tokens = 0;
    uint64_t head_kv_chain_id = 0;
    StoreId branch;
    bool head_demoted = false;
    uint64_t anchor_tokens = 0;
    StoreId anchor_state_id;
    StoreProvenance provenance;
    std::vector<CheckpointInfo> checkpoints;
};
bool sidecar_write(const std::string& sidecar_path, const SidecarV2& in, std::string& error);
bool sidecar_read(const std::string& sidecar_path, SidecarV2& out, std::string& error);
// Compare the sidecar store_id with a structural probe.  On mismatch the sidecar is renamed (not deleted); the store
// is untouched.  Returns false with SIDECAR_STORE_ID_MISMATCH.
bool sidecar_validate_store(const std::string& store_path, const std::string& sidecar_path, SidecarV2& out,
                            std::string& error);

// Test-only: rewrite a one-branch v2 store as a v1 (128 B log, version-1 manifest) store, retaining the v2
// branch/log in the previous head slot.  Used to exercise the B1 full v1->v2 write upgrade; never called by the engine.
bool store_downgrade_to_v1_for_test(const std::string& path, const StoreIdentity& identity, std::string& error);

// Engine-side restore -> append reuse proof: the session must have been restored from this exact store head
// (base id + kv chain) and must still start with the head's ids/images.  Token equality alone never proves it.
inline bool store_prefix_proven(bool proven, uint64_t proven_base, uint64_t proven_kv, const OpenResult& probe,
                                const std::vector<int32_t>& live_ids,
                                const std::vector<ConversationImageKey>& live_imgs) {
    if (!proven || !probe.exists || proven_base != probe.base_image_id || proven_kv != probe.kv_chain_id)
        return false;
    if (live_ids.size() < probe.head_ids.size() || live_imgs.size() < probe.head_images.size()) return false;
    if (!std::equal(probe.head_ids.begin(), probe.head_ids.end(), live_ids.begin())) return false;
    return std::equal(probe.head_images.begin(), probe.head_images.end(), live_imgs.begin());
}

// Directory a store uses for a user-visible session path.
std::string store_directory(const std::string& path);

// Format seam for the 192 B Gate B branch-log entry (B1a): encodes/decodes one entry, including its checksum.  This
// is format-level only; it does not create a branch or touch a store.
struct LogEntryInfo {
    uint16_t kind = 0;
    uint64_t seq = 0;
    uint64_t token_start = 0, token_end = 0;
    uint64_t first_page = 0, page_count = 0;
    uint64_t full_page_chain_hash = 0, kv_chain_id = 0, commit_id = 0;
    StoreId segment;
    uint64_t segment_bytes = 0, segment_hash = 0;
    StoreId povr_id;
    StoreId parent_branch;
    uint64_t fork_tokens = 0;
    uint32_t flags = 0;
    uint64_t prev_hash = 0, entry_hash = 0;
    uint32_t entry_bytes = 0;
};
bool store_log_entry_encode(const LogEntryInfo& in, std::vector<uint8_t>& out, std::string& error);
bool store_log_entry_decode(const std::vector<uint8_t>& in, LogEntryInfo& out, std::string& error);

enum class StatePolicy { exact, balanced, kv_only };

struct AppendInput {
    const SavedConversation* meta = nullptr;         // live ids/images/state + all addressable checkpoints
    const std::vector<SessionKvSource>* kv = nullptr;  // full [0,live_tokens) authoritative sources
    uint64_t live_tokens = 0;
    // From ConversationKvReuse/take_reuse_for/limit_reuse: the first token whose K/V may have been rewritten.
    // Must be >= the store head N for a normal append, or exact_prefix_check must verify every page < N.
    uint64_t unchanged_tokens = 0;
    // Head commit id whose K/V this session retained (OpenResult.head_commit_id).  0 requires exact_prefix_check.
    uint64_t base_image_id = 0;
    // S1 name; for v2 this is the head page-prefix identity at unchanged_tokens/head_tokens.
    uint64_t kv_chain_id = 0;
    bool exact_prefix_check = false;
    // Gate B v2: the store this session was restored from (0 = not known; a token-equal other store is refused).
    StoreId store_id;
    // Branch control.  D/fork_at is the first token where the live diverges, or the rewind target.  A branch needs
    // the exact state at that token (in the image checkpoint list or the store table) and a K/V prefix proof.
    uint64_t fork_at = 0;
    bool allow_branch = false;
    bool rewind = false;
    StoreId exact_state_at_fork;
    uint64_t fork_kv_chain_id = 0;   // provenance chain[D].kv_chain_id; 0 requires exact_prefix_check
    bool include_state = true;       // explicit SAVE writes the live head state; false means kv_only
    StatePolicy state_policy = StatePolicy::exact;
    std::vector<uint64_t> pin_tokens;  // checkpoints at these prefixes are pinned (never demoted)
    StoreProvenance provenance;      // optional restore->reuse proof; overrides base_image_id/kv_chain_id when set
};

struct AppendOptions {
    bool exact = true;               // include_state failure aborts before the manifest
    uint64_t max_segment_pages = 1024;
    uint64_t min_free_bytes = 0;
    uint64_t capacity_bytes = 0;      // 0 = unlimited; includes base copy and every append/branch delta
    uint64_t wlock_timeout_ms = 30000; // bounded wait for .wlock; 0 = return WRITER_BUSY immediately
    uint64_t intent_grace_seconds = 1;
    // Progress/watchdog hooks for the explicit exact-prefix check and other long append steps.
    std::function<void(uint64_t done, uint64_t total)> progress;
    std::function<void(const char* phase, uint64_t bytes)> phase;
    // tests: return an errno to fail a step.  Steps: segment_write, segment_fsync, segment_publish, state_write,
    // state_fsync, state_publish, log_append, log_fsync, manifest_write, manifest_fsync, manifest_publish,
    // head_write, head_fsync, dir_fsync, payload_done, commit_recheck, intent_write, wlock_wait.  A failure before
    // the head write leaves the old head reachable.
    std::function<int(const char*)> fault;
};

enum class AppendKind { noop, base, appended, branched, truncated, richer, skipped };
struct AppendResult {
    AppendKind kind = AppendKind::noop;
    bool published = false;
    StoreId store_id;
    StoreId branch;
    StoreId parent_branch;
    uint64_t fork_tokens = 0;
    uint64_t token_start = 0, token_end = 0;
    uint64_t main_first_page = 0, draft_first_page = 0, last_page = 0;
    uint64_t pages_written = 0;        // logical page versions (sum of layer/part page counts)
    uint64_t kv_bytes = 0, state_bytes = 0, metadata_bytes = 0;
    uint64_t segment_count = 0;
    uint64_t prefix_bytes_checked = 0;  // bytes read by an explicit exact-prefix proof (0 when reuse proof was used)
    uint64_t kv_chain_id = 0;
    uint64_t commit_id = 0;
    uint64_t head_tokens = 0;           // token_end
    StoreId povr_id;                    // written boundary row for a metadata-only fork
    bool povr_written = false;
    bool head_demoted = false;
    uint64_t anchor_tokens = 0;
    StoreId anchor_state_id;
    StatePolicy state_policy = StatePolicy::exact;
    const char* state_reason = "exact";
    uint32_t branch_count = 0;
    uint32_t retries = 0;               // two-phase commit re-plans (head moved)
    uint64_t intent_id = 0;
    uint64_t wlock_wait_ms = 0;
};

bool store_append(const std::string& path, const StoreIdentity& identity, const AppendInput& in,
                  const AppendOptions& options, AppendResult& out, std::string& error,
                  StoreStatus* status = nullptr);

// Build streamed sources over an in-memory image (tests and hosts that already hold a full ConversationKv).
bool store_image_sources(const SavedConversation& image, std::vector<SessionKvSource>& sources, std::string& error);

struct IoStats {
    uint64_t metadata_bytes_read = 0;
    uint64_t payload_bytes_read = 0;
    uint64_t files_opened = 0;
    uint64_t segments_opened = 0;
};

struct RestoreLayer {
    int format = 0;
    bool indexed = true;
    int64_t heads = 0, head_dim = 0, page_size = 4, idx_dim = 0;
    uint64_t bytes_per_cell[4]{};      // parts 0..3
    uint64_t page_bytes[4]{};          // whole 4-cell page block per part
    uint64_t row_bytes = 0;            // pooled row
};

struct PlanFd {
    std::string name;
    uint64_t dev = 0, ino = 0, size = 0, hash = 0;
    std::shared_ptr<int> fd;           // O_RDONLY|O_NOFOLLOW|O_CLOEXEC; shared copy keeps it open
    int get() const { return fd ? *fd : -1; }
};

struct RestorePage {
    uint32_t layer = 0;
    uint32_t part = 0;                 // 0..4 (k, v, k_scale, v_scale, pooled)
    uint64_t page = 0;                 // page index (or row index for part 4)
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    uint64_t target_offset = 0;
    uint64_t hash64 = 0;
    uint64_t order = 0;                // commit order; later wins
    bool legacy = false;
    bool full_page = false;
    uint32_t fd_index = UINT32_MAX;    // plan-owned fd
    std::string file;
};

struct RestorePlan {
    StoreId store_id;
    StoreId branch;
    uint32_t branch_index = 0;
    uint32_t branch_count = 0;
    uint64_t requested_tokens = 0;    // what the caller asked for (may be a demoted target)
    uint64_t restore_tokens = 0;      // what the plan actually materializes (an exact anchor)
    uint64_t target_tokens = 0;       // S1 compatibility: same as restore_tokens
    uint64_t head_tokens = 0;         // branch head
    uint64_t manifest_generation = 0;
    bool cold = false;                 // no exact state: restore 0 and let the engine read
    uint64_t base_image_id = 0;       // head commit id this plan was computed against
    uint64_t loop_key = 0;
    uint64_t token_chain_hash = 0;
    uint64_t kv_chain_id = 0;
    uint64_t state_tokens = 0;         // 0 = no state selected
    uint64_t replay_from = 0;          // target when exact; else nearest retained state (0 = cold replay)
    uint64_t resume_hint = 0;
    bool exact_state = false;
    bool checkpoint_demoted = false;
    StoreId state_id;
    std::string state_file;
    uint32_t state_fd = UINT32_MAX;
    uint64_t state_bytes = 0;
    uint64_t state_payload_hash = 0;
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = true;
    std::vector<RestoreLayer> layers;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> images;
    std::vector<CheckpointInfo> checkpoints;  // branch addressable table, state files validated
    std::vector<ChainPoint> chain;            // state-backed checkpoints <= restore_tokens
    std::vector<RestorePage> pages;           // ordered page/row versions
    std::vector<PlanFd> fds;                  // plan-owned O_RDONLY fd set (segments/base)
    uint64_t payload_bytes = 0;               // K/V bytes the plan will read
    bool plan_stale = false;
    uint32_t replans = 0;
};

// Plan only: reads the head/manifest, branch log, segment metadata/page hashes and state headers.  It may read the
// one boundary page per layer/part needed to recompute kv_chain_id(T); no K/V prefix is read.
// `branch` selects a non-default branch (zero = the default branch).  A demoted/missing-state target restores at the
// nearest state-backed anchor at or below the requested target and reports it in `restore_tokens`.
/// `stream`: the caller will materialize the page table into live pools through a RestoreSink instead of a full
/// SavedConversation image.  The plan is identical; only its RAM preflight counts the state payload and the 4 MiB
/// read scratch, not the (possibly 13.5 GB) K/V image.
bool store_plan_restore(const std::string& path, const StoreIdentity& identity, uint64_t target_tokens,
                        const SessionReadLimits& limits, RestorePlan& plan, std::string& error,
                        StoreStatus* status = nullptr, StoreId branch = {}, bool allow_cold = false,
                        bool stream = false);

/// C3: a streaming restore's destination.  `write`/`zero` receive (layer index in plan.layers, part 0..4, byte
/// offset within that part's pool, data, bytes).  The delta layer never knows what the pool is: host pinned memory
/// (kv_mode != 0), a device pool (kv_mode == 0), or a test buffer.  Returning false makes the restore fail without
/// touching the store.
struct RestoreSink {
    std::function<bool(uint32_t layer, uint32_t part, uint64_t offset, const uint8_t* data, size_t n)> write;
    std::function<bool(uint32_t layer, uint32_t part, uint64_t offset, size_t n)> zero;
};

// Plan + materialize a full SavedConversation at the target.  K/V buffers are page-rounded at target_tokens with
// cells >= target zeroed; an exact state supplies the boundary `dead` row.  On failure `image` is unchanged.
// Phase 1 assembles a full host image; this does not reduce RSS (the streaming sink is a later gate).
bool store_restore(const std::string& path, const StoreIdentity& identity, uint64_t target_tokens, bool exact_only,
                   const SessionReadLimits& limits, SavedConversation& image, RestorePlan* plan_out, IoStats* io,
                   std::string& error, StoreStatus* status = nullptr, StoreId branch = {});

// Materialize from a plan-owned fd set.  Does not take .lock and never re-opens a planned file by name, so a GC
// unlink between plan and read cannot invalidate it.  Returns plan_stale if the plan has no fds for a page/state.
bool store_restore_plan(const RestorePlan& plan, const SessionReadLimits& limits, SavedConversation& image,
                        IoStats* io, std::string& error, StoreStatus* status = nullptr);

/// C3: materialize a plan's K/V through `sink` (4 MiB runs, same checksums/order) and its running state into
/// `meta.live`; no K/V image is allocated.  `meta` also gets the plan's geometry/ids/images and, for an exact head,
/// the live state as a checkpoint.  The store is read-only; a failure leaves it untouched.  The sink may already
/// have received earlier pages when a later checksum/read fails (the caller treats that as FATAL: never decode from
/// a partially restored session).
bool store_restore_plan_streamed(const RestorePlan& plan, const SessionReadLimits& limits, const RestoreSink& sink,
                                 SavedConversation& meta, IoStats* io, std::string& error,
                                 StoreStatus* status = nullptr);

/// C3: the state half alone (no K/V page reads, no image): used for the state-backed checkpoints below a streamed
/// restore target.  Fills `meta.live` (ids/images from the plan, running state from the state payload).
bool store_restore_state(const RestorePlan& plan, const SessionReadLimits& limits, SavedConversation& meta,
                         IoStats* io, std::string& error, StoreStatus* status = nullptr);

// Boundary-row override for a metadata-only fork: the exact state's `dead` rows are the authority.
struct PovrInfo {
    StoreId id;
    uint64_t token = 0;
    uint64_t block = 0;
    uint64_t layer_count = 0;
    uint64_t row_bytes = 0;
    std::vector<uint8_t> rows;
};
bool store_read_povr(const std::string& path, const StoreId& id, PovrInfo& out, std::string& error);

struct GcOptions {
    uint64_t temp_grace_seconds = 3600;
    bool dry_run = false;
    std::function<int(const char*)> fault;  // tests: gc_unlink, gc_dir_fsync
};
struct GcResult {
    uint64_t files_deleted = 0;
    uint64_t bytes_reclaimed = 0;
    uint64_t manifests_deleted = 0;
    uint64_t temps_deleted = 0;
    bool skipped = false;            // a root parse failed; nothing was deleted
};
// Union of both valid head-slot manifest generations is the GC root set.  Deletes whole unreachable files only.
bool store_gc(const std::string& path, const StoreIdentity& identity, const GcOptions& options, GcResult& out,
              std::string& error);

// B4: remove one branch record from the manifest (never its payload).  The default branch is refused unless
// `new_default` names another non-pinned branch.  The previous head slot keeps the old branch/list as a GC root;
// store_gc sweeps its log after both slots drop it.  This is a metadata-only commit: no K/V byte is rewritten.
struct DropBranchOptions {
    StoreId new_default;          // required when dropping the default branch
    bool dry_run = false;
};
struct DropBranchResult {
    bool dropped = false;
    uint32_t branch_count = 0;
    StoreId default_branch;
    uint64_t inherited_log_bytes = 0;   // bytes that remain as GC roots in the previous head slot
};
bool store_drop_branch(const std::string& path, const StoreIdentity& identity, StoreId branch,
                       const DropBranchOptions& options, DropBranchResult& out, std::string& error,
                       StoreStatus* status = nullptr);

struct Usage {
    uint64_t physical_bytes = 0, reachable_bytes = 0, orphan_bytes = 0;
    uint64_t kv_bytes = 0, kv_base_bytes = 0, state_bytes = 0, meta_bytes = 0, temp_bytes = 0;
    uint64_t foreign_bytes = 0;       // counted but not listable/evictable (set by the spill layer)
    uint64_t segments = 0, states = 0, manifests = 0;
    uint32_t manifest_version = 0;
    uint32_t branch_count = 0;
};
bool store_usage(const std::string& path, const StoreIdentity& identity, Usage& out, std::string& error);

}  // namespace strata::core::delta
