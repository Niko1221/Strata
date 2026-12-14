#pragma once
// Gate B B2: a v2-aware spill manager beside the v1 ConversationSpill.
//
// One spill entry owns one store (`conv-<serial>.strata-v2/`) plus an SPM3 sidecar.  The manager adopts v1
// `.session` entries, own v2 stores and valid-foreign v2 stores; keeps an explicit epoch/tombstone; never
// evicts foreign stores; quarantines corrupt stores instead of deleting them; and takes/puts through the v1
// delta store API (plan-owned fds, .wlock writer intent, branch/TRUNC/POVR).
//
// CPU-only, no CUDA calls.  B2 test scope: the class is header-only and is exercised by
// conversation_spill_v2_test.cpp with synthetic SavedConversation images.
#include "strata/core/conversation_delta.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace strata::core {

// The opt-in switch's meaning, shared with the engine and testable without a model: unset/empty/"0..." is off.
inline bool spill_v2_env_enabled(const char* value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

// B3 placement guard: the v2 spill root must be an isolated directory, never the production v1 spill root (or
// anything below it) and, unless a test explicitly shares it, never the v1 root itself.  Pure path arithmetic so
// the engine's start-up decision is testable without a model.
inline bool spill_v2_root_isolated(const std::filesystem::path& root, const std::filesystem::path& v1_root,
                                   bool allow_shared, std::string& why) {
    why.clear();
    if (root.empty()) {
        why = "no isolated v2 root (STRATA_SESSION_V2_SPILL_ROOT or --conversation-spill-dir)";
        return false;
    }
    std::error_code e1, e2;
    auto canon = [](const std::filesystem::path& p, std::error_code& ec) {
        const auto c = std::filesystem::weakly_canonical(p, ec);
        return ec ? p.lexically_normal() : c;
    };
    const auto r = canon(root, e1);
    auto under = [](const std::filesystem::path& a, const std::filesystem::path& b) {
        auto ai = a.begin();
        for (auto bi = b.begin(); bi != b.end(); ++bi, ++ai)
            if (ai == a.end() || *ai != *bi) return false;
        return true;
    };
    if (!v1_root.empty()) {
        const auto v1 = canon(v1_root, e2);
        const bool equal = r == v1;
        if (under(r, v1) && !equal) {
            why = "the v2 spill root is inside the v1 spill root";
            return false;
        }
        if (equal && !allow_shared) {
            why = "the v2 spill root equals the v1 root (set STRATA_SESSION_V2_SPILL_SHARED_ROOT=1 only in tests)";
            return false;
        }
    }
    return true;
}

class ConversationSpillV2 {
public:
    enum class Kind { v1, v2 };
    struct BranchView {
        delta::StoreId id;
        uint64_t head_tokens = 0;
        uint64_t kv_chain_id = 0;
        uint64_t head_commit_id = 0;
        uint32_t flags = 0;
        bool head_demoted = false;
        uint64_t anchor_tokens = 0;
        std::vector<delta::CheckpointInfo> checkpoints;
        std::vector<int32_t> live_ids;                  // cached branch head prefix for best
        std::vector<ConversationImageKey> live_imgs;
    };
    struct Entry {
        uint64_t serial = 0;
        uint64_t epoch = 0;
        uint64_t used = 0;
        uint64_t bytes = 0;
        uint64_t log_bytes = 0;
        Kind kind = Kind::v2;
        std::filesystem::path file;       // v1 session file, or the v2 user path (store_directory(file)=store)
        std::filesystem::path store;
        std::filesystem::path sidecar;
        delta::StoreId store_id;
        uint64_t head_tokens = 0;
        delta::StoreId default_branch;
        bool head_demoted = false;
        uint64_t anchor_tokens = 0;
        delta::StoreId anchor_state_id;
        bool cvec = true;
        uint64_t loop_key = 0;
        std::vector<int32_t> live_ids;
        std::vector<ConversationImageKey> live_imgs;
        std::vector<delta::CheckpointInfo> checkpoints;
        std::vector<std::vector<int32_t>> v1_checkpoint_ids;
        std::vector<std::vector<ConversationImageKey>> v1_checkpoint_imgs;
        std::vector<BranchView> branches;
        delta::StoreProvenance provenance;
        delta::StoreIdentity identity;   // runtime-only owner identity for drop/GC
        bool v1_identity = false;
    };
    struct ForeignStore {
        std::filesystem::path path;
        uint64_t bytes = 0;
        std::string reason;
        delta::StoreId store_id;
    };
    struct Match {
        uint64_t serial = 0;
        uint64_t epoch = 0;
        uint64_t tokens = 0;
        bool live = false;
        delta::StoreId branch;
        delta::ChainPoint chain_point;
    };
    struct PutResult {
        uint64_t serial = 0, epoch = 0, head_tokens = 0, bytes = 0;
        delta::StoreId store_id;
        delta::StoreId branch;
        uint64_t commit_id = 0, kv_chain_id = 0;
        std::vector<delta::ChainPoint> chain;
        // What the call actually wrote (0 for equal/richer no-ops); the park gate and the write-cost
        // measurement use the delta, never the physical store size.
        delta::AppendKind kind = delta::AppendKind::noop;
        uint64_t kv_bytes = 0, state_bytes = 0, metadata_bytes = 0, prefix_bytes_checked = 0;
        delta::StoreId povr_id;
        bool povr_written = false;
        uint32_t branch_count = 0;
        bool wrote() const { return kv_bytes + state_bytes + metadata_bytes > 0; }
    };
    struct Budget {
        uint64_t cap = 0, used = 0, reserved = 0, foreign = 0;
        bool reserve(uint64_t n) {
            if (n > cap || used + reserved + foreign > cap - n) return false;
            reserved += n;
            return true;
        }
        void finish(uint64_t reserved_n, uint64_t written) {
            reserved -= reserved_n < reserved ? reserved_n : reserved;
            used += written;
        }
        bool over() const { return used + reserved + foreign > cap; }
        void drop(uint64_t n) { used -= n < used ? n : used; }
    };

    ConversationSpillV2() = default;
    ConversationSpillV2(const ConversationSpillV2&) = delete;
    ConversationSpillV2& operator=(const ConversationSpillV2&) = delete;

    bool open(const std::filesystem::path& root, uint64_t cap, const delta::StoreIdentity& identity,
              std::string& error, size_t* cleaned = nullptr, size_t* adopted = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        foreign_.clear();
        epochs_.clear();
        pinned_.clear();
        next_serial_ = 1;
        tick_ = 0;
        budget_ = Budget{cap, 0, 0, 0};
        if (adopted) *adopted = 0;
        const uint64_t model = identity.files.model;
        if (!ns_.open(root, error, cleaned, &model)) return false;
        if (!ns_.persistent()) return true;
        const size_t n = adopt_locked(identity, error);
        if (adopted) *adopted = n;
        return true;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return ns_.is_open(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    size_t foreign_size() const { std::lock_guard<std::mutex> lk(mu_); return foreign_.size(); }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    uint64_t foreign_bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.foreign; }
    Budget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }
    // The engine's live_store may lag one background write behind the store head (the writer refreshed the
    // store from the same live conversation while the serve thread kept the older bound).  When the live K/V
    // is unchanged through the current head, the entry's own provenance replaces the older bound; otherwise
    // the caller keeps the old proof and store_append refuses the branch/rewind (B4).  Pure, testable.
    static bool upgrade_provenance(const delta::StoreProvenance& old, const Entry& e,
                                   delta::StoreProvenance& out) {
        if (e.kind != Kind::v2 || e.head_demoted) return false;
        if (old.store_id.zero() || !(old.store_id == e.store_id)) return false;
        if (e.head_tokens <= old.head_tokens) return false;
        if (old.first_dirty < e.head_tokens || !e.provenance.proves_prefix()) return false;
        if (e.provenance.head_tokens != e.head_tokens) return false;
        out = e.provenance;
        out.first_dirty = old.first_dirty;
        return true;
    }
    // The v2 park gate's write estimate: the delta's K/V pages plus the one head state a normal append emits.
    // (The append itself reports the exact kv/state/metadata bytes in PutResult.)
    static uint64_t estimate_delta_bytes(const SavedConversation& img, uint64_t delta_tokens) {
        const uint64_t M = img.live.ids.size();
        return (delta_tokens * image_kv_bytes(img)) / (M ? M : 1) + state_bytes(img.live);
    }
    // C2: the same estimate for a streamed capture, whose K/V bytes live in the sources rather than image.kv.
    static uint64_t source_kv_bytes(const std::vector<SessionKvSource>& sources) {
        uint64_t n = 0;
        for (const auto& s : sources)
            for (size_t i = 0; i < s.sizes.size(); ++i) n += s.sizes[i];
        return n;
    }
    static uint64_t estimate_delta_bytes(const std::vector<SessionKvSource>& sources, uint64_t live_tokens,
                                         const ConversationCheckpoint& live, uint64_t delta_tokens) {
        return (delta_tokens * source_kv_bytes(sources)) / (live_tokens ? live_tokens : 1) + state_bytes(live);
    }
    /// C2 P1 pure decisions shared with generate and its CPU regression tests.  Only a candidate that actually
    /// wins (more tokens than the RAM/slot/live prefix) may be pinned; a pin left on an unchosen entry would make
    /// the outgoing park's budget eviction fail and turn a soft skip into an ERR.
    static bool serial_pin_selected(bool serial_park, uint64_t serial, int64_t tokens, int64_t best_other) {
        return serial_park && serial != 0 && tokens > best_other;
    }
    /// A serial-park capture failure is not fatal: the deferred take is dropped and the prompt is read again.
    /// (Non-serial parks keep their historical ERR.)
    static bool serial_park_failure_fatal(bool serial_park) { return !serial_park; }
    /// A v1 take fills no RestorePlan; its restored prefix is the image's live token count.  The same fallback
    /// covers any take that returns an image without a plan.
    static uint64_t serial_take_tokens(const delta::RestorePlan& plan, const SavedConversation& image) {
        return plan.restore_tokens ? plan.restore_tokens : (uint64_t) image.live.ids.size();
    }
    static bool serial_take_live(const delta::RestorePlan& plan, bool v1_live) {
        return plan.restore_tokens ? plan.exact_state : v1_live;
    }
    static delta::StoreId serial_take_branch(const delta::RestorePlan& plan, const delta::StoreId& v1_branch) {
        return plan.restore_tokens ? plan.branch : delta::StoreId{};
    }
    // B0.8: a v2 restore establishes the live_store/trust for the incoming conversation's own store.  It
    // must be the default branch's full head (the exact head the store advertises), not a checkpoint below it
    // and not another branch; a prefix-only checkpoint restore is a restore candidate but not an append
    // authority.  Pure so the A/B switch tests can drive the same decision as the engine.
    // B5 96k fix: the park image may have no retained K/V left (the restore's reuse was consumed by the
    // prompt read).  A trusted live_store still names this conversation's store and its head is an
    // immutable prefix, so attach it; with no reuse preserve first_dirty=head.  If a partial reuse exists,
    // lower first_dirty to its unchanged extent so store_append exact-checks/refuses rather than trusting
    // a rewritten prefix.
    static bool attach_live_store(const delta::StoreProvenance& live, bool trusted, uint64_t live_tokens,
                                  bool reuse_present, int64_t unchanged_tokens, delta::StoreProvenance& out,
                                  bool* authority = nullptr) {
        out = {};
        if (authority) *authority = false;
        if (live.store_id.zero() || live.head_tokens == 0 || live.head_kv_chain_id == 0) return false;
        if (live.head_tokens > live_tokens) return false;
        out = live;
        if (!trusted) {
            // A restore below the store head: attach the store so the park can recognize and skip the
            // replay, but it carries no append authority.
            out.first_dirty = 0;
            return true;
        }
        if (reuse_present)
            out.first_dirty = std::min<uint64_t>(out.first_dirty,
                                                 (uint64_t) std::max<int64_t>(unchanged_tokens, 0));
        if (authority) *authority = true;
        return true;
    }
    static bool incoming_trusts_store(const SavedConversation& image, const Entry& e,
                                      const delta::StoreId& restored_branch = {},
                                      uint64_t restored_live_tokens = UINT64_MAX) {
        if (e.kind != Kind::v2) return false;
        if (image.store.store_id.zero() || image.store.head_tokens == 0 || image.store.head_kv_chain_id == 0)
            return false;
        if (!(image.store.store_id == e.store_id)) return false;
        if (!restored_branch.zero() && !(restored_branch == e.default_branch)) return false;
        if (image.store.head_tokens != e.head_tokens) return false;
        if (image.store.head_kv_chain_id != e.provenance.head_kv_chain_id) return false;
        // The engine moves incoming->live.ids/imgs into the live session before this check; pass the
        // pre-move count (B5 move-order bug).  The default keeps the pure helper usable with an intact image.
        const uint64_t live_tokens = restored_live_tokens == UINT64_MAX ? image.live.ids.size()
                                                                       : restored_live_tokens;
        return live_tokens >= e.head_tokens;
    }
    // B4 engine gate (pure, testable without a model): decide whether an image may branch/rewind against an
    // entry.  A branch needs `live_source` (the main session, not a stale evicted copy), an exact state at the
    // fork, and a prefix proof (chain[D] or the explicit page check).  D=0 is a base, never a branch.
    struct BranchDecision {
        bool branch = false;
        bool blocked = false;   // exact state missing: refuse and keep the store
        bool base = false;      // no shared prefix: a new base is allowed if the image is not shorter
        uint64_t fork_at = 0;
        bool rewind = false;
        bool exact_check = false;
    };
    static BranchDecision branch_decision(const SavedConversation& img, const Entry& e, bool live_source) {
        BranchDecision out;
        if (!live_source || e.kind != Kind::v2) return out;
        const uint64_t M = img.live.ids.size();
        const uint64_t N = e.head_tokens;
        if (M == 0 || N == 0) return out;
        const bool provenance_matches = !img.store.store_id.zero() && img.store.store_id == e.store_id;
        const uint64_t restored_at = provenance_matches ? img.store.head_tokens : 0;
        uint64_t token_d = 0;
        const uint64_t n = std::min<uint64_t>(M, N);
        while (token_d < n && e.live_ids.size() > token_d && img.live.ids[token_d] == e.live_ids[token_d])
            ++token_d;
        uint64_t image_d = token_d;
        const size_t mi = std::min<size_t>(e.live_imgs.size(), img.live.imgs.size());
        for (size_t i = 0; i < mi; ++i) {
            if (!(e.live_imgs[i] == img.live.imgs[i])) {
                image_d = std::min<uint64_t>(image_d, (uint64_t) std::max<int64_t>(0, e.live_imgs[i].start));
                break;
            }
        }
        if (e.live_imgs.size() > img.live.imgs.size()) {
            for (size_t i = img.live.imgs.size(); i < e.live_imgs.size(); ++i)
                if ((uint64_t) std::max<int64_t>(0, e.live_imgs[i].start) < image_d)
                    image_d = (uint64_t) std::max<int64_t>(0, e.live_imgs[i].start);
        }
        const bool token_prefix = N <= M && e.live_ids.size() >= N;
        const bool store_prefix = token_prefix && token_d == N && image_d == N;
        const bool image_prefix = M < N && e.live_ids.size() >= M && token_d == M && image_d == M;
        uint64_t D = 0;
        if (restored_at > 0 && restored_at < N && M >= restored_at) {
            // A live restored at an older checkpoint ends its K/V there; branch at that target.
            D = restored_at;
        } else if (image_prefix) {
            if (!provenance_matches || restored_at != M) return out;   // richer copy, not a rewind
            D = M;
        } else if (store_prefix) {
            return out;   // normal append
        } else {
            D = image_d;
        }
        if (D == 0) {
            out.base = true;
            return out;
        }
        bool image_state = false;
        for (const auto& c : img.checkpoints)
            if (c.ids.size() == D && !c.gdn.empty()) { image_state = true; break; }
        bool store_state = false;
        for (const auto& c : e.checkpoints)
            if (c.tokens == D && c.has_state) { store_state = true; break; }
        if (!image_state && !store_state) {
            out.blocked = true;
            return out;
        }
        const bool chain = provenance_matches && img.store.proves_branch_at(D) &&
                           img.store.first_dirty >= D;
        out.branch = true;
        out.fork_at = D;
        out.rewind = M <= D;
        out.exact_check = !chain;
        return out;
    }
    // A branch/rewind writes the suffix pages, the copied parent log entries (upper bound: one 192 B entry
    // per page in the prefix), the TRUNC entry and, for an unaligned metadata-only rewind, a POVR.
    static uint64_t estimate_branch_bytes(const SavedConversation& img, uint64_t fork_at) {
        const uint64_t M = img.live.ids.size();
        const uint64_t page = img.kv.empty() ? 4 : (uint64_t) std::max<int64_t>(img.kv[0].page_size, 1);
        const uint64_t pages_d = (fork_at + page - 1) / page;
        const uint64_t delta = M > fork_at ? M - fork_at : 0;
        const uint64_t suffix = delta ? estimate_delta_bytes(img, delta) : 0;
        const uint64_t povr = (M == fork_at && fork_at % page != 0) ? state_bytes(img.live) : 0;
        return suffix + pages_d * 192 + 192 + povr + (64u << 10);
    }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::optional<Entry> find_store(const delta::StoreId& store_id) const {
        if (store_id.zero()) return std::nullopt;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_)
            if (e.kind == Kind::v2 && e.store_id == store_id) return e;
        return std::nullopt;
    }
    std::optional<ForeignStore> foreign(size_t i) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (i >= foreign_.size()) return std::nullopt;
        return foreign_[i];
    }
    uint64_t epoch_of(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = epochs_.find(serial);
        return it == epochs_.end() ? 0 : it->second;
    }
    /// C2 serial park: keep `serial` through a concurrent put/eviction.  The LRU victim scan skips every pinned
    /// entry; if the cap cannot be met without one, the put is refused (the store keeps its old head) instead of
    /// evicting the conversation the restore is about to read.  Always paired with unpin_serial (RAII at the call
    /// site); pinning a serial that is not present is a no-op.
    void pin_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        if (index_locked(serial) != SIZE_MAX) pinned_.insert(serial);
    }
    void unpin_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        pinned_.erase(serial);
    }
    bool is_pinned(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        return pinned_.count(serial) != 0;
    }

    /// Recursive inode-deduped physical bytes of recognized artifacts under `<root>/fp-<fingerprint>`.  This
    /// static form cannot split own/foreign; use disk_bytes_split when an identity is available.
    static uint64_t disk_bytes(const std::filesystem::path& root, uint64_t fingerprint, uint64_t* foreign = nullptr) {
        if (foreign) *foreign = 0;
        const std::filesystem::path d = root / spill_detail::persist_name(fingerprint);
        std::set<std::pair<uint64_t, uint64_t>> seen;
        uint64_t total = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_symlink(ec)) continue;
            const std::string n = it->path().filename().string();
            if (it->is_regular_file(ec)) {
                if (!is_v1_artifact(n)) continue;
                add_inode(it->path(), seen, total);
            } else if (it->is_directory(ec) && is_v2_dir_name(n)) {
                walk_store(it->path(), seen, total);
            }
        }
        return total;
    }
    /// Split recognized bytes into own (v1 + own v2) and valid-foreign v2.  A corrupt store is counted as foreign
    /// headroom and is never silently deleted by the caller.
    static uint64_t disk_bytes_split(const std::filesystem::path& root, const delta::StoreIdentity& identity,
                                     uint64_t fingerprint, uint64_t& own, uint64_t& foreign) {
        own = foreign = 0;
        const std::filesystem::path d = root / spill_detail::persist_name(identity.files.model);
        std::set<std::pair<uint64_t, uint64_t>> seen;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_symlink(ec)) continue;
            const std::string n = it->path().filename().string();
            uint64_t bytes = 0;
            if (it->is_regular_file(ec)) {
                if (n.find(".meta") != std::string::npos && file_magic(it->path()) == "SPM3") continue;
                if (!is_v1_artifact(n)) continue;
                add_inode(it->path(), seen, bytes);
                own += bytes;
                continue;
            }
            if (!it->is_directory(ec) || !is_v2_dir_name(n)) continue;
            walk_store(it->path(), seen, bytes);
            const std::string serial = v2_serial_name(n);
            bytes += file_size(d / (serial + ".meta"));
            delta::StoreProbe probe;
            std::string e;
            delta::store_probe(d / serial, probe, e);
            if (!probe.exists || probe.corrupt) { foreign += bytes; continue; }
            delta::OpenResult o;
            delta::StoreStatus st;
            if (delta::store_open(d / serial, identity, false, {}, o, e, &st) && o.exists) own += bytes;
            else foreign += bytes;
        }
        return own + foreign;
    }

    /// Park an image.  `provenance` is the restore/reuse proof; without it an append/branch uses an explicit
    /// exact-prefix check (when prefix_fallback).  B0.7 automatic park passes prefix_fallback=false and
    /// use_image_store=false: only an explicit StoreProvenance naming an existing store may append/branch;
    /// otherwise a new base is allocated, never a prefix-only candidate.  A v1 entry is never promoted by a
    /// full rewrite; a new v2 base is written beside it and the v1 pair is dropped only when the v2 head covers
    /// its live ids.
    bool put(const SavedConversation& image, const delta::StoreIdentity& identity,
             const delta::StoreProvenance* provenance, std::string& error,
             const delta::AppendOptions& options = {}, delta::StatePolicy policy = delta::StatePolicy::exact,
             PutResult* result_out = nullptr, bool allow_branch = true, bool prefix_fallback = true,
             bool use_image_store = true) {
        error.clear();
        std::vector<SessionKvSource> sources;
        if (!delta::store_image_sources(image, sources, error)) return false;
        return put_impl(image, sources, identity, provenance, error, options, policy, result_out, allow_branch,
                        prefix_fallback, use_image_store);
    }

    /// C2 capture: `meta` carries the live ids/images, running state and checkpoints, but no K/V; `sources`
    /// supplies the same bytes as store_image_sources would, read straight from the live device/pinned pools.
    /// The append, head commit and delta accounting are put()'s; only the source of the K/V differs.
    bool put_streamed(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                      const delta::StoreIdentity& identity, const delta::StoreProvenance* provenance,
                      std::string& error, const delta::AppendOptions& options = {},
                      delta::StatePolicy policy = delta::StatePolicy::exact, PutResult* result_out = nullptr,
                      bool allow_branch = true, bool prefix_fallback = true, bool use_image_store = true) {
        error.clear();
        if (sources.empty()) { error = "streamed capture has no K/V sources"; return false; }
        if (!meta.kv.empty()) { error = "streamed capture meta carries a host K/V image"; return false; }
        return put_impl(meta, sources, identity, provenance, error, options, policy, result_out, allow_branch,
                        prefix_fallback, use_image_store);
    }

    bool put_impl(const SavedConversation& image, const std::vector<SessionKvSource>& sources,
                  const delta::StoreIdentity& identity,
                  const delta::StoreProvenance* provenance, std::string& error,
                  const delta::AppendOptions& options, delta::StatePolicy policy,
                  PutResult* result_out, bool allow_branch, bool prefix_fallback, bool use_image_store) {
        error.clear();
        if (image.live.ids.empty()) { error = "empty conversation"; return false; }
#ifdef STRATA_WITH_LOOP
        const bool loop_mismatch = identity.loop_key != image.loop_key;
#else
        const bool loop_mismatch = false;
#endif
        if (identity.cvec != image.cvec || loop_mismatch) {
            error = "identity cvec/loop mismatch (new store/base required, never a merge)";
            return false;
        }
        if (provenance == nullptr && use_image_store && !image.store.store_id.zero() &&
            image.store.head_tokens > 0 && image.store.head_kv_chain_id != 0)
            provenance = &image.store;
        const uint64_t M = image.live.ids.size();
        const uint64_t image_bytes = source_kv_bytes(sources);

        uint64_t candidate_serial = 0;
        uint64_t candidate_epoch = 0;
        uint64_t put_generation = 0;
        bool put_clearing = false;
        delta::StoreId candidate_store;
        delta::StoreId candidate_branch;
        uint64_t candidate_head = 0;
        bool candidate_v2 = false;
        uint64_t candidate_log_bytes = 0;
        std::filesystem::path candidate_path;
        std::vector<int32_t> candidate_ids;
        Entry candidate_entry;
        bool reservation_held = true;
        std::vector<Entry> evicted;
        uint64_t need = image_bytes + 2 * state_bytes(image.live) + (64u << 10);
        {
            std::lock_guard<std::mutex> lk(mu_);
            put_generation = global_epoch_;
            put_clearing = clearing_;
            if (put_clearing) { error = "spill is being cleared"; return false; }
            size_t best = SIZE_MAX;
            uint64_t best_tokens = 0;
            const bool provenance_store = provenance != nullptr && !provenance->store_id.zero();
            if (provenance_store) {
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (entries_[i].kind == Kind::v2 && entries_[i].store_id == provenance->store_id) best = i;
                }
            }
            if (best == SIZE_MAX && prefix_fallback && !provenance_store) {
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (entries_[i].cvec != identity.cvec || entries_[i].loop_key != identity.loop_key) continue;
                    const uint64_t t = entry_prefix(entries_[i], image);
                    if (t > best_tokens) { best_tokens = t; best = i; }
                }
            }
            if (best != SIZE_MAX &&
                (entries_[best].cvec != identity.cvec || entries_[best].loop_key != identity.loop_key)) {
                error = "identity cvec/loop mismatch (another mode's store; never a merge)";
                return false;
            }
            if (best != SIZE_MAX) {
                Entry& e = entries_[best];
                candidate_entry = e;
                candidate_serial = e.serial;
                candidate_epoch = e.epoch;
                candidate_store = e.store_id;
                candidate_branch = e.default_branch;
                candidate_head = e.head_tokens;
                candidate_v2 = e.kind == Kind::v2;
                candidate_log_bytes = e.log_bytes;
                candidate_path = e.file;
                candidate_ids = e.live_ids;
            }
            if (candidate_v2) {
                // Preview the classification only to size the reservation; store_append reclassifies from
                // the authoritative head.  A branch/rewind reserves the suffix pages plus the copied
                // parent log, TRUNC/POVR and states, not the full prefix.
                const bool store_prefix = candidate_ids.size() <= M &&
                                          std::equal(candidate_ids.begin(), candidate_ids.end(), image.live.ids.begin());
                bool image_prefix = M < candidate_ids.size() &&
                                    std::equal(image.live.ids.begin(), image.live.ids.end(), candidate_ids.begin());
                uint64_t D = 0;
                if (!store_prefix) {
                    const size_t n = std::min<size_t>(M, candidate_ids.size());
                    while (D < n && image.live.ids[D] == candidate_ids[D]) ++D;
                }
                if (image_prefix) D = M;
                if (provenance && provenance->proves_prefix() && provenance->head_tokens < candidate_head)
                    D = provenance->head_tokens;
                const bool branch = allow_branch && candidate_v2 &&
                                    (image_prefix || !store_prefix ||
                                     (provenance && provenance->proves_prefix() && provenance->head_tokens < candidate_head));
                if (branch && D > 0) {
                    const uint64_t page = sources.empty() || sources[0].page_size <= 0
                                              ? 4 : (uint64_t) sources[0].page_size;
                    const uint64_t pages_d = (D + page - 1) / page;
                    const uint64_t delta = M > D ? M - D : 0;
                    uint64_t branch_extra = pages_d * 192 + 192 + (64u << 10);
                    if (M == D && D % page != 0) branch_extra += state_bytes(image.live);  // POVR
                    need = (delta * image_bytes) / (M ? M : 1) + 2 * state_bytes(image.live) +
                           candidate_log_bytes + branch_extra;
                } else {
                    const uint64_t delta = M > candidate_head ? M - candidate_head : 0;
                    need = (delta * image_bytes) / (M ? M : 1) + 2 * state_bytes(image.live) +
                           candidate_log_bytes + (64u << 10);
                }
            }
            reserve_locked(need, candidate_serial, error, &evicted);
        }
        const bool reserve_failed = !error.empty();
        remove_entries(evicted);
        evicted.clear();
        if (reserve_failed) return false;

        delta::AppendResult ar;
        delta::StoreStatus st;
        uint64_t serial = candidate_serial;
        bool base = false;
        if (candidate_v2) {
            delta::AppendInput in;
            in.meta = &image;
            in.kv = &sources;
            in.live_tokens = M;
            in.store_id = candidate_store;
            in.include_state = policy != delta::StatePolicy::kv_only;
            in.state_policy = policy;
            uint64_t D = 0;
            const bool store_prefix = candidate_ids.size() <= M &&
                                      std::equal(candidate_ids.begin(), candidate_ids.end(), image.live.ids.begin());
            bool image_prefix = false;
            if (M < candidate_ids.size() && std::equal(image.live.ids.begin(), image.live.ids.end(), candidate_ids.begin())) {
                image_prefix = true;
                if (allow_branch) D = M;
            } else if (!store_prefix) {
                const size_t n = std::min<size_t>(M, candidate_ids.size());
                while (D < n && image.live.ids[D] == candidate_ids[D]) ++D;
            }
            if (image_prefix && !allow_branch) {
                std::lock_guard<std::mutex> lk(mu_);
                budget_.finish(need, 0);
                reservation_held = false;
                if (result_out) {
                    const Entry& keep = candidate_entry;
                    *result_out = PutResult{};
                    result_out->serial = keep.serial;
                    result_out->epoch = keep.epoch;
                    result_out->head_tokens = keep.head_demoted ? keep.anchor_tokens : keep.head_tokens;
                    result_out->bytes = keep.bytes;
                    result_out->store_id = keep.store_id;
                    result_out->branch = keep.default_branch;
                    result_out->commit_id = keep.provenance.base_image_id;
                    result_out->kv_chain_id = keep.provenance.head_kv_chain_id;
                    result_out->chain = keep.provenance.chain;
                    result_out->kind = delta::AppendKind::richer;
                }
                return true;   // richer store: keep the longer version
            }
            if (provenance && provenance->proves_prefix() && provenance->head_tokens < candidate_head) {
                D = provenance->head_tokens;
            }
            if (D == 0 && !store_prefix && M >= candidate_head) {
                // No usable prefix: a base is the only safe write.  Release the reservation and fall through.
                std::lock_guard<std::mutex> lk(mu_);
                budget_.finish(need, 0);
                reservation_held = false;
                candidate_v2 = false;
                base = true;
            }
            if (candidate_v2) {
                if (!store_prefix || (provenance && provenance->proves_prefix() && provenance->head_tokens < candidate_head)) {
                    if (!allow_branch) {
                        std::lock_guard<std::mutex> lk(mu_);
                        budget_.finish(need, 0);
                        error = "branch disabled (B3 is append/base only)";
                        return false;
                    }
                    in.allow_branch = true;
                    in.fork_at = D;
                    in.rewind = M <= D;
                    if (provenance && (provenance->store_id.zero() || provenance->store_id == candidate_store)) {
                        in.provenance = *provenance;
                        in.unchanged_tokens = provenance->first_dirty;
                        in.base_image_id = provenance->base_image_id;
                        in.kv_chain_id = provenance->head_kv_chain_id;
                        for (const auto& p : provenance->chain)
                            if (p.tokens == D) in.fork_kv_chain_id = p.kv_chain_id;
                    }
                    // Exact state at D is enforced by store_append; a missing chain[D] falls back to the
                    // explicit page check (the engine only enables this path after its own state/proof gate).
                    if (!in.fork_kv_chain_id ||
                        (provenance && provenance->proves_prefix() && provenance->first_dirty < D))
                        in.exact_prefix_check = true;
                } else {
                    in.allow_branch = false;
                    if (provenance) {
                        in.provenance = *provenance;
                        in.unchanged_tokens = provenance->first_dirty;
                        in.kv_chain_id = provenance->head_kv_chain_id;
                        in.base_image_id = provenance->base_image_id;
                        // A provenance that cannot prove the whole store head (first_dirty < N, or a
                        // different head) still allows the append after an explicit page check.  An
                        // append that cannot prove the prefix is refused below; it never falls back to
                        // rewriting the prefix as a base.
                        if (provenance->head_tokens != candidate_head ||
                            provenance->first_dirty < candidate_head)
                            in.exact_prefix_check = true;
                    } else {
                        in.exact_prefix_check = true;
                    }
                }
            }
            if (!delta::store_append(candidate_path, identity, in, options, ar, error, &st)) {
                std::lock_guard<std::mutex> lk(mu_);
                budget_.finish(need, 0);
                return false;
            }
        } else {
            base = true;
            need = image_bytes + 2 * state_bytes(image.live) + (64u << 10);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!reservation_held) reserve_locked(need, 0, error, &evicted);
                if (error.empty()) {
                    reservation_held = true;
                    serial = next_serial_++;
                    while (index_locked(serial) != SIZE_MAX || std::filesystem::exists(store_path(serial)) ||
                           std::filesystem::exists(sidecar_path(serial)))
                        serial = next_serial_++;
                }
            }
            const bool base_reserve_failed = !error.empty();
            remove_entries(evicted);
            evicted.clear();
            if (base_reserve_failed) return false;
            const std::filesystem::path path = dir() / ("conv-" + std::to_string(serial));
            delta::AppendInput in;
            in.meta = &image;
            in.kv = &sources;
            in.live_tokens = M;
            in.include_state = policy != delta::StatePolicy::kv_only;
            in.state_policy = policy;
            if (!delta::store_append(path, identity, in, options, ar, error, &st)) {
                std::lock_guard<std::mutex> lk(mu_);
                budget_.finish(need, 0);
                return false;
            }
        }

        {
            bool discard = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                discard = clearing_ || global_epoch_ != put_generation || put_clearing;
                if (discard) budget_.finish(need, 0);
            }
            if (discard) {
                if (base) {
                    std::string derr;
                    (void) delta::store_remove_locked((dir() / ("conv-" + std::to_string(serial))), true, derr, nullptr);
                }
                error = "spill cleared while the payload was in flight";
                return false;
            }
        }
        Entry e;
        e.serial = serial;
        e.kind = Kind::v2;
        e.file = dir() / ("conv-" + std::to_string(serial));
        e.store = std::filesystem::path(delta::store_directory(e.file.string()));
        e.sidecar = std::filesystem::path(e.file.string() + ".meta");
        e.store_id = ar.store_id;
        e.identity = identity;
        e.head_tokens = ar.head_tokens ? ar.head_tokens : M;
        e.default_branch = ar.branch;
        e.head_demoted = ar.head_demoted;
        e.anchor_tokens = ar.anchor_tokens;
        e.anchor_state_id = ar.anchor_state_id;
        e.live_ids = image.live.ids;
        e.live_imgs = image.live.imgs;
        e.cvec = identity.cvec;
        e.loop_key = identity.loop_key;
        e.provenance.store_id = ar.store_id;
        e.provenance.base_image_id = ar.commit_id;
        e.provenance.head_tokens = e.head_tokens;
        e.provenance.head_kv_chain_id = ar.kv_chain_id;
        e.provenance.first_dirty = e.head_tokens;
        delta::OpenResult opened;
        delta::StoreStatus ost;
        if (delta::store_open(e.file, identity, false, {}, opened, error, &ost)) {
            e.live_ids = opened.head_ids;
            e.live_imgs = opened.head_images;
            e.cvec = opened.cvec;
            e.loop_key = opened.loop_key;
            e.head_tokens = opened.committed_tokens;
            e.checkpoints = opened.checkpoints;
            e.log_bytes = opened.branches.empty() ? 0 : opened.branches[opened.default_branch_index].log_bytes;
            e.branches.clear();
            for (const auto& b : opened.branches) {
                BranchView v;
                v.id = b.id; v.head_tokens = b.head_tokens; v.kv_chain_id = b.kv_chain_id;
                v.head_commit_id = b.head_commit_id; v.flags = b.flags;
                v.head_demoted = b.head_demoted; v.anchor_tokens = b.anchor_tokens;
                v.checkpoints = b.checkpoints;
                if (b.id == opened.branch) {
                    v.live_ids = image.live.ids;
                    v.live_imgs = image.live.imgs;
                } else {
                    for (const auto& old : candidate_entry.branches) {
                        if (old.id == b.id) { v.live_ids = old.live_ids; v.live_imgs = old.live_imgs; break; }
                    }
                }
                e.branches.push_back(std::move(v));
            }
            e.provenance.chain.clear();
            for (const auto& c : e.checkpoints)
                if (c.has_state && c.tokens <= e.head_tokens)
                    e.provenance.chain.push_back({c.tokens, c.kv_chain_id, c.token_chain_hash});
            if (e.head_demoted) {
                e.provenance.head_tokens = e.anchor_tokens;
                e.provenance.head_kv_chain_id = 0;
                for (const auto& p : e.provenance.chain)
                    if (p.tokens == e.anchor_tokens) e.provenance.head_kv_chain_id = p.kv_chain_id;
                e.provenance.first_dirty = e.anchor_tokens;
            }
        }
        delta::Usage usage;
        std::string ue;
        uint64_t physical = 0;
        if (delta::store_usage(e.file, identity, usage, ue)) physical = usage.physical_bytes;
        else physical = recursive_bytes(e.file);
        e.bytes = physical + file_size(e.sidecar);
        e.used = 0;

        bool discard_publish = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (clearing_ || global_epoch_ != put_generation || put_clearing) {
                budget_.finish(need, 0);
                discard_publish = true;
            } else if (!base) {
                const size_t i = index_locked(serial);
                if (i == SIZE_MAX || entries_[i].epoch != candidate_epoch ||
                    !(entries_[i].store_id == candidate_store)) {
                    budget_.finish(need, 0);
                    discard_publish = true;
                    error = "entry dropped/replaced while the payload was in flight";
                } else {
                    budget_.drop(entries_[i].bytes);
                    e.epoch = entries_[i].epoch;
                    e.used = ++tick_;
                    entries_[i] = e;
                }
            } else {
                e.epoch = epochs_[serial];
                e.used = ++tick_;
                entries_.push_back(e);
            }
            if (!discard_publish) {
                budget_.finish(need, e.bytes);
                evict_locked(serial, &evicted);
            }
        }
        remove_entries(evicted);
        evicted.clear();
        if (discard_publish) {
            if (base) {
                std::string derr;
                (void) delta::store_remove_locked((dir() / ("conv-" + std::to_string(serial))), true, derr, nullptr);
            }
            if (error.empty()) error = "spill cleared while the payload was in flight";
            return false;
        }
        write_sidecar(e, error);
        // A v2 base can supersede a v1 pair only when it covers the v1 live ids.
        if (base) drop_covered_v1(e);
        if (result_out) {
            *result_out = PutResult{};
            result_out->serial = e.serial;
            result_out->epoch = e.epoch;
            result_out->head_tokens = e.head_tokens;
            result_out->bytes = e.bytes;
            result_out->store_id = e.store_id;
            result_out->branch = ar.branch;
            result_out->commit_id = ar.commit_id;
            result_out->kv_chain_id = ar.kv_chain_id;
            result_out->chain = e.provenance.chain;
            result_out->kind = ar.kind;
            result_out->kv_bytes = ar.kv_bytes;
            result_out->state_bytes = ar.state_bytes;
            result_out->metadata_bytes = ar.metadata_bytes;
            result_out->prefix_bytes_checked = ar.prefix_bytes_checked;
            result_out->povr_id = ar.povr_id;
            result_out->povr_written = ar.povr_written;
            result_out->branch_count = e.branches.empty() ? ar.branch_count : (uint32_t) e.branches.size();
        }
        return true;
    }

    /// Plan a v2 serial without materializing it (the read-cost gate uses the planned prefix, not the whole store).
    bool plan_serial(uint64_t serial, const delta::StoreIdentity& identity, uint64_t target_tokens,
                     const SessionReadLimits& limits, delta::RestorePlan& plan, std::string& error,
                     delta::StoreStatus* status = nullptr, delta::StoreId branch = {}) const {
        error.clear();
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
            e = entries_[i];
        }
        if (e.kind == Kind::v1) return false;
        return delta::store_plan_restore(e.file, identity, target_tokens, limits, plan, error, status, branch);
    }

    /// C3: plan a streamed restore without materializing anything (CPU only: head, log, page map, state header).
    /// The plan's admit is the streaming one (state plus the read scratch), so a 13.5 GB target is not refused by
    /// the full-image RAM preflight.  A plan_stale is replanned once; only a structural corrupt is quarantined.
    bool take_serial_plan(uint64_t serial, const delta::StoreIdentity& identity, uint64_t target_tokens,
                          const SessionReadLimits& limits, delta::RestorePlan& plan, std::string& error,
                          delta::StoreStatus* status = nullptr, delta::StoreId branch = {},
                          uint64_t expect_epoch = 0) {
        error.clear();
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
            if (expect_epoch && entries_[i].epoch != expect_epoch) { error = "stale spill epoch"; return false; }
            e = entries_[i];
        }
        if (e.kind == Kind::v1) { error = "v1 entry has no streamed restore plan"; return false; }
        delta::StoreStatus st;
        bool ok = delta::store_plan_restore(e.file, identity, target_tokens, limits, plan, error, &st, branch, false, true);
        if (!ok && st.plan_stale) {
            st = delta::StoreStatus{};
            plan = {};
            error.clear();
            ok = delta::store_plan_restore(e.file, identity, target_tokens, limits, plan, error, &st, branch, false, true);
        }
        if (!ok) {
            if (st.corrupt) quarantine_and_remove(serial, "stream plan: corrupt store");
            if (status) *status = st;
            return false;
        }
        touch(serial);
        if (status) *status = st;
        return true;
    }

    /// C3: the state half of a streamed restore.  `plan` came from take_serial_plan (same entry); this adds the
    /// branch's lower state-backed checkpoints, each decoded into host state (~132 MB at 1M), and the live ids/images.
    /// No K/V page is read and no full image is built; the caller streams the plan's pages into the live pools.
    bool take_serial_streamed_meta(uint64_t serial, const delta::StoreIdentity& identity,
                                   const delta::RestorePlan& plan, const SessionReadLimits& limits,
                                   SavedConversation& meta, std::string& error,
                                   delta::StoreStatus* status = nullptr, delta::StoreId branch = {}) {
        error.clear();
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
            e = entries_[i];
        }
        if (e.kind == Kind::v1) { error = "v1 entry has no streamed restore plan"; return false; }
        SavedConversation out;
        out.geometry = plan.geometry;
        out.layer_lo = plan.layer_lo;
        out.layer_hi = plan.layer_hi;
        out.cvec = plan.cvec;
#ifdef STRATA_WITH_LOOP
        out.loop_key = plan.loop_key;
#endif
        out.live.ids = plan.ids;
        out.live.imgs = plan.images;
        for (const auto& cp : plan.checkpoints) {
            if (!cp.has_state || cp.tokens >= plan.restore_tokens) continue;
            delta::RestorePlan cplan;
            delta::StoreStatus cst;
            std::string ce;
            SavedConversation cimg;
            if (!delta::store_plan_restore(e.file, identity, cp.tokens, limits, cplan, ce, &cst, branch, false, true) ||
                !delta::store_restore_state(cplan, limits, cimg, nullptr, ce, &cst)) {
                // A missing/corrupt lower state is a per-checkpoint miss, not a store failure (as take_serial).
                if (cst.corrupt) { error = ce; return false; }
                continue;
            }
            out.checkpoints.push_back(std::move(cimg.live));
        }
        std::sort(out.checkpoints.begin(), out.checkpoints.end(),
                  [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) { return a.ids.size() < b.ids.size(); });
        out.store = {};
        out.store.store_id = plan.store_id;
        out.store.base_image_id = plan.base_image_id;
        out.store.head_tokens = plan.restore_tokens;
        out.store.head_kv_chain_id = plan.kv_chain_id;
        out.store.first_dirty = plan.restore_tokens;
        out.store.chain = plan.chain;
        meta = std::move(out);
        if (status) *status = delta::StoreStatus{};
        return true;
    }

    /// Restore a serial at `target_tokens` (0 = entry head/anchor).  A v2 plan is planned once and retried once on
    /// plan_stale; only a structural corrupt_store is quarantined/dropped.  A transient/memory/stale failure keeps
    /// the entry.
    bool take_serial(uint64_t serial, const delta::StoreIdentity& identity, const SessionReadLimits& limits,
                     SavedConversation& out, std::string& error, delta::StoreStatus* status = nullptr,
                     uint64_t target_tokens = 0, delta::StoreId branch = {}, uint64_t expect_epoch = 0,
                     delta::RestorePlan* plan_out = nullptr) {
        error.clear();
        out.store = {};
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
            if (expect_epoch && entries_[i].epoch != expect_epoch) { error = "stale spill epoch"; return false; }
            e = entries_[i];
        }
        if (e.kind == Kind::v1) {
            size_t bytes = 0;
            delta::StoreStatus st;
            if (!session_file_read(e.file.string(), identity.files, out, bytes, error, limits, nullptr)) return false;
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) entries_[i].used = ++tick_;
            return true;
        }
        delta::RestorePlan plan;
        delta::StoreStatus st;
        const bool ok = delta::store_restore(e.file, identity, target_tokens, false, limits, out, &plan, nullptr,
                                             error, &st, branch);
        if (!ok) {
            if (st.corrupt) quarantine_and_remove(serial, "take: corrupt store");
            if (status) *status = st;
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                entries_[i].used = ++tick_;
                if (!entries_[i].sidecar.empty()) {
                    std::error_code ec;
                    std::filesystem::last_write_time(entries_[i].sidecar, std::filesystem::file_time_type::clock::now(), ec);
                }
            }
        }
        out.store = {};
        out.store.store_id = plan.store_id;
        out.store.base_image_id = plan.base_image_id;
        out.store.head_tokens = plan.restore_tokens;
        out.store.head_kv_chain_id = plan.kv_chain_id;
        out.store.first_dirty = plan.restore_tokens;
        out.store.chain = plan.chain;
        // Materialize the state-backed checkpoint table at/below the restored prefix.  A corrupt member is a
        // per-target miss, not a store failure; the image/plan remain valid.
        for (const auto& cp : plan.checkpoints) {
            if (!cp.has_state || cp.tokens >= plan.restore_tokens) continue;
            SavedConversation cimg;
            delta::StoreStatus cst;
            std::string ce;
            if (!delta::store_restore(e.file, identity, cp.tokens, true, limits, cimg, nullptr, nullptr, ce, &cst))
                continue;
            out.checkpoints.push_back(cimg.live);
        }
        if (plan.state_tokens && !out.live.ids.empty()) {
            bool have = false;
            for (const auto& c : out.checkpoints) if (c.ids.size() == out.live.ids.size()) { have = true; break; }
            if (!have) out.checkpoints.push_back(out.live);
        }
        std::sort(out.checkpoints.begin(), out.checkpoints.end(),
                  [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) { return a.ids.size() < b.ids.size(); });
        if (plan_out) *plan_out = plan;
        if (status) *status = st;
        return true;
    }

    /// B4: drop one branch record (metadata-only, whole-file GC later).  The default branch needs new_default.
    bool drop_branch(uint64_t serial, const delta::StoreId& branch, const delta::StoreId& new_default,
                     std::string& error, bool dry_run = false) {
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
            e = entries_[i];
        }
        if (e.kind != Kind::v2) { error = "drop_branch needs a v2 entry"; return false; }
        delta::DropBranchOptions o;
        o.new_default = new_default;
        o.dry_run = dry_run;
        delta::DropBranchResult dr;
        if (!delta::store_drop_branch(e.file, e.identity, branch, o, dr, error, nullptr)) return false;
        if (dry_run) return true;
        delta::OpenResult opened;
        delta::StoreStatus st;
        std::string oe;
        if (!delta::store_open(e.file, e.identity, false, {}, opened, oe, &st)) {
            error = "drop_branch committed but reopen failed: " + oe;
            return false;
        }
        Entry ne = e;
        ne.branches.clear();
        for (const auto& b : opened.branches) {
            BranchView v;
            v.id = b.id; v.head_tokens = b.head_tokens; v.kv_chain_id = b.kv_chain_id;
            v.head_commit_id = b.head_commit_id; v.flags = b.flags;
            v.head_demoted = b.head_demoted; v.anchor_tokens = b.anchor_tokens;
            v.checkpoints = b.checkpoints;
            if (b.id == opened.branch) {
                v.live_ids = opened.head_ids;
                v.live_imgs = opened.head_images;
            } else {
                for (const auto& old : e.branches)
                    if (old.id == b.id) { v.live_ids = old.live_ids; v.live_imgs = old.live_imgs; break; }
            }
            ne.branches.push_back(std::move(v));
        }
        ne.head_tokens = opened.committed_tokens;
        ne.default_branch = opened.branch;
        ne.live_ids = opened.head_ids;
        ne.live_imgs = opened.head_images;
        ne.checkpoints = opened.checkpoints;
        ne.provenance.store_id = opened.store_id;
        ne.provenance.base_image_id = opened.head_commit_id;
        ne.provenance.head_tokens = opened.committed_tokens;
        ne.provenance.head_kv_chain_id = opened.kv_chain_id;
        ne.provenance.first_dirty = opened.committed_tokens;
        ne.provenance.chain.clear();
        for (const auto& c : opened.checkpoints)
            if (c.has_state && c.tokens <= ne.head_tokens)
                ne.provenance.chain.push_back({c.tokens, c.kv_chain_id, c.token_chain_hash});
        delta::Usage usage;
        std::string ue;
        if (delta::store_usage(e.file, e.identity, usage, ue)) ne.bytes = usage.physical_bytes;
        else ne.bytes = recursive_bytes(e.file);
        ne.bytes += file_size(ne.sidecar);
        ne.used = ++tick_;
        Entry after;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX || entries_[i].epoch != e.epoch || !(entries_[i].store_id == e.store_id)) {
                error = "entry changed while the branch drop committed";
                return false;
            }
            budget_.drop(entries_[i].bytes);
            budget_.finish(0, ne.bytes);
            entries_[i] = ne;
            after = ne;
        }
        write_sidecar(after, error);
        return true;
    }
    bool prune_branches(uint64_t serial, size_t max_branches, std::string& error) {
        if (max_branches < 1) max_branches = 1;
        for (int guard = 0; guard < 1024; ++guard) {
            Entry e;
            {
                std::lock_guard<std::mutex> lk(mu_);
                const size_t i = index_locked(serial);
                if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
                e = entries_[i];
            }
            if (e.branches.size() <= max_branches) return true;
            delta::StoreId victim;
            for (const auto& b : e.branches) {
                if (b.id == e.default_branch) continue;
                if (b.flags & delta::kBranchFlagPinned) continue;
                victim = b.id;
                break;   // manifest order is creation order: the oldest non-default branch
            }
            if (victim.zero()) { error = "all non-default branches are pinned"; return false; }
            if (!drop_branch(serial, victim, {}, error)) return false;
        }
        error = "branch prune did not converge";
        return false;
    }
    bool gc_serial(uint64_t serial, const delta::GcOptions& options, delta::GcResult& out, std::string& error) {
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such spill entry"; return false; }
            e = entries_[i];
        }
        if (e.kind != Kind::v2) { out = {}; return true; }
        if (!delta::store_gc(e.file, e.identity, options, out, error)) return false;
        delta::Usage usage;
        std::string ue;
        if (delta::store_usage(e.file, e.identity, usage, ue)) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                budget_.drop(entries_[i].bytes);
                entries_[i].bytes = usage.physical_bytes + file_size(entries_[i].sidecar);
                budget_.finish(0, entries_[i].bytes);
            }
        }
        return true;
    }
    bool drop_serial(uint64_t serial) {
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) return false;
            e = entries_[i];
            epochs_[serial] = e.epoch + 1;
            budget_.drop(e.bytes);
            pinned_.erase(serial);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
        }
        std::error_code ec;
        if (e.kind == Kind::v2) {
            std::string err;
            (void) delta::store_remove_locked(e.file, true, err, nullptr);
        } else {
            std::filesystem::remove(e.file, ec);
            if (!e.sidecar.empty()) std::filesystem::remove(e.sidecar, ec);
        }
        return true;
    }
    /// C3: a streamed restore found a corrupt payload (checksum/state).  Move the store to quarantine without
    /// deleting it; the healthy stores and this tier's other heads are untouched.  The caller then ends FATAL.
    bool quarantine_serial(uint64_t serial, const std::string& reason) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (index_locked(serial) == SIZE_MAX) return false;
        }
        quarantine_and_remove(serial, reason);
        return true;
    }
    bool drop(size_t i) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) return false;
            serial = entries_[i].serial;
        }
        return drop_serial(serial);
    }
    void clear() {
        std::vector<Entry> dropped;
        {
            std::lock_guard<std::mutex> lk(mu_);
            clearing_ = true;
            ++global_epoch_;
            for (auto& e : entries_) {
                epochs_[e.serial] = e.epoch + 1;
                budget_.drop(e.bytes);
                dropped.push_back(e);
            }
            entries_.clear();
            pinned_.clear();
        }
        for (const auto& e : dropped) {
            if (e.kind == Kind::v2) {
                std::string err;
                (void) delta::store_remove_locked(e.file, true, err, nullptr);
            } else {
                std::error_code ec;
                std::filesystem::remove(e.file, ec);
                std::filesystem::remove(e.sidecar, ec);
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        clearing_ = false;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        foreign_.clear();
        pinned_.clear();
        ns_.close();
    }

    Match best(const std::vector<int32_t>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        Match best;
        for (const auto& e : entries_) {
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
            if (e.kind == Kind::v1) {
                if (!prefix_of(e.live_ids, prompt)) continue;
                if (images_match(e.live_imgs, images, e.live_ids.size()) && e.live_ids.size() > best.tokens) {
                    best.serial = e.serial; best.epoch = e.epoch; best.tokens = e.live_ids.size(); best.live = true;
                }
                for (size_t i = 0; i < e.v1_checkpoint_ids.size() && i < e.v1_checkpoint_imgs.size(); ++i) {
                    const auto& ids = e.v1_checkpoint_ids[i];
                    if ((uint64_t) ids.size() <= best.tokens) continue;
                    if (e.live_ids.size() >= ids.size() && std::equal(ids.begin(), ids.end(), e.live_ids.begin()) &&
                        prefix_of(ids, prompt) && images_match(e.v1_checkpoint_imgs[i], images, ids.size())) {
                        best.serial = e.serial; best.epoch = e.epoch; best.tokens = ids.size(); best.live = false;
                    }
                }
                continue;
            }
            // Every branch whose head prefix is cached (default + branches created in this process).
            for (const auto& bv : e.branches) {
                const bool is_default = bv.id == e.default_branch;
                const auto& ids = is_default ? e.live_ids : bv.live_ids;
                const auto& imgs = is_default ? e.live_imgs : bv.live_imgs;
                if (ids.empty() || bv.head_tokens == 0 || bv.head_demoted) continue;
                const uint64_t head = bv.head_tokens;
                if (prompt.size() >= head && prefix_of_n(ids, prompt, head) &&
                    images_match(imgs, images, head) && head > best.tokens) {
                    best.serial = e.serial; best.epoch = e.epoch; best.tokens = head; best.live = true;
                    best.branch = bv.id;
                    for (const auto& p : e.provenance.chain)
                        if (p.tokens == head) best.chain_point = p;
                }
                for (const auto& c : bv.checkpoints) {
                    if (!c.has_state || c.tokens <= best.tokens) continue;
                    if (c.tokens && prompt.size() >= c.tokens && prefix_of_n(ids, prompt, c.tokens) &&
                        images_match(imgs, images, c.tokens)) {
                        best.serial = e.serial; best.epoch = e.epoch; best.tokens = c.tokens; best.live = false;
                        best.branch = bv.id;
                        best.chain_point = {c.tokens, c.kv_chain_id, c.token_chain_hash};
                    }
                }
            }
        }
        return best;
    }
    uint64_t parked_prefix_tokens(const std::vector<int32_t>& prompt) const {
        return best(prompt, {}, true).tokens;
    }
    bool write_sidecar(const Entry& e, std::string& error) {
        if (e.kind != Kind::v2) return true;
        delta::SidecarV2 sc;
        sc.store_id = e.store_id;
        sc.epoch = e.epoch;
        sc.bytes = e.bytes;
        sc.head_tokens = e.head_tokens;
        sc.head_kv_chain_id = e.provenance.head_kv_chain_id;
        sc.branch = e.default_branch;
        sc.head_demoted = e.head_demoted;
        sc.anchor_tokens = e.anchor_tokens;
        sc.anchor_state_id = e.anchor_state_id;
        sc.provenance = e.provenance;
        sc.checkpoints = e.checkpoints;
        return delta::sidecar_write(e.sidecar.string(), sc, error);
    }
    bool read_sidecar(const std::filesystem::path& p, delta::SidecarV2& out, std::string& error) const {
        return delta::sidecar_read(p.string(), out, error);
    }

private:
    struct V1Meta {
        uint64_t bytes = 0;
        ConversationCheckpoint live;
        std::vector<ConversationCheckpoint> checkpoints;
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
    };
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || r.at + n * sizeof(int32_t) > r.b.size()) return false;
        c.ids.resize((size_t) n);
        std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > r.b.size()) return false;
        for (uint64_t i = 0; i < m; ++i) {
            ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>();
            c.imgs.push_back(k);
        }
        return !r.bad;
    }
    static bool parse_v1_meta(const std::filesystem::path& p, const delta::StoreIdentity& identity,
                              V1Meta& out, std::string& error) {
        std::ifstream f(p, std::ios::binary);
        if (!f) { error = "v1 meta missing"; return false; }
        std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (b.size() < 4) { error = "v1 meta short"; return false; }
        const bool v2 = b.compare(0, 4, "SPM2") == 0;
        if (!(v2 || b.compare(0, 4, "SPM1") == 0)) { error = "not SPM1/2"; return false; }
        Rd r{b}; r.at = 4;
        const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
        out.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
        out.loop_key = v2 ? r.pod<uint64_t>() : 0;
#endif
        out.bytes = r.pod<uint64_t>();
        if (r.bad || model != identity.files.model || config != identity.files.config) {
            error = "v1 identity mismatch";
            return false;
        }
        if (!get_ckpt(r, out.live, out.bytes)) { error = "v1 live parse"; return false; }
        const uint64_t nc = r.pod<uint64_t>();
        for (uint64_t i = 0; i < nc && !r.bad; ++i) {
            ConversationCheckpoint c;
            if (!get_ckpt(r, c, out.bytes)) { error = "v1 checkpoint parse"; return false; }
            out.checkpoints.push_back(std::move(c));
        }
        return !r.bad;
    }
    static bool is_v2_dir_name(const std::string& n) {
        return n.rfind("conv-", 0) == 0 && n.size() > 15 && n.compare(n.size() - 10, 10, ".strata-v2") == 0;
    }
    static std::string v2_serial_name(const std::string& n) {
        return n.substr(0, n.size() - 10);
    }
    static std::string file_magic(const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        char b[4]{};
        f.read(b, 4);
        return std::string(b, (size_t) f.gcount());
    }
    static bool is_v1_artifact(const std::string& n) {
        return (n.rfind("conv-", 0) == 0 && (n.size() > 6 && n.compare(n.size() - 8, 8, ".session") == 0)) ||
               (n.rfind("conv-", 0) == 0 && (n.size() > 5 && n.compare(n.size() - 5, 5, ".meta") == 0));
    }
    static bool serial_of(const std::filesystem::path& p, uint64_t& out) {
        std::string n = p.filename().string();
        if (n.rfind("conv-", 0) != 0) return false;
        if (n.size() > 10 && n.compare(n.size() - 10, 10, ".strata-v2") == 0) n.resize(n.size() - 10);
        else {
            const auto dot = n.rfind('.');
            if (dot != std::string::npos) n.resize(dot);
        }
        if (n.size() <= 5) return false;
        out = 0;
        for (size_t i = 5; i < n.size(); ++i) {
            if (n[i] < '0' || n[i] > '9') return false;
            out = out * 10 + (uint64_t) (n[i] - '0');
        }
        return true;
    }
    static uint64_t file_size(const std::filesystem::path& p) {
        std::error_code ec;
        return std::filesystem::is_regular_file(p, ec) ? (uint64_t) std::filesystem::file_size(p, ec) : 0;
    }
    static void add_inode(const std::filesystem::path& p, std::set<std::pair<uint64_t, uint64_t>>& seen,
                          uint64_t& total) {
        struct stat st{};
        if (::lstat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return;
        if (!seen.insert({(uint64_t) st.st_dev, (uint64_t) st.st_ino}).second) return;
        total += (uint64_t) st.st_size;
    }
    static void walk_store(const std::filesystem::path& d, std::set<std::pair<uint64_t, uint64_t>>& seen,
                           uint64_t& total) {
        std::error_code ec;
        for (std::filesystem::recursive_directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_symlink(ec)) it.disable_recursion_pending();
            else if (it->is_regular_file(ec)) add_inode(it->path(), seen, total);
        }
    }
    static uint64_t recursive_bytes(const std::filesystem::path& p) {
        std::set<std::pair<uint64_t, uint64_t>> seen;
        uint64_t total = 0;
        walk_store(p, seen, total);
        return total;
    }
    static uint64_t state_bytes(const ConversationCheckpoint& c) {
        return 4096 + c.gdn.size() + c.ple.size() + c.tails.size() + c.dead.size() + c.block_pos.size();
    }
    static uint64_t image_kv_bytes(const SavedConversation& img) {
        uint64_t n = 0;
        for (const auto& k : img.kv) n += k.k.size() + k.v.size() + k.k_scale.size() + k.v_scale.size() + k.pooled.size();
        return n;
    }
    static bool prefix_of(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
        return full.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), full.begin());
    }
    static bool prefix_of_n(const std::vector<int32_t>& ids, const std::vector<int32_t>& full, uint64_t n) {
        return full.size() >= n && ids.size() >= n && std::equal(ids.begin(), ids.begin() + (ptrdiff_t) n, full.begin());
    }
    static bool images_match(const std::vector<ConversationImageKey>& entry,
                             const std::vector<ConversationImageKey>& query, uint64_t tokens) {
        std::vector<ConversationImageKey> a, b;
        for (const auto& k : entry) if (k.start >= 0 && (uint64_t) k.start < tokens) a.push_back(k);
        for (const auto& k : query) if (k.start >= 0 && (uint64_t) k.start < tokens) b.push_back(k);
        return a == b;
    }
    static uint64_t entry_prefix(const Entry& e, const SavedConversation& img) {
        if (e.kind == Kind::v1) return prefix_of(e.live_ids, img.live.ids) ? e.live_ids.size() : 0;
        const uint64_t head = e.head_demoted ? e.anchor_tokens : e.head_tokens;
        if (head && e.live_ids.size() >= head && prefix_of(std::vector<int32_t>(e.live_ids.begin(), e.live_ids.begin() + (ptrdiff_t) head),
                                                          img.live.ids))
            return head;
        return 0;
    }
    static bool image_prefix_of(const SavedConversation& img, const std::vector<int32_t>& store_ids, uint64_t& D) {
        const size_t n = std::min(img.live.ids.size(), store_ids.size());
        D = 0;
        for (size_t i = 0; i < n; ++i)
            if (img.live.ids[i] != store_ids[i]) { D = i; return false; }
        D = n;
        return true;
    }
    std::vector<int32_t> entries_snapshot_ids(uint64_t serial) const {
        for (const auto& e : entries_) if (e.serial == serial) return e.live_ids;
        return {};
    }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i) if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    std::filesystem::path store_path(uint64_t serial) const {
        return ns_.dir() / ("conv-" + std::to_string(serial) + ".strata-v2");
    }
    std::filesystem::path sidecar_path(uint64_t serial) const {
        return ns_.dir() / ("conv-" + std::to_string(serial) + ".meta");
    }
    void touch(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return;
        entries_[i].used = ++tick_;
        if (!entries_[i].sidecar.empty()) {
            std::error_code ec;
            std::filesystem::last_write_time(entries_[i].sidecar, std::filesystem::file_time_type::clock::now(), ec);
        }
    }
    size_t lru_locked(uint64_t keep) const {
        size_t best = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].serial == keep) continue;
            if (pinned_.count(entries_[i].serial)) continue;   // C2 serial park: the pending restore's entry
            if (best == SIZE_MAX || entries_[i].used < entries_[best].used) best = i;
        }
        return best;
    }
    void remove_entries(std::vector<Entry>& entries) {
        for (const auto& e : entries) {
            if (e.kind == Kind::v2) {
                std::string err;
                (void) delta::store_remove_locked(e.file, true, err, nullptr);
            } else {
                std::error_code ec;
                std::filesystem::remove(e.file, ec);
                std::filesystem::remove(e.sidecar, ec);
            }
        }
    }
    void evict_locked(uint64_t keep, std::vector<Entry>* evicted) {
        while (budget_.over() && entries_.size() > 1) {
            const size_t i = lru_locked(keep);
            if (i == SIZE_MAX) break;
            Entry e = entries_[i];
            epochs_[e.serial] = e.epoch + 1;
            budget_.drop(e.bytes);
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
            if (evicted) evicted->push_back(std::move(e));
        }
    }
    void reserve_locked(uint64_t need, uint64_t keep, std::string& error, std::vector<Entry>* evicted) {
        if (budget_.reserve(need)) return;
        while (entries_.size() > 1 && budget_.used + budget_.foreign + need > budget_.cap) {
            const size_t i = lru_locked(keep);
            if (i == SIZE_MAX) break;
            Entry e = entries_[i];
            epochs_[e.serial] = e.epoch + 1;
            budget_.drop(e.bytes);
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
            if (evicted) evicted->push_back(std::move(e));
        }
        if (!budget_.reserve(need)) error = "spill cap: not enough room (own + foreign)";
    }
    void drop_covered_v1(const Entry& v2) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
            if (e.kind != Kind::v1 || e.live_ids.size() > v2.live_ids.size()) continue;
            if (!std::equal(e.live_ids.begin(), e.live_ids.end(), v2.live_ids.begin())) continue;
            bool covered = true;
            for (const auto& c : e.checkpoints) {
                bool found = false;
                for (const auto& vc : v2.checkpoints)
                    if (vc.tokens == c.tokens && vc.has_state) { found = true; break; }
                if (!found) { covered = false; break; }
            }
            if (!covered) continue;
            Entry old = e;
            epochs_[old.serial] = old.epoch + 1;
            budget_.drop(old.bytes);
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
            std::error_code ec;
            std::filesystem::remove(old.file, ec);
            std::filesystem::remove(old.sidecar, ec);
        }
    }
    void quarantine_and_remove(uint64_t serial, const std::string& reason) {
        Entry e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) return;
            e = entries_[i];
            epochs_[serial] = e.epoch + 1;
            budget_.drop(e.bytes);
            pinned_.erase(serial);
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
        }
        quarantine_entry(e, reason);
    }
    void quarantine_entry(const Entry& e, const std::string& reason) {
        std::error_code ec;
        const std::filesystem::path qroot = ns_.dir().parent_path().parent_path() /
            (ns_.dir().filename().string() + ".quarantine");
        const std::filesystem::path q = qroot / (std::to_string((uint64_t) std::time(nullptr)) + "-" +
                                                 std::to_string(e.serial));
        if (e.kind == Kind::v2) {
            std::string moved, err;
            if (delta::store_quarantine_locked(e.file, q.string(), reason, moved, err, nullptr)) return;
            // If the lock/rename fails, leave the store in place and count it as foreign; never remove it.
            return;
        }
        std::filesystem::create_directories(q, ec);
        std::filesystem::rename(e.file, q / e.file.filename(), ec);
        if (!e.sidecar.empty()) std::filesystem::rename(e.sidecar, q / e.sidecar.filename(), ec);
        std::ofstream(q / "REASON") << reason << "\n";
    }

    size_t adopt_locked(const delta::StoreIdentity& identity, std::string& error) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::map<uint64_t, V1Meta> v1;
        std::map<uint64_t, fs::path> v1_meta;
        std::map<uint64_t, Entry> v2;
        std::vector<fs::path> all;
        std::error_code ec;
        for (fs::directory_iterator it(ns_.dir(), ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        uint64_t max_serial = 0;
        for (const auto& p : all) {
            uint64_t serial = 0;
            if (!serial_of(p, serial)) continue;
            max_serial = std::max(max_serial, serial);
            const std::string n = p.filename().string();
            if (p.extension() == ".meta" && n.find(".strata-v2") == std::string::npos) {
                const std::string magic = file_magic(p);
                if (magic == "SPM3") continue;   // v2 sidecar, validated with its store dir
                if (magic != "SPM1" && magic != "SPM2") continue;   // unknown artifact: preserve
                V1Meta m;
                std::string e;
                if (parse_v1_meta(p, identity, m, e)) {
                    const fs::path sess = fs::path(p).replace_extension(".session");
                    struct stat st{};
                    if (::lstat(sess.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (uint64_t) st.st_size == m.bytes) {
                        v1[serial] = std::move(m);
                        v1_meta[serial] = p;
                        continue;
                    }
                }
                // Recognized invalid v1 pair: delete only these two artifacts.
                std::filesystem::remove(p, ec);
                std::filesystem::remove(fs::path(p).replace_extension(".session"), ec);
                continue;
            }
            if (!is_v2_dir_name(n)) continue;
            const fs::path u = ns_.dir() / v2_serial_name(n);
            delta::StoreProbe probe;
            std::string pe;
            delta::store_probe(u, probe, pe);
            if (probe.corrupt || !probe.exists) {
                Entry bad;
                bad.serial = serial;
                bad.kind = Kind::v2;
                bad.store = p;
                bad.file = u;
                bad.sidecar = fs::path(u.string() + ".meta");
                bad.bytes = recursive_bytes(p) + file_size(bad.sidecar);
                quarantine_entry(bad, "adopt: structural store corrupt");
                continue;
            }
            delta::OpenResult o;
            delta::StoreStatus st;
            std::string oe;
            if (!delta::store_open(u, identity, false, {}, o, oe, &st)) {
                if (st.foreign_identity) {
                    ForeignStore f;
                    f.path = p; f.bytes = recursive_bytes(p) + file_size(fs::path(u.string() + ".meta"));
                    f.reason = "identity"; f.store_id = probe.store_id;
                    foreign_.push_back(f);
                    budget_.foreign += f.bytes;
                    continue;
                }
                // A structurally invalid store is corrupt (quarantine); a transient/io-unopenable store is
                // preserved as foreign headroom, never deleted/listed.
                ForeignStore f;
                f.path = p; f.bytes = recursive_bytes(p) + file_size(fs::path(u.string() + ".meta"));
                const bool structural = st.corrupt || st.error == delta::StoreError::invalid;
                f.reason = structural ? "corrupt" : "unopenable"; f.store_id = probe.store_id;
                if (structural) {
                    Entry bad; bad.serial = serial; bad.kind = Kind::v2; bad.store = p; bad.file = u;
                    bad.sidecar = fs::path(u.string() + ".meta"); bad.bytes = f.bytes;
                    quarantine_entry(bad, "adopt: store_open corrupt");
                } else {
                    foreign_.push_back(f);
                    budget_.foreign += f.bytes;
                }
                continue;
            }
            Entry e;
            e.serial = serial;
            e.kind = Kind::v2;
            e.file = u;
            e.store = p;
            e.sidecar = fs::path(u.string() + ".meta");
            e.store_id = o.store_id;
            e.identity = identity;
            e.head_tokens = o.committed_tokens;
            e.cvec = o.cvec;
            e.loop_key = o.loop_key;
            e.default_branch = o.branch;
            e.live_ids = o.head_ids;
            e.live_imgs = o.head_images;
            e.checkpoints = o.checkpoints;
            e.log_bytes = o.branches.empty() ? 0 : o.branches[o.default_branch_index].log_bytes;
            e.head_demoted = o.default_branch_index < o.branches.size() && o.branches[o.default_branch_index].head_demoted;
            if (!o.branches.empty()) {
                const auto& db = o.branches[o.default_branch_index];
                e.anchor_tokens = db.anchor_tokens;
                e.anchor_state_id = db.anchor_state_id;
            }
            e.branches.clear();
            for (const auto& b : o.branches) {
                BranchView v;
                v.id = b.id; v.head_tokens = b.head_tokens; v.kv_chain_id = b.kv_chain_id;
                v.head_commit_id = b.head_commit_id; v.flags = b.flags;
                v.head_demoted = b.head_demoted; v.anchor_tokens = b.anchor_tokens;
                v.checkpoints = b.checkpoints;
                if (b.id == o.branch) { v.live_ids = o.head_ids; v.live_imgs = o.head_images; }
                e.branches.push_back(std::move(v));
            }
            e.provenance.store_id = o.store_id;
            e.provenance.base_image_id = o.head_commit_id;
            e.provenance.head_tokens = e.head_demoted ? e.anchor_tokens : e.head_tokens;
            e.provenance.head_kv_chain_id = o.kv_chain_id;
            e.provenance.first_dirty = e.head_tokens;
            for (const auto& c : e.checkpoints)
                if (c.has_state && c.tokens <= e.head_tokens)
                    e.provenance.chain.push_back({c.tokens, c.kv_chain_id, c.token_chain_hash});
            if (e.head_demoted) {
                e.provenance.head_tokens = e.anchor_tokens;
                e.provenance.head_kv_chain_id = 0;
                for (const auto& cp : e.provenance.chain)
                    if (cp.tokens == e.anchor_tokens) e.provenance.head_kv_chain_id = cp.kv_chain_id;
                e.provenance.first_dirty = e.anchor_tokens;
            }
            e.bytes = recursive_bytes(p) + file_size(e.sidecar);
            delta::SidecarV2 sc;
            std::string se;
            const std::string sidecar_magic = fs::exists(e.sidecar) ? file_magic(e.sidecar) : std::string();
            if (sidecar_magic == "SPM3" && read_sidecar(e.sidecar, sc, se) && sc.store_id == e.store_id) {
                e.epoch = sc.epoch;
                e.used = tick_ + 1;
            } else if (sidecar_magic == "SPM1" || sidecar_magic == "SPM2") {
                e.epoch = 0;   // a v1 index owns this serial name; pairing resolves it below
            } else {
                if (fs::exists(e.sidecar)) {
                    const fs::path q = ns_.dir().parent_path() / (ns_.dir().filename().string() + ".quarantine");
                    std::filesystem::create_directories(q, ec);
                    std::filesystem::rename(e.sidecar, q / (e.sidecar.filename().string() + "." +
                                                            std::to_string((uint64_t) std::time(nullptr))), ec);
                }
                e.epoch = 0;
            }
            v2[serial] = std::move(e);
        }
        // A recognized conv-N.session with no v1 index and no v2 store is an orphan of the v1 writer.
        for (const auto& p : all) {
            uint64_t serial = 0;
            if (!serial_of(p, serial)) continue;
            if (p.extension() != ".session") continue;
            if (v1_meta.count(serial)) continue;
            if (std::filesystem::exists(ns_.dir() / ("conv-" + std::to_string(serial) + ".strata-v2"))) continue;
            std::filesystem::remove(p, ec);
        }
        // Pairing: same serial in v1 and v2. Prefer v2 only when it covers the v1 live ids; otherwise rename v2.
        {
            std::map<uint64_t, Entry> paired;
            for (auto& [serial, e] : v2) {
                auto it = v1.find(serial);
                if (it == v1.end()) { paired[serial] = std::move(e); continue; }
                const V1Meta& m = it->second;
                bool covered = e.live_ids.size() >= m.live.ids.size() &&
                               std::equal(m.live.ids.begin(), m.live.ids.end(), e.live_ids.begin());
                for (const auto& c : m.checkpoints) {
                    if (!covered) break;
                    bool found = false;
                    for (const auto& vc : e.checkpoints)
                        if (vc.tokens == c.ids.size() && vc.has_state) { found = true; break; }
                    if (!found) covered = false;
                }
                if (covered) {
                    std::filesystem::remove(v1_meta[serial], ec);
                    std::filesystem::remove(fs::path(v1_meta[serial]).replace_extension(".session"), ec);
                    v1.erase(it);
                    paired[serial] = std::move(e);
                } else {
                    uint64_t ns = max_serial + 1;
                    while (v1.count(ns) || v2.count(ns) || paired.count(ns) ||
                           fs::exists(ns_.dir() / ("conv-" + std::to_string(ns) + ".strata-v2")))
                        ++ns;
                    max_serial = ns;
                    const fs::path nd = ns_.dir() / ("conv-" + std::to_string(ns) + ".strata-v2");
                    std::filesystem::rename(e.store, nd, ec);
                    const fs::path nsd = ns_.dir() / ("conv-" + std::to_string(ns) + ".meta");
                    // Never move/rename the v1 conv-N.meta: it still belongs to the v1 entry at serial N.
                    if (fs::exists(e.sidecar) && file_magic(e.sidecar) == "SPM3")
                        std::filesystem::rename(e.sidecar, nsd, ec);
                    e.store = nd;
                    e.sidecar = nsd;
                    e.file = ns_.dir() / ("conv-" + std::to_string(ns));
                    e.serial = ns;
                    paired[ns] = std::move(e);
                }
            }
            v2 = std::move(paired);
        }
        for (auto& [serial, m] : v1) {
            Entry e;
            e.serial = serial;
            e.kind = Kind::v1;
            e.file = fs::path(v1_meta[serial]).replace_extension(".session");
            e.sidecar = v1_meta[serial];
            e.head_tokens = m.live.ids.size();
            e.live_ids = m.live.ids;
            e.live_imgs = m.live.imgs;
            e.cvec = m.cvec;
#ifdef STRATA_WITH_LOOP
            e.loop_key = m.loop_key;
#endif
            for (const auto& c : m.checkpoints) {
                delta::CheckpointInfo ci;
                ci.tokens = c.ids.size();
                ci.has_state = false;
                e.checkpoints.push_back(ci);
                e.v1_checkpoint_ids.push_back(c.ids);
                e.v1_checkpoint_imgs.push_back(c.imgs);
            }
            e.bytes = file_size(e.file) + file_size(e.sidecar);
            e.used = 0;
            v2[serial] = std::move(e);
        }
        const auto adopted_at = fs::file_time_type::clock::now();
        for (auto& [serial, e] : v2) {
            if (e.serial > max_serial) max_serial = e.serial;
            const std::string sm = fs::exists(e.sidecar) ? file_magic(e.sidecar) : std::string();
            if (sm != "SPM3") { std::string se2; write_sidecar(e, se2); }
            e.used = ++tick_;
            budget_.used += e.bytes;
            found.push_back({std::move(e), adopted_at});
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.e.used < b.e.used; });
        for (auto& f : found) entries_.push_back(std::move(f.e));
        next_serial_ = max_serial + 1;
        while (budget_.over() && entries_.size() > 1) {
            const size_t i = lru_locked(0);
            if (i == SIZE_MAX) break;
            Entry e = entries_[i];
            epochs_[e.serial] = e.epoch + 1;
            budget_.drop(e.bytes);
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
            std::error_code ec2;
            if (e.kind == Kind::v2) { std::string err; (void) delta::store_remove_locked(e.file, true, err, nullptr); }
            else { std::filesystem::remove(e.file, ec2); std::filesystem::remove(e.sidecar, ec2); }
        }
        if (error.empty()) error.clear();
        return entries_.size();
    }

    mutable std::mutex mu_;
    SpillNamespace ns_;
    std::vector<Entry> entries_;
    std::vector<ForeignStore> foreign_;
    std::map<uint64_t, uint64_t> epochs_;   // serial -> tombstone/next epoch
    std::set<uint64_t> pinned_;             // C2 serial park: never an LRU victim (restore pending)
    Budget budget_;
    uint64_t next_serial_ = 1;
    uint64_t tick_ = 0;
    uint64_t global_epoch_ = 0;
    bool clearing_ = false;
};

}  // namespace strata::core
