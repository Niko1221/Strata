// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "strata/core/ckpt_cow.hpp"
#include "strata/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef STRATA_Q4_LITE
#include <cstring>
#endif
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace strata::core {

/// #5697: hands the memory this process freed back to the system where the C library keeps it in its heap (glibc:
/// malloc_trim, every arena; freed pages inside the heap are released, not only its top).  MemAvailable, which the
/// RAM gates read, counts only what was handed back.  False where there is no such call (Windows, macOS, musl: their
/// allocators return large blocks on free).  Costs a walk over the heap's free chunks: call it when RAM is short.
inline bool release_free_heap() {
#if defined(__GLIBC__)
    ::malloc_trim(0);
    return true;
#else
    return false;
#endif
}

/// STRATA_CONV_CACHE_GDSF: opt-in constraint-aware GDSF eviction for parked conversations (default off).
inline bool conv_cache_gdsf_flag(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool conv_cache_gdsf_env() noexcept {
    const char* v = std::getenv("STRATA_CONV_CACHE_GDSF");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // STRATA_CKPT_VRAM_SLOTS: the tag of the device copy of `gdn` (0: none).  Set by conversation_checkpoint_save, the
    // only writer of a checkpoint's GDN bytes besides a whole copy (which keeps them equal, so it keeps the tag).
    uint64_t dev_tag = 0;
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // --prefill-pipe on a layer split: the plan a prompt segment [from, to) is read in - its chunk (0: none), the loan
    // its buffers were laid out for (which experts the prompt reads in place and which it streams: that sets bits
    // too), the pipe value it was planned with, whether it is one chunk and whether the plan changed the buffers'
    // chunks.  A periodic checkpoint taken inside such a segment keeps it, so a read that goes on from there reads the
    // rest in the same chunks with the same loan.  Run-time only, like `pinned` (a layer split saves no session files).
    struct PromptPlan {
        int64_t chunk = 0, from = -1, to = -1, lend = 0;
        double pipe = 0.0;
        bool single = false, chunked = false;
    } plan;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;
    // STRATA_CKPT_COW=1 (opt-in, default off): immutable shared payload backing for zero-copy multi-slot checkpoints.
    std::shared_ptr<const CheckpointSharedPayload> shared_payload;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
               (shared_payload ? shared_payload->bytes() : 0) +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    // STRATA_PARK_VRAM_MIB: the tag this layer's parts were recorded under in the park's VRAM slot (0: none).  Set by
    // conversation_kv_save; a restore that finds the slot copies from it instead of from the buffers above.
    uint64_t dev_tag = 0;
    // STRATA_PARK_VRAM_MIB: set while a background copy fills the buffers above from the slot; its deleter waits for
    // that copy and releases the slot.  This layer's own token (not shared): the layers outlive their image when they
    // are retained for the next park (ConversationCache::retain), and go in any order.  Last member: it goes before
    // any buffer.
    std::shared_ptr<void> pending;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // The conversation the image was captured from (the first stage's only): a park reuses it only for the prefix it
    // shares with the conversation then in the main session (a batch slot may have replaced that session's K/V since).
    std::vector<int32_t> ids;
#ifdef STRATA_WITH_LOOP
    // Loop execution mode compatibility key (0 when --loop-adapter is off; prevents cross-mode K/V reuse).
    uint64_t loop_key = 0;
#endif
    // Mindfall MongrelKV prefix/slot cache isolation (false/0 on standard path: zero overhead when disabled).
    bool mongrel_kv_isolated = false;
    uint64_t cache_isolation_tag = 0;
    std::string cache_salt;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse) +
                   ids.capacity() * sizeof(int32_t);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    out.complete.reserve(checks.size());
    size_t whole = 0;
    for (const auto& c : checks) {
        const bool complete = c.stage_parts.size() == stages;
        out.complete.push_back(complete);
        whole += complete ? 1 : 0;
    }
    out.stage0.reserve(whole);
    out.rest.reserve(checks.size() - whole);
    for (auto& parts : out.parts) parts.reserve(whole);
    // Allocate and copy identity metadata before moving any running state.
    // If allocation fails, every input checkpoint remains usable by the caller.
    for (const auto& c : checks) {
        if (c.stage_parts.size() != stages) continue;
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part;
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.pinned = c.pinned;
            out.parts[k].push_back(std::move(part));
        }
    }
    size_t w = 0;
    for (auto& c : checks) {
        if (c.stage_parts.size() != stages) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            auto& dst = out.parts[k][w];
            auto& src = c.stage_parts[k];
            dst.gdn = std::move(src.gdn); dst.dev_tag = src.dev_tag; dst.ple = std::move(src.ple);
            dst.tails = std::move(src.tails); dst.dead = std::move(src.dead);
            dst.block_pos = std::move(src.block_pos);
            dst.shared_payload = std::move(src.shared_payload);
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
        ++w;
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

/// #2518: the checkpoints a slot carries for `live` - every one whose tokens are a strict prefix of it, in the
/// order given.  The retained checkpoints are a chain (each a prefix of the next), and a request that branches
/// inside the conversation resumes from the point it shares, which is usually NOT the longest checkpoint: the
/// deepest one diverges before it.  Keeping only the longest left the slot with nothing such a request could
/// start from.  An image prompt is not matched again by tokens alone, so it carries none.
inline std::vector<ConversationCheckpoint> conversation_checkpoints_prefixing(
        const std::vector<ConversationCheckpoint>& checks, const std::vector<int32_t>& live, bool image) {
    std::vector<ConversationCheckpoint> out;
    if (image) return out;
    for (const ConversationCheckpoint& c : checks)
        if (c.ids.size() < live.size() && std::equal(c.ids.begin(), c.ids.end(), live.begin()))
            out.push_back(c);
    return out;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // this stage's main layers; the draft layer is appended only to the image that owns it
    bool cvec = true;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0; // looped adapter execution mode key (0 = stock, 1 = T=1 bypass, >=2 = looped config hash)
#endif
#ifdef STRATA_Q4_LITE
    // True for a short conversation that ran while a long live one was held in place, and was parked before the long one
    // came back (park_aside in generate.cpp).  It is stored under stricter rules than the others: see make_room_aside.
    bool aside = false;
#endif
    // Mindfall MongrelKV isolation: injected conversations are never parked, matched, reused, or persisted to disk.
    bool mongrel_kv_isolated = false;
    uint64_t cache_isolation_tag = 0;
    std::string cache_salt;
    // STRATA_CONV_CACHE_GDSF metadata (only read/updated when GDSF is enabled; placed before pending/live_pending).
    uint64_t gdsf_touched = 0;
    uint32_t gdsf_hits = 0;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;
    // STRATA_PARK_ASYNC: set while a background copy fills this image's K/V; its deleter waits for that copy, and as
    // one of the last members it runs before any buffer is freed (whichever copy of the image goes last)
    std::shared_ptr<void> pending;
    // STRATA_CKPT_ASYNC: the same for the background copy that fills `live.gdn` (the park's running state)
    std::shared_ptr<void> live_pending;

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

#ifdef STRATA_Q4_LITE
// #12745: Verify that float32 running-state vectors in a checkpoint/snapshot contain only finite values
// before persisting to or restoring from the SSD spill tier so a transient GPU fault (e.g. gfx1031)
// cannot poison restarts until the spill directory is manually deleted.
inline bool float_bytes_are_finite(const std::vector<uint8_t>& buf) noexcept {
    if (buf.empty()) return true;
    if ((buf.size() % sizeof(float)) != 0) return false;
    const size_t n = buf.size() / sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, buf.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v)) return false;
    }
    return true;
}

inline bool conversation_checkpoint_is_finite(const ConversationCheckpoint& c) noexcept {
    if (!float_bytes_are_finite(ckpt_gdn(c)) || !float_bytes_are_finite(ckpt_ple(c)) ||
        !float_bytes_are_finite(ckpt_tails(c)) || !float_bytes_are_finite(ckpt_dead(c)))
        return false;
    for (const auto& sp : c.stage_parts)
        if (!conversation_checkpoint_is_finite(sp)) return false;
    return true;
}

inline bool saved_conversation_is_finite(const SavedConversation& img) noexcept {
    if (!conversation_checkpoint_is_finite(img.live)) return false;
    for (const auto& c : img.checkpoints)
        if (!conversation_checkpoint_is_finite(c)) return false;
    for (const auto& si : img.stage_images)
        if (!saved_conversation_is_finite(si)) return false;
    return true;
}
#endif

/// `c` holds the state `ids` (with `images`) describes, or a continuation of it: its tokens start with `ids` and
/// its pictures below ids.size() are exactly `images`.  What an idle batch slot holds is then parked already (or
/// a longer continuation is), so the slot need not park it again before an admission overwrites it.
template<class Token>
bool conversation_covers(const ConversationCheckpoint& c, const std::vector<Token>& ids,
                         const std::vector<ConversationImageKey>& images) {
    const size_t n = ids.size();
    if (n == 0 || c.ids.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if ((int64_t) c.ids[i] != (int64_t) ids[i]) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    return j == images.size();
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

inline constexpr int conversation_cache_swap_default_block_mib = 0;
inline bool parse_conversation_cache_swap_block_mib(std::string_view text, int& mib) {
    if (text.empty()) return false;
    for (const char c : text) if (c < '0' || c > '9') return false;
    int64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < 0 || value > 256) return false;
    mib = (int) value;
    return true;
}

// The parser bounds this value; zero leaves the original switch/retain path alone.
inline constexpr size_t conversation_cache_swap_block_bytes(int mib) {
    return (size_t) mib << 20;
}

#ifdef STRATA_Q4_LITE
/// Two token streams agree on their first `same` tokens and then differ.  Is that before the end of the first turn after the leading
/// system turns?  Then they are two conversations on one system prompt (two agents of one client, each with its own task).  The same
/// conversation, a turn on or with a reply the client rendered anew, has that turn in common.  Known by Qwen's tokens (<|im_start|>,
/// then "system"); false for any other stream, so the rule below decides as before.
inline bool conversation_differs_in_first_turn(const std::vector<int32_t>& ids, size_t same) {
    constexpr int32_t turn = 248045, system = 8678;
    if (same < 2 || ids[0] != turn || ids[1] != system) return false;
    bool first = false;   // inside the first turn that is not a system turn
    for (size_t i = 2; i < same; ++i)
        if (ids[i] == turn) {
            if (first) return false;   // they have the whole turn in common
            first = i + 1 < same && ids[i + 1] != system;
        }
    return true;
}
#endif

/// The conversation `e` snapshots was continued by the request whose tokens are `ids` (checkpoint chain `checks`), but not by
/// appending: a client (an agent harness) re-renders the reply the engine generated, so `e`'s live tokens agree with `ids` up to
/// a point L and differ after it, and `e`'s checkpoints deeper than L (taken in that rewritten tail) can never be a prefix of a
/// request that follows `ids`.  Then `e` adds nothing the outgoing chain does not hold when
///  - the rewritten tail is a minority of `e` (at most a quarter of its live tokens: a conversation that only shares a system
///    prompt with `e` differs after that prompt and is kept), and
///  - (q4_lite, #12649) `ids` is not another conversation that only shares a system prompt with `e`
///    (conversation_differs_in_first_turn: beside a long system prompt the rest of `e` is a minority too), and
///  - the deepest checkpoint of `e` that `ids` extends exists and the chain holds it (or `ids` is it): every resume `e` could
///    give a request that follows `ids` is then given by the chain, as for a deepest checkpoint held (#342).
/// Same pictures below that checkpoint; a pinned shared prefix is kept.  `e` is a SavedConversation or a spill Entry.
template<class E>
bool conversation_rewritten_tail_held(const E& e, const std::vector<int32_t>& ids,
                                      const std::vector<ConversationImageKey>& images,
                                      const std::vector<ConversationCheckpoint>& checks) {
    const size_t n = e.live.ids.size();
    if (n == 0) return false;
    for (const auto& c : e.checkpoints) if (c.pinned) return false;
    const size_t lim = std::min(n, ids.size());
    size_t l = 0;
    while (l < lim && e.live.ids[l] == ids[l]) ++l;
#ifdef STRATA_Q4_LITE
    if (n - l > n / 4 || (l < lim && conversation_differs_in_first_turn(ids, l))) return false;
#else
    if (n - l > n / 4) return false;
#endif
    const ConversationCheckpoint* p = nullptr;
    for (const auto& c : e.checkpoints) {
        if (c.ids.empty() || c.ids.size() > l || (p && c.ids.size() <= p->ids.size())) continue;
        if (!std::equal(c.ids.begin(), c.ids.end(), ids.begin())) continue;
        size_t within = 0;
        for (const auto& m : images) if (m.start < (int64_t) c.ids.size()) ++within;
        if (within != c.imgs.size()) continue;
        bool ok = true;
        for (const auto& k : c.imgs) {
            bool found = false;
            for (const auto& m : images) if (m == k) { found = true; break; }
            if (!found) { ok = false; break; }
        }
        if (ok) p = &c;
    }
    if (!p) return false;
    if (p->ids.size() == ids.size() && p->imgs == images) return true;
    for (const auto& k : checks) if (k.ids == p->ids && k.imgs == p->imgs) return true;
    return false;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
    };

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), min_tokens_(min_tokens), gdsf_(conv_cache_gdsf_env()) {
        if (enabled() && gdsf_) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata serve: conversation cache: STRATA_CONV_CACHE_GDSF=1 active "
                             "(constraint-aware GDSF eviction)\n");
            }
        }
    }
    void set_gdsf(bool on) { gdsf_ = on; }
    bool gdsf_enabled() const { return gdsf_; }
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    /// STRATA_PARK_SEGPOOL_MIB: the segment pool whose idle (resident, unused) bytes count against this cache's budget
    /// beside the images: make_room() gives them back BEFORE the budget could push an image out, so the pool never causes
    /// an eviction, a refused park or a failed RAM check that the cache would not have had without it.  Not owned; the
    /// pool outlives the cache.  bytes() stays the images' (what the logs and every caller have always meant).
    void set_pool(SegmentPoolBudget* pool) { pool_ = pool; }
    /// The SSD tier (P2 of the cache admission design): a conversation the budget or the RAM gate evicts is handed to `sink`
    /// instead of being destroyed (its RAM is freed when the sink returns).  Not for the copies drop_superseded() drops (the
    /// outgoing chain holds them) or for clear() (#879: after non-finite logits nothing is kept).  Empty: as before.
    void set_evict_sink(std::function<void(SavedConversation&&)> sink) { sink_ = std::move(sink); }
    size_t pool_idle_bytes() const { return pool_ != nullptr ? pool_->idle_bytes() : 0; }
    /// What the cache holds in RAM: its images, the retained K/V and the pool's idle bytes
    size_t resident_bytes() const { return bytes() + pool_idle_bytes(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e.live.ids.size());
        return n;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
#ifdef STRATA_WITH_LOOP
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                uint64_t loop_key = 0, std::string cache_salt = {}) {
#else
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                std::string cache_salt = {}) {
#endif
        reuse_ = {};
#ifdef STRATA_WITH_LOOP
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids), loop_key, false, 0, cache_salt};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, loop_key, false, 0, cache_salt});
#else
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids), false, 0, cache_salt};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, false, 0, cache_salt});
#endif
        if (enabled() && candidate.bytes() <= budget_ - bytes_) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    template<class Token>
#ifdef STRATA_WITH_LOOP
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0,
                                       const std::string& cache_salt = {}) {
#else
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, const std::string& cache_salt = {}) {
#endif
        ConversationKvReuse r = std::exchange(reuse_, {});
        if (r.mongrel_kv_isolated || r.cache_salt != cache_salt) return {};
#ifdef STRATA_WITH_LOOP
        if (r.loop_key != loop_key) return {};
#endif
        const int64_t n = std::min<int64_t>((int64_t) r.ids.size(), (int64_t) live.size());
        int64_t same = 0;
        while (same < n && (int64_t) r.ids[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    // take_reuse_for can use a positive prefix exactly when the first tokens match.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool has_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0,
                       const std::string& cache_salt = {}) const {
        return !reuse_.mongrel_kv_isolated && reuse_.cache_salt == cache_salt && retained_tokens() > 0 && reuse_.loop_key == loop_key && !reuse_.ids.empty() && !live.empty() &&
#else
    bool has_reuse_for(const std::vector<Token>& live, const std::string& cache_salt = {}) const {
        return !reuse_.mongrel_kv_isolated && reuse_.cache_salt == cache_salt && retained_tokens() > 0 && !reuse_.ids.empty() && !live.empty() &&
#endif
               (int64_t) reuse_.ids.front() == (int64_t) live.front();
    }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    template<class Token>
#ifdef STRATA_WITH_LOOP
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0, const std::string& cache_salt = {}) const {
#else
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               const std::string& cache_salt = {}) const {
#endif
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.mongrel_kv_isolated || e.cache_salt != cache_salt) continue;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live, serials_[i]};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    /// A parked conversation holds this state already (its live tokens or one of its checkpoints start with `ids`,
    /// same pictures, same steering): see conversation_covers.  Read-only; no LRU effect.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0, const std::string& cache_salt = {}) const {
#else
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec,
               const std::string& cache_salt = {}) const {
#endif
        for (const auto& e : entries_) {
            if (e.mongrel_kv_isolated || e.cache_salt != cache_salt) continue;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            if (conversation_covers(e.live, ids, images)) return true;
            for (const auto& c : e.checkpoints)
                if (conversation_covers(c, ids, images)) return true;
        }
        return false;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        bytes_ -= out.bytes();
        erase(index);
        if (gdsf_) record_taken(out);
        return out;
    }

    // A checkpoint inside a parked conversation that a NEW conversation starts with - a sibling subagent sharing the
    // system prompt and tool list, a compacted history - is borrowed: restored from the entry, which stays parked.
    // take() would move the whole conversation into the session and the new request would overwrite everything after
    // that checkpoint, so the other conversation's next turn would read its history again.  A match on the entry's
    // live state or on its deepest checkpoint is the same conversation going on (the deepest one: its client
    // re-rendered the last reply), whose tail is stale: that is still taken.  So is a match that reaches a pinned
    // shared prefix (pin=N): a borrow copies the checkpoints up to the match, and taking it instead keeps one
    // conversation holding the pin, as pin=N expects.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.ids.size());
        }
        return (size_t) m.tokens < deepest;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    /// the serial of the i-th parked conversation (0 past the end), to walk the cache without taking anything
    uint64_t serial_at(size_t i) const { return i < serials_.size() ? serials_[i] : 0; }
    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (serials_[i] == serial) return i;
        return SIZE_MAX;
    }
    const SavedConversation* find(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : &entries_[i];
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; last_guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
#if defined(STRATA_Q4_LITE)
    bool guarding() const { return guarded_ != 0; }
#endif
    size_t borrowed() const { return borrowed_; }
    void count_borrow(uint64_t serial = 0) {
        ++borrowed_;
        if (gdsf_) {
            const uint64_t target = serial != 0 ? serial : last_guarded_;
            if (target != 0) {
                const size_t i = index_of(target);
                if (i != SIZE_MAX) {
                    entries_[i].gdsf_touched = ++tick_;
                    if (entries_[i].gdsf_hits < 8u) ++entries_[i].gdsf_hits;
                }
            }
            last_guarded_ = 0;
        }
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        auto stays = [&](size_t i) { return sticky(i); };
        if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
            // with everything else gone, would it fit beside the entries that stay (the guarded donor and any pinned
            // shared prefix)?  If not, evict nothing
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
        }
        {
            // #5697: decide before anything goes.  With every entry that may go gone, would the image fit beside the
            // ones that stay (a pinned shared prefix)?  If not, the park is refused with the cache as it was: before,
            // the loop below evicted every other conversation (and the retained K/V) and then refused anyway.
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) return false;
        }
        // the pool's idle bytes go first (never an image for them); the decisions below read the images only, so they are
        // the ones the cache makes with no pool
        trim_pool(held + incoming);
        if (bytes() > budget_ - held - incoming) reuse_ = {};
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > budget_ - held - incoming)) {
            // the oldest entry that does not hold a pinned shared prefix leaves, then the oldest pinned one but the
            // newest (#2255); with only the newest pinned one and the guarded donor left the new image does not fit
            if (!drop_oldest(entries_.size() < slots_)) return false;
        }
        trim_pool(held + incoming);   // (an evicted image that lived in the pool left its bytes idle)
        return true;
    }

#ifdef STRATA_Q4_LITE
    // Makes room for the conversation of a side request (#12734).  A long conversation is slow to read again and a short
    // one is quick, so a side request must never cost a longer one its place.  It may take:
    //   - a free slot, and bytes of the budget nobody uses;
    //   - the place of another one that is short, or shorter than it (`tokens`), the oldest first;
    //   - then the place of any other side request's conversation, the oldest first.
    // Returns false when only longer conversations could make room; nothing is evicted then.
    static constexpr size_t kAsideTokens = 4096;   // "short": below the shortest chat that is held in place (side_preserve)
    bool make_room_aside(size_t incoming, size_t tokens) {
        if (!enabled() || incoming > budget_) return false;
        // A side request's conversation can be longer than kAsideTokens itself: the prefix it runs in grows with the long
        // chat (#12460).  Then a shorter one is quicker to read again than this one.
        const size_t shorter_than = std::max(kAsideTokens, tokens);
        // may entry i be replaced?  Never one that is pinned or guarded for the current request
        auto is_short = [&](size_t i) { return entries_[i].live.ids.size() < shorter_than; };
        auto yields = [&](size_t i) { return !sticky(i) && !entries_[i].pinned() && (entries_[i].aside || is_short(i)); };
        // First count what has to stay (with the K/V retained for the live conversation's next park).  If that alone leaves
        // no slot or not enough bytes, give up here, before anything is evicted for nothing.
        size_t kept = 0, kept_bytes = reuse_.bytes();
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!yields(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
        if (kept >= slots_ || kept_bytes > budget_ - incoming) return false;
        trim_pool(incoming);
        // Now evict those that may go, only until the new one fits: the short ones first, so a row of tiny requests does not
        // push out a longer side conversation.  drop_at(i) moves the next entry to i, so i advances only past one that stays.
        for (const bool short_only : {true, false})
            for (size_t i = 0; i < entries_.size() && (entries_.size() >= slots_ || bytes() > budget_ - incoming);) {
                if (yields(i) && (is_short(i) || !short_only)) drop_at(i);
                else ++i;
            }
        trim_pool(incoming);
        return true;
    }
#endif

    // The parked conversation that has gone unused the longest, for the callers that free RAM one entry at a time
    // and read MemAvailable after each (the physical-RAM admission gate in generate.cpp, session_save_reclaim).
    // #5697: a ConversationBuffer's segments are plain allocations of up to 16 MiB; once glibc's dynamic mmap
    // threshold has risen (the first freed segment raises it), they come from the heap, and free() hands back only
    // the heap's top - an entry below a newer one stayed resident and the gate read no change.  So the freed memory
    // is handed back here (release_free_heap).  make_room() drops entries without it: its room is for the image
    // that is allocated right after, which reuses that memory.
    // False when none can go (empty, or only the newest entry that holds a pinned shared prefix and the guarded donor are left).
    bool evict_oldest() {
        if (!drop_oldest(true)) return false;
        release_free_heap();
        return true;
    }
    /// The bytes the next evict_oldest() frees (0: nothing can go) - for the RAM gate's progress check (evict_for_ram)
    size_t oldest_evictable_bytes() const {
        const size_t i = pick_victim(true);
        return i == SIZE_MAX ? 0 : entries_[i].bytes();
    }
    /// #2253 (PR by alanthinker, from Arthur031221's #1394): what evict_oldest() could give back in all - every parked entry
    /// that may go (the same rule as oldest_evictable_bytes: no pinned shared prefix, not the guarded donor).  The RAM gate
    /// evicts nothing when even all of it would leave the park short.
    size_t evictable_bytes() const {
        size_t n = 0;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!sticky(i)) n += entries_[i].bytes();
        return n;
    }

    // #879: every parked conversation (pinned ones too) and the retained K/V go - after non-finite logits any of them
    // may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size();
        entries_.clear();
        serials_.clear();
        bytes_ = 0;
        reuse_ = {};
        last_guarded_ = 0;
        tick_ = 0;
        taken_head_ = 0;
        taken_ring_ = {};
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // #342: drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    // An entry whose LIVE tokens are a prefix of (or equal to) `ids` (same pictures, same steering, no pinned shared
    // prefix) is superseded as well: the conversation only appends, so the longer snapshot serves every resume the older
    // one could.  Without this the older snapshots of a long agent conversation (whose deepest checkpoint the new chain
    // does not hold) were evicted oldest-first and spilled to the SSD tier, one whole snapshot per turn, for nothing.
    // `dropped_tokens`, when given, receives the token count of each dropped entry.
    bool live_extended_by(const SavedConversation& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& images) const {
        const size_t n = e.live.ids.size();
        if (n == 0 || n > ids.size() || e.pinned() || !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        size_t within = 0;
        for (const auto& m : images) if (m.start < (int64_t) n) ++within;
        if (within != e.live.imgs.size()) return false;
        for (const auto& k : e.live.imgs) {
            bool found = false;
            for (const auto& m : images) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        return true;
    }
    /// STRATA_SUPERSEDE_DEBUG: one line per parked entry saying how it relates to the outgoing conversation (`ids`, `checkpoints`):
    /// live tokens, the common prefix with `ids`, its checkpoint sizes, whether each rule would drop it.  Changes nothing.
    std::string debug_supersede(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        std::string out;
        char b[160];
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            size_t l = 0;
            while (l < e.live.ids.size() && l < ids.size() && e.live.ids[l] == ids[l]) ++l;
            std::snprintf(b, sizeof b, "  entry %zu: live %zu, common prefix %zu, cvec %d, prefix-ext %d, tail-held %d, checkpoints [", i,
                          e.live.ids.size(), l, (int) (e.cvec == cvec), (int) live_extended_by(e, ids, images),
                          (int) conversation_rewritten_tail_held(e, ids, images, checkpoints));
            out += b;
            for (const auto& c : e.checkpoints) { std::snprintf(b, sizeof b, "%zu ", c.ids.size()); out += b; }
            out += "]; chain [";
            for (const auto& c : checkpoints) { std::snprintf(b, sizeof b, "%zu ", c.ids.size()); out += b; }
            out += "]\n";
        }
        return out;
    }
#if defined(STRATA_Q4_LITE)
    using Taken = std::pair<uint64_t, SavedConversation>;   // an entry drop_superseded() took out, with its serial
    /// Puts it back as it was: its serial, its place in the eviction order (serials only grow), its use counts.
    void restore(Taken&& t) {
        const auto at = std::lower_bound(serials_.begin(), serials_.end(), t.first) - serials_.begin();
        const size_t n = t.second.bytes();
        serials_.insert(serials_.begin() + at, t.first);
        try { entries_.insert(entries_.begin() + at, std::move(t.second)); }
        catch (...) { serials_.erase(serials_.begin() + at); throw; }
        bytes_ += n;
        --superseded_;
    }
#endif
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
#ifdef STRATA_WITH_LOOP
                           std::vector<size_t>* dropped_tokens = nullptr, uint64_t loop_key = 0
#else
                           std::vector<size_t>* dropped_tokens = nullptr
#endif
#if defined(STRATA_Q4_LITE)
                           , std::vector<Taken>* taken = nullptr
#endif
                           , const std::string& cache_salt = {}) {
        bool had_sup = false;
        uint32_t sup_hits = 0;
        const size_t dropped = drop_superseded_impl(ids, images, checkpoints, cvec, dropped_tokens,
                                                    gdsf_ ? &had_sup : nullptr, gdsf_ ? &sup_hits : nullptr
#ifdef STRATA_WITH_LOOP
                                                    , loop_key
#endif
#if defined(STRATA_Q4_LITE)
                                                    , taken
#endif
                                                    , cache_salt
                                                    );
        if (gdsf_ && had_sup && !ids.empty()) {
            TakenHint hint;
            hint.valid = true;
            hint.cvec = cvec;
#ifdef STRATA_WITH_LOOP
            hint.loop_key = loop_key;
#endif
            hint.live_len = ids.size();
            hint.live_hash = token_prefix_hash(ids, hint.live_len, images);
            hint.hits = sup_hits;
            taken_ring_[taken_head_] = hint;
            taken_head_ = (taken_head_ + 1u) % taken_ring_.size();
        }
        return dropped;
    }
    // A batch slot's chain holds one checkpoint (the one its admission copied in), while the main session's parked copy of the same
    // conversation keeps the whole chain - the root checkpoint at the end of an agent's system prompt and tools among them, the one its
    // next conversations borrow (borrows()).  Parking the slot (#2526) would drop that copy as superseded (#342: the slot's chain holds its
    // deepest checkpoint) and the root with it: every sibling then reads the shared prefix again (#4420, 0.2.6 -> 0.2.7: 323 ms -> 4130 ms
    // for a 5 K-token prefix).  True when drop_superseded(ids, images, checkpoints, cvec) would drop an entry that has a checkpoint the
    // given chain does not hold.  Nothing is changed.
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           uint64_t loop_key = 0, const std::string& cache_salt = {}) const {
#else
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           const std::string& cache_salt = {}) const {
#endif
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.cache_salt != cache_salt) continue;
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key || (guarded_ != 0 && serials_[i] == guarded_) ||
#else
            if (e.cvec != cvec || (guarded_ != 0 && serials_[i] == guarded_) ||
#endif
                !((deepest && !deepest->ids.empty() && held(*deepest)) ||
                  conversation_rewritten_tail_held(e, ids, images, checkpoints)))
                continue;
            for (const auto& c : e.checkpoints)
                if (!held(c)) return true;
        }
        return false;
    }
    size_t superseded() const { return superseded_; }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t loop_key = 0, const std::string& cache_salt = {}) const {
#else
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                const std::string& cache_salt = {}) const {
#endif
        size_t longest = 0;
        for (const auto& e : entries_) {
            if (e.cache_salt != cache_salt) continue;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            bool holds = deepest && !deepest->ids.empty() && deepest->ids == ids && deepest->imgs == images;
            for (const auto& k : checkpoints)
                if (deepest && !deepest->ids.empty() && !holds && k.ids == deepest->ids && k.imgs == deepest->imgs) holds = true;
            if (holds) longest = std::max(longest, deepest->ids.size());
            else if (live_extended_by(e, ids, images)) longest = std::max(longest, e.live.ids.size());   // (no checkpoint chain to report)
        }
        return longest;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        if (image.mongrel_kv_isolated) return false;
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        bool had_sup = false;
        uint32_t sup_hits = 0;
#ifdef STRATA_WITH_LOOP
        drop_superseded_impl(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr,
                             &had_sup, &sup_hits, image.loop_key, image.cache_salt);
#else
        drop_superseded_impl(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr,
                             &had_sup, &sup_hits, image.cache_salt);
#endif
#ifdef STRATA_Q4_LITE
        // (a side request's conversation evicts only what make_room_aside allows; every other conversation follows the usual order)
        if (!(image.aside ? make_room_aside(n, image.live.ids.size()) : make_room(n, held))) return false;
#else
        if (!make_room(n, held)) return false;
#endif
        // Published as one transaction (upstream PR #5530, aktalascloud d2fb1b9e4c), as put_exchanged below: the serial goes
        // first and is undone when the image's push throws; the image moves last (a deque's push_back has no effect when its
        // allocation throws, so the caller keeps its image); next_serial_ advances only when both are in.  Before, a bad_alloc
        // in serials_.push_back after entries_.push_back left entries_ and serials_ out of step (find / index_of / guard then
        // read the wrong entry) with the image already moved.  Same state as before on success.
        serials_.push_back(next_serial_);
        try { entries_.push_back(std::move(image)); }
        catch (...) { serials_.pop_back(); throw; }
        ++next_serial_;
        bytes_ += n;
        if (gdsf_) stamp_gdsf(entries_.back(), had_sup, sup_hits);
        return true;
    }

    // Exchange publication must finish every fallible step before removing old entries.
    bool put_exchanged(SavedConversation&& image, size_t held = 0) {
        if (image.mongrel_kv_isolated) return false;
        const size_t n = image.bytes();
        if (!can_fit(n, held)) return false;
        static_assert(std::is_nothrow_move_constructible_v<SavedConversation> &&
                      std::is_nothrow_move_assignable_v<SavedConversation>);
        serials_.push_back(next_serial_);
        try { entries_.push_back(std::move(image)); }
        catch (...) { serials_.pop_back(); throw; }
        // Keep the payload outside the deque: erasing an old entry can move its
        // remaining elements. An entry without checkpoints cannot supersede itself.
        SavedConversation staged = std::move(entries_.back());
        entries_.back().checkpoints.clear();
        try { trim_pool(held + n); }
        catch (...) {
            entries_.pop_back(); serials_.pop_back();
            image = std::move(staged);
            throw;
        }
        bool had_sup = false;
        uint32_t sup_hits = 0;
#ifdef STRATA_WITH_LOOP
        drop_superseded_impl(staged.live.ids, staged.live.imgs, staged.checkpoints, staged.cvec, nullptr,
                             &had_sup, &sup_hits, staged.loop_key, staged.cache_salt);
#else
        drop_superseded_impl(staged.live.ids, staged.live.imgs, staged.checkpoints, staged.cvec, nullptr,
                             &had_sup, &sup_hits, staged.cache_salt);
#endif
        if (gdsf_) stamp_gdsf(staged, had_sup, sup_hits);
        entries_.back() = std::move(staged);
        ++next_serial_;
        bytes_ += n;
        return true;
    }

private:
    struct TakenHint {
        bool valid = false;
        bool cvec = true;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        size_t live_len = 0;
        uint64_t live_hash = 0;
        size_t deep_len = 0;
        uint64_t deep_hash = 0;
        uint32_t hits = 0;
    };

    // O(1)-bounded prefix fingerprint (<= 128 token probes regardless of prompt length) covering head,
    // strided interior, and exact tail of [0..len), so continuations match while siblings sharing a shorter
    // system prompt diverge at the tail.
    static uint64_t token_prefix_hash(const std::vector<int32_t>& ids, size_t len,
                                      const std::vector<ConversationImageKey>& imgs) noexcept {
        uint64_t h = UINT64_C(14695981039346656037) ^ static_cast<uint64_t>(len);
        auto mix = [&](uint64_t v) noexcept { h ^= v; h *= UINT64_C(1099511628211); };
        const size_t head = len < size_t{32} ? len : size_t{32};
        for (size_t i = 0; i < head; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        const size_t tail_start = len > size_t{64} ? (len - size_t{64}) : head;
        if (tail_start > head) {
            const size_t span = tail_start - head;
            const size_t step = span > size_t{32} ? (span / size_t{32}) : size_t{1};
            for (size_t i = head, probes = 0; i < tail_start && probes < size_t{32}; i += step, ++probes)
                mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        }
        for (size_t i = tail_start; i < len; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        size_t img_probes = 0;
        for (const auto& im : imgs) {
            if (im.start >= static_cast<int64_t>(len)) continue;
            mix(static_cast<uint64_t>(im.start) ^ im.hash);
            if (++img_probes >= size_t{16}) break;
        }
        return h;
    }

    void record_taken(const SavedConversation& out) noexcept {
        if (out.live.ids.empty()) return;
        TakenHint hint;
        hint.valid = true;
        hint.cvec = out.cvec;
#ifdef STRATA_WITH_LOOP
        hint.loop_key = out.loop_key;
#endif
        hint.live_len = out.live.ids.size();
        hint.live_hash = token_prefix_hash(out.live.ids, hint.live_len, out.live.imgs);
        // Only record a deepest checkpoint when the chain has >= 2 checkpoints so a single shared root
        // checkpoint cannot falsely grant reuse credit to an unrelated sibling conversation.
        if (out.checkpoints.size() >= 2) {
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : out.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (deepest && !deepest->ids.empty()) {
                hint.deep_len = deepest->ids.size();
                hint.deep_hash = token_prefix_hash(deepest->ids, hint.deep_len, deepest->imgs);
            }
        }
        hint.hits = out.gdsf_hits;
        taken_ring_[taken_head_] = hint;
        taken_head_ = (taken_head_ + 1u) % taken_ring_.size();
    }

    void stamp_gdsf(SavedConversation& entry, bool had_sup, uint32_t sup_hits) noexcept {
        bool reused = had_sup;
        uint32_t base_hits = sup_hits;
        if (!entry.live.ids.empty()) {
            for (auto& h : taken_ring_) {
                if (!h.valid || h.cvec != entry.cvec) continue;
#ifdef STRATA_WITH_LOOP
                if (h.loop_key != entry.loop_key) continue;
#endif
                bool match = (entry.live.ids.size() >= h.live_len &&
                              token_prefix_hash(entry.live.ids, h.live_len, entry.live.imgs) == h.live_hash);
                if (!match && h.deep_len > 0 && entry.live.ids.size() >= h.deep_len) {
                    match = (token_prefix_hash(entry.live.ids, h.deep_len, entry.live.imgs) == h.deep_hash);
                }
                if (match) {
                    reused = true;
                    if (h.hits > base_hits) base_hits = h.hits;
                    h.valid = false;
                }
            }
        }
        entry.gdsf_hits = reused ? (base_hits < 8u ? base_hits + 1u : 8u) : 0u;
        entry.gdsf_touched = ++tick_;
    }

    double gdsf_score(size_t idx, bool by_bytes) const noexcept {
        const auto& e = entries_[idx];
        const size_t live_len = e.live.ids.size();
        size_t covered = 0;
        if (live_len > 0) {
            const int32_t first_tok = e.live.ids.front();
            for (size_t j = 0; j < entries_.size(); ++j) {
                if (j == idx) continue;
                const auto& o = entries_[j];
                if (o.cache_salt != e.cache_salt) continue;
#ifdef STRATA_WITH_LOOP
                if (o.cvec != e.cvec || o.loop_key != e.loop_key) continue;
#else
                if (o.cvec != e.cvec) continue;
#endif
                auto cover_with = [&](const ConversationCheckpoint& c) {
                    if (c.ids.empty() || c.ids.size() <= covered || c.ids.front() != first_tok) return;
                    if (conversation_covers(c, e.live.ids, e.live.imgs)) {
                        covered = live_len;
                        return;
                    }
                    const int64_t p = conversation_prefix(c, e.live.ids, e.live.imgs);
                    if (p > 0 && static_cast<size_t>(p) > covered) covered = static_cast<size_t>(p);
                };
                cover_with(o.live);
                if (covered >= live_len) break;
                for (const auto& c : o.checkpoints) {
                    cover_with(c);
                    if (covered >= live_len) break;
                }
                if (covered >= live_len) break;
            }
        }
        const size_t uniq = live_len > covered ? (live_len - covered) : 0;
        const double prefill_ms = uniq > 0 ? (95.0 + 0.0585 * static_cast<double>(uniq)) : 1.0;
        const uint32_t hits = e.gdsf_hits < 8u ? e.gdsf_hits : 8u;
        const double reuse_mult = 1.0 + 0.5 * static_cast<double>(hits);
        const double gamma = hits >= 1u ? 0.90 : 0.60;
        const uint64_t age = tick_ >= e.gdsf_touched ? (tick_ - e.gdsf_touched) : 0;
        const uint64_t age_cap = hits >= 1u ? uint64_t{512} : uint64_t{256};
        const uint64_t clamped_age = age < age_cap ? age : age_cap;
        double score = prefill_ms * reuse_mult * std::pow(gamma, static_cast<double>(clamped_age));
        if (by_bytes) {
            const size_t b = e.bytes();
            const double mib = static_cast<double>(b > size_t{1024} ? b : size_t{1024}) / 1048576.0;
            score /= mib;
        }
        return score;
    }

    size_t pick_victim(bool by_bytes) const noexcept {
#ifdef STRATA_Q4_LITE
        // Side requests' conversations go first, even when another one is older: parking them must not cost any other
        // conversation its place.
        // Without one in the cache, the choice below is what it always was.
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].aside && !sticky(i)) return i;
#endif
        size_t best_idx = SIZE_MAX;
        double best_score = 0.0;
        uint64_t best_touched = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].pinned() || sticky(i)) continue;
            if (!gdsf_) return i;
            const double score = gdsf_score(i, by_bytes);
            if (best_idx == SIZE_MAX || score < best_score ||
                (score == best_score && entries_[i].gdsf_touched < best_touched)) {
                best_idx = i;
                best_score = score;
                best_touched = entries_[i].gdsf_touched;
            }
        }
        if (best_idx != SIZE_MAX) return best_idx;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!sticky(i)) return i;
        return SIZE_MAX;
    }

    size_t drop_superseded_impl(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                std::vector<size_t>* dropped_tokens, bool* had_dropped, uint32_t* max_hits
#ifdef STRATA_WITH_LOOP
                                , uint64_t loop_key = 0
#endif
#if defined(STRATA_Q4_LITE)
                                , std::vector<Taken>* taken = nullptr
#endif
                                , const std::string& cache_salt = {}) {
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            if (e.cache_salt != cache_salt) { ++i; continue; }
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
#ifdef STRATA_WITH_LOOP
            if (e.cvec == cvec && e.loop_key == loop_key && !(guarded_ != 0 && serials_[i] == guarded_) &&
#else
            if (e.cvec == cvec && !(guarded_ != 0 && serials_[i] == guarded_) &&
#endif
                ((deepest && !deepest->ids.empty() && held(*deepest)) || live_extended_by(e, ids, images) ||
                 conversation_rewritten_tail_held(e, ids, images, checkpoints))) {
                if (dropped_tokens) dropped_tokens->push_back(e.live.ids.size());
                if (had_dropped) *had_dropped = true;
                if (max_hits && e.gdsf_hits > *max_hits) *max_hits = e.gdsf_hits;
#if defined(STRATA_Q4_LITE)
                const size_t n = e.bytes();
                if (taken) taken->emplace_back(serials_[i], std::move(entries_[i]));
                bytes_ -= n;
                erase(i);
                ++dropped;
                ++superseded_;
#else
                bytes_ -= e.bytes();
                erase(i);
                ++dropped;
#endif
                continue;
            }
            ++i;
        }
#if !defined(STRATA_Q4_LITE)
        superseded_ += dropped;
#endif
        return dropped;
    }

    // gives the pool's idle bytes back as far as images + idle + `incoming` would pass the budget (images alone never
    // need more than the loop in make_room leaves them)
    void trim_pool(size_t incoming_and_held) {
        if (pool_ == nullptr) return;
        const size_t total = bytes() + pool_->idle_bytes();
        if (incoming_and_held > budget_ || total > budget_ - incoming_and_held) pool_->shrink(total - (budget_ - std::min(budget_, incoming_and_held)));
    }
    // evict_oldest() without handing the memory back (make_room's loop)
    bool drop_oldest(bool by_bytes = false) {
        // the oldest (or lowest GDSF-score when STRATA_CONV_CACHE_GDSF=1) entry that holds no pinned shared prefix
        // and is not the guarded (borrowed) donor; else the oldest pinned entry that is neither the newest pinned
        // one nor the donor (#2255)
        const size_t i = pick_victim(by_bytes);
        if (i == SIZE_MAX) return false;
#ifdef STRATA_Q4_LITE
        drop_at(i);
        return true;
    }
    // Evicts entry i, whoever chose it (drop_oldest and make_room_aside), and hands it to the sink when there is one.
    void drop_at(size_t i) {
        bytes_ -= entries_[i].bytes();
        SavedConversation victim = sink_ ? std::move(entries_[i]) : SavedConversation{};
        erase(i);
        ++evictions_;
        if (sink_) sink_(std::move(victim));   // (its RAM is freed when the sink is done with it)
    }
#else
        bytes_ -= entries_[i].bytes();
        SavedConversation victim = sink_ ? std::move(entries_[i]) : SavedConversation{};
        erase(i);
        ++evictions_;
        if (sink_) sink_(std::move(victim));   // (its RAM is freed when the sink is done with it)
        return true;
    }
#endif
    // #2255: the newest parked conversation that holds a pinned shared prefix stays, so the prefix stays findable.
    // Older holders may go after every unpinned conversation: a client that pins its prompt on every request (an
    // agent, a voice assistant) otherwise fills every slot with pinned conversations and nothing is parked again.
    size_t newest_pinned() const noexcept {
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].pinned()) return i;
        return SIZE_MAX;
    }
    bool sticky(size_t i) const noexcept {
        return (entries_[i].pinned() && i == newest_pinned()) || (guarded_ != 0 && serials_[i] == guarded_);
    }
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t) index);
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0, borrowed_ = 0;
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    std::deque<SavedConversation> entries_; // least recently active first
    std::deque<uint64_t> serials_;          // entries_[i]'s identity, never reused
    uint64_t next_serial_ = 1, guarded_ = 0, last_guarded_ = 0;
    bool guard_blocked_ = false;
    bool gdsf_ = false;                     // STRATA_CONV_CACHE_GDSF=1 (opt-in constraint-aware GDSF eviction)
    uint64_t tick_ = 0;
    size_t taken_head_ = 0;
    std::array<TakenHint, 16> taken_ring_{};
    ConversationKvReuse reuse_;
    SegmentPoolBudget* pool_ = nullptr;   // STRATA_PARK_SEGPOOL_MIB (not owned)
    std::function<void(SavedConversation&&)> sink_;   // P2: where an evicted conversation goes (set_evict_sink)
};

#if defined(STRATA_Q4_LITE)
/// The parked copies a new snapshot of the same conversation supersedes, out of the cache while it is decided where the snapshot
/// goes, so the cache and its budget are as if they had been dropped.  release() drops them: the snapshot is safe (on the SSD
/// tier or in RAM), or it needs their memory (make_way).  Without it they go back to their place.
class SupersededCopies {
public:
    explicit SupersededCopies(ConversationCache& cache) : cache_(cache) {}
    SupersededCopies(const SupersededCopies&) = delete;
    SupersededCopies& operator=(const SupersededCopies&) = delete;
    ~SupersededCopies() { for (auto& c : copies_) try { cache_.restore(std::move(c)); } catch (...) {} }
    void take(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
              const std::vector<ConversationCheckpoint>& checkpoints, bool cvec, std::vector<size_t>* tokens = nullptr,
              uint64_t loop_key = 0) {
#ifdef STRATA_WITH_LOOP
        (void) cache_.drop_superseded(ids, images, checkpoints, cvec, tokens, loop_key, &copies_);
#else
        (void) loop_key;
        (void) cache_.drop_superseded(ids, images, checkpoints, cvec, tokens, &copies_);
#endif
    }
    std::optional<uint64_t> without(std::optional<uint64_t> available) const {
        if (available) for (const auto& c : copies_) *available += c.second.bytes();
        return available;
    }
    template <class Safe>
    bool make_way(std::optional<uint64_t> available, uint64_t need, Safe safe, size_t* released) {
        if (available && *available >= need) return true;
        const auto most = without(available);
        if (!most || *most < need || !safe()) return false;
        *released = release();
        return true;
    }
    size_t release() { return std::exchange(copies_, {}).size(); }
    size_t size() const { return copies_.size(); }

private:
    ConversationCache& cache_;
    std::vector<ConversationCache::Taken> copies_;
};
#endif

} // namespace strata::core
