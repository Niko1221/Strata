#pragma once
// Shared by RAM and disk. No model buffers, device pointers or GPU headers.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

inline bool valid_split_frontend(const char* digest) {
    return digest && std::strlen(digest) == 64 && std::strspn(digest, "0123456789abcdef") == 64;
}

// What the file is bound to: the model files it was computed with, and the engine settings that change what the
// saved bytes mean.  A read with any other identity is refused before the payload is parsed.
struct SessionFileIdentity {
    uint64_t model = 0, config = 0;
    // Split only: same settings apart from the layer cuts and resident KV.
    // Used for retention, never for authorizing a restore.
    uint64_t layout_family = 0;
    std::vector<std::string> stage_arch{};
};

// Why a session file operation failed, for the caller's answer (the server maps it to an HTTP status):
//   invalid   refused: not a session file, corrupt, another model or configuration, over this engine's limits, a
//             link, nothing to save (400; nothing changed)
//   storage   no room on the disk: the free-space preflight, or ENOSPC / EDQUOT / EFBIG (507)
//   memory    the RAM preflight refused it, or an allocation failed (503)
//   io        any other failure: permissions, read/write/flush/rename errors, a missing folder (500)
enum class SessionError { none, invalid, storage, memory, io };
const char* session_error_name(SessionError e);
struct SessionStatus {
    SessionError error = SessionError::none;
    // write: the new file has replaced `path` (the rename happened).  Together with a failure: the file's bytes are
    // complete and flushed, but the folder flush after the rename failed, so the new name may not survive a power loss
    bool published = false;
    // write (POSIX): this filesystem cannot flush a folder (fsync EINVAL); the save succeeded without that flush
    bool dir_flush_unsupported = false;
    // Failed write: basename of our exclusive temporary if cleanup also failed.
    std::string unremoved_temp;
    // A paired native index may fail independently of its payload. Roll back only names we published.
    bool sidecar_published = false;
};

// An immutable range of the codec's ordinary byte stream. An SPS3 index
// replaces these ranges with references, not offsets into a parent snapshot.
// A page name depends only on integers checked when adopting the index.
struct SnapshotPage {
    uint64_t offset, bytes;       // logical offset and size in the expanded stream
    uint64_t part, tokens;        // provider part and complete prefix ending here
    uint64_t owner = 0, number = 0;
    uint64_t skipped = 0;        // preceding page bytes, derived not serialized
    bool created = false;         // only used for rollback of a new file
    auto key() const { return std::pair{owner, number}; }
    std::string name() const { return "kv-" + std::to_string(owner) + "-" + std::to_string(number) + ".kv"; }
    static constexpr size_t max_bytes = 2u << 20;
};
using SnapshotPages = std::vector<SnapshotPage>;
struct SnapshotPageWriter {
    SnapshotPages& pages;
    uint64_t serial;
    // A candidate page failed byte comparison. Reserve a private replacement
    // before the codec writes it. All reservations belong to this publication.
    std::function<bool(size_t)> replace;
};

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

// The key includes the grid and the content hash. End positions come from
// the validated input, not the disk, and are only needed for checkpointing.
inline bool snapshot_boundary(const std::vector<ConversationImageKey>& images,
                              const std::vector<int64_t>& ends, int64_t at) {
    if (ends.size() != images.size()) return false;
    for (size_t i = 0; i < images.size(); ++i)
        if (images[i].start < at && at < ends[i]) return false;
    return true;
}

struct SnapshotMatch {
    size_t index = 0;
    int64_t tokens = 0;
    bool live = false;
    uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
};

// Owned metadata for a committed boundary. Payloads may use a different
// representation; providers only project tokens and image identifiers here.
struct SnapshotPrefix {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;

    bool operator==(const SnapshotPrefix&) const = default;
};

struct SnapshotIndex {
    SnapshotPrefix live;
    std::vector<SnapshotPrefix> checkpoints;
    bool cvec = false;
    uint64_t loop_key = 0;

    bool operator==(const SnapshotIndex&) const = default;
};

template<class Token, class Prefix>
int64_t conversation_prefix(const Prefix& c, const std::vector<Token>& prompt,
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

/// The conversation `e` snapshots was continued by the request whose tokens are `ids` (checkpoint chain `checks`), but not by
/// appending: a client (an agent harness) re-renders the reply the engine generated, so `e`'s live tokens agree with `ids` up to
/// a point L and differ after it, and `e`'s checkpoints deeper than L (taken in that rewritten tail) can never be a prefix of a
/// request that follows `ids`.  Then `e` adds nothing the outgoing chain does not hold when
///  - the rewritten tail is a minority of `e` (at most a quarter of its live tokens: a conversation that only shares a system
///    prompt with `e` differs after that prompt and is kept), and
///  - the deepest checkpoint of `e` that `ids` extends exists and the chain holds it (or `ids` is it): every resume `e` could
///    give a request that follows `ids` is then given by the chain, as for a deepest checkpoint held (#342).
/// Same pictures below that checkpoint; a pinned shared prefix is kept.  `e` is a SavedConversation or a spill Entry.
template<class E, class Checkpoint>
bool conversation_rewritten_tail_held(const E& e, const std::vector<int32_t>& ids,
                                      const std::vector<ConversationImageKey>& images,
                                      const std::vector<Checkpoint>& checks) {
    const size_t n = e.live.ids.size();
    if (n == 0) return false;
    for (const auto& c : e.checkpoints) {
        if constexpr (requires { c.pinned; }) if (c.pinned) return false;
    }
    const size_t lim = std::min(n, ids.size());
    size_t l = 0;
    while (l < lim && e.live.ids[l] == ids[l]) ++l;
    if (n - l > n / 4) return false;
    decltype(&e.checkpoints.front()) p = nullptr;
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

} // namespace strata::core
