// The session streaming staging (spec 2026-12-18-session-streaming-design.md §1b): the pinned
// ring the session-file streaming reader and writer share — allocated once, page-locked for
// the DMA into the VRAM pool cells, and joined against the background park/checkpoint copies
// before it stages (an in-flight async copy and a streaming restore never hold the same
// buffer). Device-free by design: the allocation, deallocation and join hooks are INJECTED —
// the engine binds cudaMallocHost/cudaFreeHost (the park-async pattern,
// conversation_snapshot.cpp's two cudaMallocHost pieces) and
// conversation_park_join/conversation_checkpoint_join; the CPU tests bind aligned_alloc/free
// and counters (the segment-pool test's fake-OS pattern). No VRAM staging exists on this
// path by design: the VRAM cells ARE the pre-sized destination (the pool is sized at load;
// a restore refills cells that already exist).
#pragma once

#include "strata/core/conversation_memory.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace strata::core {

struct SessionState;      // session.hpp: the mark is host bookkeeping on the carves
struct ConversationCheckpoint;   // conversation_cache.hpp
class ConversationCache;         // conversation_cache.hpp

struct SessionStreamConfig {
    uint64_t piece_bytes = 16ull << 20;   // the format's segment size — the ring's piece
    int pieces = 2;                       // ping-pong: one piece reads while the other is held
    bool enabled = true;                  // STRATA_SESSION_STREAM; false = the whole-image path
};

// STRATA_SESSION_STREAM — the escape hatch (spec §5): unset keeps the default (on); "0" or
// "off" (case-insensitive) disables it and the whole-image path serves; an unparseable value
// keeps the default and notes itself on stderr. The hatch is the production parity oracle:
// the same file restores byte-identically through either path.
SessionStreamConfig session_stream_config_from_env();

struct SessionStreamHooks {
    bool (*alloc)(void** ptr, uint64_t bytes);   // cudaMallocHost in the engine
    void (*dealloc)(void* ptr);                  // cudaFreeHost in the engine
    void (*join_park)();                         // conversation_park_join
    void (*join_ckpt)();                         // conversation_checkpoint_join
};

class SessionStreamStaging {
public:
    SessionStreamStaging() = default;
    ~SessionStreamStaging() { release(); }
    SessionStreamStaging(const SessionStreamStaging&) = delete;
    SessionStreamStaging& operator=(const SessionStreamStaging&) = delete;

    // The ring: pieces x piece_bytes, each through hooks.alloc. A failed piece frees the
    // pieces already taken and leaves the staging empty (re-allocatable).
    bool allocate(uint64_t piece_bytes, int pieces, const SessionStreamHooks& hooks, std::string& error);

    // Join before staging (the ownership rule, spec §1b): both hooks, once each; the joins
    // themselves no-op when nothing is in flight, so calling again is safe.
    void join_async();

    uint8_t* buffer(int i) const;               // nullptr when out of range or the piece is marked busy
    bool busy(int i) const { return i >= 0 && i < pieces_ && busy_[i]; }
    void mark(int i, bool b);                   // a marked piece is never handed out (writer holds it)
    uint64_t piece_bytes() const { return piece_bytes_; }
    int pieces() const { return pieces_; }
    bool allocated() const { return host_[0] != nullptr || host_[1] != nullptr; }
    void release();

private:
    void* host_[2]{};
    uint64_t piece_bytes_ = 0;
    int pieces_ = 0;
    bool busy_[2]{false, false};
    SessionStreamHooks hooks_{};
};

// ---- the abort-to-watermark mark (spec 2026-12-18-session-streaming-design.md §2) ----------------
// Captured AFTER the switch's own eviction (the outgoing conversation's cells leaving is part of
// the SWITCH, not of the restore — an abort does not resurrect them) and BEFORE the first pool
// write.  An abort returns every carve's watermark to the captured value (direct assignment — the
// only direction a low-water mark cannot go by itself) and re-truncates any shared-KV binding to
// the mark's point, releasing the partial restore's pages.  The pools' partial bytes stay: the
// restored watermark is what un-trusts them, and the conversation continues as a cold prefill.
struct SessionRestoreMark {
    std::vector<int64_t> kv_first_dirty;   // one snapshot per carve, in the sessions' order
    int64_t shared_truncate_cells = 0;     // truncate every binding back to here on abort (the
                                           // switch's own eviction truncates to zero pages)
    bool has_shared_kv = false;            // any carve carried a binding (abort truncates them)
};

// `sessions` must be non-null for every entry (the handler's carves are); the abort validates and
// refuses a mark that does not describe the carves — THAT refusal is the FATAL class (the abort
// itself failed; the engine's exit message stays).
SessionRestoreMark session_restore_mark_capture(const std::vector<SessionState*>& sessions);
bool session_restore_mark_abort(const SessionRestoreMark& mark, const std::vector<SessionState*>& sessions,
                                std::string& error);

// The session-read RAM ladder, lifted from the serve handler so the streaming branch's behavior is
// testable without the serve loop: admit against the telemetry; on refusal the opt-in reclaim
// cascade — AT MOST ONCE per restore (`reclaimed`, the caller's guard across attempts: a demoted
// v3 candidate re-asks the bounded need, and the cascade must not run twice); re-probe; the final
// refusal's wording marks the path (", streaming staging" inside the parens; the whole-image line
// stays byte-identical).  `sample` injects the first probe's telemetry (the handler binds
// sample_host_memory; the test binds a chosen reading); `reprobe` the RAM probe of the reclaim
// ladder's internal steps and of the final re-probe (empty = available_host_bytes, as today).  The checks/conversations/tail_ckpt_len are the reclaim targets
// (the chain's own checkpoints from the back, the oldest unpinned parked conversations, the
// retained K/V reuse — never the live device state).
bool session_read_admit(uint64_t need, uint64_t floor, bool reclaim_enabled, bool streaming, bool& reclaimed,
                        std::vector<ConversationCheckpoint>& checks, ConversationCache& conversations,
                        int64_t& tail_ckpt_len, const std::function<std::optional<HostMemoryReading>()>& sample,
                        const std::function<std::optional<uint64_t>()>& reprobe, std::string& why);

} // namespace strata::core