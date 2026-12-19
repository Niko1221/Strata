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

#include <cstdint>
#include <string>

namespace strata::core {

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

} // namespace strata::core