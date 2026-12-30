#pragma once
// Cleanroom abortable host-side chunk sync and primary error selection for multi-GPU dsv41 prompt runs.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

namespace strata::ds4::chunk_unwind {

inline constexpr const char* kPeerAbortErr = "chunk run aborted due to peer device error";
inline constexpr unsigned kSyncPoisonSeq = 0x7fffffffu;

// Poll `*flag >= seq` (signed wrap-safe difference) while observing `aborted`.
// Returns true iff `*flag >= seq` was observed with `aborted == false`.
// Returns false promptly whenever `aborted` becomes true so peer threads unwind instead of hanging.
inline bool host_wait_at_least_abortable(const unsigned* flag, unsigned seq,
                                         const std::atomic<bool>& aborted) {
    if (flag == nullptr) return !aborted.load(std::memory_order_acquire);
    for (int spin = 0; (int) (*(volatile const unsigned*) flag - seq) < 0; ++spin) {
        if (aborted.load(std::memory_order_acquire)) return false;
        if (spin < 1000) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return !aborted.load(std::memory_order_acquire);
}

// Poison a host-mapped sync flag array so any already-queued device-side wait_flags/xfer_get
// kernels satisfy `(int)(flag - seq) >= 0` and drain cleanly instead of spinning indefinitely.
inline void poison_flag_words(unsigned* ptr, size_t count) noexcept {
    if (ptr == nullptr) return;
    volatile unsigned* vp = ptr;
    for (size_t i = 0; i < count; ++i) vp[i] = kSyncPoisonSeq;
}

// Select the primary root-cause error from per-device error slots:
// ignores empty slots and `halted_marker`, prefers any real device error over secondary
// `peer_abort_marker` wakeups, and falls back to `peer_abort_marker` only if no primary exists.
inline std::string pick_primary_chunk_error(const std::vector<std::string>& errs,
                                            const char* halted_marker,
                                            const char* peer_abort_marker = kPeerAbortErr) {
    std::string secondary;
    for (const std::string& e : errs) {
        if (e.empty()) continue;
        if (halted_marker != nullptr && e == halted_marker) continue;
        if (peer_abort_marker != nullptr && e == peer_abort_marker) {
            if (secondary.empty()) secondary = e;
            continue;
        }
        return e;
    }
    return secondary;
}

}   // namespace strata::ds4::chunk_unwind
