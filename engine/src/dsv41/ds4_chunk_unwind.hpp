#pragma once
// Cleanroom abortable host-side chunk sync and primary error selection for multi-GPU dsv41 prompt runs.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::ds4::chunk_unwind {

inline constexpr const char* kPeerAbortErr = "chunk run aborted due to peer device error";
inline constexpr unsigned kSyncPoisonSeq = 0x7fffffffu;

// Synchronized host access to 32-bit sync flag words allocated in host-mapped device memory
// (e.g. cudaHostAllocMapped). Uses lock-free atomic operations so concurrent host readers/writers
// are data-race-free under C++20 / ThreadSanitizer while remaining compatible with device-side
// system-scope reads and writes to the same pinned words.
inline unsigned load_flag_word(const unsigned* flag) noexcept {
#if defined(_MSC_VER)
    return static_cast<unsigned>(
        _InterlockedOr(reinterpret_cast<volatile long*>(const_cast<unsigned*>(flag)), 0));
#elif defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(flag, __ATOMIC_ACQUIRE);
#else
    return std::atomic_ref<unsigned>(*const_cast<unsigned*>(flag)).load(std::memory_order_acquire);
#endif
}

inline void store_flag_word(unsigned* flag, unsigned value) noexcept {
#if defined(_MSC_VER)
    _InterlockedExchange(reinterpret_cast<volatile long*>(flag), static_cast<long>(value));
#elif defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(flag, value, __ATOMIC_RELEASE);
#else
    std::atomic_ref<unsigned>(*flag).store(value, std::memory_order_release);
#endif
}

// Poll `*flag >= seq` (signed wrap-safe difference) while observing `aborted`.
// Returns true iff `*flag >= seq` was observed with `aborted == false`.
// Returns false promptly whenever `aborted` becomes true so peer threads unwind instead of hanging.
inline bool host_wait_at_least_abortable(const unsigned* flag, unsigned seq,
                                         const std::atomic<bool>& aborted) {
    if (flag == nullptr) return !aborted.load(std::memory_order_acquire);
    for (int spin = 0; static_cast<int>(load_flag_word(flag) - seq) < 0; ++spin) {
        if (aborted.load(std::memory_order_acquire)) return false;
        if (spin < 1000) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return !aborted.load(std::memory_order_acquire);
}

// Atomically claim the single-writer poison token for the current chunk run.
// Returns true to at most one failing worker per run; all subsequent callers observe false.
inline bool claim_poison_writer(std::atomic<bool>& poison_claimed) noexcept {
    return !poison_claimed.exchange(true, std::memory_order_acq_rel);
}

// Poison a host-mapped sync flag array so any already-queued device-side wait_flags/xfer_get
// kernels satisfy `(int)(flag - seq) >= 0` and drain cleanly instead of spinning indefinitely.
inline void poison_flag_words(unsigned* ptr, size_t count) noexcept {
    if (ptr == nullptr) return;
    for (size_t i = 0; i < count; ++i) store_flag_word(ptr + i, kSyncPoisonSeq);
}

// Reset a host-mapped sync flag array back to zero after all worker threads and device streams
// have drained, restoring clean state for subsequent chunk runs.
inline void reset_flag_words(unsigned* ptr, size_t count) noexcept {
    if (ptr == nullptr) return;
    for (size_t i = 0; i < count; ++i) store_flag_word(ptr + i, 0u);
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
