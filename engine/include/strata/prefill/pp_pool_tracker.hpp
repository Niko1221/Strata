// include/strata/prefill/pp_pool_tracker.hpp - Touched-byte & staging-slot tracker for borrowed ExpertCache loans.
//
// Invariant (learned from NemoChonk 0.1.88 / #10519):
// When Prefill borrows tail slots of ExpertCache for its workspace and staging ring, EVERY single write into the
// borrowed region (workspace buffers, layer-major super-chunk buffers, and every staging slot written by the inline
// issuer, threaded issuer, routed-stream issuer, staged walk, or layer-major double-buffered readahead) MUST be
// recorded before the DMA or kernel runs.
//
// On restore (normal prompt end, chunk switch, STOP/cancel, error, or reset), any lent ExpertCache slot whose byte
// range [rel_lo, rel_hi) does NOT overlap any written workspace range or written staging slot is guaranteed untouched
// and can be restored to host_res with ZERO PCIe H2D copy. Any slot that overlaps a written range (or whenever the
// tracker was marked conservatively all-dirty) MUST be restored from host RAM/source.
//
// Pure header-only (no GPU dependency) so all boundary, threading, and partial-restore invariants are unit-tested on CPU.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace strata::prefill {

class PpPoolTracker {
public:
    static constexpr int kMaxTrackedSlots = 2048;

    PpPoolTracker() = default;

    /// Arm tracking for a borrowed region of `borrow_cap` bytes:
    ///   - `[ws_lo, ws_hi)` is the pre-ring workspace range (relative to borrow_base),
    ///   - `[post_lo, post_hi)` is the post-ring workspace range (relative to borrow_base),
    ///   - `ring_off` is the byte offset of staging slot 0 (relative to borrow_base),
    ///   - `slot_stride` is the byte stride of each staging slot (256-B aligned MAXBLOB),
    ///   - `ring_count` is the number of staging slots carved inside the borrowed region.
    /// Initially nothing is marked written until `note_workspace_active()`, `note_extra_range()`, or `note_stg_slot()` runs.
    void configure(uint64_t borrow_cap, uint64_t ws_lo, uint64_t ws_hi,
                   uint64_t post_lo, uint64_t post_hi,
                   uint64_t ring_off, uint64_t slot_stride, int ring_count) {
        borrow_cap_ = borrow_cap;
        ws_lo_ = ws_lo;
        ws_hi_ = ws_hi;
        post_lo_ = post_lo;
        post_hi_ = post_hi;
        ring_off_ = ring_off;
        slot_stride_ = slot_stride;
        ring_count_ = std::clamp(ring_count, 0, kMaxTrackedSlots);
        configured_ = (borrow_cap > 0);
        kv_plane_bytes_ = 0;
        reset_dirty();
    }

    // Optional streamed INT8 K/V planes in the post-ring allocation. Other post-ring data, including scales
    // and padding, remains fully dirty. The two disjoint ranges must be inside this exact borrowed layout.
    void configure_kv_planes(uint64_t k, uint64_t v, uint64_t bytes) {
        kv_plane_bytes_ = 0;
        if (!configured_ || ws_dirty_.load(std::memory_order_acquire) || bytes == 0 ||
            k < post_lo_ || v <= k || v >= post_hi_ || post_hi_ > borrow_cap_ ||
            bytes > v - k || bytes > post_hi_ - v) return;
        kv_k_ = k;
        kv_v_ = v;
        kv_plane_bytes_ = bytes;
    }

    bool tracks_kv_planes() const { return kv_plane_bytes_ != 0; }

    /// Clear dirty marks after all lent slots have been restored or before a fresh run on the same layout.
    void reset_dirty() {
        all_dirty_.store(false, std::memory_order_release);
        ws_dirty_.store(false, std::memory_order_release);
        extra_lo_.store(UINT64_MAX, std::memory_order_release);
        extra_hi_.store(0, std::memory_order_release);
        kv_used_.store(0, std::memory_order_release);
        stg_used_hi_.store(0, std::memory_order_release);
        for (int i = 0; i < ring_count_; ++i) stg_touched_[(size_t) i].store(0, std::memory_order_relaxed);
    }

    /// Mark the entire borrowed region dirty conservatively (e.g. hybrid borrow_spill, unconfigured layout, or unknown write).
    void mark_all_dirty() {
        all_dirty_.store(true, std::memory_order_release);
    }

    /// Record that the pre-ring and post-ring workspace buffers carved by `carve()` have been written.
    void note_workspace_active(uint64_t kv_prefix_bytes = UINT64_MAX) {
        // Track the high-water mark across every run in the same loan. A caller without a proven upper
        // bound (e.g. a multi-segment or layer-major run) irrevocably dirties both planes for this loan.
        if (kv_plane_bytes_ != 0) {
            const uint64_t hi = std::min(kv_plane_bytes_, kv_prefix_bytes);
            uint64_t old = kv_used_.load(std::memory_order_relaxed);
            while (hi > old && !kv_used_.compare_exchange_weak(old, hi, std::memory_order_release, std::memory_order_relaxed)) {}
        }
        ws_dirty_.store(true, std::memory_order_release);
    }

    /// Record an extra dynamic write range `[rel_lo, rel_hi)` inside the borrowed tail (e.g., layer-major super-chunk).
    void note_extra_range(uint64_t rel_lo, uint64_t rel_hi) {
        if (rel_hi <= rel_lo) return;
        uint64_t cur_lo = extra_lo_.load(std::memory_order_relaxed);
        while (rel_lo < cur_lo && !extra_lo_.compare_exchange_weak(cur_lo, rel_lo, std::memory_order_release, std::memory_order_relaxed)) {}
        uint64_t cur_hi = extra_hi_.load(std::memory_order_relaxed);
        while (rel_hi > cur_hi && !extra_hi_.compare_exchange_weak(cur_hi, rel_hi, std::memory_order_release, std::memory_order_relaxed)) {}
    }

    /// CRITICAL INVARIANT (`pp_note_stg_slot`): MUST be called before every write to staging slot `slot`.
    /// Lock-free and safe from both the background `issuer` thread and the main compute thread.
    inline void note_stg_slot(int slot) {
        if (slot < 0) return;
        if (slot >= ring_count_) {
            // A slot index at or past the borrowed ring belongs either to ring_room (external memory, safe to ignore)
            // or an out-of-range write; only mark dirty if ring_count_ == 0 and unconfigured.
            if (!configured_) mark_all_dirty();
            return;
        }
        stg_touched_[(size_t) slot].store(1, std::memory_order_release);
        const int want = slot + 1;
        int cur = stg_used_hi_.load(std::memory_order_relaxed);
        while (want > cur && !stg_used_hi_.compare_exchange_weak(cur, want, std::memory_order_release, std::memory_order_relaxed)) {}
    }

    int stg_used_hi() const { return stg_used_hi_.load(std::memory_order_acquire); }
    bool configured() const { return configured_; }
    bool all_dirty() const { return all_dirty_.load(std::memory_order_acquire); }

    /// True if a lent ExpertCache slot spanning `[rel_lo, rel_hi)` bytes from `borrow_base` may have been written
    /// and therefore MUST be restored from host RAM/source. False guarantees the slot is 100% untouched.
    bool slot_touched(uint64_t rel_lo, uint64_t rel_hi) const {
        if (rel_hi <= rel_lo) return false;
        if (!configured_ || all_dirty_.load(std::memory_order_acquire)) return true;
        if (ws_dirty_.load(std::memory_order_acquire)) {
            if (rel_lo < ws_hi_ && rel_hi > ws_lo_) return true;
            if (post_hi_ > post_lo_ && rel_lo < post_hi_ && rel_hi > post_lo_) {
                if (kv_plane_bytes_ == 0) return true;
                const uint64_t hi = kv_used_.load(std::memory_order_acquire);
                // A slot spanning a plane boundary or partly overlapping a written page must still be refilled.
                const bool clean_k = rel_lo >= kv_k_ + hi && rel_hi <= kv_k_ + kv_plane_bytes_;
                const bool clean_v = rel_lo >= kv_v_ + hi && rel_hi <= kv_v_ + kv_plane_bytes_;
                if (!clean_k && !clean_v) return true;
            }
        }
        const uint64_t elo = extra_lo_.load(std::memory_order_acquire);
        const uint64_t ehi = extra_hi_.load(std::memory_order_acquire);
        if (ehi > elo && rel_lo < ehi && rel_hi > elo) return true;

        const int hi = stg_used_hi_.load(std::memory_order_acquire);
        if (hi > 0 && slot_stride_ > 0) {
            const uint64_t rlo = ring_off_;
            const uint64_t rhi = ring_off_ + (uint64_t) hi * slot_stride_;
            if (rel_lo < rhi && rel_hi > rlo) {
                // Fine-grained per-staging-slot check: only mark dirty if at least one overlapping staging slot was written.
                const uint64_t ov_lo = std::max(rel_lo, rlo) - rlo;
                const uint64_t ov_hi = std::min(rel_hi, rhi) - rlo;
                const int s0 = (int) (ov_lo / slot_stride_);
                const int s1 = (int) ((ov_hi - 1) / slot_stride_);
                for (int s = std::max(0, s0); s <= std::min(hi - 1, s1); ++s) {
                    if (stg_touched_[(size_t) s].load(std::memory_order_acquire) != 0) return true;
                }
            }
        }
        return false;
    }

private:
    bool configured_ = false;
    uint64_t borrow_cap_ = 0;
    uint64_t ws_lo_ = 0, ws_hi_ = 0;
    uint64_t post_lo_ = 0, post_hi_ = 0;
    uint64_t ring_off_ = 0, slot_stride_ = 0;
    int ring_count_ = 0;
    uint64_t kv_k_ = 0, kv_v_ = 0, kv_plane_bytes_ = 0;
    std::atomic<uint64_t> kv_used_{0};
    std::atomic<bool> all_dirty_{true};
    std::atomic<bool> ws_dirty_{false};
    std::atomic<uint64_t> extra_lo_{UINT64_MAX};
    std::atomic<uint64_t> extra_hi_{0};
    std::atomic<int> stg_used_hi_{0};
    std::atomic<uint8_t> stg_touched_[kMaxTrackedSlots]{};
};

}  // namespace strata::prefill
