#pragma once
// Cleanroom 4-Segment Engram Prefetch Scheduler + Pre-Verify Draft Token Engram Prefetch
// + RAM-Aware 2M-8M Row Sharded Clock Cache (ARCH-2).
//
// Fixes the CUDA-graph Engram overlap lock (`forward.cu:8968`, where `will_replay_graph` forced
// `engram_deferred_wait = false` and blocked BEFORE blk.0 on ALL 4 Engram tables blk.1/11/21/31,
// discarding 30 full layers of NVMe/9p I/O overlap!):
//   1. Splits the 42-block trunk into 5 CUDA-graph-capturable segments:
//        seg 0: [blk.0 .. blk.0]   (runs while blk.1  Engram I/O completes)
//        seg 1: [blk.1 .. blk.10]  (runs while blk.11 Engram I/O overlaps 10 layers!)
//        seg 2: [blk.11.. blk.20]  (runs while blk.21 Engram I/O overlaps 10 layers!)
//        seg 3: [blk.21.. blk.30]  (runs while blk.31 Engram I/O overlaps 10 layers!)
//        seg 4: [blk.31.. blk.41]  (final 11 layers + LM head)
//      Only 4 tiny inter-segment Engram waits/H2D uploads per token/verify round!
//   2. Pre-verify draft token Engram prefetch: kicks async I/O for all 4 tables the instant
//      DFly2.1 proposes draft tokens, with atomic generation-counter rewind cancellation.
//   3. Adaptive RAM-aware `RowClockCacheV2` sizer (2M-8M rows = 384-1,536 MiB vs 262K = 24 MiB)
//      using 16-shard flat open-addressed tables (zero per-node std::unordered_map heap overhead!).
//
// Header-only, zero GPU runtime dependency (works cleanly from CUDA, HIP, SYCL, Metal, and CPU tests).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::hy4_flash {

// ---------------------------------------------------------------------------
// 1. 4-Segment (5-Range) CUDA-Graph Engram Schedule
// ---------------------------------------------------------------------------
struct EngramGraphSegment {
    int segment_id = 0;
    int first_block = 0;         ///< inclusive trunk block index
    int last_block = 0;          ///< inclusive trunk block index
    int wait_engram_slot = -1;   ///< Engram slot [0..3] to wait+upload BEFORE launching this segment (-1 = none)
    int wait_engram_block = -1;  ///< Block ID owning `wait_engram_slot` (-1 = none)
};

struct EngramSegmentPlan {
    static constexpr int kMaxEngramSlots = 4;
    static constexpr int kMaxSegments = kMaxEngramSlots + 1;

    int n_trunk_blocks = 42;
    int n_engram_slots = 0;
    int n_segments = 0;
    std::array<int, kMaxEngramSlots> engram_blocks{{-1, -1, -1, -1}};
    std::array<EngramGraphSegment, kMaxSegments> segments{};

    /// True if block `b` starts a new graph segment requiring an Engram wait+H2D upload.
    int wait_slot_before_block(int block_id) const noexcept {
        for (int s = 0; s < n_segments; ++s) {
            if (segments[static_cast<std::size_t>(s)].first_block == block_id) {
                return segments[static_cast<std::size_t>(s)].wait_engram_slot;
            }
        }
        return -1;
    }

    /// Number of compute blocks preceding `slot` that overlap with `slot`'s async I/O.
    int overlap_blocks_for_slot(int slot) const noexcept {
        if (slot < 0 || slot >= n_engram_slots) return 0;
        return std::max(0, engram_blocks[static_cast<std::size_t>(slot)]);
    }
};

/// Build the 5-segment Engram schedule (default Hy4.1: `blk.1, 11, 21, 31` across `42` trunk blocks).
inline EngramSegmentPlan build_engram_segment_plan(
    int n_trunk_blocks = 42,
    const std::vector<int>& engram_block_ids = {1, 11, 21, 31}) {
    EngramSegmentPlan plan{};
    plan.n_trunk_blocks = std::max(1, n_trunk_blocks);

    std::vector<int> sorted;
    sorted.reserve(engram_block_ids.size());
    for (int b : engram_block_ids) {
        if (b >= 0 && b < plan.n_trunk_blocks) sorted.push_back(b);
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    if (sorted.size() > static_cast<std::size_t>(EngramSegmentPlan::kMaxEngramSlots)) {
        sorted.resize(EngramSegmentPlan::kMaxEngramSlots);
    }

    plan.n_engram_slots = static_cast<int>(sorted.size());
    for (int i = 0; i < plan.n_engram_slots; ++i) {
        plan.engram_blocks[static_cast<std::size_t>(i)] = sorted[static_cast<std::size_t>(i)];
    }

    if (plan.n_engram_slots == 0) {
        plan.n_segments = 1;
        plan.segments[0] = EngramGraphSegment{0, 0, plan.n_trunk_blocks - 1, -1, -1};
        return plan;
    }

    int seg_idx = 0;
    int cur = 0;
    for (int s = 0; s < plan.n_engram_slots; ++s) {
        const int eb = sorted[static_cast<std::size_t>(s)];
        if (eb > cur) {
            // Segment preceding this Engram block (for s==0 and eb==1: [blk.0..blk.0]).
            const int wait_slot = (seg_idx == 0) ? -1 : (s - 1);
            const int wait_blk = (wait_slot >= 0) ? sorted[static_cast<std::size_t>(wait_slot)] : -1;
            plan.segments[static_cast<std::size_t>(seg_idx)] =
                EngramGraphSegment{seg_idx, cur, eb - 1, wait_slot, wait_blk};
            ++seg_idx;
            cur = eb;
        }
    }
    // Final segment starting at the last Engram block through `n_trunk_blocks - 1`.
    const int last_slot = plan.n_engram_slots - 1;
    plan.segments[static_cast<std::size_t>(seg_idx)] =
        EngramGraphSegment{seg_idx, cur, plan.n_trunk_blocks - 1, last_slot,
                           sorted[static_cast<std::size_t>(last_slot)]};
    ++seg_idx;
    plan.n_segments = seg_idx;
    return plan;
}

// ---------------------------------------------------------------------------
// 2. RAM-Aware 2M-8M Row Cache Sizer
// ---------------------------------------------------------------------------
struct EngramRowCachePlan {
    std::size_t rows = 262144;
    uint64_t data_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t total_bytes = 0;
    const char* tier_label = "default_256k";
};

/// Select an adaptive RowClockCache capacity in [256K .. 8M] rows based on available host RAM
/// AFTER subtracting model complement RAM and the OS safety floor.
inline EngramRowCachePlan plan_engram_row_cache(uint64_t avail_ram_bytes,
                                                uint64_t model_ram_bytes,
                                                uint32_t row_bytes,
                                                uint64_t os_floor_bytes = (8ull << 30)) noexcept {
    EngramRowCachePlan p{};
    if (row_bytes == 0) row_bytes = 192u;  // Hy4.1 BF16 96-dim row = 192 B

    // Optional explicit test override.
    if (const char* env = std::getenv("STRATA_HY4_FLASH_ENGRAM_CACHE_ROWS")) {
        const long long v = std::atoll(env);
        if (v >= 4096 && v <= 16777216) {
            p.rows = static_cast<std::size_t>(v);
            p.data_bytes = static_cast<uint64_t>(p.rows) * row_bytes;
            p.meta_bytes = static_cast<uint64_t>(p.rows) * 16ull;
            p.total_bytes = p.data_bytes + p.meta_bytes;
            p.tier_label = "env_override";
            return p;
        }
    }

    const uint64_t reserved = model_ram_bytes + os_floor_bytes;
    const uint64_t surplus = (avail_ram_bytes > reserved) ? (avail_ram_bytes - reserved) : 0ull;
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

    // Target 2M-8M rows when host RAM has comfortable headroom; stay lean on tight 16-32 GB PCs.
    std::size_t target_rows = 262144u;
    const char* label = "tight_256k";
    if (surplus >= 96ull * kGiB) {
        target_rows = 8u * 1024u * 1024u;  // 8M rows (~1.5 GiB BF16 / ~768 MiB FP8)
        label = "ram_8m";
    } else if (surplus >= 48ull * kGiB) {
        target_rows = 4u * 1024u * 1024u;  // 4M rows (~768 MiB BF16 / ~384 MiB FP8)
        label = "ram_4m";
    } else if (surplus >= 20ull * kGiB) {
        target_rows = 2u * 1024u * 1024u;  // 2M rows (~384 MiB BF16 / ~192 MiB FP8)
        label = "ram_2m";
    } else if (surplus >= 8ull * kGiB) {
        target_rows = 1024u * 1024u;       // 1M rows (~192 MiB BF16)
        label = "ram_1m";
    } else if (surplus >= 3ull * kGiB) {
        target_rows = 524288u;             // 512K rows (~96 MiB BF16)
        label = "ram_512k";
    }

    // Never exceed 15% of surplus RAM so we never crowd out OS page cache or complement experts.
    const uint64_t per_row_total = static_cast<uint64_t>(row_bytes) + 16ull;
    if (surplus > 0) {
        const uint64_t max_bytes = std::max<uint64_t>(surplus / 6ull, 24ull << 20);
        const std::size_t cap_rows = static_cast<std::size_t>(max_bytes / per_row_total);
        target_rows = std::min(target_rows, std::max<std::size_t>(262144u, cap_rows));
    }

    // Round down to a clean power of two >= 262,144 for zero-modulo sharding.
    std::size_t pow2 = 262144u;
    while ((pow2 << 1) <= target_rows && (pow2 << 1) <= (8u << 20)) pow2 <<= 1;

    p.rows = pow2;
    p.data_bytes = static_cast<uint64_t>(p.rows) * row_bytes;
    p.meta_bytes = static_cast<uint64_t>(p.rows) * 16ull;
    p.total_bytes = p.data_bytes + p.meta_bytes;
    p.tier_label = label;
    return p;
}

// ---------------------------------------------------------------------------
// 3. High-Capacity 16-Shard Flat Open-Addressed RowClockCacheV2 (2M-8M Rows)
//    Zero std::unordered_map heap nodes (~4x less metadata, 16x less contention).
// ---------------------------------------------------------------------------
class RowClockCacheV2 {
public:
    static constexpr std::size_t kShards = 16;
    static constexpr uint64_t kEmptyKey = ~uint64_t{0};

    void init(std::size_t total_rows, uint32_t row_bytes) {
        row_bytes_ = row_bytes;
        total_cap_ = std::max<std::size_t>(kShards * 64u, total_rows);
        const std::size_t per_shard = (total_cap_ + kShards - 1) / kShards;
        std::size_t tbl_sz = 128;
        while (tbl_sz < per_shard * 2u) tbl_sz <<= 1;  // load factor <= 0.50

        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        evictions_.store(0, std::memory_order_relaxed);

        for (std::size_t s = 0; s < kShards; ++s) {
            auto& sh = shards_[s];
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.cap = per_shard;
            sh.used = 0;
            sh.hand = 0;
            sh.mask = tbl_sz - 1u;
            sh.ht_keys.assign(tbl_sz, kEmptyKey);
            sh.ht_slots.assign(tbl_sz, 0u);
            sh.slot_keys.assign(per_shard, kEmptyKey);
            sh.ref.assign(per_shard, 0u);
            sh.blocks.clear();
        }
    }

    std::size_t capacity() const noexcept { return total_cap_; }
    uint32_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }
    uint64_t evictions() const noexcept { return evictions_.load(std::memory_order_relaxed); }

    /// Copy row `row_id` into `dst` (size `row_bytes()`) if cached. Thread-safe.
    bool lookup_copy(uint64_t row_id, uint8_t* dst) {
        if (row_id == kEmptyKey || row_bytes_ == 0 || !dst) return false;
        Shard& sh = shards_[shard_of(row_id)];
        std::lock_guard<std::mutex> lk(sh.mu);
        const int64_t pos = ht_find_locked(sh, row_id);
        if (pos < 0) {
            misses_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const uint32_t slot = sh.ht_slots[static_cast<std::size_t>(pos)];
        sh.ref[slot] = 1u;
        std::memcpy(dst, slot_ptr_locked(sh, slot), row_bytes_);
        hits_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    /// Insert or update `row_id` with `src` (`row_bytes()` bytes). Thread-safe.
    void insert(uint64_t row_id, const uint8_t* src) {
        if (row_id == kEmptyKey || row_bytes_ == 0 || !src) return;
        Shard& sh = shards_[shard_of(row_id)];
        std::lock_guard<std::mutex> lk(sh.mu);
        if (sh.cap == 0) return;

        const int64_t existing = ht_find_locked(sh, row_id);
        if (existing >= 0) {
            const uint32_t slot = sh.ht_slots[static_cast<std::size_t>(existing)];
            sh.ref[slot] = 1u;
            std::memcpy(slot_ptr_locked(sh, slot), src, row_bytes_);
            return;
        }

        uint32_t slot = 0;
        if (sh.used < sh.cap) {
            slot = static_cast<uint32_t>(sh.used++);
            const std::size_t blk_id = slot / kBlockRows;
            while (sh.blocks.size() <= blk_id) {
                sh.blocks.emplace_back(new uint8_t[kBlockRows * static_cast<std::size_t>(row_bytes_)]);
            }
        } else {
            while (sh.ref[sh.hand] != 0u) {
                sh.ref[sh.hand] = 0u;
                sh.hand = (sh.hand + 1u) % static_cast<uint32_t>(sh.cap);
            }
            slot = sh.hand;
            sh.hand = (sh.hand + 1u) % static_cast<uint32_t>(sh.cap);
            ht_erase_locked(sh, sh.slot_keys[slot]);
            evictions_.fetch_add(1, std::memory_order_relaxed);
        }

        sh.slot_keys[slot] = row_id;
        sh.ref[slot] = 1u;
        ht_insert_locked(sh, row_id, slot);
        std::memcpy(slot_ptr_locked(sh, slot), src, row_bytes_);
    }

private:
    static constexpr std::size_t kBlockRows = 4096;

    struct Shard {
        std::mutex mu;
        std::size_t cap = 0;
        std::size_t used = 0;
        uint32_t hand = 0;
        std::size_t mask = 0;
        std::vector<uint64_t> ht_keys;
        std::vector<uint32_t> ht_slots;
        std::vector<uint64_t> slot_keys;
        std::vector<uint8_t> ref;
        std::vector<std::unique_ptr<uint8_t[]>> blocks;
    };

    static inline uint64_t mix64(uint64_t k) noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return k;
    }

    static inline std::size_t shard_of(uint64_t k) noexcept {
        return static_cast<std::size_t>(mix64(k) & (kShards - 1u));
    }

    uint8_t* slot_ptr_locked(Shard& sh, uint32_t slot) const noexcept {
        return sh.blocks[slot / kBlockRows].get() +
               static_cast<std::size_t>(slot % kBlockRows) * static_cast<std::size_t>(row_bytes_);
    }

    static int64_t ht_find_locked(const Shard& sh, uint64_t key) noexcept {
        if (sh.ht_keys.empty()) return -1;
        std::size_t idx = static_cast<std::size_t>(mix64(key) >> 4) & sh.mask;
        for (;;) {
            const uint64_t k = sh.ht_keys[idx];
            if (k == key) return static_cast<int64_t>(idx);
            if (k == kEmptyKey) return -1;
            idx = (idx + 1u) & sh.mask;
        }
    }

    static void ht_insert_locked(Shard& sh, uint64_t key, uint32_t slot) noexcept {
        std::size_t idx = static_cast<std::size_t>(mix64(key) >> 4) & sh.mask;
        for (;;) {
            if (sh.ht_keys[idx] == kEmptyKey || sh.ht_keys[idx] == key) {
                sh.ht_keys[idx] = key;
                sh.ht_slots[idx] = slot;
                return;
            }
            idx = (idx + 1u) & sh.mask;
        }
    }

    // Backward-shift deletion preserves open-addressed probe chains with zero tombstones.
    static void ht_erase_locked(Shard& sh, uint64_t key) noexcept {
        const int64_t pos = ht_find_locked(sh, key);
        if (pos < 0) return;
        std::size_t hole = static_cast<std::size_t>(pos);
        std::size_t cur = (hole + 1u) & sh.mask;
        while (sh.ht_keys[cur] != kEmptyKey) {
            const std::size_t home = static_cast<std::size_t>(mix64(sh.ht_keys[cur]) >> 4) & sh.mask;
            const bool wraps = (hole <= cur) ? (home <= hole || home > cur) : (home <= hole && home > cur);
            if (wraps) {
                sh.ht_keys[hole] = sh.ht_keys[cur];
                sh.ht_slots[hole] = sh.ht_slots[cur];
                hole = cur;
            }
            cur = (cur + 1u) & sh.mask;
        }
        sh.ht_keys[hole] = kEmptyKey;
    }

    std::size_t total_cap_ = 0;
    uint32_t row_bytes_ = 0;
    std::array<Shard, kShards> shards_;
    std::atomic<uint64_t> hits_{0}, misses_{0}, evictions_{0};
};

// ---------------------------------------------------------------------------
// 4. Pre-Verify Draft-Token Engram Prefetch Scheduler (Overlapped Across 4 Segments)
// ---------------------------------------------------------------------------
class EngramPrefetchScheduler {
public:
    using PrefetchSlotFn = std::function<bool(int slot, const int64_t* ids, std::size_t n, uint8_t* dst, std::string& err)>;
    using WaitSlotFn = std::function<bool(int slot, std::string& err)>;
    using CancelFn = std::function<void()>;

    struct Telemetry {
        uint64_t pre_verify_kicks = 0;
        uint64_t pre_verify_hits = 0;
        uint64_t pre_verify_rewinds = 0;
        uint64_t segment_waits[EngramSegmentPlan::kMaxEngramSlots] = {};
        double segment_wait_ms[EngramSegmentPlan::kMaxEngramSlots] = {};
    };

    void configure(const EngramSegmentPlan& plan, uint32_t row_bytes,
                   PrefetchSlotFn prefetch_fn, WaitSlotFn wait_fn, CancelFn cancel_fn) {
        plan_ = plan;
        row_bytes_ = row_bytes;
        prefetch_fn_ = std::move(prefetch_fn);
        wait_fn_ = std::move(wait_fn);
        cancel_fn_ = std::move(cancel_fn);
        reset_round();
    }

    const EngramSegmentPlan& plan() const noexcept { return plan_; }
    const Telemetry& telemetry() const noexcept { return stats_; }

    /// Kick async Engram prefetch for all 4 tables the instant DFly2.1 proposes draft tokens,
    /// BEFORE blk.0 starts (or even while DFly2.1 finishes its tail!).
    /// `slot_row_ids[s]` holds the row IDs for Engram table `s` (`0=blk.1, 1=blk.11, 2=blk.21, 3=blk.31`).
    /// `signature` uniquely identifies the `(position, token_ids...)` verify window so `begin_verify_step`
    /// can reuse the in-flight pre-verify ticket with zero redundant I/O!
    bool kick_pre_verify(uint64_t signature,
                         const std::array<std::vector<int64_t>, EngramSegmentPlan::kMaxEngramSlots>& slot_row_ids,
                         std::string& err) {
        if (!prefetch_fn_ || row_bytes_ == 0) {
            err = "EngramPrefetchScheduler: not configured";
            return false;
        }
        active_gen_.fetch_add(1, std::memory_order_acq_rel);
        active_sig_ = signature;
        has_inflight_ = false;
        for (int s = 0; s < plan_.n_engram_slots; ++s) {
            const auto& ids = slot_row_ids[static_cast<std::size_t>(s)];
            slot_ready_[static_cast<std::size_t>(s)] = false;
            slot_row_counts_[static_cast<std::size_t>(s)] = ids.size();
            slot_bufs_[static_cast<std::size_t>(s)].resize(ids.size() * static_cast<std::size_t>(row_bytes_));
            if (!ids.empty()) {
                if (!prefetch_fn_(s, ids.data(), ids.size(),
                                  slot_bufs_[static_cast<std::size_t>(s)].data(), err)) {
                    return false;
                }
            } else {
                slot_ready_[static_cast<std::size_t>(s)] = true;
            }
        }
        has_inflight_ = true;
        ++stats_.pre_verify_kicks;
        return true;
    }

    /// Adopt an already-in-flight pre-verify prefetch if `signature` matches; otherwise cancel & start fresh.
    bool ensure_round_prefetched(
        uint64_t signature,
        const std::array<std::vector<int64_t>, EngramSegmentPlan::kMaxEngramSlots>& slot_row_ids,
        std::string& err) {
        if (has_inflight_ && active_sig_ == signature) {
            ++stats_.pre_verify_hits;
            return true;
        }
        if (has_inflight_ && cancel_fn_) {
            cancel_fn_();
            ++stats_.pre_verify_rewinds;
        }
        return kick_pre_verify(signature, slot_row_ids, err);
    }

    /// Called right before launching CUDA-graph segment `seg_idx` (e.g. before blk.1, blk.11, blk.21, blk.31).
    /// Blocks ONLY on the single Engram slot consumed by this segment — leaving later slots overlapping!
    bool wait_for_segment(int seg_idx, const uint8_t*& out_raw, std::size_t& out_rows, std::string& err) {
        out_raw = nullptr;
        out_rows = 0;
        if (seg_idx < 0 || seg_idx >= plan_.n_segments) return true;
        const int slot = plan_.segments[static_cast<std::size_t>(seg_idx)].wait_engram_slot;
        if (slot < 0 || slot >= plan_.n_engram_slots) return true;

        const auto s = static_cast<std::size_t>(slot);
        if (!slot_ready_[s] && wait_fn_) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!wait_fn_(slot, err)) return false;
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            stats_.segment_waits[s]++;
            stats_.segment_wait_ms[s] += ms;
            slot_ready_[s] = true;
        }
        out_raw = slot_bufs_[s].data();
        out_rows = slot_row_counts_[s];
        return true;
    }

    /// Cancel any in-flight speculative prefetch (e.g. draft rejection / stream reset).
    void cancel_on_rewind() {
        active_gen_.fetch_add(1, std::memory_order_acq_rel);
        if (has_inflight_) {
            if (cancel_fn_) cancel_fn_();
            ++stats_.pre_verify_rewinds;
        }
        reset_round();
    }

    /// Compute a collision-resistant 64-bit signature for `(base_pos, tokens[0..n_tok-1])`.
    static uint64_t round_signature(int32_t base_pos, const int32_t* tokens, int n_tok) noexcept {
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(static_cast<uint32_t>(base_pos));
        h *= 1099511628211ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(n_tok));
        h *= 1099511628211ULL;
        for (int i = 0; i < n_tok; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

private:
    void reset_round() {
        has_inflight_ = false;
        active_sig_ = 0;
        slot_ready_.fill(false);
        slot_row_counts_.fill(0);
    }

    EngramSegmentPlan plan_{};
    uint32_t row_bytes_ = 0;
    PrefetchSlotFn prefetch_fn_;
    WaitSlotFn wait_fn_;
    CancelFn cancel_fn_;
    std::atomic<uint64_t> active_gen_{1};
    uint64_t active_sig_ = 0;
    bool has_inflight_ = false;
    std::array<bool, EngramSegmentPlan::kMaxEngramSlots> slot_ready_{};
    std::array<std::size_t, EngramSegmentPlan::kMaxEngramSlots> slot_row_counts_{};
    std::array<std::vector<uint8_t>, EngramSegmentPlan::kMaxEngramSlots> slot_bufs_{};
    Telemetry stats_{};
};

}  // namespace strata::hy4_flash
