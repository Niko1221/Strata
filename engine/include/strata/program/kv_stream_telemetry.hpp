// include/strata/program/kv_stream_telemetry.hpp - reset-safe, deduplicating KV streaming counter aggregation.
//
// In batch mode (--batch > 1, including direct-slot runs where the main session `ss` has no live KV pools),
// KV streaming resolves run on per-slot sessions `bslot_ss[stage][slot]` (and on `ss`/`stages[i]->ss` during
// stock BGEN admission). Aggregating across all live streamed QSA maps keyed by `map.ctl` pointer:
//   - Reports accurate hits, misses, RAM MiB, and sticky overflow flags across all batch slots and stages.
//   - Safely skips null/unallocated sessions, null qsa_states, non-streamed layers (kv_mode != 1), and null ctl.
//   - Deduplicates aliased session views (same map.ctl pointer) without issuing duplicate counter reads.
//   - Survives kv_stream_reset() on slot/main reuse without double-counting or losing pre-reset lookups/overflows,
//     and tracks ctl[3] (overflow_count) independently of ctl[4..9] so copy_residency() overwriting ctl[3]
//     never triggers a spurious full-counter double-count.
// Header-only, no CUDA dependency: tests/core/kv_stream_telemetry_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::kv_stream_telemetry {

struct KvStreamSample {
    uint64_t misses = 0;
    uint64_t lookups = 0;
    uint64_t calls = 0;
    uint32_t overflow_count = 0;
    bool overflow = false;
};

struct KvStreamTotals {
    uint64_t misses = 0;
    uint64_t lookups = 0;
    uint64_t calls = 0;
    uint64_t overflow_count = 0;
    uint64_t streamed_maps = 0;
    bool overflow = false;
    bool any_streamed = false;

    double hit_pct() const noexcept {
        if (lookups == 0) return 100.0;
        const uint64_t hits = lookups >= misses ? (lookups - misses) : 0;
        return 100.0 * (double) hits / (double) lookups;
    }

    double ram_mib(uint64_t blk_bytes = 4224ull) const noexcept {
        const uint64_t bb = blk_bytes > 0 ? blk_bytes : 4224ull;
        return (double) misses * (double) bb / 1048576.0;
    }
};

/// Minimal RAII scope guard so post-copy / post-restore telemetry sampling runs on both normal and early-error returns.
template <typename Fn>
class ScopeExit {
public:
    explicit ScopeExit(Fn&& fn) : fn_(static_cast<Fn&&>(fn)) {}
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ~ScopeExit() { fn_(); }
private:
    Fn fn_;
};

template <typename Fn>
inline ScopeExit<Fn> make_scope_exit(Fn&& fn) {
    return ScopeExit<Fn>(static_cast<Fn&&>(fn));
}

/// Exact byte size of one KV block (page) matching kv_stream.cu::kv_block_bytes (header-only, no backend link dep).
inline uint64_t block_bytes(int64_t n_head_kv, int64_t head_dim, int64_t page_size,
                            bool kv_q4, bool kv_hybrid, bool kv_int8) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0 || page_size <= 0) return 4224ull;
    const uint64_t rows = (uint64_t) n_head_kv * (uint64_t) page_size;
    const uint64_t hd = (uint64_t) head_dim;
    if (kv_hybrid) {
        return rows * hd + rows * (hd / 64ull) * 2ull + rows * (hd / 32ull) * 18ull;
    }
    if (kv_q4) {
        return rows * (hd / 32ull) * 18ull * 2ull;
    }
    if (kv_int8) {
        return rows * hd * 2ull + rows * (hd / 64ull) * 4ull;
    }
    return rows * hd * 4ull;
}

/// Computes non-negative wave delta between cumulative snapshots `now` and `prev`.
inline KvStreamTotals delta(const KvStreamTotals& now, const KvStreamTotals& prev) noexcept {
    KvStreamTotals d{};
    d.misses = now.misses >= prev.misses ? (now.misses - prev.misses) : now.misses;
    d.lookups = now.lookups >= prev.lookups ? (now.lookups - prev.lookups) : now.lookups;
    d.calls = now.calls >= prev.calls ? (now.calls - prev.calls) : now.calls;
    d.overflow_count = now.overflow_count >= prev.overflow_count ? (now.overflow_count - prev.overflow_count) : now.overflow_count;
    d.streamed_maps = now.streamed_maps;
    d.overflow = (d.overflow_count > 0) || (now.overflow && !prev.overflow);
    d.any_streamed = now.any_streamed;
    return d;
}

/// Decides whether an end-of-process summary line is needed in batch mode so final batch/QUIT activity
/// (or a newly observed overflow) is never silently dropped, while avoiding duplicate identical lines.
inline bool should_emit_exit_summary(bool batch_mode, const KvStreamTotals& tot,
                                     bool ever_reported, const KvStreamTotals& last_reported) noexcept {
    if (!batch_mode || !tot.any_streamed) return false;
    if (!ever_reported) return true;
    return tot.lookups != last_reported.lookups ||
           tot.misses != last_reported.misses ||
           tot.overflow != last_reported.overflow ||
           tot.overflow_count != last_reported.overflow_count;
}

/// Monotonic, reset-safe, pointer-deduplicating tracker over live `KvStreamMap::ctl` pointers.
class KvStreamTracker {
public:
    void begin_pass() {
        seen_this_pass_.clear();
        pass_streamed_maps_ = 0;
    }

    void end_pass() noexcept {
        totals_.streamed_maps = pass_streamed_maps_;
    }

    bool already_seen(const void* key) const noexcept {
        if (key == nullptr) return true;
        for (const void* p : seen_this_pass_) {
            if (p == key) return true;
        }
        return false;
    }

    void observe(const void* key, const KvStreamSample& cur) {
        if (key == nullptr || already_seen(key)) return;
        seen_this_pass_.push_back(key);
        ++pass_streamed_maps_;
        totals_.any_streamed = true;

        Entry& e = find_or_add(key);
        // Track {misses, lookups, calls} reset independently from ctl[3] (overflow_count):
        // copy_residency() (STRATA_KV_COPY_RESIDENT=1) preserves target ctl[4..9] while overwriting
        // ctl[3], so an overwritten ctl[3] must never falsely trigger a full-counter double-count.
        const bool counters_reset = (cur.calls < e.calls) ||
                                    (cur.lookups < e.lookups) ||
                                    (cur.misses < e.misses);
        if (counters_reset) {
            totals_.misses += cur.misses;
            totals_.lookups += cur.lookups;
            totals_.calls += cur.calls;
        } else {
            totals_.misses += (cur.misses - e.misses);
            totals_.lookups += (cur.lookups - e.lookups);
            totals_.calls += (cur.calls - e.calls);
        }

        const uint64_t oc = cur.overflow_count > 0 ? (uint64_t) cur.overflow_count : (cur.overflow ? 1ull : 0ull);
        if (oc < e.overflow_count) {
            totals_.overflow_count += oc;
        } else {
            totals_.overflow_count += (oc - e.overflow_count);
        }
        if (cur.overflow || oc > 0) totals_.overflow = true;

        e.misses = cur.misses;
        e.lookups = cur.lookups;
        e.calls = cur.calls;
        e.overflow_count = oc;
    }

    /// Marks `key` as zeroed (e.g. right before an unconditional kv_stream_reset) while keeping cumulative totals.
    void mark_reset(const void* key) noexcept {
        if (key == nullptr) return;
        for (Entry& e : entries_) {
            if (e.key == key) {
                e.misses = 0;
                e.lookups = 0;
                e.calls = 0;
                e.overflow_count = 0;
                return;
            }
        }
    }

    /// Collects all streamed (`kv_mode == 1 && map.ctl != nullptr`) layers in `states[0..count)`.
    /// Skips null arrays, non-streamed layers, null ctl pointers, and duplicate/aliased ctl pointers
    /// BEFORE invoking `read_fn` (avoiding redundant device-to-host copies).
    template <typename QsaStateT, typename ReadFn>
    void collect_qsa_states(const QsaStateT* states, int64_t count, ReadFn&& read_fn) {
        if (states == nullptr || count <= 0) return;
        for (int64_t j = 0; j < count; ++j) {
            const QsaStateT& st = states[j];
            if (st.kv_mode != 1 || st.map.ctl == nullptr) continue;
            const void* key = static_cast<const void*>(st.map.ctl);
            if (already_seen(key)) continue;
            observe(key, read_fn(st.map));
        }
    }

    template <typename QsaStateT>
    void mark_qsa_states_reset(const QsaStateT* states, int64_t count) noexcept {
        if (states == nullptr || count <= 0) return;
        for (int64_t j = 0; j < count; ++j) {
            const QsaStateT& st = states[j];
            if (st.kv_mode != 1 || st.map.ctl == nullptr) continue;
            mark_reset(static_cast<const void*>(st.map.ctl));
        }
    }

    const KvStreamTotals& totals() const noexcept { return totals_; }

    void reset_all() noexcept {
        entries_.clear();
        seen_this_pass_.clear();
        pass_streamed_maps_ = 0;
        totals_ = {};
    }

private:
    struct Entry {
        const void* key = nullptr;
        uint64_t misses = 0;
        uint64_t lookups = 0;
        uint64_t calls = 0;
        uint64_t overflow_count = 0;
    };

    Entry& find_or_add(const void* key) {
        for (Entry& e : entries_) {
            if (e.key == key) return e;
        }
        entries_.push_back(Entry{key, 0, 0, 0, 0});
        return entries_.back();
    }

    std::vector<Entry> entries_;
    std::vector<const void*> seen_this_pass_;
    uint64_t pass_streamed_maps_ = 0;
    KvStreamTotals totals_{};
};

}  // namespace strata::program::kv_stream_telemetry
