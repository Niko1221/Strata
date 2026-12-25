#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include <utility>

namespace strata::core {
constexpr uint64_t tail_align = 256ull << 10;
struct TailSpan {
    uint64_t base;       // start of one code array in a linear VMM pool
    uint64_t mapped;     // contiguous mapped prefix, in bytes
    uint64_t per_page;   // bytes in this array per logical page
    uint64_t cells;      // tokens per logical page
};
struct TailBlob { size_t id; uint64_t bytes; };
struct TailMove { size_t id; uint64_t bytes, address; };
struct TailPlan {
    std::vector<TailMove> moves;
    uint64_t safe_cells = 0;
    uint64_t bytes = 0;
};

// Allocate from high addresses. Use complete VMM chunks to protect the live
// prefix, but place contiguous *blobs* across their internal boundaries.
// Seek the largest protected token prefix for a first-fit decreasing placement.
// Different arrays may use different numbers of bytes per logical page.
inline TailPlan plan_tail(std::vector<TailSpan> pools, std::vector<TailBlob> blobs,
                          uint64_t keep, uint64_t gran, uint64_t guard) {
    constexpr auto max = std::numeric_limits<uint64_t>::max();
    if (pools.empty() || blobs.empty() || !gran || guard > max - tail_align) return {};
    std::sort(pools.begin(), pools.end(), [](auto a, auto b){ return a.base < b.base; });
    uint64_t prev_end = 0;
    for (const auto& a : pools) {
        if (!a.base || a.base < prev_end || !a.cells || !a.per_page || a.mapped > max-a.base ||
            a.base % gran || a.mapped % gran || a.mapped / a.per_page > max / a.cells) return {};
        prev_end = a.base + a.mapped;
    }
    std::stable_sort(blobs.begin(), blobs.end(), [](auto a, auto b){ return a.bytes > b.bytes; });
    auto place = [&](uint64_t floor) -> TailPlan {
        auto free = pools;
        TailPlan out;
        out.safe_cells = max;
        for (auto b : blobs) {
            if (!b.bytes || b.bytes > max-guard-tail_align) return {};
            const auto room = (b.bytes+guard+tail_align-1)/tail_align*tail_align;
            bool placed = false;
            for (auto& a : free) {
                if (a.mapped < room) continue;
                const auto start = (a.base+a.mapped-room)/tail_align*tail_align;
                if (start < a.base) continue;
                const auto capacity = (start-a.base)/gran*gran/a.per_page*a.cells;
                if (capacity < floor) continue;
                out.moves.push_back({b.id,b.bytes,start});
                out.bytes += room;
                out.safe_cells = std::min(out.safe_cells, capacity);
                a.mapped = start-a.base;
                placed = true;
                break;
            }
            if (!placed) return {};  // no partial publication
        }
        return out;
    };
    auto best = place(keep);
    if (best.moves.empty()) return {};
    uint64_t hi = 0;
    for (auto a : pools) hi = std::max(hi, a.mapped/a.per_page*a.cells);
    // Heuristic: find a better feasible layout, never assume an untested fit.
    while (best.safe_cells < hi) {
        const auto mid = hi-(hi-best.safe_cells)/2;
        auto candidate = place(mid);
        if (candidate.moves.empty()) hi = mid-1;
        else best = std::move(candidate);
    }
    return best;
}

// A reset may retain only the expert payload. Revalidate against the actual
// code arrays and the protected token prefix, excluding scales and padding.
struct TailReset {
    using Interval = std::pair<uint64_t,uint64_t>;
    std::vector<Interval> ranges;
    uint64_t expected = 0, skipped = 0;
    bool failed = false;

    bool prepare(const TailPlan& plan, const std::vector<TailSpan>& spans,
                 uint64_t gran, uint64_t required) {
        constexpr auto max = std::numeric_limits<uint64_t>::max();
        *this = {};
        if (plan.moves.empty() || !gran || !plan.safe_cells || required > plan.safe_cells) return false;
        std::vector<Interval> checked;
        checked.reserve(plan.moves.size());
        for (auto m : plan.moves) {
            if (!m.bytes || m.address % tail_align || m.address > max-m.bytes) return false;
            const auto end = m.address + m.bytes;
            if (std::count_if(spans.begin(), spans.end(), [&](const TailSpan& a) {
                if (!a.base || a.base % gran || a.mapped % gran || !a.per_page || !a.cells ||
                    a.base > max-a.mapped || m.address < a.base || end > a.base+a.mapped) return false;
                const auto pages = (m.address-a.base)/gran*gran/a.per_page;
                return pages >= 1+(plan.safe_cells-1)/a.cells;
            }) != 1) return false;
            checked.emplace_back(m.address, end);
        }
        std::sort(checked.begin(), checked.end());
        uint64_t last = 0, bytes = 0;
        for (auto [lo,hi] : checked) {
            if (lo < last) return false;
            bytes += hi-lo;
            last = hi;
        }
        ranges.swap(checked);
        expected = bytes;
        return true;
    }

    // Never submit a fill across a HIP VMM chunk boundary.
    template<class Clear> void clear_chunk(uint64_t lo, uint64_t size, Clear clear) {
        const auto end = lo + size;
        auto it = std::lower_bound(ranges.begin(), ranges.end(), lo,
                                   [](auto r, auto addr) { return r.second <= addr; });
        for (; it != ranges.end() && it->first < end; ++it) {
            if (it->first > lo && !clear(lo, it->first-lo)) failed = true;
            const auto hi = std::min(end,it->second);
            skipped += hi - std::max(lo,it->first);
            lo = hi;
        }
        if (lo < end && !clear(lo, end-lo)) failed = true;
    }
};

// Only visible to synchronous enqueue on the thread doing the single-GPU
// session reset. Other callers (including poison flushes) still clear all.
inline thread_local TailReset* active_tail_reset = nullptr;
struct TailResetScope {
    TailReset* previous = active_tail_reset;
    explicit TailResetScope(TailReset* r) { active_tail_reset = r; }
    TailResetScope(const TailResetScope&) = delete;
    ~TailResetScope() { active_tail_reset = previous; }
};

// Any full pool clear invalidates even high, previously idle ranges.
inline bool stale_tail(uint64_t saved, uint64_t now) { return saved != now; }
uint64_t qsa_tail_epoch();
std::vector<TailSpan> qsa_tail_spans();
}  // namespace strata::core
