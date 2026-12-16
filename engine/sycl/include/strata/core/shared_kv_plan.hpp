// include/strata/core/shared_kv_plan.hpp - Pure-CPU refcounted paged KV & CoW state machine (header-only, CPU).
//
// Shared by shared_kv_pool.cpp (GPU runtime) and shared_kv_pool_test.cpp (Tier-0 CPU unit tests).
// Guarantees atomic allocation (no partial leak/desync on page exhaustion), O(1) prefix sharing via
// refcount++, and lazy Copy-on-Write split detection on partial page boundaries.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct SharedKvCowCopy {
    int32_t src = -1;
    int32_t dst = -1;
};

struct SharedKvPrepareResult {
    bool ok = false;
    int64_t dirty_lo = 0;
    int64_t dirty_hi = -1;
    std::vector<SharedKvCowCopy> cow_copies;
};

struct SharedKvPageRun {
    int64_t logical_start = 0;
    int32_t phys_start = 0;
    int64_t count = 0;
};

struct SharedKvCopyRun {
    int32_t src_start = 0;
    int32_t dst_start = 0;
    int64_t count = 0;
};

/// Pure-CPU refcounted physical page allocator (caller holds external mutex if shared across threads).
struct SharedKvPageCore {
    int64_t total_pages = 0;
    int64_t page_size = 4;
    std::vector<uint32_t> refcount;
    // Runtime-only identity for the bytes in a page, invalidated before every write.
    std::vector<uint64_t> version;
    uint64_t next_version = 0;
    bool track_versions = false;
    std::vector<int32_t> free_list;
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;

    void init(int64_t n_pages, int64_t ps = 4) {
        total_pages = n_pages > 0 ? n_pages : 0;
        page_size = ps > 0 ? ps : 4;
        refcount.assign((size_t) total_pages, 0u);
        free_list.resize((size_t) total_pages);
        // Stack pops from back: place 0 at back so first allocations hand out 0, 1, 2, ...
        for (int64_t i = 0; i < total_pages; ++i)
            free_list[(size_t) i] = (int32_t) (total_pages - 1 - i);
        used_pages = 0;
        peak_used_pages = 0;
        alloc_ops = 0;
        free_ops = 0;
        cow_page_copies = 0;
        prefix_share_calls = 0;
        prefix_shared_pages = 0;
    }

    void release_from(int32_t* host_pt, int64_t& active_pages, int64_t first_logical_page) {
        if (host_pt == nullptr) return;
        if (first_logical_page < 0) first_logical_page = 0;
        if (first_logical_page >= active_pages) return;
        // The free list is LIFO. Release a contiguous suffix in reverse
        // order so the next append gets an ascending physical run.
        for (int64_t p = active_pages; p-- > first_logical_page;) {
            const int32_t phys = host_pt[p];
            if (phys >= 0) {
                if (refcount[(size_t) phys] > 0) {
                    --refcount[(size_t) phys];
                    if (refcount[(size_t) phys] == 0) {
                        free_list.push_back(phys);
                        --used_pages;
                        ++free_ops;
                    }
                }
                host_pt[p] = -1;
            }
        }
        active_pages = first_logical_page;
    }

    /// Atomic prepare_write: verifies sufficient free pages up front before mutating refcounts or host_pt.
    SharedKvPrepareResult prepare_write(int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                        int64_t pos0, int64_t n_tokens, std::string& err) {
        SharedKvPrepareResult res{};
        res.dirty_lo = max_pages;
        res.dirty_hi = -1;
        if (n_tokens <= 0) {
            res.ok = true;
            return res;
        }
        if (pos0 < 0 || host_pt == nullptr) {
            err = "shared_kv_pool: negative pos0 or null page_table";
            return res;
        }
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages) {
            err = "shared_kv_pool: logical page out of range";
            return res;
        }
        int64_t need_alloc = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || refcount[(size_t) phys] != 1u) ++need_alloc;
        }
        if (need_alloc == 0) {
            if (track_versions)
                for (int64_t p = p0; p <= p1; ++p) version[(size_t) host_pt[p]] = ++next_version;
            res.ok = true;
            return res;
        }
        if ((int64_t) free_list.size() < need_alloc) {
            err = "shared_kv_pool: out of physical pages (" + std::to_string(used_pages) + "/" +
                  std::to_string(total_pages) + " used, need " + std::to_string(need_alloc) +
                  "; increase STRATA_SHARED_KV_CELLS)";
            return res;
        }
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t old_phys = host_pt[p];
            if (old_phys >= 0 && refcount[(size_t) old_phys] == 1u) {
                if (track_versions) version[(size_t) old_phys] = ++next_version;
                continue;
            }
            const int32_t new_phys = free_list.back();
            free_list.pop_back();
            refcount[(size_t) new_phys] = 1u;
            if (track_versions) version[(size_t) new_phys] = ++next_version;
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            if (old_phys >= 0) {
                const bool partial_head = (p == p0) && ((pos0 % page_size) != 0);
                const bool partial_tail = (p == p1) && (((pos0 + n_tokens) % page_size) != 0);
                if (partial_head || partial_tail) {
                    res.cow_copies.push_back({old_phys, new_phys});
                    ++cow_page_copies;
                }
                if (refcount[(size_t) old_phys] > 0) --refcount[(size_t) old_phys];
            }
            host_pt[p] = new_phys;
            if (p < res.dirty_lo) res.dirty_lo = p;
            if (p > res.dirty_hi) res.dirty_hi = p;
        }
        if (p1 + 1 > active_pages) active_pages = p1 + 1;
        res.ok = true;
        return res;
    }

    bool share_prefix(const int32_t* from_pt, int64_t from_max, int32_t* to_pt, int64_t to_max,
                      int64_t& to_active, int64_t upto_cells, int64_t& n_pages_out, std::string& err) {
        n_pages_out = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages_out > from_max || n_pages_out > to_max) {
            err = "shared_kv_pool: share_prefix page count exceeds max_pages";
            return false;
        }
        for (int64_t p = 0; p < n_pages_out; ++p) {
            if (from_pt[p] < 0) {
                err = "shared_kv_pool: share_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
        }
        // Increment source refcounts first so shared pages never drop to 0 during target release.
        for (int64_t p = 0; p < n_pages_out; ++p) ++refcount[(size_t) from_pt[p]];
        release_from(to_pt, to_active, 0);
        for (int64_t p = 0; p < n_pages_out; ++p) to_pt[p] = from_pt[p];
        to_active = n_pages_out;
        ++prefix_share_calls;
        prefix_shared_pages += (uint64_t) n_pages_out;
        return true;
    }

    bool clone_prefix(const int32_t* from_pt, int64_t from_max, int32_t* to_pt, int64_t to_max,
                      int64_t& to_active, int64_t upto_cells,
                      std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages, std::string& err) {
        const int64_t n_pages = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages > from_max || n_pages > to_max) {
            err = "shared_kv_pool: clone_prefix page count exceeds max_pages";
            return false;
        }
        src_pages.resize((size_t) n_pages);
        dst_pages.resize((size_t) n_pages);
        for (int64_t p = 0; p < n_pages; ++p) {
            if (from_pt[p] < 0) {
                err = "shared_kv_pool: clone_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
            src_pages[(size_t) p] = from_pt[p];
        }
        release_from(to_pt, to_active, 0);
        if ((int64_t) free_list.size() < n_pages) {
            err = "shared_kv_pool: clone_prefix out of physical pages (" + std::to_string(used_pages) + "/" +
                  std::to_string(total_pages) + ", need " + std::to_string(n_pages) + ")";
            return false;
        }
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t np = free_list.back();
            free_list.pop_back();
            refcount[(size_t) np] = 1u;
            if (track_versions) version[(size_t) np] = ++next_version;
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            to_pt[p] = np;
            dst_pages[(size_t) p] = np;
        }
        to_active = n_pages;
        return true;
    }
};

/// Coalesce contiguous runs in a page table (for save/restore transfers).
inline bool shared_kv_coalesce_runs(const int32_t* host_pt, int64_t n_pages,
                                    std::vector<SharedKvPageRun>& runs, std::string& err) {
    runs.clear();
    for (int64_t p = 0; p < n_pages;) {
        const int32_t phys0 = host_pt[p];
        if (phys0 < 0) {
            err = "shared_kv_pool: encountered unmapped logical page " + std::to_string(p);
            return false;
        }
        int64_t run = 1;
        while (p + run < n_pages && host_pt[p + run] == phys0 + (int32_t) run) ++run;
        runs.push_back({p, phys0, run});
        p += run;
    }
    return true;
}

/// Coalesce contiguous src/dst runs where both physical indices advance by +1 (for D2D clone).
inline void shared_kv_coalesce_copy_runs(const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
                                         std::vector<SharedKvCopyRun>& runs) {
    runs.clear();
    const int64_t n = (int64_t) src.size();
    for (int64_t p = 0; p < n;) {
        int64_t run = 1;
        while (p + run < n && src[(size_t) (p + run)] == src[(size_t) (p + run - 1)] + 1 &&
               dst[(size_t) (p + run)] == dst[(size_t) (p + run - 1)] + 1) {
            ++run;
        }
        runs.push_back({src[(size_t) p], dst[(size_t) p], run});
        p += run;
    }
}

}  // namespace strata::core
