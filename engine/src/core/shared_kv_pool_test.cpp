// src/core/shared_kv_pool_test.cpp - SharedKvPageCore refcounting, CoW boundary split & atomic OOM rollback (CPU).
#include "strata/core/shared_kv_plan.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("shared_kv_pool_test\n");
    SharedKvPageCore pool;
    pool.init(32, 4);  // 32 pages = 128 cells
    check(pool.total_pages == 32 && pool.used_pages == 0 && pool.free_list.size() == 32,
          "init creates 32 free pages with 0 used");

    std::vector<int32_t> ptA(32, -1), ptB(32, -1);
    int64_t actA = 0, actB = 0;
    std::string err;

    // 1. Write 25 tokens into slot A (25 % 4 == 1 -> 7 pages: 0..6)
    auto r1 = pool.prepare_write(ptA.data(), 32, actA, 0, 25, err);
    check(r1.ok && r1.dirty_lo == 0 && r1.dirty_hi == 6 && r1.cow_copies.empty(),
          "alloc 25 tokens (7 pages) succeeds with 0 CoW copies");
    check(pool.used_pages == 7 && actA == 7 && ptA[0] == 0 && ptA[6] == 6,
          "sequential allocation assigns physical pages 0..6");

    // 2. Fast path: rewriting owned pages allocates nothing
    auto r2 = pool.prepare_write(ptA.data(), 32, actA, 20, 4, err);
    check(r2.ok && r2.dirty_hi < r2.dirty_lo && pool.used_pages == 7,
          "fast path on exclusive refcount==1 pages performs 0 allocs");

    // 3. Zero-copy CoW prefix share A -> B (25 tokens = 7 pages)
    int64_t shared_pages = 0;
    check(pool.share_prefix(ptA.data(), 32, ptB.data(), 32, actB, 25, shared_pages, err),
          "share_prefix 25 tokens A -> B succeeds");
    check(shared_pages == 7 && actB == 7 && pool.used_pages == 7 && pool.prefix_share_calls == 1,
          "share_prefix uses 0 extra physical pages");
    bool refs2 = true;
    for (int i = 0; i < 7; ++i) refs2 = refs2 && (ptB[i] == ptA[i]) && (pool.refcount[(size_t) ptA[i]] == 2u);
    check(refs2, "all 7 shared pages have refcount == 2 and aliased physical IDs");

    // 4. Diverge B at non-page-aligned boundary pos=25 (25 % 4 == 1), writing 1 token -> 1 CoW split on page 6
    auto r3 = pool.prepare_write(ptB.data(), 32, actB, 25, 1, err);
    check(r3.ok && r3.dirty_lo == 6 && r3.dirty_hi == 6 && r3.cow_copies.size() == 1,
          "diverge at pos=25 triggers exactly 1 CoW copy on boundary page 6");
    check(r3.cow_copies[0].src == ptA[6] && r3.cow_copies[0].dst == ptB[6] && ptB[6] != ptA[6],
          "CoW copy preserves source page 6 into fresh physical page for slot B");
    check(pool.refcount[(size_t) ptA[6]] == 1u && pool.refcount[(size_t) ptB[6]] == 1u && pool.used_pages == 8,
          "after boundary CoW, old and new page 6 both have refcount == 1 (8 used)");

    // 5. Full aligned overwrite of shared page 0 triggers split WITHOUT CoW data copy
    auto r4 = pool.prepare_write(ptB.data(), 32, actB, 0, 4, err);
    check(r4.ok && r4.cow_copies.empty() && ptB[0] != ptA[0] && pool.refcount[(size_t) ptA[0]] == 1u,
          "full page-aligned overwrite splits shared page without D2D CoW copy");

    // 6. Atomic OOM rollback: request more pages than remain free (used=9, free=23; ask for 25 new pages)
    const int64_t used_before = pool.used_pages;
    const size_t free_before = pool.free_list.size();
    const int64_t actB_before = actB;
    auto r_oom = pool.prepare_write(ptB.data(), 32, actB, 28, 100, err);
    check(!r_oom.ok && pool.used_pages == used_before && pool.free_list.size() == free_before && actB == actB_before,
          "OOM in prepare_write fails atomically with zero leaked pages or table mutation");
    bool tail_clean = true;
    for (int i = 7; i < 32; ++i) tail_clean = tail_clean && (ptB[i] == -1);
    check(tail_clean, "OOM rollback leaves unmapped logical tail untouched (-1)");

    // 7. Re-sharing onto self-overlapping target never prematurely frees shared pages
    check(pool.share_prefix(ptA.data(), 32, ptB.data(), 32, actB, 25, shared_pages, err),
          "re-sharing prefix A -> B releases B's diverged pages safely");
    check(pool.used_pages == 7 && pool.refcount[(size_t) ptA[6]] == 2u,
          "after re-share, diverged pages freed back to 7 used");

    // 8. Contiguous-run coalescing (save/restore + clone)
    std::vector<SharedKvPageRun> runs;
    check(shared_kv_coalesce_runs(ptA.data(), 7, runs, err) && runs.size() == 1 && runs[0].count == 7,
          "contiguous 7-page table coalesces into 1 run");

    std::vector<int32_t> src_p, dst_p;
    check(pool.clone_prefix(ptA.data(), 32, ptB.data(), 32, actB, 25, src_p, dst_p, err) && pool.used_pages == 14,
          "clone_prefix allocates 7 disjoint physical pages for slot B (14 used)");
    std::vector<SharedKvCopyRun> cruns;
    shared_kv_coalesce_copy_runs(src_p, dst_p, cruns);
    check(!cruns.empty() && cruns.size() <= 7, "clone copy-run coalescing produces valid runs");

    // 9. Suffix truncation and full release -> 0 leaked pages
    pool.release_from(ptA.data(), actA, 4);
    check(actA == 4 && pool.used_pages == 11, "truncate slot A to 4 pages frees 3 pages");
    pool.release_from(ptA.data(), actA, 0);
    pool.release_from(ptB.data(), actB, 0);
    check(pool.used_pages == 0 && pool.free_list.size() == 32 && actA == 0 && actB == 0,
          "releasing all slots returns 100% of physical pages (0 leaks)");

    std::printf(g_fail == 0 ? "shared_kv_pool_test: all passed\n" : "shared_kv_pool_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
