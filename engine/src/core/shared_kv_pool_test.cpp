// src/core/shared_kv_pool_test.cpp - SharedKvPageCore refcounting, CoW boundary split & atomic OOM rollback (CPU).
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/core/co_read.hpp"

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
    // A declined co-read may leave pinned page-table uploads on multiple stages.
    for (int fault : {-1, 0, 1, 2}) {
        std::string reason = "shared_kv_pool: out of physical pages";
        bool pending = fault == 0;
        std::vector<int> events;
        const bool safe = co_read_fence(3, [&](std::size_t stage) {
            events.push_back((int) stage);
            if (fault == 2 && stage == 2) pending = true;
            return !(fault == 1 && stage == 0);
        }, [&] { events.push_back(-1); return !pending; }, reason);
        if (safe && shared_kv_is_pool_oom_error(reason)) events.push_back(3);  // release, retry lead
        if (fault == -1) {
            check(events == std::vector<int>({-1, 0, 1, 2, -1, 3}), "fence every upload before release or fallback");
        } else {
            check(!safe && !shared_kv_is_pool_oom_error(reason) && events == std::vector<int>({-1, 0, 1, 2, -1}),
                  "pending, sync or late GPU error overrides OOM without skipping any stage or retrying");
        }
    }
    SharedKvPageCore pool;
    pool.init(32, 4);  // 32 pages = 128 cells
    check(pool.total_pages == 32 && pool.used_pages == 0 && pool.free_list.size() == 32,
          "init creates 32 free pages with 0 used");

    std::vector<int32_t> ptA(32, -1), ptB(32, -1);
    int64_t actA = 0, actB = 0;
    std::string err;

    // BGEN reads into main first. A continuing non-CoW request also needs
    // a disjoint slot copy. Check the preflight against the real allocator.
    for (int tokens : {128, 129, 192}) {
        for (bool cow : {false, true}) {
            SharedKvPageCore arena;
            arena.init(64, 4);
            std::vector<int32_t> main(64, -1), slot(64, -1), src, dst;
            int64_t m = 0, s = 0, shared = 0;
            std::string why;
            check(arena.prepare_write(main.data(), 64, m, 0, tokens, why).ok, "prompt alone fits 256 cells");
            const auto need = SharedKvAdmission(8, cow).pages(tokens, 4);
            const bool copied = cow
                ? arena.share_prefix(main.data(), 64, slot.data(), 64, s, tokens, shared, why)
                : arena.clone_prefix(main.data(), 64, slot.data(), 64, s, tokens, src, dst, why);
            check(copied == (cow || tokens == 128) && (need <= 64) == copied,
                  "admission matches actual clone or share at 128, 129 and 192 tokens");
            check(SharedKvAdmission(1, cow).pages(tokens, 4) == m, "one-token request needs no copy");
        }
    }
    {
        SharedKvPageCore arena;
        arena.init(64, 4);
        std::vector<int32_t> main(64, -1), slot(64, -1), active(64, -1), src, dst;
        int64_t m = 0, s = 0, a = 0;
        std::string why;
        const auto need = SharedKvAdmission(8, false).pages(124, 4);
        check(arena.prepare_write(main.data(), 64, m, 0, 124, why).ok &&
              arena.prepare_write(slot.data(), 64, s, 0, 40, why).ok &&
              arena.prepare_write(active.data(), 64, a, 0, 8, why).ok &&
              need <= 64 - a, "cached destination can be replaced; active pages cannot");
        const auto prompt = main;
        check(arena.prepare_write(active.data(), 64, a, 8, 1, why).ok && need > 64 - a,
              "active survivor grows after preflight");
        const auto survivor = active;
        check(!arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 124, src, dst, why) &&
              shared_kv_is_pool_oom_error(why) && s == 0 && main == prompt && active == survivor &&
              arena.used_pages == m + a, "late refusal releases destination only");
        arena.release_from(active.data(), a, 2);
        check(arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 124, src, dst, why) &&
              arena.used_pages == 64, "retry reuses intact main cache and slot after pressure falls");
    }

    // A successful joint first read must leave room for the rest of the lead and its clone.
    struct Segment { int64_t n; };
    for (int first : {120, 32}) {
        for (int follower : {40, 16}) {
            SharedKvPageCore arena;
            arena.init(64, 4);
            std::vector<int32_t> main(64, -1), held(64, -1), slot(64, -1), src, dst;
            int64_t m = 0, h = 0, s = 0;
            std::string why;
            const std::vector<Segment> segs{{first}, {follower}};
            const SharedKvAdmission admission(8, false);
            const auto need = arena.estimate_write_pages(main.data(), 64, 0, 120);
            const bool joint = admission.co_read_fits(120, arena.page_size, arena.free_pages(), need, segs);
            check(arena.prepare_write(main.data(), 64, m, 0, first, why).ok &&
                  (!joint || arena.prepare_write(held.data(), 64, h, 0, follower, why).ok),
                  "selected first read fits");
            check(first == 120 || arena.prepare_write(main.data(), 64, m, first, 120 - first, why).ok,
                  "split prompt finishes with follower still held");
            check(arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 120, src, dst, why) &&
                  m == 30 && s == 30 && h == (follower == 16 ? 4 : 0),
                  "64 pages: preserve both 30-page copies, keep only the fitting 4-page follower");
        }
    }

    {
        // A resumed lead has 8 pages resident. Each follower needs its own partial page.
        const std::vector<Segment> segs{{12}, {5}, {7}};
        const SharedKvAdmission admission(8, false);
        check(admission.co_read_fits(120, 4, 56, 22, segs) &&
              !admission.co_read_fits(120, 4, 55, 22, segs),
              "two followers fit stage zero but not a stage with one fewer free page");
        check(SharedKvAdmission(8, true).co_read_fits(120, 4, 55, 22, segs) &&
              SharedKvAdmission(1, false).co_read_fits(120, 4, 55, 22, segs),
              "CoW and one-token admissions keep the usual joint read");
    }

    {
        SharedKvPageCore arena;
        arena.init(64, 4);
        std::vector<int32_t> main(64, -1), held(64, -1), active(64, -1), slot(64, -1), src, dst;
        int64_t m = 0, h = 0, a = 0, s = 0;
        std::string why;
        check(arena.prepare_write(main.data(), 64, m, 0, 120, why).ok &&
              arena.prepare_write(held.data(), 64, h, 0, 16, why).ok &&
              arena.prepare_write(active.data(), 64, a, 0, 1, why).ok && arena.free_pages() == 29,
              "active growth consumes one reserved clone page after a fitting read");
        const auto protect = SharedKvAdmission::protect_follower;
        const auto order = shared_kv_pick_evict_order({
            {0, true, false, false, 9, a},
            {1, false, true, protect(10, 10, true), 10, 1},
            {2, false, true, protect(11, 10, true), 11, h},
        });
        check(order == std::vector<int>{2} && protect(11, 10, false) && protect(11, UINT64_MAX, true),
              "only this lead's new follower can be reclaimed, only with synchronization");
        if (order == std::vector<int>{2}) arena.release_from(held.data(), h, 0);
        check(arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 120, src, dst, why) &&
              arena.used_pages == 61 && a == 1, "late clone succeeds without releasing the active slot");
    }

    {
        // A ten-page follower fits the initial budget exactly, then five active
        // writers grow between PREFILL_YIELD_TOKENS pieces of the same lead.
        SharedKvPageCore arena;
        arena.init(64, 64);
        std::vector<int32_t> main(64, -1), held(64, -1), slot(64, -1), src, dst;
        std::vector<std::vector<int32_t>> writer(5, std::vector<int32_t>(64, -1));
        int64_t used[5]{}, m = 0, h = 0, s = 0;
        std::string why;
        bool ok = true;
        for (int b = 0; b < 5; ++b)
            ok &= arena.prepare_write(writer[b].data(), 64, used[b], 0, (9 + (b == 0)) * 64, why).ok;
        check(ok && arena.used_pages == 46 &&
              arena.prepare_write(main.data(), 64, m, 0, 128, why).ok &&
              arena.prepare_write(held.data(), 64, h, 0, 640, why).ok,
              "joint first piece leaves six pages");
        for (int b = 0; b < 5; ++b)
            ok &= arena.prepare_write(writer[b].data(), 64, used[b], used[b] * 64, 1, why).ok;
        check(ok && arena.free_pages() == 1 && !arena.prepare_write(main.data(), 64, m, 128, 128, why).ok,
              "writer growth blocks a yielded tail without reclaim");
        const SharedKvAdmission lead(8, false);
        auto fits = [&](int64_t& need) {
            need = arena.estimate_write_pages(main.data(), 64, 128, 128);
            return need <= arena.free_pages();
        };
        int reclaimed = 0;
        auto reclaim = [&](int64_t need) {
            if (need != 2) return false;
            arena.release_from(held.data(), h, 0);
            ++reclaimed;
            return true;
        };
        check(lead.before_piece(true, fits, reclaim) && reclaimed == 1 &&
              lead.before_piece(true, fits, reclaim) && reclaimed == 1 &&
              arena.prepare_write(main.data(), 64, m, 128, 128, why).ok &&
              arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 256, src, dst, why) &&
              arena.used_pages == 59, "reclaim before tail keeps all five writers and the lead clone");
    }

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

    // 10. PR #9141 regression: two sequential >50%-pool distinct prompts with 0 active slots
    //     Reproduces RTX 4090 48 GB Run 3 (STRATA_SHARED_KV_CELLS=1048576 -> 262144 pages,
    //     req0 = 548329 prompt + 13 decode -> 137086 pages pinned by idle cached slot 0).
    {
        constexpr int64_t kPoolPages = 262144;
        SharedKvPageCore big;
        big.init(kPoolPages, 4);
        std::vector<int32_t> main_pt((size_t) kPoolPages, -1), s0_pt((size_t) kPoolPages, -1);
        int64_t main_act = 0, s0_act = 0;
        std::string berr;

        // Req 0 prefills 548329 tokens into main, shares to slot 0, slot 0 decodes 12 more tokens and finishes cached.
        bool ok0 = true;
        for (int64_t pos = 0; pos < 548329 && ok0; pos += 4096) {
            const int64_t chunk = (pos + 4096 <= 548329) ? 4096 : (548329 - pos);
            ok0 = big.prepare_write(main_pt.data(), kPoolPages, main_act, pos, chunk, berr).ok;
        }
        int64_t sh = 0;
        ok0 = ok0 && big.share_prefix(main_pt.data(), kPoolPages, s0_pt.data(), kPoolPages, s0_act, 548330, sh, berr);
        for (int i = 0; i < 12 && ok0; ++i)
            ok0 = big.prepare_write(s0_pt.data(), kPoolPages, s0_act, 548330 + i, 1, berr).ok;
        check(ok0 && big.used_pages == 137087, "req0 (548329+13 tok) fills 137087 pages across main+slot0");

        // Req 1 (resume==0) zeros main -> refcount drops 2->1, idle cached slot 0 still pins 137086 pages.
        big.release_from(main_pt.data(), main_act, 0);
        check(big.used_pages == 137086 && big.free_pages() == 125058,
              "session_zero(main) leaves idle cached slot0 pinning 137086/262144 pages");

        const int64_t need_req1 = big.estimate_write_pages(main_pt.data(), kPoolPages, 0, 548329);
        check(need_req1 == 137083 && big.free_pages() < need_req1,
              "pre-flight estimate_write_pages detects shortfall (137083 > 125058) upfront");

        // Planner picks idle cached slot 0 -> evict -> full 262144 pages free -> req1 succeeds cleanly.
        const std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, false, true, false, 1, s0_act},
            {1, false, false, false, 0, 0},
        };
        const auto order = shared_kv_pick_evict_order(cands, /*prefer_slot=*/0);
        check(order.size() == 1 && order[0] == 0, "evict planner selects idle cached slot 0");
        big.release_from(s0_pt.data(), s0_act, 0);
        check(big.free_pages() == kPoolPages && big.used_pages == 0,
              "evicting idle cached slot 0 restores 100% of pool pages (262144 free)");

        bool ok1 = true;
        for (int64_t pos = 0; pos < 548329 && ok1; pos += 4096) {
            const int64_t chunk = (pos + 4096 <= 548329) ? 4096 : (548329 - pos);
            ok1 = big.prepare_write(main_pt.data(), kPoolPages, main_act, pos, chunk, berr).ok;
        }
        check(ok1 && big.used_pages == 137083, "req1 (548329 tok) completes cleanly after idle slot eviction");
        big.release_from(main_pt.data(), main_act, 0);
        check(big.used_pages == 0 && big.free_pages() == kPoolPages, "sequential 2x548K releases cleanly with 0 leaks");
    }

    // 11. Eviction priority: uncached held -> prefer_slot (admit_slot) -> LRU cached; never active/protected
    {
        const std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, true,  false, false, 10, 100},  // active: never evicted as idle
            {1, false, true,  true,  1,  500},  // protected (slot_source/co_pending/partial): never evicted
            {2, false, true,  false, 5,  200},  // cached, newer
            {3, false, true,  false, 2,  150},  // cached, oldest (LRU)
            {4, false, true,  false, 8,  300},  // cached, prefer_slot (admit_slot)
            {5, false, false, false, 9,  40},   // uncached holding leaked pages: evicted first
        };
        const auto order = shared_kv_pick_evict_order(cands, /*prefer_slot=*/4);
        check(order.size() == 4 && order[0] == 5 && order[1] == 4 && order[2] == 3 && order[3] == 2,
              "evict order: uncached(5) -> prefer_slot(4) -> LRU(3) -> newer(2); skips active(0)/protected(1)");

        // Active victim selection under active-only pool exhaustion: backward-compat tie-break when need=0.
        const std::vector<SharedKvSlotEvictCandidate> active_only = {
            {0, true, false, false, 10, 400, 0, 0},
            {1, true, false, false, 20, 200, 0, 0},
            {2, true, false, false, 20, 350, 0, 0},
        };
        check(shared_kv_pick_active_victim(active_only) == 2,
              "active victim picks newest admitted (tick 20) with largest held pages (slot 2)");
        check(shared_kv_is_pool_oom_error("shared_kv_pool: out of physical pages (10/10 used, need 1; increase STRATA_SHARED_KV_CELLS)") &&
              shared_kv_is_pool_oom_error("shared_kv_pool: clone_prefix out of physical pages (10/10, need 5)") &&
              !shared_kv_is_pool_oom_error("shared_kv_pool: page_table H2D failed: illegal memory access"),
              "shared_kv_is_pool_oom_error classifies atomic OOM cleanly and excludes CUDA faults");
    }

    // 12. Post-eviction CoW re-estimation (2 pages estimated pre-eviction, 1 actually needed, 1 available):
    // Evicting an idle co-owner drops refcount 2 -> 1 without increasing free_pages(), eliminating CoW demand.
    {
        SharedKvPageCore c;
        c.init(2, 4);
        std::vector<int32_t> main_pt(8, -1), idle_pt(8, -1);
        int64_t main_act = 0, idle_act = 0, shared_n = 0;
        std::string err;
        check(c.prepare_write(main_pt.data(), 8, main_act, 0, 4, err).ok, "CoW replay: main maps page 0");
        check(c.share_prefix(main_pt.data(), 8, idle_pt.data(), 8, idle_act, 4, shared_n, err),
              "CoW replay: idle slot shares page 0 (refcount=2)");
        check(c.free_pages() == 1 && c.refcount[(size_t) main_pt[0]] == 2u,
              "CoW replay: 1 free page available, page 0 shared");
        const int64_t need_before = c.estimate_write_pages(main_pt.data(), 8, 2, 4);
        check(need_before == 2 && c.free_pages() < need_before,
              "CoW replay: pre-eviction estimate is 2 (CoW page 0 + new page 1) > 1 free");
        // Evict idle slot 0: free_pages stays 1, but page 0 becomes exclusively owned by main!
        c.release_from(idle_pt.data(), idle_act, 0);
        const int64_t need_after = c.estimate_write_pages(main_pt.data(), 8, 2, 4);
        check(c.free_pages() == 1 && need_after == 1 && c.free_pages() >= need_after,
              "CoW replay: post-eviction estimate drops to 1 <= 1 free even though free_pages stayed 1");
        const auto res = c.prepare_write(main_pt.data(), 8, main_act, 2, 4, err);
        check(res.ok && res.cow_copies.empty() && c.free_pages() == 0,
              "CoW replay: prefill write [2, 6) succeeds with 0 CoW copies after recalculation");
        c.release_from(main_pt.data(), main_act, 0);
        check(c.used_pages == 0 && c.free_pages() == 2, "CoW replay: clean release");
    }

    // 13. Unpadded fallback & demand-aware active victim selection:
    //   (a) Dummy fixed_graph pad rows needing pages must not kill healthy 0-demand active slots.
    //   (b) A demanding slot (need > 0) is victimized before a healthy 0-demand slot regardless of age.
    //   (c) Among demanding slots, one whose single kill resolves deficit beats a 0-exclusive shared slot.
    //   (d) Ties on demand & deficit relief still pick newest admitted slot (least decode work lost).
    {
        SharedKvPageCore c;
        c.init(2, 4);
        std::vector<int32_t> s0(8, -1), s1(8, -1), pad2(8, -1), pad3(8, -1);
        int64_t a0 = 0, a1 = 0;
        std::string err;
        check(c.prepare_write(s0.data(), 8, a0, 0, 1, err).ok && c.prepare_write(s1.data(), 8, a1, 0, 1, err).ok,
              "pad replay: 2 active slots consume both physical pages (free=0)");
        const int64_t active_need = c.estimate_write_pages(s0.data(), 8, 1, 1) +
                                    c.estimate_write_pages(s1.data(), 8, 1, 1);
        const int64_t pad_need = c.estimate_write_pages(pad2.data(), 8, 0, 1) +
                                 c.estimate_write_pages(pad3.data(), 8, 0, 1);
        check(c.free_pages() == 0 && active_need == 0 && pad_need == 2,
              "pad replay: active slots need 0 pages while dummy fixed_graph pad rows need 2");
        check(c.prepare_write(s0.data(), 8, a0, 1, 1, err).ok && c.prepare_write(s1.data(), 8, a1, 1, 1, err).ok,
              "pad replay: unpadded execution succeeds for both active slots with 0 victims");
        c.release_from(s0.data(), a0, 0);
        c.release_from(s1.data(), a1, 0);

        // Demand beats admission age: older slot 0 needs 1 page; newer slot 1 needs 0 pages.
        const std::vector<SharedKvSlotEvictCandidate> demand_vs_age = {
            {0, true, false, false, 10, 5, /*need=*/1, /*excl=*/5},
            {1, true, false, false, 99, 5, /*need=*/0, /*excl=*/5},
        };
        check(shared_kv_pick_active_victim(demand_vs_age, /*deficit=*/1) == 0,
              "active victim prefers demanding slot 0 (need=1) over newer healthy slot 1 (need=0)");

        // Single-kill deficit relief: both need 1, deficit=2; slot 0 (excl=5, relief=6>=2) saves slot 1.
        const std::vector<SharedKvSlotEvictCandidate> relief_vs_shared = {
            {0, true, false, false, 10, 5, /*need=*/1, /*excl=*/5},
            {1, true, false, false, 99, 5, /*need=*/1, /*excl=*/0},
        };
        check(shared_kv_pick_active_victim(relief_vs_shared, /*deficit=*/2) == 0,
              "active victim prefers slot 0 whose single termination resolves deficit=2 over 0-exclusive slot 1");

        // Equal demand & deficit relief: still picks newest admitted slot (least decode work lost).
        const std::vector<SharedKvSlotEvictCandidate> equal_demand = {
            {0, true, false, false, 10, 5, /*need=*/1, /*excl=*/5},
            {1, true, false, false, 99, 5, /*need=*/1, /*excl=*/5},
        };
        check(shared_kv_pick_active_victim(equal_demand, /*deficit=*/2) == 1,
              "active victim breaks equal demand/relief ties by newest admitted slot 1");

        // All active slots need 0 (e.g., unavoidable interior pad deficit): prefer slot owning exclusive pages.
        const std::vector<SharedKvSlotEvictCandidate> zero_demand_excl = {
            {0, true, false, false, 99, 5, /*need=*/0, /*excl=*/0},
            {1, true, false, false, 10, 5, /*need=*/0, /*excl=*/3},
        };
        check(shared_kv_pick_active_victim(zero_demand_excl, /*deficit=*/1) == 1,
              "zero-demand fallback picks slot 1 with exclusive pages over shared-only slot 0");
    }

    // The reader has joined, but the active request still needs its prefix through the drain.
    {
        SharedKvPageCore c;
        c.init(1, 4);
        int32_t table[] = {-1};
        int64_t pages = 0;
        bool main_ss_in_use = false;
        auto reclaim_idle_main = [&] {
            if (!main_ss_in_use) c.release_from(table, pages, 0);
        };
        {
            SharedKvMainUse request(main_ss_in_use);
            check(c.prepare_write(table, 1, pages, 0, 3, err).ok, "concurrent read fills the main arena");
            reclaim_idle_main();
            check(pages == 1 && table[0] >= 0 && c.prepare_write(table, 1, pages, 3, 1, err).ok,
                  "post-join drain keeps the request's prefix mapped");
        }
        reclaim_idle_main();
        check(!main_ss_in_use && pages == 0 && c.free_pages() == 1, "request exit makes idle main reclaimable");
    }

    // Two committed tokens fit; only the first slot's proposal crosses a page boundary.
    {
        SharedKvPageCore c;
        c.init(2, 4);
        int32_t a[] = {-1, -1}, b[] = {-1, -1};
        int64_t na = 0, nb = 0;
        check(c.prepare_write(a, 2, na, 0, 3, err).ok && c.prepare_write(b, 2, nb, 0, 1, err).ok,
              "ordinary MTP replay: both slots have an open page");
        const int64_t deficit = c.estimate_write_pages(a, 2, 3, 2) + c.estimate_write_pages(b, 2, 1, 2) - c.free_pages();
        check(deficit == 1 && shared_kv_retry_without_drafts(4, 2, deficit, false),
              "ordinary MTP replay: retry without proposals before selecting a victim");
        check(c.prepare_write(a, 2, na, 3, 1, err).ok && c.prepare_write(b, 2, nb, 1, 1, err).ok,
              "ordinary MTP replay: one-row retry advances both slots");
        check(!shared_kv_retry_without_drafts(4, 2, 0, false) && shared_kv_retry_without_drafts(4, 2, 0, true)
              && !shared_kv_retry_without_drafts(2, 2, 1, true),
              "MTP: keep fitting drafts, retry a raced OOM, never retry an already bare window");
    }

    // A stage may prepare the proposal before the next slot runs out of pages.
    {
        SharedKvPageCore c;
        c.init(3, 4);
        int32_t table[2][2] = {{-1, -1}, {-1, -1}};
        int64_t pages[2] = {};
        check(c.prepare_write(table[0], 2, pages[0], 0, 5, err).ok &&
              c.prepare_write(table[1], 2, pages[1], 0, 4, err).ok &&
              !c.prepare_write(table[1], 2, pages[1], 4, 1, err).ok,
              "partial preparation: a draft took the page needed by the next real row");
        const int rows[] = {0, 0, 1};
        const int64_t pos[] = {3, 4, 4};
        shared_kv_trim_proposals(rows, pos, 3, [&](int b, int64_t keep) {
            c.release_from(table[b], pages[b], (keep + 3) / 4);
        });
        check(pages[0] == 1 && table[0][0] >= 0 && c.prepare_write(table[1], 2, pages[1], 4, 1, err).ok,
              "partial preparation: removing the proposal frees its page, keeping both requests");
    }

    // The newer slot in the next group fits independently and must never be considered.
    {
        const std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, true, false, false, 1, 2, 1, 2}, {1, true, false, false, 2, 2, 1, 2},
            {2, true, false, false, 3, 2, 1, 2},
        };
        auto snapshot = [&](int slot, int, int) { return cands[(size_t) slot]; };
        int rows[] = {0, 1};
        check(shared_kv_pick_window_victim(rows, 2, 1, snapshot) == 1,
              "stage 0: two pages needed, one free: never end slot 2 in the other group");
        int forced[] = {2, 2};
        check(shared_kv_pick_window_victim(forced, 2, 1, snapshot) == 2,
              "read-ahead: use actual owners, not the borrowed group's slot range");
    }
    {
        int rows[] = {4, 5, 6, 7}, src[4] = {};
        int32_t tok[] = {40, 0, 60, 0};
        int64_t pos[] = {3, 0, 2, 0};
        const int n = batch_select_rows(rows, tok, pos, 4, src, [](int b, int) { return b == 4 || b == 6; });
        check(n == 2 && rows[0] == 4 && rows[1] == 6 && tok[1] == 60 && pos[1] == 2 &&
              src[0] == 0 && src[1] == 2 && !batch_rows_error(rows, n, pos, 8, 4, 4, true, 8),
              "compact interior and tail holes, preserving slot IDs, handoff base and positions");

        // With [R][bo][inj] planar storage, even trimming the tail changes two base offsets.
        auto replay = [&](const std::vector<int>& kept) {
            constexpr int S = 4, N = 3, HC = 2;
            std::vector<int> hand(S * (HC * N + N + HC));
            for (int i = 0; i < (int) hand.size(); ++i) hand[i] = i;
            batch_repack_handoff(S, (int) kept.size(), kept.data(), N, HC,
                [&](int64_t dst, int64_t from, int64_t width) {
                    for (int64_t j = 0; j < width; ++j) hand[dst + j] = hand[from + j];
                });
            int p = 0, off = 0;
            for (int width : {HC * N, N, HC}) {
                for (int r : kept) for (int j = 0; j < width; ++j)
                    if (hand[p++] != off + r * width + j) return false;
                off += S * width;
            }
            return true;
        };
        check(replay({0, 1, 2}) && replay({0, 2}) && replay({1, 3}) && replay({3}),
              "later stage: all three handoff planes survive tail, interior and leading removals");
        int draft_rows[] = {4, 4, 6, 6};
        const int bare = batch_select_rows(draft_rows, tok, pos, 4, src, [](int, int j) { return j == 0; });
        check(bare == 2 && draft_rows[0] == 4 && draft_rows[1] == 6 && src[0] == 0 && src[1] == 2,
              "deferred MTP: remove speculative rows while retaining each first saved commit row");
    }

    // 14. Incremental save range coalescing [start_page, n_pages) & ConversationBuffer prefix reuse invariants
    {
        // Fragmented physical page table (e.g. after interleaved multi-slot alloc/free + partial-page CoW):
        // logical pages 0..8 -> physical [19, 20, 7, 8, 31, 4, 5, 6, 12], page 9 unmapped (-1).
        const int32_t frag_pt[10] = {19, 20, 7, 8, 31, 4, 5, 6, 12, -1};
        std::vector<SharedKvPageRun> r_all, r_inc, r_empty;
        std::string rerr;
        check(shared_kv_coalesce_runs(frag_pt, 0, 9, r_all, rerr) && r_all.size() == 5 &&
              r_all[0].logical_start == 0 && r_all[0].phys_start == 19 && r_all[0].count == 2 &&
              r_all[3].logical_start == 5 && r_all[3].phys_start == 4 && r_all[3].count == 3 &&
              r_all[4].logical_start == 8 && r_all[4].phys_start == 12 && r_all[4].count == 1,
              "fragmented 9-page table coalesces into 5 exact physical runs");
        check(shared_kv_coalesce_runs(frag_pt, 5, 9, r_inc, rerr) && r_inc.size() == 2 &&
              r_inc[0].logical_start == 5 && r_inc[0].phys_start == 4 && r_inc[0].count == 3 &&
              r_inc[1].logical_start == 8 && r_inc[1].phys_start == 12 && r_inc[1].count == 1,
              "incremental coalesce [5, 9) skips prefix [0, 5) and preserves true logical offsets");
        check(shared_kv_coalesce_runs(frag_pt, 9, 9, r_empty, rerr) && r_empty.empty(),
              "empty suffix [n_pages, n_pages) emits 0 runs without touching unmapped tail");
        check(!shared_kv_coalesce_runs(frag_pt, -1, 5, r_inc, rerr) &&
              !shared_kv_coalesce_runs(frag_pt, 6, 5, r_inc, rerr) &&
              !shared_kv_coalesce_runs(nullptr, 0, 1, r_inc, rerr) &&
              !shared_kv_coalesce_runs(frag_pt, 4, 10, r_inc, rerr),
              "range coalesce rejects negative/inverted bounds, null page_table, and unmapped suffix page");

        // Simulate physical arena + CoW boundary divergence + incremental save vs full save across page boundaries.
        constexpr size_t pb = 64;
        SharedKvPageCore sim;
        sim.init(32, 4);
        std::vector<uint8_t> phys_arena(32 * pb, 0);
        std::vector<int32_t> pt_donor(32, -1), pt_work(32, -1);
        int64_t act_donor = 0, act_work = 0, sh_n = 0;
        // Scramble free_list order first so physical pages are non-contiguous.
        std::vector<int32_t> pt_tmp1(32, -1), pt_tmp2(32, -1);
        int64_t a1 = 0, a2 = 0;
        check(sim.prepare_write(pt_tmp1.data(), 32, a1, 0, 20, rerr).ok &&
              sim.prepare_write(pt_tmp2.data(), 32, a2, 0, 20, rerr).ok, "scramble setup");
        sim.release_from(pt_tmp1.data(), a1, 0);
        check(sim.prepare_write(pt_donor.data(), 32, act_donor, 0, 12, rerr).ok, "donor first 12 tokens");
        sim.release_from(pt_tmp2.data(), a2, 0);
        check(sim.prepare_write(pt_donor.data(), 32, act_donor, 12, 13, rerr).ok, "donor grows to 25 tokens (fragmented)");

        auto write_logical_cell = [&](const int32_t* pt, int64_t cell, uint8_t tag) {
            const int64_t p = cell / 4, slot = cell % 4;
            const size_t cell_bytes = pb / 4;
            uint8_t* dst = phys_arena.data() + (size_t) pt[p] * pb + (size_t) slot * cell_bytes;
            for (size_t j = 0; j < cell_bytes; ++j) dst[j] = (uint8_t) (tag ^ (uint8_t) (cell * 13 + j));
        };
        for (int64_t c = 0; c < 25; ++c) write_logical_cell(pt_donor.data(), c, 0x31);

        auto save_sim = [&](const int32_t* pt, int64_t upto, int64_t unchanged,
                            std::vector<uint8_t>& image, size_t& copied, size_t& reused) -> bool {
            const int64_t cells = ((upto + 3) / 4) * 4;
            const int64_t whole_cells = (unchanged / 4) * 4;
            const int64_t start_p = whole_cells / 4, end_p = cells / 4;
            const size_t keep = (size_t) start_p * pb;
            if (keep > image.size()) return false;
            image.resize((size_t) end_p * pb);
            std::vector<SharedKvPageRun> sr;
            if (!shared_kv_coalesce_runs(pt, start_p, end_p, sr, rerr)) return false;
            copied = 0;
            for (const SharedKvPageRun& r : sr) {
                const size_t bytes = (size_t) r.count * pb;
                std::copy_n(phys_arena.data() + (size_t) r.phys_start * pb, bytes,
                            image.data() + (size_t) r.logical_start * pb);
                copied += bytes;
            }
            reused = keep;
            return true;
        };

        std::vector<uint8_t> base_img;
        size_t copied0 = 0, reused0 = 0;
        check(save_sim(pt_donor.data(), 25, 0, base_img, copied0, reused0) && copied0 == 7 * pb && reused0 == 0,
              "cold fragmented save copies all 7 logical pages");

        // Share prefix (25 tokens -> partial page 6 has 1 valid cell) into pt_work, then CoW-append tokens 25..30.
        check(sim.share_prefix(pt_donor.data(), 32, pt_work.data(), 32, act_work, 25, sh_n, rerr),
              "share 25-token fragmented prefix to work slot");
        const auto prep_append = sim.prepare_write(pt_work.data(), 32, act_work, 25, 6, rerr);
        check(prep_append.ok && prep_append.cow_copies.size() == 1, "CoW splits partial boundary page 6");
        for (const SharedKvCowCopy& cc : prep_append.cow_copies) {
            std::copy_n(phys_arena.data() + (size_t) cc.src * pb, pb, phys_arena.data() + (size_t) cc.dst * pb);
        }
        for (int64_t c = 25; c < 31; ++c) write_logical_cell(pt_work.data(), c, 0x7a);

        std::vector<uint8_t> full_31, inc_31 = base_img;
        size_t full_c = 0, full_r = 0, inc_c = 0, inc_r = 0;
        check(save_sim(pt_work.data(), 31, 0, full_31, full_c, full_r) &&
              save_sim(pt_work.data(), 31, 25, inc_31, inc_c, inc_r),
              "incremental save after mid-page CoW growth succeeds");
        check(inc_31 == full_31 && inc_r == 6 * pb && inc_c == 2 * pb && inc_c + inc_r == full_c,
              "mid-page CoW incremental save reuses 6 completed pages, recopies boundary+new pages, 0-ULP exact");

        // Rewind & shrink: branch from token 13 (mid-page 3) to 15 tokens (4 pages total, shrinking from 8 pages).
        const auto prep_rewind = sim.prepare_write(pt_work.data(), 32, act_work, 13, 2, rerr);
        check(prep_rewind.ok, "prepare rewind write on work slot");
        for (const SharedKvCowCopy& cc : prep_rewind.cow_copies) {
            std::copy_n(phys_arena.data() + (size_t) cc.src * pb, pb, phys_arena.data() + (size_t) cc.dst * pb);
        }
        sim.release_from(pt_work.data(), act_work, 4);
        for (int64_t c = 13; c < 15; ++c) write_logical_cell(pt_work.data(), c, 0x55);

        std::vector<uint8_t> full_15, inc_15 = inc_31;
        check(save_sim(pt_work.data(), 15, 0, full_15, full_c, full_r) &&
              save_sim(pt_work.data(), 15, 13, inc_15, inc_c, inc_r),
              "incremental save after rewind + truncation succeeds");
        check(inc_15 == full_15 && inc_r == 3 * pb && inc_c == 1 * pb && inc_c + inc_r == full_c,
              "rewind + shrink incremental save truncates tail, recopies boundary page 3, 0-ULP exact");
    }

    std::printf(g_fail == 0 ? "shared_kv_pool_test: all passed\n" : "shared_kv_pool_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
