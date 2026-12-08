// CPU unit test for N-stage 2-parity overlapped pipeline scheduling logic.
#include "strata/core/pipeline_overlap.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

namespace {

int g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int popcount_u32(uint32_t x) {
    int n = 0;
    while (x != 0u) {
        x &= (x - 1u);
        ++n;
    }
    return n;
}

struct SimWindow {
    bool ready = false;
    bool s1 = false;
    bool finished = false;
    int fl_next = 0;
    int fr = 0;
    uint32_t fl_mask = 0;
    uint32_t done_mask = 0;
    uint32_t com = 0;
};

void test_gate_predicates() {
    check(!pl_overlap_allowed(false, true, 2, 4, false, true), "overlap_asked=false rejects");
    check(!pl_overlap_allowed(true, false, 2, 4, false, true), "pipe=false rejects");
    check(!pl_overlap_allowed(true, true, 1, 4, false, true), "pipeline_windows<2 rejects");
    check(!pl_overlap_allowed(true, true, 2, 1, false, true), "n_stages=1 rejects");
    check(!pl_overlap_allowed(true, true, 2, 4, true, true), "cyclic split rejects");
    check(!pl_overlap_allowed(true, true, 2, 4, false, false), "duplicate stage devices reject");
    check(!pl_overlap_allowed(true, true, 2, kMaxOverlapStages + 1, false, true), "n_stages>32 rejects");
    check(pl_overlap_allowed(true, true, 2, 2, false, true), "2-stage non-cyclic distinct allows");
    check(pl_overlap_allowed(true, true, 2, 4, false, true), "4-stage non-cyclic distinct allows");
    check(pl_overlap_allowed(true, true, 2, kMaxOverlapStages, false, true), "32-stage distinct allows");
}

void test_4stage_overlapped_order_and_verdict() {
    constexpr int kFront = 3;   // 4-stage split: front stages 0, 1, 2; last stage V1
    SimWindow a{};
    SimWindow b{};
    a.ready = true;

    // 1-stage-ahead sliding launch: at t=0 only stages 0 and 1 launch; stage 2 waits until st=0 completes.
    std::vector<int> a_order;
    while (pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask)) {
        const int st = a.fl_next;
        a_order.push_back(st);
        pl_mark_front_launched(a.fl_mask, a.fl_next, st);
    }
    check(a_order == std::vector<int>({0, 1}), "A launches sliding window stages 0->1 initially");
    check(a.fl_mask == 0x3u && a.fl_next == 2, "A tracks front stages 0 and 1 in flight");
    check(!pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask),
          "st=2 holds until st=0 finishes (1-stage-ahead sliding launch)");

    // B becomes ready before A finishes stage 0: B must wait on st=0 until A finishes st=0.
    b.ready = true;
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B cannot launch st=0 before A completes st=0");

    // A completes st=0 -> st=2 unlocks; st=3 (V1) still waits until st=1 finishes.
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront), "A not finished after st=0");
    check(pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask),
          "st=2 unlocks once st=0 finishes");
    a_order.push_back(a.fl_next);
    pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    check(a_order == std::vector<int>({0, 1, 2}) && a.fl_next == 3, "A launches st=2 after st=0 finishes");
    check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask),
          "V1(A) holds while st=1 has not completed yet");

    // A completes st=1 -> V1(A) unlocks even while st=2 is still in flight.
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 1, kFront), "A not finished after st=1 (st=2 in flight)");
    check(pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask),
          "V1(A) may launch once st=1 completes and st=2 zeroes out hflag");
    a.s1 = true;
    check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask), "V1(A) launches once");

    // If A's verdict is already ready (a_s1_done == true), B must never pre-launch.
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, true),
          "B does not launch when a_s1_done is already true");

    // B launches sequentially one front stage at a time (b_fl_mask == 0u required).
    std::vector<int> b_order;
    check(pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B can launch st=0 once A completes st=0");
    a.com |= (1u << 0);
    b_order.push_back(0);
    pl_mark_front_launched(b.fl_mask, b.fl_next, 0);
    check(b.fl_mask == 0x1u && b.fl_next == 1, "B tracks st=0 in flight");
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B waits for st=0 to finish (b_fl_mask == 0u) before launching st=1 even though A completed st=1");

    check(!pl_mark_front_done(b.fl_mask, b.done_mask, b.fr, 0, kFront), "B not finished after st=0");
    check(b.fl_mask == 0u, "B clears b_fl_mask after st=0 completes");
    check(pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B can launch st=1 after st=0 finishes");
    a.com |= (1u << 1);
    b_order.push_back(1);
    pl_mark_front_launched(b.fl_mask, b.fl_next, 1);
    check(b.fl_mask == 0x2u && b.fl_next == 2, "B tracks st=1 in flight");
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B cannot launch st=2 while st=1 is in flight and A has not completed st=2");

    check(!pl_mark_front_done(b.fl_mask, b.done_mask, b.fr, 1, kFront), "B not finished after st=1");
    check(b.fl_mask == 0u && a.com == 0x3u, "B clears b_fl_mask after st=1; A speculative commit mask has 0,1");
    check(!pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront, b.done_mask),
          "V1(B) must NOT launch while B.fl_next < 3 (st=2 hflag not zeroed yet)");

    // A completes front stage 2 -> A is finished, now B launches stage 2.
    a.finished = pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 2, kFront);
    check(a.finished && a.fr == 3, "A finished when st=0,1,2 all complete");
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, true),
          "B still refuses st=2 if A.s1_done became true before launch");
    check(pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B can now launch st=2");
    a.com |= (1u << 2);
    b_order.push_back(2);
    pl_mark_front_launched(b.fl_mask, b.fl_next, 2);
    check(b_order == std::vector<int>({0, 1, 2}), "B launched front stages 0->1->2 sequentially");
    check(b.fl_next == 3 && a.com == 0x7u, "B has launched all 3 front stages");
    check(!pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront, 0x1u),
          "need_l1 requires B st=1 done before launching V1(B)");
    check(pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront, b.done_mask),
          "on-path verdict can now launch V1(B) concurrently with MTP chain");
}

void test_partial_spec_depth_and_ooo_done() {
    constexpr int kFront = 3;
    SimWindow a{};
    SimWindow b{};
    a.ready = true;
    while (pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask))
        pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    // st=0 completes -> st=2 launches; out-of-order completion st=2 before st=1.
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront) && a.fr == 1, "fr advances to 1 after st=0");
    check(pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask),
          "st=2 launches after st=0 completes");
    pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 2, kFront) && a.fr == 1, "fr holds at 1 until st=1 done");
    check(pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 1, kFront) && a.fr == 3, "fr jumps cleanly to 3");

    // STRATA_PIPELINE_SPEC_DEPTH=1: B launches st=0 only ahead of A's verdict.
    b.ready = true;
    int launched = 0;
    while (pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 1, true, false, false)) {
        pl_mark_front_launched(b.fl_mask, b.fl_next, b.fl_next);
        ++launched;
    }
    check(launched == 1 && b.fl_next == 1 && b.fl_mask == 0x1u, "spec_depth=1 limits B to front stage 0");
    check(!pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront, b.done_mask),
          "need_l1 is false when spec_depth capped B before st=2");

    // Promoted B -> next A launches st=1 immediately, holds st=2 until st=0 completes, and holds V1 until st=1 completes.
    a = b;
    check(pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask) && a.fl_next == 1,
          "promoted window continues at front stage 1");
    pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    check(!pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask),
          "promoted B->A waits on st=2 until st=0 completes");
    pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront);
    check(pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false, a.done_mask),
          "promoted B->A launches st=2 after st=0 completes");
    pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask),
          "V1(promoted B) waits until st=1 completes");
    pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 1, kFront);
    check(a.fl_mask == 0x4u && a.fl_next == 3 &&
              pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask),
          "V1(promoted B) launches once st=1 completes and st=2 has zeroed hflag");
}

void test_multistage_rollback_and_non_overlap() {
    constexpr int kFront = 3;
    // Sequential speculative B ensures a doomed 4-stage rollback D has at most 1 front stage in flight.
    SimWindow a{};
    a.ready = true;
    for (int st = 0; st < kFront; ++st) {
        pl_mark_front_launched(a.fl_mask, a.fl_next, st);
        pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, st, kFront);
    }

    SimWindow b{};
    b.ready = true;
    check(pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B launches st=0");
    pl_mark_front_launched(b.fl_mask, b.fl_next, 0);
    check(popcount_u32(b.fl_mask) <= 1, "B never has more than 1 front stage in flight (st=0)");
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B cannot launch st=1 while st=0 is still in flight");
    pl_mark_front_done(b.fl_mask, b.done_mask, b.fr, 0, kFront);
    check(pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false, false),
          "B launches st=1 once st=0 finishes");
    pl_mark_front_launched(b.fl_mask, b.fl_next, 1);
    check(popcount_u32(b.fl_mask) <= 1, "B never has more than 1 front stage in flight (st=1)");

    // Verdict disagrees while st=1 is in flight -> B becomes doomed D.
    SimWindow d = b;
    check(popcount_u32(d.fl_mask) <= 1 && d.fl_mask == (1u << 1),
          "doomed 4-stage rollback D has at most 1 front stage in flight");

    // Next A cannot launch while doomed == true (d.fl_mask != 0).
    SimWindow n_a{};
    n_a.ready = true;
    check(!pl_front_can_launch_a(n_a.ready, n_a.fl_next, n_a.fl_mask, kFront, true, true),
          "new A waits while doomed window has front stages in flight");
    pl_mark_front_done(d.fl_mask, d.done_mask, d.fr, 1, kFront);
    check(d.fl_mask == 0u, "doomed window clears fl_mask once st=1 completes");

    // 2-stage behavior (n_stages = 2, kFront2 = 1) with pl_overlap=true and pl_overlap=false.
    constexpr int kFront2 = 1;
    for (bool ov : {true, false}) {
        SimWindow a2{};
        SimWindow b2{};
        a2.ready = true;
        b2.ready = true;
        check(pl_front_can_launch_a(a2.ready, a2.fl_next, a2.fl_mask, kFront2, ov, false), "2-stage A launches st=0");
        pl_mark_front_launched(a2.fl_mask, a2.fl_next, 0);
        check(!pl_front_can_launch_a(a2.ready, a2.fl_next, a2.fl_mask, kFront2, ov, false),
              "2-stage A has no more front stages");
        check(pl_last_stage_can_launch_a(false, a2.fl_next, a2.finished, a2.s1, kFront2, ov) == ov,
              "2-stage V1(A) waits for finished when non-overlapped, launches immediately when overlapped");
        check(!pl_front_can_launch_b(b2.ready, b2.fl_next, b2.fl_mask, a2.done_mask, kFront2, 100, ov, false, false),
              "2-stage B waits for A st=0 done");
        a2.finished = pl_mark_front_done(a2.fl_mask, a2.done_mask, a2.fr, 0, kFront2);
        check(a2.finished && pl_last_stage_can_launch_a(false, a2.fl_next, a2.finished, a2.s1, kFront2, ov),
              "2-stage A finished enables V1(A)");
        check(!pl_front_can_launch_b(b2.ready, b2.fl_next, b2.fl_mask, a2.done_mask, kFront2, 100, ov, false, true),
              "2-stage B blocked when a_s1_done=true");
        check(pl_front_can_launch_b(b2.ready, b2.fl_next, b2.fl_mask, a2.done_mask, kFront2, 100, ov, false, false),
              "2-stage B launches st=0 once A finishes st=0");
        pl_mark_front_launched(b2.fl_mask, b2.fl_next, 0);
        check(pl_b_ready_for_verdict_l1(ov, b2.s1, b2.fl_next, kFront2) == ov,
              "2-stage need_l1 matches overlap mode once B launches st=0");
    }

    // Non-overlapped 4-stage mode (pl_overlap=false): at most 1 front stage in flight at once, V1 waits for finished.
    SimWindow ser{};
    ser.ready = true;
    for (int expected_st = 0; expected_st < kFront; ++expected_st) {
        int launches = 0;
        while (pl_front_can_launch_a(ser.ready, ser.fl_next, ser.fl_mask, kFront, false, false)) {
            pl_mark_front_launched(ser.fl_mask, ser.fl_next, ser.fl_next);
            ++launches;
            break;
        }
        check(launches == 1 && ser.fl_next == expected_st + 1, "non-overlap launches 1 front stage at a time");
        check(!pl_front_can_launch_a(ser.ready, ser.fl_next, ser.fl_mask, kFront, false, false),
              "non-overlap blocks next stage while one is in flight");
        check(!pl_last_stage_can_launch_a(false, ser.fl_next, ser.finished, ser.s1, kFront, false),
              "non-overlap blocks V1 until all front stages finish");
        ser.finished = pl_mark_front_done(ser.fl_mask, ser.done_mask, ser.fr, expected_st, kFront);
    }
    check(ser.finished && pl_last_stage_can_launch_a(false, ser.fl_next, ser.finished, ser.s1, kFront, false),
          "non-overlap enables V1 only once finished");
}

void test_backend_adaptive_defaults() {
    // pl_async_l1_enabled(pl_overlap, env_mode, is_windows)
    check(!pl_async_l1_enabled(false, -1, true), "async_l1 disabled when !pl_overlap (auto Win)");
    check(!pl_async_l1_enabled(false, 1, true), "async_l1 disabled when !pl_overlap even if env=1");
    check(!pl_async_l1_enabled(false, 1, false), "async_l1 disabled when !pl_overlap (POSIX env=1)");
    check(pl_async_l1_enabled(true, -1, true), "async_l1 auto on for Windows WDDM");
    check(!pl_async_l1_enabled(true, -1, false), "async_l1 auto off for POSIX/Linux");
    check(!pl_async_l1_enabled(true, 0, true), "async_l1 explicit 0 overrides Windows auto");
    check(!pl_async_l1_enabled(true, 0, false), "async_l1 explicit 0 stays off on POSIX");
    check(pl_async_l1_enabled(true, 1, true), "async_l1 explicit 1 stays on on Windows");
    check(pl_async_l1_enabled(true, 1, false), "async_l1 explicit 1 overrides POSIX auto");

    // pl_high_prio_enabled(pl_overlap, env_mode, is_windows)
    check(!pl_high_prio_enabled(false, -1, true), "high_prio auto off when !pl_overlap (Win)");
    check(!pl_high_prio_enabled(false, -1, false), "high_prio auto off when !pl_overlap (POSIX)");
    check(pl_high_prio_enabled(true, -1, true), "high_prio auto on when pl_overlap && Windows");
    check(!pl_high_prio_enabled(true, -1, false), "high_prio auto off on POSIX/Linux");
    check(!pl_high_prio_enabled(true, 0, true), "high_prio explicit 0 overrides Windows auto");
    check(pl_high_prio_enabled(true, 1, false), "high_prio explicit 1 overrides POSIX auto");
    check(pl_high_prio_enabled(false, 1, false), "high_prio explicit 1 applies even if !pl_overlap");
    check(!pl_high_prio_enabled(true, 0, false), "high_prio explicit 0 off on POSIX");

    // pl_stage_stream_high_prio(high_prio_on, st, is_hip, mtp_on_stage0)
    for (int st : {0, 1, 2}) {
        for (bool is_hip : {false, true}) {
            for (bool mtp0 : {false, true}) {
                check(!pl_stage_stream_high_prio(false, st, is_hip, mtp0),
                      "stage stream stays default priority when high_prio_on=false");
            }
        }
    }
    check(!pl_stage_stream_high_prio(true, 0, false, true),
          "CUDA Stage 0 protects mtp.cs_ even when high_prio_on=true");
    check(pl_stage_stream_high_prio(true, 0, true, true),
          "HIP Stage 0 still elevates when high_prio_on=true");
    check(pl_stage_stream_high_prio(true, 0, false, false),
          "CUDA Stage 0 elevates when MTP is not on Stage 0");
    check(pl_stage_stream_high_prio(true, 1, false, true),
          "CUDA Stage 1+ elevates when high_prio_on=true");
    check(pl_stage_stream_high_prio(true, 2, false, true),
          "CUDA Stage 2+ elevates when high_prio_on=true");
    check(pl_stage_stream_high_prio(true, 1, true, true),
          "HIP Stage 1+ elevates when high_prio_on=true");
}

void test_per_stage_rollback_and_masks() {
    constexpr int kFront = 3;

    check(pl_doomed_stage_mask(0) == 0u, "d_fl_next=0 mask is 0");
    check(pl_doomed_stage_mask(1) == 0x1u, "d_fl_next=1 mask is 0b001");
    check(pl_doomed_stage_mask(2) == 0x3u, "d_fl_next=2 mask is 0b011");
    check(pl_doomed_stage_mask(3) == 0x7u, "d_fl_next=3 mask is 0b111");
    check(pl_doomed_stage_mask(32) == ~0u, "d_fl_next=32 mask is ~0u");
    check(pl_undoable_stage_mask(0x7u, 0x4u) == 0x3u, "stages 0,1 undoable while D runs st=2");

    // 4-stage overlapped rollback with D in flight on stage 2 (d_fl_mask = 0b100, doomed_mask = 0b111).
    {
        uint32_t doomed_mask = pl_doomed_stage_mask(3);
        uint32_t d_fl_mask = 0x4u;
        const uint32_t undoable = pl_undoable_stage_mask(doomed_mask, d_fl_mask);
        check(undoable == 0x3u, "stages 0 and 1 undo immediately while D runs st=2");
        doomed_mask &= ~undoable;
        check(doomed_mask == 0x4u, "only stage 2 stays pending undo");

        SimWindow a{};
        a.ready = true;
        check(pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, true, doomed_mask, d_fl_mask),
              "A can launch st=0 while D runs st=2 (parity boundary 0->1 clear)");
        pl_mark_front_launched(a.fl_mask, a.fl_next, 0);
        check(a.fl_next == 1 && a.fl_mask == 0x1u, "A launched st=0");

        // B2 must remain blocked while any doomed/in-flight rollback stage remains.
        check(!pl_front_can_launch_b_mask(true, 0, 0u, 0x1u, kFront, 100, true, doomed_mask, d_fl_mask, false),
              "B remains blocked while doomed_mask != 0 and d_fl_mask != 0");
        check(!pl_front_can_launch_b_mask(true, 0, 0u, 0x1u, kFront, 100, true, 0u, d_fl_mask, false),
              "B remains blocked while d_fl_mask != 0");
        check(!pl_front_can_launch_b_mask(true, 0, 0u, 0x1u, kFront, 100, true, doomed_mask, 0u, false),
              "B remains blocked while doomed_mask != 0");

        // Parity boundary 1->2 protection: A cannot launch st=1 while D is still on st=2.
        check(!pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, true, doomed_mask, d_fl_mask),
              "A waits before st=1 while D runs st=2 under overlap");

        // D finishes stage 2, then stage 2 undoes.
        d_fl_mask &= ~(1u << 2);
        const uint32_t undoable2 = pl_undoable_stage_mask(doomed_mask, d_fl_mask);
        check(undoable2 == 0x4u, "stage 2 becomes undoable once D finishes st=2");
        doomed_mask &= ~undoable2;
        check(doomed_mask == 0u && d_fl_mask == 0u, "doomed cleared after st=2 undo");

        std::vector<int> rem;
        while (pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, true, doomed_mask, d_fl_mask,
                                          a.done_mask)) {
            const int st = a.fl_next;
            rem.push_back(st);
            pl_mark_front_launched(a.fl_mask, a.fl_next, st);
        }
        check(rem == std::vector<int>({1}), "A launches st=1; st=2 holds while st=0 is still in flight");
        pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront);
        check(pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, true, doomed_mask, d_fl_mask,
                                         a.done_mask),
              "A unlocks st=2 after st=0 completes");
        pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
        check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask),
              "V1(A) holds until st=1 completes");
        pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 1, kFront);
        check(pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true, a.done_mask),
              "V1(A) launches once st=1 finishes and st=2 zeroed hflag");
    }

    // 4-stage rollback with D in flight on stage 1 (d_fl_mask = 0b010, after st=0 undo doomed_mask = 0b010).
    {
        const uint32_t d_fl_mask = 0x2u;
        const uint32_t doomed_mask = 0x2u;
        SimWindow a{};
        a.ready = true;
        check(!pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, true, doomed_mask, d_fl_mask),
              "overlap blocks A st=0 while D runs st=1 (parity boundary 0->1 protected)");
        check(!pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, false, doomed_mask, d_fl_mask),
              "non-overlap blocks A st=0 until doomed D finishes all stages");
        check(pl_front_can_launch_a_mask(a.ready, a.fl_next, a.fl_mask, kFront, false, 0u, 0u),
              "non-overlap allows A st=0 once doomed D and undo clear");
    }
}

void test_sliding_launch_and_adapt_defer_invariants() {
    // 3-stage split (pl_nf = 2): t=0 launches stages 0 & 1; V1 (st=2) waits until st=0 completes.
    {
        constexpr int kFront3 = 2;
        SimWindow a{};
        a.ready = true;
        std::vector<int> order;
        while (pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront3, true, false, a.done_mask)) {
            order.push_back(a.fl_next);
            pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
        }
        check(order == std::vector<int>({0, 1}) && a.fl_next == 2, "3-stage A launches st=0,1 at t=0");
        check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront3, true, a.done_mask, false),
              "3-stage V1 holds until st=0 completes");
        pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront3);
        check(pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront3, true, a.done_mask, false),
              "3-stage V1 launches as soon as st=0 completes (while st=1 runs)");
    }

    // a_pl_idle window invariant across 2/3/4 stages: stages >= 2 stay idle while st-2 executes.
    for (int n_stages : {2, 3, 4}) {
        const int nf = n_stages - 1;
        SimWindow a{};
        a.ready = true;
        bool saw_idle_before_launch[4] = {true, true, false, false};
        for (int st = 0; st < nf; ++st) {
            if (st >= 2) {
                saw_idle_before_launch[st] = !pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, nf, true, false, a.done_mask);
            }
            while (!pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, nf, true, false, a.done_mask)) {
                pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, a.fr, nf);
            }
            pl_mark_front_launched(a.fl_mask, a.fl_next, st);
        }
        for (int st = 2; st < nf; ++st) {
            check(saw_idle_before_launch[st], "sliding launch keeps stages >= 2 idle prior to st-2 completion");
        }
        if (n_stages >= 3) {
            check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, nf, true, a.done_mask, false),
                  "last stage >= 2 waits idle until stage n_stages-3 completes");
        } else {
            check(pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, nf, true, a.done_mask, false),
                  "2-stage V1 overlaps with stage 0 when adapt is not deferring");
        }
    }

    // defer_for_adapt=true defers last-stage A and verdict V1(B) on both 2-stage and 4-stage splits.
    for (int nf : {1, 3}) {
        check(!pl_last_stage_can_launch_a(false, nf, false, false, nf, true, ~0u, true),
              "defer_for_adapt blocks overlapped V1(A) until a_finished=true");
        check(pl_last_stage_can_launch_a(false, nf, true, false, nf, true, ~0u, true),
              "defer_for_adapt allows V1(A) once a_finished=true");
        check(pl_last_stage_can_launch_a(false, nf, false, false, nf, true, ~0u, false),
              "overlapped V1(A) allowed when defer_for_adapt=false and done_mask ready");
        check(!pl_b_ready_for_verdict_l1(true, false, nf, nf, ~0u, true),
              "defer_for_adapt blocks verdict V1(B) launch");
        check(pl_b_ready_for_verdict_l1(true, false, nf, nf, ~0u, false),
              "verdict V1(B) allowed when defer_for_adapt=false and done_mask ready");
    }

    // Strict !pl_overlap isolation: ignore a_done_mask and defer_for_adapt.
    for (int nf : {1, 2, 3}) {
        check(pl_front_can_launch_a_mask(true, 0, 0u, nf, false, 0u, 0u, 0u) ==
                  pl_front_can_launch_a_mask(true, 0, 0u, nf, false, 0u, 0u, ~0u),
              "!pl_overlap front launch ignores a_done_mask");
        check(!pl_last_stage_can_launch_a(false, nf, false, false, nf, false, ~0u, false),
              "!pl_overlap never launches V1 before a_finished");
        check(pl_last_stage_can_launch_a(false, nf, true, false, nf, false, 0u, true),
              "!pl_overlap launches V1 on a_finished regardless of done_mask/defer");
        check(!pl_b_ready_for_verdict_l1(false, false, nf, nf, ~0u, false),
              "!pl_overlap never pre-launches V1(B)");
    }
}

}  // namespace

int main() {
    test_gate_predicates();
    test_4stage_overlapped_order_and_verdict();
    test_partial_spec_depth_and_ooo_done();
    test_multistage_rollback_and_non_overlap();
    test_backend_adaptive_defaults();
    test_per_stage_rollback_and_masks();
    test_sliding_launch_and_adapt_defer_invariants();
    std::printf("pipeline_overlap_test: %d checks passed\n", g_checks);
    return 0;
}
