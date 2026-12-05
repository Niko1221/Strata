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

    std::vector<int> a_order;
    while (pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false)) {
        const int st = a.fl_next;
        a_order.push_back(st);
        pl_mark_front_launched(a.fl_mask, a.fl_next, st);
    }
    check(a_order == std::vector<int>({0, 1, 2}), "A launches front stages 0->1->2 back-to-back");
    check(a.fl_mask == 0x7u && a.fl_next == 3, "A tracks all 3 front stages in flight");
    check(pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true),
          "V1(A) may launch once st=2 zeroes out hflag");
    a.s1 = true;
    check(!pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true), "V1(A) launches once");

    // B becomes ready before A finishes stage 0: B must wait on st=0 until A finishes st=0.
    b.ready = true;
    check(!pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false),
          "B cannot launch st=0 before A completes st=0");

    // A completes front stages 0 and 1, not yet 2.
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront), "A not finished after st=0");
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 1, kFront), "A not finished after st=1");

    std::vector<int> b_order;
    while (pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false)) {
        const int st = b.fl_next;
        a.com |= (1u << st);
        b_order.push_back(st);
        pl_mark_front_launched(b.fl_mask, b.fl_next, st);
    }
    check(b_order == std::vector<int>({0, 1}), "B launches only stages 0->1 completed by A");
    check(a.com == 0x3u, "A speculative commit mask records stages 0 and 1");
    check(!pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront),
          "V1(B) must NOT launch while B.fl_next < 3 (st=2 hflag not zeroed yet)");

    // A completes front stage 2 -> A is finished, now B launches stage 2.
    a.finished = pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 2, kFront);
    check(a.finished && a.fr == 3, "A finished when st=0,1,2 all complete");
    check(pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 100, true, false),
          "B can now launch st=2");
    a.com |= (1u << 2);
    pl_mark_front_launched(b.fl_mask, b.fl_next, 2);
    check(b.fl_next == 3 && a.com == 0x7u, "B has launched all 3 front stages");
    check(pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront),
          "on-path verdict can now launch V1(B) concurrently with MTP chain");
}

void test_partial_spec_depth_and_ooo_done() {
    constexpr int kFront = 3;
    SimWindow a{};
    SimWindow b{};
    a.ready = true;
    while (pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false))
        pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    // Out-of-order host completion polling: st=2, then st=0, then st=1.
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 2, kFront) && a.fr == 0, "fr holds at 0 until st=0 done");
    check(!pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 0, kFront) && a.fr == 1, "fr advances to 1");
    check(pl_mark_front_done(a.fl_mask, a.done_mask, a.fr, 1, kFront) && a.fr == 3, "fr jumps cleanly to 3");

    // STRATA_PIPELINE_SPEC_DEPTH=1: B launches st=0 only ahead of A's verdict.
    b.ready = true;
    int launched = 0;
    while (pl_front_can_launch_b(b.ready, b.fl_next, b.fl_mask, a.done_mask, kFront, 1, true, false)) {
        pl_mark_front_launched(b.fl_mask, b.fl_next, b.fl_next);
        ++launched;
    }
    check(launched == 1 && b.fl_next == 1, "spec_depth=1 limits B to front stage 0");
    check(!pl_b_ready_for_verdict_l1(true, b.s1, b.fl_next, kFront),
          "need_l1 is false when spec_depth capped B before st=2");

    // Promoted B -> next A finishes remaining front stages 1->2 before V1 launches.
    a = b;
    check(pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false) && a.fl_next == 1,
          "promoted window continues at front stage 1");
    while (pl_front_can_launch_a(a.ready, a.fl_next, a.fl_mask, kFront, true, false))
        pl_mark_front_launched(a.fl_mask, a.fl_next, a.fl_next);
    check(a.fl_next == 3 && pl_last_stage_can_launch_a(false, a.fl_next, a.finished, a.s1, kFront, true),
          "V1(promoted B) launches once remaining front stages 1,2 have zeroed flags");
}

void test_multistage_rollback_and_non_overlap() {
    constexpr int kFront = 3;
    // Rollback case: B launched st=0, st=1 and already finished st=0, still running st=1 when becoming D.
    SimWindow d{};
    d.ready = true;
    pl_mark_front_launched(d.fl_mask, d.fl_next, 0);
    pl_mark_front_launched(d.fl_mask, d.fl_next, 1);
    pl_mark_front_done(d.fl_mask, d.done_mask, d.fr, 0, kFront);
    check(d.fl_mask == (1u << 1), "doomed window tracks st=1 still in flight");

    // Next A cannot launch while doomed == true (d.fl_mask != 0).
    SimWindow n_a{};
    n_a.ready = true;
    check(!pl_front_can_launch_a(n_a.ready, n_a.fl_next, n_a.fl_mask, kFront, true, true),
          "new A waits while doomed window has front stages in flight");
    pl_mark_front_done(d.fl_mask, d.done_mask, d.fr, 1, kFront);
    check(d.fl_mask == 0u, "doomed window clears fl_mask once st=1 completes");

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

}  // namespace

int main() {
    test_gate_predicates();
    test_4stage_overlapped_order_and_verdict();
    test_partial_spec_depth_and_ooo_done();
    test_multistage_rollback_and_non_overlap();
    std::printf("pipeline_overlap_test: %d checks passed\n", g_checks);
    return 0;
}
