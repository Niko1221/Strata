#pragma once
// N-stage 2-parity overlapped pipeline scheduling helpers for --pipeline-windows 2 + STRATA_SPLIT_OVERLAP=1.
//
// With two window parities and distinct-GPU non-cyclic stages [0, n_stages), at most one window per parity traverses
// each boundary at once. Tracking per-stage front launch and completion bitmasks lets window A advance cleanly through
// all front stages [0, n_stages - 1) and enter the last stage without stalling between boundaries, while window B
// follows behind A one completed front stage at a time.

#include <cstdint>

namespace strata::core {

inline constexpr int kMaxOverlapStages = 32;

inline uint32_t pl_doomed_stage_mask(int d_fl_next) noexcept {
    if (d_fl_next <= 0) return 0u;
    if (d_fl_next >= 32) return ~0u;
    return (1u << d_fl_next) - 1u;
}

inline uint32_t pl_undoable_stage_mask(uint32_t doomed_mask, uint32_t d_fl_mask) noexcept {
    return doomed_mask & ~d_fl_mask;
}

inline bool pl_overlap_allowed(bool overlap_asked, bool pipe, int pipeline_windows, int n_stages, bool cyc_split,
                               bool distinct_stage_devs) noexcept {
    return overlap_asked && pipe && pipeline_windows >= 2 && n_stages >= 2 && n_stages <= kMaxOverlapStages &&
           !cyc_split && distinct_stage_devs;
}

inline bool pl_front_can_launch_a_mask(bool a_ready, int a_fl_next, uint32_t a_fl_mask, int pl_nf, bool pl_overlap,
                                       uint32_t doomed_mask, uint32_t d_fl_mask,
                                       uint32_t a_done_mask = ~0u) noexcept {
    if (!a_ready || a_fl_next < 0 || a_fl_next >= pl_nf) return false;
    if (!pl_overlap) return doomed_mask == 0u && d_fl_mask == 0u && a_fl_mask == 0u;
    const uint32_t bit = 1u << a_fl_next;
    if ((doomed_mask & bit) != 0u || (d_fl_mask & bit) != 0u) return false;
    // Under overlapped hand-off, fresh A (next seq) shares parity with doomed D: stage st writes boundary st->st+1
    // (hflag_out / hand-off buffer), so wait until D is no longer in flight on stage st+1.
    if (a_fl_next + 1 < pl_nf && (d_fl_mask & (1u << (a_fl_next + 1))) != 0u) return false;
    // 1-stage-ahead sliding launch: stage st >= 2 waits until st-2 has finished so only one stage ahead of the
    // active stage waits on its hand-off flag, keeping stages 2..N-1 idle for --adapt-async and avoiding multi-stage
    // wait_handoff PCIe polling.
    if (a_fl_next >= 2 && (a_done_mask & (1u << (a_fl_next - 2))) == 0u) return false;
    return true;
}

inline bool pl_front_can_launch_a(bool a_ready, int a_fl_next, uint32_t a_fl_mask, int pl_nf, bool pl_overlap,
                                  bool doomed, uint32_t a_done_mask = ~0u) noexcept {
    return pl_front_can_launch_a_mask(a_ready, a_fl_next, a_fl_mask, pl_nf, pl_overlap, doomed ? ~0u : 0u, 0u,
                                      a_done_mask);
}

inline bool pl_front_can_launch_b_mask(bool b_ready, int b_fl_next, uint32_t b_fl_mask, uint32_t a_done_mask, int pl_nf,
                                       int spec_depth, bool pl_overlap, uint32_t doomed_mask, uint32_t d_fl_mask,
                                       bool a_s1_done = false) noexcept {
    (void) pl_overlap;
    return b_ready && b_fl_next >= 0 && b_fl_next < pl_nf && b_fl_next < spec_depth &&
           doomed_mask == 0u && d_fl_mask == 0u && !a_s1_done && b_fl_mask == 0u &&
           ((a_done_mask & (1u << b_fl_next)) != 0u);
}

inline bool pl_front_can_launch_b(bool b_ready, int b_fl_next, uint32_t b_fl_mask, uint32_t a_done_mask, int pl_nf,
                                  int spec_depth, bool pl_overlap, bool doomed, bool a_s1_done = false) noexcept {
    return pl_front_can_launch_b_mask(b_ready, b_fl_next, b_fl_mask, a_done_mask, pl_nf, spec_depth, pl_overlap,
                                      doomed ? ~0u : 0u, 0u, a_s1_done);
}

inline bool pl_async_l1_enabled(bool pl_overlap, int env_mode, bool is_windows) noexcept {
    if (!pl_overlap) return false;
    if (env_mode >= 0) return env_mode != 0;
    return is_windows;
}

inline bool pl_high_prio_enabled(bool pl_overlap, int env_mode, bool is_windows) noexcept {
    if (env_mode >= 0) return env_mode != 0;
    return pl_overlap && is_windows;
}

inline bool pl_stage_stream_high_prio(bool high_prio_on, int st, bool is_hip, bool mtp_on_stage0) noexcept {
    if (!high_prio_on) return false;
    if (st == 0 && mtp_on_stage0 && !is_hip) return false;
    return true;
}

inline bool pl_last_stage_can_launch_a(bool ending, int a_fl_next, bool a_finished, bool a_s1, int pl_nf,
                                       bool pl_overlap, uint32_t a_done_mask = ~0u,
                                       bool defer_for_adapt = false) noexcept {
    if (ending || a_s1) return false;
    if (!pl_overlap || defer_for_adapt) return a_finished;
    return a_fl_next == pl_nf && (pl_nf < 2 || (a_done_mask & (1u << (pl_nf - 2))) != 0u);
}

inline bool pl_b_ready_for_verdict_l1(bool pl_overlap, bool b_s1, int b_fl_next, int pl_nf,
                                      uint32_t b_done_mask = ~0u, bool defer_for_adapt = false) noexcept {
    if (defer_for_adapt) return false;
    return pl_overlap && !b_s1 && b_fl_next == pl_nf && (pl_nf < 2 || (b_done_mask & (1u << (pl_nf - 2))) != 0u);
}

inline void pl_mark_front_launched(uint32_t& fl_mask, int& fl_next, int st) noexcept {
    fl_mask |= (1u << st);
    fl_next = st + 1;
}

inline bool pl_mark_front_done(uint32_t& fl_mask, uint32_t& done_mask, int& fr, int st, int pl_nf) noexcept {
    fl_mask &= ~(1u << st);
    done_mask |= (1u << st);
    while (fr < pl_nf && (done_mask & (1u << fr)) != 0u) ++fr;
    return fr == pl_nf;
}

}  // namespace strata::core
