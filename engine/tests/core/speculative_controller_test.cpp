// SPDX-License-Identifier: MIT
// tests/core/speculative_controller_test.cpp - Standalone CPU test for SpeculativeController.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/spec/speculative_controller.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strata::spec;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "speculative_controller_test line %d failed: %s\n", __LINE__, \
                         #expr);                                                            \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

void test_draft_skip_and_ev_block2() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 16;
    cfg.df2_skip_min = 6;
    cfg.shadow_skip_min = 5;
    cfg.bw_chain_enabled = true;
    cfg.draft_copy_enabled = true;
    cfg.min_block2_ev_gain = 1.02;

    SpeculativeController ctrl(cfg);

    // Raw lookup >= df2_skip_min compares lookup_match (NOT lookup_k).
    DraftContext ctx{};
    ctx.df2_active = true;
    ctx.lookup_k = 6;
    ctx.lookup_match = 3;
    ctx.lookup_source = 1;
    auto dp = ctrl.plan_draft(ctx);
    CHECK(!dp.skip_df2);

    ctx.lookup_match = 6;
    dp = ctrl.plan_draft(ctx);
    CHECK(dp.skip_df2);
    CHECK(!dp.use_draft_copy);
    CHECK(!dp.chain_block2);

    // Copy source with match >= 4 activates draft copy, only skips DF2 if copy_supplied.
    ctx.lookup_k = 3;
    ctx.lookup_match = 4;
    ctx.lookup_source = 2;
    ctx.copy_supplied = false;
    dp = ctrl.plan_draft(ctx);
    CHECK(dp.use_draft_copy);
    CHECK(!dp.skip_df2);
    ctx.copy_supplied = true;
    dp = ctrl.plan_draft(ctx);
    CHECK(dp.use_draft_copy);
    CHECK(dp.skip_df2);

    // Shadow source skip without draft_copy_enabled (positive and negative shadow_skip_min).
    SpecControllerConfig shadow_cfg = cfg;
    shadow_cfg.draft_copy_enabled = false;
    shadow_cfg.df2_skip_min = 0;
    SpeculativeController shadow_ctrl(shadow_cfg);
    ctx.lookup_source = 3;
    ctx.lookup_match = 5;
    ctx.lookup_k = 4;
    dp = shadow_ctrl.plan_draft(ctx);
    CHECK(dp.skip_df2);
    CHECK(!dp.use_draft_copy);

    shadow_cfg.shadow_skip_min = -5;
    SpeculativeController neg_shadow_ctrl(shadow_cfg);
    ctx.lookup_source = 3;
    ctx.lookup_match = 5;
    ctx.lookup_k = 4;
    CHECK(neg_shadow_ctrl.plan_draft(ctx).skip_df2);
    ctx.lookup_source = 4;
    CHECK(!neg_shadow_ctrl.plan_draft(ctx).skip_df2);

    // EV-based Block-2 gating without reach >= 0.72 wall:
    // 7 tokens at 0.92 -> reach = 0.92^7 ~= 0.558 (< 0.72), yet EV strongly favors chaining.
    const std::array<float, 7> moderate_b1 = {0.92f, 0.92f, 0.92f, 0.92f, 0.92f, 0.92f, 0.92f};
    double reach = 1.0;
    for (float p : moderate_b1) reach *= static_cast<double>(p);
    CHECK(reach < 0.72 && reach > 0.50);

    DraftContext b2_ctx{};
    b2_ctx.df2_active = true;
    b2_ctx.b1_count = 7;
    b2_ctx.b1_probs = moderate_b1.data();
    b2_ctx.max_draft_k = 15;
    dp = ctrl.plan_draft(b2_ctx);
    CHECK(dp.chain_block2);
    CHECK(!dp.skip_df2);
    CHECK(dp.target_k_cap == 15);

    // Very weak Block-1 survival (~0.10) declines Block-2 chaining.
    const std::array<float, 7> weak_b1 = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    double weak_reach = 1.0;
    for (float p : weak_b1) weak_reach *= static_cast<double>(p);
    CHECK(weak_reach < 0.15);
    b2_ctx.b1_probs = weak_b1.data();
    dp = ctrl.plan_draft(b2_ctx);
    CHECK(!dp.chain_block2);
}

void test_no_s_mtp_17_dead_branch_and_bucket_alignment() {
    for (int max_t : {16, 17, 18, 24, 32}) {
        SpecControllerConfig cfg{};
        cfg.max_window_t = max_t;
        cfg.bw_chain_enabled = true;
        SpeculativeController ctrl(cfg);

        std::vector<float> probs(static_cast<std::size_t>(max_t), 0.97f);
        CandidateSet cs{};
        cs.dprob = probs.data();
        cs.avail_k = max_t - 1;
        cs.n_b1 = 7;
        cs.n_b2 = 7;
        cs.from_lookup = false;
        cs.first_window = false;

        const auto dec = ctrl.choose_window(cs);
        CHECK(dec.used_bw_ev);
        CHECK(is_tc_aligned_width_bucket(dec.chosen_t));
        CHECK(dec.chosen_t != 17);
        CHECK(dec.chosen_t <= max_t);
        CHECK(dec.predicted_tok_per_ms > 0.0);
    }
}

void test_tile_cliff_prefers_16_over_17_and_24() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 24;
    cfg.bw_chain_enabled = true;
    SpeculativeController ctrl(cfg);

    // Smooth costs up to T=16, sharp tile cliff jumping at T=17.
    for (int t = 1; t <= 16; ++t) {
        ctrl.set_cost_override(t, 3.55 * (1.0 + 0.045 * static_cast<double>(t - 1)));
    }
    ctrl.set_cost_override(17, 10.50);
    for (int t = 18; t <= 24; ++t) {
        ctrl.set_cost_override(t, 10.50 + 0.40 * static_cast<double>(t - 17));
    }

    std::vector<float> high_probs(23, 0.99f);
    CandidateSet cs{};
    cs.dprob = high_probs.data();
    cs.avail_k = 23;
    cs.n_b1 = 7;
    cs.n_b2 = 7;
    cs.from_lookup = false;
    cs.first_window = false;

    const auto dec = ctrl.choose_window(cs);
    CHECK(dec.used_bw_ev);
    CHECK(dec.chosen_t == 16);
    CHECK(is_tc_aligned_width_bucket(dec.chosen_t));

    // When the cliff is removed, high acceptance ramps up to T=24.
    ctrl.clear_cost_overrides();
    const auto dec_smooth = ctrl.choose_window(cs);
    CHECK(dec_smooth.used_bw_ev);
    CHECK(dec_smooth.chosen_t == 24);
}

void test_low_acceptance_prose_and_first_window() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 32;
    cfg.bw_chain_enabled = true;
    SpeculativeController ctrl(cfg);

    std::vector<float> prose_probs(31, 0.35f);
    CandidateSet cs{};
    cs.dprob = prose_probs.data();
    cs.avail_k = 31;
    cs.n_b1 = 7;
    cs.n_b2 = 7;
    cs.from_lookup = false;
    cs.first_window = false;

    const auto dec = ctrl.choose_window(cs);
    CHECK(dec.used_bw_ev);
    CHECK(dec.chosen_t <= 4);
    CHECK(is_tc_aligned_width_bucket(dec.chosen_t));

    // first_window skips BW EV and stays within narrow cap <= 8.
    std::vector<float> hot_probs(31, 0.99f);
    cs.dprob = hot_probs.data();
    cs.first_window = true;
    const auto dec_first = ctrl.choose_window(cs);
    CHECK(!dec_first.used_bw_ev);
    CHECK(dec_first.chosen_t <= 8);
}

void test_observe_round_and_trace_replay() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 24;
    cfg.bw_chain_enabled = true;
    SpeculativeController ctrl(cfg);

    const double init_b1 = ctrl.cal_b1();
    const double init_b2 = ctrl.cal_b2();
    const double init_look = ctrl.cal_look();

    // Non-finite inputs must be ignored without corrupting state.
    RoundOutcome bad{};
    bad.chosen_t = 8;
    bad.verify_ms = std::numeric_limits<double>::quiet_NaN();
    bad.b1_ms = -1.0;
    bad.b2_ms = 999.0;
    ctrl.observe_round(bad);
    CHECK(std::isfinite(ctrl.cost_of(8)));
    CHECK(std::isfinite(ctrl.draft_ms()));
    CHECK(std::isfinite(ctrl.b2_ms()));

    // Observe over-optimistic Block-1 predictions (accepted 5 of 7 vs pred 6.8).
    for (int i = 0; i < 4; ++i) {
        RoundOutcome o{};
        o.chosen_t = 8;
        o.drafted = 7;
        o.accepted = 5;
        o.verify_ms = 4.8;
        o.b1_ms = 0.50;
        o.pred_sum_b1 = 6.8;
        o.b1_n = 7;
        ctrl.observe_round(o);
    }
    CHECK(ctrl.cal_b1() < init_b1);

    // Observe over-optimistic Block-2 predictions (all 7 b1 accepted, only 2 b2 vs pred 6.5).
    for (int i = 0; i < 4; ++i) {
        RoundOutcome o{};
        o.chosen_t = 16;
        o.drafted = 14;
        o.accepted = 9;
        o.verify_ms = 6.2;
        o.b1_ms = 0.50;
        o.b2_ms = 0.40;
        o.pred_sum_b1 = 6.8;
        o.b1_n = 7;
        o.pred_sum_b2 = 6.5;
        o.b2_n = 7;
        ctrl.observe_round(o);
    }
    CHECK(ctrl.cal_b2() < init_b2);

    // Observe low lookup acceptance -> cal_look drops.
    for (int i = 0; i < 5; ++i) {
        RoundOutcome o{};
        o.chosen_t = 12;
        o.drafted = 10;
        o.accepted = 4;
        o.from_lookup = true;
        o.verify_ms = 5.4;
        ctrl.observe_round(o);
    }
    CHECK(ctrl.cal_look() < init_look);
    CHECK(ctrl.rounds() == 14);
    CHECK(std::fabs(ctrl.cost_of(12) - 5.4) < 1e-6);

    // Split observe_draft + observe_verify and room_t / allowed_mask clamping.
    SpeculativeController split(cfg);
    split.observe_draft(0.60, 0.30);
    split.observe_verify(12, 5.1, 8, 11, 7, 4, false, 6.2, 3.8);
    CHECK(split.rounds() == 1);
    CHECK(std::fabs(split.cost_of(12) - 5.1) < 1e-6);
    std::vector<float> hot(23, 0.99f);
    CandidateSet cs{};
    cs.dprob = hot.data();
    cs.avail_k = 23;
    cs.n_b1 = 7;
    cs.n_b2 = 7;
    cs.room_t = 12;
    CHECK(split.choose_window(cs).chosen_t <= 12);
    cs.room_t = 24;
    cs.allowed_mask = (std::uint64_t{1} << 8) | (std::uint64_t{1} << 16);
    CHECK(split.choose_window(cs).chosen_t == 16);
}

void test_block3_monotonicity_and_unity_probs() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 32;
    cfg.bw_chain_enabled = true;
    cfg.chain_block3_enabled = true;
    SpeculativeController ctrl(cfg);

    // Unity B1/B2 probs must reach both should_pipeline_block3 and should_chain_block3 under default config.
    const std::array<float, 7> p1_unity = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::array<float, 6> p2_unity = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    CHECK(ctrl.should_pipeline_block3(p1_unity.data(), 7, 23));
    CHECK(ctrl.should_chain_block3(p1_unity.data(), 7, p2_unity.data(), 6, 13, 23));

    // Monotonicity across max_draft_k: no inversion where smaller room (e.g. 14) accepts while larger (23) declines.
    for (float p : {0.90f, 0.94f, 0.96f, 0.98f, 1.0f}) {
        const std::array<float, 7> b1 = {p, p, p, p, p, p, p};
        const std::array<float, 6> b2 = {p, p, p, p, p, p};
        bool pipe_seen_true = false;
        bool chain_seen_true = false;
        for (int k = 14; k <= 31; ++k) {
            const bool pipe_k = ctrl.should_pipeline_block3(b1.data(), 7, k);
            const bool chain_k = ctrl.should_chain_block3(b1.data(), 7, b2.data(), 6, 13, k);
            if (pipe_seen_true) CHECK(pipe_k);
            if (chain_seen_true) CHECK(chain_k);
            pipe_seen_true = pipe_seen_true || pipe_k;
            chain_seen_true = chain_seen_true || chain_k;
        }
    }

    // Specific regression check on p=0.96^7 (> 0.72 reach): k=14 must not be true while k=23 is false.
    const std::array<float, 7> b1_96 = {0.96f, 0.96f, 0.96f, 0.96f, 0.96f, 0.96f, 0.96f};
    const std::array<float, 6> b2_96 = {0.96f, 0.96f, 0.96f, 0.96f, 0.96f, 0.96f};
    CHECK(!ctrl.should_pipeline_block3(b1_96.data(), 7, 14) ||
          ctrl.should_pipeline_block3(b1_96.data(), 7, 23));
    CHECK(!ctrl.should_chain_block3(b1_96.data(), 7, b2_96.data(), 6, 13, 14) ||
          ctrl.should_chain_block3(b1_96.data(), 7, b2_96.data(), 6, 13, 23));

    // plan_draft Block-2 monotonicity across max_window_t=9..16 (max_draft_k=8..15).
    for (float p : {0.80f, 0.85f, 0.90f, 0.95f, 1.0f}) {
        const std::array<float, 7> b1 = {p, p, p, p, p, p, p};
        bool b2_seen_true = false;
        for (int max_t = 9; max_t <= 16; ++max_t) {
            SpecControllerConfig c_t = cfg;
            c_t.max_window_t = max_t;
            SpeculativeController ctrl_t(c_t);
            DraftContext ctx{};
            ctx.df2_active = true;
            ctx.b1_count = 7;
            ctx.b1_probs = b1.data();
            ctx.max_draft_k = max_t - 1;
            const bool b2 = ctrl_t.plan_draft(ctx).chain_block2;
            if (b2_seen_true) CHECK(b2);
            b2_seen_true = b2_seen_true || b2;
        }
    }
}

void test_ctrl_v2_t14_bucket_and_snap_aware_ev() {
    CHECK(is_tc_aligned_width_bucket_v2(14));
    CHECK(!is_tc_aligned_width_bucket(14));
    CHECK(!is_tc_aligned_width_bucket_v2(17));

    // DFlash2 B1=7 + B2=6 = 13 drafts -> T=14:
    // V1 snaps 14 down to 12 (throwing away 2 drafted B2 tokens); V2 preserves natural T=14!
    SpecControllerConfig cfg_v1{};
    cfg_v1.max_window_t = 32;
    cfg_v1.bw_chain_enabled = true;
    cfg_v1.ctrl_v2 = false;
    SpeculativeController ctrl_v1(cfg_v1);

    SpecControllerConfig cfg_v2 = cfg_v1;
    cfg_v2.ctrl_v2 = true;
    SpeculativeController ctrl_v2(cfg_v2);

    std::vector<float> b12_probs(13, 0.98f);
    CandidateSet cs{};
    cs.dprob = b12_probs.data();
    cs.avail_k = 13;
    cs.n_b1 = 7;
    cs.n_b2 = 6;
    cs.from_lookup = false;
    cs.first_window = false;

    const auto dec_v1 = ctrl_v1.choose_window(cs);
    const auto dec_v2 = ctrl_v2.choose_window(cs);
    CHECK(dec_v1.chosen_t == 12);
    CHECK(dec_v2.chosen_t == 14);
    CHECK(is_tc_aligned_width_bucket_v2(dec_v2.chosen_t));

    // Bucket-snap-aware Block-2 EV gate:
    // When b1=7 + pre_dc=8 = 15 (b1_t=16) and max_window_t=24, adding 6 B2 drafts gives
    // b2_t_raw=22 which snaps right back to T=16 (0 usable extra slots) -> V2 skips wasteful B2!
    SpecControllerConfig cfg_snap{};
    cfg_snap.max_window_t = 24;
    cfg_snap.bw_chain_enabled = true;
    cfg_snap.ctrl_v2 = true;
    SpeculativeController ctrl_snap(cfg_snap);

    std::vector<float> p15(15, 0.98f);
    DraftContext ctx15{};
    ctx15.df2_active = true;
    ctx15.b1_count = 15;
    ctx15.pre_dc_count = 8;
    ctx15.b1_probs = p15.data();
    ctx15.max_draft_k = 23;
    CHECK(!ctrl_snap.plan_draft(ctx15).chain_block2);

    // When b1=7 + pre_dc=4 = 11 (b1_t=12), adding B2 reaches b2_t=16 (+4 usable slots) -> V2 chains B2!
    std::vector<float> p11(11, 0.96f);
    DraftContext ctx11{};
    ctx11.df2_active = true;
    ctx11.b1_count = 11;
    ctx11.pre_dc_count = 4;
    ctx11.b1_probs = p11.data();
    ctx11.max_draft_k = 23;
    CHECK(ctrl_snap.plan_draft(ctx11).chain_block2);
}

void test_ctrl_v2_capture_spike_ema_guard() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 24;
    cfg.bw_chain_enabled = true;
    cfg.ctrl_v2 = true;
    SpeculativeController ctrl(cfg);

    // Warm T=8 at 4.8 ms.
    ctrl.observe_verify(8, 4.8, 6, 7, 7, 0, false);
    const double est16_before = ctrl.cost_of(16);

    // First-ever T=16 hits an 85 ms CUDA graph capture spike -> MUST NOT poison cw_[16]!
    ctrl.observe_verify(16, 85.0, 14, 15, 7, 6, false);
    CHECK(ctrl.cost_of(16) < 10.0);
    CHECK(std::fabs(ctrl.cost_of(16) - est16_before) < 1e-6);

    // High-confidence candidates must STILL choose T=16 after the ignored capture spike.
    std::vector<float> hot15(15, 0.99f);
    CandidateSet cs{};
    cs.dprob = hot15.data();
    cs.avail_k = 15;
    cs.n_b1 = 7;
    cs.n_b2 = 6;
    CHECK(ctrl.choose_window(cs).chosen_t == 16);

    // Second T=16 runs warm at 7.1 ms -> commits cleanly!
    ctrl.observe_verify(16, 7.1, 14, 15, 7, 6, false);
    CHECK(std::fabs(ctrl.cost_of(16) - 7.1) < 1e-6);

    // Mid-run OS stall (90 ms) on warm T=16 is clamped to 1.75x (12.425 ms), moving EMA by < 1.0 ms.
    ctrl.observe_verify(16, 90.0, 14, 15, 7, 6, false);
    CHECK(ctrl.cost_of(16) < 8.1);

    // Genuinely slow GPU (two consecutive 22 ms samples on T=12) confirms and commits 22 ms.
    ctrl.observe_verify(12, 22.0, 10, 11, 7, 4, false);
    CHECK(ctrl.cost_of(12) < 12.0); // first spike held
    ctrl.observe_verify(12, 22.0, 10, 11, 7, 4, false);
    CHECK(std::fabs(ctrl.cost_of(12) - 22.0) < 1e-6); // confirmed on 2nd hit

    // First-round draft CUDA graph capture spike (25 ms vs 0.45 ms prior) is ignored.
    const double d0 = ctrl.draft_ms();
    ctrl.observe_draft(25.0);
    CHECK(std::fabs(ctrl.draft_ms() - d0) < 1e-9);
    ctrl.observe_draft(0.55);
    CHECK(ctrl.draft_ms() > d0 && ctrl.draft_ms() < 0.60);
}

void test_ctrl_v2_survival_censored_cal_alpha_and_b2_off() {
    SpecControllerConfig cfg_v2{};
    cfg_v2.max_window_t = 32;
    cfg_v2.bw_chain_enabled = true;
    cfg_v2.ctrl_v2 = true;
    SpeculativeController ctrl_cal(cfg_v2);

    // 1) Perfectly calibrated drafter at p=0.85 over 300 deterministic Bernoulli rounds:
    //    cal_alpha_b1 must remain near 1.0 (zero cumulative collapse!).
    std::array<float, 7> p85 = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    double pred_sum85 = 0.0, sv = 1.0;
    for (float p : p85) { sv *= static_cast<double>(p); pred_sum85 += sv; }
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u01 = [&]() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    };
    for (int r = 0; r < 300; ++r) {
        int acc = 0;
        while (acc < 7 && next_u01() < 0.85) ++acc;
        ctrl_cal.observe_verify(8, 5.0, acc, 7, 7, 0, false, pred_sum85, 0.0, p85.data(), 7);
    }
    CHECK(ctrl_cal.cal_alpha_b1() > 0.80 && ctrl_cal.cal_alpha_b1() < 1.20);
    CHECK(ctrl_cal.cal_b1() > 0.90 && ctrl_cal.cal_b1() < 1.10);

    // 2) Slightly overconfident drafter (predicts 0.90, true acceptance 0.78):
    //    V2 cal_alpha_b1 rises smoothly > 1.05 without collapsing cal_b1 to 0.50!
    SpeculativeController ctrl_over(cfg_v2);
    std::array<float, 7> p90 = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    double pred_sum90 = 0.0; sv = 1.0;
    for (float p : p90) { sv *= static_cast<double>(p); pred_sum90 += sv; }
    for (int r = 0; r < 300; ++r) {
        int acc = 0;
        while (acc < 7 && next_u01() < 0.78) ++acc;
        ctrl_over.observe_verify(8, 5.0, acc, 7, 7, 0, false, pred_sum90, 0.0, p90.data(), 7);
    }
    CHECK(ctrl_over.cal_alpha_b1() > 1.05 && ctrl_over.cal_alpha_b1() <= 1.50);
    CHECK(ctrl_over.cal_b1() > 0.75);

    // 3) STRATA_SPEC_DC_CHAIN_B2 b2_off separation:
    //    b1=7, pre_dc=4 (b2_off=11), b2=6; rejection at accepted=8 (inside pre_dc!)
    //    MUST NOT touch cal_alpha_b2 or cal_b2!
    SpeculativeController ctrl_dc(cfg_v2);
    const double alpha_b2_init = ctrl_dc.cal_alpha_b2();
    const double cal_b2_init = ctrl_dc.cal_b2();
    std::vector<float> dprob17(17, 0.94f);
    for (int r = 0; r < 10; ++r) {
        ctrl_dc.observe_verify(18, 7.0, 8, 17, 7, 6, false, 5.5, 4.8, dprob17.data(), 11);
    }
    CHECK(std::fabs(ctrl_dc.cal_alpha_b2() - alpha_b2_init) < 1e-9);
    CHECK(std::fabs(ctrl_dc.cal_b2() - cal_b2_init) < 1e-9);

    // Fallback without dprob[] under ctrl_v2 also stays stable (no cumulative collapse).
    SpeculativeController ctrl_nodp(cfg_v2);
    for (int r = 0; r < 300; ++r) {
        int acc = 0;
        while (acc < 7 && next_u01() < 0.85) ++acc;
        ctrl_nodp.observe_verify(8, 5.0, acc, 7, 7, 0, false, pred_sum85, 0.0);
    }
    CHECK(ctrl_nodp.cal_alpha_b1() > 0.80 && ctrl_nodp.cal_alpha_b1() < 1.25);
}

void test_dinkelbach_global_surplus_selection() {
    SpecControllerConfig cfg{};
    cfg.max_window_t = 24;
    cfg.bw_chain_enabled = true;
    cfg.dinkelbach_enabled = true;
    cfg.draft_conf = 0.35; // must be ignored/replaced by global Dinkelbach surplus!
    cfg.default_global_rate = 0.55; // tok/ms
    SpeculativeController ctrl(cfg);

    // Smooth costs: T=1 -> 3.55 ms, +0.17 ms/row (break-even surv = 0.55 * 0.17 = 0.0935).
    for (int t = 1; t <= 16; ++t) {
        ctrl.set_cost_override(t, 3.55 + 0.17 * static_cast<double>(t - 1));
    }

    // Moderate-low probs (0.30, 0.30, 0.10, ...): static draft_conf=0.35 would prune to T=1,
    // while global Dinkelbach keeps T=2 (surv=0.30 > 0.0935) and prunes T=3 (surv=0.09 < 0.0935)!
    std::array<float, 7> mod_p = {0.30f, 0.30f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
    CandidateSet cs{};
    cs.dprob = mod_p.data();
    cs.avail_k = 7;
    cs.n_b1 = 7;
    const auto dec_mod = ctrl.choose_window(cs);
    CHECK(dec_mod.chosen_t == 2);

    // Truly hopeless first draft (0.05 < 0.0935) prunes cleanly to T=1.
    std::array<float, 7> low_p = {0.05f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    cs.dprob = low_p.data();
    CHECK(ctrl.choose_window(cs).chosen_t == 1);

    // Monotonicity in global rate R*: higher session throughput R* tightens window width.
    std::array<float, 7> decay_p = {0.80f, 0.75f, 0.70f, 0.60f, 0.50f, 0.40f, 0.30f};
    cs.dprob = decay_p.data();
    ctrl.set_global_rate(0.40);
    const int t_slow_session = ctrl.choose_window(cs).chosen_t;
    ctrl.set_global_rate(1.60);
    const int t_fast_session = ctrl.choose_window(cs).chosen_t;
    CHECK(t_fast_session <= t_slow_session && t_fast_session < 7);

    // Tile cliff at T=17 is cleanly avoided by Dinkelbach surplus.
    ctrl.set_global_rate(0.75);
    ctrl.set_cost_override(17, 10.50);
    for (int t = 18; t <= 24; ++t) ctrl.set_cost_override(t, 10.50 + 0.40 * static_cast<double>(t - 17));
    std::vector<float> hot23(23, 0.99f);
    cs.dprob = hot23.data();
    cs.avail_k = 23;
    cs.n_b2 = 6;
    CHECK(ctrl.choose_window(cs).chosen_t == 16);

    // Online global_rate_ema updates from non-capture rounds and ignores capture spikes (ctrl_v2).
    SpecControllerConfig cfg_both = cfg;
    cfg_both.ctrl_v2 = true;
    cfg_both.default_global_rate = 0.0;
    SpeculativeController ctrl_online(cfg_both);
    for (int r = 0; r < 6; ++r) {
        ctrl_online.observe_verify(8, 5.0, 5, 7, 7, 0, false); // ~6 tok / 5.45 ms ~= 1.10 tok/ms
    }
    const double r_before_spike = ctrl_online.global_rate();
    CHECK(r_before_spike > 0.95 && r_before_spike < 1.25);
    ctrl_online.observe_verify(16, 95.0, 10, 15, 7, 6, false); // first-use capture spike
    CHECK(std::fabs(ctrl_online.global_rate() - r_before_spike) < 1e-6);
}

} // namespace

int main() {
    test_draft_skip_and_ev_block2();
    test_no_s_mtp_17_dead_branch_and_bucket_alignment();
    test_tile_cliff_prefers_16_over_17_and_24();
    test_low_acceptance_prose_and_first_window();
    test_observe_round_and_trace_replay();
    test_block3_monotonicity_and_unity_probs();
    test_ctrl_v2_t14_bucket_and_snap_aware_ev();
    test_ctrl_v2_capture_spike_ema_guard();
    test_ctrl_v2_survival_censored_cal_alpha_and_b2_off();
    test_dinkelbach_global_surplus_selection();
    std::printf("speculative_controller_test: PASS\n");
    return 0;
}
