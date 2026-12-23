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

} // namespace

int main() {
    test_draft_skip_and_ev_block2();
    test_no_s_mtp_17_dead_branch_and_bucket_alignment();
    test_tile_cliff_prefers_16_over_17_and_24();
    test_low_acceptance_prose_and_first_window();
    test_observe_round_and_trace_replay();
    test_block3_monotonicity_and_unity_probs();
    std::printf("speculative_controller_test: PASS\n");
    return 0;
}
