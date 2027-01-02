// src/spec/window_rule_test.cpp - which rule picks the verify window, and whose q lists judge the candidates (spec/window_rule.hpp).
//
// DFlash2 runs with the MTP layer loaded beside it as the fallback (use_mtp stays true).  Before this rule existed, the cost-aware
// window (STRATA_SPEC_COST=1, a GB10 default) read `chain_rows`, which only the MTP chain writes, so DFlash2 candidates were
// verified one row at a time; and the MTP's q lists (STRATA_SPEC_PROB=1) were attached to DFlash2's windows.  The tests:
//   1. the table of the fixed cases (DFlash2 + cost rule with and without --draft-conf / --spec-min-p);
//   2. the DEFAULT PATH IS UNCHANGED: for every input the old inline code handled correctly (MTP as the source, any flags;
//      DFlash2 with --draft-conf > 0 or with the cost rule off) a copy of the old code returns the same window;
//   3. the q rule.
#include "strata/core/mtp_head_rule.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strata::spec;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// the inline code of f-0291-df2-mem 96f0307aa (the min-p rule on `draft_on`, the cost rule on use_mtp; CLI loop; the serve loop differs only in the start value and in first_window, which both callers
// overwrite afterwards)
int old_rule(const WindowRuleIn& in) {
    int T = in.start;
    if (in.use_mtp && in.spec_cost && !in.first_window) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.spec_min_p > 0.0) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0) {
        T = 1;
        double chain = 1.0;
        while (T < in.cap && (chain *= (double) in.dprob[T - 1]) >= in.draft_conf) ++T;
    }
    return T;
}
}  // namespace

int main() {
    std::printf("window_rule_test\n");
    const float p[8] = {0.9f, 0.8f, 0.3f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    {   // 1. the table
        WindowRuleIn in;
        in.use_mtp = true; in.draft_on = true; in.cap = 6; in.start = 6; in.dprob = p; in.chain_rows = 1;
        in.df2_active = true; in.spec_cost = true;
        check(choose_window(in) == 6, "DFlash2 + cost rule, no min-p, no conf: the full cap (was 1)");
        in.spec_min_p = 0.5;
        check(choose_window(in) == 3, "DFlash2 + cost rule + --spec-min-p 0.5: stops at the weak draft (was 1)");
        in.spec_min_p = 0.0; in.draft_conf = 0.35;
        check(choose_window(in) == 3, "DFlash2 + cost rule + --draft-conf 0.35: the chain product rule (0.9*0.8*0.3=0.216)");
        in.draft_conf = 0.0; in.first_window = true;
        check(choose_window(in) == 6, "first window: left to the caller (it sets 1 / merge_T after)");
        in = WindowRuleIn{};
        in.use_mtp = true; in.draft_on = true; in.cap = 4; in.start = 4; in.dprob = p; in.spec_cost = true; in.chain_rows = 2;
        check(choose_window(in) == 2, "MTP + cost rule: the chain's rows");
        in.chain_rows = 9;
        check(choose_window(in) == 4, "MTP + cost rule: clamped to the cap");
        in.spec_cost = false; in.spec_min_p = 0.5;
        check(choose_window(in) == 3, "MTP + min-p 0.5: the first weak draft ends the window");
        in.spec_min_p = 0.0;
        check(choose_window(in) == 4, "MTP, no rule: the full cap");
        in.use_mtp = false; in.draft_on = false; in.start = 1;
        check(choose_window(in) == 1, "no MTP (serve): one row unless a lookup fires");
    }
    {   // 2. exhaustive over the small input space; random probabilities
        std::srand(7);
        long n = 0, same = 0, differ_df2_cost = 0, differ_other = 0;
        for (int use_mtp = 0; use_mtp < 2; ++use_mtp)
            for (int df2 = 0; df2 < 2; ++df2)
                for (int cost = 0; cost < 2; ++cost)
                    for (int first = 0; first < 2; ++first)
                        for (int cap = 1; cap <= 8; ++cap)
                            for (int rows = 1; rows <= 8; ++rows)
                                for (double mp : {0.0, 0.25, 0.5})
                                    for (double dc : {0.0, 0.15, 0.35}) {
                                        float pr[8];
                                        for (float& x : pr) x = (float) (std::rand() % 101) / 100.0f;
                                        WindowRuleIn in;
                                        in.use_mtp = use_mtp; in.draft_on = use_mtp || df2; in.df2_active = df2; in.spec_cost = cost; in.first_window = first;
                                        in.chain_rows = rows; in.cap = cap; in.start = use_mtp ? cap : 1; in.spec_min_p = mp;
                                        in.draft_conf = dc; in.dprob = pr;
                                        ++n;
                                        const int a = old_rule(in), b = choose_window(in);
                                        if (a == b) { ++same; continue; }
                                        // a difference is allowed only where the old rule used the MTP chain's rows for DFlash2's candidates
                                        if (use_mtp && df2 && cost && !first && dc == 0.0) ++differ_df2_cost; else ++differ_other;
                                    }
        std::printf("  %ld inputs: %ld identical, %ld differ (DFlash2 + cost rule, no --draft-conf), %ld differ elsewhere\n", n, same, differ_df2_cost, differ_other);
        check(differ_other == 0, "default path unchanged: no input outside the buggy case changes its window");
        check(differ_df2_cost > 0, "the buggy case does change (the test sees it)");
    }
    {   // 3. the q rule
        check(mtp_q_applies(true, false, true, false, false, 4), "MTP drew the window, sampled, probabilistic: q attached");
        check(!mtp_q_applies(true, true, true, false, false, 4), "DFlash2 drew the window: no MTP q (exact-match path)");
        check(!mtp_q_applies(true, false, true, true, false, 4), "a lookup window: point masses, no q");
        check(!mtp_q_applies(true, false, true, false, true, 4), "first window: no q");
        check(!mtp_q_applies(true, false, true, false, false, 1), "one row: no q");
        check(!mtp_q_applies(true, false, false, false, false, 4), "greedy / mode off: no q");
        check(!mtp_q_applies(false, false, true, false, false, 4), "no MTP: no q");
    }
    {   // 4. Shadow-only DFlash2 lookup skip (STRATA_DF2_SHADOW_SKIP): preserves raw suffix (source==1) veto on edit_w64
        check(!skip_draft_for_shadow_lookup(true, 0, 8, 24, 12, 1), "shadow skip: raw suffix source=1 does not skip");
        check(!skip_draft_for_shadow_lookup(true, 0, 8, 24, 12, 2), "shadow skip: source=2 does not skip");
        check(skip_draft_for_shadow_lookup(true, 0, 8, 24, 8, 3), "shadow skip: json shadow source=3 match=8 skips");
        check(skip_draft_for_shadow_lookup(true, 0, 8, 24, 16, 4), "shadow skip: diff shadow source=4 match=16 skips");
        check(!skip_draft_for_shadow_lookup(true, 0, 8, 24, 7, 3), "shadow skip: match=7 below threshold does not skip");
        check(!skip_draft_for_shadow_lookup(true, 0, 8, 0, 12, 3), "shadow skip: lookup_k=0 does not skip");
        check(!skip_draft_for_shadow_lookup(true, 0, 0, 24, 12, 3), "shadow skip: threshold 0 disables shadow skip");
        check(!skip_draft_for_shadow_lookup(false, 0, 8, 24, 12, 4), "shadow skip: df2_active=false does not skip");
        check(skip_draft_for_shadow_lookup(true, 8, 0, 24, 8, 1), "shadow skip: explicit global=8 still skips source=1");
        check(skip_draft_for_shadow_lookup(true, 0, -8, 24, 8, 3), "shadow skip: negative -8 skips json source=3");
        check(!skip_draft_for_shadow_lookup(true, 0, -8, 24, 16, 4), "shadow skip: negative -8 does not skip diff source=4");
    }
    {   // 5. Cumulative MTP confidence early-stop (STRATA_MTP_CONF_TAU / STRATA_MTP_STOCH_TAU)
        // Verify producer (mtp_continue_draft) and consumer (choose_window_with_cum_tau) agree across
        // all boundary cases, and cum_tau == 0 matches choose_window bit-for-bit.
        auto sim_draft = [](const float* raw_p, int max_steps, float min_p, float cum_tau, float* out_p) {
            for (int j = 0; j < 8; ++j) out_p[j] = 0.0f;
            if (max_steps <= 0) return 0;
            float cum = 1.0f;
            int n = 0;
            for (int j = 0; j < max_steps; ++j) {
                out_p[j] = raw_p[j];
                n = j + 1;
                if (j + 1 >= max_steps || !mtp_continue_draft(raw_p[j], min_p, cum_tau, cum)) break;
            }
            return n;
        };
        float dp[8];
        // Case A: p = [0.15, 0.9, 0.9, 0.9], tau = 0.25 -> drafts 1 token, verifies T = 2 (never discards draft 0)
        const float pa[4] = {0.15f, 0.9f, 0.9f, 0.9f};
        const int na = sim_draft(pa, 4, 0.5f, 0.25f, dp);
        WindowRuleIn in;
        in.use_mtp = true; in.draft_on = true; in.cap = 5; in.start = 5; in.spec_min_p = 0.5; in.dprob = dp;
        check(na == 1 && choose_window_with_cum_tau(in, 0.25f) == 2,
              "cum_tau 0.25 low p0=0.15: drafts 1 token and keeps T=2");
        // Case B: p = [0.80, 0.25, 0.95, 0.95], tau = 0.25 -> 0.80>=0.25 (draft 1), 0.80*0.25=0.20<0.25 (stop, n=2, T=3)
        const float pb[4] = {0.80f, 0.25f, 0.95f, 0.95f};
        const int nb = sim_draft(pb, 4, 0.5f, 0.25f, dp);
        check(nb == 2 && choose_window_with_cum_tau(in, 0.25f) == 3,
              "cum_tau 0.25 [0.80, 0.25]: drafts 2 tokens and keeps T=3");
        // Case C: p = [0.99, 0.48, 0.95, 0.95], tau = 0.25 -> beats per-step min_p=0.5 (cum 0.99, 0.475, 0.451 -> n=4, T=5)
        const float pc[4] = {0.99f, 0.48f, 0.95f, 0.95f};
        const int nc = sim_draft(pc, 4, 0.5f, 0.25f, dp);
        check(nc == 4 && choose_window_with_cum_tau(in, 0.25f) == 5,
              "cum_tau 0.25 [0.99, 0.48, 0.95, 0.95]: keeps full chain despite p1<0.5");
        // Case D: p = [0.70, 0.70, 0.70, 0.70], tau = 0.35 -> 0.70, 0.49, 0.343<0.35 -> stops at n=3, T=4 (vs per-step T=5)
        const float pd[4] = {0.70f, 0.70f, 0.70f, 0.70f};
        const int nd = sim_draft(pd, 4, 0.5f, 0.35f, dp);
        check(nd == 3 && choose_window_with_cum_tau(in, 0.35f) == 4,
              "cum_tau 0.35 [0.70 x4]: stops at n=3 (cum 0.343) and keeps T=4");
        // Case E: context-end cap (max_steps = 2 < cap - 1 = 4) never verifies uncomputed zeroed slots
        const int ne = sim_draft(pc, 2, 0.5f, 0.25f, dp);
        check(ne == 2 && choose_window_with_cum_tau(in, 0.25f) == 3,
              "cum_tau with max_steps=2 < cap-1: stops at dprob[2]==0 -> T=3");
        // Case F: DFlash2 active ignores MTP cum_tau and keeps its own --draft-conf rule
        in.df2_active = true; in.draft_conf = 0.35; in.dprob = p; in.cap = 6; in.start = 6;
        check(choose_window_with_cum_tau(in, 0.10f) == 3,
              "cum_tau does not override DFlash2 --draft-conf");
        // Case G: first_window untouched (matches cum_tau == 0)
        in.df2_active = false; in.draft_conf = 0.0; in.first_window = true; in.spec_min_p = 0.0;
        check(choose_window_with_cum_tau(in, 0.25f) == 6,
              "cum_tau leaves first_window to caller");
        in.spec_min_p = 0.5;
        check(choose_window_with_cum_tau(in, 0.25f) == choose_window_with_cum_tau(in, 0.0f),
              "cum_tau on first_window matches default rule");
        // Case H: producer/consumer exact agreement over 2,000 random probability chains
        long mismatch = 0;
        for (int trial = 0; trial < 2000; ++trial) {
            const int cap = 2 + (std::rand() % 7);   // 2..8
            const int max_s = 1 + (std::rand() % (cap - 1));
            float raw[8];
            for (int j = 0; j < max_s; ++j) raw[j] = 0.01f + 0.99f * (float) (std::rand() % 1000) / 1000.0f;
            const float tau = 0.05f + 0.85f * (float) (std::rand() % 100) / 100.0f;
            const int n_prod = sim_draft(raw, max_s, 0.5f, tau, dp);
            WindowRuleIn wi;
            wi.use_mtp = true; wi.draft_on = true; wi.cap = cap; wi.start = cap; wi.spec_min_p = 0.5; wi.dprob = dp;
            const int T_cons = choose_window_with_cum_tau(wi, tau);
            if (T_cons != n_prod + 1) ++mismatch;
        }
        check(mismatch == 0, "cum_tau producer/consumer exact agreement across 2000 random chains");
    }

    // 6. Edge-case coverage: extreme/invalid tau parsing, K=1 (cap=2), min_p=0 + CONF_TAU>0, NaN guards,
    //    and T=0 <-> T>0 mtp_round_cum_tau mode switching.
    std::printf("6. cum_tau edge cases and mode switching\n");
    {
        check(parse_mtp_tau(nullptr) == 0.0f && parse_mtp_tau("") == 0.0f,
              "parse_mtp_tau rejects null and empty");
        check(parse_mtp_tau("0") == 0.0f && parse_mtp_tau("-0.2") == 0.0f && parse_mtp_tau("1.0001") == 0.0f,
              "parse_mtp_tau rejects <=0 and >1");
        check(parse_mtp_tau("nan") == 0.0f && parse_mtp_tau("inf") == 0.0f && parse_mtp_tau("-inf") == 0.0f,
              "parse_mtp_tau rejects nan/inf");
        check(parse_mtp_tau("abc") == 0.0f && parse_mtp_tau("0.25xyz") == 0.0f && parse_mtp_tau("0.2 0.3") == 0.0f,
              "parse_mtp_tau rejects malformed and trailing-garbage strings");
        check(parse_mtp_tau("1.0") == 1.0f && parse_mtp_tau(" 0.25 ") == 0.25f && parse_mtp_tau("1e-6") > 0.0f,
              "parse_mtp_tau accepts valid (0, 1] values with whitespace");

        // K = 1 (cap = 2): single draft step is always kept even when p0 < tau (never drops draft 0).
        float dp1[4] = {0.02f, 0.0f, 0.0f, 0.0f};
        WindowRuleIn in1;
        in1.use_mtp = true; in1.draft_on = true; in1.cap = 2; in1.start = 2; in1.spec_min_p = 0.0; in1.dprob = dp1;
        check(choose_window_with_cum_tau(in1, 0.50f) == 2,
              "K=1 (cap=2) with min_p=0 and tau=0.50: keeps single draft (T=2)");
        in1.cap = 1; in1.start = 1;
        check(choose_window_with_cum_tau(in1, 0.50f) == 1,
              "cap=1 with tau>0: stays T=1");

        // min_p = 0 + CONF_TAU > 0 stops strictly by cumulative product.
        float dp2[4] = {0.60f, 0.50f, 0.90f, 0.90f};   // cum: 0.60, 0.30 (<0.40 -> stops after 2 drafts -> T=3)
        WindowRuleIn in2;
        in2.use_mtp = true; in2.draft_on = true; in2.cap = 5; in2.start = 5; in2.spec_min_p = 0.0; in2.dprob = dp2;
        check(choose_window_with_cum_tau(in2, 0.40f) == 3,
              "min_p=0 + tau=0.40 [0.60, 0.50, 0.90]: stops at cum 0.30 -> T=3");

        // NaN probabilities fail safe (never continue, never verify past NaN).
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        float cum = 1.0f;
        check(!mtp_continue_draft(qnan, 0.0f, 0.25f, cum),
              "mtp_continue_draft stops on NaN under cum_tau > 0");
        cum = 1.0f;
        check(!mtp_continue_draft(qnan, 0.5f, 0.0f, cum),
              "mtp_continue_draft stops on NaN under min_p > 0");
        float dp_nan[4] = {qnan, 0.9f, 0.9f, 0.9f};
        in2.dprob = dp_nan;
        check(choose_window_with_cum_tau(in2, 0.25f) == 1,
              "choose_window_with_cum_tau fails safe to T=1 when dprob[0] is NaN");
        float dp_nan1[4] = {0.9f, qnan, 0.9f, 0.9f};
        in2.dprob = dp_nan1;
        check(choose_window_with_cum_tau(in2, 0.25f) == 2,
              "choose_window_with_cum_tau stops before NaN dprob[1] -> T=2");

        // T=0 <-> T>0 per-thread mtp_round_cum_tau reset check.
        const float saved_tau = mtp_round_cum_tau();
        mtp_round_cum_tau() = 0.15f;
        check(mtp_round_cum_tau() == 0.15f, "mtp_round_cum_tau publishes stochastic tau");
        mtp_round_cum_tau() = 0.0f;
        check(mtp_round_cum_tau() == 0.0f, "mtp_round_cum_tau resets cleanly to 0 on mode switch");
        mtp_round_cum_tau() = saved_tau;
    }

    // 7. STRATA_MTP_2TIER_VOCAB=1 pure tier detection, 32-round hysteresis, prefill, and multi-slot isolation.
    std::printf("7. 2-tier draft vocabulary controller (mtp_head_rule.hpp)\n");
    {
        using strata::core::MtpVocabTierState;
        using strata::core::mtp_draft_vocab_tier1_count;
        const int32_t mono[5] = {1, 5, 10, 42, 100};
        check(mtp_draft_vocab_tier1_count(mono, 5) == 5,
              "monotonic draft vocab has single tier (no descent)");
        check(mtp_draft_vocab_tier1_count(nullptr, 5) == 0 && mtp_draft_vocab_tier1_count(mono, 0) == 0,
              "null/empty draft vocab returns 0");

        // Multi-tier: Tier-0 [10, 50, 100, 200] + Tier-1 [30, 50 (dup), 150, 250] (descent 200 -> 30 at idx 4).
        const int32_t two_tier[8] = {10, 50, 100, 200, 30, 50, 150, 250};
        check(mtp_draft_vocab_tier1_count(two_tier, 8) == 4,
              "2-tier draft vocab detects exact descent boundary");

        MtpVocabTierState st;
        st.init(mono, 5, 300);
        check(!st.enabled() && st.rows_for_tier(0) == 5 && st.step_round(mono, 1) == 0,
              "monotonic draft vocab disables 2-tier cleanly");

        st.init(two_tier, 8, 300);
        check(st.enabled() && st.n_tier1 == 4 && st.n_total == 8 && st.rows_for_tier(0) == 4 && st.rows_for_tier(1) == 8,
              "2-tier initializes tier counts and row spans");
        // Duplicate token 50 already exists in Tier-0 -> must NOT promote to Tier-1.
        const int32_t dup_tok = 50;
        check(st.step_round(&dup_tok, 1) == 0,
              "token present in both Tier-0 and Tier-1 stays on Tier-0");
        // Tier-1-only token 150 promotes immediately for exactly kHoldRounds (32) rounds, then returns to Tier-0.
        const int32_t cjk_tok = 150;
        const int32_t en_tok = 10;
        check(st.step_round(&cjk_tok, 1) == 1,
              "Tier-1 token promotes immediately to Tier-1");
        bool held_all = true;
        for (int r = 1; r < MtpVocabTierState::kHoldRounds; ++r) {
            if (st.step_round(&en_tok, 1) != 1) held_all = false;
        }
        check(held_all, "Tier-1 stays active for all 32 hysteresis rounds");
        check(st.step_round(&en_tok, 1) == 0,
              "Tier-1 demotes back to Tier-0 on round 33 without Tier-1 tokens");

        // Prefill with Tier-1 token promotes immediately; new request at cell0==0 with English resets to Tier-0.
        const int32_t prompt_cjk[3] = {10, 250, 100};
        st.note_prefill(prompt_cjk, 3, 0);
        check(st.active_tier == 1 && st.hold_rounds == MtpVocabTierState::kHoldRounds,
              "note_prefill promotes on Tier-1 prompt token");
        const int32_t prompt_en[2] = {10, 200};
        st.note_prefill(prompt_en, 2, 16);   // continuation chunk: preserves active hold
        check(st.active_tier == 1,
              "note_prefill continuation (cell0>0) preserves active Tier-1 hold");
        st.note_prefill(prompt_en, 2, 0);    // new request: resets to Tier-0
        check(st.active_tier == 0 && st.hold_rounds == 0,
              "note_prefill new request (cell0==0) resets cleanly to Tier-0");

        // Multi-slot isolation: shared init copies mask only, keeping hold_rounds/active_tier independent per slot.
        st.step_round(&cjk_tok, 1);
        MtpVocabTierState slot2;
        slot2.init_shared_from(st);
        check(slot2.enabled() && slot2.active_tier == 0 && slot2.hold_rounds == 0 && st.active_tier == 1,
              "init_shared_from isolates per-slot hysteresis state");
        check(slot2.step_round(&en_tok, 1) == 0 && st.step_round(&en_tok, 1) == 1,
              "slot 1 (Tier-1) and slot 2 (Tier-0) step independently");
    }
    std::printf("%s\n", g_fail == 0 ? "window_rule_test: ok" : "window_rule_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
