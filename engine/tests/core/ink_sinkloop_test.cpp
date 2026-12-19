// engine/tests/core/ink_sinkloop_test.cpp - Unit tests for opt-in STRATA_INK_SINKLOOP parsing,
// chunk scheduling, SWA ring-wrap clamping, and Welford Pass-1 -> Pass-2 calibration/alignment (no GPU needed).
// MIT License - Copyright (c) 2026 Strata contributors

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "ink_sinkloop.h"

namespace {

int g_fails = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_parse() {
    using namespace strata::ink;
    SinkLoopCfg c;
    std::string err;

    // Off / default polarity (must respect =0, off, false, no, empty)
    for (const char* s : {"", "0", "off", "false", "no", "mode=off", "mode=0"}) {
        err.clear();
        expect(ink_sinkloop_parse(s, c, err) && !c.on, s);
    }

    // Standard opt-in values
    for (const char* s : {"1", "on", "true", "align"}) {
        err.clear();
        expect(ink_sinkloop_parse(s, c, err) && c.on && !c.copy_only, s);
        expect(c.min_prompt == 1024 && c.cal_tokens == 512 && c.suffix_tokens == 128 && c.sink_tokens == 4, "defaults");
    }

    // Naive shallow-copy ablation mode & mixed shorthand + kv specs
    expect(ink_sinkloop_parse("copy", c, err) && c.on && c.copy_only, "copy mode");
    expect(ink_sinkloop_parse("1,stats=1", c, err) && c.on && !c.copy_only && c.stats, "1,stats=1");
    expect(ink_sinkloop_parse("copy,stats=1", c, err) && c.on && c.copy_only && c.stats, "copy,stats=1");
    expect(ink_sinkloop_parse("align,stats", c, err) && c.on && !c.copy_only && c.stats, "align,stats");
    expect(ink_sinkloop_parse("0,stats=1", c, err) && !c.on, "0,stats=1 disables");
    expect(ink_sinkloop_parse("mode=off,stats=1", c, err) && !c.on, "mode=off,stats=1 disables");
    expect(ink_sinkloop_parse("mode=copy,cal=256,suffix=64,sinks=4,drift=0.30,stats=1", c, err) &&
               c.on && c.copy_only && c.cal_tokens == 256 && c.suffix_tokens == 64 && c.stats &&
               std::fabs(c.drift_thr - 0.30f) < 1e-5f,
           "kv spec parse");

    // Invalid specs rejected cleanly without activating (including empty/separator-only, trailing after off, & 64-bit narrowing!)
    for (const char* bad : {"bogus", ",", ",,", ",1", "1,", "1,,stats=1", "0,", "mode=off,,stats=1",
                            "0,bogus=1", "0,cal=99999", "mode=invalid", "cal=32", "cal=1024",
                            "cal=abc", "cal=4294967552", "min_prompt=64", "min_prompt=99999999999999",
                            "suffix=16", "suffix=999999999", "sinks=40", "drift=-0.1", "drift=99.0",
                            "drift=abc", "stats=yes", "1=2"}) {
        SinkLoopCfg out;
        err.clear();
        expect(!ink_sinkloop_parse(bad, out, err) && !err.empty() && !out.on, bad);
    }
}

void test_scheduler_plan() {
    using namespace strata::ink;
    SinkLoopCfg off;
    auto p_off = ink_sinkloop_plan_chunk(0, 5506, 2048, 2048, false, off);
    expect(p_off.take == 2048 && p_off.mode == 0, "off keeps chunk untouched");
    expect(!ink_sinkloop_prompt_eligible(5506, 2048, off), "off ineligible");

    SinkLoopCfg on;
    on.on = true;

    // Short prompt (< 1024): never modified
    expect(!ink_sinkloop_prompt_eligible(900, 2048, on), "short prompt ineligible");
    auto p_short = ink_sinkloop_plan_chunk(0, 900, 900, 2048, false, on);
    expect(p_short.take == 900 && p_short.mode == 0, "short prompt untouched");

    // Boundary prompt (1024 tokens, chunk=512): MUST calibrate 512, skip 384, suffix 128!
    expect(ink_sinkloop_prompt_eligible(1024, 512, on), "1024 eligible");
    auto p0 = ink_sinkloop_plan_chunk(0, 1024, 512, 512, false, on);
    expect(p0.take == 512 && p0.mode == 1, "1024 chunk 0 calibrate");
    auto p1_uncal = ink_sinkloop_plan_chunk(512, 1024, 512, 512, false, on);
    expect(p1_uncal.take == 512 && p1_uncal.mode == 0, "uncalibrated slot never skips Pass 2");
    auto p1 = ink_sinkloop_plan_chunk(512, 1024, 512, 512, true, on);
    expect(p1.take == 384 && p1.mode == 2, "1024 chunk 1 clamped to bg_end=896 and skipped");
    auto p2 = ink_sinkloop_plan_chunk(896, 1024, 128, 512, true, on);
    expect(p2.take == 128 && p2.mode == 0, "1024 suffix exact full depth");

    // Large chunk (5506 tokens, chunk=8192): calibrate 512, skip 4866, suffix 128
    auto q0 = ink_sinkloop_plan_chunk(0, 5506, 5506, 8192, false, on);
    expect(q0.take == 512 && q0.mode == 1, "5506 big chunk 0 calibrate");
    auto q1 = ink_sinkloop_plan_chunk(512, 5506, 4994, 8192, true, on);
    expect(q1.take == 4866 && q1.mode == 2, "5506 big chunk 1 clamped to 4866 and skipped");
    auto q2 = ink_sinkloop_plan_chunk(5378, 5506, 128, 8192, true, on);
    expect(q2.take == 128 && q2.mode == 0, "5506 suffix 128 exact full depth");

    // Small effective_chunk (256, tight VRAM): Chunk 0 honors eff_chunk=256 so no silent sub-split
    auto s0 = ink_sinkloop_plan_chunk(0, 2048, 256, 256, false, on);
    expect(s0.take == 256 && s0.mode == 1, "eff_chunk=256 chunk 0");
    auto s1 = ink_sinkloop_plan_chunk(256, 2048, 256, 256, true, on);
    expect(s1.take == 256 && s1.mode == 2, "eff_chunk=256 chunk 1 skip");

    // Shared eligibility consistency: min_prompt=256, cal=512, suffix=128 requires >= 704 tokens for >= 64 bg tokens.
    // A 650-token follow-up must be ineligible for both fresh approximation AND approximate checkpoint reuse!
    SinkLoopCfg custom = on;
    custom.min_prompt = 256;
    expect(!ink_sinkloop_prompt_eligible(650, 512, custom), "650 < 512+128+64 ineligible for approx reuse");
    expect(ink_sinkloop_prompt_eligible(704, 512, custom), "704 == 512+128+64 eligible");
    auto z0 = ink_sinkloop_plan_chunk(0, 650, 512, 512, false, custom);
    expect(z0.take == 512 && z0.mode == 0, "zero-skip prompt does not pay calibration");

    // Sub-64 backend cap cleanly fails eligibility
    expect(!ink_sinkloop_prompt_eligible(2048, 32, on), "eff_chunk=32 < 64 ineligible");

    // Fresh-path eligibility with tail-role checkpoint split (640-token prompt, min_prompt=256, cal=512, suffix=64):
    // ckpt at 576 leaves 64 bg tokens [512, 576) -> eligible; ckpt at 575 splits into 63 + 1 -> ineligible!
    SinkLoopCfg split_cfg = custom;
    split_cfg.suffix_tokens = 64;
    expect(ink_sinkloop_prompt_eligible_fresh(640, 512, 2048, 576, 0, split_cfg), "ckpt at 576 leaves 64 bg tokens");
    expect(!ink_sinkloop_prompt_eligible_fresh(640, 512, 2048, 575, 0, split_cfg), "ckpt at 575 splits bg into 63+1 -> ineligible");
    expect(!ink_sinkloop_prompt_eligible_fresh(640, 512, 2048, 0, 575, split_cfg), "pin at 575 splits bg into 63+1 -> ineligible");
}

void test_swa_ring_clamp() {
    using namespace strata::ink;
    int pe = 0, me = 0;

    // SWA batch exceeding ring (M=2048 > swa_ring=1056): clamps to surviving tail [1504..2559]
    ink_sinkloop_swa_range(512, 2048, true, 1056, pe, me);
    expect(pe == 512 + 2048 - 1056 && me == 1056, "SWA wrap clamps to surviving tail");

    // Verify all written ring indices are strictly unique (no data race)
    std::vector<uint8_t> seen(1056, 0);
    for (int m = 0; m < me; ++m) {
        const int idx = (pe + m) % 1056;
        expect(seen[idx] == 0, "SWA ring slot written once");
        seen[idx] = 1;
    }

    // Global visit: never clamped regardless of M
    ink_sinkloop_swa_range(512, 4866, false, 0, pe, me);
    expect(pe == 512 && me == 4866, "global visit untouched");
}

void test_welford_calibration_and_alignment() {
    using namespace strata::ink;
    constexpr int N = 128;
    constexpr int D = kSinkLoopHeadDim;
    std::vector<float> k1(N * D), v1(N * D), k2(N * D), v2(N * D);

    // 1. Copy-compatible head (drift <= 0.25): must set K & V identity flags and copy verbatim
    for (int i = 0; i < N; ++i) {
        double sv1 = 0.0, sv2 = 0.0;
        for (int d = 0; d < D; ++d) {
            const float x = std::sin(0.13f * (i + 1) + 0.07f * d);
            const float y = std::cos(0.11f * (i + 1) - 0.05f * d);
            k1[i * D + d] = x;
            k2[i * D + d] = x * 1.05f + 0.01f;
            v1[i * D + d] = y;
            v2[i * D + d] = y + 0.02f;
            sv1 += y * y;
            sv2 += (y + 0.02f) * (y + 0.02f);
        }
        const float r1 = 1.0f / std::sqrt(static_cast<float>(sv1 / D) + 1e-6f);
        const float r2 = 1.0f / std::sqrt(static_cast<float>(sv2 / D) + 1e-6f);
        for (int d = 0; d < D; ++d) { v1[i * D + d] *= r1; v2[i * D + d] *= r2; }
    }
    SinkLoopHeadParams hp{};
    ink_sinkloop_calibrate_ref(k1.data(), v1.data(), k2.data(), v2.data(), N, 0.25f, false, hp);
    expect((hp.flags & kSinkLoopFlagKIdentity) != 0 && (hp.flags & kSinkLoopFlagVIdentity) != 0,
           "low-drift head selects K & V raw-copy identity");
    expect(hp.drift_k > 0.0f && hp.drift_k < 0.25f && hp.drift_v < 0.25f, "low-drift bounds");

    float k_out[D], v_out[D];
    ink_sinkloop_align_ref(k1.data(), v1.data(), hp, 22.6274f, 1e-6f, k_out, v_out);
    for (int d = 0; d < D; ++d) {
        expect(k_out[d] == k1[d] && v_out[d] == v1[d], "identity alignment is exact");
    }

    // 2. High-DC-offset + drifting head: Welford must avoid catastrophic cancellation and recover alpha ~ 1.25
    for (int i = 0; i < N; ++i) {
        double sv1 = 0.0, sv2 = 0.0;
        for (int d = 0; d < D; ++d) {
            const float x = 100.0f + std::sin(0.17f * i + 0.09f * d);
            const float y = std::cos(0.19f * i + 0.03f * d);
            k1[i * D + d] = x;
            k2[i * D + d] = 1.25f * (x - 100.0f) + 140.0f; // alpha=1.25, large DC offset
            v1[i * D + d] = y;
            v2[i * D + d] = y + ((d & 1) ? 0.8f : -0.8f);
            sv1 += v1[i * D + d] * v1[i * D + d];
            sv2 += v2[i * D + d] * v2[i * D + d];
        }
        const float r1 = 1.0f / std::sqrt(static_cast<float>(sv1 / D) + 1e-6f);
        const float r2 = 1.0f / std::sqrt(static_cast<float>(sv2 / D) + 1e-6f);
        for (int d = 0; d < D; ++d) { v1[i * D + d] *= r1; v2[i * D + d] *= r2; }
    }
    ink_sinkloop_calibrate_ref(k1.data(), v1.data(), k2.data(), v2.data(), N, 0.25f, false, hp);
    expect((hp.flags & kSinkLoopFlagKIdentity) == 0, "high-drift K enables alignment");
    expect((hp.flags & kSinkLoopFlagVIdentity) == 0, "high-drift V enables tangent shift");
    expect(std::fabs(hp.alpha - 1.25f) < 1e-3f, "Welford recovers alpha=1.25 under high DC offset");

    // Verify aligned V maintains unit RMS invariant after RMSNorm
    ink_sinkloop_align_ref(k1.data(), v1.data(), hp, 22.6274f, 1e-6f, k_out, v_out);
    double rms_v = 0.0, l2_k = 0.0;
    for (int d = 0; d < D; ++d) { rms_v += v_out[d] * v_out[d]; l2_k += k_out[d] * k_out[d]; }
    expect(std::fabs(std::sqrt(rms_v / D) - 1.0) < 1e-4, "aligned V preserves unit RMS");
    expect(std::sqrt(l2_k) <= 22.6275, "aligned K enforces QK L2 clip");

    // 3. Anti-correlated head (cov_k < 0): alpha must stay 1.0 instead of amplifying inverted sign
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) {
            const float x = std::sin(0.21f * i + 0.11f * d);
            k1[i * D + d] = x;
            k2[i * D + d] = -1.3f * x;
        }
    }
    ink_sinkloop_calibrate_ref(k1.data(), v1.data(), k2.data(), v2.data(), N, 0.25f, false, hp);
    expect(hp.alpha == 1.0f, "negative-covariance head keeps alpha=1.0");

    // 4. copy_only mode always sets identity flags even under large drift
    ink_sinkloop_calibrate_ref(k1.data(), v1.data(), k2.data(), v2.data(), N, 0.25f, true, hp);
    expect((hp.flags & kSinkLoopFlagKIdentity) != 0 && (hp.flags & kSinkLoopFlagVIdentity) != 0 && hp.alpha == 1.0f,
           "copy_only forces raw identity");
}

}  // namespace

int main() {
    test_parse();
    test_scheduler_plan();
    test_swa_ring_clamp();
    test_welford_calibration_and_alignment();
    if (g_fails == 0) {
        std::printf("ink_sinkloop_test: ok\n");
        return 0;
    }
    std::fprintf(stderr, "ink_sinkloop_test: %d failure(s)\n", g_fails);
    return 1;
}
