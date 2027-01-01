// Regression test for Hy4.1-Flash Spec adaptive verify cost model & multi-request backoff lifecycle (no GPU, no model).
// Covers:
//   1. Single- & multi-bucket cold verify spikes (e.g. 607.8 ms vs tp=29.5 ms) decaying across plain backoff steps.
//   2. Standalone out-of-range m / tree_M > 8 bounds defense on double tv[9] / long tv_step[9].
//   3. Closed-loop 40 x 512-token --serve simulation verifying BOTH fast recovery after a single 607.8 ms cold spike
//      AND preserved P <= 256 backoff throughput when verify is persistently 5x-10x slower than tp * spec_dm_scale(m).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>

#include "hy4_spec_cost.h"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {

double run_closed_loop_sim(double slow_mult, bool one_shot_spike_only) {
    using namespace hy4;
    constexpr double kTpReal = 29.5;
    constexpr double kDraftMs = 7.0;
    constexpr double kAccept = 0.88;

    float reach[12] = {};
    reach[0] = 1.0f;
    for (int i = 1; i < 12; ++i) reach[i] = static_cast<float>(std::pow(kAccept, i));

    double tp = 0.0;
    double tv[9] = {};
    long tv_step[9] = {};
    int tv_cnt[9] = {};
    long spec_iters = 0, plain_iters = 0;
    int plain_left = 2, P = 8, zero_k_streak = 0, last_kv_host = -1;
    bool probing = false;
    bool spike_fired = false;
    struct Iter { double ms; double tok; };
    std::deque<Iter> win;

    auto note_iter = [&](double ms, double ntok) {
        if (spec_iters < 4) return;
        win.push_back({ms, ntok});
        while (win.size() > 8) win.pop_front();
        if (static_cast<int>(win.size()) < 4 || tp <= 0.0) return;
        double sm = 0.0, st = 0.0;
        for (const auto& w : win) { sm += w.ms; st += w.tok; }
        const double thr = tp * (win.size() < 5 ? 1.25 : 1.0);
        if (sm / st > thr) {
            plain_left = P;
            P = spec_backoff_next_p(P);
            win.clear();
            probing = false;
        } else if (win.size() >= 8 && sm / st < 0.9 * tp) {
            P = 8;
        }
    };

    double total_ms = 0.0;
    double total_toks = 0.0;
    for (int req = 0; req < 40; ++req) {
        if (spec_begin_request_state(false, last_kv_host, tv, tv_step, tv_cnt, P, plain_left, zero_k_streak, probing)) {
            win.clear();
        }
        double made = 1.0;  // first prompt-emitted token
        while (made < 512.0) {
            if (plain_left > 0) {
                --plain_left;
                if (plain_left == 0) { probing = true; win.clear(); }
                total_ms += kTpReal;
                tp = tp > 0.0 ? 0.8 * tp + 0.2 * kTpReal : kTpReal;
                ++plain_iters;
                made += 1.0;
                continue;
            }
            int T = spec_choose_m_cost(8, reach, tp, tv, tv_step, spec_iters + plain_iters, true);
            if (T == 1 && probing && win.empty() && reach[1] >= 0.25f) T = 4;
            if (T <= 1) {
                const double it_ms = kDraftMs + kTpReal;
                total_ms += it_ms;
                tp = tp > 0.0 ? 0.8 * tp + 0.2 * kTpReal : kTpReal;
                note_iter(it_ms, 1.0);
                if (++zero_k_streak >= 2 && plain_left == 0) {
                    plain_left = P;
                    P = spec_backoff_next_p(P);
                    win.clear();
                    probing = false;
                    zero_k_streak = 0;
                }
                ++spec_iters;
                made += 1.0;
                continue;
            }
            zero_k_streak = 0;
            double v_ms = kTpReal * spec_dm_scale(T) * slow_mult;
            if (one_shot_spike_only) {
                v_ms = !spike_fired ? 607.8 : (kTpReal * spec_dm_scale(T));
                spike_fired = true;
            }
            spec_record_tver(T, v_ms, tp, spec_iters + plain_iters, spec_iters, tv, tv_step, tv_cnt);
            ++spec_iters;
            double acc = 0.0;
            for (int k = 1; k < T; ++k) acc += reach[k];
            const double emitted = std::min(512.0 - made, 1.0 + acc);
            const double it_ms = kDraftMs + v_ms;
            total_ms += it_ms;
            made += emitted;
            note_iter(it_ms, 1.0 + acc);
        }
        total_toks += made;
    }
    return total_toks * 1000.0 / total_ms;
}

// Simulate `slow_phase_tokens` of `slow_mult` verify latency followed by normal 1.0x latency across 512-token requests;
// returns how many post-slow-phase tokens elapse before the controller resumes steady multi-token speculative verify.
double run_slow_then_normal_recovery_tokens(double slow_mult, double slow_phase_tokens = 2048.0) {
    using namespace hy4;
    constexpr double kTpReal = 29.5;
    constexpr double kDraftMs = 7.0;
    constexpr double kAccept = 0.88;

    float reach[9] = {1.0f};
    for (int i = 1; i <= 8; ++i) reach[i] = static_cast<float>(std::pow(kAccept, i));

    double tp = 0.0;
    double tv[9] = {};
    long tv_step[9] = {};
    int tv_cnt[9] = {};
    long spec_iters = 0, plain_iters = 0;
    int plain_left = 2, P = 8, zero_k_streak = 0, last_kv_host = -1;
    bool probing = false;
    struct Iter { double ms; double tok; };
    std::deque<Iter> win;

    auto note_iter = [&](double ms, double ntok) {
        if (spec_iters < 4) return;
        win.push_back({ms, ntok});
        while (win.size() > 8) win.pop_front();
        if (static_cast<int>(win.size()) < 4 || tp <= 0.0) return;
        double sm = 0.0, st = 0.0;
        for (const auto& w : win) { sm += w.ms; st += w.tok; }
        const double thr = tp * (win.size() < 5 ? 1.25 : 1.0);
        if (sm / st > thr) {
            plain_left = P;
            P = spec_backoff_next_p(P);
            win.clear();
            probing = false;
        } else if (win.size() >= 8 && sm / st < 0.9 * tp) {
            P = 8;
        }
    };

    double global_toks = 0.0;
    int steady_spec_streak = 0;
    for (int req = 0; req < 20; ++req) {
        if (spec_begin_request_state(false, last_kv_host, tv, tv_step, tv_cnt, P, plain_left, zero_k_streak, probing)) {
            win.clear();
        }
        double made = 1.0;
        global_toks += 1.0;
        while (made < 512.0) {
            const bool in_slow = (global_toks < slow_phase_tokens);
            if (plain_left > 0) {
                --plain_left;
                if (plain_left == 0) { probing = true; win.clear(); }
                tp = tp > 0.0 ? 0.8 * tp + 0.2 * kTpReal : kTpReal;
                ++plain_iters;
                made += 1.0;
                global_toks += 1.0;
                if (!in_slow) steady_spec_streak = 0;
                continue;
            }
            int T = spec_choose_m_cost(8, reach, tp, tv, tv_step, spec_iters + plain_iters, true);
            if (T == 1 && probing && win.empty() && reach[1] >= 0.25f) T = 4;
            if (T <= 1) {
                tp = tp > 0.0 ? 0.8 * tp + 0.2 * kTpReal : kTpReal;
                note_iter(kDraftMs + kTpReal, 1.0);
                if (++zero_k_streak >= 2 && plain_left == 0) {
                    plain_left = P;
                    P = spec_backoff_next_p(P);
                    win.clear();
                    probing = false;
                    zero_k_streak = 0;
                }
                ++spec_iters;
                made += 1.0;
                global_toks += 1.0;
                if (!in_slow) steady_spec_streak = 0;
                continue;
            }
            zero_k_streak = 0;
            const double mult = in_slow ? slow_mult : 1.0;
            const double v_ms = kTpReal * spec_dm_scale(T) * mult;
            spec_record_tver(T, v_ms, tp, spec_iters + plain_iters, spec_iters, tv, tv_step, tv_cnt);
            ++spec_iters;
            double acc = 0.0;
            for (int k = 1; k < T; ++k) acc += reach[k];
            const double emitted = std::min(512.0 - made, 1.0 + acc);
            made += emitted;
            global_toks += emitted;
            note_iter(kDraftMs + v_ms, 1.0 + acc);
            if (!in_slow && T >= 4) {
                if (++steady_spec_streak >= 4) {
                    return global_toks - slow_phase_tokens;
                }
            }
        }
    }
    return 99999.0;
}

}  // namespace

int main() {
    using namespace hy4;

    const float reach12[12] = {1.0f, 0.88f, 0.78f, 0.68f, 0.59f, 0.51f, 0.44f, 0.38f, 0.33f, 0.29f, 0.25f, 0.22f};
    const double tp = 29.5;

    // 1. Self-referential single-bucket spike (tv[8] = 607.8 ms, tv[2..7] = 0) must decay after plain backoff steps!
    {
        double tv[9] = {};
        long tv_step[9] = {};
        tv[8] = 607.8;
        tv_step[8] = 3;

        const double raw_t8 = spec_tver_estimate(8, tp, tv, tv_step, 4, true);
        CHECK(std::fabs(raw_t8 - 607.8) < 1e-6);

        const long after_backoff = 3 + 24;
        const double decayed_t8 = spec_tver_estimate(8, tp, tv, tv_step, after_backoff, true);
        const double decayed_t4 = spec_tver_estimate(4, tp, tv, tv_step, after_backoff, true);
        CHECK(decayed_t8 < 120.0);
        CHECK(std::fabs(decayed_t4 - tp * spec_dm_scale(4)) < 1e-6);
        CHECK(spec_choose_m_cost(8, reach12, tp, tv, tv_step, after_backoff, true) >= 4);
    }

    // 2. Two simultaneously spiked buckets (tv[7]=580, tv[8]=607.8) must not prop each other up once both go stale.
    {
        double tv[9] = {};
        long tv_step[9] = {};
        tv[7] = 580.0; tv_step[7] = 2;
        tv[8] = 607.8; tv_step[8] = 3;
        CHECK(spec_tver_estimate(8, tp, tv, tv_step, 35, true) < 120.0);
        CHECK(spec_choose_m_cost(8, reach12, tp, tv, tv_step, 35, true) >= 4);
    }

    // 3. Cold first-sample spike clamp & standalone bounds defense (m < 2, m > 8, tree_M > 8).
    {
        double tv[9] = {};
        long tv_step[9] = {};
        int tv_cnt[9] = {};
        spec_record_tver(8, 607.8, tp, 5, 1, tv, tv_step, tv_cnt);
        CHECK(tv[8] < 160.0 && tv_cnt[8] == 1);
        for (int i = 0; i < 6; ++i) spec_record_tver(8, 320.0, tp, 6 + i, 2 + i, tv, tv_step, tv_cnt);
        CHECK(tv[8] > 280.0);

        CHECK(spec_tver_estimate(1, tp, tv, tv_step, 12, true) > 0.0);
        CHECK(spec_tver_estimate(9, tp, tv, tv_step, 12, true) > 0.0);
        const int m_clamped = spec_choose_m_cost(12, reach12, tp, tv, tv_step, 50, true);
        CHECK(m_clamped >= 1 && m_clamped <= 8);
    }

    // 4. Closed-loop 40 x 512-token --serve simulation: single 607.8 ms spike recovers to full speculative throughput,
    //    while persistently 5x and 10x slow verify keeps P <= 256 backoff across same-tier turns without thrashing.
    {
        const double tps_clean = run_closed_loop_sim(1.0, false);
        const double tps_spike = run_closed_loop_sim(1.0, true);
        const double tps_slow5x = run_closed_loop_sim(5.0, false);
        const double tps_slow10x = run_closed_loop_sim(10.0, false);
        CHECK(tps_clean > 78.0);
        CHECK(tps_spike > 78.0);
        CHECK(tps_slow5x > 32.5);
        CHECK(tps_slow10x > 31.5);
    }

    // 5. KV storage-tier switch (host <-> VRAM) clears tv[] and resets P=8, while same-tier request keeps P.
    {
        double tv[9] = {};
        long tv_step[9] = {};
        int tv_cnt[9] = {};
        tv[8] = 295.0; tv_step[8] = 10; tv_cnt[8] = 3;
        int last_kh = 0, P = 128, plain_left = 96, zstreak = 1;
        bool probing = false;
        CHECK(!spec_begin_request_state(false, last_kh, tv, tv_step, tv_cnt, P, plain_left, zstreak, probing));
        CHECK(P == 128 && plain_left == 96 && tv[8] == 295.0);
        CHECK(spec_begin_request_state(true, last_kh, tv, tv_step, tv_cnt, P, plain_left, zstreak, probing));
        CHECK(P == 8 && plain_left == 2 && tv[8] == 0.0 && tv_cnt[8] == 0);
    }

    // 6. Recovery after a sustained 10x or 20x slow phase ends on the same KV tier completes in one backoff cycle
    //    (stale slow tv[T] drops immediately once a newer faster probe sample arrives after > 12 total steps).
    {
        const double rec_10x = run_slow_then_normal_recovery_tokens(10.0, 2048.0);
        const double rec_20x = run_slow_then_normal_recovery_tokens(20.0, 2048.0);
        CHECK(rec_10x < 300.0);
        CHECK(rec_20x < 300.0);
    }

    if (failed) return 1;
    std::printf("hy4_spec_cost_test: ok\n");
    return 0;
}
