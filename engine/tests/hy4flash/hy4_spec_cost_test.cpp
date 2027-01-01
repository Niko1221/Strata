// Regression test for Hy4.1-Flash Spec adaptive verify cost model (no GPU, no model).
// Reproduces the 51,732-token --serve self-lockout trace where a single cold m=8 verify spike (607.8 ms vs tp=29.5 ms)
// anchored tver(8) to itself (ref_m == m) while plain backoff steps failed to advance tv_step age, locking choose_m
// into K'=0 (best_m == 1) indefinitely across 3,168 wasted draft probes.
#include <cmath>
#include <cstdio>

#include "hy4_spec_cost.h"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace hy4;

    const float reach[8] = {1.0f, 0.88f, 0.78f, 0.68f, 0.59f, 0.51f, 0.44f, 0.38f};
    const double tp = 29.5;

    // 1. Self-referential single-bucket spike (tv[8] = 607.8 ms, tv[2..7] = 0) must decay after plain backoff steps!
    {
        double tv[9] = {};
        long tv_step[9] = {};
        tv[8] = 607.8;
        tv_step[8] = 3;

        // Immediately at step 4 (age=1 <= stale_age=6), the raw spike is still fresh and blocks m=8.
        const double raw_t8 = spec_tver_estimate(8, tp, tv, tv_step, 4, true);
        CHECK(std::fabs(raw_t8 - 607.8) < 1e-6);

        // Unmeasured buckets (m=4) must NOT anchor to tv[8] once tv[8] goes stale during a P=16..64 plain backoff.
        const long after_backoff = 3 + 24;  // 24 plain steps elapsed
        const double decayed_t8 = spec_tver_estimate(8, tp, tv, tv_step, after_backoff, true);
        const double decayed_t4 = spec_tver_estimate(4, tp, tv, tv_step, after_backoff, true);
        CHECK(decayed_t8 < 120.0);
        CHECK(std::fabs(decayed_t4 - tp * spec_dm_scale(4)) < 1e-6);

        // choose_m must resume selecting a multi-token verify window (m >= 4) instead of deadlocking at m == 1!
        const int m_pick = spec_choose_m_cost(8, reach, tp, tv, tv_step, after_backoff, true);
        CHECK(m_pick >= 4);
    }

    // 2. Two simultaneously spiked buckets (tv[7]=580, tv[8]=607.8) must not prop each other up once both go stale.
    {
        double tv[9] = {};
        long tv_step[9] = {};
        tv[7] = 580.0; tv_step[7] = 2;
        tv[8] = 607.8; tv_step[8] = 3;
        const double t8 = spec_tver_estimate(8, tp, tv, tv_step, 35, true);
        CHECK(t8 < 120.0);
        CHECK(spec_choose_m_cost(8, reach, tp, tv, tv_step, 35, true) >= 4);
    }

    // 3. Cold first-sample spike clamp prevents a one-time 607.8 ms cold NVMe page-fault burst from seeding 607.8 ms,
    //    while sustained real 320 ms verify steps still converge upward over subsequent samples.
    {
        double tv[9] = {};
        long tv_step[9] = {};
        int tv_cnt[9] = {};
        spec_record_tver(8, 607.8, tp, 5, 1, tv, tv_step, tv_cnt);
        CHECK(tv[8] < 160.0);
        CHECK(tv_cnt[8] == 1);

        for (int i = 0; i < 6; ++i) {
            spec_record_tver(8, 320.0, tp, 6 + i, 2 + i, tv, tv_step, tv_cnt);
        }
        CHECK(tv[8] > 280.0);
    }

    if (failed) return 1;
    std::printf("hy4_spec_cost_test: ok\n");
    return 0;
}
