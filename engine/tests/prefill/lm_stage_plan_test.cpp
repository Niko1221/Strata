// tests/prefill/lm_stage_plan_test.cpp - Regression test for layer-major staging-ring
// group capping and non-null expert blob invariant (#10724, #10701, #10692, #10748).
#include "strata/core/lm_stage_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct Entry {
    int32_t e;
    int32_t nr;
};

struct Grp {
    size_t j0;
    size_t j1;
};

// Mirrors prefill.cpp's run_layer_major grouping + staging ring state machine.
// Asserts that:
//   1. Every non-resident expert is staged into a valid ring slot [0, stage_n) before use
//      (never leaving stage_of[u] == -1 / passing nullptr to fused kernels).
//   2. A live staged slot is never overwritten before its group releases it.
bool simulate_layer_major(int stage_n, int max_grp_exps, int max_rows_per_grp,
                          const std::vector<int>& res_slot,
                          const std::vector<Entry>& ents,
                          const std::vector<int32_t>& uniq,
                          bool stream_ahead, bool pinned_all) {
    const int max_grp_staged = strata::core::lm_max_grp_staged(max_grp_exps, stage_n);
    const size_t lookahead = (size_t) strata::core::lm_lookahead(true, stage_n, max_grp_staged);
    const size_t max_pending = (size_t) stage_n;

    auto resident = [&](int32_t e) { return res_slot[(size_t) e] >= 0; };

    std::vector<Grp> grps;
    for (size_t j = 0; j < ents.size();) {
        Grp gp{j, j};
        int32_t nr = 0;
        int n_staged = 0;
        while (j < ents.size() && j - gp.j0 < (size_t) max_grp_exps && nr + ents[j].nr <= max_rows_per_grp) {
            const bool is_stg = !resident(ents[j].e);
            if (is_stg && n_staged >= max_grp_staged) break;
            nr += ents[j].nr;
            if (is_stg) ++n_staged;
            ++j;
        }
        if (j == gp.j0) return false;
        gp.j1 = j;
        grps.push_back(gp);
    }

    std::vector<size_t> last_ent, ent_u(ents.size());
    for (size_t j = 0; j < ents.size(); ++j) {
        if (j == 0 || ents[j - 1].e != ents[j].e) last_ent.push_back(j);
        else last_ent.back() = j;
        ent_u[j] = last_ent.size() - 1;
    }

    std::vector<int> job_of(uniq.size(), -1);
    if (!pinned_all) {
        int jid = 0;
        for (size_t u = 0; u < uniq.size(); ++u) {
            if (!resident(uniq[u])) job_of[u] = jid++;
        }
    }

    std::vector<int> stage_of(uniq.size(), -1);
    std::vector<bool> slot_live((size_t) stage_n, false);
    int stage_next = 0;
    size_t staged = 0, pending = 0, u = 0, gi = 0;
    std::vector<int> rel_slots;

    for (size_t j = 0; j < ents.size(); ++j) {
        const int32_t e = ents[j].e;
        const Grp& gp = grps[gi];
        if (j == 0 || ents[j - 1].e != e) {
            if (j > 0) ++u;
            const size_t u1 = ent_u[gp.j1 - 1] + 1;
            while (staged < uniq.size() &&
                   pending < max_pending &&
                   (stream_ahead || staged <= u + lookahead) &&
                   (staged < u1 || job_of[staged] < 0)) {
                const int32_t se = uniq[staged];
                if (!resident(se)) {
                    const int sl = stage_next;
                    stage_next = (stage_next + 1) % stage_n;
                    if (slot_live[(size_t) sl]) return false;  // ring overwrite hazard
                    slot_live[(size_t) sl] = true;
                    stage_of[staged] = sl;
                    ++pending;
                }
                ++staged;
            }
            if (stage_of[u] < 0) {
                if (!resident(e)) return false;  // NULL expert-blob deref (#10724)
            } else {
                if (!slot_live[(size_t) stage_of[u]]) return false;
            }
        }
        if (stage_of[u] >= 0 && j == last_ent[u]) rel_slots.push_back(stage_of[u]);
        if (j + 1 < gp.j1) continue;
        for (int sl : rel_slots) {
            if (!slot_live[(size_t) sl]) return false;
            slot_live[(size_t) sl] = false;
        }
        if (pending < rel_slots.size()) return false;
        pending -= rel_slots.size();
        rel_slots.clear();
        ++gi;
    }
    return pending == 0;
}

void test_bounds_and_simulation() {
    CHECK(strata::core::lm_max_grp_staged(16, 1) == 1);
    CHECK(strata::core::lm_max_grp_staged(16, 2) == 1);
    CHECK(strata::core::lm_max_grp_staged(16, 8) == 4);
    CHECK(strata::core::lm_max_grp_staged(16, 12) == 6);
    CHECK(strata::core::lm_max_grp_staged(16, 16) == 8);
    CHECK(strata::core::lm_max_grp_staged(16, 32) == 16);
    CHECK(strata::core::lm_max_grp_staged(64, 32) == 16);
    CHECK(strata::core::lm_max_grp_staged(64, 128) == 64);

    constexpr int kNE = 256;
    const int ring_sizes[] = {1, 2, 3, 4, 8, 12, 16, 32, 64};
    const int grp_maxes[] = {16, 64};
    const int res_modes[] = {0, 1, 2, 3};  // 0%, ~30%, ~42.5% (tier-sorted), 100%

    for (int stage_n : ring_sizes) {
        for (int max_grp : grp_maxes) {
            for (int rmode : res_modes) {
                std::vector<int> res_slot(kNE, -1);
                for (int e = 0; e < kNE; ++e) {
                    if (rmode == 1 && e < 76) res_slot[(size_t) e] = e;
                    else if (rmode == 2 && e < 109) res_slot[(size_t) e] = e;
                    else if (rmode == 3) res_slot[(size_t) e] = e;
                }
                std::vector<int32_t> uniq;
                std::vector<Entry> ents;
                for (int e = 0; e < kNE; ++e) {
                    uniq.push_back(e);
                    // Include split-expert entries (multiple entries for the same expert)
                    if (e % 11 == 3) {
                        ents.push_back({e, 400});
                        ents.push_back({e, 350});
                    } else {
                        ents.push_back({e, 64});
                    }
                }
                for (bool sa : {false, true}) {
                    for (bool pin : {false, true}) {
                        CHECK(simulate_layer_major(stage_n, max_grp, 1024, res_slot, ents, uniq, sa, pin));
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    test_bounds_and_simulation();
    if (g_fail) {
        std::fprintf(stderr, "lm_stage_plan_test: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::fprintf(stderr, "lm_stage_plan_test: %d passed\n", g_pass);
    return 0;
}
