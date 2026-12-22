// tests/core/verify_bitplane_state_test.cpp - CPU unit tests for per-graph
// bit-plane LM-head tracking (issue #10774).
//
// Validates that capturing or evicting one graph variant cannot overwrite the
// bit-plane state of another variant sharing the same window size T:
//   1. Elastic VRAM shrink/restore (ar_off: false -> true -> false).
//   2. Short vs long-context graph bank (sel_long: 0 vs 1).
//   3. Linear vs tree verify graphs (is_tree: false vs true).
//   4. Solo vs batch vs single-slot batch graphs.
//   5. Eviction and invalidation helpers (erase_batch, clear_solo_*).
//   6. Idempotent materialization within a window and reset on next launch.
//   7. Loop cyclic bank swap isolation (SoloBitplaneBank).

#include "strata/core/verify_bitplane_state.hpp"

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

using State = strata::core::VerifyBitplaneState<16, 16>;

// Regression for #10774: warm-up captures zero-doorbell graph with bit-plane
// head (greedy), elastic vision shrinks experts and captures doorbell graph
// with full head logits (sampled), then restoring 100% residency replays the
// zero-doorbell graph and must still materialize head_logits_ for sampling.
void test_elastic_shrink_restore_isolation() {
    State st;
    for (int T = 1; T <= 8; ++T) {
        st.record_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, T, true);
    }

    // Shrunk: sampled request captures exec_nr_ without bit-plane.
    st.record_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, 8, false);
    st.select_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, 8);
    CHECK(!st.needs_materialize());

    // Restored to 100% VRAM resident: replay pre-captured zero-doorbell exec_.
    st.select_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 8);
    CHECK(st.needs_materialize());
    st.mark_materialized();
    CHECK(!st.needs_materialize());

    // Next window with the same graph must reset materialized and materialize again.
    st.select_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 8);
    CHECK(st.needs_materialize());
}

void test_sel_long_and_tree_isolation() {
    State st;
    // Short-context linear graph uses bit-plane; long-context linear graph does not.
    st.record_solo(false, false, 0, 4, true);
    st.record_solo(false, false, 1, 4, false);
    // Tree graph at same T=4 uses full head logits, must not clobber linear T=4.
    st.record_solo(true, false, 0, 4, false);
    st.record_solo(true, true, 0, 4, true);

    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());

    st.select_solo(false, false, 1, 4);
    CHECK(!st.needs_materialize());

    st.select_solo(true, false, 0, 4);
    CHECK(!st.needs_materialize());

    st.select_solo(true, true, 0, 4);
    CHECK(st.needs_materialize());
}

void test_batch_and_single_slot_isolation() {
    State st;
    st.record_solo(false, false, 4, 4, false);   // out-of-range sel_long ignored safely
    st.record_solo(false, false, 0, 4, true);

    const std::vector<int> k_full = {0, 0, 1, 2, 3};
    const std::vector<int> k_bp   = {1, 0, 1, 2, 3};
    st.record_batch(k_full, false);
    st.record_batch(k_bp, true);

    st.select_batch(k_full);
    CHECK(!st.needs_materialize());

    st.select_batch(k_bp);
    CHECK(st.needs_materialize());

    // Single-slot batch graphs pass entry.bitplane directly (-1, 0, 1).
    st.select_single_slot(0);
    CHECK(!st.needs_materialize());
    st.select_single_slot(-1);
    CHECK(!st.needs_materialize());
    st.select_single_slot(1);
    CHECK(st.needs_materialize());

    // Original solo graph at T=4 is untouched by all batch / single-slot updates.
    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());

    // Evicting one batch key clears only that key.
    st.erase_batch(k_bp);
    st.select_batch(k_bp);
    CHECK(!st.needs_materialize());
}

void test_invalidation_and_eviction() {
    State st;
    st.record_solo(false, false, 0, 4, true);
    st.record_solo(false, false, 1, 4, true);
    st.record_solo(false, true, 0, 4, true);
    st.record_solo(true, false, 0, 4, true);

    // Clearing sel_long=1 leaves sel_long=0 and tree intact.
    st.clear_solo_sel(1);
    st.select_solo(false, false, 1, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(st.needs_materialize());

    // Evicting single solo entry (ar_off=false, sel_long=0, T=4) leaves ar_off=true intact.
    st.clear_solo_entry(false, 0, 4);
    st.select_solo(false, false, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(false, true, 0, 4);
    CHECK(st.needs_materialize());

    // clear_solo_linear drops linear graphs but keeps tree graphs.
    st.clear_solo_linear();
    st.select_solo(false, true, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(st.needs_materialize());

    // clear_solo_all drops both linear and tree graphs.
    st.clear_solo_all();
    st.select_solo(true, false, 0, 4);
    CHECK(!st.needs_materialize());
}

void test_loop_bank_swap() {
    strata::core::SoloBitplaneBank<16> active;
    strata::core::SoloBitplaneBank<16> saved;
    active.set(false, 0, 6, true);
    saved.set(false, 0, 6, false);

    // Simulate cyc_select / select_loop_bypass swap.
    auto tmp = active;
    active = saved;
    saved = tmp;

    CHECK(!active.get(false, 0, 6));
    CHECK(saved.get(false, 0, 6));
}

}  // namespace

int main() {
    test_elastic_shrink_restore_isolation();
    test_sel_long_and_tree_isolation();
    test_batch_and_single_slot_isolation();
    test_invalidation_and_eviction();
    test_loop_bank_swap();
    if (g_fail) {
        std::fprintf(stderr, "verify_bitplane_state_test: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::fprintf(stderr, "verify_bitplane_state_test: %d passed\n", g_pass);
    return 0;
}
