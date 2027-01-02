// tests/core/verify_bitplane_state_test.cpp - CPU unit tests for per-graph
// bit-plane LM-head tracking (issue #10774).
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

void test_elastic_shrink_restore_isolation() {
    State st;
    for (int T = 1; T <= 8; ++T) {
        st.record_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, T, true);
    }
    st.record_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, 8, false);
    st.select_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, 8);
    CHECK(!st.needs_materialize());

    st.select_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 8);
    CHECK(st.needs_materialize());
    st.mark_materialized();
    CHECK(!st.needs_materialize());

    st.select_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 8);
    CHECK(st.needs_materialize());
}

void test_sel_long_and_tree_isolation() {
    State st;
    st.record_solo(false, false, 0, 4, true);
    st.record_solo(false, false, 1, 4, false);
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
    st.record_solo(false, false, 4, 4, false);
    st.record_solo(false, false, 0, 4, true);

    const std::vector<int> k_full = {0, 0, 1, 2, 3};
    const std::vector<int> k_bp   = {1, 0, 1, 2, 3};
    st.record_batch(k_full, false);
    st.record_batch(k_bp, true);

    st.select_batch(k_full);
    CHECK(!st.needs_materialize());
    st.select_batch(k_bp);
    CHECK(st.needs_materialize());

    st.select_single_slot(0);
    CHECK(!st.needs_materialize());
    st.select_single_slot(-1);
    CHECK(!st.needs_materialize());
    st.select_single_slot(1);
    CHECK(st.needs_materialize());

    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());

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

    st.clear_solo_sel(1);
    st.select_solo(false, false, 1, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(st.needs_materialize());

    st.clear_solo_entry(false, 0, 4);
    st.select_solo(false, false, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(false, true, 0, 4);
    CHECK(st.needs_materialize());

    st.clear_solo_linear();
    st.select_solo(false, true, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(st.needs_materialize());

    st.clear_solo_all();
    st.select_solo(true, false, 0, 4);
    CHECK(!st.needs_materialize());
}

void test_loop_bank_swap() {
    strata::core::SoloBitplaneBank<16> active;
    strata::core::SoloBitplaneBank<16> saved;
    active.set(false, 0, 6, true);
    saved.set(false, 0, 6, false);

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
