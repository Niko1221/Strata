// tests/core/rope_table_skip_test.cpp - exhaustive truth-table test for STRATA_ROPE_TABLE_SKIP=1 policy (no GPU).
#include "strata/core/rope_table_skip.hpp"

#include <cstdio>

namespace {
int g_fail = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "rope_table_skip_test:%d: FAIL %s\n", __LINE__, #c);  \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)
}  // namespace

int main() {
    using strata::core::qsa_rope_table_needed;

    // Exhaustive 16-case truth table: table is omitted ONLY when skip_opt_in && native_rope && native_indexer && !table_opt_in.
    for (int skip = 0; skip <= 1; ++skip)
        for (int nr = 0; nr <= 1; ++nr)
            for (int ni = 0; ni <= 1; ++ni)
                for (int tab = 0; tab <= 1; ++tab) {
                    const bool want = !(skip && nr && ni && !tab);
                    CHECK(qsa_rope_table_needed(skip != 0, nr != 0, ni != 0, tab != 0) == want);
                }

    // Explicit sanity checks on the key invariants.
    CHECK(qsa_rope_table_needed(false, true, true, false));     // default off: always builds table
    CHECK(qsa_rope_table_needed(true, true, true, true));       // STRATA_ROPE_TABLE=1 wins over skip
    CHECK(qsa_rope_table_needed(true, false, true, false));     // non-native rope requires table
    CHECK(qsa_rope_table_needed(true, true, false, false));     // non-native indexer requires table
    CHECK(!qsa_rope_table_needed(true, true, true, false));     // all conditions met: safe to omit

    std::printf("rope_table_skip_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
