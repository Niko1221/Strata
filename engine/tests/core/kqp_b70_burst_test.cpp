// Host unit test of the B70 burst co-read admission switch (strata/core/kqp_b70_burst.hpp): off unless
// STRATA_KQP_B70_BURST_ADMIT is set to a non-zero number; STRATA_KQP_B70 alone no longer turns it on.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "strata/core/kqp_b70_burst.hpp"

#include <cassert>
#include <cstdio>

using strata::core::kqp_b70_burst_admit_from;

int main() {
    assert(!kqp_b70_burst_admit_from(nullptr));   // unset: off (also with STRATA_KQP_B70=1, which the rule no longer reads)
    assert(!kqp_b70_burst_admit_from(""));
    assert(!kqp_b70_burst_admit_from("0"));
    assert(!kqp_b70_burst_admit_from("off"));      // not a number: off
    assert(kqp_b70_burst_admit_from("1"));
    assert(kqp_b70_burst_admit_from("2"));
    std::printf("kqp_b70_burst_test: all checks passed\n");
    return 0;
}
