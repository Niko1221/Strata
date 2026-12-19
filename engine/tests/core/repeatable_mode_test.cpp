// Host unit test of STRATA_REPEATABLE's option rule (strata/core/repeatable_mode.hpp): every miss on the CPU, the adaptive
// swaps kept for one chat and for --batch alike, a value given on the command line always wins.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "strata/core/repeatable_mode.hpp"

#include <cassert>
#include <cstdio>

using strata::core::RepeatableOpts;
using strata::core::apply_repeatable;

int main() {
    // one chat (no --batch): every miss on the CPU, adaptive swaps kept
    RepeatableOpts o;
    apply_repeatable(o);
    assert(o.pcie_frac == 0.0);
    assert(o.adapt_every == 4 && !o.adapt_every_given);
    assert(o.adapt_swaps == 96 && !o.adapt_swaps_given);

    // --batch 4: the same rule, the adaptive tier is not frozen
    o = RepeatableOpts{};
    o.batch = 4;
    apply_repeatable(o);
    assert(o.pcie_frac == 0.0);
    assert(o.adapt_every == 4 && !o.adapt_every_given);
    assert(o.adapt_swaps == 96 && !o.adapt_swaps_given);

    // the person's own --pcie-frac / --adapt-every / --adapt-swaps: kept
    o = RepeatableOpts{};
    o.batch = 4;
    o.pcie_frac = 0.5;
    o.adapt_every = 8; o.adapt_every_given = true;
    o.adapt_swaps = 32; o.adapt_swaps_given = true;
    apply_repeatable(o);
    assert(o.pcie_frac == 0.5 && o.adapt_every == 8 && o.adapt_swaps == 32);

    // an explicit --pcie-frac 1 (every miss over PCIe) is kept too
    o = RepeatableOpts{};
    o.pcie_frac = 1.0;
    apply_repeatable(o);
    assert(o.pcie_frac == 1.0);

    std::printf("repeatable_mode_test: all checks passed\n");
    return 0;
}
