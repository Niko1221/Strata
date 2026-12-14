// Host test of the #8211 card rule (strata/core/nv8211.hpp): opt-in on every card, the SKU table of compute capability 12.0, the switches.
#include "strata/core/nv8211.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <initializer_list>   // the range-for over a braced list below (MSVC does not pull it in)

using strata::Sm120Sku;
using strata::nv8211_rule;
using strata::sm120_sku;

int main() {
    const double GiB = 1073741824.0;
    // SKU classes
    assert(sm120_sku(12, 0, "NVIDIA RTX PRO 6000 Blackwell Server Edition", 188, 95.6 * GiB, false) == Sm120Sku::MeasuredDesktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5090", 170, 31.4 * GiB, false) == Sm120Sku::MeasuredDesktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5080", 84, 15.5 * GiB, false) == Sm120Sku::MeasuredDesktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5070", 48, 11.9 * GiB, false) == Sm120Sku::Rtx5070Desktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5070 Ti", 70, 15.5 * GiB, false) == Sm120Sku::Unmeasured);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5090 Laptop GPU", 82, 23.5 * GiB, false) == Sm120Sku::Unmeasured);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5060 Ti", 36, 15.5 * GiB, false) == Sm120Sku::Unmeasured);
    assert(sm120_sku(8, 6, "NVIDIA GeForce RTX 3090", 82, 23.6 * GiB, false) == Sm120Sku::NotSm120);

    const auto M = Sm120Sku::MeasuredDesktop, F = Sm120Sku::Rtx5070Desktop, U = Sm120Sku::Unmeasured, X = Sm120Sku::NotSm120;
    // nothing set: the released path on every card
    for (int cc : {60, 61, 70, 75, 80, 86, 89, 90, 120, 121}) {
        assert(!nv8211_rule(false, cc, cc == 120 ? M : X, nullptr, nullptr, nullptr, nullptr));
        assert(!nv8211_rule(false, cc, cc == 120 ? M : X, "", "", "", ""));
    }
    // HIP never
    assert(!nv8211_rule(true, 120, M, "1", "1", "1", "1"));
    // STRATA_NV8211=1: every card; =0: none
    for (int cc : {60, 75, 80, 86, 89, 120, 121}) assert(nv8211_rule(false, cc, cc == 120 ? U : X, "1", nullptr, nullptr, nullptr));
    assert(!nv8211_rule(false, 120, M, "0", "1", "1", "1"));
    // the architecture switch: =1 on, =0 wins over STRATA_NV8211=1
    assert(nv8211_rule(false, 86, X, nullptr, "1", nullptr, nullptr));
    assert(nv8211_rule(false, 89, X, nullptr, "1", nullptr, nullptr));
    assert(!nv8211_rule(false, 86, X, "1", "0", nullptr, nullptr));
    assert(!nv8211_rule(false, 75, X, nullptr, nullptr, nullptr, nullptr));
    // 12.0: STRATA_SM120_PERF=1 takes the measured desktop SKUs only
    assert(nv8211_rule(false, 120, M, nullptr, "1", nullptr, nullptr));
    assert(!nv8211_rule(false, 120, F, nullptr, "1", nullptr, nullptr));
    assert(!nv8211_rule(false, 120, U, nullptr, "1", nullptr, nullptr));
    assert(nv8211_rule(false, 120, F, nullptr, nullptr, "1", nullptr));
    assert(!nv8211_rule(false, 120, U, nullptr, nullptr, "1", nullptr));
    assert(nv8211_rule(false, 120, U, nullptr, nullptr, nullptr, "1"));
    assert(nv8211_rule(false, 120, F, nullptr, nullptr, nullptr, "1"));
    assert(!nv8211_rule(false, 120, F, nullptr, "0", "1", nullptr));
    std::printf("nv8211_rule_test: ok\n");
    return 0;
}
