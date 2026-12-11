// src/q4lite/q4_arch_switches_test.cpp - the sm_89 default of STRATA_Q4_ARCH_EXACT (P1): the decision is a pure function, so no GPU is needed.
//   g++ -std=c++20 -I<cuda include> q4_arch_switches_test.cpp -o q4_arch_switches_test   (only declarations of the CUDA runtime are used, nothing is linked)
#include "q4_arch_switches.hpp"

#include <cstdio>

using strata::q4lite::arch::sm89_exact_default_applies;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

int main() {
    expect(sm89_exact_default_applies(8, 9, nullptr), "sm_89, variable unset -> default applies");
    expect(sm89_exact_default_applies(8, 9, ""), "sm_89, variable empty -> default applies");
    expect(!sm89_exact_default_applies(8, 9, "0"), "sm_89, explicit 0 -> kept");
    expect(!sm89_exact_default_applies(8, 9, "1"), "sm_89, explicit 1 -> kept (nothing to add)");
    expect(!sm89_exact_default_applies(8, 6, nullptr), "sm_86 -> no default");
    expect(!sm89_exact_default_applies(8, 0, nullptr), "sm_80 -> no default");
    expect(!sm89_exact_default_applies(9, 0, nullptr), "sm_90 -> no default");
    expect(!sm89_exact_default_applies(12, 0, nullptr), "sm_120 -> no default");
    expect(!sm89_exact_default_applies(0, 0, nullptr), "no device (0.0) -> no default");
    if (g_fail == 0) std::printf("q4_arch_switches_test: PASS\n");
    return g_fail == 0 ? 0 : 1;
}
