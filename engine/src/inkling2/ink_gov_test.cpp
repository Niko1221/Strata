#include "ink_gov.h"

#include <cstdio>

int main() {
    int bad = 0;
    auto chk = [&](bool c, const char* what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };
    chk(ink2::gov_plain_steps(0, true) == 40, "first failure pauses 40 steps");
    chk(ink2::gov_plain_steps(1, true) == 80, "second 80");
    chk(ink2::gov_plain_steps(2, true) == 160, "third 160");
    chk(ink2::gov_plain_steps(3, true) == 320, "fourth 320");
    chk(ink2::gov_plain_steps(4, true) == 320 && ink2::gov_plain_steps(1000, true) == 320, "capped at 320");
    for (int f = 0; f < 8; ++f) chk(ink2::gov_plain_steps(f, false) == 40, "switch off: always 40");
    chk(ink2::gov_plain_steps(-3, true) == 40, "a negative count is the first failure");
    if (bad) return 1;
    std::printf("ink_gov_test: ok\n");
    return 0;
}
