// env_flag_test (include/strata/core/env_flag.hpp): verifies that explicit "=0"
// values parse as OFF rather than ON (fixing the presence-vs-value polarity
// conflicts across STRATA_DRAFT_TIMING, STRATA_Q8_SM60, STRATA_PARK_ASYNC,
// STRATA_CKPT_ASYNC, STRATA_METAL_F16, STRATA_DF2_TIMING, and STRATA_INK_PROF).
// Header-only, no GPU.
#include <cstdio>

#include "strata/core/env_flag.hpp"

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

int main() {
    using strata::core::env_flag_is_1;
    using strata::core::env_flag_is_exact_1;
    using strata::core::env_flag_is_1_or_2;

    check(!env_flag_is_1(nullptr), "env_flag_is_1(nullptr) is false");
    check(!env_flag_is_1(""), "env_flag_is_1(\"\") is false");
    check(!env_flag_is_1("0"), "env_flag_is_1(\"0\") is false");
    check(!env_flag_is_1("false"), "env_flag_is_1(\"false\") is false");
    check(!env_flag_is_1("2"), "env_flag_is_1(\"2\") is false");
    check(env_flag_is_1("1"), "env_flag_is_1(\"1\") is true");

    check(!env_flag_is_exact_1(nullptr), "env_flag_is_exact_1(nullptr) is false");
    check(!env_flag_is_exact_1(""), "env_flag_is_exact_1(\"\") is false");
    check(!env_flag_is_exact_1("0"), "env_flag_is_exact_1(\"0\") is false");
    check(!env_flag_is_exact_1("10"), "env_flag_is_exact_1(\"10\") is false");
    check(!env_flag_is_exact_1("2"), "env_flag_is_exact_1(\"2\") is false");
    check(env_flag_is_exact_1("1"), "env_flag_is_exact_1(\"1\") is true");

    check(!env_flag_is_1_or_2(nullptr), "env_flag_is_1_or_2(nullptr) is false");
    check(!env_flag_is_1_or_2(""), "env_flag_is_1_or_2(\"\") is false");
    check(!env_flag_is_1_or_2("0"), "env_flag_is_1_or_2(\"0\") is false");
    check(!env_flag_is_1_or_2("3"), "env_flag_is_1_or_2(\"3\") is false");
    check(env_flag_is_1_or_2("1"), "env_flag_is_1_or_2(\"1\") is true");
    check(env_flag_is_1_or_2("2"), "env_flag_is_1_or_2(\"2\") is true");

    std::printf("env_flag_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
