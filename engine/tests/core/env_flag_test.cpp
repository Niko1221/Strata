// env_flag_test (include/strata/core/env_flag.hpp): verifies that explicit "=0"
// values parse as OFF rather than ON (fixing the presence-vs-value polarity
// conflicts across STRATA_DRAFT_TIMING, STRATA_Q8_SM60, STRATA_PARK_ASYNC,
// STRATA_CKPT_ASYNC, STRATA_METAL_F16, STRATA_DF2_TIMING, and STRATA_INK_PROF).
// Header-only, no GPU.
#include <cstdio>

#include "strata/core/env_flag.hpp"
#include "strata/program/cuda_stack.hpp"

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

    unsigned long long bytes = 0;
    using strata::program::parse_cuda_stack_bytes;
    check(parse_cuda_stack_bytes("0", bytes) && bytes == 0, "zero leaves the CUDA stack unchanged");
    check(parse_cuda_stack_bytes("256", bytes) && bytes == 256, "valid stack request");
    check(parse_cuda_stack_bytes("65537", bytes) && bytes == 65537, "valid requests still reach the clamp");
    check(!parse_cuda_stack_bytes("-1", bytes), "negative stack request must not request the maximum");
    check(!parse_cuda_stack_bytes(" -5", bytes), "space-prefixed negative stack request");
    check(!parse_cuda_stack_bytes("18446744073709551616", bytes), "stack request overflows uint64");
    check(!parse_cuda_stack_bytes("256B", bytes), "invalid stack suffix");
    check(!parse_cuda_stack_bytes("", bytes), "empty stack request");

    std::printf("env_flag_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
