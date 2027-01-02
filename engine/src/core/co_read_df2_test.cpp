// src/core/co_read_df2_test.cpp - STRATA_COALESCE_COLD_DF2 opt-in DFlash2-safe co_run split planning (CPU).
#include "strata/core/co_read.hpp"

#include <cstdio>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("co_read_df2_test\n");

    // Opt-in flag parsing (default OFF so default path stays byte-identical).
    check(!coalesce_cold_df2_enabled(nullptr), "unset: default OFF");
    check(!coalesce_cold_df2_enabled(""), "empty: OFF");
    check(!coalesce_cold_df2_enabled("0"), "0: OFF");
    check(coalesce_cold_df2_enabled("1"), "1: ON");

    // Disabled -> never splits even on long cold prompt with DFlash2 taps.
    {
        const auto p = co_read_df2_plan(false, true, false, false, true, 8192, 0, 8192);
        check(!p.split && p.multi_n == 8192 && p.tail_pos == 8192 && p.tail_n == 0,
              "disabled: full range unsplit, 0 tail");
    }

    // Enabled + cold 8192-token prompt [0, 8192): splits at n - 2047 = 6145 -> multi=6145, tail=[6145, 8192) (2047).
    {
        const auto p = co_read_df2_plan(true, true, false, false, true, 8192, 0, 8192);
        check(p.split && p.df2_tail_first == 6145 && p.multi_n == 6145 && p.tail_pos == 6145 && p.tail_n == 2047,
              "cold 8192 prompt [0,8192): splits cleanly into 6145 multi + 2047 DF2 tail");
    }

    // Piece strictly before tap window [0, 4096) of 8192-token prompt -> entire piece runs in multi with 0 tail.
    {
        const auto p = co_read_df2_plan(true, true, false, false, true, 8192, 0, 4096);
        check(p.split && p.df2_tail_first == 6145 && p.multi_n == 4096 && p.tail_pos == 4096 && p.tail_n == 0,
              "pre-tail chunk [0,4096) of 8192: entire chunk runs in multi, 0 tail");
    }

    // Piece starting inside tap window [6145, 8192) -> no split (taps required for entire range).
    {
        const auto p = co_read_df2_plan(true, true, false, false, true, 8192, 6145, 8192);
        check(!p.split && p.multi_n == 2047 && p.tail_pos == 8192 && p.tail_n == 0,
              "chunk starting at df2_tail_first (6145): no split");
    }

    // Short prompt (<= 2047 tokens): df2_tail_first == 0 -> no split.
    {
        const auto p = co_read_df2_plan(true, true, false, false, true, 2047, 0, 2047);
        check(!p.split && p.df2_tail_first == 0 && p.multi_n == 2047 && p.tail_n == 0,
              "short prompt (2047 tokens): df2_tail_first=0, no split");
    }

    // Boundary 2048-token prompt: 1 token pre-tail + 2047 token DF2 tail.
    {
        const auto p = co_read_df2_plan(true, true, false, false, true, 2048, 0, 2048);
        check(p.split && p.df2_tail_first == 1 && p.multi_n == 1 && p.tail_pos == 1 && p.tail_n == 2047,
              "2048-token prompt: 1-token multi prefix + 2047-token DF2 tail");
    }

    // Guard conditions: non-DF2, multi-GPU, sparse KV, or empty tap_layers -> no split.
    check(!co_read_df2_plan(true, false, false, false, true, 8192, 0, 8192).split, "use_df2=false: no split");
    check(!co_read_df2_plan(true, true, true, false, true, 8192, 0, 8192).split, "multi_gpu=true: no split");
    check(!co_read_df2_plan(true, true, false, true, true, 8192, 0, 8192).split, "sparse_kv=true: no split");
    check(!co_read_df2_plan(true, true, false, false, false, 8192, 0, 8192).split, "empty tap_layers: no split");

    std::printf(g_fail == 0 ? "co_read_df2_test: all passed\n" : "co_read_df2_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
