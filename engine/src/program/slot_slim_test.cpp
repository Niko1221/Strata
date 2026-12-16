// src/program/slot_slim_test.cpp - STRATA_SLOT_SLIM env parsing and RoPE sharing byte math (header-only, CPU).
#include "strata/program/slot_slim.hpp"

#include <cstdio>

using strata::program::slot_slim_enabled;
using strata::program::slot_slim_rope_bytes;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("slot_slim_test\n");
    check(!slot_slim_enabled(nullptr) && !slot_slim_enabled("") && !slot_slim_enabled("0"),
          "unset, empty or 0 keeps legacy full batch slots");
    check(slot_slim_enabled("1") && slot_slim_enabled("true"),
          "non-zero enables slim batch slots");
    check(slot_slim_rope_bytes(8192, 64) == (2ull << 20), "8K context n_rot=64 RoPE table is 2 MiB");
    check(slot_slim_rope_bytes(32768, 64) == (8ull << 20), "32K context n_rot=64 RoPE table is 8 MiB");
    check(slot_slim_rope_bytes(65536, 64) == (16ull << 20), "64K context n_rot=64 RoPE table is 16 MiB");
    check(slot_slim_rope_bytes(131072, 64) == (32ull << 20), "128K context n_rot=64 RoPE table is 32 MiB");
    check(slot_slim_rope_bytes(262144, 64) == (64ull << 20), "256K context n_rot=64 RoPE table is 64 MiB");
    check(slot_slim_rope_bytes(0, 64) == 0 && slot_slim_rope_bytes(8192, 0) == 0,
          "non-positive dimensions yield 0");
    std::printf(g_fail == 0 ? "slot_slim_test: all passed\n" : "slot_slim_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
