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
    // Lever 4: calibrated R9700 VRAM admission + shared KV auto-sizing
    {
        using strata::program::r9700_batch_admission_slots;
        using strata::program::r9700_shared_kv_auto_cells;
        const uint64_t GiB = 1ULL << 30;
        const uint64_t MiB = 1ULL << 20;
        // 32 GB R9700 at 8x64K private slim slots (~740 MiB/slot), 16.5 GiB experts, 1.64 GiB pf_own, 28.4 GiB free:
        check(r9700_batch_admission_slots(28400 * MiB, 16900 * MiB, 1642 * MiB, 512 * MiB,
                                          740 * MiB, true, 8) == 8,
              "R9700 admission: 8x64K private slim slots + DF2 fit with 100% GPU experts");
        // Tight VRAM still preserves 100% experts by capping slots >= 2:
        check(r9700_batch_admission_slots(22000 * MiB, 16900 * MiB, 1642 * MiB, 512 * MiB,
                                          1500 * MiB, true, 8) == 2,
              "R9700 admission: tight private 128K caps slots cleanly to preserve experts");
        // Shared KV auto-sizing on 32 GB R9700 at 8x128K int8 (10,560 B/cell):
        const int64_t auto_cells = r9700_shared_kv_auto_cells(
            29000 * MiB, 16900 * MiB, 1642 * MiB, 512 * MiB, 1100 * MiB, 10560, 131072, 8);
        check(auto_cells >= 524288 && auto_cells <= 9 * 131072 && (auto_cells % 4096) == 0,
              "R9700 shared KV auto-size unlocks >= 512K all-VRAM int8 cells at 8x128K with owned-prefill headroom");
        check(r9700_shared_kv_auto_cells(18 * GiB, 16900 * MiB, 1642 * MiB, 512 * MiB,
                                         1100 * MiB, 10560, 131072, 8) == 131072,
              "R9700 shared KV auto-size floors cleanly at max_context");
    }
    std::printf(g_fail == 0 ? "slot_slim_test: all passed\n" : "slot_slim_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
