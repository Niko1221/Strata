// SPDX-License-Identifier: MIT
// Pure policy test for hip_vmm_enabled (vmm.hpp): Windows HIP and Linux gfx103x off by default, STRATA_HIP_VMM=1 opts in.
#include "strata/core/vmm.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::core::hip_vmm_enabled;
    using strata::core::hip_vmm_enabled_for_arch;

    // Linux gfx103x: off when env is unset or empty
    for (const char* arch : {"gfx1030", "gfx1031", "gfx1031:xnack-", "gfx1032", "gfx1035", "gfx1036"}) {
        CHECK(!hip_vmm_enabled(arch, true, false, nullptr));
        CHECK(!hip_vmm_enabled(arch, true, false, ""));
        CHECK(!hip_vmm_enabled(arch, true, false, "0"));
        CHECK(hip_vmm_enabled(arch, true, false, "1"));   // explicit opt-in overrides guard
        CHECK(!hip_vmm_enabled_for_arch(arch, true, nullptr));
    }

    // Windows HIP (any arch): off by default unless STRATA_HIP_VMM=1
    for (const char* arch : {"gfx1031", "gfx1100", "gfx1201", "", (const char*) nullptr}) {
        CHECK(!hip_vmm_enabled(arch, false, true, nullptr));
        CHECK(!hip_vmm_enabled(arch, false, true, ""));
        CHECK(!hip_vmm_enabled(arch, false, true, "0"));
        CHECK(hip_vmm_enabled(arch, false, true, "1"));
    }

    // Other AMD architectures on Linux: unchanged (on unless STRATA_HIP_VMM=0)
    for (const char* arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1201", "gfx90a", "", (const char*) nullptr}) {
        CHECK(hip_vmm_enabled(arch, true, false, nullptr));
        CHECK(!hip_vmm_enabled(arch, true, false, "0"));
        CHECK(hip_vmm_enabled(arch, true, false, "1"));
    }

    // #7884 / #10938: Linux HIP keeps grown K/V chunks mapped instead of remapping back into xcache
    using strata::core::hip_kv_trim_keep_mapped;
    CHECK(hip_kv_trim_keep_mapped(true, false, nullptr));
    CHECK(hip_kv_trim_keep_mapped(true, false, ""));
    CHECK(hip_kv_trim_keep_mapped(true, false, "1"));
    CHECK(!hip_kv_trim_keep_mapped(true, false, "0"));     // explicit opt-out restores hand-back
    CHECK(!hip_kv_trim_keep_mapped(true, true, nullptr));  // Windows HIP unchanged
    CHECK(!hip_kv_trim_keep_mapped(false, false, nullptr));// CUDA unchanged

    std::printf("vmm_policy_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
