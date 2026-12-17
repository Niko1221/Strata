// SPDX-License-Identifier: MIT
// Pure policy test for hip_vmm_enabled_for_arch (vmm.hpp): Linux gfx103x off by default (#7884), STRATA_HIP_VMM=1 opts in.
#include "strata/core/vmm.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::core::hip_vmm_enabled_for_arch;

    // Linux gfx103x: off when env is unset or empty
    for (const char* arch : {"gfx1030", "gfx1031", "gfx1031:xnack-", "gfx1032", "gfx1035", "gfx1036"}) {
        CHECK(!hip_vmm_enabled_for_arch(arch, true, nullptr));
        CHECK(!hip_vmm_enabled_for_arch(arch, true, ""));
        CHECK(!hip_vmm_enabled_for_arch(arch, true, "0"));
        CHECK(hip_vmm_enabled_for_arch(arch, true, "1"));   // explicit opt-in overrides guard
    }

    // Non-Linux (e.g. Windows) gfx103x: unchanged (on unless STRATA_HIP_VMM=0)
    CHECK(hip_vmm_enabled_for_arch("gfx1031", false, nullptr));
    CHECK(!hip_vmm_enabled_for_arch("gfx1031", false, "0"));

    // Other AMD architectures on Linux: unchanged (on unless STRATA_HIP_VMM=0)
    for (const char* arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1201", "gfx90a", "", (const char*) nullptr}) {
        CHECK(hip_vmm_enabled_for_arch(arch, true, nullptr));
        CHECK(!hip_vmm_enabled_for_arch(arch, true, "0"));
        CHECK(hip_vmm_enabled_for_arch(arch, true, "1"));
    }

    std::printf("vmm_policy_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
