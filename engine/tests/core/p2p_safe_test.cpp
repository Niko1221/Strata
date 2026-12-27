// tests/core/p2p_safe_test.cpp - Unit tests for Linux strict-IOMMU detection in p2p_safe.hpp.
#define STRATA_P2P_SAFE_NO_GPU 1
#include "strata/core/p2p_safe.hpp"

#include <cstdio>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_linux_iommu_strict_classification() {
    using strata::core::detail::linux_iommu_is_strict;
    using strata::core::detail::cmdline_has_iommu_pt;

    // No IOMMU group -> IOMMU off -> P2P safe
    CHECK(!linux_iommu_is_strict(false, false, "", ""));
    CHECK(!linux_iommu_is_strict(false, true, "DMA\n", ""));

    // IOMMU identity (iommu=pt) -> P2P safe
    CHECK(!linux_iommu_is_strict(true, true, "identity\n", ""));
    CHECK(!linux_iommu_is_strict(true, true, "  IDENTITY \n", ""));

    // Strict IOMMU translation (DMA / DMA-FQ) -> P2P unsafe
    CHECK(linux_iommu_is_strict(true, true, "DMA\n", "intel_iommu=on iommu=pt"));
    CHECK(linux_iommu_is_strict(true, true, "DMA-FQ\n", ""));

    // Missing type file -> fall back to /proc/cmdline
    CHECK(!linux_iommu_is_strict(true, false, "", "BOOT_IMAGE=/vmlinuz intel_iommu=on iommu=pt quiet"));
    CHECK(!linux_iommu_is_strict(true, false, "", "amd_iommu=on iommu.passthrough=1"));
    CHECK(linux_iommu_is_strict(true, false, "", "BOOT_IMAGE=/vmlinuz intel_iommu=on quiet"));
    CHECK(linux_iommu_is_strict(true, false, "", "BOOT_IMAGE=/vmlinuz not_iommu=pt quiet"));

    CHECK(cmdline_has_iommu_pt("root=/dev/sda1 iommu=pt"));
    CHECK(cmdline_has_iommu_pt("iommu.passthrough=1"));
    CHECK(!cmdline_has_iommu_pt("iommu=force iommu=strict"));
}

}  // namespace

int main() {
    test_linux_iommu_strict_classification();
    if (g_fail) {
        std::fprintf(stderr, "p2p_safe_test: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::fprintf(stderr, "p2p_safe_test: %d passed\n", g_pass);
    return 0;
}
