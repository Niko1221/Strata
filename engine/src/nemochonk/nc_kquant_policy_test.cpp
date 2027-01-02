#include "nc_kquant_policy.hpp"

#include <cstdio>

using strata::nemochonk::nc_gfx90a_q6k_r1_wpb2_policy;
using strata::nemochonk::nc_is_gfx90a_arch;

namespace {

bool check(bool condition, const char* message) {
    if (!condition) std::printf("[FAIL] %s\n", message);
    return condition;
}

}  // namespace

int main() {
    bool ok = true;

    ok &= check(nc_is_gfx90a_arch("gfx90a"), "plain gfx90a is recognized");
    ok &= check(nc_is_gfx90a_arch("gfx90a:sramecc+:xnack-"), "valid feature suffixes are recognized");
    ok &= check(!nc_is_gfx90a_arch(nullptr), "null architecture fails closed");
    ok &= check(!nc_is_gfx90a_arch(""), "empty architecture fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90"), "truncated architecture fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90aextra"), "architecture prefix is not accepted");
    ok &= check(!nc_is_gfx90a_arch("gfx90a:"), "empty feature suffix fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90a:xnack"), "feature without state fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90a::xnack-"), "empty feature component fails closed");

    ok &= check(nc_gfx90a_q6k_r1_wpb2_policy("gfx90a", 1, 1536, 3072),
                "measured 3072x1536 shape is selected");
    ok &= check(nc_gfx90a_q6k_r1_wpb2_policy("gfx90a:sramecc+:xnack-", 1, 3072, 1536),
                "measured 1536x3072 shape is selected with feature suffixes");
    ok &= check(!nc_gfx90a_q6k_r1_wpb2_policy("gfx90a", 2, 1536, 3072),
                "prefill M=2 retains the baseline");
    ok &= check(!nc_gfx90a_q6k_r1_wpb2_policy("gfx90a", 1, 512, 3072),
                "unmeasured Q6_K shape retains the baseline");
    ok &= check(!nc_gfx90a_q6k_r1_wpb2_policy("gfx942", 1, 1536, 3072),
                "other architectures retain the baseline");

    std::printf("gfx90a Q6_K GEMV policy: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
