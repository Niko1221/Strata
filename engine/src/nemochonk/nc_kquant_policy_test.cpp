#include "nc_kquant_policy.hpp"

#include <cstdio>

using strata::nemochonk::nc_gfx90a_q4k_r3_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q5k_r1_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q5k_r2_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q5k_r3_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q6k_r1_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q8_r1_wpb6_policy;
using strata::nemochonk::nc_gfx90a_cuda_graph_default_policy;
using strata::nemochonk::nc_gfx90a_wide_rmsnorm_b1024_policy;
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

    ok &= check(nc_gfx90a_q5k_r3_wpb2_policy("gfx90a", 1, 262144, 3072),
                "Q5_K measured 3072x262144 shape selects R3/WPB2");
    ok &= check(nc_gfx90a_q5k_r2_wpb2_policy("gfx90a:sramecc+:xnack-", 1, 4608, 3072),
                "Q5_K measured 3072x4608 shape selects R2/WPB2 with feature suffixes");
    ok &= check(nc_gfx90a_q5k_r1_wpb2_policy("gfx90a", 1, 3072, 4096),
                "Q5_K measured 4096x3072 shape selects R1/WPB2");
    ok &= check(!nc_gfx90a_q5k_r3_wpb2_policy("gfx90a", 2, 262144, 3072),
                "Q5_K policy is decode M=1 only");
    ok &= check(!nc_gfx90a_q5k_r3_wpb2_policy("gfx90a", 1, 3072, 3072),
                "optional Q5_K 3072x3072 shape retains the baseline");
    ok &= check(!nc_gfx90a_q5k_r2_wpb2_policy("gfx942", 1, 4608, 3072),
                "Q5_K other architectures retain the baseline");
    ok &= check(!nc_gfx90a_q5k_r1_wpb2_policy("gfx90a:xnack", 1, 3072, 4096),
                "Q5_K malformed architecture suffix fails closed");

    ok &= check(nc_gfx90a_q4k_r3_wpb2_policy("gfx90a", 1, 9216, 3072),
                "Q4_K measured 3072x9216 shape selects R3/WPB2");
    ok &= check(nc_gfx90a_q4k_r3_wpb2_policy("gfx90a:sramecc+:xnack-", 1, 12288, 3072),
                "Q4_K measured 3072x12288 shape selects R3/WPB2 with feature suffixes");
    ok &= check(!nc_gfx90a_q4k_r3_wpb2_policy("gfx90a", 2, 9216, 3072),
                "Q4_K policy is decode M=1 only");
    ok &= check(!nc_gfx90a_q4k_r3_wpb2_policy("gfx90a", 1, 262144, 3072),
                "Q4_K embedding shape retains the baseline");
    ok &= check(!nc_gfx90a_q4k_r3_wpb2_policy(nullptr, 1, 9216, 3072),
                "Q4_K null architecture fails closed");

    ok &= check(nc_gfx90a_q8_r1_wpb6_policy("gfx90a:sramecc+:xnack-", 1, 3072, 768),
                "Q8_0 measured M=1 768x3072 shape selects R1/WPB6");
    ok &= check(!nc_gfx90a_q8_r1_wpb6_policy("gfx90a", 2, 3072, 768),
                "Q8_0 unmeasured M=2 retains the baseline");
    ok &= check(!nc_gfx90a_q8_r1_wpb6_policy("gfx90a", 1, 256, 3072),
                "optional Q8_0 3072x256 shape retains the baseline");
    ok &= check(!nc_gfx90a_q8_r1_wpb6_policy("gfx1100", 1, 3072, 768),
                "Q8_0 other architectures retain the baseline");

    ok &= check(nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a:sramecc+:xnack-", 1, 3072, 3, true, true),
                "gfx90a measured H=3072 prebaked fused-Q8 decode selects 1024 threads");
    ok &= check(nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 2, 3072, 3, true, true),
                "measured T=2 fused-Q8 mode selects 1024 threads");
    ok &= check(nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 6, 3072, 3, true, true),
                "measured T=6 fused-Q8 mode selects 1024 threads");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 1, 5632, 3, true, true),
                "unpromoted hidden sizes retain the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 1, 3072, 3, false, true),
                "raw-factor path retains the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 1, 3072, 3, true, false),
                "non-fused path retains the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx942", 1, 3072, 3, true, true),
                "other architectures retain the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy(nullptr, 1, 3072, 3, true, true),
                "unknown architecture fails closed");

    ok &= check(nc_gfx90a_cuda_graph_default_policy("gfx90a:sramecc+:xnack-"),
                "gfx90a defaults decode segment graphs on");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy("gfx942"),
                "other architectures retain the existing graph default");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(nullptr),
                "unknown architecture retains the existing graph default");

    std::printf("gfx90a K-quant GEMV policy: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
