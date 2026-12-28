#include "strata/prefill/hc_pad_policy.hpp"

#include <cstdio>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_failed;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        }                                                                                \
    } while (0)

int main() {
    using strata::prefill::hc_pad_active;

    // Default BF16 path on >= 64 tokens activates padded HC down/inject kernels.
    CHECK(hc_pad_active(true, 64, 64, false, false, false));
    CHECK(hc_pad_active(true, 512, 64, false, false, false));
    CHECK(!hc_pad_active(true, 63, 64, false, false, false));
    CHECK(!hc_pad_active(true, 64, 128, false, false, false));
    CHECK(!hc_pad_active(false, 512, 64, false, false, false));
    CHECK(!hc_pad_active(true, 512, 64, true, false, false));
    CHECK(!hc_pad_active(true, 512, 64, false, true, false));

    // #11196: STRATA_HIP_PROMPT_F16=1 (f16_io == true) writes FP16 into xn16, so BF16-only
    // kernel_hcdown / kernel_hcd_exact must never be selected for any chunk size.
    CHECK(!hc_pad_active(true, 64, 64, false, false, true));
    CHECK(!hc_pad_active(true, 133, 64, false, false, true));
    CHECK(!hc_pad_active(true, 6060, 64, false, false, true));

    std::printf("hc_pad_policy_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
