// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/rtx30_firstuse_test.cpp - CPU-only unit test for rtx30_firstuse.hpp (PR 2).
#include "strata/core/rtx30_firstuse.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace strata::core;

    // Default OFF: zero behavior change when STRATA_RTX30_Q4 and _EXACT are unset or 0.
    check(!rtx30_want_lazy_modules_from(true, nullptr, nullptr, nullptr, nullptr), "unset stays off");
    check(!rtx30_want_lazy_modules_from(true, "0", nullptr, nullptr, nullptr), "q4=0 stays off");
    check(!rtx30_want_lazy_modules_from(true, "0", "1", nullptr, nullptr), "q4=0 overrides exact=1");

    // Non-CUDA runtime (HIP / SYCL / Metal / CPU) never activates.
    check(!rtx30_want_lazy_modules_from(false, "1", nullptr, nullptr, nullptr), "non-cuda stays off");
    check(!rtx30_want_lazy_modules_from(false, "1", "1", nullptr, nullptr), "non-cuda exact stays off");

    // Explicit CUDA_MODULE_LOADING always wins over STRATA_RTX30_Q4.
    check(!rtx30_want_lazy_modules_from(true, "1", nullptr, nullptr, "EAGER"), "explicit EAGER wins");
    check(!rtx30_want_lazy_modules_from(true, "1", "1", nullptr, "LAZY"), "explicit LAZY untouched");

    // Sub-switch STRATA_RTX30_LAZY_MODULES=0 disables it cleanly.
    check(!rtx30_want_lazy_modules_from(true, "1", nullptr, "0", nullptr), "sub-switch 0 disables");
    check(!rtx30_want_lazy_modules_from(true, "1", "1", "false", nullptr), "sub-switch false disables");

    // Enabled in both fast (STRATA_RTX30_Q4=1) and exact (STRATA_RTX30_Q4_EXACT=1) modes.
    check(rtx30_want_lazy_modules_from(true, "1", nullptr, nullptr, nullptr), "fast mode enables LAZY");
    check(rtx30_want_lazy_modules_from(true, "1", "1", nullptr, nullptr), "exact mode enables LAZY");
    check(rtx30_want_lazy_modules_from(true, nullptr, "1", nullptr, nullptr), "exact alone enables LAZY");

    // Lazy module headroom math.
    check(rtx30_lazy_headroom_mib_from(false, true, nullptr) == 0, "inactive card gets 0 headroom");
    check(rtx30_lazy_headroom_mib_from(true, false, nullptr) == 0, "non-lazy gets 0 headroom");
    check(rtx30_lazy_headroom_mib_from(true, true, nullptr) == kRtx30LazyHeadroomDefaultMib, "default 48 MiB headroom");
    check(rtx30_lazy_headroom_mib_from(true, true, "64") == 64, "env override 64 MiB");
    check(rtx30_lazy_headroom_mib_from(true, true, "0") == 0, "env override 0 MiB");
    check(rtx30_lazy_headroom_mib_from(true, true, "-10") == 0, "negative clamped to 0");

    // CPU-only build: runtime helpers refuse cleanly and return false / 0.
    check(!rtx30_apply_lazy_module_loading(), "cpu build apply_lazy returns false");
    check(rtx30_lazy_module_headroom_mib(0, true) == 0, "cpu build headroom returns 0");
    check(!rtx30_sync_gemm_warmup_on(0), "cpu build sync_warmup returns false");

    if (g_fail != 0) {
        std::fprintf(stderr, "rtx30_firstuse_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("rtx30_firstuse_test: ok\n");
    return 0;
}
