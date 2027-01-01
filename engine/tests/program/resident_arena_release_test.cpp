// tests/program/resident_arena_release_test.cpp - B12 host expert-arena release guard tests (header-only, CPU).
#include "strata/program/resident_arena_release.hpp"

#include <cstdio>

namespace ra = strata::program::resident_arena;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

ra::ReleaseInput base_full_resident() {
    ra::ReleaseInput in;
    in.src_is_arena = true;
    in.resident = 10240;
    in.total_experts = 10240;
    in.any_loan = false;
    return in;
}
}  // namespace

int main() {
    std::printf("resident_arena_release_test\n");

    check(!ra::keep_requested(nullptr) && !ra::keep_requested("") && !ra::keep_requested("0"),
          "unset, empty, or 0 does not opt out of B12 release");
    check(ra::keep_requested("1") && ra::keep_requested("true"),
          "non-zero STRATA_KEEP_RESIDENT_ARENA keeps the pinned host arena");

    // Full residency without prefill slot borrowing releases the redundant arena
    check(ra::should_release(base_full_resident()),
          "100% GPU-resident with no prefill loan releases host arena");

    // Prefill slot borrowing (any_loan) keeps the pinned host arena
    {
        auto in = base_full_resident();
        in.any_loan = true;
        check(!ra::should_release(in),
              "100% GPU-resident with prefill slot loan keeps pinned host arena");
    }

    // Explicit opt-out keeps the arena even with no loan
    {
        auto in = base_full_resident();
        in.keep_env = "1";
        check(!ra::should_release(in),
              "STRATA_KEEP_RESIDENT_ARENA=1 keeps arena even without a loan");
    }

    // Partial residency or zero total never releases
    {
        auto in = base_full_resident();
        in.resident = 10239;
        check(!ra::should_release(in), "partial GPU residency keeps host arena");
        in.resident = 0;
        in.total_experts = 0;
        check(!ra::should_release(in), "zero total experts keeps host arena");
    }

    // Non-arena source or active shared/peer/remote/lookahead guards keep arena
    {
        auto in = base_full_resident();
        in.src_is_arena = false;
        check(!ra::should_release(in), "non-arena expert source skips B12");
    }
    {
        auto in = base_full_resident();
        in.shared_arena = true;
        check(!ra::should_release(in), "shared expert arena skips B12");
    }
    {
        auto in = base_full_resident();
        in.peer_active = true;
        check(!ra::should_release(in), "peer device skips B12");
    }
    {
        auto in = base_full_resident();
        in.remote_count = 1;
        check(!ra::should_release(in), "remote expert helpers skip B12");
    }
    {
        auto in = base_full_resident();
        in.fs_ahead = true;
        check(!ra::should_release(in), "Foresight lookahead skips B12");
    }
    {
        auto in = base_full_resident();
        in.la_stats = true;
        check(!ra::should_release(in), "lookahead stats skips B12");
    }

    std::printf(g_fail == 0 ? "resident_arena_release_test: all passed\n"
                            : "resident_arena_release_test: %d FAILED\n",
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
