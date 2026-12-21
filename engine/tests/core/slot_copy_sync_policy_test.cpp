// slot_copy_sync_policy_test (include/strata/core/slot_copy_sync_policy.hpp): host-only, no GPU.
#include <cstdio>

#include "strata/core/slot_copy_sync_policy.hpp"

using namespace strata::core;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // Opt-in, default OFF: unset, empty, and leading '0' stay disabled.
    CHECK(!slot_copy_stream_sync_enabled(nullptr));
    CHECK(!slot_copy_stream_sync_enabled(""));
    CHECK(!slot_copy_stream_sync_enabled("0"));
    CHECK(!slot_copy_stream_sync_enabled("01"));
    CHECK(slot_copy_stream_sync_enabled("1"));
    CHECK(slot_copy_stream_sync_enabled("true"));

    const SlotCopySyncInputs ok{
        /*flag_on=*/true,
        /*metal=*/false,
        /*single_stage=*/true,
        /*shared_kv_same_arena=*/true,
        /*gdn_defer_any=*/false,
        /*use_mtp=*/false,
        /*slot_kv_elastic=*/false,
    };
    CHECK(slot_copy_targeted_sync_allowed(ok));

    // Each disqualifying condition independently falls back to device sync.
    { auto x = ok; x.flag_on = false; CHECK(!slot_copy_targeted_sync_allowed(x)); }
    { auto x = ok; x.metal = true; CHECK(!slot_copy_targeted_sync_allowed(x)); }
    { auto x = ok; x.single_stage = false; CHECK(!slot_copy_targeted_sync_allowed(x)); }
    { auto x = ok; x.shared_kv_same_arena = false; CHECK(!slot_copy_targeted_sync_allowed(x)); }
    { auto x = ok; x.gdn_defer_any = true; CHECK(!slot_copy_targeted_sync_allowed(x)); }
    { auto x = ok; x.use_mtp = true; CHECK(!slot_copy_targeted_sync_allowed(x)); }
    { auto x = ok; x.slot_kv_elastic = true; CHECK(!slot_copy_targeted_sync_allowed(x)); }

    // Default-constructed inputs stay OFF.
    CHECK(!slot_copy_targeted_sync_allowed(SlotCopySyncInputs{}));

    if (failed) return 1;
    std::printf("slot_copy_sync_policy_test OK\n");
    return 0;
}
