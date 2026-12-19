// Host unit test of the --batch per-chat drafter VRAM rule (strata/core/slot_drafter_fit.hpp): never fewer slots.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "strata/core/slot_drafter_fit.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

using strata::core::slot_drafter_fit;

int main() {
    constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
    // A small card (8 GB): --mtp --batch 2 at 128K. Free before the expert cache ~3.5 GiB; a slot session ~1.2 GiB, a per-chat
    // MTP drafter ~0.5 GiB; kept free: solo drafter 1088 MiB + prompt path 256 MiB + reserve 700 MiB + minimal cache 384 MiB.
    const uint64_t free_b = 3584 * MiB, slot_b = 1229 * MiB, draft_b = 512 * MiB;
    const uint64_t keep = (1088 + 256 + 700 + 384) * MiB;

    // --mtp --batch 2 --batch-mtp: the per-chat drafters do not fit -> both slots stay, the drafters are dropped
    auto r = slot_drafter_fit(2, slot_b, draft_b, free_b, keep, true);
    assert(r.slots == 2);
    assert(r.drop_slot_drafters);

    // --mtp --batch 2 (no per-chat drafters): the rule says nothing, both slots stay (the 0.2.33 path drops the solo layer)
    r = slot_drafter_fit(2, slot_b, draft_b, free_b, keep, false);
    assert(r.slots == 2);
    assert(!r.drop_slot_drafters);

    // a big card: per-chat drafters fit -> kept
    r = slot_drafter_fit(8, slot_b, draft_b, 30 * GiB, keep, true);
    assert(r.slots == 8 && !r.drop_slot_drafters);

    // nothing free at all: still every slot (the engine's own checks decide what runs); drafters dropped
    r = slot_drafter_fit(64, slot_b, draft_b, 0, keep, true);
    assert(r.slots == 64 && r.drop_slot_drafters);

    // one slot or no drafter bytes: nothing to decide
    assert(!slot_drafter_fit(1, slot_b, draft_b, 0, keep, true).drop_slot_drafters);
    assert(!slot_drafter_fit(4, slot_b, 0, 0, keep, true).drop_slot_drafters);

    std::printf("slot_drafter_fit_test: all checks passed\n");
    return 0;
}
