// src/core/uma_cache_test.cpp - the RAM reserve of an integrated GPU's auto expert cache (no GPU needed).
#include "strata/core/uma_cache.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;
    // the larger of 8 GiB and 8% of the RAM
    CHECK(uma_desktop_reserve_bytes(32 * GiB, nullptr) == 8 * GiB);
    CHECK(uma_desktop_reserve_bytes(64 * GiB, nullptr) == 8 * GiB);          // 8% = 5.1 GiB
    CHECK(uma_desktop_reserve_bytes(128 * GiB, nullptr) > 10 * GiB);         // 8% = 10.2 GiB
    CHECK(uma_desktop_reserve_bytes(128 * GiB, nullptr) < 11 * GiB);
    CHECK(uma_desktop_reserve_bytes(0, nullptr) == 8 * GiB);                 // RAM unknown: the floor
    // the person's own figure, 0 included
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "0") == 0);
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "4") == 4 * GiB);
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "2.5") == 2 * GiB + GiB / 2);
    CHECK(uma_desktop_reserve_bytes(128 * GiB, "") > 10 * GiB);              // empty: not set
    CHECK(uma_desktop_reserve_bytes(64 * GiB, "x") == 8 * GiB);              // not a number: ignored
    CHECK(uma_desktop_reserve_bytes(64 * GiB, "-3") == 8 * GiB);
    // the room
    CHECK(uma_cache_room_bytes(100 * GiB, 10 * GiB) == 90 * GiB);
    CHECK(uma_cache_room_bytes(10 * GiB, 10 * GiB) == 0);
    CHECK(uma_cache_room_bytes(5 * GiB, 10 * GiB) == 0);
    CHECK(uma_cache_room_bytes(5 * GiB, 0) == 5 * GiB);
    // G16: the Windows HIP floor of the auto cache's reserve is for a discrete card of 15 GiB or more only
    CHECK(wddm_auto_reserve_mib(false, 20 * GiB, 700) == 2560);              // a 20 GB discrete card (#1376): the floor
    CHECK(wddm_auto_reserve_mib(false, 15 * GiB, 700) == 2560);              // 15 GiB: the floor (#1709)
    CHECK(wddm_auto_reserve_mib(false, 16 * GiB - 1, 700) == 2560);          // a 16 GB card reports just under 16
    CHECK(wddm_auto_reserve_mib(false, 8 * GiB, 700) == 700);                // a smaller card keeps its own sizing
    CHECK(wddm_auto_reserve_mib(false, 15 * GiB - 1, 700) == 700);
    CHECK(wddm_auto_reserve_mib(true, 94027ull << 20, 700) == 700);          // a Strix Halo (94,027 MiB pool): no floor
    CHECK(wddm_auto_reserve_mib(true, 20 * GiB, 700) == 700);                // integrated wins whatever the size
    CHECK(wddm_auto_reserve_mib(false, 20 * GiB, 3000) == 3000);             // a larger reserve is never lowered
    CHECK(wddm_auto_reserve_mib(true, 94027ull << 20, 3000) == 3000);
    // #8724: the late allocation an integrated GPU prices after its auto cache
    CHECK(uma_late_alloc_mib(nullptr) == kUmaLateAllocMib);
    CHECK(uma_late_alloc_mib("") == kUmaLateAllocMib);                       // empty: not set
    CHECK(uma_late_alloc_mib("0") == 0);
    CHECK(uma_late_alloc_mib("4096") == 4096);
    CHECK(uma_late_alloc_mib("x") == kUmaLateAllocMib);                      // not a number: ignored
    CHECK(uma_late_alloc_mib("-1") == kUmaLateAllocMib);
    CHECK(uma_late_alloc_mib("12k") == kUmaLateAllocMib);
    // #8724: the native-pack loop's cap.  An explicit --expert-cache N: its budget, within the room.
    CHECK(native_cache_cap_bytes(false, 10 * GiB, 25 * GiB, -1) == 10 * GiB);
    CHECK(native_cache_cap_bytes(false, 30 * GiB, 25 * GiB, -1) == 25 * GiB);
    CHECK(native_cache_cap_bytes(false, 10 * GiB, 25 * GiB, 5 * GiB) == 10 * GiB);   // the UMA bytes are for auto only
    // auto on a discrete card: the room
    CHECK(native_cache_cap_bytes(true, 10 * GiB, 25 * GiB, -1) == 25 * GiB);
    // auto on an integrated GPU (890M: 25 GiB of GTT free, the UMA sizing gave 15.6 GiB): the UMA bytes, never the whole pool
    CHECK(native_cache_cap_bytes(true, 17 * GiB, 25 * GiB, 15 * GiB) == 15 * GiB);
    CHECK(native_cache_cap_bytes(true, 17 * GiB, 12 * GiB, 15 * GiB) == 12 * GiB);   // less room than that: the room
    CHECK(native_cache_cap_bytes(true, 17 * GiB, 25 * GiB, 0) == 0);                 // the UMA sizing left nothing: no cache
    // #10935: integrated GPU UMA cap preserves all-resident mixed packs instead of losing the last slot to floor(avg_blob)
    {
        constexpr uint64_t MiB = 1ull << 20;
        // Mixed 40-layer pack (e.g. GSQ-RCO-IQ3_XXS): 10 layers at 1,180,160 B and 30 layers at 1,180,416 B.
        // Sum across 40 layers = 47,214,080 B -> floor(sum / 40) = 1,180,352 B, but 47,214,080 % 40 != 0 when sizes vary by 256 B.
        const int64_t n_layers = 40, n_expert = 256, total_experts = n_layers * n_expert;
        uint64_t layer_sum = 0;
        for (int64_t l = 0; l < n_layers; ++l) layer_sum += (l < 13) ? 1180160ull : 1180416ull;
        const int64_t floored_avg = (int64_t) (layer_sum / (uint64_t) n_layers);
        const uint64_t exact_all_bytes = layer_sum * (uint64_t) n_expert;
        // Old formula `slots * floored_avg` is strictly less than `exact_all_bytes`, dropping the 10,240th expert.
        CHECK((uint64_t) (total_experts * floored_avg) < exact_all_bytes);
        // With 20.53 GiB UMA room, 687 MiB reserve, 2560 MiB late alloc: actual UMA cap covers all 10,240 experts cleanly.
        const int64_t uma_free = (int64_t) (20 * GiB + 542 * MiB);
        const int64_t reserve_b = (int64_t) (687 * MiB);
        const int64_t late_b = (int64_t) (2560 * MiB);
        const int64_t uma_cap = uma_auto_cache_cap_bytes(total_experts, uma_free, reserve_b, late_b);
        CHECK(uma_cap == uma_free - reserve_b - late_b);
        CHECK(native_cache_cap_bytes(true, 15 * GiB, 40 * GiB, uma_cap) == (uint64_t) uma_cap);
        CHECK((uint64_t) uma_cap >= exact_all_bytes);
        // Tight partial UMA fit (#8724): still respects desktop + late reserves and never expands into GTT.
        const int64_t tight_free = (int64_t) (10 * GiB);
        const int64_t tight_cap = uma_auto_cache_cap_bytes(5000, tight_free, reserve_b, late_b);
        CHECK(tight_cap == tight_free - reserve_b - late_b);
        CHECK(native_cache_cap_bytes(true, 15 * GiB, 25 * GiB, tight_cap) == (uint64_t) tight_cap);
        // Zero slots granted: cap stays 0.
        CHECK(uma_auto_cache_cap_bytes(0, uma_free, reserve_b, late_b) == 0);
        // Reserves exceed free room: clamped to 0, never negative.
        CHECK(uma_auto_cache_cap_bytes(100, (int64_t) (1 * GiB), reserve_b, late_b) == 0);
    }
    // the pinned complement cap with batch slots (UD-Q4_K_XL, 131,072 tokens: 1.55 GiB of pinned K/V a session, the main one and each slot)
    {
        const uint64_t kv = GiB * 155 / 100;
        const uint64_t budget38 = 38 * GiB;
        auto capped = [&](int sessions) { const uint64_t c = uma_pinned_complement_cap_bytes(kv * (uint64_t) sessions); return c < budget38 ? c : budget38; };
        // the starts that worked keep their complement: 1 session (solo) 4.62 GiB, 3 (2 slots) 12.47, 4 (3 slots) 16.40
        CHECK(capped(1) > 4 * GiB + GiB * 62 / 100);
        CHECK(capped(3) >= 12 * GiB + GiB * 47 / 100);
        CHECK(capped(4) >= 16 * GiB + GiB * 40 / 100);
        // 4 slots (5 sessions): 22.75 - 7.75 = 15.0 GiB, the largest budget that started (job strix-20261112-1937-7dbd)
        CHECK(capped(5) >= 14 * GiB + GiB * 99 / 100 && capped(5) <= 15 * GiB + GiB / 100);
        CHECK(capped(5) < 18 * GiB);                                          // 18 failed
        // many slots: the K/V alone is over the level (15 sessions x 1.55 GiB = 23.25 > 22.75): the cap is 0 = no RAM copy, and the budget handed to the pin is 1 byte
        // (0 would mean "no limit"): a start with every expert outside the GPU cache read from the SSD, never an error, never a wrapped (negative) size
        CHECK(uma_pinned_complement_cap_bytes(30 * GiB) == 0);
        CHECK(uma_pinned_complement_cap_bytes(kv * 15) == 0);
        CHECK(uma_pinned_complement_budget_bytes(30 * GiB) == 1);
        CHECK(uma_pinned_complement_budget_bytes(kv * 15) == 1);
        CHECK(uma_pinned_complement_budget_bytes(~0ull) == 1);                // the largest input
        CHECK(uma_pinned_complement_cap_bytes(0) == GiB * 2275 / 100);        // no session at all: the whole level
        CHECK(uma_pinned_complement_cap_bytes(kv * 9) > 8 * GiB + GiB * 50 / 100);   // 8 slots + the main session (9 x 1.55 = 13.95): 8.8 GiB, still a copy
        CHECK(uma_pinned_complement_cap_bytes(kv * 14) > 0);                  // 14 sessions: 1.05 GiB left
        CHECK(uma_pinned_complement_budget_bytes(kv * 5) == uma_pinned_complement_cap_bytes(kv * 5));   // above zero the budget is the cap itself
    }
    // 96/32 BIOS split carve-out all-VRAM mode on Windows & Linux gfx1151 (A19 / #9719)
    CHECK(uma_carveout_all_vram_default(true, true, false, 31 * GiB, 104 * GiB, 20 * GiB));
    CHECK(uma_carveout_all_vram_default(true, true, false, 31 * GiB, 87 * GiB, 20 * GiB));      // #9719 Linux 96/32 exact report
    CHECK(!uma_carveout_all_vram_default(true, true, false, 63 * GiB, 63 * GiB, 20 * GiB));     // 64/64 split keeps host arena
    CHECK(!uma_carveout_all_vram_default(true, true, false, 40 * GiB, 87 * GiB, 20 * GiB));     // >= 40 GiB host keeps standard rule
    CHECK(!uma_carveout_all_vram_default(true, true, false, 31 * GiB, 50 * GiB, 20 * GiB));     // small GPU pool
    CHECK(!uma_carveout_all_vram_default(true, true, false, 31 * GiB, 64 * GiB, 52 * GiB));     // experts do not fit with 16 GiB headroom
    CHECK(!uma_carveout_all_vram_default(true, false, false, 31 * GiB, 104 * GiB, 20 * GiB));   // prefill borrows cache slots
    CHECK(!uma_carveout_all_vram_default(false, true, false, 31 * GiB, 104 * GiB, 20 * GiB));   // non-gfx1151
    // A19 (#9719): Linux 96/32 carve-out skips host MemAvailable clamp, while 64/64 and small pools keep it
    CHECK(uma_carveout_skip_host_ram_clamp(true, 31 * GiB, 87 * GiB, 20 * GiB));
    CHECK(uma_carveout_skip_host_ram_clamp(true, 31 * GiB, 60 * GiB, 44 * GiB));
    CHECK(!uma_carveout_skip_host_ram_clamp(true, 31 * GiB, 60 * GiB, 45 * GiB));               // lacks 16 GiB headroom
    CHECK(!uma_carveout_skip_host_ram_clamp(true, 63 * GiB, 63 * GiB, 20 * GiB));               // 64/64 split keeps clamp
    CHECK(!uma_carveout_skip_host_ram_clamp(true, 31 * GiB, 59 * GiB, 20 * GiB));               // < 60 GiB carve-out keeps clamp
    CHECK(!uma_carveout_skip_host_ram_clamp(false, 31 * GiB, 87 * GiB, 20 * GiB));              // non-gfx1151 keeps clamp
    CHECK(!uma_carveout_skip_host_ram_clamp(true, 31 * GiB, 87 * GiB, 0));                      // unknown expert_bytes keeps clamp
    // #12545: two 524K slim slot sessions drop free VRAM from ~83 GiB to 59.38 GiB (< 60 GiB) on a 96/32 BIOS split;
    // pre-slot pool reading identifies the 96 GiB carve-out while current free reading verifies experts + 16 GiB fit.
    {
        const uint64_t pre_slot_free = 83 * GiB;
        const uint64_t post_slot_free = 59 * GiB + (380ull << 20);
        const uint64_t compact_experts = 11 * GiB + (350ull << 20);
        CHECK(uma_carveout_skip_host_ram_clamp(true, 31 * GiB, post_slot_free, compact_experts, pre_slot_free));
        CHECK(uma_carveout_all_vram_default(true, true, false, 31 * GiB, post_slot_free, compact_experts, pre_slot_free));
        // Current free reading still guards headroom (45 GiB + 16 GiB > 59.38 GiB -> false).
        CHECK(!uma_carveout_skip_host_ram_clamp(true, 31 * GiB, post_slot_free, 45 * GiB, pre_slot_free));
        // 64/64 split still keeps clamp even with large pre-slot free reading.
        CHECK(!uma_carveout_skip_host_ram_clamp(true, 63 * GiB, post_slot_free, compact_experts, pre_slot_free));
    }
    if (fails == 0) std::printf("uma_cache_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
