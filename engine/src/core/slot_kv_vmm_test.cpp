// src/core/slot_kv_vmm_test.cpp - STRATA_SLOT_KV_ELASTIC 2 MiB VMM chunk sizing & cache-borrow planning (CPU).
#include "strata/core/slot_kv_vmm.hpp"
#include "strata/core/co_read.hpp"

#include <cstdio>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("slot_kv_vmm_test\n");
    struct Slot { bool active = false, cached = false, co_pending = false, partial = false; };
    struct Request { int slot; };
    std::vector<Slot> slots(8);
    slots[3].active = slots[4].partial = slots[5].cached = slots[6].co_pending = true;
    const std::vector<Request> requests{{-1}, {8}, {0}, {1}, {1}, {2}, {3}, {4}};
    const auto followers = co_read_followers(requests, slots, 0);
    check(followers.size() == 2 && followers[0] == &requests[3] && followers[1] == &requests[5],
          "co-read selects unique idle followers in order, excluding lead and partial slots");
    int mapped[] = {0, 0, 4096, 4096, 4096, 4096, 4096, 4096};
    for (const Request* r : followers) {
        for (int i = 0; i < (int) slots.size(); ++i)
            if (slot_kv_reclaimable(slots[i], i, r->slot, &followers)) mapped[i] = 0;
        check(mapped[2] == 4096, "growth preserves even a not-yet-prepared follower");
        mapped[r->slot] = 4096;
        slots[r->slot] = {};
    }
    check(mapped[1] && mapped[2], "both followers mapped at launch despite slot resets");
    check(mapped[3] && mapped[5] && mapped[6] && !mapped[7], "unrelated idle mapping reclaimed, protected slots kept");
    check(slot_kv_reclaimable<Slot, Request>(slots[1], 1, 2, nullptr), "no reservation leaks after co-read");
    int64_t init = -1;
    check(!slot_kv_elastic_parse(nullptr, init) && init == 0, "unset: off");
    check(!slot_kv_elastic_parse("", init) && init == 0, "empty: off");
    check(!slot_kv_elastic_parse("0", init) && init == 0, "zero: off");
    check(!slot_kv_elastic_parse("-5", init) && init == 0, "negative: off");
    check(slot_kv_elastic_parse("1", init) && init == 0, "=1: on with idle init_cells=0");
    check(slot_kv_elastic_parse("4096", init) && init == 4096, "=4096: on with pre-mapped 4096 cells");
    check(slot_kv_elastic_parse("128", init) && init == 0, "small positive (<256): on with init_cells=0");

    constexpr uint64_t G = 2ull << 20;   // 2 MiB CUDA VMM granularity
    // q4_lite: n_head_kv=2, page_size=4, head_dim=256 -> k_q per page slot = 2 * 4 * 256 = 2048 B -> 1 chunk = 4096 cells
    constexpr uint64_t per_slot = 2 * 4 * 256;
    check(slot_kv_slots_for_cells(0, 4, 16384) == 0, "idle (0 cells) needs 0 page slots");
    check(slot_kv_chunks_for_slots(0, per_slot, G) == 0, "idle (0 slots) maps 0 VMM chunks (0 MiB)");
    check(slot_kv_chunks_for_slots(slot_kv_slots_for_cells(1, 4, 16384), per_slot, G) == 1,
          "1..4096 cells map exactly 1 chunk (2 MiB)");
    check(slot_kv_chunks_for_slots(slot_kv_slots_for_cells(4096, 4, 16384), per_slot, G) == 1,
          "4096 cells align cleanly to 1 chunk (2 MiB)");
    check(slot_kv_chunks_for_slots(slot_kv_slots_for_cells(4097, 4, 16384), per_slot, G) == 2,
          "4097 cells grow to 2 chunks (4 MiB)");

    // idx_pooled: idx_dim=128, idx_block=4 -> 512 B/block = 128 B/cell. 16K ctx = 2 MiB (non-VMM); 32K ctx = 4 MiB (VMM).
    check(!slot_kv_idx_uses_vmm(8192 / 4 + 2, 128, G), "8K idx_pooled (1 MiB) stays non-VMM (no 2 MiB rounding waste)");
    check(slot_kv_idx_uses_vmm(32768 / 4 + 2, 128, G), "32K idx_pooled (4 MiB) uses VMM");
    check(slot_kv_idx_uses_vmm(65536 / 4 + 2, 128, G), "64K idx_pooled (8 MiB) uses VMM");
    check(slot_kv_idx_chunks_for_cells(0, 4, 128, 65536 / 4 + 2, G) == 0, "idle idx_pooled maps 0 chunks");
    check(slot_kv_idx_chunks_for_cells(4096, 4, 128, 65536 / 4 + 2, G) == 1,
          "4096 cells idx_pooled + 64-block guard fits in 1 chunk (2 MiB)");
    check(slot_kv_idx_chunks_for_cells(65536, 4, 128, 65536 / 4 + 2, G) == 5,
          "65536 cells idx_pooled (8 MiB + 2 rows) maps 5 chunks (10 MiB)");

    check(slot_kv_target_cells(0, 65536) == 0, "target_cells(0) == 0");
    check(slot_kv_target_cells(512, 65536) == 4096, "target_cells(512) rounds to 4096");
    check(slot_kv_target_cells(4096, 65536) == 4096, "target_cells(4096) stays 4096");
    check(slot_kv_target_cells(65000, 65536) == 65536, "target_cells clamps at max_cells");

    // Verify 64K B=32 savings math on q4_lite (10 QSA layers, kv=int8):
    const int64_t active_4k_chunks_per_layer =
        2 * slot_kv_chunks_for_slots(slot_kv_slots_for_cells(4096, 4, 16384), per_slot, G) +
        slot_kv_idx_chunks_for_cells(4096, 4, 128, 65536 / 4 + 2, G);
    check(active_4k_chunks_per_layer == 3, "q4_lite 64K active <=4K slot uses 3 chunks/layer (60 MiB/slot vs 720 MiB static)");

    // Verify #8782 (3736eddc3) free-VRAM-first + expert-cache borrow/return planning:
    check(slot_kv_free_vram_keep_bytes(256, true) == (384ull << 20),
          "keep_bytes respects 384 MiB minimum when vram_reserve_mib < 384");
    check(slot_kv_free_vram_keep_bytes(1024, false) == (384ull << 20),
          "keep_bytes uses 384 MiB when vram_reserve_mib not explicitly given");
    check(slot_kv_free_vram_keep_bytes(9567, true) == (9567ull << 20),
          "keep_bytes honors explicit --vram-reserve-mib > 384 (24 GB sim gate)");
    check(slot_kv_free_vram_chunks(384ull << 20, 384ull << 20, G, 100) == 0,
          "free VRAM at keep floor yields 0 free chunks (forces cache borrow)");
    check(slot_kv_free_vram_chunks(584ull << 20, 384ull << 20, G, 50) == 50,
          "free VRAM 200 MiB above keep floor caps at need=50 chunks");
    check(slot_kv_free_vram_chunks(484ull << 20, 384ull << 20, G, 120) == 50,
          "free VRAM 100 MiB above keep floor yields 50 of 120 chunks");

    {
        const SlotKvBorrowPlan p = slot_kv_plan_borrow(30, 0, 50, 2000);
        check(p.from_spare == 0 && p.from_free == 30 && p.from_cache == 0 && p.from_fallback == 0 && !p.cache_floor_hit,
              "borrow plan: free VRAM satisfies growth with 0 expert evictions");
    }
    {
        const SlotKvBorrowPlan p = slot_kv_plan_borrow(120, 10, 20, 2000);
        check(p.from_spare == 10 && p.from_free == 20 && p.from_cache == 90 && p.from_fallback == 0 && !p.cache_floor_hit,
              "borrow plan: uses spare (10) + free (20) + cache (90), zero OOM");
    }
    {
        const SlotKvBorrowPlan p = slot_kv_plan_borrow(120, 0, 10, 80);
        check(p.from_free == 10 && p.from_cache == 80 && p.from_fallback == 30 && p.cache_floor_hit,
              "borrow plan: flags cache_floor_hit and passes residual to fallback");
    }

    // STRATA_SHARED_IDX_VMM: decoupled 1-array idx_pooled VMM parsing, mapped-cell capacity, and zero-byte bounds.
    check(!slot_kv_shared_idx_vmm_parse(nullptr), "shared_idx_vmm: unset is default OFF");
    check(!slot_kv_shared_idx_vmm_parse(""), "shared_idx_vmm: empty is OFF");
    check(!slot_kv_shared_idx_vmm_parse("0"), "shared_idx_vmm: 0 is OFF");
    check(slot_kv_shared_idx_vmm_parse("1"), "shared_idx_vmm: 1 is ON");
    {
        const int64_t ctx = 524288;
        const int64_t pooled_rows = ctx / 4 + 2;   // 131,074 rows (~64.001 MiB/layer at idx_dim=128 FP32)
        const int64_t full_chunks = slot_kv_idx_chunks_for_cells(ctx, 4, 128, pooled_rows, G);
        check(slot_kv_idx_uses_vmm(pooled_rows, 128, G), "shared_idx_vmm: 524K idx_pooled uses VMM");
        check(slot_kv_idx_chunks_for_cells(0, 4, 128, pooled_rows, G) == 0, "shared_idx_vmm: idle maps 0 chunks");
        check(full_chunks == 33, "shared_idx_vmm: 524K full maps 33 x 2 MiB chunks per layer");
        check(slot_kv_idx_mapped_cells(0, ctx, 4, 128, pooled_rows, G) == 0,
              "shared_idx_vmm: 0 mapped chunks cover 0 cells");
        check(slot_kv_idx_mapped_cells(1, ctx, 4, 128, pooled_rows, G) == (4096 - 66) * 4,
              "shared_idx_vmm: 1 chunk (4096 rows - 66 guard) covers 16120 cells");
        check(slot_kv_idx_mapped_cells(full_chunks, ctx, 4, 128, pooled_rows, G) == ctx,
              "shared_idx_vmm: full chunks cover full max_cells");
        check(slot_kv_idx_zero_bytes(0, pooled_rows, 128, G) == 0,
              "shared_idx_vmm: 0 mapped chunks zero 0 bytes (avoids unmapped cudaMemsetAsync)");
        check(slot_kv_idx_zero_bytes(2, pooled_rows, 128, G) == (size_t) (2 * G),
              "shared_idx_vmm: partial mapping zeroes only mapped bytes");
        check(slot_kv_idx_zero_bytes(full_chunks, pooled_rows, 128, G) == (size_t) pooled_rows * 128 * sizeof(float),
              "shared_idx_vmm: full mapping clamps zero bytes to exact idx_pooled size");

        // F3a: in_prompt_read decode VMM cell boundary checks (exact boundary + draft fallback + max_context clamp)
        const int64_t cap1 = slot_kv_idx_mapped_cells(1, ctx, 4, 128, pooled_rows, G);  // 16120
        check(!slot_kv_idx_step_fits(0, 0, 1, ctx), "shared_idx_vmm step_fits: 0 mapped cells never fit");
        check(slot_kv_idx_step_fits(cap1, cap1 - 1, 1, ctx), "shared_idx_vmm step_fits: exact last 1-row cell fits");
        check(!slot_kv_idx_step_fits(cap1, cap1, 1, ctx), "shared_idx_vmm step_fits: crossing mapped cell pauses slot");
        check(!slot_kv_idx_step_fits(cap1, cap1 - 2, 4, ctx), "shared_idx_vmm step_fits: 4-row draft window rejected past cap");
        check(slot_kv_idx_step_fits(cap1, cap1 - 2, 1, ctx), "shared_idx_vmm step_fits: 1-row fallback still fits before cap");
        check(slot_kv_idx_step_fits(ctx, ctx - 1, 4, ctx), "shared_idx_vmm step_fits: full mapping clamps need at max_context");
        check(!slot_kv_idx_step_fits(cap1, -1, 1, ctx) && !slot_kv_idx_step_fits(cap1, 0, 0, ctx),
              "shared_idx_vmm step_fits: rejects invalid pos or step_rows");

        // F3b: unified shrink guard across release, BDONE, and non-finite (#879) sites
        check(!slot_kv_shared_idx_can_shrink(false, false, false, false, false, false, false, false),
              "shared_idx_vmm can_shrink: disabled when flag off");
        check(!slot_kv_shared_idx_can_shrink(true, true, false, false, false, false, false, false),
              "shared_idx_vmm can_shrink: blocked during in_prompt_read");
        check(!slot_kv_shared_idx_can_shrink(true, false, true, true, true, false, false, false),
              "shared_idx_vmm can_shrink: blocked while bucket_graph has active slots");
        check(slot_kv_shared_idx_can_shrink(true, false, true, false, false, false, false, false),
              "shared_idx_vmm can_shrink: allowed once bucket_graph batch goes idle");
        check(!slot_kv_shared_idx_can_shrink(true, false, false, true, false, false, true, false),
              "shared_idx_vmm can_shrink: blocked under plain fixed_graph");
        check(slot_kv_shared_idx_can_shrink(true, false, false, true, true, false, true, false),
              "shared_idx_vmm can_shrink: allowed under fixed_graph + batch_mtp when not pad_ready");
        check(!slot_kv_shared_idx_can_shrink(true, false, false, true, true, false, true, true),
              "shared_idx_vmm can_shrink: preserves prepared pad row (fixed_graph + batch_mtp + kqp_ring)");
        check(slot_kv_shared_idx_can_shrink(true, false, false, true, false, true, true, false),
              "shared_idx_vmm can_shrink: allowed under batch_df2 when not pad_ready");
    }

    std::printf(g_fail == 0 ? "slot_kv_vmm_test: all passed\n" : "slot_kv_vmm_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
