// The K/V slot budget (kv_slot_budget.hpp): slots of different sizes share one VRAM budget per card.  No GPU.
// Numbers are the live Qwen4 box: 2x RTX 4080 SUPER, layer split 24, fp16 K/V, 13.45 KB and 9.07 KB per cell on the two cards
// (measured: 4.49 and 3.03 GiB per 358,400-cell slot session), budget = what three 358,400-cell sessions hold now.
#include "strata/core/kv_slot_budget.hpp"

#include <cstdio>

using strata::core::KvSlotBudget;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

KvSlotBudget make(int owners) {
    return KvSlotBudget({6900, 4650}, {13450.0, 9070.0}, owners);
}
}  // namespace

int main() {
    // 1. one 600K conversation beside three of 100K fits, and nothing needs to move
    {
        KvSlotBudget b = make(4);
        for (int i = 1; i < 4; ++i) { const auto p = b.plan(i, 100000); CHECK(p.ok && p.evict.empty()); b.set_cells(i, p.cells); }
        const auto big = b.plan(0, 600000);
        CHECK(big.ok);
        CHECK(big.evict.empty());
        CHECK(big.cells == 606208);   // 37 steps of 16,384
        b.set_cells(0, big.cells);
        CHECK(b.free_cells() > 100000);   // room is left for a few more tokens
        // asking for what it holds changes nothing
        CHECK(b.plan(0, 500000).ok && b.plan(0, 500000).evict.empty());
    }
    // 2. a 700K request with three busy 100K ones still fits (1.077M cells in all)
    {
        KvSlotBudget b = make(4);
        for (int i = 1; i < 4; ++i) { b.set_cells(i, b.plan(i, 100000).cells); b.set_busy(i, true); }
        CHECK(b.plan(0, 700000).ok);
        CHECK(!b.plan(0, 800000).ok);          // 3 x 106,496 + 800K is past the budget
        CHECK(b.plan(0, 800000).evict.empty()); // busy ones are never taken
        CHECK(b.plan(0, 800000).short_cells > 0);
    }
    // 3. idle owners give way, least recently used first, and only as many as needed
    {
        KvSlotBudget b = make(4);
        const int64_t each = b.plan(1, 300000).cells;   // 311,296
        for (int i = 0; i < 4; ++i) { b.set_cells(i, each); b.touch(i, 10 + i); }
        b.set_busy(0, true);   // slot 0 runs; 1, 2, 3 are idle (1 oldest)
        // 4 x 311,296 = 1.245M > budget: the start state itself is over, free_cells is then <= 0 - fix by shrinking slot 3
        b.set_cells(3, 16384);
        const auto p = b.plan(0, 700000);   // needs ~389K more
        CHECK(p.ok);
        CHECK(p.evict.size() == 1 && p.evict[0] == 1);   // the oldest idle one is enough
        const auto q = b.plan(0, 880000);
        CHECK(q.ok);
        CHECK(q.evict.size() == 2 && q.evict[0] == 1 && q.evict[1] == 2);   // then the next
        CHECK(b.plan(0, 1000000).ok);              // 1M still fits once both idle ones give way
        CHECK(!b.plan(0, 1100000).ok);
        CHECK(b.plan(0, 1100000).evict.empty());   // a request that cannot fit takes nothing
    }
    // 4. the tighter card decides
    {
        KvSlotBudget b({6900, 1000}, {13450.0, 9070.0}, 2);   // card 1 holds only ~230K cells
        CHECK(b.plan(0, 200000).ok);
        CHECK(!b.plan(0, 300000).ok);
        CHECK(b.plan(0, 300000).short_cells > 90000 && b.plan(0, 300000).short_cells < 100000);
    }
    // 5. shrinking gives the cells back
    {
        KvSlotBudget b = make(2);
        b.set_cells(0, b.plan(0, 900000).cells);
        b.set_busy(0, true);
        CHECK(!b.plan(1, 300000).ok);
        b.set_cells(0, 16384);
        CHECK(b.plan(1, 300000).ok);
    }
    // 6. rounding: a request below the first cells holds the first cells
    {
        KvSlotBudget b = make(1);
        CHECK(b.plan(0, 100).cells == 16384);
        CHECK(b.plan(0, 16385).cells == 32768);
    }
    // 7. one card: the same policy with a single-device budget (the one-GPU boxes, the case of #8326)
    {
        KvSlotBudget b({6900}, {13450.0}, 4);
        for (int i = 1; i < 4; ++i) { const auto p = b.plan(i, 100000); CHECK(p.ok && p.evict.empty()); b.set_cells(i, p.cells); }
        const auto big = b.plan(0, 600000);
        CHECK(big.ok && big.evict.empty());
        CHECK(big.cells == 606208);
        b.set_cells(0, big.cells);
        CHECK(b.free_cells() > 100000);   // the one device is the whole answer
        // past the card: every idle slot gives way and it still does not fit - refused, nothing taken
        const auto over = b.plan(0, 1200000);
        CHECK(!over.ok);
        CHECK(over.evict.empty());
        CHECK(over.short_cells > 0 && over.short_cells < 300000);
        // a busy one is still never taken: 1M needs 2627 more chunks, 804 are free and the busy slots give none back
        for (int i = 1; i < 4; ++i) b.set_busy(i, true);
        const auto busy = b.plan(0, 1000000);
        CHECK(!busy.ok && busy.evict.empty() && busy.short_cells > 0);
    }
    if (failed == 0) std::printf("kv_slot_budget_test: ok\n");
    return failed == 0 ? 0 : 1;
}
