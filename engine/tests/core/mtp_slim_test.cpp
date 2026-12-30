// tests/core/mtp_slim_test.cpp - GPU-free CPU unit/contract tests for STRATA_MTP_SLIM=1 (0-ULP MTP VRAM slimming).
#include "strata/core/mtp_slim.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace strata::core;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

uint64_t align_up16(uint64_t n) { return (n + 15ull) & ~15ull; }

// Exact CPU mirror of layer.cpp::qsa_state_bytes for q4_lite (NKV=2, HD=256, page_size=4, idx_block=4, idx_dim=128, NH=16).
uint64_t qsa_state_bytes_mirror(int64_t max_cells, int64_t kv_resident, int64_t ring_cells, bool ring_off,
                                bool main_off, bool slim, bool kv_int8) {
    constexpr int64_t kPageSize = 4;
    constexpr int64_t kIdxBlock = 4;
    constexpr int64_t kIdxDim = 128;
    constexpr int64_t kNHead = 16;
    constexpr int64_t kNKv = 2;
    constexpr int64_t kHeadDim = 256;
    const QsaKvPlan p = resolve_qsa_kv_plan(max_cells, kPageSize, kIdxBlock, kv_resident, 4096, ring_cells,
                                            ring_off, main_off, slim);
    const uint64_t kv_per_cell = kv_int8 ? (uint64_t) (kNKv * kHeadDim * 2 + kNKv * (kHeadDim / 64) * 4)
                                         : (uint64_t) (kNKv * kHeadDim * 4);
    uint64_t n = (uint64_t) p.slots * (uint64_t) kPageSize * kv_per_cell + (kv_int8 ? 64ull : 0ull) + 64ull;
    n += (uint64_t) p.pages * 4ull;
    if (p.mode == 1) n += (uint64_t) p.slots * 20ull + 128ull;
    n += (uint64_t) (kIdxBlock - 1) * (uint64_t) kIdxDim * 4ull;
    n += (uint64_t) kIdxDim * 4ull;
    n += (uint64_t) p.pooled_rows * (uint64_t) kIdxDim * 4ull;
    n += 16ull;
    n += 32ull + 16ull;
    n += (uint64_t) kNHead * 4ull;
    return align_up16(n) + 256ull;
}

MtpArenaShareArgs make_valid_share_args() {
    MtpArenaShareArgs a;
    a.slim = true;
    a.has_shared = true;
    a.force_on = false;
    a.shared_force_on = false;
    a.concurrent_read = false;
    a.same_geometry_and_k = true;
    a.shared_arena_nonnull = true;
    a.device = 0;
    a.shared_device = 0;
    a.max_t = 4;
    a.shared_max_t = 4;
    a.window = 32768;
    a.shared_window = 32768;
    a.cap = 32768;
    a.shared_cap = 32768;
    a.arena_bytes = 10787840ull;
    a.shared_arena_bytes = 10787840ull;
    return a;
}

void test_env_parsing() {
    // Strictly opt-in: default OFF
    CHECK(!mtp_slim_parse(nullptr));
    CHECK(!mtp_slim_parse(""));
    CHECK(!mtp_slim_parse("0"));
    CHECK(!mtp_slim_parse("00"));
    CHECK(!mtp_slim_parse("off"));
    CHECK(!mtp_slim_parse("false"));
    CHECK(mtp_slim_parse("1"));
    CHECK(mtp_slim_parse("2"));

    CHECK(!mtp_slim_concurrent_read_parse(nullptr));
    CHECK(!mtp_slim_concurrent_read_parse(""));
    CHECK(!mtp_slim_concurrent_read_parse("0"));
    CHECK(mtp_slim_concurrent_read_parse("1"));
}

void test_negative_controls_stock_68d642db5() {
    // Negative Control 1: stock (slim=false) with g_kv_resident=0 ignores ring_cells=32848 at 64K & 128K
    // AND allocates full dead idx_pooled (max_cells/4 + 2 rows).
    // A7 (#10588): at C == 32768 (window >= max_cells), ring returns -1 (fully resident) so kv_resident > 0
    // never forces the drafter into blind kv_mode == 1 streaming.
    for (int64_t C : {32768, 65536, 131072}) {
        const int64_t ring = mtp_slim_ring_arg(false, 32768, C, 4);
        if (C == 32768) CHECK(ring == -1);
        else CHECK(ring == 32768 + 16 + 64);

        const QsaKvPlan p = resolve_qsa_kv_plan(C, 4, 4, /*kv_resident=*/0, 4096, ring, false, false, /*slim=*/false);
        CHECK(p.mode == 0);
        CHECK(p.pages == C / 4);
        CHECK(p.slots == C / 4);
        CHECK(p.pooled_rows == C / 4 + 2);   // dead indexer waste reproduced in stock!
    }
    // #10588 regression check: even with kv_resident=16384 at C=32768, MTP drafter stays resident (mode 0), never mode 1.
    {
        const int64_t ring = mtp_slim_ring_arg(false, 32768, 32768, 4);
        const QsaKvPlan p = resolve_qsa_kv_plan(32768, 4, 4, /*kv_resident=*/16384, 4096, ring, false, false, /*slim=*/false);
        CHECK(p.mode == 0);
        CHECK(p.slots == p.pages);
    }

    // Negative Control 2: stock bind_bytes reserves full n_vocab=248320 on all drafters even with dvocab subset.
    CHECK(mtp_slim_bind_logits_bytes(false, true, 4, 248320, 106299) == 4ull * 248320ull * 4ull);
    CHECK(mtp_slim_bind_logits_bytes(false, false, 4, 248320, 106299) == 4ull * 248320ull * 4ull);

    // Negative Control 3: stock rejects arena/logits/slot_rows sharing.
    MtpArenaShareArgs a = make_valid_share_args();
    a.slim = false;
    CHECK(!mtp_slim_can_share_arena(a));
    CHECK(!mtp_slim_can_share_head_logits(false, true, false, 0, 0, 4, 4, 106299, 106299, true));
    CHECK(!mtp_slim_can_share_slot_rows(false, false, false));
}

void test_positive_controls_kv_plan_and_exact_bytes() {
    constexpr uint64_t kMiB = 1024ull * 1024ull;

    // C=32K, window=32K, g_kv_resident=0: mode=0 (already fits 32K), pooled_rows=2 (drops 4 MiB dead idx_pooled!)
    {
        const int64_t ring = mtp_slim_ring_arg(true, 32768, 32768, 4);
        CHECK(ring == kQsaRingNoIndexer);
        const QsaKvPlan p = resolve_qsa_kv_plan(32768, 4, 4, 0, 4096, ring, false, false, true);
        CHECK(p.mode == 0);
        CHECK(p.pages == 8192);
        CHECK(p.slots == 8192);
        CHECK(p.pooled_rows == 2);

        const uint64_t stock_b = qsa_state_bytes_mirror(32768, 0, 0, false, false, false, true);
        const uint64_t slim_b = qsa_state_bytes_mirror(32768, 0, ring, false, false, true, true);
        CHECK(stock_b > slim_b);
        CHECK(stock_b - slim_b == 8192ull * 128ull * 4ull);   // exact 4.00 MiB saved per drafter!
        CHECK((stock_b - slim_b) * 9ull == 36ull * kMiB);     // exact 36.00 MiB across 9 drafters!
    }

    // C=64K, window=32K, g_kv_resident=0: mode=2 ring (slots=8212/16384), pooled_rows=2
    {
        const int64_t ring = mtp_slim_ring_arg(true, 32768, 65536, 4);
        CHECK(ring == 32848);
        const QsaKvPlan p = resolve_qsa_kv_plan(65536, 4, 4, 0, 4096, ring, false, false, true);
        CHECK(p.mode == 2);
        CHECK(p.pages == 16384);
        CHECK(p.slots == 8212);
        CHECK(p.pooled_rows == 2);

        // INT8 KV exact savings per drafter: (16384 - 8212) * 4 * 1056 + 16384 * 512 = 34,518,528 + 8,388,608 = 42,907,136 B (~40.92 MiB)
        const uint64_t stock_b = qsa_state_bytes_mirror(65536, 0, ring, false, false, false, true);
        const uint64_t slim_b = qsa_state_bytes_mirror(65536, 0, ring, false, false, true, true);
        CHECK(stock_b - slim_b == (16384ull - 8212ull) * 4ull * 1056ull + 16384ull * 512ull);
        CHECK((stock_b - slim_b) * 9ull / kMiB == 368ull);   // ~368.3 MiB across 9 drafters

        // FP16 KV exact savings per drafter: (16384 - 8212) * 4 * 2048 + 16384 * 512 = 66,945,024 + 8,388,608 = 75,333,632 B (~71.84 MiB)
        const uint64_t stock_f16 = qsa_state_bytes_mirror(65536, 0, ring, false, false, false, false);
        const uint64_t slim_f16 = qsa_state_bytes_mirror(65536, 0, ring, false, false, true, false);
        CHECK(stock_f16 - slim_f16 == (16384ull - 8212ull) * 4ull * 2048ull + 16384ull * 512ull);
        CHECK((stock_f16 - slim_f16) * 9ull / kMiB == 646ull);
    }

    // C=128K, window=32K, g_kv_resident=0: mode=2 ring (slots=8212/32768), pooled_rows=2
    {
        const int64_t ring = mtp_slim_ring_arg(true, 32768, 131072, 4);
        CHECK(ring == 32848);
        const QsaKvPlan p = resolve_qsa_kv_plan(131072, 4, 4, 0, 4096, ring, false, false, true);
        CHECK(p.mode == 2);
        CHECK(p.pages == 32768);
        CHECK(p.slots == 8212);
        CHECK(p.pooled_rows == 2);

        const uint64_t stock_b = qsa_state_bytes_mirror(131072, 0, ring, false, false, false, true);
        const uint64_t slim_b = qsa_state_bytes_mirror(131072, 0, ring, false, false, true, true);
        CHECK(stock_b - slim_b == (32768ull - 8212ull) * 4ull * 1056ull + 32768ull * 512ull);
        CHECK((stock_b - slim_b) * 9ull / kMiB == 1034ull);   // ~1,034.3 MiB across 9 drafters!
    }

    // Main QSA layers (ring_cells=0) MUST be 100% identical with slim=true vs slim=false!
    for (int64_t kv_res : {0, 4096, 32768}) {
        for (int64_t C : {32768, 65536, 131072}) {
            const QsaKvPlan a = resolve_qsa_kv_plan(C, 4, 4, kv_res, 4096, 0, false, false, false);
            const QsaKvPlan b = resolve_qsa_kv_plan(C, 4, 4, kv_res, 4096, 0, false, false, true);
            CHECK(a.mode == b.mode && a.pages == b.pages && a.slots == b.slots && a.pooled_rows == b.pooled_rows);
        }
    }

    // STRATA_KV_RING_OFF=1 respected: keeps mode=0, slots=pages, while STILL dropping dead idx_pooled
    {
        const QsaKvPlan p = resolve_qsa_kv_plan(131072, 4, 4, 0, 4096, 32848, /*ring_off=*/true, false, true);
        CHECK(p.mode == 0);
        CHECK(p.slots == 32768);
        CHECK(p.pooled_rows == 2);
    }

    // Pinned-RAM OOM fallback: slim uses kQsaRingNoIndexer (-2) -> mode=0, slots=pages, pooled_rows=2
    {
        const int64_t fb_slim = mtp_slim_ring_fallback_arg(true);
        const int64_t fb_stock = mtp_slim_ring_fallback_arg(false);
        CHECK(fb_slim == kQsaRingNoIndexer);
        CHECK(fb_stock == -1);
        const QsaKvPlan ps = resolve_qsa_kv_plan(131072, 4, 4, 32768, 4096, fb_slim, false, false, true);
        CHECK(ps.mode == 0 && ps.slots == 32768 && ps.pooled_rows == 2);
        const QsaKvPlan po = resolve_qsa_kv_plan(131072, 4, 4, 32768, 4096, fb_stock, false, false, false);
        CHECK(po.mode == 0 && po.slots == 32768 && po.pooled_rows == 32770);
    }
}

void test_positive_controls_sharing_and_bind_bytes() {
    // Arena sharing accepted under clean serial / fused batch MTP preconditions
    const MtpArenaShareArgs a = make_valid_share_args();
    CHECK(mtp_slim_can_share_arena(a));

    // head_logits_ sizing & sharing
    CHECK(mtp_slim_head_logits_cols(true, 248320, 106299) == 106299);
    CHECK(mtp_slim_head_logits_cols(true, 248320, 0) == 248320);
    CHECK(mtp_slim_head_logits_cols(false, 248320, 106299) == 248320);

    CHECK(mtp_slim_can_share_head_logits(true, true, /*owns_arena=*/false, 0, 0, 4, 4, 106299, 106299, true));
    CHECK(mtp_slim_can_share_head_logits(true, true, /*owns_arena=*/false, 0, 0, 4, 4, 106299, 248320, true));

    // bind_bytes: solo reserves 4 * 106299 * 4 = 1,700,784 B (1.62 MiB); 8 slim slots reserve 0 B!
    const uint64_t solo_slim = mtp_slim_bind_logits_bytes(true, /*owns_arena=*/true, 4, 248320, 106299);
    const uint64_t slot_slim = mtp_slim_bind_logits_bytes(true, /*owns_arena=*/false, 4, 248320, 106299);
    const uint64_t stock_9 = 9ull * mtp_slim_bind_logits_bytes(false, true, 4, 248320, 106299);
    const uint64_t slim_9 = solo_slim + 8ull * slot_slim;
    CHECK(solo_slim == 4ull * 106299ull * 4ull);
    CHECK(slot_slim == 0ull);
    CHECK(stock_9 - slim_9 == 34057296ull);   // exact 32.48 MiB freed from auto-cache draft-head reserve!

    CHECK(mtp_slim_can_share_slot_rows(true, false, false));
}

void test_adversarial_controls() {
    // 1. piped_mtp / --pipeline-windows 2 (force_on on either drafter) MUST refuse sharing
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.force_on = true;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.shared_force_on = true;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    CHECK(!mtp_slim_can_share_slot_rows(true, /*piped_mtp=*/true, false));

    // 2. STRATA_BATCH_CONCURRENT_READ=1 MUST refuse sharing (prevents concurrent reader vs batch race)
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.concurrent_read = true;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    CHECK(!mtp_slim_can_share_slot_rows(true, false, /*concurrent_read=*/true));

    // 2b. STRATA_MTP_COND_GRAPH=1 MUST refuse sharing (prevents async mtp.cs_ vs slot_mtp[b]->cs_ race)
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.cond_graph = true;
        CHECK(!mtp_slim_can_share_arena(a));
        a.cond_graph = false;
        CHECK(mtp_slim_can_share_arena(a));
    }

    // 3. Mismatched device / max_t / window / cap / arena_bytes / geometry / null ptr MUST refuse sharing
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.has_shared = false;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.shared_arena_nonnull = false;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.device = 1;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.max_t = 8;
        CHECK(!mtp_slim_can_share_arena(a));
        // Widened solo drafter (STRATA_BATCH_MTP_FUSED=1 -> shared_max_t=8) with slot max_t=4 shares cleanly
        // when carved at shared_max_t with matching arena_bytes, while max_t > shared_max_t still rejects.
        a.max_t = 4;
        a.shared_max_t = 8;
        CHECK(mtp_slim_can_share_arena(a));
        a.max_t = 9;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        // Window mismatch (0 vs 32768) would clobber read-only ident_
        MtpArenaShareArgs a = make_valid_share_args();
        a.window = 0;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.cap = 65536;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.arena_bytes += 256;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        MtpArenaShareArgs a = make_valid_share_args();
        a.same_geometry_and_k = false;
        CHECK(!mtp_slim_can_share_arena(a));
    }
    {
        // Mismatched floor_on (host-side window floor toggle) MUST refuse sharing
        MtpArenaShareArgs a = make_valid_share_args();
        a.floor_on = true;
        a.shared_floor_on = false;
        CHECK(!mtp_slim_can_share_arena(a));
        a.floor_on = false;
        a.shared_floor_on = true;
        CHECK(!mtp_slim_can_share_arena(a));
        a.floor_on = true;
        a.shared_floor_on = true;
        CHECK(mtp_slim_can_share_arena(a));
    }

    // 4. head_logits_ sharing adversarial guards
    CHECK(!mtp_slim_can_share_head_logits(true, false, false, 0, 0, 4, 4, 106299, 106299, true));  // no shared
    CHECK(!mtp_slim_can_share_head_logits(true, true, true, 0, 0, 4, 4, 106299, 106299, true));    // owns_arena=true
    CHECK(!mtp_slim_can_share_head_logits(true, true, false, 0, 1, 4, 4, 106299, 106299, true));   // diff device
    CHECK(!mtp_slim_can_share_head_logits(true, true, false, 0, 0, 8, 4, 106299, 106299, true));   // max_t > shared
    CHECK(!mtp_slim_can_share_head_logits(true, true, false, 0, 0, 4, 4, 248320, 106299, true));   // want_cols > shared
    CHECK(!mtp_slim_can_share_head_logits(true, true, false, 0, 0, 4, 4, 106299, 106299, false));  // null shared logits

    // 5. Boundary window values: window = max_cells - 1 -> ring = max_cells + 79 >= max_cells -> stays mode=0, pooled=2
    {
        const int64_t ring = mtp_slim_ring_arg(true, 32767, 32768, 4);
        CHECK(ring == 32767 + 16 + 64);
        const QsaKvPlan p = resolve_qsa_kv_plan(32768, 4, 4, 0, 4096, ring, false, false, true);
        CHECK(p.mode == 0);
        CHECK(p.slots == 8192);
        CHECK(p.pooled_rows == 2);
    }

    // 6. Degenerate / zero / negative inputs never underflow or produce garbage
    {
        const QsaKvPlan z = resolve_qsa_kv_plan(0, 4, 4, 0, 4096, kQsaRingNoIndexer, false, false, true);
        CHECK(z.mode == 0 && z.pages == 0 && z.slots == 0 && z.pooled_rows == 0);
        CHECK(mtp_slim_head_logits_cols(true, 0, 100) == 0);
        CHECK(mtp_slim_head_logits_cols(true, 248320, -5) == 248320);
        CHECK(mtp_slim_head_logits_cols(true, 248320, 999999) == 248320);
        CHECK(mtp_slim_bind_logits_bytes(true, true, 0, 248320, 106299) == 0);
        CHECK(mtp_slim_bind_logits_bytes(true, true, 4, 0, 106299) == 0);
    }
}

void test_live_getenv() {
    const char* env = std::getenv("STRATA_MTP_SLIM");
    CHECK(mtp_slim_enabled() == mtp_slim_parse(env));
}

}  // namespace

int main() {
    test_env_parsing();
    test_negative_controls_stock_68d642db5();
    test_positive_controls_kv_plan_and_exact_bytes();
    test_positive_controls_sharing_and_bind_bytes();
    test_adversarial_controls();
    test_live_getenv();
    std::printf("mtp_slim_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
