// q4_mtp_reserve_test: the reserve of a start with the MTP drafter and the ladder that lowers slots, chunk and the drafter (src/q4lite/q4_mtp_reserve.hpp).  No GPU.
#include "q4_mtp_reserve.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    // the drafter's scratch + KV as the engine printed it ("MTP: ... scratch + KV N MiB"), RTX 4090, Compact
    struct Row { int chunk; long long ctx; double mib; };
    const Row rows[] = {{256, 8192, 140}, {1024, 8192, 472}, {256, 131072, 309}, {1024, 131072, 641}, {256, 524288, 849}, {1024, 524288, 1181}};
    for (const Row& r : rows) CHECK(std::abs(q4_mtp_arena_mib(r.chunk, r.ctx) - r.mib) <= 3.0);

    // never below the old fixed 1000 MiB
    CHECK(q4_mtp_reserve_mib(16, 4096) >= 1000);
    CHECK(q4_mtp_reserve_mib(256, 8192) >= 1000);
    // the measured cards: more than the least reserve that ran (a start that failed at the old reserve now gets enough)
    CHECK(q4_mtp_reserve_mib(1024, 131072) >= 1350 + 150);   // RTX 4090 Balanced, 1350 MiB was the least that ran
    CHECK(q4_mtp_reserve_mib(768, 131072) >= 1175 + 100);
    CHECK(q4_mtp_reserve_mib(512, 131072) >= 1200);           // RTX 4060 Ti 16 GB Balanced / Ultra: 1000 fails, 1150 runs
    CHECK(q4_mtp_reserve_mib(256, 131072) >= 1150);           // RTX 3060 12 GB Balanced: 1000 fails, 1150 runs
    // grows with the chunk, the context and the slots
    CHECK(q4_mtp_reserve_mib(512, 131072) > q4_mtp_reserve_mib(256, 131072));
    CHECK(q4_mtp_reserve_mib(1024, 131072) > q4_mtp_reserve_mib(512, 131072));
    CHECK(q4_mtp_reserve_mib(256, 524288) > q4_mtp_reserve_mib(256, 131072));
    CHECK(q4_mtp_reserve_mib(256, 1048576) > q4_mtp_reserve_mib(256, 524288));
    CHECK(q4_mtp_reserve_mib(256, 131072, 4) >= q4_mtp_reserve_mib(256, 131072, 1));
    CHECK(q4_mtp_reserve_mib(4096, 131072) < 4000);
    CHECK(q4_mtp_reserve_mib(0, 0) >= 1000);

    // the ladder.  free / model sizes in MiB
    const uint64_t kUltra = 26778, kBalanced = 21586, kCompact = 10958;
    {   // RTX 5090 32 GB, Compact: everything stays
        const Q4MtpPlan p = q4_mtp_plan(31000, kCompact, 1024, false, 131072, 14, 1000);
        CHECK(p.chunk == 1024 && p.slots == 14 && !p.drop_mtp && p.reserve_mib == q4_mtp_reserve_mib(1024, 131072, 14));
    }
    {   // RTX 5090 32 GB, Ultra --parallel 3: decodes slower with a bigger chunk, so 256; one slot and the other tiers keep 1024
        const Q4MtpPlan p = q4_mtp_plan(31000, kUltra, 1024, false, 131072, 3, 1000, true);
        CHECK(p.chunk == 256 && p.slots == 3 && !p.drop_mtp);
        const Q4MtpPlan q = q4_mtp_plan(31000, kUltra, 1024, false, 131072, 1, 1000, true);
        CHECK(q.chunk == 1024);
        const Q4MtpPlan r = q4_mtp_plan(31000, kBalanced, 1024, false, 131072, 7, 1000, false);
        CHECK(r.chunk == 1024 && r.slots == 7);
        const Q4MtpPlan s = q4_mtp_plan(31000, kUltra, 1024, true, 131072, 3, 1000, true);   // explicit chunk wins
        CHECK(s.chunk == 1024);
    }
    {   // RTX 4090 24 GB, Ultra: the model does not fit, the default chunk goes to 256
        const Q4MtpPlan p = q4_mtp_plan(23599, kUltra, 1024, false, 131072, 1, 1000);
        CHECK(p.chunk == 256 && p.slots == 1 && !p.drop_mtp && p.reserve_mib == q4_mtp_reserve_mib(256, 131072, 1));
        CHECK(p.notes.size() == 2);
    }
    {   // RTX 4090 24 GB, Balanced: fits with room, keeps 1024
        const Q4MtpPlan p = q4_mtp_plan(23599, kBalanced, 1024, false, 131072, 2, 1000);
        CHECK(p.chunk == 1024 && p.slots == 2 && p.reserve_mib == q4_mtp_reserve_mib(1024, 131072, 2));
    }
    {   // an explicit chunk wins while the card holds it
        const Q4MtpPlan p = q4_mtp_plan(23599, kUltra, 1024, true, 131072, 1, 1000);
        CHECK(p.chunk == 1024 && !p.drop_mtp);
    }
    {   // a larger --vram-reserve of the person wins
        const Q4MtpPlan p = q4_mtp_plan(23599, kBalanced, 256, false, 131072, 1, 3000);
        CHECK(p.reserve_mib == 3000);
    }
    {   // a small card: slots first, then the chunk, then the drafter
        const Q4MtpPlan a = q4_mtp_plan(6000, kCompact, 256, false, 131072, 9, 1000);
        CHECK(!a.drop_mtp && a.slots < 9 && a.slots >= 1);
        const Q4MtpPlan b = q4_mtp_plan(4000, kCompact, 1024, true, 131072, 1, 1000);   // explicit chunk: not touched, the drafter goes
        CHECK(b.drop_mtp && b.chunk == 1024);
        const Q4MtpPlan c = q4_mtp_plan(2500, kCompact, 256, false, 131072, 3, 1000);
        CHECK(c.drop_mtp);
        const Q4MtpPlan d = q4_mtp_plan(5200, kCompact, 1024, false, 131072, 1, 1000);   // chunk comes down before the drafter
        CHECK(!d.drop_mtp && d.chunk < 1024);
    }
    {   // STRATA_RDNA23's prefill stage (160 MiB by default) comes on top of the plan's reserve: after the stage the card keeps what the plan sized for the drafter,
        // the 128K KV growth and the prompt workspace (the Control's start: 128K, int8 KV, --mtp --spec 2, one slot, no --vram-reserve)
        CHECK(q4_rdna23_stage_reserve_mib(160) >= 160 + 1);
        CHECK(q4_rdna23_stage_reserve_mib(0) >= 32);        // ensure_pf_stage never takes less than 32 MiB
        CHECK(q4_rdna23_stage_reserve_mib(512) >= 512);
        const Q4MtpPlan p = q4_mtp_plan(19000, kUltra, 256, false, 131072, 1, 1000);   // RX 7900 XT, 20 GB, Ultra
        CHECK(!p.drop_mtp);
        const uint64_t with_stage = p.reserve_mib + q4_rdna23_stage_reserve_mib(160);
        CHECK(with_stage - q4_rdna23_stage_reserve_mib(160) >= q4_mtp_reserve_mib(p.chunk, 131072, 1));   // what is left once the stage is taken
        const Q4MtpPlan q = q4_mtp_plan(10500, kUltra, 256, false, 131072, 1, 1000);   // RX 6700 XT, 12 GB with a display
        CHECK(q.drop_mtp || q.reserve_mib + q4_rdna23_stage_reserve_mib(160) - 161 >= q4_mtp_reserve_mib(q.chunk, 131072, 1));
    }
    {   // STRATA_HALO_Q4 fast form (4096-token chunk): the lazily allocated workspaces are part of the plan (REVIEW-STRIX M4); lazy = 0 is the stock plan
        CHECK(q4_mtp_reserve_mib(4096, 131072, 1, 0.0) == q4_mtp_reserve_mib(4096, 131072, 1));
        CHECK(q4_mtp_reserve_mib(4096, 131072, 1, kHaloLazyPerTokenMib) >= q4_mtp_reserve_mib(4096, 131072, 1) + static_cast<uint64_t>(kHaloLazyPerTokenMib * 3840.0) - 1);
        CHECK(q4_mtp_reserve_mib(256, 131072, 1, kHaloLazyPerTokenMib) == q4_mtp_reserve_mib(256, 131072, 1));   // nothing above chunk 256
        // The fit rule counts what must stay on the card besides the experts (trunk, engine buffers, reserve); the experts take the rest of the card, so a 32 GiB carve-out with the 26.8 GiB Ultra tier
        // keeps 4096 (it passes the "model + 1.5 GiB" rule too).  The lazy term matters on a card where the stock plan just fits the 4096 chunk: the model size is unknown there (0), the plan steps down.
        const Q4MtpPlan u = q4_mtp_plan(32768, kUltra, 4096, false, 131072, 1, 1000, false, kHaloLazyPerTokenMib);
        CHECK(u.chunk == 4096 && !u.drop_mtp);
        const uint64_t need0 = q4_mtp_resident_mib(4096, 131072, 1), need1 = q4_mtp_resident_mib(4096, 131072, 1, kHaloLazyPerTokenMib);
        CHECK(need1 > need0);
        const uint64_t between = (need0 + need1) / 2;
        const Q4MtpPlan stock = q4_mtp_plan(between, 0, 4096, false, 131072, 1, 1000);
        const Q4MtpPlan halo = q4_mtp_plan(between, 0, 4096, false, 131072, 1, 1000, false, kHaloLazyPerTokenMib);
        CHECK(stock.chunk == 4096 && !stock.drop_mtp);
        CHECK(halo.chunk < 4096 && halo.chunk >= 256 && !halo.drop_mtp);
        CHECK(halo.reserve_mib == q4_mtp_reserve_mib(halo.chunk, 131072, 1, kHaloLazyPerTokenMib));
        // a 96 GiB carve-out keeps it, and its reserve is the larger one
        const Q4MtpPlan big = q4_mtp_plan(98304, kUltra, 4096, false, 131072, 1, 1000, false, kHaloLazyPerTokenMib);
        CHECK(big.chunk == 4096 && big.reserve_mib == q4_mtp_reserve_mib(4096, 131072, 1, kHaloLazyPerTokenMib));
    }
    {   // DFlash2 reserve and ladder (q4_dflash2_reserve_mib, q4_dflash2_extra_mib, q4_dflash2_plan)
        CHECK(q4_dflash2_reserve_mib(256, 1, 213) >= 720);
        CHECK(q4_dflash2_reserve_mib(256, 1, 390) > q4_dflash2_reserve_mib(256, 1, 213));
        CHECK(q4_dflash2_reserve_mib(1024, 1, 213) > q4_dflash2_reserve_mib(256, 1, 213));
        CHECK(q4_dflash2_extra_mib(1024, 213) > q4_dflash2_extra_mib(256, 213));
        CHECK(q4_dflash2_extra_mib(256, 390) >= 390 + 48);
        // Full-VRAM card keeps chunk 1024
        const Q4Dflash2Plan full = q4_dflash2_plan(31000, kCompact, 1024, false, 640, 213);
        CHECK(!full.drop_df2 && full.chunk == 1024 && full.reserve_mib == q4_dflash2_reserve_mib(1024, 1, 213));
        // Partial-VRAM card (RTX 4090 Ultra or RTX 3060 Compact) drops default chunk to 256 to preserve VRAM experts
        const Q4Dflash2Plan part = q4_dflash2_plan(11500, kCompact, 512, false, 640, 213);
        CHECK(!part.drop_df2 && part.chunk == 256 && part.reserve_mib == q4_dflash2_reserve_mib(256, 1, 213));
        // User explicit reserve wins when larger
        const Q4Dflash2Plan ures = q4_dflash2_plan(23599, kBalanced, 256, false, 2048, 213);
        CHECK(!ures.drop_df2 && ures.reserve_mib == 2048);
        // Tiny card that cannot hold trunk + DFlash2 drops DFlash2 cleanly
        const Q4Dflash2Plan tiny = q4_dflash2_plan(2500, kCompact, 256, false, 640, 213);
        CHECK(tiny.drop_df2);
        // Chunks above 256 budget the lazy gdn_chunk prefill workspace (A + P + gcum for ceil(chunk / 64) chunks: +12 MiB at chunk 1024, +60 MiB at chunk 4096)
        CHECK(q4_dflash2_reserve_mib(1024, 1, 213) - q4_dflash2_reserve_mib(256, 1, 213) >= 95);
        CHECK(q4_dflash2_reserve_mib(4096, 1, 213) - q4_dflash2_reserve_mib(256, 1, 213) >= 480);
    }
    {   // Engine B Q8_G64 MTP reserve (q4_mtp_reserve_mib_bw) and Q4Mtp::load predicate parity + gdn_chunk workspace growth above chunk 256
        CHECK(q4_mtp_reserve_mib_bw(512, 131072, 1, false) == q4_mtp_reserve_mib(512, 131072, 1));
        CHECK(q4_mtp_reserve_mib_bw(512, 131072, 1, true) + 90 <= q4_mtp_reserve_mib(512, 131072, 1));
        CHECK(q4_mtp_reserve_mib_bw(1024, 131072, 1, true) - q4_mtp_reserve_mib_bw(256, 131072, 1, true) >= 395);
#ifdef Q4_MTP_HAS_Q8_TRUNK_PRED
        CHECK(q4_mtp_use_q8_trunk(0, true));
        CHECK(!q4_mtp_use_q8_trunk(0, false));
        CHECK(!q4_mtp_use_q8_trunk(1, true));
        CHECK(!q4_mtp_use_q8_trunk(2, true));
        CHECK(q4_gdn_chunk_ws_extra_mib(256) == 0);
        CHECK(q4_gdn_chunk_ws_extra_mib(512) >= 4);
        CHECK(q4_gdn_chunk_ws_extra_mib(1024) >= 12);
#else
        CHECK(false && "Q4_MTP_HAS_Q8_TRUNK_PRED missing: Q4Mtp::load does not share q8_trunk predicate with reserve planner");
#endif
    }
    if (g_bad == 0) std::printf("q4_mtp_reserve_test: ok (1024/128K %llu MiB, 512/128K %llu, 256/128K %llu, 256/8K %llu)\n", static_cast<unsigned long long>(q4_mtp_reserve_mib(1024, 131072)),
                                static_cast<unsigned long long>(q4_mtp_reserve_mib(512, 131072)), static_cast<unsigned long long>(q4_mtp_reserve_mib(256, 131072)),
                                static_cast<unsigned long long>(q4_mtp_reserve_mib(256, 8192)));
    return g_bad == 0 ? 0 : 1;
}
