// #6744: the Hy4-Flash work arena's score buffer (no GPU, no model). The numbers are the reporter's / Boston's allocation trace.
#include <cstdint>
#include <cstdio>

#include "hy4_plan_math.h"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace hy4;
    // the trace on an RTX A6000 at --max-context 1048576, chunk 8192: dalloc of 8,590,196,736 bytes right after the experts
    CHECK(score_buffer_bytes(8192, 1048576) == 8590196736ull);
    CHECK(score_buffer_bytes(8192, 524288) == 4295229440ull);                  // 512K: 4,295,229,440 (also in the trace)
    CHECK(score_buffer_bytes(4096, 1048576) == 4295098368ull);                 // the R9700's chunk of 4096 at 1M
    // at 128K it is small, so the old plan was right there: the activation scratch is the larger term
    const uint64_t act = 2ull * 8192 * 16384 * 4, moe = 8192ull * 16 * 1536 * 6;
    CHECK(score_buffer_bytes(8192, 131072) < moe);
    CHECK(work_arena_bytes(act, 8192, 131072, moe) == moe);
    // from 256K up the score buffer is the arena and the plan has to reserve it: 1M at chunk 8192 adds 7.4 GB over the old estimate
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) == 8590196736ull);
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) > moe + 7000000000ull);
    CHECK(work_arena_bytes(act, 8192, 262144, moe) == 2147745792ull);

    // 20 GiB discrete cards (e.g. RX 7900 XT reporting 19.984 GiB = 21,458,059,264 B after 16 MiB VBIOS carveout)
    // must receive the 20-30 GiB floor (1.61 GB = 1.50 GiB on WDDM; 1.074 GB = 1.00 GiB on Linux), not 12-16 GiB.
    const size_t rx7900xt_tot = 21458059264ull;
    const size_t g16_tot = 17163091968ull;  // 15.984 GiB
    const size_t g32_tot = 34342961152ull;  // 31.984 GiB
    CHECK(vram_floor_gb_for_platform(rx7900xt_tot, true) == 1.61);
    CHECK(vram_floor_gb_for_platform(rx7900xt_tot, false) == 1.074);
    CHECK(vram_floor_gb_for_platform(g16_tot, true) == 1.074);
    CHECK(vram_floor_gb_for_platform(g32_tot, true) == 2.15);

    // Superchunk scratch (579,993,600 B = 553.1 MiB at T=8192) must respect the WDDM residency floor so `hipMalloc`
    // never silently overcommits Dedicated VRAM into Shared System Memory and evicts DFly2.1 / trunk weights over PCIe.
    CHECK(superchunk_scratch_bytes(8192) == 579993600ull);
    const size_t free_tight_wddm = 1650ull * 1000 * 1000;  // 1.65 GB free after Runner + pf_init + DFly2.1 on 20 GiB WDDM
    CHECK(!superchunk_can_alloc(8192, free_tight_wddm, rx7900xt_tot, true));
    CHECK(pick_superchunk_tokens(24576, 4096, 8192, 0, free_tight_wddm, rx7900xt_tot, true) == 4096);
    // Already-allocated sc_cap is reused within the same multi-superchunk prompt without re-querying.
    CHECK(pick_superchunk_tokens(16384, 4096, 8192, 8192, free_tight_wddm, rx7900xt_tot, true) == 8192);
    // A 32 GiB card with 3.0 GB free above the 2.15 GB WDDM floor (579.99 MB needed <= 850 MB headroom) runs full 8192 superchunks.
    const size_t free_roomy_wddm = 3000ull * 1000 * 1000;
    CHECK(superchunk_can_alloc(8192, free_roomy_wddm, g32_tot, true));
    CHECK(pick_superchunk_tokens(24576, 4096, 8192, 0, free_roomy_wddm, g32_tot, true) == 8192);
    // On Linux with 1.80 GB free on 20 GiB (floor 1.074 GB + 0.580 GB = 1.654 GB <= 1.80 GB), 8192 superchunks remain enabled.
    CHECK(superchunk_can_alloc(8192, 1800ull * 1000 * 1000, rx7900xt_tot, false));
    CHECK(pick_superchunk_tokens(24576, 4096, 8192, 0, 1800ull * 1000 * 1000, rx7900xt_tot, false) == 8192);

    if (failed) return 1;
    std::printf("hy4_plan_math_test: ok\n");
    return 0;
}
