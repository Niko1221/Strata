#include "ds4_yoco_cone.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::cone;

    // 1. Default env is opt-in (off when unset)
    CHECK(!yoco_cone_from_env(nullptr), "DS4_YOCO_CONE off by default");
    CHECK(yoco_cone_from_env("1"), "DS4_YOCO_CONE=1 enables cone");

    // 2. Long prompt N=8192 (base_skip > 0)
    const int base_skip = 8192 - ((40 - 20) * 127 + 128);
    YocoCone c8k{20, 40, 128, 8192, base_skip, false};
    CHECK(c8k.active(), "8K cone active");
    CHECK(c8k.keep_rows(20) == 2668, "L20 keeps 2668 rows");
    CHECK(c8k.keep_rows(39) == 255, "L39 keeps 255 rows (128 SWA + 128 DSpark taps)");
    CHECK(!c8k.chunk_runs(0, 2048, 21), "chunk 0 skips L21..L39");
    CHECK(c8k.chunk_r0(6144, 2048, 39) == (8192 - 255) - 6144, "final chunk L39 trims leading rows");

    // 3. Short/medium prompt N=2645 (base_skip==0, short_prompt==true)
    YocoCone off{20, 40, 128, 2645, 0, false};
    CHECK(!off.active(), "short_prompt==false with base_skip==0 stays inactive");
    YocoCone c26{20, 40, 128, 2645, 0, true};
    CHECK(c26.active(), "short_prompt YocoCone active at N=2645");
    CHECK(c26.cut_pos(20) == 0, "L20 runs full 2645 rows");
    CHECK(!c26.chunk_runs(0, 882, 28), "chunk 0 skips L28..L39");
    CHECK(c26.chunk_r0(1764, 881, 39) == (2645 - 255) - 1764, "chunk 2 L39 keeps trailing 255 rows");

    // 4. ExpertStore copied-expert dedup + lent-tail priority
    CHECK(should_skip_preload_expert(true, 0, true), "copied copy_mode expert skipped");
    CHECK(!should_skip_preload_expert(true, -1, true), "uncopied expert retained");
    CHECK(!should_skip_preload_expert(false, 0, true), "non-copy_mode retained");
    CHECK(preload_tier(-1, 350, 10) == 0, "seen CPU tier 0");
    CHECK(preload_tier(355, 350, 5) == 1, "lent-tail VRAM tier 1");
    CHECK(preload_tier(-1, 350, 0) == 2, "unseen CPU tier 2");
    CHECK(preload_tier(100, 350, 5) == 3, "permanent VRAM tier 3");

    if (g_fail == 0) {
        std::printf("ds4_yoco_cone_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
