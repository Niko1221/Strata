// ink_cold_lane.hpp: the probe's median and the lane rule (no GPU).
#include "strata/core/ink_cold_lane.hpp"

#include <cstdio>

using namespace strata::core;

static int failed = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "ink_cold_lane_test: FAILED line %d: %s\n", __LINE__, #c); ++failed; } } while (0)

int main() {
    // the median
    CHECK(ink_probe_median({}) == 0.0);
    CHECK(ink_probe_median({8.6}) == 8.6);
    CHECK(ink_probe_median({9.5, 9.0, 12.4}) == 9.5);          // an outlier does not move it
    CHECK(ink_probe_median({3.0, 1.0}) == 2.0);
    CHECK(ink_probe_median({5.0, 1.0, 3.0, 2.0}) == 2.5);

    // the quiet RTX 5070 of the published packages: CPU lane 9.1 ms, copy-in lane 8.6 ms (ratio 0.945): the exact lane now (the old rule kept the CPU lane and lost 11 to 64 %)
    CHECK(ink_cold_lane_exact(9.1, 8.6, false));
    CHECK(!ink_cold_lane_exact(9.1, 8.6, true));
    // a busy PC: CPU lane 12.1 ms, copy-in 8.6: the exact lane under both rules
    CHECK(ink_cold_lane_exact(12.1, 8.6, false));
    CHECK(ink_cold_lane_exact(12.1, 8.6, true));
    // the CPU lane clearly faster (more than 10 %): the CPU lane under both rules
    CHECK(!ink_cold_lane_exact(7.0, 8.6, false));
    CHECK(!ink_cold_lane_exact(7.0, 8.6, true));
    // a tie goes to the exact lane (the old rule kept the CPU lane)
    CHECK(ink_cold_lane_exact(8.6, 8.6, false));
    CHECK(!ink_cold_lane_exact(8.6, 8.6, true));
    // the CPU lane 5 % faster: not clearly, so the exact lane (the new rule's hysteresis is on the CPU side)
    CHECK(ink_cold_lane_exact(8.17, 8.6, false));
    // exactly 10 % faster is not "clearly": the boundary stays with the exact lane
    CHECK(ink_cold_lane_exact(0.9 * 8.6, 8.6, false));
    CHECK(!ink_cold_lane_exact(0.89 * 8.6, 8.6, false));

    if (failed) { std::fprintf(stderr, "ink_cold_lane_test: %d failure(s)\n", failed); return 1; }
    std::printf("ink_cold_lane_test: ok\n");
    return 0;
}
