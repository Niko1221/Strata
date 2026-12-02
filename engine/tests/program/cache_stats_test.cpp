// cache_stats (include/strata/program/cache_stats.hpp, STRATA_CACHE_STATS, LEADS.md Y3): the switch parse and the text of the park / restore lines.  No GPU.
#include <cstdio>
#include <string>

#include "strata/program/cache_stats.hpp"

using namespace strata::program;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(!cache_stats_parse(nullptr) && !cache_stats_parse("") && !cache_stats_parse("0") && !cache_stats_parse("11") && cache_stats_parse("1"));
    CHECK(cache_stats_text(false, 452000000, 41.2).empty());                       // off: no byte of the line changes
    CHECK(cache_stats_text(true, 0, 41.2).empty() && cache_stats_text(true, 100, 0.0).empty() && cache_stats_text(true, 100, -1.0).empty());
    CHECK(cache_stats_text(true, 452000000, 41.2) == "; 452.0 MB in 41.2 ms (10.97 GB/s)");   // 0.452 GB / 0.0412 s = 10.97
    CHECK(cache_stats_text(true, 1000000000, 1000.0) == "; 1000.0 MB in 1000.0 ms (1.00 GB/s)");
    if (failed) { std::fprintf(stderr, "cache_stats_test: %d failure(s)\n", failed); return 1; }
    std::printf("cache_stats_test: ok\n");
    return 0;
}
