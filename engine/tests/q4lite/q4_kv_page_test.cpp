// q4_kv_page_test: the page rounding of the elastic KV mapping (src/q4lite/q4_kv_page.hpp).  No GPU, no weights.
//
// C1-04 of issue #8713: the mapping has to be a function of the 4-cell page, otherwise a grow and the trim that takes
// the context back land on different chunk counts and the trim hands back chunks the grow never took.
#include "q4_kv_page.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

static constexpr uint64_t kMiB = 1ull << 20;

int main() {
    // the page itself
    CHECK(kKvCellPage == 4);
    CHECK(kv_page_cells(0) == 0);
    CHECK(kv_page_cells(1) == 4);
    CHECK(kv_page_cells(3) == 4);
    CHECK(kv_page_cells(4) == 4);
    CHECK(kv_page_cells(5) == 8);
    CHECK(kv_page_cells(8) == 8);
    CHECK(kv_page_cells(-7) == 0);

    // the q4lite numbers: K / V are 1024 B per position in fp16, the driver granule is 2 MiB
    const uint64_t gran = 2 * kMiB;
    CHECK(kv_chunks_for(131072, 1024, 0, gran, 4096) == 64);        // 128K context: 64 chunks = 128 MiB
    CHECK(kv_chunks_for(1048576, 1024, 0, gran, 4096) == 512);      // 1M context: 512 chunks = 1 GiB
    CHECK(kv_chunks_for(1048576, 16, 4096, gran, 4096) == 9);       // the scales pool: 16 B per position + one header

    // the 1..3 cells below a page boundary map exactly like the boundary itself: a grow that stops just short of a page
    // and a trim that asks for the page land on the same chunks, so the trim hands back what the grow took
    for (int64_t page = 4; page <= 4096; page += 4) {
        const int64_t at = kv_chunks_for(page, 1024, 0, gran, 1 << 20);
        CHECK(kv_chunks_for(page - 1, 1024, 0, gran, 1 << 20) == at);
        CHECK(kv_chunks_for(page - 2, 1024, 0, gran, 1 << 20) == at);
        CHECK(kv_chunks_for(page - 3, 1024, 0, gran, 1 << 20) == at);
    }

    // a page whose cells are not enough for one chunk still maps that whole chunk (the map is a chunk, not a byte)
    CHECK(kv_chunks_for(1, 1024, 0, gran, 4096) == 1);
    CHECK(kv_chunks_for(4, 1024, 0, gran, 4096) == 1);

    // never more than the pool's range, never negative, and never shrinking as the context grows
    CHECK(kv_chunks_for(1 << 30, 1024, 0, gran, 3) == 3);
    CHECK(kv_chunks_for(-4, 1024, 0, gran, 4096) == 0);
    CHECK(kv_chunks_for(0, 0, 0, gran, 4096) == 0);
    int64_t prev = 0;
    for (int64_t c = 0; c <= 200000; c += 997) {
        const int64_t n = kv_chunks_for(c, 1024, 0, gran, 1 << 20);
        CHECK(n >= prev);
        prev = n;
    }

    // the biggest pool of the shipped geometry still fits its range: 1M cells of 1024 B is 512 chunks, the pools
    // reserve total_chunks from the format, and the cap must not cut the context short
    CHECK(kv_chunks_for(1048576, 1024, 0, gran, 512) == 512);
    CHECK(kv_chunks_for(1048576, 1024, 0, gran, 511) == 511);

    if (g_bad) { std::printf("%d check(s) failed\n", g_bad); return 1; }
    std::printf("q4_kv_page_test: all checks passed\n");
    return 0;
}
