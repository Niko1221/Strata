// q4_elastic_evict_test: partial-VRAM on-demand eviction segment bounds, newest-first lookup, swap eligibility and cleanup (q4_elastic_evict.hpp).  No GPU, no CUDA/HIP headers.
#if defined(__has_include) && __has_include("q4_elastic_evict.hpp")
#include "q4_elastic_evict.hpp"
#endif

#include <cstdint>
#include <cstdio>
#include <vector>

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
#ifdef Q4_ELASTIC_HAS_LAZY_EVICT
    using namespace strata::q4lite;
    const uint64_t P = 8ull << 30;            // 8 GiB VRAM prefix
    const uint64_t kv256k = 3080ull << 20;    // 3.01 GiB KV reserve at 256K
    const uint64_t kv512k = 6040ull << 20;    // 5.90 GiB KV reserve at 512K

    // Default stock mode keeps pre-pinned home; lazy mode starts arena_lo at P (0 empty startup reserve).
    CHECK(elastic_init_arena_lo_raw(P, kv256k, false) == P - kv256k);
    CHECK(elastic_init_arena_lo_raw(P, kv512k, false) == P - kv512k);
    CHECK(elastic_init_arena_lo_raw(P, kv256k, true) == P);
    CHECK(elastic_init_arena_lo_raw(P, kv512k, true) == P);

    // Host swap candidates (both sync tick() and STRATA_Q4_ASYNC_ELASTIC) must lie inside [max(prefix, arena_lo), arena_hi]
    // so ap(off) never underflows below arena_lo after KV eviction or straddling slabs.
    const uint64_t arena_lo = P - (2ull << 20), arena_hi = 23ull << 30;
    const uint64_t shrunk_prefix = P - (1024ull << 20);
    CHECK(!elastic_host_swap_eligible(shrunk_prefix, shrunk_prefix + (2ull << 20), shrunk_prefix, arena_lo, arena_hi));
    CHECK(!elastic_host_swap_eligible(arena_lo - (2ull << 20), arena_lo + (2ull << 20), shrunk_prefix, arena_lo, arena_hi));
    CHECK(elastic_host_swap_eligible(arena_lo, arena_lo + (2ull << 20), shrunk_prefix, arena_lo, arena_hi));
    CHECK(!elastic_host_swap_eligible(P - (2ull << 20), P, P, arena_lo, arena_hi));
    CHECK(elastic_host_swap_eligible(P, P + (2ull << 20), P, arena_lo, arena_hi));
    CHECK(!elastic_host_swap_eligible(arena_hi, arena_hi + (2ull << 20), shrunk_prefix, arena_lo, arena_hi));

    // Newest-first segment lookup, byte accounting, and partial/full shrink cleanup (both when I.arena != nullptr and when nullptr).
    uint8_t fake_a[64] = {}, fake_b[64] = {}, fake_c[64] = {};
    std::vector<ElasticEvictSeg> segs;
    segs.push_back(ElasticEvictSeg{6000, 8000, fake_a});
    segs.push_back(ElasticEvictSeg{4000, 6000, fake_b});
    CHECK(elastic_evict_bytes(segs) == 4000);
    CHECK(elastic_evict_ptr_for(segs, 6200, 6400) == fake_a + 200);
    CHECK(elastic_evict_ptr_for(segs, 4100, 4300) == fake_b + 100);

    // Re-eviction overlapping [6000, 7000) after partial promotion + card swap resolves to the newer segment fake_c.
    segs.push_back(ElasticEvictSeg{6000, 7000, fake_c});
    CHECK(elastic_evict_ptr_for(segs, 6200, 6400) == fake_c + 200);

    int freed = 0;
    elastic_prune_promoted_segs(segs, 6000, [&](uint8_t*) { ++freed; });
    CHECK(freed == 1 && segs.size() == 2);   // [4000, 6000) freed; [6000, 8000) and [6000, 7000) retained

    elastic_prune_promoted_segs(segs, 8000, [&](uint8_t*) { ++freed; });
    CHECK(freed == 3 && segs.empty() && elastic_evict_bytes(segs) == 0);
#else
    CHECK(false && "Q4_ELASTIC_HAS_LAZY_EVICT missing: partial-VRAM ElasticExperts pre-pins kv_reserve_bytes up front");
#endif
    if (g_bad == 0) std::printf("q4_elastic_evict_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
