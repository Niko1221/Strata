// batch_graph_opt_test (include/strata/program/batch_graph_opt.hpp): host-only, no GPU.
#include <cstdio>
#include <map>
#include <vector>

#include "strata/program/batch_graph_opt.hpp"

using namespace strata::program::batch_graph_opt;

static int g_failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_failed; } } while (0)

int main() {
    // STRATA_BATCH_GRAPH_LIMIT: default 64, 0 unbounded, positive clamped [16, 512], invalid -> default 64.
    CHECK(resolve_batch_graph_limit(nullptr) == 64);
    CHECK(resolve_batch_graph_limit("") == 64);
    CHECK(resolve_batch_graph_limit("abc") == 64);
    CHECK(resolve_batch_graph_limit("-5") == 64);
    CHECK(resolve_batch_graph_limit("12x") == 64);
    CHECK(resolve_batch_graph_limit("0") == 0);
    CHECK(resolve_batch_graph_limit("4") == 16);
    CHECK(resolve_batch_graph_limit("128") == 128);
    CHECK(resolve_batch_graph_limit("9999") == 512);

    // STRATA_BATCH_GRAPH_MIN_HITS: default 1 (immediate capture), <=1 -> 1, else clamped [2, 16].
    CHECK(resolve_batch_graph_min_hits(nullptr) == 1);
    CHECK(resolve_batch_graph_min_hits("") == 1);
    CHECK(resolve_batch_graph_min_hits("bad") == 1);
    CHECK(resolve_batch_graph_min_hits("0") == 1);
    CHECK(resolve_batch_graph_min_hits("-3") == 1);
    CHECK(resolve_batch_graph_min_hits("1") == 1);
    CHECK(resolve_batch_graph_min_hits("3") == 3);
    CHECK(resolve_batch_graph_min_hits("99") == 16);

    // env_flag_default: explicit default when unset/empty, '0' off, non-'0' on.
    CHECK(!env_flag_default(nullptr, false));
    CHECK(!env_flag_default("", false));
    CHECK(!env_flag_default("0", true));
    CHECK(env_flag_default("1", false));
    CHECK(env_flag_default("true", false));
    CHECK(env_flag_default(nullptr, true));

    // sort_canonical_pack: descending extra (nrow), tie-broken by ascending slot ID.
    sort_canonical_pack(nullptr, 3);
    CanonSlot single[1] = {{5, 2}};
    sort_canonical_pack(single, 1);
    CHECK(single[0].slot == 5 && single[0].extra == 2);

    CanonSlot items[5] = {{3, 1}, {0, 3}, {2, 3}, {1, 0}, {4, 1}};
    sort_canonical_pack(items, 5);
    CHECK(items[0].slot == 0 && items[0].extra == 3);
    CHECK(items[1].slot == 2 && items[1].extra == 3);
    CHECK(items[2].slot == 3 && items[2].extra == 1);
    CHECK(items[3].slot == 4 && items[3].extra == 1);
    CHECK(items[4].slot == 1 && items[4].extra == 0);

    // note_batch_graph_hit_should_capture: default 1 bypasses map completely.
    std::map<std::vector<int>, uint32_t> seen;
    const std::vector<int> k1{0, 0, 1, 0};
    const std::vector<int> k2{0, 1, 2, 0};
    const std::vector<int> k3{0, 2, 3, 0};
    CHECK(note_batch_graph_hit_should_capture(seen, k1, 1));
    CHECK(seen.empty());

    // min_hits = 3: hits 1 & 2 eager, hit 3+ captured.
    CHECK(!note_batch_graph_hit_should_capture(seen, k1, 3, 2));
    CHECK(!note_batch_graph_hit_should_capture(seen, k1, 3, 2));
    CHECK(note_batch_graph_hit_should_capture(seen, k1, 3, 2));
    CHECK(note_batch_graph_hit_should_capture(seen, k1, 3, 2));

    // Bounded capacity: reclaims 1-hit cold entry before clearing warm entries.
    CHECK(!note_batch_graph_hit_should_capture(seen, k2, 3, 2));
    CHECK(seen.size() == 2);
    CHECK(!note_batch_graph_hit_should_capture(seen, k3, 3, 2));
    CHECK(seen.count(k1) == 1 && seen.count(k2) == 0 && seen.count(k3) == 1);

    // When all entries have >=2 hits, map clears so size remains bounded.
    CHECK(!note_batch_graph_hit_should_capture(seen, k3, 3, 2));
    const std::vector<int> k4{0, 3, 4, 0};
    CHECK(!note_batch_graph_hit_should_capture(seen, k4, 3, 2));
    CHECK(seen.size() == 1 && seen.count(k4) == 1);

    if (g_failed) return 1;
    std::printf("batch_graph_opt_test OK\n");
    return 0;
}
