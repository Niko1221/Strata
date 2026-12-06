// pick_window_victim and pick_window_graph (include/strata/core/window_evict.hpp): CPU only (#3702).
#include "strata/core/window_evict.hpp"

#include <cstdio>
#include <cstdlib>

using strata::core::pick_window_graph;
using strata::core::pick_window_graph_with_tree;
using strata::core::pick_window_victim;
using strata::core::WindowGraph;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// Verifier's variants: bit 0 STRATA_SELECT_LONG, bit 1 the identity-resident K/V (kVarShortKv)
constexpr int kVars = 4, kShortKv = 2, kMaxT = 8;
struct Graphs {
    bool g[kVars][2][kMaxT + 1] = {};
    bool operator()(int v, int nr, int t) const { return g[v][nr][t]; }
};
WindowGraph pick(const Graphs& gs, int var, int nr_now, int keep, int pinned) {
    return pick_window_graph<kMaxT>(gs, kVars, var, nr_now, kShortKv, keep, pinned);
}
bool is(const WindowGraph& w, int v, int nr, int t, bool tree = false) {
    return w.v == v && w.nr == nr && w.t == t && w.tree == tree;
}

void check_variants() {
    Graphs gs;
    check(pick(gs, 0, 0, 5, 0).t == 0, "variants: nothing captured: nothing to free");
    gs.g[0][0][6] = gs.g[0][0][5] = true;   // this variant and residency
    gs.g[0][1][8] = true;                   // this variant, the other residency
    gs.g[1][0][7] = true;                   // another variant
    gs.g[2][1][3] = true;                   // a short K/V variant this window has grown past
    check(is(pick(gs, 0, 0, 5, 0), 2, 1, 3), "a short K/V variant goes first, before a larger size of another variant");
    gs.g[2][1][3] = false;
    check(is(pick(gs, 0, 0, 5, 0), 1, 0, 7), "then any other variant");
    gs.g[1][0][7] = false;
    check(is(pick(gs, 0, 0, 5, 0), 0, 1, 8), "then this variant's other residency");
    gs.g[0][1][8] = false;
    check(is(pick(gs, 0, 0, 5, 0), 0, 0, 6), "then this variant and residency's largest other size");
    check(pick(gs, 0, 0, 6, 0).t == 5 && pick(gs, 0, 0, 6, 5).t == 0, "never the size being captured or the pinned one");

    Graphs sk;   // a short K/V window: no variant has a short K/V bit it lacks, so any other variant goes first
    sk.g[2][0][6] = sk.g[2][0][5] = true;
    sk.g[3][0][4] = true;
    check(is(pick(sk, 2, 0, 6, 0), 3, 0, 4), "a short K/V window frees another variant before its own sizes");
    check(is(pick(sk, 3, 0, 6, 0), 2, 0, 6), "the long short K/V window frees the other short K/V variant's size");
}

void check_pinned() {
    Graphs gs;
    gs.g[0][0][2] = true;
    gs.g[2][0][4] = true;   // the prelaunched size, in a short K/V variant
    gs.g[1][1][4] = true;   // ... and in another variant
    check(is(pick(gs, 0, 0, 3, 4), 0, 0, 2), "the prelaunched size stays in every other variant");
    gs.g[0][1][4] = true;   // ... and in this variant's other residency
    check(is(pick(gs, 0, 0, 3, 4), 0, 0, 2), "the prelaunched size stays in this variant's other residency");
    gs.g[1][1][3] = true;
    check(is(pick(gs, 0, 0, 3, 4), 1, 1, 3), "another variant's other size can still be freed");
    gs.g[1][1][3] = gs.g[0][0][2] = false;
    gs.g[0][0][3] = true;
    check(pick(gs, 0, 0, 3, 4).t == 0, "only the pinned size and the one being captured are left: nothing");
    check(is(pick(gs, 0, 0, 3, 0), 2, 0, 4), "unpinned, the same size is freed again");
}

void check_tree_eviction() {
    Graphs lin, tree;
    auto pick_ex = [&](int var, int nr_now, int keep, bool keep_tree, int pinned) {
        return pick_window_graph_with_tree<kMaxT, kMaxT>(lin, tree, kVars, var, nr_now, kShortKv, keep, keep_tree, pinned);
    };
    check(pick_ex(0, 0, 4, true, 0).t == 0, "tree: nothing captured: nothing to free");
    // Short-KV tree graph outgrown when capturing resolving tree graph (var=0, keep_tree=true)
    tree.g[2][0][6] = true;
    tree.g[0][0][4] = true;
    tree.g[0][0][5] = true;
    lin.g[0][0][4] = true;
    tree.g[0][1][7] = true;
    check(is(pick_ex(0, 0, 4, true, 0), 2, 0, 6, true), "tree: outgrown short_kv tree variant goes first");
    tree.g[2][0][6] = false;
    check(is(pick_ex(0, 0, 4, true, 0), 0, 1, 7, true), "tree: then this variant's other residency tree");
    tree.g[0][1][7] = false;
    check(is(pick_ex(0, 0, 4, true, 0), 0, 0, 4, false), "tree: then same variant/residency linear (even same T=keep)");
    lin.g[0][0][4] = false;
    check(is(pick_ex(0, 0, 4, true, 0), 0, 0, 5, true), "tree: then same variant/residency other tree size");
    tree.g[0][0][5] = false;
    check(pick_ex(0, 0, 4, true, 0).t == 0, "tree: never evicts the tree size being captured");
    // Capturing linear frees same-variant tree before same-variant linear
    lin.g[0][0][6] = true;
    tree.g[0][0][4] = true;
    check(is(pick_ex(0, 0, 5, false, 0), 0, 0, 4, true), "linear: frees same variant/residency tree before own linear");
    check(is(pick_ex(0, 0, 5, false, 4), 0, 0, 6, false), "linear: pinned size stays protected in tree bank too");
}
}  // namespace

int main() {
    bool have[9] = {};
    check(pick_window_victim(have, 8, 5, 0) == 0, "nothing captured: nothing to free");
    have[2] = have[3] = have[5] = true;
    check(pick_window_victim(have, 8, 6, 0) == 5, "the largest captured size goes first");
    check(pick_window_victim(have, 8, 5, 0) == 3, "never the size being captured");
    check(pick_window_victim(have, 8, 5, 3) == 2, "never the prelaunched size");
    check(pick_window_victim(have, 4, 1, 0) == 3, "sizes above max_t are not considered");
    have[5] = false;
    check(pick_window_victim(have, 8, 3, 2) == 0, "only the kept and the pinned sizes are left: nothing");
    have[2] = have[3] = false;
    have[1] = true;
    check(pick_window_victim(have, 8, 7, 0) == 1, "size 1 can be freed");
    check(pick_window_victim(have, 8, 1, 0) == 0, "size 1 kept");
    check_variants();
    check_pinned();
    check_tree_eviction();
    std::printf("window_evict_test: %d checks passed\n", checks);
    return 0;
}
