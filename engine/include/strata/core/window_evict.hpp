#pragma once
// Which single-request window graph to free when the next one cannot be instantiated for lack of VRAM (#3702).
// Header-only so a CPU test can run it (src/core/window_evict_test.cpp).

namespace strata::core {

/// The size T (1..max_t) whose captured graph is freed first: the largest size other than `keep` (the one being
/// captured) and `pinned` (a window of that size was prelaunched and must stay), among those with a graph (`have[t]`).
/// The larger sizes cost the most VRAM and are asked for least often, and a freed size is captured again when it is
/// next needed.  0: nothing to free.
inline int pick_window_victim(const bool* have, int max_t, int keep, int pinned) {
    for (int t = max_t; t >= 1; --t) {
        if (t == keep || t == pinned || !have[t]) continue;
        return t;
    }
    return 0;
}

/// A captured window graph: its variant (exec_'s first index), residency (0 exec_, 1 exec_nr_, #871), size, and
/// kind (false linear exec_, true tree exec_tree_).  t 0: none.
struct WindowGraph {
    int v = 0, nr = 0, t = 0;
    bool tree = false;
};

/// The graph freed first when a window of variant `var` and residency `nr_now` cannot instantiate its graph, among
/// those with one (`have(v, nr, t)`, variants 0..n_var-1, sizes 1..MaxT).  First another variant's, which this window
/// never launches: one with the `short_kv` bit this variant lacks (the context has grown past it; it comes back only
/// with a new sequence), then any other; then this variant's other residency; then pick_window_victim over this
/// variant and residency.  The prelaunched size (`pinned`) stays in every variant and residency: the prelaunch
/// records only the size.
template <int MaxT, class Have>
inline WindowGraph pick_window_graph(const Have& have, int n_var, int var, int nr_now, int short_kv, int keep,
                                     int pinned) {
    for (int pass = 0; pass < 3; ++pass)
        for (int v = 0; v < n_var; ++v) {
            if (pass == 2 ? v != var : v == var || (pass == 0) != ((v & ~var & short_kv) != 0)) continue;
            for (int t = MaxT; t >= 1; --t)
                for (int nr = 0; nr < 2; ++nr)
                    if (t != pinned && !(pass == 2 && nr == nr_now) && have(v, nr, t)) return {v, nr, t, false};
        }
    bool cur[MaxT + 1] = {};
    for (int t = 1; t <= MaxT; ++t) cur[t] = have(var, nr_now, t);
    return {var, nr_now, pick_window_victim(cur, MaxT, keep, pinned), false};
}

/// Extends pick_window_graph across both linear (1..MaxLinearT) and tree (1..MaxTreeT) window graph banks.
/// Eviction order:
/// 0) outgrown short_kv variants (linear and tree, any residency),
/// 1) any other variant (linear and tree, any residency),
/// 2) this variant's other residency (linear and tree),
/// 3) this variant and residency's other kind (tree when capturing linear, or linear when capturing tree),
/// 4) this variant, residency, and kind's largest other size (excluding `keep`).
/// `pinned` is protected across all variants, residencies, and kinds.
template <int MaxLinearT, int MaxTreeT, class HaveLinear, class HaveTree>
inline WindowGraph pick_window_graph_with_tree(const HaveLinear& have_lin, const HaveTree& have_tree, int n_var,
                                               int var, int nr_now, int short_kv, int keep, bool keep_tree,
                                               int pinned) {
    auto scan_other = [&](int v, int pass) -> WindowGraph {
        for (int t = MaxLinearT; t >= 1; --t)
            for (int nr = 0; nr < 2; ++nr)
                if (t != pinned && !(pass == 2 && nr == nr_now) && have_lin(v, nr, t)) return {v, nr, t, false};
        for (int t = MaxTreeT; t >= 1; --t)
            for (int nr = 0; nr < 2; ++nr)
                if (t != pinned && !(pass == 2 && nr == nr_now) && have_tree(v, nr, t)) return {v, nr, t, true};
        return {};
    };
    for (int pass = 0; pass < 3; ++pass)
        for (int v = 0; v < n_var; ++v) {
            if (pass == 2 ? v != var : v == var || (pass == 0) != ((v & ~var & short_kv) != 0)) continue;
            WindowGraph g = scan_other(v, pass);
            if (g.t != 0) return g;
        }
    if (keep_tree) {
        for (int t = MaxLinearT; t >= 1; --t)
            if (t != pinned && have_lin(var, nr_now, t)) return {var, nr_now, t, false};
        bool cur[MaxTreeT + 1] = {};
        for (int t = 1; t <= MaxTreeT; ++t) cur[t] = have_tree(var, nr_now, t);
        return {var, nr_now, pick_window_victim(cur, MaxTreeT, keep, pinned), true};
    } else {
        for (int t = MaxTreeT; t >= 1; --t)
            if (t != pinned && have_tree(var, nr_now, t)) return {var, nr_now, t, true};
        bool cur[MaxLinearT + 1] = {};
        for (int t = 1; t <= MaxLinearT; ++t) cur[t] = have_lin(var, nr_now, t);
        return {var, nr_now, pick_window_victim(cur, MaxLinearT, keep, pinned), false};
    }
}

}  // namespace strata::core
