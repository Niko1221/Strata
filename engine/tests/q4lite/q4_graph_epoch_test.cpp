#include "q4_multirow_graphs.hpp"
#include <cstdio>

int main() {
    strata::q4lite::MultiRowGraphs<int*> cache;
    int pre = 0, post = 0, ordinary = 0;
    auto destroy = [](int* graph) { ++*graph; };
    cache.gwin_pre[8] = &pre;
    cache.gwin_post[8] = &post;
    cache.win_state_ple[8] = 2;
    cache.win_state_ple[4] = 1;  // eager warm-up only
    cache.gwin[16] = &ordinary;
    cache.win_state[16] = 2;
    int batch = 0, tree = 0, conditional = 0;
    cache.gbatch[3] = &batch;
    cache.gbatch_state[3] = 2;
    cache.gtree[5] = &tree;
    cache.gtree_state[5] = 2;
    cache.gcond[7] = &conditional;

    cache.sync_epoch(0, destroy);
    if (pre || post || ordinary || cache.win_state_ple[8] != 2) return 1;

    cache.sync_epoch(1, destroy);
    if (pre != 1 || post != 1 || cache.gwin_pre[8] || cache.gwin_post[8] ||
        cache.win_state_ple[8] || cache.win_state_ple[4]) {
        std::fprintf(stderr, "split PLE graphs or warm-up state survived scratch growth\n");
        return 1;
    }
    if (ordinary != 1 || cache.gwin[16] || cache.win_state[16]) return 1;

    if (batch != 1 || tree != 1 || conditional != 1 || !cache.gbatch.empty() ||
        !cache.gbatch_state.empty() || !cache.gtree.empty() || !cache.gtree_state.empty() ||
        !cache.gcond.empty()) return 1;

    cache.win_state_ple[8] = 1;
    cache.sync_epoch(1, destroy);
    if (cache.win_state_ple[8] != 1) return 1;
    cache.sync_epoch(2, destroy);
    return pre != 1 || post != 1 || ordinary != 1 || cache.win_state_ple[8] != 0;
}
