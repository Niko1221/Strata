#pragma once

#include <cstdint>
#include <map>

namespace strata::q4lite {

// Multi-row graphs can capture scratch addresses. Single-token decode graphs
// do not use that scratch and stay in the engine's separate decode cache.
template<class Exec>
struct MultiRowGraphs {
    int win_state[65] = {0};           // per n: 0 fresh, 1 warmed up (one eager window), 2 graphs captured
    Exec gwin[65] = {nullptr}, gcom[65] = {nullptr}, gwin_fused[65] = {nullptr};
    int win_stateS[65] = {0}, win_stateCS[65] = {0};
    Exec gwinS[65] = {nullptr}, gcomS[65] = {nullptr};
    Exec gwin_pre[65] = {nullptr}, gwin_post[65] = {nullptr};
    int win_state_ple[65] = {0};
    std::map<uint64_t, Exec> gbatch;
    std::map<uint64_t, int> gbatch_state;
    uint64_t graph_epoch = 0;
    std::map<uint64_t, Exec> gtree;
    std::map<uint64_t, int> gtree_state;
    std::map<uint64_t, Exec> gtree_commit;
    std::map<uint64_t, int> gtree_commit_state;
    std::map<uint64_t, Exec> gcond;

    template<class Destroy>
    void clear_multirow_graphs(Destroy destroy) {
        auto drop = [&](Exec& graph) {
            if (graph) destroy(graph);
            graph = nullptr;
        };
        for (int n = 0; n < 65; ++n) {
            drop(gwin[n]);
            drop(gcom[n]);
            drop(gwin_fused[n]);
            drop(gwinS[n]);
            drop(gcomS[n]);
            drop(gwin_pre[n]);
            drop(gwin_post[n]);
            win_state[n] = win_stateS[n] = win_stateCS[n] = win_state_ple[n] = 0;
        }
        for (auto& kv : gbatch) drop(kv.second);
        gbatch.clear();
        gbatch_state.clear();
        for (auto& kv : gtree) drop(kv.second);
        gtree.clear();
        gtree_state.clear();
        for (auto& kv : gtree_commit) drop(kv.second);
        gtree_commit.clear();
        gtree_commit_state.clear();
        for (auto& kv : gcond) drop(kv.second);
        gcond.clear();
    }

    template<class Destroy>
    void sync_epoch(uint64_t epoch, Destroy destroy) {
        if (epoch == graph_epoch) return;
        graph_epoch = epoch;
        clear_multirow_graphs(destroy);
    }
};

}  // namespace strata::q4lite
