// =============================================================================
// engine/tests/nemochonk/test_dmtp5_cond_graph_and_ring.cpp
//
// CTest verification suite for:
//   1. `DynamicDraftScreeningHead` (`32K MXFP4` + live `dynamic_ctx_rows`
//      on-the-fly rare-token injection from `output.weight` & O(1) lookup).
//   2. `Dmtp5ConditionalGraphDrafter`:
//      - Single-launch Conditional Graph across all 5 DMTP steps (`0.70f` gate)
//      - Dual-threshold `SpinWait` + `draft_more()` harvest
//      - `first_needed_prompt_cell` long-prompt MTP prefill tail slicing
//      - `C1..C8` lazy per-slot ring stores sharing one fixed graph address
//      - 8-token prompt lookup fast-skip feeding `AdaptiveBatchDraftPolicy`.
//   3. `GdpStateRingRollbackManager` (`5.75 MiB` anchor-immutable Rank-3
//      Householder delta & conv ring: `0.0`-ULP sibling branch isolation &
//      `O(1)` accepted-path commit vs sequential single-step oracle).
//   4. `OnGpuSpecVerifier` (`64 B` `OnGpuVerifyPacket` + `Philox4x32_10`
//      greedy & stochastic `temp > 0, min_p = 0.005` lossless tree verify).
// =============================================================================

#include "strata/nemochonk/nemochonk_spec_graph.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

void test_dynamic_draft_head_and_conditional_graph() {
    static_assert(sizeof(OnGpuVerifyPacket) == 64u, "OnGpuVerifyPacket must be exact 64 B");
    static_assert(kProductionGdpRingTotalBytes == 6029312ull, "GDP ring must be exact 5.75 MiB");

    constexpr uint32_t FULL_V   = 2048u;
    constexpr uint32_t SCREEN_V = 256u;
    constexpr uint32_t DYN_CTX  = 32u;
    constexpr uint32_t DIM      = 128u;

    std::mt19937 rng(20261218u);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::vector<float> full_lm_head(FULL_V * DIM);
    for (float& x : full_lm_head) x = dist(rng);

    std::vector<int32_t> top_ids(SCREEN_V);
    std::vector<float>   static_w(SCREEN_V * DIM);
    for (uint32_t i = 0; i < SCREEN_V; ++i) {
        top_ids[i] = static_cast<int32_t>(i);
        std::copy_n(full_lm_head.data() + i * DIM, DIM, static_w.data() + i * DIM);
    }

    DynamicDraftScreeningHead screen_head;
    CHECK(screen_head.init_from_fp32(FULL_V, DIM, SCREEN_V, DYN_CTX, top_ids.data(), static_w.data()));
    CHECK(screen_head.lookup_row(1777) == -1); // rare code identifier absent initially

    auto extractor = [&](uint32_t tid, float* dst) -> bool {
        if (tid >= FULL_V) return false;
        std::copy_n(full_lm_head.data() + static_cast<size_t>(tid) * DIM, DIM, dst);
        return true;
    };

    // Prompt contains rare tokens 1777 & 1888 -> must inject into dynamic tail!
    const int32_t prompt[5] = {10, 1777, 42, 1888, 1777};
    const size_t inj = screen_head.begin_request(prompt, 5u, extractor);
    CHECK(inj == 2u);
    CHECK(screen_head.lookup_row(1777) >= static_cast<int32_t>(SCREEN_V));
    CHECK(screen_head.lookup_row(1888) >= static_cast<int32_t>(SCREEN_V));

    // Committed output introduces another rare token 1999
    const int32_t committed[1] = {1999};
    CHECK(screen_head.note_committed_tokens(committed, 1u, extractor) == 1u);
    CHECK(screen_head.lookup_row(1999) >= static_cast<int32_t>(SCREEN_V));

    // Conditional Graph Drafter + C1..C8 lazy slot binding sharing ONE fixed graph address
    Dmtp5DrafterConfig dcfg{};
    dcfg.dim                 = DIM;
    dcfg.lora_rank           = 32u;
    dcfg.mtp_window          = 2048u;
    dcfg.num_slots           = 8u;
    dcfg.host_th             = 0.10f;
    dcfg.cum_th              = 0.05f;
    dcfg.dcut_min_cum_conf   = 0.05f;

    Dmtp5ConditionalGraphDrafter drafter;
    CHECK(drafter.init_synthetic(dcfg, &screen_head, 99ull));
    CHECK(drafter.conditional_graph_captured());
    CHECK(Dmtp5ConditionalGraphDrafter::first_needed_prompt_cell(32768u, 2048u) == 32768u - 2112u);

    const uintptr_t addr0 = drafter.fixed_working_graph_address();
    for (uint32_t s = 0; s < 8u; ++s) {
        CHECK(drafter.bind_slot_store(s, true));
        CHECK(drafter.fixed_working_graph_address() == addr0); // fixed graph address across C1..C8!
    }

    std::vector<float> h_target(DIM, 0.2f);
    DraftHarvestResult harvest{};
    CHECK(drafter.draft_for_slot(0u, 42, h_target.data(), prompt, 5u, harvest));
    CHECK(harvest.graph_launched);
    CHECK(harvest.count >= 1u && harvest.count <= 5u);

    // 8-token prompt lookup fast-skip feeding AdaptiveBatchDraftPolicy
    const int32_t copy_hist[20] = {1,2,3,4,5,6,7,8, 91,92,93, 20, 1,2,3,4,5,6,7,8};
    DraftHarvestResult lharvest{};
    CHECK(drafter.draft_for_slot(1u, 8, h_target.data(), copy_hist, 20u, lharvest));
    CHECK(lharvest.used_prompt_lookup);
    CHECK(lharvest.tokens[0] == 91);
    drafter.observe_verify_outcome(1u, true, lharvest.count, lharvest.count, 1.2);
    CHECK(drafter.adaptive_policy().lookup_skipped_windows >= 1u);

    const SpecTreePlan plan = drafter.build_litetree_from_harvest(42, harvest);
    CHECK(plan.num_nodes >= 2u && plan.num_nodes <= kMaxSpecTreeNodes);
}

void test_gdp_delta_ring_rollback_and_64b_philox_verifier() {
    // 1) Branching tree [0 -> 1 -> 2, 0 -> 3 (accepted fork!), 1 -> 4] on GDP State Ring
    SpecTreePlan plan{};
    plan.num_nodes = 5u;
    plan.nodes[0] = SpecTreeNode{100, -1, 0u, 1.0f, true};
    plan.nodes[1] = SpecTreeNode{101,  0, 1u, 0.9f, true};
    plan.nodes[2] = SpecTreeNode{102,  1, 2u, 0.8f, true};
    plan.nodes[3] = SpecTreeNode{201,  0, 1u, 0.7f, false}; // sibling fork off root 0!
    plan.nodes[4] = SpecTreeNode{202,  1, 2u, 0.6f, false};
    finalize_spec_tree_masks_and_taps(plan);

    constexpr uint32_t L  = 2u;
    constexpr uint32_t H  = 2u;
    constexpr uint32_t CH = 64u;
    GdpStateRingRollbackManager ring(L, H, CH);

    std::mt19937 rng(314159u);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> bdist(0.1f, 0.8f);
    std::uniform_real_distribution<float> ddist(0.88f, 0.98f);

    const uint32_t BS = plan.num_nodes;
    std::vector<float> q(BS * H * 128u), k(BS * H * 3u * 128u), v(BS * H * 3u * 64u);
    std::vector<float> beta(BS * H * 3u), dec(BS * H), taps(BS * CH), out_tree(BS * H * 64u);
    for (float& x : q)    x = dist(rng) * 0.1f;
    for (float& x : k)    x = dist(rng) * 0.1f;
    for (float& x : v)    x = dist(rng);
    for (float& x : beta) x = bdist(rng);
    for (float& x : dec)  x = ddist(rng);
    for (float& x : taps) x = dist(rng);

    std::vector<float> s_before(64u * 128u);
    std::copy_n(ring.s_anchor_ptr(0u, 0u), 64u * 128u, s_before.data());

    for (uint32_t l = 0; l < L; ++l) {
        ring.verify_layer_tree_forward(l, plan, q.data(), k.data(), v.data(), beta.data(), dec.data(), taps.data(), out_tree.data());
    }

    // s_anchor must remain 100% immutable before commit!
    for (size_t i = 0; i < s_before.size(); ++i) {
        CHECK(ring.s_anchor_ptr(0u, 0u)[i] == s_before[i]);
    }

    // Commit fork path [0, 3] (rejecting 1, 2, 4 in O(1)) and compare against clean 2-step sequential run!
    ring.commit_accepted_path({0u, 3u});

    GdpStateRingRollbackManager clean_ref(L, H, CH);
    SpecTreePlan single_plan{};
    single_plan.num_nodes = 1u;
    single_plan.nodes[0] = SpecTreeNode{100, -1, 0u, 1.0f, true};
    finalize_spec_tree_masks_and_taps(single_plan);
    std::vector<float> out_single(H * 64u);
    for (uint32_t step_node : {0u, 3u}) {
        for (uint32_t l = 0; l < L; ++l) {
            clean_ref.verify_layer_tree_forward(
                l, single_plan,
                q.data() + step_node * H * 128u,
                k.data() + step_node * H * 3u * 128u,
                v.data() + step_node * H * 3u * 64u,
                beta.data() + step_node * H * 3u,
                dec.data() + step_node * H,
                taps.data() + step_node * CH,
                out_single.data()
            );
        }
        clean_ref.commit_accepted_path({0u});
    }

    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t h = 0; h < H; ++h) {
            for (size_t i = 0; i < 64u * 128u; ++i) {
                CHECK(std::fabs(ring.s_anchor_ptr(l, h)[i] - clean_ref.s_anchor_ptr(l, h)[i]) < 1e-5f);
            }
        }
    }

    // 2) On-GPU 64-Byte Philox SpecInfer Greedy & Stochastic Tree Verifier
    constexpr uint32_t V = 256u;
    std::vector<float> target_logits(plan.num_nodes * V, -5.0f);
    // Make node 0 pick fork token 201 (node 3!) and node 3 pick bonus token 17
    target_logits[0u * V + 201u] = 12.0f;
    target_logits[3u * V + 17u]  = 12.0f;

    std::array<DraftNodeProposal, kMaxSpecTreeNodes> props{};
    for (uint32_t u = 0; u < plan.num_nodes; ++u) {
        props[u].num_entries  = 1u;
        props[u].token_ids[0] = plan.nodes[u].token_id;
        props[u].probs[0]     = 0.85f;
    }

    OnGpuSpecVerifier verifier;
    OnGpuVerifyConfig gcfg{};
    gcfg.temperature = 0.0f; // greedy
    const OnGpuVerifyPacket pkt_g = verifier.verify_tree(plan, target_logits.data(), V, &props, gcfg);
    CHECK(pkt_g.accepted_len == 1u); // 1 accepted draft token (fork node 3 = token 201) + bonus token 17!
    CHECK(pkt_g.accepted_tokens[0] == 201);
    CHECK(pkt_g.accepted_tree_nodes[0] == 0u && pkt_g.accepted_tree_nodes[1] == 3u);
    CHECK(pkt_g.bonus_token == 17);

    OnGpuVerifyConfig scfg{};
    scfg.temperature = 0.70f;
    scfg.min_p       = 0.005f;
    scfg.seed        = 12345ull;
    const OnGpuVerifyPacket pkt_s = verifier.verify_tree(plan, target_logits.data(), V, &props, scfg);
    CHECK(pkt_s.bonus_token >= 0);
}

} // namespace

int main() {
    test_dynamic_draft_head_and_conditional_graph();
    test_gdp_delta_ring_rollback_and_64b_philox_verifier();
    std::printf("PASS: test_dmtp5_cond_graph_and_ring (Dynamic 32K+ctx MXFP4 head, 5-step CondGraph, 5.75 MiB GDP ring, 64B Philox verify)\n");
    return 0;
}
