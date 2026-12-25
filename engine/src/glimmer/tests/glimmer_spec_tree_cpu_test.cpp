// engine/src/glimmer/tests/glimmer_spec_tree_cpu_test.cpp
// Pure host C++20 unit tests for lossless tree speculative decoding in strata-glimmer.
// Runs with zero GPU requirement: validates runtime flags, tree builder invariants,
// HostDFlashSelector bilinear scoring, FP64 reference tree attention (global + SWA wrap),
// greedy tree walk parity, 400K-trial stochastic rejection sampling chi-squared losslessness,
// and in-place winning-path KV compaction + multi-turn coherence.

#include "../glimmer_cpu_selector.hpp"
#include "../glimmer_kv_pool.hpp"
#include "../glimmer_runtime_flags.hpp"
#include "../glimmer_spec_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::glimmer;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg);                  \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

#define CHECK_EQ(a, b, msg)                                                                    \
    do {                                                                                       \
        const auto va_ = (a);                                                                  \
        const auto vb_ = (b);                                                                  \
        if (!(va_ == vb_)) {                                                                   \
            std::ostringstream oss_;                                                           \
            oss_ << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " << (msg)                   \
                 << " (got " << va_ << ", expected " << vb_ << ")";                            \
            throw TestFailure(oss_.str());                                                     \
        }                                                                                      \
    } while (0)

uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

void test_runtime_flags_draft_tree() {
    CHECK_EQ(parse_draft_tree_nodes(nullptr), 0, "null env");
    CHECK_EQ(parse_draft_tree_nodes(""), 0, "empty env");
    CHECK_EQ(parse_draft_tree_nodes("0"), 0, "zero");
    CHECK_EQ(parse_draft_tree_nodes("false"), 0, "false");
    CHECK_EQ(parse_draft_tree_nodes("OFF"), 0, "OFF");
    CHECK_EQ(parse_draft_tree_nodes("1"), 16, "1 -> 16");
    CHECK_EQ(parse_draft_tree_nodes("true"), 16, "true -> 16");
    CHECK_EQ(parse_draft_tree_nodes("on"), 16, "on -> 16");
    CHECK_EQ(parse_draft_tree_nodes("8"), 8, "8 -> 8");
    CHECK_EQ(parse_draft_tree_nodes("16"), 16, "16 -> 16");
    CHECK_EQ(parse_draft_tree_nodes("32"), 16, "32 clamped to 16");
    CHECK_EQ(parse_draft_tree_nodes("bogus"), 0, "garbage -> 0");
    std::printf("[PASS] test_runtime_flags_draft_tree\n");
}

void test_tree_builder_invariants_and_suffix_graft() {
    // 1. Greedy best-first branching with ambiguous root + suffix echo graft.
    auto score_fn = [](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
        const int base = (step_r + 1) * 100 + (pred_tok % 17);
        // Two close top candidates to force genuine branching, plus tail.
        out[0] = {3.2f, base + 1};
        out[1] = {2.9f, base + 2};
        out[2] = {1.5f, base + 3};
        out[3] = {0.2f, base + 4};
        return 4;
    };

    const std::array<int32_t, 5> suffix_echo = {105, 501, 502, 503, 504}; // 105 overlaps root's top candidate if anchor=4
    SpecTreeBuildOptions opt{};
    opt.max_nodes = 16;
    opt.max_depth = 15;
    opt.stochastic = false;
    opt.draft_temp = 1.0f;
    opt.max_suffix_graft = 4;

    const SpecTree greedy_tree = build_dflash_spec_tree(4, score_fn, opt, suffix_echo.data(), 5);
    CHECK_EQ(greedy_tree.n_nodes, 16, "greedy tree should fill 16 nodes");
    CHECK_TRUE(greedy_tree.validate(), "greedy tree must satisfy all topological invariants");

    // Verify genuine branching occurred (at least two children of root or some internal node).
    int root_children = 0;
    int suffix_nodes = 0;
    for (int i = 1; i < greedy_tree.n_nodes; ++i) {
        if (greedy_tree.parent[static_cast<size_t>(i)] == 0) ++root_children;
        if (greedy_tree.from_suffix[static_cast<size_t>(i)] != 0u) ++suffix_nodes;
    }
    CHECK_TRUE(root_children >= 2, "ambiguous root logits must produce >= 2 root children");
    CHECK_TRUE(suffix_nodes >= 1, "suffix graft must add at least one echo node");
    // Verify shared prefix token 105 was deduplicated (only one child of root with token 105).
    int count_105 = 0;
    for (int i = 1; i < greedy_tree.n_nodes; ++i) {
        if (greedy_tree.parent[static_cast<size_t>(i)] == 0 && greedy_tree.token_id[static_cast<size_t>(i)] == 105) {
            ++count_105;
        }
    }
    CHECK_EQ(count_105, 1, "shared suffix prefix must be deduplicated");

    // 2. Stochastic mode: verify drawn_slot and normalized q_probs invariants.
    opt.stochastic = true;
    opt.draft_temp = 0.8f;
    opt.rng_seed = 0x123456789ABCDEF0ull;
    opt.step_idx = 7;
    const SpecTree stoch_tree = build_dflash_spec_tree(4, score_fn, opt, suffix_echo.data(), 5);
    CHECK_EQ(stoch_tree.n_nodes, 16, "stochastic tree should fill 16 nodes");
    CHECK_TRUE(stoch_tree.validate(), "stochastic tree must satisfy all invariants including q_probs");
    CHECK_TRUE(stoch_tree.drawn_slot[0] > 0, "root must have a stochastic drawn child");

    // 3. HostDFlashSelector::score_step_cands bilinear dot check.
    constexpr int kVocab = 32;
    constexpr int kRank = 64;
    std::vector<uint16_t> pred_cb(static_cast<size_t>(kVocab * kRank));
    std::vector<uint16_t> succ_cb(static_cast<size_t>(kVocab * kRank));
    for (int v = 0; v < kVocab; ++v) {
        for (int k = 0; k < kRank; ++k) {
            pred_cb[static_cast<size_t>(v * kRank + k)] = f32_to_bf16_bits(0.05f * static_cast<float>((v + k) % 7 - 3));
            succ_cb[static_cast<size_t>(v * kRank + k)] = f32_to_bf16_bits(0.04f * static_cast<float>((v * 3 + k) % 5 - 2));
        }
    }
    HostDFlashSelector hsel;
    hsel.bind(pred_cb.data(), succ_cb.data(), kRank, kVocab);
    std::vector<CpuDraftCand> cands(15u * 16u, CpuDraftCand{-1e30f, -1});
    std::vector<uint8_t> cand_cnt(15u, 4u);
    std::vector<float> gate(15u * kRank, 0.25f);
    for (int r = 0; r < 15; ++r) {
        for (int c = 0; c < 4; ++c) {
            cands[static_cast<size_t>(r * 16 + c)] = {2.0f - 0.3f * c, (r * 3 + c + 1) % kVocab};
        }
    }
    const SpecTree hsel_tree = build_dflash_spec_tree(
        2,
        [&](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
            return hsel.score_step_cands(step_r, pred_tok, cands.data(), gate.data(), cand_cnt.data(), out);
        },
        opt);
    CHECK_EQ(hsel_tree.n_nodes, 16, "host selector tree should build 16 nodes");
    CHECK_TRUE(hsel_tree.validate(), "host selector tree must validate cleanly");
    std::printf("[PASS] test_tree_builder_invariants_and_suffix_graft\n");
}

// Reference FP64 RoPE (interleaved pairs matching k_qk_norm_rope_kv).
void apply_rope_fp64(std::vector<double>& vec, int pos, double rope_base) {
    const int d = static_cast<int>(vec.size());
    for (int i = 0; i < d; i += 2) {
        const double inv_freq = std::pow(rope_base, -static_cast<double>(i) / static_cast<double>(d));
        const double theta = static_cast<double>(pos) * inv_freq;
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        const double x0 = vec[static_cast<size_t>(i)];
        const double x1 = vec[static_cast<size_t>(i + 1)];
        vec[static_cast<size_t>(i)]     = x0 * c - x1 * s;
        vec[static_cast<size_t>(i + 1)] = x0 * s + x1 * c;
    }
}

void test_reference_tree_attention_vs_sequential() {
    // Build a 16-node branched tree (depths 0..5, multiple forks).
    SpecTree tree;
    tree.add_root(10);
    const int n1 = tree.add_child(0, 11);
    const int n2 = tree.add_child(0, 12);
    const int n3 = tree.add_child(n1, 13);
    const int n4 = tree.add_child(n1, 14);
    const int n5 = tree.add_child(n2, 15);
    const int n6 = tree.add_child(n3, 16);
    const int n7 = tree.add_child(n4, 17);
    const int n8 = tree.add_child(n5, 18);
    const int n9 = tree.add_child(n6, 19);
    const int n10 = tree.add_child(n6, 20);
    const int n11 = tree.add_child(n2, 21);
    const int n12 = tree.add_child(n11, 22);
    const int n13 = tree.add_child(n9, 23);
    const int n14 = tree.add_child(n13, 24);
    const int n15 = tree.add_child(n7, 25);
    (void)n8; (void)n10; (void)n12; (void)n14; (void)n15;
    CHECK_EQ(tree.n_nodes, 16, "16 nodes");
    CHECK_TRUE(tree.validate(), "tree validates");

    constexpr int D = 16;
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const double rope_base = 10000.0;

    auto run_case = [&](int pos0, int sw_win, int kv_cap, bool use_rope, const char* label) {
        std::mt19937_64 rng(4242ull + static_cast<uint64_t>(pos0) + static_cast<uint64_t>(sw_win));
        std::normal_distribution<double> nd(0.0, 0.4);

        const int ring_sz = (kv_cap > 0) ? kv_cap : (pos0 + tree.n_nodes + 8);
        std::vector<std::vector<double>> cache_k(static_cast<size_t>(ring_sz), std::vector<double>(D, 0.0));
        std::vector<std::vector<double>> cache_v(static_cast<size_t>(ring_sz), std::vector<double>(D, 0.0));

        // Populate prefix [0..pos0-1] into ring (same as prefill).
        std::vector<std::vector<double>> prefix_k(static_cast<size_t>(pos0), std::vector<double>(D));
        std::vector<std::vector<double>> prefix_v(static_cast<size_t>(pos0), std::vector<double>(D));
        for (int t = 0; t < pos0; ++t) {
            for (int c = 0; c < D; ++c) {
                prefix_k[static_cast<size_t>(t)][static_cast<size_t>(c)] = nd(rng);
                prefix_v[static_cast<size_t>(t)][static_cast<size_t>(c)] = nd(rng);
            }
            if (use_rope) apply_rope_fp64(prefix_k[static_cast<size_t>(t)], t, rope_base);
            const int slot = spec_tree_ring_slot(t, kv_cap);
            cache_k[static_cast<size_t>(slot)] = prefix_k[static_cast<size_t>(t)];
            cache_v[static_cast<size_t>(slot)] = prefix_v[static_cast<size_t>(t)];
        }

        // Raw Q/K/V per tree node BEFORE RoPE.
        std::vector<std::vector<double>> raw_q(static_cast<size_t>(tree.n_nodes), std::vector<double>(D));
        std::vector<std::vector<double>> raw_k(static_cast<size_t>(tree.n_nodes), std::vector<double>(D));
        std::vector<std::vector<double>> raw_v(static_cast<size_t>(tree.n_nodes), std::vector<double>(D));
        for (int i = 0; i < tree.n_nodes; ++i) {
            for (int c = 0; c < D; ++c) {
                raw_q[static_cast<size_t>(i)][static_cast<size_t>(c)] = nd(rng);
                raw_k[static_cast<size_t>(i)][static_cast<size_t>(c)] = nd(rng);
                raw_v[static_cast<size_t>(i)][static_cast<size_t>(c)] = nd(rng);
            }
        }

        // Tree pass: RoPE at pos0 + depth[i], write KV to ring slot (pos0 + i).
        std::vector<std::vector<double>> tree_q = raw_q;
        auto tree_ck = cache_k;
        auto tree_cv = cache_v;
        for (int i = 0; i < tree.n_nodes; ++i) {
            auto k_rot = raw_k[static_cast<size_t>(i)];
            const int rope_pos = pos0 + tree.depth[static_cast<size_t>(i)];
            if (use_rope) {
                apply_rope_fp64(tree_q[static_cast<size_t>(i)], rope_pos, rope_base);
                apply_rope_fp64(k_rot, rope_pos, rope_base);
            }
            const int slot = spec_tree_ring_slot(pos0 + i, kv_cap);
            tree_ck[static_cast<size_t>(slot)] = k_rot;
            tree_cv[static_cast<size_t>(slot)] = raw_v[static_cast<size_t>(i)];
        }

        // Evaluate tree-masked attention for every node i and compare against sequential T=1 along branch 0..i.
        double max_err = 0.0;
        for (int i = 0; i < tree.n_nodes; ++i) {
            // Tree-masked attention output for row i.
            const int end_p = pos0 + i + 1;
            const int swa_end = pos0 + tree.depth[static_cast<size_t>(i)] + 1;
            const int p0 = (sw_win > 0 && swa_end > sw_win) ? (swa_end - sw_win) : 0;
            const uint32_t mask = tree.tree_mask[static_cast<size_t>(i)];

            std::vector<double> scores;
            std::vector<int> slots;
            for (int p = p0; p < end_p; ++p) {
                if (p >= pos0 && (((mask >> static_cast<unsigned>(p - pos0)) & 1u) == 0u)) continue;
                const int slot = spec_tree_ring_slot(p, kv_cap);
                double dot = 0.0;
                for (int c = 0; c < D; ++c) dot += tree_q[static_cast<size_t>(i)][static_cast<size_t>(c)] * tree_ck[static_cast<size_t>(slot)][static_cast<size_t>(c)];
                scores.push_back(dot * scale);
                slots.push_back(slot);
            }
            double mx = *std::max_element(scores.begin(), scores.end());
            double sum = 0.0;
            std::vector<double> out_tree(D, 0.0);
            for (size_t j = 0; j < scores.size(); ++j) {
                const double w = std::exp(scores[j] - mx);
                sum += w;
                for (int c = 0; c < D; ++c) out_tree[static_cast<size_t>(c)] += w * tree_cv[static_cast<size_t>(slots[j])][static_cast<size_t>(c)];
            }
            for (int c = 0; c < D; ++c) out_tree[static_cast<size_t>(c)] /= sum;

            // Sequential T=1 reference along exact ancestor path 0 -> ... -> i.
            std::vector<int> branch;
            for (int u = i; u >= 0; u = tree.parent[static_cast<size_t>(u)]) branch.push_back(u);
            std::reverse(branch.begin(), branch.end());

            const int seq_pos = pos0 + static_cast<int>(branch.size()) - 1;
            const int seq_p0 = (sw_win > 0 && (seq_pos + 1) > sw_win) ? (seq_pos + 1 - sw_win) : 0;
            std::vector<double> q_seq = raw_q[static_cast<size_t>(i)];
            if (use_rope) apply_rope_fp64(q_seq, seq_pos, rope_base);

            std::vector<double> seq_scores;
            std::vector<std::vector<double>> seq_vs;
            for (int p = seq_p0; p < pos0; ++p) {
                double dot = 0.0;
                for (int c = 0; c < D; ++c) dot += q_seq[static_cast<size_t>(c)] * prefix_k[static_cast<size_t>(p)][static_cast<size_t>(c)];
                seq_scores.push_back(dot * scale);
                seq_vs.push_back(prefix_v[static_cast<size_t>(p)]);
            }
            for (size_t b = 0; b < branch.size(); ++b) {
                const int node = branch[b];
                auto k_seq = raw_k[static_cast<size_t>(node)];
                if (use_rope) apply_rope_fp64(k_seq, pos0 + static_cast<int>(b), rope_base);
                double dot = 0.0;
                for (int c = 0; c < D; ++c) dot += q_seq[static_cast<size_t>(c)] * k_seq[static_cast<size_t>(c)];
                seq_scores.push_back(dot * scale);
                seq_vs.push_back(raw_v[static_cast<size_t>(node)]);
            }
            double smx = *std::max_element(seq_scores.begin(), seq_scores.end());
            double ssum = 0.0;
            std::vector<double> out_seq(D, 0.0);
            for (size_t j = 0; j < seq_scores.size(); ++j) {
                const double w = std::exp(seq_scores[j] - smx);
                ssum += w;
                for (int c = 0; c < D; ++c) out_seq[static_cast<size_t>(c)] += w * seq_vs[j][static_cast<size_t>(c)];
            }
            for (int c = 0; c < D; ++c) {
                out_seq[static_cast<size_t>(c)] /= ssum;
                max_err = std::max(max_err, std::fabs(out_tree[static_cast<size_t>(c)] - out_seq[static_cast<size_t>(c)]));
            }
        }
        CHECK_TRUE(max_err < 1e-12, std::string("tree attention mismatch in ") + label + " max_err=" + std::to_string(max_err));
    };

    run_case(25, 0, 0, false, "global_nope");
    run_case(58, 32, 64, true, "swa_pow2_wrap_rope");
    run_case(91, 32, 96, true, "swa_compact_nonpow2_wrap_rope");
    std::printf("[PASS] test_reference_tree_attention_vs_sequential (global + pow2/compact SWA wrap)\n");
}

void test_lossless_greedy_walk() {
    SpecTree tree;
    tree.add_root(100);
    const int n1 = tree.add_child(0, 101);
    const int n2 = tree.add_child(0, 102);
    const int n3 = tree.add_child(n1, 103);
    const int n4 = tree.add_child(n2, 104, /*suffix_node=*/true);
    const int n5 = tree.add_child(n4, 105, /*suffix_node=*/true);
    CHECK_TRUE(n5 > n4, "n5 child of n4");
    CHECK_TRUE(tree.validate(), "walk tree validates");

    // Case 1: linear path wins (0 -> n1 -> n3 -> bonus 200)
    {
        std::array<int32_t, 6> chosen = {101, 103, 999, 200, 999, 999};
        const auto vr = walk_spec_tree(tree, chosen.data());
        CHECK_EQ(vr.accepted_drafts, 2, "linear accepted_drafts");
        CHECK_TRUE(vr.is_linear == false, "slot 3 is at index 2 so slots [0,1,3] is non-linear");
        CHECK_EQ(vr.winning_slots.size(), 3u, "3 winning slots");
        CHECK_EQ(vr.winning_slots[0], 0, "slot 0");
        CHECK_EQ(vr.winning_slots[1], n1, "slot n1");
        CHECK_EQ(vr.winning_slots[2], n3, "slot n3");
        CHECK_EQ(vr.bonus_token, 200, "bonus");
    }

    // Case 2: suffix fork wins (0 -> n2 -> n4 -> n5 -> bonus 300)
    {
        std::array<int32_t, 6> chosen = {102, 999, 104, 999, 105, 300};
        const auto vr = walk_spec_tree(tree, chosen.data());
        CHECK_EQ(vr.accepted_drafts, 3, "suffix fork accepted_drafts");
        CHECK_TRUE(!vr.is_linear, "fork is non-linear");
        CHECK_TRUE(vr.suffix_hit, "suffix_hit flagged");
        CHECK_EQ(vr.accepted_tokens.size(), 4u, "4 emitted tokens");
        CHECK_EQ(vr.accepted_tokens[0], 102, "tok0");
        CHECK_EQ(vr.accepted_tokens[1], 104, "tok1");
        CHECK_EQ(vr.accepted_tokens[2], 105, "tok2");
        CHECK_EQ(vr.accepted_tokens[3], 300, "bonus");
    }

    // Case 3: immediate root mismatch -> 0 accepted, 1 bonus, linear
    {
        std::array<int32_t, 6> chosen = {777, 103, 104, 200, 105, 300};
        const auto vr = walk_spec_tree(tree, chosen.data());
        CHECK_EQ(vr.accepted_drafts, 0, "0 accepted");
        CHECK_TRUE(vr.is_linear, "root-only is linear");
        CHECK_EQ(vr.winning_slots.size(), 1u, "only slot 0");
        CHECK_EQ(vr.bonus_token, 777, "bonus 777");
    }
    std::printf("[PASS] test_lossless_greedy_walk\n");
}

// 400,000-trial 2-token joint chi-squared losslessness test for stochastic tree rejection sampling
// (verifies exact equivalence to plain target sampling over mismatched draft/target distributions).
void test_lossless_stochastic_chi_squared() {
    constexpr int V = 6;
    // Target distribution at root (token 1) and conditional target distributions for token 2 given token 1.
    const std::array<double, V> p1 = {0.32, 0.24, 0.18, 0.12, 0.09, 0.05};
    const std::array<std::array<double, V>, V> p2 = {{
        {0.10, 0.40, 0.20, 0.15, 0.10, 0.05},
        {0.35, 0.10, 0.25, 0.15, 0.10, 0.05},
        {0.05, 0.15, 0.45, 0.15, 0.15, 0.05},
        {0.25, 0.25, 0.10, 0.10, 0.20, 0.10},
        {0.15, 0.15, 0.15, 0.30, 0.15, 0.10},
        {0.20, 0.20, 0.20, 0.20, 0.10, 0.10},
    }};

    // Deliberately mismatched draft scores (inverted on some tokens, missing tail on others).
    auto draft_score_fn = [](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
        if (step_r == 0) {
            out[0] = {1.1f, 1};
            out[1] = {0.9f, 0};
            out[2] = {0.4f, 3};
            out[3] = {0.1f, 2};
            return 4; // tokens 4 & 5 absent from draft -> forces residual sampling!
        }
        for (int c = 0; c < 4; ++c) {
            out[c] = {1.2f - 0.35f * c, (pred_tok + c * 2) % V};
        }
        return 4;
    };

    std::vector<std::pair<int32_t, double>> dist1;
    for (int i = 0; i < V; ++i) dist1.push_back({i, p1[static_cast<size_t>(i)]});
    std::array<std::vector<std::pair<int32_t, double>>, V> dist2;
    for (int a = 0; a < V; ++a) {
        for (int b = 0; b < V; ++b) {
            dist2[static_cast<size_t>(a)].push_back({b, p2[static_cast<size_t>(a)][static_cast<size_t>(b)]});
        }
    }

    constexpr int kTrials = 400000;
    std::array<std::array<int64_t, V>, V> counts{};
    std::mt19937_64 rng(0xCAFEBABE12345678ull);
    int64_t spec_hits_t1 = 0;
    int64_t spec_hits_t2 = 0;

    for (int trial = 0; trial < kTrials; ++trial) {
        SpecTreeBuildOptions bopt{};
        bopt.max_nodes = 12;
        bopt.max_depth = 3;
        bopt.stochastic = true;
        bopt.draft_temp = 0.9f;
        bopt.rng_seed = rng();
        bopt.step_idx = static_cast<uint32_t>(trial);
        const std::array<int32_t, 2> suf = {4, 3}; // graft a deterministic suffix branch for missing token 4
        const SpecTree tree = build_dflash_spec_tree(0, draft_score_fn, bopt, suf.data(), 2);

        // Verify every node independently using exact lossless Leviathan tree rejection sampling.
        std::array<int32_t, kMaxSpecTreeNodes> chosen{};
        chosen[0] = sample_tree_node_leviathan(tree, 0, dist1, rng);
        for (int u = 1; u < tree.n_nodes; ++u) {
            if (tree.depth[static_cast<size_t>(u)] == 1) {
                const int32_t tok1 = tree.token_id[static_cast<size_t>(u)];
                chosen[static_cast<size_t>(u)] = sample_tree_node_leviathan(tree, u, dist2[static_cast<size_t>(tok1)], rng);
            } else {
                chosen[static_cast<size_t>(u)] = 0;
            }
        }
        const auto vr = walk_spec_tree(tree, chosen.data());
        const int32_t y1 = vr.accepted_tokens[0];
        int32_t y2 = 0;
        if (vr.accepted_tokens.size() >= 2) {
            y2 = vr.accepted_tokens[1];
            ++spec_hits_t1;
            if (vr.accepted_drafts >= 2) ++spec_hits_t2;
        } else {
            // Standard fallback next-round sample from p2(. | y1).
            SpecTree dummy;
            dummy.add_root(y1);
            y2 = sample_tree_node_leviathan(dummy, 0, dist2[static_cast<size_t>(y1)], rng);
        }
        ++counts[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
    }

    // Pearson chi-squared over all 36 joint cells (df = 35).
    double chi2 = 0.0;
    double max_cell_z = 0.0;
    for (int a = 0; a < V; ++a) {
        for (int b = 0; b < V; ++b) {
            const double exp_c = static_cast<double>(kTrials) * p1[static_cast<size_t>(a)] *
                                 p2[static_cast<size_t>(a)][static_cast<size_t>(b)];
            const double diff = static_cast<double>(counts[static_cast<size_t>(a)][static_cast<size_t>(b)]) - exp_c;
            chi2 += (diff * diff) / exp_c;
            max_cell_z = std::max(max_cell_z, std::fabs(diff) / std::sqrt(exp_c));
        }
    }
    // For df=35, mean=35, std=sqrt(70)=8.37; chi2 < 75 corresponds to p > 1e-4 (zero false failures, catches any >0.3% bias).
    CHECK_TRUE(spec_hits_t1 > kTrials / 2, "tree should accept token 1 in >50% of trials");
    CHECK_TRUE(spec_hits_t2 > kTrials / 10, "tree should accept >=2 tokens in >10% of trials");
    CHECK_TRUE(chi2 < 75.0 && max_cell_z < 4.5,
               "stochastic tree chi2=" + std::to_string(chi2) + " max_z=" + std::to_string(max_cell_z));
    std::printf("[PASS] test_lossless_stochastic_chi_squared (N=%d, df=35, chi2=%.2f, max_z=%.2f, hit1=%.1f%%, hit2=%.1f%%)\n",
                kTrials, chi2, max_cell_z,
                100.0 * static_cast<double>(spec_hits_t1) / kTrials,
                100.0 * static_cast<double>(spec_hits_t2) / kTrials);
}

void test_kv_compaction_and_multiturn_coherence() {
    // 1. Linear & non-linear global compaction.
    {
        std::vector<int> kv(64, -1);
        for (int i = 0; i < 20; ++i) kv[static_cast<size_t>(i)] = 1000 + i;
        // Write 16 tree nodes at pos0=20 with distinct tags 2000..2015.
        for (int i = 0; i < 16; ++i) kv[static_cast<size_t>(20 + i)] = 2000 + i;
        const std::array<int32_t, 5> win = {0, 3, 7, 11, 15};
        compact_tree_kv_rows_inplace(kv.data(), 20, 0, win.data(), 5);
        for (int i = 0; i < 20; ++i) CHECK_EQ(kv[static_cast<size_t>(i)], 1000 + i, "prefix intact");
        for (int i = 0; i < 5; ++i) CHECK_EQ(kv[static_cast<size_t>(20 + i)], 2000 + win[static_cast<size_t>(i)], "compacted slot");
    }

    // 2. Compact SWA ring wrap-around compaction (pos0=60, kv_cap=64 -> wraps around slot 0)
    //    AND multi-turn continuation (turn 2 starts at pos=65).
    {
        constexpr int kCap = 64;
        std::vector<int> kv(kCap, -1);
        for (int p = 0; p < 60; ++p) kv[static_cast<size_t>(spec_tree_ring_slot(p, kCap))] = 5000 + p;
        // Write 16 tree nodes at logical pos 60..75 -> ring slots 60,61,62,63,0,1,...,11.
        for (int i = 0; i < 16; ++i) kv[static_cast<size_t>(spec_tree_ring_slot(60 + i, kCap))] = 9000 + i;
        // Winning path crosses wrap boundary: slots 0(->60), 2(->62), 5(->1), 9(->5), 14(->10).
        const std::array<int32_t, 5> win = {0, 2, 5, 9, 14};
        compact_tree_kv_rows_inplace(kv.data(), 60, kCap, win.data(), 5);
        // Verify slots 60..64 hold winning tags and untouched window [28..59] is intact!
        for (int p = 28; p < 60; ++p) {
            CHECK_EQ(kv[static_cast<size_t>(spec_tree_ring_slot(p, kCap))], 5000 + p, "SWA history intact across wrap");
        }
        for (int i = 0; i < 5; ++i) {
            CHECK_EQ(kv[static_cast<size_t>(spec_tree_ring_slot(60 + i, kCap))],
                     9000 + win[static_cast<size_t>(i)], "SWA wrapped compacted slot");
        }
        // Simulate turn 2 appending at pos=65 (ring slot 1): slots 60..64 remain intact!
        kv[static_cast<size_t>(spec_tree_ring_slot(65, kCap))] = 7777;
        for (int i = 0; i < 5; ++i) {
            CHECK_EQ(kv[static_cast<size_t>(spec_tree_ring_slot(60 + i, kCap))],
                     9000 + win[static_cast<size_t>(i)], "multi-turn coherence after wrap");
        }
    }

    // 3. Non-power-of-2 compact SWA ring wrap-around (kv_cap=70, pos0=66).
    {
        constexpr int kCap = 70;
        std::vector<int> kv(kCap, -1);
        for (int i = 0; i < 16; ++i) kv[static_cast<size_t>(spec_tree_ring_slot(66 + i, kCap))] = 8000 + i;
        const std::array<int32_t, 4> win = {0, 4, 9, 13};
        compact_tree_kv_rows_inplace(kv.data(), 66, kCap, win.data(), 4);
        for (int i = 0; i < 4; ++i) {
            CHECK_EQ(kv[static_cast<size_t>(spec_tree_ring_slot(66 + i, kCap))],
                     8000 + win[static_cast<size_t>(i)], "non-pow2 SWA wrap compaction");
        }
    }

    // 4. SharedKvPageCore page-boundary sanity (64-token pages).
    {
        SharedKvPageCore pool;
        pool.init(8, 2, 4, 64);
        const auto prep = pool.prepare_write(0, 0, 130);
        CHECK_TRUE(prep.ok, "prepare_write 130 tokens across 3 pages");
        CHECK_EQ(pool.free_pages(), 5, "3 pages allocated from 8");
        pool.release_from(0, 0);
        CHECK_EQ(pool.free_pages(), 8, "all 8 pages returned");
    }
    std::printf("[PASS] test_kv_compaction_and_multiturn_coherence\n");
}

void test_adaptive_chain_floor_and_sampled_suffix_chi_squared() {
    // 1. Adaptive chain floor regimes across prose, code, and copy-edit EMA states.
    CHECK_EQ(spec_tree_chain_floor(1 * 256, 1, 16), 5, "prose low EMA reserves 5 backbone nodes");
    CHECK_EQ(spec_tree_chain_floor(2 * 256, 2, 16), 5, "prose ema=2 reserves 5 backbone nodes");
    CHECK_EQ(spec_tree_chain_floor(5 * 256, 5, 16), 8, "code ema=5 reserves 8 backbone nodes");
    CHECK_EQ(spec_tree_chain_floor(8 * 256, 8, 16), 11, "high code ema=8 reserves 11 backbone nodes");
    CHECK_EQ(spec_tree_chain_floor(9 * 256, 5, 16), 15, "copy-edit ema>=9 switches to full 15-tok linear chain");
    CHECK_EQ(spec_tree_chain_floor(3 * 256, 11, 16), 15, "sudden copy streak prev>=11 switches to full 15-tok linear chain");
    int ema = 4 * 256;
    for (int i = 0; i < 6; ++i) ema = spec_tree_update_ema_q8(ema, 13);
    CHECK_TRUE(ema >= 9 * 256, "EMA ramps smoothly into linear chain mode on copy streak");

    // 2. min_chain_len=15 builds an exact 15-step linear chain; suffix deduplication marks shared nodes from_suffix=1.
    auto score_fn = [](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
        for (int k = 0; k < 6; ++k) {
            out[k] = {3.2f - 0.5f * static_cast<float>(k), (pred_tok + step_r + k + 1) % 32};
        }
        return 6;
    };
    {
        SpecTreeBuildOptions opt{};
        opt.max_nodes = 16;
        opt.min_chain_len = 15;
        opt.max_suffix_graft = 0;
        const SpecTree lin = build_dflash_spec_tree(1, score_fn, opt);
        CHECK_EQ(lin.n_nodes, 16, "min_chain_len=15 builds 16 nodes");
        CHECK_TRUE(lin.validate(), "linear tree invariants");
        for (int i = 1; i < 16; ++i) {
            CHECK_EQ(lin.parent[static_cast<size_t>(i)], i - 1, "linear parent[i] == i-1");
            CHECK_EQ(lin.depth[static_cast<size_t>(i)], i, "linear depth[i] == i");
        }
    }
    {
        // Shared prefix with suffix must mark existing DFlash nodes from_suffix=1 so cursor lock-on works!
        SpecTreeBuildOptions opt{};
        opt.max_nodes = 16;
        opt.min_chain_len = 6;
        opt.max_suffix_graft = 3;
        const SpecTree base = build_dflash_spec_tree(1, score_fn, opt);
        const std::array<int32_t, 3> shared_suf = {base.token_id[1], base.token_id[2], 31};
        const SpecTree with_suf = build_dflash_spec_tree(1, score_fn, opt, shared_suf.data(), 3);
        CHECK_TRUE(with_suf.validate(), "shared-prefix suffix tree invariants");
        CHECK_EQ(with_suf.from_suffix[1], 1u, "shared suffix token 1 marked from_suffix=1");
        CHECK_EQ(with_suf.from_suffix[2], 1u, "shared suffix token 2 marked from_suffix=1");
    }
    {
        // 2b. Confidence-gated spine extension: high-confidence distribution (`top1 >= 0.85, top2 < 0.12`)
        //     automatically extends full 15-token linear spine even when min_chain_len == 0!
        auto sharp_fn = [](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
            out[0] = {6.0f, (pred_tok + step_r + 1) % 64};
            out[1] = {1.5f, (pred_tok + step_r + 2) % 64};
            out[2] = {0.5f, (pred_tok + step_r + 3) % 64};
            return 3;
        };
        SpecTreeBuildOptions opt{};
        opt.max_nodes = 16;
        opt.min_chain_len = 0;
        opt.max_suffix_graft = 0;
        const SpecTree sharp = build_dflash_spec_tree(1, sharp_fn, opt);
        CHECK_EQ(sharp.n_nodes, 16, "confident spine builds 16 nodes");
        CHECK_TRUE(sharp.validate(), "confident spine invariants");
        for (int i = 1; i < 16; ++i) {
            CHECK_EQ(sharp.parent[static_cast<size_t>(i)], i - 1, "confident spine auto-extends full linear chain");
        }
    }
    {
        // 2c. Branch-node suffix grafting: when a runner-up fork at depth 1 triggers a prompt-copy span,
        //     the continuation is grafted directly onto that runner-up branch node.
        auto fork_fn = [](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
            if (step_r == 0) {
                out[0] = {2.0f, 10}; // primary child
                out[1] = {1.8f, 20}; // runner-up fork (triggers branch suffix!)
                return 2;
            }
            out[0] = {2.0f, (pred_tok + step_r + 1) % 64};
            out[1] = {1.0f, (pred_tok + step_r + 7) % 64};
            return 2;
        };
        const int32_t br_graft[6] = {20, 3, 51, 52, 53, -1};
        SpecTreeBuildOptions opt{};
        opt.max_nodes = 12;
        opt.min_chain_len = 3;
        opt.max_suffix_graft = 3;
        const SpecTree btree = build_dflash_spec_tree(1, fork_fn, opt, nullptr, 0, br_graft, 1);
        CHECK_TRUE(btree.validate(), "branch-graft tree invariants");
        const int v20 = btree.find_child(0, 20);
        CHECK_TRUE(v20 > 0, "runner-up fork 20 present under root");
        const int v51 = btree.find_child(v20, 51);
        const int v52 = (v51 > 0) ? btree.find_child(v51, 52) : -1;
        CHECK_TRUE(v51 > 0 && v52 > 0, "branch suffix continuation 51->52 grafted onto runner-up fork 20");
        CHECK_EQ(btree.from_suffix[static_cast<size_t>(v51)], 1u, "grafted branch node 51 marked from_suffix=1");
    }

    // 3. 400K-trial 2-token joint chi-squared losslessness with adaptive backbone (min_chain_len=6)
    //    AND with pure independent-target sampled suffix chains (drawn_slot == -1).
    constexpr int kV = 6;
    constexpr int kTrials = 400000;
    const std::array<double, kV> p1 = {0.34, 0.25, 0.17, 0.12, 0.08, 0.04};
    std::array<std::array<double, kV>, kV> p2{};
    for (int a = 0; a < kV; ++a) {
        double s = 0.0;
        for (int b = 0; b < kV; ++b) {
            p2[static_cast<size_t>(a)][static_cast<size_t>(b)] = 0.05 + 0.35 * ((a + b) % kV == 1 ? 1.0 : 0.0) +
                                                                 0.20 * ((a + 2 * b) % kV == 3 ? 1.0 : 0.0) +
                                                                 0.04 * static_cast<double>((b + a + 1) % kV);
            s += p2[static_cast<size_t>(a)][static_cast<size_t>(b)];
        }
        for (int b = 0; b < kV; ++b) p2[static_cast<size_t>(a)][static_cast<size_t>(b)] /= s;
    }
    auto make_dist = [](const std::array<double, kV>& arr) {
        std::vector<std::pair<int32_t, double>> d;
        for (int i = 0; i < kV; ++i) d.emplace_back(i, arr[static_cast<size_t>(i)]);
        return d;
    };
    const auto dist1 = make_dist(p1);
    std::array<std::vector<std::pair<int32_t, double>>, kV> dist2;
    for (int a = 0; a < kV; ++a) dist2[static_cast<size_t>(a)] = make_dist(p2[static_cast<size_t>(a)]);

    auto draft_fn = [](int step_r, int32_t pred_tok, SpecTreeCand out[16]) -> int {
        for (int v = 0; v < kV; ++v) {
            const float sc = (step_r == 0) ? (1.2f - 0.35f * static_cast<float>(v))
                                           : (1.0f - 0.3f * static_cast<float>((v + pred_tok) % kV));
            out[v] = {sc, v};
        }
        return kV;
    };

    // 3a. Adaptive backbone min_chain_len=6 stochastic tree rejection sampling.
    {
        std::mt19937_64 rng(0xBADC0FFEE1234567ull);
        std::array<std::array<uint64_t, kV>, kV> counts{};
        for (int t = 0; t < kTrials; ++t) {
            SpecTreeBuildOptions opt{};
            opt.max_nodes = 12;
            opt.stochastic = true;
            opt.draft_temp = 0.8f;
            opt.min_chain_len = 6;
            opt.max_suffix_graft = 0;
            opt.rng_seed = rng();
            opt.step_idx = static_cast<uint32_t>(t);
            const SpecTree tree = build_dflash_spec_tree(0, draft_fn, opt);
            std::vector<int32_t> chosen(static_cast<size_t>(tree.n_nodes), 0);
            chosen[0] = sample_tree_node_leviathan(tree, 0, dist1, rng);
            for (int u = 1; u < tree.n_nodes; ++u) {
                if (tree.depth[static_cast<size_t>(u)] == 1) {
                    chosen[static_cast<size_t>(u)] = sample_tree_node_leviathan(
                        tree, u, dist2[static_cast<size_t>(tree.token_id[static_cast<size_t>(u)])], rng);
                }
            }
            const auto vr = walk_spec_tree(tree, chosen.data());
            const int32_t y1 = vr.accepted_tokens[0];
            int32_t y2 = (vr.accepted_tokens.size() >= 2)
                             ? vr.accepted_tokens[1]
                             : sample_tree_node_leviathan(SpecTree{}, -1, dist2[static_cast<size_t>(y1)], rng);
            ++counts[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
        }
        double chi2 = 0.0, max_z = 0.0;
        for (int a = 0; a < kV; ++a) {
            for (int b = 0; b < kV; ++b) {
                const double exp_c = static_cast<double>(kTrials) * p1[static_cast<size_t>(a)] *
                                     p2[static_cast<size_t>(a)][static_cast<size_t>(b)];
                const double diff = static_cast<double>(counts[static_cast<size_t>(a)][static_cast<size_t>(b)]) - exp_c;
                chi2 += (diff * diff) / exp_c;
                max_z = std::max(max_z, std::fabs(diff) / std::sqrt(exp_c));
            }
        }
        CHECK_TRUE(chi2 < 75.0 && max_z < 4.5,
                   "adaptive backbone chi2=" + std::to_string(chi2) + " max_z=" + std::to_string(max_z));
        std::printf("[PASS] test_adaptive_backbone_chi_squared (N=%d, min_chain=6, df=35, chi2=%.2f, max_z=%.2f)\n",
                    kTrials, chi2, max_z);
    }

    // 3b. Pure independent-target sampled suffix chain (deterministic prompt-echo tokens [0, 1, 0]).
    {
        std::mt19937_64 rng(0xFEEDFACECAFEBEEFull);
        std::array<std::array<uint64_t, kV>, kV> counts{};
        SpecTree suf_chain;
        suf_chain.add_root(0);
        const int s1 = suf_chain.add_child(0, 0, true);
        suf_chain.add_child(s1, 1, true); // drawn_slot == -1 on every node -> exact independent target sample!
        for (int t = 0; t < kTrials; ++t) {
            std::array<int32_t, 3> chosen{};
            chosen[0] = sample_tree_node_leviathan(suf_chain, 0, dist1, rng);
            chosen[1] = sample_tree_node_leviathan(suf_chain, 1, dist2[0], rng);
            chosen[2] = 0;
            const auto vr = walk_spec_tree(suf_chain, chosen.data());
            const int32_t y1 = vr.accepted_tokens[0];
            int32_t y2 = (vr.accepted_tokens.size() >= 2)
                             ? vr.accepted_tokens[1]
                             : sample_tree_node_leviathan(SpecTree{}, -1, dist2[static_cast<size_t>(y1)], rng);
            ++counts[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
        }
        double chi2 = 0.0, max_z = 0.0;
        for (int a = 0; a < kV; ++a) {
            for (int b = 0; b < kV; ++b) {
                const double exp_c = static_cast<double>(kTrials) * p1[static_cast<size_t>(a)] *
                                     p2[static_cast<size_t>(a)][static_cast<size_t>(b)];
                const double diff = static_cast<double>(counts[static_cast<size_t>(a)][static_cast<size_t>(b)]) - exp_c;
                chi2 += (diff * diff) / exp_c;
                max_z = std::max(max_z, std::fabs(diff) / std::sqrt(exp_c));
            }
        }
        CHECK_TRUE(chi2 < 75.0 && max_z < 4.5,
                   "sampled suffix chain chi2=" + std::to_string(chi2) + " max_z=" + std::to_string(max_z));
        std::printf("[PASS] test_sampled_suffix_independent_chi_squared (N=%d, df=35, chi2=%.2f, max_z=%.2f)\n",
                    kTrials, chi2, max_z);
    }
}

void test_spec_metrics_and_json() {
    // Verify GLIMMER_SPEC_STATS env flag parsing.
    {
        auto lookup_on = [](const char* k) -> const char* {
            return (std::string(k) == "GLIMMER_SPEC_STATS") ? "1" : nullptr;
        };
        auto lookup_off = [](const char*) -> const char* { return nullptr; };
        CHECK_TRUE(GlimmerRuntimeFlags::from_env(lookup_on).spec_stats, "GLIMMER_SPEC_STATS=1 parsed");
        CHECK_TRUE(!GlimmerRuntimeFlags::from_env(lookup_off).spec_stats, "GLIMMER_SPEC_STATS defaults OFF");
    }

    // Build a branched 5-node tree:
    //   0 -> 1 (primary, dflash) -> 3 (dflash)
    //   0 -> 2 (fork rescue, dflash) -> 4 (post-fork suffix graft!)
    SpecTree tree;
    tree.add_root(10);
    const int n1 = tree.add_child(0, 11, false);
    const int n2 = tree.add_child(0, 22, false);
    const int n3 = tree.add_child(n1, 12, false);
    const int n4 = tree.add_child(n2, 33, true);
    (void)n3; (void)n4;
    tree.top1_prob[0] = 0.60f;
    tree.top1_prob[n2] = 0.85f;
    tree.top1_prob[n4] = 0.40f;

    // Target chooses 22 at root (fork rescue!) -> 33 at n2 (post-fork suffix graft!) -> 99 at n4 (leaf bonus).
    const std::array<int32_t, 5> chosen = {22, 0, 33, 0, 99};
    const SpecTreeVerifyResult vr = walk_spec_tree(tree, chosen.data());
    CHECK_EQ(vr.accepted_drafts, 2, "fork + post-fork suffix graft accepts 2 drafts");
    CHECK_TRUE(!vr.is_linear && vr.suffix_hit, "non-linear fork rescue with suffix hit");

    SpecMetrics m;
    m.record_tree_round(tree, vr, 4, false);
    m.record_linear_round(16, 15, 14, true, false); // high-copy suffix linear round
    m.record_linear_round(16, 15, 0, false, true);  // 0-accept cond_loop linear round
    CHECK_EQ(m.verify_rounds, 3u, "3 total verify rounds");
    CHECK_EQ(m.tree_rounds, 1u, "1 branched tree round");
    CHECK_EQ(m.linear_rounds, 2u, "2 linear rounds");
    CHECK_EQ(m.cond_loop_rounds, 1u, "1 cond_loop round");
    CHECK_EQ(m.fork_rescue_rounds, 1u, "1 fork rescue round");
    CHECK_EQ(m.fork_branch_accepted, 2u, "2 tokens accepted on rescued fork");
    CHECK_EQ(m.accepted_dflash, 1u, "1 dflash token (slot 2)");
    CHECK_EQ(m.accepted_post_fork_suffix_graft, 1u, "1 post-fork suffix graft token (slot 4)");
    CHECK_EQ(m.accepted_suffix_spine, 14u, "14 linear suffix spine tokens");
    CHECK_EQ(m.max_accept_streak, 14u, "max streak 14");
    CHECK_EQ(m.streak_percentile(0.50), 2, "p50 streak == 2 among {0, 2, 14}");
    CHECK_EQ(m.streak_percentile(0.90), 14, "p90 streak == 14 among {0, 2, 14}");
    CHECK_EQ(m.max_branching_width, 2u, "max branching width 2");
    CHECK_EQ(m.cnt_top1_prob_accepted, 2u, "2 accepted nodes recorded top1_prob");

    const std::string js = m.format_json(250.5, 42.1);
    CHECK_TRUE(js.find("\"fork_rescue_rounds\":1") != std::string::npos, "JSON has fork_rescue_rounds");
    CHECK_TRUE(js.find("\"accepted_post_fork_suffix_graft\":1") != std::string::npos, "JSON has post-fork suffix graft");
    CHECK_TRUE(js.find("\"p50_accept_streak\":2") != std::string::npos, "JSON has p50_accept_streak");
    CHECK_TRUE(js.find("\"reject_depth_hist\":[") != std::string::npos, "JSON has reject_depth_hist");
    std::printf("[PASS] test_spec_metrics_and_json\n");
}

} // namespace

int main() {
    try {
        test_runtime_flags_draft_tree();
        test_tree_builder_invariants_and_suffix_graft();
        test_reference_tree_attention_vs_sequential();
        test_lossless_greedy_walk();
        test_lossless_stochastic_chi_squared();
        test_kv_compaction_and_multiturn_coherence();
        test_adaptive_chain_floor_and_sampled_suffix_chi_squared();
        test_spec_metrics_and_json();
        std::printf("[glimmer_spec_tree_cpu_test] ALL 8 TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[glimmer_spec_tree_cpu_test] %s\n", e.what());
        return 1;
    }
}
